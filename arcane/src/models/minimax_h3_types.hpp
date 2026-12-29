#pragma once
// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_types.hpp — MiniMax-H3 configs, scheduler, tensor inventory, and the single-stream DiT block with its CPU
// reference. No SYCL code of its own, no environment reads, no I/O. (xe2_video_ops.hpp includes SYCL unless
// B70_SHARED_HOST_ONLY is defined.)
//
// Sources, all in this repository:
//   repro/minimax-h3-pruned-bf16-tp2-b70-20261004/fit/official-{config,tensor-headers}.json     sizes, shapes, epsilons
//   experiments/minimax-h3-b70/scripts/run_h3_t2v.py (build_remap, make_pruned_adaln_modules)   names, AdaLN order, gate half
//   experiments/minimax-h3-b70/notes/2026-09-18-steps-and-lora.md                               sigma grid and Euler step
//   experiments/minimax-h3-b70/notes/2026-09-18-standup-prep.md                                 ConvRot rotation
//
// The block (packed sequence of text, video and audio rows; full attention, no mask):
//   m      = W8 lerp(adaln_t_table, t) + b8, one [modalities][6][hidden] group per distinct timestep; parameters in the order
//            shift, scale, gate of attention, then of the MLP. Token row = timestep index * modalities + modality.
//   x     += gate * attn(norm1(x) * (1 + scale) + shift)
//   x     += gate * mlp (norm2(x) * (1 + scale) + shift)
//   norms    norm1 and norm2 are RMSNorm over the hidden size WITH a weight. q_norm and k_norm have head_dim weights: they
//            normalize every head on its own, unlike the all-heads norms of LTX 2.5. RoPE follows them. V has neither.
//   mlp      fc2(silu(gate) * value); fc1 stores [gate ; value], the opposite of diffusers.
//   rope     rotates only the first 6 * rope_freq_dim = 96 of the 128 channels of a head, as pairs (i, i + 48): 16 time, 16 height
//            and 16 width frequencies. Channels 96 .. 127 pass through. The tables are BF16, and both products of a rotation are
//            rounded before they are added.
// The rotation, its axis order and the rounded gate * y follow diffusers' transformer_minimax_h3.py (checked on 2026-12-28).

#include "kernels/video/xe2_video_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::minimax_h3 {

namespace vid = b70::kernels::video;

namespace detail {
inline void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("MiniMax-H3: ") + what);
}
constexpr size_t sz(int v) { return static_cast<size_t>(v); }
} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Configs
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kMiniMaxH3AdalnRank = 8;       // fixed by the kernel and by minimax_h3_adaln_lerp_cpu()
inline constexpr int kMiniMaxH3AdalnParams = 6;

struct MiniMaxH3DitConfig {
    int hidden = 5376;
    int heads = 56;
    int head_dim = 128;
    int inner = 7168;               // heads * head_dim
    int ffn = 14336;                // fc1 is twice as wide: [gate ; value]
    int blocks = 50;
    int refiner_blocks = 2;
    int text_dim = 5120;
    float qk_norm_eps = 1e-5f;
    int adaln_table_rows = 1025;
    int adaln_rank = kMiniMaxH3AdalnRank;
    int modalities = 3;
    int rope_freq_dim = 16;         // frequencies per axis; 3 axes
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;         // norm1, norm2
    bool round_residual_product = true;

    int adaln_out_dim() const { return kMiniMaxH3AdalnParams * modalities * hidden; }       // 96768
    int rope_half() const { return 3 * rope_freq_dim; }     // rotated pairs per head: 48

    void validate() const {
        using detail::require;
        constexpr int kMax = 1 << 20;
        for (const int v : {hidden, heads, head_dim, inner, ffn, blocks, text_dim, modalities, rope_freq_dim})
            require(v > 0 && v <= kMax, "config sizes must be in [1, 2^20]");
        require(refiner_blocks >= 0, "refiner_blocks must not be negative");
        require(int64_t{heads} * head_dim == inner, "inner must be heads * head_dim");
        require(head_dim % 2 == 0 && int64_t{rope_freq_dim} * 6 <= head_dim, "RoPE does not fit in head_dim");
        require(adaln_rank == kMiniMaxH3AdalnRank && adaln_table_rows >= 2 && modalities <= 16, "unsupported AdaLN table shape");
        require(std::isfinite(qk_norm_eps) && qk_norm_eps > 0.0f && std::isfinite(norm_eps) && norm_eps > 0.0f &&
                    std::isfinite(rope_theta) && rope_theta > 1.0f,
                "epsilons must be positive and rope_theta above 1");
    }
};

// Qwen3-VL-32B cut after layer 50; the output is the unnormalized hidden state.
struct MiniMaxH3TeConfig {
    int layers = 50;
    int hidden = 5120;
    int heads = 64;
    int kv_heads = 8;
    int head_dim = 128;
    int ffn = 25600;
    int vocab = 151936;
    int convrot_group = 256;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;

    void validate() const {
        using detail::require;
        for (const int v : {layers, hidden, heads, kv_heads, head_dim, ffn, vocab, convrot_group})
            require(v > 0 && v <= (1 << 24), "text encoder sizes must be in [1, 2^24]");
        require(heads % kv_heads == 0 && head_dim % 2 == 0, "bad text encoder head layout");
        require(convrot_group == 256 && hidden % convrot_group == 0 && ffn % convrot_group == 0,
                "ConvRot needs input widths that are multiples of its group of 256");
        require(std::isfinite(rms_eps) && rms_eps > 0.0f && std::isfinite(rope_theta) && rope_theta > 1.0f,
                "bad text encoder epsilon or rope_theta");
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Scheduler: rectified flow, Euler, eta 0, no guidance. The model's timestep is t = 1 - sigma (t = 1 is clean) and its
// velocity points at the data: x0 = x_t + sigma * v.
// ---------------------------------------------------------------------------------------------------------------------
struct MiniMaxH3Scheduler {
    int nfe = 50;                   // model evaluations; 8 with the turbo LoRA
    float shift_video = 12.0f;
    float shift_audio = 3.0f;

    int steps() const {
        detail::require(nfe >= 1 && nfe < (1 << 20), "the scheduler needs 1 <= nfe < 2^20");
        return nfe + 1;       // grid points, the terminal 0 included
    }
    std::vector<float> video_sigmas() const { return sigma_grid(steps(), shift_video); }
    std::vector<float> audio_sigmas() const { return sigma_grid(steps(), shift_audio); }

    // linspace(1, 0, steps) as torch evaluates it, then shift * s / (1 + (shift - 1) * s), all FP32. Equal neighbours are merged.
    static std::vector<float> sigma_grid(int steps, float shift) {
        detail::require(steps >= 2 && steps <= (1 << 20), "a sigma grid needs at least two points");
        detail::require(std::isfinite(shift) && shift > 0.0f, "the sigma shift must be positive");
        const float step = -1.0f / static_cast<float>(steps - 1);
        std::vector<float> out;
        out.reserve(detail::sz(steps));
        for (int i = 0; i < steps; ++i) {
            const float s = i < steps / 2 ? 1.0f + step * static_cast<float>(i) : 0.0f - step * static_cast<float>(steps - 1 - i);
            const float sigma = shift * s / (1.0f + (shift - 1.0f) * s);
            if (out.empty() || sigma != out.back()) out.push_back(sigma);
        }
        return out;
    }

    static float euler_step(float x_t, float v, float sigma, float sigma_next) {
        const float r = sigma_next / sigma;
        return r * x_t + (1.0f - r) * (x_t + sigma * v);
    }
    static void euler_step(std::span<float> x_t, std::span<const float> v, float sigma, float sigma_next) {
        detail::require(x_t.size() == v.size(), "latent and velocity sizes differ");
        detail::require(sigma > 0.0f && sigma <= 1.0f && sigma_next >= 0.0f && sigma_next < sigma,
                        "an Euler step needs 0 <= sigma_next < sigma <= 1");
        for (size_t i = 0; i < x_t.size(); ++i) x_t[i] = euler_step(x_t[i], v[i], sigma, sigma_next);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// ConvRot: every group of 256 inputs times R = A4 (x) A4 (x) A4 (x) A4 / 16, with A4 the symmetric order-4 Hadamard matrix
// [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], so (A4 x)_i = sum(x) - 2 x_{3-i}. R is its own inverse. in may equal out.
// Rounds at every stage, unlike a dense matmul with R.
// ---------------------------------------------------------------------------------------------------------------------
inline void minimax_h3_fwht4_256_cpu(const float* in, float* out, size_t n) {
    detail::require(n % 256 == 0 && (n == 0 || (in && out)), "the ConvRot input must be whole groups of 256");
    for (size_t g = 0; g < n; g += 256) {
        float x[256];
        std::copy_n(in + g, 256, x);
        for (size_t stride = 1; stride < 256; stride *= 4)
            for (size_t i = 0; i < 256; ++i) {
                if (i / stride % 4 != 0) continue;
                const float a = x[i], b = x[i + stride], c = x[i + 2 * stride], d = x[i + 3 * stride];
                const float s = (a + b) + (c + d);
                x[i] = s - 2.0f * d;
                x[i + stride] = s - 2.0f * c;
                x[i + 2 * stride] = s - 2.0f * b;
                x[i + 3 * stride] = s - 2.0f * a;
            }
        for (size_t i = 0; i < 256; ++i) out[g + i] = x[i] * 0.0625f;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// AdaLN table
// ---------------------------------------------------------------------------------------------------------------------
// Exact for every finite value, subnormals included. Usable in device code.
constexpr float f16_to_f32(uint16_t v) {
    const uint32_t sign = static_cast<uint32_t>(v & 0x8000u) << 16, exp = (v >> 10) & 31u, man = v & 1023u;
    if (exp == 0) {
        const float mag = static_cast<float>(man) * 0x1p-24f;
        return sign ? -mag : mag;
    }
    return std::bit_cast<float>(sign | (exp == 31 ? 0x7F800000u : (exp + 112u) << 23) | man << 13);
}

struct MiniMaxH3TablePos {
    int row = 0;                    // interpolate between row and row + 1
    float frac = 0.0f;
};
inline MiniMaxH3TablePos minimax_h3_table_pos(float t_norm, int table_rows) {
    detail::require(std::isfinite(t_norm) && table_rows >= 2 && table_rows - 1 <= (1 << 24), "bad AdaLN timestep or table");
    const float clamped = std::clamp(t_norm, 0.0f, 1.0f);
    if (clamped >= 1.0f) return {table_rows - 2, 1.0f};
    const float pos = clamped * static_cast<float>(table_rows - 1);
    const int row = std::min(static_cast<int>(pos), table_rows - 2);
    return {row, pos - static_cast<float>(row)};
}

// out = W * lerp(table, t) + b in FP32. Uses fused multiply-adds in a fixed order, as the kernel does, so both agree bit for bit
// whatever the compiler's contraction setting.
inline void minimax_h3_adaln_lerp_cpu(const float* table_1025x8, int table_rows, float t_norm, const float* w_outx8,
                                      const float* b_out, int out_dim, float* out_f32) {
    detail::require(table_1025x8 && w_outx8 && b_out && out_f32 && out_dim > 0, "null AdaLN buffer");
    constexpr size_t kRank = kMiniMaxH3AdalnRank;
    const MiniMaxH3TablePos p = minimax_h3_table_pos(t_norm, table_rows);
    const float* lo = table_1025x8 + detail::sz(p.row) * kRank;
    float c[kRank];
    for (size_t k = 0; k < kRank; ++k) c[k] = p.frac >= 1.0f ? lo[kRank + k] : lo[k] + (lo[kRank + k] - lo[k]) * p.frac;
    for (size_t i = 0; i < detail::sz(out_dim); ++i) {
        float s = 0.0f;
        for (size_t k = 0; k < kRank; ++k) s = std::fma(w_outx8[i * kRank + k], c[k], s);
        out_f32[i] = s + b_out[i];
    }
}

// out [tokens][ffn] = silu(gate) * value from x [tokens][gate ffn ; value ffn]. As in the reference, silu(gate) is a BF16 tensor.
inline void minimax_h3_swiglu_cpu(const uint16_t* x, uint16_t* out, int tokens, int ffn) {
    detail::require(x && out && tokens > 0 && ffn > 0, "bad SwiGLU buffer");
    const size_t F = detail::sz(ffn);
    for (size_t t = 0; t < detail::sz(tokens); ++t)
        for (size_t d = 0; d < F; ++d) {
            const float g = vid::bf16_to_f32(x[t * 2 * F + d]), v = vid::bf16_to_f32(x[t * 2 * F + F + d]);
            out[t * F + d] = vid::f32_to_bf16(vid::round_as<uint16_t>(g / (1.0f + std::exp(-g))) * v);
        }
}

// ---------------------------------------------------------------------------------------------------------------------
// RoPE, one head: every head uses the same angles. `half` pairs (i, i + half) rotate; the channels from 2 * half on do not.
// ---------------------------------------------------------------------------------------------------------------------
struct MiniMaxH3Rope {
    int tokens = 0;
    int half = 0;                   // MiniMaxH3DitConfig::rope_half()
    std::vector<uint16_t> cos, sin; // BF16 [tokens][half]
};

// positions is [tokens][3]: time, height, width.
inline MiniMaxH3Rope build_minimax_h3_rope(const MiniMaxH3DitConfig& c, std::span<const float> positions) {
    c.validate();
    detail::require(!positions.empty() && positions.size() % 3 == 0 && positions.size() / 3 <= (size_t{1} << 24),
                    "RoPE positions must be [tokens][3]");
    const size_t tokens = positions.size() / 3, half = detail::sz(c.rope_half()), n = detail::sz(c.rope_freq_dim);
    std::vector<float> inv_freq(n);
    for (size_t f = 0; f < n; ++f) inv_freq[f] = 1.0f / std::pow(c.rope_theta, static_cast<float>(f) / static_cast<float>(n));
    MiniMaxH3Rope r{static_cast<int>(tokens), static_cast<int>(half), {}, {}};
    r.cos.resize(tokens * half);
    r.sin.resize(tokens * half);
    for (size_t t = 0; t < tokens; ++t)
        for (size_t axis = 0; axis < 3; ++axis)
            for (size_t f = 0; f < n; ++f) {
                const float angle = positions[t * 3 + axis] * inv_freq[f];
                r.cos[t * half + axis * n + f] = vid::f32_to_bf16(std::cos(angle));
                r.sin[t * half + axis * n + f] = vid::f32_to_bf16(std::sin(angle));
            }
    return r;
}

// Copies rows [first, first + count) of a one-head table to the [count][heads][half] layout launch_minimax_h3_rope_partial() reads.
inline void expand_minimax_h3_rope(const std::vector<uint16_t>& table, int half, int heads, size_t first, size_t count, uint16_t* out) {
    const size_t h = detail::sz(half);
    for (size_t t = first; t < first + count; ++t)
        for (int head = 0; head < heads; ++head, out += h) std::copy_n(table.data() + t * h, h, out);
}

inline void check_minimax_h3_rope(const MiniMaxH3DitConfig& c, const MiniMaxH3Rope& r) {
    const size_t elems = detail::sz(std::max(r.tokens, 0)) * detail::sz(c.rope_half());
    detail::require(r.tokens > 0 && r.half == c.rope_half() && r.cos.size() == elems && r.sin.size() == elems,
                    "the RoPE table does not match the config");
}

// Checks the arguments of a partial rotation. Returns the number of vectors, tokens * heads.
inline size_t check_minimax_h3_rope_partial(const uint16_t* x, const uint16_t* cos, const uint16_t* sin, int tokens, int heads, int head_dim,
                                            int half) {
    vid::detail::check_heads(tokens, heads, head_dim);
    detail::require(x && cos && sin, "null RoPE buffer");
    detail::require(half > 0 && int64_t{2} * half <= head_dim, "RoPE rotates more channels than a head has");
    const size_t vectors = detail::sz(tokens) * detail::sz(heads);
    const size_t x_bytes = vid::detail::checked_mul_sz(vectors, detail::sz(head_dim) * 2, "RoPE extent overflow");
    const size_t table_bytes = vectors * detail::sz(half) * 2;         // smaller than x_bytes
    detail::require(!vid::detail::ranges_overlap(x, x_bytes, cos, table_bytes) && !vid::detail::ranges_overlap(x, x_bytes, sin, table_bytes),
                    "RoPE output overlaps its tables");
    return vectors;
}

// Rotates x [tokens][heads][head_dim] in place: (a, b) = (x[i], x[i + half]) becomes (c a - s b, s a + c b) for i < half. The tables
// are [tokens][heads][half].
inline void minimax_h3_rope_partial_cpu(uint16_t* x, const uint16_t* cos, const uint16_t* sin, int tokens, int heads, int head_dim, int half) {
    const size_t vectors = check_minimax_h3_rope_partial(x, cos, sin, tokens, heads, head_dim, half), n = detail::sz(half);
    const auto mul = [](uint16_t p, uint16_t q) { return vid::round_as<uint16_t>(vid::bf16_to_f32(p) * vid::bf16_to_f32(q)); };
    for (size_t v = 0; v < vectors; ++v, x += head_dim, cos += n, sin += n)
        for (size_t i = 0; i < n; ++i) {
            const uint16_t a = x[i], b = x[i + n];
            x[i] = vid::f32_to_bf16(mul(cos[i], a) - mul(sin[i], b));
            x[i + n] = vid::f32_to_bf16(mul(sin[i], a) + mul(cos[i], b));
        }
}

// ---------------------------------------------------------------------------------------------------------------------
// Weights: 10 tensors per block, in the naming of Comfy's pruned BF16 file
// ---------------------------------------------------------------------------------------------------------------------
struct MiniMaxH3Layouts {
    vid::WeightLayout qkv = vid::WeightLayout::RowMajor, out = vid::WeightLayout::RowMajor;
    vid::WeightLayout fc1 = vid::WeightLayout::RowMajor, fc2 = vid::WeightLayout::RowMajor;
};

struct MiniMaxH3BlockWeights {
    const uint16_t* qkv = nullptr;          // BF16 [3 * inner][hidden]: Q, K, V
    const uint16_t* out = nullptr;          // BF16 [hidden][inner]
    const uint16_t* q_norm = nullptr;       // BF16 [head_dim]
    const uint16_t* k_norm = nullptr;       // BF16 [head_dim]
    const uint16_t* norm1 = nullptr;        // BF16 [hidden]
    const uint16_t* norm2 = nullptr;        // BF16 [hidden]
    const uint16_t* fc1 = nullptr;          // BF16 [2 * ffn][hidden]: gate, value
    const uint16_t* fc2 = nullptr;          // BF16 [hidden][ffn]
    const uint16_t* adaln_w = nullptr;      // F16 [6 * modalities * hidden][8]
    const uint16_t* adaln_b = nullptr;      // F16 [6 * modalities * hidden]
    MiniMaxH3Layouts layouts;
};

struct MiniMaxH3BlockTensor {
    std::string name;                       // below "blocks.N."
    int rows, cols;
    bool vector;                            // stored as [cols]
    bool f16;                               // F16; everything else is BF16
    vid::WeightLayout layout;               // on the card
    const uint16_t** slot;

    std::vector<int64_t> shape() const { return vector ? std::vector<int64_t>{cols} : std::vector<int64_t>{rows, cols}; }
    // 2-byte elements on the card, rounded up to 64 bytes.
    uint64_t stored_elems() const { return (uint64_t{vid::weight_elements(layout, rows, cols)} + 31) / 32 * 32; }
};

// `slot` points into w; the layouts are those of w.
inline std::vector<MiniMaxH3BlockTensor> minimax_h3_block_tensors(const MiniMaxH3DitConfig& c, MiniMaxH3BlockWeights& w) {
    c.validate();
    constexpr auto kRows = vid::WeightLayout::RowMajor;
    const int adaln = c.adaln_out_dim();
    return {
        {"attn.qkv_proj.weight", 3 * c.inner, c.hidden, false, false, w.layouts.qkv, &w.qkv},
        {"attn.out_proj.weight", c.hidden, c.inner, false, false, w.layouts.out, &w.out},
        {"attn.q_norm.weight", 1, c.head_dim, true, false, kRows, &w.q_norm},
        {"attn.k_norm.weight", 1, c.head_dim, true, false, kRows, &w.k_norm},
        {"norm1.weight", 1, c.hidden, true, false, kRows, &w.norm1},
        {"norm2.weight", 1, c.hidden, true, false, kRows, &w.norm2},
        {"mlp.fc1.weight", 2 * c.ffn, c.hidden, false, false, w.layouts.fc1, &w.fc1},
        {"mlp.fc2.weight", c.hidden, c.ffn, false, false, w.layouts.fc2, &w.fc2},
        {"adaln_proj.linear.weight", adaln, kMiniMaxH3AdalnRank, false, true, kRows, &w.adaln_w},
        {"adaln_proj.linear.bias", 1, adaln, true, true, kRows, &w.adaln_b},
    };
}

inline constexpr const char* kMiniMaxH3AdalnTableName = "adaln_t_table";       // F32 [1025][8], shared by all blocks

// Full names of one block's tensors, in the order of minimax_h3_block_tensors().
inline std::vector<std::string> minimax_h3_bf16_tensor_names(int block, const std::string& prefix = "") {
    detail::require(block >= 0, "negative block index");
    MiniMaxH3BlockWeights unused;
    std::vector<std::string> out;
    for (const MiniMaxH3BlockTensor& t : minimax_h3_block_tensors({}, unused))
        out.push_back(prefix + "blocks." + std::to_string(block) + "." + t.name);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Inputs and scratch
// ---------------------------------------------------------------------------------------------------------------------
// Consecutive tokens that share one AdaLN row = timestep index * modalities + modality.
struct MiniMaxH3Segment {
    int first = 0, count = 0, row = 0;
};

// Merges a per-token row index (the reference's adaln_indices) into segments.
inline std::vector<MiniMaxH3Segment> minimax_h3_segments(std::span<const int> token_rows) {
    detail::require(token_rows.size() <= (size_t{1} << 24), "too many tokens");
    std::vector<MiniMaxH3Segment> out;
    for (size_t i = 0; i < token_rows.size(); ++i) {
        if (out.empty() || out.back().row != token_rows[i]) out.push_back({static_cast<int>(i), 0, token_rows[i]});
        ++out.back().count;
    }
    return out;
}

// x lives on the host for the CPU reference and on the card for the runner; everything else is host memory.
struct MiniMaxH3BlockInputs {
    int tokens = 0;
    uint16_t* x = nullptr;                          // BF16 [tokens][hidden], updated in place
    std::span<const float> timesteps;               // distinct values of t = 1 - sigma, in [0, 1]
    std::span<const MiniMaxH3Segment> segments;     // cover the tokens in order
};

struct MiniMaxH3Limits {
    int tokens = 0;
    int timesteps = 4;
    int gemm_rows = 0;              // tokens per pass of the QKV projection and of the MLP; 0 = all in one pass
};

struct MiniMaxH3Scratch {
    uint16_t *modulation = nullptr, *norm = nullptr, *wide = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
    uint16_t *attn = nullptr, *ff = nullptr;
    int gemm_rows = 0;
};

// Calls fn(slot, elements) for every buffer of `s`. wide holds the output of the QKV projection and later of fc1.
template <class Fn>
void plan_minimax_h3_scratch(const MiniMaxH3DitConfig& c, const MiniMaxH3Limits& m, MiniMaxH3Scratch& s, Fn&& fn) {
    c.validate();
    detail::require(m.tokens > 0 && m.tokens <= (1 << 20) && m.timesteps > 0 && m.timesteps <= 1024 && m.gemm_rows >= 0,
                    "limits are out of range");
    // q_norm sees one vector per token and head, counted in an int.
    detail::require(int64_t{m.tokens} * c.heads <= std::numeric_limits<int>::max() - 1024, "too many tokens for this many heads");
    s.gemm_rows = m.gemm_rows == 0 ? m.tokens : std::min(m.gemm_rows, m.tokens);
    using detail::sz;
    const size_t tokens = sz(m.tokens), rows = sz(s.gemm_rows), inner = tokens * sz(c.inner);
    fn(s.modulation, sz(m.timesteps) * sz(c.adaln_out_dim()));
    fn(s.norm, tokens * sz(c.hidden));
    fn(s.wide, rows * std::max(3 * sz(c.inner), 2 * sz(c.ffn)));
    fn(s.q, inner);
    fn(s.k, inner);
    fn(s.v, inner);
    fn(s.attn, inner);
    fn(s.ff, rows * sz(c.ffn));
}

inline void check_minimax_h3_inputs(const MiniMaxH3DitConfig& c, const MiniMaxH3BlockInputs& in) {
    using detail::require;
    require(in.tokens > 0 && in.x, "missing tokens");
    require(!in.timesteps.empty() && in.timesteps.size() <= 1024, "bad timestep count");
    for (const float t : in.timesteps) require(t >= 0.0f && t <= 1.0f, "timesteps are 1 - sigma, in [0, 1]");
    int64_t next = 0;
    for (const MiniMaxH3Segment& g : in.segments) {
        require(g.count > 0 && g.first == next, "segments must cover the tokens in order");
        require(g.row >= 0 && g.row < static_cast<int64_t>(in.timesteps.size()) * c.modalities, "segment row is out of range");
        next += g.count;
    }
    require(next == in.tokens, "segments must cover every token");
}

// ---------------------------------------------------------------------------------------------------------------------
// The block. The CPU reference and the card execute exactly this sequence. cos and sin are [tokens][heads][rope_half()]. Every
// projection is followed by an elementwise op, which the Level Zero paths rely on.
// ---------------------------------------------------------------------------------------------------------------------
// s.norm <- attention(s.norm). The token refiner has no RoPE: null tables.
template <class Ops>
void run_minimax_h3_attention(Ops& ops, const MiniMaxH3DitConfig& c, const MiniMaxH3BlockWeights& w, int M, const uint16_t* cos,
                              const uint16_t* sin, const MiniMaxH3Scratch& s) {
    using detail::sz;
    const size_t d = sz(c.hidden), inner = sz(c.inner);
    for (int first = 0; first < M; first += s.gemm_rows) {
        const int rows = std::min(s.gemm_rows, M - first);
        ops.gemm(s.norm + sz(first) * d, {w.qkv, w.layouts.qkv}, nullptr, s.wide, rows, 3 * c.inner, c.hidden);
        ops.split_qkv(s.wide, s.q + sz(first) * inner, s.k + sz(first) * inner, s.v + sz(first) * inner, rows, c.inner);
    }
    ops.rms_norm(s.q, w.q_norm, s.q, M * c.heads, c.head_dim, c.qk_norm_eps);
    ops.rms_norm(s.k, w.k_norm, s.k, M * c.heads, c.head_dim, c.qk_norm_eps);
    if (cos)
        for (uint16_t* x : {s.q, s.k}) ops.rope(x, cos, sin, M, c.heads, c.head_dim, c.rope_half());
    ops.attention(s.q, s.k, s.v, s.attn, M, c.heads, c.head_dim);
    ops.gemm(s.attn, {w.out, w.layouts.out}, nullptr, s.norm, M, c.hidden, c.inner);
}

// s.norm <- mlp(s.norm)
template <class Ops>
void run_minimax_h3_mlp(Ops& ops, const MiniMaxH3DitConfig& c, const MiniMaxH3BlockWeights& w, int M, const MiniMaxH3Scratch& s) {
    for (int first = 0; first < M; first += s.gemm_rows) {
        const int rows = std::min(s.gemm_rows, M - first);
        uint16_t* x = s.norm + detail::sz(first) * detail::sz(c.hidden);
        ops.gemm(x, {w.fc1, w.layouts.fc1}, nullptr, s.wide, rows, 2 * c.ffn, c.hidden);
        ops.swiglu(s.wide, s.ff, rows, c.ffn);
        ops.gemm(s.ff, {w.fc2, w.layouts.fc2}, nullptr, x, rows, c.hidden, c.ffn);
    }
}

template <class Ops>
void run_minimax_h3_block(Ops& ops, const MiniMaxH3DitConfig& c, const MiniMaxH3BlockWeights& w, const MiniMaxH3BlockInputs& in,
                          const float* t_table, const uint16_t* cos, const uint16_t* sin, const MiniMaxH3Scratch& s) {
    using detail::sz;
    const int M = in.tokens, D = c.hidden;
    const size_t d = sz(D);
    for (size_t i = 0; i < in.timesteps.size(); ++i)
        ops.adaln_proj(t_table, c.adaln_table_rows, in.timesteps[i], w.adaln_w, w.adaln_b, c.adaln_out_dim(),
                       s.modulation + i * sz(c.adaln_out_dim()));

    const auto param = [&](const MiniMaxH3Segment& g, int p) {
        return vid::FrameParam{s.modulation + sz(g.row * kMiniMaxH3AdalnParams + p) * d, nullptr, d, 1, g.count};
    };
    // Parameters first, first + 1 and first + 2 are shift, scale and gate.
    const auto normalize = [&](const uint16_t* weight, int first) {
        ops.rms_norm(in.x, weight, s.norm, M, D, c.norm_eps);
        for (const MiniMaxH3Segment& g : in.segments) ops.modulate(s.norm + sz(g.first) * d, param(g, first + 1), param(g, first), g.count, D);
    };
    const auto residual = [&](int first) {
        for (const MiniMaxH3Segment& g : in.segments)
            ops.residual(in.x + sz(g.first) * d, s.norm + sz(g.first) * d, param(g, first + 2), g.count, D, c.round_residual_product);
    };

    normalize(w.norm1, 0);
    run_minimax_h3_attention(ops, c, w, M, cos, sin, s);
    residual(0);
    normalize(w.norm2, 3);
    run_minimax_h3_mlp(ops, c, w, M, s);
    residual(3);
}

struct MiniMaxH3CpuOps {
    void adaln_proj(const float* table, int table_rows, float t, const uint16_t* w, const uint16_t* b, int out_dim, uint16_t* out) {
        detail::require(table && w && b && out && out_dim > 0, "null AdaLN buffer");
        const size_t n = detail::sz(out_dim);
        std::vector<float> wf(n * kMiniMaxH3AdalnRank), bf(n), of(n);
        std::transform(w, w + wf.size(), wf.begin(), f16_to_f32);
        std::transform(b, b + n, bf.begin(), f16_to_f32);
        minimax_h3_adaln_lerp_cpu(table, table_rows, t, wf.data(), bf.data(), out_dim, of.data());
        std::transform(of.begin(), of.end(), out, vid::f32_to_bf16);
    }
    void gemm(const uint16_t* a, vid::Bf16Weights w, const uint16_t* bias, uint16_t* out, int m, int n, int k) {
        vid::cpu_bf16_gemm(a, w, bias, out, m, n, k);
    }
    void split_qkv(const uint16_t* qkv, uint16_t* q, uint16_t* k, uint16_t* v, int tokens, int inner) {
        const size_t n = detail::sz(inner);
        for (size_t t = 0; t < detail::sz(tokens); ++t, qkv += 3 * n) {
            std::copy_n(qkv, n, q + t * n);
            std::copy_n(qkv + n, n, k + t * n);
            std::copy_n(qkv + 2 * n, n, v + t * n);
        }
    }
    void rms_norm(const uint16_t* x, const uint16_t* weight, uint16_t* out, int tokens, int dim, float eps) {
        vid::cpu_rms_norm(x, weight, out, tokens, dim, eps);
    }
    void modulate(uint16_t* x, const vid::FrameParam& scale, const vid::FrameParam& shift, int tokens, int dim) {
        vid::cpu_adaln_rms_modulate(x, x, scale, shift, tokens, dim, 1e-6f, false);
    }
    void residual(uint16_t* x, const uint16_t* y, const vid::FrameParam& gate, int tokens, int dim, bool round_product) {
        vid::cpu_gated_residual_add(x, y, gate, tokens, dim, round_product);
    }
    void rope(uint16_t* x, const uint16_t* cos, const uint16_t* sin, int tokens, int heads, int head_dim, int half) {
        minimax_h3_rope_partial_cpu(x, cos, sin, tokens, heads, head_dim, half);
    }
    void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int tokens, int heads, int head_dim) {
        vid::cpu_bidir_attn(q, k, v, nullptr, out, tokens, tokens, heads, head_dim);
    }
    void swiglu(const uint16_t* x, uint16_t* out, int tokens, int ffn) { minimax_h3_swiglu_cpu(x, out, tokens, ffn); }
};

// Device-timestamp profiling snapshots (plain PODs; populated only when B70_PROF=1, never retained event vectors).
struct MinimaxH3DitDevProf {
    uint64_t steps = 0;                             // complete denoiser job steps (duet jobs included, 2 per schedule step)
    uint64_t incomplete_steps = 0;                  // count of missing constituent device timestamps observed
    double dev_ms_total = 0.0;                      // sum over complete job steps of full-step wall-aligned device span
    double embed_ms = 0.0, hop_ms = 0.0, blocks_ms = 0.0, final_layer_ms = 0.0; // summed device spans over complete jobs
};

struct MinimaxH3VideoVaeDevProf {
    uint64_t decodes = 0, tile_calls = 0;
    double dev_ms_total = 0.0;                      // card-0 queue device span summed across VAE decode calls
    double upload_pack_ms = 0.0, blocks_ms = 0.0, norm_out_proj_download_ms = 0.0; // tile stage device spans summed across cards/tiles
};

struct MinimaxH3AudioVaeDevProf {
    uint64_t decodes = 0;
    double dev_ms_total = 0.0;                      // strictly separate from video VAE and TE
};

// Cross-TU profiling accumulators (defined in minimax_h3_dit_tu.cpp so standalone DiT tests link cleanly; no env reads here).
bool minimax_h3_dit_dev_prof_enabled() noexcept;               // cached B70_PROF gate (1/true/yes/on, default false)
void minimax_h3_dit_dev_prof_add_stage(int kind, double ms);   // kinds: 0=embed, 1=hop, 2=blocks, 3=final_layer
void minimax_h3_dit_dev_prof_add_step(double span_ms, uint64_t jobs, bool complete); // full-step span + job step count
void minimax_h3_dit_dev_prof_note_incomplete();               // record one missing constituent device timestamp
MinimaxH3DitDevProf minimax_h3_dit_dev_prof_snapshot();
void minimax_h3_video_vae_dev_prof_add_tile_stage(int kind, double ms); // kinds: 0=upload_pack, 1=blocks, 2=norm_out_proj_download
void minimax_h3_video_vae_dev_prof_add_total(double ms);
MinimaxH3VideoVaeDevProf minimax_h3_video_vae_dev_prof_snapshot();
void minimax_h3_audio_vae_dev_prof_add(double ms);
MinimaxH3AudioVaeDevProf minimax_h3_audio_vae_dev_prof_snapshot();
double minimax_h3_te_dev_prof_snapshot_ms();

// Plain loops, for small configs. Updates in.x. t_table is FP32 [adaln_table_rows][8].
inline void run_minimax_h3_block_cpu_ref(const MiniMaxH3DitConfig& c, const MiniMaxH3BlockWeights& w, const MiniMaxH3BlockInputs& in,
                                         const float* t_table, const MiniMaxH3Rope& rope, int gemm_rows = 0) {
    c.validate();
    check_minimax_h3_inputs(c, in);
    check_minimax_h3_rope(c, rope);
    detail::require(t_table && w.qkv && w.out && w.q_norm && w.k_norm && w.norm1 && w.norm2 && w.fc1 && w.fc2 && w.adaln_w && w.adaln_b,
                    "null MiniMax-H3 block weight or timestep table");
    detail::require(rope.tokens == in.tokens, "the RoPE table is for another token count");
    std::vector<std::vector<uint16_t>> memory;
    const auto take = [&](uint16_t*& slot, size_t elems) { slot = memory.emplace_back(elems).data(); };
    MiniMaxH3Scratch s;
    plan_minimax_h3_scratch(c, {in.tokens, static_cast<int>(in.timesteps.size()), gemm_rows}, s, take);
    uint16_t *cos = nullptr, *sin = nullptr;
    const size_t tokens = detail::sz(in.tokens), row = detail::sz(c.heads) * detail::sz(rope.half);
    take(cos, tokens * row);
    take(sin, tokens * row);
    expand_minimax_h3_rope(rope.cos, rope.half, c.heads, 0, tokens, cos);
    expand_minimax_h3_rope(rope.sin, rope.half, c.heads, 0, tokens, sin);
    MiniMaxH3CpuOps ops;
    run_minimax_h3_block(ops, c, w, in, t_table, cos, sin, s);
}

} // namespace b70::minimax_h3
