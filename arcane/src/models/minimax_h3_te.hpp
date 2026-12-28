#pragma once
// models/minimax_h3_te.hpp — MiniMax-H3 Qwen3-VL 32B INT8 ConvRot text encoder (Track B, Wave-59).
//
// Self-contained with respect to the DiT lane: includes only xe2_video_ops.hpp and ltx25_loader.hpp and never reads
// minimax_h3_types.hpp. Zero environment reads. With B70_SHARED_HOST_ONLY only the host configuration checks, FWHT-4,
// INT8 dequant and CPU reference are compiled; all GPU kernels and runner declarations live behind #ifndef.
//
// ConvRot Linear contract (pinned in experiments/minimax-h3-b70/scripts/test_convrot_linear.py and the checkpoint's
// comfy_quant = {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}):
//   stored Q [N, K] int8 with per-output-row scale s[N]: W' ~= Q * s = W @ R_256 (block-diagonal over 256 input columns).
//   Runtime: x_rot = BF16(x_block @ R_256) with R_256 = A4^(x4) / 16, A4[i][j] = (i + j == 3) ? -1 : 1 (symmetric,
//   orthogonal at scale 1/2: (A4/2)(A4/2)^T = I), then y = BF16(x_rot @ W_deq^T), W_deq = BF16(Q[n] * s[n]). Because
//   R_256 is symmetric and orthogonal, (x R_256)(W' R_256^T? no: W R_256)^T = (x R_256) R_256^T W^T = x W^T.
// The model's output is the UNNORMALIZED BF16 hidden state [T, hidden] after the last layer (no final norm, no lm_head;
// visual.* tensors are never read).

#include "ltx25_loader.hpp"
#include "xe2_video_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::minimax_h3 {

namespace h3_vid_ops = b70::kernels::video;

inline constexpr int kTeConvRotGroup = 256;
inline constexpr size_t kTeUploadChunk = size_t{16} << 20;                          // <= 16 MiB pread/upload chunks
inline constexpr size_t kTeMaxDequantElements = size_t{25600} * size_t{5120};      // 131,072,000 elems = 262,144,000 B (<= 262 MiB cap)
inline constexpr size_t kTeMaxDequantBytes = kTeMaxDequantElements * sizeof(uint16_t);

// ---------------------------------------------------------------------------------------------------------------------
// Config and checked sizing (host-only, pure C++)
// ---------------------------------------------------------------------------------------------------------------------
struct minimax_h3_te_config {
    int layers = 50;
    int hidden = 5120;
    int heads = 64;
    int kv_heads = 8;
    int head_dim = 128;
    int ffn = 25600;
    int vocab = 151936;
    int convrot_group = kTeConvRotGroup;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;

    bool operator==(const minimax_h3_te_config&) const = default;
};

namespace detail {

inline uint64_t te_checked_mul(uint64_t a, uint64_t b) {
    uint64_t r = 0;
    if (__builtin_mul_overflow(a, b, &r)) throw std::overflow_error("minimax_h3 TE: size multiplication overflows");
    return r;
}
inline uint64_t te_checked_add(uint64_t a, uint64_t b) {
    uint64_t r = 0;
    if (__builtin_add_overflow(a, b, &r)) throw std::overflow_error("minimax_h3 TE: size addition overflows");
    return r;
}

struct TeLinearShape {
    int n = 0;
    int k = 0;
};

inline std::array<TeLinearShape, 7> te_linear_shapes(const minimax_h3_te_config& c) {
    const int q_dim = c.heads * c.head_dim;
    const int kv_dim = c.kv_heads * c.head_dim;
    return {TeLinearShape{q_dim, c.hidden}, TeLinearShape{kv_dim, c.hidden}, TeLinearShape{kv_dim, c.hidden},
            TeLinearShape{c.hidden, q_dim}, TeLinearShape{c.ffn, c.hidden}, TeLinearShape{c.ffn, c.hidden},
            TeLinearShape{c.hidden, c.ffn}};
}

} // namespace detail

// Throws std::invalid_argument on any shape, group, epsilon or VRAM transient-cap violation.
inline void validate_minimax_h3_te_config(const minimax_h3_te_config& c) {
    const auto bad = [](const char* m) { throw std::invalid_argument(std::string("minimax_h3 TE config: ") + m); };
    if (c.layers < 1 || c.layers > 256) bad("layers must be in [1, 256]");
    if (c.convrot_group != kTeConvRotGroup) bad("convrot_group must be 256");
    if (c.hidden < kTeConvRotGroup || c.hidden % kTeConvRotGroup != 0) bad("hidden must be a positive multiple of 256");
    if (c.head_dim != 128) bad("head_dim must be 128 (CausalGqaAttn128Kernel and Qwen3-VL q/k norm)");
    if (c.heads < 1 || c.heads > 4096) bad("heads must be in [1, 4096]");
    if (c.kv_heads < 1 || c.kv_heads > c.heads || c.heads % c.kv_heads != 0) bad("kv_heads must divide heads and be positive");
    const int64_t q_dim = int64_t(c.heads) * int64_t(c.head_dim);
    if (q_dim % kTeConvRotGroup != 0) bad("heads * head_dim must be a multiple of 256 for the o_proj ConvRot input");
    if (c.ffn < kTeConvRotGroup || c.ffn % kTeConvRotGroup != 0) bad("ffn must be a positive multiple of 256");
    if (c.vocab < 1 || int64_t(c.vocab) > (int64_t{1} << 28)) bad("vocab out of range");
    if (!std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f || c.rms_eps > 1.0f) bad("rms_eps must be finite in (0, 1]");
    if (!std::isfinite(c.rope_theta) || c.rope_theta <= 1.0f || c.rope_theta > 1e12f) bad("rope_theta must be finite and in (1, 1e12]");
    for (const auto s : detail::te_linear_shapes(c)) {
        const uint64_t elems = detail::te_checked_mul(static_cast<uint64_t>(s.n), static_cast<uint64_t>(s.k));
        if (elems > kTeMaxDequantElements) bad("a Linear weight exceeds the 25600x5120 transient dequant BF16 buffer");
    }
}

inline bool check_minimax_h3_te_config(const minimax_h3_te_config& c) noexcept {
    try {
        validate_minimax_h3_te_config(c);
        return true;
    } catch (...) {
        return false;
    }
}

// Exact byte plan of all persistent and transient device allocations made by MiniMaxH3TextEncoder.
struct minimax_h3_te_vram_plan {
    uint64_t embed_bytes = 0;
    uint64_t layer_i8_bytes = 0;       // all layers, one packed I8 slab per layer
    uint64_t layer_scale_bytes = 0;    // all layers, packed F32 scales per layer
    uint64_t layer_norm_bytes = 0;     // all layers, packed BF16 norm vectors per layer
    uint64_t dequant_bytes = 0;        // one reusable BF16 transient weight buffer
    uint64_t activations_bytes = 0;    // all activation, RoPE table and token-id buffers for max_tokens
    uint64_t context_slab_bytes = uint64_t{256} << 20;

    uint64_t weights_bytes() const { return embed_bytes + layer_i8_bytes + layer_scale_bytes + layer_norm_bytes; }
    uint64_t total_bytes() const {
        uint64_t t = weights_bytes();
        t += dequant_bytes + activations_bytes + context_slab_bytes;
        return t;
    }
};

inline minimax_h3_te_vram_plan minimax_h3_te_plan_vram(const minimax_h3_te_config& c, int max_tokens) {
    validate_minimax_h3_te_config(c);
    if (max_tokens < 1 || max_tokens > 65536)
        throw std::invalid_argument("minimax_h3 TE: max_tokens must be in [1, 65536]");
    using detail::te_checked_add;
    using detail::te_checked_mul;
    minimax_h3_te_vram_plan p;
    p.embed_bytes = te_checked_mul(te_checked_mul(c.vocab, c.hidden), sizeof(uint16_t));
    const auto shapes = detail::te_linear_shapes(c);
    uint64_t one_i8 = 0, one_sc = 0, max_lin_elems = 0;
    for (const auto s : shapes) {
        const uint64_t elems = te_checked_mul(static_cast<uint64_t>(s.n), static_cast<uint64_t>(s.k));
        one_i8 = te_checked_add(one_i8, elems);
        one_sc = te_checked_add(one_sc, static_cast<uint64_t>(s.n));
        max_lin_elems = std::max<uint64_t>(max_lin_elems, elems);
    }
    p.layer_i8_bytes = te_checked_mul(one_i8, static_cast<uint64_t>(c.layers));
    p.layer_scale_bytes = te_checked_mul(te_checked_mul(one_sc, sizeof(float)), static_cast<uint64_t>(c.layers));
    const uint64_t norms_per_layer = 2 * uint64_t(c.hidden) + 2 * uint64_t(c.head_dim);
    p.layer_norm_bytes = te_checked_mul(te_checked_mul(norms_per_layer, sizeof(uint16_t)), static_cast<uint64_t>(c.layers));
    p.dequant_bytes = te_checked_mul(max_lin_elems, sizeof(uint16_t));

    const uint64_t t = static_cast<uint64_t>(max_tokens);
    const uint64_t hidden = static_cast<uint64_t>(c.hidden), q_dim = static_cast<uint64_t>(c.heads * c.head_dim);
    const uint64_t kv_dim = static_cast<uint64_t>(c.kv_heads * c.head_dim), ffn = static_cast<uint64_t>(c.ffn);
    uint64_t act_u16 = 0;
    act_u16 = te_checked_add(act_u16, te_checked_mul(t, te_checked_mul(4, hidden)));           // x, h_norm, h_rot, proj_out
    act_u16 = te_checked_add(act_u16, te_checked_mul(t, te_checked_mul(3, q_dim)));            // q_buf, attn_out, attn_rot
    act_u16 = te_checked_add(act_u16, te_checked_mul(t, te_checked_mul(2, kv_dim)));           // k_buf, v_buf
    act_u16 = te_checked_add(act_u16, te_checked_mul(t, te_checked_mul(4, ffn)));              // gate, up, swiglu, swiglu_rot
    const uint64_t rope_elems = te_checked_add(te_checked_mul(t, te_checked_mul(c.heads, c.head_dim / 2)),
                                              te_checked_mul(t, te_checked_mul(c.kv_heads, c.head_dim / 2)));
    p.activations_bytes = te_checked_mul(act_u16, sizeof(uint16_t)) +
                         te_checked_mul(te_checked_mul(2, rope_elems), sizeof(float)) + te_checked_mul(t, sizeof(int64_t));
    (void)te_checked_add(p.activations_bytes, p.dequant_bytes);
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU FWHT-4 and INT8 dequant (available in B70_SHARED_HOST_ONLY builds)
// ---------------------------------------------------------------------------------------------------------------------
namespace detail {

// One 256-element block of R_256 = A4^(x4)/16, A4[i][j] = (i+j==3 ? -1 : +1), evaluated by 4 Kronecker butterfly stages.
// Every stage uses y_i = s - 2*x_partner where s is the sum of the 4 inputs of that stage's 4-subgroup. FP32 throughout;
// the factor 1/16 is applied once at the end (scaling by a power of two is exact in FP32).
inline void fwht4_256_block_f32(const float* in, float* out) {
    float buf[512];
    for (int i = 0; i < 256; ++i) buf[i] = in[i];
    int cur = 0;
    int step = 1;
    for (int stage = 0; stage < 4; ++stage, step *= 4) {
        const int nxt = 1 - cur;
        const int block = 4 * step;
        for (int idx = 0; idx < 256; ++idx) {
            const int base = (idx / block) * block;
            const int inner = idx % step;
            const int sub = (idx / step) % 4;
            const float* src = buf + cur * 256;
            float s = 0.0f;
            for (int j = 0; j < 4; ++j) s += src[base + j * step + inner];
            const float partner = src[base + (3 - sub) * step + inner];
            buf[nxt * 256 + idx] = s - 2.0f * partner;
        }
        cur = nxt;
    }
    for (int i = 0; i < 256; ++i) out[i] = buf[cur * 256 + i] * 0.0625f;
}

} // namespace detail

// FP32 -> FP32 rotation of `blocks` blocks of 256 contiguous values. Supports exact in-place (in == out); partial overlap is forbidden.
inline void fwht4_256_cpu(const float* in, float* out, size_t blocks) {
    if (!in || !out) throw std::invalid_argument("fwht4_256_cpu: null buffer");
    if (blocks > (size_t{1} << 40) / 256) throw std::overflow_error("fwht4_256_cpu: block count overflow");
    if (in == out) {
        for (size_t b = 0; b < blocks; ++b) {
            float tmp[256];
            detail::fwht4_256_block_f32(in + b * 256, tmp);
            std::copy(tmp, tmp + 256, out + b * 256);
        }
        return;
    }
    for (size_t b = 0; b < blocks; ++b) detail::fwht4_256_block_f32(in + b * 256, out + b * 256);
}

// BF16 -> BF16 rotation (matches Fwht4Stage256Kernel: FP32 butterfly, BF16 store).
inline void fwht4_256_bf16_cpu(const uint16_t* in, uint16_t* out, size_t elements) {
    if (!in || !out) throw std::invalid_argument("fwht4_256_bf16_cpu: null buffer");
    if (elements == 0 || elements % kTeConvRotGroup != 0)
        throw std::invalid_argument("fwht4_256_bf16_cpu: element count must be a positive multiple of 256");
    const size_t blocks = elements / kTeConvRotGroup;
    std::vector<float> a(256), y(256);
    for (size_t b = 0; b < blocks; ++b) {
        for (int i = 0; i < 256; ++i) a[i] = h3_vid_ops::bf16_to_f32(in[b * 256 + i]);
        detail::fwht4_256_block_f32(a.data(), y.data());
        for (int i = 0; i < 256; ++i) out[b * 256 + i] = h3_vid_ops::f32_to_bf16(y[i]);
    }
}

// W_deq[n, k] = BF16(float(q[n, k]) * scale[n]) in [rows][cols] row-major BF16. `scale` is per output row ([rows, 1]).
inline std::vector<uint16_t> te_dequant_i8_cpu(const int8_t* q, const float* scale, size_t rows, size_t cols) {
    if (!q || !scale) throw std::invalid_argument("te_dequant_i8_cpu: null buffer");
    if (rows == 0 || cols == 0 || rows > std::numeric_limits<size_t>::max() / cols)
        throw std::invalid_argument("te_dequant_i8_cpu: invalid matrix dimensions");
    const size_t total = rows * cols;
    std::vector<uint16_t> out(total);
    for (size_t r = 0; r < rows; ++r) {
        const float s = scale[r];
        if (!std::isfinite(s) || s < 0.0f) throw std::invalid_argument("te_dequant_i8_cpu: scale must be finite and non-negative");
        for (size_t k = 0; k < cols; ++k)
            out[r * cols + k] = h3_vid_ops::f32_to_bf16(static_cast<float>(q[r * cols + k]) * s);
    }
    return out;
}

struct TeInt8Linear {
    int out_features = 0;
    int in_features = 0;
    std::vector<int8_t> weight;    // [out_features][in_features]
    std::vector<float> scale;      // [out_features] (checkpoint tensor is [out_features, 1])

    size_t numel() const { return static_cast<size_t>(out_features) * static_cast<size_t>(in_features); }
};

struct TeLayerWeights {
    std::vector<uint16_t> input_layernorm;           // [hidden] BF16 bits
    std::vector<uint16_t> post_attention_layernorm;  // [hidden] BF16 bits
    std::vector<uint16_t> q_norm, k_norm;            // [head_dim] BF16 bits
    TeInt8Linear q_proj, k_proj, v_proj, o_proj;
    TeInt8Linear gate_proj, up_proj, down_proj;
};

struct minimax_h3_te_weights {
    std::vector<uint16_t> embed_tokens;              // [vocab][hidden] BF16 bits
    std::vector<TeLayerWeights> layers;
};

namespace detail {

inline void check_te_linear(const TeInt8Linear& l, int n, int k, const char* what) {
    if (l.out_features != n || l.in_features != k || l.weight.size() != static_cast<size_t>(n) * static_cast<size_t>(k) ||
        l.scale.size() != static_cast<size_t>(n))
        throw std::invalid_argument(std::string("minimax_h3 TE weights: bad shape for ") + what);
}

inline void build_te_rope_tables(const minimax_h3_te_config& c, int tokens, std::vector<float>& cos_q,
                                 std::vector<float>& sin_q, std::vector<float>& cos_k, std::vector<float>& sin_k) {
    const int half = c.head_dim / 2;
    std::vector<float> base_cos(static_cast<size_t>(tokens) * half), base_sin(static_cast<size_t>(tokens) * half);
    for (int t = 0; t < tokens; ++t)
        for (int i = 0; i < half; ++i) {
            const double inv_freq = std::pow(static_cast<double>(c.rope_theta), -2.0 * double(i) / double(c.head_dim));
            const double angle = double(t) * inv_freq;
            base_cos[static_cast<size_t>(t) * half + i] = static_cast<float>(std::cos(angle));
            base_sin[static_cast<size_t>(t) * half + i] = static_cast<float>(std::sin(angle));
        }
    cos_q.resize(static_cast<size_t>(tokens) * c.heads * half);
    sin_q.resize(static_cast<size_t>(tokens) * c.heads * half);
    cos_k.resize(static_cast<size_t>(tokens) * c.kv_heads * half);
    sin_k.resize(static_cast<size_t>(tokens) * c.kv_heads * half);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < c.heads; ++h) {
            const size_t dst = (static_cast<size_t>(t) * c.heads + h) * half, src = static_cast<size_t>(t) * half;
            std::copy_n(base_cos.begin() + src, half, cos_q.begin() + dst);
            std::copy_n(base_sin.begin() + src, half, sin_q.begin() + dst);
        }
        for (int h = 0; h < c.kv_heads; ++h) {
            const size_t dst = (static_cast<size_t>(t) * c.kv_heads + h) * half, src = static_cast<size_t>(t) * half;
            std::copy_n(base_cos.begin() + src, half, cos_k.begin() + dst);
            std::copy_n(base_sin.begin() + src, half, sin_k.begin() + dst);
        }
    }
}

} // namespace detail

// Fail-closed validation of all weight shapes and finiteness of scales/norms for a given config.
inline void validate_minimax_h3_te_weights(const minimax_h3_te_config& c, const minimax_h3_te_weights& w) {
    validate_minimax_h3_te_config(c);
    const size_t hidden = static_cast<size_t>(c.hidden);
    if (w.embed_tokens.size() != hidden * static_cast<size_t>(c.vocab))
        throw std::invalid_argument("minimax_h3 TE weights: embed_tokens size mismatch");
    if (w.layers.size() != static_cast<size_t>(c.layers))
        throw std::invalid_argument("minimax_h3 TE weights: layer count mismatch");
    const int q_dim = c.heads * c.head_dim, kv_dim = c.kv_heads * c.head_dim;
    for (size_t li = 0; li < w.layers.size(); ++li) {
        const TeLayerWeights& l = w.layers[li];
        if (l.input_layernorm.size() != hidden || l.post_attention_layernorm.size() != hidden ||
            l.q_norm.size() != static_cast<size_t>(c.head_dim) || l.k_norm.size() != static_cast<size_t>(c.head_dim))
            throw std::invalid_argument("minimax_h3 TE weights: norm vector size mismatch");
        detail::check_te_linear(l.q_proj, q_dim, c.hidden, "q_proj");
        detail::check_te_linear(l.k_proj, kv_dim, c.hidden, "k_proj");
        detail::check_te_linear(l.v_proj, kv_dim, c.hidden, "v_proj");
        detail::check_te_linear(l.o_proj, c.hidden, q_dim, "o_proj");
        detail::check_te_linear(l.gate_proj, c.ffn, c.hidden, "gate_proj");
        detail::check_te_linear(l.up_proj, c.ffn, c.hidden, "up_proj");
        detail::check_te_linear(l.down_proj, c.hidden, c.ffn, "down_proj");
        const TeInt8Linear* lins[7] = {&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.gate_proj, &l.up_proj, &l.down_proj};
        for (const TeInt8Linear* lin : lins)
            for (float s : lin->scale)
                if (!std::isfinite(s) || s < 0.0f) throw std::invalid_argument("minimax_h3 TE weights: non-finite or negative scale");
    }
}

// Deterministic synthetic INT8 ConvRot weights (seeded local PRNG; no environment or global RNG state). Comfy-side
// quantize: rotate the unrotated W by R_256 in blocks of 256, take abs-max/127 per row as scale, round to int8. Then the
// ConvRot runtime mathematically recovers W (up to int8 and BF16 rounding), which is checked by the CPU reference.
inline minimax_h3_te_weights make_synthetic_minimax_h3_te_weights(const minimax_h3_te_config& c, uint64_t seed) {
    validate_minimax_h3_te_config(c);
    uint64_t state = seed ^ 0x9e3779b97f4a7c15ULL;
    if (state == 0) state = 1;
    auto next_u32 = [&]() -> uint32_t {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return static_cast<uint32_t>((state * 2685821657736338717ULL) >> 32);
    };
    auto unit_f = [&]() -> float { return (static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; };

    minimax_h3_te_weights out;
    out.embed_tokens.resize(static_cast<size_t>(c.vocab) * c.hidden);
    for (uint16_t& v : out.embed_tokens) v = h3_vid_ops::f32_to_bf16(unit_f() * 0.5f);

    const auto shapes = detail::te_linear_shapes(c);
    std::vector<float> wrot(kTeConvRotGroup), wrot_out(kTeConvRotGroup);
    auto fill_linear = [&](TeInt8Linear& l, const detail::TeLinearShape& s) {
        l.out_features = s.n;
        l.in_features = s.k;
        const size_t total = static_cast<size_t>(s.n) * s.k;
        l.weight.resize(total);
        l.scale.resize(static_cast<size_t>(s.n));
        std::vector<float> orig(total);
        for (float& v : orig) v = unit_f() * (1.0f / std::sqrt(static_cast<float>(s.k)));
        // Rotate W along input axis in 256-groups to form Comfy's stored W' = W @ R_256, then int8 quantize per row.
        // R_256 is symmetric, so the row-vector product x @ R_256 and butterfly result are identical.
        std::vector<float> wr(total);
        for (int n = 0; n < s.n; ++n)
            for (int g = 0; g < s.k / kTeConvRotGroup; ++g) {
                const size_t off = static_cast<size_t>(n) * s.k + static_cast<size_t>(g) * kTeConvRotGroup;
                for (int i = 0; i < kTeConvRotGroup; ++i) wrot[i] = orig[off + i];
                detail::fwht4_256_block_f32(wrot.data(), wrot_out.data());
                for (int i = 0; i < kTeConvRotGroup; ++i) wr[off + i] = wrot_out[i];
            }
        for (int n = 0; n < s.n; ++n) {
            const size_t off = static_cast<size_t>(n) * s.k;
            float amax = 0.0f;
            for (int k = 0; k < s.k; ++k) amax = std::max(amax, std::fabs(wr[off + k]));
            const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
            l.scale[static_cast<size_t>(n)] = scale;
            for (int k = 0; k < s.k; ++k) {
                const float r = std::round(wr[off + k] / scale);
                const float cl = std::clamp(r, -127.0f, 127.0f);
                l.weight[off + k] = static_cast<int8_t>(cl);
            }
        }
    };

    out.layers.resize(static_cast<size_t>(c.layers));
    for (int li = 0; li < c.layers; ++li) {
        TeLayerWeights& l = out.layers[static_cast<size_t>(li)];
        l.input_layernorm.resize(static_cast<size_t>(c.hidden));
        l.post_attention_layernorm.resize(static_cast<size_t>(c.hidden));
        l.q_norm.resize(static_cast<size_t>(c.head_dim));
        l.k_norm.resize(static_cast<size_t>(c.head_dim));
        for (uint16_t& v : l.input_layernorm) v = h3_vid_ops::f32_to_bf16(1.0f + 0.05f * unit_f());
        for (uint16_t& v : l.post_attention_layernorm) v = h3_vid_ops::f32_to_bf16(1.0f + 0.05f * unit_f());
        for (uint16_t& v : l.q_norm) v = h3_vid_ops::f32_to_bf16(1.0f + 0.05f * unit_f());
        for (uint16_t& v : l.k_norm) v = h3_vid_ops::f32_to_bf16(1.0f + 0.05f * unit_f());
        fill_linear(l.q_proj, shapes[0]);
        fill_linear(l.k_proj, shapes[1]);
        fill_linear(l.v_proj, shapes[2]);
        fill_linear(l.o_proj, shapes[3]);
        fill_linear(l.gate_proj, shapes[4]);
        fill_linear(l.up_proj, shapes[5]);
        fill_linear(l.down_proj, shapes[6]);
    }
    validate_minimax_h3_te_weights(c, out);
    return out;
}

// Unnormalized BF16 hidden states [tokens, hidden] after cfg.layers INT8 ConvRot decoder layers. BF16 tensors at every
// eager boundary; RoPE on per-head RMSNorm'd Q/K with theta = cfg.rope_theta; GQA causal attention 64/8 (cfg.heads/kv_heads),
// scale 1/sqrt(head_dim). Intended for small synthetic configs (refuses CPU MAC counts above 2e9).
inline std::vector<uint16_t> run_minimax_h3_te_cpu_ref(const minimax_h3_te_config& c, const minimax_h3_te_weights& w,
                                                      const int64_t* token_ids, int tokens) {
    validate_minimax_h3_te_weights(c, w);
    if (tokens < 1 || tokens > 65536) throw std::invalid_argument("run_minimax_h3_te_cpu_ref: tokens must be in [1, 65536]");
    if (!token_ids) throw std::invalid_argument("run_minimax_h3_te_cpu_ref: null token_ids");
    for (int t = 0; t < tokens; ++t)
        if (token_ids[t] < 0 || token_ids[t] >= c.vocab)
            throw std::out_of_range("run_minimax_h3_te_cpu_ref: token id outside [0, vocab)");
    const int q_dim = c.heads * c.head_dim, kv_dim = c.kv_heads * c.head_dim;
    const uint64_t gemm_macs = uint64_t(tokens) * uint64_t(c.layers) *
                               (2ULL * uint64_t(q_dim) * c.hidden + 2ULL * uint64_t(kv_dim) * c.hidden +
                                3ULL * uint64_t(c.ffn) * c.hidden);
    if (gemm_macs > 2000000000ULL)
        throw std::invalid_argument("run_minimax_h3_te_cpu_ref: workload exceeds CPU reference budget (2e9 GEMM MACs)");

    const size_t hidden = static_cast<size_t>(c.hidden);
    std::vector<uint16_t> x(static_cast<size_t>(tokens) * hidden), h_norm(x.size()), h_rot(x.size());
    std::vector<float> cos_q, sin_q, cos_k, sin_k;
    detail::build_te_rope_tables(c, tokens, cos_q, sin_q, cos_k, sin_k);

    for (int t = 0; t < tokens; ++t) {
        const uint16_t* row = w.embed_tokens.data() + static_cast<size_t>(token_ids[t]) * hidden;
        std::copy_n(row, hidden, x.begin() + static_cast<size_t>(t) * hidden);
    }

    auto linear = [&](const uint16_t* in_rot, const TeInt8Linear& lin, std::vector<uint16_t>& out) {
        std::vector<uint16_t> w_deq = te_dequant_i8_cpu(lin.weight.data(), lin.scale.data(),
                                                       static_cast<size_t>(lin.out_features),
                                                       static_cast<size_t>(lin.in_features));
        out.resize(static_cast<size_t>(tokens) * lin.out_features);
        h3_vid_ops::cpu_bf16_gemm(in_rot, h3_vid_ops::Bf16Weights{w_deq.data(), h3_vid_ops::WeightLayout::RowMajor},
                                  nullptr, out.data(), tokens, lin.out_features, lin.in_features,
                                  h3_vid_ops::Activation::None);
    };

    std::vector<uint16_t> q_buf(static_cast<size_t>(tokens) * q_dim), k_buf(static_cast<size_t>(tokens) * kv_dim),
        v_buf(static_cast<size_t>(tokens) * kv_dim), attn_out(static_cast<size_t>(tokens) * q_dim),
        attn_rot(attn_out.size()), proj_out(x.size()), gate_buf(static_cast<size_t>(tokens) * c.ffn),
        up_buf(gate_buf.size()), swiglu_buf(gate_buf.size()), swiglu_rot(gate_buf.size());

    for (int li = 0; li < c.layers; ++li) {
        const TeLayerWeights& l = w.layers[static_cast<size_t>(li)];
        h3_vid_ops::cpu_rms_norm(x.data(), l.input_layernorm.data(), h_norm.data(), tokens, c.hidden, c.rms_eps);
        fwht4_256_bf16_cpu(h_norm.data(), h_rot.data(), h_norm.size());
        linear(h_rot.data(), l.q_proj, q_buf);
        linear(h_rot.data(), l.k_proj, k_buf);
        linear(h_rot.data(), l.v_proj, v_buf);

        h3_vid_ops::cpu_rms_norm(q_buf.data(), l.q_norm.data(), q_buf.data(), tokens * c.heads, c.head_dim, c.rms_eps);
        h3_vid_ops::cpu_rms_norm(k_buf.data(), l.k_norm.data(), k_buf.data(), tokens * c.kv_heads, c.head_dim, c.rms_eps);
        h3_vid_ops::cpu_apply_rope_split_half<uint16_t, float>(q_buf.data(), cos_q.data(), sin_q.data(), tokens, c.heads,
                                                              c.head_dim);
        h3_vid_ops::cpu_apply_rope_split_half<uint16_t, float>(k_buf.data(), cos_k.data(), sin_k.data(), tokens, c.kv_heads,
                                                              c.head_dim);

        // Causal GQA attention in FP32 over BF16 Q/K/V, BF16 output [tokens][heads][128].
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
        const int gqa = c.heads / c.kv_heads;
        std::vector<float> scores(static_cast<size_t>(tokens));
        for (int m = 0; m < tokens; ++m)
            for (int h = 0; h < c.heads; ++h) {
                const uint16_t* qh = q_buf.data() + (static_cast<size_t>(m) * c.heads + h) * c.head_dim;
                const int kvh = h / gqa;
                float top = -std::numeric_limits<float>::infinity();
                for (int j = 0; j <= m; ++j) {
                    const uint16_t* kh = k_buf.data() + (static_cast<size_t>(j) * c.kv_heads + kvh) * c.head_dim;
                    float s = 0.0f;
                    for (int d = 0; d < c.head_dim; ++d) s += h3_vid_ops::bf16_to_f32(qh[d]) * h3_vid_ops::bf16_to_f32(kh[d]);
                    scores[j] = s * scale;
                    top = std::max(top, scores[j]);
                }
                float sum = 0.0f;
                for (int j = 0; j <= m; ++j) {
                    scores[j] = std::exp(scores[j] - top);
                    sum += scores[j];
                }
                float acc[128] = {};
                for (int j = 0; j <= m; ++j) {
                    const float p = scores[j] / sum;
                    const uint16_t* vh = v_buf.data() + (static_cast<size_t>(j) * c.kv_heads + kvh) * c.head_dim;
                    for (int d = 0; d < c.head_dim; ++d) acc[d] += p * h3_vid_ops::bf16_to_f32(vh[d]);
                }
                uint16_t* oh = attn_out.data() + (static_cast<size_t>(m) * c.heads + h) * c.head_dim;
                for (int d = 0; d < c.head_dim; ++d) oh[d] = h3_vid_ops::f32_to_bf16(acc[d]);
            }

        fwht4_256_bf16_cpu(attn_out.data(), attn_rot.data(), attn_out.size());
        linear(attn_rot.data(), l.o_proj, proj_out);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = h3_vid_ops::f32_to_bf16(h3_vid_ops::bf16_to_f32(x[i]) + h3_vid_ops::bf16_to_f32(proj_out[i]));

        h3_vid_ops::cpu_rms_norm(x.data(), l.post_attention_layernorm.data(), h_norm.data(), tokens, c.hidden, c.rms_eps);
        fwht4_256_bf16_cpu(h_norm.data(), h_rot.data(), h_norm.size());
        linear(h_rot.data(), l.gate_proj, gate_buf);
        linear(h_rot.data(), l.up_proj, up_buf);
        for (size_t i = 0; i < swiglu_buf.size(); ++i) {
            const float g = h3_vid_ops::bf16_to_f32(gate_buf[i]), u = h3_vid_ops::bf16_to_f32(up_buf[i]);
            swiglu_buf[i] = h3_vid_ops::f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
        }
        fwht4_256_bf16_cpu(swiglu_buf.data(), swiglu_rot.data(), swiglu_buf.size());
        linear(swiglu_rot.data(), l.down_proj, proj_out);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = h3_vid_ops::f32_to_bf16(h3_vid_ops::bf16_to_f32(x[i]) + h3_vid_ops::bf16_to_f32(proj_out[i]));
    }
    return x;
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// GPU kernels (minimal SPMD, 128 GRF, small fixed per-thread state -> 0 spills; instantiated ONLY in _tu.cpp)
// ---------------------------------------------------------------------------------------------------------------------
namespace gpu {

using h3_vid_ops::bf16_to_f32;
using h3_vid_ops::f32_to_bf16;
using h3_vid_ops::gpu::SpmdKernel;

// One work-group of 64 work-items per 256-element block. SLM double buffer (512 floats = 2 KiB) avoids read/write hazards
// with one local barrier per stage and keeps only SLM pointers in registers (no per-thread 256-element private array).
struct Fwht4Stage256Kernel : SpmdKernel {
    const uint16_t* x;
    uint16_t* out;
    sycl::local_accessor<float, 1> smem;

    void operator()(sycl::nd_item<1> it) const {
        const size_t base = it.get_group(0) * size_t{kTeConvRotGroup};
        const int lane = static_cast<int>(it.get_local_linear_id());
        float* buf = &smem[0];
        for (int r = 0; r < 4; ++r) buf[lane + 64 * r] = bf16_to_f32(x[base + static_cast<size_t>(lane + 64 * r)]);
        it.barrier(sycl::access::fence_space::local_space);

        float* src = buf;
        float* dst = buf + kTeConvRotGroup;
        int step = 1;
        for (int stage = 0; stage < 4; ++stage, step *= 4) {
            const int block = 4 * step;
            for (int r = 0; r < 4; ++r) {
                const int idx = lane + 64 * r;
                const int b = (idx / block) * block;
                const int inner = idx % step;
                const int sub = (idx / step) % 4;
                const float* g0 = src + b + inner;
                const float s = ((g0[0] + g0[step]) + g0[2 * step]) + g0[3 * step];
                const float p = src[b + (3 - sub) * step + inner];
                dst[idx] = s - 2.0f * p;
            }
            float* tmp = src;
            src = dst;
            dst = tmp;
            it.barrier(sycl::access::fence_space::local_space);
        }
        for (int r = 0; r < 4; ++r) {
            const size_t idx = static_cast<size_t>(lane + 64 * r);
            out[base + idx] = f32_to_bf16(src[idx] * 0.0625f);
        }
    }
};

// out[n, k] = BF16(float(w[n, k]) * scale[n]) — dequantizes into one reusable BF16 transient buffer for XMX GEMM.
struct DequantI8ScaleToBf16Kernel : SpmdKernel {
    const int8_t* w;
    const float* scale;
    uint16_t* out;
    size_t total;
    size_t cols;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        out[i] = f32_to_bf16(static_cast<float>(w[i]) * scale[i / cols]);
    }
};

struct EmbedLookupBf16Kernel : SpmdKernel {
    const uint16_t* table;
    const int64_t* ids;
    uint16_t* out;
    size_t total;
    size_t hidden;
    int64_t vocab;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        int64_t row = ids[i / hidden];
        if (row < 0 || row >= vocab) row = 0;    // host validates and refuses out-of-range ids before launch
        out[i] = table[static_cast<size_t>(row) * hidden + (i % hidden)];
    }
};

// Causal GQA attention with HD = 128, online FP32 softmax, one work-group of 64 lanes per (token, query head).
// Each lane holds 2 accumulators (d = lane and d = lane + 64) and 2 query values.
struct CausalGqaAttn128Kernel : SpmdKernel {
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    uint16_t* out;
    int heads;
    int kv_heads;
    int group_heads;      // heads / kv_heads
    float scale;

    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_group(0), h = it.get_group(1), lane = it.get_local_linear_id();
        const size_t kvh = h / static_cast<size_t>(group_heads);
        const uint16_t* qrow = q + (m * static_cast<size_t>(heads) + h) * size_t{128};
        const float q0 = bf16_to_f32(qrow[lane]), q1 = bf16_to_f32(qrow[lane + 64]);

        float m_i = 0.0f;
        float l_i = 0.0f, a0 = 0.0f, a1 = 0.0f;
        const size_t kv_stride = static_cast<size_t>(kv_heads) * size_t{128};
        for (size_t j = 0; j <= m; ++j) {
            const size_t kv_base = j * kv_stride + kvh * size_t{128};
            const float dot = q0 * bf16_to_f32(k[kv_base + lane]) + q1 * bf16_to_f32(k[kv_base + lane + 64]);
            const float sc = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>()) * scale;
            const float v0 = bf16_to_f32(v[kv_base + lane]);
            const float v1 = bf16_to_f32(v[kv_base + lane + 64]);
            if (j == 0) {
                m_i = sc;
                l_i = 1.0f;
                a0 = v0;
                a1 = v1;
                continue;
            }
            const float m_new = sycl::max(m_i, sc);
            const float alpha = sycl::exp(m_i - m_new);
            const float p = sycl::exp(sc - m_new);
            l_i = l_i * alpha + p;
            a0 = a0 * alpha + p * v0;
            a1 = a1 * alpha + p * v1;
            m_i = m_new;
        }
        uint16_t* orow = out + (m * static_cast<size_t>(heads) + h) * size_t{128};
        const float inv = 1.0f / l_i;
        orow[lane] = f32_to_bf16(a0 * inv);
        orow[lane + 64] = f32_to_bf16(a1 * inv);
    }
};

// out[i] = BF16(silu(gate[i]) * up[i]) from separate BF16 buffers, FP32 math.
struct TeSwiGluMulKernel : SpmdKernel {
    const uint16_t* gate;
    const uint16_t* up;
    uint16_t* out;
    size_t total;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        const float g = bf16_to_f32(gate[i]);
        const float u = bf16_to_f32(up[i]);
        out[i] = f32_to_bf16((g / (1.0f + sycl::exp(-g))) * u);
    }
};

// x[i] = BF16(x[i] + y[i]) in FP32.
struct AddResidualBf16Kernel : SpmdKernel {
    uint16_t* x;
    const uint16_t* y;
    size_t total;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= total) return;
        x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(y[i]));
    }
};

} // namespace gpu

// Non-inline launchers / runner interface implemented in minimax_h3_te_tu.cpp so tests linking it compile 0 kernels.
sycl::queue make_minimax_h3_te_queue(const sycl::device& dev,
                                     const std::shared_ptr<b70::ltx25::AsyncErrorLatch>& latch);

void launch_minimax_h3_fwht4(sycl::queue& q, const uint16_t* x, uint16_t* out, int rows, int cols);
void launch_minimax_h3_dequant_i8(sycl::queue& q, const int8_t* w, const float* scale, uint16_t* out, int rows, int cols);
void launch_minimax_h3_embed(sycl::queue& q, const uint16_t* table, const int64_t* ids, uint16_t* out, int tokens,
                             int hidden, int vocab);
void launch_minimax_h3_causal_gqa_attn(sycl::queue& q, const uint16_t* qv, const uint16_t* k, const uint16_t* v,
                                       uint16_t* out, int tokens, int heads, int kv_heads);
void launch_minimax_h3_swiglu(sycl::queue& q, const uint16_t* gate, const uint16_t* up, uint16_t* out, size_t total);
void launch_minimax_h3_add_residual(sycl::queue& q, uint16_t* x, const uint16_t* y, size_t total);

// Reads a TE checkpoint's CPU weights for cfg via strict pread-only chunks <= 16 MiB (visual.* skipped). Intended for
// small synthetic checkpoints; refuses total host weight bytes above 2 GiB. Implemented in _tu.cpp.
minimax_h3_te_weights load_minimax_h3_te_cpu_weights(const b70::ltx25::SingleSafetensorsFile& file,
                                                    const minimax_h3_te_config& cfg);

class MiniMaxH3TextEncoder {
public:
    // Strict schema + comfy_quant check, VRAM preflight (free >= planned + vram_reserve_bytes), then pread-only <=16 MiB
    // streaming upload. cfg.layers selects how many leading layers to bind (50 for the full checkpoint).
    MiniMaxH3TextEncoder(const sycl::queue& q, const b70::ltx25::SingleSafetensorsFile& file,
                         const minimax_h3_te_config& cfg, int max_tokens,
                         uint64_t vram_reserve_bytes,
                         std::shared_ptr<b70::ltx25::AsyncErrorLatch> latch);
    ~MiniMaxH3TextEncoder();
    MiniMaxH3TextEncoder(const MiniMaxH3TextEncoder&) = delete;
    MiniMaxH3TextEncoder& operator=(const MiniMaxH3TextEncoder&) = delete;

    const minimax_h3_te_config& config() const noexcept;
    uint64_t planned_vram_bytes() const noexcept;
    bool loaded() const noexcept;

    // Unnormalized BF16 hidden states [tokens, hidden] on the host.
    std::vector<uint16_t> forward(const std::vector<int64_t>& token_ids);
    // Enqueues forward into dev_out (uint16_t device USM holding at least tokens * hidden elements), in queue order.
    void forward_device(const int64_t* token_ids_host, int tokens, uint16_t* dev_out);

    // Drains and frees every USM allocation, then arms the post-free quarantine pause. Safe to call once or repeatedly.
    void unload();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
