#pragma once
// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_audio_vae.hpp — MiniMax-H3 audio VAE decoder (AutoencoderKLMiniMaxH3Audio, decoder only) in strict FP32.
// Clean-room implementation of the released model's audio decoder math:
//   latent denorm (32-channel mean/std) -> dec_in_proj (Conv1d 32->2048, k=1) -> conv_pre (weight-normed Conv1d 2048->1024, k=7)
//   -> 7 stages of weight-normed ConvTranspose1d + 3 averaged AMP resblocks (dilations 1/3/5, SnakeBeta inside Activation1d
//      = UpSample1d(2x, Kaiser-sinc k=12, replicate pad) -> SnakeBeta -> DownSample1d(2x, Kaiser-sinc k=12, replicate pad))
//   -> activation_post (SnakeBeta, C=8) -> conv_post (weight-normed Conv1d C_last->1, k=7, pad=3, no bias) -> clamp(-1, 1).
// Upstream is mono per batch item: stereo is passed as batch=2 ([2, 32, T_a] -> [2, 1, T_a*hop]) and permuted (1, 0, 2) to
// [1, 2, T_a*hop] by audio_vae_permute_1_0_2(), matching the reference pipeline. Encoder, pre_block, mean_proj and logs_proj
// are ignored. Weights are FP32 only, weight_norm is precomputed on load, payload reads use pread() in <=16 MiB chunks.
//
// Kernels and the GPU runner live in minimax_h3_audio_vae_tu.cpp and are compiled only without B70_SHARED_HOST_ONLY.

#include "ltx25_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace b70::minimax_h3 {

namespace audio_vae_detail {
inline void check(bool ok, const std::string& what) {
    if (!ok) throw std::invalid_argument("MiniMax-H3 audio VAE: " + what);
}
inline void check_runtime(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("MiniMax-H3 audio VAE: " + what);
}
inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::invalid_argument(std::string("MiniMax-H3 audio VAE: overflow in ") + what);
    return a * b;
}
inline int64_t checked_mul_i64(int64_t a, int64_t b, const char* what) {
    if (a < 0 || b < 0) throw std::invalid_argument(std::string("MiniMax-H3 audio VAE: negative value in ") + what);
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a)
        throw std::invalid_argument(std::string("MiniMax-H3 audio VAE: overflow in ") + what);
    return a * b;
}
inline int checked_i32(int64_t v, const char* what) {
    if (v < 0 || v > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string("MiniMax-H3 audio VAE: int32 overflow in ") + what);
    return static_cast<int>(v);
}
} // namespace audio_vae_detail

inline constexpr std::array<float, 32> kMiniMaxH3AudioDefaultLatentsMean = {
    -0.020211687488382354f, 0.3876466479950502f,  -0.04398279799186767f, -0.28591514936373f,
    0.08179686214561671f,   -0.35782641352446604f, 0.040623809960919084f, -0.01552534501956604f,
    -0.223362481667332f,    0.1821006842509091f,   0.2941778783780663f,   -0.07901167601970885f,
    -0.056815072777201f,    -0.3699028221860095f,  -0.31616315591624855f, 0.5905951377425391f,
    -0.052139568068853864f, 0.013673160263486295f, -0.03691647864630577f, 0.09732660653298163f,
    -0.3394662328788498f,   -0.30685677538541667f, -0.24504598907458763f, -0.034698524462007344f,
    0.02868032184767538f,   -0.21217779266454084f, -0.1678263169941987f,  0.3221287889040614f,
    -0.1223055851554907f,   0.4356604928128464f,  -0.0502599202236253f,  0.3979258376211797f,
};
inline constexpr std::array<float, 32> kMiniMaxH3AudioDefaultLatentsStd = {
    1.6895524230479284f, 2.76263727217653f,   1.7945344281264435f,  1.6801681847309828f,
    1.6390226546605453f, 2.7788298348882177f, 1.7659090095747236f,  1.6199757612137327f,
    2.6336525640336896f, 1.8539356672817833f, 2.5056497896915633f,  1.811019237886178f,
    1.9579657790720237f, 1.6685498243529284f, 1.4922469314453364f,  3.298670198067373f,
    1.9491804496832168f, 1.8720003270431442f, 1.8334080103291832f,  1.6488070416529093f,
    1.6176957696319716f, 1.9131449234774398f, 1.5695245398428617f,  1.6943659940415912f,
    1.8318420762504692f, 1.5540637421583379f, 1.9344930328968526f,  1.599198216109855f,
    1.718045989838149f,  1.6307219190837705f, 1.8661226051202384f,  1.5613768203168363f,
};

struct MiniMaxH3AudioVaeConfig {
    int latent_dim = 2048;
    int latent_channels = 32;
    int decoder_dim = 1024; // upsample_initial_channel
    std::vector<int> decoder_rates{5, 5, 2, 2, 2, 2, 2};
    std::vector<int> decoder_kernel_sizes{9, 9, 4, 4, 4, 4, 4};
    std::vector<int> resblock_kernel_sizes{3, 7, 11};
    std::vector<std::vector<int>> resblock_dilation_sizes{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
    int activation_ratio = 2;         // Activation1d ratio
    int activation_kernel_size = 12;  // Activation1d kernel_size
    int sampling_rate = 32000;
    std::vector<float> latents_mean{kMiniMaxH3AudioDefaultLatentsMean.begin(), kMiniMaxH3AudioDefaultLatentsMean.end()};
    std::vector<float> latents_std{kMiniMaxH3AudioDefaultLatentsStd.begin(), kMiniMaxH3AudioDefaultLatentsStd.end()};

    int num_stages() const { return static_cast<int>(decoder_rates.size()); }
    int num_kernels() const { return static_cast<int>(resblock_kernel_sizes.size()); }
    int stage_in_channels(int i) const { return decoder_dim / (1 << i); }
    int stage_out_channels(int i) const { return decoder_dim / (1 << (i + 1)); }
    int last_channels() const { return decoder_dim / (1 << num_stages()); }

    int hop_length() const {
        int64_t h = 1;
        for (const int r : decoder_rates) h = audio_vae_detail::checked_mul_i64(h, r, "hop_length");
        return audio_vae_detail::checked_i32(h, "hop_length");
    }
    static int conv_transpose_out_length(int l_in, int stride, int kernel, int dilation, int pad, int out_pad) {
        const int64_t l64 = static_cast<int64_t>(l_in - 1) * stride - 2LL * pad +
                            static_cast<int64_t>(dilation) * (kernel - 1) + out_pad + 1;
        return audio_vae_detail::checked_i32(l64, "conv_transpose_out_length");
    }
    int upsample_out_length(int stage, int l_in) const {
        const int k = decoder_kernel_sizes[static_cast<size_t>(stage)], r = decoder_rates[static_cast<size_t>(stage)];
        const int pad = (k - r) / 2;
        return conv_transpose_out_length(l_in, r, k, 1, pad, 0);
    }
    int total_output_length(int t_a) const {
        audio_vae_detail::check(t_a > 0, "latent audio frame count must be positive");
        int64_t len = t_a;
        for (int i = 0; i < num_stages(); ++i) {
            const int k = decoder_kernel_sizes[static_cast<size_t>(i)], r = decoder_rates[static_cast<size_t>(i)];
            const int pad = (k - r) / 2;
            len = (len - 1) * r - 2LL * pad + (k - 1) + 1;
            audio_vae_detail::check(len > 0 && len <= std::numeric_limits<int>::max(), "total_output_length overflows int");
        }
        return static_cast<int>(len);
    }
    int downsample_out_length(int l_in) const {
        const int k = activation_kernel_size, r = activation_ratio;
        const int pad_left = k / 2 - (k % 2 == 0 ? 1 : 0), pad_right = k / 2;
        return (l_in + pad_left + pad_right - k) / r + 1;
    }

    void validate() const {
        using audio_vae_detail::check;
        check(latent_dim > 0 && latent_dim <= (1 << 20) && latent_channels > 0 && latent_channels <= (1 << 16) &&
                  decoder_dim > 0 && decoder_dim <= (1 << 20),
              "channel dimensions must be positive and bounded");
        check(!decoder_rates.empty() && decoder_rates.size() <= 12 && decoder_kernel_sizes.size() == decoder_rates.size(),
              "decoder_rates and decoder_kernel_sizes must have the same non-empty size (<= 12)");
        check(num_kernels() > 0 && resblock_dilation_sizes.size() == static_cast<size_t>(num_kernels()),
              "resblock kernel and dilation lists must have the same non-empty size");
        for (int i = 0; i < num_stages(); ++i) {
            const int r = decoder_rates[static_cast<size_t>(i)];
            const int k = decoder_kernel_sizes[static_cast<size_t>(i)];
            check(r >= 1 && r <= 1024, "upsample rates must be in [1, 1024]");
            check(k >= r && k <= 4096 && (k - r) % 2 == 0, "upsample kernel size must be >= rate, <= 4096, and same parity as rate");
        }
        (void)hop_length();
        const int divisor = 1 << num_stages();
        check(decoder_dim % divisor == 0, "decoder_dim must be divisible by 2^num_stages");
        for (const int k : resblock_kernel_sizes) check(k > 0 && k <= 1023 && k % 2 == 1, "resblock kernel sizes must be positive odd numbers <= 1023");
        for (const auto& ds : resblock_dilation_sizes)
            for (const int d : ds) check(d >= 1 && d <= 1024, "resblock dilations must be in [1, 1024]");
        for (const auto& ds : resblock_dilation_sizes) check(!ds.empty(), "each resblock dilation list must be non-empty");
        check(activation_ratio >= 1 && activation_ratio <= 64 && activation_kernel_size >= std::max(2, activation_ratio) &&
                  activation_kernel_size <= 4096,
              "activation ratio/kernel size invalid");
        check(downsample_out_length(activation_ratio) == 1, "Activation1d must preserve length");
        check(sampling_rate > 0, "sampling_rate must be positive");
        check(latents_mean.size() == static_cast<size_t>(latent_channels) &&
                  latents_std.size() == static_cast<size_t>(latent_channels),
              "latents_mean and latents_std must have latent_channels entries");
        for (int c = 0; c < latent_channels; ++c)
            check(std::isfinite(latents_mean[c]) && std::isfinite(latents_std[c]) && latents_std[c] > 0.0f,
                  "latent mean/std entries must be finite with positive std");
    }
};

// Simple host 3D tensor [B, C, L] in contiguous FP32.
struct AudioTensor {
    int b = 0, c = 0, l = 0;
    std::vector<float> data;

    AudioTensor() = default;
    AudioTensor(int batch, int channels, int len) : b(batch), c(channels), l(len) {
        audio_vae_detail::check(batch > 0 && channels > 0 && len > 0, "AudioTensor dimensions must be positive");
        const uint64_t n = audio_vae_detail::checked_mul_u64(
            audio_vae_detail::checked_mul_u64(static_cast<uint64_t>(batch), static_cast<uint64_t>(channels), "AudioTensor"),
            static_cast<uint64_t>(len), "AudioTensor");
        audio_vae_detail::check(n <= (uint64_t{1} << 32), "AudioTensor is too large");
        data.assign(static_cast<size_t>(n), 0.0f);
    }
    size_t offset(int ib, int ic, int il) const {
        return (static_cast<size_t>(ib) * c + ic) * l + static_cast<size_t>(il);
    }
    float& at(int ib, int ic, int il) { return data[offset(ib, ic, il)]; }
    const float& at(int ib, int ic, int il) const { return data[offset(ib, ic, il)]; }
};

// Exact Kaiser-windowed sinc low-pass filter (kaiser_sinc_filter1d), returned as k floats summing to 1.
inline std::vector<float> kaiser_sinc_filter1d(double cutoff, double half_width, int kernel_size) {
    audio_vae_detail::check(cutoff > 0.0 && half_width > 0.0 && kernel_size >= 2, "invalid Kaiser-sinc filter parameters");
    const int half_size = kernel_size / 2;
    const double pi = 3.14159265358979323846;
    const double attenuation = 2.285 * (half_size - 1) * pi * (4.0 * half_width) + 7.95;
    double beta;
    if (attenuation > 50.0)
        beta = 0.1102 * (attenuation - 8.7);
    else if (attenuation >= 21.0)
        beta = 0.5842 * std::pow(attenuation - 21.0, 0.4) + 0.07886 * (attenuation - 21.0);
    else
        beta = 0.0;
    const double alpha = (kernel_size - 1) / 2.0;
    const double i0_beta = std::cyl_bessel_i(0.0, beta);
    std::vector<double> vals(static_cast<size_t>(kernel_size));
    double sum = 0.0;
    for (int i = 0; i < kernel_size; ++i) {
        const double pos = static_cast<double>(i) - alpha;
        const double ratio = pos / alpha;
        const double win = std::cyl_bessel_i(0.0, beta * std::sqrt(std::max(0.0, 1.0 - ratio * ratio))) / i0_beta;
        const double t = static_cast<double>(i - half_size) + (kernel_size % 2 == 0 ? 0.5 : 0.0);
        const double arg = 2.0 * cutoff * t;
        const double sinc = std::abs(arg) < 1e-12 ? 1.0 : std::sin(pi * arg) / (pi * arg);
        vals[static_cast<size_t>(i)] = 2.0 * cutoff * win * sinc;
        sum += vals[static_cast<size_t>(i)];
    }
    audio_vae_detail::check(sum != 0.0, "Kaiser-sinc filter sum is zero");
    std::vector<float> out(static_cast<size_t>(kernel_size));
    for (int i = 0; i < kernel_size; ++i) out[static_cast<size_t>(i)] = static_cast<float>(vals[static_cast<size_t>(i)] / sum);
    return out;
}

// Default Activation1d filter: kaiser_sinc_filter1d(cutoff=0.5/ratio, half_width=0.6/ratio, kernel_size=k).
inline std::vector<float> audio_activation_filter(int ratio, int kernel_size) {
    return kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, kernel_size);
}

// PyTorch weight_norm (dim=0): W[i, r] = v[i, r] * (g[i] / ||v[i]||_2), norm over the per-row slice.
inline void weight_norm_rows(const float* v, const float* g, size_t rows, size_t per_row, float* out) {
    audio_vae_detail::check(v != nullptr && g != nullptr && out != nullptr && rows > 0 && per_row > 0,
                            "invalid weight_norm arguments");
    for (size_t i = 0; i < rows; ++i) {
        double ss = 0.0;
        for (size_t j = 0; j < per_row; ++j) {
            const double x = v[i * per_row + j];
            ss += x * x;
        }
        const float norm = static_cast<float>(std::sqrt(ss));
        audio_vae_detail::check_runtime(norm > 0.0f && std::isfinite(norm) && std::isfinite(g[i]),
                                        "weight_norm row has zero or non-finite L2 norm or gain");
        const float scale = g[i] / norm;
        for (size_t j = 0; j < per_row; ++j) out[i * per_row + j] = v[i * per_row + j] * scale;
    }
}

inline std::vector<float> weight_norm_f32(const std::vector<float>& v, const std::vector<float>& g, size_t rows, size_t per_row) {
    audio_vae_detail::check(v.size() == rows * per_row && g.size() == rows, "weight_norm vector sizes mismatch");
    std::vector<float> out(v.size());
    weight_norm_rows(v.data(), g.data(), rows, per_row, out.data());
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Exact CPU reference operators (shared by unit tests and the host-only decoder reference)
// ---------------------------------------------------------------------------------------------------------------------
inline AudioTensor audio_conv1d_cpu(const AudioTensor& x, const std::vector<float>& w, const std::vector<float>& bias, int stride,
                                    int dilation, int pad, int out_channels) {
    audio_vae_detail::check(stride >= 1 && dilation >= 1 && pad >= 0 && out_channels > 0, "invalid Conv1d parameters");
    const int k = out_channels > 0 && !w.empty() ? static_cast<int>(w.size() / (static_cast<size_t>(out_channels) * x.c)) : 0;
    audio_vae_detail::check(k > 0 && w.size() == static_cast<size_t>(out_channels) * x.c * k &&
                                (bias.empty() || bias.size() == static_cast<size_t>(out_channels)),
                            "Conv1d weight/bias size mismatch");
    const int l_out = (x.l + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
    audio_vae_detail::check(l_out > 0, "Conv1d output length must be positive");
    AudioTensor out(x.b, out_channels, l_out);
    for (int b = 0; b < x.b; ++b)
        for (int co = 0; co < out_channels; ++co)
            for (int t = 0; t < l_out; ++t) {
                float acc = bias.empty() ? 0.0f : bias[static_cast<size_t>(co)];
                for (int ci = 0; ci < x.c; ++ci)
                    for (int kk = 0; kk < k; ++kk) {
                        const int ti = t * stride + kk * dilation - pad;
                        if (ti >= 0 && ti < x.l)
                            acc += x.at(b, ci, ti) * w[(static_cast<size_t>(co) * x.c + ci) * k + kk];
                    }
                out.at(b, co, t) = acc;
            }
    return out;
}

// PyTorch ConvTranspose1d with weight layout [C_in, C_out, k].
inline AudioTensor audio_conv_transpose1d_cpu(const AudioTensor& x, const std::vector<float>& w, const std::vector<float>& bias,
                                              int stride, int dilation, int pad, int out_pad, int out_channels) {
    audio_vae_detail::check(stride >= 1 && dilation >= 1 && pad >= 0 && out_pad >= 0 && out_channels > 0,
                            "invalid ConvTranspose1d parameters");
    const int k = !w.empty() ? static_cast<int>(w.size() / (static_cast<size_t>(x.c) * out_channels)) : 0;
    audio_vae_detail::check(k > 0 && w.size() == static_cast<size_t>(x.c) * out_channels * k &&
                                (bias.empty() || bias.size() == static_cast<size_t>(out_channels)),
                            "ConvTranspose1d weight/bias size mismatch");
    const int l_out = MiniMaxH3AudioVaeConfig::conv_transpose_out_length(x.l, stride, k, dilation, pad, out_pad);
    audio_vae_detail::check(l_out > 0, "ConvTranspose1d output length must be positive");
    AudioTensor out(x.b, out_channels, l_out);
    for (int b = 0; b < x.b; ++b)
        for (int ci = 0; ci < x.c; ++ci)
            for (int ti = 0; ti < x.l; ++ti)
                for (int kk = 0; kk < k; ++kk) {
                    const int t_out = ti * stride - pad + kk * dilation;
                    if (t_out >= 0 && t_out < l_out)
                        for (int co = 0; co < out_channels; ++co)
                            out.at(b, co, t_out) += x.at(b, ci, ti) * w[(static_cast<size_t>(ci) * out_channels + co) * k + kk];
                }
    if (!bias.empty())
        for (int b = 0; b < x.b; ++b)
            for (int co = 0; co < out_channels; ++co)
                for (int t = 0; t < l_out; ++t) out.at(b, co, t) += bias[static_cast<size_t>(co)];
    return out;
}

// UpSample1d: replicate pad (pad, pad) -> conv_transpose1d(stride=ratio, padding=0) * ratio -> slice [pad_left, -pad_right).
inline AudioTensor audio_upsample1d_cpu(const AudioTensor& x, const std::vector<float>& filter, int ratio) {
    audio_vae_detail::check(ratio >= 1 && !filter.empty(), "invalid UpSample1d parameters");
    const int k = static_cast<int>(filter.size());
    const int pad = k / ratio - 1;
    audio_vae_detail::check(pad >= 0, "UpSample1d pre-pad must be non-negative");
    const int pad_left = pad * ratio + (k - ratio) / 2;
    const int pad_right = pad * ratio + (k - ratio + 1) / 2;
    AudioTensor xp(x.b, x.c, x.l + 2 * pad);
    for (int b = 0; b < x.b; ++b)
        for (int c = 0; c < x.c; ++c)
            for (int t = 0; t < xp.l; ++t)
                xp.at(b, c, t) = x.at(b, c, std::min(std::max(t - pad, 0), x.l - 1));

    // Transposed depthwise conv (no bias, padding=0) scaled by ratio, computed as explicit scatter.
    const int yt_l = MiniMaxH3AudioVaeConfig::conv_transpose_out_length(xp.l, ratio, k, 1, 0, 0);
    AudioTensor yt(x.b, x.c, yt_l);
    for (int b = 0; b < x.b; ++b)
        for (int c = 0; c < x.c; ++c)
            for (int tp = 0; tp < xp.l; ++tp)
                for (int kk = 0; kk < k; ++kk) {
                    const int n = tp * ratio + kk;
                    if (n >= 0 && n < yt_l) yt.at(b, c, n) += xp.at(b, c, tp) * filter[static_cast<size_t>(kk)];
                }

    audio_vae_detail::check(yt_l - pad_left - pad_right > 0, "UpSample1d slice is empty");
    const int l_out = yt_l - pad_left - pad_right;
    audio_vae_detail::check(l_out == x.l * ratio, "UpSample1d output length must be L * ratio");
    AudioTensor out(x.b, x.c, l_out);
    for (int b = 0; b < x.b; ++b)
        for (int c = 0; c < x.c; ++c)
            for (int t = 0; t < l_out; ++t) out.at(b, c, t) = ratio * yt.at(b, c, t + pad_left);
    return out;
}

// DownSample1d: replicate pad (pad_left, pad_right) -> depthwise conv1d with stride=ratio and dilation=1, padding=0.
inline AudioTensor audio_downsample1d_cpu(const AudioTensor& x, const std::vector<float>& filter, int stride) {
    audio_vae_detail::check(stride >= 1 && !filter.empty(), "invalid DownSample1d parameters");
    const int k = static_cast<int>(filter.size());
    const int pad_left = k / 2 - (k % 2 == 0 ? 1 : 0), pad_right = k / 2;
    audio_vae_detail::check(pad_left >= 0, "DownSample1d left pad must be non-negative");
    const int l_pad = x.l + pad_left + pad_right;
    const int l_out = (l_pad - k) / stride + 1;
    audio_vae_detail::check(l_out > 0, "DownSample1d output length must be positive");
    AudioTensor out(x.b, x.c, l_out);
    for (int b = 0; b < x.b; ++b)
        for (int c = 0; c < x.c; ++c)
            for (int t = 0; t < l_out; ++t) {
                float acc = 0.0f;
                for (int kk = 0; kk < k; ++kk) {
                    const int ti = std::min(std::max(t * stride + kk - pad_left, 0), x.l - 1);
                    acc += x.at(b, c, ti) * filter[static_cast<size_t>(kk)];
                }
                out.at(b, c, t) = acc;
            }
    return out;
}

// SnakeBeta on raw log-space alpha and beta vectors [C]:
//   y = x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha) * x)^2
inline AudioTensor audio_snake_beta_cpu(const AudioTensor& x, const std::vector<float>& alpha_log,
                                        const std::vector<float>& beta_log) {
    audio_vae_detail::check(alpha_log.size() == static_cast<size_t>(x.c) && beta_log.size() == static_cast<size_t>(x.c),
                            "SnakeBeta parameter length mismatch");
    std::vector<float> a(static_cast<size_t>(x.c)), inv_b(static_cast<size_t>(x.c));
    for (int c = 0; c < x.c; ++c) {
        a[static_cast<size_t>(c)] = std::exp(alpha_log[static_cast<size_t>(c)]);
        const float b = std::exp(beta_log[static_cast<size_t>(c)]);
        inv_b[static_cast<size_t>(c)] = 1.0f / (b + 1e-9f);
    }
    AudioTensor out = x;
    for (int b = 0; b < out.b; ++b)
        for (int c = 0; c < out.c; ++c)
            for (int t = 0; t < out.l; ++t) {
                float& v = out.at(b, c, t);
                const float s = std::sin(a[static_cast<size_t>(c)] * v);
                v = v + inv_b[static_cast<size_t>(c)] * (s * s);
            }
    return out;
}

// Pipeline output convention: [B, 1, N] -> [1, B, N] via permute(1, 0, 2) (for B=2: [1, 2, N] stereo).
inline AudioTensor audio_vae_permute_1_0_2(const AudioTensor& mono_batch) {
    audio_vae_detail::check(mono_batch.c == 1, "permute(1, 0, 2) expects mono batch [B, 1, N]");
    AudioTensor out(1, mono_batch.b, mono_batch.l);
    for (int b = 0; b < mono_batch.b; ++b)
        for (int t = 0; t < mono_batch.l; ++t) out.at(0, b, t) = mono_batch.at(b, 0, t);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Checkpoint tensor specs and strict schema binder (decoder + dec_in_proj only; 914 tensors for default config)
// ---------------------------------------------------------------------------------------------------------------------
struct AudioVaeTensorSpec {
    std::string name;
    std::vector<int64_t> shape;
};

inline std::vector<AudioVaeTensorSpec> minimax_h3_audio_vae_tensor_specs(const MiniMaxH3AudioVaeConfig& cfg) {
    cfg.validate();
    std::vector<AudioVaeTensorSpec> out;
    const int LD = cfg.latent_dim, LC = cfg.latent_channels, D0 = cfg.decoder_dim, KA = cfg.activation_kernel_size;
    out.push_back({"dec_in_proj.weight", {LD, LC, 1}});
    out.push_back({"dec_in_proj.bias", {LD}});
    out.push_back({"decoder.conv_pre.weight_g", {D0, 1, 1}});
    out.push_back({"decoder.conv_pre.weight_v", {D0, LD, 7}});
    out.push_back({"decoder.conv_pre.bias", {D0}});
    for (int i = 0; i < cfg.num_stages(); ++i) {
        const int cin = cfg.stage_in_channels(i), cout = cfg.stage_out_channels(i), k = cfg.decoder_kernel_sizes[static_cast<size_t>(i)];
        out.push_back({"decoder.ups." + std::to_string(i) + ".0.weight_g", {cin, 1, 1}});
        out.push_back({"decoder.ups." + std::to_string(i) + ".0.weight_v", {cin, cout, k}});
        out.push_back({"decoder.ups." + std::to_string(i) + ".0.bias", {cout}});
        for (int j = 0; j < cfg.num_kernels(); ++j) {
            const std::string rb = "decoder.resblocks." + std::to_string(i * cfg.num_kernels() + j) + ".";
            const int rk = cfg.resblock_kernel_sizes[static_cast<size_t>(j)];
            const size_t ndil = cfg.resblock_dilation_sizes[static_cast<size_t>(j)].size();
            for (const char* cn : {"convs1.", "convs2."})
                for (size_t d = 0; d < ndil; ++d) {
                    const std::string cp = rb + cn + std::to_string(d) + ".";
                    out.push_back({cp + "weight_g", {cout, 1, 1}});
                    out.push_back({cp + "weight_v", {cout, cout, rk}});
                    out.push_back({cp + "bias", {cout}});
                }
            for (size_t a = 0; a < 2 * ndil; ++a) {
                const std::string ap = rb + "activations." + std::to_string(a) + ".";
                out.push_back({ap + "act.alpha", {cout}});
                out.push_back({ap + "act.beta", {cout}});
                out.push_back({ap + "upsample.filter", {1, 1, KA}});
                out.push_back({ap + "downsample.lowpass.filter", {1, 1, KA}});
            }
        }
    }
    const int CL = cfg.last_channels();
    out.push_back({"decoder.activation_post.act.alpha", {CL}});
    out.push_back({"decoder.activation_post.act.beta", {CL}});
    out.push_back({"decoder.activation_post.upsample.filter", {1, 1, KA}});
    out.push_back({"decoder.activation_post.downsample.lowpass.filter", {1, 1, KA}});
    out.push_back({"decoder.conv_post.weight_g", {1, 1, 1}});
    out.push_back({"decoder.conv_post.weight_v", {1, CL, 7}});
    return out;
}

inline void bind_minimax_h3_audio_vae_decoder(const ltx25::SingleSafetensorsFile& file, const MiniMaxH3AudioVaeConfig& cfg,
                                              std::vector<const ltx25::StTensor*>& ordered) {
    const auto specs = minimax_h3_audio_vae_tensor_specs(cfg);
    std::map<std::string, bool> expected;
    ordered.clear();
    ordered.reserve(specs.size());
    for (const auto& s : specs) {
        const ltx25::StTensor& t = file.require(s.name);
        audio_vae_detail::check_runtime(t.dtype == ltx25::StDtype::F32,
                                        t.name + " has dtype " + ltx25::dtype_name(t.dtype) + ", expected F32");
        audio_vae_detail::check_runtime(t.shape == s.shape, t.name + " shape mismatch");
        expected[s.name] = true;
        ordered.push_back(&t);
    }
    size_t in_decoder = 0;
    for (const auto& t : file.tensors())
        if (t.name.starts_with("decoder.") || t.name.starts_with("dec_in_proj.")) {
            ++in_decoder;
            audio_vae_detail::check_runtime(expected.count(t.name) != 0, "unexpected decoder tensor in checkpoint: " + t.name);
        }
    audio_vae_detail::check_runtime(in_decoder == specs.size(), "decoder tensor count mismatch");
}

// Reads tensor bytes with pread() only; SingleSafetensorsFile's mapping is used solely for header validation.
class MiniMaxH3AudioPreadReader {
public:
    explicit MiniMaxH3AudioPreadReader(const std::string& path) : path_(path), fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        audio_vae_detail::check_runtime(fd_ >= 0, "cannot open audio checkpoint for pread: " + path);
    }
    ~MiniMaxH3AudioPreadReader() { ::close(fd_); }
    MiniMaxH3AudioPreadReader(const MiniMaxH3AudioPreadReader&) = delete;
    MiniMaxH3AudioPreadReader& operator=(const MiniMaxH3AudioPreadReader&) = delete;

    void read(const ltx25::StTensor& t, uint64_t first, void* dst, size_t n) const {
        if (first > t.bytes || n > t.bytes - first)
            throw std::out_of_range("MiniMax-H3 audio VAE: read range outside tensor " + t.name);
        for (size_t done = 0; done < n;) {
            const ssize_t got = ::pread(fd_, static_cast<std::byte*>(dst) + done, n - done, static_cast<off_t>(t.offset + first + done));
            if (got < 0 && errno == EINTR) continue;
            audio_vae_detail::check_runtime(got > 0, "unexpected end of tensor " + t.name);
            done += static_cast<size_t>(got);
        }
        if (n > 0) (void)::posix_fadvise(fd_, static_cast<off_t>(t.offset + first), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
    }

private:
    std::string path_;
    int fd_;
};

#ifndef B70_SHARED_HOST_ONLY
// ---------------------------------------------------------------------------------------------------------------------
// GPU runner (strict FP32)
// ---------------------------------------------------------------------------------------------------------------------
struct MiniMaxH3AudioVaeOptions {
    size_t upload_chunk = ltx25::kLtx25UploadChunk; // multiple of 64 and <= 16 MiB
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
    std::shared_ptr<ltx25::AsyncErrorLatch> async_latch; // required non-null; matching the queue's async handler latch
};

sycl::queue make_minimax_h3_audio_vae_queue(const sycl::device& device, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch);

// Decodes [batch, latent_channels, T_a] latents (mono per batch item, stereo as batch=2) into [batch, 1, T_a*hop] FP32 in [-1, 1].
// Use audio_vae_permute_1_0_2() on downloaded host data for [1, 2, N] stereo. Device memory is allocated once in the
// constructor for max_audio_frames and max_batch. Not thread-safe.
class MiniMaxH3AudioVaeRunner {
public:
    MiniMaxH3AudioVaeRunner(const sycl::queue& queue, const std::string& safetensors_path, const MiniMaxH3AudioVaeConfig& config = {},
                            int max_audio_frames = 512, int max_batch = 2, const MiniMaxH3AudioVaeOptions& options = {});
    ~MiniMaxH3AudioVaeRunner();
    MiniMaxH3AudioVaeRunner(const MiniMaxH3AudioVaeRunner&) = delete;
    MiniMaxH3AudioVaeRunner& operator=(const MiniMaxH3AudioVaeRunner&) = delete;

    // `latents` is [batch, latent_channels, T_a] contiguous. When input_denormalized is false (default), applies
    // latents*latents_std + latents_mean before the decoder. Returns [batch, 1, total_output_length(T_a)] FP32.
    AudioTensor decode(const float* latents, int batch, int t_a, bool input_denormalized = false);

    uint64_t device_bytes() const { return device_bytes_; }
    const MiniMaxH3AudioVaeConfig& config() const { return cfg_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    sycl::queue q_;
    std::shared_ptr<ltx25::AsyncErrorLatch> latch_;
    MiniMaxH3AudioVaeConfig cfg_;
    int max_audio_frames_ = 0, max_batch_ = 0;
    uint64_t device_bytes_ = 0;
    bool quarantined_ = false;

    void check_async(const char* where) const;
};

std::unique_ptr<MiniMaxH3AudioVaeRunner> make_minimax_h3_audio_vae_runner(const sycl::queue& queue,
                                                                         const std::string& safetensors_path,
                                                                         const MiniMaxH3AudioVaeConfig& config = {},
                                                                         int max_audio_frames = 512, int max_batch = 2,
                                                                         const MiniMaxH3AudioVaeOptions& options = {});
#endif // B70_SHARED_HOST_ONLY

#ifdef B70_SHARED_HOST_ONLY
// ---------------------------------------------------------------------------------------------------------------------
// Host-only synthetic CPU reference for small configs
// ---------------------------------------------------------------------------------------------------------------------
struct AudioAmpBlockHost {
    int channels = 0;
    int kernel_size = 0;
    std::vector<int> dilations;
    std::vector<std::vector<float>> convs1_w, convs1_b, convs2_w, convs2_b; // weight-normed [C, C, k] and [C]
    std::vector<std::vector<float>> alpha_log, beta_log;                     // 2*ndil vectors of [C]
    std::vector<std::vector<float>> up_filter, down_filter;                  // 2*ndil vectors of [KA]
};

struct AudioVaeHostWeights {
    std::vector<float> dec_in_w, dec_in_b;
    std::vector<float> conv_pre_w, conv_pre_b;
    std::vector<std::vector<float>> ups_w, ups_b;
    std::vector<AudioAmpBlockHost> resblocks; // size num_stages * num_kernels
    std::vector<float> post_alpha_log, post_beta_log, post_up_filter, post_down_filter;
    std::vector<float> conv_post_w;           // [1, C_last, 7] weight-normed, no bias

    static AudioVaeHostWeights synthetic(const MiniMaxH3AudioVaeConfig& cfg, uint32_t seed = 777u) {
        AudioVaeHostWeights w;
        uint32_t state = seed ? seed : 0x1234567u;
        auto rnd = [&]() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return static_cast<float>((static_cast<double>(state) / 4294967296.0) - 0.5);
        };
        auto vec = [&](size_t n, double s, double off = 0.0) {
            std::vector<float> v(n);
            for (auto& x : v) x = static_cast<float>(rnd() * s + off);
            return v;
        };
        auto wn = [&](int rows, size_t per_row) {
            auto v = vec(rows * per_row, 1.0);
            auto g = vec(static_cast<size_t>(rows), 0.4, 0.5);
            return weight_norm_f32(v, g, static_cast<size_t>(rows), per_row);
        };
        const int LD = cfg.latent_dim, LC = cfg.latent_channels, D0 = cfg.decoder_dim;
        w.dec_in_w = vec(static_cast<size_t>(LD) * LC, 0.3 / LC);
        w.dec_in_b = vec(LD, 0.02);
        w.conv_pre_w = wn(D0, static_cast<size_t>(LD) * 7);
        w.conv_pre_b = vec(D0, 0.02);
        for (int i = 0; i < cfg.num_stages(); ++i) {
            const int cin = cfg.stage_in_channels(i), cout = cfg.stage_out_channels(i), k = cfg.decoder_kernel_sizes[static_cast<size_t>(i)];
            w.ups_w.push_back(wn(cin, static_cast<size_t>(cout) * k)); // [C_in, C_out, k], per-row norm over C_out*k
            w.ups_b.push_back(vec(cout, 0.02));
        }
        w.resblocks.resize(static_cast<size_t>(cfg.num_stages() * cfg.num_kernels()));
        for (int i = 0; i < cfg.num_stages(); ++i)
            for (int j = 0; j < cfg.num_kernels(); ++j) {
                AudioAmpBlockHost& rb = w.resblocks[static_cast<size_t>(i * cfg.num_kernels() + j)];
                const int C = cfg.stage_out_channels(i);
                const int k = cfg.resblock_kernel_sizes[static_cast<size_t>(j)];
                const auto& dils = cfg.resblock_dilation_sizes[static_cast<size_t>(j)];
                rb.channels = C;
                rb.kernel_size = k;
                rb.dilations = dils;
                for (size_t d = 0; d < dils.size(); ++d) {
                    rb.convs1_w.push_back(wn(C, static_cast<size_t>(C) * k));
                    rb.convs1_b.push_back(vec(C, 0.01));
                    rb.convs2_w.push_back(wn(C, static_cast<size_t>(C) * k));
                    rb.convs2_b.push_back(vec(C, 0.01));
                }
                for (size_t a = 0; a < 2 * dils.size(); ++a) {
                    rb.alpha_log.push_back(vec(C, 0.2, -0.5));
                    rb.beta_log.push_back(vec(C, 0.2, 0.5));
                    rb.up_filter.push_back(audio_activation_filter(cfg.activation_ratio, cfg.activation_kernel_size));
                    rb.down_filter.push_back(audio_activation_filter(cfg.activation_ratio, cfg.activation_kernel_size));
                }
            }
        const int CL = cfg.last_channels();
        w.post_alpha_log = vec(CL, 0.2, -0.5);
        w.post_beta_log = vec(CL, 0.2, 0.5);
        w.post_up_filter = audio_activation_filter(cfg.activation_ratio, cfg.activation_kernel_size);
        w.post_down_filter = audio_activation_filter(cfg.activation_ratio, cfg.activation_kernel_size);
        w.conv_post_w = wn(1, static_cast<size_t>(CL) * 7);
        return w;
    }
};

namespace audio_vae_detail {
inline AudioTensor activation1d_cpu(const AudioTensor& x, const std::vector<float>& alpha_log, const std::vector<float>& beta_log,
                                    const std::vector<float>& up_filter, const std::vector<float>& down_filter,
                                    const MiniMaxH3AudioVaeConfig& cfg) {
    AudioTensor u = audio_upsample1d_cpu(x, up_filter, cfg.activation_ratio);
    AudioTensor s = audio_snake_beta_cpu(u, alpha_log, beta_log);
    AudioTensor d = audio_downsample1d_cpu(s, down_filter, cfg.activation_ratio);
    check(d.l == x.l && d.b == x.b && d.c == x.c, "Activation1d failed to preserve shape");
    return d;
}

inline AudioTensor amp_block_cpu(const AudioTensor& x, const AudioAmpBlockHost& rb, const MiniMaxH3AudioVaeConfig& cfg) {
    AudioTensor cur = x;
    const size_t ndil = rb.dilations.size();
    check(rb.channels == x.c && ndil > 0 && rb.convs1_w.size() == ndil && rb.convs2_w.size() == ndil &&
              rb.convs1_b.size() == ndil && rb.convs2_b.size() == ndil && rb.alpha_log.size() == 2 * ndil &&
              rb.beta_log.size() == 2 * ndil && rb.up_filter.size() == 2 * ndil && rb.down_filter.size() == 2 * ndil,
          "AMP block weight structure mismatch");
    for (size_t p = 0; p < ndil; ++p) {
        AudioTensor a = activation1d_cpu(cur, rb.alpha_log[2 * p], rb.beta_log[2 * p], rb.up_filter[2 * p], rb.down_filter[2 * p], cfg);
        const int k = rb.kernel_size, d = rb.dilations[p];
        const int pad1 = (k * d - d) / 2;
        AudioTensor c1 = audio_conv1d_cpu(a, rb.convs1_w[p], rb.convs1_b[p], 1, d, pad1, rb.channels);
        AudioTensor b = activation1d_cpu(c1, rb.alpha_log[2 * p + 1], rb.beta_log[2 * p + 1], rb.up_filter[2 * p + 1],
                                         rb.down_filter[2 * p + 1], cfg);
        AudioTensor c2 = audio_conv1d_cpu(b, rb.convs2_w[p], rb.convs2_b[p], 1, 1, (k - 1) / 2, rb.channels);
        check(c2.l == x.l, "AMP residual length changed");
        for (size_t i = 0; i < cur.data.size(); ++i) cur.data[i] = cur.data[i] + c2.data[i];
    }
    return cur;
}
} // namespace audio_vae_detail

// Full CPU BigVGAN reference: denorm (unless input_denormalized) -> dec_in_proj -> conv_pre -> 7 upsample stages with 3
// averaged AMP blocks -> activation_post -> conv_post (no bias) -> clamp(-1, 1). Output [B, 1, total_output_length(T_a)].
inline AudioTensor audio_vae_decode_cpu(const AudioTensor& latents_raw, const MiniMaxH3AudioVaeConfig& cfg,
                                        const AudioVaeHostWeights& w, bool input_denormalized = false) {
    cfg.validate();
    audio_vae_detail::check(latents_raw.c == cfg.latent_channels && latents_raw.l > 0, "audio latent shape mismatch");
    audio_vae_detail::check(w.ups_w.size() == static_cast<size_t>(cfg.num_stages()) &&
                                w.resblocks.size() == static_cast<size_t>(cfg.num_stages() * cfg.num_kernels()),
                            "CPU weights stage count mismatch");
    AudioTensor z = latents_raw;
    if (!input_denormalized)
        for (int b = 0; b < z.b; ++b)
            for (int c = 0; c < z.c; ++c)
                for (int t = 0; t < z.l; ++t) z.at(b, c, t) = z.at(b, c, t) * cfg.latents_std[c] + cfg.latents_mean[c];

    AudioTensor cur = audio_conv1d_cpu(z, w.dec_in_w, w.dec_in_b, 1, 1, 0, cfg.latent_dim);
    cur = audio_conv1d_cpu(cur, w.conv_pre_w, w.conv_pre_b, 1, 1, 3, cfg.decoder_dim);
    for (int i = 0; i < cfg.num_stages(); ++i) {
        const int k = cfg.decoder_kernel_sizes[static_cast<size_t>(i)], r = cfg.decoder_rates[static_cast<size_t>(i)];
        const int cout = cfg.stage_out_channels(i);
        AudioTensor up = audio_conv_transpose1d_cpu(cur, w.ups_w[static_cast<size_t>(i)], w.ups_b[static_cast<size_t>(i)], r, 1, (k - r) / 2,
                                                    0, cout);
        audio_vae_detail::check(up.l == cfg.upsample_out_length(i, cur.l), "stage upsample length mismatch");
        AudioTensor acc(up.b, up.c, up.l);
        for (int j = 0; j < cfg.num_kernels(); ++j) {
            const AudioTensor blk = audio_vae_detail::amp_block_cpu(
                up, w.resblocks[static_cast<size_t>(i * cfg.num_kernels() + j)], cfg);
            for (size_t n = 0; n < acc.data.size(); ++n) acc.data[n] += blk.data[n];
        }
        for (float& v : acc.data) v = v / static_cast<float>(cfg.num_kernels());
        cur = std::move(acc);
    }
    AudioTensor ap = audio_vae_detail::activation1d_cpu(cur, w.post_alpha_log, w.post_beta_log, w.post_up_filter,
                                                        w.post_down_filter, cfg);
    AudioTensor post = audio_conv1d_cpu(ap, w.conv_post_w, {}, 1, 1, 3, 1);
    for (float& v : post.data) v = std::min(1.0f, std::max(-1.0f, v));
    return post;
}
#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
