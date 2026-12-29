#pragma once
// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_video_vae.hpp — MiniMax-H3 video VAE decoder (AutoencoderKLMiniMaxH3, decoder only). Strict FP32 by default.
// Clean-room implementation of the released model's decoder geometry and ViT math:
//   latent denorm -> temporal chunking (clip_length=17, token_drop=3) -> pixel-space spatial tiling -> post_quant_conv
//   -> ViT decoder (proj_in, register tokens + zero cls token, RMSNorm blocks with QK-RMSNorm, split-half 3-axis RoPE with
//   rope_dim_ratio, SwiGLU FFN and LayerScale residuals, LayerNorm + proj_out + unpatchify) -> spatial tile stitching
//   -> temporal cross-fade stitching -> ImageNet denormalization to [0, 1].
// Checkpoint weights are FP32 only. Payload reads use pread() in bounded chunks (never mmap payload reads). No environment reads.
// Opt-in and lossy: MiniMaxH3VideoVaeOptions::bf16_gemm rounds the six linears of each ViT block, and their inputs, to BF16
// and runs them on XMX. Their outputs and everything else stay FP32.
//
// Kernels and the GPU runner live in minimax_h3_video_vae_tu.cpp and are compiled only without B70_SHARED_HOST_ONLY.

#include "kernels/video/xe2_video_ops.hpp"
#include "ltx25_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <unistd.h>

namespace b70::ltx25 {
struct AsyncErrorLatch; // ltx25_loader.hpp defines it only in SYCL builds
}

namespace b70::minimax_h3 {

namespace vid = b70::kernels::video;

namespace video_vae_detail {
inline void check(bool ok, const std::string& what) {
    if (!ok) throw std::invalid_argument("MiniMax-H3 video VAE: " + what);
}
inline void check_runtime(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("MiniMax-H3 video VAE: " + what);
}
inline int py_mod(int a, int m) {
    const int r = a % m;
    return r < 0 ? r + m : r;
}
inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::invalid_argument(std::string("MiniMax-H3 video VAE: overflow in ") + what);
    return a * b;
}
inline uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* what) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        throw std::invalid_argument(std::string("MiniMax-H3 video VAE: overflow in ") + what);
    return a + b;
}
inline int64_t checked_mul_i64(int64_t a, int64_t b, const char* what) {
    if (a < 0 || b < 0) throw std::invalid_argument(std::string("MiniMax-H3 video VAE: negative value in ") + what);
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a)
        throw std::invalid_argument(std::string("MiniMax-H3 video VAE: overflow in ") + what);
    return a * b;
}
} // namespace video_vae_detail

// Default normalization statistics from the released checkpoint config (24 latent channels).
inline constexpr std::array<float, 24> kMiniMaxH3VideoDefaultLatentsMean = {
    0.858090341091156f,   -0.9606591463088989f, 1.0661640167236328f,  -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f, 0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f, 0.7056031823158264f,
};
inline constexpr std::array<float, 24> kMiniMaxH3VideoDefaultLatentsStd = {
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f,  0.9653137922286987f, 1.0569885969161987f,
    0.841948926448822f,  0.7729952931404114f,  1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
    2.961095094680786f,  2.7694199085235596f,  3.0496184825897217f, 2.1088054180145264f,
    3.276226282119751f,  3.1627357006073f,    2.2816812992095947f, 2.6127843856811523f,
};

struct MiniMaxH3VideoVaeConfig {
    int latent_channels = 24;
    int out_channels = 3;
    int patch_size = 16;     // spatial_compression_ratio = prod(spatial_downsample_factors)
    int patch_size_t = 4;    // temporal_compression_ratio = prod(temporal_downsample_factors)
    int decoder_num_layers = 36;
    int decoder_num_attention_heads = 32;
    int decoder_attention_head_dim = 64;
    int decoder_num_register_tokens = 4;
    int decoder_ffn_mult = 4;
    float decoder_rope_theta = 100.0f;
    float decoder_rope_dim_ratio = 0.75f;
    float decoder_norm_eps = 1e-5f;
    int clip_length = 17;
    int token_drop = 3;
    int tile_sample_min_height = 256;
    int tile_sample_min_width = 256;
    int tile_sample_min_overlap_height = 64;
    int tile_sample_min_overlap_width = 64;
    bool use_tiling = true;
    std::vector<float> latents_mean{kMiniMaxH3VideoDefaultLatentsMean.begin(), kMiniMaxH3VideoDefaultLatentsMean.end()};
    std::vector<float> latents_std{kMiniMaxH3VideoDefaultLatentsStd.begin(), kMiniMaxH3VideoDefaultLatentsStd.end()};
    std::array<float, 3> imagenet_mean{0.485f, 0.456f, 0.406f};
    std::array<float, 3> imagenet_std{0.229f, 0.224f, 0.225f};

    int dim() const { return decoder_num_attention_heads * decoder_attention_head_dim; }
    int ffn_inner() const { return dim() * decoder_ffn_mult; }
    int proj_out_dim() const { return out_channels * patch_size_t * patch_size * patch_size; }
    int rotary_dim() const {
        return static_cast<int>(static_cast<double>(decoder_attention_head_dim) * static_cast<double>(decoder_rope_dim_ratio));
    }

    int tokens_chunk_size() const { return video_vae_detail::ceil_div(clip_length, patch_size_t); }
    int token_overlap() const { return video_vae_detail::py_mod(-token_drop, tokens_chunk_size()); }
    int frame_pre_padding() const { return video_vae_detail::py_mod(-clip_length, patch_size_t); }
    int frame_overlap() const { return std::max(token_overlap() * patch_size_t - frame_pre_padding(), 0); }

    void validate() const {
        using video_vae_detail::check;
        for (const int v : {latent_channels, out_channels, patch_size, patch_size_t, decoder_num_layers, decoder_num_attention_heads,
                            decoder_attention_head_dim, decoder_ffn_mult, clip_length, tile_sample_min_height, tile_sample_min_width})
            check(v > 0 && v <= (1 << 20), "config sizes must be in [1, 2^20]");
        check(decoder_num_register_tokens >= 0 && token_drop >= 0, "register token count and token_drop must be non-negative");
        check(tile_sample_min_overlap_height >= 0 && tile_sample_min_overlap_height < tile_sample_min_height &&
                  tile_sample_min_overlap_width >= 0 && tile_sample_min_overlap_width < tile_sample_min_width,
              "tile minimum overlaps must be in [0, tile_size)");
        check(std::isfinite(decoder_rope_theta) && decoder_rope_theta > 1.0f, "rope theta must be finite and above 1");
        check(std::isfinite(decoder_rope_dim_ratio) && decoder_rope_dim_ratio > 0.0f && decoder_rope_dim_ratio <= 1.0f,
              "rope_dim_ratio must be in (0, 1]");
        check(std::isfinite(decoder_norm_eps) && decoder_norm_eps > 0.0f, "norm eps must be positive and finite");
        const int rd = rotary_dim();
        check(rd > 0 && rd % 6 == 0 && rd <= decoder_attention_head_dim,
              "int(head_dim * rope_dim_ratio) must be divisible by 6 and <= head_dim");
        check(latents_mean.size() == static_cast<size_t>(latent_channels) && latents_std.size() == static_cast<size_t>(latent_channels),
              "latents_mean and latents_std must have latent_channels entries");
        for (int c = 0; c < latent_channels; ++c)
            check(std::isfinite(latents_mean[c]) && std::isfinite(latents_std[c]) && latents_std[c] > 0.0f,
                  "latent mean/std entries must be finite with positive std");
        for (int c = 0; c < 3; ++c)
            check(std::isfinite(imagenet_mean[c]) && std::isfinite(imagenet_std[c]) && imagenet_std[c] > 0.0f,
                  "imagenet mean/std entries must be finite with positive std");
        check(tokens_chunk_size() > 0, "tokens_chunk_size must be positive");
        check(token_drop <= tokens_chunk_size(), "token_drop must not exceed tokens_chunk_size");
        const int64_t d64 = video_vae_detail::checked_mul_i64(decoder_num_attention_heads, decoder_attention_head_dim, "dim");
        const int64_t ff64 = video_vae_detail::checked_mul_i64(d64, decoder_ffn_mult, "ffn_inner");
        const int64_t ff2_64 = video_vae_detail::checked_mul_i64(ff64, 2, "2*ffn_inner");
        const int64_t pod64 = video_vae_detail::checked_mul_i64(
            video_vae_detail::checked_mul_i64(out_channels, patch_size_t, "proj_out_dim"),
            video_vae_detail::checked_mul_i64(patch_size, patch_size, "patch_size^2"), "proj_out_dim");
        constexpr int64_t kMaxI32 = std::numeric_limits<int>::max();
        check(d64 <= kMaxI32 && ff2_64 <= kMaxI32 && pod64 <= kMaxI32, "derived config dimensions overflow int");
    }
};

// Small host 5D tensor [B, C, T, H, W] in contiguous FP32 for stitching and CPU reference math.
struct VideoVaeVolume {
    std::array<int, 5> shape{0, 0, 0, 0, 0};
    std::vector<float> data;

    VideoVaeVolume() = default;
    VideoVaeVolume(int b, int c, int t, int h, int w) : shape{b, c, t, h, w} {
        video_vae_detail::check(b > 0 && c > 0 && t > 0 && h > 0 && w > 0, "volume dimensions must be positive");
        uint64_t n = static_cast<uint64_t>(b);
        n = video_vae_detail::checked_mul_u64(n, static_cast<uint64_t>(c), "VideoVaeVolume");
        n = video_vae_detail::checked_mul_u64(n, static_cast<uint64_t>(t), "VideoVaeVolume");
        n = video_vae_detail::checked_mul_u64(n, static_cast<uint64_t>(h), "VideoVaeVolume");
        n = video_vae_detail::checked_mul_u64(n, static_cast<uint64_t>(w), "VideoVaeVolume");
        video_vae_detail::check(n <= (uint64_t{1} << 34), "volume is too large");
        data.resize(static_cast<size_t>(n));
    }

    int b() const { return shape[0]; }
    int c() const { return shape[1]; }
    int t() const { return shape[2]; }
    int h() const { return shape[3]; }
    int w() const { return shape[4]; }
    size_t size() const { return data.size(); }

    size_t offset(int ib, int ic, int it, int ih, int iw) const {
        return (((static_cast<size_t>(ib) * c() + ic) * t() + it) * h() + ih) * w() + iw;
    }
    float& at(int ib, int ic, int it, int ih, int iw) { return data[offset(ib, ic, it, ih, iw)]; }
    const float& at(int ib, int ic, int it, int ih, int iw) const { return data[offset(ib, ic, it, ih, iw)]; }
};

struct VideoVaeTileSplit {
    std::vector<int> starts;
    std::vector<int> lengths;
    std::vector<int> overlaps;
};

inline VideoVaeTileSplit video_vae_split_tiles(int length, int tile_size, int min_overlap, int spatial_ratio) {
    using video_vae_detail::check;
    check(length > 0 && tile_size > 0 && min_overlap >= 0 && min_overlap < tile_size && spatial_ratio > 0,
          "invalid tile split parameters");
    VideoVaeTileSplit out;
    if (tile_size >= length) {
        out.starts = {0};
        out.lengths = {length};
        return out;
    }
    int num_tiles = video_vae_detail::ceil_div(length, tile_size);
    while (static_cast<int64_t>(tile_size) * num_tiles - static_cast<int64_t>(min_overlap) * (num_tiles - 1) < length)
        ++num_tiles;
    out.overlaps.assign(num_tiles - 1, min_overlap);
    int64_t ov_sum = 0;
    for (const int ov : out.overlaps) ov_sum += ov;
    const int64_t remaining = static_cast<int64_t>(tile_size) * num_tiles - ov_sum - length;
    check(remaining >= 0 && remaining % spatial_ratio == 0, "tile split length must be aligned to spatial_ratio");
    for (int64_t i = 0; i < remaining / spatial_ratio; ++i)
        out.overlaps[static_cast<size_t>(i % (num_tiles - 1))] += spatial_ratio;
    out.starts.push_back(0);
    for (int i = 0; i < num_tiles - 1; ++i) out.starts.push_back(out.starts.back() + tile_size - out.overlaps[static_cast<size_t>(i)]);
    out.lengths.assign(num_tiles, tile_size);
    return out;
}

// Balanced contiguous [begin, end) partition of [0, total_tiles) across num_cards. Always returns num_cards ranges
// whose union is exactly [0, total_tiles), pairwise disjoint, with lengths differing by at most 1.
inline std::vector<std::pair<int, int>> split_tile_ranges(int total_tiles, int num_cards) {
    using video_vae_detail::check;
    check(total_tiles >= 0 && num_cards >= 1, "split_tile_ranges needs total_tiles >= 0 and num_cards >= 1");
    std::vector<std::pair<int, int>> out(static_cast<size_t>(num_cards));
    const int base = total_tiles / num_cards, rem = total_tiles % num_cards;
    int pos = 0;
    for (int c = 0; c < num_cards; ++c) {
        const int len = base + (c < rem ? 1 : 0);
        out[static_cast<size_t>(c)] = {pos, pos + len};
        pos += len;
    }
    return out;
}

// Exact _blend along `axis` (0..4): cross-fade over the last min(a, b, blend_extent) positions of `a` and first of `b`,
// then append the rest of `b`. Output has the shape of `b`.
inline VideoVaeVolume video_vae_blend(const VideoVaeVolume& a, const VideoVaeVolume& b, int blend_extent, int axis) {
    using video_vae_detail::check;
    check(axis >= 0 && axis < 5 && blend_extent >= 0, "blend axis or extent out of range");
    for (int d = 0; d < 5; ++d)
        if (d != axis) check(a.shape[d] == b.shape[d], "blend inputs must match on non-blended axes");
    const int be = std::min({a.shape[axis], b.shape[axis], blend_extent});
    const int dim_a = a.shape[axis], dim_b = b.shape[axis];
    VideoVaeVolume out = b;
    const size_t inner = [&] {
        size_t n = 1;
        for (int d = axis + 1; d < 5; ++d) n *= static_cast<size_t>(b.shape[d]);
        return n;
    }();
    size_t outer = 1;
    for (int d = 0; d < axis; ++d) outer *= static_cast<size_t>(b.shape[d]);
    const size_t stride_a = static_cast<size_t>(dim_a) * inner, stride_b = static_cast<size_t>(dim_b) * inner;
    for (size_t o = 0; o < outer; ++o) {
        const float* pa = a.data.data() + o * stride_a;
        const float* pb = b.data.data() + o * stride_b;
        float* po = out.data.data() + o * stride_b;
        for (int p = 0; p < be; ++p) {
            const float wb = static_cast<float>(p) / static_cast<float>(be); // be > 0 whenever p is in [0, be)
            const float wa = 1.0f - wb;
            for (size_t k = 0; k < inner; ++k)
                po[static_cast<size_t>(p) * inner + k] =
                    pa[static_cast<size_t>(dim_a - be + p) * inner + k] * wa + pb[static_cast<size_t>(p) * inner + k] * wb;
        }
        for (int p = be; p < dim_b; ++p)
            std::copy_n(pb + static_cast<size_t>(p) * inner, inner, po + static_cast<size_t>(p) * inner);
    }
    return out;
}

inline VideoVaeVolume video_vae_crop(const VideoVaeVolume& x, int t0, int t1, int h0, int h1, int w0, int w1) {
    using video_vae_detail::check;
    check(0 <= t0 && t0 < t1 && t1 <= x.t() && 0 <= h0 && h0 < h1 && h1 <= x.h() && 0 <= w0 && w0 < w1 && w1 <= x.w(),
          "crop bounds invalid");
    VideoVaeVolume out(x.b(), x.c(), t1 - t0, h1 - h0, w1 - w0);
    for (int b = 0; b < x.b(); ++b)
        for (int c = 0; c < x.c(); ++c)
            for (int t = t0; t < t1; ++t)
                for (int h = h0; h < h1; ++h) {
                    const float* src = x.data.data() + x.offset(b, c, t, h, w0);
                    float* dst = out.data.data() + out.offset(b, c, t - t0, h - h0, 0);
                    std::copy_n(src, w1 - w0, dst);
                }
    return out;
}

// Exact _stitch_tiles over a rows x cols grid of tiles (row-major). Corner tiles blend vertically with the ORIGINAL
// tiles[i-1][j] and then horizontally with the ORIGINAL tiles[i][j-1], matching the reference's non-mutating rebinding.
inline VideoVaeVolume video_vae_stitch_tiles(const std::vector<VideoVaeVolume>& tiles, int rows, int cols,
                                            const std::vector<int>& height_overlaps, const std::vector<int>& width_overlaps) {
    using video_vae_detail::check;
    check(rows > 0 && cols > 0 &&
              tiles.size() == video_vae_detail::checked_mul_u64(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), "tile grid"),
          "tile grid count mismatch");
    check(height_overlaps.size() == static_cast<size_t>(std::max(rows - 1, 0)) &&
              width_overlaps.size() == static_cast<size_t>(std::max(cols - 1, 0)),
          "tile overlap count mismatch");
    const int B = tiles[0].b(), C = tiles[0].c(), T = tiles[0].t();
    for (const auto& t : tiles) check(t.b() == B && t.c() == C && t.t() == T, "tiles must share B, C and T");

    for (const auto& s : tiles)
        check(s.h() > 0 && s.w() > 0, "tiles must be non-empty");
    for (int i = 0; i < rows; ++i) {
        const int row_h = tiles[static_cast<size_t>(i) * static_cast<size_t>(cols)].h();
        for (int j = 1; j < cols; ++j)
            check(tiles[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)].h() == row_h,
                  "tiles in the same row must share height");
    }
    for (int j = 0; j < cols; ++j) {
        const int col_w = tiles[static_cast<size_t>(j)].w();
        for (int i = 1; i < rows; ++i)
            check(tiles[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)].w() == col_w,
                  "tiles in the same column must share width");
    }
    int64_t out_h64 = 0, out_w64 = 0;
    for (int i = 0; i < rows; ++i) {
        const int hv = i < rows - 1 ? height_overlaps[static_cast<size_t>(i)] : 0;
        check(hv >= 0 && tiles[static_cast<size_t>(i) * static_cast<size_t>(cols)].h() > hv, "tile height overlap out of range");
        out_h64 += tiles[static_cast<size_t>(i) * static_cast<size_t>(cols)].h() - hv;
    }
    for (int j = 0; j < cols; ++j) {
        const int wv = j < cols - 1 ? width_overlaps[static_cast<size_t>(j)] : 0;
        check(wv >= 0 && tiles[static_cast<size_t>(j)].w() > wv, "tile width overlap out of range");
        out_w64 += tiles[static_cast<size_t>(j)].w() - wv;
    }
    check(out_h64 <= std::numeric_limits<int>::max() && out_w64 <= std::numeric_limits<int>::max(), "stitched output overflows int");
    const int out_h = static_cast<int>(out_h64), out_w = static_cast<int>(out_w64);

    VideoVaeVolume out(B, C, T, out_h, out_w);
    int y_base = 0;
    for (int i = 0; i < rows; ++i) {
        std::vector<VideoVaeVolume> kept;
        kept.reserve(static_cast<size_t>(cols));
        for (int j = 0; j < cols; ++j) {
            VideoVaeVolume cur = tiles[static_cast<size_t>(i * cols + j)];
            if (i > 0) cur = video_vae_blend(tiles[static_cast<size_t>((i - 1) * cols + j)], cur, height_overlaps[static_cast<size_t>(i - 1)], 3);
            if (j > 0) cur = video_vae_blend(tiles[static_cast<size_t>(i * cols + j - 1)], cur, width_overlaps[static_cast<size_t>(j - 1)], 4);
            const int h_end = cur.h() - (i < rows - 1 ? height_overlaps[static_cast<size_t>(i)] : 0);
            const int w_end = cur.w() - (j < cols - 1 ? width_overlaps[static_cast<size_t>(j)] : 0);
            cur = video_vae_crop(cur, 0, cur.t(), 0, h_end, 0, w_end);
            kept.push_back(std::move(cur));
        }
        int x_base = 0;
        for (const auto& piece : kept) {
            for (int b = 0; b < B; ++b)
                for (int c = 0; c < C; ++c)
                    for (int t = 0; t < T; ++t)
                        for (int h = 0; h < piece.h(); ++h)
                            std::copy_n(piece.data.data() + piece.offset(b, c, t, h, 0), piece.w(),
                                        out.data.data() + out.offset(b, c, t, y_base + h, x_base));
            x_base += piece.w();
        }
        y_base += kept[0].h();
    }
    return out;
}

// Unpatchify [B, T_l*H_l*W_l, out_channels*patch_t*patch*patch] (token-major grid) to [B, out_channels, T_l*pt, H_l*p, W_l*p].
inline VideoVaeVolume video_vae_unpatchify(const float* tokens, int batch, int t_lat, int h_lat, int w_lat, int out_channels,
                                          int patch_t, int patch) {
    using video_vae_detail::check;
    check(tokens != nullptr && batch > 0 && t_lat > 0 && h_lat > 0 && w_lat > 0 && out_channels > 0 && patch_t > 0 && patch > 0,
          "invalid unpatchify arguments");
    VideoVaeVolume out(batch, out_channels, t_lat * patch_t, h_lat * patch, w_lat * patch);
    for (int b = 0; b < batch; ++b)
        for (int t = 0; t < t_lat; ++t)
            for (int h = 0; h < h_lat; ++h)
                for (int w = 0; w < w_lat; ++w) {
                    const size_t tok = (static_cast<size_t>(t) * static_cast<size_t>(h_lat) + static_cast<size_t>(h)) *
                                           static_cast<size_t>(w_lat) +
                                       static_cast<size_t>(w);
                    const size_t patches = static_cast<size_t>(t_lat) * static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat);
                    const size_t pod = static_cast<size_t>(out_channels) * static_cast<size_t>(patch_t) *
                                       static_cast<size_t>(patch) * static_cast<size_t>(patch);
                    const size_t row_off = (static_cast<size_t>(b) * patches + tok) * pod;
                    for (int c = 0; c < out_channels; ++c)
                        for (int dt = 0; dt < patch_t; ++dt)
                            for (int py = 0; py < patch; ++py) {
                                const float* src = tokens + row_off + static_cast<size_t>(((c * patch_t + dt) * patch + py) * patch);
                                float* dst = out.data.data() + out.offset(b, c, t * patch_t + dt, h * patch + py, w * patch);
                                std::copy_n(src, patch, dst);
                            }
                }
    return out;
}

inline void video_vae_imagenet_denorm(VideoVaeVolume& video, const std::array<float, 3>& mean, const std::array<float, 3>& std_) {
    using video_vae_detail::check;
    check(video.c() == 3, "ImageNet denormalization expects 3 channels");
    for (int b = 0; b < video.b(); ++b)
        for (int c = 0; c < 3; ++c)
            for (int t = 0; t < video.t(); ++t)
                for (int h = 0; h < video.h(); ++h) {
                    float* p = video.data.data() + video.offset(b, c, t, h, 0);
                    for (int w = 0; w < video.w(); ++w) {
                        const float v = p[w] * std_[c] + mean[c];
                        p[w] = std::min(std::max(v, 0.0f), 1.0f);
                    }
                }
}

// ---------------------------------------------------------------------------------------------------------------------
// Temporal chunking plan and stitching (exact _decode mirror)
// ---------------------------------------------------------------------------------------------------------------------
struct VideoTemporalPlan {
    int t_lat = 0;              // original (unpadded) latent frames
    int tokens_chunk_size = 0;
    int token_overlap = 0;
    int token_drop = 0;
    int temporal_ratio = 0;
    int chunk_num_frames = 0;
    int frame_pre_padding = 0;
    int frame_overlap = 0;
    int pad_tokens = 0;
    int padded_tokens = 0;
    int num_chunks = 0;
};

inline VideoTemporalPlan video_vae_temporal_plan(int t_lat, const MiniMaxH3VideoVaeConfig& cfg) {
    cfg.validate();
    using video_vae_detail::check;
    check(t_lat > 0, "latent frame count must be positive");
    VideoTemporalPlan p;
    p.t_lat = t_lat;
    p.tokens_chunk_size = cfg.tokens_chunk_size();
    p.token_overlap = cfg.token_overlap();
    p.token_drop = cfg.token_drop;
    p.temporal_ratio = cfg.patch_size_t;
    p.chunk_num_frames = p.tokens_chunk_size * p.temporal_ratio;
    p.frame_pre_padding = cfg.frame_pre_padding();
    p.frame_overlap = cfg.frame_overlap();
    const int num_tokens = t_lat + cfg.token_drop;
    p.pad_tokens = video_vae_detail::py_mod(-num_tokens, p.tokens_chunk_size);
    p.padded_tokens = t_lat + p.pad_tokens;
    p.num_chunks = (num_tokens + p.pad_tokens) / p.tokens_chunk_size - (cfg.token_drop > 0 ? 1 : 0);
    check(p.num_chunks >= 1, "latent length yields zero temporal chunks");
    return p;
}

// Latent frame count for temporal chunk `i` after repeat-last-frame padding and slice clamping.
inline int video_vae_chunk_latent_frames(const VideoTemporalPlan& p, int chunk_idx) {
    video_vae_detail::check(chunk_idx >= 0 && chunk_idx < p.num_chunks, "temporal chunk index out of range");
    const int start = chunk_idx * p.tokens_chunk_size;
    const int want = p.tokens_chunk_size + p.token_overlap;
    const int avail = std::min(p.padded_tokens, start + want) - start;
    return std::max(avail, 0);
}

// Accumulates per-chunk decoded spatially-stitched volumes in temporal order and applies exact reference temporal stitching.
class VideoTemporalStitcher {
public:
    VideoTemporalStitcher(const MiniMaxH3VideoVaeConfig& cfg, int t_lat) : cfg_(cfg), plan_(video_vae_temporal_plan(t_lat, cfg)) {}

    const VideoTemporalPlan& plan() const { return plan_; }
    int next_chunk() const { return next_; }

    // Feeds the spatially stitched decode of clip `next_chunk()` (shape [B, out_c, T_clip_pix, H, W]).
    void push(const VideoVaeVolume& clip) {
        using video_vae_detail::check;
        check(next_ < plan_.num_chunks, "too many temporal chunks pushed");
        check(clip.t() == video_vae_chunk_latent_frames(plan_, next_) * plan_.temporal_ratio, "decoded clip temporal size mismatch");
        if (next_ == 0) {
            B_ = clip.b();
            C_ = clip.c();
            H_ = clip.h();
            W_ = clip.w();
        } else {
            check(clip.b() == B_ && clip.c() == C_ && clip.h() == H_ && clip.w() == W_, "chunk spatial or batch dims changed");
        }
        for (int j = 0; j < (plan_.token_drop > 0 ? 2 : 1); ++j) {
            const int fs = j * plan_.chunk_num_frames;
            check(fs < clip.t(), "temporal sub-chunk start beyond decoded clip");
            const int avail = std::min(plan_.chunk_num_frames, clip.t() - fs);
            const int trim = std::min(plan_.frame_pre_padding, avail);
            VideoVaeVolume part = video_vae_crop(clip, fs + trim, fs + avail, 0, H_, 0, W_);
            check(part.t() > 0, "temporal sub-chunk became empty after pre-padding trim");
            if (j == 0) {
                if (has_overlap_) part = video_vae_blend(overlap_, part, plan_.frame_overlap, 2);
                segments_.push_back(std::move(part));
            } else {
                overlap_ = std::move(part);
                has_overlap_ = true;
            }
        }
        ++next_;
    }

    // Concatenates accumulated segments and trims trailing pad-token pixel frames. Returns ImageNet-normalized [B,3,T,H,W].
    VideoVaeVolume finish(bool apply_imagenet_denorm = true) const {
        using video_vae_detail::check;
        check(next_ == plan_.num_chunks, "not all temporal chunks were pushed");
        int total_t = has_overlap_ ? overlap_.t() : 0;
        for (const auto& s : segments_) total_t += s.t();
        int pad_frames = 0;
        if (plan_.pad_tokens > 0) {
            const int intra_tail = cfg_.clip_length % cfg_.patch_size_t;
            const int before_pad = plan_.t_lat; // z.shape[2] after in-place padding minus pad_tokens
            for (int k = 0; k < plan_.pad_tokens; ++k)
                pad_frames += (intra_tail != 0 && (before_pad + k) % plan_.tokens_chunk_size == 0) ? intra_tail : plan_.temporal_ratio;
        }
        const int final_t = total_t - pad_frames;
        check(final_t > 0 && final_t <= total_t, "trimmed temporal output length is invalid");
        VideoVaeVolume out(B_, C_, final_t, H_, W_);
        int dst_t = 0;
        auto append = [&](const VideoVaeVolume& v, int frames) {
            // Upstream concatenates segments then slices dec[:, :, :-pad_frames]: keep only the first final_t frames.
            const int to_copy = std::min(frames, std::max(final_t - dst_t, 0));
            for (int b = 0; b < B_; ++b)
                for (int c = 0; c < C_; ++c)
                    for (int t = 0; t < to_copy; ++t)
                        std::copy_n(v.data.data() + v.offset(b, c, t, 0, 0), static_cast<size_t>(H_) * static_cast<size_t>(W_),
                                    out.data.data() + out.offset(b, c, dst_t + t, 0, 0));
            dst_t += to_copy;
        };
        for (const auto& s : segments_) append(s, s.t());
        if (has_overlap_) append(overlap_, overlap_.t());
        check(dst_t == final_t, "internal temporal stitch length mismatch");
        if (apply_imagenet_denorm) video_vae_imagenet_denorm(out, cfg_.imagenet_mean, cfg_.imagenet_std);
        return out;
    }

private:
    MiniMaxH3VideoVaeConfig cfg_;
    VideoTemporalPlan plan_;
    int next_ = 0;
    int B_ = 0, C_ = 0, H_ = 0, W_ = 0;
    bool has_overlap_ = false;
    VideoVaeVolume overlap_;
    std::vector<VideoVaeVolume> segments_;
};

// ---------------------------------------------------------------------------------------------------------------------
// RoPE tables: 3 axes, cell-center coordinates 2*((idx+0.5)/len)-1 in (-1, 1) * 2*pi, theta base, angles concatenated
// axis-major and duplicated; first `rotary_dim` head channels rotate in split-half pairs (j, j + rot_half), remaining pass.
// ---------------------------------------------------------------------------------------------------------------------
struct VideoVaeRopeTables {
    int rotary_dim = 0;
    int rot_half = 0;
    int tokens = 0;
    std::vector<float> cos, sin; // [tokens, rot_half]
};

inline VideoVaeRopeTables video_vae_build_rope(int t_lat, int h_lat, int w_lat, int rotary_dim, float theta, int suffix_tokens) {
    using video_vae_detail::check;
    check(t_lat > 0 && h_lat > 0 && w_lat > 0 && rotary_dim > 0 && rotary_dim % 6 == 0 && theta > 1.0f && suffix_tokens >= 0,
          "invalid RoPE parameters");
    const int64_t patches64 = video_vae_detail::checked_mul_i64(
        video_vae_detail::checked_mul_i64(t_lat, h_lat, "RoPE patches"), w_lat, "RoPE patches");
    const int64_t tokens64 = patches64 + suffix_tokens;
    check(tokens64 <= std::numeric_limits<int>::max(), "RoPE token count overflows int");
    VideoVaeRopeTables r;
    r.rotary_dim = rotary_dim;
    r.rot_half = rotary_dim / 2;
    r.tokens = static_cast<int>(tokens64);
    const size_t total = static_cast<size_t>(r.tokens) * static_cast<size_t>(r.rot_half);
    r.cos.resize(total);
    r.sin.resize(total);
    const int fpa = r.rot_half / 3; // frequencies per axis (dim/(2*num_axes))
    const float step = 6.0f / static_cast<float>(rotary_dim);
    const double pi = 3.14159265358979323846;
    const int patches = static_cast<int>(patches64);
    for (int tok = 0; tok < r.tokens; ++tok) {
        double pos[3] = {0.0, 0.0, 0.0};
        if (tok < patches) {
            const int t = tok / (h_lat * w_lat), h = (tok / w_lat) % h_lat, w = tok % w_lat;
            pos[0] = 2.0 * ((static_cast<double>(t) + 0.5) / t_lat) - 1.0;
            pos[1] = 2.0 * ((static_cast<double>(h) + 0.5) / h_lat) - 1.0;
            pos[2] = 2.0 * ((static_cast<double>(w) + 0.5) / w_lat) - 1.0;
        }
        for (int a = 0; a < 3; ++a)
            for (int f = 0; f < fpa; ++f) {
                const float exponent = static_cast<float>(f) * step;
                const float inv_freq = 1.0f / std::pow(theta, exponent);
                const float ang = static_cast<float>(2.0 * pi * pos[a]) * inv_freq;
                const size_t idx = static_cast<size_t>(tok) * static_cast<size_t>(r.rot_half) + static_cast<size_t>(a * fpa + f);
                r.cos[idx] = std::cos(ang);
                r.sin[idx] = std::sin(ang);
            }
    }
    return r;
}

inline void video_vae_apply_rope_cpu(float* x, int tokens, int heads, int head_dim, const VideoVaeRopeTables& rope) {
    using video_vae_detail::check;
    check(x != nullptr && tokens == rope.tokens && heads > 0 && head_dim >= rope.rotary_dim && rope.rot_half > 0,
          "RoPE input shape mismatch");
    for (int tok = 0; tok < tokens; ++tok)
        for (int h = 0; h < heads; ++h) {
            float* row = x + (static_cast<size_t>(tok) * heads + h) * head_dim;
            for (int j = 0; j < rope.rot_half; ++j) {
                const size_t ti = static_cast<size_t>(tok * rope.rot_half + j);
                const float a = row[j], b = row[j + rope.rot_half];
                const float c = rope.cos[ti], s = rope.sin[ti];
                row[j] = a * c - b * s;
                row[j + rope.rot_half] = b * c + a * s;
            }
        }
}

// ---------------------------------------------------------------------------------------------------------------------
// Checkpoint tensor specs, multi-shard index resolution and bounded pread() reader (host side, no SYCL needed)
// ---------------------------------------------------------------------------------------------------------------------
struct VideoVaeTensorSpec {
    std::string name;
    std::vector<int64_t> shape;
};

inline std::vector<VideoVaeTensorSpec> minimax_h3_video_vae_tensor_specs(const MiniMaxH3VideoVaeConfig& cfg) {
    cfg.validate();
    std::vector<VideoVaeTensorSpec> out;
    const int C = cfg.latent_channels, D = cfg.dim(), H = cfg.decoder_num_attention_heads, HD = cfg.decoder_attention_head_dim;
    const int FF2 = 2 * cfg.ffn_inner(), FF = cfg.ffn_inner(), POD = cfg.proj_out_dim();
    out.push_back({"post_quant_conv.weight", {C, C, 1, 1, 1}});
    out.push_back({"post_quant_conv.bias", {C}});
    out.push_back({"decoder.proj_in.weight", {D, C}});
    out.push_back({"decoder.proj_in.bias", {D}});
    out.push_back({"decoder.register_tokens", {1, cfg.decoder_num_register_tokens, D}});
    out.push_back({"decoder.norm_out.weight", {D}});
    out.push_back({"decoder.norm_out.bias", {D}});
    out.push_back({"decoder.proj_out.weight", {POD, D}});
    out.push_back({"decoder.proj_out.bias", {POD}});
    for (int b = 0; b < cfg.decoder_num_layers; ++b) {
        const std::string p = "decoder.transformer_blocks." + std::to_string(b) + ".";
        out.push_back({p + "norm1.weight", {D}});
        out.push_back({p + "norm2.weight", {D}});
        out.push_back({p + "scale1", {D}});
        out.push_back({p + "scale2", {D}});
        out.push_back({p + "attn.to_q.weight", {H * HD, D}});
        out.push_back({p + "attn.to_q.bias", {H * HD}});
        out.push_back({p + "attn.to_k.weight", {H * HD, D}});
        out.push_back({p + "attn.to_k.bias", {H * HD}});
        out.push_back({p + "attn.to_v.weight", {H * HD, D}});
        out.push_back({p + "attn.to_v.bias", {H * HD}});
        out.push_back({p + "attn.to_out.0.weight", {D, H * HD}});
        out.push_back({p + "attn.to_out.0.bias", {D}});
        out.push_back({p + "ff.net.0.proj.weight", {FF2, D}});
        out.push_back({p + "ff.net.0.proj.bias", {FF2}});
        out.push_back({p + "ff.net.2.weight", {D, FF}});
        out.push_back({p + "ff.net.2.bias", {D}});
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Where every tensor lives on the card (host-only arithmetic, so it can be tested without a GPU)
// ---------------------------------------------------------------------------------------------------------------------
// The weights and biases of to_q, to_k, to_v, to_out.0, ff.net.0.proj and ff.net.2: the only tensors bf16_gemm rounds.
inline bool video_vae_is_block_linear(std::string_view name) {
    return name.starts_with("decoder.transformer_blocks.") &&
           (name.find(".attn.to_") != std::string_view::npos || name.find(".ff.net.") != std::string_view::npos);
}

// The faster layout of an [n][k] weight, from the lab's B70 measurements of the same GEMM kernel (TFLOP/s, Wave-55):
//   M=1216 N=16384 K=4096    row-major 95.4, Vnni16 61.9    (ff.net.0.proj: N = 16384)
//   M=1216 N=4096  K=4096    row-major 68.1, Vnni16 75.7    (q, k, v, out: square)
//   M=304  N=4096  K=16384   row-major 36.5, Vnni16 91.8    (ff.net.2: N < K)
// The limit is where gemm_grid() starts to walk the output tiles in the outer dimension.
constexpr vid::WeightLayout video_vae_bf16_layout(int n) {
    return n > 4096 ? vid::WeightLayout::RowMajor : vid::WeightLayout::Vnni16;
}

// Throws unless every block linear takes the XMX kernel, for any row count. There is no FP32 copy to fall back to.
inline void video_vae_check_bf16_gemm(const MiniMaxH3VideoVaeConfig& cfg) {
    cfg.validate();
    const int D = cfg.dim(), FF = cfg.ffn_inner();
    video_vae_detail::check(D % 64 == 0 && FF % 64 == 0, "bf16_gemm needs dim and ffn_inner to be multiples of 64");
    for (const auto& [n, k] : {std::pair{D, D}, std::pair{2 * FF, D}, std::pair{D, FF}})
        video_vae_detail::check(vid::choose_gemm_route(0, 0, 0, 0, video_vae_bf16_layout(n), 1, n, k) == vid::GemmRoute::Xmx,
                                "bf16_gemm: a block linear does not fit the XMX kernel");
}

struct VideoVaeWeightSlot {
    uint64_t offset = 0;    // in elements of the FP32 or the BF16 arena; 64-byte aligned
    bool bf16 = false;
    int n = 0, k = 0;       // a BF16 weight is [n][k]; a BF16 bias is [n] with k = 0
    vid::WeightLayout layout = vid::WeightLayout::RowMajor;
};

struct VideoVaeWeightPlan {
    std::vector<VideoVaeWeightSlot> slots;      // one per tensor spec, in order
    uint64_t f32_elems = 0, bf16_elems = 0;     // arena sizes
    uint64_t pack_elems = 0;                    // BF16 elements of the largest matrix that is packed on the card
};

// With bf16_gemm false every tensor is FP32 and the plan has no BF16 part.
inline VideoVaeWeightPlan video_vae_weight_plan(const MiniMaxH3VideoVaeConfig& cfg, bool bf16_gemm) {
    using video_vae_detail::checked_add_u64;
    using video_vae_detail::checked_mul_u64;
    if (bf16_gemm) video_vae_check_bf16_gemm(cfg);
    VideoVaeWeightPlan plan;
    for (const VideoVaeTensorSpec& s : minimax_h3_video_vae_tensor_specs(cfg)) {
        VideoVaeWeightSlot slot;
        uint64_t elems = 1;
        for (const int64_t d : s.shape) elems = checked_mul_u64(elems, static_cast<uint64_t>(d), "video VAE weights");
        slot.bf16 = bf16_gemm && video_vae_is_block_linear(s.name);
        if (slot.bf16) {
            slot.n = static_cast<int>(s.shape.at(0));
            if (s.shape.size() == 2) {
                slot.k = static_cast<int>(s.shape[1]);
                slot.layout = video_vae_bf16_layout(slot.n);
                if (slot.layout == vid::WeightLayout::Vnni16) plan.pack_elems = std::max(plan.pack_elems, elems);
                elems = vid::weight_elements(slot.layout, slot.n, slot.k);
            }
        }
        // 2D block loads need 64-byte bases; post_quant_conv (600 floats) would shift every later tensor by 32 bytes.
        uint64_t& total = slot.bf16 ? plan.bf16_elems : plan.f32_elems;
        const uint64_t mask = slot.bf16 ? 31 : 15;
        slot.offset = checked_add_u64(total, mask, "video VAE weight padding") & ~mask;
        total = checked_add_u64(slot.offset, elems, "video VAE weights");
        plan.slots.push_back(slot);
    }
    return plan;
}

inline std::string video_vae_read_small_file(const std::string& path, size_t max_bytes = size_t{64} << 20) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    video_vae_detail::check_runtime(fd >= 0, "cannot open " + path);
    struct Guard {
        int fd;
        ~Guard() { ::close(fd); }
    } guard{fd};
    std::string out;
    char buf[65536];
    for (;;) {
        const ssize_t n = ::pread(fd, buf, sizeof(buf), static_cast<off_t>(out.size()));
        if (n < 0 && errno == EINTR) continue;
        video_vae_detail::check_runtime(n >= 0, "pread failed on " + path);
        if (n == 0) break;
        video_vae_detail::check_runtime(out.size() + static_cast<size_t>(n) <= max_bytes, "index JSON exceeds size limit");
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

class MiniMaxH3VideoPreadReader {
public:
    explicit MiniMaxH3VideoPreadReader(const std::string& path) : path_(path), fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        video_vae_detail::check_runtime(fd_ >= 0, "cannot open shard " + path + " for pread");
    }
    ~MiniMaxH3VideoPreadReader() { ::close(fd_); }
    MiniMaxH3VideoPreadReader(const MiniMaxH3VideoPreadReader&) = delete;
    MiniMaxH3VideoPreadReader& operator=(const MiniMaxH3VideoPreadReader&) = delete;

    void read(const ltx25::StTensor& t, uint64_t first, void* dst, size_t n) const {
        if (first > t.bytes || n > t.bytes - first)
            throw std::out_of_range("MiniMax-H3 video VAE: read range outside tensor " + t.name);
        for (size_t done = 0; done < n;) {
            const ssize_t got = ::pread(fd_, static_cast<std::byte*>(dst) + done, n - done, static_cast<off_t>(t.offset + first + done));
            if (got < 0 && errno == EINTR) continue;
            video_vae_detail::check_runtime(got > 0, "unexpected end of tensor " + t.name);
            done += static_cast<size_t>(got);
        }
        if (n > 0) (void)::posix_fadvise(fd_, static_cast<off_t>(t.offset + first), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
    }

private:
    std::string path_;
    int fd_;
};

// Owns the shard files described by diffusion_pytorch_model.safetensors.index.json. SingleSafetensorsFile maps only for
// header parsing/validation; payload bytes are never read through that mapping (MiniMaxH3VideoPreadReader does pread).
struct MiniMaxH3VideoShardSet {
    std::string dir;
    std::map<std::string, std::unique_ptr<ltx25::SingleSafetensorsFile>> files; // keyed by bare shard filename
    std::map<std::string, std::string> tensor_to_file;

    static MiniMaxH3VideoShardSet open(const std::string& index_json_path) {
        MiniMaxH3VideoShardSet set;
        const auto slash = index_json_path.find_last_of('/');
        set.dir = slash == std::string::npos ? std::string{} : index_json_path.substr(0, slash + 1);
        const ltx25::JsonVal root = ltx25::parse_json(video_vae_read_small_file(index_json_path));
        const ltx25::JsonVal* wm = root.find("weight_map");
        video_vae_detail::check_runtime(wm && wm->kind == ltx25::JsonVal::Kind::Object && !wm->obj.empty(),
                                        "index JSON has no non-empty weight_map");
        for (const auto& [name, val] : wm->obj) {
            video_vae_detail::check_runtime(val.kind == ltx25::JsonVal::Kind::String, "weight_map value must be a string");
            const std::string& fname = val.s;
            video_vae_detail::check_runtime(!fname.empty() && fname.find('/') == std::string::npos &&
                                                fname.find('\\') == std::string::npos && fname.find("..") == std::string::npos,
                                            "weight_map has an unsafe shard file name");
            set.tensor_to_file.emplace(name, fname);
            if (!set.files.count(fname))
                set.files.emplace(fname, std::make_unique<ltx25::SingleSafetensorsFile>(set.dir + fname));
        }
        // Cross-check every shard header against weight_map: exact bijection, no missing, duplicate or stray tensors.
        size_t mapped = 0;
        for (const auto& [fname, fptr] : set.files) {
            for (const auto& t : fptr->tensors()) {
                const auto it = set.tensor_to_file.find(t.name);
                video_vae_detail::check_runtime(it != set.tensor_to_file.end() && it->second == fname,
                                                "shard tensor " + t.name + " disagrees with weight_map");
                ++mapped;
            }
        }
        video_vae_detail::check_runtime(mapped == set.tensor_to_file.size(), "shard tensor count disagrees with weight_map");
        for (const auto& [name, fname] : set.tensor_to_file)
            video_vae_detail::check_runtime(set.files.at(fname)->find(name) != nullptr, "weight_map names missing tensor " + name);
        return set;
    }

    struct BoundTensor {
        std::string shard_name;
        const ltx25::StTensor* tensor = nullptr; // owned by files map; valid for lifetime of ShardSet
    };

    // Strictly binds the exact expected decoder + post_quant_conv tensor set: F32 only, exact shapes, and no extra
    // decoder.* / post_quant_conv.* tensors left unbound.
    std::vector<BoundTensor> bind_decoder(const MiniMaxH3VideoVaeConfig& cfg) const {
        const auto specs = minimax_h3_video_vae_tensor_specs(cfg);
        std::map<std::string, bool> used;
        std::vector<BoundTensor> out;
        out.reserve(specs.size());
        for (const auto& s : specs) {
            const auto it = tensor_to_file.find(s.name);
            video_vae_detail::check_runtime(it != tensor_to_file.end(), "checkpoint missing tensor " + s.name);
            const auto& fptr = files.at(it->second);
            const ltx25::StTensor& t = fptr->require(s.name);
            video_vae_detail::check_runtime(t.dtype == ltx25::StDtype::F32,
                                            t.name + " has dtype " + ltx25::dtype_name(t.dtype) + ", expected F32");
            video_vae_detail::check_runtime(t.shape == s.shape, t.name + " shape mismatch");
            used[s.name] = true;
            out.push_back({it->second, &t});
        }
        for (const auto& [name, fname] : tensor_to_file) {
            (void)fname;
            if (name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
                video_vae_detail::check_runtime(used.count(name) != 0, "unexpected decoder tensor in checkpoint: " + name);
        }
        return out;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// GPU runner (single card per runner; multi-card tile split via split_tile_ranges)
// ---------------------------------------------------------------------------------------------------------------------
struct MiniMaxH3VideoVaeOptions {
    size_t upload_chunk = ltx25::kLtx25UploadChunk; // pread + H2D staging chunk, multiple of 64 and <= 16 MiB
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
    int max_tile_tokens = 2048;                     // max latent patches (t_lat*h_lat*w_lat) per spatial tile
    std::shared_ptr<ltx25::AsyncErrorLatch> async_latch; // required non-null; the queue's async handler latch
    // Lossy, off by default: block linears in BF16 on XMX. Needs dim and ffn_inner to be multiples of 64. Off, the runner
    // allocates nothing extra and submits the strict FP32 kernels.
    bool bf16_gemm = false;
};

#ifndef B70_SHARED_HOST_ONLY
// Returns an in-order queue whose async handler records into `latch`.
sycl::queue make_minimax_h3_video_vae_queue(const sycl::device& device, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch);

// Decodes one spatial tile or full videos on one card. Weights stay FP32 in VRAM, except the block linears under
// bf16_gemm. All device scratch is allocated once in
// the constructor for max_tile_tokens; decode calls allocate no device memory. Not thread-safe.
class MiniMaxH3VideoVaeRunner {
public:
    MiniMaxH3VideoVaeRunner(const sycl::queue& queue, const std::string& index_json_path, const MiniMaxH3VideoVaeConfig& config = {},
                            const MiniMaxH3VideoVaeOptions& options = {});
    ~MiniMaxH3VideoVaeRunner();
    MiniMaxH3VideoVaeRunner(const MiniMaxH3VideoVaeRunner&) = delete;
    MiniMaxH3VideoVaeRunner& operator=(const MiniMaxH3VideoVaeRunner&) = delete;

    // Decodes contiguous HOST latent tiles `z` ([batch, latent_channels, t_lat, h_lat, w_lat]) to HOST RGB tiles
    // `out` ([batch, out_channels, t_lat*patch_size_t, h_lat*patch_size, w_lat*patch_size]) via post_quant_conv + ViT.
    // Both `z` and `out` must be host-readable/writable pointers; latents are staged onto device internally.
    // When input_denormalized is false, z is denormalized by latents_std/latents_mean on the fly. Batch items are independent.
    void decode_tile(const float* z, int batch, int t_lat, int h_lat, int w_lat, float* out, bool input_denormalized = false);

    // Full reference pipeline: denorm -> temporal chunks -> spatial tiles (or untiled) -> stitch -> temporal cross-fade ->
    // tail trim -> optional ImageNet denorm to [0,1]. `latents` is [batch, latent_channels, t_lat, h_lat, w_lat].
    VideoVaeVolume decode(const float* latents, int batch, int t_lat, int h_lat, int w_lat, bool apply_imagenet_denorm = true);

    // Runs only spatial tile jobs [first_job, end_job) of one temporal chunk on a supplied chunk of latents and returns
    // the per-tile outputs in tile order for external multi-card assembly (use split_tile_ranges(n_h*n_w, num_cards)).
    std::vector<VideoVaeVolume> decode_chunk_tiles(const VideoVaeVolume& chunk_latents, int first_tile, int end_tile,
                                                  bool input_denormalized);

    // The peak the constructor checked for. Under bf16_gemm it includes the packing buffer that is freed after the load.
    uint64_t device_bytes() const { return device_bytes_; }
    const MiniMaxH3VideoVaeConfig& config() const { return cfg_; }

private:
    struct Impl; // opaque scratch/layout state (also keeps header free of per-weight device pointer boilerplate)
    std::unique_ptr<Impl> impl_;
    sycl::queue q_;
    std::shared_ptr<ltx25::AsyncErrorLatch> latch_;
    MiniMaxH3VideoVaeConfig cfg_;
    uint64_t device_bytes_ = 0;
    bool quarantined_ = false;

    void run_one_item(const float* z_item, int t_lat, int h_lat, int w_lat, float* out_item, bool input_denormalized);
    void check_async(const char* where) const;
};

std::unique_ptr<MiniMaxH3VideoVaeRunner> make_minimax_h3_video_vae_runner(const sycl::queue& queue, const std::string& index_json_path,
                                                                         const MiniMaxH3VideoVaeConfig& config = {},
                                                                         const MiniMaxH3VideoVaeOptions& options = {});
#endif // B70_SHARED_HOST_ONLY

#ifdef B70_SHARED_HOST_ONLY
// ---------------------------------------------------------------------------------------------------------------------
// Host-only synthetic CPU reference (small configs) for unit and ASan/UBSan gates
// ---------------------------------------------------------------------------------------------------------------------
struct VideoVaeBlockHostWeights {
    std::vector<float> norm1_w, q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
    std::vector<float> norm2_w, ff0_w, ff0_b, ff2_w, ff2_b, scale1, scale2;
};

struct VideoVaeHostWeights {
    std::vector<float> pq_w, pq_b;         // [C*C] (row-major [out,in]), [C]
    std::vector<float> proj_in_w, proj_in_b;
    std::vector<float> register_tokens;    // [R, dim]
    std::vector<VideoVaeBlockHostWeights> blocks;
    std::vector<float> norm_out_w, norm_out_b, proj_out_w, proj_out_b;

    static VideoVaeHostWeights synthetic(const MiniMaxH3VideoVaeConfig& cfg, uint32_t seed = 12345u) {
        VideoVaeHostWeights w;
        uint32_t state = seed ? seed : 0x9e3779b9u;
        auto rnd = [&]() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return (static_cast<double>(state) / 4294967296.0) - 0.5;
        };
        const int C = cfg.latent_channels, D = cfg.dim(), FF = cfg.ffn_inner(), POD = cfg.proj_out_dim();
        const size_t R = static_cast<size_t>(cfg.decoder_num_register_tokens) * D;
        auto fill = [&](size_t n, double scale, double offset = 0.0) {
            std::vector<float> v(n);
            for (auto& x : v) x = static_cast<float>(rnd() * scale + offset);
            return v;
        };
        w.pq_w = fill(static_cast<size_t>(C) * C, 0.4 / C);
        w.pq_b = fill(C, 0.05);
        w.proj_in_w = fill(static_cast<size_t>(D) * C, 0.4 / C);
        w.proj_in_b = fill(D, 0.05);
        w.register_tokens = fill(R, 0.2);
        w.blocks.resize(static_cast<size_t>(cfg.decoder_num_layers));
        for (auto& b : w.blocks) {
            b.norm1_w = fill(D, 0.2, 1.0);
            b.norm2_w = fill(D, 0.2, 1.0);
            b.q_w = fill(static_cast<size_t>(D) * D, 1.0 / std::sqrt(static_cast<double>(D)));
            b.k_w = fill(static_cast<size_t>(D) * D, 1.0 / std::sqrt(static_cast<double>(D)));
            b.v_w = fill(static_cast<size_t>(D) * D, 1.0 / std::sqrt(static_cast<double>(D)));
            b.out_w = fill(static_cast<size_t>(D) * D, 1.0 / std::sqrt(static_cast<double>(D)));
            b.q_b = fill(D, 0.05);
            b.k_b = fill(D, 0.05);
            b.v_b = fill(D, 0.05);
            b.out_b = fill(D, 0.05);
            b.ff0_w = fill(static_cast<size_t>(2 * FF) * D, 1.0 / std::sqrt(static_cast<double>(D)));
            b.ff0_b = fill(2 * FF, 0.05);
            b.ff2_w = fill(static_cast<size_t>(D) * FF, 1.0 / std::sqrt(static_cast<double>(FF)));
            b.ff2_b = fill(D, 0.05);
            b.scale1 = fill(D, 0.2, 0.1);
            b.scale2 = fill(D, 0.2, 0.1);
        }
        w.norm_out_w = fill(D, 0.2, 1.0);
        w.norm_out_b = fill(D, 0.05);
        w.proj_out_w = fill(static_cast<size_t>(POD) * D, 1.0 / std::sqrt(static_cast<double>(D)));
        w.proj_out_b = fill(POD, 0.05);
        return w;
    }
};

namespace video_vae_detail {
inline std::vector<float> vv_linear(const std::vector<float>& x, int rows, int in_f, const std::vector<float>& w,
                                    const std::vector<float>& b, int out_f) {
    check(x.size() == static_cast<size_t>(rows) * in_f && w.size() == static_cast<size_t>(out_f) * in_f &&
              (b.empty() || b.size() == static_cast<size_t>(out_f)),
          "CPU linear shape mismatch");
    std::vector<float> out(static_cast<size_t>(rows) * out_f);
    for (int r = 0; r < rows; ++r) {
        const float* xp = x.data() + static_cast<size_t>(r) * in_f;
        float* yp = out.data() + static_cast<size_t>(r) * out_f;
        for (int o = 0; o < out_f; ++o) {
            const float* wp = w.data() + static_cast<size_t>(o) * in_f;
            float acc = b.empty() ? 0.0f : b[static_cast<size_t>(o)];
            for (int k = 0; k < in_f; ++k) acc += xp[k] * wp[k];
            yp[o] = acc;
        }
    }
    return out;
}

// The same with x, w and b rounded to BF16 and an FP32 result: the CPU reference of a bf16_gemm block linear.
inline std::vector<float> vv_linear_bf16(const std::vector<float>& x, int rows, int in_f, const std::vector<float>& w,
                                         const std::vector<float>& b, int out_f) {
    check(x.size() == static_cast<size_t>(rows) * in_f && w.size() == static_cast<size_t>(out_f) * in_f &&
              b.size() == static_cast<size_t>(out_f),
          "CPU linear shape mismatch");
    const auto round = [](const std::vector<float>& v) {
        std::vector<uint16_t> r(v.size());
        std::transform(v.begin(), v.end(), r.begin(), vid::f32_to_bf16);
        return r;
    };
    const vid::WeightLayout layout = video_vae_bf16_layout(out_f);
    const std::vector<uint16_t> xr = round(x), br = round(b);
    std::vector<uint16_t> wr = round(w);
    if (layout == vid::WeightLayout::Vnni16) {
        std::vector<uint16_t> packed(vid::weight_elements(layout, out_f, in_f));
        vid::cpu_pack_bf16_vnni(wr.data(), packed.data(), out_f, in_f);
        wr = std::move(packed);
    }
    std::vector<float> out(static_cast<size_t>(rows) * out_f);
    vid::cpu_bf16_gemm(xr.data(), {wr.data(), layout}, br.data(), out.data(), rows, out_f, in_f);
    return out;
}

inline std::vector<float> vv_rms_norm(const std::vector<float>& x, int rows, int dim, const std::vector<float>& weight, float eps) {
    check(x.size() == static_cast<size_t>(rows) * dim && (weight.empty() || weight.size() == static_cast<size_t>(dim)),
          "CPU RMSNorm shape mismatch");
    std::vector<float> out(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xp = x.data() + static_cast<size_t>(r) * dim;
        float* yp = out.data() + static_cast<size_t>(r) * dim;
        double sum = 0.0;
        for (int c = 0; c < dim; ++c) sum += static_cast<double>(xp[c]) * xp[c];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum / dim) + eps);
        for (int c = 0; c < dim; ++c) yp[c] = xp[c] * inv * (weight.empty() ? 1.0f : weight[static_cast<size_t>(c)]);
    }
    return out;
}

inline std::vector<float> vv_layer_norm(const std::vector<float>& x, int rows, int dim, const std::vector<float>& weight,
                                        const std::vector<float>& bias, float eps) {
    check(x.size() == static_cast<size_t>(rows) * dim && weight.size() == static_cast<size_t>(dim) &&
              bias.size() == static_cast<size_t>(dim),
          "CPU LayerNorm shape mismatch");
    std::vector<float> out(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xp = x.data() + static_cast<size_t>(r) * dim;
        float* yp = out.data() + static_cast<size_t>(r) * dim;
        double mean = 0.0;
        for (int c = 0; c < dim; ++c) mean += xp[c];
        mean /= dim;
        double var = 0.0;
        for (int c = 0; c < dim; ++c) {
            const double d = xp[c] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
        for (int c = 0; c < dim; ++c)
            yp[c] = (xp[c] - static_cast<float>(mean)) * inv * weight[static_cast<size_t>(c)] + bias[static_cast<size_t>(c)];
    }
    return out;
}

inline float vv_silu(float v) { return v / (1.0f + std::exp(-v)); }
} // namespace video_vae_detail

// Applies post_quant_conv + decoder ViT on an ALREADY denormalized latent tile [B, C, T_l, H_l, W_l] -> [B, 3, T_pix, H_pix, W_pix].
// bf16_gemm: as MiniMaxH3VideoVaeOptions::bf16_gemm, without its size limits.
inline VideoVaeVolume video_vae_forward_tile_cpu(const VideoVaeVolume& z_tile, const MiniMaxH3VideoVaeConfig& cfg,
                                                 const VideoVaeHostWeights& w, bool bf16_gemm = false) {
    cfg.validate();
    using video_vae_detail::check;
    const auto block_linear = bf16_gemm ? video_vae_detail::vv_linear_bf16 : video_vae_detail::vv_linear;
    check(z_tile.c() == cfg.latent_channels, "CPU tile latent channel count mismatch");
    check(w.pq_w.size() == static_cast<size_t>(cfg.latent_channels) * cfg.latent_channels &&
              w.pq_b.size() == static_cast<size_t>(cfg.latent_channels) &&
              w.proj_in_w.size() == static_cast<size_t>(cfg.dim()) * cfg.latent_channels &&
              w.proj_in_b.size() == static_cast<size_t>(cfg.dim()) &&
              w.register_tokens.size() == static_cast<size_t>(cfg.decoder_num_register_tokens) * cfg.dim() &&
              w.blocks.size() == static_cast<size_t>(cfg.decoder_num_layers) &&
              w.norm_out_w.size() == static_cast<size_t>(cfg.dim()) && w.norm_out_b.size() == static_cast<size_t>(cfg.dim()) &&
              w.proj_out_w.size() == static_cast<size_t>(cfg.proj_out_dim()) * cfg.dim() &&
              w.proj_out_b.size() == static_cast<size_t>(cfg.proj_out_dim()),
          "CPU weights shape mismatch");
    const int C = cfg.latent_channels, D = cfg.dim(), H = cfg.decoder_num_attention_heads, HD = cfg.decoder_attention_head_dim;
    const int FF = cfg.ffn_inner(), S_patches_per_item = z_tile.t() * z_tile.h() * z_tile.w();
    const int R = cfg.decoder_num_register_tokens, S = S_patches_per_item + R + 1;
    const float eps = cfg.decoder_norm_eps;
    VideoVaeRopeTables rope = video_vae_build_rope(z_tile.t(), z_tile.h(), z_tile.w(), cfg.rotary_dim(), cfg.decoder_rope_theta, R + 1);
    std::vector<float> all_out_tokens(static_cast<size_t>(z_tile.b()) * static_cast<size_t>(S_patches_per_item) *
                                      static_cast<size_t>(cfg.proj_out_dim()));
    std::vector<float> scores(static_cast<size_t>(S));

    for (int b = 0; b < z_tile.b(); ++b) {
        // permute(0, 2, 3, 4, 1): token n = (t*H + h)*W + w, channel-last C values.
        std::vector<float> tok_in(static_cast<size_t>(S_patches_per_item) * C);
        for (int t = 0; t < z_tile.t(); ++t)
            for (int h = 0; h < z_tile.h(); ++h)
                for (int x = 0; x < z_tile.w(); ++x) {
                    const int n = (t * z_tile.h() + h) * z_tile.w() + x;
                    for (int c = 0; c < C; ++c) tok_in[static_cast<size_t>(n) * C + c] = z_tile.at(b, c, t, h, x);
                }
        const std::vector<float> pq = video_vae_detail::vv_linear(tok_in, S_patches_per_item, C, w.pq_w, w.pq_b, C);
        const std::vector<float> pin = video_vae_detail::vv_linear(pq, S_patches_per_item, C, w.proj_in_w, w.proj_in_b, D);
        std::vector<float> x(static_cast<size_t>(S) * D, 0.0f);
        std::copy(pin.begin(), pin.end(), x.begin());
        for (int r = 0; r < R; ++r)
            std::copy_n(w.register_tokens.data() + static_cast<size_t>(r) * D, D, x.data() + static_cast<size_t>(S_patches_per_item + r) * D);

        for (const auto& blk : w.blocks) {
            check(blk.q_w.size() == static_cast<size_t>(D) * D && blk.ff0_w.size() == static_cast<size_t>(2 * FF) * D &&
                      blk.ff2_w.size() == static_cast<size_t>(D) * FF && blk.norm1_w.size() == static_cast<size_t>(D) &&
                      blk.norm2_w.size() == static_cast<size_t>(D) && blk.scale1.size() == static_cast<size_t>(D) &&
                      blk.scale2.size() == static_cast<size_t>(D),
                  "CPU block weight shape mismatch");
            const std::vector<float> n1 = video_vae_detail::vv_rms_norm(x, S, D, blk.norm1_w, eps);
            std::vector<float> q = block_linear(n1, S, D, blk.q_w, blk.q_b, D);
            std::vector<float> k = block_linear(n1, S, D, blk.k_w, blk.k_b, D);
            const std::vector<float> v = block_linear(n1, S, D, blk.v_w, blk.v_b, D);
            q = video_vae_detail::vv_rms_norm(q, S * H, HD, {}, eps); // norm_q: elementwise_affine=False
            k = video_vae_detail::vv_rms_norm(k, S * H, HD, {}, eps); // norm_k: elementwise_affine=False
            video_vae_apply_rope_cpu(q.data(), S, H, HD, rope);
            video_vae_apply_rope_cpu(k.data(), S, H, HD, rope);

            std::vector<float> attn(static_cast<size_t>(S) * D, 0.0f);
            const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
            for (int s = 0; s < S; ++s)
                for (int h = 0; h < H; ++h) {
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < S; ++j) {
                        const float* qp = q.data() + (static_cast<size_t>(s) * H + h) * HD;
                        const float* kp = k.data() + (static_cast<size_t>(j) * H + h) * HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qp[d] * kp[d];
                        const float sc = dot * scale;
                        scores[static_cast<size_t>(j)] = sc;
                        max_s = std::max(max_s, sc);
                    }
                    float lsum = 0.0f;
                    for (int j = 0; j < S; ++j) {
                        const float e = std::exp(scores[static_cast<size_t>(j)] - max_s);
                        scores[static_cast<size_t>(j)] = e;
                        lsum += e;
                    }
                    float* op = attn.data() + (static_cast<size_t>(s) * H + h) * HD;
                    for (int j = 0; j < S; ++j) {
                        const float* vp = v.data() + (static_cast<size_t>(j) * H + h) * HD;
                        const float p = scores[static_cast<size_t>(j)] / lsum;
                        for (int d = 0; d < HD; ++d) op[d] += p * vp[d];
                    }
                }
            const std::vector<float> proj = block_linear(attn, S, D, blk.out_w, blk.out_b, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i] * blk.scale1[i % static_cast<size_t>(D)];

            const std::vector<float> n2 = video_vae_detail::vv_rms_norm(x, S, D, blk.norm2_w, eps);
            const std::vector<float> ff0 = block_linear(n2, S, D, blk.ff0_w, blk.ff0_b, 2 * FF);
            std::vector<float> glu(static_cast<size_t>(S) * FF);
            for (int r = 0; r < S; ++r)
                for (int c = 0; c < FF; ++c) {
                    // diffusers SwiGLU: `hidden_states, gate = proj(x).chunk(2, -1)` -> silu(second half) * first half
                    const float value = ff0[static_cast<size_t>(r) * 2 * FF + c];
                    const float gate = ff0[static_cast<size_t>(r) * 2 * FF + FF + c];
                    glu[static_cast<size_t>(r) * FF + c] = video_vae_detail::vv_silu(gate) * value;
                }
            const std::vector<float> ff2 = block_linear(glu, S, FF, blk.ff2_w, blk.ff2_b, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff2[i] * blk.scale2[i % static_cast<size_t>(D)];
        }
        std::vector<float> patch_x(x.begin(), x.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(S_patches_per_item) * D));
        patch_x = video_vae_detail::vv_layer_norm(patch_x, S_patches_per_item, D, w.norm_out_w, w.norm_out_b, eps);
        const std::vector<float> pout =
            video_vae_detail::vv_linear(patch_x, S_patches_per_item, D, w.proj_out_w, w.proj_out_b, cfg.proj_out_dim());
        std::copy(pout.begin(), pout.end(),
                  all_out_tokens.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b) * static_cast<size_t>(S_patches_per_item) *
                                                                  static_cast<size_t>(cfg.proj_out_dim())));
    }
    return video_vae_unpatchify(all_out_tokens.data(), z_tile.b(), z_tile.t(), z_tile.h(), z_tile.w(), cfg.out_channels,
                                cfg.patch_size_t, cfg.patch_size);
}

// Full CPU pipeline on raw latents [B, C, T_v, H_l, W_l]: denorm (when input_denormalized=false) -> _decode mirror -> ImageNet denorm.
inline VideoVaeVolume video_vae_decode_cpu(const VideoVaeVolume& latents, const MiniMaxH3VideoVaeConfig& cfg,
                                           const VideoVaeHostWeights& weights, bool input_denormalized = false,
                                           bool apply_imagenet_denorm = true) {
    cfg.validate();
    using video_vae_detail::check;
    check(latents.c() == cfg.latent_channels, "latent channel count mismatch");
    VideoVaeVolume z = latents;
    if (!input_denormalized)
        for (int b = 0; b < z.b(); ++b)
            for (int c = 0; c < z.c(); ++c)
                for (int t = 0; t < z.t(); ++t)
                    for (int h = 0; h < z.h(); ++h)
                        for (int w = 0; w < z.w(); ++w) z.at(b, c, t, h, w) = z.at(b, c, t, h, w) * cfg.latents_std[c] + cfg.latents_mean[c];

    VideoTemporalStitcher stitcher(cfg, z.t());
    const VideoTemporalPlan& plan = stitcher.plan();
    const int T_v = z.t();
    VideoVaeTileSplit ys, xs;
    if (cfg.use_tiling) {
        ys = video_vae_split_tiles(z.h() * cfg.patch_size, cfg.tile_sample_min_height, cfg.tile_sample_min_overlap_height, cfg.patch_size);
        xs = video_vae_split_tiles(z.w() * cfg.patch_size, cfg.tile_sample_min_width, cfg.tile_sample_min_overlap_width, cfg.patch_size);
        for (size_t i = 0; i < ys.starts.size(); ++i)
            check(ys.starts[i] % cfg.patch_size == 0 && ys.lengths[i] % cfg.patch_size == 0, "spatial height tile not latent-aligned");
        for (size_t i = 0; i < xs.starts.size(); ++i)
            check(xs.starts[i] % cfg.patch_size == 0 && xs.lengths[i] % cfg.patch_size == 0, "spatial width tile not latent-aligned");
    }

    for (int ci = 0; ci < plan.num_chunks; ++ci) {
        const int l_clip = video_vae_chunk_latent_frames(plan, ci);
        const int start = ci * plan.tokens_chunk_size;
        VideoVaeVolume chunk_z(z.b(), cfg.latent_channels, l_clip, z.h(), z.w());
        for (int b = 0; b < z.b(); ++b)
            for (int c = 0; c < z.c(); ++c)
                for (int t = 0; t < l_clip; ++t)
                    for (int h = 0; h < z.h(); ++h)
                        for (int w = 0; w < z.w(); ++w)
                            chunk_z.at(b, c, t, h, w) = z.at(b, c, std::min(start + t, T_v - 1), h, w);

        VideoVaeVolume chunk_dec;
        if (cfg.use_tiling) {
            const int rows = static_cast<int>(ys.starts.size()), cols = static_cast<int>(xs.starts.size());
            std::vector<VideoVaeVolume> tiles;
            tiles.reserve(static_cast<size_t>(rows * cols));
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < cols; ++j) {
                    const int h0 = ys.starts[static_cast<size_t>(i)] / cfg.patch_size;
                    const int hh = ys.lengths[static_cast<size_t>(i)] / cfg.patch_size;
                    const int w0 = xs.starts[static_cast<size_t>(j)] / cfg.patch_size;
                    const int ww = xs.lengths[static_cast<size_t>(j)] / cfg.patch_size;
                    tiles.push_back(video_vae_forward_tile_cpu(video_vae_crop(chunk_z, 0, l_clip, h0, h0 + hh, w0, w0 + ww), cfg, weights));
                }
            chunk_dec = video_vae_stitch_tiles(tiles, rows, cols, ys.overlaps, xs.overlaps);
        } else {
            chunk_dec = video_vae_forward_tile_cpu(chunk_z, cfg, weights);
        }
        check(chunk_dec.h() == z.h() * cfg.patch_size && chunk_dec.w() == z.w() * cfg.patch_size,
              "decoded chunk pixel size mismatch");
        stitcher.push(chunk_dec);
    }
    return stitcher.finish(apply_imagenet_denorm);
}
#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
