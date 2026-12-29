// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// tests/test_minimax_h3_vae_cpu.cpp — CPU ASan/UBSan gate for the MiniMax-H3 video (FP32 and opt-in BF16) and FP32 audio VAE decoders.
// Host-only: build with -DB70_SHARED_HOST_ONLY (no SYCL, no GPU, no environment reads).

#include "minimax_h3_audio_vae.hpp"
#include "minimax_h3_video_vae.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <numbers>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace b70::minimax_h3;
namespace ltx25 = b70::ltx25;
using Clock = std::chrono::steady_clock;

int g_checks = 0;
int g_throws_verified = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) throw std::runtime_error("CHECK FAILED: " + msg);
}

template <class F>
void expect_throw(F&& fn, const std::string& label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "expected exception: " + label);
    if (threw) ++g_throws_verified;
}

bool close_f(float a, float b, float tol) { return std::abs(a - b) <= tol; }

uint32_t g_rng = 0x12345678u;
float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (static_cast<float>(g_rng) / 4294967296.0f) - 0.5f;
}

MiniMaxH3VideoVaeConfig tiny_video_cfg() {
    MiniMaxH3VideoVaeConfig c;
    c.latent_channels = 4;
    c.out_channels = 3;
    c.patch_size = 2;
    c.patch_size_t = 2;
    c.decoder_num_layers = 1;
    c.decoder_num_attention_heads = 2;
    c.decoder_attention_head_dim = 16; // dim = 32, rotary_dim = int(16*0.75) = 12 (divisible by 6)
    c.decoder_num_register_tokens = 2;
    c.decoder_ffn_mult = 2;
    c.clip_length = 4;
    c.token_drop = 1;
    c.tile_sample_min_height = 8;
    c.tile_sample_min_width = 8;
    c.tile_sample_min_overlap_height = 2;
    c.tile_sample_min_overlap_width = 2;
    c.latents_mean.assign(4, 0.1f);
    c.latents_std.assign(4, 1.5f);
    return c;
}

MiniMaxH3AudioVaeConfig tiny_audio_cfg() {
    MiniMaxH3AudioVaeConfig c;
    c.latent_dim = 16;
    c.latent_channels = 4;
    c.decoder_dim = 16; // 1 stage -> C_last = 8
    c.decoder_rates = {2};
    c.decoder_kernel_sizes = {4};
    c.resblock_kernel_sizes = {3};
    c.resblock_dilation_sizes = {{1, 3}};
    c.activation_ratio = 2;
    c.activation_kernel_size = 12;
    c.sampling_rate = 32000;
    c.latents_mean.assign(4, -0.2f);
    c.latents_std.assign(4, 1.3f);
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Minimal synthetic safetensors writers for loader/binder tests (host-only pread paths)
// ---------------------------------------------------------------------------------------------------------------------
void write_le_u64(std::vector<char>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}

struct RawTensorBlob {
    std::string name;
    std::string dtype; // "F32" or "BF16"
    std::vector<int64_t> shape;
    std::vector<float> values; // F32 values to store (BF16 writes high half approximations)
};

std::string json_of_shape(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) r += ",";
        r += std::to_string(s[i]);
    }
    return r + "]";
}

void write_safetensors(const std::string& path, const std::vector<RawTensorBlob>& blobs, std::vector<uint64_t>* out_sizes = nullptr) {
    std::string header = "{";
    uint64_t off = 0;
    std::vector<char> payload;
    std::vector<uint64_t> sizes;
    for (size_t i = 0; i < blobs.size(); ++i) {
        const auto& b = blobs[i];
        uint64_t bytes = 0;
        std::vector<char> bytes_v;
        if (b.dtype == "F32") {
            bytes = b.values.size() * 4;
            bytes_v.resize(static_cast<size_t>(bytes));
            std::memcpy(bytes_v.data(), b.values.data(), static_cast<size_t>(bytes));
        } else {
            bytes = b.values.size() * 2;
            bytes_v.resize(static_cast<size_t>(bytes));
            for (size_t k = 0; k < b.values.size(); ++k) {
                uint32_t u;
                std::memcpy(&u, &b.values[k], 4);
                uint16_t bf = static_cast<uint16_t>(u >> 16);
                std::memcpy(bytes_v.data() + 2 * k, &bf, 2);
            }
        }
        if (i) header += ",";
        header += "\"" + b.name + "\":{\"dtype\":\"" + b.dtype + "\",\"shape\":" + json_of_shape(b.shape) +
                  ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
        sizes.push_back(bytes);
        payload.insert(payload.end(), bytes_v.begin(), bytes_v.end());
    }
    header += "}";
    while (header.size() % 8 != 0) header += ' ';
    std::vector<char> file;
    write_le_u64(file, header.size());
    file.insert(file.end(), header.begin(), header.end());
    file.insert(file.end(), payload.begin(), payload.end());
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(file.data(), 1, file.size(), f) != file.size() || std::fclose(f) != 0)
        throw std::runtime_error("failed writing test safetensors " + path);
    if (out_sizes) *out_sizes = sizes;
}

template <class Spec>
std::vector<RawTensorBlob> blobs_for_specs(const std::vector<Spec>& specs) {
    std::vector<RawTensorBlob> out;
    for (const auto& s : specs) {
        size_t n = 1;
        for (const int64_t d : s.shape) n *= static_cast<size_t>(d);
        RawTensorBlob b{s.name, "F32", s.shape, {}};
        b.values.resize(n);
        for (auto& v : b.values) v = frand() * 0.5f;
        out.push_back(std::move(b));
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Video VAE tests
// ---------------------------------------------------------------------------------------------------------------------
void test_video_split_tiles_and_ranges() {
    // 960x544 pixel canvas: height 544 -> 3 tiles, width 960 -> 5 tiles (3x5 = 15 spatial tiles).
    const auto ys = video_vae_split_tiles(544, 256, 64, 16);
    const auto xs = video_vae_split_tiles(960, 256, 64, 16);
    check(ys.starts == std::vector<int>({0, 144, 288}), "960x544 height starts");
    check(ys.lengths == std::vector<int>({256, 256, 256}), "960x544 height lengths");
    check(ys.overlaps == std::vector<int>({112, 112}), "960x544 height overlaps");
    check(xs.starts == std::vector<int>({0, 176, 352, 528, 704}), "960x544 width starts");
    check(xs.lengths == std::vector<int>({256, 256, 256, 256, 256}), "960x544 width lengths");
    check(xs.overlaps == std::vector<int>({80, 80, 80, 80}), "960x544 width overlaps");
    check(ys.starts.size() * xs.starts.size() == 15, "960x544 must produce 3x5 = 15 spatial tiles");
    // Exact latent coverage and non-overlap beyond declared overlaps.
    check(3 * 256 - (112 + 112) == 544 && 5 * 256 - (80 * 4) == 960, "pixel stitch covers 544x960 exactly");
    check((ys.starts[1] / 16 == 9) && (xs.starts[1] / 16 == 11) && ys.overlaps[0] / 16 == 7 && xs.overlaps[0] / 16 == 5,
          "latent tile geometry (latent 16x16 per 256px tile)");
    check(34 - (3 * 16 - (7 + 7)) == 0 && 60 - (5 * 16 - (5 * 4)) == 0, "latent stitch covers 34x60 exactly");

    const auto small = video_vae_split_tiles(100, 256, 64, 16);
    check(small.starts == std::vector<int>{0} && small.lengths == std::vector<int>{100} && small.overlaps.empty(),
          "tile_size >= length returns single full tile");
    expect_throw([] { video_vae_split_tiles(0, 256, 64, 16); }, "zero split length");
    expect_throw([] { video_vae_split_tiles(500, 256, 256, 16); }, "min_overlap == tile_size");

    // Multi-card split: 1/2/4/6 cards partition cleanly and balance within 1 tile.
    for (const int cards : {1, 2, 4, 6}) {
        const auto r = split_tile_ranges(15, cards);
        check(static_cast<int>(r.size()) == cards, "split_tile_ranges returns num_cards entries");
        int pos = 0, min_l = 100, max_l = 0;
        for (const auto& [a, b] : r) {
            check(a == pos && b >= a, "ranges contiguous and non-overlapping");
            pos = b;
            min_l = std::min(min_l, b - a);
            max_l = std::max(max_l, b - a);
        }
        check(pos == 15 && max_l - min_l <= 1, "ranges cover [0, 15) and balance within 1");
    }
    check(split_tile_ranges(15, 4)[0] == std::pair<int, int>{0, 4} && split_tile_ranges(15, 6)[3] == std::pair<int, int>{9, 11},
          "exact balanced boundaries for 4 and 6 cards");
    const auto empty_split = split_tile_ranges(2, 6);
    check(empty_split[0] == std::pair<int, int>{0, 1} && empty_split[5] == std::pair<int, int>{2, 2}, "fewer tiles than cards allowed");
    expect_throw([] { split_tile_ranges(10, 0); }, "zero cards");
    expect_throw([] { split_tile_ranges(-1, 1); }, "negative tile count");
}

void test_video_blend_stitch_and_temporal() {
    // _blend exact weights on a simple 1D-permuted NCTHW tensor: put blend axis on W (axis 4).
    VideoVaeVolume a(1, 1, 1, 1, 4), b(1, 1, 1, 1, 6);
    a.data = {10, 20, 30, 40};
    b.data = {100, 200, 300, 400, 500, 600};
    const VideoVaeVolume bl = video_vae_blend(a, b, 3, 4);
    check(bl.w() == 6, "blend output extent equals b's extent");
    const float e1 = 30.0f * (2.0f / 3.0f) + 200.0f * (1.0f / 3.0f);
    const float e2 = 40.0f * (1.0f / 3.0f) + 300.0f * (2.0f / 3.0f);
    check(close_f(bl.data[0], 20.0f, 1e-5f) && close_f(bl.data[1], e1, 1e-4f) && close_f(bl.data[2], e2, 1e-4f) &&
              bl.data[3] == 400.0f && bl.data[5] == 600.0f,
          "_blend exact linear cross-fade and tail passthrough");
    const VideoVaeVolume bl_full = video_vae_blend(a, b, 10, 4); // blend_extent clamped to min(a=4, b=6, 10) = 4 -> b tail appended
    check(close_f(bl_full.data[0], 10.0f, 1e-6f) && bl_full.w() == 6 && bl_full.data[5] == 600.0f,
          "_blend clamps blend_extent to min(a, b, extent)");
    expect_throw([&] { video_vae_blend(a, b, 2, 3); }, "blend non-axis shape mismatch");
    expect_throw([&] { video_vae_blend(a, b, 2, 5); }, "blend axis out of range");

    // _stitch_tiles on a 3x5 grid of 16x16 latent-ish tiles with overlaps 2 (rows) and 4 (cols):
    // output H = 3*16 - 2*2 = 44, W = 5*16 - 4*4 = 64; input tiles unmodified.
    const int rows = 3, cols = 5, H = 16, W = 16;
    const std::vector<int> yov{2, 2}, xov{4, 4, 4, 4};
    std::vector<VideoVaeVolume> tiles;
    tiles.reserve(15);
    for (int i = 0; i < rows * cols; ++i) {
        VideoVaeVolume t(1, 3, 2, H, W);
        for (int c = 0; c < 3; ++c)
            for (int f = 0; f < 2; ++f)
                for (int h = 0; h < H; ++h)
                    for (int w = 0; w < W; ++w) t.at(0, c, f, h, w) = static_cast<float>(i * 100 + c * 7 + h * 3 + w);
        tiles.push_back(std::move(t));
    }
    const std::vector<VideoVaeVolume> snapshot = tiles;
    const VideoVaeVolume stitched = video_vae_stitch_tiles(tiles, rows, cols, yov, xov);
    check(stitched.h() == 44 && stitched.w() == 64 && stitched.t() == 2 && stitched.c() == 3, "stitch_tiles output shape");
    bool tiles_untouched = tiles.size() == snapshot.size();
    for (size_t i = 0; i < tiles.size(); ++i)
        tiles_untouched = tiles_untouched && tiles[i].shape == snapshot[i].shape && tiles[i].data == snapshot[i].data;
    check(tiles_untouched, "stitch_tiles must not mutate input tiles (non-mutating rebinding)");
    // Non-overlap region of tile (0,0): [0, 14) x [0, 12) equals original tile (0,0) exactly.
    check(stitched.at(0, 0, 1, 3, 5) == snapshot[0].at(0, 0, 1, 3, 5), "non-overlap region preserved");
    // Along top row horizontal overlap j=1: piece j=0 keeps 12 columns so tile (0,1) blend starts at x = 12 (p = 0..3):
    // p=0 has weight_b = 0 -> a[12]; p=1 at x=13 blends a[13] and b[1] with weights 3/4 and 1/4.
    const float ov_w1 = 1.0f / 4.0f;
    const float expected_p1 = snapshot[0].at(0, 0, 0, 0, 13) * (1.0f - ov_w1) + snapshot[1].at(0, 0, 0, 0, 1) * ov_w1;
    check(close_f(stitched.at(0, 0, 0, 0, 12), snapshot[0].at(0, 0, 0, 0, 12), 1e-6f) &&
              close_f(stitched.at(0, 0, 0, 0, 13), expected_p1, 1e-4f),
          "stitch_tiles horizontal cross-fade weights");

    // Temporal chunking: T_v = 37 -> 7 chunks of 7 latent frames -> 124 output frames (Python-verified oracle).
    const MiniMaxH3VideoVaeConfig cfg;
    const VideoTemporalPlan plan = video_vae_temporal_plan(37, cfg);
    check(plan.tokens_chunk_size == 5 && plan.token_overlap == 2 && plan.frame_pre_padding == 3 && plan.frame_overlap == 5 &&
              plan.chunk_num_frames == 20 && plan.pad_tokens == 0 && plan.num_chunks == 7,
          "T_v=37 temporal plan constants");
    for (int i = 0; i < 7; ++i) check(video_vae_chunk_latent_frames(plan, i) == 7, "each of 7 chunks has 7 latent frames");

    static const std::vector<float> kExp37 = {
        2,        1.607f,  1.607f,  1.607f,  1.607f,  1.488f,  1.488f,  1.488f,  1.488f,  1.643f,
        1.643f,   1.643f,  1.643f,  2.072f,  2.072f,  2.072f,  2.072f,  2.775f,  3.752f,  3.752f,
        3.752f,   3.752f,  5.003f,  5.003f,  5.003f,  5.003f,  6.528f,  6.528f,  6.528f,  6.528f,
        8.327f,   8.327f,  8.327f,  8.327f,  10.4f,   12.747f, 12.747f, 12.747f, 12.747f, 15.368f,
        15.368f,  15.368f, 15.368f, 18.263f, 18.263f, 18.263f, 18.263f, 21.432f, 21.432f, 21.432f,
        21.432f,  24.875f, 28.592f, 28.592f, 28.592f, 28.592f, 32.583f, 32.583f, 32.583f, 32.583f,
        36.848f,  36.848f, 36.848f, 36.848f, 41.387f, 41.387f, 41.387f, 41.387f, 46.2f,   51.287f,
        51.287f,  51.287f, 51.287f, 56.648f, 56.648f, 56.648f, 56.648f, 62.283f, 62.283f, 62.283f,
        62.283f,  68.192f, 68.192f, 68.192f, 68.192f, 74.375f, 80.832f, 80.832f, 80.832f, 80.832f,
        87.563f,  87.563f, 87.563f, 87.563f, 94.568f, 94.568f, 94.568f, 94.568f, 101.847f, 101.847f,
        101.847f, 101.847f, 109.4f,  117.227f, 117.227f, 117.227f, 117.227f, 125.328f, 125.328f, 125.328f,
        125.328f, 133.703f, 133.703f, 133.703f, 133.703f, 142.352f, 142.352f, 142.352f, 142.352f, 151.275f,
        160.472f, 160.472f, 160.472f, 160.472f,
    };
    VideoTemporalStitcher stitcher(cfg, 37);
    for (int ci = 0; ci < plan.num_chunks; ++ci) {
        const int start = ci * plan.tokens_chunk_size;
        VideoVaeVolume clip(1, 3, 28, 2, 2);
        for (int f = 0; f < 28; ++f) {
            const float lv = 0.137f * (start + f / 4) * (start + f / 4) - 0.53f * (start + f / 4) + 2.0f;
            for (int c = 0; c < 3; ++c)
                for (int h = 0; h < 2; ++h)
                    for (int w = 0; w < 2; ++w) clip.at(0, c, f, h, w) = lv;
        }
        stitcher.push(clip);
    }
    const VideoVaeVolume out = stitcher.finish(false);
    check(out.t() == 124, "T_v=37 produces exactly 124 frames");
    check(out.data.size() == static_cast<size_t>(124 * 3 * 2 * 2), "output volume size matches 124 frames");
    float max_err = 0.0f;
    for (int t = 0; t < 124; ++t) {
        for (int c = 0; c < 3; ++c)
            for (int h = 0; h < 2; ++h)
                for (int w = 0; w < 2; ++w)
                    max_err = std::max(max_err, std::abs(out.at(0, c, t, h, w) - kExp37[static_cast<size_t>(t)]));
    }
    for (int t = 0; t < 124; ++t) {
        for (int c = 0; c < 3; ++c) {
            check(std::abs(out.at(0, c, t, 0, 0) - kExp37[static_cast<size_t>(t)]) < 2e-4f,
                  "frame " + std::to_string(t) + " matches Python reference oracle");
        }
    }
    std::printf("  [video] T_v=37 -> 7 chunks -> %d frames, max oracle diff %.6f\n", out.t(), max_err);

    // Padded temporal case T_v = 38 (pad_tokens = 4, repeat-last latent frame, trailing trim -> 128 frames).
    VideoTemporalStitcher stitcher38(cfg, 38);
    const auto p38 = stitcher38.plan();
    check(p38.num_chunks == 8 && p38.pad_tokens == 4, "T_v=38 plan has 8 chunks and pad_tokens=4");
    for (int ci = 0; ci < p38.num_chunks; ++ci) {
        const int l_clip = video_vae_chunk_latent_frames(p38, ci);
        VideoVaeVolume clip(1, 3, l_clip * 4, 2, 2);
        for (int f = 0; f < l_clip * 4; ++f) {
            const int lz = std::min(ci * 5 + f / 4, 37);
            const float lv = 0.137f * lz * lz - 0.53f * lz + 2.0f;
            for (int c = 0; c < 3; ++c)
                for (int h = 0; h < 2; ++h)
                    for (int w = 0; w < 2; ++w) clip.at(0, c, f, h, w) = lv;
        }
        stitcher38.push(clip);
    }
    check(stitcher38.finish(false).t() == 128, "T_v=38 with 4 repeated pad tokens produces 128 frames");

    // ImageNet denorm: clamp(dec * std + mean, 0, 1).
    VideoVaeVolume im(1, 3, 1, 1, 1);
    im.at(0, 0, 0, 0, 0) = 0.0f;
    im.at(0, 1, 0, 0, 0) = 10.0f;
    im.at(0, 2, 0, 0, 0) = 0.5f;
    video_vae_imagenet_denorm(im, {0.485f, 0.456f, 0.406f}, {0.229f, 0.224f, 0.225f});
    check(close_f(im.at(0, 0, 0, 0, 0), 0.485f, 1e-6f) && close_f(im.at(0, 1, 0, 0, 0), 1.0f, 1e-6f) &&
              close_f(im.at(0, 2, 0, 0, 0), 0.5f * 0.225f + 0.406f, 1e-6f),
          "ImageNet denorm mean / positive clip / linear formula");
    VideoVaeVolume im_neg(1, 3, 1, 1, 1);
    im_neg.data = {-100.0f, -100.0f, -100.0f};
    video_vae_imagenet_denorm(im_neg, {0.485f, 0.456f, 0.406f}, {0.229f, 0.224f, 0.225f});
    check(im_neg.data[0] == 0.0f && im_neg.data[1] == 0.0f && im_neg.data[2] == 0.0f, "ImageNet denorm negative clamp to 0");

    // Fail-closed temporal & stitch tests.
    expect_throw([&] { video_vae_temporal_plan(1, cfg); }, "T_v=1 yields zero chunks -> rejected");
    VideoTemporalStitcher st(cfg, 37);
    expect_throw([&] { st.finish(false); }, "finish before all chunks pushed");
    expect_throw([&] {
        VideoVaeVolume bad(1, 3, 10, 2, 2);
        st.push(bad);
    }, "wrong clip length pushed to stitcher");
    expect_throw([&] { video_vae_stitch_tiles(snapshot, 3, 4, yov, xov); }, "stitch grid count mismatch");
}

void test_video_rope_and_synthetic_vit() {
    // Default real specs: 585 tensors (583 decoder.* + 2 post_quant_conv.*).
    const auto default_specs = minimax_h3_video_vae_tensor_specs(MiniMaxH3VideoVaeConfig{});
    check(default_specs.size() == 585, "default video tensor spec count is 585");
    size_t dec_count = 0;
    bool ff_shape_ok = false, pq_shape_ok = false;
    for (const auto& s : default_specs) {
        if (s.name.starts_with("decoder.")) ++dec_count;
        if (s.name == "decoder.transformer_blocks.0.ff.net.0.proj.weight") ff_shape_ok = (s.shape == std::vector<int64_t>{16384, 2048});
        if (s.name == "post_quant_conv.weight") pq_shape_ok = (s.shape == std::vector<int64_t>{24, 24, 1, 1, 1});
    }
    check(dec_count == 583 && ff_shape_ok && pq_shape_ok, "583 decoder tensors, exact ff.net.0.proj and post_quant_conv shapes");

    MiniMaxH3VideoVaeConfig cfg = tiny_video_cfg();
    check(cfg.dim() == 32 && cfg.rotary_dim() == 12, "dim=32, rotary_dim = int(16 * 0.75) = 12");

    // RoPE exactness on dim_ratio = 0.75: 12 of 16 head channels rotate in split-half pairs (j, j+6), last 4 pass through.
    const VideoVaeRopeTables rope = video_vae_build_rope(2, 2, 2, cfg.rotary_dim(), cfg.decoder_rope_theta, 3);
    check(rope.tokens == 11 && rope.rot_half == 6, "RoPE tokens = 8 patches + 3 suffix = 11, rot_half = 6");
    // Analytical inv_freq oracle for f > 0: token 7 has (t,h,w)=(1,1,1) -> cell center pos = +0.5 on every axis.
    // With rotary_dim=12, fpa=2, step=0.5, theta=100: f=0 -> inv_freq=1.0, f=1 -> inv_freq=1.0/sqrt(100)=0.1.
    const double kPi = 3.14159265358979323846;
    for (int a = 0; a < 3; ++a)
        for (int f = 0; f < 2; ++f) {
            const float inv_freq_ref = 1.0f / std::pow(cfg.decoder_rope_theta, static_cast<float>(f) * (6.0f / cfg.rotary_dim()));
            const float ang_ref = static_cast<float>(2.0 * kPi * 0.5) * inv_freq_ref;
            const size_t idx = static_cast<size_t>(7 * rope.rot_half + a * 2 + f);
            check(close_f(rope.cos[idx], std::cos(ang_ref), 1e-6f) && close_f(rope.sin[idx], std::sin(ang_ref), 1e-6f),
                  "RoPE analytical inv_freq oracle matches theta^(-f/fpa)");
        }
    for (int j = 0; j < rope.rot_half; ++j)
        for (int tok : {8, 9, 10}) {
            check(close_f(rope.cos[static_cast<size_t>(tok * rope.rot_half + j)], 1.0f, 1e-6f) &&
                      close_f(rope.sin[static_cast<size_t>(tok * rope.rot_half + j)], 0.0f, 1e-6f),
                  "suffix register/zero tokens sit at position (0,0,0)");
        }

    std::vector<float> q(11 * 2 * 16);
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.03f * static_cast<float>(i + 1) - 1.0f;
    std::vector<float> q0 = q;
    video_vae_apply_rope_cpu(q.data(), rope.tokens, 2, 16, rope);
    for (int tok = 0; tok < rope.tokens; ++tok)
        for (int h = 0; h < 2; ++h) {
            const float* row0 = q0.data() + (static_cast<size_t>(tok) * 2 + h) * 16;
            const float* row = q.data() + (static_cast<size_t>(tok) * 2 + h) * 16;
            for (int j = 0; j < 6; ++j) {
                const size_t ci = static_cast<size_t>(tok * 6 + j);
                const float c = rope.cos[ci], s = rope.sin[ci];
                check(close_f(row[j], row0[j] * c - row0[j + 6] * s, 1e-6f) &&
                          close_f(row[j + 6], row0[j + 6] * c + row0[j] * s, 1e-6f),
                      "RoPE split-half pair rotation");
            }
            for (int d = 12; d < 16; ++d) check(row[d] == row0[d], "RoPE pass-through channels beyond dim_ratio unchanged bitwise");
            for (int j = 0; j < 6; ++j)
                check(close_f(rope.cos[static_cast<size_t>(tok * 6 + j)] * rope.cos[static_cast<size_t>(tok * 6 + j)] +
                                  rope.sin[static_cast<size_t>(tok * 6 + j)] * rope.sin[static_cast<size_t>(tok * 6 + j)],
                              1.0f, 1e-5f),
                      "cos^2 + sin^2 == 1");
        }

    // Synthetic 1-block ViT tile decoder: determinism + finite + unpatchify shape.
    VideoVaeVolume z(1, 4, 3, 4, 4); // 3*4*4 = 48 patches, pixel 6 x 8 x 8 per channel
    for (auto& v : z.data) v = frand();
    const auto w = VideoVaeHostWeights::synthetic(cfg, 99u);
    const VideoVaeVolume o1 = video_vae_forward_tile_cpu(z, cfg, w);
    const VideoVaeVolume o2 = video_vae_forward_tile_cpu(z, cfg, w);
    check(o1.shape == std::array<int, 5>{1, 3, 6, 8, 8}, "tile ViT unpatchify output [1, 3, 3*2, 4*2, 4*2]");
    check(o1.data == o2.data, "1-block synthetic ViT CPU decode is bitwise deterministic");
    bool all_finite = true;
    for (const float v : o1.data) all_finite = all_finite && std::isfinite(v);
    check(all_finite, "synthetic ViT output finite");

    // Full tiled + temporal + denorm CPU decode on a small latent grid (both tiled and untiled, B=1).
    VideoVaeVolume lat(1, 4, 7, 6, 8); // 7 latent frames -> T_v=7; H_l=6 (12px), W_l=8 (16px)
    for (auto& v : lat.data) v = frand();
    const VideoVaeVolume full_tiled = video_vae_decode_cpu(lat, cfg, w, false, true);
    const VideoVaeVolume full_tiled2 = video_vae_decode_cpu(lat, cfg, w, false, true);
    const VideoTemporalPlan p7 = video_vae_temporal_plan(7, cfg);
    check(p7.num_chunks == 3 && p7.pad_tokens == 0 && full_tiled.t() == 14 && full_tiled.h() == 12 && full_tiled.w() == 16,
          "tiny full video CPU decode frame count (7 latents -> 14 frames) and spatial geometry");
    check(full_tiled.data == full_tiled2.data, "full video CPU decode bitwise deterministic");

    // Untiled path check (use_tiling = false).
    auto untiled_cfg = cfg;
    untiled_cfg.use_tiling = false;
    const VideoVaeVolume full_untiled = video_vae_decode_cpu(lat, untiled_cfg, w, false, true);
    check(full_untiled.shape == full_tiled.shape, "untiled CPU decode matches tiled shape");
    bool untiled_finite = true;
    for (const float v : full_untiled.data) untiled_finite = untiled_finite && std::isfinite(v) && v >= 0.0f && v <= 1.0f;
    check(untiled_finite, "untiled CPU decode values finite and in [0,1]");

    // Mismatched row heights rejected by stitch_tiles.
    expect_throw([] {
        std::vector<VideoVaeVolume> bad_tiles = {VideoVaeVolume(1, 3, 2, 4, 4), VideoVaeVolume(1, 3, 2, 6, 4)};
        (void)video_vae_stitch_tiles(bad_tiles, 1, 2, {}, {1});
    }, "mismatched row heights rejected by stitch_tiles");

    // Repeat-last-frame pad_tokens > 0 path through full CPU pipeline: T_v = 10 -> pad_tokens = 1 -> 20 frames.
    VideoVaeVolume lat10(1, 4, 10, 4, 4);
    for (auto& v : lat10.data) v = frand() * 0.5f;
    const VideoVaeVolume full10 = video_vae_decode_cpu(lat10, cfg, w, false, true);
    check(full10.t() == 20 && video_vae_temporal_plan(10, cfg).pad_tokens == 1, "T_v=10 repeat-last padding -> 20 output frames");
    bool in01 = true, finite2 = true;
    for (const float v : full_tiled.data) {
        in01 = in01 && v >= 0.0f && v <= 1.0f;
        finite2 = finite2 && std::isfinite(v);
    }
    check(in01 && finite2, "full CPU video decode values clamped to [0,1] and finite");

    // ImageNet denorm disabled check: output is raw ViT range (not bounded to [0,1]).
    const VideoVaeVolume raw_out = video_vae_decode_cpu(lat, cfg, w, false, false);
    bool differs = false;
    for (size_t i = 0; i < raw_out.size(); ++i)
        if (raw_out.data[i] != full_tiled.data[i]) differs = true;
    check(differs, "raw decode differs from ImageNet-denormalized decode");

    // Fail-closed config / shape tests.
    expect_throw([] {
        auto bad = tiny_video_cfg();
        bad.decoder_attention_head_dim = 10; // int(10*0.75)=7 not divisible by 6
        bad.validate();
    }, "rope dim not divisible by 6");
    expect_throw([] {
        auto bad = tiny_video_cfg();
        bad.latents_mean.pop_back();
        bad.validate();
    }, "latents_mean wrong length");
    expect_throw([] {
        auto bad = tiny_video_cfg();
        bad.token_drop = -1;
        bad.validate();
    }, "negative token_drop");
    expect_throw([] {
        auto bad = tiny_video_cfg();
        bad.decoder_rope_theta = 1.0f;
        bad.validate();
    }, "rope theta <= 1");
    expect_throw([&] {
        VideoVaeVolume badc(1, 5, 3, 4, 4);
        video_vae_forward_tile_cpu(badc, cfg, w);
    }, "CPU tile wrong latent channels");
    expect_throw([&] {
        auto badw = w;
        badw.blocks[0].q_w.resize(10);
        video_vae_forward_tile_cpu(z, cfg, badw);
    }, "CPU block weight wrong size");
    expect_throw([] { video_vae_unpatchify(nullptr, 1, 1, 1, 1, 3, 2, 2); }, "unpatchify null pointer");
}

// The opt-in BF16 block linears: default, card layout, rounding, fail-closed limits and distance from FP32.
void test_video_bf16_gemm() {
    check(!MiniMaxH3VideoVaeOptions{}.bf16_gemm, "bf16_gemm is off by default");

    // Strict FP32 plan: every tensor in one arena, each at the next multiple of 16 floats, and nothing for BF16.
    const MiniMaxH3VideoVaeConfig real;
    const auto specs = minimax_h3_video_vae_tensor_specs(real);
    const auto elems_of = [](const VideoVaeTensorSpec& s) {
        uint64_t e = 1;
        for (const int64_t d : s.shape) e *= static_cast<uint64_t>(d);
        return e;
    };
    const VideoVaeWeightPlan strict = video_vae_weight_plan(real, false);
    check(strict.slots.size() == specs.size() && strict.bf16_elems == 0 && strict.pack_elems == 0, "FP32 plan has no BF16 part");
    uint64_t total = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        total = (total + 15) / 16 * 16;
        check(!strict.slots[i].bf16 && strict.slots[i].offset == total, "FP32 plan offset of " + specs[i].name);
        total += elems_of(specs[i]);
    }
    check(strict.f32_elems == total, "FP32 plan arena size");

    // BF16 plan: exactly the 12 linear tensors of each block move, without overlap.
    const VideoVaeWeightPlan plan = video_vae_weight_plan(real, true);
    const std::set<std::string> linear_tensors = {
        "attn.to_q.weight", "attn.to_q.bias", "attn.to_k.weight", "attn.to_k.bias", "attn.to_v.weight", "attn.to_v.bias",
        "attn.to_out.0.weight", "attn.to_out.0.bias", "ff.net.0.proj.weight", "ff.net.0.proj.bias", "ff.net.2.weight", "ff.net.2.bias"};
    uint64_t end_f32 = 0, end_bf16 = 0, block_elems = 0;
    size_t moved = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const VideoVaeWeightSlot& s = plan.slots[i];
        const std::string prefix = "decoder.transformer_blocks.";
        bool want = false;
        if (specs[i].name.starts_with(prefix))
            want = linear_tensors.count(specs[i].name.substr(specs[i].name.find('.', prefix.size()) + 1)) != 0;
        check(s.bf16 == want, "BF16 plan moves only block linears: " + specs[i].name);
        uint64_t& end = s.bf16 ? end_bf16 : end_f32;
        check(s.offset >= end && s.offset * (s.bf16 ? 2 : 4) % 64 == 0, "BF16 plan slot is aligned and does not overlap");
        end = s.offset + elems_of(specs[i]); // no padding inside: all sizes are multiples of 16
        if (!s.bf16) continue;
        ++moved;
        block_elems += elems_of(specs[i]);
        check(s.n == specs[i].shape[0] && s.k == (specs[i].shape.size() == 2 ? specs[i].shape[1] : 0), "BF16 slot shape");
        if (s.k == 0) continue;
        check(s.layout == (s.n == 16384 ? vid::WeightLayout::RowMajor : vid::WeightLayout::Vnni16), "row-major only for ff.net.0.proj");
        // 1797 = 7 * 16 * 16 patches + 4 registers + 1; not a multiple of the 32-row tile.
        for (const int rows : {1, 1797, 2053})
            check(vid::choose_gemm_route(0, s.offset * 2, 0, 0, s.layout, rows, s.n, s.k) == vid::GemmRoute::Xmx, "block linear takes XMX");
    }
    check(moved == 36 * 12 && end_f32 == plan.f32_elems && end_bf16 == plan.bf16_elems, "BF16 plan arena sizes");
    check(plan.pack_elems == uint64_t{2048} * 8192, "packing buffer holds ff.net.2, the largest Vnni16 weight");
    const double strict_gib = static_cast<double>(strict.f32_elems) * 4 / (1 << 30);
    const double bf16_gib = (static_cast<double>(plan.f32_elems) * 4 + static_cast<double>(plan.bf16_elems) * 2) / (1 << 30);
    std::printf("    weights: FP32 %.3f GiB, bf16_gemm %.3f GiB (%.1f %% less)\n", strict_gib, bf16_gib, 100 * (1 - bf16_gib / strict_gib));
    check(block_elems > 2'400'000'000u && bf16_gib < 0.55 * strict_gib, "bf16_gemm saves at least 45 % of the weight memory");

    // Fail closed. Such a config still loads in FP32.
    const MiniMaxH3VideoVaeConfig cfg = tiny_video_cfg(); // dim = 32
    check(video_vae_weight_plan(cfg, false).slots.size() == minimax_h3_video_vae_tensor_specs(cfg).size(), "dim 32 is fine in FP32");
    bool invalid = false;
    try {
        (void)video_vae_weight_plan(cfg, true);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    check(invalid, "bf16_gemm rejects a dim that is not a multiple of 64 with std::invalid_argument");

    // Rounding: nearest, ties to even, NaN canonical, and the loader's bulk conversion agrees with the kernel's function.
    const auto bits = [](uint32_t u) { return std::bit_cast<float>(u); };
    check(vid::f32_to_bf16(bits(0x3F808000u)) == 0x3F80 && vid::f32_to_bf16(bits(0x3F818000u)) == 0x3F82, "BF16 ties go to even");
    check(vid::f32_to_bf16(bits(0x3F807FFFu)) == 0x3F80 && vid::f32_to_bf16(bits(0x3F808001u)) == 0x3F81, "BF16 rounds to nearest");
    check(vid::f32_to_bf16(-0.0f) == 0x8000 && vid::f32_to_bf16(bits(0x7FA00001u)) == 0x7FC0, "BF16 signed zero and NaN");
    std::vector<float> src(4099);
    for (auto& v : src) v = std::ldexp(frand(), static_cast<int>(frand() * 40.0f));
    std::vector<uint16_t> bulk(src.size());
    ltx25::convert_f32_to_bf16(reinterpret_cast<const std::byte*>(src.data()), bulk);
    for (size_t i = 0; i < src.size(); ++i) {
        check(bulk[i] == vid::f32_to_bf16(src[i]), "loader and kernel round alike");
        check(std::abs(vid::bf16_to_f32(bulk[i]) - src[i]) <= std::abs(src[i]) / 256.0f, "BF16 relative error is at most 2^-8");
    }

    // One linear in both layouts: values BF16 holds exactly give the exact product. 5 rows, not a multiple of any tile.
    for (const int n : {32, 4128}) {
        const int m = 5, k = 40;
        std::vector<float> x(static_cast<size_t>(m) * k), w(static_cast<size_t>(n) * k), b(static_cast<size_t>(n));
        for (auto* v : {&x, &w, &b})
            for (auto& e : *v) e = std::round(frand() * 16.0f);
        check(video_vae_detail::vv_linear_bf16(x, m, k, w, b, n) == video_vae_detail::vv_linear(x, m, k, w, b, n),
              "BF16 linear is exact on small integers");
    }

    // A whole tile: close to FP32, and the default argument is the strict path.
    VideoVaeVolume z(1, 4, 3, 4, 4);
    for (auto& v : z.data) v = frand();
    const auto w = VideoVaeHostWeights::synthetic(cfg, 99u);
    const VideoVaeVolume f32 = video_vae_forward_tile_cpu(z, cfg, w), off = video_vae_forward_tile_cpu(z, cfg, w, false);
    const VideoVaeVolume bf16 = video_vae_forward_tile_cpu(z, cfg, w, true);
    check(f32.data == off.data, "bf16_gemm = false is bitwise the strict tile");
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < f32.size(); ++i) {
        err += std::pow(static_cast<double>(bf16.data[i]) - f32.data[i], 2);
        ref += std::pow(static_cast<double>(f32.data[i]), 2);
    }
    const double rel = std::sqrt(err / ref);
    std::printf("    synthetic 1-block tile, BF16 vs FP32: rel_l2 = %.2e\n", rel);
    check(rel > 0.0 && rel < 1e-2, "BF16 tile is near, but not equal to, the FP32 tile");
}

// ---------------------------------------------------------------------------------------------------------------------
// Audio VAE tests
// ---------------------------------------------------------------------------------------------------------------------
// Independent direct-loop model matching the GPU kernels (compared against the two-step reference operators).
AudioTensor direct_upsample_model(const AudioTensor& x, const std::vector<float>& filter, int ratio) {
    const int k = static_cast<int>(filter.size());
    const int pad = k / ratio - 1;
    const int pad_left = pad * ratio + (k - ratio) / 2, pad_right = pad * ratio + (k - ratio + 1) / 2;
    const int l_pad = x.l + 2 * pad;
    const int l_out = (l_pad - 1) * ratio + k - pad_left - pad_right;
    AudioTensor out(x.b, x.c, l_out);
    for (int b = 0; b < x.b; ++b)
        for (int c = 0; c < x.c; ++c)
            for (int t_out = 0; t_out < l_out; ++t_out) {
                const int ty = t_out + pad_left;
                float acc = 0.0f;
                for (int kk = 0; kk < k; ++kk) {
                    const int num = ty - kk;
                    if (num < 0 || num % ratio != 0) continue;
                    const int tp = num / ratio;
                    if (tp < l_pad) {
                        const int ti = std::min(std::max(tp - pad, 0), x.l - 1);
                        acc += x.at(b, c, ti) * filter[static_cast<size_t>(kk)];
                    }
                }
                out.at(b, c, t_out) = static_cast<float>(ratio) * acc;
            }
    return out;
}

AudioTensor direct_downsample_model(const AudioTensor& x, const std::vector<float>& filter, int ratio) {
    const int k = static_cast<int>(filter.size());
    const int pad_left = k / 2 - (k % 2 == 0 ? 1 : 0), pad_right = k / 2;
    const int l_out = (x.l + pad_left + pad_right - k) / ratio + 1;
    AudioTensor out(x.b, x.c, l_out);
    for (int b = 0; b < x.b; ++b)
        for (int c = 0; c < x.c; ++c)
            for (int t = 0; t < l_out; ++t) {
                float acc = 0.0f;
                for (int kk = 0; kk < k; ++kk) {
                    const int ti = std::min(std::max(t * ratio + kk - pad_left, 0), x.l - 1);
                    acc += x.at(b, c, ti) * filter[static_cast<size_t>(kk)];
                }
                out.at(b, c, t) = acc;
            }
    return out;
}

void test_audio_primitives() {
    // 1. weight_norm exact formula: W[i,j] = v[i,j] * (g[i] / ||v[i]||_2), including ConvTranspose1d [C_in, C_out, k] grouping.
    {
        const size_t rows = 4, per_row = 12; // ConvTranspose1d style: per_row = C_out*k for fixed C_in
        std::vector<float> v(rows * per_row), g(rows);
        for (size_t i = 0; i < v.size(); ++i) v[i] = frand();
        for (size_t i = 0; i < rows; ++i) g[i] = (i % 2 ? -1.0f : 1.0f) * (0.5f + static_cast<float>(i));
        const auto wn = weight_norm_f32(v, g, rows, per_row);
        float max_diff = 0.0f;
        for (size_t i = 0; i < rows; ++i) {
            double ss = 0.0;
            for (size_t j = 0; j < per_row; ++j) ss += static_cast<double>(v[i * per_row + j]) * v[i * per_row + j];
            const float norm = static_cast<float>(std::sqrt(ss));
            double wnorm = 0.0;
            for (size_t j = 0; j < per_row; ++j) {
                const float exp_v = v[i * per_row + j] * (g[i] / norm);
                max_diff = std::max(max_diff, std::abs(wn[i * per_row + j] - exp_v));
                wnorm += static_cast<double>(wn[i * per_row + j]) * wn[i * per_row + j];
            }
            check(close_f(static_cast<float>(std::sqrt(wnorm)), std::abs(g[i]), 1e-4f), "weight_norm row L2 norm equals |g|");
        }
        check(max_diff == 0.0f, "weight_norm matches exact formula bit-for-bit");
        std::vector<float> bad_v(rows * per_row, 0.0f);
        expect_throw([&] { weight_norm_f32(bad_v, g, rows, per_row); }, "weight_norm zero row norm rejected");
        expect_throw([&] { weight_norm_f32(v, g, rows + 1, per_row); }, "weight_norm shape mismatch rejected");
    }

    // 2. SnakeBeta exact formula: x + (exp(beta)+1e-9)^-1 * sin(exp(alpha)*x)^2.
    {
        AudioTensor x(2, 3, 19);
        for (auto& val : x.data) val = frand() * 4.0f;
        std::vector<float> al = {-0.4f, 0.2f, 0.7f}, be = {0.1f, -0.3f, 1.2f};
        const AudioTensor y = audio_snake_beta_cpu(x, al, be);
        float max_d = 0.0f;
        for (int b = 0; b < x.b; ++b)
            for (int c = 0; c < x.c; ++c)
                for (int t = 0; t < x.l; ++t) {
                    const float v = x.at(b, c, t);
                    const float alpha = std::exp(al[static_cast<size_t>(c)]), beta = std::exp(be[static_cast<size_t>(c)]);
                    const float s = std::sin(alpha * v);
                    const float exp_v = v + (1.0f / (beta + 1e-9f)) * (s * s);
                    max_d = std::max(max_d, std::abs(y.at(b, c, t) - exp_v));
                }
        check(max_d == 0.0f, "SnakeBeta matches exact formula bit-for-bit");
        expect_throw([&] { audio_snake_beta_cpu(x, std::vector<float>{0.0f}, be); }, "SnakeBeta wrong alpha length");
    }

    // 3. Kaiser-sinc filter and Activation1d UpSample1d/DownSample1d (replicate pad, scaling, lengths).
    const auto filt = audio_activation_filter(2, 12);
    check(filt.size() == 12, "Activation1d filter has 12 taps");
    // Known values from the released checkpoint's filter buffer (match within float32 rounding).
    static const float kCkptF[12] = {0.0020289647f, 0.0093894657f, -0.0255434588f, -0.0576573834f, 0.1285725832f, 0.4432097971f,
                                     0.4432097971f, 0.1285725832f, -0.0576573834f, -0.0255434588f, 0.0093894657f, 0.0020289647f};
    float max_fd = 0.0f, fsum = 0.0f;
    for (int i = 0; i < 12; ++i) {
        max_fd = std::max(max_fd, std::abs(filt[static_cast<size_t>(i)] - kCkptF[i]));
        fsum += filt[static_cast<size_t>(i)];
    }
    check(max_fd < 1e-6f && std::abs(fsum - 1.0f) < 1e-6f, "Kaiser-sinc filter matches checkpoint buffer values and sums to 1");
    const auto odd_f = kaiser_sinc_filter1d(0.25, 0.3, 11);
    float odd_sum = 0.0f;
    for (const float v : odd_f) odd_sum += v;
    check(odd_f.size() == 11 && std::abs(odd_f[4] - odd_f[6]) < 1e-7f && std::abs(odd_f[0] - odd_f[10]) < 1e-7f &&
              std::abs(odd_sum - 1.0f) < 1e-6f,
          "odd kernel Kaiser-sinc is symmetric and sums to 1");

    for (const int L : {1, 2, 3, 7, 17, 64}) {
        AudioTensor x(2, 4, L);
        for (auto& v : x.data) v = frand();
        const AudioTensor up = audio_upsample1d_cpu(x, filt, 2);
        const AudioTensor up_direct = direct_upsample_model(x, filt, 2);
        check(up.l == 2 * L && up.b == 2 && up.c == 4, "UpSample1d length is exactly L * ratio (including L=1)");
        check(up.data.size() == up_direct.data.size(), "UpSample1d direct model shape");
        float ud = 0.0f;
        for (size_t i = 0; i < up.data.size(); ++i) ud = std::max(ud, std::abs(up.data[i] - up_direct.data[i]));
        check(ud < 1e-6f, "UpSample1d two-step reference matches GPU direct formula");

        const AudioTensor down = audio_downsample1d_cpu(x, filt, 2);
        const AudioTensor down_direct = direct_downsample_model(x, filt, 2);
        const int exp_dl = (L + 11 - 12) / 2 + 1;
        check(down.l == exp_dl, "DownSample1d exact output length");
        float dd = 0.0f;
        for (size_t i = 0; i < down.data.size(); ++i) dd = std::max(dd, std::abs(down.data[i] - down_direct.data[i]));
        check(dd < 1e-6f, "DownSample1d reference matches GPU direct formula");

        // Round-trip Activation1d length preservation: DownSample(UpSample(x)) has length L.
        const AudioTensor rt = audio_downsample1d_cpu(up, filt, 2);
        check(rt.l == x.l, "DownSample(UpSample(x)) preserves length L for all L including odd");

        // Replicate pad check at boundary: with L=1 every replicate-padded sample equals x[0].
        if (L == 1) {
            for (int b = 0; b < x.b; ++b)
                for (int c = 0; c < x.c; ++c)
                    check(std::abs(down.at(b, c, 0) - x.at(b, c, 0)) < 1e-5f,
                          "L=1 DownSample replicate sum ~ x[b,c,0] (filter sums to 1)");
        }
    }

    // 4. ConvTranspose1d length: T_a = 207 -> 165,600 samples at 32 kHz through the 7 stages.
    const MiniMaxH3AudioVaeConfig real_cfg;
    check(real_cfg.hop_length() == 800 && real_cfg.sampling_rate == 32000, "audio hop length 800, sample rate 32000");
    check(real_cfg.total_output_length(207) == 165600 && 207 * 800 == 165600, "207 audio latents -> 165,600 samples");
    const std::vector<int> expected_stage_lens{1035, 5175, 10350, 20700, 41400, 82800, 165600};
    int l_acc = 207;
    for (int i = 0; i < 7; ++i) {
        l_acc = real_cfg.upsample_out_length(i, l_acc);
        check(l_acc == expected_stage_lens[static_cast<size_t>(i)], "stage upsample length step " + std::to_string(i));
    }
    // Run actual ConvTranspose1d CPU operator at stage lengths with small channels to verify shape and bias handling.
    {
        AudioTensor x(2, 3, 207);
        std::vector<float> w(3 * 4 * 9, 0.05f), bias(4, 0.1f); // [C_in=3, C_out=4, k=9]
        for (auto& v : x.data) v = 0.5f;
        for (auto& v : w) v = 0.1f;
        const AudioTensor y = audio_conv_transpose1d_cpu(x, w, bias, 5, 1, 2, 0, 4);
        check(y.l == 1035 && y.c == 4 && y.b == 2, "ConvTranspose1d 207 -> 1035 output shape");
        // Interior output index t=100 receives k=9 taps from x=0.5 each weighted 0.1 -> sum of valid taps: since stride=5, ~2 taps per t.
        bool finite_y = true;
        for (const float v : y.data) finite_y = finite_y && std::isfinite(v);
        check(finite_y && y.at(0, 0, 0) > 0.1f, "ConvTranspose1d values finite and non-trivial at boundary");
    }
    expect_throw([] { audio_conv_transpose1d_cpu(AudioTensor(1, 1, 1), std::vector<float>(4, 0.1f), {}, 5, 1, 10, 0, 1); },
                 "ConvTranspose1d non-positive output length rejected");
}

void test_audio_synthetic_decode() {
    // Tiny synthetic 1-stage decode: finite, bitwise deterministic, correct output lengths, stereo permute.
    const auto cfg = tiny_audio_cfg();
    cfg.validate();
    const auto w = AudioVaeHostWeights::synthetic(cfg, 4242u);
    AudioTensor lat(2, cfg.latent_channels, 7); // B=2 stereo-as-batch -> [2, 32, T] in real model; here C=4 synthetic
    for (auto& v : lat.data) v = frand();
    const AudioTensor o1 = audio_vae_decode_cpu(lat, cfg, w, false);
    const AudioTensor o2 = audio_vae_decode_cpu(lat, cfg, w, false);
    check(o1.b == 2 && o1.c == 1 && o1.l == 14, "1-stage decode output [2, 1, T_a * 2]");
    check(o1.data == o2.data, "synthetic audio decode bitwise deterministic");
    bool ok_range = true;
    for (const float v : o1.data) ok_range = ok_range && std::isfinite(v) && v >= -1.0f && v <= 1.0f;
    check(ok_range, "audio decode output finite and clamped to [-1, 1]");

    const AudioTensor st = audio_vae_permute_1_0_2(o1);
    check(st.b == 1 && st.c == 2 && st.l == 14, "permute(1,0,2) gives [1, 2, N] stereo");
    bool st_ok = true;
    for (int t = 0; t < st.l; ++t) {
        st_ok = st_ok && st.at(0, 0, t) == o1.at(0, 0, t) && st.at(0, 1, t) == o1.at(1, 0, t);
    }
    check(st_ok, "stereo channels map to batch items exactly");

    // Denormalization equivalence: pre-denormalized inputs with input_denormalized=true match raw inputs with false.
    AudioTensor pre = lat;
    for (int b = 0; b < pre.b; ++b)
        for (int c = 0; c < pre.c; ++c)
            for (int t = 0; t < pre.l; ++t) pre.at(b, c, t) = pre.at(b, c, t) * cfg.latents_std[c] + cfg.latents_mean[c];
    const AudioTensor o_pre = audio_vae_decode_cpu(pre, cfg, w, true);
    float dd = 0.0f;
    for (size_t i = 0; i < o1.data.size(); ++i) dd = std::max(dd, std::abs(o1.data[i] - o_pre.data[i]));
    check(dd < 1e-5f, "latent denorm equivalence");

    // 7-stage default geometry on a small-channel model with T_a=3 (3 -> 2400 samples) end-to-end on CPU.
    MiniMaxH3AudioVaeConfig seven_cfg;
    seven_cfg.latent_dim = 32;
    seven_cfg.latent_channels = 4;
    seven_cfg.decoder_dim = 128; // divisible by 2^7 = 128 -> C_last = 1
    seven_cfg.latents_mean.assign(4, 0.0f);
    seven_cfg.latents_std.assign(4, 1.0f);
    const auto seven_w = AudioVaeHostWeights::synthetic(seven_cfg, 777u);
    const AudioTensor lat7(2, 4, 3);
    const AudioTensor out7 = audio_vae_decode_cpu(lat7, seven_cfg, seven_w, false);
    check(out7.b == 2 && out7.c == 1 && out7.l == 2400, "7-stage default rates: T_a=3 -> 2400 samples");
    check(audio_vae_permute_1_0_2(out7).c == 2, "7-stage stereo permute channels = 2");

    // Audio tensor spec & fail-closed config checks.
    const MiniMaxH3AudioVaeConfig real_cfg;
    const auto aspecs = minimax_h3_audio_vae_tensor_specs(real_cfg);
    check(aspecs.size() == 914, "default audio decoder tensor spec count is 914");
    expect_throw([] {
        auto bad = tiny_audio_cfg();
        bad.decoder_kernel_sizes = {1}; // k = 1 < rate = 2 -> negative padding
        bad.validate();
    }, "upsample kernel < rate rejected");
    expect_throw([] {
        auto bad = tiny_audio_cfg();
        bad.resblock_kernel_sizes = {4}; // even kernel
        bad.validate();
    }, "even resblock kernel rejected");
    expect_throw([] {
        auto bad = tiny_audio_cfg();
        bad.decoder_dim = 15; // not divisible by 2^1
        bad.validate();
    }, "decoder_dim not divisible by stage factor rejected");
    expect_throw([&] {
        AudioTensor wrong_c(1, 5, 4);
        audio_vae_decode_cpu(wrong_c, cfg, w, false);
    }, "audio wrong latent channel count rejected");
}

// ---------------------------------------------------------------------------------------------------------------------
// Checkpoint binder, multi-shard weight_map and pread-only reader tests (synthetic files in a unique temp dir)
// ---------------------------------------------------------------------------------------------------------------------
void test_checkpoint_binders() {
    char tmpl[] = "/tmp/minimax_h3_vae_cpu_test_XXXXXX";
    const char* dir_c = ::mkdtemp(tmpl);
    check(dir_c != nullptr, "mkdtemp succeeded");
    const std::string dir(dir_c);

    try {
        // --- Video 2-shard checkpoint ---
        const MiniMaxH3VideoVaeConfig vcfg = tiny_video_cfg();
        const auto vspecs = minimax_h3_video_vae_tensor_specs(vcfg);
        std::vector<RawTensorBlob> all_blobs = blobs_for_specs(vspecs);
        RawTensorBlob enc_blob{"encoder.unused.weight", "F32", {2, 2}, {0.1f, 0.2f, 0.3f, 0.4f}};
        all_blobs.push_back(enc_blob);

        std::vector<RawTensorBlob> shard_a, shard_b;
        for (size_t i = 0; i < all_blobs.size(); ++i)
            (i % 2 == 0 ? shard_a : shard_b).push_back(all_blobs[i]);

        const std::string sa = "model-00001-of-00002.safetensors", sb = "model-00002-of-00002.safetensors";
        write_safetensors(dir + "/" + sa, shard_a);
        write_safetensors(dir + "/" + sb, shard_b);

        auto write_index = [&](const std::vector<RawTensorBlob>& a, const std::vector<RawTensorBlob>& b,
                               const std::map<std::string, std::string>& override_map = {}) {
            std::string wm = "{";
            bool first = true;
            auto put = [&](const std::string& k, const std::string& v) {
                if (!first) wm += ",";
                first = false;
                wm += "\"" + k + "\":\"" + v + "\"";
            };
            for (const auto& t : a) put(t.name, sa);
            for (const auto& t : b) put(t.name, sb);
            for (const auto& [k, v] : override_map) put(k, v);
            wm += "}";
            std::string full = "{\"metadata\":{\"total_size\":0},\"weight_map\":" + wm + "}";
            FILE* f = std::fopen((dir + "/diffusion_pytorch_model.safetensors.index.json").c_str(), "wb");
            if (!f || std::fwrite(full.data(), 1, full.size(), f) != full.size() || std::fclose(f) != 0)
                throw std::runtime_error("write index failed");
        };
        write_index(shard_a, shard_b);
        {
            auto set = MiniMaxH3VideoShardSet::open(dir + "/diffusion_pytorch_model.safetensors.index.json");
            const auto bound = set.bind_decoder(vcfg);
            check(bound.size() == vspecs.size(), "multi-shard bind_decoder binds all expected tensors");

            // pread-only reader exactness and range rejection.
            MiniMaxH3VideoPreadReader reader(set.dir + sa);
            const RawTensorBlob& ref_blob = shard_a.front();
            const ltx25::StTensor& st = *set.files.at(sa)->find(ref_blob.name);
            std::vector<float> got(ref_blob.values.size());
            reader.read(st, 0, got.data(), got.size() * sizeof(float));
            check(std::memcmp(got.data(), ref_blob.values.data(), got.size() * sizeof(float)) == 0,
                  "MiniMaxH3VideoPreadReader returns exact tensor payload bytes via pread");
            std::vector<float> sub(4, 0.0f);
            reader.read(st, sizeof(float), sub.data(), sub.size() * sizeof(float));
            bool sub_ok = sub.size() >= 4 && std::memcmp(sub.data(), ref_blob.values.data() + 1, 4 * sizeof(float)) == 0;
            check(sub_ok, "partial pread slice offset correct");
            bool oor = false;
            try {
                reader.read(st, st.bytes - 2, sub.data(), 4);
            } catch (const std::out_of_range&) {
                oor = true;
            }
            check(oor, "pread reader rejects out-of-bounds tensor slice");
        }

        // Negative multi-shard cases.
        {
            auto extra_b = shard_b;
            extra_b.push_back(RawTensorBlob{"decoder.bogus", "F32", {1}, {1.0f}});
            write_safetensors(dir + "/" + sb, extra_b);
            write_index(shard_a, extra_b);
            expect_throw([&] {
                auto s = MiniMaxH3VideoShardSet::open(dir + "/diffusion_pytorch_model.safetensors.index.json");
                s.bind_decoder(vcfg);
            }, "unexpected decoder.* tensor rejected by video shard binder");

            // Missing decoder tensor in weight_map / shard.
            const std::string victim = vspecs.front().name;
            std::vector<RawTensorBlob> fewer_a = shard_a, fewer_b = shard_b;
            auto drop_victim = [&](std::vector<RawTensorBlob>& v) {
                v.erase(std::remove_if(v.begin(), v.end(), [&](const RawTensorBlob& r) { return r.name == victim; }), v.end());
            };
            drop_victim(fewer_a);
            drop_victim(fewer_b);
            write_safetensors(dir + "/" + sa, fewer_a);
            write_safetensors(dir + "/" + sb, fewer_b);
            write_index(fewer_a, fewer_b);
            expect_throw([&] {
                auto s = MiniMaxH3VideoShardSet::open(dir + "/diffusion_pytorch_model.safetensors.index.json");
                s.bind_decoder(vcfg);
            }, "missing decoder tensor rejected by video shard binder");
            // Restore original two shards for subsequent checks.
            write_safetensors(dir + "/" + sa, shard_a);
            write_safetensors(dir + "/" + sb, shard_b);

            // Wrong dtype (BF16) on a required video decoder tensor -> rejected strictly (must be F32).
            auto bf16_a = shard_a;
            bf16_a[0].dtype = "BF16";
            write_safetensors(dir + "/" + sa, bf16_a);
            write_index(bf16_a, shard_b);
            expect_throw([&] {
                auto s = MiniMaxH3VideoShardSet::open(dir + "/diffusion_pytorch_model.safetensors.index.json");
                s.bind_decoder(vcfg);
            }, "BF16 video decoder tensor rejected (strict FP32)");
            write_safetensors(dir + "/" + sa, shard_a);

            // weight_map pointing to non-existent tensor or traversal shard name.
            std::map<std::string, std::string> bad_override;
            bad_override["weight_map_dup"] = ""; // appended as extra key not in shard -> caught by open bijection
            bad_override[shard_a[0].name] = "ghost_shard.safetensors";
            write_index(shard_a, shard_b, bad_override);
            expect_throw([&] { MiniMaxH3VideoShardSet::open(dir + "/diffusion_pytorch_model.safetensors.index.json"); },
                         "weight_map shard mismatch rejected");

            std::string traversal_json = "{\"weight_map\":{\"a\":\"../evil.safetensors\"}}";
            FILE* f = std::fopen((dir + "/diffusion_pytorch_model.safetensors.index.json").c_str(), "wb");
            check(f != nullptr && std::fwrite(traversal_json.data(), 1, traversal_json.size(), f) == traversal_json.size(), "write bad index");
            std::fclose(f);
            expect_throw([&] { MiniMaxH3VideoShardSet::open(dir + "/diffusion_pytorch_model.safetensors.index.json"); },
                         "path traversal shard filename rejected");
        }

        // --- Audio single-shard binder: ignores encoder/pre_block/mean_proj/logs_proj, rejects decoder extras and non-F32 ---
        const MiniMaxH3AudioVaeConfig acfg = tiny_audio_cfg();
        auto ablobs = blobs_for_specs(minimax_h3_audio_vae_tensor_specs(acfg));
        ablobs.push_back(RawTensorBlob{"pre_block.qkv.weight", "F32", {2}, {0.1f, 0.2f}});
        ablobs.push_back(RawTensorBlob{"mean_proj.weight", "F32", {1}, {0.1f}});
        ablobs.push_back(RawTensorBlob{"logs_proj.bias", "F32", {1}, {0.1f}});
        ablobs.push_back(RawTensorBlob{"encoder.block.0.bias", "F32", {1}, {0.1f}});
        const std::string audio_path = dir + "/audio.safetensors";
        write_safetensors(audio_path, ablobs);
        {
            ltx25::SingleSafetensorsFile file(audio_path);
            std::vector<const ltx25::StTensor*> ordered;
            bind_minimax_h3_audio_vae_decoder(file, acfg, ordered);
            check(ordered.size() == minimax_h3_audio_vae_tensor_specs(acfg).size(),
                  "audio binder succeeds while ignoring encoder/pre_block/mean_proj/logs_proj");
        }
        {
            auto bad_blobs = ablobs;
            bad_blobs.push_back(RawTensorBlob{"decoder.unexpected", "F32", {1}, {0.1f}});
            write_safetensors(audio_path, bad_blobs);
            ltx25::SingleSafetensorsFile file(audio_path);
            std::vector<const ltx25::StTensor*> ordered;
            expect_throw([&] { bind_minimax_h3_audio_vae_decoder(file, acfg, ordered); }, "extra decoder tensor rejected by audio binder");
        }
        {
            // Wrong dtype on one required tensor -> rejected strictly (must be F32).
            auto bad_blobs = ablobs;
            for (auto& b : bad_blobs)
                if (b.name == "dec_in_proj.bias") b.dtype = "BF16";
            write_safetensors(audio_path, bad_blobs);
            ltx25::SingleSafetensorsFile file(audio_path);
            std::vector<const ltx25::StTensor*> ordered;
            expect_throw([&] { bind_minimax_h3_audio_vae_decoder(file, acfg, ordered); }, "BF16 decoder tensor rejected (strict FP32)");
        }

        std::filesystem::remove_all(dir);
        check(!std::filesystem::exists(dir), "temporary checkpoint directory cleaned up");
    } catch (...) {
        std::filesystem::remove_all(dir);
        throw;
    }
}

} // namespace

int main() {
    try {
        const auto t0 = Clock::now();
        test_video_split_tiles_and_ranges();
        std::printf("ok: video split_tiles / split_tile_ranges\n");
        test_video_blend_stitch_and_temporal();
        std::printf("ok: video blend / stitch_tiles / temporal 37->124 / ImageNet denorm\n");
        test_video_rope_and_synthetic_vit();
        std::printf("ok: video RoPE dim_ratio=0.75 / 1-block ViT / synthetic full decode / fail-closed\n");
        test_video_bf16_gemm();
        std::printf("ok: video bf16_gemm default off / card layout / XMX routes / rounding / fail-closed\n");
        test_audio_primitives();
        std::printf("ok: audio weight_norm / SnakeBeta / Kaiser-sinc up+down / ConvTranspose 207->165600\n");
        test_audio_synthetic_decode();
        std::printf("ok: audio 1-stage and 7-stage synthetic decode determinism / fail-closed\n");
        test_checkpoint_binders();
        std::printf("ok: multi-shard weight_map / pread reader / strict F32 schema binders\n");
        const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("PASS: minimax_h3 VAE CPU gate (%d checks, %d expected throws, %.2fs)\n", g_checks, g_throws_verified, secs);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s (after %d checks)\n", e.what(), g_checks);
        return 1;
    }
}
