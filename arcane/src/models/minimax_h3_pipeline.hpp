#pragma once
// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_pipeline.hpp — MiniMax-H3 text to video and audio around the blocks of minimax_h3_dit.hpp: the packed sequence,
// the projections and token refiner before the blocks, the final layer after them, the two-schedule Euler loop and its CPU reference,
// and the runner that spreads the blocks over several cards. No environment reads.
//
// One forward pass over S = text + audio + video rows (19348 for 64 text rows at 960 x 544 x 124 frames):
//   text    refiner_norm(refiner x 2 (condition_proj(states))), BF16. It does not depend on the timestep, so one clip computes it once.
//   video   video_patch_proj(rows [96]), audio  audio_patch_proj(rows [32]): FP32 weights and sums, rounded once to BF16
//   blocks  minimax_h3_types.hpp
//   out     x = norm(x) * (1 + scale) + shift, BF16, with [shift ; scale] = W8 lerp(adaln_t_table, t) + b8 per timestep: no modality axis
//           and no SiLU. Then video_out over the video rows and audio_out over the audio rows, FP32.
// Only text to video and audio: no keyframes and no references. The conventions follow diffusers' transformer_minimax_h3.py,
// before_denoise.py and denoise.py; the names and the pruned AdaLN are those of Comfy's pruned BF16 file.
//
// Everything that launches a kernel is only DECLARED here and defined in minimax_h3_pipeline_tu.cpp, which needs minimax_h3_dit_tu.cpp.

#include "minimax_h3_dit.hpp"

#include <array>
#include <atomic>
#include <exception>
#include <functional>
#include <numbers>
#include <random>
#include <thread>

namespace b70::minimax_h3 {

struct MiniMaxH3PipelineConfig {
    MiniMaxH3DitConfig dit;
    int video_channels = 24;
    int audio_channels = 32;        // per audio latent
    int audio_streams = 2;          // stereo
    int patch = 2;                  // of height and width; the temporal patch is 1
    float final_norm_eps = 1e-5f;   // token_refiner.final_norm and final_layer.norm

    int video_dim() const { return video_channels * patch * patch; }        // 96
    int final_adaln_dim() const { return 2 * dit.hidden; }                  // 10752

    void validate() const {
        dit.validate();
        detail::require(video_channels > 0 && video_channels <= 4096 && audio_channels > 0 && audio_channels <= 4096 && audio_streams == 2 &&
                            patch > 0 && patch <= 16,
                        "bad latent channels or patch");
        detail::require(dit.modalities == 3, "the packed sequence has three modalities");
        detail::require(std::isfinite(final_norm_eps) && final_norm_eps > 0.0f, "bad final_norm_eps");
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------------------------
struct MiniMaxH3Geometry {
    int latent_frames = 0, latent_height = 0, latent_width = 0;     // video [24][latent_frames][latent_height][latent_width]
    int audio_latents = 0;                                          // audio [2][32][audio_latents]

    void validate(const MiniMaxH3PipelineConfig& c) const {
        for (const int v : {latent_frames, latent_height, latent_width, audio_latents})
            detail::require(v > 0 && v <= (1 << 14), "latent sizes must be in [1, 16384]");
        detail::require(latent_height % c.patch == 0 && latent_width % c.patch == 0, "the latent does not divide into patches");
        detail::require(int64_t{latent_frames} * latent_height * latent_width <= (int64_t{1} << 26), "the latent is too large");
    }
    int video_rows(const MiniMaxH3PipelineConfig& c) const { return latent_frames * (latent_height / c.patch) * (latent_width / c.patch); }
    int audio_rows(const MiniMaxH3PipelineConfig& c) const { return audio_latents * c.audio_streams; }
    size_t video_elems(const MiniMaxH3PipelineConfig& c) const { return detail::sz(video_rows(c)) * detail::sz(c.video_dim()); }
    size_t audio_elems(const MiniMaxH3PipelineConfig& c) const { return detail::sz(audio_rows(c)) * detail::sz(c.audio_channels); }
};

// The next frame count of the form 17 n + 5, which is what the video VAE decodes.
inline int minimax_h3_align_frames(int frames) {
    detail::require(frames > 0 && frames <= (1 << 20), "bad frame count");
    return frames <= 5 ? 5 : (frames - 5 + 16) / 17 * 17 + 5;
}

// frames is snapped up. 24 fps, 40 audio latents per second, 5 to 15 seconds; height and width are multiples of 32.
inline MiniMaxH3Geometry minimax_h3_geometry(int frames, int height, int width) {
    const int n = minimax_h3_align_frames(frames);
    detail::require(n >= 5 * 24 && n <= 15 * 24, "MiniMax-H3 generates 5 to 15 seconds at 24 fps, after snapping to 17 n + 5 frames");
    detail::require(height > 0 && width > 0 && height % 32 == 0 && width % 32 == 0 && height <= 8192 && width <= 8192,
                    "height and width must be multiples of 32");
    return {n / 17 * 5 + 2, height / 16, width / 16, (10 * n + 3) / 6};     // 17 frames are 5 latents; round(n * 40 / 24) is never a tie
}

// ---------------------------------------------------------------------------------------------------------------------
// Packed sequence: [text | audio, left then right | video, frame by frame]
// ---------------------------------------------------------------------------------------------------------------------
enum MiniMaxH3Modality : int { kMiniMaxH3Video = 0, kMiniMaxH3Text = 1, kMiniMaxH3Audio = 2 };

struct MiniMaxH3PackedLayout {
    int tokens = 0;
    std::vector<double> position_ids;       // [tokens][3]: time, height, width
    std::vector<int> token_tags;            // [tokens], a MiniMaxH3Modality
    std::vector<int32_t> video_indices, audio_indices, text_indices;

    std::vector<float> positions_f32() const { return {position_ids.begin(), position_ids.end()}; }    // what the RoPE reads
};

inline MiniMaxH3PackedLayout build_minimax_h3_layout(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, int text_rows) {
    c.validate();
    g.validate(c);
    detail::require(text_rows > 0 && text_rows <= (1 << 16), "bad text row count");
    const int audio = g.audio_rows(c), video = g.video_rows(c);
    MiniMaxH3PackedLayout out;
    out.tokens = text_rows + audio + video;
    out.position_ids.reserve(detail::sz(out.tokens) * 3);
    const auto row = [&](MiniMaxH3Modality tag, double t, double h, double w) {
        const auto at = static_cast<int32_t>(out.token_tags.size());
        (tag == kMiniMaxH3Video ? out.video_indices : tag == kMiniMaxH3Text ? out.text_indices : out.audio_indices).push_back(at);
        out.token_tags.push_back(tag);
        out.position_ids.insert(out.position_ids.end(), {t, h, w});
    };
    // One spatial axis: centred on the unit interval, normalized by the root of the latent area, times 32, right end excluded. The
    // order of the operations is that of numpy.linspace, so the doubles match it bit for bit.
    const double root = std::sqrt(static_cast<double>(g.latent_height * g.latent_width));
    const auto axis = [&](int dim) {
        const double ratio = dim / root, left = (1.0 - ratio) / 2.0, step = (left + ratio - left) / (dim / c.patch);
        std::vector<double> v(detail::sz(dim / c.patch));
        for (size_t i = 0; i < v.size(); ++i) v[i] = (static_cast<double>(i) * step + left) * 32.0;
        return v;
    };
    const std::vector<double> hs = axis(g.latent_height), ws = axis(g.latent_width);

    for (int i = 0; i < text_rows; ++i) row(kMiniMaxH3Text, i, 0.0, 0.0);
    // Media time continues where the text ends. An audio latent is one unit; left and right sit at the two ends of the width axis.
    const double origin = text_rows;
    for (const double side : {ws.front(), ws.back()})
        for (int i = 0; i < g.audio_latents; ++i) row(kMiniMaxH3Audio, origin + i, 0.0, side);
    // A latent frame spans 5/3 units per pixel frame: 1, 4, 4, 4, 4 frames, and again.
    double elapsed = 0.0;
    for (int f = 0; f < g.latent_frames; ++f) {
        for (const double h : hs)
            for (const double w : ws) row(kMiniMaxH3Video, origin + elapsed, h, w);
        elapsed += 5.0 / 3.0 * (f % 5 == 0 ? 1 : 4);
    }
    return out;
}

// A layout is a plain struct and its indices address card memory, so they are checked before use: every row exactly once.
inline void check_minimax_h3_layout(const MiniMaxH3PackedLayout& l) {
    using detail::require;
    const size_t n = detail::sz(std::max(l.tokens, 0));
    require(l.tokens > 0 && l.position_ids.size() == 3 * n && l.token_tags.size() == n, "the layout's arrays have different lengths");
    require(!l.video_indices.empty() && !l.audio_indices.empty() && !l.text_indices.empty(), "the layout lacks a modality");
    require(l.video_indices.size() + l.audio_indices.size() + l.text_indices.size() == n, "the layout's indices do not cover its rows");
    std::vector<bool> seen(n);
    for (const auto& [rows, tag] : {std::pair{&l.video_indices, kMiniMaxH3Video}, std::pair{&l.audio_indices, kMiniMaxH3Audio},
                                    std::pair{&l.text_indices, kMiniMaxH3Text}})
        for (const int32_t i : *rows) {
            require(i >= 0 && i < l.tokens && !seen[detail::sz(i)] && l.token_tags[detail::sz(i)] == tag, "the layout has a bad row index");
            seen[detail::sz(i)] = true;
        }
}

struct MiniMaxH3RowTimesteps {
    std::vector<float> timesteps;           // distinct, ascending
    std::vector<int> timestep_indices;      // [tokens], into timesteps
    std::vector<int> adaln_indices;         // [tokens], timestep index * 3 + token tag
};

// Audio rows are at t_audio, video and text rows at t_video. The first step has both at 0, hence a single timestep.
inline MiniMaxH3RowTimesteps minimax_h3_row_timesteps(const MiniMaxH3PackedLayout& l, float t_video, float t_audio) {
    detail::require(t_video >= 0.0f && t_video <= 1.0f && t_audio >= 0.0f && t_audio <= 1.0f, "timesteps are 1 - sigma, in [0, 1]");
    MiniMaxH3RowTimesteps r;
    r.timesteps = {std::min(t_video, t_audio), std::max(t_video, t_audio)};
    if (t_video == t_audio) r.timesteps.pop_back();
    const int video = t_video > t_audio, audio = t_audio > t_video;
    r.timestep_indices.reserve(l.token_tags.size());
    r.adaln_indices.reserve(l.token_tags.size());
    for (const int tag : l.token_tags) {
        r.timestep_indices.push_back(tag == kMiniMaxH3Audio ? audio : video);
        r.adaln_indices.push_back(r.timestep_indices.back() * 3 + tag);
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// Latents <-> rows
// ---------------------------------------------------------------------------------------------------------------------
namespace detail {
// fn(index in [channels][frames][height][width], index in [rows][channels * patch * patch]) for every element.
template <class Fn>
void for_each_video_elem(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, Fn&& fn) {
    const size_t C = sz(c.video_channels), T = sz(g.latent_frames), H = sz(g.latent_height), W = sz(g.latent_width), P = sz(c.patch);
    size_t packed = 0;
    for (size_t t = 0; t < T; ++t)
        for (size_t h = 0; h < H; h += P)
            for (size_t w = 0; w < W; w += P)
                for (size_t ch = 0; ch < C; ++ch)
                    for (size_t y = 0; y < P; ++y)
                        for (size_t x = 0; x < P; ++x) fn(((ch * T + t) * H + h + y) * W + w + x, packed++);
}
inline void check_latent(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, size_t in, size_t out, size_t want) {
    c.validate();
    g.validate(c);
    require(in == want && out == want, "the latent or its rows have the wrong size");
}
} // namespace detail

inline void minimax_h3_patchify_video(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, std::span<const float> latent,
                                      std::span<float> rows) {
    c.validate();
    g.validate(c);
    detail::check_latent(c, g, latent.size(), rows.size(), g.video_elems(c));
    detail::require(!vid::detail::ranges_overlap(latent.data(), latent.size_bytes(), rows.data(), rows.size_bytes()),
                    "video patchify buffers must not overlap");
    detail::for_each_video_elem(c, g, [&](size_t l, size_t r) { rows[r] = latent[l]; });
}
inline void minimax_h3_unpatchify_video(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, std::span<const float> rows,
                                        std::span<float> latent) {
    c.validate();
    g.validate(c);
    detail::check_latent(c, g, rows.size(), latent.size(), g.video_elems(c));
    detail::require(!vid::detail::ranges_overlap(rows.data(), rows.size_bytes(), latent.data(), latent.size_bytes()),
                    "video unpatchify buffers must not overlap");
    detail::for_each_video_elem(c, g, [&](size_t l, size_t r) { latent[l] = rows[r]; });
}

// [streams][channels][latents] <-> [streams * latents][channels]
inline void minimax_h3_patchify_audio(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, std::span<const float> latent,
                                      std::span<float> rows) {
    c.validate();
    g.validate(c);
    detail::check_latent(c, g, latent.size(), rows.size(), g.audio_elems(c));
    detail::require(!vid::detail::ranges_overlap(latent.data(), latent.size_bytes(), rows.data(), rows.size_bytes()),
                    "audio patchify buffers must not overlap");
    const size_t C = detail::sz(c.audio_channels), T = detail::sz(g.audio_latents);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = latent[(i / C / T * C + i % C) * T + i / C % T];
}
inline void minimax_h3_unpatchify_audio(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, std::span<const float> rows,
                                        std::span<float> latent) {
    c.validate();
    g.validate(c);
    detail::check_latent(c, g, rows.size(), latent.size(), g.audio_elems(c));
    detail::require(!vid::detail::ranges_overlap(rows.data(), rows.size_bytes(), latent.data(), latent.size_bytes()),
                    "audio unpatchify buffers must not overlap");
    const size_t C = detail::sz(c.audio_channels), T = detail::sz(g.audio_latents);
    for (size_t i = 0; i < rows.size(); ++i) latent[(i / C / T * C + i % C) * T + i / C % T] = rows[i];
}

struct MiniMaxH3Latents {
    std::vector<float> video, audio;        // rows
};

// One of the two clips of MiniMaxH3DitPipeline::denoise_pair(). Everything it points to must outlive the call.
struct MiniMaxH3PairClip {
    const MiniMaxH3PackedLayout* layout = nullptr;
    std::span<const uint16_t> text_states;  // BF16 [text rows][text_dim]
    MiniMaxH3Latents* latents = nullptr;    // noise in, clip out
};

// Two clips with equal layouts share one RoPE table and one set of row indices.
inline bool minimax_h3_same_layout(const MiniMaxH3PackedLayout& a, const MiniMaxH3PackedLayout& b) {
    return a.tokens == b.tokens && a.token_tags == b.token_tags && a.position_ids == b.position_ids && a.video_indices == b.video_indices &&
           a.audio_indices == b.audio_indices && a.text_indices == b.text_indices;
}

// Standard normal noise by the algorithm of torch.randn on a CPU generator: MT19937, then Box-Muller on blocks of 16. The video is
// drawn first, as a latent, and the audio after it, as rows. A seed gives torch's clip up to the last bits of log, sin and cos.
inline MiniMaxH3Latents minimax_h3_noise(const MiniMaxH3PipelineConfig& c, const MiniMaxH3Geometry& g, uint64_t seed) {
    c.validate();
    g.validate(c);
    std::mt19937 gen(static_cast<uint32_t>(seed));
    const auto uniform = [&](std::span<float> x) {
        for (float& v : x) v = static_cast<float>(gen() & 0xFFFFFFu) * 0x1p-24f;
    };
    const auto normal16 = [](std::span<float> x) {
        for (size_t i = 0; i < 8; ++i) {
            const float radius = std::sqrt(-2.0f * std::log(1.0f - x[i])), theta = 2.0f * std::numbers::pi_v<float> * x[i + 8];
            x[i] = radius * std::cos(theta);
            x[i + 8] = radius * std::sin(theta);
        }
    };
    const auto draw = [&](std::vector<float>& out) {
        const std::span<float> x(out);
        detail::require(x.size() >= 16, "a noise draw needs at least 16 values");
        uniform(x);
        for (size_t i = 0; i + 16 <= x.size(); i += 16) normal16(x.subspan(i, 16));
        if (x.size() % 16 == 0) return;
        uniform(x.last(16));        // the tail is a fresh block that overwrites part of the last one
        normal16(x.last(16));
    };
    std::vector<float> latent(g.video_elems(c));
    MiniMaxH3Latents out{std::vector<float>(latent.size()), std::vector<float>(g.audio_elems(c))};
    draw(latent);
    draw(out.audio);
    minimax_h3_patchify_video(c, g, latent, out.video);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Denoising loop
// ---------------------------------------------------------------------------------------------------------------------
// The Euler update of one step on both streams, from sigmas[step] to sigmas[step + 1]. A velocity that is not finite throws and leaves
// the rows as they were.
inline void minimax_h3_apply_velocity(size_t step, std::span<const float> sv, std::span<const float> sa, std::span<float> video,
                                      std::span<float> audio, std::span<const float> v, std::span<const float> a) {
    detail::require(sv.size() == sa.size() && sv.size() >= 2 && step < sv.size() - 1, "the step is outside the schedules");
    const auto finite = [](std::span<const float> x) { return std::all_of(x.begin(), x.end(), [](float e) { return std::isfinite(e); }); };
    if (!finite(v) || !finite(a)) throw std::runtime_error("MiniMax-H3: step " + std::to_string(step) + " has a velocity that is not finite");
    MiniMaxH3Scheduler::euler_step(video, v, sv[step], sv[step + 1]);
    MiniMaxH3Scheduler::euler_step(audio, a, sa[step], sa[step + 1]);
}

// Integrates both streams in place, each down its own schedule. forward(t_video, t_audio, video_velocity, audio_velocity) reads the
// current rows; on_step(step, steps) may be empty.
template <class Forward>
void minimax_h3_denoise(const MiniMaxH3Scheduler& scheduler, std::span<float> video, std::span<float> audio, Forward&& forward,
                        const std::function<void(int, int)>& on_step = {}) {
    const std::vector<float> sv = scheduler.video_sigmas(), sa = scheduler.audio_sigmas();
    detail::require(sv.size() == sa.size() && sv.size() >= 2, "the two schedules have different lengths");
    std::vector<float> v(video.size()), a(audio.size());
    for (size_t i = 0; i + 1 < sv.size(); ++i) {
        forward(1.0f - sv[i], 1.0f - sa[i], std::span<float>(v), std::span<float>(a));
        minimax_h3_apply_velocity(i, sv, sa, video, audio, v, a);
        if (on_step) on_step(static_cast<int>(i), static_cast<int>(sv.size()) - 1);
    }
}

// Runs fn0 on a new thread and fn1 on the calling one, and returns once both are done, also when one fails. Then it rethrows the
// exception that came first. A thread that does not start throws before either function runs. `Thread` is a parameter for the tests.
template <class Thread = std::thread, class Fn0, class Fn1>
void minimax_h3_run_parallel(Fn0&& fn0, Fn1&& fn1) {
    std::atomic<bool> failed{false};
    std::exception_ptr first;               // written only by the side that sets `failed`, read after the join
    const auto guarded = [&](auto& fn) noexcept {
        try {
            fn();
        } catch (...) {
            if (!failed.exchange(true)) first = std::current_exception();
        }
    };
    Thread worker([&] { guarded(fn0); });
    guarded(fn1);
    worker.join();
    if (first) std::rethrow_exception(first);
}

// The order of two clips ("slots" 0 and 1) on two cards. Stage 0 is everything up to the last block of the first card, stage 1 the
// rest of the forward pass; finalize updates the latents. Each callable takes (slot, step).
//
//   card 0   s0(0,0)      s0(1,0)  s0(0,1)  s0(1,1)  ...  s0(1,N-1)
//   card 1            hop s1(0,0)  s1(1,0)  s1(0,1)  ...  s1(0,N-1)  s1(1,N-1)
//
// For each slot: stage0(k), hop(k), stage1(k), finalize(k), stage0(k + 1). stage1 and its finalize run on the calling thread, a stage0
// that overlaps them on a worker thread, always for the other slot. hop and on_step run with no worker alive, so hop may use both cards
// and on_step may throw to cancel. on_step(step, steps) follows the step of both slots. The first failure is rethrown after the join.
template <class Stage0Fn, class Stage1Fn, class HopFn, class FinFn>
void minimax_h3_denoise_pair_schedule(const MiniMaxH3Scheduler& scheduler, Stage0Fn&& stage0, Stage1Fn&& stage1, HopFn&& hop, FinFn&& finalize,
                                      const std::function<void(int, int)>& on_step = {}) {
    const size_t points = scheduler.video_sigmas().size();
    detail::require(points == scheduler.audio_sigmas().size() && points >= 2, "the two schedules have different lengths");
    const int steps = static_cast<int>(points) - 1;
    const auto finish = [&](int slot, int step) {
        stage1(slot, step);
        finalize(slot, step);
    };
    stage0(0, 0);
    hop(0, 0);
    for (int step = 0; step < steps; ++step) {
        minimax_h3_run_parallel([&] { stage0(1, step); }, [&] { finish(0, step); });
        hop(1, step);
        if (step + 1 < steps) {
            minimax_h3_run_parallel([&] { stage0(0, step + 1); }, [&] { finish(1, step); });
            hop(0, step + 1);
        } else {
            finish(1, step);
        }
        if (on_step) on_step(step, steps);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Weights outside the blocks
// ---------------------------------------------------------------------------------------------------------------------
struct MiniMaxH3HeadWeights {
    const uint16_t *condition_w = nullptr, *condition_b = nullptr;      // BF16 [hidden][text_dim], [hidden]
    std::vector<MiniMaxH3BlockWeights> refiner;                         // without AdaLN
    const uint16_t* refiner_norm = nullptr;                             // BF16 [hidden]
    const float *video_w = nullptr, *video_b = nullptr;                 // FP32 [hidden][96], [hidden]
    const float *audio_w = nullptr, *audio_b = nullptr;                 // FP32 [hidden][32], [hidden]
};
struct MiniMaxH3TailWeights {
    const float* t_table = nullptr;                                     // FP32 [1025][8], the same as in the blocks
    const uint16_t *adaln_w = nullptr, *adaln_b = nullptr;              // F16 [2 * hidden][8], [2 * hidden]: shift, scale
    const uint16_t* norm = nullptr;                                     // BF16 [hidden]
    const float *video_w = nullptr, *video_b = nullptr;                 // FP32 [96][hidden], [96]
    const float *audio_w = nullptr, *audio_b = nullptr;                 // FP32 [32][hidden], [32]
};

struct MiniMaxH3OuterTensor {
    std::string name;
    std::vector<int64_t> shape;
    StDtype dtype;
    const uint16_t** slot16;        // BF16 and F16
    const float** slot32;           // F32

    uint64_t bytes() const {
        uint64_t n = slot32 ? 4 : 2;
        for (const int64_t d : shape) n *= static_cast<uint64_t>(d);
        return n;
    }
    // Points the slot at the tensor's memory.
    void bind(const std::byte* p) const {
        if (slot32) *slot32 = reinterpret_cast<const float*>(p);
        else *slot16 = reinterpret_cast<const uint16_t*>(p);
    }
};

// `slot` points into w, whose refiner list is resized first.
inline std::vector<MiniMaxH3OuterTensor> minimax_h3_head_tensors(const MiniMaxH3PipelineConfig& c, MiniMaxH3HeadWeights& w) {
    c.validate();
    const int64_t D = c.dit.hidden;
    std::vector<MiniMaxH3OuterTensor> out = {
        {"condition_proj.weight", {D, c.dit.text_dim}, StDtype::BF16, &w.condition_w, nullptr},
        {"condition_proj.bias", {D}, StDtype::BF16, &w.condition_b, nullptr},
        {"token_refiner.final_norm.weight", {D}, StDtype::BF16, &w.refiner_norm, nullptr},
        {"video_patch_proj.weight", {D, c.video_dim()}, StDtype::F32, nullptr, &w.video_w},
        {"video_patch_proj.bias", {D}, StDtype::F32, nullptr, &w.video_b},
        {"audio_patch_proj.weight", {D, c.audio_channels}, StDtype::F32, nullptr, &w.audio_w},
        {"audio_patch_proj.bias", {D}, StDtype::F32, nullptr, &w.audio_b},
    };
    w.refiner.assign(detail::sz(c.dit.refiner_blocks), {});
    for (size_t b = 0; b < w.refiner.size(); ++b)
        for (const MiniMaxH3BlockTensor& t : minimax_h3_block_tensors(c.dit, w.refiner[b]))
            if (!t.f16) out.push_back({"token_refiner.blocks." + std::to_string(b) + "." + t.name, t.shape(), StDtype::BF16, t.slot, nullptr});
    return out;
}
inline std::vector<MiniMaxH3OuterTensor> minimax_h3_tail_tensors(const MiniMaxH3PipelineConfig& c, MiniMaxH3TailWeights& w) {
    c.validate();
    const int64_t D = c.dit.hidden;
    return {
        {kMiniMaxH3AdalnTableName, {c.dit.adaln_table_rows, c.dit.adaln_rank}, StDtype::F32, nullptr, &w.t_table},
        {"final_layer.adaln_proj.linear.weight", {c.final_adaln_dim(), c.dit.adaln_rank}, StDtype::F16, &w.adaln_w, nullptr},
        {"final_layer.adaln_proj.linear.bias", {c.final_adaln_dim()}, StDtype::F16, &w.adaln_b, nullptr},
        {"final_layer.norm.weight", {D}, StDtype::BF16, &w.norm, nullptr},
        {"final_layer.video_out.weight", {c.video_dim(), D}, StDtype::F32, nullptr, &w.video_w},
        {"final_layer.video_out.bias", {c.video_dim()}, StDtype::F32, nullptr, &w.video_b},
        {"final_layer.audio_out.weight", {c.audio_channels, D}, StDtype::F32, nullptr, &w.audio_w},
        {"final_layer.audio_out.bias", {c.audio_channels}, StDtype::F32, nullptr, &w.audio_b},
    };
}

// The file's tensors in the order of `want`. A missing, misshapen or oddly typed tensor throws.
inline std::vector<const StTensor*> bind_minimax_h3_outer(const SingleSafetensorsFile& file, const std::string& prefix,
                                                          const std::vector<MiniMaxH3OuterTensor>& want) {
    std::vector<const StTensor*> out;
    for (const MiniMaxH3OuterTensor& e : want) {
        const StTensor& t = file.require(prefix + e.name);
        if (t.shape != e.shape || t.dtype != e.dtype || t.bytes != e.bytes()) throw std::runtime_error(t.name + ": unexpected shape or dtype");
        out.push_back(&t);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The graph outside the blocks. The CPU reference and the cards execute exactly these sequences.
// ---------------------------------------------------------------------------------------------------------------------
// Where the rows of each modality sit in the packed sequence; the pointers are card memory on a card.
struct MiniMaxH3Rows {
    const int32_t *text = nullptr, *video = nullptr, *audio = nullptr;
    int texts = 0, videos = 0, audios = 0;
    int tokens() const { return texts + videos + audios; }
};

// states BF16 [texts][text_dim] -> out BF16 [texts][hidden]. s.modulation starts with `hidden` BF16 ones: a refiner block has no gate,
// and x + round(1 * y) is x + y.
template <class Ops>
void run_minimax_h3_text(Ops& ops, const MiniMaxH3PipelineConfig& c, const MiniMaxH3HeadWeights& w, const uint16_t* states, uint16_t* out,
                         int texts, const MiniMaxH3Scratch& s) {
    const MiniMaxH3DitConfig& d = c.dit;
    const vid::FrameParam one{s.modulation, nullptr, 0, 1, texts};
    ops.gemm(states, {w.condition_w, vid::WeightLayout::RowMajor}, w.condition_b, out, texts, d.hidden, d.text_dim);
    for (const MiniMaxH3BlockWeights& b : w.refiner) {
        ops.rms_norm(out, b.norm1, s.norm, texts, d.hidden, d.norm_eps);
        run_minimax_h3_attention(ops, d, b, texts, nullptr, nullptr, s);
        ops.residual(out, s.norm, one, texts, d.hidden, true);
        ops.rms_norm(out, b.norm2, s.norm, texts, d.hidden, d.norm_eps);
        run_minimax_h3_mlp(ops, d, b, texts, s);
        ops.residual(out, s.norm, one, texts, d.hidden, true);
    }
    ops.rms_norm(out, w.refiner_norm, out, texts, d.hidden, c.final_norm_eps);
}

// x BF16 [tokens][hidden] <- the refined text and the projected FP32 video and audio rows.
template <class Ops>
void run_minimax_h3_embed(Ops& ops, const MiniMaxH3PipelineConfig& c, const MiniMaxH3HeadWeights& w, const uint16_t* text, const float* video,
                          const float* audio, const MiniMaxH3Rows& r, uint16_t* x) {
    ops.scatter_rows(text, r.text, x, r.texts, r.tokens(), c.dit.hidden);
    ops.project_in(video, w.video_w, w.video_b, r.video, x, r.videos, r.tokens(), c.dit.hidden, c.video_dim());
    ops.project_in(audio, w.audio_w, w.audio_b, r.audio, x, r.audios, r.tokens(), c.dit.hidden, c.audio_channels);
}

// x -> FP32 velocities of the video and audio rows. Overwrites x. The segments are those of timestep_indices; modulation holds
// timesteps * 2 * hidden values.
template <class Ops>
void run_minimax_h3_final(Ops& ops, const MiniMaxH3PipelineConfig& c, const MiniMaxH3TailWeights& w, std::span<const float> timesteps,
                          std::span<const MiniMaxH3Segment> segments, const MiniMaxH3Rows& r, uint16_t* x, uint16_t* modulation, float* video,
                          float* audio) {
    const int D = c.dit.hidden;
    const size_t d = detail::sz(D);
    for (size_t i = 0; i < timesteps.size(); ++i)
        ops.adaln_proj(w.t_table, c.dit.adaln_table_rows, timesteps[i], w.adaln_w, w.adaln_b, c.final_adaln_dim(), modulation + i * 2 * d);
    ops.rms_norm(x, w.norm, x, r.tokens(), D, c.final_norm_eps);
    for (const MiniMaxH3Segment& g : segments) {
        const uint16_t* shift = modulation + detail::sz(g.row) * 2 * d;
        ops.modulate(x + detail::sz(g.first) * d, vid::FrameParam{shift + d, nullptr, d, 1, g.count}, vid::FrameParam{shift, nullptr, d, 1, g.count},
                     g.count, D);
    }
    // Projecting only the rows that are read gives the same values as projecting all of them and selecting.
    ops.project_out(x, w.video_w, w.video_b, r.video, video, r.videos, r.tokens(), c.video_dim(), D);
    ops.project_out(x, w.audio_w, w.audio_b, r.audio, audio, r.audios, r.tokens(), c.audio_channels, D);
}

// Argument checks shared with the launchers. `packed` is the side with `tokens` rows that `rows` selects from, `list` the one with M.
inline void check_minimax_h3_rows(const void* list, size_t list_row_bytes, const int32_t* rows, const void* packed, size_t packed_row_bytes,
                                  int M, int tokens) {
    detail::require(list && rows && packed && M > 0 && tokens >= M && tokens <= (1 << 24), "bad row selection");
    detail::require(list_row_bytes > 0 && list_row_bytes <= (size_t{1} << 26) && packed_row_bytes > 0 && packed_row_bytes <= (size_t{1} << 26),
                    "rows are too wide");
    detail::require(!vid::detail::ranges_overlap(list, detail::sz(M) * list_row_bytes, packed, detail::sz(tokens) * packed_row_bytes),
                    "the selected rows overlap the packed sequence");
}

// Every row of `rows` must be in [0, tokens). FP32 sums over K; the result is rounded once when Out is BF16.
template <vid::Element In, vid::Element Out>
void minimax_h3_project_cpu(const In* a, const float* w, const float* b, const int32_t* in_rows, const int32_t* out_rows, Out* out, int M, int N,
                            int K) {
    for (int m = 0; m < M; ++m) {
        const In* x = a + detail::sz(in_rows ? in_rows[m] : m) * detail::sz(K);
        Out* y = out + detail::sz(out_rows ? out_rows[m] : m) * detail::sz(N);
        for (size_t n = 0; n < detail::sz(N); ++n) {
            float s = 0.0f;
            for (size_t k = 0; k < detail::sz(K); ++k) s = std::fma(vid::load_as_f32(x[k]), w[n * detail::sz(K) + k], s);
            y[n] = vid::store_from_f32<Out>(s + b[n]);
        }
    }
}

struct MiniMaxH3PipelineCpuOps : MiniMaxH3CpuOps {
    void scatter_rows(const uint16_t* src, const int32_t* rows, uint16_t* x, int M, int tokens, int D) {
        const size_t d = detail::sz(D);
        check_minimax_h3_rows(src, 2 * d, rows, x, 2 * d, M, tokens);
        for (size_t m = 0; m < detail::sz(M); ++m) std::copy_n(src + m * d, d, x + detail::sz(rows[m]) * d);
    }
    void project_in(const float* a, const float* w, const float* b, const int32_t* rows, uint16_t* x, int M, int tokens, int N, int K) {
        check_minimax_h3_rows(a, detail::sz(K) * 4, rows, x, detail::sz(N) * 2, M, tokens);
        minimax_h3_project_cpu(a, w, b, nullptr, rows, x, M, N, K);
    }
    void project_out(const uint16_t* x, const float* w, const float* b, const int32_t* rows, float* out, int M, int tokens, int N, int K) {
        check_minimax_h3_rows(out, detail::sz(N) * 4, rows, x, detail::sz(K) * 2, M, tokens);
        minimax_h3_project_cpu(x, w, b, rows, nullptr, out, M, N, K);
    }
};

struct MiniMaxH3PipelineWeights {
    MiniMaxH3HeadWeights head;
    std::vector<MiniMaxH3BlockWeights> blocks;
    MiniMaxH3TailWeights tail;
};

inline MiniMaxH3Rows minimax_h3_rows(const MiniMaxH3PackedLayout& l) {
    return {l.text_indices.data(), l.video_indices.data(), l.audio_indices.data(), static_cast<int>(l.text_indices.size()),
            static_cast<int>(l.video_indices.size()), static_cast<int>(l.audio_indices.size())};
}

inline void check_minimax_h3_streams(const MiniMaxH3PipelineConfig& c, const MiniMaxH3PackedLayout& l, size_t video, size_t audio) {
    detail::require(video == l.video_indices.size() * detail::sz(c.video_dim()) && audio == l.audio_indices.size() * detail::sz(c.audio_channels),
                    "the video or audio rows do not match the layout");
}

// The refined text of a clip, plain loops.
inline std::vector<uint16_t> run_minimax_h3_text_cpu_ref(const MiniMaxH3PipelineConfig& c, const MiniMaxH3HeadWeights& w,
                                                         std::span<const uint16_t> states) {
    c.validate();
    const size_t dim = detail::sz(c.dit.text_dim), d = detail::sz(c.dit.hidden);
    detail::require(!states.empty() && states.size() % dim == 0 && states.size() / dim <= (1 << 16), "bad text states");
    detail::require(w.refiner.size() == detail::sz(c.dit.refiner_blocks) && w.refiner_norm, "missing token refiner weights");
    const int texts = static_cast<int>(states.size() / dim);
    std::vector<std::vector<uint16_t>> memory;
    MiniMaxH3Scratch s;
    plan_minimax_h3_scratch(c.dit, {texts, 1, 0}, s, [&](uint16_t*& slot, size_t elems) { slot = memory.emplace_back(elems).data(); });
    std::fill_n(s.modulation, d, vid::f32_to_bf16(1.0f));
    std::vector<uint16_t> out(detail::sz(texts) * d);
    MiniMaxH3CpuOps ops;
    run_minimax_h3_text(ops, c, w, states.data(), out.data(), texts, s);
    return out;
}

// One forward pass, plain loops.
inline void run_minimax_h3_forward_cpu_ref(const MiniMaxH3PipelineConfig& c, const MiniMaxH3PipelineWeights& w, const MiniMaxH3PackedLayout& l,
                                           const MiniMaxH3Rope& rope, std::span<const uint16_t> text, float t_video, float t_audio,
                                           std::span<const float> video, std::span<const float> audio, std::span<float> video_velocity,
                                           std::span<float> audio_velocity) {
    c.validate();
    check_minimax_h3_layout(l);
    check_minimax_h3_streams(c, l, video.size(), audio.size());
    check_minimax_h3_streams(c, l, video_velocity.size(), audio_velocity.size());
    detail::require(!vid::detail::ranges_overlap(video_velocity.data(), video_velocity.size_bytes(), audio_velocity.data(), audio_velocity.size_bytes()),
                    "velocity output buffers must not overlap");
    const size_t d = detail::sz(c.dit.hidden);
    detail::require(text.size() == l.text_indices.size() * d && w.blocks.size() == detail::sz(c.dit.blocks), "bad text rows or block count");
    detail::require(w.head.video_w && w.head.video_b && w.head.audio_w && w.head.audio_b && w.tail.t_table && w.tail.adaln_w && w.tail.adaln_b &&
                        w.tail.norm && w.tail.video_w && w.tail.video_b && w.tail.audio_w && w.tail.audio_b,
                    "null projection weight");
    const MiniMaxH3Rows rows = minimax_h3_rows(l);
    const MiniMaxH3RowTimesteps rt = minimax_h3_row_timesteps(l, t_video, t_audio);
    std::vector<uint16_t> x(detail::sz(l.tokens) * d), modulation(rt.timesteps.size() * 2 * d);
    MiniMaxH3PipelineCpuOps ops;
    run_minimax_h3_embed(ops, c, w.head, text.data(), video.data(), audio.data(), rows, x.data());
    const auto segments = minimax_h3_segments(rt.adaln_indices);
    for (const MiniMaxH3BlockWeights& b : w.blocks)
        run_minimax_h3_block_cpu_ref(c.dit, b, {l.tokens, x.data(), rt.timesteps, segments}, w.tail.t_table, rope);
    const auto final_segments = minimax_h3_segments(rt.timestep_indices);
    run_minimax_h3_final(ops, c, w.tail, rt.timesteps, final_segments, rows, x.data(), modulation.data(), video_velocity.data(),
                         audio_velocity.data());
}

// The whole clip, plain loops, for small configs. text_states is BF16 [text rows][text_dim]; `latents` holds the noise and is
// denoised in place.
inline void run_minimax_h3_pipeline_cpu_ref(const MiniMaxH3PipelineConfig& c, const MiniMaxH3PipelineWeights& w, const MiniMaxH3PackedLayout& l,
                                            std::span<const uint16_t> text_states, const MiniMaxH3Scheduler& scheduler, MiniMaxH3Latents& latents) {
    c.validate();
    check_minimax_h3_layout(l);
    detail::require(text_states.size() == l.text_indices.size() * detail::sz(c.dit.text_dim), "the text states do not match the layout");
    const MiniMaxH3Rope rope = build_minimax_h3_rope(c.dit, l.positions_f32());
    const std::vector<uint16_t> text = run_minimax_h3_text_cpu_ref(c, w.head, text_states);
    minimax_h3_denoise(scheduler, latents.video, latents.audio, [&](float tv, float ta, std::span<float> v, std::span<float> a) {
        run_minimax_h3_forward_cpu_ref(c, w, l, rope, text, tv, ta, latents.video, latents.audio, v, a);
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Card placement
// ---------------------------------------------------------------------------------------------------------------------
// Blocks [first, end) of every card. `splits` holds the first block of cards 1, 2, ...; empty means even shares.
inline std::vector<std::pair<int, int>> minimax_h3_stage_ranges(int blocks, int cards, std::span<const int> splits = {}) {
    detail::require(cards > 0 && blocks >= cards, "every card needs at least one block");
    detail::require(splits.empty() || splits.size() + 1 == detail::sz(cards), "N cards need N - 1 splits");
    std::vector<std::pair<int, int>> out;
    for (int i = 0, first = 0; i < cards; ++i) {
        const int end = i + 1 == cards ? blocks : splits.empty() ? static_cast<int>(int64_t{blocks} * (i + 1) / cards) : splits[detail::sz(i)];
        detail::require(end > first && end <= blocks, "splits must increase and lie inside the block range");
        out.emplace_back(first, end);
        first = end;
    }
    return out;
}

struct MiniMaxH3PipelineLimits {
    int text_rows = 512, video_rows = 0, audio_rows = 0;
    int gemm_rows = 0;                      // see MiniMaxH3Limits

    int tokens() const { return text_rows + video_rows + audio_rows; }
    void validate() const {
        detail::require(text_rows > 0 && text_rows <= (1 << 16) && video_rows > 0 && video_rows <= (1 << 22) && audio_rows > 0 &&
                            audio_rows <= (1 << 20) && gemm_rows >= 0,
                        "pipeline limits are out of range");
    }
};

// The argument checks of denoise_pair(), before any card is touched.
inline void check_minimax_h3_pair(const MiniMaxH3PipelineConfig& c, const MiniMaxH3PipelineLimits& limits, const MiniMaxH3PairClip& a,
                                  const MiniMaxH3PairClip& b) {
    using detail::require;
    for (const MiniMaxH3PairClip* clip : {&a, &b}) {
        require(clip->layout != nullptr && clip->latents != nullptr, "a clip of the pair lacks its layout or latents");
        check_minimax_h3_layout(*clip->layout);
        const MiniMaxH3Rows n = minimax_h3_rows(*clip->layout);
        require(n.texts <= limits.text_rows && n.videos <= limits.video_rows && n.audios <= limits.audio_rows, "a clip exceeds the limits");
        require(clip->text_states.data() != nullptr && clip->text_states.size() == detail::sz(n.texts) * detail::sz(c.dit.text_dim),
                "the text states do not match the layout");
        check_minimax_h3_streams(c, *clip->layout, clip->latents->video.size(), clip->latents->audio.size());
    }
    const std::array<std::span<const float>, 4> buffers = {a.latents->video, a.latents->audio, b.latents->video, b.latents->audio};
    for (size_t i = 0; i < buffers.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            require(!vid::detail::ranges_overlap(buffers[i].data(), buffers[i].size_bytes(), buffers[j].data(), buffers[j].size_bytes()),
                    "the latents of the two clips must not overlap");
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// Kernels, 128 GRF
// ---------------------------------------------------------------------------------------------------------------------
namespace gpu {

// See minimax_h3_project_cpu. A work-group computes 8 rows x 16 outputs: four sub-groups with 8 x 4 each, whose lanes share the sum
// over K. Tiles past the last row or output repeat the last one and drop the result, so the loops stay constant.
template <class In, class Out>
struct F32ProjKernel : SpmdKernel {
    static constexpr int MT = 8, NT = 4, kSubGroups = vid::gpu::kWg / vid::gpu::kSg;
    const In* a;
    const float* w;
    const float* b;
    const int32_t* in_rows;         // at most one of the two is set
    const int32_t* out_rows;
    Out* out;
    int M, N, K;

    void operator()(sycl::nd_item<2> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m0 = static_cast<int>(it.get_group(0)) * MT;
        const int n0 = (static_cast<int>(it.get_group(1)) * kSubGroups + static_cast<int>(sg.get_group_linear_id())) * NT;
        if (n0 >= N) return;
        size_t x[MT], y[NT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int m = sycl::min(m0 + i, M - 1);
            x[i] = static_cast<size_t>(in_rows ? in_rows[m] : m) * static_cast<size_t>(K);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) y[j] = static_cast<size_t>(sycl::min(n0 + j, N - 1)) * static_cast<size_t>(K);
        float acc[MT][NT] = {};
        for (int k = lane; k < K; k += vid::gpu::kSg) {
            float av[MT], wv[NT];
#pragma unroll
            for (int i = 0; i < MT; ++i) av[i] = vid::load_as_f32(a[x[i] + static_cast<size_t>(k)]);
#pragma unroll
            for (int j = 0; j < NT; ++j) wv[j] = w[y[j] + static_cast<size_t>(k)];
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) acc[i][j] = sycl::fma(av[i], wv[j], acc[i][j]);
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float s = sycl::reduce_over_group(sg, acc[i][j], sycl::plus<float>());
                if (lane != 0 || m0 + i >= M || n0 + j >= N) continue;
                const size_t row = static_cast<size_t>(out_rows ? out_rows[m0 + i] : m0 + i);
                out[row * static_cast<size_t>(N) + static_cast<size_t>(n0 + j)] = vid::store_from_f32<Out>(s + b[n0 + j]);
            }
    }
};

// Copies bits: row m of src to row rows[m] of x.
struct ScatterRowsKernel : SpmdKernel {
    const uint16_t* src;
    const int32_t* rows;
    uint16_t* x;
    int dim, units;
    bool wide;

    void operator()(sycl::nd_item<2> it) const {
        const int unit = static_cast<int>(it.get_global_id(1));
        if (unit >= units) return;
        const size_t m = it.get_global_id(0), d = static_cast<size_t>(unit) * (wide ? size_t{kWide} : size_t{1});
        const uint16_t* from = src + m * static_cast<size_t>(dim) + d;
        uint16_t* to = x + static_cast<size_t>(rows[m]) * static_cast<size_t>(dim) + d;
        using Wide = vid::gpu::WideBf16Alias;
        if (wide) *reinterpret_cast<Wide*>(__builtin_assume_aligned(to, 16)) = *reinterpret_cast<const Wide*>(__builtin_assume_aligned(from, 16));
        else *to = *from;
    }
};

} // namespace gpu

// ---------------------------------------------------------------------------------------------------------------------
// Launchers: in-order queue, device USM, no wait. Bad arguments throw before anything is submitted; the caller vouches for the values
// in `rows`, which must be distinct and in [0, tokens).
// ---------------------------------------------------------------------------------------------------------------------
// x[rows[m]] = src[m], BF16 [M][D] into [tokens][D].
sycl::event launch_minimax_h3_scatter_rows(sycl::queue& q, const uint16_t* src, const int32_t* rows, uint16_t* x, int M, int tokens, int D);
// x[rows[m]] = a[m] W^T + b: a FP32 [M][K], W FP32 [N][K], x BF16 [tokens][N].
sycl::event launch_minimax_h3_project_in(sycl::queue& q, const float* a, const float* w, const float* b, const int32_t* rows, uint16_t* x, int M,
                                         int tokens, int N, int K);
// out[m] = x[rows[m]] W^T + b: x BF16 [tokens][K], W FP32 [N][K], out FP32 [M][N].
sycl::event launch_minimax_h3_project_out(sycl::queue& q, const uint16_t* x, const float* w, const float* b, const int32_t* rows, float* out,
                                          int M, int tokens, int N, int K);

// ---------------------------------------------------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t kMiniMaxH3TransferChunk = size_t{64} << 20;

// One card. Two stages may share a device, but not a queue.
struct MiniMaxH3PipelineStage {
    sycl::queue queue;                                      // from make_minimax_h3_queue()
    std::shared_ptr<ltx25::AsyncErrorLatch> async_latch;    // the one in the queue's handler; required
    MiniMaxH3L0Gemm* l0_gemm = nullptr;                     // of this queue; both must outlive the pipeline
    MiniMaxH3Fa2Hooks l0_fa2{};
};

struct MiniMaxH3PipelineOptions {
    std::vector<int> splits;                                // first block of cards 1, 2, ...; {25} on two cards. Empty: even shares.
    MiniMaxH3Layouts layouts{};
    // Host staging of the copies after the load; a multiple of 64, at most 64 MiB. Every card has its own buffer, so that two cards can
    // copy at once. Their sum never exceeds 64 MiB: a card gets min(transfer_chunk, 64 MiB / cards, rounded down to 64 bytes). Two cards
    // with 16 MiB hold 32 MiB; two with the default hold 2 x 32 MiB.
    size_t transfer_chunk = kMiniMaxH3TransferChunk;
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;        // per card
};

struct MiniMaxH3ForwardTiming {
    double total_ms = 0.0, embed_ms = 0.0, transfer_ms = 0.0, final_ms = 0.0;
    std::vector<double> blocks_ms;                          // per card
};

// The first card holds the projections, the token refiner and the first blocks, the last one the last blocks and the final layer.
// Hidden states cross between cards through host memory, never peer to peer. The constructor loads everything. Not thread-safe:
// denoise_pair() uses a second thread itself, but only one caller may be inside the pipeline.
class MiniMaxH3DitPipeline {
public:
    MiniMaxH3DitPipeline(const std::vector<MiniMaxH3PipelineStage>& stages, const SingleSafetensorsFile& file, const MiniMaxH3PipelineLimits& limits,
                         const MiniMaxH3PipelineConfig& config = {}, const MiniMaxH3PipelineOptions& options = {});
    ~MiniMaxH3DitPipeline();
    MiniMaxH3DitPipeline(const MiniMaxH3DitPipeline&) = delete;
    MiniMaxH3DitPipeline& operator=(const MiniMaxH3DitPipeline&) = delete;

    // Starts a clip: uploads its RoPE and row indices and refines its text. text_states is BF16 [text rows][text_dim].
    void set_clip(const MiniMaxH3PackedLayout& layout, std::span<const uint16_t> text_states);

    // Velocities of the FP32 rows at timesteps t = 1 - sigma. An error on a card makes the pipeline unusable.
    MiniMaxH3ForwardTiming forward(float t_video, float t_audio, std::span<const float> video, std::span<const float> audio,
                                   std::span<float> video_velocity, std::span<float> audio_velocity);

    // Denoises the clip in place, from noise. on_step(step, steps, timing) may be empty.
    void denoise(MiniMaxH3Latents& latents, const MiniMaxH3Scheduler& scheduler = {},
                 const std::function<void(int, int, const MiniMaxH3ForwardTiming&)>& on_step = {});

    // Denoises two clips in place on exactly two cards: while one card runs its blocks for one clip, the other card runs its own for the
    // other clip (minimax_h3_denoise_pair_schedule). The launches of each clip are those of set_clip() and denoise(), so are its bits. It
    // needs no set_clip() and ends the current clip: call set_clip() before the next forward() or denoise(). No card memory beyond that
    // of one clip. on_step(step, steps) runs on the calling thread after both clips finished the step and may throw to cancel. Any
    // failure after the argument checks, a cancellation included, makes the pipeline unusable.
    void denoise_pair(MiniMaxH3PairClip a, MiniMaxH3PairClip b, const MiniMaxH3Scheduler& scheduler = {},
                      const std::function<void(int, int)>& on_step = {});

    const std::vector<std::pair<int, int>>& block_ranges() const;
    MiniMaxH3BlockRunner& runner(int card);                 // for set_l0_gemm() and set_l0_fa2()
    uint64_t device_bytes(int card) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
