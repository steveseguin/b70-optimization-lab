#pragma once
// models/ltx25_e2e.hpp — LTX 2.5 text to video and audio: configuration, card placement, noise, the distilled 8+3 graph and
// the output files. Host-only C++20: no SYCL header, no environment reads.
//
// The three model parts sit behind abstract backends, each made by a factory in its own translation unit:
//   Ltx25TextBackend   ltx25_tu.cpp        Gemma-4 12B text encoder
//   Ltx25DitBackend    ltx25_dit_tu.cpp    48-block transformer
//   Ltx25AuxBackend    ltx25_upscaler_audio_tu.cpp    latent upscaler, audio VAE; ltx25_video_vae_tu.cpp    video VAE
// A caller needs only this header and <sycl/sycl.hpp>, and compiles no kernel. The names here differ from those of the model
// headers, so both can be included together.
//
// The graph follows the lab's certified ComfyUI lane: euler_ancestral in both stages, the x2 latent upscaler between them, and
// un-normalized latents into the upscaler and the video decoder. The noise is our own generator, not torch's: to reproduce a
// ComfyUI clip, pass its noise through Ltx25E2eNoiseOverrides.
//
// Latents are channels first: video [channels][frames][height][width], audio [channels][frames][bins].

#include "ltx25_types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numbers>
#include <string_view>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef B70_SHARED_HOST_ONLY
namespace sycl {
inline namespace _V1 {
class device;       // enough for the factory declarations below
}
} // namespace sycl
#endif

namespace b70::ltx25 {

// ---------------------------------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kLtx25MaxAudioLatents = 8192;      // about 5.5 minutes; shared with the audio decoder

struct Ltx25E2ePaths {
    std::string text_encoder, transformer, upscaler, video_vae, audio_vae;
};

enum class Ltx25E2eTopology { SixCard, FourCard };

// Latent cells.
struct Ltx25E2eGrid {
    int frames = 0, height = 0, width = 0;

    size_t cells() const { return static_cast<size_t>(frames) * static_cast<size_t>(height) * static_cast<size_t>(width); }
};

struct Ltx25E2eClip {
    Ltx25E2eGrid grid;
    int audio_tokens = 0;
    double fps = 24.0;
};

// The largest clip a transformer backend takes, and how it computes.
struct Ltx25E2eDitLimits {
    int frames = 0, v_tokens = 0, a_tokens = 0;     // latent frames, video tokens, audio tokens
    int ff_rows = 1216;                             // rows per feed-forward launch: stage B of the default clip in one pass
    bool use_l0_256grf_gemm = false;                // opt-in 256-GRF OpenCL C kernels (default false: 128-GRF ESIMD is faster E2E on LTX 2.5)
};

struct Ltx25E2eConfig {
    int width = 256, height = 256, frames = 145;    // of the output video, in pixels
    float fps = 24.0f;
    // These follow from the four values above. derive() sets them; validate() refuses any others.
    int stage_a_frames = 19, stage_a_h = 4, stage_a_w = 4;
    int stage_b_frames = 19, stage_b_h = 8, stage_b_w = 8;
    int audio_frames = 151;

    int video_channels = 128, audio_channels = 8, audio_bins = 16;
    int audio_sample_rate = 48000;
    Ltx25Sampler sampler = Ltx25Sampler::EulerAncestral;
    float eta = 1.0f, s_noise = 1.0f;               // EulerAncestral only
    uint64_t seed = 42;
    Ltx25E2eTopology topology = Ltx25E2eTopology::SixCard;
    bool use_l0_256grf_gemm = false;                // opt-in 256-GRF OpenCL C kernels; dit_limits() hands it to the factory

    void derive() {
        (void)stage_b_tokens(frames, height, width);        // refuses bad sizes
        stage_a_frames = stage_b_frames = temporal_latents(frames);
        stage_a_h = height / 64;
        stage_a_w = width / 64;
        stage_b_h = height / 32;
        stage_b_w = width / 32;
        audio_frames = ltx25::audio_tokens(frames, static_cast<double>(fps));
    }

    void validate() const {
        const auto need = [](bool ok, const char* what) {
            if (!ok) throw std::invalid_argument(std::string("Ltx25E2eConfig: ") + what);
        };
        const auto finite_f32 = [](float x) {
            uint32_t bits = 0;
            std::memcpy(&bits, &x, sizeof(bits));
            return (bits & 0x7F800000u) != 0x7F800000u;
        };
        need(sampler == Ltx25Sampler::Euler || sampler == Ltx25Sampler::EulerAncestral, "unknown sampler");
        need(finite_f32(fps) && fps > 0.0f, "fps must be finite and positive");
        if (sampler == Ltx25Sampler::EulerAncestral) {
            need(finite_f32(eta) && eta > 0.0f && eta <= 1.0f,
                 "eta must be in (0, 1]; use the Euler sampler for eta 0");
            need(finite_f32(s_noise) && s_noise > 0.0f,
                 "s_noise must be finite and positive");
        } else {
            need(finite_f32(eta) && eta >= 0.0f && eta <= 1.0f,
                 "eta must be in [0, 1]");
            need(finite_f32(s_noise) && s_noise >= 0.0f,
                 "s_noise must be finite and non-negative");
        }
        need(topology == Ltx25E2eTopology::SixCard || topology == Ltx25E2eTopology::FourCard, "unknown topology");
        need(video_channels > 0 && video_channels <= 4096 && audio_channels == 8 && audio_bins == 16,
             "video_channels must be in [1, 4096] and audio layout must be 8x16");
        need(audio_sample_rate == 48000, "the audio decoder writes 48 kHz only");
        Ltx25E2eConfig want = *this;
        want.derive();
        need(want.audio_frames <= kLtx25MaxAudioLatents, "the audio exceeds the decoder's 8192-latent limit");
        need(stage_a_frames == want.stage_a_frames && stage_a_h == want.stage_a_h && stage_a_w == want.stage_a_w,
             "the stage A latent does not match width, height and frames");
        need(stage_b_frames == want.stage_b_frames && stage_b_h == want.stage_b_h && stage_b_w == want.stage_b_w,
             "the stage B latent does not match width, height and frames");
        need(audio_frames == want.audio_frames, "audio_frames does not match frames and fps");
    }

    Ltx25E2eGrid grid_a() const { return {stage_a_frames, stage_a_h, stage_a_w}; }
    Ltx25E2eGrid grid_b() const { return {stage_b_frames, stage_b_h, stage_b_w}; }
    Ltx25E2eClip clip_a() const { return {grid_a(), audio_frames, static_cast<double>(fps)}; }
    Ltx25E2eClip clip_b() const { return {grid_b(), audio_frames, static_cast<double>(fps)}; }
    Ltx25E2eDitLimits dit_limits() const {
        const size_t cells = grid_b().cells();
        if (cells > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("Ltx25E2eConfig: stage B token count exceeds int");
        Ltx25E2eDitLimits limits{stage_b_frames, static_cast<int>(cells), audio_frames};
        limits.use_l0_256grf_gemm = use_l0_256grf_gemm;
        return limits;
    }
    size_t audio_latent_elems() const { return static_cast<size_t>(audio_channels) * static_cast<size_t>(audio_frames) * static_cast<size_t>(audio_bins); }
    size_t rgb_elems() const { return size_t{3} * static_cast<size_t>(frames) * static_cast<size_t>(height) * static_cast<size_t>(width); }
    int audio_samples() const {                     // per channel
        const int64_t n = audio_waveform_samples(audio_frames);
        if (n > std::numeric_limits<int>::max()) throw std::invalid_argument("Ltx25E2eConfig: the audio is too long");
        return static_cast<int>(n);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Card placement
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25E2ePlacement {
    Ltx25E2eTopology topology = Ltx25E2eTopology::SixCard;
    std::vector<int> dit_devices;           // in block order; the first also holds the tensors outside the blocks
    std::vector<int> dit_split;             // blocks per card
    std::vector<int> text_devices;          // one or two; the first also holds the projections
    int aux_device = -1;
    bool sequential_aux = false;            // hold only one of upscaler, video VAE and audio VAE at a time
    int audio_device = -1;                  // aux_device when -1; a distinct card enables decoder overlap
};

// Gemma layers on the first of two text cards. 20 gives the smallest larger half: 12.3 and 12.5 GiB at 1024 rows.
inline constexpr int kLtx25E2eTextSplit = 20;

// Card memory of each part. The defaults are the published checkpoints at 1024 text tokens and the default Ltx25E2eConfig;
// test_ltx25_e2e_cpu checks them against the planners the models allocate with. Larger clips need larger values.
struct Ltx25E2eFootprint {
    uint64_t dit_block = 773349760;
    uint64_t dit_non_block = 4887262720;
    uint64_t dit_workspace = uint64_t{320} << 20;       // per card. The Wave-55 live run used at most 293 MiB
    uint64_t dit_head_workspace = 0;                     // additional card-0 I/O and scratch in shape-specific plans
    uint64_t text_single = 25890893312;                 // weights, scratch and the peak of one encode
    uint64_t text_first = 13161597440, text_second = 13380461568;
    uint64_t upscaler = 1070838848;
    uint64_t video_vae = 2770534016;
    uint64_t audio_vae = 725433472;
};

// Everything stays resident in both topologies, so aux is never sequential here. With four cards, card 1 holds 13 blocks
// (9.7 GiB) and the three aux models (4.3 GiB); cards 2 and 3 hold 13 and 12 blocks and half the text encoder each, 21.9 and
// 21.4 GiB.
inline Ltx25E2ePlacement plan_ltx25_e2e_placement(Ltx25E2eTopology topology) {
    switch (topology) {
        case Ltx25E2eTopology::SixCard: return {topology, {0, 1, 2, 3}, {10, 13, 13, 12}, {4}, 5, false};
        case Ltx25E2eTopology::FourCard: return {topology, {0, 1, 2, 3}, {10, 13, 13, 12}, {2, 3}, 1, false};
    }
    throw std::invalid_argument("LTX 2.5 placement: unknown topology");
}

// free_bytes[i] is the free memory of device i before anything is loaded. Returns the bytes the plan puts on each device, and
// throws unless every device it uses has that much plus the reserve.
inline std::vector<uint64_t> verify_ltx25_e2e_vram_plan(const Ltx25E2ePlacement& p, const std::vector<uint64_t>& free_bytes,
                                                        uint64_t reserve_bytes = uint64_t{1} << 30, const Ltx25E2eFootprint& f = {}) {
    const auto need = [](bool ok, const char* what) {
        if (!ok) throw std::invalid_argument(std::string("LTX 2.5 placement: ") + what);
    };
    const auto check_devices = [&](const std::vector<int>& devices) {
        for (size_t i = 0; i < devices.size(); ++i) {
            need(devices[i] >= 0 && static_cast<size_t>(devices[i]) < free_bytes.size(), "a device index is out of range");
            for (size_t j = 0; j < i; ++j) need(devices[j] != devices[i], "a part lists a device twice");
        }
    };
    need(!p.dit_devices.empty() && p.dit_devices.size() == p.dit_split.size(), "needs one block count per transformer device");
    need(p.text_devices.size() == 1 || p.text_devices.size() == 2, "the text encoder needs one or two devices");
    check_devices(p.dit_devices);
    check_devices(p.text_devices);
    check_devices({p.aux_device});
    need(p.audio_device >= -1, "the audio device index is out of range");
    const int audio_device = p.audio_device == -1 ? p.aux_device : p.audio_device;
    check_devices({audio_device});
    need(audio_device == p.aux_device || !p.sequential_aux, "sequential aux cannot place audio separately");
    int64_t blocks = 0;
    for (const int n : p.dit_split) {
        need(n > 0, "every transformer device needs a block");
        blocks += n;
    }
    need(blocks == 48, "the split must cover 48 blocks");

    std::vector<uint64_t> bytes(free_bytes.size(), 0);
    const auto place = [&](int device, uint64_t n) {
        uint64_t& b = bytes[static_cast<size_t>(device)];
        b = detail::checked_add(b, n);
    };
    for (size_t i = 0; i < p.dit_devices.size(); ++i)
        place(p.dit_devices[i], detail::checked_sum(detail::checked_mul(detail::to_u64(p.dit_split[i]), f.dit_block), f.dit_workspace,
                                                    i == 0 ? detail::checked_add(f.dit_non_block, f.dit_head_workspace) : uint64_t{0}));
    if (p.text_devices.size() == 1) {
        place(p.text_devices[0], f.text_single);
    } else {
        place(p.text_devices[0], f.text_first);
        place(p.text_devices[1], f.text_second);
    }
    if (p.sequential_aux) {
        place(p.aux_device, std::max({f.upscaler, f.video_vae, f.audio_vae}));
    } else {
        place(p.aux_device, detail::checked_add(f.upscaler, f.video_vae));
        place(audio_device, f.audio_vae);
    }

    for (size_t i = 0; i < bytes.size(); ++i)
        if (bytes[i] != 0 && (free_bytes[i] < reserve_bytes || free_bytes[i] - reserve_bytes < bytes[i]))
            throw std::runtime_error("LTX 2.5 placement: device " + std::to_string(i) + " has " + std::to_string(free_bytes[i]) + " free bytes but needs " +
                                     std::to_string(bytes[i]) + " plus a " + std::to_string(reserve_bytes) + " reserve");
    return bytes;
}

// ---------------------------------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25E2eVideoTimings {
    double upload_ms = 0.0, context_ms = 0.0, diffusion_ms = 0.0, download_ms = 0.0;
};

// Cached B70_PROF gate defined in ltx25_dit_tu.cpp (zero getenv tokens in this header).
bool ltx25_dev_prof_enabled() noexcept;

// Shared video-VAE device stage sums type. Decode writes into a per-backend instance supplied through a thread-local
// scoped target when AuxBackend calls decode (so concurrent backends never mix stage sums); the process-wide fallback
// remains only for direct standalone runner users that do not install a target.
namespace detail {
struct Ltx25VaeDevStageSums {
    std::atomic<double> upload{0.0}, context{0.0}, diffusion{0.0}, download{0.0};
};
} // namespace detail

inline thread_local detail::Ltx25VaeDevStageSums* ltx25_vae_dev_stage_tls_target = nullptr;

struct Ltx25VaeDevStageScope {
    detail::Ltx25VaeDevStageSums* prev = nullptr;
    explicit Ltx25VaeDevStageScope(detail::Ltx25VaeDevStageSums* s) noexcept : prev(ltx25_vae_dev_stage_tls_target) {
        ltx25_vae_dev_stage_tls_target = s;
    }
    ~Ltx25VaeDevStageScope() { ltx25_vae_dev_stage_tls_target = prev; }
    Ltx25VaeDevStageScope(const Ltx25VaeDevStageScope&) = delete;
    Ltx25VaeDevStageScope& operator=(const Ltx25VaeDevStageScope&) = delete;
};

inline detail::Ltx25VaeDevStageSums& ltx25_video_vae_dev_stage_sums() {
    static detail::Ltx25VaeDevStageSums s;
    return s;
}

inline detail::Ltx25VaeDevStageSums& ltx25_video_vae_active_stage_sums() {
    return ltx25_vae_dev_stage_tls_target ? *ltx25_vae_dev_stage_tls_target : ltx25_video_vae_dev_stage_sums();
}

struct Ltx25VaeDevStageSnapshot {
    double upload_ms = 0.0, context_ms = 0.0, diffusion_ms = 0.0, download_ms = 0.0;
};

inline Ltx25VaeDevStageSnapshot ltx25_video_vae_dev_stage_snapshot() {
    auto& s = ltx25_video_vae_active_stage_sums();
    return {s.upload.load(std::memory_order_relaxed), s.context.load(std::memory_order_relaxed),
            s.diffusion.load(std::memory_order_relaxed), s.download.load(std::memory_order_relaxed)};
}

struct Ltx25E2eAudioTimings {
    double decoder_ms = 0.0, vocoder_ms = 0.0, bwe_ms = 0.0;
};

// Device-timestamp spans (B70_PROF=1 only; plain host PODs so this header stays SYCL- and env-free).
// enabled stays false when B70_PROF=0 and nothing is printed or added to receipts.
struct Ltx25E2eDevProf {
    bool enabled = false;
    uint64_t dit_steps = 0;
    uint64_t dit_incomplete_steps = 0;                          // steps with any missing constituent device timestamp
    double dit_dev_ms_total = 0.0, dit_dev_ms_step = 0.0;
    double dit_stage_a_ms = 0.0, dit_stage_b_ms = 0.0;               // stage A / stage B device-span sums (ms)
    double prepare_ms = 0.0, self_attn_ms = 0.0, text_attn_ms = 0.0, cross_attn_ms = 0.0, ffn_ms = 0.0, hop_ms = 0.0, output_ms = 0.0;
    double video_vae_ms = 0.0, video_upload_ms = 0.0, video_context_ms = 0.0, video_diffusion_ms = 0.0, video_download_ms = 0.0;
    double audio_vae_ms = 0.0;
    double te_dev_ms = 0.0;                                         // text encoder only: never mixed into DiT/VAE
};

struct Ltx25E2eTimings {
    double text_load_s = 0.0, dit_load_s = 0.0, aux_load_s = 0.0;       // for the caller to fill in
    double text_encode_ms = 0.0, dit_context_ms = 0.0;
    double stage_a_ms = 0.0, upscale_handoff_ms = 0.0, stage_b_ms = 0.0;
    double video_vae_ms = 0.0, audio_vae_ms = 0.0;                      // when audio overlaps video, audio_vae_ms is post-video tail wait
    double total_generate_ms = 0.0;                                     // the seven above, noise included; no load, no export
    double export_ms = 0.0;                                             // for the caller to fill in
    Ltx25E2eVideoTimings video_detail;                                  // decode_video() breakdown
    Ltx25E2eAudioTimings audio_detail;                                  // full decode_audio() breakdown (independent of overlap)
    Ltx25E2eDevProf dev_prof;                                           // populated by backends only when B70_PROF=1
};

struct Ltx25E2eResult {
    std::vector<float> video_latent_a, audio_latent_a;      // normalized, at the end of each stage
    std::vector<float> video_latent_b, audio_latent_b;
    std::vector<float> rgb_frames;                          // [3][frames][height][width], nominally in [-1, 1]
    std::vector<float> audio_48k;                           // [2][audio_samples]
    int frames = 0, height = 0, width = 0, audio_samples = 0, audio_sample_rate = 48000;
    bool audio_overlapped = false;                          // actual thread start, not merely decoder capability
    Ltx25E2eTimings timings;
};

namespace detail {

// Runs fn(chunk_index, begin, end) over [0, n) in up to 8 contiguous chunks on threads (plus the calling thread), with
// chunk boundaries aligned to a multiple of `align`. Joins every started thread on every exit path; if spawning throws
// std::system_error, the calling thread runs the remaining unstarted chunks serially. `fn` must not throw.
template <class F>
void parallel_chunks(size_t n, size_t align, const F& fn) {
    if (n == 0) return;
    const unsigned max_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    const size_t units = n / align;
    const size_t nchunks = std::min<size_t>(max_threads, units == 0 ? 1 : units);
    if (nchunks <= 1) {
        fn(size_t{0}, size_t{0}, n);
        return;
    }
    size_t begin[8]{}, end[8]{};
    for (size_t k = 0; k < nchunks; ++k) {
        begin[k] = ((units * k) / nchunks) * align;
        end[k] = (k + 1 == nchunks) ? n : ((units * (k + 1)) / nchunks) * align;
    }

    std::array<std::thread, 8> threads{};
    size_t spawned = 0, serial_from = nchunks;
    auto join_all = [&]() noexcept {
        for (size_t i = 0; i < spawned; ++i)
            if (threads[i].joinable()) threads[i].join();
    };
    struct JoinGuard {
        std::array<std::thread, 8>& ts;
        size_t& count;
        ~JoinGuard() noexcept {
            for (size_t i = 0; i < count; ++i)
                if (ts[i].joinable()) ts[i].join();
        }
    } guard{threads, spawned};
    try {
        for (size_t k = 1; k < nchunks; ++k) {
            threads[k - 1] = std::thread([&, k] {
                try { fn(k, begin[k], end[k]); } catch (...) {}
            });
            ++spawned;
        }
    } catch (const std::system_error&) {
        serial_from = spawned + 1;      // chunks 1..spawned are already running on threads
    } catch (const std::bad_alloc&) {
        serial_from = spawned + 1;
    }
    fn(size_t{0}, begin[0], end[0]);
    for (size_t k = serial_from; k < nchunks; ++k) fn(k, begin[k], end[k]);
    join_all();
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Noise
// ---------------------------------------------------------------------------------------------------------------------
enum class Ltx25NoiseStream : uint64_t { StageAInit = 1, StageAStep = 2, StageBInit = 3, StageBStep = 4, VideoVaeInit = 5 };

// Standard normal noise as a pure function of (seed, stream, step, video or audio, element index): SplitMix64 as a counter
// based generator, then Box-Muller. A span is a prefix of any longer one with the same key.
class Ltx25E2eNoise {
public:
    explicit Ltx25E2eNoise(uint64_t seed) : seed_(seed) {}

    void fill(Ltx25NoiseStream stream, uint64_t step, std::span<float> video_out, std::span<float> audio_out = {}) const {
        fill_span(key(stream, step, 0), video_out);
        fill_span(key(stream, step, 1), audio_out);
    }

private:
    static constexpr uint64_t kGamma = 0x9E3779B97F4A7C15u;
    static constexpr uint64_t mix(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
        return z ^ (z >> 31);
    }
    // One full mix per field, so nearby values of different fields cannot cancel.
    uint64_t key(Ltx25NoiseStream stream, uint64_t step, uint64_t channel_tag) const {
        uint64_t k = mix(seed_ + kGamma);
        for (const uint64_t field : {static_cast<uint64_t>(stream), step, channel_tag}) k = mix((k ^ field) + kGamma);
        return k;
    }
    static void fill_range(uint64_t key, std::span<float> out, size_t begin, size_t end) noexcept {
        for (size_t i = begin; i < end; i += 2) {
            const uint64_t z = mix(key + (i / 2 + 1) * kGamma);
            const double r = std::sqrt(-2.0 * std::log((static_cast<double>(z >> 32) + 0.5) * 0x1p-32));       // never log(0)
            const double a = 2.0 * std::numbers::pi * (static_cast<double>(z & 0xFFFFFFFFu) * 0x1p-32);
            out[i] = static_cast<float>(r * std::cos(a));
            if (i + 1 < end) out[i + 1] = static_cast<float>(r * std::sin(a));
        }
    }
    static void fill_span(uint64_t key, std::span<float> out) {
        if (out.size() < 65536) {
            fill_range(key, out, 0, out.size());
            return;
        }
        // Even chunk boundaries keep Box-Muller pairs (i, i+1) together, so output is bitwise identical to serial.
        detail::parallel_chunks(out.size(), 2, [&](size_t, size_t b, size_t e) noexcept {
            fill_range(key, out, b, e);
        });
    }
    uint64_t seed_;
};

// A callback that is set replaces Ltx25E2eNoise for its stream and must fill every span with standard normal noise.
struct Ltx25E2eNoiseOverrides {
    std::function<void(std::span<float> video, std::span<float> audio)> stage_a_init, stage_b_init;
    std::function<void(int step, std::span<float> video, std::span<float> audio)> stage_a_step, stage_b_step;
    std::function<void(std::span<float> x_t)> video_vae_init;       // [3][frames][height][width]
};

// ---------------------------------------------------------------------------------------------------------------------
// Backends
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25EncodedPrompt {
    std::vector<float> video, audio;        // [rows][video_dim], [rows][audio_dim]
    int rows = 0, video_dim = 0, audio_dim = 0;
};

// All calls block until their outputs are in host memory. unload() frees the card memory; only another unload(),
// device_bytes() and the destructor may follow it. No backend is thread-safe.
class Ltx25TextBackend {
public:
    virtual ~Ltx25TextBackend() = default;
    virtual Ltx25EncodedPrompt encode(const std::vector<int>& tokens) = 0;          // BOS + text, no padding
    virtual double dev_prof_te_ms() const { return 0.0; }                            // B70_PROF=1 device span sum, else 0
    virtual void dev_prof_reset() {}                                                 // per-generation reset on caller thread
    virtual void unload() {}
    virtual std::vector<uint64_t> device_bytes() const { return {}; }               // per card
};

// What the 256-GRF kernels really did: a card that cannot compile them runs the ESIMD kernels instead.
struct Ltx25E2eL0GemmStats {
    int cards = 0;                          // cards that use them
    uint64_t launches = 0;                  // products launched on them so far
};

class Ltx25DitBackend {
public:
    virtual ~Ltx25DitBackend() = default;
    virtual void set_context(const Ltx25EncodedPrompt& prompt) = 0;
    virtual void set_clip(const Ltx25E2eClip& clip) = 0;
    virtual void forward(std::span<const float> v_lat, std::span<const float> a_lat, float sigma, std::span<float> v_vel, std::span<float> a_vel) = 0;
    virtual Ltx25E2eL0GemmStats l0_gemm_stats() const { return {}; }
    // stage 0 = Stage A (resets per-run accumulators), stage 1 = Stage B. No-ops unless B70_PROF=1.
    virtual void dev_prof_dit_stage(int) {}
    virtual Ltx25E2eDevProf dev_prof_dit_snapshot() const { return {}; }
    virtual void unload() {}
    virtual std::vector<uint64_t> device_bytes() const { return {}; }               // per card
};

class Ltx25AuxBackend {
public:
    virtual ~Ltx25AuxBackend() = default;
    virtual int video_in_channels() const = 0;
    // Between what the transformer works on and what the upscaler and the video decoder take. `out` may be `in`.
    virtual void un_normalize_video_latent(std::span<const float> in, std::span<float> out) const = 0;
    virtual void normalize_video_latent(std::span<const float> in, std::span<float> out) const = 0;
    // `grid` is the input's; the output has twice its height and width.
    virtual void upscale_video_latent(std::span<const float> in_unnorm, std::span<float> out_unnorm, const Ltx25E2eGrid& grid) = 0;
    virtual void decode_video(std::span<const float> latent_unnorm, std::span<const float> x_t_noise, std::span<float> out_rgb, const Ltx25E2eGrid& grid,
                              Ltx25E2eVideoTimings* timings = nullptr) = 0;
    // Takes the normalized latent. Returns the samples per channel.
    virtual int decode_audio(std::span<const float> audio_latent_norm, int latent_frames, std::span<float> out_stereo_48k,
                             Ltx25E2eAudioTimings* timings = nullptr) = 0;
    // True when decode_video() and decode_audio() execute on independent devices/queues and may run concurrently.
    virtual bool can_overlap_video_audio() const { return false; }
    virtual Ltx25E2eDevProf dev_prof_video_vae_snapshot() const { return {}; }
    virtual Ltx25E2eDevProf dev_prof_audio_vae_snapshot() const { return {}; }
    virtual void dev_prof_reset() {}                                                 // per-generation reset before VAE threads
    virtual void unload() {}
    virtual uint64_t device_bytes() const { return 0; }
};

// ---------------------------------------------------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------------------------------------------------
namespace detail {

// Tests the exponent bits: std::isfinite is always true under fast-math flags.
inline bool all_finite(std::span<const float> v) {
    if (v.size() < 262144) {
        uint32_t bad = 0;
        for (const float x : v) bad |= static_cast<uint32_t>((std::bit_cast<uint32_t>(x) & 0x7F800000u) == 0x7F800000u);
        return bad == 0;
    }
    uint32_t bad[8] = {};
    parallel_chunks(v.size(), 1, [&](size_t k, size_t b, size_t e) noexcept {
        uint32_t local = 0;
        for (size_t i = b; i < e; ++i) local |= static_cast<uint32_t>((std::bit_cast<uint32_t>(v[i]) & 0x7F800000u) == 0x7F800000u);
        bad[k] = local;
    });
    uint32_t merged = 0;
    for (const uint32_t x : bad) merged |= x;
    return merged == 0;
}

inline void require_finite(std::span<const float> v, const char* what) {
    if (!all_finite(v)) throw std::runtime_error(std::string("LTX 2.5: ") + what + " has a NaN or an infinity");
}

// x <- sigma noise + (1 - sigma) x. Same as flow_add_noise() of ltx25_model.hpp, which would pull in the kernels.
inline void e2e_add_noise(std::span<float> x, std::span<const float> noise, float sigma) {
    if (x.size() != noise.size()) throw std::invalid_argument("LTX 2.5: the noise has the wrong size");
    for (size_t i = 0; i < x.size(); ++i) x[i] = sigma * noise[i] + (1.0f - sigma) * x[i];
}

// Same as ltx25_denoise() of ltx25_model.hpp; test_ltx25_e2e_cpu compares the two bit for bit.
inline void e2e_denoise(Ltx25DitBackend& dit, std::span<float> video, std::span<float> audio, std::span<const float> sigmas, const Ltx25E2eConfig& cfg,
                        const std::function<void(int, std::span<float>, std::span<float>)>& noise,
                        const std::function<void()>& check_cancel = {}) {
    const bool ancestral = cfg.sampler == Ltx25Sampler::EulerAncestral;
    std::vector<float> v_vel(video.size()), a_vel(audio.size()), v_noise(ancestral ? video.size() : 0), a_noise(ancestral ? audio.size() : 0);
    for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
        if (check_cancel) check_cancel();
        const float sigma = sigmas[i], next = sigmas[i + 1];
        dit.forward(video, audio, sigma, v_vel, a_vel);
        if (check_cancel) check_cancel();
        if (ancestral && next != 0.0f) noise(static_cast<int>(i), v_noise, a_noise);
        const auto update = [&](std::span<float> x, std::vector<float>& v, const std::vector<float>& n) {
            check_step(x.size(), v.size(), sigma, next);
            if (!ancestral) {
                const float dt = next - sigma;
                for (size_t j = 0; j < x.size(); ++j) x[j] += dt * v[j];
                return;
            }
            for (size_t j = 0; j < x.size(); ++j) v[j] = x[j] - v[j] * sigma;       // the denoised latent
            euler_ancestral_step(x, v, n, sigma, next, cfg.eta, cfg.s_noise);
        };
        update(video, v_vel, v_noise);
        update(audio, a_vel, a_noise);
    }
}

} // namespace detail

// tokens: BOS + text, no padding.
inline Ltx25E2eResult run_ltx25_e2e(Ltx25TextBackend& text, Ltx25DitBackend& dit, Ltx25AuxBackend& aux, const std::vector<int>& tokens,
                                    const Ltx25E2eConfig& cfg, const Ltx25E2eNoiseOverrides* overrides = nullptr,
                                    const std::function<void()>& check_cancel = {}) {
    using detail::require_finite;
    using Stream = Ltx25NoiseStream;
    cfg.validate();
    if (check_cancel) check_cancel();
    if (tokens.empty()) throw std::invalid_argument("LTX 2.5: the prompt has no tokens");
    if (aux.video_in_channels() != cfg.video_channels) throw std::invalid_argument("LTX 2.5: the video VAE has another number of latent channels");

    // Reset per-generation profiling accumulators on every generation (TE, Video VAE, Audio VAE; DiT resets at stage 0).
    text.dev_prof_reset();
    aux.dev_prof_reset();

    const Ltx25E2eNoiseOverrides none;
    const Ltx25E2eNoiseOverrides& custom = overrides ? *overrides : none;
    const Ltx25E2eNoise generator(cfg.seed);
    const auto init_noise = [&](const auto& callback, Stream stream, std::span<float> v, std::span<float> a) {
        if (callback) callback(v, a);
        else generator.fill(stream, 0, v, a);
    };
    const auto step_noise = [&](const auto& callback, Stream stream) {
        return [&callback, &generator, stream](int step, std::span<float> v, std::span<float> a) {
            if (callback) callback(step, v, a);
            else generator.fill(stream, static_cast<uint64_t>(step), v, a);
        };
    };

    Ltx25E2eResult r;
    r.frames = cfg.frames;
    r.height = cfg.height;
    r.width = cfg.width;
    r.audio_samples = cfg.audio_samples();
    r.audio_sample_rate = cfg.audio_sample_rate;
    Ltx25E2eTimings& t = r.timings;
    using Clock = std::chrono::steady_clock;
    auto mark = Clock::now();
    const auto lap = [&](double& slot) {
        const auto now = Clock::now();
        slot = std::chrono::duration<double, std::milli>(now - mark).count();
        t.total_generate_ms += slot;
        mark = now;
    };

    const Ltx25EncodedPrompt prompt = text.encode(tokens);
    const auto matches = [&](const std::vector<float>& v, int dim) {
        return dim > 0 && v.size() == static_cast<size_t>(prompt.rows) * static_cast<size_t>(dim);
    };
    if (prompt.rows < 1 || !matches(prompt.video, prompt.video_dim) || !matches(prompt.audio, prompt.audio_dim))
        throw std::runtime_error("LTX 2.5: the text encoder returned an inconsistent prompt");
    require_finite(prompt.video, "the video prompt");
    require_finite(prompt.audio, "the audio prompt");
    lap(t.text_encode_ms);

    dit.set_context(prompt);
    lap(t.dit_context_ms);

    // Stage A starts at sigma 1, from pure noise.
    static_assert(SIGMAS_A[0] == 1.0f);
    const Ltx25E2eGrid grid_a = cfg.grid_a(), grid_b = cfg.grid_b();
    const size_t channels = static_cast<size_t>(cfg.video_channels);
    r.video_latent_a.resize(channels * grid_a.cells());
    r.audio_latent_a.resize(cfg.audio_latent_elems());
    init_noise(custom.stage_a_init, Stream::StageAInit, r.video_latent_a, r.audio_latent_a);
    dit.set_clip(cfg.clip_a());
    if (check_cancel) check_cancel();
    dit.dev_prof_dit_stage(0);
    detail::e2e_denoise(dit, r.video_latent_a, r.audio_latent_a, SIGMAS_A, cfg, step_noise(custom.stage_a_step, Stream::StageAStep), check_cancel);
    require_finite(r.video_latent_a, "the stage A video latent");
    require_finite(r.audio_latent_a, "the stage A audio latent");
    lap(t.stage_a_ms);

    if (check_cancel) check_cancel();
    // Upscale the video latent, then put noise back on both latents.
    r.video_latent_b.resize(channels * grid_b.cells());
    r.audio_latent_b = r.audio_latent_a;
    {
        std::vector<float> small(r.video_latent_a.size()), noise_v(r.video_latent_b.size()), noise_a(r.audio_latent_b.size());
        aux.un_normalize_video_latent(r.video_latent_a, small);
        aux.upscale_video_latent(small, r.video_latent_b, grid_a);
        aux.normalize_video_latent(r.video_latent_b, r.video_latent_b);
        init_noise(custom.stage_b_init, Stream::StageBInit, noise_v, noise_a);
        detail::e2e_add_noise(r.video_latent_b, noise_v, SIGMAS_B[0]);
        detail::e2e_add_noise(r.audio_latent_b, noise_a, SIGMAS_B[0]);
    }
    require_finite(r.video_latent_b, "the upscaled video latent");
    require_finite(r.audio_latent_b, "the noised stage B audio latent");
    lap(t.upscale_handoff_ms);

    // Overlap VideoVaeInit noise generation (114 MB, counter-based 0-ULP) with Stage B denoising when not overridden.
    std::vector<float> x_t_noise;
    bool x_t_ready = false;
    std::thread noise_thread;
    auto join_noise = [&]() noexcept {
        if (noise_thread.joinable()) noise_thread.join();
    };
    struct JoinGuard {
        std::thread& t;
        ~JoinGuard() { if (t.joinable()) t.join(); }
    } noise_guard{noise_thread};
    if (!custom.video_vae_init) {
        x_t_noise.resize(cfg.rgb_elems());
        try {
            noise_thread = std::thread([&generator, &x_t_noise, &x_t_ready]() noexcept {
                try {
                    generator.fill(Stream::VideoVaeInit, 0, x_t_noise);
                    x_t_ready = true;
                } catch (...) {}
            });
        } catch (const std::system_error&) {
            x_t_ready = false;
        } catch (const std::bad_alloc&) {
            x_t_ready = false;
        }
    }

    dit.set_clip(cfg.clip_b());
    if (check_cancel) check_cancel();
    dit.dev_prof_dit_stage(1);
    detail::e2e_denoise(dit, r.video_latent_b, r.audio_latent_b, SIGMAS_B, cfg, step_noise(custom.stage_b_step, Stream::StageBStep), check_cancel);
    require_finite(r.video_latent_b, "the stage B video latent");
    require_finite(r.audio_latent_b, "the stage B audio latent");
    lap(t.stage_b_ms);

    if (check_cancel) check_cancel();
    r.rgb_frames.resize(cfg.rgb_elems());
    r.audio_48k.resize(2 * static_cast<size_t>(r.audio_samples));

    const bool overlap_audio = aux.can_overlap_video_audio();
    std::thread audio_thread;
    std::exception_ptr audio_err;
    int audio_out_samples = 0;
    bool audio_started = false;
    struct AudioJoinGuard {
        std::thread& t;
        ~AudioJoinGuard() { if (t.joinable()) t.join(); }
    } audio_guard{audio_thread};

    {
        std::vector<float> latent(r.video_latent_b.size());
        aux.un_normalize_video_latent(r.video_latent_b, latent);
        join_noise();
        if (custom.video_vae_init) {
            x_t_noise.resize(r.rgb_frames.size());
            custom.video_vae_init(x_t_noise);
        } else if (!x_t_ready) {
            if (x_t_noise.size() != r.rgb_frames.size()) x_t_noise.resize(r.rgb_frames.size());
            generator.fill(Stream::VideoVaeInit, 0, x_t_noise);
        }
        // Start audio decoding only once host prep is done so overlap touches solely decode_video() || decode_audio().
        if (overlap_audio) {
            try {
                audio_thread = std::thread([&]() noexcept {
                    try {
                        audio_out_samples = aux.decode_audio(r.audio_latent_b, cfg.audio_frames, r.audio_48k, &t.audio_detail);
                    } catch (...) {
                        audio_err = std::current_exception();
                    }
                });
                audio_started = true;
            } catch (const std::system_error&) {
                audio_started = false;
            } catch (const std::bad_alloc&) {
                audio_started = false;
            }
        }
        aux.decode_video(latent, x_t_noise, r.rgb_frames, grid_b, &t.video_detail);
        std::vector<float>().swap(x_t_noise);
    }
    require_finite(r.rgb_frames, "the video");
    lap(t.video_vae_ms);

    if (audio_started) {
        if (audio_thread.joinable()) audio_thread.join();
        if (audio_err) std::rethrow_exception(audio_err);
        if (check_cancel) check_cancel();
        if (audio_out_samples != r.audio_samples)
            throw std::runtime_error("LTX 2.5: the audio decoder returned another number of samples");
    } else {
        if (check_cancel) check_cancel();
        if (aux.decode_audio(r.audio_latent_b, cfg.audio_frames, r.audio_48k, &t.audio_detail) != r.audio_samples)
            throw std::runtime_error("LTX 2.5: the audio decoder returned another number of samples");
    }
    require_finite(r.audio_48k, "the audio");
    lap(t.audio_vae_ms);
    r.audio_overlapped = audio_started;

    // Device-timestamp snapshots (zero-initialized defaults from every non-profiling backend).
    const Ltx25E2eDevProf dp = dit.dev_prof_dit_snapshot();
    const Ltx25E2eDevProf vp = aux.dev_prof_video_vae_snapshot();
    const Ltx25E2eDevProf ap = aux.dev_prof_audio_vae_snapshot();
    Ltx25E2eDevProf& out_p = t.dev_prof;
    out_p.dit_steps = dp.dit_steps;
    out_p.dit_incomplete_steps = dp.dit_incomplete_steps;
    out_p.dit_dev_ms_total = dp.dit_dev_ms_total;
    out_p.dit_dev_ms_step = dp.dit_steps ? dp.dit_dev_ms_total / static_cast<double>(dp.dit_steps) : 0.0;
    out_p.dit_stage_a_ms = dp.dit_stage_a_ms;
    out_p.dit_stage_b_ms = dp.dit_stage_b_ms;
    out_p.prepare_ms = dp.prepare_ms;
    out_p.self_attn_ms = dp.self_attn_ms;
    out_p.text_attn_ms = dp.text_attn_ms;
    out_p.cross_attn_ms = dp.cross_attn_ms;
    out_p.ffn_ms = dp.ffn_ms;
    out_p.hop_ms = dp.hop_ms;
    out_p.output_ms = dp.output_ms;
    out_p.video_vae_ms = vp.video_vae_ms;
    out_p.video_upload_ms = vp.video_upload_ms;
    out_p.video_context_ms = vp.video_context_ms;
    out_p.video_diffusion_ms = vp.video_diffusion_ms;
    out_p.video_download_ms = vp.video_download_ms;
    out_p.audio_vae_ms = ap.audio_vae_ms;
    out_p.te_dev_ms = text.dev_prof_te_ms();
    out_p.enabled = dp.enabled || vp.enabled || ap.enabled;
    if (out_p.enabled) {
        if (out_p.dit_steps > 0 || out_p.dit_incomplete_steps > 0) {
            std::fprintf(stderr,
                         "[B70_PROF:ltx25_dit] steps=%llu incomplete_steps=%llu dev_ms_total=%.3f dev_ms_step=%.3f prepare_ms=%.3f self_attn_ms=%.3f text_attn_ms=%.3f cross_attn_ms=%.3f ffn_ms=%.3f hop_ms=%.3f output_ms=%.3f stage_a_dev_ms_total=%.3f stage_b_dev_ms_total=%.3f\n",
                         static_cast<unsigned long long>(out_p.dit_steps), static_cast<unsigned long long>(out_p.dit_incomplete_steps),
                         out_p.dit_dev_ms_total, out_p.dit_dev_ms_step,
                         out_p.prepare_ms, out_p.self_attn_ms, out_p.text_attn_ms, out_p.cross_attn_ms, out_p.ffn_ms, out_p.hop_ms, out_p.output_ms,
                         out_p.dit_stage_a_ms, out_p.dit_stage_b_ms);
        }
        std::fprintf(stderr, "[B70_PROF:ltx25_video_vae] dev_ms_total=%.3f upload_ms=%.3f context_ms=%.3f diffusion_ms=%.3f download_ms=%.3f\n",
                     out_p.video_vae_ms, out_p.video_upload_ms, out_p.video_context_ms, out_p.video_diffusion_ms, out_p.video_download_ms);
        std::fprintf(stderr, "[B70_PROF:ltx25_audio_vae] dev_ms_total=%.3f\n", out_p.audio_vae_ms);
        if (out_p.te_dev_ms > 0.0) std::fprintf(stderr, "[B70_PROF:ltx25_te] dev_ms_total=%.3f\n", out_p.te_dev_ms);
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// Output files. Each is written to a temporary file next to its destination and renamed once complete, so a failure leaves
// nothing behind and an existing file intact. A destination that is not a regular file is refused.
// ---------------------------------------------------------------------------------------------------------------------
namespace detail {

class AtomicFile {
public:
    static constexpr size_t kBuffer = size_t{4} << 20;

    explicit AtomicFile(const std::string& path) : path_(path), temp_(path + ".XXXXXX") {
        if (path.empty() || path.back() == '/' || path.find('\0') != std::string::npos) throw std::invalid_argument("LTX 2.5: bad output path");
        struct stat st {};
        if (::lstat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) throw std::runtime_error(path + ": exists and is not a regular file");
        buffer_.reserve(kBuffer);
        fd_ = ::mkostemp(temp_.data(), O_CLOEXEC);          // O_CREAT | O_EXCL, so it follows no symlink
        if (fd_ < 0) fail("cannot create a temporary file");
    }
    ~AtomicFile() {
        if (fd_ >= 0) ::close(fd_);
        if (!done_) ::unlink(temp_.c_str());
    }
    AtomicFile(const AtomicFile&) = delete;
    AtomicFile& operator=(const AtomicFile&) = delete;

    void put(uint8_t byte) {
        if (buffer_.size() == kBuffer) flush();
        buffer_.push_back(byte);
    }
    void put(std::string_view text) {
        for (const char c : text) put(static_cast<uint8_t>(c));
    }
    void put_le(uint32_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) put(static_cast<uint8_t>(v >> (8 * i)));
    }

    void commit() {
        flush();
        if (::fchmod(fd_, 0644) != 0) fail("cannot set the file mode");
        if (::fsync(fd_) != 0) fail("cannot sync");
        if (::close(std::exchange(fd_, -1)) != 0) fail("cannot close");
        if (::rename(temp_.c_str(), path_.c_str()) != 0) fail("cannot rename the temporary file");
        done_ = true;
        // Makes the rename durable. The file is already complete, so a file system that refuses this is no error.
        const size_t slash = path_.rfind('/');
        const std::string dir = slash == std::string::npos ? "." : path_.substr(0, slash + 1);
        const int d = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (d < 0) return;
        (void)::fsync(d);
        ::close(d);
    }

private:
    [[noreturn]] void fail(const char* what) const { throw std::runtime_error(path_ + ": " + what + ": " + std::strerror(errno)); }

    void flush() {
        for (size_t at = 0; at < buffer_.size();) {
            const ssize_t n = ::write(fd_, buffer_.data() + at, buffer_.size() - at);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("cannot write");
            at += static_cast<size_t>(n);
        }
        buffer_.clear();
    }

    std::string path_, temp_;
    std::vector<uint8_t> buffer_;
    int fd_ = -1;
    bool done_ = false;
};

// [-1, 1] to [0, 255], rounded to nearest.
inline uint8_t rgb_byte(float v) { return static_cast<uint8_t>(std::clamp((v * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f) + 0.5f); }

inline void check_rgb(std::span<const float> rgb, int frames, int height, int width) {
    if (frames < 1 || height < 1 || width < 1) throw std::invalid_argument("LTX 2.5: the video is empty");
    if (rgb.size() != checked_mul(checked_mul(3, to_u64(frames)), checked_mul(to_u64(height), to_u64(width))))
        throw std::invalid_argument("LTX 2.5: the video does not match its frames, height and width");
}

inline void put_rgb_frame(AtomicFile& file, std::span<const float> rgb, int frames, int height, int width, int frame) {
    const size_t cells = static_cast<size_t>(height) * static_cast<size_t>(width), plane = static_cast<size_t>(frames) * cells;
    const float* const red = rgb.data() + static_cast<size_t>(frame) * cells;
    for (size_t i = 0; i < cells; ++i)
        for (size_t c = 0; c < 3; ++c) file.put(rgb_byte(red[c * plane + i]));
}

} // namespace detail

// 16-bit stereo WAV with a 44-byte header, from [2][samples]. Samples are clamped to [-1, 1] and scaled by 32767.
inline void write_wav_pcm16(const std::string& path, std::span<const float> stereo_planar, int samples, int sample_rate = 48000) {
    if (samples < 1) throw std::invalid_argument("write_wav_pcm16: no samples");
    if (sample_rate < 1 || sample_rate > (1 << 28)) throw std::invalid_argument("write_wav_pcm16: bad sample rate");
    const size_t n = static_cast<size_t>(samples);
    if (stereo_planar.size() != 2 * n) throw std::invalid_argument("write_wav_pcm16: the audio does not match the sample count");
    const uint64_t data = uint64_t{n} * 4;
    if (data > std::numeric_limits<uint32_t>::max() - 36) throw std::invalid_argument("write_wav_pcm16: too long for a WAV file");
    detail::require_finite(stereo_planar, "the audio to write");

    detail::AtomicFile file(path);
    const uint32_t rate = static_cast<uint32_t>(sample_rate);
    file.put("RIFF");
    file.put_le(static_cast<uint32_t>(36 + data), 4);
    file.put("WAVEfmt ");
    file.put_le(16, 4);             // format chunk bytes
    file.put_le(1, 2);              // PCM
    file.put_le(2, 2);              // channels
    file.put_le(rate, 4);
    file.put_le(rate * 4, 4);       // bytes per second
    file.put_le(4, 2);              // bytes per stereo sample
    file.put_le(16, 2);             // bits per sample
    file.put("data");
    file.put_le(static_cast<uint32_t>(data), 4);
    for (size_t i = 0; i < n; ++i)
        for (size_t c = 0; c < 2; ++c) {
            const long v = std::lround(std::clamp(stereo_planar[c * n + i], -1.0f, 1.0f) * 32767.0f);
            file.put_le(static_cast<uint32_t>(v), 2);
        }
    file.commit();
}

// Raw packed RGB, [frames][height][width][3], from [3][frames][height][width] in [-1, 1].
inline void write_rgb24_frames(const std::string& path, std::span<const float> rgb_planar, int frames, int height, int width) {
    detail::check_rgb(rgb_planar, frames, height, width);
    detail::require_finite(rgb_planar, "the video to write");
    detail::AtomicFile file(path);
    for (int f = 0; f < frames; ++f) detail::put_rgb_frame(file, rgb_planar, frames, height, width, f);
    file.commit();
}

// One frame as a binary (P6) PPM.
inline void write_ppm_frame(const std::string& path, std::span<const float> rgb_planar, int frames, int height, int width, int frame_idx) {
    detail::check_rgb(rgb_planar, frames, height, width);
    if (frame_idx < 0 || frame_idx >= frames) throw std::out_of_range("write_ppm_frame: no such frame");
    const size_t cells = static_cast<size_t>(height) * static_cast<size_t>(width), plane = static_cast<size_t>(frames) * cells;
    for (size_t c = 0; c < 3; ++c) detail::require_finite(rgb_planar.subspan(c * plane + static_cast<size_t>(frame_idx) * cells, cells), "the frame to write");
    detail::AtomicFile file(path);
    file.put("P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n");
    detail::put_rgb_frame(file, rgb_planar, frames, height, width, frame_idx);
    file.commit();
}

// ---------------------------------------------------------------------------------------------------------------------
// Factories. Each gives every device its own context and in-order queue; a context over several cards would cost host memory.
// The caller has checked that the devices are the intended ones. Every load is refused when a card would keep less than
// vram_reserve_bytes free, which needs a device that reports its free memory (ZES_ENABLE_SYSMAN=1).
// ---------------------------------------------------------------------------------------------------------------------
#ifndef B70_SHARED_HOST_ONLY

// ltx25_tu.cpp. One device, or two split at kLtx25E2eTextSplit. A prompt may have up to max_rows tokens. use_f32_rounding rounds
// F32 weights BF16 cannot hold instead of refusing them.
std::unique_ptr<Ltx25TextBackend> make_ltx25_text_backend(const std::string& path, const std::vector<sycl::device>& devices, int max_rows = 1024,
                                                          uint64_t vram_reserve_bytes = uint64_t{1} << 30, bool use_f32_rounding = false);

// ltx25_dit_tu.cpp. split holds the blocks of each device. Activations move between cards through host memory. Whether the
// 256-GRF kernels are used comes from limits.use_l0_256grf_gemm.
std::unique_ptr<Ltx25DitBackend> make_ltx25_dit_backend(const std::string& path, const std::vector<sycl::device>& devices, const std::vector<int>& split,
                                                        const Ltx25E2eDitLimits& limits, int max_context_tokens = 1024,
                                                        uint64_t vram_reserve_bytes = uint64_t{1} << 30);

// ltx25_upscaler_audio_tu.cpp, which needs ltx25_video_vae_tu.cpp. With `sequential`, each model is loaded when a call needs it
// and replaces the one before it. When `audio_device` is non-null, distinct from `device`, and `!sequential`, the audio VAE
// runs on its own device/context/queue so decode_audio() overlaps decode_video().
std::unique_ptr<Ltx25AuxBackend> make_ltx25_aux_backend(const std::string& upscaler_path, const std::string& video_vae_path,
                                                        const std::string& audio_vae_path, const sycl::device& device, const Ltx25E2eGrid& stage_a_grid,
                                                        const Ltx25E2eGrid& stage_b_grid, int audio_latent_frames,
                                                        uint64_t vram_reserve_bytes = uint64_t{1} << 30, bool sequential = false,
                                                        const sycl::device* audio_device = nullptr);

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
