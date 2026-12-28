// models/ltx25_vae_tu.cpp — compiles the LTX 2.5 latent upscaler, video VAE and audio VAE and their end-to-end backend.
// Independent of every other model TU; not in the build scripts yet.
//
// Device kernels: 29 ELF kernels in NEO 26.44 AOT (28 user kernels + 1 SYCL helper; below the limit of fewer than 30 per TU).
//   xe2_video_ops.hpp    6   XmxGemm x4 (activation, layout), SpmdGemm x2 (layout)
//   ltx25_upscaler.hpp   5   Patch<uint16_t>, GroupStats, GroupJoin, GroupNormSilu, PixelShuffle
//   ltx25_audio_vae.hpp 10   Patch<float>, XmxFp32Gemm, OverlapAdd, Snake, PixelNormSilu, Accumulate, JoinMel, LowWave, LogMel,
//                            HighWave
//   ltx25_video_vae.hpp  7   VaePreNorm, VaeQkv, Na3d<2>, Na3d<8>, VaeSwiGlu, VaeShuffle, VaeStep
// The binaries of Wave-56A (the first three rows, 22) and Wave-56B (rows 1, 2 and 4, 19) agree with this list.
#include "ltx25_audio_vae.hpp"
#include "ltx25_e2e.hpp"
#include "ltx25_video_vae.hpp"

namespace b70::ltx25 {

#ifndef B70_SHARED_HOST_ONLY

namespace {

Ltx25LatentGrid latent_grid(const Ltx25E2eGrid& g) { return {g.frames, g.height, g.width}; }

// The latent statistics, read on the host: normalizing must work while the decoder itself is not loaded.
Ltx25LatentStats read_stats(const SingleSafetensorsFile& file, const Ltx25VideoVaeConfig& config) {
    (void)check_ltx25_video_vae_schema(file, config);
    Ltx25VideoVaeNet net(config);
    const uint64_t bytes = ltx25_video_vae_conditioning_bytes(config);
    std::vector<uint16_t> small(static_cast<size_t>(bytes / 2));
    detail::HostWriter host(small.data(), bytes);
    detail::load_vae_conditioning(file, net, host);
    return detail::vae_stats(net);
}

class AuxBackend final : public Ltx25AuxBackend {
public:
    AuxBackend(const std::string& upscaler_path, const std::string& video_vae_path, const std::string& audio_vae_path, const sycl::device& device,
               const Ltx25E2eGrid& grid_a, const Ltx25E2eGrid& grid_b, int audio_frames, uint64_t reserve, bool sequential)
        : upscaler_file_(upscaler_path), video_file_(video_vae_path), audio_file_(audio_vae_path),
          video_config_(ltx25_video_vae_config_from_metadata(video_file_)), stats_(read_stats(video_file_, video_config_)), grid_a_(grid_a), grid_b_(grid_b),
          audio_frames_(audio_frames), reserve_(reserve), sequential_(sequential), loaded_(std::make_unique<Loaded>(device)) {
        if (sequential_) return;
        (void)upscaler();
        (void)audio();
        (void)video();
    }

    int video_in_channels() const override { return video_config_.in_channels; }

    // BF16 at every step, as ComfyUI does it: both models cast the latent to their own dtype first.
    void un_normalize_video_latent(std::span<const float> in, std::span<float> out) const override { stats_.un_normalize<uint16_t>(in, out); }
    void normalize_video_latent(std::span<const float> in, std::span<float> out) const override { stats_.normalize<uint16_t>(in, out); }

    void upscale_video_latent(std::span<const float> in_unnorm, std::span<float> out_unnorm, const Ltx25E2eGrid& grid) override {
        if (!loaded_) throw std::logic_error("LTX 2.5 aux backend: unloaded");
        loaded_->async_latch->throw_if_failed("upscale entry");
        upscaler().forward(in_unnorm, out_unnorm, latent_grid(grid));
        loaded_->async_latch->throw_if_failed("upscale");
    }

    void decode_video(std::span<const float> latent_unnorm, std::span<const float> x_t_noise, std::span<float> out_rgb, const Ltx25E2eGrid& grid,
                      Ltx25E2eVideoTimings* timings) override {
        if (!loaded_) throw std::logic_error("LTX 2.5 aux backend: unloaded");
        loaded_->async_latch->throw_if_failed("video_vae entry");
        Ltx25VideoVaeTimings t;
        video().forward_with_noise(latent_unnorm, x_t_noise, out_rgb, latent_grid(grid), true, true, timings ? &t : nullptr);
        loaded_->async_latch->throw_if_failed("video_vae");
        if (timings) *timings = {t.upload_ms, t.context_ms, t.diffusion_ms, t.download_ms};
    }

    int decode_audio(std::span<const float> audio_latent_norm, int latent_frames, std::span<float> out_stereo_48k, Ltx25E2eAudioTimings* timings) override {
        if (!loaded_) throw std::logic_error("LTX 2.5 aux backend: unloaded");
        loaded_->async_latch->throw_if_failed("audio_vae entry");
        Ltx25AudioVaeRunner& runner = audio();
        const int samples = runner.shape(latent_frames).high;
        // The runner takes an empty output as "not wanted".
        if (out_stereo_48k.size() != 2 * static_cast<size_t>(samples)) throw std::invalid_argument("LTX 2.5 aux backend: the audio output has the wrong size");
        Ltx25AudioTimings t;
        runner.forward(audio_latent_norm, latent_frames, {.waveform_48k = out_stereo_48k}, timings ? &t : nullptr);
        loaded_->async_latch->throw_if_failed("audio_vae");
        if (timings) *timings = {t.decoder_ms, t.vocoder_ms, t.bwe_ms};
        return samples;
    }

    void unload() override {
        if (!loaded_) return;
        const std::shared_ptr<AsyncErrorLatch> latch = loaded_->async_latch;
        const uint64_t fail_before = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        loaded_.reset();
        const uint64_t fail_after = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        latch->throw_if_failed("aux unload");
        if (fail_after != fail_before)
            throw std::runtime_error("LTX 2.5 aux backend: drain or device free failed during unload");
    }

    // What is on the card now.
    uint64_t device_bytes() const override {
        if (!loaded_) return 0;
        const auto bytes = [](const auto& runner) { return runner ? runner->device_bytes() : uint64_t{0}; };
        return bytes(loaded_->upscaler) + bytes(loaded_->video) + bytes(loaded_->audio);
    }

private:
    struct Loaded {
        explicit Loaded(const sycl::device& device)
            : async_latch(std::make_shared<AsyncErrorLatch>()),
              handler_(make_ltx25_async_handler(async_latch)),
              queue(sycl::context(device, handler_), device, handler_, sycl::property::queue::in_order{}) {
            post_free.armed = true;
        }
        std::shared_ptr<AsyncErrorLatch> async_latch;
        sycl::async_handler handler_;
        sycl::queue queue;                              // destroyed last: it owns the context
        PostFreeDrain post_free;                        // runs after the runners have freed their memory
        std::unique_ptr<Ltx25UpscalerRunner> upscaler;
        std::unique_ptr<Ltx25VideoVaeRunner> video;
        std::unique_ptr<Ltx25AudioVaeRunner> audio;
    };

    // Returns the runner in `slot`, loading it first if needed.
    template <class Runner, class Make>
    Runner& load(std::unique_ptr<Runner> Loaded::*slot, Make&& make) {
        if (!loaded_) throw std::logic_error("LTX 2.5 aux backend: unloaded");
        Loaded& l = *loaded_;
        if (!(l.*slot)) {
            if (sequential_) {
                l.upscaler.reset();
                l.video.reset();
                l.audio.reset();
            }
            l.*slot = make(l.queue);
        }
        return *(l.*slot);
    }
    Ltx25UpscalerRunner& upscaler() {
        return load(&Loaded::upscaler, [&](const sycl::queue& q) {
            Ltx25UpscalerOptions o;
            o.vram_reserve_bytes = reserve_;
            return std::make_unique<Ltx25UpscalerRunner>(q, upscaler_file_, latent_grid(grid_a_), ltx25_upscaler_config_from_metadata(upscaler_file_), o);
        });
    }
    Ltx25VideoVaeRunner& video() {
        return load(&Loaded::video, [&](const sycl::queue& q) {
            Ltx25VideoVaeOptions o;
            o.vram_reserve_bytes = reserve_;
            return std::make_unique<Ltx25VideoVaeRunner>(q, video_file_, latent_grid(grid_b_), video_config_, o);
        });
    }
    Ltx25AudioVaeRunner& audio() {
        return load(&Loaded::audio, [&](const sycl::queue& q) {
            const Ltx25AudioVaeConfig ac = ltx25_audio_vae_config_from_metadata(audio_file_);
            if (ac.z_channels != 8 || ac.mel_bins != 64 || ac.latent_bins() != 16 ||
                ac.low_rate != 16000 || ac.high_rate != 48000 || ac.n_fft != 512 || ac.hop != 80 ||
                ac.vocoder.upsample() != 160 || ac.bwe.upsample() != 240) {
                throw std::invalid_argument("LTX 2.5 aux backend: audio VAE geometry/rates do not match the published 8x16 16->48 kHz contract");
            }
            Ltx25AudioVaeOptions o;
            o.vram_reserve_bytes = reserve_;
            return std::make_unique<Ltx25AudioVaeRunner>(q, audio_file_, audio_frames_, ac, o);
        });
    }

    SingleSafetensorsFile upscaler_file_, video_file_, audio_file_;     // mapped, not read into memory; `sequential` reloads from them
    Ltx25VideoVaeConfig video_config_;
    Ltx25LatentStats stats_;
    Ltx25E2eGrid grid_a_, grid_b_;
    int audio_frames_;
    uint64_t reserve_;
    bool sequential_;
    std::unique_ptr<Loaded> loaded_;
};

} // namespace

std::unique_ptr<Ltx25AuxBackend> make_ltx25_aux_backend(const std::string& upscaler_path, const std::string& video_vae_path, const std::string& audio_vae_path,
                                                        const sycl::device& device, const Ltx25E2eGrid& stage_a_grid, const Ltx25E2eGrid& stage_b_grid,
                                                        int audio_latent_frames, uint64_t vram_reserve_bytes, bool sequential) {
    if (stage_b_grid.frames != stage_a_grid.frames || stage_b_grid.height != 2 * int64_t{stage_a_grid.height} || stage_b_grid.width != 2 * int64_t{stage_a_grid.width})
        throw std::invalid_argument("LTX 2.5 aux backend: stage B must have the frames of stage A and twice its height and width");
    return std::make_unique<AuxBackend>(upscaler_path, video_vae_path, audio_vae_path, device, stage_a_grid, stage_b_grid, audio_latent_frames,
                                        vram_reserve_bytes, sequential);
}

#endif

} // namespace b70::ltx25
