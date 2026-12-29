// models/ltx25_upscaler_audio_tu.cpp — compiles the LTX 2.5 latent upscaler and audio VAE, and the end-to-end backend over them
// and the video VAE of ltx25_video_vae_tu.cpp. Independent of every other model TU; not in the build scripts yet.
//
// Device kernels: 22 expected (21 user kernels + 1 SYCL helper; the limit is fewer than 30 per TU). The Wave-56A binary, with
// the same kernels, had 22.
//   xe2_video_ops.hpp    6   XmxGemm x4 (activation, layout), SpmdGemm x2 (layout)
//   ltx25_upscaler.hpp   5   Patch<uint16_t>, GroupStats, GroupJoin, GroupNormSilu, PixelShuffle
//   ltx25_audio_vae.hpp 10   Patch<float>, XmxFp32Gemm, OverlapAdd, Snake, PixelNormSilu, Accumulate, JoinMel, LowWave, LogMel,
//                            HighWave
// Do not include ltx25_video_vae.hpp here: it would add its kernels to this TU.
#include "ltx25_audio_vae.hpp"
#include "ltx25_e2e.hpp"
#include "ltx25_video_vae_handle.hpp"

#include <optional>

namespace b70::ltx25 {

#ifndef B70_SHARED_HOST_ONLY

namespace {

bool ltx25_aux_dev_prof_on() noexcept {
    return ltx25_dev_prof_enabled();
}

sycl::property_list ltx25_aux_queue_props() {
    return ltx25_aux_dev_prof_on()
        ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
        : sycl::property_list{sycl::property::queue::in_order{}};
}

Ltx25LatentGrid latent_grid(const Ltx25E2eGrid& g) { return {g.frames, g.height, g.width}; }

class AuxBackend final : public Ltx25AuxBackend {
public:
    AuxBackend(const std::string& upscaler_path, const std::string& video_vae_path, const std::string& audio_vae_path, const sycl::device& device,
               const Ltx25E2eGrid& grid_a, const Ltx25E2eGrid& grid_b, int audio_frames, uint64_t reserve, bool sequential,
               const sycl::device* audio_device)
        : upscaler_file_(upscaler_path), video_file_(video_vae_path), audio_file_(audio_vae_path), stats_(read_ltx25_video_vae_stats(video_file_)),
          grid_a_(grid_a), grid_b_(grid_b), audio_frames_(audio_frames), reserve_(reserve), sequential_(sequential),
          loaded_(std::make_unique<Loaded>(device)),
          audio_loaded_((!sequential_ && audio_device && *audio_device != device) ? std::make_unique<Loaded>(*audio_device) : nullptr) {
        if (sequential_) return;
        (void)upscaler();
        (void)audio();
        (void)video();
    }

    bool can_overlap_video_audio() const override { return loaded_ && audio_loaded_ && !sequential_; }

    int video_in_channels() const override { return stats_.in_channels; }

    void un_normalize_video_latent(std::span<const float> in, std::span<float> out) const override { stats_.un_normalize(in, out); }
    void normalize_video_latent(std::span<const float> in, std::span<float> out) const override { stats_.normalize(in, out); }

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
        // Resolve/initialize video() BEFORE the starting barrier: sequential lazy loading, model replacement and
        // release of upscaler/audio must never be charged to video VAE device time.
        Ltx25VideoVaeHandle& vae = video();
        sycl::queue& q = loaded_->queue;
        const bool prof_on = ltx25_dev_prof_enabled() && q.has_property<sycl::property::queue::enable_profiling>();
        std::optional<sycl::event> b0, b1;
        if (prof_on) b0 = q.ext_oneapi_submit_barrier();
        {
            // Per-backend stage sums: decode's inner video VAE stages write straight into this backend's own accumulators,
            // never a process-wide global snapshot delta that could mix concurrent backends.
            Ltx25VaeDevStageScope stage_scope(&vae_stage_sums_);
            vae.decode(latent_unnorm, x_t_noise, out_rgb, grid, timings);
        }
        if (prof_on) {
            b1 = q.ext_oneapi_submit_barrier();
            b1->wait_and_throw();
            uint64_t ta = 0, tb = 0;
            try {
                ta = b0->get_profiling_info<sycl::info::event_profiling::command_start>();
                tb = b1->get_profiling_info<sycl::info::event_profiling::command_end>();
            } catch (...) {
                ta = tb = 0;
            }
            if (tb > ta) video_dev_ms_ += static_cast<double>(tb - ta) * 1e-6;
        }
        loaded_->async_latch->throw_if_failed("video_vae");
    }

    int decode_audio(std::span<const float> audio_latent_norm, int latent_frames, std::span<float> out_stereo_48k, Ltx25E2eAudioTimings* timings) override {
        if (!loaded_) throw std::logic_error("LTX 2.5 aux backend: unloaded");
        Loaded& al = audio_loaded_ ? *audio_loaded_ : *loaded_;
        al.async_latch->throw_if_failed("audio_vae entry");
        Ltx25AudioVaeRunner& runner = audio();
        const int samples = runner.shape(latent_frames).high;
        // The runner takes an empty output as "not wanted".
        if (out_stereo_48k.size() != 2 * static_cast<size_t>(samples)) throw std::invalid_argument("LTX 2.5 aux backend: the audio output has the wrong size");
        Ltx25AudioTimings t;
        sycl::queue& q = al.queue;
        const bool prof_on = ltx25_dev_prof_enabled() && q.has_property<sycl::property::queue::enable_profiling>();
        std::optional<sycl::event> b0, b1;
        if (prof_on) b0 = q.ext_oneapi_submit_barrier();
        runner.forward(audio_latent_norm, latent_frames, {.waveform_48k = out_stereo_48k}, timings ? &t : nullptr);
        if (prof_on) {
            b1 = q.ext_oneapi_submit_barrier();
            b1->wait_and_throw();
            uint64_t ta = 0, tb = 0;
            try {
                ta = b0->get_profiling_info<sycl::info::event_profiling::command_start>();
                tb = b1->get_profiling_info<sycl::info::event_profiling::command_end>();
            } catch (...) {
                ta = tb = 0;
            }
            if (tb > ta) audio_dev_ms_ += static_cast<double>(tb - ta) * 1e-6;
        }
        al.async_latch->throw_if_failed("audio_vae");
        if (timings) *timings = {t.decoder_ms, t.vocoder_ms, t.bwe_ms};
        return samples;
    }

    // Video VAE and audio VAE fields are written by their own caller threads only and read after join.
    Ltx25E2eDevProf dev_prof_video_vae_snapshot() const override {
        Ltx25E2eDevProf out;
        out.enabled = ltx25_aux_dev_prof_on();
        out.video_vae_ms = video_dev_ms_;
        out.video_upload_ms = vae_stage_sums_.upload.load(std::memory_order_relaxed);
        out.video_context_ms = vae_stage_sums_.context.load(std::memory_order_relaxed);
        out.video_diffusion_ms = vae_stage_sums_.diffusion.load(std::memory_order_relaxed);
        out.video_download_ms = vae_stage_sums_.download.load(std::memory_order_relaxed);
        return out;
    }

    Ltx25E2eDevProf dev_prof_audio_vae_snapshot() const override {
        Ltx25E2eDevProf out;
        out.enabled = ltx25_aux_dev_prof_on();
        out.audio_vae_ms = audio_dev_ms_;
        return out;
    }

    void dev_prof_reset() override {
        // Runs on the generation caller thread before any video/audio decode threads start.
        video_dev_ms_ = 0.0;
        audio_dev_ms_ = 0.0;
        vae_stage_sums_.upload.store(0.0, std::memory_order_relaxed);
        vae_stage_sums_.context.store(0.0, std::memory_order_relaxed);
        vae_stage_sums_.diffusion.store(0.0, std::memory_order_relaxed);
        vae_stage_sums_.download.store(0.0, std::memory_order_relaxed);
    }

    void unload() override {
        if (!loaded_ && !audio_loaded_) return;
        const std::shared_ptr<AsyncErrorLatch> latch = loaded_ ? loaded_->async_latch : nullptr;
        const std::shared_ptr<AsyncErrorLatch> audio_latch = audio_loaded_ ? audio_loaded_->async_latch : nullptr;
        const uint64_t fail_before = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        audio_loaded_.reset();
        loaded_.reset();
        const uint64_t fail_after = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        if (latch) latch->throw_if_failed("aux unload");
        if (audio_latch) audio_latch->throw_if_failed("aux audio unload");
        if (fail_after != fail_before)
            throw std::runtime_error("LTX 2.5 aux backend: drain or device free failed during unload");
    }

    // What is on the card now.
    uint64_t device_bytes() const override {
        if (!loaded_ && !audio_loaded_) return 0;
        const auto bytes = [](const auto& runner) { return runner ? runner->device_bytes() : uint64_t{0}; };
        uint64_t total = loaded_ ? (bytes(loaded_->upscaler) + bytes(loaded_->video) + bytes(loaded_->audio)) : uint64_t{0};
        if (audio_loaded_) total += bytes(audio_loaded_->audio);
        return total;
    }

private:
    struct Loaded {
        explicit Loaded(const sycl::device& device)
            : async_latch(std::make_shared<AsyncErrorLatch>()),
              handler_(make_ltx25_async_handler(async_latch)),
              queue(sycl::context(device, handler_), device, handler_, ltx25_aux_queue_props()) {
            post_free.armed = true;
        }
        std::shared_ptr<AsyncErrorLatch> async_latch;
        sycl::async_handler handler_;
        sycl::queue queue;                              // destroyed last: it owns the context
        PostFreeDrain post_free;                        // runs after the runners have freed their memory
        std::unique_ptr<Ltx25UpscalerRunner> upscaler;
        std::unique_ptr<Ltx25VideoVaeHandle> video;
        std::unique_ptr<Ltx25AudioVaeRunner> audio;
    };

    // Returns the runner in `slot`, loading it first if needed.
    template <class Runner, class Make>
    Runner& load(std::unique_ptr<Runner> Loaded::*slot, Make&& make, Loaded* target = nullptr) {
        if (!loaded_) throw std::logic_error("LTX 2.5 aux backend: unloaded");
        Loaded& l = target ? *target : *loaded_;
        if (!(l.*slot)) {
            l.async_latch->throw_if_failed("aux load entry");
            if (sequential_) {
                const uint64_t fail_before = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
                l.upscaler.reset();
                l.video.reset();
                l.audio.reset();
                const uint64_t fail_after = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
                l.async_latch->throw_if_failed("aux sequential replace");
                if (fail_after != fail_before)
                    throw std::runtime_error("LTX 2.5 aux backend: drain or device free failed during sequential replacement");
            }
            l.*slot = make(l.queue);
            l.async_latch->throw_if_failed("aux load");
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
    Ltx25VideoVaeHandle& video() {
        return load(&Loaded::video, [&](const sycl::queue& q) { return make_ltx25_video_vae_handle(q, video_file_, grid_b_, reserve_); });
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
        }, audio_loaded_.get());
    }

    SingleSafetensorsFile upscaler_file_, video_file_, audio_file_;     // mapped, not read into memory; `sequential` reloads from them
    Ltx25VideoVaeStats stats_;                                          // on the host: normalizing works while the decoder is not loaded
    Ltx25E2eGrid grid_a_, grid_b_;
    int audio_frames_;
    uint64_t reserve_;
    bool sequential_;
    std::unique_ptr<Loaded> loaded_;
    std::unique_ptr<Loaded> audio_loaded_;
    detail::Ltx25VaeDevStageSums vae_stage_sums_;   // per-backend instance sums (reset per generation)
    double video_dev_ms_ = 0.0;
    double audio_dev_ms_ = 0.0;                     // strictly separate from video_dev_ms_ (overlapping threads)
};

} // namespace

std::unique_ptr<Ltx25AuxBackend> make_ltx25_aux_backend(const std::string& upscaler_path, const std::string& video_vae_path, const std::string& audio_vae_path,
                                                        const sycl::device& device, const Ltx25E2eGrid& stage_a_grid, const Ltx25E2eGrid& stage_b_grid,
                                                        int audio_latent_frames, uint64_t vram_reserve_bytes, bool sequential,
                                                        const sycl::device* audio_device) {
    if (stage_b_grid.frames != stage_a_grid.frames || stage_b_grid.height != 2 * int64_t{stage_a_grid.height} || stage_b_grid.width != 2 * int64_t{stage_a_grid.width})
        throw std::invalid_argument("LTX 2.5 aux backend: stage B must have the frames of stage A and twice its height and width");
    return std::make_unique<AuxBackend>(upscaler_path, video_vae_path, audio_vae_path, device, stage_a_grid, stage_b_grid, audio_latent_frames,
                                        vram_reserve_bytes, sequential, audio_device);
}

#endif

} // namespace b70::ltx25
