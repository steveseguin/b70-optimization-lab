// models/ltx25_video_vae_tu.cpp — compiles the LTX 2.5 video VAE behind ltx25_video_vae_handle.hpp. Independent of every other
// model TU; not in the build scripts yet.
//
// Device kernels: 20 expected (19 user kernels + 1 SYCL helper; the limit is fewer than 30 per TU). Counted from the source and
// from the Wave-56B binary, which had 19 without Na3dXmx64.
//   xe2_video_ops.hpp    6   XmxGemm x4 (activation, layout), SpmdGemm x2 (layout)
//   ltx25_upscaler.hpp   5   Patch<uint16_t>, GroupStats, GroupJoin, GroupNormSilu, PixelShuffle: unused, but its launchers emit them
//   ltx25_video_vae.hpp  8   VaePreNorm, VaeQkv, Na3d<2>, Na3d<8>, Na3dXmx64, VaeSwiGlu, VaeShuffle, VaeStep
#include "ltx25_e2e.hpp"
#include "ltx25_video_vae.hpp"
#include "ltx25_video_vae_handle.hpp"

namespace b70::ltx25 {

#ifndef B70_SHARED_HOST_ONLY

namespace {

Ltx25LatentGrid latent_grid(const Ltx25E2eGrid& g) { return {g.frames, g.height, g.width}; }

class VideoVaeHandle final : public Ltx25VideoVaeHandle {
public:
    VideoVaeHandle(const sycl::queue& queue, const SingleSafetensorsFile& file, const Ltx25E2eGrid& limits, const Ltx25VideoVaeOptions& options)
        : runner_(queue, file, latent_grid(limits), options) {}

    void decode(std::span<const float> latent_unnorm, std::span<const float> x_t_noise, std::span<float> out_rgb, const Ltx25E2eGrid& grid,
                Ltx25E2eVideoTimings* timings) override {
        Ltx25VideoVaeTimings t;
        runner_.forward_with_noise(latent_unnorm, x_t_noise, out_rgb, latent_grid(grid), true, true, timings ? &t : nullptr);
        if (timings) *timings = {t.upload_ms, t.context_ms, t.diffusion_ms, t.download_ms};
    }
    uint64_t device_bytes() const override { return runner_.device_bytes(); }

private:
    Ltx25VideoVaeRunner runner_;
};

} // namespace

void Ltx25VideoVaeStats::un_normalize(std::span<const float> in, std::span<float> out) const { Ltx25LatentStats{mean, std}.un_normalize<uint16_t>(in, out); }
void Ltx25VideoVaeStats::normalize(std::span<const float> in, std::span<float> out) const { Ltx25LatentStats{mean, std}.normalize<uint16_t>(in, out); }

Ltx25VideoVaeStats read_ltx25_video_vae_stats(const SingleSafetensorsFile& file) {
    const Ltx25VideoVaeConfig config = ltx25_video_vae_config_from_metadata(file);
    (void)check_ltx25_video_vae_schema(file, config);
    Ltx25VideoVaeNet net(config);
    const uint64_t bytes = ltx25_video_vae_conditioning_bytes(config);
    std::vector<uint16_t> small(static_cast<size_t>(bytes / 2));
    detail::HostWriter host(small.data(), bytes);
    detail::load_vae_conditioning(file, net, host);
    Ltx25LatentStats s = detail::vae_stats(net);
    return {config.in_channels, std::move(s.mean), std::move(s.std)};
}

std::unique_ptr<Ltx25VideoVaeHandle> make_ltx25_video_vae_handle(const sycl::queue& queue, const SingleSafetensorsFile& file, const Ltx25E2eGrid& limits,
                                                                 uint64_t vram_reserve_bytes) {
    Ltx25VideoVaeOptions options;
    options.vram_reserve_bytes = vram_reserve_bytes;
    return std::make_unique<VideoVaeHandle>(queue, file, limits, options);
}

#endif

} // namespace b70::ltx25
