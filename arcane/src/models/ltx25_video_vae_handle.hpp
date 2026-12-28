#pragma once
// models/ltx25_video_vae_handle.hpp — what ltx25_upscaler_audio_tu.cpp needs of the LTX 2.5 video VAE, which is compiled in
// ltx25_video_vae_tu.cpp so that both stay below 30 device kernels. Internal to those two files. No SYCL, kernel or
// environment header: the types below are only named here, and both files see their definitions.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
namespace sycl {
inline namespace _V1 {
class queue;
}
} // namespace sycl
#endif

namespace b70::ltx25 {

class SingleSafetensorsFile;        // ltx25_loader.hpp
struct Ltx25E2eGrid;                // ltx25_e2e.hpp
struct Ltx25E2eVideoTimings;

// The latent statistics. They stay on the host, so they work while the decoder is not loaded. Both conversions round to BF16 at
// every step, as ComfyUI does; `out` may be `in`.
struct Ltx25VideoVaeStats {
    int in_channels = 0;
    std::vector<float> mean, std;

    void un_normalize(std::span<const float> in, std::span<float> out) const;
    void normalize(std::span<const float> in, std::span<float> out) const;
};

// Checks the file's schema and reads its statistics. Uses no card.
Ltx25VideoVaeStats read_ltx25_video_vae_stats(const SingleSafetensorsFile& file);

// A decoder loaded on one card. Destroying it frees its memory. Failures to drain or free are counted in
// g_ltx25_drain_or_free_failures, as for every other model.
class Ltx25VideoVaeHandle {
public:
    virtual ~Ltx25VideoVaeHandle() = default;
    // Decodes a whole clip: drops the leading frame and pads the trailing ones. Waits.
    virtual void decode(std::span<const float> latent_unnorm, std::span<const float> x_t_noise, std::span<float> out_rgb, const Ltx25E2eGrid& grid,
                        Ltx25E2eVideoTimings* timings) = 0;
    virtual uint64_t device_bytes() const = 0;
};

#ifndef B70_SHARED_HOST_ONLY
// Loads the decoder for latents up to `limits`. The queue must be in-order; the handle keeps a copy of it, not of the file.
std::unique_ptr<Ltx25VideoVaeHandle> make_ltx25_video_vae_handle(const sycl::queue& queue, const SingleSafetensorsFile& file, const Ltx25E2eGrid& limits,
                                                                 uint64_t vram_reserve_bytes);
#endif

} // namespace b70::ltx25
