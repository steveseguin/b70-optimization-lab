#pragma once
// models/ltx25_types.hpp — LTX 2.5 configs, schedules, shapes, card placement and CPU sampler helpers.
//
// Host-safe C++20: no SYCL, no environment reads, no I/O.
//
// Sources. "comfy" is ComfyUI 19e1058f4c445ef74047e77a23f9ca7684c1e4b6, the revision the lab's LTX lane ran; its files
// match the SHA-256 pins in experiments/ltx25-b70/data/compiler-runtime-prepared-03-manifest.json.
//   - Gemma-4 12B shape: comfy/text_encoders/gemma4.py Gemma4_12B_Config, and the tensor inventory in
//     experiments/ltx25-b70/data/encoder-screen-01/encoder-screen-01-r01-control-boat-placement.json
//   - Sigmas, geometry: experiments/ltx25-b70/recovery/20261010-continuation137-stream/stream_contract.py
//   - Component bytes: experiments/ltx25-b70/notes/2026-10-10-continuation123-residency-analysis.md

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::ltx25 {

// ---------------------------------------------------------------------------------------------------------------------
// BF16 (round to nearest even, as torch). Usable in device code.
// ---------------------------------------------------------------------------------------------------------------------
constexpr float bf16_to_f32(uint16_t v) { return std::bit_cast<float>(static_cast<uint32_t>(v) << 16); }

constexpr uint16_t f32_to_bf16(float v) {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

constexpr float round_bf16(float v) { return bf16_to_f32(f32_to_bf16(v)); }

// ---------------------------------------------------------------------------------------------------------------------
// Checked arithmetic. Everything that sizes an allocation or a placement goes through these; they throw, never wrap.
// ---------------------------------------------------------------------------------------------------------------------
namespace detail {
inline uint64_t checked_mul(uint64_t a, uint64_t b) {
    uint64_t r = 0;
    if (__builtin_mul_overflow(a, b, &r)) throw std::overflow_error("LTX 2.5: size multiplication overflows");
    return r;
}
inline uint64_t checked_add(uint64_t a, uint64_t b) {
    uint64_t r = 0;
    if (__builtin_add_overflow(a, b, &r)) throw std::overflow_error("LTX 2.5: size addition overflows");
    return r;
}
template <class... T>
uint64_t checked_sum(uint64_t first, T... rest) {
    ((first = checked_add(first, rest)), ...);
    return first;
}
inline uint64_t to_u64(int v) {
    if (v < 0) throw std::invalid_argument("LTX 2.5: negative size");
    return static_cast<uint64_t>(v);
}
// a * b of two ints, for dimensions the kernels take as int.
inline int checked_int_mul(int a, int b) {
    int r = 0;
    if (__builtin_mul_overflow(a, b, &r)) throw std::overflow_error("LTX 2.5: dimension does not fit in an int");
    return r;
}
} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Configs
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25GemmaConfig {
    int vocab_size = 262144;
    int hidden_size = 3840;
    int ff_size = 15360;
    int n_layers = 48;
    int n_heads = 16;
    int n_kv_heads_swa = 8;
    int n_kv_heads_global = 1;          // global layers have no v_proj: V is the raw K projection
    int head_dim_swa = 256;
    int head_dim_global = 512;
    int sliding_window = 1024;
    int global_every = 6;               // layers 5, 11, ..., 47 are global
    float rope_theta_swa = 10000.0f;
    float rope_theta_global = 1000000.0f;
    float partial_rotary_global = 0.25f;
    float rms_eps = 1e-6f;
    int pad_token = 0;
    int bos_token = 2;
    int min_seq_len = 1024;             // shorter prompts are left-padded to this length
    int video_dim = 4096;
    int audio_dim = 2048;
    float proj_eps = 1e-6f;

    bool is_global(int layer) const { return (static_cast<int64_t>(layer) + 1) % global_every == 0; }
    int head_dim(int layer) const { return is_global(layer) ? head_dim_global : head_dim_swa; }
    int kv_heads(int layer) const { return is_global(layer) ? n_kv_heads_global : n_kv_heads_swa; }
    int q_dim(int layer) const { return detail::checked_int_mul(n_heads, head_dim(layer)); }
    int kv_dim(int layer) const { return detail::checked_int_mul(kv_heads(layer), head_dim(layer)); }
    // Pairs that rotate; the rest of a global head has inverse frequency 0.
    int rope_pairs(int layer) const { return is_global(layer) ? global_rope_pairs() : head_dim_swa / 2; }
    float rope_theta(int layer) const { return is_global(layer) ? rope_theta_global : rope_theta_swa; }
    int n_states() const {
        if (n_layers == std::numeric_limits<int>::max()) throw std::overflow_error("LTX 2.5: too many layers");
        return n_layers + 1;
    }
    int proj_in_dim() const { return detail::checked_int_mul(hidden_size, n_states()); }
    float embed_scale() const { return static_cast<float>(std::sqrt(static_cast<double>(hidden_size))); }

    void validate() const {
        const auto positive = [](int v, const char* what) {
            if (v <= 0) throw std::invalid_argument(std::string("Ltx25GemmaConfig: ") + what + " must be positive");
        };
        positive(vocab_size, "vocab_size");
        positive(hidden_size, "hidden_size");
        positive(ff_size, "ff_size");
        positive(n_layers, "n_layers");
        positive(n_heads, "n_heads");
        positive(n_kv_heads_swa, "n_kv_heads_swa");
        positive(n_kv_heads_global, "n_kv_heads_global");
        positive(head_dim_swa, "head_dim_swa");
        positive(head_dim_global, "head_dim_global");
        positive(sliding_window, "sliding_window");
        positive(global_every, "global_every");
        positive(min_seq_len, "min_seq_len");
        positive(video_dim, "video_dim");
        positive(audio_dim, "audio_dim");
        if (n_heads % n_kv_heads_swa != 0 || n_heads % n_kv_heads_global != 0)
            throw std::invalid_argument("Ltx25GemmaConfig: n_heads must be a multiple of the K/V head counts");
        if (head_dim_swa % 2 != 0 || head_dim_global % 2 != 0)
            throw std::invalid_argument("Ltx25GemmaConfig: head dims must be even");
        if (!(partial_rotary_global > 0.0f && partial_rotary_global <= 1.0f))
            throw std::invalid_argument("Ltx25GemmaConfig: partial_rotary_global must be in (0, 1]");
        for (const float v : {rope_theta_swa, rope_theta_global, rms_eps, proj_eps})
            if (!std::isfinite(v)) throw std::invalid_argument("Ltx25GemmaConfig: RoPE theta and epsilons must be finite");
        if (!(rope_theta_swa > 1.0f && rope_theta_global > 1.0f && rms_eps > 0.0f && proj_eps > 0.0f))
            throw std::invalid_argument("Ltx25GemmaConfig: invalid RoPE theta or epsilon");
        if (pad_token < 0 || pad_token >= vocab_size || bos_token < 0 || bos_token >= vocab_size ||
            pad_token == bos_token)
            throw std::invalid_argument("Ltx25GemmaConfig: invalid pad or BOS token");
        // Widened: none of these products may leave the int range the accessors return.
        const auto fits = [](int64_t a, int64_t b, const char* what) {
            if (a * b > std::numeric_limits<int>::max())
                throw std::invalid_argument(std::string("Ltx25GemmaConfig: ") + what + " is too wide");
        };
        fits(n_heads, head_dim_swa, "sliding Q projection");
        fits(n_heads, head_dim_global, "global Q projection");      // K/V have no more heads than Q
        fits(hidden_size, static_cast<int64_t>(n_layers) + 1, "projection input");
        (void)global_rope_pairs();
    }

    // BF16 weight bytes, layer_scalar included. All of them throw std::overflow_error instead of wrapping.
    uint64_t layer_bytes(int layer) const {
        using namespace detail;
        const uint64_t d = to_u64(hidden_size), hd = to_u64(head_dim(layer));
        const uint64_t kv = checked_mul(to_u64(kv_dim(layer)), is_global(layer) ? 1 : 2);
        const uint64_t attention = checked_mul(d, checked_add(checked_mul(2, to_u64(q_dim(layer))), kv));
        const uint64_t mlp = checked_mul(checked_mul(3, d), to_u64(ff_size));
        return checked_mul(2, checked_sum(attention, mlp, checked_mul(4, d), checked_mul(2, hd), uint64_t{1}));
    }
    uint64_t layer_range_bytes(int first, int end) const {
        uint64_t total = 0;
        for (int l = first; l < end; ++l) total = detail::checked_add(total, layer_bytes(l));
        return total;
    }
    uint64_t projection_bytes() const {
        using namespace detail;
        return checked_mul(checked_mul(2, checked_add(to_u64(proj_in_dim()), 1)),
                           checked_add(to_u64(video_dim), to_u64(audio_dim)));
    }
    uint64_t embedding_bytes() const {
        return detail::checked_mul(detail::checked_mul(2, detail::to_u64(vocab_size)), detail::to_u64(hidden_size));
    }
    uint64_t final_norm_bytes() const { return detail::checked_mul(2, detail::to_u64(hidden_size)); }
    uint64_t non_layer_bytes() const {
        return detail::checked_sum(embedding_bytes(), projection_bytes(), final_norm_bytes());
    }

private:
    int global_rope_pairs() const {
        const float rotating = partial_rotary_global * static_cast<float>(head_dim_global);
        // float(INT_MAX) is 2^31, which does not convert back.
        if (!(rotating >= 0.0f && rotating < 0x1p31f))
            throw std::invalid_argument("Ltx25GemmaConfig: rotating head dimension is out of range");
        return std::min(static_cast<int>(rotating), head_dim_global) / 2;
    }
};

struct Ltx25DitConfig {
    int n_blocks = 48;
    int video_latent_channels = 128;
    int audio_latent_channels = 8;
    int audio_latent_bins = 16;
    int video_context_dim = 4096;
    int audio_context_dim = 2048;
    int connector_layers = 8;
    int connector_registers = 128;
    int context_tokens = 1024;          // the connectors pad the text context to this length
    uint64_t block_bytes = 773349760;   // resident BF16 (the file stores six F32 scale tables per block)
    uint64_t non_block_bytes = 4887262720;
    uint64_t upscaler_bytes = 995735808;
    uint64_t video_vae_bytes = 637873794 + 834267488 + 512;
    uint64_t audio_vae_bytes = 106496804 + 258170064;
};

inline constexpr std::array<float, 9> SIGMAS_A = {1.0f,   0.99375f,  0.9875f, 0.98125f, 0.975f,
                                                  0.909375f, 0.725f, 0.421875f, 0.0f};
inline constexpr std::array<float, 4> SIGMAS_B = {0.85f, 0.7250f, 0.4219f, 0.0f};

// The certified lane samples both stages with euler_ancestral (eta 1), not plain Euler.
enum class Ltx25Sampler { Euler, EulerAncestral };

struct Ltx25ScheduleConfig {
    std::vector<float> sigmas_a{SIGMAS_A.begin(), SIGMAS_A.end()};
    std::vector<float> sigmas_b{SIGMAS_B.begin(), SIGMAS_B.end()};
    Ltx25Sampler sampler = Ltx25Sampler::EulerAncestral;
    float eta = 1.0f;
    float s_noise = 1.0f;
    float cfg_video = 1.0f;
    float cfg_audio = 1.0f;
    double fps = 24.0;

    void validate() const {
        for (const auto* s : {&sigmas_a, &sigmas_b}) {
            if (s->size() < 2) throw std::invalid_argument("Ltx25ScheduleConfig: a schedule needs two sigmas");
            if (!(s->front() > 0.0f && s->front() <= 1.0f) || s->back() != 0.0f)
                throw std::invalid_argument("Ltx25ScheduleConfig: sigmas must start in (0, 1] and end at 0");
            for (size_t i = 1; i < s->size(); ++i)
                if (!((*s)[i] < (*s)[i - 1]))
                    throw std::invalid_argument("Ltx25ScheduleConfig: sigmas must strictly decrease");
        }
        if (!(std::isfinite(fps) && fps > 0.0)) throw std::invalid_argument("Ltx25ScheduleConfig: invalid fps");
        if (!(eta >= 0.0f && eta <= 1.0f && std::isfinite(s_noise) && s_noise >= 0.0f))
            throw std::invalid_argument("Ltx25ScheduleConfig: invalid eta or s_noise");
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kLtx25MaxFrames = 1 << 16;
inline constexpr int kLtx25MaxPixels = 1 << 14;     // per side

inline int temporal_latents(int frames) {
    if (frames < 1 || frames > kLtx25MaxFrames || (frames - 1) % 8 != 0)
        throw std::invalid_argument("LTX 2.5: frames must be 8n + 1, got " + std::to_string(frames));
    return (frames - 1) / 8 + 1;
}

namespace detail {
inline int64_t video_tokens(int frames, int height, int width, int cell) {
    const int64_t t = temporal_latents(frames);
    for (const int side : {height, width})
        // Stage B is exactly twice stage A, so both stages need multiples of 64.
        if (side <= 0 || side > kLtx25MaxPixels || side % 64 != 0)
            throw std::invalid_argument("LTX 2.5: height and width must be positive multiples of 64, got " +
                                        std::to_string(height) + "x" + std::to_string(width));
    return t * (height / cell) * (width / cell);
}
} // namespace detail

// height and width are the final output size for both stages.
inline int64_t stage_a_tokens(int frames, int height, int width) {
    return detail::video_tokens(frames, height, width, 64);
}
inline int64_t stage_b_tokens(int frames, int height, int width) {
    return detail::video_tokens(frames, height, width, 32);
}

// round(frames / fps * 25) with ties to even, as Python's round() in audio_vae.num_of_latents_from_frames.
inline int audio_tokens(int frames, double fps = 24.0) {
    (void)temporal_latents(frames);
    if (!(std::isfinite(fps) && fps > 0.0)) throw std::invalid_argument("LTX 2.5: fps must be positive");
    const double x = static_cast<double>(frames) / fps * 25.0;
    if (!(x < static_cast<double>(1 << 21))) throw std::invalid_argument("LTX 2.5: audio is too long");
    const double lo = std::floor(x), frac = x - lo;
    const int base = static_cast<int>(lo);
    const int n = frac > 0.5 || (frac == 0.5 && base % 2 != 0) ? base + 1 : base;
    if (n < 1) throw std::invalid_argument("LTX 2.5: the clip is too short for one audio latent");
    return n;
}

// 48 kHz samples per channel decoded from n_audio latents.
inline int64_t audio_waveform_samples(int n_audio) {
    if (n_audio < 1) throw std::invalid_argument("LTX 2.5: audio latent count must be positive");
    return ((static_cast<int64_t>(n_audio) - 1) * 4 + 1) * 480;
}

// ---------------------------------------------------------------------------------------------------------------------
// Card placement
// ---------------------------------------------------------------------------------------------------------------------
struct Ltx25CardPlan {
    int dit_first = 0, dit_end = 0;         // [first, end)
    int gemma_first = 0, gemma_end = 0;
    bool dit_non_block = false;
    bool gemma_non_layer = false;           // embedding, final norm, both projections
    bool upscaler = false;
    bool video_vae = false;
    bool audio_vae = false;
    uint64_t weight_bytes = 0;
};

struct Ltx25PlacementPlan {
    std::vector<Ltx25CardPlan> cards;
    uint64_t runtime_reserve_bytes = 0;     // required on every card on top of weight_bytes
};

// Workspace reserve per card. A planning allowance, not a measured peak.
inline constexpr uint64_t kLtx25DefaultRuntimeReserve = uint64_t{2} << 30;

// Throws std::invalid_argument for an unsupported card count or config, std::runtime_error when any card is too small,
// and std::overflow_error (a runtime_error) when the byte counts do not fit in 64 bits.
inline Ltx25PlacementPlan plan_ltx25_placement(int num_cards, std::span<const uint64_t> usable_bytes,
                                               uint64_t runtime_reserve = kLtx25DefaultRuntimeReserve,
                                               const Ltx25GemmaConfig& gemma = {}, const Ltx25DitConfig& dit = {}) {
    if (num_cards != 4 && num_cards != 6)
        throw std::invalid_argument("LTX 2.5 placement supports 4 or 6 cards, got " + std::to_string(num_cards));
    if (usable_bytes.size() != static_cast<size_t>(num_cards))
        throw std::invalid_argument("LTX 2.5 placement needs one usable byte count per card");
    gemma.validate();
    if (gemma.n_layers != 48 || dit.n_blocks != 48)
        throw std::invalid_argument("LTX 2.5 placement is defined for 48 DiT blocks and 48 Gemma layers");

    Ltx25PlacementPlan plan;
    plan.runtime_reserve_bytes = runtime_reserve;
    plan.cards.resize(static_cast<size_t>(num_cards));
    auto& c = plan.cards;
    c[0].dit_non_block = true;
    if (num_cards == 4) {
        c[0].dit_end = 20;
        c[0].upscaler = true;
        c[1].dit_first = 20;
        c[1].dit_end = 48;
        c[2].gemma_non_layer = true;
        c[2].gemma_end = 36;
        c[3].gemma_first = 36;
        c[3].gemma_end = 48;
        c[3].video_vae = c[3].audio_vae = true;
    } else {
        constexpr std::array<int, 5> split = {0, 10, 23, 36, 48};
        for (size_t i = 0; i < 4; ++i) {
            c[i].dit_first = split[i];
            c[i].dit_end = split[i + 1];
        }
        c[4].gemma_non_layer = true;
        c[4].gemma_end = 48;
        c[5].upscaler = c[5].video_vae = c[5].audio_vae = true;
    }

    for (size_t i = 0; i < c.size(); ++i) {
        auto& p = c[i];
        const auto place = [&](uint64_t bytes) { p.weight_bytes = detail::checked_add(p.weight_bytes, bytes); };
        place(detail::checked_mul(detail::to_u64(p.dit_end - p.dit_first), dit.block_bytes));
        place(gemma.layer_range_bytes(p.gemma_first, p.gemma_end));
        if (p.dit_non_block) place(dit.non_block_bytes);
        if (p.gemma_non_layer) place(gemma.non_layer_bytes());
        if (p.upscaler) place(dit.upscaler_bytes);
        if (p.video_vae) place(dit.video_vae_bytes);
        if (p.audio_vae) place(dit.audio_vae_bytes);
        if (usable_bytes[i] < runtime_reserve || usable_bytes[i] - runtime_reserve < p.weight_bytes)
            throw std::runtime_error("LTX 2.5 placement: card " + std::to_string(i) + " has " +
                                     std::to_string(usable_bytes[i]) + " usable bytes but needs " +
                                     std::to_string(p.weight_bytes) + " for weights plus a " +
                                     std::to_string(runtime_reserve) + " reserve");
    }
    return plan;
}

inline Ltx25PlacementPlan plan_ltx25_placement(int num_cards, uint64_t per_card_usable_bytes,
                                               uint64_t runtime_reserve = kLtx25DefaultRuntimeReserve) {
    const std::vector<uint64_t> usable(num_cards == 4 || num_cards == 6 ? static_cast<size_t>(num_cards) : 0,
                                       per_card_usable_bytes);
    return plan_ltx25_placement(num_cards, usable, runtime_reserve);
}

// ---------------------------------------------------------------------------------------------------------------------
// Sampler steps (FP32 on the CPU, the operation order of comfy/k_diffusion/sampling.py sample_euler_ancestral_RF)
// ---------------------------------------------------------------------------------------------------------------------
namespace detail {
inline void check_step(size_t x, size_t denoised, float sigma, float sigma_next) {
    if (x != denoised) throw std::invalid_argument("LTX 2.5 step: latent sizes differ");
    if (!(sigma > 0.0f && sigma <= 1.0f && sigma_next >= 0.0f && sigma_next < sigma))
        throw std::invalid_argument("LTX 2.5 step: need 0 <= sigma_next < sigma <= 1");
}
} // namespace detail

// x <- (sigma_next / sigma) x + (1 - sigma_next / sigma) denoised
inline void euler_step(std::span<float> x, std::span<const float> denoised, float sigma, float sigma_next) {
    detail::check_step(x.size(), denoised.size(), sigma, sigma_next);
    const float r = sigma_next / sigma, one_minus_r = 1.0f - r;
    for (size_t i = 0; i < x.size(); ++i) x[i] = sigma_next == 0.0f ? denoised[i] : r * x[i] + one_minus_r * denoised[i];
}

// eta = 0 is euler_step. noise is standard normal and unused (may be empty) when eta = 0 or sigma_next = 0.
inline void euler_ancestral_step(std::span<float> x, std::span<const float> denoised, std::span<const float> noise,
                                 float sigma, float sigma_next, float eta = 1.0f, float s_noise = 1.0f) {
    detail::check_step(x.size(), denoised.size(), sigma, sigma_next);
    if (!(eta >= 0.0f && eta <= 1.0f)) throw std::invalid_argument("LTX 2.5 step: eta must be in [0, 1]");
    if (!(std::isfinite(s_noise) && s_noise >= 0.0f))
        throw std::invalid_argument("LTX 2.5 step: s_noise must be finite and non-negative");
    if (eta == 0.0f || sigma_next == 0.0f) return euler_step(x, denoised, sigma, sigma_next);
    if (noise.size() != x.size()) throw std::invalid_argument("LTX 2.5 step: noise size differs");
    const float sigma_down = sigma_next * (1.0f + (sigma_next / sigma - 1.0f) * eta);
    const float alpha_next = 1.0f - sigma_next, alpha_down = 1.0f - sigma_down;
    // The radicand is >= 0 in exact arithmetic; for a tiny eta it can round to about -2^-24.
    const float renoise =
        std::sqrt(std::max(0.0f, sigma_next * sigma_next - sigma_down * sigma_down * (alpha_next * alpha_next) /
                                                               (alpha_down * alpha_down)));
    const float r = sigma_down / sigma, one_minus_r = 1.0f - r, a = alpha_next / alpha_down;
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = a * (r * x[i] + one_minus_r * denoised[i]) + noise[i] * s_noise * renoise;
}

// Latent anchor: out <- out * mask + anchor * (1 - mask), one denoise-mask value per temporal slot (comfy/samplers.py
// KSamplerX0Inpaint with the [1, 1, T, 1, 1] noise mask). A pinned slot has mask = 1 - strength.
// Layout is [channels][slots][slot_elems]; slot_elems = latent height * width.
inline void blend_anchor(std::span<float> out, std::span<const float> anchor, std::span<const float> slot_mask,
                         size_t channels, size_t slot_elems) {
    const size_t slots = slot_mask.size();
    if (channels == 0 || slot_elems == 0 || slots == 0 || out.size() != anchor.size() ||
        out.size() % channels != 0 || out.size() / channels % slot_elems != 0 ||
        out.size() / channels / slot_elems != slots)
        throw std::invalid_argument("blend_anchor: shapes differ");
    for (const float m : slot_mask)
        if (!(m >= 0.0f && m <= 1.0f)) throw std::invalid_argument("blend_anchor: mask values must be in [0, 1]");
    size_t i = 0;
    for (size_t c = 0; c < channels; ++c)
        for (size_t t = 0; t < slots; ++t) {
            const float m = slot_mask[t], keep = 1.0f - m;
            for (size_t e = 0; e < slot_elems; ++e, ++i) out[i] = out[i] * m + anchor[i] * keep;
        }
}

} // namespace b70::ltx25
