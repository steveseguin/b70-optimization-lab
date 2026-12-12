#pragma once
// Host contract shared by the CLI, reference sampler and device graphs.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace b70::sampler {

inline constexpr uint32_t kNoToken = 0xFFFFFFFFu;
// Propagate through the graph's rank-0 exception/abort handler before any
// signed conversion or legacy fallback to token zero.
struct JsonDeadEnd : std::runtime_error {
    JsonDeadEnd() : std::runtime_error("json_mask: no allowed token") {}
};
inline void check_masked_token(uint32_t token) {
    if (token == kNoToken) throw JsonDeadEnd();
}

inline void validate_sampler_extent(uint32_t rows, uint32_t stride, size_t element_bytes) {
    if (element_bytes && stride && size_t(rows) > std::numeric_limits<size_t>::max() / element_bytes / stride)
        throw std::overflow_error("sampler array byte size overflows size_t");
}

// ---------------------------------------------------------------- params
struct SamplingParams {
    float temperature = 0.0f;          // <= 0 -> greedy
    float top_p = 1.0f;                // (0, 1]
    int32_t top_k = 0;                 // <= 0 -> disabled
    float min_p = 0.0f;                // [0, 1)
    float repetition_penalty = 1.0f;   // > 0, 1 -> disabled
    int32_t repetition_last_n = 64;
    uint64_t seed = 0;
    const int32_t* banned_tokens = nullptr;  // optional, not owned
    int32_t n_banned = 0;

    bool is_greedy() const noexcept { return temperature <= 0.0f; }
    bool has_top_k() const noexcept { return top_k > 0; }
    bool has_top_p() const noexcept { return top_p < 1.0f; }
    bool has_min_p() const noexcept { return min_p > 0.0f; }
    bool has_rep() const noexcept { return repetition_penalty != 1.0f && repetition_last_n != 0; }
    bool has_post_filters() const noexcept {
        return has_top_k() || has_top_p() || has_min_p() || has_rep() || (banned_tokens && n_banned > 0);
    }
};

inline bool finite_f(float x) noexcept {
    return (std::bit_cast<uint32_t>(x) & 0x7F800000u) != 0x7F800000u;
}

// Returns empty string if valid, else a reason.
inline std::string validate_sampling_params(const SamplingParams& p) {
    if (!finite_f(p.temperature) || p.temperature < 0.0f) return "temperature must be finite and >= 0";
    if (p.temperature > 0.0f && !finite_f(1.0f / p.temperature)) return "temperature too small";
    if (!finite_f(p.top_p) || !(p.top_p > 0.0f) || p.top_p > 1.0f) return "top_p must be in (0, 1]";
    if (!finite_f(p.min_p) || p.min_p < 0.0f || !(p.min_p < 1.0f)) return "min_p must be in [0, 1)";
    if (!finite_f(p.repetition_penalty) || !(p.repetition_penalty > 0.0f)) return "repetition_penalty must be finite and > 0";
    if (p.repetition_last_n < -1) return "repetition_last_n must be >= -1";
    if (p.n_banned < 0 || (p.n_banned > 0 && !p.banned_tokens)) return "banned_tokens/n_banned inconsistent";
    return {};
}

// Borrowed row-major JSON masks, with stride measured in uint32_t words.
inline uint32_t mask_words(uint32_t mask_bits) noexcept { return mask_bits / 32u + (mask_bits % 32u != 0); }

struct AllowedMaskRows {
    std::span<const uint32_t> words;
    uint32_t stride = 0, bits = 0;

    void validate(uint32_t rows) const {
        validate_sampler_extent(rows, stride, sizeof(uint32_t));
        if (!rows || !bits || stride < mask_words(bits) || words.size() < size_t(rows) * stride)
            throw std::invalid_argument("invalid sampler mask rows");
    }
};

} // namespace b70::sampler
