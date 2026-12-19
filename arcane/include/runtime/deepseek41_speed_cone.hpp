#pragma once
// Wave-21T host helpers. No graph, SYCL or device dependencies.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace b70::dsv41_speed_cone {

inline constexpr float kDsparkPMinSpeed = 0.30f;

// Resolve once at startup, including for later O mode 2. Default to top-5 on 6-slot packets
// (`deepseek41` kTopK=6) and top-6 on 8-slot packets; 0 keeps all `slots`.
inline int speed_topk(int requested = -1, int slots = 6) noexcept {
    const int cap = std::clamp(slots, 4, 8);
    if (requested < 0) {
        requested = (cap <= 6) ? 5 : 6;
        if (const char* s = std::getenv("B70_DSV41_SPEED_TOPK"); s && *s) {
            const char* end = s + std::char_traits<char>::length(s);
            int value;
            const auto result = std::from_chars(s, end, value);
            if (result.ec == std::errc{} && result.ptr == end && value >= 0) requested = value;
        }
    }
    return requested == 0 ? cap : std::clamp(requested, 4, cap);
}

// One router row, in selection order (bias affects ranking, so do not re-sort by weight).
// Pass the actual stride: EP6 selects six (`deepseek41` kTopK=6), an eight-slot packet can keep up to eight.
// The returned prefix is the live hit list. Leave valid IDs in the fixed-width packet and zero
// the discarded weights. Invalid rows return 0 without modifying the packet.
inline int prune_dsv41_speed_top6(const std::int32_t* ids, float* weights, int slots,
                                  int topk = -1, float speed_delta = 0.0f,
                                  int min_keep = 4, bool renormalize = true) noexcept {
    if (!ids || !weights || slots < 4 || slots > 8) return 0;
    double total = 0;
    for (int i = 0; i < slots; ++i) {
        if (ids[i] < 0 || ids[i] >= 384 || !std::isfinite(weights[i]) || weights[i] < 0) return 0;
        total += weights[i];
    }
    const int floor = std::clamp(min_keep, 4, slots);
    int keep = std::clamp(speed_topk(topk, slots), floor, slots);
    if (speed_delta > 0 && std::isfinite(speed_delta)) {
        const float cutoff = weights[0] - speed_delta;
        while (keep > floor && weights[keep - 1] < cutoff) --keep;
    }
    if (keep == slots) return keep;
    if (renormalize && total > 0) {
        // Preserve the router's original mass (normally 1.5), including non-unit test rows.
        double retained = 0;
        float peak = 0;
        for (int i = 0; i < keep; ++i) {
            retained += weights[i];
            peak = std::max(peak, weights[i]);
        }
        if (retained == 0) return 0;
        const double scale = total / retained;
        if (peak * scale > std::numeric_limits<float>::max()) return 0;
        for (int i = 0; i < keep; ++i) weights[i] = float(weights[i] * scale);
    }
    std::fill(weights + keep, weights + slots, 0.0f);
    return keep;
}

struct CausalConeChunk {
    int start, end;  // [start, end) relative to the uncached prefill
    int blocks;      // run [0, blocks)
};

inline int cone_ramp256_setting() noexcept {
    const char* s = std::getenv("B70_DSV41_CONE_RAMP256");
    return !s || !*s ? -1 : int(std::string_view(s) == "1");
}

// On cold offload the extra 256-row visits stream many of the same experts twice.
// Keep the resident schedule and honor explicit settings.
inline bool cone_ramp256_enabled(int setting = cone_ramp256_setting(), bool cold_row_cone = false) noexcept {
    return setting < 0 ? !cold_row_cone : setting != 0;
}

inline std::vector<CausalConeChunk> build_causal_cone_chunks(
        int total_tokens, int base_chunk = 512, bool ramp256 = cone_ramp256_enabled()) {
    std::vector<CausalConeChunk> chunks;
    if (total_tokens <= 0 || base_chunk <= 0) return chunks;
    constexpr int lookback = 127, layers = 40, required = 21;
    constexpr int cone = 1 + (layers - required + 1) * lookback;  // 2541
    // Start the narrow tail on the last 512 boundary at or before L - 2541.
    // Keep short prompts and explicit non-512 chunk sizes on their existing schedule.
    const int split = ramp256 && base_chunk == 512 && total_tokens > cone
        ? (total_tokens - cone) / 512 * 512 : total_tokens;
    for (int start = 0; start < total_tokens; ) {
        const int width = start < split ? base_chunk : 256;
        const int end = start + std::min(width, total_tokens - start);
        chunks.push_back({start, end, required});
        start = end;
    }

    // Wave-21S's ceil(rem / width) undercounts future chunks across the 512 -> 256 step.
    // Work backwards from the head chunk. For each block, start early enough to
    // refresh 127 ring rows before the next block needs exact full-chunk inputs.
    // Chunk zero already has exact incoming rings. Each chunk is assigned once.
    auto first = chunks.size() - 1;
    chunks[first].blocks = layers;
    for (int block = layers - 1; block >= required && first > 0; --block) {
        const int latest = chunks[first].start - lookback;
        do {
            chunks[--first].blocks = block + 1;
        } while (first > 0 && chunks[first].start > latest);
    }
    return chunks;
}

}  // namespace b70::dsv41_speed_cone
