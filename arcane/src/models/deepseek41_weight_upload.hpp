#pragma once
// Host staging for DeepSeek41 tensors stored as Q8_0 but consumed by FP32 kernels.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace b70::dsv41_weight_upload {
inline constexpr size_t kQ8Values = 32, kQ8StoredBytes = 34;
inline constexpr size_t kQ8FloatBytes = kQ8Values * sizeof(float);

constexpr size_t q8_input_capacity(size_t stage_bytes) noexcept {
    return stage_bytes / kQ8FloatBytes * kQ8StoredBytes;
}

// Expand in reverse block order to avoid overwriting unread packed bytes.
// Decode into a private row before writing: the first input and output blocks overlap.
template<class DecodeHalf>
void widen_q8_0_inplace(std::span<uint8_t> stage, size_t stored_bytes, DecodeHalf half) {
    if (stored_bytes % kQ8StoredBytes || stored_bytes > q8_input_capacity(stage.size()))
        throw std::invalid_argument("DeepSeek41: Q8_0 staging requires whole blocks and room for FP32");
    std::array<float, kQ8Values> row{};
    for (size_t i = stored_bytes / kQ8StoredBytes; i-- > 0;) {
        const uint8_t* raw = stage.data() + i * kQ8StoredBytes;
        const float d = half(raw);
        for (size_t j = 0; j < row.size(); ++j) {
            const unsigned q = raw[j + 2];
            row[j] = d * float(q < 128 ? int(q) : int(q) - 256);
        }
        std::memcpy(stage.data() + i * kQ8FloatBytes, row.data(), kQ8FloatBytes);
    }
}
} // namespace b70::dsv41_weight_upload
