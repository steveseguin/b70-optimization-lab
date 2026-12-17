#pragma once
// Issue #499 (Wave-22R): Qwen4 wide-batch (slots > 1) K/V extents in 64-bit arithmetic.
// B70_WIDE_SLOT_CTX is honored up to the --ctx / checkpoint max_ctx (262144 native, 1M with YaRN).
// One wide K or V buffer holds wide_slots * slot_ctx rows; the shared kernels address row
// (slot * slot_ctx + pos) in size_t, so 8 slots * 1M rows * kv_dim > 2^31 elements is valid.
// Host-only: this header is also compiled by the g++ ASan/UBSan test.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace b70::qwen4_wide_ctx {

// Bytes (or elements) of `slots` contiguous slot contexts of `per_row` units each.
// Throws instead of wrapping; never multiplies in int.
inline size_t extent(int slots, int slot_ctx, size_t per_row) {
    if (slots <= 0 || slot_ctx <= 0 || per_row == 0)
        throw std::invalid_argument("Qwen4 wide KV extent needs slots, slot_ctx and row size > 0 (slots=" +
                                    std::to_string(slots) + ", slot_ctx=" + std::to_string(slot_ctx) + ")");
    const size_t rows = static_cast<size_t>(slots) * static_cast<size_t>(slot_ctx);  // < 2^62
    if (per_row > std::numeric_limits<size_t>::max() / rows)
        throw std::overflow_error("Qwen4 wide KV extent overflows size_t");
    return rows * per_row;
}

}  // namespace b70::qwen4_wide_ctx
