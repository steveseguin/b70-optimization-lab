#pragma once
// Shared host-only GGUF header cursor and prefill chunk rule for host prefix caches. Pure host C++20: no SYCL,
// no environment reads, no mutable global state, no allocation.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace b70::hc_gguf {

// Bounds-checked forward reader. Every method returns false, and moves nothing, when the bytes are not there.
struct HeaderCursor {
    const uint8_t* data;
    size_t size;
    size_t pos;

    size_t remaining() const noexcept { return size - pos; }   // invariant: pos <= size

    template <class T>
    bool read(T& out) noexcept {
        if (sizeof(T) > remaining()) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    bool skip(uint64_t bytes) noexcept {
        if (bytes > static_cast<uint64_t>(remaining())) return false;
        pos += static_cast<size_t>(bytes);
        return true;
    }
    bool read_string(std::string_view& out) noexcept {
        const size_t start = pos;
        uint64_t len = 0;
        if (!read(len)) return false;
        const size_t text = pos;
        if (!skip(len)) {
            pos = start;
            return false;
        }
        out = std::string_view(reinterpret_cast<const char*>(data + text), static_cast<size_t>(len));
        return true;
    }
};

// Bytes of a fixed-size GGUF wire type; 0 for a string (8), an array (9) and unknown types.
constexpr size_t wire_scalar_size(uint32_t type) noexcept {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

// Rows of the next prefill chunk at `off`: up to eff_chunk, but never across `cut` (0: no cut).
[[nodiscard]] inline size_t next_prefill_chunk_len(size_t off, size_t n, size_t eff_chunk, size_t cut) noexcept {
    if (off >= n || eff_chunk == 0) return 0;
    size_t step = std::min(eff_chunk, n - off);
    if (cut > off && cut < off + step) step = cut - off;
    return step;
}

} // namespace b70::hc_gguf
