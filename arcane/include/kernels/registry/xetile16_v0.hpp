// SPDX-License-Identifier: MIT-0 OR Apache-2.0
#pragma once
// @status: stable (Pilot #2 graduated for muse_glimmer/qwen4; shared by qwen35/deepseek41 via xe2_iq{3,12}_moe_dpas_m8.hpp; nemochonk MXFP4 extension in qualification; see docs/intel-xe-kernel-blueprint.md §7–§8)
//
// Pure-CPU C++20 descriptor & bijective 16x256 tile-permutation registry for Intel Xe2 (BMG-G31).
// Isolation contract (G1):
//   - Standard C++20 headers ONLY (zero gguf.hpp, platform.hpp, device.hpp, SYCL, model includes).
//   - Zero getenv() / env_*() reads (direct or transitive).
//   - Zero mutable namespace-scope globals.
//   - Zero extra resident weight VRAM beyond declared tile bytes (bijective halfword permutation).
//
// Tail policy: fail-closed rejection unless N > 0 && N % 16 == 0 && K > 0 && K % 256 == 0 && K <= (1 << 20).
// Unknown quant types return 0 / false / empty vector (no silent fallback to another quant format).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace b70::kernels::registry::xetile16_v0 {

// Mirror of GGML numeric type IDs kept header-local so registry never pulls gguf.hpp -> platform.hpp (getenv).
// Callers static_assert each kGgml* constant equals b70::GGML_*.
inline constexpr uint32_t kGgmlQ2K    = 10;
inline constexpr uint32_t kGgmlQ3K    = 11;
inline constexpr uint32_t kGgmlQ4K    = 12;
inline constexpr uint32_t kGgmlIq2Xxs = 16;
inline constexpr uint32_t kGgmlIq2Xs  = 17;
inline constexpr uint32_t kGgmlIq3Xxs = 18;
inline constexpr uint32_t kGgmlIq1S   = 19;
inline constexpr uint32_t kGgmlIq3S   = 21;
inline constexpr uint32_t kGgmlIq2S   = 22;
inline constexpr uint32_t kGgmlIq4Xs  = 23;
inline constexpr uint32_t kGgmlIq1M   = 29;
inline constexpr uint32_t kGgmlQ20    = 42;
inline constexpr uint32_t kGgmlMxfp4  = 39;

inline constexpr int kTileRows   = 16;
inline constexpr int kTileCols   = 256;
inline constexpr int kMaxK       = 1 << 20;
inline constexpr size_t kMaxBlockHw = 72;
inline constexpr size_t kInvalidField = ~size_t{0};

inline constexpr bool supported_type(uint32_t t) noexcept {
    switch (t) {
        case kGgmlQ2K:
        case kGgmlQ3K:
        case kGgmlQ4K:
        case kGgmlIq2Xxs:
        case kGgmlIq2Xs:
        case kGgmlIq3Xxs:
        case kGgmlIq1S:
        case kGgmlIq3S:
        case kGgmlIq2S:
        case kGgmlIq4Xs:
        case kGgmlIq1M:
        case kGgmlQ20:
        case kGgmlMxfp4:
            return true;
        default:
            return false;
    }
}

// Bytes per 256 columns of one row (Q2_0 groups four 18-byte blocks = 72 bytes).
inline constexpr size_t block_bytes_per_256(uint32_t t) noexcept {
    switch (t) {
        case kGgmlQ2K:    return 84;
        case kGgmlQ3K:    return 110;
        case kGgmlQ4K:    return 144;
        case kGgmlIq2Xxs: return 66;
        case kGgmlIq2Xs:  return 74;
        case kGgmlIq3Xxs: return 98;
        case kGgmlIq1S:   return 50;
        case kGgmlIq3S:   return 110;
        case kGgmlIq2S:   return 82;
        case kGgmlIq4Xs:  return 136;
        case kGgmlIq1M:   return 56;
        case kGgmlQ20:    return 72;
        case kGgmlMxfp4:  return 136;
        default:          return 0;
    }
}

inline constexpr size_t block_hw(uint32_t t) noexcept {
    return block_bytes_per_256(t) / 2;
}

inline constexpr size_t tile_dw(uint32_t t) noexcept {
    return block_hw(t) * 8;
}

inline constexpr size_t dword_fields(uint32_t t) noexcept {
    switch (t) {
        case kGgmlQ4K:    return 36;
        case kGgmlQ3K:    return 27;
        case kGgmlQ2K:    return 21;
        case kGgmlIq3S:   return 27;
        case kGgmlIq3Xxs: return 24;
        case kGgmlIq2S:   return 20;
        case kGgmlIq2Xs:  return 18;
        case kGgmlIq2Xxs:
        case kGgmlQ20:    return 16;
        case kGgmlIq1M:   return 14;
        case kGgmlMxfp4:  return 34;
        case kGgmlIq1S:   return 12;
        case kGgmlIq4Xs:  return 33;
        default:          return 0;
    }
}

// First halfword within the 256-column row slice of dword field d.
// Returns kInvalidField for unsupported types or out-of-range d.
inline constexpr size_t raw_field(uint32_t t, size_t d) noexcept {
    if (!supported_type(t) || d >= dword_fields(t)) return kInvalidField;
    switch (t) {
        case kGgmlQ4K:
            return d < 32 ? 8 + 2 * d : d < 35 ? 2 + 2 * (d - 32) : 0;
        case kGgmlQ3K:
            return d < 16 ? 16 + 2 * d : d < 24 ? 2 * (d - 16) : 48 + 2 * (d - 24);
        case kGgmlQ2K:
            return d < 16 ? 8 + 2 * d : d < 20 ? 2 * (d - 16) : 40;
        case kGgmlIq3S:
            return d < 16 ? 1 + 2 * d : d < 24 ? 37 + 2 * (d - 16) : d < 26 ? 33 + 2 * (d - 24) : 53;
        case kGgmlIq3Xxs:
        case kGgmlIq2S:
        case kGgmlIq2Xs:
        case kGgmlIq1S:
            return 1 + 2 * d;
        case kGgmlIq2Xxs:
            return d < 8 ? 1 + 4 * d : 3 + 4 * (d - 8);
        case kGgmlIq1M:
        case kGgmlMxfp4:
            return 2 * d;
        case kGgmlQ20:
            return d / 4 * 9 + 1 + 2 * (d % 4);
        case kGgmlIq4Xs:
            return d < 32 ? 4 + 2 * d : 2;
        default:
            return kInvalidField;
    }
}

struct RawPos {
    size_t row;
    size_t field;
};

inline constexpr RawPos kInvalidRawPos{kInvalidField, kInvalidField};
inline constexpr bool valid_raw_pos(RawPos p) noexcept {
    return p.row != kInvalidField && p.field != kInvalidField;
}

// Source (row, halfword_field) inside the 16x256 raw band for tile halfword index i.
// Returns kInvalidRawPos for unsupported types or i >= 16 * block_hw(t).
// IMPORTANT: IQ3_S and Q3_K share block_hw=55 and dword_fields=27, but IQ3_S places its
// trailing halfword d at field=0 while Q3_K places d at field=54 (block_hw - 1).
inline constexpr RawPos raw_pos(uint32_t t, size_t i) noexcept {
    if (!supported_type(t)) return kInvalidRawPos;
    const size_t bhw = block_hw(t);
    if (i >= static_cast<size_t>(kTileRows) * bhw) return kInvalidRawPos;
    const size_t dws = dword_fields(t) * 32;
    if (i < dws) {
        const size_t rf = raw_field(t, i / 32);
        if (rf == kInvalidField) return kInvalidRawPos;
        return {(i % 32) / 2, rf + (i & 1)};
    }
    if (t == kGgmlQ3K) {
        return {(i - dws) % 16, bhw - 1};
    }
    if (t == kGgmlQ20) {
        return {(i - dws) % 16, ((i - dws) / 16) * 9};
    }
    return {(i - dws) % 16, (i - dws) / 16};
}

inline constexpr bool bijective(uint32_t t) noexcept {
    const size_t bhw = block_hw(t);
    if (!supported_type(t) || bhw == 0 || bhw > kMaxBlockHw) return false;
    std::array<bool, static_cast<size_t>(kTileRows) * kMaxBlockHw> seen{};
    const size_t n = static_cast<size_t>(kTileRows) * bhw;
    for (size_t i = 0; i < n; ++i) {
        const RawPos p = raw_pos(t, i);
        if (p.row >= static_cast<size_t>(kTileRows) || p.field >= bhw) return false;
        const size_t idx = p.row * bhw + p.field;
        if (seen[idx]) return false;
        seen[idx] = true;
    }
    return true;
}

static_assert(bijective(kGgmlQ2K) && bijective(kGgmlQ3K) && bijective(kGgmlQ4K));
static_assert(bijective(kGgmlIq3S) && bijective(kGgmlIq3Xxs) && bijective(kGgmlIq2S) && bijective(kGgmlIq4Xs));
static_assert(bijective(kGgmlIq2Xs) && bijective(kGgmlIq2Xxs) && bijective(kGgmlQ20) && bijective(kGgmlIq1M) && bijective(kGgmlIq1S));
static_assert(tile_dw(kGgmlQ3K) == 440 && tile_dw(kGgmlQ2K) == 336 && tile_dw(kGgmlQ4K) == 576);
static_assert(bijective(kGgmlMxfp4) && tile_dw(kGgmlMxfp4) == 544);
static_assert(!supported_type(0) && block_hw(0) == 0 && dword_fields(0) == 0 && !bijective(0) &&
              raw_field(0, 0) == kInvalidField && !valid_raw_pos(raw_pos(0, 0)));

inline constexpr bool valid_shape(uint32_t t, int N, int K) noexcept {
    return supported_type(t) && N > 0 && N % kTileRows == 0 && K > 0 && K % kTileCols == 0 && K <= kMaxK;
}

// Minimum caller-provided uint16_t scratch elements required for convert_cpu().
// Returns 0 for invalid type or K.
inline constexpr size_t required_scratch_hw(uint32_t t, int K) noexcept {
    if (!supported_type(t) || K <= 0 || K % kTileCols != 0 || K > kMaxK) return 0;
    return static_cast<size_t>(K / kTileCols) * static_cast<size_t>(kTileRows) * block_hw(t);
}

// Offset in the raw 16-row band, in halfwords, of halfword i of its first 16x256 tile.
// Tile b adds b * block_hw(t). Returns empty vector on invalid type/K (fail-closed).
inline std::vector<uint32_t> band_map(uint32_t t, int K) {
    if (!supported_type(t) || K <= 0 || K % kTileCols != 0 || K > kMaxK) return {};
    const size_t bhw = block_hw(t);
    const size_t row_hw = static_cast<size_t>(K / kTileCols) * bhw;
    std::vector<uint32_t> map(static_cast<size_t>(kTileRows) * bhw);
    for (size_t i = 0; i < map.size(); ++i) {
        const RawPos p = raw_pos(t, i);
        map[i] = static_cast<uint32_t>(p.row * row_hw + p.field);
    }
    return map;
}

// True when [pa, pa + na) and [pb, pb + nb) overlap, or if either range would wrap uintptr_t
// (fail closed). Pure integer arithmetic: never dereferences either pointer.
inline bool ranges_overlap_or_wrap(const void* a, uint64_t na, const void* b, uint64_t nb) noexcept {
    const std::uintptr_t pa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t pb = reinterpret_cast<std::uintptr_t>(b);
    if (na > static_cast<uint64_t>(UINTPTR_MAX - pa) || nb > static_cast<uint64_t>(UINTPTR_MAX - pb)) return true;
    if (na == 0 || nb == 0) return false;  // an empty interval never overlaps another interval
    const std::uintptr_t ea = pa + static_cast<std::uintptr_t>(na);
    const std::uintptr_t eb = pb + static_cast<std::uintptr_t>(nb);
    return pa < eb && pb < ea;
}

// Caller-workspace in-place band permutation. Zero heap allocation on this path (band index table on stack).
// Buffer contract:
//   - data must be writable for N * (K / 256) * block_bytes_per_256(t) bytes.
//   - scratch must be writable for at least required_scratch_hw(t, K) uint16_t elements
//     and its address range must NOT overlap data's address range (touching half-open ends are fine).
//   - Fails closed (returns false without any write or memcpy to data or scratch) on invalid pointers,
//     invalid shape, undersized scratch, overlapping ranges or address-range wrap.
template <bool Inverse>
inline bool convert_cpu(uint32_t t, void* data, int N, int K, uint16_t* scratch, size_t scratch_hw) {
    if (!data || !scratch || !valid_shape(t, N, K)) return false;
    const size_t band = required_scratch_hw(t, K);
    if (band == 0 || scratch_hw < band) return false;
    if (scratch_hw > UINT64_MAX / 2) return false;
    const uint64_t data_bytes = static_cast<uint64_t>(N / kTileRows) * static_cast<uint64_t>(band) * 2ull;
    const uint64_t scratch_bytes = static_cast<uint64_t>(scratch_hw) * 2;
    if (ranges_overlap_or_wrap(data, data_bytes, scratch, scratch_bytes)) return false;

    const size_t bhw = block_hw(t);
    const size_t tile_hw = static_cast<size_t>(kTileRows) * bhw;
    std::array<uint32_t, static_cast<size_t>(kTileRows) * kMaxBlockHw> map{};
    const size_t row_hw = static_cast<size_t>(K / kTileCols) * bhw;
    for (size_t i = 0; i < tile_hw; ++i) {
        const RawPos rp = raw_pos(t, i);
        if (!valid_raw_pos(rp)) return false;
        map[i] = static_cast<uint32_t>(rp.row * row_hw + rp.field);
    }
    const size_t nb = static_cast<size_t>(K / kTileCols);
    auto* p = static_cast<uint8_t*>(data);
    for (int n = 0; n < N / kTileRows; ++n, p += band * 2) {
        std::memcpy(scratch, p, band * 2);
        for (size_t b = 0; b < nb; ++b) {
            for (size_t i = 0; i < tile_hw; ++i) {
                const size_t tiled = b * tile_hw + i;
                const size_t raw = b * bhw + map[i];
                std::memcpy(p + 2 * (Inverse ? raw : tiled), &scratch[Inverse ? tiled : raw], 2);
            }
        }
    }
    return true;
}

// Convenience overload allocating temporary band scratch (up to 9,437,184 B + 4,608 B map = 9,441,792 B at K=1<<20).
template <bool Inverse>
inline bool convert_cpu(uint32_t t, void* data, int N, int K) {
    if (!data || !valid_shape(t, N, K)) return false;
    const size_t band = required_scratch_hw(t, K);
    if (band == 0) return false;
    std::vector<uint16_t> tmp(band);
    return convert_cpu<Inverse>(t, data, N, K, tmp.data(), tmp.size());
}

inline bool pack_cpu(uint32_t t, void* data, int N, int K) { return convert_cpu<false>(t, data, N, K); }
inline bool unpack_cpu(uint32_t t, void* data, int N, int K) { return convert_cpu<true>(t, data, N, K); }

}  // namespace b70::kernels::registry::xetile16_v0
