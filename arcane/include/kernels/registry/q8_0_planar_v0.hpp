// SPDX-License-Identifier: MIT-0 OR Apache-2.0
#pragma once
// @status: experimental (layout_id q8_0_planar_v0 = ikc:layout/q8_0-planar@1; see docs/ikc-phase3-tierb-q8p-spec.md)
//
// Host-only reference packer for planar Q8_0 (GGML_Q8_0_P): a byte bijection, no arithmetic.
//
//   Q8_0 source    [N][K/32] blocks of 34 bytes, row-major: [2 B FP16 scale d | 32 B int8 qs]
//   Q8_0_P planar  [N][K] int8 qs at offset 0, then [N][K/32] FP16 scales d at offset N * K
//   Both forms     N * (K / 32) * 34 bytes. No padding and no extra resident bytes.
//
// The bytes are those of RepackQ8ToPlanarKernel (kernels/dpas/xe2_gemv.hpp:92-124).
//
// Shape: N > 0, K > 0, K % 64 == 0. The mapping itself only needs whole blocks (K % 32 == 0). The stricter rule is the
// one of repack_q8_0_dev_weight (xe2_gemv.hpp:144): it keeps every row of qs, and the scale plane, on a 64-byte boundary
// of a 64-byte aligned buffer. K = 32 is therefore refused here, as it is there.
//
// Isolation contract (G1): standard C++20 headers only. No SYCL, environment reads, heap allocation or mutable globals.
//
// Failure: every function checks all its arguments first and returns false without writing to any data buffer. Refused
// are null pointers, a bad shape, size overflow, scratch that is too small, and buffers that overlap or wrap the address
// space. Buffers may have any alignment. All copies go through memcpy/memmove, so NaN, -0.0 and subnormal scales keep
// their bits.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace b70::kernels::registry::q8_0_planar_v0 {

// Mirror of the GGML type IDs, so that this header needs no loader header. Callers static_assert them against b70::GGML_*.
inline constexpr uint32_t kGgmlQ80       = 8;
inline constexpr uint32_t kGgmlQ80Planar = 1008;

inline constexpr size_t kBlockElems = 32;  // int8 codes per block
inline constexpr size_t kScaleBytes = 2;   // one FP16 scale per block
inline constexpr size_t kBlockBytes = kScaleBytes + kBlockElems;
inline constexpr int    kRowAlign   = 64;  // K must be a multiple of this

inline constexpr bool shape_valid(int N, int K) noexcept {
    return N > 0 && K > 0 && K % kRowAlign == 0;
}

namespace detail {

inline constexpr bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
    if (b != 0 && a > SIZE_MAX / b) return false;
    out = a * b;
    return true;
}

// N * (K / 32) * bytes_per_block, or false with out = 0.
inline constexpr bool blocks_times(int N, int K, size_t bytes_per_block, size_t& out) noexcept {
    size_t blocks = 0;
    out = 0;
    return shape_valid(N, K) &&
           checked_mul(static_cast<size_t>(N), static_cast<size_t>(K) / kBlockElems, blocks) &&
           checked_mul(blocks, bytes_per_block, out);
}

// True when [a, a + na) and [b, b + nb) share a byte, or when either range wraps the address space. An empty range shares
// no byte. Integer comparison: ordering pointers into different objects with < is unspecified.
inline bool overlap_or_wrap(const void* a, size_t na, const void* b, size_t nb) noexcept {
    if (na == 0 || nb == 0) return false;
    const std::uintptr_t pa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t pb = reinterpret_cast<std::uintptr_t>(b);
    if (na > UINTPTR_MAX - pa || nb > UINTPTR_MAX - pb) return true;
    return pa < pb + nb && pb < pa + na;
}

}  // namespace detail

// Sizes. Each returns false and sets out = 0 on a bad shape or when the size does not fit size_t.
inline constexpr bool packed_bytes(int N, int K, size_t& out) noexcept {  // also the size of the Q8_0 source
    return detail::blocks_times(N, K, kBlockBytes, out);
}
inline constexpr bool qs_plane_bytes(int N, int K, size_t& out) noexcept {  // also the offset of the scale plane
    return detail::blocks_times(N, K, kBlockElems, out);
}
inline constexpr bool scale_plane_bytes(int N, int K, size_t& out) noexcept {
    return detail::blocks_times(N, K, kScaleBytes, out);
}
// Scratch the in-place functions need: the scale plane only, 1/17 of the data.
inline constexpr bool inplace_scratch_bytes(int N, int K, size_t& out) noexcept {
    return scale_plane_bytes(N, K, out);
}

// Out of place: src and dst each hold packed_bytes(N, K) bytes and must not overlap.
inline bool pack_q8_0_to_planar(const uint8_t* src_q8, uint8_t* dst_planar, int N, int K) noexcept {
    size_t total = 0, qs = 0;
    if (!src_q8 || !dst_planar || !packed_bytes(N, K, total) || !qs_plane_bytes(N, K, qs) ||
        detail::overlap_or_wrap(src_q8, total, dst_planar, total))
        return false;
    for (size_t b = 0; b < total / kBlockBytes; ++b) {
        const uint8_t* block = src_q8 + b * kBlockBytes;
        std::memcpy(dst_planar + qs + b * kScaleBytes, block, kScaleBytes);
        std::memcpy(dst_planar + b * kBlockElems, block + kScaleBytes, kBlockElems);
    }
    return true;
}

inline bool unpack_planar_to_q8_0(const uint8_t* src_planar, uint8_t* dst_q8, int N, int K) noexcept {
    size_t total = 0, qs = 0;
    if (!src_planar || !dst_q8 || !packed_bytes(N, K, total) || !qs_plane_bytes(N, K, qs) ||
        detail::overlap_or_wrap(src_planar, total, dst_q8, total))
        return false;
    for (size_t b = 0; b < total / kBlockBytes; ++b) {
        uint8_t* block = dst_q8 + b * kBlockBytes;
        std::memcpy(block, src_planar + qs + b * kScaleBytes, kScaleBytes);
        std::memcpy(block + kScaleBytes, src_planar + b * kBlockElems, kBlockElems);
    }
    return true;
}

// In place: data holds packed_bytes(N, K) bytes. caller_scratch holds scratch_bytes >= inplace_scratch_bytes(N, K), and
// all scratch_bytes of it must lie outside data. Its contents are undefined after a successful call.
inline bool pack_q8_0_to_planar_inplace(uint8_t* data, uint8_t* caller_scratch, size_t scratch_bytes,
                                        int N, int K) noexcept {
    size_t total = 0, qs = 0, scales = 0;
    if (!data || !caller_scratch || !packed_bytes(N, K, total) || !qs_plane_bytes(N, K, qs) ||
        !inplace_scratch_bytes(N, K, scales) || scratch_bytes < scales ||
        detail::overlap_or_wrap(data, total, caller_scratch, scratch_bytes))
        return false;
    // Ascending: the codes move down (34b + 2 -> 32b), so a write never reaches a block that is still unread.
    for (size_t b = 0; b < total / kBlockBytes; ++b) {
        const uint8_t* block = data + b * kBlockBytes;
        std::memcpy(caller_scratch + b * kScaleBytes, block, kScaleBytes);
        std::memmove(data + b * kBlockElems, block + kScaleBytes, kBlockElems);
    }
    std::memcpy(data + qs, caller_scratch, scales);
    return true;
}

inline bool unpack_planar_to_q8_0_inplace(uint8_t* data, uint8_t* caller_scratch, size_t scratch_bytes,
                                          int N, int K) noexcept {
    size_t total = 0, qs = 0, scales = 0;
    if (!data || !caller_scratch || !packed_bytes(N, K, total) || !qs_plane_bytes(N, K, qs) ||
        !inplace_scratch_bytes(N, K, scales) || scratch_bytes < scales ||
        detail::overlap_or_wrap(data, total, caller_scratch, scratch_bytes))
        return false;
    std::memcpy(caller_scratch, data + qs, scales);
    // Descending: the codes move up (32b -> 34b + 2), the reverse of the above.
    for (size_t b = total / kBlockBytes; b-- > 0;) {
        uint8_t* block = data + b * kBlockBytes;
        std::memmove(block + kScaleBytes, data + b * kBlockElems, kBlockElems);
        std::memcpy(block, caller_scratch + b * kScaleBytes, kScaleBytes);
    }
    return true;
}

}  // namespace b70::kernels::registry::q8_0_planar_v0
