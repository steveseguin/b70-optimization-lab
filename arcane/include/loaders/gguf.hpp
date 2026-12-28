#pragma once
// shared/gguf.hpp — Canonical GGML Type Registry, IEEE-754 Dequant / BF16-Split Primitives,
// Zero-Copy GGUF v2/v3 Reader, and Unified ModelConfig (dense, Gemma 4 dense/MoE, Qwen 3.5/3.6/3.8 dense/MoE).
//
// Host-safe under -DB70_SHARED_HOST_ONLY (no SYCL dependency required for parsing/unit-tests).
// Bit-identical type IDs, block sizes, and scalar helpers to inkling2/src/{gguf,formats,bfsplit}.hpp.

#include "platform.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_GGUF_METADATA_ONLY)
  #include <sycl/sycl.hpp>
#endif

namespace b70 {

// Canonical GGML tensor type IDs (matches ggml/include/ggml.h & inkling2/src/gguf.hpp bit-for-bit)
enum GGMLType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q4_1    = 3,
    GGML_Q5_0    = 6,
    GGML_Q5_1    = 7,
    GGML_Q8_0    = 8,
    GGML_Q8_1    = 9,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_Q8_K    = 15,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS  = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S   = 19,
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21,
    GGML_IQ2_S   = 22,
    GGML_IQ4_XS  = 23,
    GGML_I8      = 24,
    GGML_I16     = 25,
    GGML_I32     = 26,
    GGML_I64     = 27,
    GGML_F64     = 28,
    GGML_IQ1_M   = 29,
    GGML_BF16    = 30,
    GGML_MXFP4   = 39,
    GGML_NVFP4   = 40,
    GGML_Q2_0    = 42,
    GGML_MXFP8   = 43,
    GGML_PQ2_0   = 142,
    GGML_PTQ1_0  = 143,
    // IDs from GGML_Q8_0_P onward are reserved for runtime layouts, never GGUF tensor types.
    GGML_Q8_0_P  = 1008, // Planar Q8_0: [N, K] contiguous int8 qs followed by [N, K/32] contiguous fp16 scales
    GGML_Q4_0_P  = 1009, // Planar Q4_0: [K/16,2,N] interleaved-nibble dwords, then [K/32,N] fp16 scales
    GGML_Q4_K_P  = 1012, // Planar Q4_K (per-expert): [N*nb, 128B qs | 16B hdr], 0 extra VRAM, 16B-aligned
    GGML_Q5_K_P  = 1013, // Planar Q5_K (per-expert): [N*nb, 128B qs | 32B qh | 16B hdr], 0 extra VRAM, 16B-aligned
    GGML_Q6_K_P  = 1014, // Planar Q6_K (per-expert): [N*nb, 128B ql | 64B qh | 16B sc | 2B d], 0 extra VRAM, 16B-aligned
    GGML_XEBIT4  = 1040, // XeBit4 G16 column-major: per expert [q_pack(I32 [K/8,N]) | u_pack(U16 [K/64,N]) | d_row(F32 [N])]
    GGML_PLE_INT8_BF16 = 1041, // Host PLE INT8 row128: 128 int8 + 2B BF16 direct scale (130 B/row)
    GGML_PLE_BF16_SHARDED = 1042, // Sharded BF16 PLE table (128x BF16 = 256B/row across safetensors shards)
};

inline size_t xebit4_align64(size_t n) { return (n + 63u) & ~size_t(63u); }
inline size_t xebit4_q_bytes(int N, int K) { return static_cast<size_t>(K / 8) * static_cast<size_t>(N) * 4u; }
inline size_t xebit4_u_bytes(int N, int K) { return static_cast<size_t>(K / 64) * static_cast<size_t>(N) * 2u; }
inline size_t xebit4_d_bytes(int N)        { return static_cast<size_t>(N) * 4u; }
inline size_t xebit4_u_offset(int N, int K) { return xebit4_align64(xebit4_q_bytes(N, K)); }
inline size_t xebit4_d_offset(int N, int K) { return xebit4_u_offset(N, K) + xebit4_align64(xebit4_u_bytes(N, K)); }
inline size_t xebit4_expert_bytes(int N, int K) { return xebit4_d_offset(N, K) + xebit4_align64(xebit4_d_bytes(N)); }

// IQ1_S DPAS band of 16 rows: interleaved qs dwords, qh dwords, then d halfwords.
inline constexpr size_t raw_halfword_for_iq1s_xmx(size_t packed_hw, size_t nb) {
    const size_t block = packed_hw / 400u;
    const size_t offset = packed_hw % 400u;
    const size_t row = offset < 384u ? (offset / 2u) % 16u : offset - 384u;
    const size_t field = offset < 384u ? 1u + (offset / 32u) * 2u + offset % 2u : 0u;
    return (row * nb + block) * 25u + field;
}

inline size_t ggml_block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 1;
        case GGML_F16:    return 1;
        case GGML_BF16:   return 1;
        case GGML_PLE_BF16_SHARDED: return 1;
        case GGML_I32:    return 1;
        case GGML_Q4_0:   return 32;
        case GGML_Q2_0:   return 64;
        case GGML_PQ2_0:
        case GGML_PTQ1_0: return 128;
        case GGML_Q5_0:   return 32;
        case GGML_Q8_0:   return 32;
        case GGML_Q8_0_P: return 32;
        case GGML_Q4_0_P: return 32;
        case GGML_Q2_K:
        case GGML_Q3_K:
        case GGML_Q4_K:   return 256;
        case GGML_Q4_K_P: return 256;
        case GGML_Q5_K:   return 256;
        case GGML_Q5_K_P: return 256;
        case GGML_Q6_K:   return 256;
        case GGML_Q6_K_P: return 256;
        case GGML_IQ1_S:   return 256;
        case GGML_IQ1_M:   return 256;
        case GGML_IQ2_XXS: return 256;
        case GGML_IQ2_XS:  return 256;
        case GGML_IQ2_S:   return 256;
        case GGML_IQ3_XXS: return 256;
        case GGML_IQ3_S:   return 256;
        case GGML_IQ4_NL:  return 32;
        case GGML_IQ4_XS:  return 256;
        case GGML_MXFP4:  return 32;
        case GGML_NVFP4:  return 64;
        case GGML_MXFP8:  return 32;
        case GGML_XEBIT4: return 64;
        case GGML_PLE_INT8_BF16: return 128;
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

inline size_t ggml_block_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 4;
        case GGML_F16:    return 2;
        case GGML_BF16:   return 2;
        case GGML_PLE_BF16_SHARDED: return 2;
        case GGML_I32:    return 4;
        case GGML_Q4_0:   return 18;
        case GGML_Q2_0:   return 18;
        case GGML_PQ2_0:  return 34;
        case GGML_PTQ1_0: return 28;
        case GGML_Q5_0:   return 22;
        case GGML_Q8_0:   return 34;
        case GGML_Q8_0_P: return 34;
        case GGML_Q4_0_P: return 18;
        case GGML_Q2_K:   return 84;
        case GGML_Q3_K:   return 110;
        case GGML_Q4_K:   return 144;
        case GGML_Q4_K_P: return 144;
        case GGML_Q5_K:   return 176;
        case GGML_Q5_K_P: return 176;
        case GGML_Q6_K:   return 210;
        case GGML_Q6_K_P: return 210;
        case GGML_IQ1_S:   return 50;
        case GGML_IQ1_M:   return 56;
        case GGML_IQ2_XXS: return 66;
        case GGML_IQ2_XS:  return 74;
        case GGML_IQ2_S:   return 82;
        case GGML_IQ3_XXS: return 98;
        case GGML_IQ3_S:   return 110;
        case GGML_IQ4_NL:  return 18;
        case GGML_IQ4_XS:  return 136;
        case GGML_MXFP4:  return 17;
        case GGML_NVFP4:  return 36;
        case GGML_MXFP8:  return 33; // E8M0 scale followed by 32 E4M3FN values
        case GGML_XEBIT4: return 34; // 32B q_pack + 2B u_pack per 64 elems (excluding 4B/row d_row)
        case GGML_PLE_INT8_BF16: return 130;
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

inline size_t ggml_row_bytes(uint32_t t, uint64_t ne0) {
    size_t bl = ggml_block_elems(t);
    size_t bb = ggml_block_bytes(t);
    if (ne0 % bl != 0) throw std::runtime_error("Tensor ne0 not divisible by block size");
    uint64_t n_blocks = ne0 / bl;
    if (n_blocks > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / bb)) {
        throw std::runtime_error("Tensor row byte size overflow");
    }
    return static_cast<size_t>(n_blocks) * bb;
}

inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_F32:    return "F32";
        case GGML_F16:    return "F16";
        case GGML_BF16:   return "BF16";
        case GGML_I32:    return "I32";
        case GGML_Q4_0:   return "Q4_0";
        case GGML_Q2_0:   return "Q2_0";
        case GGML_PQ2_0:  return "PQ2_0";
        case GGML_PTQ1_0: return "PTQ1_0";
        case GGML_Q5_0:   return "Q5_0";
        case GGML_Q8_0:   return "Q8_0";
        case GGML_Q8_0_P: return "Q8_0_P";
        case GGML_Q4_0_P: return "Q4_0_P";
        case GGML_Q2_K:   return "Q2_K";
        case GGML_Q3_K:   return "Q3_K";
        case GGML_Q4_K:   return "Q4_K";
        case GGML_Q4_K_P: return "Q4_K_P";
        case GGML_Q5_K:   return "Q5_K";
        case GGML_Q5_K_P: return "Q5_K_P";
        case GGML_Q6_K:   return "Q6_K";
        case GGML_Q6_K_P: return "Q6_K_P";
        case GGML_IQ1_S:   return "IQ1_S";
        case GGML_IQ1_M:   return "IQ1_M";
        case GGML_IQ2_XXS: return "IQ2_XXS";
        case GGML_IQ2_XS:  return "IQ2_XS";
        case GGML_IQ2_S:   return "IQ2_S";
        case GGML_IQ3_XXS: return "IQ3_XXS";
        case GGML_IQ3_S:   return "IQ3_S";
        case GGML_IQ4_NL:  return "IQ4_NL";
        case GGML_IQ4_XS:  return "IQ4_XS";
        case GGML_MXFP4:  return "MXFP4";
        case GGML_NVFP4:  return "NVFP4";
        case GGML_MXFP8:  return "MXFP8";
        case GGML_XEBIT4: return "XEBIT4";
        case GGML_PLE_INT8_BF16: return "PLE_INT8_BF16";
        case GGML_PLE_BF16_SHARDED: return "PLE_BF16_SHARDED";
        default:          return "UNKNOWN";
    }
}

// The CLI reads model metadata. Omit the unused math entirely so every
// definition shared with the device TUs still uses the same implementation.
#ifndef B70_GGUF_METADATA_ONLY
// -----------------------------------------------------------------------------
// Shared Host+Device IEEE-754 Scalar Helpers (bit-identical to inkling2/src/{formats,bfsplit}.hpp)
// -----------------------------------------------------------------------------

inline float mac(float acc, float a, float b) {
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#elif !defined(B70_SHARED_HOST_ONLY)
    return sycl::fma(a, b, acc);
#else
    return std::fma(a, b, acc);
#endif
}

inline float f16_bits_to_f32(uint16_t h) {
#ifndef B70_SHARED_HOST_ONLY
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
#endif
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

// Exact round-to-nearest-even FP32 -> BF16 bits & 3-part exact split (x = a + b + c exact!)
// Matches inkling2/src/bfsplit.hpp bit-for-bit.
inline uint16_t bf_rn(float f) {
#ifndef B70_SHARED_HOST_ONLY
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
#else
    const uint32_t u = std::bit_cast<uint32_t>(f);
#endif
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline void bf16_split3(float x, uint16_t& a, uint16_t& b, uint16_t& c) {
    a = bf_rn(x);
    const float r1 = x - bf16_bits_to_f32(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf16_bits_to_f32(b));
}

inline void bf16_split2(float x, uint16_t& a, uint16_t& b) {
    a = bf_rn(x);
    b = bf_rn(x - bf16_bits_to_f32(a));
}

inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline int q3_k_scale(const uint8_t* scales, int subblock) {
    // Bytewise ggml kmask2/kmask1 unpack. Odd Q3_K blocks start at 2 mod 4.
    const int lo = (scales[subblock % 8] >> (4 * (subblock / 8))) & 15;
    const int hi = (scales[8 + subblock % 4] >> (2 * (subblock / 4))) & 3;
    return (lo | (hi << 4)) - 32;
}

template <uint32_t WType>
inline float dequant_k23_value(const uint8_t* block, int i) {
    static_assert(WType == GGML_Q2_K || WType == GGML_Q3_K);
    constexpr int qs_offset = WType == GGML_Q2_K ? 16 : 32;
    const int group = i / 32;
    const int lane = i % 32;
    const int q = (block[qs_offset + (group / 4) * 32 + lane] >> (2 * (group % 4))) & 3;
    if constexpr (WType == GGML_Q2_K) {
        const int sc = block[i / 16];
        const float d = f16_bits_to_f32(rd_u16(block + 80));
        const float dmin = f16_bits_to_f32(rd_u16(block + 82));
        return d * (sc & 15) * q - dmin * (sc >> 4);
    } else {
        const float d = f16_bits_to_f32(rd_u16(block + 108));
        const int signed_q = q - ((block[lane] & (1u << group)) ? 0 : 4);
        return d * q3_k_scale(block + 96, i / 16) * signed_q;
    }
}

inline float rd_f32(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0])
               | (static_cast<uint32_t>(p[1]) << 8)
               | (static_cast<uint32_t>(p[2]) << 16)
               | (static_cast<uint32_t>(p[3]) << 24);
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float iq4nl_val(int idx) {
    constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return static_cast<float>(kvalues_iq4nl[idx & 15]);
}

inline float nvfp4_val(int idx) {
    constexpr int8_t kvalues_mxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    return static_cast<float>(kvalues_mxfp4[idx & 15]);
}

inline float ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF, m = x & 0x7;
#ifndef B70_SHARED_HOST_ONLY
    float raw = (e == 0) ? sycl::ldexp(static_cast<float>(m), -9)
                         : sycl::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
#else
    float raw = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                         : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
#endif
    return raw * 0.5f;
}

// Shared ggml IQ1_S grid for CPU dequantization and the Xe2 device LUT.
namespace iquant_detail {
inline constexpr uint64_t iq1s_grid[2048] = {
    0xffffffffffffffff, 0xffffffffffffff01, 0xffffffffffff0000, 0xffffffffffff01ff,
    0xffffffffffff0101, 0xffffffffff00ff00, 0xffffffffff000000, 0xffffffffff01ffff,
    0xffffffffff01ff01, 0xffffffffff0101ff, 0xffffffffff010101, 0xffffffff00ff0000,
    0xffffffff0000ff00, 0xffffffff000000ff, 0xffffffff00000001, 0xffffffff00010000,
    0xffffffff01ffffff, 0xffffffff01ffff01, 0xffffffff01ff01ff, 0xffffffff01ff0101,
    0xffffffff01000000, 0xffffffff0101ffff, 0xffffffff0101ff01, 0xffffffff010101ff,
    0xffffffff01010101, 0xffffff00ffff00ff, 0xffffff00ffff0000, 0xffffff00ff00ff00,
    0xffffff00ff0000ff, 0xffffff00ff000001, 0xffffff00ff000100, 0xffffff00ff000101,
    0xffffff00ff010000, 0xffffff0000ffff00, 0xffffff0000ff0001, 0xffffff0000ff0100,
    0xffffff000000ff01, 0xffffff0000000000, 0xffffff0000000101, 0xffffff000001ff00,
    0xffffff00000100ff, 0xffffff0000010001, 0xffffff00000101ff, 0xffffff0001ff0000,
    0xffffff000100ff00, 0xffffff00010000ff, 0xffffff0001000001, 0xffffff0001010000,
    0xffffff01ffffffff, 0xffffff01ffffff01, 0xffffff01ffff01ff, 0xffffff01ffff0101,
    0xffffff01ff000000, 0xffffff01ff01ffff, 0xffffff01ff01ff01, 0xffffff01ff0101ff,
    0xffffff01ff010101, 0xffffff0100ff0000, 0xffffff010000ff00, 0xffffff0100000100,
    0xffffff01000100ff, 0xffffff0100010100, 0xffffff0101ffffff, 0xffffff0101ffff01,
    0xffffff0101ff01ff, 0xffffff0101ff0101, 0xffffff010100ff00, 0xffffff0101000000,
    0xffffff0101000100, 0xffffff010101ffff, 0xffffff010101ff01, 0xffffff01010101ff,
    0xffffff0101010101, 0xffff00ffff00ff00, 0xffff00ffff0000ff, 0xffff00ffff000001,
    0xffff00ffff010000, 0xffff00ff00ffff00, 0xffff00ff00ff0100, 0xffff00ff00000000,
    0xffff00ff00000101, 0xffff00ff000100ff, 0xffff00ff00010000, 0xffff00ff0100ff00,
    0xffff00ff01000100, 0xffff00ff01010000, 0xffff0000ffffff00, 0xffff0000ffff00ff,
    0xffff0000ffff0000, 0xffff0000ffff0001, 0xffff0000ff000000, 0xffff0000ff0001ff,
    0xffff0000ff000101, 0xffff0000ff010100, 0xffff000000ffffff, 0xffff000000ff0000,
    0xffff000000ff0101, 0xffff00000000ffff, 0xffff00000000ff00, 0xffff0000000000ff,
    0xffff000000000000, 0xffff000000000001, 0xffff000000000100, 0xffff00000001ffff,
    0xffff00000001ff01, 0xffff000000010000, 0xffff0000000101ff, 0xffff000000010101,
    0xffff000001ffff00, 0xffff00000100ff00, 0xffff000001000000, 0xffff0000010001ff,
    0xffff000001000101, 0xffff00000101ff00, 0xffff0000010100ff, 0xffff000001010000,
    0xffff000001010001, 0xffff000001010100, 0xffff0001ff0000ff, 0xffff0001ff000100,
    0xffff000100ffff00, 0xffff000100ff00ff, 0xffff00010000ffff, 0xffff00010000ff01,
    0xffff000100000000, 0xffff0001000001ff, 0xffff00010001ffff, 0xffff00010001ff00,
    0xffff000100010001, 0xffff000100010100, 0xffff000101ff0000, 0xffff00010100ff00,
    0xffff0001010000ff, 0xffff000101000100, 0xffff01ffffffffff, 0xffff01ffffffff01,
    0xffff01ffffff01ff, 0xffff01ffffff0101, 0xffff01ffff000000, 0xffff01ffff01ffff,
    0xffff01ffff01ff01, 0xffff01ffff0101ff, 0xffff01ffff010101, 0xffff01ff00ff0000,
    0xffff01ff0000ff00, 0xffff01ff00000001, 0xffff01ff00010000, 0xffff01ff01ffffff,
    0xffff01ff01ffff01, 0xffff01ff01ff01ff, 0xffff01ff01ff0101, 0xffff01ff01000000,
    0xffff01ff0101ffff, 0xffff01ff0101ff01, 0xffff01ff010101ff, 0xffff01ff01010101,
    0xffff0100ffff0000, 0xffff0100ff00ff00, 0xffff0100ff0000ff, 0xffff0100ff000100,
    0xffff0100ff0100ff, 0xffff0100ff010000, 0xffff010000ffff00, 0xffff01000000ffff,
    0xffff01000000ff00, 0xffff010000000000, 0xffff01000001ff00, 0xffff0100000100ff,
    0xffff010000010100, 0xffff01000100ff00, 0xffff0100010000ff, 0xffff010001000001,
    0xffff010001000100, 0xffff010001010000, 0xffff0101ffffffff, 0xffff0101ffffff01,
    0xffff0101ffff01ff, 0xffff0101ffff0101, 0xffff0101ff000000, 0xffff0101ff01ffff,
    0xffff0101ff01ff01, 0xffff0101ff0101ff, 0xffff0101ff010101, 0xffff010100ff0000,
    0xffff01010000ff00, 0xffff010100000100, 0xffff01010001ff00, 0xffff010100010000,
    0xffff010101ffffff, 0xffff010101ffff01, 0xffff010101ff0000, 0xffff010101ff01ff,
    0xffff010101ff0101, 0xffff010101000000, 0xffff01010101ffff, 0xffff01010101ff01,
    0xffff0101010101ff, 0xffff010101010101, 0xff00ffffff00ffff, 0xff00ffffff00ff00,
    0xff00ffffff0000ff, 0xff00ffffff000100, 0xff00ffffff0100ff, 0xff00ffffff010000,
    0xff00ffff00ffff00, 0xff00ffff00ff00ff, 0xff00ffff0000ffff, 0xff00ffff00000000,
    0xff00ffff000001ff, 0xff00ffff0001ff00, 0xff00ffff000100ff, 0xff00ffff00010000,
    0xff00ffff00010100, 0xff00ffff0100ff00, 0xff00ffff010000ff, 0xff00ffff01000001,
    0xff00ffff0101ff00, 0xff00ffff01010000, 0xff00ff00ffffff00, 0xff00ff00ffff00ff,
    0xff00ff00ffff0001, 0xff00ff00ffff0100, 0xff00ff00ff00ffff, 0xff00ff00ff00ff01,
    0xff00ff00ff000000, 0xff00ff00ff0001ff, 0xff00ff00ff01ff00, 0xff00ff00ff0100ff,
    0xff00ff00ff010100, 0xff00ff0000ff0000, 0xff00ff0000ff0101, 0xff00ff000000ffff,
    0xff00ff000000ff00, 0xff00ff000000ff01, 0xff00ff00000000ff, 0xff00ff0000000000,
    0xff00ff0000000001, 0xff00ff0000000100, 0xff00ff000001ffff, 0xff00ff0000010000,
    0xff00ff0001ff00ff, 0xff00ff000100ff01, 0xff00ff0001000000, 0xff00ff000101ff00,
    0xff00ff00010100ff, 0xff00ff01ff00ff00, 0xff00ff01ff0000ff, 0xff00ff01ff000001,
    0xff00ff01ff010000, 0xff00ff0100ffffff, 0xff00ff0100ff0001, 0xff00ff0100ff0100,
    0xff00ff010000ff01, 0xff00ff0100000000, 0xff00ff01000001ff, 0xff00ff0100000101,
    0xff00ff01000100ff, 0xff00ff0100010001, 0xff00ff0101ff0000, 0xff00ff010100ff00,
    0xff00ff01010000ff, 0xff00ff0101000001, 0xff00ff0101010000, 0xff0000ffffffff00,
    0xff0000ffffff0001, 0xff0000ffffff0100, 0xff0000ffff0000ff, 0xff0000ffff000000,
    0xff0000ffff0001ff, 0xff0000ffff000100, 0xff0000ffff01ff00, 0xff0000ffff010001,
    0xff0000ff00ffff00, 0xff0000ff00ff0000, 0xff0000ff00ff0001, 0xff0000ff00ff01ff,
    0xff0000ff00ff0101, 0xff0000ff0000ff00, 0xff0000ff000000ff, 0xff0000ff00000000,
    0xff0000ff00000001, 0xff0000ff00000100, 0xff0000ff0001ff01, 0xff0000ff00010000,
    0xff0000ff000101ff, 0xff0000ff01ff00ff, 0xff0000ff01ff0100, 0xff0000ff0100ffff,
    0xff0000ff010000ff, 0xff0000ff01000000, 0xff0000ff010001ff, 0xff0000ff01000100,
    0xff0000ff01000101, 0xff0000ff0101ff00, 0xff0000ff010100ff, 0xff0000ff01010000,
    0xff0000ff01010100, 0xff000000ffffff01, 0xff000000ffff0000, 0xff000000ffff0101,
    0xff000000ff00ff00, 0xff000000ff0000ff, 0xff000000ff000000, 0xff000000ff000001,
    0xff000000ff000100, 0xff000000ff01ffff, 0xff000000ff01ff01, 0xff000000ff010000,
    0xff000000ff0101ff, 0xff000000ff010101, 0xff00000000ffff00, 0xff00000000ff00ff,
    0xff00000000ff0000, 0xff00000000ff0001, 0xff0000000000ff00, 0xff0000000000ff01,
    0xff000000000000ff, 0xff00000000000000, 0xff00000000000001, 0xff00000000000100,
    0xff00000000000101, 0xff0000000001ff00, 0xff000000000100ff, 0xff00000000010000,
    0xff00000000010001, 0xff00000000010100, 0xff00000001ffffff, 0xff00000001ffff01,
    0xff00000001ff00ff, 0xff00000001ff0000, 0xff00000001ff01ff, 0xff00000001ff0101,
    0xff0000000100ffff, 0xff0000000100ff00, 0xff000000010000ff, 0xff00000001000000,
    0xff00000001000001, 0xff00000001000100, 0xff00000001000101, 0xff0000000101ffff,
    0xff0000000101ff01, 0xff00000001010000, 0xff000001ffffff00, 0xff000001ffff00ff,
    0xff000001ffff0000, 0xff000001ffff0001, 0xff000001ff000000, 0xff000001ff000001,
    0xff000001ff0001ff, 0xff000001ff000101, 0xff000001ff01ff00, 0xff000001ff010001,
    0xff00000100ffffff, 0xff00000100ffff01, 0xff00000100ff00ff, 0xff00000100ff0000,
    0xff00000100ff01ff, 0xff00000100ff0101, 0xff0000010000ff00, 0xff00000100000000,
    0xff00000100000001, 0xff000001000001ff, 0xff00000100000100, 0xff0000010001ff00,
    0xff000001000100ff, 0xff00000100010000, 0xff000001000101ff, 0xff00000100010100,
    0xff00000100010101, 0xff00000101ff0001, 0xff00000101ff0101, 0xff0000010100ff01,
    0xff00000101000000, 0xff000001010100ff, 0xff00000101010100, 0xff0001ffff00ff00,
    0xff0001ffff000001, 0xff0001ffff010000, 0xff0001ff00ffff00, 0xff0001ff00ff00ff,
    0xff0001ff00ff0001, 0xff0001ff00ff0100, 0xff0001ff0000ffff, 0xff0001ff00000000,
    0xff0001ff000001ff, 0xff0001ff00000101, 0xff0001ff0001ffff, 0xff0001ff0001ff00,
    0xff0001ff000100ff, 0xff0001ff00010001, 0xff0001ff00010100, 0xff0001ff01ff0000,
    0xff0001ff0100ff00, 0xff0001ff010000ff, 0xff0001ff01010000, 0xff000100ff00ffff,
    0xff000100ff00ff01, 0xff000100ff000000, 0xff000100ff000101, 0xff000100ff01ff00,
    0xff000100ff010000, 0xff00010000ffff01, 0xff00010000ff00ff, 0xff00010000ff0000,
    0xff00010000ff01ff, 0xff0001000000ff00, 0xff000100000000ff, 0xff00010000000000,
    0xff00010000000001, 0xff00010000000100, 0xff00010000000101, 0xff0001000001ffff,
    0xff00010000010000, 0xff00010000010101, 0xff00010001ff0100, 0xff0001000100ff00,
    0xff0001000100ff01, 0xff00010001000000, 0xff000100010001ff, 0xff0001000101ff00,
    0xff00010001010001, 0xff00010001010100, 0xff000101ffff0100, 0xff000101ff000001,
    0xff000101ff0100ff, 0xff000101ff010001, 0xff00010100ff00ff, 0xff00010100ff0001,
    0xff00010100ff0100, 0xff0001010000ffff, 0xff0001010000ff01, 0xff00010100000000,
    0xff000101000001ff, 0xff0001010001ff00, 0xff00010100010001, 0xff00010100010100,
    0xff00010101ff0000, 0xff0001010100ff00, 0xff00010101000001, 0xff00010101000101,
    0xff01ffffffffffff, 0xff01ffffffffff01, 0xff01ffffffff01ff, 0xff01ffffffff0101,
    0xff01ffffff000000, 0xff01ffffff01ffff, 0xff01ffffff01ff01, 0xff01ffffff010000,
    0xff01ffffff0101ff, 0xff01ffffff010101, 0xff01ffff00ff0000, 0xff01ffff0000ff00,
    0xff01ffff00000100, 0xff01ffff0001ff00, 0xff01ffff00010000, 0xff01ffff01ffffff,
    0xff01ffff01ffff01, 0xff01ffff01ff01ff, 0xff01ffff01ff0101, 0xff01ffff01000000,
    0xff01ffff0101ffff, 0xff01ffff0101ff01, 0xff01ffff01010000, 0xff01ffff010101ff,
    0xff01ffff01010101, 0xff01ff00ffff0000, 0xff01ff00ff00ff00, 0xff01ff00ff0000ff,
    0xff01ff00ff000100, 0xff01ff00ff010000, 0xff01ff0000ffff01, 0xff01ff0000ff00ff,
    0xff01ff0000ff0100, 0xff01ff0000000000, 0xff01ff00000001ff, 0xff01ff0000000101,
    0xff01ff000001ff00, 0xff01ff00000100ff, 0xff01ff0000010000, 0xff01ff0000010001,
    0xff01ff0001ff0000, 0xff01ff000100ffff, 0xff01ff0001000001, 0xff01ff0001000100,
    0xff01ff0001010000, 0xff01ff01ffffff00, 0xff01ff01ffff01ff, 0xff01ff01ffff0101,
    0xff01ff01ff00ff00, 0xff01ff01ff000000, 0xff01ff01ff01ffff, 0xff01ff01ff01ff01,
    0xff01ff01ff0101ff, 0xff01ff01ff010101, 0xff01ff0100ff0000, 0xff01ff010000ff00,
    0xff01ff0100000001, 0xff01ff0100000100, 0xff01ff0100010000, 0xff01ff0101ffff00,
    0xff01ff0101ff01ff, 0xff01ff0101ff0101, 0xff01ff010100ff00, 0xff01ff0101000000,
    0xff01ff010101ffff, 0xff01ff010101ff01, 0xff01ff01010101ff, 0xff01ff0101010101,
    0xff0100ffffff0000, 0xff0100ffff0000ff, 0xff0100ffff000001, 0xff0100ffff000100,
    0xff0100ffff010000, 0xff0100ff00ff00ff, 0xff0100ff00ff0000, 0xff0100ff00ff0001,
    0xff0100ff00ff0100, 0xff0100ff0000ff01, 0xff0100ff00000000, 0xff0100ff000001ff,
    0xff0100ff00000101, 0xff0100ff00010001, 0xff0100ff01ff0000, 0xff0100ff0100ff00,
    0xff0100ff010000ff, 0xff0100ff01000100, 0xff0100ff0101ff00, 0xff0100ff01010000,
    0xff010000ffff0100, 0xff010000ff000000, 0xff010000ff01ff00, 0xff010000ff010100,
    0xff01000000ffffff, 0xff01000000ff0000, 0xff01000000ff01ff, 0xff0100000000ff00,
    0xff010000000000ff, 0xff01000000000000, 0xff01000000000100, 0xff0100000001ff01,
    0xff01000000010000, 0xff010000000101ff, 0xff01000001ff0100, 0xff0100000100ffff,
    0xff010000010000ff, 0xff01000001000000, 0xff010000010001ff, 0xff01000001000101,
    0xff0100000101ff00, 0xff010000010100ff, 0xff01000001010001, 0xff01000001010100,
    0xff010001ffff0000, 0xff010001ff00ffff, 0xff010001ff00ff01, 0xff010001ff000100,
    0xff010001ff010000, 0xff01000100ffff00, 0xff01000100ff0100, 0xff01000100000000,
    0xff0100010001ffff, 0xff0100010001ff00, 0xff01000100010100, 0xff01000101ff00ff,
    0xff01000101ff0001, 0xff0100010100ffff, 0xff01000101000101, 0xff0101ffffffffff,
    0xff0101ffffffff01, 0xff0101ffffff01ff, 0xff0101ffffff0101, 0xff0101ffff000000,
    0xff0101ffff01ffff, 0xff0101ffff01ff01, 0xff0101ffff0101ff, 0xff0101ffff010101,
    0xff0101ff00ff0000, 0xff0101ff0000ff00, 0xff0101ff000000ff, 0xff0101ff00010000,
    0xff0101ff01ffffff, 0xff0101ff01ffff01, 0xff0101ff01ff01ff, 0xff0101ff01ff0101,
    0xff0101ff0101ffff, 0xff0101ff0101ff01, 0xff0101ff010101ff, 0xff0101ff01010101,
    0xff010100ffff0100, 0xff010100ff00ff00, 0xff010100ff0000ff, 0xff010100ff000100,
    0xff010100ff010000, 0xff01010000ff0001, 0xff01010000ff0100, 0xff0101000000ff01,
    0xff01010000000000, 0xff0101000001ff00, 0xff010100000100ff, 0xff01010000010001,
    0xff01010000010100, 0xff01010001ff0000, 0xff0101000100ffff, 0xff01010001000001,
    0xff01010001000100, 0xff010100010100ff, 0xff01010001010000, 0xff010101ffffffff,
    0xff010101ffffff01, 0xff010101ffff01ff, 0xff010101ffff0101, 0xff010101ff01ffff,
    0xff010101ff01ff01, 0xff010101ff0101ff, 0xff010101ff010101, 0xff01010100ff0000,
    0xff0101010000ff00, 0xff01010100000001, 0xff01010100000100, 0xff01010100010000,
    0xff01010101ffffff, 0xff01010101ffff01, 0xff01010101ff01ff, 0xff01010101ff0101,
    0xff01010101000000, 0xff0101010101ffff, 0xff0101010101ff01, 0xff010101010101ff,
    0xff01010101010101, 0x00ffffffffff0000, 0x00ffffffff00ff00, 0x00ffffffff000001,
    0x00ffffffff010000, 0x00ffffff00ff0100, 0x00ffffff0000ff01, 0x00ffffff00000000,
    0x00ffffff000001ff, 0x00ffffff00000101, 0x00ffffff0001ff00, 0x00ffffff000100ff,
    0x00ffffff00010001, 0x00ffffff010000ff, 0x00ffffff01000100, 0x00ffffff0101ff00,
    0x00ffffff01010001, 0x00ffff00ffffffff, 0x00ffff00ffffff00, 0x00ffff00ffff00ff,
    0x00ffff00ffff0001, 0x00ffff00ffff0100, 0x00ffff00ff00ff01, 0x00ffff00ff000000,
    0x00ffff00ff000001, 0x00ffff00ff0001ff, 0x00ffff00ff000101, 0x00ffff00ff01ff00,
    0x00ffff00ff010001, 0x00ffff00ff010100, 0x00ffff0000ff0000, 0x00ffff0000ff01ff,
    0x00ffff0000ff0101, 0x00ffff000000ff00, 0x00ffff00000000ff, 0x00ffff0000000000,
    0x00ffff0000000001, 0x00ffff0000000100, 0x00ffff0000000101, 0x00ffff0000010000,
    0x00ffff00000101ff, 0x00ffff0000010101, 0x00ffff0001ffff00, 0x00ffff0001ff00ff,
    0x00ffff0001ff0001, 0x00ffff000100ffff, 0x00ffff000100ff01, 0x00ffff0001000000,
    0x00ffff000101ffff, 0x00ffff000101ff00, 0x00ffff000101ff01, 0x00ffff01ffff0000,
    0x00ffff01ff00ff00, 0x00ffff01ff0000ff, 0x00ffff01ff000001, 0x00ffff01ff010000,
    0x00ffff0100ffff00, 0x00ffff010000ff01, 0x00ffff0100000000, 0x00ffff0100000101,
    0x00ffff01000100ff, 0x00ffff0100010100, 0x00ffff0101ff0100, 0x00ffff01010000ff,
    0x00ffff0101010000, 0x00ff00ffffffff00, 0x00ff00ffff000000, 0x00ff00ffff000100,
    0x00ff00ffff010100, 0x00ff00ff00ff0000, 0x00ff00ff00ff01ff, 0x00ff00ff00ff0101,
    0x00ff00ff0000ff00, 0x00ff00ff000000ff, 0x00ff00ff00000000, 0x00ff00ff00000001,
    0x00ff00ff0001ff00, 0x00ff00ff0001ff01, 0x00ff00ff00010000, 0x00ff00ff000101ff,
    0x00ff00ff00010101, 0x00ff00ff01ffff00, 0x00ff00ff01ff0001, 0x00ff00ff01ff0100,
    0x00ff00ff0100ffff, 0x00ff00ff0100ff01, 0x00ff00ff01000000, 0x00ff00ff0101ffff,
    0x00ff00ff0101ff00, 0x00ff00ff01010100, 0x00ff0000ffffff00, 0x00ff0000ffffff01,
    0x00ff0000ffff0000, 0x00ff0000ffff0101, 0x00ff0000ff00ff00, 0x00ff0000ff0000ff,
    0x00ff0000ff000000, 0x00ff0000ff000001, 0x00ff0000ff000100, 0x00ff0000ff01ffff,
    0x00ff0000ff010000, 0x00ff0000ff010101, 0x00ff000000ffff00, 0x00ff000000ff00ff,
    0x00ff000000ff0000, 0x00ff000000ff0001, 0x00ff000000ff0100, 0x00ff00000000ffff,
    0x00ff00000000ff00, 0x00ff0000000000ff, 0x00ff000000000000, 0x00ff000000000001,
    0x00ff0000000001ff, 0x00ff000000000100, 0x00ff00000001ff00, 0x00ff0000000100ff,
    0x00ff000000010000, 0x00ff000000010001, 0x00ff000000010100, 0x00ff000001ffff01,
    0x00ff000001ff00ff, 0x00ff000001ff0000, 0x00ff000001ff01ff, 0x00ff00000100ff00,
    0x00ff0000010000ff, 0x00ff000001000000, 0x00ff000001000001, 0x00ff000001000100,
    0x00ff000001000101, 0x00ff000001010000, 0x00ff0000010101ff, 0x00ff000001010101,
    0x00ff0001ffffff00, 0x00ff0001ffff0000, 0x00ff0001ffff0100, 0x00ff0001ff0000ff,
    0x00ff0001ff000000, 0x00ff0001ff0001ff, 0x00ff0001ff000101, 0x00ff0001ff01ff00,
    0x00ff0001ff0100ff, 0x00ff0001ff010100, 0x00ff000100ffffff, 0x00ff000100ffff01,
    0x00ff000100ff0000, 0x00ff000100ff01ff, 0x00ff00010000ffff, 0x00ff00010000ff00,
    0x00ff00010000ff01, 0x00ff000100000000, 0x00ff000100000001, 0x00ff000100000100,
    0x00ff00010001ff01, 0x00ff000100010000, 0x00ff0001000101ff, 0x00ff000101ffff00,
    0x00ff000101ff0000, 0x00ff000101ff0101, 0x00ff0001010000ff, 0x00ff000101000000,
    0x00ff00010101ff00, 0x00ff0001010100ff, 0x00ff000101010001, 0x00ff01ffffff0000,
    0x00ff01ffff00ff00, 0x00ff01ffff000000, 0x00ff01ffff000101, 0x00ff01ffff010000,
    0x00ff01ff00ffff01, 0x00ff01ff00ff0100, 0x00ff01ff0000ffff, 0x00ff01ff00000000,
    0x00ff01ff000001ff, 0x00ff01ff0001ff00, 0x00ff01ff000100ff, 0x00ff01ff00010001,
    0x00ff01ff00010100, 0x00ff01ff01ff0000, 0x00ff01ff0100ff00, 0x00ff01ff010000ff,
    0x00ff01ff01000001, 0x00ff01ff01000100, 0x00ff01ff01010000, 0x00ff0100ffffff00,
    0x00ff0100ffff0000, 0x00ff0100ffff0001, 0x00ff0100ffff0101, 0x00ff0100ff00ffff,
    0x00ff0100ff0000ff, 0x00ff0100ff000000, 0x00ff0100ff0001ff, 0x00ff0100ff01ff00,
    0x00ff0100ff0100ff, 0x00ff0100ff010001, 0x00ff010000ffffff, 0x00ff010000ff0000,
    0x00ff010000ff0101, 0x00ff01000000ff00, 0x00ff01000000ff01, 0x00ff0100000000ff,
    0x00ff010000000000, 0x00ff010000000001, 0x00ff010000000100, 0x00ff01000001ffff,
    0x00ff01000001ff01, 0x00ff010000010000, 0x00ff010000010001, 0x00ff010000010101,
    0x00ff010001ff0001, 0x00ff010001ff0100, 0x00ff01000100ff01, 0x00ff010001000000,
    0x00ff010001000001, 0x00ff0100010001ff, 0x00ff01000101ff00, 0x00ff0100010100ff,
    0x00ff010001010001, 0x00ff010001010100, 0x00ff0101ff000001, 0x00ff010100ff00ff,
    0x00ff010100ff0001, 0x00ff010100ff0100, 0x00ff010100000000, 0x00ff0101000001ff,
    0x00ff010100000101, 0x00ff0101000100ff, 0x00ff010100010100, 0x00ff0101010000ff,
    0x00ff010101010000, 0x0000ffffffffff00, 0x0000ffffffff00ff, 0x0000ffffffff0000,
    0x0000ffffffff0001, 0x0000ffffffff0100, 0x0000ffffff00ff01, 0x0000ffffff000000,
    0x0000ffffff000101, 0x0000ffffff01ff00, 0x0000ffffff0100ff, 0x0000ffffff010100,
    0x0000ffff00ffffff, 0x0000ffff00ff0000, 0x0000ffff00ff01ff, 0x0000ffff0000ff00,
    0x0000ffff000000ff, 0x0000ffff00000000, 0x0000ffff00000001, 0x0000ffff00000100,
    0x0000ffff00010000, 0x0000ffff000101ff, 0x0000ffff01ff0001, 0x0000ffff01ff0100,
    0x0000ffff01000000, 0x0000ffff010001ff, 0x0000ffff0101ffff, 0x0000ffff0101ff00,
    0x0000ffff01010001, 0x0000ffff01010100, 0x0000ff00ffff0000, 0x0000ff00ffff01ff,
    0x0000ff00ffff0100, 0x0000ff00ffff0101, 0x0000ff00ff00ff00, 0x0000ff00ff0000ff,
    0x0000ff00ff000000, 0x0000ff00ff000001, 0x0000ff00ff0001ff, 0x0000ff00ff000100,
    0x0000ff00ff01ffff, 0x0000ff00ff010000, 0x0000ff00ff010001, 0x0000ff00ff0101ff,
    0x0000ff00ff010101, 0x0000ff0000ffff00, 0x0000ff0000ff00ff, 0x0000ff0000ff0000,
    0x0000ff0000ff0001, 0x0000ff0000ff0100, 0x0000ff000000ffff, 0x0000ff000000ff00,
    0x0000ff000000ff01, 0x0000ff00000000ff, 0x0000ff0000000000, 0x0000ff0000000001,
    0x0000ff00000001ff, 0x0000ff0000000100, 0x0000ff0000000101, 0x0000ff000001ff00,
    0x0000ff00000100ff, 0x0000ff0000010000, 0x0000ff0000010001, 0x0000ff0000010100,
    0x0000ff0001ffff01, 0x0000ff0001ff0000, 0x0000ff000100ff00, 0x0000ff00010000ff,
    0x0000ff0001000000, 0x0000ff0001000001, 0x0000ff0001000100, 0x0000ff000101ffff,
    0x0000ff0001010000, 0x0000ff0001010101, 0x0000ff01ffffff00, 0x0000ff01ffff0001,
    0x0000ff01ff00ff01, 0x0000ff01ff000000, 0x0000ff01ff000101, 0x0000ff01ff01ff00,
    0x0000ff01ff0100ff, 0x0000ff0100ffff01, 0x0000ff0100ff0000, 0x0000ff0100ff0101,
    0x0000ff010000ff00, 0x0000ff01000000ff, 0x0000ff0100000000, 0x0000ff0100000001,
    0x0000ff0100000100, 0x0000ff010001ff01, 0x0000ff0100010000, 0x0000ff0101ff0000,
    0x0000ff010100ffff, 0x0000ff010100ff01, 0x0000ff0101000000, 0x0000ff0101000100,
    0x0000ff0101000101, 0x0000ff01010100ff, 0x000000ffffff00ff, 0x000000ffffff0000,
    0x000000ffff00ff00, 0x000000ffff0000ff, 0x000000ffff000000, 0x000000ffff000001,
    0x000000ffff0001ff, 0x000000ffff000100, 0x000000ffff01ff00, 0x000000ffff010000,
    0x000000ffff0101ff, 0x000000ffff010101, 0x000000ff00ffff00, 0x000000ff00ff00ff,
    0x000000ff00ff0000, 0x000000ff00ff0001, 0x000000ff00ff0100, 0x000000ff00ff0101,
    0x000000ff0000ffff, 0x000000ff0000ff00, 0x000000ff000000ff, 0x000000ff00000000,
    0x000000ff00000001, 0x000000ff000001ff, 0x000000ff00000100, 0x000000ff00000101,
    0x000000ff0001ff00, 0x000000ff0001ff01, 0x000000ff000100ff, 0x000000ff00010000,
    0x000000ff00010001, 0x000000ff00010100, 0x000000ff01ffffff, 0x000000ff01ff01ff,
    0x000000ff01ff0101, 0x000000ff0100ff00, 0x000000ff010000ff, 0x000000ff01000000,
    0x000000ff01000001, 0x000000ff01000100, 0x000000ff0101ff00, 0x000000ff010100ff,
    0x000000ff01010000, 0x000000ff01010101, 0x00000000ffffff00, 0x00000000ffffff01,
    0x00000000ffff00ff, 0x00000000ffff0000, 0x00000000ffff0001, 0x00000000ffff0100,
    0x00000000ff00ffff, 0x00000000ff00ff00, 0x00000000ff00ff01, 0x00000000ff0000ff,
    0x00000000ff000000, 0x00000000ff000001, 0x00000000ff000100, 0x00000000ff000101,
    0x00000000ff01ff00, 0x00000000ff0100ff, 0x00000000ff010000, 0x00000000ff010001,
    0x00000000ff010100, 0x0000000000ffffff, 0x0000000000ffff00, 0x0000000000ffff01,
    0x0000000000ff00ff, 0x0000000000ff0000, 0x0000000000ff0001, 0x0000000000ff01ff,
    0x0000000000ff0100, 0x000000000000ffff, 0x000000000000ff00, 0x000000000000ff01,
    0x00000000000000ff, 0x0000000000000000, 0x0000000000000001, 0x00000000000001ff,
    0x0000000000000100, 0x0000000000000101, 0x000000000001ffff, 0x000000000001ff00,
    0x00000000000100ff, 0x0000000000010000, 0x0000000000010001, 0x00000000000101ff,
    0x0000000000010100, 0x0000000000010101, 0x0000000001ffff00, 0x0000000001ff00ff,
    0x0000000001ff0000, 0x0000000001ff0100, 0x0000000001ff0101, 0x000000000100ffff,
    0x000000000100ff00, 0x00000000010000ff, 0x0000000001000000, 0x0000000001000001,
    0x00000000010001ff, 0x0000000001000100, 0x000000000101ff00, 0x00000000010100ff,
    0x0000000001010000, 0x0000000001010001, 0x0000000001010100, 0x00000001ffffffff,
    0x00000001ffffff00, 0x00000001ffffff01, 0x00000001ffff00ff, 0x00000001ffff0001,
    0x00000001ffff01ff, 0x00000001ffff0100, 0x00000001ff00ff00, 0x00000001ff0000ff,
    0x00000001ff000000, 0x00000001ff0001ff, 0x00000001ff000100, 0x00000001ff01ffff,
    0x00000001ff01ff00, 0x00000001ff01ff01, 0x00000001ff0100ff, 0x00000001ff010000,
    0x00000001ff010001, 0x00000001ff0101ff, 0x00000001ff010100, 0x0000000100ffff00,
    0x0000000100ff0000, 0x0000000100ff0001, 0x0000000100ff01ff, 0x0000000100ff0100,
    0x0000000100ff0101, 0x000000010000ffff, 0x000000010000ff00, 0x000000010000ff01,
    0x00000001000000ff, 0x0000000100000000, 0x0000000100000001, 0x00000001000001ff,
    0x0000000100000100, 0x0000000100000101, 0x000000010001ff00, 0x00000001000100ff,
    0x0000000100010000, 0x0000000100010100, 0x0000000101ffff01, 0x0000000101ff0000,
    0x0000000101ff0001, 0x0000000101ff01ff, 0x0000000101ff0100, 0x0000000101ff0101,
    0x000000010100ff00, 0x0000000101000000, 0x0000000101000101, 0x000000010101ff01,
    0x0000000101010000, 0x0000000101010001, 0x00000001010101ff, 0x0000000101010100,
    0x000001ffffff00ff, 0x000001ffffff0000, 0x000001ffffff0001, 0x000001ffffff0100,
    0x000001ffff00ffff, 0x000001ffff000000, 0x000001ffff0001ff, 0x000001ffff01ff00,
    0x000001ffff010101, 0x000001ff00ff0000, 0x000001ff00ff01ff, 0x000001ff00ff0101,
    0x000001ff0000ff00, 0x000001ff000000ff, 0x000001ff00000000, 0x000001ff00000001,
    0x000001ff000001ff, 0x000001ff00000100, 0x000001ff0001ffff, 0x000001ff0001ff01,
    0x000001ff000100ff, 0x000001ff00010000, 0x000001ff01ffff01, 0x000001ff01ff0100,
    0x000001ff0100ffff, 0x000001ff0100ff01, 0x000001ff01000000, 0x000001ff010001ff,
    0x000001ff0101ff00, 0x000001ff01010100, 0x00000100ffffff00, 0x00000100ffffff01,
    0x00000100ffff0000, 0x00000100ffff0101, 0x00000100ff00ff00, 0x00000100ff0000ff,
    0x00000100ff000000, 0x00000100ff000001, 0x00000100ff000100, 0x00000100ff010000,
    0x0000010000ffff00, 0x0000010000ff00ff, 0x0000010000ff0000, 0x0000010000ff0001,
    0x0000010000ff0100, 0x000001000000ffff, 0x000001000000ff00, 0x000001000000ff01,
    0x00000100000000ff, 0x0000010000000000, 0x0000010000000001, 0x00000100000001ff,
    0x0000010000000100, 0x0000010000000101, 0x000001000001ff00, 0x00000100000100ff,
    0x0000010000010000, 0x0000010000010001, 0x0000010000010100, 0x0000010001ffff00,
    0x0000010001ff0000, 0x0000010001ff0100, 0x000001000100ff00, 0x00000100010000ff,
    0x0000010001000000, 0x0000010001000001, 0x00000100010001ff, 0x0000010001000100,
    0x0000010001010000, 0x00000101ffff00ff, 0x00000101ffff01ff, 0x00000101ff000000,
    0x00000101ff000101, 0x00000101ff01ffff, 0x00000101ff010000, 0x00000101ff010001,
    0x00000101ff010100, 0x0000010100ff0000, 0x0000010100ff01ff, 0x0000010100ff0100,
    0x000001010000ff00, 0x0000010100000000, 0x0000010100000001, 0x00000101000001ff,
    0x0000010100000100, 0x000001010001ff01, 0x0000010100010000, 0x00000101000101ff,
    0x0000010100010101, 0x0000010101ffff00, 0x0000010101ff0101, 0x000001010100ff01,
    0x0000010101000000, 0x0000010101000001, 0x00000101010001ff, 0x0000010101000101,
    0x000001010101ff00, 0x0001ffffffff0000, 0x0001ffffff0000ff, 0x0001ffffff000001,
    0x0001ffffff000100, 0x0001ffffff010000, 0x0001ffff00ff00ff, 0x0001ffff0000ffff,
    0x0001ffff00000000, 0x0001ffff00000001, 0x0001ffff000001ff, 0x0001ffff00000101,
    0x0001ffff0001ff00, 0x0001ffff000100ff, 0x0001ffff00010001, 0x0001ffff00010100,
    0x0001ffff01ffff00, 0x0001ffff01000001, 0x0001ffff01010000, 0x0001ff00ffffff00,
    0x0001ff00ffff00ff, 0x0001ff00ffff0001, 0x0001ff00ffff0100, 0x0001ff00ff00ff01,
    0x0001ff00ff000000, 0x0001ff00ff01ff00, 0x0001ff00ff01ff01, 0x0001ff00ff010001,
    0x0001ff00ff010100, 0x0001ff0000ff0000, 0x0001ff0000ff0100, 0x0001ff000000ff00,
    0x0001ff0000000000, 0x0001ff0000000001, 0x0001ff0000000100, 0x0001ff0000010000,
    0x0001ff0000010001, 0x0001ff0000010101, 0x0001ff0001ff00ff, 0x0001ff0001ff0101,
    0x0001ff000100ff01, 0x0001ff0001000000, 0x0001ff000101ff00, 0x0001ff0001010001,
    0x0001ff0001010100, 0x0001ff01ff00ff00, 0x0001ff01ff000001, 0x0001ff01ff000100,
    0x0001ff0100ffffff, 0x0001ff0100ffff00, 0x0001ff0100ff0001, 0x0001ff0100000000,
    0x0001ff0100000001, 0x0001ff01000001ff, 0x0001ff010001ffff, 0x0001ff0101ff0000,
    0x0001ff010100ff00, 0x0001ff0101000001, 0x0001ff0101010000, 0x000100ffff00ff00,
    0x000100ffff00ff01, 0x000100ffff000000, 0x000100ffff000001, 0x000100ffff000101,
    0x000100ffff01ff00, 0x000100ffff010001, 0x000100ffff010100, 0x000100ff00ffffff,
    0x000100ff00ffff01, 0x000100ff00ff0000, 0x000100ff00ff01ff, 0x000100ff00ff0101,
    0x000100ff0000ff00, 0x000100ff000000ff, 0x000100ff00000000, 0x000100ff00000001,
    0x000100ff00000100, 0x000100ff00000101, 0x000100ff0001ffff, 0x000100ff0001ff01,
    0x000100ff00010000, 0x000100ff01ff00ff, 0x000100ff01ff0000, 0x000100ff01ff0100,
    0x000100ff0100ffff, 0x000100ff0100ff01, 0x000100ff010000ff, 0x000100ff01000000,
    0x000100ff01000001, 0x000100ff010001ff, 0x000100ff01000101, 0x000100ff0101ff00,
    0x000100ff010100ff, 0x000100ff01010100, 0x00010000ffff0000, 0x00010000ffff01ff,
    0x00010000ffff0101, 0x00010000ff00ff00, 0x00010000ff000000, 0x00010000ff000001,
    0x00010000ff000100, 0x0001000000ff00ff, 0x0001000000ff0000, 0x0001000000ff0001,
    0x0001000000ff0100, 0x000100000000ffff, 0x000100000000ff00, 0x00010000000000ff,
    0x0001000000000000, 0x0001000000000001, 0x0001000000000100, 0x000100000001ff00,
    0x00010000000100ff, 0x0001000000010000, 0x0001000000010001, 0x0001000000010100,
    0x0001000001ff0001, 0x0001000001ff0100, 0x0001000001ff0101, 0x000100000100ff00,
    0x0001000001000000, 0x0001000001000001, 0x0001000001000100, 0x0001000001000101,
    0x000100000101ff01, 0x0001000001010000, 0x0001000001010001, 0x00010000010101ff,
    0x00010001ffffff01, 0x00010001ffff0100, 0x00010001ff000000, 0x00010001ff01ffff,
    0x00010001ff010001, 0x00010001ff0101ff, 0x00010001ff010100, 0x0001000100ffffff,
    0x0001000100ff0000, 0x0001000100ff01ff, 0x0001000100ff0101, 0x000100010000ff00,
    0x00010001000000ff, 0x0001000100000000, 0x0001000100000001, 0x00010001000001ff,
    0x0001000100000101, 0x000100010001ffff, 0x0001000100010000, 0x00010001000101ff,
    0x0001000101ffffff, 0x0001000101ffff01, 0x0001000101ff0000, 0x0001000101ff0101,
    0x00010001010000ff, 0x0001000101000001, 0x00010001010001ff, 0x0001000101000100,
    0x000100010101ffff, 0x00010001010100ff, 0x0001000101010001, 0x0001000101010101,
    0x000101ffff000001, 0x000101ffff000100, 0x000101ffff010000, 0x000101ff00ffff00,
    0x000101ff0000ff01, 0x000101ff00000000, 0x000101ff00000101, 0x000101ff0001ff00,
    0x000101ff00010100, 0x000101ff01ff0000, 0x000101ff0100ff00, 0x000101ff010001ff,
    0x000101ff01010001, 0x00010100ffffff00, 0x00010100ffff00ff, 0x00010100ff00ffff,
    0x00010100ff000000, 0x00010100ff01ff00, 0x00010100ff0100ff, 0x00010100ff010001,
    0x00010100ff010100, 0x0001010000ffffff, 0x0001010000ffff00, 0x0001010000ff0000,
    0x0001010000ff0001, 0x0001010000ff01ff, 0x000101000000ff00, 0x00010100000000ff,
    0x0001010000000000, 0x0001010000000001, 0x0001010000000100, 0x000101000001ffff,
    0x0001010000010000, 0x0001010000010101, 0x0001010001ffff01, 0x0001010001ff00ff,
    0x0001010001ff0101, 0x0001010001000000, 0x000101000101ff00, 0x00010100010100ff,
    0x0001010001010000, 0x0001010001010100, 0x00010101ff00ff00, 0x00010101ff000001,
    0x00010101ff0001ff, 0x0001010100ffff00, 0x0001010100ff00ff, 0x0001010100ff0100,
    0x000101010000ffff, 0x0001010100000000, 0x00010101000001ff, 0x0001010100000101,
    0x00010101000100ff, 0x0001010100010000, 0x0001010100010100, 0x0001010101ff0001,
    0x00010101010000ff, 0x00010101010001ff, 0x0001010101000101, 0x0001010101010001,
    0x01ffffffffffffff, 0x01ffffffffffff01, 0x01ffffffffff01ff, 0x01ffffffffff0101,
    0x01ffffffff01ffff, 0x01ffffffff01ff01, 0x01ffffffff0101ff, 0x01ffffffff010101,
    0x01ffffff00ff0000, 0x01ffffff0000ffff, 0x01ffffff0000ff00, 0x01ffffff000000ff,
    0x01ffffff00000001, 0x01ffffff00000100, 0x01ffffff00010000, 0x01ffffff01ffffff,
    0x01ffffff01ffff01, 0x01ffffff01ff01ff, 0x01ffffff01ff0101, 0x01ffffff01000000,
    0x01ffffff0101ffff, 0x01ffffff0101ff01, 0x01ffffff010101ff, 0x01ffffff01010101,
    0x01ffff00ffff0000, 0x01ffff00ff00ff00, 0x01ffff00ff0000ff, 0x01ffff00ff000001,
    0x01ffff00ff000100, 0x01ffff00ff010000, 0x01ffff0000ffff00, 0x01ffff0000ff00ff,
    0x01ffff0000ff0100, 0x01ffff000000ffff, 0x01ffff000000ff01, 0x01ffff0000000000,
    0x01ffff0000000001, 0x01ffff00000001ff, 0x01ffff0000000100, 0x01ffff00000100ff,
    0x01ffff0000010001, 0x01ffff0000010100, 0x01ffff0001ff0000, 0x01ffff0001ff0100,
    0x01ffff00010000ff, 0x01ffff0001000001, 0x01ffff0001000100, 0x01ffff0001010000,
    0x01ffff01ffffffff, 0x01ffff01ffffff01, 0x01ffff01ffff01ff, 0x01ffff01ffff0101,
    0x01ffff01ff000000, 0x01ffff01ff01ffff, 0x01ffff01ff01ff01, 0x01ffff01ff0101ff,
    0x01ffff01ff010101, 0x01ffff010000ff00, 0x01ffff01000000ff, 0x01ffff0100000100,
    0x01ffff0100010000, 0x01ffff0101ffffff, 0x01ffff0101ffff01, 0x01ffff0101ff01ff,
    0x01ffff0101ff0101, 0x01ffff0101000000, 0x01ffff010101ffff, 0x01ffff010101ff01,
    0x01ffff01010101ff, 0x01ffff0101010101, 0x01ff00ffff0000ff, 0x01ff00ffff000100,
    0x01ff00ff00ffff00, 0x01ff00ff00ff00ff, 0x01ff00ff0000ff00, 0x01ff00ff00000000,
    0x01ff00ff00000101, 0x01ff00ff0001ff00, 0x01ff00ff000100ff, 0x01ff00ff00010100,
    0x01ff00ff010000ff, 0x01ff00ff01000100, 0x01ff0000ffffff00, 0x01ff0000ffff0100,
    0x01ff0000ff00ff01, 0x01ff0000ff000000, 0x01ff0000ff000101, 0x01ff0000ff010001,
    0x01ff0000ff010100, 0x01ff000000ffffff, 0x01ff000000ffff00, 0x01ff000000ff0000,
    0x01ff000000ff01ff, 0x01ff00000000ff00, 0x01ff0000000000ff, 0x01ff000000000000,
    0x01ff000000000001, 0x01ff000000000100, 0x01ff000000000101, 0x01ff000000010000,
    0x01ff000000010001, 0x01ff0000000101ff, 0x01ff000000010101, 0x01ff000001ffff00,
    0x01ff000001ff00ff, 0x01ff000001ff0001, 0x01ff000001ff0100, 0x01ff00000100ffff,
    0x01ff00000100ff01, 0x01ff000001000000, 0x01ff0000010001ff, 0x01ff000001010001,
    0x01ff0001ff00ff00, 0x01ff0001ff000001, 0x01ff0001ff000100, 0x01ff0001ff010000,
    0x01ff000100ffff00, 0x01ff000100ff00ff, 0x01ff000100ff0100, 0x01ff000100ff0101,
    0x01ff00010000ffff, 0x01ff000100000000, 0x01ff000100000100, 0x01ff000100000101,
    0x01ff00010001ff00, 0x01ff000100010001, 0x01ff000100010101, 0x01ff000101ff0000,
    0x01ff00010100ff00, 0x01ff000101000101, 0x01ff0001010100ff, 0x01ff01ffffffffff,
    0x01ff01ffffffff01, 0x01ff01ffffff01ff, 0x01ff01ffffff0101, 0x01ff01ffff000000,
    0x01ff01ffff01ffff, 0x01ff01ffff01ff01, 0x01ff01ffff0101ff, 0x01ff01ffff010101,
    0x01ff01ff00ffff00, 0x01ff01ff00ff0000, 0x01ff01ff0000ff00, 0x01ff01ff000000ff,
    0x01ff01ff00000100, 0x01ff01ff00010000, 0x01ff01ff00010100, 0x01ff01ff01ffffff,
    0x01ff01ff01ffff01, 0x01ff01ff01ff01ff, 0x01ff01ff01ff0101, 0x01ff01ff01000000,
    0x01ff01ff0101ffff, 0x01ff01ff0101ff01, 0x01ff01ff010101ff, 0x01ff01ff01010101,
    0x01ff0100ffff0000, 0x01ff0100ffff0001, 0x01ff0100ff00ff00, 0x01ff0100ff0000ff,
    0x01ff0100ff000001, 0x01ff0100ff010000, 0x01ff010000ffff00, 0x01ff010000ff00ff,
    0x01ff010000ff0001, 0x01ff010000ff0100, 0x01ff01000000ffff, 0x01ff01000000ff01,
    0x01ff010000000000, 0x01ff010000000101, 0x01ff01000001ff00, 0x01ff0100000100ff,
    0x01ff010001ff0000, 0x01ff010001000001, 0x01ff010001000100, 0x01ff010001010000,
    0x01ff0101ffffffff, 0x01ff0101ffffff01, 0x01ff0101ffff01ff, 0x01ff0101ffff0101,
    0x01ff0101ff000000, 0x01ff0101ff01ffff, 0x01ff0101ff01ff01, 0x01ff0101ff0101ff,
    0x01ff0101ff010101, 0x01ff010100ff0000, 0x01ff01010000ff00, 0x01ff0101000000ff,
    0x01ff010100000001, 0x01ff010101ffffff, 0x01ff010101ffff01, 0x01ff010101ff01ff,
    0x01ff010101ff0101, 0x01ff010101000000, 0x01ff01010101ffff, 0x01ff01010101ff01,
    0x01ff0101010101ff, 0x01ff010101010101, 0x0100ffffffff0000, 0x0100ffffff00ff00,
    0x0100ffffff000001, 0x0100ffffff0001ff, 0x0100ffffff000100, 0x0100ffffff010000,
    0x0100ffff00ffff00, 0x0100ffff00ff0001, 0x0100ffff00ff0100, 0x0100ffff00000000,
    0x0100ffff000001ff, 0x0100ffff00000101, 0x0100ffff00010100, 0x0100ffff00010101,
    0x0100ffff01ff0000, 0x0100ffff0100ff00, 0x0100ffff010000ff, 0x0100ffff01000001,
    0x0100ffff01000100, 0x0100ffff01010000, 0x0100ff00ffffff00, 0x0100ff00ffff00ff,
    0x0100ff00ffff0001, 0x0100ff00ffff0100, 0x0100ff00ff00ffff, 0x0100ff00ff000000,
    0x0100ff00ff0001ff, 0x0100ff00ff000101, 0x0100ff00ff01ff00, 0x0100ff00ff0100ff,
    0x0100ff00ff010001, 0x0100ff00ff010100, 0x0100ff0000ffffff, 0x0100ff0000ff0000,
    0x0100ff000000ffff, 0x0100ff000000ff00, 0x0100ff00000000ff, 0x0100ff0000000000,
    0x0100ff0000000001, 0x0100ff0000000100, 0x0100ff000001ff01, 0x0100ff0000010000,
    0x0100ff0001ff00ff, 0x0100ff0001ff0001, 0x0100ff000100ff01, 0x0100ff0001000000,
    0x0100ff00010001ff, 0x0100ff000101ff00, 0x0100ff00010100ff, 0x0100ff0001010001,
    0x0100ff0001010100, 0x0100ff01ffff0000, 0x0100ff01ff00ff00, 0x0100ff01ff0000ff,
    0x0100ff01ff000100, 0x0100ff01ff010000, 0x0100ff0100ff00ff, 0x0100ff0100ff0001,
    0x0100ff0100ff0100, 0x0100ff010000ffff, 0x0100ff010000ff01, 0x0100ff0100000000,
    0x0100ff01000001ff, 0x0100ff0100010001, 0x0100ff0100010100, 0x0100ff0101ff0000,
    0x0100ff01010000ff, 0x0100ff0101000001, 0x0100ff0101010100, 0x010000ffffffff00,
    0x010000ffffff00ff, 0x010000ffffff0001, 0x010000ffff00ffff, 0x010000ffff000000,
    0x010000ffff0001ff, 0x010000ffff010001, 0x010000ff00ffffff, 0x010000ff00ff0101,
    0x010000ff0000ff00, 0x010000ff000000ff, 0x010000ff00000000, 0x010000ff00000001,
    0x010000ff000001ff, 0x010000ff00000100, 0x010000ff0001ffff, 0x010000ff0001ff00,
    0x010000ff0001ff01, 0x010000ff00010000, 0x010000ff01ff00ff, 0x010000ff01ff0001,
    0x010000ff0100ff01, 0x010000ff010000ff, 0x010000ff01000000, 0x010000ff010001ff,
    0x010000ff0101ff00, 0x010000ff01010100, 0x01000000ffffffff, 0x01000000ffff0000,
    0x01000000ffff01ff, 0x01000000ffff0101, 0x01000000ff00ffff, 0x01000000ff00ff00,
    0x01000000ff0000ff, 0x01000000ff000000, 0x01000000ff000001, 0x01000000ff000100,
    0x01000000ff01ff00, 0x01000000ff010000, 0x01000000ff010100, 0x01000000ff010101,
    0x0100000000ffff00, 0x0100000000ff00ff, 0x0100000000ff0000, 0x0100000000ff0001,
    0x0100000000ff0100, 0x010000000000ffff, 0x010000000000ff00, 0x010000000000ff01,
    0x01000000000000ff, 0x0100000000000000, 0x0100000000000001, 0x01000000000001ff,
    0x0100000000000100, 0x0100000000000101, 0x010000000001ff00, 0x01000000000100ff,
    0x0100000000010000, 0x0100000000010001, 0x0100000000010100, 0x0100000001ffff00,
    0x0100000001ff0000, 0x0100000001ff01ff, 0x010000000100ff00, 0x010000000100ff01,
    0x01000000010000ff, 0x0100000001000000, 0x0100000001000001, 0x0100000001000100,
    0x0100000001000101, 0x010000000101ffff, 0x010000000101ff01, 0x0100000001010000,
    0x01000000010101ff, 0x0100000001010101, 0x01000001ffffff00, 0x01000001ffff00ff,
    0x01000001ff00ffff, 0x01000001ff000000, 0x01000001ff000100, 0x01000001ff01ffff,
    0x01000001ff010001, 0x01000001ff010100, 0x0100000100ff0000, 0x0100000100ff01ff,
    0x0100000100ff0100, 0x010000010000ff00, 0x010000010000ff01, 0x0100000100000000,
    0x0100000100000001, 0x0100000100000100, 0x0100000100010000, 0x01000001000101ff,
    0x0100000101ffff01, 0x0100000101ff00ff, 0x0100000101ff0100, 0x0100000101ff0101,
    0x010000010100ff01, 0x01000001010000ff, 0x0100000101000000, 0x01000001010100ff,
    0x0100000101010001, 0x0100000101010100, 0x010001ffffff0000, 0x010001ffff000001,
    0x010001ffff000100, 0x010001ffff010000, 0x010001ff00ffff00, 0x010001ff00ff0001,
    0x010001ff0000ffff, 0x010001ff0000ff01, 0x010001ff00000000, 0x010001ff00000001,
    0x010001ff00000101, 0x010001ff000100ff, 0x010001ff00010000, 0x010001ff01ff0000,
    0x010001ff0100ff00, 0x010001ff01000001, 0x010001ff01000100, 0x010001ff01010000,
    0x01000100ffff00ff, 0x01000100ffff0001, 0x01000100ffff0100, 0x01000100ff00ffff,
    0x01000100ff00ff01, 0x01000100ff000000, 0x01000100ff0001ff, 0x01000100ff000101,
    0x01000100ff01ffff, 0x01000100ff01ff00, 0x01000100ff0100ff, 0x01000100ff010001,
    0x0100010000ffffff, 0x0100010000ffff01, 0x0100010000ff0000, 0x0100010000ff01ff,
    0x0100010000ff0101, 0x010001000000ff00, 0x01000100000000ff, 0x0100010000000000,
    0x0100010000000001, 0x0100010000000100, 0x010001000001ff01, 0x0100010000010000,
    0x0100010000010001, 0x0100010000010101, 0x0100010001ffff00, 0x0100010001ff00ff,
    0x010001000100ffff, 0x010001000100ff01, 0x0100010001000000, 0x0100010001000101,
    0x010001000101ff00, 0x0100010001010001, 0x01000101ffff0000, 0x01000101ff000000,
    0x01000101ff010000, 0x0100010100ff00ff, 0x0100010100ff0001, 0x0100010100ff0100,
    0x010001010000ffff, 0x0100010100000000, 0x01000101000001ff, 0x010001010001ff00,
    0x0100010101ff0000, 0x010001010100ff00, 0x01000101010000ff, 0x0100010101000000,
    0x0100010101000001, 0x0101ffffffffffff, 0x0101ffffffffff01, 0x0101ffffffff01ff,
    0x0101ffffffff0101, 0x0101ffffff000000, 0x0101ffffff01ffff, 0x0101ffffff01ff01,
    0x0101ffffff0101ff, 0x0101ffffff010101, 0x0101ffff00ff0000, 0x0101ffff0000ff00,
    0x0101ffff000000ff, 0x0101ffff00000001, 0x0101ffff00000100, 0x0101ffff01ffffff,
    0x0101ffff01ffff01, 0x0101ffff01ff01ff, 0x0101ffff01ff0101, 0x0101ffff01000000,
    0x0101ffff0101ffff, 0x0101ffff0101ff01, 0x0101ffff010101ff, 0x0101ffff01010101,
    0x0101ff00ffff0000, 0x0101ff00ffff0100, 0x0101ff00ff00ff00, 0x0101ff00ff0000ff,
    0x0101ff00ff000001, 0x0101ff00ff000100, 0x0101ff00ff000101, 0x0101ff0000ff0001,
    0x0101ff0000ff0100, 0x0101ff000000ff00, 0x0101ff0000000000, 0x0101ff00000001ff,
    0x0101ff0000000101, 0x0101ff000001ff00, 0x0101ff00000100ff, 0x0101ff0001ff0000,
    0x0101ff000100ffff, 0x0101ff000100ff01, 0x0101ff0001000001, 0x0101ff0001000100,
    0x0101ff01ffffff01, 0x0101ff01ffff01ff, 0x0101ff01ffff0101, 0x0101ff01ff00ffff,
    0x0101ff01ff000100, 0x0101ff01ff01ff01, 0x0101ff01ff0101ff, 0x0101ff01ff010101,
    0x0101ff0100ff0000, 0x0101ff010000ff00, 0x0101ff0100000001, 0x0101ff0100000100,
    0x0101ff0100010000, 0x0101ff0101ffffff, 0x0101ff0101ffff01, 0x0101ff0101ff01ff,
    0x0101ff0101ff0101, 0x0101ff0101000000, 0x0101ff010101ffff, 0x0101ff010101ff01,
    0x0101ff01010101ff, 0x0101ff0101010101, 0x010100ffff000100, 0x010100ffff010000,
    0x010100ff00ffff00, 0x010100ff00ff00ff, 0x010100ff0000ffff, 0x010100ff000000ff,
    0x010100ff00000000, 0x010100ff000001ff, 0x010100ff00000101, 0x010100ff0001ff00,
    0x010100ff00010000, 0x010100ff00010001, 0x010100ff000101ff, 0x010100ff00010100,
    0x010100ff01ff0000, 0x01010000ffff0001, 0x01010000ffff0100, 0x01010000ff00ffff,
    0x01010000ff00ff01, 0x01010000ff000000, 0x01010000ff0001ff, 0x01010000ff010001,
    0x01010000ff010100, 0x0101000000ffff01, 0x0101000000ff0000, 0x010100000000ff00,
    0x01010000000000ff, 0x0101000000000000, 0x0101000000000001, 0x0101000000000100,
    0x0101000000010000, 0x0101000000010101, 0x0101000001ffff00, 0x0101000001ff00ff,
    0x0101000001ff0000, 0x0101000001ff0001, 0x0101000001ff0100, 0x010100000100ff01,
    0x0101000001000000, 0x01010000010001ff, 0x01010001ffff0000, 0x01010001ff00ff00,
    0x01010001ff000001, 0x01010001ff000101, 0x01010001ff01ff00, 0x01010001ff010000,
    0x0101000100ff00ff, 0x0101000100ff0001, 0x0101000100ff0101, 0x010100010000ff01,
    0x0101000100000000, 0x0101000100000001, 0x01010001000001ff, 0x010100010001ffff,
    0x010100010001ff01, 0x0101000101ff0001, 0x010100010100ffff, 0x0101000101000000,
    0x0101000101000001, 0x0101000101000100, 0x010100010101ff00, 0x01010001010100ff,
    0x0101000101010001, 0x010101ffffffffff, 0x010101ffffffff01, 0x010101ffffff01ff,
    0x010101ffffff0101, 0x010101ffff01ffff, 0x010101ffff01ff01, 0x010101ffff0101ff,
    0x010101ffff010101, 0x010101ff0000ff00, 0x010101ff000000ff, 0x010101ff00000001,
    0x010101ff00000100, 0x010101ff01ffffff, 0x010101ff01ffff01, 0x010101ff01ff01ff,
    0x010101ff01ff0101, 0x010101ff01000000, 0x010101ff0101ffff, 0x010101ff0101ff01,
    0x010101ff010101ff, 0x010101ff01010101, 0x01010100ffff0000, 0x01010100ff0000ff,
    0x01010100ff000100, 0x01010100ff01ff00, 0x01010100ff010000, 0x0101010000ffff00,
    0x010101000000ffff, 0x0101010000000000, 0x0101010000000101, 0x010101000001ff00,
    0x0101010000010001, 0x0101010000010100, 0x010101000100ffff, 0x0101010001000001,
    0x01010101ffffffff, 0x01010101ffffff01, 0x01010101ffff01ff, 0x01010101ffff0101,
    0x01010101ff01ffff, 0x01010101ff01ff01, 0x01010101ff0101ff, 0x01010101ff010101,
    0x010101010000ff00, 0x01010101000000ff, 0x0101010100000001, 0x0101010101ffffff,
    0x0101010101ffff01, 0x0101010101ff01ff, 0x0101010101ff0101, 0x0101010101000000,
    0x010101010101ffff, 0x010101010101ff01, 0x01010101010101ff, 0x0101010101010101,
};

// Shared ggml I-quant sign masks and IQ2 / IQ3 grids (ggml-common.h), used by dequant_row on the host and
// copied verbatim into the Xe2 device LUT (xe2_iquant_gguf.hpp DeviceLut).
inline constexpr uint8_t kmask_iq2xs[8] = {
    1, 2, 4, 8, 16, 32, 64, 128
};

inline constexpr uint8_t ksigns_iq2xs[128] = {
    0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

inline constexpr uint64_t iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

inline constexpr uint64_t iq2xs_grid[512] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
};

inline constexpr uint64_t iq2s_grid[1024] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
    0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919,
    0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
    0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908,
    0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
    0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908,
    0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
    0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19,
    0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
    0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919,
    0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
    0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908,
    0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
    0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
    0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b,
    0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
    0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b,
    0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
    0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908,
    0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
    0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b,
    0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
    0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b,
    0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
    0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808,
    0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
    0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b,
    0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
    0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08,
    0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808,
    0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
    0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819,
    0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908,
    0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
    0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b,
    0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
    0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808,
    0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919,
    0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
    0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808,
    0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
    0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b,
    0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
    0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b,
    0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
    0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919,
    0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
    0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919,
    0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
    0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819,
    0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
    0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908,
    0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
    0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908,
    0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
    0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908,
    0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
    0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908,
    0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
    0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819,
    0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08,
    0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
    0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819,
    0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
    0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819,
    0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
    0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808,
    0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
    0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08,
    0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
    0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908,
    0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
    0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819,
    0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
    0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
    0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808,
    0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
    0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908,
    0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
    0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819,
    0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
    0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
    0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19,
    0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
    0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919,
    0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
    0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808,
    0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
    0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908,
    0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
    0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08,
    0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
    0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908,
    0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
    0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808,
    0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
    0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908,
    0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
    0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819,
    0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
    0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808,
    0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
    0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808,
    0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
    0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b,
    0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
    0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808,
    0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
    0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808,
    0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
    0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19,
    0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
    0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08,
    0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
    0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908,
    0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
    0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b,
    0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
    0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808,
    0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
    0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908,
    0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
    0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08,
    0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
    0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919,
    0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
    0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b,
    0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
    0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b,
    0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
    0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08,
    0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
    0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808,
    0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
    0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919,
    0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
    0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808,
    0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
    0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819,
    0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
    0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808,
    0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
    0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919,
    0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
    0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b,
    0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
    0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808,
    0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
    0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b,
    0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
    0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b,
    0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
    0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b,
    0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
    0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08,
    0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
    0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b,
    0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
    0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08,
    0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
    0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919,
    0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
    0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19,
    0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
    0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919,
    0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
    0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819,
    0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
    0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919,
    0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
    0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808,
    0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
    0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919,
    0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
    0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b,
    0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
    0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919,
    0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
    0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08,
    0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
    0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808,
    0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
    0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908,
    0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
    0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808,
    0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
    0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908,
    0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
    0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808,
    0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
    0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908,
    0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
    0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808,
    0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
    0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808,
    0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
    0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b,
    0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
    0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08,
    0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
    0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919,
    0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
    0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908,
    0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808,
    0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
    0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908,
    0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
    0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808,
    0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
    0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808,
    0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
    0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908,
    0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
    0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08,
    0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
    0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b,
    0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
    0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819,
    0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
    0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819,
    0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
    0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808,
    0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
    0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908,
    0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
    0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908,
    0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
    0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819,
    0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
    0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b,
    0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
    0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819,
    0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
    0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b,
    0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
    0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819,
    0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
    0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819,
    0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
    0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
};

inline constexpr uint32_t iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

inline constexpr uint32_t iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};
} // namespace iquant_detail

// -----------------------------------------------------------------------------
// Wave-22Y: single-element GGML decoders. dequant_row calls them with the host tables above and the Xe2 embedding
// lookup (xe2_iquant_gguf.hpp *_weight helpers) with the DeviceLut copies of the same tables, so host and device
// decode every element with one expression: bit-identical, since each value is a product of exact factors and nothing
// can contract. Formulas and FP32 operation order transcribe llama.cpp ggml-quants.c dequantize_row_* (b12588). Every
// read is bytewise: 17 / 22 / 33 / 56 / 66 / 74 / 82 / 98 / 110-byte blocks leave odd blocks unaligned.
// -----------------------------------------------------------------------------
namespace ggml_elem {

inline float f32_from_bits(uint32_t u) {
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

inline uint32_t rd_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// ggml_e8m0_to_fp32_half (MXFP4): 2^(e-128), the two denormal patterns for e < 2; 0xFF is not special (2^127).
inline float e8m0_half(uint8_t e) {
    return f32_from_bits(e < 2 ? (0x00200000u << e) : (uint32_t(e - 1) << 23));
}

// dequantize_row_mxfp8 scale: ggml_e8m0_to_fp32 (2^(e-127), e = 0 is the denormal 2^-127), quiet NaN for 0xFF.
inline float e8m0_full(uint8_t e) {
    return f32_from_bits(e == 0xFFu ? 0x7FC00000u : (e == 0 ? 0x00400000u : (uint32_t(e) << 23)));
}

// ggml_e4m3_to_fp32 (OCP E4M3FN): S.1111.111 is NaN, both zeros keep their sign, man * 2^-9 below the normals.
inline float e4m3fn(uint8_t q) {
    const uint32_t sign = uint32_t(q & 0x80u) << 24;
    const uint32_t exp = (uint32_t(q) >> 3) & 15u, man = q & 7u;
    if (exp == 15u && man == 7u) return f32_from_bits(sign | 0x7FC00000u);
    if (exp != 0u) return f32_from_bits(sign | ((exp + 120u) << 23) | (man << 20));
    const float v = static_cast<float>(man) * 0.001953125f;   // exact
    return sign ? -v : v;
}

// kvalues_mxfp4 (E2M1 doubled) without a table: magnitudes {0,1,2,3,4,6,8,12}; code 8 is +0 like the int8 table.
inline float mxfp4_code(uint32_t code) {
    const int mag = int((0xC8643210u >> (4u * (code & 7u))) & 15u);
    return static_cast<float>((code & 8u) ? -mag : mag);
}

// dequantize_row_mxfp4: element j < 16 is qs[j] & 15, element j + 16 is qs[j] >> 4; y = kvalue * d.
inline float mxfp4(const uint8_t* blk, int i) {
    const uint32_t q = blk[1 + (i & 15)];
    return mxfp4_code(i < 16 ? (q & 15u) : (q >> 4)) * e8m0_half(blk[0]);
}

// dequantize_row_mxfp8: y = e4m3(qs[j]) * d.
inline float mxfp8(const uint8_t* blk, int i) {
    return e4m3fn(blk[1 + i]) * e8m0_full(blk[0]);
}

// dequantize_row_q5_0: bit i of qh is element i's fifth bit; y = (q - 16) * d.
inline float q5_0(const uint8_t* blk, int i) {
    const uint32_t qh = rd_u32(blk + 2);
    const uint32_t q = blk[6 + (i & 15)];
    const int v = int((i < 16 ? (q & 15u) : (q >> 4)) | (((qh >> i) & 1u) << 4)) - 16;
    return static_cast<float>(v) * f16_bits_to_f32(rd_u16(blk));
}

inline float iq_sign(uint32_t signs, int j) { return (signs & (1u << j)) ? -1.0f : 1.0f; }

// The I-quants: r is the element of a 256-value block, ib its 32-value sub-block, l its 8-value group, j the lane.
// dequantize_row_iq2_xxs: y = d * (0.5 + s) * 0.25 * grid * sign.
inline float iq2_xxs(const uint8_t* blk, int r, const uint64_t* grid, const uint8_t* ksigns) {
    const int ib = r >> 5, l = (r >> 3) & 3, j = r & 7;
    const uint32_t aux1 = rd_u32(blk + 6 + 8 * ib);
    const float db = f16_bits_to_f32(rd_u16(blk)) * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    const uint32_t g = uint32_t(grid[blk[2 + 8 * ib + l]] >> (8 * j)) & 255u;
    return db * static_cast<float>(g) * iq_sign(ksigns[(aux1 >> (7 * l)) & 127u], j);
}

// dequantize_row_iq2_xs: 9-bit grid index + 7-bit sign index per uint16, one 4-bit scale per 16 values.
inline float iq2_xs(const uint8_t* blk, int r, const uint64_t* grid, const uint8_t* ksigns) {
    const int ib = r >> 5, l = (r >> 3) & 3, j = r & 7;
    const uint32_t qv = rd_u16(blk + 2 + 2 * (4 * ib + l));
    const uint32_t sc = blk[66 + ib];
    const float db = f16_bits_to_f32(rd_u16(blk)) * (0.5f + static_cast<float>(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
    const uint32_t g = uint32_t(grid[qv & 511u] >> (8 * j)) & 255u;
    return db * static_cast<float>(g) * iq_sign(ksigns[qv >> 9], j);
}

// dequantize_row_iq2_s: qs[32] grid low bits, signs[32], qh[8] two high bits per group, scales[8].
inline float iq2_s(const uint8_t* blk, int r, const uint64_t* grid) {
    const int ib = r >> 5, l = (r >> 3) & 3, j = r & 7;
    const uint32_t sc = blk[74 + ib];
    const float db = f16_bits_to_f32(rd_u16(blk)) * (0.5f + static_cast<float>(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
    const uint32_t idx = uint32_t(blk[2 + 4 * ib + l]) | ((uint32_t(blk[66 + ib]) << (8 - 2 * l)) & 0x300u);
    const uint32_t g = uint32_t(grid[idx] >> (8 * j)) & 255u;
    return db * static_cast<float>(g) * iq_sign(blk[34 + 4 * ib + l], j);
}

// dequantize_row_iq3_xxs: two 4-value grids per group, scale and four 7-bit sign indices in one uint32.
inline float iq3_xxs(const uint8_t* blk, int r, const uint32_t* grid, const uint8_t* ksigns) {
    const int ib = r >> 5, l = (r >> 3) & 3, j = r & 7;
    const uint32_t aux = rd_u32(blk + 66 + 4 * ib);
    const float db = f16_bits_to_f32(rd_u16(blk)) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    const uint32_t g = (grid[blk[2 + 8 * ib + 2 * l + (j >> 2)]] >> (8 * (j & 3))) & 255u;
    return db * static_cast<float>(g) * iq_sign(ksigns[(aux >> (7 * l)) & 127u], j);
}

// dequantize_row_iq3_s: 9-bit grid indices (qs + one qh bit), explicit sign bytes, odd 4-bit scales.
inline float iq3_s(const uint8_t* blk, int r, const uint32_t* grid) {
    const int ib = r >> 5, l = (r >> 3) & 3, j = r & 7, second = j >> 2;
    const uint32_t sc = blk[106 + ib / 2];
    const float db = f16_bits_to_f32(rd_u16(blk)) * static_cast<float>(1 + 2 * int((ib & 1) ? (sc >> 4) : (sc & 15u)));
    const uint32_t idx = uint32_t(blk[2 + 8 * ib + 2 * l + second]) |
                         ((uint32_t(blk[66 + ib]) << (8 - 2 * l - second)) & 256u);
    const uint32_t g = (grid[idx] >> (8 * (j & 3))) & 255u;
    return db * static_cast<float>(g) * iq_sign(blk[74 + 4 * ib + l], j);
}

// dequantize_row_iq1_m: the FP16 scale is spread over the top nibbles of four uint16 sub-scales; 3-bit sub-scales per
// 16 values; qh holds the grid index high bits and the delta sign of each 8-value group.
inline float iq1_m(const uint8_t* blk, int r, const uint64_t* grid) {
    const int ib = r >> 5, l = (r >> 3) & 3, j = r & 7;
    const uint32_t sc0 = rd_u16(blk + 48), sc1 = rd_u16(blk + 50), sc2 = rd_u16(blk + 52), sc3 = rd_u16(blk + 54);
    const uint16_t dbits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) |
                                                 (sc3 & 0xf000u));
    const uint32_t sc = rd_u16(blk + 48 + 2 * (ib / 2));
    const float dl = f16_bits_to_f32(dbits) * static_cast<float>(2 * int((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7u) + 1);
    const uint32_t qh = blk[32 + 2 * ib + (l >> 1)];
    const uint32_t idx = uint32_t(blk[4 * ib + l]) | (((l & 1) ? (qh << 4) : (qh << 8)) & 0x700u);
    const float delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
    const int8_t gv = static_cast<int8_t>(static_cast<uint8_t>(grid[idx] >> (8 * j)));
    return dl * (static_cast<float>(gv) + delta);
}

} // namespace ggml_elem

// Host/device row dequantizers for lazy-mmap PLE lookup (IQ4_NL primary, plus generic fallback)
inline void dequant_iq4_nl_row(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        const float d = f16_bits_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2;
        float* out = dst + static_cast<size_t>(b) * 32;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = qs[i];
            out[i]      = d * iq4nl_val(byte & 0x0F);
            out[i + 16] = d * iq4nl_val(byte >> 4);
        }
    }
}

inline void dequant_row(uint32_t wtype, const uint8_t* src, float* dst, int n,
                        const uint64_t* iq1s_grid = iquant_detail::iq1s_grid) {
    if (wtype == GGML_Q2_K || wtype == GGML_Q3_K) {
        if (n < 0 || n % 256 || (n && (!src || !dst)))
            throw std::invalid_argument("Q2_K/Q3_K dequant requires complete 256-element blocks");
        const size_t block_bytes = ggml_block_bytes(wtype);
        for (int b = 0; b < n / 256; ++b) {
            const uint8_t* block = src + static_cast<size_t>(b) * block_bytes;
            for (int i = 0; i < 256; ++i) {
                dst[256 * b + i] = wtype == GGML_Q2_K ? dequant_k23_value<GGML_Q2_K>(block, i)
                                                      : dequant_k23_value<GGML_Q3_K>(block, i);
            }
        }
        return;
    }
    if (wtype == GGML_Q2_0) {
        if (n < 0 || n % 64 || (n && (!src || !dst)))
            throw std::invalid_argument("Q2_0 dequant requires complete 64-element blocks");
        const int nb = n / 64;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 18;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint8_t* qs = blk + 2;
            float* out = dst + static_cast<size_t>(b) * 64;
            for (int j = 0; j < 64; ++j) {
                const int q = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
                out[j] = static_cast<float>(q - 1) * d;
            }
        }
        return;
    }
    if (wtype == GGML_PQ2_0 || wtype == GGML_PTQ1_0) {
        if (n < 0 || n % 128 || (n && (!src || !dst)))
            throw std::invalid_argument("PQ2_0/PTQ1_0 dequant requires complete 128-element blocks");
        constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
        const int nb = n / 128;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * (wtype == GGML_PQ2_0 ? 34u : 28u);
            float* out = dst + static_cast<size_t>(b) * 128;
            if (wtype == GGML_PQ2_0) {
                const float d = f16_bits_to_f32(rd_u16(blk));
                for (int j = 0; j < 128; ++j) {
                    const int q = (blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3;
                    out[j] = static_cast<float>(q - 1) * d;
                }
            } else {
                const float d = f16_bits_to_f32(rd_u16(blk + 26));
                size_t j = 0;
                constexpr size_t stages[3] = {32, 16, 8};
                for (size_t c : stages) {
                    for (; j + c <= 24u; j += c) {
                        for (size_t n = 0; n < 5; ++n) {
                            for (size_t m = 0; m < c; ++m) {
                                const uint8_t q = static_cast<uint8_t>(blk[j + m] * pow3[n]);
                                const int xi = (static_cast<uint16_t>(q) * 3) >> 8;
                                *out++ = static_cast<float>(xi - 1) * d;
                            }
                        }
                    }
                }
                for (size_t n = 0; n < 4; ++n) {
                    for (size_t h = 0; h < 2; ++h) {
                        const uint8_t q = static_cast<uint8_t>(blk[24 + h] * pow3[n]);
                        const int xi = (static_cast<uint16_t>(q) * 3) >> 8;
                        *out++ = static_cast<float>(xi - 1) * d;
                    }
                }
            }
        }
        return;
    }
    if (wtype == GGML_IQ1_S) {
        if (n < 0 || n % 256 || (n && (!src || !dst)))
            throw std::invalid_argument("IQ1_S dequant requires complete 256-element blocks");
        if (!iq1s_grid) throw std::invalid_argument("IQ1_S dequant requires iq1s_grid[2048]");
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 50;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint8_t* qs = blk + 2;
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = rd_u16(blk + 34 + 2 * ib);
                const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) |
                                         ((static_cast<uint32_t>(qh >> (3 * l)) & 7u) << 8);
                    const uint64_t grid = iq1s_grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t gv = static_cast<int8_t>((grid >> (8 * j)) & 255u);
                        out[ib * 32 + l * 8 + j] = dl * (static_cast<float>(gv) + delta);
                    }
                }
            }
        }
        return;
    }
    // Wave-22Y: the remaining GGML block formats, one ggml_elem decoder per element (the device lookup's expression).
    if (wtype == GGML_MXFP4 || wtype == GGML_MXFP8 || wtype == GGML_Q5_0 || wtype == GGML_IQ1_M ||
        wtype == GGML_IQ2_XXS || wtype == GGML_IQ2_XS || wtype == GGML_IQ2_S || wtype == GGML_IQ3_XXS ||
        wtype == GGML_IQ3_S) {
        const int qk = static_cast<int>(ggml_block_elems(wtype));
        if (n < 0 || n % qk || (n && (!src || !dst)))
            throw std::invalid_argument(std::string(ggml_type_name(wtype)) + " dequant requires complete " +
                                        std::to_string(qk) + "-element blocks");
        if (wtype == GGML_IQ1_M && !iq1s_grid) throw std::invalid_argument("IQ1_M dequant requires iq1s_grid[2048]");
        const size_t bb = ggml_block_bytes(wtype);
        auto rows = [&](auto elem) {
            for (int b = 0; b < n / qk; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * bb;
                float* out = dst + static_cast<size_t>(b) * static_cast<size_t>(qk);
                for (int i = 0; i < qk; ++i) out[i] = elem(blk, i);
            }
        };
        using namespace iquant_detail;
        switch (wtype) {
            case GGML_MXFP4:   rows([](const uint8_t* b, int i) { return ggml_elem::mxfp4(b, i); }); break;
            case GGML_MXFP8:   rows([](const uint8_t* b, int i) { return ggml_elem::mxfp8(b, i); }); break;
            case GGML_Q5_0:    rows([](const uint8_t* b, int i) { return ggml_elem::q5_0(b, i); }); break;
            case GGML_IQ1_M:   rows([&](const uint8_t* b, int i) { return ggml_elem::iq1_m(b, i, iq1s_grid); }); break;
            case GGML_IQ2_XXS:
                rows([](const uint8_t* b, int i) { return ggml_elem::iq2_xxs(b, i, iq2xxs_grid, ksigns_iq2xs); });
                break;
            case GGML_IQ2_XS:
                rows([](const uint8_t* b, int i) { return ggml_elem::iq2_xs(b, i, iq2xs_grid, ksigns_iq2xs); });
                break;
            case GGML_IQ2_S:   rows([](const uint8_t* b, int i) { return ggml_elem::iq2_s(b, i, iq2s_grid); }); break;
            case GGML_IQ3_XXS:
                rows([](const uint8_t* b, int i) { return ggml_elem::iq3_xxs(b, i, iq3xxs_grid, ksigns_iq2xs); });
                break;
            default:           rows([](const uint8_t* b, int i) { return ggml_elem::iq3_s(b, i, iq3s_grid); }); break;
        }
        return;
    }
    if (wtype == GGML_PLE_INT8_BF16) {
        const int nb = n / 128;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 130u;
            const float sc = bf16_bits_to_f32(rd_u16(blk + 128));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk);
            float* out = dst + static_cast<size_t>(b) * 128;
            for (int i = 0; i < 128; ++i) out[i] = static_cast<float>(qs[i]) * sc;
        }
        return;
    }
    if (wtype == GGML_IQ4_NL) {
        dequant_iq4_nl_row(src, dst, n);
        return;
    }
    if (wtype == GGML_F32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    if (wtype == GGML_F16) {
        for (int i = 0; i < n; ++i) dst[i] = f16_bits_to_f32(rd_u16(src + static_cast<size_t>(i) * 2));
        return;
    }
    if (wtype == GGML_BF16 || wtype == GGML_PLE_BF16_SHARDED) {
        for (int i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(rd_u16(src + static_cast<size_t>(i) * 2));
        return;
    }
    if (wtype == GGML_Q8_0) {
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 34;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            float* out = dst + static_cast<size_t>(b) * 32;
            for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(qs[i]);
        }
        return;
    }
    if (wtype == GGML_Q4_0) {
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 18;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint8_t* qs = blk + 2;
            float* out = dst + static_cast<size_t>(b) * 32;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = qs[i];
                out[i]      = d * static_cast<float>((byte & 0x0F) - 8);
                out[i + 16] = d * static_cast<float>((byte >> 4) - 8);
            }
        }
        return;
    }
    if (wtype == GGML_Q4_K) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 144;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const float dmin = f16_bits_to_f32(rd_u16(blk + 2));
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int grp = 0; grp < 4; ++grp) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(grp * 2 + 0, blk + 4, sc0, mn0);
                get_scale_min_k4(grp * 2 + 1, blk + 4, sc1, mn1);
                const float d0 = d * sc0, m0 = dmin * mn0;
                const float d1 = d * sc1, m1 = dmin * mn1;
                const uint8_t* q = blk + 16 + grp * 32;
                for (int l = 0; l < 32; ++l) {
                    out[grp * 64 + l]      = d0 * static_cast<float>(q[l] & 0x0F) - m0;
                    out[grp * 64 + 32 + l] = d1 * static_cast<float>(q[l] >> 4)   - m1;
                }
            }
        }
        return;
    }
    if (wtype == GGML_Q5_K) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 176;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const float dmin = f16_bits_to_f32(rd_u16(blk + 2));
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int grp = 0; grp < 4; ++grp) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(grp * 2 + 0, blk + 4, sc0, mn0);
                get_scale_min_k4(grp * 2 + 1, blk + 4, sc1, mn1);
                const float d0 = d * sc0, m0 = dmin * mn0;
                const float d1 = d * sc1, m1 = dmin * mn1;
                const uint8_t* q = blk + 48 + grp * 32;
                const uint8_t* hb = blk + 16;
                const uint8_t bit0 = static_cast<uint8_t>(1u << (grp * 2));
                const uint8_t bit1 = static_cast<uint8_t>(1u << (grp * 2 + 1));
                for (int l = 0; l < 32; ++l) {
                    int q0 = (q[l] & 0x0F) + ((hb[l] & bit0) ? 16 : 0);
                    int q1 = (q[l] >> 4)   + ((hb[l] & bit1) ? 16 : 0);
                    out[grp * 64 + l]      = d0 * static_cast<float>(q0) - m0;
                    out[grp * 64 + 32 + l] = d1 * static_cast<float>(q1) - m1;
                }
            }
        }
        return;
    }
    if (wtype == GGML_Q6_K) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 210;
            const float d = f16_bits_to_f32(rd_u16(blk + 208));
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t* ql = blk + half_idx * 64;
                const uint8_t* qh = blk + 128 + half_idx * 32;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192) + half_idx * 8;
                float* ho = out + half_idx * 128;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = ((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l]      >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    ho[l +  0] = d * sc[is + 0] * q1;
                    ho[l + 32] = d * sc[is + 2] * q2;
                    ho[l + 64] = d * sc[is + 4] * q3;
                    ho[l + 96] = d * sc[is + 6] * q4;
                }
            }
        }
        return;
    }
    if (wtype == GGML_IQ4_XS) {
        const int nb = n / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 136;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint16_t scales_h = rd_u16(blk + 2);
            const uint8_t* scales_l = blk + 4;
            float* out = dst + static_cast<size_t>(b) * 256;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = blk + 8 + ib * 16;
                for (int j = 0; j < 16; ++j) {
                    out[ib * 32 + j]      = dl * iq4nl_val(qs[j] & 0x0F);
                    out[ib * 32 + j + 16] = dl * iq4nl_val(qs[j] >> 4);
                }
            }
        }
        return;
    }
    throw std::runtime_error("dequant_row unsupported GGML type: " + std::to_string(wtype));
}

#endif // B70_GGUF_METADATA_ONLY

// -----------------------------------------------------------------------------
// GGUF Tensor & Unified ModelConfig
// -----------------------------------------------------------------------------

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
    const MappedFile* file_ptr = nullptr;
};

class GGUFFile;

// A layer-only tensor directory. Each view points directly into its source mmap.
struct Qwen4MtpWeights {
    std::unique_ptr<GGUFFile> gguf_source;
    std::vector<std::unique_ptr<MappedFile>> shards;
    std::unordered_map<std::string, TensorInfo> tensors;
    bool hf_layout = false; // HF RMSNorm weights need a unit offset at upload.

    const TensorInfo* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorInfo& require(const std::string& name) const {
        if (const auto* view = find(name)) return *view;
        throw std::runtime_error("Missing required --mtp-weights tensor: " + name);
    }
};

struct ModelConfig {
    std::string arch;
    std::string name;
    int n_layers = 0;
    int nextn_predict_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int vocab_size = 0;
    int max_ctx_train = 4096;
    int orig_ctx_len = 4096;

    int n_trunk_layers() const { return n_layers - nextn_predict_layers; }

    // MoE extensions (Gemma-4-26B-A4B, Qwen3.6-35B-A3B / qwen35moe, qwen3moe, qwen4exp)
    int expert_count = 0;
    int expert_used_count = 0;
    int expert_ff_len = 0;
    int expert_shared_ff_len = 0;
    float expert_weights_scale = 1.0f;

    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float rope_attn_factor = 1.0f;
    bool rope_neox = false;
    int bos_id = -1;
    int eos_id = -1;
    int eot_id = -1;
    std::vector<int32_t> control_token_ids;

    // Sliding attention and output transforms (Gemma 4 / Muse Glimmer).
    int swa_window = 0;
    int head_dim_swa = 0;
    int rope_dim_swa = 0;
    float rope_theta_swa = 10000.0f;
    float final_logit_softcap = 0.0f;
    float logit_scale = 1.0f;
    int shared_kv_layers = 0;
    int n_embd_per_layer = 0;
    std::vector<int> layer_kv_heads;
    std::vector<bool> layer_is_swa;

    // Qwen 3.5 / 3.6 / 3.8 / 4 hybrid Gated DeltaNet extensions
    int full_attn_interval = 4;
    void set_full_attn_interval(int64_t interval) {
        if (interval <= 0 || interval > std::numeric_limits<int>::max())
            throw std::runtime_error("Invalid full_attention_interval: " + std::to_string(interval));
        full_attn_interval = static_cast<int>(interval);
    }
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 32;
    int ssm_inner_size = 0;
    std::vector<bool> layer_is_recurrent;

    // Qwen 4 (qwen4exp) Hyper-Connections, QSA MQA Indexer, & PLE n-gram hash extensions
    int hc_mult = 0;
    int hc_low_rank = 0;
    int indexer_n_head = 0;
    int indexer_head_dim = 0;
    int indexer_top_k = 0;
    int indexer_kpool = 0;
    std::vector<int> compress_ratios;
    std::vector<int> rope_sections;

    std::vector<bool> layer_is_ple;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_n_heads = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = -1;
    int ple_image_token_id = 0;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    // HuggingFace Safetensors checkpoint metadata (BF16 and XeBit4)
    bool is_bf16_hf = false;
    bool is_xebit4_hf = false;
    bool hf_gdn_grouped = false; // HF interleaved GDN V-head ordering: h_k = (hv_offset + h_v) / (H_v / H_k)
    int had_seed = 101;
    int had_block = 128;

    // Wave-16B MLA + sparse MoE (deepseek2: DeepSeek-V2 / Coder-V2-Lite, GLM-4.7-Flash; glm4moelite). Semantics follow
    // llama.cpp src/models/deepseek2.cpp + llama-context.cpp (YaRN) so the absorbed-latent graph reproduces it.
    int head_dim_v = 0;                 // attention.value_length (as stored: 128 V2-Lite, 512 GLM absorbed width)
    int q_lora_rank = 0;                // 0: plain attn_q (V2-Lite); > 0: attn_q_a -> attn_q_a_norm -> attn_q_b
    int kv_lora_rank = 0;               // latent width (512)
    int key_length_mla = 0;             // per-head q/k width (nope + rope): key_length_mla, else key_length
    int value_length_mla = 0;           // per-head v width after W_vb: value_length_mla, else value_length
    int leading_dense_block_count = 0;  // blk.[0, n) use the dense ffn_{gate,up,down}
    int expert_shared_count = 0;
    int expert_gating_func = 0;         // 1 softmax, 2 sigmoid, 3 softmax_weight, 4 sqrt_softplus
    bool expert_weights_norm = false;
    int expert_group_count = 0;
    int expert_group_used_count = 0;
    std::string rope_scaling_type = "linear";   // none | linear | yarn | longrope
    float rope_freq_scale = 1.0f;       // 1 / rope.scaling.factor (1 when the type is none or no factor)
    float yarn_factor = 1.0f;           // rope.scaling.factor (1 when absent)
    int yarn_orig_ctx = 0;              // rope.scaling.original_context_length (else context_length)
    float yarn_log_mul = 0.0f;          // llama.cpp hparams.rope_yarn_log_mul: GGUF value / 0.1 for deepseek2
    float yarn_ext_factor = 0.0f;       // resolved: 1 for yarn, 0 otherwise (unless the file sets it)
    float yarn_attn_factor = 1.0f;      // resolved llama.cpp cparams.yarn_attn_factor (passed to ggml_rope_ext)
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    // Derived deepseek2 constants (finalize_config): the RoPE cos/sin multiplier ggml applies, and the kq scale.
    float mla_rope_mscale = 1.0f;       // attn_factor * (1 + 0.1 ln(1 / freq_scale)) when ext_factor != 0
    float mla_attn_scale = 0.0f;        // mscale^2 / sqrt(key_length_mla)

    bool is_mla_moe_arch() const { return arch == "deepseek2" || arch == "glm4moelite"; }
};

class GGUFFile {
public:
    MappedFile file;
    std::vector<std::unique_ptr<MappedFile>> extra_files;
    ModelConfig cfg;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, int64_t> meta_i;
    std::unordered_map<std::string, double> meta_f;
    std::unordered_map<std::string, std::string> meta_s;
    std::unordered_map<std::string, std::vector<int64_t>> meta_ia;
    std::unordered_map<std::string, std::vector<std::string>> meta_sa;
    uint64_t data_offset = 0;
    uint64_t alignment = 32;
    Qwen4MtpWeights mtp_override;

    // The cross-format implementation lives with the safetensors header parser.
    size_t load_mtp_override(const std::string& path);

    struct SingleFileOnly {};
    GGUFFile(const std::string& path, SingleFileOnly) : file(path) {
        parse_file(file, true);
        check_prism_version_present();
    }

    explicit GGUFFile(const std::string& path, const std::string& extra_ple_path = "")
        : file(path) {
        parse_file(file, true);
        discover_and_load_splits(path, extra_ple_path);
        check_prism_version_present();
        finalize_config();
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const TensorInfo& require(const std::string& name) const {
        const TensorInfo* t = find(name);
        if (!t) throw std::runtime_error("Missing required GGUF tensor: " + name);
        return *t;
    }

private:
    const MappedFile* cur_file_ = nullptr;
    size_t pos_ = 0;
    std::vector<int32_t> control_token_ids_;
    bool has_prism_metadata_ = false;

    void check_prism_version_present() const {
        if (has_prism_metadata_ && !meta_i.count("prism.hadamard.version"))
            throw std::runtime_error("missing prism.hadamard.version");
    }

    // GGUF wire types used by the Prism v1 metadata in llama.cpp PR #29077.
    static void check_prism_field_type(const std::string& key, uint32_t type) {
        int expected = -1;
        if (key == "prism.hadamard.version" || key == "prism.hadamard.block_size") expected = 4;
        else if (key == "prism.hadamard.gdn_v_grouped") expected = 7;
        else if (key == "prism.hadamard.transform" || key == "prism.hadamard.axis" ||
                 key == "prism.hadamard.sign_mode") expected = 8;
        else if (key == "prism.hadamard.weight_names" || key == "prism.hadamard.inverse_weight_names" ||
                 key == "prism.hadamard.sign_widths" || key == "prism.hadamard.sign_values") expected = 9;
        if (expected >= 0 && type != static_cast<uint32_t>(expected))
            throw std::runtime_error("invalid GGUF field type for " + key);
    }

    template <typename T>
    T read_pod() {
        if (sizeof(T) > cur_file_->size - pos_) throw std::runtime_error("GGUF truncated");
        T v{};
        std::memcpy(&v, cur_file_->data + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read_pod<uint64_t>();
        if (len > static_cast<uint64_t>(cur_file_->size - pos_)) throw std::runtime_error("GGUF string truncated");
        std::string s(reinterpret_cast<const char*>(cur_file_->data + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return s;
    }

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: throw std::runtime_error("Unknown GGUF scalar type: " + std::to_string(t));
        }
    }

    int64_t read_int_scalar(uint32_t t) {
        switch (t) {
            case 0:  return read_pod<uint8_t>();
            case 1:  return read_pod<int8_t>();
            case 2:  return read_pod<uint16_t>();
            case 3:  return read_pod<int16_t>();
            case 4:  return read_pod<uint32_t>();
            case 5:  return read_pod<int32_t>();
            case 7:  return read_pod<uint8_t>();
            case 10: return static_cast<int64_t>(read_pod<uint64_t>());
            case 11: return read_pod<int64_t>();
            default: throw std::runtime_error("Not an integer GGUF scalar type");
        }
    }

    void read_or_skip_array(const std::string& k, bool store_meta) {
        uint32_t at = read_pod<uint32_t>();
        uint64_t cnt = read_pod<uint64_t>();
        const bool prism_names = k == "prism.hadamard.weight_names" || k == "prism.hadamard.inverse_weight_names";
        const bool prism_signs = k == "prism.hadamard.sign_widths" || k == "prism.hadamard.sign_values";
        if ((prism_names && at != 8) || (prism_signs && at != 5))
            throw std::runtime_error("invalid GGUF array element type for " + k);
        const size_t min_element_bytes = at == 8 ? sizeof(uint64_t) : scalar_size(at);
        if (cnt > (cur_file_->size - pos_) / min_element_bytes)
            throw std::runtime_error("GGUF array truncated: " + k);
        if (at == 8) {
            const bool save_strings = store_meta && prism_names;
            std::vector<std::string> strings;
            if (save_strings) strings.reserve(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t len = read_pod<uint64_t>();
                if (len > static_cast<uint64_t>(cur_file_->size - pos_)) {
                    throw std::runtime_error("GGUF string array truncated");
                }
                if (save_strings) {
                    strings.emplace_back(reinterpret_cast<const char*>(cur_file_->data + pos_), static_cast<size_t>(len));
                }
                pos_ += static_cast<size_t>(len);
            }
            if (save_strings) meta_sa[k] = std::move(strings);
        } else if (store_meta && k == "tokenizer.ggml.token_type" && (at == 4 || at == 5)) {
            control_token_ids_.clear();
            for (uint64_t i = 0; i < cnt; ++i) {
                int64_t v = read_int_scalar(at);
                // LLAMA_TOKEN_TYPE_CONTROL == 3 (e.g. <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>)
                if (v == 3 && control_token_ids_.size() < 1024u) {
                    control_token_ids_.push_back(static_cast<int32_t>(i));
                }
            }
        } else if (store_meta && (cnt <= 512 || prism_signs) &&
                   (at == 0 || at == 1 || at == 2 || at == 3 || at == 4 || at == 5 || at == 7 || at == 10 || at == 11)) {
            std::vector<int64_t> arr;
            arr.reserve(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) arr.push_back(read_int_scalar(at));
            meta_ia[k] = std::move(arr);
        } else {
            pos_ += min_element_bytes * static_cast<size_t>(cnt);
        }
    }

    void parse_file(const MappedFile& mf, bool is_primary, bool is_ple_sidecar = false) {
        cur_file_ = &mf;
        if (mf.size < 24 || std::memcmp(mf.data, "GGUF", 4) != 0)
            throw std::runtime_error("Not a valid GGUF file");
        pos_ = 4;
        uint32_t ver = read_pod<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version: " + std::to_string(ver));
        uint64_t n_tensors = read_pod<uint64_t>();
        uint64_t n_kv = read_pod<uint64_t>();

        uint64_t file_align = 32;
        std::unordered_set<std::string> prism_keys;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t t = read_pod<uint32_t>();
            if (k.rfind("prism.hadamard.", 0) == 0) {
                has_prism_metadata_ = true;
                check_prism_field_type(k, t);
                if (!prism_keys.insert(k).second) throw std::runtime_error("duplicate GGUF field: " + k);
            }
            switch (t) {
                case 0: case 1: case 2: case 3: case 4: case 5: case 7: case 10: case 11: {
                    int64_t v = read_int_scalar(t);
                    if (k == "prism.hadamard.gdn_v_grouped" && v > 1)
                        throw std::runtime_error("invalid boolean for " + k);
                    if (k == "general.alignment") file_align = static_cast<uint64_t>(v);
                    if (is_primary || !meta_i.count(k)) meta_i[k] = v;
                    break;
                }
                case 6: {
                    float v = read_pod<float>();
                    if (is_primary || !meta_f.count(k)) meta_f[k] = v;
                    break;
                }
                case 12: {
                    double v = read_pod<double>();
                    if (is_primary || !meta_f.count(k)) meta_f[k] = v;
                    break;
                }
                case 8: {
                    std::string s = read_str();
                    if (s.size() <= 4096 && (is_primary || !meta_s.count(k))) meta_s[k] = std::move(s);
                    break;
                }
                case 9:
                    read_or_skip_array(k, is_primary || (!meta_ia.count(k) && !meta_sa.count(k)));
                    break;
                default:
                    throw std::runtime_error("Unknown GGUF kv type: " + std::to_string(t));
            }
        }

        if (file_align == 0 || (file_align & (file_align - 1)) != 0) {
            throw std::runtime_error("Invalid GGUF alignment (must be non-zero power of two)");
        }
        if (is_primary) alignment = file_align;

        if (n_tensors > static_cast<uint64_t>(mf.size / 16)) {
            throw std::runtime_error("GGUF n_tensors exceeds file capacity");
        }
        std::vector<TensorInfo> list;
        list.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_pod<uint32_t>();
            if (ti.n_dims == 0 || ti.n_dims > 4) {
                throw std::runtime_error("Invalid tensor n_dims=" + std::to_string(ti.n_dims) + " for " + ti.name);
            }
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                uint64_t dim = read_pod<uint64_t>();
                if (dim == 0) {
                    throw std::runtime_error("Zero tensor dimension for " + ti.name);
                }
                ti.ne[d] = dim;
            }
            ti.type = read_pod<uint32_t>();
            // Runtime row sizes can omit auxiliary data such as XeBit4's trailing d_row scales.
            if (ti.type >= GGML_Q8_0_P)
                throw std::runtime_error("Runtime-only GGUF tensor type " + std::to_string(ti.type) + " for " + ti.name);
            ti.offset = read_pod<uint64_t>();
            uint64_t rows = 1;
            for (uint32_t d = 1; d < 4; ++d) {
                if (ti.ne[d] > std::numeric_limits<uint64_t>::max() / rows) {
                    throw std::runtime_error("Tensor dimension overflow: " + ti.name);
                }
                rows *= ti.ne[d];
            }
            size_t rb = ggml_row_bytes(ti.type, ti.ne[0]);
            if (rb > 0 && rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / rb)) {
                throw std::runtime_error("Tensor byte size overflow: " + ti.name);
            }
            ti.nbytes = rb * static_cast<size_t>(rows);
            list.push_back(std::move(ti));
        }

        if (static_cast<uint64_t>(pos_) > std::numeric_limits<uint64_t>::max() - (file_align - 1)) {
            throw std::runtime_error("GGUF data offset overflow");
        }
        uint64_t d_off = (static_cast<uint64_t>(pos_) + file_align - 1) & ~(file_align - 1);
        if (is_primary) data_offset = d_off;

        for (auto& ti : list) {
            if (d_off > mf.size || ti.offset > mf.size - d_off || ti.nbytes > mf.size - d_off - ti.offset)
                throw std::runtime_error("Tensor out of bounds: " + ti.name);
            // An explicit PLE file may replace the token table, not base weights.
            const bool replace_ple_table = is_ple_sidecar && ti.name == "per_layer_token_embd.weight";
            if (tensors.count(ti.name) && !replace_ple_table)
                throw std::runtime_error("Duplicate GGUF tensor name: " + ti.name);
            ti.host_ptr = mf.data + d_off + ti.offset;
            ti.file_ptr = &mf;
            if (ti.name == "per_layer_token_embd.weight") {
                mf.advise_random(ti.host_ptr, ti.nbytes);
            }
            tensors[ti.name] = std::move(ti);
        }
    }

    void discover_and_load_splits(const std::string& primary_path, const std::string& extra_ple_path) {
        std::vector<std::string> loaded_paths;
        loaded_paths.push_back(primary_path);

        // Auto-discover sibling GGUF shards matching "*-NNNNN-of-MMMMM.gguf"
        // (e.g. Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -> -00002-of-00002.gguf)
        const std::string suffix = ".gguf";
        if (primary_path.size() > 20 &&
            primary_path.compare(primary_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            // Pattern length: "-00001-of-00002.gguf" = 20 chars
            const size_t pat_pos = primary_path.size() - 20;
            if (primary_path[pat_pos] == '-' &&
                primary_path.compare(pat_pos + 6, 4, "-of-") == 0) {
                auto parse5 = [&](size_t p) -> int {
                    int val = 0;
                    for (int i = 0; i < 5; ++i) {
                        char c = primary_path[p + i];
                        if (c < '0' || c > '9') return -1;
                        val = val * 10 + (c - '0');
                    }
                    return val;
                };
                int cur_idx = parse5(pat_pos + 1);
                int total_n = parse5(pat_pos + 10);
                if (cur_idx >= 1 && total_n >= 2 && total_n <= 99999) {
                    std::string prefix = primary_path.substr(0, pat_pos);
                    for (int s = 1; s <= total_n; ++s) {
                        if (s == cur_idx) continue;
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", s, total_n);
                        std::string sib = prefix + buf;
                        if (std::filesystem::exists(sib)) {
                            // Shard 2+ may hold lazy mmap PLE table; use random access advice on extra shards
                            auto mf = std::make_unique<MappedFile>(sib, true);
                            parse_file(*mf, false);
                            extra_files.push_back(std::move(mf));
                            loaded_paths.push_back(sib);
                        }
                    }
                }
            }
        }

        if (!extra_ple_path.empty()) {
            bool already = false;
            std::error_code ec;
            auto canon_extra = std::filesystem::weakly_canonical(extra_ple_path, ec);
            for (const auto& lp : loaded_paths) {
                if (lp == extra_ple_path || (!ec && std::filesystem::weakly_canonical(lp, ec) == canon_extra)) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                auto mf = std::make_unique<MappedFile>(extra_ple_path, true);
                parse_file(*mf, false, /*is_ple_sidecar=*/true);
                extra_files.push_back(std::move(mf));
            }
        }
    }

    // Wave-16B: deepseek2 / glm4moelite MLA + MoE hyper-parameters, resolved exactly as llama.cpp does
    // (llama_model_deepseek2::load_arch_hparams, llama_context YaRN setup, deepseek2 graph kq_scale).
    void finalize_mla_moe_config(const std::string& p) {
        auto gi = [&](const std::string& suffix, int def) -> int {
            auto it = meta_i.find(p + suffix);
            return it == meta_i.end() ? def : static_cast<int>(it->second);
        };
        auto gf = [&](const std::string& suffix, float def) -> float {
            auto it = meta_f.find(p + suffix);
            return it == meta_f.end() ? def : static_cast<float>(it->second);
        };
        auto has_f = [&](const std::string& suffix) { return meta_f.count(p + suffix) != 0; };

        cfg.head_dim_v = gi("attention.value_length", cfg.head_dim);
        cfg.q_lora_rank = gi("attention.q_lora_rank", 0);
        cfg.kv_lora_rank = gi("attention.kv_lora_rank", 0);
        // llama_hparams::is_mla(): both *_mla keys set; otherwise the MHA head sizes (key_length / value_length).
        const int k_mla = gi("attention.key_length_mla", 0);
        const int v_mla = gi("attention.value_length_mla", 0);
        const bool is_mla = (k_mla != 0 && v_mla != 0);
        cfg.key_length_mla = is_mla ? k_mla : cfg.head_dim;
        cfg.value_length_mla = is_mla ? v_mla : cfg.head_dim_v;
        cfg.leading_dense_block_count = gi("leading_dense_block_count", 0);
        cfg.expert_shared_count = gi("expert_shared_count", 0);
        cfg.expert_group_count = gi("expert_group_count", 0);
        cfg.expert_group_used_count = gi("expert_group_used_count", 0);
        cfg.expert_weights_norm = gi("expert_weights_norm", 0) != 0;
        cfg.expert_gating_func = gi("expert_gating_func", 0);
        int n_vocab = gi("vocab_size", 0);
        if (n_vocab == 0) {
            if (const TensorInfo* emb = find("token_embd.weight")) n_vocab = static_cast<int>(emb->ne[1]);
        }
        if (cfg.expert_gating_func == 0) {
            // llama.cpp: older DeepSeek-V2 / V2.5 GGUFs carry no gating key (softmax); GLM 4.7 Lite uses sigmoid.
            cfg.expert_gating_func = ((cfg.n_layers == 47 || cfg.n_layers == 48) && n_vocab == 154880) ? 2 : 1;
        }
        if (cfg.expert_shared_count > 0 && meta_i.count(p + "expert_shared_feed_forward_length") == 0)
            cfg.expert_shared_ff_len = cfg.expert_ff_len * cfg.expert_shared_count;

        // RoPE scaling (llama_model::load_hparams + llama_context): factor -> freq_scale, yarn -> ext_factor 1.
        if (auto it = meta_s.find(p + "rope.scaling.type"); it != meta_s.end()) cfg.rope_scaling_type = it->second;
        float factor = gf("rope.scaling.factor", 0.0f);
        if (factor == 0.0f) factor = gf("rope.scale_linear", 0.0f);
        cfg.yarn_factor = factor == 0.0f ? 1.0f : factor;
        cfg.rope_freq_scale = factor == 0.0f ? 1.0f : 1.0f / factor;
        if (cfg.rope_scaling_type == "none") cfg.rope_freq_scale = 1.0f;
        cfg.yarn_orig_ctx = cfg.orig_ctx_len > 0 ? cfg.orig_ctx_len : cfg.max_ctx_train;
        cfg.yarn_beta_fast = gf("rope.scaling.yarn_beta_fast", 32.0f);
        cfg.yarn_beta_slow = gf("rope.scaling.yarn_beta_slow", 1.0f);
        cfg.yarn_ext_factor = gf("rope.scaling.yarn_ext_factor", -1.0f);
        if (cfg.yarn_ext_factor < 0.0f) cfg.yarn_ext_factor = (cfg.rope_scaling_type == "yarn") ? 1.0f : 0.0f;
        // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]: the convert script stores 0.1 * mscale_all_dim; llama.cpp divides it out.
        cfg.yarn_log_mul = has_f("rope.scaling.yarn_log_multiplier") ? gf("rope.scaling.yarn_log_multiplier", 0.0f) / 0.1f
                                                                     : 0.0f;
        float attn_factor = gf("rope.scaling.yarn_attn_factor", 1.0f);
        if (cfg.yarn_ext_factor != 0.0f) {
            auto get_mscale = [](float scale, float mscale) {
                return scale <= 1.0f ? 1.0f : (0.1f * mscale * std::log(scale) + 1.0f);
            };
            const float f = 1.0f / cfg.rope_freq_scale;
            if (cfg.yarn_log_mul != 0.0f) {
                float mscale = 1.0f;
                const float mscale_all_dims = cfg.yarn_log_mul;
                if (mscale_all_dims != 1.0f) mscale = mscale_all_dims;   // special case for LLM_ARCH_DEEPSEEK2
                attn_factor = get_mscale(f, mscale) / get_mscale(f, mscale_all_dims);
            } else {
                attn_factor = get_mscale(f, 1.0f);
            }
            attn_factor *= 1.0f / (1.0f + 0.1f * std::log(f));
        }
        attn_factor *= cfg.rope_attn_factor;
        cfg.yarn_attn_factor = attn_factor;
        // ggml rope_yarn: cos/sin carry attn_factor * (1 + 0.1 ln(1 / freq_scale)) when ext_factor != 0.
        cfg.mla_rope_mscale = cfg.yarn_ext_factor != 0.0f
            ? attn_factor * (1.0f + 0.1f * std::log(1.0f / cfg.rope_freq_scale)) : attn_factor;
        // deepseek2 graph: undo the RoPE adjustment, then kq_scale = mscale^2 / sqrt(n_embd_head_k_mla).
        const float attn_factor_org = attn_factor * (1.0f + 0.1f * std::log(1.0f / cfg.rope_freq_scale));
        const float mscale = attn_factor_org * (1.0f + 0.1f * cfg.yarn_log_mul * std::log(1.0f / cfg.rope_freq_scale));
        cfg.mla_attn_scale = cfg.key_length_mla > 0
            ? 1.0f * mscale * mscale / std::sqrt(static_cast<float>(cfg.key_length_mla)) : 0.0f;
        cfg.rope_neox = false;   // LLAMA_ROPE_TYPE_NORM: interleaved pairs
    }

    void finalize_config() {
        cfg.arch = meta_s.count("general.architecture") ? meta_s["general.architecture"] : "llama";
        cfg.name = meta_s.count("general.name") ? meta_s["general.name"] : cfg.arch;
        const std::string p = cfg.arch + ".";

        // Native CLI and Wide readers use the original Inkling metadata namespace.
        // Keep the file's physical layer count intact for geometry validation.
        if (cfg.arch == "inkling2_loop") {
            for (const char* suffix : {"context_length", "embedding_length", "block_count", "vocab_size_unpadded"}) {
                const auto src = meta_i.find(p + suffix);
                if (src == meta_i.end()) continue;
                const int64_t value = src->second;
                const auto [dst, inserted] = meta_i.try_emplace(std::string("inkling2.") + suffix, value);
                if (!inserted && dst->second != value)
                    throw std::runtime_error(std::string("Conflicting Inkling metadata for ") + suffix);
            }
        }

        auto gi = [&](const std::string& suffix, int def) -> int {
            auto it = meta_i.find(p + suffix);
            if (it == meta_i.end()) return def;
            if (has_prism_metadata_ && (it->second < std::numeric_limits<int>::min() ||
                                       it->second > std::numeric_limits<int>::max()))
                throw std::runtime_error("Prism model integer out of range: " + p + suffix);
            return static_cast<int>(it->second);
        };
        auto gf = [&](const std::string& suffix, float def) -> float {
            auto it = meta_f.find(p + suffix);
            return it == meta_f.end() ? def : static_cast<float>(it->second);
        };

        cfg.n_layers = gi("block_count", 0);
        cfg.nextn_predict_layers = gi("nextn_predict_layers", 0);
        // Wave-16B: qwen35 / qwen35moe GGUFs with an embedded MTP block but no nextn_predict_layers key (41-layer files)
        // would otherwise look for the trunk's blk.<n-1>.attn_norm.weight.
        if ((cfg.arch == "qwen35" || cfg.arch == "qwen35moe") && cfg.nextn_predict_layers == 0 && cfg.n_layers > 1) {
            const std::string last = "blk." + std::to_string(cfg.n_layers - 1) + ".";
            if (find(last + "nextn.eh_proj.weight") && !find(last + "attn_norm.weight")) cfg.nextn_predict_layers = 1;
        }
        if (has_prism_metadata_ && (cfg.n_layers <= 0 || static_cast<size_t>(cfg.n_layers) > tensors.size() ||
                                   cfg.nextn_predict_layers < 0 || cfg.nextn_predict_layers >= cfg.n_layers))
            throw std::runtime_error("invalid Prism model layer counts");
        cfg.n_embd = gi("embedding_length", 0);
        cfg.n_ff = gi("feed_forward_length", 0);
        cfg.n_heads = gi("attention.head_count", 0);
        cfg.n_kv_heads = gi("attention.head_count_kv", cfg.n_heads);
        cfg.head_dim = gi("attention.key_length", cfg.n_heads > 0 ? cfg.n_embd / cfg.n_heads : 0);
        cfg.rope_dim = gi("rope.dimension_count", cfg.head_dim);
        cfg.max_ctx_train = gi("context_length", 4096);
        cfg.orig_ctx_len = gi("rope.scaling.original_context_length", cfg.max_ctx_train);

        cfg.expert_count = gi("expert_count", 0);
        cfg.expert_used_count = gi("expert_used_count", 0);
        cfg.expert_ff_len = gi("expert_feed_forward_length", cfg.n_ff);
        if (cfg.expert_ff_len == 0) {
            if (auto it = meta_ia.find(p + "expert_feed_forward_length"); it != meta_ia.end() && !it->second.empty()) {
                cfg.expert_ff_len = static_cast<int>(it->second[0]);
            }
        }
        if (cfg.arch == "nemochonk") {
            // Per-block arrays with zeros for blocks that lack the part: the scalar is the first non-zero entry.
            auto first_nonzero = [&](const char* suffix, int& out) {
                const auto it = meta_ia.find(p + suffix);
                if (it == meta_ia.end()) return;
                for (int64_t v : it->second)
                    if (v > 0 && v <= std::numeric_limits<int>::max()) { out = static_cast<int>(v); return; }
            };
            first_nonzero("feed_forward_length", cfg.n_ff);
            first_nonzero("expert_feed_forward_length", cfg.expert_ff_len);
            first_nonzero("attention.head_count_kv", cfg.n_kv_heads);
        }
        cfg.expert_shared_ff_len = gi("expert_shared_feed_forward_length", cfg.expert_ff_len);
        cfg.expert_weights_scale = gf("expert_weights_scale", 1.0f);

        cfg.rms_eps = gf("attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.rope_theta = gf("rope.freq_base", 10000.0f);
        cfg.rope_attn_factor = gf("rope.scaling.attn_factor", 1.0f);

        cfg.rope_neox = (cfg.arch == "qwen2" || cfg.arch == "qwen3" || cfg.arch == "qwen3moe" ||
                         cfg.arch == "phi3" || cfg.arch == "gemma4" ||
                         cfg.arch == "qwen35" || cfg.arch == "qwen35moe" ||
                         cfg.arch == "qwen4exp");

        // Gemma 4 and Muse Glimmer per-layer arrays & parameters
        cfg.swa_window = gi("attention.sliding_window", 0);
        cfg.head_dim_swa = gi("attention.key_length_swa", cfg.head_dim);
        cfg.rope_dim_swa = gi("rope.dimension_count_swa", cfg.head_dim_swa);
        cfg.rope_theta_swa = gf("rope.freq_base_swa", cfg.arch == "muse-glimmer" ? cfg.rope_theta : 10000.0f);
        cfg.final_logit_softcap = gf("final_logit_softcapping", 0.0f);
        if (cfg.arch == "muse-glimmer") cfg.logit_scale = gf("logit_scale", 1.0f);
        cfg.shared_kv_layers = gi("attention.shared_kv_layers", 0);
        cfg.n_embd_per_layer = gi("embedding_length_per_layer_input", 0);

        cfg.layer_kv_heads.assign(cfg.n_layers, cfg.n_kv_heads);
        if (auto it = meta_ia.find(p + "attention.head_count_kv"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_kv_heads[l] = static_cast<int>(it->second[l]);
            // nemochonk block 0 is recurrent (0 KV heads); its n_kv_heads was resolved above.
            if (!cfg.layer_kv_heads.empty() && cfg.arch != "nemochonk") cfg.n_kv_heads = cfg.layer_kv_heads[0];
        }
        cfg.layer_is_swa.assign(cfg.n_layers, false);
        if (auto it = meta_ia.find(p + "attention.sliding_window_pattern"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_is_swa[l] = (it->second[l] != 0);
        }

        // Qwen 3.5 / 3.6 / 3.8 / 4 hybrid Gated DeltaNet parameters
        if (auto it = meta_i.find(p + "full_attention_interval"); it != meta_i.end())
            cfg.set_full_attn_interval(it->second);
        cfg.ssm_conv_kernel = gi("ssm.conv_kernel", 4);
        cfg.ssm_state_size = gi("ssm.state_size", 128);
        cfg.ssm_group_count = gi("ssm.group_count", 16);
        cfg.ssm_time_step_rank = gi("ssm.time_step_rank", 32);
        cfg.ssm_inner_size = gi("ssm.inner_size", 0);
        cfg.layer_is_recurrent.assign(cfg.n_layers, false);
        if (cfg.arch == "qwen35" || cfg.arch == "qwen35moe" || cfg.arch == "qwen4exp") {
            const int n_trunk = cfg.n_trunk_layers();
            if (auto it = meta_ia.find(p + "attention.recurrent_layers"); it != meta_ia.end()) {
                for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                    cfg.layer_is_recurrent[l] = (it->second[l] != 0);
            } else {
                for (int l = 0; l < cfg.n_layers; ++l)
                    cfg.layer_is_recurrent[l] = (l < n_trunk) && ((l + 1) % cfg.full_attn_interval != 0);
            }
        }

        // Qwen 4 (qwen4exp) Hyper-Connections, QSA Indexer, & PLE n-gram hash parameters
        cfg.hc_mult = gi("hyper_connection.count", 0);
        cfg.hc_low_rank = gi("hyper_connection.low_rank", 0);
        cfg.indexer_n_head = gi("attention.indexer.head_count", 0);
        cfg.indexer_head_dim = gi("attention.indexer.key_length", 0);
        cfg.indexer_top_k = gi("attention.indexer.top_k", 0);

        cfg.compress_ratios.assign(cfg.n_layers, 0);
        if (auto it = meta_ia.find(p + "attention.compress_ratios"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l) {
                cfg.compress_ratios[l] = static_cast<int>(it->second[l]);
                if (cfg.compress_ratios[l] > 0 && cfg.indexer_kpool == 0)
                    cfg.indexer_kpool = cfg.compress_ratios[l];
            }
        } else if (int r_scalar = gi("attention.compress_ratios", 0); r_scalar > 0) {
            cfg.compress_ratios.assign(cfg.n_layers, r_scalar);
            cfg.indexer_kpool = r_scalar;
        }
        if (auto it = meta_ia.find(p + "rope.dimension_sections"); it != meta_ia.end()) {
            cfg.rope_sections.reserve(it->second.size());
            for (int64_t v : it->second) cfg.rope_sections.push_back(static_cast<int>(v));
        }

        cfg.layer_is_ple.assign(cfg.n_layers, false);
        if (auto it = meta_ia.find(p + "ple.layers"); it != meta_ia.end() && !it->second.empty()) {
            for (int64_t il : it->second) {
                if (il >= 0 && il < cfg.n_layers) cfg.layer_is_ple[static_cast<size_t>(il)] = true;
            }
            cfg.ple_ngram_size = gi("ple.ngram_size", 0);
            cfg.ple_heads_per_ngram = gi("ple.heads_per_ngram", 0);
            cfg.ple_n_heads = (cfg.ple_ngram_size > 1) ? (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram : 0;
            cfg.ple_conv_kernel = gi("ple.conv_kernel", 0);
            cfg.ple_eos_token_id = gi("ple.eos_token_id", -1);
            cfg.ple_image_token_id = gi("ple.image_token_id", 0);

            if (auto mit = meta_ia.find(p + "ple.layer_multipliers"); mit != meta_ia.end()) {
                cfg.ple_layer_multipliers.reserve(mit->second.size());
                for (int64_t v : mit->second) cfg.ple_layer_multipliers.push_back(static_cast<uint64_t>(v));
            }
            if (auto oit = meta_ia.find(p + "ple.head_offsets"); oit != meta_ia.end()) {
                cfg.ple_head_offsets.reserve(oit->second.size());
                for (int64_t v : oit->second) {
                    if (v < 0 || static_cast<uint64_t>(v) > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("PLE head_offsets value out of uint32 range");
                    }
                    cfg.ple_head_offsets.push_back(static_cast<uint32_t>(v));
                }
            }
            if (auto vit = meta_ia.find(p + "ple.head_vocab_sizes"); vit != meta_ia.end()) {
                cfg.ple_head_vocab_sizes.reserve(vit->second.size());
                for (int64_t v : vit->second) {
                    if (v <= 0 || static_cast<uint64_t>(v) > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("PLE head_vocab_sizes value out of valid positive uint32 range");
                    }
                    cfg.ple_head_vocab_sizes.push_back(static_cast<uint32_t>(v));
                }
            }
        }

        if (const TensorInfo* emb = find("token_embd.weight")) {
            cfg.vocab_size = static_cast<int>(emb->ne[1]);
        }

        if (cfg.is_mla_moe_arch()) finalize_mla_moe_config(p);

        if (meta_i.count("tokenizer.ggml.bos_token_id")) cfg.bos_id = static_cast<int>(meta_i["tokenizer.ggml.bos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eos_token_id")) cfg.eos_id = static_cast<int>(meta_i["tokenizer.ggml.eos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eot_token_id")) cfg.eot_id = static_cast<int>(meta_i["tokenizer.ggml.eot_token_id"]);
        cfg.control_token_ids = control_token_ids_;
    }
};

// Lossless F32 -> BF16 certification: returns true iff every FP32 element has zero lower 16 bits
// ((u32 & 0xFFFF) == 0), guaranteeing 0-ULP bit-identical IEEE-754 round-trip via hi16 packing.
inline bool certify_f32_exact_bf16(const uint8_t* src, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i * 4u, 4u);
        if ((bits & 0xFFFFu) != 0u) return false;
    }
    return true;
}

inline void pack_f32_to_bf16_exact(const uint8_t* src, uint16_t* dst, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i * 4u, 4u);
        dst[i] = static_cast<uint16_t>(bits >> 16);
    }
}

// Build strictly ascending deduplicated MTP draft shortlist of exact size min(target_size, vocab_size).
// Includes all valid special/control token IDs in [0, vocab_size) plus lowest-ID (highest-frequency BPE) tokens.
inline std::vector<int32_t> build_mtp_shortlist_ids(
    int vocab_size, int target_size, const std::vector<int32_t>& special_ids
) {
    if (vocab_size <= 0 || target_size <= 0) return {};
    const int S = std::min(target_size, vocab_size);
    std::vector<int32_t> specials;
    specials.reserve(special_ids.size());
    for (int32_t id : special_ids) {
        if (id >= 0 && id < vocab_size) specials.push_back(id);
    }
    std::sort(specials.begin(), specials.end());
    specials.erase(std::unique(specials.begin(), specials.end()), specials.end());
    if (static_cast<int>(specials.size()) > S) {
        specials.resize(static_cast<size_t>(S));
    }

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(S));
    const int need_low = S - static_cast<int>(specials.size());
    int low_added = 0;
    size_t sp_idx = 0;
    for (int32_t id = 0; id < vocab_size && low_added < need_low; ++id) {
        while (sp_idx < specials.size() && specials[sp_idx] < id) ++sp_idx;
        if (sp_idx < specials.size() && specials[sp_idx] == id) continue;
        out.push_back(id);
        ++low_added;
    }
    for (int32_t id : specials) out.push_back(id);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace b70
