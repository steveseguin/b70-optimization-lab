#pragma once
// kernels/quant/xe2_iq4_swar.hpp — Isolated default-OFF 3-way IQ4_NL / IQ4_XS decode comparator (#693).
//
// Attribution (MIT): Table-free 8-nibble SWAR IQ4_NL/IQ4_XS decoding concept inspired by
// ggml / llama.cpp PR #35201 (MIT License, Georgi Gerganov & ggml contributors).
//
// Env-free and stateless (0 getenv()/env_*(), 0 mutable global/static state) so
// arcane_kernel_gate.py env-check --strict-allowlist remains 100% clean.
// Works identically in pure C++20 host mode (-DB70_SHARED_HOST_ONLY) and SYCL GPU mode.
//
// Provides all three exact IQ4_NL / IQ4_XS decodes side-by-side:
//   1. Iq4DecodeVariant::DeviceLut     — canonical 16-byte lookup table (xe2_iquant_gguf.hpp:39-41)
//   2. Iq4DecodeVariant::InklingConst  — packed 2x uint64_t constant codebook (xe2_inkling_ops.hpp:278-289)
//   3. Iq4DecodeVariant::SwarTableFree — zero-LUT, zero-multiply, zero-branch 8-nibble packed 32-bit SWAR
//
// All three variants preserve exact lane visitation order, exact IQ4_XS block scale math
// (db = f16_to_f32(d) * float(ls - 32)), and exact FP32 accumulation (no DP4A in Lossless).
// Does NOT modify xe2_iquant_gguf.hpp defaults.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#endif

namespace b70::iq4_swar {

inline constexpr int kIq4XsBlockElems = 256;
inline constexpr size_t kIq4XsBlockBytes = 136;

// Canonical GGML IQ4_NL 16-entry signed codebook (identical to xe2_iquant_gguf.hpp:39-41).
inline constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

enum class Iq4DecodeVariant : uint8_t {
    DeviceLut = 0,
    InklingConst = 1,
    SwarTableFree = 2
};

inline constexpr const char* variant_name(Iq4DecodeVariant v) noexcept {
    switch (v) {
        case Iq4DecodeVariant::DeviceLut: return "DeviceLut";
        case Iq4DecodeVariant::InklingConst: return "InklingConst";
        case Iq4DecodeVariant::SwarTableFree: return "SwarTableFree";
    }
    return "Unknown";
}

struct Iq4NlLut {
    int8_t iq4nl[16];
};

inline constexpr Iq4NlLut make_canonical_lut() noexcept {
    Iq4NlLut lut{};
    for (int i = 0; i < 16; ++i) lut.iq4nl[i] = kValuesIq4Nl[i];
    return lut;
}

inline constexpr uint16_t load_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

inline constexpr uint32_t load_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

// IEEE-754 binary16 -> binary32 conversion preserving signed zero, subnormals, +/-Inf, and NaN.
inline float f16_bits_to_f32(uint16_t h) noexcept {
#ifndef B70_SHARED_HOST_ONLY
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --e;
            }
            mant &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (mant << 13u);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return std::bit_cast<float>(bits);
#endif
}

// Variant 1: Canonical DeviceLut single-nibble decode.
inline constexpr int8_t decode_nibble_lut(uint8_t nibble, const Iq4NlLut* lut) noexcept {
    return lut->iq4nl[nibble & 15u];
}

// Variant 2: Inkling packed 2x uint64_t constant codebook (xe2_inkling_ops.hpp:278-289).
inline constexpr int8_t decode_nibble_inkling_const(uint8_t nibble) noexcept {
    constexpr uint64_t lo = 0xF6EADDCFBFAD9881ull;
    constexpr uint64_t hi = 0x7159453526190D01ull;
    const unsigned i = static_cast<unsigned>(nibble & 15u);
    return static_cast<int8_t>(static_cast<uint8_t>(((i & 8u) ? hi : lo) >> (8u * (i & 7u))));
}

// Variant 3: Table-free 4-lane-per-u32 SWAR decode (zero LUTs, zero multiplies, zero branches,
// zero cross-lane carries). Input `x4` holds 4 nibbles in 4 byte lanes (x4 & 0x0f0f0f0fu).
// Returns 4 signed int8_t codebook values packed in 4 byte lanes of a uint32_t.
inline constexpr uint32_t decode_4nibbles_swar(uint32_t x4) noexcept {
    const uint32_t q = x4 & 0x0f0f0f0fu;
    const uint32_t b3 = (q >> 3u) & 0x01010101u;
    // Reflect q into symmetric magnitude index m in [0..7]: m = (q < 8) ? (7 - q) : (q - 8).
    const uint32_t b3_x7 = (b3 << 3u) - b3;
    const uint32_t m = (q ^ b3_x7 ^ 0x07070707u) & 0x07070707u;

    const uint32_t b0 = m & 0x01010101u;
    const uint32_t b1 = (m >> 1u) & 0x01010101u;
    const uint32_t b2 = (m >> 2u) & 0x01010101u;
    const uint32_t b01 = b0 & b1;
    const uint32_t b20 = b2 & b0;
    const uint32_t b21 = b2 & b1;
    const uint32_t b210 = b21 & b0;

    // Positive half f_pos(m) = [1, 13, 25, 38, 53, 69, 89, 113] (exact Mobius polynomial over Z/256Z):
    //   1 + 12*m + 4*b2 + b01 + 4*b20 + 12*b21 + 7*b210
    const uint32_t pos = (0x01010101u - b210) +
                         (m << 3u) + (m << 2u) +
                         (b2 << 2u) + b01 + (b20 << 2u) +
                         (b21 << 3u) + (b21 << 2u) + (b210 << 3u);

    // Asymmetry delta d(m) = (-f_neg(m)) - f_pos(m) = [9, 9, 10, 11, 12, 14, 15, 14]:
    //   9 + b1 + b01 + 3*b2 + 2*b20 + 2*b21 - 4*b210
    const uint32_t d = (0x09090909u - (b210 << 2u)) +
                       b1 + b01 + (b2 << 1u) + b2 + (b20 << 1u) + (b21 << 1u);

    // Branchless carry-free lane mask: 0xff for q < 8 (neg_flag == 1), 0x00 for q >= 8.
    const uint32_t neg_flag = b3 ^ 0x01010101u;
    const uint32_t neg_msb = neg_flag << 7u;
    const uint32_t neg_mask = neg_msb | (neg_msb - neg_flag);

    // Magnitude in [1..127]; two's-complement negate strictly on q < 8 lanes (zero carry between bytes).
    const uint32_t mag = pos + (d & neg_mask);
    return (mag ^ neg_mask) + neg_flag;
}

// Packed 8-nibble SWAR result for one 32-bit word of 4 IQ4_XS bytes:
//   lo4 holds decoded signed int8_t for low nibbles of bytes [0..3],
//   hi4 holds decoded signed int8_t for high nibbles of bytes [0..3].
struct Swar8Nibbles {
    uint32_t lo4;
    uint32_t hi4;

    constexpr int8_t lo(int idx) const noexcept {
        return static_cast<int8_t>(static_cast<uint8_t>((lo4 >> (8u * static_cast<unsigned>(idx))) & 0xffu));
    }
    constexpr int8_t hi(int idx) const noexcept {
        return static_cast<int8_t>(static_cast<uint8_t>((hi4 >> (8u * static_cast<unsigned>(idx))) & 0xffu));
    }
};

inline constexpr Swar8Nibbles decode_8nibbles_swar(uint32_t packed_4bytes) noexcept {
    return Swar8Nibbles{
        decode_4nibbles_swar(packed_4bytes & 0x0f0f0f0fu),
        decode_4nibbles_swar((packed_4bytes >> 4u) & 0x0f0f0f0fu)
    };
}

// Compile-time proof that all 3 variants agree bit-for-bit across all 16 nibble values!
static_assert([]() constexpr {
    constexpr Iq4NlLut lut = make_canonical_lut();
    for (uint32_t i = 0; i < 16u; ++i) {
        const int8_t a = decode_nibble_lut(static_cast<uint8_t>(i), &lut);
        const int8_t b = decode_nibble_inkling_const(static_cast<uint8_t>(i));
        const uint32_t w = decode_4nibbles_swar(i);
        const int8_t c = static_cast<int8_t>(static_cast<uint8_t>(w & 0xffu));
        if (a != kValuesIq4Nl[i] || b != a || c != a) return false;
    }
    return true;
}(), "xe2_iq4_swar: all 3 IQ4_NL decode variants must match kValuesIq4Nl exactly");

// Exact IQ4_XS sub-block visitation matching xe2_iquant_gguf.hpp:388-403 lane order:
//   lane in [0..15]: ib = lane >> 1 (sub-block 0..7), lh = lane & 1 (half 0..1).
//   Visits 16 elements in exact (lo, hi) interleaved order for j = 0..7, multiplying
//   each signed int8_t codebook value by `db = f16_to_f32(d) * float(ls - 32)`.
template <Iq4DecodeVariant Variant, typename Visit>
inline void visit_iq4_xs_lane(const uint8_t* blk,
                              const Iq4NlLut* lut,
                              int k0,
                              int lane,
                              Visit&& visit) noexcept {
    const int ib = lane >> 1;
    const int lh = lane & 1;
    const float d = f16_bits_to_f32(load_u16_le(blk));
    const uint16_t sh = load_u16_le(blk + 2);
    const uint8_t sl = blk[4 + ib / 2];
    const int ls = ((sl >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const float db = d * static_cast<float>(ls - 32);
    const uint8_t* qbase = blk + 8 + ib * 16 + lh * 8;

    if constexpr (Variant == Iq4DecodeVariant::DeviceLut) {
        for (int j = 0; j < 8; ++j) {
            const uint8_t q = qbase[j];
            visit(k0 + ib * 32 + lh * 8 + j, db * static_cast<float>(decode_nibble_lut(q & 15u, lut)));
            visit(k0 + ib * 32 + 16 + lh * 8 + j, db * static_cast<float>(decode_nibble_lut(q >> 4u, lut)));
        }
    } else if constexpr (Variant == Iq4DecodeVariant::InklingConst) {
        for (int j = 0; j < 8; ++j) {
            const uint8_t q = qbase[j];
            visit(k0 + ib * 32 + lh * 8 + j, db * static_cast<float>(decode_nibble_inkling_const(q & 15u)));
            visit(k0 + ib * 32 + 16 + lh * 8 + j, db * static_cast<float>(decode_nibble_inkling_const(q >> 4u)));
        }
    } else {
        // Two 32-bit packed loads = 8 bytes = 16 nibbles decoded in two 8-nibble SWAR calls,
        // preserving exact lane visitation order (j = 0..7, lo then hi) for 0-ULP FP32 parity!
        const Swar8Nibbles s0 = decode_8nibbles_swar(load_u32_le(qbase));
        for (int j = 0; j < 4; ++j) {
            visit(k0 + ib * 32 + lh * 8 + j, db * static_cast<float>(s0.lo(j)));
            visit(k0 + ib * 32 + 16 + lh * 8 + j, db * static_cast<float>(s0.hi(j)));
        }
        const Swar8Nibbles s1 = decode_8nibbles_swar(load_u32_le(qbase + 4));
        for (int j = 0; j < 4; ++j) {
            visit(k0 + ib * 32 + lh * 8 + 4 + j, db * static_cast<float>(s1.lo(j)));
            visit(k0 + ib * 32 + 16 + lh * 8 + 4 + j, db * static_cast<float>(s1.hi(j)));
        }
    }
}

// Host FP32 GEMV / GEMM reference matching exact SG=16 lane accumulation + subgroup reduction order.
template <Iq4DecodeVariant Variant>
inline void gemm_iq4_xs_host(const uint8_t* W,
                             const float* X,
                             float* Y,
                             int N,
                             int K,
                             int M,
                             const float* bias,
                             bool add_to_y,
                             const Iq4NlLut* lut) noexcept {
    const int nblocks = K / kIq4XsBlockElems;
    const size_t row_stride = static_cast<size_t>(nblocks) * kIq4XsBlockBytes;
    for (int m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* row = W + static_cast<size_t>(n) * row_stride;
            float lane_acc[16] = {};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * kIq4XsBlockBytes;
                const int k0 = b * kIq4XsBlockElems;
                for (int lane = 0; lane < 16; ++lane) {
                    float acc = lane_acc[lane];
                    visit_iq4_xs_lane<Variant>(blk, lut, k0, lane, [&](int k, float w) noexcept {
                        acc += w * xm[k];
                    });
                    lane_acc[lane] = acc;
                }
            }
            float sum = 0.0f;
            for (int lane = 0; lane < 16; ++lane) sum += lane_acc[lane];
            if (bias) sum += bias[n];
            ym[n] = add_to_y ? (ym[n] + sum) : sum;
        }
    }
}

} // namespace b70::iq4_swar
