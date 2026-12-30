#pragma once
// kernels/quant/fitq2_conformance.hpp — Stage 1 isolated, strictly default-OFF, env-free,
// stateless pure-C++20 normative FITQ 2.0 conformance implementation (#687).
//
// Normative specification & attribution:
//   Pinned to Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8
//   (FORMAT.md, check_spec_20.py, reader2/fitq_codec.py, reader2/fitq_golden.py;
//   Apache-2.0 software / CC-BY-4.0 specification attribution to Morrowmake / FITQ 2.0).
//   Zero external dependencies; zero edits to GGUF, XeBit4, K-quant, or Lossless paths.
//
// Kernel-gate purity:
//   0 getenv()/env_*() calls, 0 mutable global/static state (arcane_kernel_gate.py clean).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace b70::fitq2 {

inline constexpr std::string_view kFitq2PinnedCommit = "d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8";
inline constexpr uint32_t kFitq2ContainerVersion = 2u;
inline constexpr uint32_t kFitq2TileDim = 16u;
inline constexpr uint32_t kFitq2TileVals = 256u;
inline constexpr uint32_t kFitq2DefaultA8BlockSize = 128u;
inline constexpr float kFitq2A8AmaxFloor = 1.0e-8f;
inline constexpr uint32_t kFitq2TensorAlignBytes = 256u;
inline constexpr uint32_t kFitq2ShardAlignBytes = 16384u;

// Frozen FITQ 2.0 wrapping 32-bit phase hash constants (FORMAT.md Section 2).
inline constexpr std::array<uint32_t, 4> kFitq2HashK0 = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
inline constexpr std::array<uint32_t, 4> kFitq2HashK1 = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

enum class Fitq2ModeId : uint8_t {
    Q2 = 1,
    Q3 = 2,
    Q4 = 3,
    U4_V8 = 16,
    V16_TERN = 17,
    V16_LIN = 19,
};

enum class Fitq2Status : uint8_t {
    Ok = 0,
    LegacyV1CodeRejected = 1,
    UnknownCode = 2,
    InvalidRingGeometry = 3,
    NonZeroCoarsePadBits = 4,
    NonZeroFinePadBits = 5,
    InvalidUnit = 6,
    InvalidRowScale = 7,
    InvalidSignBits = 8,
    InvalidRotationBlock = 9,
    InvalidA8BlockSize = 10,
    SizeMismatch = 11,
    NonFiniteInput = 12,
};

inline constexpr const char* fitq2_status_name(Fitq2Status s) noexcept {
    switch (s) {
        case Fitq2Status::Ok: return "Ok";
        case Fitq2Status::LegacyV1CodeRejected: return "LegacyV1CodeRejected";
        case Fitq2Status::UnknownCode: return "UnknownCode";
        case Fitq2Status::InvalidRingGeometry: return "InvalidRingGeometry";
        case Fitq2Status::NonZeroCoarsePadBits: return "NonZeroCoarsePadBits";
        case Fitq2Status::NonZeroFinePadBits: return "NonZeroFinePadBits";
        case Fitq2Status::InvalidUnit: return "InvalidUnit";
        case Fitq2Status::InvalidRowScale: return "InvalidRowScale";
        case Fitq2Status::InvalidSignBits: return "InvalidSignBits";
        case Fitq2Status::InvalidRotationBlock: return "InvalidRotationBlock";
        case Fitq2Status::InvalidA8BlockSize: return "InvalidA8BlockSize";
        case Fitq2Status::SizeMismatch: return "SizeMismatch";
        case Fitq2Status::NonFiniteInput: return "NonFiniteInput";
    }
    return "Unknown";
}

struct Fitq2CodeSpec {
    std::string_view name;
    double rate_bpw;
    Fitq2ModeId mode_id;
    int V;
    int L;
    int kS_c;
    int f_bits;
    int sc;
    int delta;
    int W;
    uint8_t q_max;
    float centre;
    uint32_t default_unit_u32;

    [[nodiscard]] constexpr bool needs_signed_i8_xor() const noexcept {
        return centre >= 64.0f;
    }

    [[nodiscard]] constexpr float signed_i8_centre() const noexcept {
        return needs_signed_i8_xor() ? (centre - 128.0f) : centre;
    }

    [[nodiscard]] constexpr int total_kS() const noexcept {
        return kS_c + V * f_bits;
    }
};

// Complete unified 15-code FITQ 2.0 fq ladder (FORMAT.md Section 2, check_spec_20.py).
inline constexpr std::array<Fitq2CodeSpec, 15> kFitq2Codes = {{
    { "fq0p5",  0.50, Fitq2ModeId::V16_LIN,  16, 32,  8, 0, 1, 0,  4,   3u,   1.5f, 0x3F40BFF2u },
    { "fq0p75", 0.75, Fitq2ModeId::V16_TERN, 16, 32, 12, 0, 1, 0,  6,   2u,   1.0f, 0x3FA43882u },
    { "fq1",    1.00, Fitq2ModeId::U4_V8,     8, 32,  8, 0, 1, 0,  8,  15u,   7.5f, 0x3E56958Au },
    { "fq1p25", 1.25, Fitq2ModeId::Q2,        8, 32, 10, 0, 1, 0, 10,  30u,  15.0f, 0x3E18AD25u },
    { "fq1p5",  1.50, Fitq2ModeId::Q2,        8, 32, 12, 0, 1, 0, 12,  30u,  15.0f, 0x3E19EED5u },
    { "fq1p75", 1.75, Fitq2ModeId::Q2,        4, 32,  7, 0, 1, 0, 14,  30u,  15.0f, 0x3E24ED9Bu },
    { "fq2",    2.00, Fitq2ModeId::Q3,        4, 32,  8, 0, 1, 0, 16,  45u,  22.5f, 0x3E004030u },
    { "fq2p5",  2.50, Fitq2ModeId::Q3,        4, 32, 10, 0, 1, 0, 20,  45u,  22.5f, 0x3E05617Au },
    { "fq3",    3.00, Fitq2ModeId::Q2,        4, 32,  8, 1, 1, 8, 24,  38u,  19.0f, 0x3E18A01Cu },
    { "fq3p5",  3.50, Fitq2ModeId::Q2,        4, 24,  6, 2, 1, 4, 28,  42u,  21.0f, 0x3E14F4B8u },
    { "fq4",    4.00, Fitq2ModeId::Q3,        4, 32,  8, 2, 1, 4, 32,  57u,  28.5f, 0x3DF62ACFu },
    { "fq4p5",  4.50, Fitq2ModeId::Q3,        4, 32, 10, 2, 1, 4, 36,  57u,  28.5f, 0x3DFCE181u },
    { "fq5",    5.00, Fitq2ModeId::Q3,        4, 32,  8, 3, 4, 7, 40, 229u, 114.5f, 0x3D073D59u },
    { "fq5p5",  5.50, Fitq2ModeId::Q3,        4, 24,  6, 4, 3, 4, 44, 195u,  97.5f, 0x3D1DDC2Bu },
    { "fq6",    6.00, Fitq2ModeId::Q4,        4, 32,  8, 4, 3, 4, 48, 240u, 120.0f, 0x3D116618u },
}};

inline constexpr std::array<std::string_view, 7> kLegacyV1CodeNames = {
    "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"
};

inline constexpr bool is_legacy_v1_code_name(std::string_view name) noexcept {
    for (std::string_view leg : kLegacyV1CodeNames) {
        if (name == leg) return true;
    }
    return false;
}

inline constexpr Fitq2Status lookup_code_by_name(std::string_view name, const Fitq2CodeSpec*& out_spec) noexcept {
    out_spec = nullptr;
    if (is_legacy_v1_code_name(name)) {
        return Fitq2Status::LegacyV1CodeRejected;
    }
    for (const auto& spec : kFitq2Codes) {
        if (spec.name == name) {
            out_spec = &spec;
            return Fitq2Status::Ok;
        }
    }
    return Fitq2Status::UnknownCode;
}

inline float u32_to_f32(uint32_t bits) noexcept {
    return std::bit_cast<float>(bits);
}

inline uint32_t f32_to_u32(float v) noexcept {
    return std::bit_cast<uint32_t>(v);
}

inline constexpr bool is_pow2(uint32_t x) noexcept {
    return x >= 1u && (x & (x - 1u)) == 0u;
}

inline constexpr uint32_t largest_pow2_divisor(uint32_t x) noexcept {
    if (x == 0u) return 0u;
    return x & (~x + 1u);
}

// Exact FP32 normal check required by FORMAT.md Section 1.2 Rule 9 for linear s_row:
// finite and |s| >= 2^-126 (biased exponent in 1..254).
inline bool is_valid_fp32_row_scale(float s) noexcept {
    const uint32_t u = f32_to_u32(s);
    const uint32_t exp = (u >> 23u) & 0xFFu;
    return exp != 0u && exp != 0xFFu;
}

// Exact stored FP32 unit check required by FORMAT.md Section 1.2 Rule 10: finite and > 0.
inline bool is_valid_fp32_unit(float unit) noexcept {
    return std::isfinite(unit) && unit > 0.0f;
}

// Exact coarse + planar fine word counts for a ring of n_steps steps (FORMAT.md Section 3).
inline constexpr void ring_word_counts(const Fitq2CodeSpec& c, int n_steps, int& w_c, int& w_f) noexcept {
    w_c = (n_steps * c.kS_c + 31) / 32;
    if (c.f_bits == 0) {
        w_f = 0;
    } else if (c.f_bits == 1) {
        w_f = (n_steps + 7) / 8;
    } else if (c.f_bits == 2) {
        w_f = n_steps / 4;
    } else if (c.f_bits == 3) {
        w_f = (3 * n_steps + 7) / 8;
    } else {
        w_f = n_steps / 2;
    }
}

// Exact packedrow row width word count: floor(d/256)*W + tail_words (FORMAT.md Section 3).
inline constexpr int packedrow_words(const Fitq2CodeSpec& c, int d) noexcept {
    const int n_full = d / 256;
    const int rem = d % 256;
    if (rem == 0) return n_full * c.W;
    int wc = 0;
    int wf = 0;
    ring_word_counts(c, rem / c.V, wc, wf);
    return n_full * c.W + wc + wf;
}

// Normative pad-bit & ring-width validation (FORMAT.md Section 3, check_spec_20.py).
inline Fitq2Status check_pad_bits_v2(const Fitq2CodeSpec& c,
                                     std::span<const uint32_t> words,
                                     int ring_vals) noexcept {
    if (ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) {
        return Fitq2Status::InvalidRingGeometry;
    }
    if (c.V == 16 && (ring_vals % 64) != 0) {
        return Fitq2Status::InvalidRingGeometry;
    }
    const int n_steps = ring_vals / c.V;
    if (n_steps * c.kS_c < c.L || (n_steps % 4) != 0) {
        return Fitq2Status::InvalidRingGeometry;
    }
    int wc = 0;
    int wf = 0;
    ring_word_counts(c, n_steps, wc, wf);
    if (words.size() != static_cast<size_t>(wc + wf)) {
        return Fitq2Status::SizeMismatch;
    }
    const int cpad = 32 * wc - n_steps * c.kS_c;
    if (cpad > 0 && (words[static_cast<size_t>(wc - 1)] & ((1u << cpad) - 1u)) != 0u) {
        return Fitq2Status::NonZeroCoarsePadBits;
    }
    if (c.f_bits == 1 && (n_steps % 8) == 4) {
        if ((words[static_cast<size_t>(wc + wf - 1)] & 0xF0F0F0F0u) != 0u) {
            return Fitq2Status::NonZeroFinePadBits;
        }
    } else if (c.f_bits == 3 && (n_steps % 8) == 4) {
        if (((words[static_cast<size_t>(wc + wf - 2)] | words[static_cast<size_t>(wc + wf - 1)]) & 0xC0C0C0C0u) != 0u) {
            return Fitq2Status::NonZeroFinePadBits;
        }
    }
    return Fitq2Status::Ok;
}

inline uint32_t get_bit_msb(const uint32_t* w, int bit_pos) noexcept {
    return (w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u;
}

// Normative FITQ 2.0 single-ring decoder (FORMAT.md Section 2.1 & Section 3).
// Always validates ring geometry, exact word count, and pad bits before decoding.
inline Fitq2Status decode_ring_v2(const Fitq2CodeSpec& c,
                                  std::span<const uint32_t> words,
                                  int ring_vals,
                                  std::span<uint8_t> out_q) noexcept {
    const Fitq2Status pad_st = check_pad_bits_v2(c, words, ring_vals);
    if (pad_st != Fitq2Status::Ok) return pad_st;
    if (out_q.size() < static_cast<size_t>(ring_vals)) return Fitq2Status::SizeMismatch;

    const int n_steps = ring_vals / c.V;
    int wc = 0;
    int wf = 0;
    ring_word_counts(c, n_steps, wc, wf);
    const int B = n_steps * c.kS_c;

    std::array<uint32_t, 64> fw{};
    if (c.f_bits > 0) {
        const uint32_t* pw = words.data() + wc;
        if (c.f_bits == 1) {
            const int ng = n_steps / 8;
            const int rem = n_steps % 8;
            for (int g = 0; g < ng; ++g) {
                const uint32_t u = pw[g];
                for (int s = 0; s < 8; ++s) {
                    fw[static_cast<size_t>(8 * g + s)] = (u >> s) & 0x01010101u;
                }
            }
            if (rem == 4) {
                const uint32_t u = pw[ng];
                for (int s = 0; s < 4; ++s) {
                    fw[static_cast<size_t>(8 * ng + s)] = (u >> s) & 0x01010101u;
                }
            }
        } else if (c.f_bits == 2) {
            for (int g = 0; g < n_steps / 4; ++g) {
                const uint32_t u = pw[g];
                for (int s = 0; s < 4; ++s) {
                    fw[static_cast<size_t>(4 * g + s)] = (u >> (2 * s)) & 0x03030303u;
                }
            }
        } else if (c.f_bits == 3) {
            const int ng = n_steps / 8;
            const int rem = n_steps % 8;
            for (int g = 0; g < ng; ++g) {
                const uint32_t u0 = pw[3 * g + 0];
                const uint32_t u1 = pw[3 * g + 1];
                const uint32_t u2 = pw[3 * g + 2];
                fw[static_cast<size_t>(8 * g + 0)] = u0 & 0x07070707u;
                fw[static_cast<size_t>(8 * g + 1)] = (u0 >> 3) & 0x07070707u;
                fw[static_cast<size_t>(8 * g + 2)] = u1 & 0x07070707u;
                fw[static_cast<size_t>(8 * g + 3)] = (u1 >> 3) & 0x07070707u;
                fw[static_cast<size_t>(8 * g + 4)] = u2 & 0x07070707u;
                fw[static_cast<size_t>(8 * g + 5)] = (u2 >> 3) & 0x07070707u;
                fw[static_cast<size_t>(8 * g + 6)] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[static_cast<size_t>(8 * g + 7)] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            if (rem == 4) {
                const uint32_t u0 = pw[3 * ng + 0];
                const uint32_t u1 = pw[3 * ng + 1];
                fw[static_cast<size_t>(8 * ng + 0)] = u0 & 0x07070707u;
                fw[static_cast<size_t>(8 * ng + 1)] = (u0 >> 3) & 0x07070707u;
                fw[static_cast<size_t>(8 * ng + 2)] = u1 & 0x07070707u;
                fw[static_cast<size_t>(8 * ng + 3)] = (u1 >> 3) & 0x07070707u;
            }
        } else if (c.f_bits == 4) {
            for (int g = 0; g < n_steps / 2; ++g) {
                const uint32_t u = pw[g];
                fw[static_cast<size_t>(2 * g + 0)] = u & 0x0F0F0F0Fu;
                fw[static_cast<size_t>(2 * g + 1)] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    const uint32_t* wptr = words.data();
    for (int t = 0; t < n_steps; ++t) {
        const int end_bit = (t + 1) * c.kS_c;
        uint32_t st = 0u;
        for (int i = 0; i < c.L; ++i) {
            int pos = (end_bit - c.L + i) % B;
            if (pos < 0) pos += B;
            st = (st << 1u) | get_bit_msb(wptr, pos);
        }
        const size_t ph = static_cast<size_t>(t & 3);
        const uint32_t A = st * kFitq2HashK0[ph];
        const uint32_t Bw = st * kFitq2HashK1[ph];
        const int nq = c.V / 4;
        for (int q = 0; q < nq; ++q) {
            uint32_t cw = 0u;
            switch (c.mode_id) {
                case Fitq2ModeId::Q2: {
                    const uint32_t X = (q == 0) ? A : Bw;
                    cw = X - 15u * ((X >> 4u) & 0x0F0F0F0Fu);
                    break;
                }
                case Fitq2ModeId::Q3: {
                    cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
                    break;
                }
                case Fitq2ModeId::Q4: {
                    cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4u) & 0x0F0F0F0Fu));
                    break;
                }
                case Fitq2ModeId::U4_V8: {
                    cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4u) & 0x0F0F0F0Fu);
                    break;
                }
                case Fitq2ModeId::V16_TERN: {
                    const uint32_t S = A - ((A >> 1u) & 0x55555555u);
                    cw = (S >> (2 * q)) & 0x03030303u;
                    break;
                }
                case Fitq2ModeId::V16_LIN: {
                    cw = (A >> (2 * q)) & 0x03030303u;
                    break;
                }
            }
            for (int e = 0; e < 4; ++e) {
                const int v = 4 * q + e;
                const uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                const uint32_t fv = (c.f_bits > 0 && v < 4)
                                        ? ((fw[static_cast<size_t>(t)] >> (8 * v)) & 0xFFu)
                                        : 0u;
                out_q[static_cast<size_t>(t * c.V + v)] =
                    static_cast<uint8_t>(static_cast<uint32_t>(c.sc) * cv + static_cast<uint32_t>(c.delta) * fv);
            }
        }
    }
    return Fitq2Status::Ok;
}

// Decode input-major [K/16, N/16, W] packed streams into row-major [N, K] u8 code values (FORMAT.md Section 3).
inline Fitq2Status decode_input_major_packed(const Fitq2CodeSpec& c,
                                             int N,
                                             int K,
                                             std::span<const uint32_t> streams_input_major,
                                             std::span<uint8_t> out_q_row_major) noexcept {
    if (N < 16 || K < 16 || (N % 16) != 0 || (K % 16) != 0) {
        return Fitq2Status::InvalidRingGeometry;
    }
    const size_t nt_n = static_cast<size_t>(N / 16);
    const size_t nt_k = static_cast<size_t>(K / 16);
    const size_t W = static_cast<size_t>(c.W);
    if (streams_input_major.size() != nt_k * nt_n * W) {
        return Fitq2Status::SizeMismatch;
    }
    if (out_q_row_major.size() != static_cast<size_t>(N) * static_cast<size_t>(K)) {
        return Fitq2Status::SizeMismatch;
    }
    std::array<uint8_t, 256> tile_q{};
    for (size_t tk = 0; tk < nt_k; ++tk) {
        for (size_t tn = 0; tn < nt_n; ++tn) {
            const size_t tile_off = (tk * nt_n + tn) * W;
            const Fitq2Status st = decode_ring_v2(
                c, streams_input_major.subspan(tile_off, W), 256, tile_q);
            if (st != Fitq2Status::Ok) return st;
            for (size_t r = 0; r < 16; ++r) {
                const size_t dst_row = tn * 16 + r;
                const size_t dst_col = tk * 16;
                std::memcpy(
                    out_q_row_major.data() + dst_row * static_cast<size_t>(K) + dst_col,
                    tile_q.data() + r * 16,
                    16);
            }
        }
    }
    return Fitq2Status::Ok;
}

// Decode packedrow [R, row_words] -> [R, d] u8 code values (full 256-val pieces + optional tail ring).
inline Fitq2Status decode_packedrow_q(const Fitq2CodeSpec& c,
                                      int R,
                                      int d,
                                      std::span<const uint32_t> streams,
                                      std::span<uint8_t> out_q) noexcept {
    if (R < 1 || d < 32 || (d % 32) != 0 || (c.V == 16 && (d % 64) != 0)) {
        return Fitq2Status::InvalidRingGeometry;
    }
    const int n_full = d / 256;
    const int rem = d % 256;
    if (rem > 0) {
        const int rem_steps = rem / c.V;
        if (rem_steps * c.kS_c < c.L || (rem_steps % 4) != 0) {
            return Fitq2Status::InvalidRingGeometry;
        }
    }
    const int rw = packedrow_words(c, d);
    if (streams.size() != static_cast<size_t>(R) * static_cast<size_t>(rw)) {
        return Fitq2Status::SizeMismatch;
    }
    if (out_q.size() != static_cast<size_t>(R) * static_cast<size_t>(d)) {
        return Fitq2Status::SizeMismatch;
    }
    const int tail_w = rw - n_full * c.W;
    for (int r = 0; r < R; ++r) {
        const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(rw);
        const size_t dst_row = static_cast<size_t>(r) * static_cast<size_t>(d);
        for (int p = 0; p < n_full; ++p) {
            const Fitq2Status st = decode_ring_v2(
                c,
                streams.subspan(src_row + static_cast<size_t>(p * c.W), static_cast<size_t>(c.W)),
                256,
                out_q.subspan(dst_row + static_cast<size_t>(p * 256), 256));
            if (st != Fitq2Status::Ok) return st;
        }
        if (rem > 0) {
            const Fitq2Status st = decode_ring_v2(
                c,
                streams.subspan(src_row + static_cast<size_t>(n_full * c.W), static_cast<size_t>(tail_w)),
                rem,
                out_q.subspan(dst_row + static_cast<size_t>(n_full * 256), static_cast<size_t>(rem)));
            if (st != Fitq2Status::Ok) return st;
        }
    }
    return Fitq2Status::Ok;
}

// Normative FP32 dequantization chain (FORMAT.md Section 2):
//   w_tilde[r, k] = ((fp32(q[r, k]) - fp32(centre)) * fp32(stored_unit)) * fp32(s_row[r])
// Always uses the tensor record's stored FP32 unit (never substitutes default_unit_u32).
inline Fitq2Status dequant_packed_f32(const Fitq2CodeSpec& c,
                                      int rows,
                                      int cols,
                                      std::span<const uint8_t> q,
                                      float stored_unit,
                                      std::span<const float> s_row,
                                      std::span<float> out_w_tilde) noexcept {
    if (rows < 1 || cols < 1) return Fitq2Status::InvalidRingGeometry;
    if (!is_valid_fp32_unit(stored_unit)) return Fitq2Status::InvalidUnit;
    if (s_row.size() != static_cast<size_t>(rows) ||
        q.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols) ||
        out_w_tilde.size() != q.size()) {
        return Fitq2Status::SizeMismatch;
    }
    for (int r = 0; r < rows; ++r) {
        const float sr = s_row[static_cast<size_t>(r)];
        if (!is_valid_fp32_row_scale(sr)) return Fitq2Status::InvalidRowScale;
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int k = 0; k < cols; ++k) {
            const float diff = static_cast<float>(q[base + static_cast<size_t>(k)]) - c.centre;
            out_w_tilde[base + static_cast<size_t>(k)] = (diff * stored_unit) * sr;
        }
    }
    return Fitq2Status::Ok;
}

// Signed-i8 lowering (FORMAT.md Section 2.2):
//   q <= 57 (fq0p5..fq4p5): already valid signed int8_t with zero bit manipulation.
//   fq5/fq5p5/fq6 (centre >= 64.0): q_s8 = int8_t(q ^ 0x80u) == q - 128.
inline constexpr int8_t to_signed_i8(const Fitq2CodeSpec& c, uint8_t q) noexcept {
    return c.needs_signed_i8_xor()
               ? static_cast<int8_t>(static_cast<uint8_t>(q ^ 0x80u))
               : static_cast<int8_t>(q);
}

// Unpack LSB-first sign words [ceil(n/32)] into {+1.0, -1.0} (bit 1 = -1),
// refusing non-zero unused high bits in the final word (FORMAT.md Section 1.3).
inline Fitq2Status unpack_sign_bits(std::span<const uint32_t> words,
                                    uint32_t n,
                                    std::span<double> out_signs_f64) noexcept {
    if (n == 0u) return Fitq2Status::InvalidSignBits;
    const size_t nw = static_cast<size_t>((n + 31u) / 32u);
    if (words.size() != nw || out_signs_f64.size() != static_cast<size_t>(n)) {
        return Fitq2Status::SizeMismatch;
    }
    const uint32_t rem = n % 32u;
    if (rem != 0u && (words[nw - 1u] >> rem) != 0u) {
        return Fitq2Status::InvalidSignBits;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t bit = (words[i >> 5u] >> (i & 31u)) & 1u;
        out_signs_f64[i] = (bit != 0u) ? -1.0 : 1.0;
    }
    return Fitq2Status::Ok;
}

// Normalized Sylvester Walsh-Hadamard transform H_b / sqrt(b) in FP64 (FORMAT.md Section 1.3).
inline Fitq2Status fwht_block_f64(std::span<double> x, uint32_t block_size) noexcept {
    if (!is_pow2(block_size) || x.empty() || (x.size() % static_cast<size_t>(block_size)) != 0u) {
        return Fitq2Status::InvalidRotationBlock;
    }
    if (block_size == 1u) return Fitq2Status::Ok;
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(block_size));
    const size_t b = static_cast<size_t>(block_size);
    for (size_t base = 0; base < x.size(); base += b) {
        for (size_t h = 1; h < b; h <<= 1u) {
            for (size_t i = base; i < base + b; i += (h << 1u)) {
                for (size_t j = 0; j < h; ++j) {
                    const double a = x[i + j];
                    const double c = x[i + j + h];
                    x[i + j] = a + c;
                    x[i + j + h] = a - c;
                }
            }
        }
        for (size_t i = base; i < base + b; ++i) {
            x[i] *= inv_sqrt;
        }
    }
    return Fitq2Status::Ok;
}

// Input activation rotation: x_rot = (H_{rot_in} / sqrt(rot_in)) * (diag(s_in) * x), computed in FP64,
// rounded once to FP32 (matches reader2/fitq_golden.py check_e2e_256x512).
inline Fitq2Status rotate_activation_in_f32(std::span<const float> x,
                                            uint32_t rot_in,
                                            std::span<const double> sign_in_f64,
                                            std::span<float> out_x_rot) {
    if (x.empty() || out_x_rot.size() != x.size()) return Fitq2Status::SizeMismatch;
    if (!is_pow2(rot_in) || (x.size() % static_cast<size_t>(rot_in)) != 0u) {
        return Fitq2Status::InvalidRotationBlock;
    }
    if (rot_in == 1u) {
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(x[i])) return Fitq2Status::NonFiniteInput;
            out_x_rot[i] = x[i];
        }
        return Fitq2Status::Ok;
    }
    if (sign_in_f64.size() != x.size()) return Fitq2Status::SizeMismatch;
    std::vector<double> buf(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i])) return Fitq2Status::NonFiniteInput;
        buf[i] = static_cast<double>(x[i]) * sign_in_f64[i];
    }
    const Fitq2Status st = fwht_block_f64(buf, rot_in);
    if (st != Fitq2Status::Ok) return st;
    for (size_t i = 0; i < x.size(); ++i) {
        out_x_rot[i] = static_cast<float>(buf[i]);
    }
    return Fitq2Status::Ok;
}

// Output unrotation: y = diag(s_out) * (H_{rot_out} / sqrt(rot_out)) * y_rot in FP64, rounded once to FP32.
inline Fitq2Status unrotate_output_out_f32(std::span<const float> y_rot,
                                           uint32_t rot_out,
                                           std::span<const double> sign_out_f64,
                                           std::span<float> out_y) {
    if (y_rot.empty() || out_y.size() != y_rot.size()) return Fitq2Status::SizeMismatch;
    if (!is_pow2(rot_out) || (y_rot.size() % static_cast<size_t>(rot_out)) != 0u) {
        return Fitq2Status::InvalidRotationBlock;
    }
    if (rot_out == 1u) {
        for (size_t i = 0; i < y_rot.size(); ++i) out_y[i] = y_rot[i];
        return Fitq2Status::Ok;
    }
    if (sign_out_f64.size() != y_rot.size()) return Fitq2Status::SizeMismatch;
    std::vector<double> buf(y_rot.size());
    for (size_t i = 0; i < y_rot.size(); ++i) buf[i] = static_cast<double>(y_rot[i]);
    const Fitq2Status st = fwht_block_f64(buf, rot_out);
    if (st != Fitq2Status::Ok) return st;
    for (size_t i = 0; i < y_rot.size(); ++i) {
        out_y[i] = static_cast<float>(buf[i] * sign_out_f64[i]);
    }
    return Fitq2Status::Ok;
}

// Original-basis weight unrotation (FORMAT.md Section 1.3):
//   W = diag(s_out) * blockdiag(H_{rot_out}/sqrt(rot_out)) * W_tilde * blockdiag(H_{rot_in}/sqrt(rot_in)) * diag(s_in)
// computed in FP64 and rounded once to FP32.
inline Fitq2Status unrotate_weight_matrix_f32(int N,
                                              int K,
                                              std::span<const float> w_tilde,
                                              uint32_t rot_in,
                                              std::span<const double> sign_in_f64,
                                              uint32_t rot_out,
                                              std::span<const double> sign_out_f64,
                                              std::span<float> out_w_orig) {
    if (N < 1 || K < 1) return Fitq2Status::InvalidRingGeometry;
    const size_t n = static_cast<size_t>(N);
    const size_t k = static_cast<size_t>(K);
    if (w_tilde.size() != n * k || out_w_orig.size() != n * k) return Fitq2Status::SizeMismatch;
    if (!is_pow2(rot_in) || (k % rot_in) != 0u || !is_pow2(rot_out) || (n % rot_out) != 0u) {
        return Fitq2Status::InvalidRotationBlock;
    }
    if ((rot_in > 1u && sign_in_f64.size() != k) || (rot_out > 1u && sign_out_f64.size() != n)) {
        return Fitq2Status::SizeMismatch;
    }
    std::vector<double> buf(n * k);
    for (size_t i = 0; i < n * k; ++i) buf[i] = static_cast<double>(w_tilde[i]);

    if (rot_in > 1u) {
        for (size_t r = 0; r < n; ++r) {
            std::span<double> row(buf.data() + r * k, k);
            const Fitq2Status st = fwht_block_f64(row, rot_in);
            if (st != Fitq2Status::Ok) return st;
            for (size_t c = 0; c < k; ++c) row[c] *= sign_in_f64[c];
        }
    }
    if (rot_out > 1u) {
        std::vector<double> col(n);
        for (size_t c = 0; c < k; ++c) {
            for (size_t r = 0; r < n; ++r) col[r] = buf[r * k + c];
            const Fitq2Status st = fwht_block_f64(col, rot_out);
            if (st != Fitq2Status::Ok) return st;
            for (size_t r = 0; r < n; ++r) buf[r * k + c] = col[r] * sign_out_f64[r];
        }
    }
    for (size_t i = 0; i < n * k; ++i) out_w_orig[i] = static_cast<float>(buf[i]);
    return Fitq2Status::Ok;
}

// Portable IEEE-754 round-to-nearest-ties-to-even (independent of host fesetround()).
inline int32_t round_ties_to_even_f32(float x) noexcept {
    const float fl = std::floor(x);
    const float frac = x - fl;
    if (frac > 0.5f) return static_cast<int32_t>(fl) + 1;
    if (frac < 0.5f) return static_cast<int32_t>(fl);
    const int32_t fli = static_cast<int32_t>(fl);
    return ((fli & 1) == 0) ? fli : (fli + 1);
}

// Validate meta.a8_block_size: 0 represents JSON null (whole-token A8); otherwise power of 2 >= 16.
inline constexpr bool is_valid_a8_block_size(uint32_t meta_a8_block_size) noexcept {
    return meta_a8_block_size == 0u || (is_pow2(meta_a8_block_size) && meta_a8_block_size >= 16u);
}

// Effective A8 block width: b_a8 = min(meta.a8_block_size, largest_pow2_divisor(K))
// (or K when meta.a8_block_size == 0 / JSON null).
inline constexpr uint32_t effective_a8_block_size(uint32_t K, uint32_t meta_a8_block_size = kFitq2DefaultA8BlockSize) noexcept {
    if (K == 0u) return 0u;
    if (meta_a8_block_size == 0u) return K;
    const uint32_t lp2 = largest_pow2_divisor(K);
    return (meta_a8_block_size < lp2) ? meta_a8_block_size : lp2;
}

// Exact multi-node TP invariance predicate (FORMAT.md Section 4):
// TP | K, rot_in | (K/TP), and b_a8 | (K/TP).
inline constexpr bool tp_compatible(uint32_t K, uint32_t tp, uint32_t rot_in, uint32_t b_a8) noexcept {
    if (K == 0u || tp == 0u || !is_pow2(rot_in) || b_a8 == 0u) return false;
    if ((K % tp) != 0u) return false;
    const uint32_t shard_k = K / tp;
    return (shard_k % rot_in) == 0u && (shard_k % b_a8) == 0u;
}

struct A8QuantizedVector {
    uint32_t block_size = 0u;
    std::vector<int8_t> q;
    std::vector<float> scales;
    std::vector<int32_t> block_sums;
};

// Normative FITQ 2.0 Block-128 (or configured power-of-2 / whole-token) dynamic INT8 A8 quantizer
// (FORMAT.md Section 4, check_spec_20.py, reader2/fitq_golden.py):
//   amax[j]  = max(max_i |x_rot[j, i]|, 1e-8f)
//   s_inv[j] = 127.0f / amax[j]
//   a[j, i]  = clamp(round_nearest_even(x_rot[j, i] * s_inv[j]), -127, 127)
//   scale[j] = amax[j] / 127.0f
inline Fitq2Status quantize_a8_blocks(std::span<const float> x_rot,
                                      uint32_t meta_a8_block_size,
                                      A8QuantizedVector& out) {
    out = {};
    if (x_rot.empty()) return Fitq2Status::InvalidRingGeometry;
    if (!is_valid_a8_block_size(meta_a8_block_size)) return Fitq2Status::InvalidA8BlockSize;
    const uint32_t K = static_cast<uint32_t>(x_rot.size());
    const uint32_t b_a8 = effective_a8_block_size(K, meta_a8_block_size);
    if (b_a8 == 0u || (K % b_a8) != 0u) return Fitq2Status::InvalidA8BlockSize;

    const size_t n_blocks = static_cast<size_t>(K / b_a8);
    out.block_size = b_a8;
    out.q.resize(K);
    out.scales.resize(n_blocks);
    out.block_sums.resize(n_blocks);

    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t base = b * static_cast<size_t>(b_a8);
        float amax = 0.0f;
        for (uint32_t i = 0; i < b_a8; ++i) {
            const float v = x_rot[base + i];
            if (!std::isfinite(v)) return Fitq2Status::NonFiniteInput;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        if (amax < kFitq2A8AmaxFloor) amax = kFitq2A8AmaxFloor;
        const float s_inv = 127.0f / amax;
        out.scales[b] = amax / 127.0f;
        int32_t bsum = 0;
        for (uint32_t i = 0; i < b_a8; ++i) {
            int32_t r = round_ties_to_even_f32(x_rot[base + i] * s_inv);
            if (r < -127) r = -127;
            if (r > 127) r = 127;
            out.q[base + i] = static_cast<int8_t>(r);
            bsum += r;
        }
        out.block_sums[b] = bsum;
    }
    return Fitq2Status::Ok;
}

// IEEE-754 binary16 round-to-nearest-even conversion for unrotated A16 (rot_in == 1) reference checks.
inline uint16_t f32_to_f16_rtne(float x) noexcept {
    const uint32_t u = f32_to_u32(x);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const uint32_t exp = (u >> 23u) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -24) return static_cast<uint16_t>(sign);
    if (unbiased < -14) {
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased);
        const uint32_t sig = 0x800000u | mant;
        const uint32_t rshift = shift + 13u;
        const uint32_t rounded = (sig + ((1u << (rshift - 1u)) - 1u) + ((sig >> rshift) & 1u)) >> rshift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t round_bias = 0x0FFFu + ((mant >> 13u) & 1u);
    const uint32_t h_sig = (h_exp << 10u) + ((mant + round_bias) >> 13u);
    return static_cast<uint16_t>(sign | h_sig);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return u32_to_f32(sign);
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03FFu;
        return u32_to_f32(sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u));
    }
    if (exp == 31u) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13u));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

// Factored-centre signed-i8 GEMV for one token:
//   y_rot[r] = s_row[r] * stored_unit * (sum_b scale[b] * acc_s8[r,b] - eff_centre * sum_b scale[b] * sum_a[b])
// Uses signed-i8 lowering (q ^ 0x80 + centre - 128) for fq5/fq5p5/fq6 and direct signed q for fq0p5..fq4p5.
inline Fitq2Status factored_centre_gemv_a8(const Fitq2CodeSpec& c,
                                           int N,
                                           int K,
                                           std::span<const uint8_t> q_row_major,
                                           float stored_unit,
                                           std::span<const float> s_row,
                                           const A8QuantizedVector& x_a8,
                                           std::span<float> out_y_rot) noexcept {
    if (N < 1 || K < 1) return Fitq2Status::InvalidRingGeometry;
    if (!is_valid_fp32_unit(stored_unit)) return Fitq2Status::InvalidUnit;
    if (x_a8.block_size == 0u || (static_cast<uint32_t>(K) % x_a8.block_size) != 0u) {
        return Fitq2Status::InvalidA8BlockSize;
    }
    const size_t n = static_cast<size_t>(N);
    const size_t k = static_cast<size_t>(K);
    const size_t nb = k / static_cast<size_t>(x_a8.block_size);
    if (q_row_major.size() != n * k || s_row.size() != n || out_y_rot.size() != n ||
        x_a8.q.size() != k || x_a8.scales.size() != nb || x_a8.block_sums.size() != nb) {
        return Fitq2Status::SizeMismatch;
    }
    double weighted_sum_a = 0.0;
    for (size_t b = 0; b < nb; ++b) {
        weighted_sum_a += static_cast<double>(x_a8.block_sums[b]) * static_cast<double>(x_a8.scales[b]);
    }
    const double eff_centre = static_cast<double>(c.signed_i8_centre());
    const double unit_d = static_cast<double>(stored_unit);

    for (size_t r = 0; r < n; ++r) {
        if (!is_valid_fp32_row_scale(s_row[r])) return Fitq2Status::InvalidRowScale;
        double weighted_acc = 0.0;
        const size_t row_off = r * k;
        for (size_t b = 0; b < nb; ++b) {
            int32_t dot_s8 = 0;
            const size_t b_off = b * static_cast<size_t>(x_a8.block_size);
            for (uint32_t i = 0; i < x_a8.block_size; ++i) {
                const int8_t qs8 = to_signed_i8(c, q_row_major[row_off + b_off + i]);
                dot_s8 += static_cast<int32_t>(qs8) * static_cast<int32_t>(x_a8.q[b_off + i]);
            }
            weighted_acc += static_cast<double>(dot_s8) * static_cast<double>(x_a8.scales[b]);
        }
        out_y_rot[r] = static_cast<float>(
            static_cast<double>(s_row[r]) * unit_d * (weighted_acc - eff_centre * weighted_sum_a));
    }
    return Fitq2Status::Ok;
}

// True FITQ 2.0 per-row effective bits-per-weight for packed linear matrices (FORMAT.md Section 1.3):
//   streams = b bits/weight, FP32 s_row = 32 bits/row -> b + 32 / K (zero per-row unit/centre/CRC overhead;
//   unit is a single per-tensor FP32 scalar in fitq_manifest.json and centre is immutable per code).
inline constexpr double effective_bpw_linear(double rate_bpw, uint32_t K) noexcept {
    return rate_bpw + (32.0 / static_cast<double>(K));
}

// Format a binary32 value as its normative 8-char lowercase big-endian hex string (FORMAT.md Section 1.2 Rule 11).
inline std::string f32_to_be_hex8(float v) {
    static constexpr char kHex[] = "0123456789abcdef";
    const uint32_t u = f32_to_u32(v);
    std::string out(8, '0');
    for (int i = 0; i < 8; ++i) {
        out[static_cast<size_t>(7 - i)] = kHex[(u >> (4 * i)) & 0xFu];
    }
    return out;
}

// Self-contained stateless FIPS 180-4 SHA-256 (for normative v2 weights_sha256 & 19-vector conformance).
inline std::array<uint8_t, 32> sha256_bytes(std::span<const uint8_t> data) noexcept {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    std::array<uint32_t, 8> H = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t* blk) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i + 0]) << 24u) |
                   (static_cast<uint32_t>(blk[4 * i + 1]) << 16u) |
                   (static_cast<uint32_t>(blk[4 * i + 2]) << 8u) |
                   static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[static_cast<size_t>(i)] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    size_t pos = 0;
    while (pos + 64u <= data.size()) {
        compress(data.data() + pos);
        pos += 64u;
    }
    std::array<uint8_t, 128> tail{};
    const size_t rem = data.size() - pos;
    if (rem > 0u) std::memcpy(tail.data(), data.data() + pos, rem);
    tail[rem] = 0x80u;
    const size_t padded_len = (rem + 1u + 8u <= 64u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[padded_len - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
    }
    compress(tail.data());
    if (padded_len == 128u) compress(tail.data() + 64u);

    std::array<uint8_t, 32> digest{};
    for (size_t i = 0; i < 8; ++i) {
        digest[4 * i + 0] = static_cast<uint8_t>((H[i] >> 24u) & 0xFFu);
        digest[4 * i + 1] = static_cast<uint8_t>((H[i] >> 16u) & 0xFFu);
        digest[4 * i + 2] = static_cast<uint8_t>((H[i] >> 8u) & 0xFFu);
        digest[4 * i + 3] = static_cast<uint8_t>(H[i] & 0xFFu);
    }
    return digest;
}

inline std::string sha256_hex(std::span<const uint8_t> data) {
    static constexpr char kHex[] = "0123456789abcdef";
    const auto d = sha256_bytes(data);
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i + 0] = kHex[(d[i] >> 4u) & 0xFu];
        out[2 * i + 1] = kHex[d[i] & 0xFu];
    }
    return out;
}

inline std::string sha256_hex(std::string_view ascii) {
    return sha256_hex(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(ascii.data()), ascii.size()));
}

} // namespace b70::fitq2
