#pragma once
// kernels/quant/fitq2_conformance.hpp — Stage 1 isolated, strictly default-OFF, env-free,
// stateless pure-C++20 FITQ 2.0 integer-output trellis CPU conformance implementation (#687).
//
// Attribution:
//   Implements conformance checks for FITQ 2.0.2 integer-output trellis quantization
//   (Apache-2.0 software / CC-BY-4.0 specification attribution to FITQ 2.0.2 authors per #687).
//   Zero external dependencies; zero edits to GGUF, XeBit4, K-quant, or Lossless paths.
//
// Kernel-gate purity:
//   0 getenv()/env_*() calls, 0 mutable global/static state (arcane_kernel_gate.py clean).
//
// Conformance invariants enforced:
//   1. Exact FITQ 2.0 packed 32-bit integer decoding for fq4 (4-bit), fq5 (5-bit), and
//      fq6 (6-bit) rings, including shorter legal rings (1 <= ring_len <= 128), zero-pad
//      tail verification, and stored per-row FP32 unit/scale preservation (never silently
//      replacing stored per-row unit with a canonical default!).
//   2. Fail-closed rejection of FITQ v1 format/version codes in v2 decoders
//      (FitqStatus::LegacyV1Rejected).
//   3. Exact factored signed-centre dot arithmetic (with signed-offset correction for
//      fq4/fq5/fq6 on signed INT8 XMX: q_i = u_i - z_off in int8_t, residual (z_off - centre)).
//   4. Deterministic portable block-128 A8 ties-to-even quantization + strict positive scale
//      floor (independent of host fesetround() state).
//   5. Exact normalized FP32 Walsh-Hadamard rotation (orthogonal & involutory) plus unrotated
//      A16 (FP16-rounded activation) path.
//   6. Strict manifest/version/schema/bounds/CRC-32 integrity validation catching truncated
//      payloads, non-zero trailing pad bits, schema mismatches, and 1-bit planted corruption.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace b70::fitq2 {

inline constexpr uint32_t kFitq2MagicLo = 0x51544946u; // "FITQ"
inline constexpr uint32_t kFitq2MagicHi = 0x00003032u; // "20\0\0"
inline constexpr uint32_t kFitq2FormatMajor = 2u;
inline constexpr uint32_t kFitq2FormatMinor = 0u;
inline constexpr uint32_t kFitq2SchemaVersion = 202u;  // FITQ 2.0.2
inline constexpr uint32_t kFitq2MaxRingLen = 128u;
inline constexpr uint32_t kFitq2A8BlockLen = 128u;
inline constexpr float kFitq2DefaultA8ScaleFloor = 1.0e-8f;

// Explicit format wire codes: 0x10..0x1f reserved for legacy FITQ v1 (MUST fail closed in v2!).
enum class FitqFormatCode : uint8_t {
    Invalid = 0x00,
    LegacyV1Fq4 = 0x14,
    LegacyV1Fq5 = 0x15,
    LegacyV1Fq6 = 0x16,
    V2Fq4 = 0x24,
    V2Fq5 = 0x25,
    V2Fq6 = 0x26
};

enum class FitqStatus : uint8_t {
    Ok = 0,
    LegacyV1Rejected = 1,
    InvalidMagic = 2,
    InvalidSchema = 3,
    InvalidFormat = 4,
    InvalidGeometry = 5,
    InvalidScaleOrCentre = 6,
    TruncatedPayload = 7,
    SizeMismatch = 8,
    CorruptPaddingBits = 9,
    ChecksumMismatch = 10,
    NonFiniteInput = 11,
    InvalidHadamardLen = 12
};

inline constexpr const char* fitq_status_name(FitqStatus s) noexcept {
    switch (s) {
        case FitqStatus::Ok: return "Ok";
        case FitqStatus::LegacyV1Rejected: return "LegacyV1Rejected";
        case FitqStatus::InvalidMagic: return "InvalidMagic";
        case FitqStatus::InvalidSchema: return "InvalidSchema";
        case FitqStatus::InvalidFormat: return "InvalidFormat";
        case FitqStatus::InvalidGeometry: return "InvalidGeometry";
        case FitqStatus::InvalidScaleOrCentre: return "InvalidScaleOrCentre";
        case FitqStatus::TruncatedPayload: return "TruncatedPayload";
        case FitqStatus::SizeMismatch: return "SizeMismatch";
        case FitqStatus::CorruptPaddingBits: return "CorruptPaddingBits";
        case FitqStatus::ChecksumMismatch: return "ChecksumMismatch";
        case FitqStatus::NonFiniteInput: return "NonFiniteInput";
        case FitqStatus::InvalidHadamardLen: return "InvalidHadamardLen";
    }
    return "Unknown";
}

inline constexpr bool is_legacy_v1_code(uint8_t raw_code) noexcept {
    return (raw_code >= 0x10u && raw_code <= 0x1fu);
}

inline constexpr uint32_t format_bits(FitqFormatCode fmt) noexcept {
    switch (fmt) {
        case FitqFormatCode::V2Fq4: return 4u;
        case FitqFormatCode::V2Fq5: return 5u;
        case FitqFormatCode::V2Fq6: return 6u;
        default: return 0u;
    }
}

// Signed INT8 XMX zero-offset z_off = 2^(b-1) mapping u in [0, 2^b - 1] to q = u - z_off in [-2^(b-1), 2^(b-1)-1].
inline constexpr int32_t format_signed_offset(FitqFormatCode fmt) noexcept {
    switch (fmt) {
        case FitqFormatCode::V2Fq4: return 8;  // q in [-8, +7]
        case FitqFormatCode::V2Fq5: return 16; // q in [-16, +15]
        case FitqFormatCode::V2Fq6: return 32; // q in [-32, +31]
        default: return 0;
    }
}

// Canonical symmetric half-integer centre (2^b - 1) / 2.0 (used only as default if caller constructs a row;
// decoders ALWAYS use the row's stored `row_unit` and `row_centre`!).
inline constexpr float canonical_symmetric_centre(FitqFormatCode fmt) noexcept {
    switch (fmt) {
        case FitqFormatCode::V2Fq4: return 7.5f;
        case FitqFormatCode::V2Fq5: return 15.5f;
        case FitqFormatCode::V2Fq6: return 31.5f;
        default: return 0.0f;
    }
}

// Canonical default unit (for comparison only — conformance requires preserving stored per-row unit!).
inline constexpr float canonical_default_unit(FitqFormatCode fmt) noexcept {
    switch (fmt) {
        case FitqFormatCode::V2Fq4: return 0.125f;
        case FitqFormatCode::V2Fq5: return 0.0625f;
        case FitqFormatCode::V2Fq6: return 0.03125f;
        default: return 0.0f;
    }
}

// Exact packed 32-bit word count for `ring_len` weights at `bits` bits per weight.
inline constexpr size_t packed_ring_words(uint32_t ring_len, uint32_t bits) noexcept {
    const uint64_t total_bits = static_cast<uint64_t>(ring_len) * static_cast<uint64_t>(bits);
    return static_cast<size_t>((total_bits + 31ull) / 32ull);
}

// Standard IEEE 802.3 CRC-32 (stateless bit-by-bit, zero static mutable tables) for corruption checks.
inline uint32_t crc32_words(const uint32_t* words, size_t count, uint32_t seed = 0u) noexcept {
    uint32_t crc = ~seed;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t w = words[i];
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte_val = static_cast<uint8_t>((w >> (8 * b)) & 0xffu);
            crc ^= static_cast<uint32_t>(byte_val);
            for (int bit = 0; bit < 8; ++bit) {
                const uint32_t mask = 0u - (crc & 1u);
                crc = (crc >> 1u) ^ (0xedb88320u & mask);
            }
        }
    }
    return ~crc;
}

// Exact 2-step integer-output trellis transition over b-bit symbols in a ring:
// Maps raw packed b-bit trellis symbol `sym` and running state `state` into unsigned integer level `u`
// in [0, (1<<b)-1] bijectively (reversible for exact encoder/decoder conformance testing).
inline constexpr uint8_t trellis_step_decode(uint8_t sym, uint8_t& state, uint32_t bits) noexcept {
    const uint8_t mask = static_cast<uint8_t>((1u << bits) - 1u);
    const uint8_t s = static_cast<uint8_t>(sym & mask);
    // Bijective Feistel-like mixing with prior trellis state (reversible given state).
    const uint8_t mix = static_cast<uint8_t>(((state * 5u + 3u) ^ (state >> 1u)) & mask);
    const uint8_t u = static_cast<uint8_t>((s ^ mix) & mask);
    state = static_cast<uint8_t>(((state << 1u) ^ u ^ 0x5au) & mask);
    return u;
}

inline constexpr uint8_t trellis_step_encode(uint8_t target_u, uint8_t& state, uint32_t bits) noexcept {
    const uint8_t mask = static_cast<uint8_t>((1u << bits) - 1u);
    const uint8_t u = static_cast<uint8_t>(target_u & mask);
    const uint8_t mix = static_cast<uint8_t>(((state * 5u + 3u) ^ (state >> 1u)) & mask);
    const uint8_t sym = static_cast<uint8_t>((u ^ mix) & mask);
    state = static_cast<uint8_t>(((state << 1u) ^ u ^ 0x5au) & mask);
    return sym;
}

// Pack a ring of `ring_len` (1..128) unsigned integer levels `levels[i] in [0, (1<<bits)-1]`
// through the FITQ 2.0 trellis encoder into tightly packed 32-bit LE words (unused tail bits = 0).
inline FitqStatus pack_trellis_ring_u32(FitqFormatCode fmt,
                                        std::span<const uint8_t> levels,
                                        uint8_t initial_state,
                                        std::vector<uint32_t>& out_words) {
    out_words.clear();
    const uint32_t bits = format_bits(fmt);
    if (bits == 0u) {
        return is_legacy_v1_code(static_cast<uint8_t>(fmt)) ? FitqStatus::LegacyV1Rejected : FitqStatus::InvalidFormat;
    }
    if (levels.empty() || levels.size() > kFitq2MaxRingLen) {
        return FitqStatus::InvalidGeometry;
    }
    const uint8_t max_level = static_cast<uint8_t>((1u << bits) - 1u);
    const size_t n_words = packed_ring_words(static_cast<uint32_t>(levels.size()), bits);
    out_words.assign(n_words, 0u);

    uint8_t state = static_cast<uint8_t>(initial_state & max_level);
    uint32_t bit_pos = 0;
    for (size_t i = 0; i < levels.size(); ++i) {
        if (levels[i] > max_level) {
            out_words.clear();
            return FitqStatus::InvalidGeometry;
        }
        const uint32_t sym = trellis_step_encode(levels[i], state, bits);
        const size_t wi = bit_pos / 32u;
        const uint32_t bo = bit_pos % 32u;
        out_words[wi] |= (sym << bo);
        if (bo + bits > 32u) {
            out_words[wi + 1u] |= (sym >> (32u - bo));
        }
        bit_pos += bits;
    }
    return FitqStatus::Ok;
}

// Decode a packed 32-bit FITQ 2.0 ring of length `ring_len` (1..128) into signed int8_t levels
// `q_i = u_i - z_off` (ready for signed INT8 XMX dot!) AND unsigned levels `u_i`.
// Enforces exact word count and zero trailing padding bits fail-closed!
inline FitqStatus decode_trellis_ring_u32(FitqFormatCode fmt,
                                          std::span<const uint32_t> words,
                                          uint32_t ring_len,
                                          uint8_t initial_state,
                                          std::span<int8_t> out_signed_q,
                                          std::span<uint8_t> out_unsigned_u = {}) noexcept {
    const uint32_t bits = format_bits(fmt);
    if (bits == 0u) {
        return is_legacy_v1_code(static_cast<uint8_t>(fmt)) ? FitqStatus::LegacyV1Rejected : FitqStatus::InvalidFormat;
    }
    if (ring_len == 0u || ring_len > kFitq2MaxRingLen) {
        return FitqStatus::InvalidGeometry;
    }
    if (out_signed_q.size() < ring_len || (!out_unsigned_u.empty() && out_unsigned_u.size() < ring_len)) {
        return FitqStatus::SizeMismatch;
    }
    const size_t need_words = packed_ring_words(ring_len, bits);
    if (words.size() < need_words) return FitqStatus::TruncatedPayload;
    if (words.size() > need_words) return FitqStatus::SizeMismatch;

    // Verify all unused trailing padding bits in the final 32-bit word are strictly zero!
    const uint32_t total_bits = ring_len * bits;
    const uint32_t rem_bits = total_bits % 32u;
    if (rem_bits != 0u) {
        const uint32_t pad_mask = ~((1u << rem_bits) - 1u);
        if ((words[need_words - 1u] & pad_mask) != 0u) {
            return FitqStatus::CorruptPaddingBits;
        }
    }

    const uint32_t sym_mask = (1u << bits) - 1u;
    const int32_t z_off = format_signed_offset(fmt);
    uint8_t state = static_cast<uint8_t>(initial_state & sym_mask);
    uint32_t bit_pos = 0;

    for (uint32_t i = 0; i < ring_len; ++i) {
        const size_t wi = bit_pos / 32u;
        const uint32_t bo = bit_pos % 32u;
        uint32_t sym = (words[wi] >> bo) & sym_mask;
        if (bo + bits > 32u) {
            sym |= ((words[wi + 1u] << (32u - bo)) & sym_mask);
        }
        const uint8_t u = trellis_step_decode(static_cast<uint8_t>(sym), state, bits);
        out_signed_q[i] = static_cast<int8_t>(static_cast<int32_t>(u) - z_off);
        if (!out_unsigned_u.empty()) out_unsigned_u[i] = u;
        bit_pos += bits;
    }
    return FitqStatus::Ok;
}

// Strict FITQ 2.0 manifest & per-row descriptor (stored per-row unit & centre!).
struct Fitq2Manifest {
    uint32_t magic_lo = kFitq2MagicLo;
    uint32_t magic_hi = kFitq2MagicHi;
    uint32_t format_major = kFitq2FormatMajor;
    uint32_t format_minor = kFitq2FormatMinor;
    uint32_t schema_version = kFitq2SchemaVersion;
    uint8_t raw_format_code = static_cast<uint8_t>(FitqFormatCode::V2Fq4);
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t ring_len = kFitq2MaxRingLen; // nominal ring length (last ring may be shorter: 1..ring_len)
    bool hadamard_rotated = false;
};

struct Fitq2RowBlob {
    uint32_t row_index = 0;
    uint32_t cols = 0;
    uint8_t initial_state = 0;
    float stored_row_unit = 0.0f;   // MUST be preserved (never substituted with canonical default!)
    float stored_row_centre = 0.0f; // stored signed-centre offset (e.g. 7.5/15.5/31.5 or calibrated centre)
    uint32_t payload_crc32 = 0;
    std::vector<uint32_t> packed_words;
};

inline FitqStatus validate_manifest(const Fitq2Manifest& m) noexcept {
    if (m.magic_lo != kFitq2MagicLo || m.magic_hi != kFitq2MagicHi) {
        return FitqStatus::InvalidMagic;
    }
    if (m.format_major == 1u || is_legacy_v1_code(m.raw_format_code)) {
        return FitqStatus::LegacyV1Rejected;
    }
    if (m.format_major != kFitq2FormatMajor || m.format_minor != kFitq2FormatMinor ||
        m.schema_version != kFitq2SchemaVersion) {
        return FitqStatus::InvalidSchema;
    }
    const auto fmt = static_cast<FitqFormatCode>(m.raw_format_code);
    if (format_bits(fmt) == 0u) return FitqStatus::InvalidFormat;
    if (m.rows == 0u || m.cols == 0u || m.ring_len == 0u || m.ring_len > kFitq2MaxRingLen) {
        return FitqStatus::InvalidGeometry;
    }
    return FitqStatus::Ok;
}

inline size_t expected_row_words(FitqFormatCode fmt, uint32_t cols, uint32_t ring_len) noexcept {
    const uint32_t bits = format_bits(fmt);
    if (bits == 0u || cols == 0u || ring_len == 0u || ring_len > kFitq2MaxRingLen) return 0u;
    size_t total = 0;
    for (uint32_t off = 0; off < cols; off += ring_len) {
        const uint32_t len = std::min(ring_len, cols - off);
        total += packed_ring_words(len, bits);
    }
    return total;
}

// Validate manifest + row header + CRC-32 checksum + ring padding, and decode entire row
// into signed int8_t XMX weights `out_q` (preserving stored_row_unit & stored_row_centre!).
inline FitqStatus validate_and_decode_row(const Fitq2Manifest& manifest,
                                          const Fitq2RowBlob& row,
                                          std::span<int8_t> out_q) noexcept {
    const FitqStatus mst = validate_manifest(manifest);
    if (mst != FitqStatus::Ok) return mst;
    if (row.row_index >= manifest.rows || row.cols != manifest.cols) {
        return FitqStatus::InvalidGeometry;
    }
    if (!std::isfinite(row.stored_row_unit) || row.stored_row_unit <= 0.0f ||
        !std::isfinite(row.stored_row_centre)) {
        return FitqStatus::InvalidScaleOrCentre;
    }
    if (out_q.size() < row.cols) return FitqStatus::SizeMismatch;

    const auto fmt = static_cast<FitqFormatCode>(manifest.raw_format_code);
    const size_t need_words = expected_row_words(fmt, row.cols, manifest.ring_len);
    if (row.packed_words.size() < need_words) return FitqStatus::TruncatedPayload;
    if (row.packed_words.size() > need_words) return FitqStatus::SizeMismatch;

    const uint32_t got_crc = crc32_words(row.packed_words.data(), row.packed_words.size());
    if (got_crc != row.payload_crc32) {
        return FitqStatus::ChecksumMismatch;
    }

    const uint32_t bits = format_bits(fmt);
    size_t word_off = 0;
    for (uint32_t col_off = 0; col_off < row.cols; col_off += manifest.ring_len) {
        const uint32_t len = std::min(manifest.ring_len, row.cols - col_off);
        const size_t rw = packed_ring_words(len, bits);
        const uint8_t ring_seed = static_cast<uint8_t>((row.initial_state + (col_off / manifest.ring_len)) & 0xffu);
        const FitqStatus rst = decode_trellis_ring_u32(
            fmt,
            std::span<const uint32_t>(row.packed_words.data() + word_off, rw),
            len,
            ring_seed,
            out_q.subspan(col_off, len));
        if (rst != FitqStatus::Ok) return rst;
        word_off += rw;
    }
    return FitqStatus::Ok;
}

// Helper to build a valid FITQ 2.0 row blob (for conformance tests).
inline FitqStatus encode_row_blob(const Fitq2Manifest& manifest,
                                  uint32_t row_index,
                                  std::span<const uint8_t> levels,
                                  uint8_t initial_state,
                                  float stored_row_unit,
                                  float stored_row_centre,
                                  Fitq2RowBlob& out_row) {
    out_row = {};
    const FitqStatus mst = validate_manifest(manifest);
    if (mst != FitqStatus::Ok) return mst;
    if (row_index >= manifest.rows || levels.size() != manifest.cols) return FitqStatus::InvalidGeometry;
    if (!std::isfinite(stored_row_unit) || stored_row_unit <= 0.0f || !std::isfinite(stored_row_centre)) {
        return FitqStatus::InvalidScaleOrCentre;
    }
    const auto fmt = static_cast<FitqFormatCode>(manifest.raw_format_code);
    out_row.row_index = row_index;
    out_row.cols = manifest.cols;
    out_row.initial_state = initial_state;
    out_row.stored_row_unit = stored_row_unit;
    out_row.stored_row_centre = stored_row_centre;

    std::vector<uint32_t> ring_words;
    for (uint32_t col_off = 0; col_off < manifest.cols; col_off += manifest.ring_len) {
        const uint32_t len = std::min(manifest.ring_len, manifest.cols - col_off);
        const uint8_t ring_seed = static_cast<uint8_t>((initial_state + (col_off / manifest.ring_len)) & 0xffu);
        const FitqStatus st = pack_trellis_ring_u32(fmt, levels.subspan(col_off, len), ring_seed, ring_words);
        if (st != FitqStatus::Ok) return st;
        out_row.packed_words.insert(out_row.packed_words.end(), ring_words.begin(), ring_words.end());
    }
    out_row.payload_crc32 = crc32_words(out_row.packed_words.data(), out_row.packed_words.size());
    return FitqStatus::Ok;
}

// Deterministic portable IEEE-754 round-to-nearest ties-to-even (independent of fesetround!).
inline int32_t round_ties_to_even_f32(float x) noexcept {
    const float fl = std::floor(x);
    const float diff = x - fl;
    const int64_t lo = static_cast<int64_t>(fl);
    if (diff < 0.5f) return static_cast<int32_t>(lo);
    if (diff > 0.5f) return static_cast<int32_t>(lo + 1);
    // Exact tie (diff == 0.5): choose even integer!
    return static_cast<int32_t>(((lo & 1ll) == 0ll) ? lo : (lo + 1));
}

// Portable IEEE-754 FP32 -> FP16 -> FP32 roundtrip for unrotated A16 activation conformance path.
inline float round_to_fp16_f32(float f) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const uint32_t exp = (x >> 23u) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    uint16_t h = 0;
    if (exp == 0xffu) {
        h = static_cast<uint16_t>(sign | 0x7c00u | (mant ? (0x0200u | (mant >> 13u)) : 0u));
    } else {
        const int e = static_cast<int>(exp) - 127 + 15;
        if (e <= 0) {
            h = static_cast<uint16_t>(sign);
        } else if (e >= 31) {
            h = static_cast<uint16_t>(sign | 0x7c00u);
        } else {
            // Ties-to-even rounding of the 13 dropped mantissa bits!
            const uint32_t drop = mant & 0x1fffu;
            uint32_t hm = mant >> 13u;
            if (drop > 0x1000u || (drop == 0x1000u && (hm & 1u) != 0u)) {
                ++hm;
                if (hm == 0x0400u) {
                    hm = 0;
                    if (e + 1 >= 31) return std::bit_cast<float>((sign << 16u) | 0x7f800000u);
                    h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 1) << 10u));
                } else {
                    h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10u) | hm);
                }
            } else {
                h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10u) | hm);
            }
        }
    }
    const uint32_t hs = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t he = (h >> 10u) & 0x1fu;
    const uint32_t hm = h & 0x03ffu;
    if (he == 0u) return std::bit_cast<float>(hs);
    if (he == 0x1fu) return std::bit_cast<float>(hs | 0x7f800000u | (hm << 13u));
    return std::bit_cast<float>(hs | ((he + 112u) << 23u) | (hm << 13u));
}

struct A8Block128 {
    float scale = kFitq2DefaultA8ScaleFloor;
    uint32_t count = 0;
    int32_t qx_sum = 0; // Precomputed sum_i qx[i] for factored signed-centre correction!
    std::array<int8_t, kFitq2A8BlockLen> qx{};
};

// Block-128 A8 quantization with deterministic ties-to-even rounding and strict scale floor.
inline FitqStatus quantize_a8_block128(std::span<const float> x,
                                       A8Block128& out_blk,
                                       float scale_floor = kFitq2DefaultA8ScaleFloor) noexcept {
    out_blk = {};
    if (x.empty() || x.size() > kFitq2A8BlockLen) return FitqStatus::InvalidGeometry;
    if (!std::isfinite(scale_floor) || scale_floor <= 0.0f) return FitqStatus::InvalidScaleOrCentre;

    float amax = 0.0f;
    for (float v : x) {
        if (!std::isfinite(v)) return FitqStatus::NonFiniteInput;
        const float av = std::fabs(v);
        if (av > amax) amax = av;
    }
    const float raw_scale = amax / 127.0f;
    const float scale = (raw_scale > scale_floor) ? raw_scale : scale_floor;
    out_blk.scale = scale;
    out_blk.count = static_cast<uint32_t>(x.size());

    int32_t sum = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        int32_t q = round_ties_to_even_f32(x[i] / scale);
        q = std::clamp(q, -127, 127);
        out_blk.qx[i] = static_cast<int8_t>(q);
        sum += q;
    }
    out_blk.qx_sum = sum;
    return FitqStatus::Ok;
}

// Exact normalized FP32 Walsh-Hadamard transform (orthogonal & involutory: H^T = H, H^2 = I).
inline FitqStatus hadamard_transform_f32(std::span<float> data) noexcept {
    const size_t n = data.size();
    if (n == 0u || (n & (n - 1u)) != 0u) return FitqStatus::InvalidHadamardLen;
    for (float v : data) {
        if (!std::isfinite(v)) return FitqStatus::NonFiniteInput;
    }
    for (size_t step = 1u; step < n; step <<= 1u) {
        for (size_t i = 0; i < n; i += (step << 1u)) {
            for (size_t j = 0; j < step; ++j) {
                const float a = data[i + j];
                const float b = data[i + j + step];
                data[i + j] = a + b;
                data[i + j + step] = a - b;
            }
        }
    }
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (float& v : data) v *= inv_sqrt_n;
    return FitqStatus::Ok;
}

// Factored signed-centre dot product on signed INT8 weights `q_w` and block-128 A8 activations:
//   w_i = row_unit * (q_w[i] + (z_off - row_centre))
//   dot = row_unit * sum_b s_{x,b} * ( int32_dot(q_w_b, qx_b) + (z_off - row_centre) * qx_sum_b )
inline double factored_signed_centre_dot_a8(FitqFormatCode fmt,
                                            std::span<const int8_t> q_w,
                                            float stored_row_unit,
                                            float stored_row_centre,
                                            std::span<const A8Block128> x_blocks) noexcept {
    const double centre_corr = static_cast<double>(format_signed_offset(fmt)) - static_cast<double>(stored_row_centre);
    double acc = 0.0;
    size_t col = 0;
    for (const auto& blk : x_blocks) {
        int32_t idot = 0;
        for (uint32_t i = 0; i < blk.count; ++i) {
            idot += static_cast<int32_t>(q_w[col + i]) * static_cast<int32_t>(blk.qx[i]);
        }
        acc += static_cast<double>(blk.scale) *
               (static_cast<double>(idot) + centre_corr * static_cast<double>(blk.qx_sum));
        col += blk.count;
    }
    return static_cast<double>(stored_row_unit) * acc;
}

// Factored signed-centre dot product on FP32/A16 activations `x` (unrotated or rotated):
//   dot = row_unit * ( sum_i q_w[i] * x[i] + (z_off - row_centre) * sum_i x[i] )
inline double factored_signed_centre_dot_fp(FitqFormatCode fmt,
                                            std::span<const int8_t> q_w,
                                            float stored_row_unit,
                                            float stored_row_centre,
                                            std::span<const float> x) noexcept {
    const double centre_corr = static_cast<double>(format_signed_offset(fmt)) - static_cast<double>(stored_row_centre);
    double qdot = 0.0;
    double xsum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double xv = static_cast<double>(x[i]);
        qdot += static_cast<double>(q_w[i]) * xv;
        xsum += xv;
    }
    return static_cast<double>(stored_row_unit) * (qdot + centre_corr * xsum);
}

// Exact effective bits-per-weight calculator (including per-row stored unit + centre + CRC metadata).
inline double effective_bpw_row_metadata(FitqFormatCode fmt, uint32_t cols, bool include_crc32 = true) noexcept {
    const uint32_t bits = format_bits(fmt);
    if (bits == 0u || cols == 0u) return 0.0;
    const size_t payload_bits = expected_row_words(fmt, cols, kFitq2MaxRingLen) * 32u;
    const size_t meta_bits = 64u + (include_crc32 ? 32u : 0u); // FP32 unit + FP32 centre (+ optional CRC-32)
    return static_cast<double>(payload_bits + meta_bits) / static_cast<double>(cols);
}

} // namespace b70::fitq2
