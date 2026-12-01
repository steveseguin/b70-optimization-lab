#pragma once
// df2_q4_reg.hpp: Round 22-A Tier-1 Prototype — Zero-Spill grf_size<128> Q4_0 FP16-DPAS (`dspreg_q4`)
// for DFlash2 backbone (45 matrices: 393 MB -> 208 MB) and 48K df2_lm_head shortlist (91.3 MB -> 62.2 MB).
//
// Tile layout ("dspreg_q4", exact 288 B / 16x32 tile = 9 * 32 B, 32-byte aligned):
//   Bytes [  0, 256): 16 rows x 16 packed nibble bytes (32 4-bit codes q in [0..15], value = (q - 8) * d),
//                     dword-striped for ONE coalesced 256-byte SG16 block read (`Uint4`):
//                       step s in {0, 1} (inputs 16*s .. 16*s + 15):
//                         group g in {0, 1} (inputs 8*g .. 8*g + 7):
//                           lane ln in {0..15} (output row ln):
//                             dword at byte offset: s * 128 + g * 64 + ln * 4
//                             byte b in {0..3}:
//                               lo nibble (bits 0..3) = q(ln, 16*s + 8*g + 2*b + 0)
//                               hi nibble (bits 4..7) = q(ln, 16*s + 8*g + 2*b + 1)
//   Bytes [256, 288): 16 FP16 scales d[ln] at byte offset 256 + 2 * ln (ONE 32-byte SG16 block read).
//
// Register decode per DPAS step (2 dwords w0, w1 -> 8 packed FP16-pair Int8 words):
//   q0 = (int)(byte & 0xF) - 8, q1 = (int)(byte >> 4) - 8 -> FP32 * d -> sycl::half -> pack pair -> DPAS 8x16x16.
//   Uses 8 FEWER GRFs than Q8_0 dspreg (Uint4 vs Uint8), guaranteed 0 spills at grf_size<128>!
//
// Host-only mode: define INK_DF2Q4_HOST_ONLY before including (no SYCL headers included). Zero macros leaked.

#ifdef INK_DF2Q4_HOST_ONLY
#ifndef INK_DSPREG_HOST_ONLY
#define INK_DSPREG_HOST_ONLY 1
#define INK_DF2Q4_TEMP_DSPREG_HOST_ONLY 1
#endif
#endif

#include "dspark_ffn_reg.hpp"

#ifdef INK_DF2Q4_TEMP_DSPREG_HOST_ONLY
#undef INK_DSPREG_HOST_ONLY
#undef INK_DF2Q4_TEMP_DSPREG_HOST_ONLY
#endif

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#ifndef INK_DF2Q4_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#endif

namespace ink::df2q4 {

inline constexpr int SLOTS = ink::dspreg::SLOTS;        // 8
inline constexpr int SG_SIZE = ink::dspreg::SG_SIZE;    // 16
inline constexpr int WG_SG = ink::dspreg::WG_SG;        // 8
inline constexpr int WG_ITEMS = ink::dspreg::WG_ITEMS;  // 128
inline constexpr int TILE_ROWS = ink::dspreg::TILE_ROWS;// 16
inline constexpr int TILE_K = ink::dspreg::TILE_K;      // 32
inline constexpr int STEP_K = ink::dspreg::STEP_K;      // 16
inline constexpr int GUS_KS = 4;                        // 4 gate + 4 up SGs/WG
inline constexpr int GRF_SIZE = 128;

inline constexpr int TILE_CODE_BYTES = 256;             // 16 rows x 16 nibble bytes (Uint4/lane)
inline constexpr int TILE_SCALE_BYTES = 32;             // 16 rows x 2-byte FP16 scales
inline constexpr int TILE_BYTES = TILE_CODE_BYTES + TILE_SCALE_BYTES; // 288 B (9 * 32)
inline constexpr size_t ALIGN_W = 32;                   // natural alignment of 288 B tiles
inline constexpr size_t ALIGN_X = 16;                   // 16-byte aligned FP16 X[8][K]
inline constexpr size_t ALIGN_Y_F32 = 4;
inline constexpr size_t ALIGN_Y_H16 = 2;

inline constexpr int Q6K_BLOCK_BYTES = 210;

// Quantization scale rules for symmetric 4-bit blocks (q in [0..15], signed q - 8 in [-8..+7]):
//   GGML_MAX8: classic ggml Q4_0 (`d = signed_amax / -8.0f`, gives 8 levels in dominant direction)
//   SYM_MAX7:  symmetric `d = amax / 7.0f`
//   LS_MSE:    ggml init + 2-step least-squares scale refinement minimizing block L2 error (default!)
enum class Q4Rule : int { GGML_MAX8 = 0, SYM_MAX7 = 1, LS_MSE = 2 };

// ---- Pure geometry & tile addressing helpers -------------------------------------------------------------------

constexpr bool ks_ok(int ks) noexcept { return ks == 2 || ks == 8; }
constexpr int ntw_of(int ks) noexcept { return ks_ok(ks) ? (WG_SG / ks) : 0; }
constexpr int ntiles_of(int N) noexcept { return (N > 0 && (N % TILE_ROWS) == 0) ? (N / TILE_ROWS) : 0; }
constexpr int kb_of(int K) noexcept { return (K > 0 && (K % TILE_K) == 0) ? (K / TILE_K) : 0; }
constexpr int nwg_of(int N, int ks) noexcept {
    if (!ks_ok(ks) || N <= 0 || (N % TILE_ROWS) != 0) return 0;
    const int nt = N / TILE_ROWS;
    const int ntw = WG_SG / ks;
    return (nt + ntw - 1) / ntw;
}

// Byte offset of packed nibble byte for step s in {0,1}, group g in {0,1}, lane ln in {0..15}, byte b in {0..3}.
// Holds inputs k = 16*s + 8*g + 2*b (lo nibble) and k + 1 (hi nibble) for output row ln.
constexpr int tile_code_offset(int s, int g, int ln, int b) noexcept {
    return s * 128 + g * 64 + ln * 4 + b;
}
constexpr int tile_scale_offset(int ln) noexcept { return TILE_CODE_BYTES + 2 * ln; }
constexpr size_t tile_byte_offset(int nt, int KB, int b) noexcept {
    return (static_cast<size_t>(nt) * static_cast<size_t>(KB) + static_cast<size_t>(b)) *
           static_cast<size_t>(TILE_BYTES);
}

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline bool add_ok(size_t a, size_t b, size_t &out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}
inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0 && (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
}
inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t x = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - x;
}
inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}
inline bool q4_tile_bytes_checked(int N, int K, size_t &out) noexcept {
    if (N <= 0 || (N % TILE_ROWS) != 0 || K <= 0 || (K % TILE_K) != 0) return false;
    size_t nt_kb = 0;
    if (!mul_ok(static_cast<size_t>(N / TILE_ROWS), static_cast<size_t>(K / TILE_K), nt_kb)) return false;
    return mul_ok(nt_kb, static_cast<size_t>(TILE_BYTES), out);
}

inline int clamp_q4(int v) noexcept { return v < 0 ? 0 : (v > 15 ? 15 : v); }

inline float clamp_f16_scale(float x) noexcept {
    // Max |d| so that every decoded DPAS weight (q * d for q in [-8..+7]) stays strictly finite in FP16 (8 * 8188 = 65504).
    constexpr float F16_Q4_SCALE_MAX = 65504.0f / 8.0f; // 8188.0f (exact in FP16!)
    if (!std::isfinite(x)) return 0.0f;
    if (x > F16_Q4_SCALE_MAX) return F16_Q4_SCALE_MAX;
    if (x < -F16_Q4_SCALE_MAX) return -F16_Q4_SCALE_MAX;
    return x;
}

// Quantize 32 FP32 weights into 16 packed nibble bytes (lo=even, hi=odd) + FP16 scale bits.
inline void quantize_block_q4(const float w32[TILE_K], uint8_t q16[16], uint16_t &d_bits,
                              Q4Rule rule = Q4Rule::LS_MSE) noexcept {
    float amax = 0.0f;
    float max_signed = 0.0f;
    for (int i = 0; i < TILE_K; ++i) {
        const float v = std::isfinite(w32[i]) ? w32[i] : 0.0f;
        const float av = std::fabs(v);
        if (av > amax) {
            amax = av;
            max_signed = v;
        }
    }
    if (amax == 0.0f) {
        d_bits = 0u;
        for (int i = 0; i < 16; ++i) q16[i] = 0x88u; // (8 - 8) = 0
        return;
    }

    const float d = clamp_f16_scale((rule == Q4Rule::SYM_MAX7) ? (amax / 7.0f) : (max_signed / -8.0f));
    uint16_t best_db = ink::dspreg::f32_to_f16_bits(d);
    float df = ink::dspreg::f16_to_f32(best_db);
    if (!std::isfinite(df) || df == 0.0f) {
        d_bits = 0u;
        for (int i = 0; i < 16; ++i) q16[i] = 0x88u;
        return;
    }

    auto encode_and_mse = [&](float scale, uint8_t out_q[TILE_K]) noexcept -> double {
        const float inv = (std::isfinite(scale) && scale != 0.0f) ? (1.0f / scale) : 0.0f;
        double err = 0.0;
        for (int i = 0; i < TILE_K; ++i) {
            const float x = std::isfinite(w32[i]) ? w32[i] : 0.0f;
            const float scaled = x * inv;
            int qi = 8;
            if (!std::isfinite(scaled)) {
                qi = (scaled < 0.0f) ? 0 : 15;
            } else if (scaled <= -8.0f) {
                qi = 0;
            } else if (scaled >= 7.0f) {
                qi = 15;
            } else {
                qi = clamp_q4(static_cast<int>(std::lrintf(scaled)) + 8);
            }
            out_q[i] = static_cast<uint8_t>(qi);
            const double recon = static_cast<double>(qi - 8) * static_cast<double>(scale);
            const double diff = static_cast<double>(x) - recon;
            err += diff * diff;
        }
        return err;
    };

    uint8_t best_q[TILE_K];
    double best_err = encode_and_mse(df, best_q);

    if (rule == Q4Rule::LS_MSE) {
        // Test both sign orientations & 2-step alternating least-squares scale refinement (strictly finite FP16).
        const float init_scales[3] = {
            clamp_f16_scale(max_signed / -8.0f),
            clamp_f16_scale(amax / 7.5f),
            clamp_f16_scale(-amax / 7.5f),
        };
        for (float s0 : init_scales) {
            float sc = ink::dspreg::f16_to_f32(ink::dspreg::f32_to_f16_bits(s0));
            if (!std::isfinite(sc) || sc == 0.0f) continue;
            uint8_t qtmp[TILE_K];
            for (int it = 0; it < 2; ++it) {
                const double e = encode_and_mse(sc, qtmp);
                if (std::isfinite(e) && e < best_err) {
                    best_err = e;
                    best_db = ink::dspreg::f32_to_f16_bits(sc);
                    std::memcpy(best_q, qtmp, TILE_K);
                }
                double num = 0.0, den = 0.0;
                for (int i = 0; i < TILE_K; ++i) {
                    const double qs = static_cast<double>(static_cast<int>(qtmp[i]) - 8);
                    const double xv = std::isfinite(w32[i]) ? static_cast<double>(w32[i]) : 0.0;
                    num += xv * qs;
                    den += qs * qs;
                }
                if (den <= 0.0 || !std::isfinite(num)) break;
                const float nxt_raw = clamp_f16_scale(static_cast<float>(num / den));
                const uint16_t nxt_db = ink::dspreg::f32_to_f16_bits(nxt_raw);
                const float nxt_sc = ink::dspreg::f16_to_f32(nxt_db);
                if (!std::isfinite(nxt_sc) || nxt_sc == 0.0f || nxt_sc == sc) break;
                sc = nxt_sc;
            }
            const double ef = encode_and_mse(sc, qtmp);
            if (std::isfinite(ef) && ef < best_err) {
                best_err = ef;
                best_db = ink::dspreg::f32_to_f16_bits(sc);
                std::memcpy(best_q, qtmp, TILE_K);
            }
        }
    }

    d_bits = best_db;
    for (int i = 0; i < 16; ++i) {
        q16[i] = static_cast<uint8_t>((best_q[2 * i] & 0xFu) | ((best_q[2 * i + 1] & 0xFu) << 4));
    }
}

// Write one row lane `ln` of one 288-byte Q4 tile from 16 packed nibble bytes + FP16 scale bits.
inline void write_tile_lane(uint8_t *tile, int ln, const uint8_t q16[16], uint16_t d_bits) noexcept {
    for (int s = 0; s < 2; ++s) {
        for (int g = 0; g < 2; ++g) {
            for (int b = 0; b < 4; ++b) {
                tile[tile_code_offset(s, g, ln, b)] = q16[s * 8 + g * 4 + b];
            }
        }
    }
    tile[tile_scale_offset(ln) + 0] = static_cast<uint8_t>(d_bits & 0xFFu);
    tile[tile_scale_offset(ln) + 1] = static_cast<uint8_t>(d_bits >> 8);
}

// Decode one Q4_0 dword (8 nibbles = 4 FP16 pairs) into 4 packed FP16-pair B-words (exact device formula).
inline void decode_q4_dword_to_bwords(uint32_t u, float dsc, uint32_t b4[4]) noexcept {
    for (int b = 0; b < 4; ++b) {
        const uint32_t byte = (u >> (8 * b)) & 0xFFu;
        const int q0 = static_cast<int>(byte & 0xFu) - 8;
        const int q1 = static_cast<int>((byte >> 4) & 0xFu) - 8;
        const uint16_t h0 = ink::dspreg::f32_to_f16_bits(static_cast<float>(q0) * dsc);
        const uint16_t h1 = ink::dspreg::f32_to_f16_bits(static_cast<float>(q1) * dsc);
        b4[b] = ink::dspreg::pack_f16_pair(h0, h1);
    }
}

// Decode one 288-byte Q4 tile for lane `ln` into step-0 (`b0[8]`) and step-1 (`b1[8]`) FP16-DPAS B words.
inline void decode_tile_lane_bwords(const uint8_t *tile, int ln, uint32_t b0[8], uint32_t b1[8]) noexcept {
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, tile + tile_scale_offset(ln), sizeof(uint16_t));
    const float dsc = ink::dspreg::f16_to_f32(d_bits);
    uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    std::memcpy(&u0, tile + tile_code_offset(0, 0, ln, 0), 4);
    std::memcpy(&u1, tile + tile_code_offset(0, 1, ln, 0), 4);
    std::memcpy(&u2, tile + tile_code_offset(1, 0, ln, 0), 4);
    std::memcpy(&u3, tile + tile_code_offset(1, 1, ln, 0), 4);
    decode_q4_dword_to_bwords(u0, dsc, b0 + 0);
    decode_q4_dword_to_bwords(u1, dsc, b0 + 4);
    decode_q4_dword_to_bwords(u2, dsc, b1 + 0);
    decode_q4_dword_to_bwords(u3, dsc, b1 + 4);
}

// Dequantize one 32-element chunk `c` (0..K/32-1) of a Q6_K row (raw GGUF or planar K_Q6_KP) into w32[32].
inline void dequant_q6_chunk(const uint8_t *row, int K, int c, bool planar, float w32[TILE_K]) noexcept {
    const int sb = c >> 3;
    const int ib = c & 7;
    const int n = ib >> 2;
    const int w = ib & 3;
    const uint8_t *ql = nullptr;
    const uint8_t *qh = nullptr;
    const int8_t *sc = nullptr;
    uint16_t d_bits = 0;
    if (planar) {
        const size_t kc = static_cast<size_t>(K);
        ql = row + 128 * static_cast<size_t>(sb) + 64 * n + 32 * (w & 1);
        qh = row + kc / 2 + 64 * static_cast<size_t>(sb) + 32 * n;
        sc = reinterpret_cast<const int8_t *>(row + kc / 2 + kc / 4) + 16 * sb + 8 * n + 2 * w;
        std::memcpy(&d_bits, row + kc / 2 + kc / 4 + kc / 16 + 2 * static_cast<size_t>(sb), 2);
    } else {
        const uint8_t *blk = row + static_cast<size_t>(sb) * Q6K_BLOCK_BYTES;
        ql = blk + 64 * n + 32 * (w & 1);
        qh = blk + 128 + 32 * n;
        sc = reinterpret_cast<const int8_t *>(blk + 192) + 8 * n + 2 * w;
        std::memcpy(&d_bits, blk + 208, 2);
    }
    const float d = ink::dspreg::f16_to_f32(d_bits);
    const int lo_shift = (w >> 1) * 4;
    const int hi_shift = 2 * w;
    for (int i = 0; i < 16; ++i) {
        const uint32_t q6 = ((ql[i] >> lo_shift) & 0xFu) | (((qh[i] >> hi_shift) & 3u) << 4);
        w32[i] = (d * static_cast<float>(sc[0])) * static_cast<float>(static_cast<int>(q6) - 32);
    }
    for (int i = 16; i < 32; ++i) {
        const uint32_t q6 = ((ql[i] >> lo_shift) & 0xFu) | (((qh[i] >> hi_shift) & 3u) << 4);
        w32[i] = (d * static_cast<float>(sc[1])) * static_cast<float>(static_cast<int>(q6) - 32);
    }
}

} // namespace detail

inline size_t repack_q4_bytes(int N, int K) {
    size_t bytes = 0;
    if (!detail::q4_tile_bytes_checked(N, K, bytes)) {
        throw std::invalid_argument("df2q4::repack_q4_bytes: invalid or overflowing shape");
    }
    return bytes;
}

// ---- Load-time Host Quantizers -> 288 B/tile dspreg_q4 ---------------------------------------------------------

// 1. Quantize & repack directly from raw GGUF Q8_0 rows ([N][K/32] x 34 B) into dspreg_q4.
inline void repack_q4_from_gguf_q8(const uint8_t *raw, size_t raw_bytes, uint8_t *dst, size_t dst_bytes,
                                   int N, int K, Q4Rule rule = Q4Rule::LS_MSE, int n_threads = 0) {
    size_t raw_need = 0, dst_need = 0;
    if (!ink::dspreg::detail::raw_q8_bytes_checked(N, K, raw_need) ||
        !detail::q4_tile_bytes_checked(N, K, dst_need)) {
        throw std::invalid_argument("df2q4::repack_q4_from_gguf_q8: invalid or overflowing shape");
    }
    if (!raw || !dst) throw std::invalid_argument("df2q4::repack_q4_from_gguf_q8: null buffer");
    if (raw_bytes < raw_need || dst_bytes < dst_need) {
        throw std::invalid_argument("df2q4::repack_q4_from_gguf_q8: buffer capacity too small");
    }
    if (!detail::range_ok(raw, raw_bytes) || !detail::range_ok(dst, dst_bytes)) {
        throw std::invalid_argument("df2q4::repack_q4_from_gguf_q8: buffer address overflow");
    }
    if (detail::ranges_overlap(raw, raw_bytes, dst, dst_bytes)) {
        throw std::invalid_argument("df2q4::repack_q4_from_gguf_q8: raw and dst overlap");
    }

    const int ntiles = N / TILE_ROWS;
    const int KB = K / TILE_K;
    ink::dspreg::detail::parallel_for_tiles(ntiles, n_threads, [&](int nt0, int nt1) {
        for (int nt = nt0; nt < nt1; ++nt) {
            for (int b = 0; b < KB; ++b) {
                uint8_t *tile = dst + tile_byte_offset(nt, KB, b);
                for (int ln = 0; ln < TILE_ROWS; ++ln) {
                    const uint8_t *blk =
                        raw + (static_cast<size_t>(nt * TILE_ROWS + ln) * static_cast<size_t>(KB) + static_cast<size_t>(b)) *
                                  static_cast<size_t>(ink::dspreg::GGUF_Q8_BLK_BYTES);
                    uint16_t d8_bits = 0;
                    std::memcpy(&d8_bits, blk, 2);
                    const float d8 = ink::dspreg::f16_to_f32(d8_bits);
                    float w32[TILE_K];
                    for (int i = 0; i < TILE_K; ++i) {
                        w32[i] = static_cast<float>(static_cast<int8_t>(blk[2 + i])) * d8;
                    }
                    uint8_t q16[16];
                    uint16_t d4_bits = 0;
                    detail::quantize_block_q4(w32, q16, d4_bits, rule);
                    detail::write_tile_lane(tile, ln, q16, d4_bits);
                }
            }
        }
    });
}

// 2. Quantize & repack selected rows (e.g., 48K df2_lm_head shortlist) from Q6_K (raw GGUF or planar K_Q6_KP).
//    row_ids == nullptr selects sequential rows [0 .. n_rows-1]. Rows [n_rows .. padded_rows) are zero-filled.
inline void repack_q4_from_q6_rows(const uint8_t *src, size_t src_bytes, size_t rb, int src_rows, bool planar,
                                   const int32_t *row_ids, int n_rows, int padded_rows, int K,
                                   uint8_t *dst, size_t dst_bytes, Q4Rule rule = Q4Rule::LS_MSE, int n_threads = 0) {
    if (src_rows <= 0 || n_rows <= 0 || n_rows > padded_rows || (padded_rows % TILE_ROWS) != 0 ||
        K <= 0 || (K % 256) != 0) {
        throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: invalid shape");
    }
    const size_t min_rb = planar
                              ? (static_cast<size_t>(K) / 2 + static_cast<size_t>(K) / 4 +
                                 static_cast<size_t>(K) / 16 + static_cast<size_t>(K) / 128)
                              : (static_cast<size_t>(K / 256) * Q6K_BLOCK_BYTES);
    size_t src_need = 0, dst_need = 0;
    if (rb < min_rb || !detail::mul_ok(static_cast<size_t>(src_rows), rb, src_need) ||
        !detail::q4_tile_bytes_checked(padded_rows, K, dst_need)) {
        throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: stride or size overflow");
    }
    if (!src || !dst) throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: null buffer");
    if (src_bytes < src_need || dst_bytes < dst_need) {
        throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: buffer capacity too small");
    }
    if (!detail::range_ok(src, src_bytes) || !detail::range_ok(dst, dst_bytes)) {
        throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: buffer address overflow");
    }
    if (detail::ranges_overlap(src, src_bytes, dst, dst_bytes)) {
        throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: src and dst overlap");
    }
    if (row_ids) {
        size_t ids_bytes = 0;
        if (!detail::mul_ok(static_cast<size_t>(n_rows), sizeof(int32_t), ids_bytes) ||
            !detail::range_ok(row_ids, ids_bytes)) {
            throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: row_ids byte extent overflow");
        }
        if (detail::ranges_overlap(dst, dst_bytes, row_ids, ids_bytes)) {
            throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: dst and row_ids overlap");
        }
        for (int r = 0; r < n_rows; ++r) {
            if (row_ids[r] < 0 || row_ids[r] >= src_rows) {
                throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: row_id out of range");
            }
        }
    } else if (n_rows > src_rows) {
        throw std::invalid_argument("df2q4::repack_q4_from_q6_rows: n_rows > src_rows");
    }

    const int ntiles = padded_rows / TILE_ROWS;
    const int KB = K / TILE_K;
    uint8_t zero_q[16];
    for (int i = 0; i < 16; ++i) zero_q[i] = 0x88u;

    ink::dspreg::detail::parallel_for_tiles(ntiles, n_threads, [&](int nt0, int nt1) {
        for (int nt = nt0; nt < nt1; ++nt) {
            for (int b = 0; b < KB; ++b) {
                uint8_t *tile = dst + tile_byte_offset(nt, KB, b);
                for (int ln = 0; ln < TILE_ROWS; ++ln) {
                    const int r = nt * TILE_ROWS + ln;
                    if (r >= n_rows) {
                        detail::write_tile_lane(tile, ln, zero_q, 0u);
                        continue;
                    }
                    const int sr = row_ids ? row_ids[r] : r;
                    const uint8_t *row = src + static_cast<size_t>(sr) * rb;
                    float w32[TILE_K];
                    detail::dequant_q6_chunk(row, K, b, planar, w32);
                    uint8_t q16[16];
                    uint16_t d4_bits = 0;
                    detail::quantize_block_q4(w32, q16, d4_bits, rule);
                    detail::write_tile_lane(tile, ln, q16, d4_bits);
                }
            }
        }
    });
}

// ---- Immutable fail-closed GemmPlan (supports backbone 8-slot FP32/FP16 & 48K df2_lm_head 1..7-slot FP32) -----

struct GemmPlanInput {
    int N = 0;               // Padded weight rows (> 0, multiple of 16)
    int K = 0;               // Input dim (> 0, multiple of 32 * KS)
    int KS = 0;              // K-split (2 or 8)
    int out_slots = SLOTS;   // Active slots to write (1..8; 8 for backbone, n=1..7 for df2_lm_head)
    int slot0 = 0;           // First input slot to write (0..8-out_slots; 0 normal, 1 if X holds [8][K] with anchor at 0)
    int n_rows_out = 0;      // Valid output rows to store (<= N; 0 defaults to N)
    int ldy = 0;             // Output row stride in elements (>= n_rows_out; 0 defaults to N)
    bool out_f16 = false;    // false: FP32 output (Y_f32), true: FP16 output (Y_h16)

    const uint8_t *W = nullptr;
    size_t w_bytes = 0;
    const uint16_t *X = nullptr; // FP16 [8][K] (16-byte aligned)
    size_t x_elems = 0;

    float *Y_f32 = nullptr;      // Required when !out_f16: [out_slots][ldy]
    uint16_t *Y_h16 = nullptr;   // Required when out_f16:  [out_slots][ldy]
    size_t y_elems = 0;
};

class GemmPlan {
public:
    GemmPlan() = delete;
    GemmPlan(const GemmPlan &) = default;
    GemmPlan(GemmPlan &&) = default;
    GemmPlan &operator=(const GemmPlan &) = delete;
    GemmPlan &operator=(GemmPlan &&) = delete;

    static bool validate(const GemmPlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (!ks_ok(in.KS)) return fail("KS must be 2 or 8");
        if (in.N <= 0 || (in.N % TILE_ROWS) != 0) return fail("N must be a positive multiple of 16");
        if (in.K <= 0 || (in.K % (TILE_K * in.KS)) != 0) return fail("K must be a positive multiple of 32*KS");
        if (in.out_slots < 1 || in.out_slots > SLOTS) return fail("out_slots must be in 1..8");
        if (in.slot0 < 0 || in.slot0 > SLOTS - in.out_slots) return fail("slot0 + out_slots > 8");

        const int n_out = (in.n_rows_out == 0) ? in.N : in.n_rows_out;
        const int ldy = (in.ldy == 0) ? in.N : in.ldy;
        if (n_out < 1 || n_out > in.N) return fail("n_rows_out must be in 1..N");
        if (ldy < n_out) return fail("ldy < n_rows_out");

        const int nwg = nwg_of(in.N, in.KS);
        size_t total_wi = 0;
        if (nwg <= 0 || !detail::mul_ok(static_cast<size_t>(nwg), static_cast<size_t>(WG_ITEMS), total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("grid work-items overflow INT_MAX");
        }

        const void *Yptr = in.out_f16 ? static_cast<const void *>(in.Y_h16) : static_cast<const void *>(in.Y_f32);
        const size_t y_esz = in.out_f16 ? sizeof(uint16_t) : sizeof(float);
        const size_t y_al = in.out_f16 ? ALIGN_Y_H16 : ALIGN_Y_F32;

        if (!in.W || !in.X || !Yptr) return fail("required pointer is null");
        if (!detail::aligned_ok(in.W, ALIGN_W)) return fail("W must be 32-byte aligned");
        if (!detail::aligned_ok(in.X, ALIGN_X)) return fail("X must be 16-byte aligned");
        if (!detail::aligned_ok(Yptr, y_al)) return fail("Y misaligned");

        size_t w_need = 0;
        if (!detail::q4_tile_bytes_checked(in.N, in.K, w_need)) return fail("W byte size overflow");
        if (in.w_bytes < w_need) return fail("w_bytes smaller than Q4 tile tensor");

        size_t x_need = 0, x_cap_b = 0;
        if (!detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(in.K), x_need) ||
            !detail::mul_ok(in.x_elems, sizeof(uint16_t), x_cap_b)) {
            return fail("X byte size overflow");
        }
        if (in.x_elems < x_need) return fail("x_elems smaller than 8*K");

        size_t y_off = 0, y_need = 0, y_cap_b = 0;
        if (!detail::mul_ok(static_cast<size_t>(in.out_slots - 1), static_cast<size_t>(ldy), y_off) ||
            !detail::add_ok(y_off, static_cast<size_t>(n_out), y_need) ||
            !detail::mul_ok(in.y_elems, y_esz, y_cap_b)) {
            return fail("Y byte size overflow");
        }
        if (in.y_elems < y_need) return fail("y_elems smaller than required output extent");

        if (!detail::range_ok(in.W, in.w_bytes) || !detail::range_ok(in.X, x_cap_b) || !detail::range_ok(Yptr, y_cap_b)) {
            return fail("buffer extent overflows address space");
        }
        if (detail::ranges_overlap(Yptr, y_cap_b, in.W, in.w_bytes) ||
            detail::ranges_overlap(Yptr, y_cap_b, in.X, x_cap_b)) {
            return fail("Y overlaps W or X");
        }
        return true;
    }

    static GemmPlan make(const GemmPlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2q4::GemmPlan::make: ") + (why ? why : "invalid"));
        }
        GemmPlanInput norm = in;
        if (norm.n_rows_out == 0) norm.n_rows_out = norm.N;
        if (norm.ldy == 0) norm.ldy = norm.N;
        return GemmPlan(norm);
    }

    int N() const noexcept { return in_.N; }
    int K() const noexcept { return in_.K; }
    int KS() const noexcept { return in_.KS; }
    int out_slots() const noexcept { return in_.out_slots; }
    int slot0() const noexcept { return in_.slot0; }
    int n_rows_out() const noexcept { return in_.n_rows_out; }
    int ldy() const noexcept { return in_.ldy; }
    bool out_f16() const noexcept { return in_.out_f16; }
    int ntiles() const noexcept { return in_.N / TILE_ROWS; }
    int kb() const noexcept { return in_.K / TILE_K; }
    int kbs() const noexcept { return (in_.K / TILE_K) / in_.KS; }
    int nwg() const noexcept { return nwg_of(in_.N, in_.KS); }
    const uint8_t *W() const noexcept { return in_.W; }
    const uint16_t *X() const noexcept { return in_.X; }
    float *Y_f32() const noexcept { return in_.Y_f32; }
    uint16_t *Y_h16() const noexcept { return in_.Y_h16; }

private:
    explicit GemmPlan(const GemmPlanInput &in) noexcept : in_(in) {}
    GemmPlanInput in_;
};

// ---- Immutable fail-closed GateUpSiluPlan (fused Q4_0 KS=4+4 gate+up+SiLU -> FP16 GH) --------------------------

struct GateUpSiluPlanInput {
    int N = 0; // FFN hidden dim > 0, multiple of 16 (6912)
    int K = 0; // Model dim > 0, multiple of 128 (2304)

    const uint8_t *W_gate = nullptr;
    size_t w_gate_bytes = 0;
    const uint8_t *W_up = nullptr;
    size_t w_up_bytes = 0;

    const uint16_t *X = nullptr; // FP16 [8][K]
    size_t x_elems = 0;
    uint16_t *GH = nullptr;      // FP16 [8][N]
    size_t gh_elems = 0;
};

class GateUpSiluPlan {
public:
    GateUpSiluPlan() = delete;
    GateUpSiluPlan(const GateUpSiluPlan &) = default;
    GateUpSiluPlan(GateUpSiluPlan &&) = default;
    GateUpSiluPlan &operator=(const GateUpSiluPlan &) = delete;
    GateUpSiluPlan &operator=(GateUpSiluPlan &&) = delete;

    static bool validate(const GateUpSiluPlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.N <= 0 || (in.N % TILE_ROWS) != 0) return fail("N must be a positive multiple of 16");
        if (in.K <= 0 || (in.K % (TILE_K * GUS_KS)) != 0) return fail("K must be a positive multiple of 128");
        const int ntiles = in.N / TILE_ROWS;
        size_t total_wi = 0;
        if (!detail::mul_ok(static_cast<size_t>(ntiles), static_cast<size_t>(WG_ITEMS), total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("grid work-items overflow INT_MAX");
        }
        if (!in.W_gate || !in.W_up || !in.X || !in.GH) return fail("required pointer is null");
        if (!detail::aligned_ok(in.W_gate, ALIGN_W) || !detail::aligned_ok(in.W_up, ALIGN_W)) {
            return fail("W_gate and W_up must be 32-byte aligned");
        }
        if (!detail::aligned_ok(in.X, ALIGN_X) || !detail::aligned_ok(in.GH, ALIGN_X)) {
            return fail("X and GH must be 16-byte aligned");
        }
        size_t w_need = 0;
        if (!detail::q4_tile_bytes_checked(in.N, in.K, w_need)) return fail("W byte size overflow");
        if (in.w_gate_bytes < w_need || in.w_up_bytes < w_need) return fail("W bytes too small");

        size_t x_need = 0, x_cap_b = 0, gh_need = 0, gh_cap_b = 0;
        if (!detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(in.K), x_need) ||
            !detail::mul_ok(in.x_elems, sizeof(uint16_t), x_cap_b) ||
            !detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(in.N), gh_need) ||
            !detail::mul_ok(in.gh_elems, sizeof(uint16_t), gh_cap_b)) {
            return fail("X or GH byte size overflow");
        }
        if (in.x_elems < x_need || in.gh_elems < gh_need) return fail("X or GH capacity too small");
        if (!detail::range_ok(in.W_gate, in.w_gate_bytes) || !detail::range_ok(in.W_up, in.w_up_bytes) ||
            !detail::range_ok(in.X, x_cap_b) || !detail::range_ok(in.GH, gh_cap_b)) {
            return fail("buffer address overflow");
        }
        if (detail::ranges_overlap(in.GH, gh_cap_b, in.W_gate, in.w_gate_bytes) ||
            detail::ranges_overlap(in.GH, gh_cap_b, in.W_up, in.w_up_bytes) ||
            detail::ranges_overlap(in.GH, gh_cap_b, in.X, x_cap_b)) {
            return fail("GH overlaps W_gate, W_up, or X");
        }
        return true;
    }

    static GateUpSiluPlan make(const GateUpSiluPlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2q4::GateUpSiluPlan::make: ") + (why ? why : "invalid"));
        }
        return GateUpSiluPlan(in);
    }

    int N() const noexcept { return in_.N; }
    int K() const noexcept { return in_.K; }
    int ntiles() const noexcept { return in_.N / TILE_ROWS; }
    int kb() const noexcept { return in_.K / TILE_K; }
    int kbs() const noexcept { return (in_.K / TILE_K) / GUS_KS; }
    int nwg() const noexcept { return ntiles(); }
    const uint8_t *W_gate() const noexcept { return in_.W_gate; }
    const uint8_t *W_up() const noexcept { return in_.W_up; }
    const uint16_t *X() const noexcept { return in_.X; }
    uint16_t *GH() const noexcept { return in_.GH; }

private:
    explicit GateUpSiluPlan(const GateUpSiluPlanInput &in) noexcept : in_(in) {}
    GateUpSiluPlanInput in_;
};

// ---- Exact Host Reference Models -------------------------------------------------------------------------------

inline void gemm_q4_host(const GemmPlan &plan) noexcept {
    const int K = plan.K();
    const int KS = plan.KS();
    const int NTW = ntw_of(KS);
    const int ntiles = plan.ntiles();
    const int KB = plan.kb();
    const int kbs = plan.kbs();
    const int nwg = plan.nwg();
    const int out_slots = plan.out_slots();
    const int slot0 = plan.slot0();
    const int n_out = plan.n_rows_out();
    const int ldy = plan.ldy();
    const uint8_t *W = plan.W();
    const uint16_t *X = plan.X();

    for (int wg = 0; wg < nwg; ++wg) {
        float red[ink::dspreg::SLM_RED_FLOATS];
        for (int sgi = 0; sgi < WG_SG; ++sgi) {
            const int nt = wg * NTW + sgi / KS;
            const int ks = sgi % KS;
            float acc[SLOTS][SG_SIZE]{};
            if (nt < ntiles) {
                const int b0 = ks * kbs;
                const uint8_t *wt = W + tile_byte_offset(nt, KB, b0);
                for (int b = 0; b < kbs; ++b) {
                    const uint8_t *tile = wt + static_cast<size_t>(b) * TILE_BYTES;
                    const int kc = TILE_K * (b0 + b);
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        uint32_t bw0[8], bw1[8];
                        detail::decode_tile_lane_bwords(tile, ln, bw0, bw1);
                        for (int t = 0; t < SLOTS; ++t) {
                            const uint16_t *xr0 = X + static_cast<size_t>(t) * K + kc;
                            const uint16_t *xr1 = xr0 + STEP_K;
                            acc[t][ln] = ink::dspreg::detail::host_dpas_dot16(xr0, bw0, acc[t][ln]);
                            acc[t][ln] = ink::dspreg::detail::host_dpas_dot16(xr1, bw1, acc[t][ln]);
                        }
                    }
                }
            }
            for (int t = 0; t < SLOTS; ++t)
                for (int ln = 0; ln < SG_SIZE; ++ln) red[sgi * 128 + t * 16 + ln] = acc[t][ln];
        }
        for (int e = 0; e < NTW * 128; ++e) {
            const int tw = e / 128;
            const int el = e % 128;
            const int ntt = wg * NTW + tw;
            const int t = el / 16;
            const int row = ntt * 16 + (el % 16);
            if (ntt >= ntiles || row >= n_out || t < slot0 || t >= slot0 + out_slots) continue;
            float v = 0.0f;
            for (int k2 = 0; k2 < KS; ++k2) v = v + red[(tw * KS + k2) * 128 + el];
            const size_t oidx = static_cast<size_t>(t - slot0) * static_cast<size_t>(ldy) + static_cast<size_t>(row);
            if (plan.out_f16()) plan.Y_h16()[oidx] = ink::dspreg::f32_to_f16_bits(v);
            else plan.Y_f32()[oidx] = v;
        }
    }
}

inline void gate_up_silu_q4_host(const GateUpSiluPlan &plan) noexcept {
    const int N = plan.N(), K = plan.K(), ntiles = plan.ntiles(), KB = plan.kb(), kbs = plan.kbs();
    const uint8_t *Wg = plan.W_gate(), *Wu = plan.W_up();
    const uint16_t *X = plan.X();
    uint16_t *GH = plan.GH();

    for (int nt = 0; nt < ntiles; ++nt) {
        float red[ink::dspreg::SLM_RED_FLOATS];
        for (int sgi = 0; sgi < WG_SG; ++sgi) {
            const bool is_up = (sgi >= GUS_KS);
            const int ks = sgi & (GUS_KS - 1);
            const uint8_t *wt = (is_up ? Wu : Wg) + tile_byte_offset(nt, KB, ks * kbs);
            float acc[SLOTS][SG_SIZE]{};
            for (int b = 0; b < kbs; ++b) {
                const uint8_t *tile = wt + static_cast<size_t>(b) * TILE_BYTES;
                const int kc = TILE_K * (ks * kbs + b);
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    uint32_t bw0[8], bw1[8];
                    detail::decode_tile_lane_bwords(tile, ln, bw0, bw1);
                    for (int t = 0; t < SLOTS; ++t) {
                        const uint16_t *xr0 = X + static_cast<size_t>(t) * K + kc;
                        const uint16_t *xr1 = xr0 + STEP_K;
                        acc[t][ln] = ink::dspreg::detail::host_dpas_dot16(xr0, bw0, acc[t][ln]);
                        acc[t][ln] = ink::dspreg::detail::host_dpas_dot16(xr1, bw1, acc[t][ln]);
                    }
                }
            }
            for (int t = 0; t < SLOTS; ++t)
                for (int ln = 0; ln < SG_SIZE; ++ln) red[sgi * 128 + t * 16 + ln] = acc[t][ln];
        }
        for (int li = 0; li < WG_ITEMS; ++li) {
            float g = 0.0f, u = 0.0f;
            for (int k2 = 0; k2 < GUS_KS; ++k2) {
                g = g + red[k2 * 128 + li];
                u = u + red[(GUS_KS + k2) * 128 + li];
            }
            const float out_v = (g / (1.0f + std::exp(-g))) * u;
            GH[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] =
                ink::dspreg::f32_to_f16_bits(out_v);
        }
    }
}

// ---- SYCL Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 spills) -------------------------------------

#ifndef INK_DF2Q4_HOST_ONLY

namespace detail {

using Uint4 = unsigned int __attribute__((ext_vector_type(4)));
static_assert(sizeof(Uint4) == 16, "ink::df2q4: unexpected Uint4 size");

// Coalesced 256-byte SG16 block read of all 4 packed-nibble code dwords for lane ln from a 32-byte aligned 288 B tile.
inline Uint4 load_q4_tile_codes(const uint8_t *tile) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        reinterpret_cast<const uint32_t *>(tile));
    return __spirv_SubgroupBlockReadINTEL<Uint4>(mp.get_decorated());
#else
    Uint4 r{};
    const uint32_t *p = reinterpret_cast<const uint32_t *>(tile);
    for (int i = 0; i < 4; ++i) r[i] = p[i * SG_SIZE];
    return r;
#endif
}

// Coalesced 32-byte SG16 block read of the 16 FP16 scales at tile + 256.
inline uint16_t load_q4_tile_scale_bits(const uint8_t *tile) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        reinterpret_cast<const uint16_t *>(tile + TILE_CODE_BYTES));
    return __spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated());
#else
    return *reinterpret_cast<const uint16_t *>(tile + TILE_CODE_BYTES);
#endif
}

// Decode 2 packed-nibble dwords (16 4-bit codes for one lane) -> 8 packed FP16-pair Int8 words for DPAS B.
inline ink::dspreg::detail::Int8 decode_q4_step_b(uint32_t w0, uint32_t w1, float dsc) {
    const uint32_t ws[2] = {w0, w1};
    ink::dspreg::detail::Int8 b;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t u = ws[i];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t byte = (u >> (8 * k)) & 0xFFu;
            const int q0 = static_cast<int>(byte & 0xFu) - 8;
            const int q1 = static_cast<int>((byte >> 4) & 0xFu) - 8;
            const sycl::vec<sycl::half, 2> p(static_cast<sycl::half>(static_cast<float>(q0) * dsc),
                                             static_cast<sycl::half>(static_cast<float>(q1) * dsc));
            b[4 * i + k] = static_cast<int>(sycl::bit_cast<uint32_t>(p));
        }
    }
    return b;
}

} // namespace detail

template <int KS, bool OUT_F16 = false>
struct DspQ4GemmK {
    static_assert(ks_ok(KS), "ink::df2q4::DspQ4GemmK: KS must be 2 or 8");
    static constexpr int T = SLOTS;
    static constexpr int NSG = WG_SG;
    static constexpr int NTW = NSG / KS;
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W;
    const uint16_t *X;
    float *Y_f32;
    sycl::half *Y_h16;
    int K;
    int ntiles;
    int KB;
    int kbs;
    int out_slots;
    int slot0;
    int n_rows_out;
    int ldy;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int nt = wg * NTW + sgi / KS;
        const int ks = sgi % KS;

        ink::dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if (nt < ntiles) {
            const int b0 = ks * kbs;
            const uint8_t *wt = W + tile_byte_offset(nt, KB, b0);

            detail::Uint4 cur_q = detail::load_q4_tile_codes(wt);
            float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(detail::load_q4_tile_scale_bits(wt)));

            for (int b = 0; b < kbs; ++b) {
                const int bb = (b + 1 < kbs) ? (b + 1) : b;
                const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(TILE_BYTES);

                const detail::Uint4 nxt_q = detail::load_q4_tile_codes(nx);
                const uint16_t nxt_d_bits = detail::load_q4_tile_scale_bits(nx);

                const int kc = TILE_K * (b0 + b);
                ink::dspreg::detail::Short8 a0, a1;
                ink::dspreg::detail::load_a_pair(X + static_cast<size_t>(kc), K, a0, a1);

                const ink::dspreg::detail::Int8 b0w = detail::decode_q4_step_b(cur_q[0], cur_q[1], cur_d);
                acc = ink::dspreg::detail::dpas_f16_8x16x16(a0, b0w, acc);

                const ink::dspreg::detail::Int8 b1w = detail::decode_q4_step_b(cur_q[2], cur_q[3], cur_d);
                acc = ink::dspreg::detail::dpas_f16_8x16x16(a1, b1w, acc);

                cur_q = nxt_q;
                cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
            }
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
        for (int e = li; e < NTW * 128; e += WG_ITEMS) {
            const int tw = e / 128;
            const int el = e % 128;
            const int ntt = wg * NTW + tw;
            const int t = el / 16;
            const int row = ntt * 16 + (el % 16);
            if (ntt >= ntiles || row >= n_rows_out || t < slot0 || t >= slot0 + out_slots) continue;
            float v = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KS; ++k2) {
                v = v + red[(tw * KS + k2) * 128 + el];
            }
            const size_t oidx = static_cast<size_t>(t - slot0) * static_cast<size_t>(ldy) + static_cast<size_t>(row);
            if constexpr (OUT_F16) Y_h16[oidx] = static_cast<sycl::half>(v);
            else Y_f32[oidx] = v;
        }
    }
};

struct DspQ4GateUpSiluK {
    static constexpr int T = SLOTS;
    static constexpr int NSG = WG_SG;
    static constexpr int KS = GUS_KS;
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W_gate;
    const uint8_t *W_up;
    const uint16_t *X;
    sycl::half *GH;
    int N;
    int K;
    int KB;
    int kbs;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int nt = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const bool is_up = (sgi >= KS);
        const int ks = sgi & (KS - 1);

        ink::dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int b0 = ks * kbs;
        const uint8_t *wt = (is_up ? W_up : W_gate) + tile_byte_offset(nt, KB, b0);

        detail::Uint4 cur_q = detail::load_q4_tile_codes(wt);
        float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(detail::load_q4_tile_scale_bits(wt)));

        for (int b = 0; b < kbs; ++b) {
            const int bb = (b + 1 < kbs) ? (b + 1) : b;
            const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(TILE_BYTES);

            const detail::Uint4 nxt_q = detail::load_q4_tile_codes(nx);
            const uint16_t nxt_d_bits = detail::load_q4_tile_scale_bits(nx);

            const int kc = TILE_K * (b0 + b);
            ink::dspreg::detail::Short8 a0, a1;
            ink::dspreg::detail::load_a_pair(X + static_cast<size_t>(kc), K, a0, a1);

            const ink::dspreg::detail::Int8 b0w = detail::decode_q4_step_b(cur_q[0], cur_q[1], cur_d);
            acc = ink::dspreg::detail::dpas_f16_8x16x16(a0, b0w, acc);

            const ink::dspreg::detail::Int8 b1w = detail::decode_q4_step_b(cur_q[2], cur_q[3], cur_d);
            acc = ink::dspreg::detail::dpas_f16_8x16x16(a1, b1w, acc);

            cur_q = nxt_q;
            cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            g = g + red[k2 * 128 + li];
            u = u + red[(KS + k2) * 128 + li];
        }
        const float out_v = (g / (1.0f + sycl::exp(-g))) * u;
        GH[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] =
            static_cast<sycl::half>(out_v);
    }
};

template <int KS, bool OUT_F16 = false>
inline sycl::event launch_gemm_ks(sycl::queue &q, const GemmPlan &plan) {
    if (plan.KS() != KS || plan.out_f16() != OUT_F16) {
        throw std::invalid_argument("ink::df2q4::launch_gemm_ks: plan KS or out_f16 mismatch");
    }
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(ink::dspreg::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(WG_ITEMS)),
            DspQ4GemmK<KS, OUT_F16>{plan.W(), plan.X(), plan.Y_f32(), reinterpret_cast<sycl::half *>(plan.Y_h16()),
                                    plan.K(), plan.ntiles(), plan.kb(), plan.kbs(),
                                    plan.out_slots(), plan.slot0(), plan.n_rows_out(), plan.ldy(), red});
    });
}

inline sycl::event launch_gate_up_silu(sycl::queue &q, const GateUpSiluPlan &plan) {
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(ink::dspreg::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(WG_ITEMS)),
            DspQ4GateUpSiluK{plan.W_gate(), plan.W_up(), plan.X(), reinterpret_cast<sycl::half *>(plan.GH()),
                             plan.N(), plan.K(), plan.kb(), plan.kbs(), red});
    });
}

#endif // INK_DF2Q4_HOST_ONLY

} // namespace ink::df2q4
