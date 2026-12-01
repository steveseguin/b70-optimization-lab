#pragma once
// dspark_ffn_reg.hpp: Round 18 Rank #3 — DSpark drafter FFN register-fed FP16 DPAS (Tier-1 study).
// Production src/dspark.hpp and src/engine.hpp are untouched.
//
// Target: DSpark's three 8-slot drafter FFN projections (dsp_gate_w, dsp_up_w: 9216 x 2304, KS=2;
//         dsp_down_w: 2304 x 9216, KS=8; 144 WGs x 8 SG16s = 1,152 SG16s per projection).
//
// Mechanism:
//   - Eliminates the 16,384 B double-buffered B-operand SLM (`bs`) and its 2 B dummy `xs` accessor
//     from dsp_mm_x<KS, XG=true, PK=true> (20,482 B/WG -> 4,096 B/WG), keeping ONLY the 4,096-byte
//     partition reduction (`red[8][128]`) and its single work-group local-space barrier.
//   - Repacks each existing 544-byte Q8_0 tile at load time (exact same 544 B/tile, ZERO extra VRAM)
//     from incumbent row-major [16][32] int8 + [16] f16 into SG16-coalesced dword-striped order:
//       bytes [  0, 256): step 0 (k =  0..15): 4 x 64-byte blocks, dword w (0..3), lane ln (0..15) at 64*w + 4*ln
//                         holding int8 codes q[ln][4*w + 0..3] (little-endian).
//       bytes [256, 512): step 1 (k = 16..31): 4 x 64-byte blocks, dword w (0..3), lane ln (0..15) at 256 + 64*w + 4*ln
//                         holding int8 codes q[ln][16 + 4*w + 0..3].
//       bytes [512, 544): 16 FP16 scales d[ln] at 512 + 2*ln (unchanged from incumbent).
//   - Each SG16 loads an entire 544-byte tile with ONE coalesced 512-byte subgroup block read (uint8)
//     plus ONE coalesced 32-byte subgroup block read (uint16_t), overlapped one tile ahead (clamped
//     at kbs - 1, never OOB), and loads both 8 x 16 FP16 A tiles via 8 coalesced 64-byte us2 block reads.
//   - Decodes each step's 16 int8 codes directly in registers into the native Xe2 SG16 FP16 DPAS B
//     operand (int8: 8 packed FP16-pair words) using the EXACT incumbent sequence:
//       int8 -> float -> multiply by float(f16_scale) -> round to sycl::half -> pack pair (lo, hi).
//   - Calls the native Xe2 8x16x16 FP16 DPAS builtin (`intel_sub_group_f16_f16_matrix_mad_k16`) twice
//     per 32-input tile (step 0 then step 1) in exact contiguous K partitions (KS=2 or KS=8), then
//     reduces `red` from +0.0f in strictly ascending partition order k2 = 0..KS-1.
//   - Targets grf_size<128>, reqd_sub_group_size(16), 0 spills, 0 sub-group barriers in the K-loop.
//
// Host-only mode: define INK_DSPREG_HOST_ONLY before including this header (no SYCL headers included).
// Zero macros are defined by this header.

#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef INK_DSPREG_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#endif

namespace ink::dspreg {

inline constexpr int SLOTS = 8;                     // drafter block slots (T = 8)
inline constexpr int SG_SIZE = 16;                  // Xe2 sub-group width
inline constexpr int WG_SG = 8;                     // sub-groups per work-group (NSG = 8)
inline constexpr int WG_ITEMS = WG_SG * SG_SIZE;    // 128 work-items per work-group
inline constexpr int TILE_ROWS = 16;                // output rows per tile
inline constexpr int TILE_K = 32;                   // input elements per Q8_0 block / tile
inline constexpr int STEP_K = 16;                   // input elements per DPAS step (2 steps per tile)
inline constexpr int TILE_CODE_BYTES = 512;         // 16 rows x 32 int8 codes
inline constexpr int TILE_SCALE_BYTES = 32;         // 16 rows x 2-byte FP16 scales
inline constexpr int TILE_BYTES = TILE_CODE_BYTES + TILE_SCALE_BYTES; // 544 bytes (exact incumbent size)
inline constexpr int GGUF_Q8_BLK_BYTES = 34;        // 2-byte FP16 scale + 32 int8 codes
inline constexpr int SLM_RED_FLOATS = WG_SG * SLOTS * SG_SIZE;        // 1,024 floats
inline constexpr size_t SLM_RED_BYTES = static_cast<size_t>(SLM_RED_FLOATS) * sizeof(float); // 4,096 B
inline constexpr int GRF_SIZE = 128;                // explicit GRF budget (0 spills)

inline constexpr size_t ALIGN_W = 32;               // natural alignment of 544-byte tiles (544 = 17 * 32)
inline constexpr size_t ALIGN_X = 16;               // alignment for 64-byte us2 block reads (4 B req, 16 B margin)
inline constexpr size_t ALIGN_Y = 4;                // float output alignment

// Real Inkling-2-Mini DSpark drafter FFN dimensions
inline constexpr int DSP_E = 2304;
inline constexpr int DSP_FF = 9216;
inline constexpr int DSP_KS_GATE_UP = 2;
inline constexpr int DSP_KS_DOWN = 8;

// ---- pure geometry & tile addressing helpers (shared by host tests and device kernels) -------------------------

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
constexpr int ks_for_shape(int N) noexcept { return N >= 8192 ? DSP_KS_GATE_UP : DSP_KS_DOWN; }

// Byte offset of int8 code (step s in {0,1}, dword w in {0..3}, lane ln in {0..15}, byte c in {0..3}) inside a 544 B tile.
// Represents weight row ln, input k = s * 16 + w * 4 + c.
constexpr int tile_code_offset(int s, int w, int ln, int c) noexcept {
    return s * 256 + w * 64 + ln * 4 + c;
}
// Byte offset of FP16 scale for lane ln (0..15) inside a 544 B tile (unchanged from incumbent).
constexpr int tile_scale_offset(int ln) noexcept { return TILE_CODE_BYTES + 2 * ln; }

constexpr size_t tile_byte_offset(int nt, int KB, int b) noexcept {
    return (static_cast<size_t>(nt) * static_cast<size_t>(KB) + static_cast<size_t>(b)) *
           static_cast<size_t>(TILE_BYTES);
}

// ---- overflow-safe bounds & overlap validation helpers ---------------------------------------------------------

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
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

inline bool tile_bytes_checked(int N, int K, size_t &out) noexcept {
    if (N <= 0 || (N % TILE_ROWS) != 0 || K <= 0 || (K % TILE_K) != 0) return false;
    size_t ntiles_kb = 0;
    if (!mul_ok(static_cast<size_t>(N / TILE_ROWS), static_cast<size_t>(K / TILE_K), ntiles_kb)) return false;
    return mul_ok(ntiles_kb, static_cast<size_t>(TILE_BYTES), out);
}

inline bool raw_q8_bytes_checked(int N, int K, size_t &out) noexcept {
    if (N <= 0 || (N % TILE_ROWS) != 0 || K <= 0 || (K % TILE_K) != 0) return false;
    size_t n_kb = 0;
    if (!mul_ok(static_cast<size_t>(N), static_cast<size_t>(K / TILE_K), n_kb)) return false;
    return mul_ok(n_kb, static_cast<size_t>(GGUF_Q8_BLK_BYTES), out);
}

inline void permute_incumbent_tile(const uint8_t src[TILE_BYTES], uint8_t dst[TILE_BYTES]) noexcept {
    for (int ln = 0; ln < TILE_ROWS; ++ln) {
        for (int s = 0; s < 2; ++s) {
            for (int w = 0; w < 4; ++w) {
                for (int c = 0; c < 4; ++c) {
                    dst[tile_code_offset(s, w, ln, c)] = src[ln * TILE_K + s * STEP_K + w * 4 + c];
                }
            }
        }
        dst[tile_scale_offset(ln) + 0] = src[tile_scale_offset(ln) + 0];
        dst[tile_scale_offset(ln) + 1] = src[tile_scale_offset(ln) + 1];
    }
}

} // namespace detail

inline size_t repack_q8_bytes(int N, int K) {
    size_t bytes = 0;
    if (!detail::tile_bytes_checked(N, K, bytes)) {
        throw std::invalid_argument("dspreg::repack_q8_bytes: invalid or overflowing shape");
    }
    return bytes;
}

// ---- exact host IEEE-754 binary16 <-> binary32 conversions & Q8->FP16 B-word decoder ---------------------------

inline uint32_t f16_to_f32_bits(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return s; // +-0.0f
        const float sub = static_cast<float>(m) * 0x1p-24f; // exact normal float
        return std::bit_cast<uint32_t>(sub) | s;
    }
    if (e == 31u) {
        if (m == 0u) return s | 0x7F800000u; // +-Inf
        return s | 0x7FC00000u | (m << 13);  // quieted NaN preserving sign & payload
    }
    return s | ((e + 112u) << 23) | (m << 13);
}

inline float f16_to_f32(uint16_t h) noexcept { return std::bit_cast<float>(f16_to_f32_bits(h)); }

inline uint16_t f32_to_f16_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    // NaN -> quiet FP16 NaN (bit 9 set)
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu));
    }
    // Inf or overflow (>= 65520.0f, exact tie between 65504 odd and 65536 even -> Inf)
    if (abs_u >= 0x477FF000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // Normal FP16 range (>= 2^-14)
    if (abs_u >= 0x38800000u) {
        const uint32_t exp_m = abs_u - 0x38000000u;
        const uint32_t round_bias = 0x0FFFu + ((exp_m >> 13) & 1u);
        return static_cast<uint16_t>(sign | ((exp_m + round_bias) >> 13));
    }
    // Underflow to +-0.0h (<= 2^-25; exact tie at 2^-25 rounds to even 0x0000)
    if (abs_u <= 0x33000000u) {
        return static_cast<uint16_t>(sign);
    }
    // Subnormal FP16 range (2^-25 < |f| < 2^-14): round-to-nearest-even
    const uint32_t e = abs_u >> 23; // in [102, 112]
    const uint32_t sh = 126u - e;   // in [14, 24]
    const uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
    uint32_t q = mant >> sh;
    const uint32_t rem = mant & ((1u << sh) - 1u);
    const uint32_t half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        ++q; // q == 0x0400 naturally transitions to smallest normal 2^-14
    }
    return static_cast<uint16_t>(sign | q);
}

constexpr uint32_t pack_f16_pair(uint16_t lo, uint16_t hi) noexcept {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Exact incumbent scalar decode: int8 -> float, multiply by float(f16_scale), round to FP16.
inline uint16_t decode_q8_to_f16_bits(int8_t q, float dsc) noexcept {
    const float prod = static_cast<float>(q) * dsc;
    return f32_to_f16_bits(prod);
}

// Decode one repacked uint32_t dword (4 int8 codes for one lane) into 2 packed FP16-pair B-words.
inline void decode_dword_to_bwords(uint32_t u, float dsc, uint32_t &b_lo, uint32_t &b_hi) noexcept {
    const int8_t q0 = static_cast<int8_t>(static_cast<uint8_t>(u));
    const int8_t q1 = static_cast<int8_t>(static_cast<uint8_t>(u >> 8));
    const int8_t q2 = static_cast<int8_t>(static_cast<uint8_t>(u >> 16));
    const int8_t q3 = static_cast<int8_t>(static_cast<uint8_t>(u >> 24));
    b_lo = pack_f16_pair(decode_q8_to_f16_bits(q0, dsc), decode_q8_to_f16_bits(q1, dsc));
    b_hi = pack_f16_pair(decode_q8_to_f16_bits(q2, dsc), decode_q8_to_f16_bits(q3, dsc));
}

// Host decode of one 544-byte repacked tile for lane `ln` into DPAS step-0 (`b0[8]`) and step-1 (`b1[8]`) B words.
inline void decode_tile_lane_bwords(const uint8_t *tile, int ln, uint32_t b0[8], uint32_t b1[8]) noexcept {
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, tile + tile_scale_offset(ln), sizeof(uint16_t));
    const float dsc = f16_to_f32(d_bits);
    for (int w = 0; w < 4; ++w) {
        uint32_t u0 = 0, u1 = 0;
        std::memcpy(&u0, tile + tile_code_offset(0, w, ln, 0), sizeof(uint32_t));
        std::memcpy(&u1, tile + tile_code_offset(1, w, ln, 0), sizeof(uint32_t));
        decode_dword_to_bwords(u0, dsc, b0[2 * w + 0], b0[2 * w + 1]);
        decode_dword_to_bwords(u1, dsc, b1[2 * w + 0], b1[2 * w + 1]);
    }
}

namespace detail {

// Exception-safe deterministic row-tile parallelizer (disjoint [lo, hi) tile slices -> 0-bit diff vs 1 thread).
// req_threads <= 0 auto-selects clamp(hardware_concurrency(), 1, 8) (staying single-threaded for < 8 tiles).
template <class Fn>
inline void parallel_for_tiles(int ntiles, int req_threads, Fn &&fn) {
    if (ntiles <= 0) return;
    int nt = req_threads;
    if (nt <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        nt = static_cast<int>(hc == 0u ? 1u : hc);
        if (nt > 8) nt = 8;
    }
    if (nt > 8) nt = 8;
    if (nt > ntiles) nt = ntiles;
    if (nt <= 1 || (req_threads <= 0 && ntiles < 8)) {
        fn(0, ntiles);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    std::vector<std::exception_ptr> errs(static_cast<size_t>(nt));
    auto slice = [&](int tid, int &lo, int &hi) noexcept {
        lo = (ntiles * tid) / nt;
        hi = (ntiles * (tid + 1)) / nt;
    };
    try {
        for (int tid = 1; tid < nt; ++tid) {
            int lo = 0, hi = 0;
            slice(tid, lo, hi);
            workers.emplace_back([&, tid, lo, hi]() {
                try {
                    fn(lo, hi);
                } catch (...) {
                    errs[static_cast<size_t>(tid)] = std::current_exception();
                }
            });
        }
    } catch (...) {
        for (auto &w : workers) {
            if (w.joinable()) w.join();
        }
        throw;
    }
    try {
        int lo = 0, hi = 0;
        slice(0, lo, hi);
        fn(lo, hi);
    } catch (...) {
        errs[0] = std::current_exception();
    }
    for (auto &w : workers) {
        if (w.joinable()) w.join();
    }
    for (const auto &ep : errs) {
        if (ep) std::rethrow_exception(ep);
    }
}

} // namespace detail

// ---- load-time repacking (exact 544 bytes/tile, zero extra VRAM) -----------------------------------------------

// Repack directly from raw GGUF Q8_0 rows ([N][K/32] blocks of 34 bytes: 2 B scale + 32 B int8 codes).
inline void repack_from_gguf_q8(const uint8_t *raw, size_t raw_bytes, uint8_t *dst, size_t dst_bytes,
                                int N, int K, int n_threads = 0) {
    size_t raw_need = 0, dst_need = 0;
    if (!detail::raw_q8_bytes_checked(N, K, raw_need) || !detail::tile_bytes_checked(N, K, dst_need)) {
        throw std::invalid_argument("dspreg::repack_from_gguf_q8: invalid or overflowing shape");
    }
    if (!raw || !dst) throw std::invalid_argument("dspreg::repack_from_gguf_q8: null buffer");
    if (raw_bytes < raw_need) throw std::invalid_argument("dspreg::repack_from_gguf_q8: raw_bytes smaller than tensor");
    if (dst_bytes < dst_need) throw std::invalid_argument("dspreg::repack_from_gguf_q8: dst_bytes smaller than repacked tensor");
    if (!detail::range_ok(raw, raw_bytes) || !detail::range_ok(dst, dst_bytes)) {
        throw std::invalid_argument("dspreg::repack_from_gguf_q8: buffer extent overflows address space");
    }
    if (detail::ranges_overlap(raw, raw_bytes, dst, dst_bytes)) {
        throw std::invalid_argument("dspreg::repack_from_gguf_q8: raw and dst overlap");
    }
    const int ntiles = N / TILE_ROWS;
    const int KB = K / TILE_K;
    detail::parallel_for_tiles(ntiles, n_threads, [&](int nt0, int nt1) {
        for (int nt = nt0; nt < nt1; ++nt) {
            for (int b = 0; b < KB; ++b) {
                uint8_t *o = dst + tile_byte_offset(nt, KB, b);
                for (int ln = 0; ln < TILE_ROWS; ++ln) {
                    const uint8_t *blk =
                        raw + (static_cast<size_t>(nt * TILE_ROWS + ln) * static_cast<size_t>(KB) + static_cast<size_t>(b)) *
                                  static_cast<size_t>(GGUF_Q8_BLK_BYTES);
                    const uint8_t *qs = blk + 2;
                    for (int s = 0; s < 2; ++s) {
                        for (int w = 0; w < 4; ++w) {
                            for (int c = 0; c < 4; ++c) {
                                o[tile_code_offset(s, w, ln, c)] = qs[s * STEP_K + w * 4 + c];
                            }
                        }
                    }
                    o[tile_scale_offset(ln) + 0] = blk[0];
                    o[tile_scale_offset(ln) + 1] = blk[1];
                }
            }
        }
    });
}

// Repack from incumbent dsp_x8_repack buffer into a disjoint destination buffer (same byte size).
inline void repack_from_incumbent_x8(const uint8_t *src_x8, size_t src_bytes, uint8_t *dst, size_t dst_bytes,
                                     int N, int K) {
    size_t need = 0;
    if (!detail::tile_bytes_checked(N, K, need)) {
        throw std::invalid_argument("dspreg::repack_from_incumbent_x8: invalid or overflowing shape");
    }
    if (!src_x8 || !dst) throw std::invalid_argument("dspreg::repack_from_incumbent_x8: null buffer");
    if (src_bytes < need || dst_bytes < need) {
        throw std::invalid_argument("dspreg::repack_from_incumbent_x8: buffer smaller than repacked tensor");
    }
    if (!detail::range_ok(src_x8, src_bytes) || !detail::range_ok(dst, dst_bytes)) {
        throw std::invalid_argument("dspreg::repack_from_incumbent_x8: buffer extent overflows address space");
    }
    if (detail::ranges_overlap(src_x8, src_bytes, dst, dst_bytes)) {
        throw std::invalid_argument("dspreg::repack_from_incumbent_x8: src and dst overlap");
    }
    const size_t total_tiles = static_cast<size_t>(N / TILE_ROWS) * static_cast<size_t>(K / TILE_K);
    for (size_t t = 0; t < total_tiles; ++t) {
        const size_t off = t * static_cast<size_t>(TILE_BYTES);
        detail::permute_incumbent_tile(src_x8 + off, dst + off);
    }
}

// In-place tile-by-tile permutation of an existing dsp_x8_repack buffer (literal 0 extra allocation).
inline void repack_x8_inplace(uint8_t *buf, size_t bytes, int N, int K) {
    size_t need = 0;
    if (!detail::tile_bytes_checked(N, K, need)) {
        throw std::invalid_argument("dspreg::repack_x8_inplace: invalid or overflowing shape");
    }
    if (!buf) throw std::invalid_argument("dspreg::repack_x8_inplace: null buffer");
    if (bytes < need) throw std::invalid_argument("dspreg::repack_x8_inplace: buffer smaller than repacked tensor");
    if (!detail::range_ok(buf, bytes)) {
        throw std::invalid_argument("dspreg::repack_x8_inplace: buffer extent overflows address space");
    }
    const size_t total_tiles = static_cast<size_t>(N / TILE_ROWS) * static_cast<size_t>(K / TILE_K);
    uint8_t tmp[TILE_BYTES];
    for (size_t t = 0; t < total_tiles; ++t) {
        uint8_t *tile = buf + t * static_cast<size_t>(TILE_BYTES);
        detail::permute_incumbent_tile(tile, tmp);
        std::memcpy(tile, tmp, TILE_BYTES);
    }
}

// ---- immutable host-validated Plan::make -----------------------------------------------------------------------

// Explicit-capacity plan input: all capacities default to 0 so zero-initialized PlanInput{} is always rejected.
struct PlanInput {
    int N = 0;                     // output rows: > 0, multiple of 16
    int K = 0;                     // input cols:  > 0, multiple of 32
    int KS = 0;                    // K partitions: 2 (gate/up) or 8 (down), must divide K / 32

    const uint8_t *W = nullptr;    // repacked 544-byte Q8 tiles (32-byte aligned)
    size_t w_bytes = 0;            // explicit capacity of W in bytes

    const uint16_t *X = nullptr;   // FP16 input [8][K] row-major (16-byte aligned)
    size_t x_elems = 0;            // explicit capacity of X in uint16_t / sycl::half elements

    float *Y = nullptr;            // FP32 output [8][N] row-major (4-byte aligned)
    size_t y_elems = 0;            // explicit capacity of Y in float elements
};

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static bool validate(const PlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };

        if (!ks_ok(in.KS)) return fail("KS must be 2 or 8");
        if (in.N <= 0 || (in.N % TILE_ROWS) != 0) return fail("N must be a positive multiple of 16");
        if (in.K <= 0 || (in.K % TILE_K) != 0) return fail("K must be a positive multiple of 32");

        const int KB = in.K / TILE_K;
        if ((KB % in.KS) != 0) return fail("K / 32 must be divisible by KS");
        const int ntiles = in.N / TILE_ROWS;
        const int ntw = WG_SG / in.KS;
        const int nwg = (ntiles + ntw - 1) / ntw;

        size_t total_wi = 0;
        if (!detail::mul_ok(static_cast<size_t>(nwg), static_cast<size_t>(WG_ITEMS), total_wi) ||
            total_wi > static_cast<size_t>(INT_MAX)) {
            return fail("grid work-items overflow INT_MAX");
        }

        if (!in.W || !in.X || !in.Y) return fail("required pointer is null");
        if (!detail::aligned_ok(in.W, ALIGN_W)) return fail("W must be 32-byte aligned");
        if (!detail::aligned_ok(in.X, ALIGN_X)) return fail("X must be 16-byte aligned");
        if (!detail::aligned_ok(in.Y, ALIGN_Y)) return fail("Y must be 4-byte aligned");

        size_t w_need = 0;
        if (!detail::tile_bytes_checked(in.N, in.K, w_need)) return fail("W byte size overflow");
        if (in.w_bytes < w_need) return fail("w_bytes capacity smaller than (N/16)*(K/32)*544");

        size_t x_need_elems = 0, x_cap_bytes = 0;
        if (!detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(in.K), x_need_elems) ||
            !detail::mul_ok(in.x_elems, sizeof(uint16_t), x_cap_bytes)) {
            return fail("X byte size overflow");
        }
        if (in.x_elems < x_need_elems) return fail("x_elems capacity smaller than 8 * K");

        size_t y_need_elems = 0, y_cap_bytes = 0;
        if (!detail::mul_ok(static_cast<size_t>(SLOTS), static_cast<size_t>(in.N), y_need_elems) ||
            !detail::mul_ok(in.y_elems, sizeof(float), y_cap_bytes)) {
            return fail("Y byte size overflow");
        }
        if (in.y_elems < y_need_elems) return fail("y_elems capacity smaller than 8 * N");

        if (!detail::range_ok(in.W, in.w_bytes) ||
            !detail::range_ok(in.X, x_cap_bytes) ||
            !detail::range_ok(in.Y, y_cap_bytes)) {
            return fail("buffer capacity span overflows address space");
        }

        if (detail::ranges_overlap(in.Y, y_cap_bytes, in.W, in.w_bytes)) {
            return fail("Y overlaps W");
        }
        if (detail::ranges_overlap(in.Y, y_cap_bytes, in.X, x_cap_bytes)) {
            return fail("Y overlaps X");
        }
        return true;
    }

    static Plan make(const PlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::dspreg::Plan::make: ") + (why ? why : "invalid input"));
        }
        return Plan(in);
    }

    int N() const noexcept { return in_.N; }
    int K() const noexcept { return in_.K; }
    int KS() const noexcept { return in_.KS; }
    int ntiles() const noexcept { return in_.N / TILE_ROWS; }
    int kb() const noexcept { return in_.K / TILE_K; }
    int kbs() const noexcept { return (in_.K / TILE_K) / in_.KS; }
    int ntw() const noexcept { return WG_SG / in_.KS; }
    int nwg() const noexcept { return nwg_of(in_.N, in_.KS); }
    size_t slm_bytes() const noexcept { return SLM_RED_BYTES; }
    size_t w_need_bytes() const noexcept { return static_cast<size_t>(ntiles()) * static_cast<size_t>(kb()) * TILE_BYTES; }
    const uint8_t *W() const noexcept { return in_.W; }
    const uint16_t *X() const noexcept { return in_.X; }
    float *Y() const noexcept { return in_.Y; }

  private:
    explicit Plan(const PlanInput &in) noexcept : in_(in) {}
    PlanInput in_;
};

// ---- host emulation (for ASan/UBSan verification & negative mutation tests; never instantiated on device) ------

namespace detail {

// Host model of one Xe2 FP16 DPAS 8x16x16 step (A[8][16] f16, B[16][16] f16 packed as bwords[lane][8], C[8][16] f32).
// Respects INK_NO_FMA vs FMA so both host builds exercise distinct arithmetic paths.
inline float host_dpas_dot16(const uint16_t a_row[16], const uint32_t b_col[8], float acc) noexcept {
    float c = acc;
    for (int j = 0; j < 8; ++j) {
        const float b0 = f16_to_f32(static_cast<uint16_t>(b_col[j] & 0xFFFFu));
        const float b1 = f16_to_f32(static_cast<uint16_t>(b_col[j] >> 16));
        const float a0 = f16_to_f32(a_row[2 * j + 0]);
        const float a1 = f16_to_f32(a_row[2 * j + 1]);
#ifdef INK_NO_FMA
        c = c + (a0 * b0);
        c = c + (a1 * b1);
#else
        c = std::fma(a0, b0, c);
        c = std::fma(a1, b1, c);
#endif
    }
    return c;
}

// Host emulation with compile-time mutation hook (MUT == 0 is the exact candidate algorithm):
//   MUT 1: swap halfwords inside each B pair word
//   MUT 2: swap step 0 and step 1 B operands
//   MUT 3: sum K partitions in descending order (KS-1 .. 0) instead of ascending
//   MUT 4: initialize partition reduction from partition 0 instead of +0.0f (breaks -0.0f -> +0.0f)
//   MUT 5: compute weight in FP16 (f16(q) * f16(d)) instead of f16(float(q) * float(d))
//   MUT 6: drop step 1 DPAS call
//   MUT 7: corrupt lane index (ln ^ 1) when reading repacked codes
template <int MUT = 0>
inline void run_host_impl(const Plan &plan) noexcept {
    const int N = plan.N();
    const int K = plan.K();
    const int KS = plan.KS();
    const int NTW = plan.ntw();
    const int ntiles = plan.ntiles();
    const int nwg = plan.nwg();
    const int KB = plan.kb();
    const int kbs = plan.kbs();
    const uint8_t *W = plan.W();
    const uint16_t *X = plan.X();
    float *Y = plan.Y();

    for (int wg = 0; wg < nwg; ++wg) {
        float red[SLM_RED_FLOATS];
        for (int i = 0; i < SLM_RED_FLOATS; ++i) red[i] = 0.0f;

        for (int sgi = 0; sgi < WG_SG; ++sgi) {
            const int nt = wg * NTW + sgi / KS;
            const int ks = sgi % KS;
            float acc[SLOTS][SG_SIZE];
            for (int t = 0; t < SLOTS; ++t)
                for (int ln = 0; ln < SG_SIZE; ++ln) acc[t][ln] = 0.0f;

            if (nt < ntiles) {
                const int b0 = ks * kbs;
                const uint8_t *wt = W + tile_byte_offset(nt, KB, b0);
                for (int b = 0; b < kbs; ++b) {
                    const uint8_t *tile = wt + static_cast<size_t>(b) * TILE_BYTES;
                    const int kc = TILE_K * (b0 + b);
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        uint32_t bw0[8], bw1[8];
                        const int src_ln = (MUT == 7) ? (ln ^ 1) : ln;
                        if constexpr (MUT == 5) {
                            uint16_t d_bits = 0;
                            std::memcpy(&d_bits, tile + tile_scale_offset(ln), sizeof(uint16_t));
                            const float dsc = f16_to_f32(d_bits);
                            for (int w = 0; w < 4; ++w) {
                                uint32_t u0 = 0, u1 = 0;
                                std::memcpy(&u0, tile + tile_code_offset(0, w, src_ln, 0), sizeof(uint32_t));
                                std::memcpy(&u1, tile + tile_code_offset(1, w, src_ln, 0), sizeof(uint32_t));
                                auto bad_half_mul = [dsc](int8_t q) noexcept -> uint16_t {
                                    // Deliberate defect: flush scale/product precision via intermediate truncation
                                    const uint16_t qh = f32_to_f16_bits(static_cast<float>(q));
                                    const float qf = f16_to_f32(qh);
                                    const uint16_t dh = f32_to_f16_bits(dsc);
                                    // Perturb rounding by adding 1 ULP in f32 before f16 round when nonzero
                                    const float p = qf * f16_to_f32(dh);
                                    uint32_t pb = std::bit_cast<uint32_t>(p);
                                    if ((pb & 0x7FFFFFFFu) != 0u && (pb & 0x7F800000u) != 0x7F800000u) pb += 0x1000u;
                                    return f32_to_f16_bits(std::bit_cast<float>(pb));
                                };
                                const int8_t a0 = static_cast<int8_t>(static_cast<uint8_t>(u0));
                                const int8_t a1 = static_cast<int8_t>(static_cast<uint8_t>(u0 >> 8));
                                const int8_t a2 = static_cast<int8_t>(static_cast<uint8_t>(u0 >> 16));
                                const int8_t a3 = static_cast<int8_t>(static_cast<uint8_t>(u0 >> 24));
                                const int8_t c0 = static_cast<int8_t>(static_cast<uint8_t>(u1));
                                const int8_t c1 = static_cast<int8_t>(static_cast<uint8_t>(u1 >> 8));
                                const int8_t c2 = static_cast<int8_t>(static_cast<uint8_t>(u1 >> 16));
                                const int8_t c3 = static_cast<int8_t>(static_cast<uint8_t>(u1 >> 24));
                                bw0[2 * w + 0] = pack_f16_pair(bad_half_mul(a0), bad_half_mul(a1));
                                bw0[2 * w + 1] = pack_f16_pair(bad_half_mul(a2), bad_half_mul(a3));
                                bw1[2 * w + 0] = pack_f16_pair(bad_half_mul(c0), bad_half_mul(c1));
                                bw1[2 * w + 1] = pack_f16_pair(bad_half_mul(c2), bad_half_mul(c3));
                            }
                        } else {
                            decode_tile_lane_bwords(tile, src_ln, bw0, bw1);
                        }
                        if constexpr (MUT == 1) {
                            for (int j = 0; j < 8; ++j) {
                                bw0[j] = (bw0[j] >> 16) | (bw0[j] << 16);
                                bw1[j] = (bw1[j] >> 16) | (bw1[j] << 16);
                            }
                        }
                        if constexpr (MUT == 2) {
                            for (int j = 0; j < 8; ++j) {
                                const uint32_t tmp = bw0[j];
                                bw0[j] = bw1[j];
                                bw1[j] = tmp;
                            }
                        }
                        for (int t = 0; t < SLOTS; ++t) {
                            const uint16_t *xr0 = X + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(kc);
                            const uint16_t *xr1 = xr0 + STEP_K;
                            acc[t][ln] = host_dpas_dot16(xr0, bw0, acc[t][ln]);
                            if constexpr (MUT != 6) {
                                acc[t][ln] = host_dpas_dot16(xr1, bw1, acc[t][ln]);
                            }
                        }
                    }
                }
            }

            for (int t = 0; t < SLOTS; ++t) {
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    red[sgi * 128 + t * 16 + ln] = acc[t][ln];
                }
            }
        }

        // Exact ascending FP32 reduction from +0.0f across K partitions (mirrors dspark.hpp:400-406).
        for (int li = 0; li < WG_ITEMS; ++li) {
            for (int e = li; e < NTW * 128; e += WG_ITEMS) {
                const int tw = e / 128;
                const int el = e % 128;
                const int ntt = wg * NTW + tw;
                if (ntt >= ntiles) continue;
                float v = 0.0f;
                if constexpr (MUT == 3) {
                    for (int k2 = KS - 1; k2 >= 0; --k2) v = v + red[(tw * KS + k2) * 128 + el];
                } else if constexpr (MUT == 4) {
                    v = red[(tw * KS) * 128 + el];
                    for (int k2 = 1; k2 < KS; ++k2) v = v + red[(tw * KS + k2) * 128 + el];
                } else {
                    for (int k2 = 0; k2 < KS; ++k2) v = v + red[(tw * KS + k2) * 128 + el];
                }
                Y[static_cast<size_t>(el / 16) * static_cast<size_t>(N) + static_cast<size_t>(ntt * 16 + (el % 16))] = v;
            }
        }
    }
}

} // namespace detail

inline void run_host(const Plan &plan) noexcept { detail::run_host_impl<0>(plan); }

template <int MUT>
inline void run_host_mut(const Plan &plan) noexcept {
    detail::run_host_impl<MUT>(plan);
}

// ---- device section (SYCL + native Xe2 SG16 FP16 DPAS) ---------------------------------------------------------

#ifndef INK_DSPREG_HOST_ONLY

namespace detail {
using Short8 = short __attribute__((ext_vector_type(8)));
using Int8 = int __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Uint8 = unsigned int __attribute__((ext_vector_type(8)));
using Us2 = unsigned short __attribute__((ext_vector_type(2)));
static_assert(sizeof(Short8) == 16 && sizeof(Int8) == 32 && sizeof(Float8) == 32 &&
                  sizeof(Uint8) == 32 && sizeof(Us2) == 4,
              "ink::dspreg: unexpected vector operand size");
} // namespace detail

} // namespace ink::dspreg

#ifdef __SYCL_DEVICE_ONLY__
// OpenCL cl_intel_subgroup_matrix_multiply_accumulate (SG16, f16 x f16 -> f32, M=8, K=16, N=16).
// Declared at global scope so Itanium C++ mangling matches IGC BiF:
//   _Z38intel_sub_group_f16_f16_matrix_mad_k16Dv8_sDv8_iDv8_f
SYCL_EXTERNAL ink::dspreg::detail::Float8 intel_sub_group_f16_f16_matrix_mad_k16(
    ink::dspreg::detail::Short8 a, ink::dspreg::detail::Int8 b, ink::dspreg::detail::Float8 acc);
#endif

namespace ink::dspreg {

namespace detail {

inline Float8 dpas_f16_8x16x16(Short8 a, Int8 b, Float8 acc) {
#ifdef __SYCL_DEVICE_ONLY__
    return ::intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
#else
    (void)a;
    (void)b;
    return acc; // host compilation only; never executed on host
#endif
}

// Coalesced 512-byte SG16 block read of all 8 code dwords for lane ln from a 32-byte aligned 544-byte tile.
inline Uint8 load_tile_codes(const uint8_t *tile) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        reinterpret_cast<const uint32_t *>(tile));
    return __spirv_SubgroupBlockReadINTEL<Uint8>(mp.get_decorated());
#else
    Uint8 r{};
    const uint32_t *p = reinterpret_cast<const uint32_t *>(tile);
    for (int i = 0; i < 8; ++i) r[i] = p[i * SG_SIZE];
    return r;
#endif
}

// Coalesced 32-byte SG16 block read of the 16 FP16 scales at tile + 512.
inline uint16_t load_tile_scale_bits(const uint8_t *tile) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        reinterpret_cast<const uint16_t *>(tile + TILE_CODE_BYTES));
    return __spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated());
#else
    return *reinterpret_cast<const uint16_t *>(tile + TILE_CODE_BYTES);
#endif
}

// Load both 8 x 16 FP16 A tiles for a 32-input block (step 0 -> a0, step 1 -> a1) via 8 coalesced 64-byte us2 block reads.
inline void load_a_pair(const uint16_t *x_base, int K, Short8 &a0, Short8 &a1) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
    for (int t = 0; t < SLOTS; ++t) {
        const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
            x_base + static_cast<size_t>(t) * static_cast<size_t>(K));
        const Us2 v = __spirv_SubgroupBlockReadINTEL<Us2>(mp.get_decorated());
        a0[t] = static_cast<short>(v[0]);
        a1[t] = static_cast<short>(v[1]);
    }
#else
    for (int t = 0; t < SLOTS; ++t) {
        const uint16_t *r = x_base + static_cast<size_t>(t) * static_cast<size_t>(K);
        a0[t] = static_cast<short>(r[0]);
        a1[t] = static_cast<short>(r[STEP_K]);
    }
#endif
}

// Decode 4 code dwords (16 int8 values for one lane) directly into the 8 packed FP16-pair words of DPAS B.
// Uses the exact incumbent sequence: int8 -> float, multiply by float(f16_scale), round to sycl::half.
inline Int8 decode_step_b(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, float dsc) {
    const uint32_t ws[4] = {w0, w1, w2, w3};
    Int8 b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = ws[i];
        const int8_t q0 = static_cast<int8_t>(static_cast<uint8_t>(u));
        const int8_t q1 = static_cast<int8_t>(static_cast<uint8_t>(u >> 8));
        const int8_t q2 = static_cast<int8_t>(static_cast<uint8_t>(u >> 16));
        const int8_t q3 = static_cast<int8_t>(static_cast<uint8_t>(u >> 24));
        const sycl::vec<sycl::half, 2> p0(static_cast<sycl::half>(static_cast<float>(q0) * dsc),
                                          static_cast<sycl::half>(static_cast<float>(q1) * dsc));
        const sycl::vec<sycl::half, 2> p1(static_cast<sycl::half>(static_cast<float>(q2) * dsc),
                                          static_cast<sycl::half>(static_cast<float>(q3) * dsc));
        b[2 * i + 0] = static_cast<int>(sycl::bit_cast<uint32_t>(p0));
        b[2 * i + 1] = static_cast<int>(sycl::bit_cast<uint32_t>(p1));
    }
    return b;
}

} // namespace detail

// Register-fed FP16 DPAS drafter FFN kernel (KS=2 for gate/up, KS=8 for down).
// SLM: ONLY 4,096 B (`red[8][128]` floats); 0 B B-operand SLM; 0 K-loop barriers; grf_size<128>.
template <int KS>
struct DspFfnRegK {
    static_assert(ks_ok(KS), "ink::dspreg::DspFfnRegK: KS must be 2 or 8");
    static constexpr int T = SLOTS;
    static constexpr int NSG = WG_SG;
    static constexpr int NTW = NSG / KS;
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W;
    const uint16_t *X;
    float *Y;
    int N;
    int K;
    int ntiles;
    int KB;
    int kbs;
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

        detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        // Uniform across the sub-group (nt depends only on wg and sgi).
        if (nt < ntiles) {
            const int b0 = ks * kbs;
            const uint8_t *wt = W + tile_byte_offset(nt, KB, b0);

            detail::Uint8 cur_q = detail::load_tile_codes(wt);
            float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(detail::load_tile_scale_bits(wt)));

            for (int b = 0; b < kbs; ++b) {
                const int bb = (b + 1 < kbs) ? (b + 1) : b;
                const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(TILE_BYTES);

                // Overlap next 544-byte weight tile load and current 8x32 A load with B decoding & DPAS.
                const detail::Uint8 nxt_q = detail::load_tile_codes(nx);
                const uint16_t nxt_d_bits = detail::load_tile_scale_bits(nx);

                const int kc = TILE_K * (b0 + b);
                detail::Short8 a0, a1;
                detail::load_a_pair(X + static_cast<size_t>(kc), K, a0, a1);

                const detail::Int8 b_step0 = detail::decode_step_b(cur_q[0], cur_q[1], cur_q[2], cur_q[3], cur_d);
                acc = detail::dpas_f16_8x16x16(a0, b_step0, acc);

                const detail::Int8 b_step1 = detail::decode_step_b(cur_q[4], cur_q[5], cur_q[6], cur_q[7], cur_d);
                acc = detail::dpas_f16_8x16x16(a1, b_step1, acc);

                cur_q = nxt_q;
                cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
            }
        }

        // Publish each sub-group's 8 x 16 FP32 partial into the 4,096-byte SLM reduction buffer.
#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        // Single converged work-group local-space barrier.
        it.barrier(sycl::access::fence_space::local_space);

        // Exact incumbent ascending partition fold from +0.0f and coalesced global store.
#pragma unroll
        for (int e = li; e < NTW * 128; e += WG_ITEMS) {
            const int tw = e / 128;
            const int el = e % 128;
            const int ntt = wg * NTW + tw;
            if (ntt >= ntiles) continue;
            float v = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KS; ++k2) {
                v = v + red[(tw * KS + k2) * 128 + el];
            }
            Y[static_cast<size_t>(el / 16) * static_cast<size_t>(N) + static_cast<size_t>(ntt * 16 + (el % 16))] = v;
        }
    }
};

// Convenience helper for SYCL callers holding sycl::half* inputs.
inline PlanInput make_plan_input(int N, int K, int KS, const uint8_t *W, size_t w_bytes,
                                 const sycl::half *X, size_t x_elems, float *Y, size_t y_elems) noexcept {
    return PlanInput{N, K, KS, W, w_bytes, reinterpret_cast<const uint16_t *>(X), x_elems, Y, y_elems};
}

template <int KS>
inline sycl::event launch_ks(sycl::queue &q, const Plan &plan) {
    static_assert(ks_ok(KS), "ink::dspreg::launch_ks: KS must be 2 or 8");
    if (plan.KS() != KS) {
        throw std::invalid_argument("ink::dspreg::launch_ks: plan KS does not match template KS");
    }
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(WG_ITEMS)),
            DspFfnRegK<KS>{plan.W(), plan.X(), plan.Y(), plan.N(), plan.K(), plan.ntiles(), plan.kb(), plan.kbs(), red});
    });
}

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &plan) {
    if (plan.KS() == 2) return launch_ks<2>(q, plan);
    if (plan.KS() == 8) return launch_ks<8>(q, plan);
    throw std::invalid_argument("ink::dspreg::launch: unsupported KS");
}

#endif // INK_DSPREG_HOST_ONLY

} // namespace ink::dspreg
