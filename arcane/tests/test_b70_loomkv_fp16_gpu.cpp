// test_b70_loomkv_fp16_gpu.cpp — Standalone Xe2 ESIMD microbenchmark for native FP16 `6b-SG16-3b` LoomKV on B70.
//
// Native FP16 byte-split lossless LoomKV format (0-ULP roundtrip on all 65,536 FP16 bit patterns):
//   hi6  = (h >> 10) & 0x3F   (sign bit 15 + 5-bit exponent bits 10..14)
//   lo10 =  h        & 0x03FF (10-bit mantissa stored verbatim)
// Per-tile codebook `cb[16]`, carried on the device as two packed uint64_t (8 bits per lane, NO SLM, NO arrays):
//   lanes  0.. 6 : primary 7 symbols  (3-bit code 0..6; codeword = hi_part | (lo10 << 3), 13 bits = 10+3)
//   lane   7     : 0xFF sentinel (primary escape)
//   lanes  8..14 : secondary 7 symbols (escape prefix 3-bit 7 + 3-bit index 0..6 = 6-bit hi_part, 16 bits = 10+6)
//   lane  15     : 0xFF sentinel (secondary escape -> raw hi6)
//   Escape to raw hi6: hi_part = (hi6 << 6) | 0x3F of 12 bits, codeword = hi_part | (lo10 << 12), 22 bits = 10+12.
//
// Wire version 2: each tile is split into 16 equal sub-streams of n_elems / 16 elements that share the codebook.
// Header (112 bytes, little-endian):
//   [0..3] magic "LKV6"   [4] version 2   [5] mode (0 raw, 1 6b-SG16-3b-16ss)   [6] raw_fb   [7] 0
//   [8..11] rows   [12..15] cols   [16..19] packed_bytes (header included)   [20..23] payload_bits (0 when raw)
//   [24..39] cb[16]   [40..47] 0   [48..111] uint32_t stream_bits[16] (0 when raw)
// Sub-stream s occupies stream_bytes[s] = ceil(stream_bits[s] / 32) * 4 bytes (zero padded) at
// offset[s] = 112 + sum_{j<s} stream_bytes[j], so parallel uint32_t writers never share a word.
// Fallback: if sum(stream_bytes) >= raw_bytes, store verbatim FP16 payload (mode=0, raw_fb=1).
// Each tile has a fixed worst-case wire slot of (112 + rows*cols*2) bytes in the output buffer; true wire
// ratio is summed from the per-tile `packed_bytes` headers.
//
// GPU encode is two kernels: plan (1 work-item per tile: codebook, stream sizes, header), then emit (16 per tile).
// GPU decode is one kernel (16 work-items per tile).
//
// ocloc 26.44 note: IGC VLD rejects ESIMD modules with "more than one module with an entry point" when LLVM leaves an
// intrinsic that SPIR-V lowers to an undecorated helper function. Known sources are llvm.usub.sat (from
// `a >= b ? a - b : 0`) and llvm.is.fpclass; funnel shifts crash it too. Keep those idioms out of the device code.
//
// Build (AOT B70 / BMG-G31 — single line, run from repository root):
//   icpx -std=c++20 -O2 -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel arcane/tests/test_b70_loomkv_fp16_gpu.cpp -o /tmp/test_b70_loomkv_fp16_gpu
//
// Run examples:
//   /tmp/test_b70_loomkv_fp16_gpu
//   /tmp/test_b70_loomkv_fp16_gpu --kv /path/to/dump.arcpckp --layers 36 --kv-dim 1024 --iters 50

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace es = sycl::ext::intel::esimd;
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

namespace {

constexpr uint32_t kSubStreams = 16u;
constexpr uint32_t kHeaderBytes = 112u;
constexpr uint32_t kHeaderWords = kHeaderBytes / 4u;
constexpr uint32_t kStreamBitsOffset = 48u;
constexpr uint32_t kMagic = 0x36564B4Cu; // "LKV6" little-endian
constexpr uint8_t kVersion = 2u;
constexpr uint8_t kModeRaw = 0u;
constexpr uint8_t kMode6b = 1u;
constexpr uint32_t kCbUnusedIdx = 9999u;
constexpr uint32_t kMinCodeBits = 13u;
constexpr uint32_t kMaxCodeBits = 22u;
static_assert(kStreamBitsOffset + kSubStreams * 4u == kHeaderBytes);
static_assert(kHeaderBytes % 16u == 0u, "es::block_store assumes 16-byte alignment by default");

inline void write_le32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_le64(const uint8_t* p) {
    return static_cast<uint64_t>(read_le32(p)) | (static_cast<uint64_t>(read_le32(p + 4)) << 32);
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint64_t stream_bytes_host(uint32_t bits) { return ((static_cast<uint64_t>(bits) + 31ull) / 32ull) * 4ull; }

// ---------------------------------------------------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------------------------------------------------

struct TileJob {
    const uint16_t* in_tiles;
    uint32_t* wire_slots;
    uint16_t* out_tiles;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_elems;
    uint32_t slot_stride; // bytes, multiple of 16
};

static ESIMD_INLINE uint32_t dev_load_word(const uint32_t* p) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 1> v = es::block_load<uint32_t, 1>(p, es::properties{es::alignment<4>});
    return v[0];
}

static ESIMD_INLINE void dev_store_word(uint32_t* p, uint32_t x) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 1> v(x);
    es::block_store<uint32_t, 1>(p, v, es::properties{es::alignment<4>});
}

static ESIMD_INLINE uint32_t sum64_u32(es::simd<uint32_t, 64> v) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 32> s32 = v.select<32, 1>(0) + v.select<32, 1>(32);
    es::simd<uint32_t, 16> s16 = s32.select<16, 1>(0) + s32.select<16, 1>(16);
    es::simd<uint32_t, 8> s8 = s16.select<8, 1>(0) + s16.select<8, 1>(8);
    es::simd<uint32_t, 4> s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
    es::simd<uint32_t, 2> s2 = s4.select<2, 1>(0) + s4.select<2, 1>(2);
    return static_cast<uint32_t>(s2[0]) + static_cast<uint32_t>(s2[1]);
}

static ESIMD_INLINE uint32_t plane_mask(es::simd<uint16_t, 32> x, uint16_t bit) SYCL_ESIMD_FUNCTION {
    es::simd<uint16_t, 32> t = x & es::simd<uint16_t, 32>(bit);
    return es::pack_mask(t != es::simd<uint16_t, 32>(static_cast<uint16_t>(0)));
}

// Bit-sliced 64-bin hi6 histogram of N elements. Each group of 32 elements becomes six 32-bit planes; the count of
// bin (h << 3 | l) is popcount(minterm(planes 3..5 == h) & minterm(planes 0..2 == l)). About 8x fewer instructions
// than one 64-lane compare + add per element.
template <int N>
static ESIMD_INLINE void hist_add_chunk(const uint16_t* p, es::simd<uint32_t, 64>& hist) SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 8> lane(0u, 1u);
    // XOR masks: 0 where the lane index has the bit set, ~0 (complement the plane) where it does not.
    const es::simd<uint32_t, 8> inv0 = (lane & 1u) - 1u;
    const es::simd<uint32_t, 8> inv1 = ((lane >> 1u) & 1u) - 1u;
    const es::simd<uint32_t, 8> inv2 = ((lane >> 2u) & 1u) - 1u;
    es::simd<uint16_t, N> w = es::block_load<uint16_t, N>(p);
#pragma unroll
    for (int c = 0; c < N / 32; ++c) {
        es::simd<uint16_t, 32> x = w.template select<32, 1>(c * 32);
        const uint32_t p0 = plane_mask(x, static_cast<uint16_t>(0x0400u));
        const uint32_t p1 = plane_mask(x, static_cast<uint16_t>(0x0800u));
        const uint32_t p2 = plane_mask(x, static_cast<uint16_t>(0x1000u));
        const uint32_t p3 = plane_mask(x, static_cast<uint16_t>(0x2000u));
        const uint32_t p4 = plane_mask(x, static_cast<uint16_t>(0x4000u));
        const uint32_t p5 = plane_mask(x, static_cast<uint16_t>(0x8000u));
        es::simd<uint32_t, 8> lo8 = (inv0 ^ p0) & (inv1 ^ p1) & (inv2 ^ p2);
        es::simd<uint32_t, 8> hi8 = (inv0 ^ p3) & (inv1 ^ p4) & (inv2 ^ p5);
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const uint32_t hm = static_cast<uint32_t>(hi8[h]);
            es::simd<uint32_t, 8> m = lo8 & hm;
            es::simd<uint32_t, 8> cnt = es::cbit(m);
            hist.select<8, 1>(h * 8) += cnt;
        }
    }
}

// count must be a multiple of 64. 256-byte loads keep the single plan thread per tile from stalling on every 64 B.
static ESIMD_INLINE void hist_slice(const uint16_t* p, uint32_t count, es::simd<uint32_t, 64>& hist)
    SYCL_ESIMD_FUNCTION {
    const uint32_t chunks = count / 128u;
    for (uint32_t c = 0; c < chunks; ++c) hist_add_chunk<128>(p + static_cast<size_t>(c) * 128u, hist);
    if ((count & 64u) != 0u) hist_add_chunk<64>(p + static_cast<size_t>(chunks) * 128u, hist);
}

// 14 max-count picks (ties to the lowest bin id) into two packed 8-lane codebooks, plus the code length of every bin.
static ESIMD_INLINE void build_codebook(const es::simd<uint32_t, 64>& hist, uint64_t& cb_pri, uint64_t& cb_sec,
                                        es::simd<uint32_t, 64>& cost) SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 64> bins(0u, 1u);
    es::simd<uint32_t, 64> taken(0u);
    cost = es::simd<uint32_t, 64>(kMaxCodeBits);
    cb_pri = 0xFF00000000000000ull;
    cb_sec = 0xFF00000000000000ull;
#pragma unroll
    for (uint32_t r = 0; r < 14u; ++r) {
        es::simd<uint32_t, 64> avail(0u);
        avail.merge(hist, taken == 0u);
        const uint32_t best_val = es::hmax<uint32_t>(avail);
        es::simd<uint32_t, 64> cand(kCbUnusedIdx);
        cand.merge(bins, avail == best_val);
        cand.merge(es::simd<uint32_t, 64>(kCbUnusedIdx), taken == 1u);
        const uint32_t best_b = es::hmin<uint32_t>(cand);
        taken.merge(es::simd<uint32_t, 64>(1u), bins == best_b);
        cost.merge(es::simd<uint32_t, 64>(r < 7u ? 13u : 16u), bins == best_b);
        if (r < 7u) {
            cb_pri |= static_cast<uint64_t>(best_b) << (8u * r);
        } else {
            cb_sec |= static_cast<uint64_t>(best_b) << (8u * (r - 7u));
        }
    }
}

// Codewords and bit widths of 32 elements. `tag` holds the 12-bit hi_part in bits 0..11 and the lo10 shift
// (3, 6 or 12) in bits 12..15, so each codebook compare is one single-GRF merge.
static ESIMD_INLINE void encode_chunk_codes(uint64_t cb_pri, uint64_t cb_sec, es::simd<uint16_t, 32> w,
                                            es::simd<uint32_t, 32>& cws, es::simd<uint32_t, 32>& cw_bits)
    SYCL_ESIMD_FUNCTION {
    using u16x32 = es::simd<uint16_t, 32>;
    const u16x32 hi = w >> u16x32(static_cast<uint16_t>(10));
    const u16x32 lo = w & u16x32(static_cast<uint16_t>(0x3FF));
    u16x32 tag = (hi << u16x32(static_cast<uint16_t>(6))) | u16x32(static_cast<uint16_t>((12u << 12) | 63u));
#pragma unroll
    for (uint32_t k = 0; k < 7u; ++k) {
        const uint16_t pri = static_cast<uint16_t>((cb_pri >> (8u * k)) & 0xFFu);
        const uint16_t sec = static_cast<uint16_t>((cb_sec >> (8u * k)) & 0xFFu);
        tag.merge(u16x32(static_cast<uint16_t>((3u << 12) | k)), hi == u16x32(pri));
        tag.merge(u16x32(static_cast<uint16_t>((6u << 12) | (k << 3) | 7u)), hi == u16x32(sec));
    }
    const es::simd<uint32_t, 32> tag32 = es::convert<uint32_t>(tag);
    const es::simd<uint32_t, 32> lo32 = es::convert<uint32_t>(lo);
    const es::simd<uint32_t, 32> sh = tag32 >> 12u;
    cws = (tag32 & 0xFFFu) | (lo32 << sh);
    cw_bits = sh + 10u;
}

// Verbatim copy of `count` FP16 elements (multiple of 32).
static ESIMD_INLINE void copy_fp16(const uint16_t* src, uint16_t* dst, uint32_t count) SYCL_ESIMD_FUNCTION {
    const uint32_t chunks = count / 32u;
    for (uint32_t c = 0; c < chunks; ++c) {
        const size_t at = static_cast<size_t>(c) * 32u;
        const es::simd<uint16_t, 32> w = es::block_load<uint16_t, 32>(src + at);
        es::block_store<uint16_t, 32>(dst + at, w);
    }
}

struct StreamView {
    uint64_t cb_pri;
    uint64_t cb_sec;
    uint32_t word_offset; // from the start of the slot
    uint32_t n_words;
    bool raw;
};

// Parses and validates a slot header for sub-stream s. Returns false if anything would read outside the slot.
static ESIMD_INLINE bool read_stream_view(const TileJob& job, const uint32_t* slot, uint32_t s, StreamView& sv)
    SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 8> h = es::block_load<uint32_t, 8>(slot);
    es::simd<uint32_t, 4> c = es::block_load<uint32_t, 4>(slot + 8);
    es::simd<uint32_t, 16> bits = es::block_load<uint32_t, 16>(slot + kStreamBitsOffset / 4u);
    const uint32_t flags = h[1]; // version | mode << 8 | raw_fb << 16
    const uint32_t packed = h[4];
    const uint32_t payload_bits = h[5];
    sv.cb_pri = static_cast<uint64_t>(static_cast<uint32_t>(h[6])) |
                (static_cast<uint64_t>(static_cast<uint32_t>(h[7])) << 32u);
    sv.cb_sec = static_cast<uint64_t>(static_cast<uint32_t>(c[0])) |
                (static_cast<uint64_t>(static_cast<uint32_t>(c[1])) << 32u);
    sv.word_offset = kHeaderWords;
    sv.n_words = 0u;
    if (static_cast<uint32_t>(h[0]) != kMagic || static_cast<uint32_t>(h[2]) != job.rows ||
        static_cast<uint32_t>(h[3]) != job.cols) {
        return false;
    }

    const uint64_t raw_end = static_cast<uint64_t>(kHeaderBytes) + static_cast<uint64_t>(job.n_elems) * 2ull;
    sv.raw = flags == (kVersion | (static_cast<uint32_t>(kModeRaw) << 8) | (1u << 16));
    if (sv.raw) return raw_end <= job.slot_stride && packed == raw_end;
    if (flags != (kVersion | (static_cast<uint32_t>(kMode6b) << 8))) return false;

    uint64_t offset = kHeaderBytes, bit_sum = 0u, my_offset = 0u, my_bytes = 0u;
    uint32_t my_bits = 0u;
#pragma unroll
    for (uint32_t j = 0; j < kSubStreams; ++j) {
        const uint32_t b = bits[static_cast<int>(j)];
        const uint64_t nbytes = ((static_cast<uint64_t>(b) + 31ull) / 32ull) * 4ull;
        if (j == s) {
            my_offset = offset;
            my_bytes = nbytes;
            my_bits = b;
        }
        offset += nbytes;
        bit_sum += b;
    }
    const uint64_t m = job.n_elems / kSubStreams;
    if (my_offset + my_bytes > job.slot_stride || offset > job.slot_stride || offset != packed ||
        bit_sum != payload_bits || my_bits < m * kMinCodeBits || my_bits > m * kMaxCodeBits) {
        return false;
    }
    sv.word_offset = static_cast<uint32_t>(my_offset / 4ull);
    sv.n_words = static_cast<uint32_t>(my_bytes / 4ull);
    return true;
}

// Encode stage 1, one work-item per tile: codebook, sub-stream sizes, raw-fallback decision and the 112 B header.
static ESIMD_INLINE void plan_tile(const TileJob& job, size_t tid) SYCL_ESIMD_FUNCTION {
    const uint16_t* in_tile = job.in_tiles + tid * job.n_elems;
    uint32_t* slot = job.wire_slots + tid * (job.slot_stride / 4u);
    const uint32_t m = job.n_elems / kSubStreams;
    const uint32_t raw_bytes = job.n_elems * 2u;

    es::simd<uint32_t, 64> hist(0u);
    hist_slice(in_tile, job.n_elems, hist);
    uint64_t cb_pri = 0u, cb_sec = 0u;
    es::simd<uint32_t, 64> cost;
    build_codebook(hist, cb_pri, cb_sec, cost);

    const es::simd<uint32_t, 16> lanes(0u, 1u);
    es::simd<uint32_t, 16> bits(0u);
    uint64_t total_bytes = 0u;
    uint32_t total_bits = 0u; // <= 22 * 0x0B000000 < 2^32
    for (uint32_t s = 0; s < kSubStreams; ++s) {
        es::simd<uint32_t, 64> hs(0u);
        hist_slice(in_tile + static_cast<size_t>(s) * m, m, hs);
        es::simd<uint32_t, 64> weighted = hs * cost;
        const uint32_t b = sum64_u32(weighted);
        bits.merge(es::simd<uint32_t, 16>(b), lanes == s);
        total_bits += b;
        total_bytes += ((static_cast<uint64_t>(b) + 31ull) / 32ull) * 4ull;
    }

    const bool use_raw = total_bytes >= raw_bytes;
    es::simd<uint32_t, 8> h(0u);
    h[0] = kMagic;
    h[2] = job.rows;
    h[3] = job.cols;
    h[6] = static_cast<uint32_t>(cb_pri);
    h[7] = static_cast<uint32_t>(cb_pri >> 32u);
    if (use_raw) {
        h[1] = kVersion | (static_cast<uint32_t>(kModeRaw) << 8) | (1u << 16);
        h[4] = kHeaderBytes + raw_bytes;
        bits = es::simd<uint32_t, 16>(0u);
    } else {
        h[1] = kVersion | (static_cast<uint32_t>(kMode6b) << 8);
        h[4] = kHeaderBytes + static_cast<uint32_t>(total_bytes);
        h[5] = total_bits;
    }
    es::simd<uint32_t, 4> c(0u);
    c[0] = static_cast<uint32_t>(cb_sec);
    c[1] = static_cast<uint32_t>(cb_sec >> 32u);
    es::block_store<uint32_t, 8>(slot, h);
    es::block_store<uint32_t, 4>(slot + 8, c);
    es::block_store<uint32_t, 16>(slot + kStreamBitsOffset / 4u, bits);
}

// Encode stage 2, 16 work-items per tile: pack (or copy) one sub-stream at the offset planned by stage 1.
static ESIMD_INLINE void emit_stream(const TileJob& job, size_t gid) SYCL_ESIMD_FUNCTION {
    const size_t tid = gid / kSubStreams;
    const uint32_t s = static_cast<uint32_t>(gid % kSubStreams);
    const uint32_t m = job.n_elems / kSubStreams;
    const size_t first = static_cast<size_t>(s) * m;
    const uint16_t* src = job.in_tiles + tid * job.n_elems + first;
    uint32_t* slot = job.wire_slots + tid * (job.slot_stride / 4u);
    StreamView sv;
    if (!read_stream_view(job, slot, s, sv)) return;
    if (sv.raw) {
        copy_fp16(src, reinterpret_cast<uint16_t*>(slot + kHeaderWords) + first, m);
        return;
    }

    // Stage 1 sized this stream from the same input, so exactly sv.n_words words are written.
    uint32_t* dst = slot + sv.word_offset;
    uint32_t out_w = 0u;
    uint64_t bit_acc = 0u;
    uint32_t bit_cnt = 0u;
    const uint32_t chunks = m / 32u;
    for (uint32_t c = 0; c < chunks; ++c) {
        const es::simd<uint16_t, 32> w = es::block_load<uint16_t, 32>(src + static_cast<size_t>(c) * 32u);
        es::simd<uint32_t, 32> cws, cw_bits;
        encode_chunk_codes(sv.cb_pri, sv.cb_sec, w, cws, cw_bits);
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint32_t cw = cws[k];
            const uint32_t nb = cw_bits[k];
            bit_acc |= static_cast<uint64_t>(cw) << bit_cnt; // bit_cnt <= 31
            bit_cnt += nb;                                   // <= 53
            if (bit_cnt >= 32u) {
                if (out_w < sv.n_words) dev_store_word(dst + out_w, static_cast<uint32_t>(bit_acc));
                ++out_w;
                bit_acc >>= 32u;
            }
            bit_cnt &= 31u;
        }
    }
    if (bit_cnt != 0u && out_w < sv.n_words) dev_store_word(dst + out_w, static_cast<uint32_t>(bit_acc));
}

// Decode, 16 work-items per tile. An invalid header leaves the output untouched, which the host memcmp reports.
static ESIMD_INLINE void decode_stream(const TileJob& job, size_t gid) SYCL_ESIMD_FUNCTION {
    const size_t tid = gid / kSubStreams;
    const uint32_t s = static_cast<uint32_t>(gid % kSubStreams);
    const uint32_t m = job.n_elems / kSubStreams;
    const size_t first = static_cast<size_t>(s) * m;
    const uint32_t* slot = job.wire_slots + tid * (job.slot_stride / 4u);
    uint16_t* dst = job.out_tiles + tid * job.n_elems + first;
    StreamView sv;
    if (!read_stream_view(job, slot, s, sv)) return;
    if (sv.raw) {
        copy_fp16(reinterpret_cast<const uint16_t*>(slot + kHeaderWords) + first, dst, m);
        return;
    }

    const uint32_t* src = slot + sv.word_offset;
    uint32_t src_w = 0u;
    uint64_t bit_acc = 0u;
    uint32_t bit_cnt = 0u;
    const uint32_t chunks = m / 16u;
    for (uint32_t c = 0; c < chunks; ++c) {
        es::simd<uint16_t, 16> out(static_cast<uint16_t>(0));
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            // One refill leaves at least 33 valid bits, enough for the longest (22-bit) codeword.
            if (bit_cnt <= 32u && src_w < sv.n_words) {
                bit_acc |= static_cast<uint64_t>(dev_load_word(src + src_w)) << bit_cnt;
                bit_cnt += 32u;
                ++src_w;
            }
            const uint32_t acc_lo = static_cast<uint32_t>(bit_acc);
            const uint32_t low3 = acc_lo & 7u;
            const uint32_t next3 = (acc_lo >> 3u) & 7u;
            const bool pri = low3 != 7u;
            const bool sec = next3 != 7u;
            const uint32_t hi_pri = static_cast<uint32_t>((sv.cb_pri >> (low3 * 8u)) & 0x3Fu);
            const uint32_t hi_sec = static_cast<uint32_t>((sv.cb_sec >> (next3 * 8u)) & 0x3Fu);
            const uint32_t hi_esc = (acc_lo >> 6u) & 0x3Fu;
            const uint32_t hi6 = pri ? hi_pri : (sec ? hi_sec : hi_esc);
            const uint32_t lo_shift = pri ? 3u : (sec ? 6u : 12u);
            const uint32_t lo10 = (acc_lo >> lo_shift) & 0x3FFu;
            out[k] = static_cast<uint16_t>(lo10 | (hi6 << 10u));
            bit_acc >>= lo_shift + 10u;
            // A corrupt stream can wrap bit_cnt, which only stops refills: reads stay below sv.n_words.
            bit_cnt -= lo_shift + 10u;
        }
        es::block_store<uint16_t, 16>(dst + static_cast<size_t>(c) * 16u, out);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: kernel launch (queue must be in-order)
// ---------------------------------------------------------------------------------------------------------------------

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
static void submit_plan(sycl::queue& q, const TileJob& job, size_t num_tiles) {
    const sycl::nd_range<1> nd{sycl::range<1>(num_tiles), sycl::range<1>(1)};
    const syclex::properties props{syclex::sub_group_size<1>, intelex::grf_size<128>};
    q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { plan_tile(job, it.get_global_id(0)); });
    });
}

static void submit_emit(sycl::queue& q, const TileJob& job, size_t num_tiles) {
    const sycl::nd_range<1> nd{sycl::range<1>(num_tiles * kSubStreams), sycl::range<1>(kSubStreams)};
    const syclex::properties props{syclex::sub_group_size<1>, intelex::grf_size<128>};
    q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { emit_stream(job, it.get_global_id(0)); });
    });
}

static void submit_decode(sycl::queue& q, const TileJob& job, size_t num_tiles) {
    const sycl::nd_range<1> nd{sycl::range<1>(num_tiles * kSubStreams), sycl::range<1>(kSubStreams)};
    const syclex::properties props{syclex::sub_group_size<1>, intelex::grf_size<128>};
    q.submit([&](sycl::handler& h) {
        h.parallel_for(nd, props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { decode_stream(job, it.get_global_id(0)); });
    });
}
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Host: independent reference codec
// ---------------------------------------------------------------------------------------------------------------------

struct CpuEncStats {
    uint64_t pri = 0;
    uint64_t sec = 0;
    uint64_t esc = 0;
};

static void cpu_encode_ref(const uint16_t* in, uint32_t rows, uint32_t cols,
                           uint8_t* out, CpuEncStats* sym_stats) {
    const uint32_t n = rows * cols;
    const uint32_t m = n / kSubStreams;
    const uint32_t raw_bytes = n * 2u;
    uint32_t hist[64] = {};
    bool taken[64] = {};
    uint8_t cb[16];
    for (uint32_t i = 0; i < n; ++i) hist[(in[i] >> 10) & 0x3Fu]++;
    for (int k = 0; k < 16; ++k) cb[k] = 0xFFu;
    for (int r = 0; r < 14; ++r) {
        uint32_t best_b = 0, best_c = 0;
        bool found = false;
        for (uint32_t b = 0; b < 64; ++b) {
            if (taken[b]) continue;
            if (!found || hist[b] > best_c) {
                best_b = b;
                best_c = hist[b];
                found = true;
            }
        }
        taken[best_b] = true;
        const int slot = (r < 7) ? r : (r + 1);
        cb[slot] = static_cast<uint8_t>(best_b);
    }

    auto encode_one = [&](uint16_t h, uint32_t& cw, uint32_t& nb) {
        const uint32_t hi6 = (h >> 10) & 0x3Fu;
        const uint32_t lo10 = h & 0x3FFu;
        uint32_t pc = 7, sc = 7;
        for (int k = 0; k < 7; ++k) {
            if (cb[k] == hi6) pc = static_cast<uint32_t>(k);
        }
        for (int k = 0; k < 7; ++k) {
            if (cb[8 + k] == hi6) sc = static_cast<uint32_t>(k);
        }
        if (pc < 7u) {
            cw = pc | (lo10 << 3);
            nb = 13u;
        } else if (sc < 7u) {
            cw = ((sc << 3) | 7u) | (lo10 << 6);
            nb = 16u;
        } else {
            cw = ((hi6 << 6) | 63u) | (lo10 << 12);
            nb = 22u;
        }
    };

    uint32_t stream_bits[kSubStreams] = {};
    uint64_t payload_bits = 0, total_bytes = 0;
    uint64_t c_pri = 0, c_sec = 0, c_esc = 0;
    for (uint32_t s = 0; s < kSubStreams; ++s) {
        for (uint32_t i = s * m; i < (s + 1u) * m; ++i) {
            uint32_t cw = 0, nb = 0;
            encode_one(in[i], cw, nb);
            stream_bits[s] += nb;
            if (nb == 13u) ++c_pri;
            else if (nb == 16u) ++c_sec;
            else ++c_esc;
        }
        payload_bits += stream_bits[s];
        total_bytes += stream_bytes_host(stream_bits[s]);
    }
    const bool use_raw = (total_bytes >= raw_bytes);
    std::memset(out, 0, kHeaderBytes);
    write_le32(out, kMagic);
    out[4] = kVersion;
    out[5] = use_raw ? kModeRaw : kMode6b;
    out[6] = use_raw ? 1u : 0u;
    write_le32(out + 8, rows);
    write_le32(out + 12, cols);
    std::memcpy(out + 24, cb, 16);
    uint8_t* payload = out + kHeaderBytes;
    if (use_raw) {
        for (uint32_t i = 0; i < n; ++i) {
            payload[2u * i] = static_cast<uint8_t>(in[i] & 0xFFu);
            payload[2u * i + 1u] = static_cast<uint8_t>(in[i] >> 8);
        }
        write_le32(out + 16, kHeaderBytes + raw_bytes);
        return;
    }
    size_t w = 0;
    for (uint32_t s = 0; s < kSubStreams; ++s) {
        uint64_t acc = 0;
        uint32_t cnt = 0;
        for (uint32_t i = s * m; i < (s + 1u) * m; ++i) {
            uint32_t cw = 0, nb = 0;
            encode_one(in[i], cw, nb);
            acc |= static_cast<uint64_t>(cw) << cnt;
            cnt += nb;
            while (cnt >= 8u) {
                payload[w++] = static_cast<uint8_t>(acc & 0xFFu);
                acc >>= 8;
                cnt -= 8u;
            }
        }
        if (cnt > 0u) payload[w++] = static_cast<uint8_t>(acc & 0xFFu);
        while (w % 4u != 0u) payload[w++] = 0u;
        write_le32(out + kStreamBitsOffset + 4u * s, stream_bits[s]);
    }
    write_le32(out + 16, kHeaderBytes + static_cast<uint32_t>(total_bytes));
    write_le32(out + 20, static_cast<uint32_t>(payload_bits));
    if (sym_stats) {
        sym_stats->pri += c_pri;
        sym_stats->sec += c_sec;
        sym_stats->esc += c_esc;
    }
}

// Independent CPU decoder + strict wire validator. Returns 0 on success, negative error code otherwise.
static int cpu_decode_check(const uint8_t* in, size_t slot_cap, uint32_t rows_exp, uint32_t cols_exp,
                            uint16_t* out, CpuEncStats* sym_stats, uint32_t* packed_bytes_out) {
    if (slot_cap < kHeaderBytes) return -1;
    if (read_le32(in) != kMagic) return -2;
    if (in[4] != kVersion || in[7] != 0u) return -3;
    const uint32_t rows = read_le32(in + 8);
    const uint32_t cols = read_le32(in + 12);
    const uint32_t packed = read_le32(in + 16);
    const uint32_t pbits = read_le32(in + 20);
    if (rows != rows_exp || cols != cols_exp) return -4;
    const uint32_t n = rows * cols;
    const uint32_t m = n / kSubStreams;
    const uint32_t raw_bytes = n * 2u;
    if (packed < kHeaderBytes || packed > kHeaderBytes + raw_bytes || packed > slot_cap) return -5;
    for (int b = 40; b < 48; ++b) {
        if (in[b] != 0u) return -6;
    }

    const uint8_t* payload = in + kHeaderBytes;
    if (in[5] == kModeRaw) {
        if (in[6] != 1u || pbits != 0u || packed != kHeaderBytes + raw_bytes) return -7;
        for (uint32_t b = kStreamBitsOffset; b < kHeaderBytes; ++b) {
            if (in[b] != 0u) return -7;
        }
        for (uint32_t i = 0; i < n; ++i) out[i] = read_u16_le(payload + 2u * i);
        if (packed_bytes_out) *packed_bytes_out = packed;
        return 0;
    }
    if (in[5] != kMode6b || in[6] != 0u) return -8;

    uint8_t cb[16];
    for (int k = 0; k < 16; ++k) cb[k] = in[24 + k];
    if (cb[7] != 0xFFu || cb[15] != 0xFFu) return -9;
    for (int a = 0; a < 16; ++a) {
        if (a == 7 || a == 15) continue;
        if (cb[a] > 63u) return -10;
        for (int b = a + 1; b < 16; ++b) {
            if (b == 7 || b == 15) continue;
            if (cb[a] == cb[b]) return -11;
        }
    }

    uint64_t bit_sum = 0, end = kHeaderBytes;
    for (uint32_t s = 0; s < kSubStreams; ++s) {
        const uint32_t sbits = read_le32(in + kStreamBitsOffset + 4u * s);
        if (static_cast<uint64_t>(sbits) < static_cast<uint64_t>(kMinCodeBits) * m ||
            static_cast<uint64_t>(sbits) > static_cast<uint64_t>(kMaxCodeBits) * m) return -13;
        bit_sum += sbits;
        end += stream_bytes_host(sbits);
        if (end > slot_cap) return -16;
    }
    if (bit_sum != pbits) return -13;
    if (packed != end || end - kHeaderBytes >= raw_bytes) return -12;

    uint64_t n_pri = 0, n_sec = 0, n_esc = 0;
    size_t offset = kHeaderBytes;
    for (uint32_t s = 0; s < kSubStreams; ++s) {
        const uint32_t sbits = read_le32(in + kStreamBitsOffset + 4u * s);
        const uint32_t sbytes = static_cast<uint32_t>(stream_bytes_host(sbits));
        const uint8_t* src = in + offset;
        uint64_t bit_acc = 0;
        uint32_t bit_cnt = 0, src_byte = 0, bits_read = 0;
        for (uint32_t i = s * m; i < (s + 1u) * m; ++i) {
            while (bit_cnt <= 32u && src_byte < sbytes) {
                bit_acc |= static_cast<uint64_t>(src[src_byte]) << bit_cnt;
                bit_cnt += 8u;
                ++src_byte;
            }
            const uint32_t low3 = static_cast<uint32_t>(bit_acc & 7u);
            uint32_t lo10 = 0, hi6 = 0, consume = 0;
            if (low3 != 7u) {
                lo10 = static_cast<uint32_t>((bit_acc >> 3) & 0x3FFu);
                hi6 = cb[low3];
                consume = 13u;
                ++n_pri;
            } else {
                const uint32_t next3 = static_cast<uint32_t>((bit_acc >> 3) & 7u);
                if (next3 != 7u) {
                    lo10 = static_cast<uint32_t>((bit_acc >> 6) & 0x3FFu);
                    hi6 = cb[8u + next3];
                    consume = 16u;
                    ++n_sec;
                } else {
                    lo10 = static_cast<uint32_t>((bit_acc >> 12) & 0x3FFu);
                    hi6 = static_cast<uint32_t>((bit_acc >> 6) & 0x3Fu);
                    consume = 22u;
                    ++n_esc;
                }
            }
            if (bit_cnt < consume) return -14;
            out[i] = static_cast<uint16_t>(lo10 | (hi6 << 10));
            bit_acc >>= consume;
            bit_cnt -= consume;
            bits_read += consume;
        }
        // Exactly stream_bits[s] consumed, and only zero padding up to the 4-byte boundary.
        if (bits_read != sbits || bit_acc != 0u) return -15;
        for (; src_byte < sbytes; ++src_byte) {
            if (src[src_byte] != 0u) return -15;
        }
        offset += sbytes;
    }
    if (sym_stats) {
        sym_stats->pri += n_pri;
        sym_stats->sec += n_sec;
        sym_stats->esc += n_esc;
    }
    if (packed_bytes_out) *packed_bytes_out = packed;
    return 0;
}

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

static uint16_t f32_to_fp16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t e = (u >> 23) & 0xFFu;
    uint32_t m = u & 0x7FFFFFu;
    if (e == 255u) return static_cast<uint16_t>(s | 0x7C00u | (m ? ((m >> 13) | 0x200u) : 0u));
    const int ne = static_cast<int>(e) - 127 + 15;
    if (ne >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return static_cast<uint16_t>(s);
        m |= 0x800000u;
        const int sh = 14 - ne;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(s | r);
    }
    uint32_t r = (static_cast<uint32_t>(ne) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return static_cast<uint16_t>(s | r);
}

static float pseudo_normal(SplitMix64& rng) {
    double s = 0.0;
    for (int k = 0; k < 6; ++k) s += (rng.unit() * 2.0 - 1.0);
    return static_cast<float>(s * 0.7071067811865475);
}

struct Dataset {
    std::string label;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t num_tiles = 0;
    std::vector<uint16_t> tiles;      // num_tiles * rows * cols, row-major
    std::vector<uint8_t> is_k;        // per-tile plane tag (1 = K, 0 = V/other)
    uint64_t partial_tiles = 0;
};

static std::vector<uint16_t> build_synthetic(const char* kind, uint32_t rows, uint32_t cols,
                                             uint64_t num_tiles) {
    const uint32_t n = rows * cols;
    std::vector<uint16_t> out(static_cast<size_t>(num_tiles) * n);
    SplitMix64 rng(0x6C6F6F6D6B56362Bu); // "loomkv6"
    const uint16_t specials[] = {
        0x0000u, 0x8000u, 0x0001u, 0x0002u, 0x0200u, 0x03FFu, 0x0400u, 0x0401u,
        0x8001u, 0x83FFu, 0x8400u, 0x7BFFu, 0xFBFFu, 0x7C00u, 0xFC00u, 0x7E00u,
        0xFE00u, 0x7C01u, 0x7C55u, 0x7DFFu, 0xFC01u, 0xFE55u, 0x7FFFu, 0xFFFFu
    };
    for (uint64_t t = 0; t < num_tiles; ++t) {
        uint16_t* dst = out.data() + static_cast<size_t>(t) * n;
        const float scale = (t % 2 == 0) ? 0.03f : 0.12f;
        for (uint32_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            if (std::strcmp(kind, "all-zero") == 0) {
                h = 0x0000u;
            } else if (std::strcmp(kind, "all-0xFFFF") == 0) {
                h = 0xFFFFu;
            } else if (std::strcmp(kind, "nan-inf-zero-subnorm") == 0) {
                h = specials[rng.next() % (sizeof(specials) / sizeof(specials[0]))];
            } else if (std::strcmp(kind, "exhaustive-fp16") == 0) {
                h = static_cast<uint16_t>((t * static_cast<uint64_t>(n) + i) & 0xFFFFull);
            } else if (std::strcmp(kind, "uniform-random") == 0) {
                h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            } else {
                // LLM-like skewed FP16: normal bulk at layer-dependent scale + occasional outlier.
                const float v = pseudo_normal(rng) * scale + ((i % 257u == 0u) ? pseudo_normal(rng) * 1.5f : 0.0f);
                h = f32_to_fp16_bits(v);
            }
            dst[i] = h;
        }
    }
    return out;
}

struct RealKvData {
    uint32_t positions = 0;
    std::vector<uint8_t> buf;
    size_t payload_offset = 0;
    size_t mat_bytes = 0;
};

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz == 0) return true;
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

static bool load_arcpckp1_v2(const std::string& path, uint32_t layers, uint32_t kv_dim, RealKvData& out) {
    if (!read_file_bytes(path, out.buf)) {
        std::fprintf(stderr, "ERROR: cannot read file %s\n", path.c_str());
        return false;
    }
    const size_t fsz = out.buf.size();
    if (fsz < 128u || std::memcmp(out.buf.data(), "ARCPCKP1", 8) != 0) {
        std::fprintf(stderr, "ERROR: bad ARCPCKP1 magic or file too small in %s\n", path.c_str());
        return false;
    }
    const uint8_t* b = out.buf.data();
    const uint32_t version = read_le32(b + 8);
    const uint32_t endian = read_le32(b + 12);
    const uint32_t header_size = read_le32(b + 16);
    if (version != 2u || endian != 0x01020304u || header_size < 128u || header_size > fsz - 32u) {
        std::fprintf(stderr, "ERROR: invalid header version=%u endian=0x%X hdr=%u in %s\n",
                     version, endian, header_size, path.c_str());
        return false;
    }
    const uint32_t positions = read_le32(b + header_size - 52u);
    const uint64_t tokens_bytes = read_le64(b + header_size - 48u);
    const uint64_t payload_bytes = read_le64(b + header_size - 40u);
    if (positions == 0u) {
        std::fprintf(stderr, "ERROR: positions == 0 in %s\n", path.c_str());
        return false;
    }
    if (layers == 0u || kv_dim == 0u) {
        std::fprintf(stderr, "ERROR: layers and kv_dim must be > 0\n");
        return false;
    }
    const uint64_t p4 = 4ull * static_cast<uint64_t>(positions);
    if (static_cast<uint64_t>(layers) > std::numeric_limits<uint64_t>::max() / p4 ||
        static_cast<uint64_t>(kv_dim) >
            std::numeric_limits<uint64_t>::max() / (p4 * static_cast<uint64_t>(layers))) {
        std::fprintf(stderr, "ERROR: payload size overflow in %s\n", path.c_str());
        return false;
    }
    const uint64_t expected_payload = p4 * static_cast<uint64_t>(layers) * static_cast<uint64_t>(kv_dim);
    const uint64_t body_bytes = static_cast<uint64_t>(fsz) - 32ull - static_cast<uint64_t>(header_size);
    if (tokens_bytes != static_cast<uint64_t>(positions) * 4ull || tokens_bytes > body_bytes ||
        payload_bytes != body_bytes - tokens_bytes || payload_bytes != expected_payload) {
        std::fprintf(stderr, "ERROR: layout mismatch in %s: pos=%u tok_b=%llu pay_b=%llu exp_pay=%llu\n",
                     path.c_str(), positions, static_cast<unsigned long long>(tokens_bytes),
                     static_cast<unsigned long long>(payload_bytes),
                     static_cast<unsigned long long>(expected_payload));
        return false;
    }
    out.positions = positions;
    out.payload_offset = static_cast<size_t>(header_size) + static_cast<size_t>(tokens_bytes);
    out.mat_bytes = static_cast<size_t>(positions) * static_cast<size_t>(kv_dim) * 2u;
    return true;
}

static Dataset extract_real_tiles(const RealKvData& kv, uint32_t layers, uint32_t kv_dim,
                                  uint32_t rows, uint32_t cols, const std::string& label) {
    Dataset ds;
    ds.label = label;
    ds.rows = rows;
    ds.cols = cols;
    const uint32_t n = rows * cols;
    uint64_t total_tiles = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            const size_t mat_idx = static_cast<size_t>(l) * 2u + static_cast<size_t>(is_v);
            const uint8_t* mat = kv.buf.data() + kv.payload_offset + mat_idx * kv.mat_bytes;
            for (uint64_t r0 = 0; r0 < kv.positions; r0 += rows) {
                for (uint64_t c0 = 0; c0 < kv_dim; c0 += cols) {
                    const uint64_t base = ds.tiles.size();
                    ds.tiles.resize(base + n);
                    ds.is_k.push_back(is_v == 0 ? 1u : 0u);
                    bool partial = false;
                    for (uint32_t r = 0; r < rows; ++r) {
                        uint16_t* dst_row = ds.tiles.data() + base + static_cast<size_t>(r) * cols;
                        for (uint32_t c = 0; c < cols; ++c) {
                            if (r0 + r < kv.positions && c0 + c < kv_dim) {
                                const size_t off = (static_cast<size_t>(r0 + r) * kv_dim + (c0 + c)) * 2u;
                                dst_row[c] = read_u16_le(mat + off);
                            } else {
                                dst_row[c] = 0u;
                                partial = true;
                            }
                        }
                    }
                    if (partial) ++ds.partial_tiles;
                    ++total_tiles;
                }
            }
        }
    }
    ds.num_tiles = total_tiles;
    return ds;
}

struct QueueDrainGuard {
    sycl::queue q;
    explicit QueueDrainGuard(sycl::queue& q_) : q(q_) {}
    QueueDrainGuard(const QueueDrainGuard&) = delete;
    QueueDrainGuard& operator=(const QueueDrainGuard&) = delete;
    ~QueueDrainGuard() noexcept {
        try { q.wait_and_throw(); } catch (...) {}
    }
};

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    sycl::queue* q = nullptr;
    size_t count = 0;

    DeviceBuffer(sycl::queue& queue, size_t n) : q(&queue), count(n) {
        ptr = sycl::aligned_alloc_device<T>(16, n, queue);
        if (ptr == nullptr) throw std::runtime_error("sycl::aligned_alloc_device failed");
    }
    ~DeviceBuffer() noexcept {
        if (ptr != nullptr && q != nullptr) {
            try { q->wait_and_throw(); } catch (...) {}
            try { sycl::free(ptr, *q); } catch (...) {}
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

static double percentile_sorted_us(std::vector<double>& us, double p) {
    std::sort(us.begin(), us.end());
    if (us.empty()) return 0.0;
    size_t idx = static_cast<size_t>(p * static_cast<double>(us.size() - 1) + 0.5);
    if (idx >= us.size()) idx = us.size() - 1;
    return us[idx];
}

static sycl::device pick_intel_gpu() {
    sycl::device fallback_dev;
    bool have_fallback = false;
    for (const auto& plat : sycl::platform::get_platforms()) {
        for (const auto& dev : plat.get_devices(sycl::info::device_type::gpu)) {
            uint32_t vendor = 0;
            try { vendor = dev.get_info<sycl::info::device::vendor_id>(); } catch (...) {}
            if (vendor != 0x8086u) continue;
            const std::string name = dev.get_info<sycl::info::device::name>();
            if (name.find("B70") != std::string::npos) return dev;
            if (!have_fallback) {
                fallback_dev = dev;
                have_fallback = true;
            }
        }
    }
    if (have_fallback) return fallback_dev;
    throw std::runtime_error("No Intel GPU device found");
}

static bool run_dataset(sycl::queue& q, const Dataset& ds, int iters,
                        bool check_expectations, bool print_kv_split) {
    if (ds.num_tiles == 0 || ds.rows == 0 || ds.cols == 0) return false;
    const uint64_t n64 = static_cast<uint64_t>(ds.rows) * static_cast<uint64_t>(ds.cols);
    if (n64 == 0ull || n64 > 0x0B000000ull || (n64 % (kSubStreams * 64ull)) != 0ull) return false;
    const uint32_t rows = ds.rows;
    const uint32_t cols = ds.cols;
    const uint32_t n = static_cast<uint32_t>(n64);
    const uint64_t num_tiles = ds.num_tiles;
    if (num_tiles > 0x7FFFFFFFull / kSubStreams) return false; // SYCL global ids must fit in int
    const uint32_t raw_bytes_tile = n * 2u;
    const uint32_t slot_bytes = kHeaderBytes + raw_bytes_tile;

    DeviceBuffer<uint16_t> dev_in(q, static_cast<size_t>(num_tiles) * n);
    DeviceBuffer<uint32_t> dev_wire(q, static_cast<size_t>(num_tiles) * (slot_bytes / 4u));
    DeviceBuffer<uint16_t> dev_rt(q, static_cast<size_t>(num_tiles) * n);
    QueueDrainGuard drain(q);
    q.memcpy(dev_in.ptr, ds.tiles.data(), ds.tiles.size() * sizeof(uint16_t)).wait_and_throw();

    // Poison the outputs so a kernel that skips a tile cannot pass on leftovers from an earlier dataset.
    q.memset(dev_wire.ptr, 0xA5, static_cast<size_t>(num_tiles) * slot_bytes);
    q.memset(dev_rt.ptr, 0xA5, static_cast<size_t>(num_tiles) * raw_bytes_tile).wait_and_throw();

    const TileJob job{dev_in.ptr, dev_wire.ptr, dev_rt.ptr, rows, cols, n, slot_bytes};
    auto launch_enc = [&]() {
        submit_plan(q, job, static_cast<size_t>(num_tiles));
        submit_emit(q, job, static_cast<size_t>(num_tiles));
        q.wait_and_throw();
    };
    auto launch_dec = [&]() {
        submit_decode(q, job, static_cast<size_t>(num_tiles));
        q.wait_and_throw();
    };
    for (int w = 0; w < 3; ++w) {
        launch_enc();
        launch_dec();
    }
    std::vector<double> enc_us, dec_us;
    enc_us.reserve(static_cast<size_t>(iters));
    dec_us.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        launch_enc();
        const auto t1 = std::chrono::steady_clock::now();
        enc_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        launch_dec();
        const auto t1 = std::chrono::steady_clock::now();
        dec_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    std::vector<uint8_t> wire_host(static_cast<size_t>(num_tiles) * slot_bytes);
    std::vector<uint16_t> rt_host(static_cast<size_t>(num_tiles) * n);
    q.memcpy(wire_host.data(), dev_wire.ptr, wire_host.size()).wait_and_throw();
    q.memcpy(rt_host.data(), dev_rt.ptr, rt_host.size() * sizeof(uint16_t)).wait_and_throw();

    uint64_t raw_total = 0, packed_total = 0, payload_total = 0;
    uint64_t raw_fb = 0, roundtrip_err = 0, wire_diff = 0, hdr_err = 0;
    uint64_t k_raw = 0, k_packed = 0, k_pay = 0, v_raw = 0, v_packed = 0, v_pay = 0;
    CpuEncStats sym;
    std::vector<uint16_t> cpu_dec(n);
    std::vector<uint8_t> cpu_wire(slot_bytes);
    for (uint64_t t = 0; t < num_tiles; ++t) {
        const uint8_t* slot_in = wire_host.data() + static_cast<size_t>(t) * slot_bytes;
        const uint16_t* orig = ds.tiles.data() + static_cast<size_t>(t) * n;
        const uint16_t* gpu_dec = rt_host.data() + static_cast<size_t>(t) * n;
        uint32_t packed_b = 0;
        const int rc = cpu_decode_check(slot_in, slot_bytes, rows, cols, cpu_dec.data(), &sym, &packed_b);
        bool bad = false;
        if (rc != 0) {
            ++hdr_err;
            ++roundtrip_err;
            bad = true;
            if (hdr_err <= 5) {
                std::fprintf(stderr, "ERROR: tile %llu header/decode rc=%d\n",
                             static_cast<unsigned long long>(t), rc);
            }
        } else {
            if (std::memcmp(cpu_dec.data(), orig, raw_bytes_tile) != 0) { ++roundtrip_err; bad = true; }
            if (std::memcmp(gpu_dec, orig, raw_bytes_tile) != 0) { ++roundtrip_err; bad = true; }
        }
        cpu_encode_ref(orig, rows, cols, cpu_wire.data(), nullptr);
        const uint32_t ref_packed = read_le32(cpu_wire.data() + 16);
        if (bad || packed_b != ref_packed || std::memcmp(slot_in, cpu_wire.data(), ref_packed) != 0) {
            ++wire_diff;
            if (wire_diff <= 5) {
                std::fprintf(stderr, "ERROR: wire CPU-ref mismatch tile=%llu\n", static_cast<unsigned long long>(t));
            }
        }
        raw_total += raw_bytes_tile;
        const uint64_t pb = bad ? static_cast<uint64_t>(kHeaderBytes + raw_bytes_tile) : static_cast<uint64_t>(packed_b);
        packed_total += pb;
        payload_total += (pb >= kHeaderBytes) ? (pb - kHeaderBytes) : 0u;
        if (slot_in[6] != 0u) ++raw_fb;
        if (!ds.is_k.empty() && print_kv_split) {
            if (ds.is_k[static_cast<size_t>(t)] != 0u) {
                k_raw += raw_bytes_tile; k_packed += pb; k_pay += (pb - kHeaderBytes);
            } else {
                v_raw += raw_bytes_tile; v_packed += pb; v_pay += (pb - kHeaderBytes);
            }
        }
    }

    double enc_sum = 0.0, dec_sum = 0.0;
    for (double v : enc_us) enc_sum += v;
    for (double v : dec_us) dec_sum += v;
    const double enc_mean_us = enc_sum / static_cast<double>(enc_us.size());
    const double dec_mean_us = dec_sum / static_cast<double>(dec_us.size());
    const double enc_p50 = percentile_sorted_us(enc_us, 0.50);
    const double enc_p99 = percentile_sorted_us(enc_us, 0.99);
    const double dec_p50 = percentile_sorted_us(dec_us, 0.50);
    const double dec_p99 = percentile_sorted_us(dec_us, 0.99);
    const double nt = static_cast<double>(num_tiles);
    const double enc_gbps = (enc_mean_us > 0.0) ? (static_cast<double>(raw_total) / (enc_mean_us * 1e-6) / 1e9) : 0.0;
    const double dec_gbps = (dec_mean_us > 0.0) ? (static_cast<double>(raw_total) / (dec_mean_us * 1e-6) / 1e9) : 0.0;
    const double wire_ratio = raw_total ? static_cast<double>(packed_total) / static_cast<double>(raw_total) : 0.0;
    const double pay_ratio = raw_total ? static_cast<double>(payload_total) / static_cast<double>(raw_total) : 0.0;
    const double sym_tot = static_cast<double>(num_tiles * n);

    std::printf("[%s %ux%u] tiles=%llu raw=%llu packed=%llu wire=%.4fx payload=%.4fx "
                "pri=%.2f%% sec=%.2f%% esc=%.2f%% raw_fb=%llu err=%llu wire_diff=%llu partial=%llu\n",
                ds.label.c_str(), rows, cols,
                static_cast<unsigned long long>(num_tiles),
                static_cast<unsigned long long>(raw_total),
                static_cast<unsigned long long>(packed_total),
                wire_ratio, pay_ratio,
                100.0 * static_cast<double>(sym.pri) / sym_tot,
                100.0 * static_cast<double>(sym.sec) / sym_tot,
                100.0 * static_cast<double>(sym.esc) / sym_tot,
                static_cast<unsigned long long>(raw_fb),
                static_cast<unsigned long long>(roundtrip_err),
                static_cast<unsigned long long>(wire_diff),
                static_cast<unsigned long long>(ds.partial_tiles));
    if (print_kv_split && k_raw > 0 && v_raw > 0) {
        std::printf("  K: wire=%.4fx payload=%.4fx | V: wire=%.4fx payload=%.4fx\n",
                    static_cast<double>(k_packed) / static_cast<double>(k_raw),
                    static_cast<double>(k_pay) / static_cast<double>(k_raw),
                    static_cast<double>(v_packed) / static_cast<double>(v_raw),
                    static_cast<double>(v_pay) / static_cast<double>(v_raw));
    }
    std::printf("  encode: %.2f GB/s (mean) mean=%.2f us p50=%.2f us p99=%.2f us us/tile(p50/p99)=%.3f/%.3f\n",
                enc_gbps, enc_mean_us, enc_p50, enc_p99, enc_p50 / nt, enc_p99 / nt);
    std::printf("  decode: %.2f GB/s (mean) mean=%.2f us p50=%.2f us p99=%.2f us us/tile(p50/p99)=%.3f/%.3f\n",
                dec_gbps, dec_mean_us, dec_p50, dec_p99, dec_p50 / nt, dec_p99 / nt);
    std::fflush(stdout);

    bool ok = (roundtrip_err == 0 && wire_diff == 0);
    if (check_expectations) {
        if (ds.label == "uniform-random" && raw_fb != num_tiles) {
            std::fprintf(stderr, "ERROR: uniform-random expected raw fallback on all tiles, raw_fb=%llu\n",
                         static_cast<unsigned long long>(raw_fb));
            ok = false;
        }
        if ((ds.label == "all-zero" || ds.label == "all-0xFFFF" || ds.label == "llm-skewed-fp16") && raw_fb != 0u) {
            std::fprintf(stderr, "ERROR: %s expected compressed mode, raw_fb=%llu\n",
                         ds.label.c_str(), static_cast<unsigned long long>(raw_fb));
            ok = false;
        }
    }
    return ok;
}

static bool parse_pos_u32(const char* s, uint32_t& out) {
    if (s == nullptr || s[0] < '0' || s[0] > '9') return false;
    uint64_t v = 0;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10u + static_cast<uint64_t>(*p - '0');
        if (v > 0xFFFFFFFFull) return false;
    }
    if (v == 0u) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

struct CliOptions {
    std::string kv_path;
    uint32_t layers = 0;
    uint32_t kv_dim = 0;
    int iters = 50;
};

static bool parse_cli(int argc, char** argv, CliOptions& opt) {
    bool has_layers = false, has_kv_dim = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) {
            opt.kv_path = argv[++i];
            if (opt.kv_path.empty()) return false;
        } else if (a == "--layers" && i + 1 < argc) {
            if (!parse_pos_u32(argv[++i], opt.layers)) return false;
            has_layers = true;
        } else if (a == "--kv-dim" && i + 1 < argc) {
            if (!parse_pos_u32(argv[++i], opt.kv_dim)) return false;
            has_kv_dim = true;
        } else if (a == "--iters" && i + 1 < argc) {
            uint32_t v = 0;
            if (!parse_pos_u32(argv[++i], v) || v > 1000000u) return false;
            opt.iters = static_cast<int>(v);
        } else {
            return false;
        }
    }
    if (opt.kv_path.empty() && (has_layers || has_kv_dim)) return false;
    if (!opt.kv_path.empty() && (!has_layers || !has_kv_dim)) return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opt;
    if (!parse_cli(argc, argv, opt)) {
        std::fprintf(stderr,
                     "Usage: %s [--kv <path_to_arcpckp1_v2> --layers <L> --kv-dim <D>] [--iters <N>]\n",
                     argv[0]);
        return 2;
    }

    try {
        const sycl::device dev = pick_intel_gpu();
        const auto on_async_error = [](sycl::exception_list errors) {
            for (const std::exception_ptr& e : errors) std::rethrow_exception(e);
        };
        sycl::queue q(dev, on_async_error, sycl::property_list{sycl::property::queue::in_order()});
        std::printf("Device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
        std::fflush(stdout);

        bool all_ok = true;
        const uint32_t shapes[2][2] = {{128u, 128u}, {512u, 128u}};
        const char* synth_names[] = {
            "all-zero", "all-0xFFFF", "nan-inf-zero-subnorm",
            "exhaustive-fp16", "uniform-random", "llm-skewed-fp16"
        };
        for (uint32_t si = 0; si < 2; ++si) {
            const uint32_t rows = shapes[si][0];
            const uint32_t cols = shapes[si][1];
            const uint64_t nt = (rows == 128u) ? 16u : 8u;
            for (const char* name : synth_names) {
                Dataset ds;
                ds.label = name;
                ds.rows = rows;
                ds.cols = cols;
                ds.num_tiles = nt;
                ds.tiles = build_synthetic(name, rows, cols, nt);
                if (!run_dataset(q, ds, opt.iters, true, false)) all_ok = false;
            }
        }

        if (!opt.kv_path.empty()) {
            RealKvData kv;
            if (!load_arcpckp1_v2(opt.kv_path, opt.layers, opt.kv_dim, kv)) {
                std::fprintf(stderr, "FAILED: B70_LOOMKV_FP16_GPU_FAIL (kv load)\n");
                return 1;
            }
            const uint64_t pay_bytes = static_cast<uint64_t>(kv.positions) *
                                       static_cast<uint64_t>(opt.layers) *
                                       static_cast<uint64_t>(opt.kv_dim) * 4ull;
            std::printf("Real KV: positions=%u layers=%u kv_dim=%u payload=%llu bytes\n",
                        kv.positions, opt.layers, opt.kv_dim,
                        static_cast<unsigned long long>(pay_bytes));
            std::fflush(stdout);
            for (uint32_t si = 0; si < 2; ++si) {
                const uint32_t rows = shapes[si][0];
                const uint32_t cols = shapes[si][1];
                const std::string label = "real-kv-" + std::to_string(rows) + "x" + std::to_string(cols);
                Dataset ds = extract_real_tiles(kv, opt.layers, opt.kv_dim, rows, cols, label);
                if (ds.num_tiles == 0) {
                    std::fprintf(stderr, "ERROR: no tiles extracted for %ux%u\n", rows, cols);
                    all_ok = false;
                    continue;
                }
                if (!run_dataset(q, ds, opt.iters, false, true)) all_ok = false;
            }
        }

        if (!all_ok) {
            std::fprintf(stderr, "FAILED: B70_LOOMKV_FP16_GPU_FAIL\n");
            return 1;
        }
        std::printf("PASSED: B70_LOOMKV_FP16_GPU_PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
