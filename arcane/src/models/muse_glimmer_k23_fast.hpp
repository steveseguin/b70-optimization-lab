#pragma once
// Wave-2AL: dense GEMMs for the Q3_K and Q2_K matrices of Muse Glimmer 1.5, y[M, N] = W[N, K] x[M, K].
//
// Tiles. permute_matrix_*() reorders the halfwords of a GGUF matrix in place into tiles of 16 rows x 256 columns, one band of 16 rows after
// another, as in muse_glimmer_iquant_fast.hpp. It is a bijection: no extra weight memory, and unpermute_matrix_*() returns the GGUF bytes.
// Both launches read the same tiles, so a mode switch costs nothing. Nothing else reads them: never hand permuted weights to launch_gemm.
//
//   launch_exact_fp32  the bits of GemvMRKernel: 16 chains over K, one per subgroup lane (visit_k23_lane: lane l has columns l, l + 16, ...),
//                      then the 8-4-2-1 tree of reduce_over_group. FP32 activations, FP32 fma, denormals kept, no DPAS. Every output is
//                      sum + 0.0f, or y + (sum + 0.0f) with add_to_y, and so are GemvMRKernel's. NaN payloads are not promised.
//   launch_fast_dpas   LOSSY: activations rounded to FP16 (clamped to +-65504) and DPAS. Weights are exact. Never for Lossless.
//
// There are no lookup tables. x is read with 2D block loads that never touch a row from M on; rows of a tile past M are not written.
// x must be 64-byte aligned, and y 16-byte aligned: es::block_store<float, 16> without an alignment property assumes an OWORD boundary.
#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
// Not muse_glimmer_iquant_fast.hpp, whose helpers these are: its inline launches put all of its and xe2_iquant_gguf.hpp's kernels, a
// hundred, into every translation unit that includes it.
#include "device.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::muse::k23fast {

// Wave-2AL: both default ON (verified 1.60x Plain LL / 4.14x DF2 LL / 6.34x DF2 Bal, 0-ULP, 0 faults on GSQ-RCO-IQ3_XXS;
// 0 B / k23_permuted=0 on Q5/Q4). Set B70_MUSE_K23_FAST=0 or B70_MUSE_K23_DPAS=0 to roll back.
// Callers cache once per graph construction.
inline bool env_k23_fast_enabled() { return env_flag("B70_MUSE_K23_FAST", true); }
inline bool env_k23_dpas_enabled() { return env_k23_fast_enabled() && env_flag("B70_MUSE_K23_DPAS", true); }
// From 25 rows of x on launch_fast_dpas runs work-groups of two teams. B70_MUSE_IQ_DPAS_MT16=1 goes back to those of one team and 16 rows; the
// bits of y are the same.
inline bool wide_dpas(int M) { return M >= 25 && !env_flag("B70_MUSE_IQ_DPAS_MT16", false); }
// Rows of x per tile there. Q2_K also sums up x for its mins, once for every band with tiles of 32, and they are 1.2 times slower.
inline constexpr int wide_rows(uint32_t t) { return t == GGML_Q3_K ? 32 : 16; }

inline constexpr bool supported_type(uint32_t t) { return t == GGML_Q3_K || t == GGML_Q2_K; }
inline constexpr bool valid_shape(uint32_t t, int N, int K) {
    return supported_type(t) && N > 0 && N % 16 == 0 && K > 0 && K % 256 == 0 && K <= (1 << 20);
}
// Never in a B70_NO_FMA / INK_NO_FMA build: there mac() of the reference kernels rounds twice, and the exact kernels here use FMA.
inline constexpr bool can_dispatch([[maybe_unused]] uint32_t t, [[maybe_unused]] int N, [[maybe_unused]] int K, [[maybe_unused]] int M) {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && !defined(B70_NO_FMA) && !defined(INK_NO_FMA)
    return valid_shape(t, N, K) && M > 0 && M <= (1 << 20);
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Tile layout. A tile is dwords [d][row] (d counts the dword fields below) followed by halfwords [h][row].
//   Q3_K  dw 0-15 qs, 16-23 hmask, 24-26 scales;  hw d            GGUF: hmask[32], qs[64], scales[12], d
//   Q2_K  dw 0-15 qs, 16-19 scales, 20 d and dmin                 GGUF: scales[16], qs[64], d, dmin
// Column i has bits 2 (i / 32 % 4) of byte i / 128 * 32 + i % 32 of qs, and bit i / 32 of byte i % 32 of hmask.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t block_hw(uint32_t t) { return t == GGML_Q3_K ? 55 : (t == GGML_Q2_K ? 42 : 0); }
inline constexpr size_t tile_dw(uint32_t t) { return block_hw(t) * 8; }
inline constexpr size_t dword_fields(uint32_t t) { return block_hw(t) / 2; }
// First halfword, within the block, of dword field d.
inline constexpr size_t raw_field(uint32_t t, size_t d) {
    if (t == GGML_Q3_K) return d < 16 ? 16 + 2 * d : d < 24 ? 2 * (d - 16) : 48 + 2 * (d - 24);
    return d < 16 ? 8 + 2 * d : d < 20 ? 2 * (d - 16) : 40;
}
struct RawPos { size_t row, field; };
// Where halfword i of a tile comes from.
inline constexpr RawPos raw_pos(uint32_t t, size_t i) {
    const size_t dws = dword_fields(t) * 32;
    if (i < dws) return {(i % 32) / 2, raw_field(t, i / 32) + (i & 1)};
    return {(i - dws) % 16, block_hw(t) - 1};   // d of Q3_K, the only halfword field
}
inline constexpr bool bijective(uint32_t t) {
    std::array<bool, 16 * 55> seen{};
    const size_t n = 16 * block_hw(t);
    for (size_t i = 0; i < n; ++i) {
        const RawPos p = raw_pos(t, i);
        if (p.row >= 16 || p.field >= block_hw(t) || seen[p.row * block_hw(t) + p.field]) return false;
        seen[p.row * block_hw(t) + p.field] = true;
    }
    return n > 0;
}
static_assert(bijective(GGML_Q3_K) && bijective(GGML_Q2_K));
static_assert(tile_dw(GGML_Q3_K) == 440 && tile_dw(GGML_Q2_K) == 336);

// Offset in the raw band, in halfwords, of halfword i of its first tile. Tile b adds b * block_hw.
inline std::vector<uint32_t> band_map(uint32_t t, int K) {
    const size_t row_hw = size_t(K / 256) * block_hw(t);
    std::vector<uint32_t> map(16 * block_hw(t));
    for (size_t i = 0; i < map.size(); ++i) {
        const RawPos p = raw_pos(t, i);
        map[i] = uint32_t(p.row * row_hw + p.field);
    }
    return map;
}

template <bool Inverse>
inline bool convert_cpu(uint32_t t, void* data, int N, int K) {
    if (!data || !valid_shape(t, N, K)) return false;
    const auto map = band_map(t, K);
    const size_t bhw = block_hw(t), nb = size_t(K / 256), band = nb * map.size();
    std::vector<uint16_t> tmp(band);
    auto* p = static_cast<uint8_t*>(data);
    for (int n = 0; n < N / 16; ++n, p += band * 2) {
        std::memcpy(tmp.data(), p, band * 2);
        for (size_t b = 0; b < nb; ++b)
            for (size_t i = 0; i < map.size(); ++i) {
                const size_t tiled = b * map.size() + i, raw = b * bhw + map[i];
                std::memcpy(p + 2 * (Inverse ? raw : tiled), &tmp[Inverse ? tiled : raw], 2);
            }
    }
    return true;
}
inline bool permute_matrix_cpu(uint32_t t, void* data, int N, int K) { return convert_cpu<false>(t, data, N, K); }
inline bool unpermute_matrix_cpu(uint32_t t, void* data, int N, int K) { return convert_cpu<true>(t, data, N, K); }

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

template <bool Inverse>
struct ConvertKernel {
    const uint16_t* src;
    uint16_t* dst;
    const uint32_t* map;
    size_t tile, bhw, nb;   // halfwords, halfwords, tiles per band
    void operator()(sycl::id<2> id) const {
        const size_t band = id[0] / nb * nb * tile, b = id[0] % nb, i = id[1];
        const size_t tiled = band + b * tile + i, raw = band + b * bhw + map[i];
        dst[Inverse ? raw : tiled] = src[Inverse ? tiled : raw];
    }
};

// Through a scratch buffer of at most 32 MiB (or one band), freed on return.
// Requires 4-byte alignment (matching GEMM launchers) and an in-order queue.
// Returns false without modifying data on precondition/allocation failure.
// Note: if a device copy/kernel throws mid-loop, earlier bands may already be converted; caller must treat data as invalid.
template <bool Inverse>
inline bool convert_gpu(sycl::queue& q, uint32_t t, void* data, int N, int K) {
    if (!data || (reinterpret_cast<uintptr_t>(data) & 3u) || !valid_shape(t, N, K) || !q.is_in_order()) return false;
    const auto map = band_map(t, K);
    const size_t nb = size_t(K / 256), band = nb * map.size(), bands = size_t(N / 16);
    const size_t step = std::min(bands, std::max<size_t>(1, (size_t(16) << 20) / band));
    struct ScratchGuard {
        sycl::queue& q;
        uint16_t* tmp = nullptr;
        uint32_t* dmap = nullptr;
        bool need_wait = false;
        ~ScratchGuard() {
            if (need_wait) {
                try { q.wait(); } catch (...) {}
            }
            if (tmp) {
                try { sycl::free(tmp, q); } catch (...) {}
            }
            if (dmap) {
                try { sycl::free(dmap, q); } catch (...) {}
            }
        }
    } guard{q};
    guard.tmp = sycl::malloc_device<uint16_t>(step * band, q);
    if (!guard.tmp) return false;
    guard.dmap = sycl::malloc_device<uint32_t>(map.size(), q);
    if (!guard.dmap) return false;
    guard.need_wait = true;
    q.memcpy(guard.dmap, map.data(), map.size() * sizeof(uint32_t));
    for (size_t n = 0; n < bands; n += step) {
        const size_t count = std::min(step, bands - n);
        auto* p = static_cast<uint16_t*>(data) + n * band;
        q.memcpy(guard.tmp, p, count * band * 2);
        prof_emit(q.parallel_for(sycl::range<2>(count * nb, map.size()),
                                 ConvertKernel<Inverse>{guard.tmp, p, guard.dmap, map.size(), block_hw(t), nb}));
    }
    q.wait_and_throw();
    guard.need_wait = false;
    return true;
}
// Templates, so that a program that permutes on the CPU gets no kernels for it.
template <class = void>
inline bool permute_matrix_gpu(sycl::queue& q, uint32_t t, void* data, int N, int K) { return convert_gpu<false>(q, t, data, N, K); }
template <class = void>
inline bool unpermute_matrix_gpu(sycl::queue& q, uint32_t t, void* data, int N, int K) { return convert_gpu<true>(q, t, data, N, K); }

namespace dev {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;
using Vnni = es::simd<hf, 256>;
using W32 = es::simd<uint16_t, 32>;   // two 16-bit lanes for each of the 16 rows

// f(integral_constant 0), f(1), ... f(N - 1).
template <int N, class F>
ESIMD_INLINE void each(F f) SYCL_ESIMD_FUNCTION {
    [&]<int... I>(std::integer_sequence<int, I...>) SYCL_ESIMD_FUNCTION { (f(std::integral_constant<int, I>{}), ...); }
    (std::make_integer_sequence<int, N>{});
}
template <int N>
ESIMD_INLINE es::simd<uint32_t, N> load(const uint32_t* p) SYCL_ESIMD_FUNCTION {
    return es::block_load<uint32_t, N>(p, es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
}
// One 256-byte piece of a tile. Threads 0 to 7 together fetch all of it.
template <int DW>
ESIMD_INLINE void prefetch_piece(const uint32_t* tile, int thread) SYCL_ESIMD_FUNCTION {
    es::prefetch<uint32_t, 64>(tile + std::min(thread * 64, DW - 64),
                               es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
}
inline constexpr int AHEAD = 3;   // tiles
// The masks go through bfn: IGC turns plain & and | whose result fits 16 bits into chains of 16-bit moves, twice the instructions.
// a where the bits of mask are set, b elsewhere.
ESIMD_INLINE U16 merge_bits(U16 a, U16 b, uint32_t mask) SYCL_ESIMD_FUNCTION {
    constexpr es::bfn_t F = (es::bfn_t::x & es::bfn_t::z) | (es::bfn_t::y & ~es::bfn_t::z);
    return es::bfn<F>(a, b, U16(mask));
}
ESIMD_INLINE U16 and_bits(U16 a, uint32_t mask) SYCL_ESIMD_FUNCTION {
    constexpr es::bfn_t F = es::bfn_t::x & es::bfn_t::z;
    return es::bfn<F>(a, a, U16(mask));
}
template <int S>
ESIMD_INLINE U16 shift_left(U16 v) SYCL_ESIMD_FUNCTION {   // right if S < 0
    if constexpr (S == 0) return v;
    else if constexpr (S > 0) return v << uint32_t(S);
    else return v >> uint32_t(-S);
}
// Eight dwords are 16 FP16.
ESIMD_INLINE F16 to_f16(es::simd<uint32_t, 8> v) SYCL_ESIMD_FUNCTION { return es::simd<hf, 16>(v.bit_cast_view<hf>()); }

// Rows m .. m+R-1 of x, columns k .. k+C-1. Rows from M on lie outside the surface and read as zero.
template <int R, int C = 16>
ESIMD_INLINE es::simd<float, R * C> load_x(const float* x, int K, int M, int k, int m) SYCL_ESIMD_FUNCTION {
    const unsigned pitch = unsigned(K) * 4u - 1u;
    return esx::lsc_load_2d<float, C, R, 1, false, false, esx::cache_hint::cached, esx::cache_hint::cached>(
        x, pitch, unsigned(M) - 1u, pitch, k, m);
}

// Work-groups are BANDS bands of 16 rows by SPLIT threads by one tile of MT rows of x.
inline constexpr int SPLIT = 8;
struct Geometry {
    const uint32_t* W;
    const float* X;
    float* Y;
    int M, N, K;
    bool add_to_y;
};

// Halves n vectors of 16 at a time: lane l with lane l + n / 2, down to one.
template <int L>
ESIMD_INLINE F16 fold(es::simd<float, L * 16> v) SYCL_ESIMD_FUNCTION {
    if constexpr (L == 1) return v;
    else return fold<L / 2>(es::simd<float, L * 8>(v.template select<L * 8, 1>(0) + v.template select<L * 8, 1>(L * 8)));
}

// The partial sums of BANDS bands wait in SLM as [band][m][lane][16 rows]. WG threads share the sums out among them.
template <int MT, int LANES, int BANDS, int WG>
ESIMD_INLINE void finish(const Geometry& a, uint32_t slm, int band, int m0, int id) SYCL_ESIMD_FUNCTION {
    static_assert(LANES == 8 || LANES == 16);
    es::barrier();
    const int rows = std::min(MT, a.M - m0), bands = std::min(BANDS, a.N / 16 - band);
    for (int i = id; i < rows * bands; i += WG) {
        const int m = i / bands, n = i % bands;
        es::simd<float, LANES * 16> v;
        #pragma unroll
        for (int l = 0; l < LANES / 4; ++l)
            v.template select<64, 1>(l * 64) = es::slm_block_load<float, 64>(slm + uint32_t((n * MT + m) * LANES * 64 + l * 256));
        float* const y = a.Y + size_t(m0 + m) * a.N + size_t(band + n) * 16;
        F16 sum = F16(fold<LANES>(v) + 0.0f);
        if (a.add_to_y) sum = F16(es::block_load<float, 16>(y)) + sum;
        es::block_store<float, 16>(y, sum);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// DPAS decoding. Thread ib has the 32 columns from 32 ib: sub-blocks 2 ib and 2 ib + 1, one bit position of 32 bytes of qs (and hmask).
// ---------------------------------------------------------------------------------------------------------------------
// Codes in the low bits of each byte of v, columns 4 I to 4 I + 3 of a step, to VNNI pairs: BASE with the code from bit SH on, plus BIAS.
template <int I, int SH, uint32_t MASK, uint32_t BASE>
ESIMD_INLINE void unpack_bytes(U16 v, Vnni& w, hf bias) SYCL_ESIMD_FUNCTION {
    constexpr es::bfn_t F = (es::bfn_t::x & es::bfn_t::y) | es::bfn_t::z;
    each<2>([&](auto h) SYCL_ESIMD_FUNCTION {
        constexpr int H = h * 16;
        U16 c = merge_bits(shift_left<SH - H>(v), shift_left<SH + 8 - H>(v), 0xffffu);
        c = es::bfn<F>(c, U16(MASK), U16(BASE));
        w.template select<32, 1>(I * 64 + H * 2) = es::simd<hf, 32>(c.template bit_cast_view<hf>()) + bias;
    });
}

template <uint32_t WType> struct Fmt;

template <> struct Fmt<GGML_Q3_K> {
    static constexpr bool MINS = false;
    es::simd<uint32_t, 128> c;   // [dword of 4 columns][row], per byte q + 4 hbit
    U16 lo, hi;
    F16 d;
    ESIMD_INLINE void read(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 128> h;
        c.select<64, 1>(0) = load<64>(t + (ib >> 2) * 128);
        c.select<64, 1>(64) = load<64>(t + (ib >> 2) * 128 + 64);
        h.select<64, 1>(0) = load<64>(t + 256);
        h.select<64, 1>(64) = load<64>(t + 320);
        lo = load<16>(t + 384 + ((ib >> 1) & 1) * 16);
        hi = load<16>(t + 416);
        d = to_f16(load<8>(t + 432));
        const uint32_t s = 2 * (ib & 3), r = (2 - ib) & 31;
        each<8>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i * 16;
            // Bit ib of each byte to bit 2. Bit 2 never leaves the byte, whatever else goes around.
            const U16 hb = es::rol<uint32_t>(U16(h.template select<16, 1>(I)), r);
            c.template select<16, 1>(I) = merge_bits(U16(c.template select<16, 1>(I)) >> s, hb, 0x03030303u);
        });
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION {
        const int sub = 2 * ib + STEP, byte = 8 * (sub & 3);
        const U16 sc = and_bits(merge_bits(lo >> uint32_t(byte + 4 * (sub >> 3)), (hi >> uint32_t(byte + 2 * (sub >> 2))) << 4u, 15u), 63u);
        return d * F16(es::simd<int32_t, 16>(sc) - 32);
    }
    // 0x4800 with c from bit 7 on is the FP16 8 + c, and q + 4 hbit - 4 is the weight.
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
            unpack_bytes<i, 7, 0x03800380u, 0x48004800u>(U16(c.template select<16, 1>((STEP * 4 + i) * 16)), w, hf(-12.0f));
        });
    }
};

template <> struct Fmt<GGML_Q2_K> {
    static constexpr bool MINS = true;
    es::simd<uint32_t, 128> c;
    U16 sc, dd;
    ESIMD_INLINE void read(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        c.select<64, 1>(0) = load<64>(t + (ib >> 2) * 128);
        c.select<64, 1>(64) = load<64>(t + (ib >> 2) * 128 + 64);
        sc = load<16>(t + 256 + (ib >> 1) * 16);
        dd = load<16>(t + 320);
        c >>= uint32_t(2 * (ib & 3));
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION {
        return F16(dd.bit_cast_view<hf>().select<16, 2>(0)) * F16(and_bits(sc >> uint32_t(8 * (2 * (ib & 1) + STEP)), 15u));
    }
    template <int STEP>
    ESIMD_INLINE F16 minus_min(int ib) SYCL_ESIMD_FUNCTION {
        return -(F16(dd.bit_cast_view<hf>().select<16, 2>(1)) * F16(and_bits(sc >> uint32_t(8 * (2 * (ib & 1) + STEP) + 4), 15u)));
    }
    // 0x4400 with q from bit 8 on is the FP16 4 + q.
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
            unpack_bytes<i, 8, 0x03000300u, 0x44004400u>(U16(c.template select<16, 1>((STEP * 4 + i) * 16)), w, hf(-4.0f));
        });
    }
};

// Sums of adjacent values, N to 1 per row of 16.
template <int MT, int N>
ESIMD_INLINE es::simd<float, MT> row_sums(es::simd<float, MT * N> v) SYCL_ESIMD_FUNCTION {
    if constexpr (N == 1) return v;
    else return row_sums<MT, N / 2>(es::simd<float, MT * N / 2>(v.template select<MT * N / 2, 2>(0) + v.template select<MT * N / 2, 2>(1)));
}

// FP16 clamped to +-65504.
template <int R>
ESIMD_INLINE es::simd<hf, R * 16> to_hf(es::simd<float, R * 16> x) SYCL_ESIMD_FUNCTION {
    es::simd<hf, R * 16> h = x;   // +-Inf past 65504
    return es::min(es::max(h, es::simd<hf, R * 16>(hf(-65504.0f))), es::simd<hf, R * 16>(hf(65504.0f)));
}
template <int R>
ESIMD_INLINE es::simd<float, R> sums(es::simd<hf, R * 16> h) SYCL_ESIMD_FUNCTION {
    const es::simd<float, R * 8> even = es::simd<hf, R * 8>(h.template select<R * 8, 2>(0)), odd = es::simd<hf, R * 8>(h.template select<R * 8, 2>(1));
    return row_sums<R, 8>(es::simd<float, R * 8>(even + odd));
}

// LOSSY. Thread ib of a team takes ib of every block. At 188 and 512 rows of x it is x from L2 that takes the time, not W. With tiles of up to
// 16 rows a team has two bands of W, and one load of x serves both. With 32 it has registers for one band only, and weights are unpacked half as
// often. A second team has the next bands and finds x in L1: without it tiles of 32 rows were up to 1.6 times slower than those of 16.
// The sums, and so the bits, depend neither on MT nor on TEAMS.
template <uint32_t WType, int MT, int TEAMS>
struct DpasKernel {
    using F = Fmt<WType>;
    static constexpr int TEAM_BANDS = MT <= 16 ? 2 : 1, BANDS = TEAMS * TEAM_BANDS, WG = TEAMS * SPLIT, TILE = int(tile_dw(WType));
    static constexpr uint32_t TEAM_BYTES = TEAM_BANDS * MT * SPLIT * 64, SLM = TEAMS * TEAM_BYTES;
    static_assert((MT == 8 || MT == 16 || MT == 32) && WG <= 64 && SLM <= uint32_t(WG) * 2048);   // 64 threads and 128 KiB per core
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), ib = id % SPLIT, team = id / SPLIT;
        const int band = int(it.get_group(0)) * BANDS + team * TEAM_BANDS, m0 = int(it.get_group(1)) * MT;
        const bool both = TEAM_BANDS == 2 && band + 1 < a.N / 16;
        const int nb = band < a.N / 16 ? a.K / 256 : 0;   // no band for the last team if their number is odd
        const size_t band_dw = size_t(a.K / 256) * TILE;
        const uint32_t* const tiles = nb ? a.W + size_t(band) * band_dw : a.W;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b >= nb) return;
            prefetch_piece<TILE>(tiles + size_t(b) * TILE, ib);
            if (both) prefetch_piece<TILE>(tiles + band_dw + size_t(b) * TILE, ib);
        };
        #pragma unroll
        for (int b = 0; b < AHEAD; ++b) prefetch(b);
        es::simd<float, TEAM_BANDS * MT * 16> acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* const tile = tiles + size_t(b) * TILE;
            prefetch(b + AHEAD);
            es::simd<hf, MT * 16> h0, h1;
            es::simd<float, MT> sum0, sum1;
            F f0, f1;
            if constexpr (MT <= 16) {
                es::simd<float, MT * 16> x0 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32, m0);
                es::simd<float, MT * 16> x1 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0);
                f0.read(tile, ib);
                if (both) f1.read(tile + band_dw, ib);
                h0 = to_hf<MT>(x0), h1 = to_hf<MT>(x1);
                if constexpr (F::MINS) sum0 = sums<MT>(h0), sum1 = sums<MT>(h1);
            } else {   // 32 rows of both halves as FP32 would take 64 registers
                f0.read(tile, ib);
                each<MT / 16>([&](auto i) SYCL_ESIMD_FUNCTION {
                    constexpr int R = i * 16;
                    es::simd<float, 256> x0 = load_x<16>(a.X, a.K, a.M, b * 256 + ib * 32, m0 + R);
                    es::simd<float, 256> x1 = load_x<16>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0 + R);
                    const es::simd<hf, 256> g0 = to_hf<16>(x0), g1 = to_hf<16>(x1);
                    h0.template select<256, 1>(R * 16) = g0;
                    h1.template select<256, 1>(R * 16) = g1;
                    if constexpr (F::MINS) sum0.template select<16, 1>(R) = sums<16>(g0), sum1.template select<16, 1>(R) = sums<16>(g1);
                });
            }
            multiply<0>(f0, ib, h0, h1, sum0, sum1, acc);
            if constexpr (TEAM_BANDS == 2) if (both) multiply<1>(f1, ib, h0, h1, sum0, sum1, acc);
        }
        const uint32_t slm = uint32_t(team) * TEAM_BYTES;
        #pragma unroll
        for (int i = 0; i < TEAM_BANDS * MT; ++i)
            es::slm_block_store<float, 16>(slm + uint32_t((i * SPLIT + ib) * 64), F16(acc.template select<16, 1>(i * 16)));
        finish<MT, SPLIT, TEAM_BANDS, SPLIT>(a, slm, band, m0, ib);
    }
    template <int BAND>
    ESIMD_INLINE static void multiply(F& f, int ib, es::simd<hf, MT * 16>& h0, es::simd<hf, MT * 16>& h1, es::simd<float, MT>& sum0,
                                      es::simd<float, MT>& sum1, es::simd<float, TEAM_BANDS * MT * 16>& acc) SYCL_ESIMD_FUNCTION {
        each<2>([&](auto step) SYCL_ESIMD_FUNCTION {
            constexpr int STEP = step;
            auto& h = STEP ? h1 : h0;
            Vnni w;
            f.template unpack<STEP>(w);
            const F16 s = f.template scale<STEP>(ib);
            F16 n;
            if constexpr (F::MINS) n = f.template minus_min<STEP>(ib);
            #pragma unroll
            for (int m = 0; m < MT; m += 8) {
                es::simd<float, 128> p = xmx::dpas<8, 8, float>(w, es::simd<hf, 128>(h.template select<128, 1>(m * 16)));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto y = acc.template select<16, 1>((BAND * MT + m + i) * 16);
                    y = esx::fma(s, F16(p.template select<16, 1>(i * 16)), F16(y));
                    if constexpr (F::MINS) y = esx::fma(n, F16((STEP ? sum1 : sum0).template replicate_w<16, 1>(m + i)), F16(y));
                }
            }
        });
    }
};

#ifdef B70_TEST_MT64
// Probe, in test builds only: 64 rows of x and one band of W per team. The sums alone take 64 registers, so x passes by in slices of 8 rows, one
// step after the other, and the sums go through SLM 16 rows at a time, in two buffers per team in turn.
template <uint32_t WType, int TEAMS>
struct DpasKernel64 {
    using F = Fmt<WType>;
    static constexpr int MT = 64, BANDS = TEAMS, WG = TEAMS * SPLIT, TILE = int(tile_dw(WType));
    static constexpr uint32_t PART = 16 * SPLIT * 64, SLM = TEAMS * 2 * PART;
    static_assert(WG <= 64 && SLM <= uint32_t(WG) * 2048);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), ib = id % SPLIT, team = id / SPLIT;
        const int band = int(it.get_group(0)) * BANDS + team, m0 = int(it.get_group(1)) * MT, nb = band < a.N / 16 ? a.K / 256 : 0;
        const uint32_t* const tiles = a.W + size_t(band) * size_t(a.K / 256) * TILE;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b < nb) prefetch_piece<TILE>(tiles + size_t(b) * TILE, ib);
        };
        #pragma unroll
        for (int b = 0; b < AHEAD; ++b) prefetch(b);
        es::simd<float, MT * 16> acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            prefetch(b + AHEAD);
            F f;
            f.read(tiles + size_t(b) * TILE, ib);
            each<2>([&](auto step) SYCL_ESIMD_FUNCTION {
                constexpr int STEP = step;
                Vnni w;
                f.template unpack<STEP>(w);
                const F16 s = f.template scale<STEP>(ib);
                F16 n;
                if constexpr (F::MINS) n = f.template minus_min<STEP>(ib);
                #pragma unroll
                for (int m = 0; m < MT; m += 8) {
                    const es::simd<hf, 128> h = to_hf<8>(load_x<8>(a.X, a.K, a.M, b * 256 + ib * 32 + STEP * 16, m0 + m));
                    es::simd<float, 128> p = xmx::dpas<8, 8, float>(w, h);
                    es::simd<float, 8> sum;
                    if constexpr (F::MINS) sum = sums<8>(h);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        auto y = acc.template select<16, 1>((m + i) * 16);
                        y = esx::fma(s, F16(p.template select<16, 1>(i * 16)), F16(y));
                        if constexpr (F::MINS) y = esx::fma(n, F16(sum.template replicate_w<16, 1>(i)), F16(y));
                    }
                }
            });
        }
        each<4>([&](auto part) SYCL_ESIMD_FUNCTION {
            constexpr int P = part;
            const uint32_t at = uint32_t(team * 2 + (P & 1)) * PART;
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                es::slm_block_store<float, 16>(at + uint32_t((i * SPLIT + ib) * 64), F16(acc.template select<16, 1>((P * 16 + i) * 16)));
            finish<16, SPLIT, 1, SPLIT>(a, at, band, m0 + P * 16, ib);
        });
    }
};
#endif

// ---------------------------------------------------------------------------------------------------------------------
// The bits of GemvMRKernel. Its lane l has column l of each of the 16 sub-blocks of 16 columns, in order. Thread t runs lanes 2 t and
// 2 t + 1, whose codes are two adjacent bytes of qs for the even sub-blocks and two more, 16 bytes on, for the odd ones: 4 halfwords of
// qs per block and row, and 2 of hmask.
//
// Weights. d * scale * q of both types and dmin * min of Q2_K have at most 20 significant bits and none is a denormal, so those products
// are exact, whichever way they are multiplied. Q2_K's difference of two of them is the only rounding. VC may contract it into a mad
// (-ffp-contract=off does not stop it): with exact products that rounds the same value once, and Inf, NaN and the sign of zero agree too.
// ---------------------------------------------------------------------------------------------------------------------
ESIMD_INLINE W32 words(U16 v) SYCL_ESIMD_FUNCTION { return v.bit_cast_view<uint16_t>(); }
template <int S>
ESIMD_INLINE W32 shift16(W32 v) SYCL_ESIMD_FUNCTION {   // left, or right if S < 0
    if constexpr (S > 0) v <<= uint16_t(S);
    else if constexpr (S < 0) v >>= uint16_t(-S);
    return v;
}
ESIMD_INLINE W32 and16(W32 v, uint16_t mask) SYCL_ESIMD_FUNCTION {
    constexpr es::bfn_t F = es::bfn_t::x & es::bfn_t::z;
    return es::bfn<F>(v, v, W32(mask));
}
// Halfword v (its low 16 bits) of two bytes, one per lane, to the low bytes of two 16-bit lanes. Their high bytes are garbage.
ESIMD_INLINE U16 byte_lanes(U16 v) SYCL_ESIMD_FUNCTION { return merge_bits(v, v << 8u, 0xffffu); }

template <uint32_t WType, int MT>
struct K23ExactKernel {
    static constexpr int BANDS = MT <= 8 ? 2 : 1, WG = BANDS * SPLIT, TILE = int(tile_dw(WType));
    static constexpr uint32_t BAND_BYTES = MT * 16 * 64, SLM = BANDS * BAND_BYTES;
    static constexpr bool Q3 = WType == GGML_Q3_K;
    static_assert(WG <= 64 && SLM <= 16 * 1024);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    // ESIMD flushes denormals by default and SIMT code does not. See EsimdFa2Attn128ExactKernel for why this is not fp_control<>.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), t = id % SPLIT, wb = id / SPLIT;
        const int band = int(it.get_group(0)) * BANDS + wb, m0 = int(it.get_group(1)) * MT, nb = a.K / 256;
        const uint32_t slm = uint32_t(wb) * BAND_BYTES;
        if (band < a.N / 16) {
            const uint32_t* const tiles = a.W + size_t(band) * size_t(nb) * TILE;
            auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
                if (b < nb) prefetch_piece<TILE>(tiles + size_t(b) * TILE, t);
            };
            #pragma unroll
            for (int b = 0; b < AHEAD; ++b) prefetch(b);
            es::simd<float, MT * 32> acc = 0.0f;   // [m][lane][16 rows]
            for (int b = 0; b < nb; ++b) {
                prefetch(b + AHEAD);
                block(tiles + size_t(b) * TILE, b * 256, m0, t, acc);
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                es::slm_block_store<float, 32>(slm + uint32_t((m * 16 + t * 2) * 64), es::simd<float, 32>(acc.template select<32, 1>(m * 32)));
        }
        finish<MT, 16, 1, SPLIT>(a, slm, band, m0, t);
    }
    ESIMD_INLINE void block(const uint32_t* tile, int k0, int m0, int t, es::simd<float, MT * 32>& acc) const SYCL_ESIMD_FUNCTION {
        // One message per row of x brings both columns of all 16 sub-blocks, for the block is 16 rows of 64 bytes. One message per
        // sub-block, for MT rows of x, was 2.7 times slower at M = 1, 1.5 at 4 and 1.7 at 16.
        es::simd<float, MT * 32> xs;   // [m][sub-block][lane]
        #pragma unroll
        for (int m = 0; m < MT; ++m) {   // a row past M reads row m0 again, and is not written
            const float* const x = a.X + size_t(m0 + m < a.M ? m0 + m : m0) * a.K + k0;
            xs.template select<32, 1>(m * 32) = load_x<16, 2>(x, 16, 16, t * 2, 0);
        }
        // Dword fields t / 2, + 4 for the odd sub-blocks, + 8 for sub-blocks 8 to 15.
        es::simd<uint32_t, 64> q;
        es::simd<uint32_t, 32> hb;
        es::simd<uint32_t, 64> sc;
        F16 d, dmin;
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION { q.template select<16, 1>(i * 16) = load<16>(tile + (i * 4 + (t >> 1)) * 16); });
        if constexpr (Q3) {
            each<2>([&](auto i) SYCL_ESIMD_FUNCTION { hb.template select<16, 1>(i * 16) = load<16>(tile + (16 + i * 4 + (t >> 1)) * 16); });
            sc.template select<32, 1>(0) = load<32>(tile + 384);
            sc.template select<16, 1>(32) = load<16>(tile + 416);
            d = to_f16(load<8>(tile + 432));
        } else {
            sc = load<64>(tile + 256);
            U16 dd = load<16>(tile + 320);
            d = F16(dd.template bit_cast_view<hf>().template select<16, 2>(0));
            dmin = F16(dd.template bit_cast_view<hf>().template select<16, 2>(1));
        }
        const uint32_t half = uint32_t(t & 1) * 16;
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION { q.template select<16, 1>(i * 16) = byte_lanes(U16(q.template select<16, 1>(i * 16)) >> half); });
        if constexpr (Q3)
            each<2>([&](auto i) SYCL_ESIMD_FUNCTION { hb.template select<16, 1>(i * 16) = byte_lanes(U16(hb.template select<16, 1>(i * 16)) >> half); });

        each<4>([&](auto four) SYCL_ESIMD_FUNCTION {
            constexpr int G = four;   // sub-blocks 4 G to 4 G + 3
            es::simd<float, 64> ds, ms;
            each<2>([&](auto odd) SYCL_ESIMD_FUNCTION {   // sub-blocks 4 G + E and 4 G + E + 2 in the two halfwords of a dword
                constexpr int E = odd;
                if constexpr (Q3) {
                    // Four low bits to bits 10-13, two high ones to 14 and 15.
                    constexpr int LO = 8 * E + 4 * (G / 2), HI = 8 * E + 2 * G;
                    constexpr es::bfn_t F = (es::bfn_t::x & es::bfn_t::z) | (es::bfn_t::y & ~es::bfn_t::z);
                    const W32 lo = shift16<10 - LO>(words(sc.template select<16, 1>((G & 1) * 16)));
                    const W32 hi = shift16<14 - HI>(words(sc.template select<16, 1>(32)));
                    W32 v = shift16<-10>(es::bfn<F>(lo, hi, W32(uint16_t(0x3c00))));
                    v -= uint16_t(32);
                    es::simd<int16_t, 32> s = v.template bit_cast_view<int16_t>();
                    ds.template select<16, 1>(E * 16) = d * F16(s.template select<16, 2>(0));
                    ds.template select<16, 1>(E * 16 + 32) = d * F16(s.template select<16, 2>(1));
                } else {
                    const W32 v = words(sc.template select<16, 1>(G * 16));
                    W32 s = and16(shift16<-8 * E>(v), 15), n = and16(shift16<-8 * E - 4>(v), 15);
                    ds.template select<16, 1>(E * 16) = d * F16(s.template select<16, 2>(0));
                    ds.template select<16, 1>(E * 16 + 32) = d * F16(s.template select<16, 2>(1));
                    ms.template select<16, 1>(E * 16) = dmin * F16(n.template select<16, 2>(0));
                    ms.template select<16, 1>(E * 16 + 32) = dmin * F16(n.template select<16, 2>(1));
                }
            });
            each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
                constexpr int I = i, SUB = 4 * G + I, GROUP = SUB / 2, E = SUB & 1;
                const W32 qv = words(q.template select<16, 1>((GROUP / 4 * 2 + E) * 16));
                es::simd<int16_t, 32> code;
                if constexpr (Q3) {
                    // q to bits 13 and 14 and the complement of its hmask bit to the sign: q - (hbit ? 0 : 4) after the shift down.
                    constexpr es::bfn_t F = (es::bfn_t::x & es::bfn_t::z) | (~es::bfn_t::y & ~es::bfn_t::z);
                    const W32 hv = words(hb.template select<16, 1>(E * 16));
                    W32 v = es::bfn<F>(shift16<13 - 2 * (GROUP % 4)>(qv), shift16<15 - GROUP>(hv), W32(uint16_t(0x6000)));
                    code = v.template bit_cast_view<int16_t>();
                    code >>= int16_t(13);
                } else {
                    W32 v = and16(shift16<-2 * (GROUP % 4)>(qv), 3);
                    code = v.template bit_cast_view<int16_t>();
                }
                each<2>([&](auto lane) SYCL_ESIMD_FUNCTION {
                    constexpr int LANE = lane;
                    F16 w = F16(ds.template select<16, 1>(I * 16)) * F16(code.template select<16, 2>(LANE));
                    if constexpr (!Q3) w = w - F16(ms.template select<16, 1>(I * 16));
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const F16 x = xs.template replicate_w<16, 1>((m * 16 + SUB) * 2 + LANE);
                        auto y = acc.template select<16, 1>((m * 2 + LANE) * 16);
                        y = esx::fma(w, x, F16(y));
                    }
                });
            });
        });
    }
};
} // namespace dev

template <class Kernel, int MT>
inline void submit(sycl::queue& q, const dev::Geometry& a) {
    // Tiles of x vary fastest: all of them read a band of W while it is in the cache.
    const size_t bands = (size_t(a.N / 16) + Kernel::BANDS - 1) / Kernel::BANDS, tiles = (size_t(a.M) + MT - 1) / MT;
    prof_emit(q.parallel_for(sycl::nd_range<2>({bands, tiles * Kernel::WG}, {1, size_t(Kernel::WG)}), Kernel{a}));
}

inline bool valid_launch(const sycl::queue& q, uint32_t t, const void* w, const float* x, const float* y, int M, int N, int K) {
    return q.is_in_order() && can_dispatch(t, N, K, M) && w && x && y && !(reinterpret_cast<uintptr_t>(w) & 3u) &&
           !(reinterpret_cast<uintptr_t>(x) & 63u) && !(reinterpret_cast<uintptr_t>(y) & 15u);
}

template <class F>
inline bool with_type(uint32_t t, F f) {
    switch (t) {
        case GGML_Q3_K: f.template operator()<GGML_Q3_K>(); return true;
        case GGML_Q2_K: f.template operator()<GGML_Q2_K>(); return true;
        default:        return false;
    }
}

// The bits of GemvMRKernel, y = W x or y += W x. w holds permuted tiles. false: nothing was launched.
// Tiles of 16 rows of x only up to M = 16, where they save the second pass over the weights (1.07 to 1.24 times faster). Those of 8 are up
// to 1.3 times faster at M = 24, within 11% at 32, and 1.6 to 1.8 times faster at 188.
inline bool launch_exact_fp32(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y, int M, int N, int K,
                              bool add_to_y = false) {
    if (!valid_launch(q, type, w, x, y, M, N, K)) return false;
    const dev::Geometry a{reinterpret_cast<const uint32_t*>(w), x, y, M, N, K, add_to_y};
    return with_type(type, [&]<uint32_t T>() {
        if (M == 1) submit<dev::K23ExactKernel<T, 1>, 1>(q, a);
        else if (M <= 4) submit<dev::K23ExactKernel<T, 4>, 4>(q, a);
        else if (M <= 8 || M > 16) submit<dev::K23ExactKernel<T, 8>, 8>(q, a);
        else submit<dev::K23ExactKernel<T, 16>, 16>(q, a);
    });
}

// LOSSY from M = 2 on, y = W x or y += W x. w holds permuted tiles. One pass over the weights per tile of 8, 16
// or 32 rows of x. One row goes to the exact kernel. false: nothing was launched.
inline bool launch_fast_dpas(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y, int M, int N, int K,
                             bool add_to_y = false) {
    if (M == 1) return launch_exact_fp32(q, type, w, x, y, M, N, K, add_to_y);
    if (!valid_launch(q, type, w, x, y, M, N, K)) return false;
    const dev::Geometry a{reinterpret_cast<const uint32_t*>(w), x, y, M, N, K, add_to_y};
    const bool wide = wide_dpas(M);
    return with_type(type, [&]<uint32_t T>() {
        if (M <= 8) submit<dev::DpasKernel<T, 8, 1>, 8>(q, a);
        else if (!wide) submit<dev::DpasKernel<T, 16, 1>, 16>(q, a);
        else submit<dev::DpasKernel<T, wide_rows(T), 2>, wide_rows(T)>(q, a);
    });
}

#elif !defined(B70_SHARED_HOST_ONLY)   // Xe-LPG builds have no kernels: can_dispatch() is false and matrices stay raw.

inline bool permute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool unpermute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool launch_exact_fp32(sycl::queue&, uint32_t, const uint8_t*, const float*, float*, int, int, int, bool = false) { return false; }
inline bool launch_fast_dpas(sycl::queue&, uint32_t, const uint8_t*, const float*, float*, int, int, int, bool = false) { return false; }

#endif

} // namespace b70::muse::k23fast
