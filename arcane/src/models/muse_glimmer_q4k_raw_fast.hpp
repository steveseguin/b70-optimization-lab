#pragma once
// Wave-2AM: dense GEMMs for the raw Q4_K matrices of Muse Glimmer 1.5, y[M, N] = W[N, K] x[M, K]. Of GSQ-RCO-IQ3_XXS these are the four whose
// scales are not uniform, which the VNNI path does not take.
//
// Tiles. permute_matrix_*() reorders the halfwords of a GGUF matrix in place into tiles of 16 rows x 256 columns, one band of 16 rows after
// another, as in muse_glimmer_k23_fast.hpp. It is a bijection: no extra weight memory, and unpermute_matrix_*() returns the GGUF bytes.
// Both launches read the same tiles, so a mode switch costs nothing. Nothing else reads them: never hand permuted weights to launch_gemm.
//
//   launch_exact_fp32  the bits of GemvMRKernel<GGML_Q4_K> (xe2_gemv.hpp), which launch_gemm runs up to M = 7, and up to any M in verify mode:
//                      16 chains over K, one per subgroup lane, then the 8-4-2-1 tree of reduce_over_group. FP32 activations, FP32 fma,
//                      denormals kept, no DPAS. Every output is sum + 0.0f, or y + (sum + 0.0f) with add_to_y, and so are GemvMRKernel's.
//                      NaN payloads are not promised. From M = 8 on launch_gemm runs XMX kernels outside verify mode, which have other bits.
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
// Not muse_glimmer_k23_fast.hpp, whose helpers these are: its inline launches put all of its kernels into every translation unit.
#include "device.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::muse::q4kraw {

// Both default OFF until the live ABBA. Callers cache once per graph construction.
inline bool env_q4k_raw_fast_enabled() { return env_flag("B70_MUSE_Q4K_RAW_FAST", false); }
inline bool env_q4k_raw_dpas_enabled() { return env_q4k_raw_fast_enabled() && env_flag("B70_MUSE_Q4K_RAW_DPAS", false); }

// From 25 rows of x on launch_fast_dpas runs work-groups of two teams. B70_MUSE_IQ_DPAS_MT16=1 goes back to those of one team and 16 rows; the
// bits of y are the same.
inline bool wide_dpas(int M) { return M >= 25 && !env_flag("B70_MUSE_IQ_DPAS_MT16", false); }

inline constexpr bool supported_type(uint32_t t) { return t == GGML_Q4_K; }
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
// Tile layout: dwords [d][row].
//   dw 0-31 qs, 32-34 scales, 35 d and dmin                       GGUF: d, dmin, scales[12], qs[128]
// Column i has the low (i / 32 even) or high nibble of byte i / 64 * 32 + i % 32 of qs. Sub-block j of 32 columns has 6 bits of scale and 6
// of min: j < 4 in the low bits of bytes j and j + 4 of scales; j >= 4 the low 4 in the nibbles of byte j + 4, the high 2 on top of bytes
// j - 4 and j.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t block_hw(uint32_t t) { return t == GGML_Q4_K ? 72 : 0; }
inline constexpr size_t tile_dw(uint32_t t) { return block_hw(t) * 8; }
// First halfword, within the block, of dword field d.
inline constexpr size_t raw_field(size_t d) { return d < 32 ? 8 + 2 * d : d < 35 ? 2 + 2 * (d - 32) : 0; }
struct RawPos { size_t row, field; };
// Where halfword i of a tile comes from.
inline constexpr RawPos raw_pos(size_t i) { return {(i % 32) / 2, raw_field(i / 32) + (i & 1)}; }
inline constexpr bool bijective(uint32_t t) {
    std::array<bool, 16 * 72> seen{};
    const size_t n = 16 * block_hw(t);
    for (size_t i = 0; i < n; ++i) {
        const RawPos p = raw_pos(i);
        if (p.row >= 16 || p.field >= block_hw(t) || seen[p.row * block_hw(t) + p.field]) return false;
        seen[p.row * block_hw(t) + p.field] = true;
    }
    return n > 0;
}
static_assert(bijective(GGML_Q4_K));
static_assert(tile_dw(GGML_Q4_K) == 576);

// Offset in the raw band, in halfwords, of halfword i of its first tile. Tile b adds b * block_hw.
inline std::vector<uint32_t> band_map(uint32_t t, int K) {
    const size_t row_hw = size_t(K / 256) * block_hw(t);
    std::vector<uint32_t> map(16 * block_hw(t));
    for (size_t i = 0; i < map.size(); ++i) {
        const RawPos p = raw_pos(i);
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
inline bool permute_matrix_gpu(sycl::queue& q, uint32_t t, void* data, int N, int K) { return convert_gpu<false>(q, t, data, N, K); }
inline bool unpermute_matrix_gpu(sycl::queue& q, uint32_t t, void* data, int N, int K) { return convert_gpu<true>(q, t, data, N, K); }

namespace dev {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;
using Vnni = es::simd<hf, 256>;
inline constexpr int TILE = int(tile_dw(GGML_Q4_K));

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
// One 256-byte piece of a tile. Threads 0 to 7 together fetch all 9 of them.
ESIMD_INLINE void prefetch_piece(const uint32_t* tile, int thread) SYCL_ESIMD_FUNCTION {
    constexpr es::properties P{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch<uint32_t, 64>(tile + thread * 64, P);
    if (thread == 0) es::prefetch<uint32_t, 64>(tile + 512, P);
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

// d and dmin, two FP16 per dword, times the 6-bit scale and min of a sub-block.
ESIMD_INLINE F16 times_d(U16 dd, U16 sc) SYCL_ESIMD_FUNCTION { return F16(dd.bit_cast_view<hf>().select<16, 2>(0)) * F16(sc); }
ESIMD_INLINE F16 minus_dmin(U16 dd, U16 mn) SYCL_ESIMD_FUNCTION { return -(F16(dd.bit_cast_view<hf>().select<16, 2>(1)) * F16(mn)); }

// ---------------------------------------------------------------------------------------------------------------------
// DPAS. Thread ib of a team has the 32 columns from 32 ib: sub-block ib, the low or the high nibbles of 32 bytes of qs.
// ---------------------------------------------------------------------------------------------------------------------
struct Block {
    es::simd<uint32_t, 128> c;   // [dword of 4 columns][row]: the codes in the low nibbles
    es::simd<uint32_t, 64> h;    // scales, d and dmin
    ESIMD_INLINE void read(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        c.select<64, 1>(0) = load<64>(t + (ib >> 1) * 128);
        c.select<64, 1>(64) = load<64>(t + (ib >> 1) * 128 + 64);
        h = load<64>(t + 512);
        c >>= uint32_t(4 * (ib & 1));
    }
    // The low 4 bits of sub-blocks 4 to 7 come from the third dword, all others from the first two.
    ESIMD_INLINE U16 bits6(U16 v, U16 low, int ib) SYCL_ESIMD_FUNCTION {
        const uint32_t s = 8 * (ib & 3);
        return and_bits(merge_bits(low >> s, v >> (s + (ib < 4 ? 0 : 2)), ib < 4 ? 0u : 15u), 63u);
    }
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION { return times_d(h.select<16, 1>(48), bits6(h.select<16, 1>(0), h.select<16, 1>(32), ib)); }
    ESIMD_INLINE F16 minus_min(int ib) SYCL_ESIMD_FUNCTION {
        return minus_dmin(h.select<16, 1>(48), bits6(h.select<16, 1>(16), U16(h.select<16, 1>(32)) >> 4u, ib));
    }
    // To VNNI pairs, columns 16 STEP to 16 STEP + 15. 0x4c00 with q from bit 6 on is the FP16 16 + q.
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i;
            const U16 v = c.select<16, 1>((STEP * 4 + I) * 16);
            each<2>([&](auto half) SYCL_ESIMD_FUNCTION {
                constexpr int H = half * 16;
                constexpr es::bfn_t F = (es::bfn_t::x & es::bfn_t::y) | es::bfn_t::z;
                U16 p = merge_bits(shift_left<6 - H>(v), shift_left<14 - H>(v), 0xffffu);
                p = es::bfn<F>(p, U16(0x03c003c0u), U16(0x4c004c00u));
                w.template select<32, 1>(I * 64 + H * 2) = es::simd<hf, 32>(p.template bit_cast_view<hf>()) + hf(-16.0f);
            });
        });
    }
};

// FP16 clamped to +-65504.
template <int R>
ESIMD_INLINE es::simd<hf, R * 16> to_hf(es::simd<float, R * 16> x) SYCL_ESIMD_FUNCTION {
    es::simd<hf, R * 16> h = x;   // +-Inf past 65504
    return es::min(es::max(h, es::simd<hf, R * 16>(hf(-65504.0f))), es::simd<hf, R * 16>(hf(65504.0f)));
}

// LOSSY. With tiles of up to 16 rows of x a team has two bands of W, and one load of x, which comes from L2, serves both. With 32 it has registers
// for one band only, whose weights are unpacked half as often. A second team has the next bands and finds x in L1.
// launch_fast_dpas has no use for tiles of 32 rows: with two teams they were up to 1.1 times slower than those of 16, with one up to 1.5 times.
// The sum of the 32 x that the min needs is a DPAS with weights of 1: cheaper than adding them up, and its 16 equal columns are what fma wants.
template <int MT, int TEAMS>
struct Q4kDpasKernel {
    static constexpr int TEAM_BANDS = MT <= 16 ? 2 : 1, BANDS = TEAMS * TEAM_BANDS, WG = TEAMS * SPLIT;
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
            prefetch_piece(tiles + size_t(b) * TILE, ib);
            if (both) prefetch_piece(tiles + band_dw + size_t(b) * TILE, ib);
        };
        #pragma unroll
        for (int b = 0; b < AHEAD; ++b) prefetch(b);
        es::simd<float, TEAM_BANDS * MT * 16> acc = 0.0f;
        const Vnni ones = hf(1.0f);
        for (int b = 0; b < nb; ++b) {
            const uint32_t* const tile = tiles + size_t(b) * TILE;
            prefetch(b + AHEAD);
            es::simd<hf, MT * 16> h0, h1;
            Block f0, f1;
            if constexpr (MT <= 16) {
                es::simd<float, MT * 16> x0 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32, m0);
                es::simd<float, MT * 16> x1 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0);
                f0.read(tile, ib);
                if (both) f1.read(tile + band_dw, ib);
                h0 = to_hf<MT>(x0), h1 = to_hf<MT>(x1);
            } else {   // 32 rows of both halves as FP32 would take 64 registers
                f0.read(tile, ib);
                each<MT / 16>([&](auto i) SYCL_ESIMD_FUNCTION {
                    constexpr int R = i * 16;
                    es::simd<float, 256> x0 = load_x<16>(a.X, a.K, a.M, b * 256 + ib * 32, m0 + R);
                    es::simd<float, 256> x1 = load_x<16>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0 + R);
                    h0.template select<256, 1>(R * 16) = to_hf<16>(x0);
                    h1.template select<256, 1>(R * 16) = to_hf<16>(x1);
                });
            }
            es::simd<float, MT> sum;
            if constexpr (TEAM_BANDS == 2)
                each<MT / 8>([&](auto i) SYCL_ESIMD_FUNCTION {
                    constexpr int M8 = i * 8;
                    es::simd<float, 128> s = pair(ones, ones, h0, h1, M8);
                    sum.template select<8, 1>(M8) = s.template select<8, 16>(0);
                });
            multiply<0>(f0, ib, h0, h1, ones, sum, acc);
            if constexpr (TEAM_BANDS == 2) if (both) multiply<1>(f1, ib, h0, h1, ones, sum, acc);
        }
        const uint32_t slm = uint32_t(team) * TEAM_BYTES;
        #pragma unroll
        for (int i = 0; i < TEAM_BANDS * MT; ++i)
            es::slm_block_store<float, 16>(slm + uint32_t((i * SPLIT + ib) * 64), F16(acc.template select<16, 1>(i * 16)));
        finish<MT, SPLIT, TEAM_BANDS, SPLIT>(a, slm, band, m0, ib);
    }
    // Rows m to m + 7 of x times the 32 columns: [m][16 rows of W].
    ESIMD_INLINE static es::simd<float, 128> pair(const Vnni& w0, const Vnni& w1, es::simd<hf, MT * 16>& h0, es::simd<hf, MT * 16>& h1,
                                                  int m) SYCL_ESIMD_FUNCTION {
        es::simd<float, 128> p = xmx::dpas<8, 8, float>(w0, es::simd<hf, 128>(h0.template select<128, 1>(m * 16)));
        return xmx::dpas<8, 8, float>(p, w1, es::simd<hf, 128>(h1.template select<128, 1>(m * 16)));
    }
    template <int BAND>
    ESIMD_INLINE static void multiply(Block& f, int ib, es::simd<hf, MT * 16>& h0, es::simd<hf, MT * 16>& h1, const Vnni& ones,
                                      es::simd<float, MT>& sum, es::simd<float, TEAM_BANDS * MT * 16>& acc) SYCL_ESIMD_FUNCTION {
        Vnni w0, w1;
        f.template unpack<0>(w0);
        f.template unpack<1>(w1);
        const F16 s = f.scale(ib), n = f.minus_min(ib);
        #pragma unroll
        for (int m = 0; m < MT; m += 8) {
            es::simd<float, 128> p = pair(w0, w1, h0, h1, m);
            es::simd<float, 128> o;
            if constexpr (TEAM_BANDS == 1) o = pair(ones, ones, h0, h1, m);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                auto y = acc.template select<16, 1>((BAND * MT + m + i) * 16);
                y = esx::fma(s, F16(p.template select<16, 1>(i * 16)), F16(y));
                if constexpr (TEAM_BANDS == 1) y = esx::fma(n, F16(o.template select<16, 1>(i * 16)), F16(y));
                else y = esx::fma(n, F16(sum.template replicate_w<16, 1>(m + i)), F16(y));
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The bits of GemvMRKernel<GGML_Q4_K>. Its lane l has columns 4 (l % 8) to 4 (l % 8) + 3 of sub-blocks 2 g, 2 g + 1, 2 g + 4 and 2 g + 5 of
// every block, g = l / 8, and for each of them, in that order,
//   acc = fma(-dmin * min, x0 + x1 + x2 + x3, fma(d * scale, fma(q3, x3, fma(q2, x2, fma(q1, x1, q0 * x0))), acc))
// where the first product and the plain sums are rounded, from the left. d * scale and dmin * min have at most 17 significant bits and are
// exact. No sum of products is left for VC to contract. Thread t runs lanes 2 t and 2 t + 1, dwords 2 t, 2 t + 1 and 16 more of qs.
// ---------------------------------------------------------------------------------------------------------------------
template <int MT>
struct Q4kExactKernel {
    static constexpr int BANDS = MT <= 8 ? 2 : 1, WG = BANDS * SPLIT;
    static constexpr uint32_t BAND_BYTES = MT * 16 * 64, SLM = BANDS * BAND_BYTES;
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
                if (b < nb) prefetch_piece(tiles + size_t(b) * TILE, t);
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
        const int g = t >> 2, c = (t & 3) * 8;
        const uint32_t shift = uint32_t(g) * 16;
        es::simd<uint32_t, 64> hd = load<64>(tile + 512);
        const U16 s0 = U16(hd.template select<16, 1>(0)) >> shift, s1 = U16(hd.template select<16, 1>(16)) >> shift,
                  s2 = U16(hd.template select<16, 1>(32)) >> shift, dd = hd.template select<16, 1>(48);
        es::simd<uint32_t, 64> q;   // [half][lane][row], the bytes of 4 columns each, those of two sub-blocks in the two nibbles
        each<2>([&](auto h) SYCL_ESIMD_FUNCTION { q.template select<32, 1>(h * 32) = load<32>(tile + (h * 16 + t * 2) * 16); });
        each<2>([&](auto half) SYCL_ESIMD_FUNCTION {
            constexpr int H = half;
            es::simd<float, MT * 16> xs;   // [sub-block][m][lane][4]
            const int sub = H * 4 + g * 2;
            if constexpr (MT == 1) xs = load_x<2, 8>(a.X + size_t(m0) * a.K + k0, 32, 8, c, sub);   // the block as 8 rows of 32
            else {
                xs.template select<MT * 8, 1>(0) = load_x<MT, 8>(a.X, a.K, a.M, k0 + sub * 32 + c, m0);
                xs.template select<MT * 8, 1>(MT * 8) = load_x<MT, 8>(a.X, a.K, a.M, k0 + sub * 32 + 32 + c, m0);
            }
            es::simd<float, MT * 4> sums = xs.template select<MT * 4, 4>(0) + xs.template select<MT * 4, 4>(1);   // [sub-block][m][lane]
            sums += xs.template select<MT * 4, 4>(2);
            sums += xs.template select<MT * 4, 4>(3);
            each<2>([&](auto part) SYCL_ESIMD_FUNCTION {
                constexpr int P = part, S = 8 * P;
                U16 sc, mn;
                if constexpr (H == 0) sc = s0 >> uint32_t(S), mn = s1 >> uint32_t(S);
                else sc = merge_bits(s2 >> uint32_t(S), s0 >> uint32_t(S + 2), 15u), mn = merge_bits(s2 >> uint32_t(S + 4), s1 >> uint32_t(S + 2), 15u);
                const F16 ds = times_d(dd, and_bits(sc, 63u)), dm = minus_dmin(dd, and_bits(mn, 63u));
                each<2>([&](auto lane) SYCL_ESIMD_FUNCTION {
                    constexpr int L = lane;
                    es::simd<float, 64> w;   // [column][row]
                    each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
                        w.template select<16, 1>(i * 16) = F16(and_bits(U16(q.template select<16, 1>(H * 32 + L * 16)) >> uint32_t(i * 8 + P * 4), 15u));
                    });
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const int at = (P * MT + m) * 8 + L * 4;
                        F16 s = F16(w.template select<16, 1>(0)) * F16(xs.template replicate_w<16, 1>(at));
                        #pragma unroll
                        for (int i = 1; i < 4; ++i) s = esx::fma(F16(w.template select<16, 1>(i * 16)), F16(xs.template replicate_w<16, 1>(at + i)), s);
                        auto y = acc.template select<16, 1>((m * 2 + L) * 16);
                        y = esx::fma(ds, s, F16(y));
                        y = esx::fma(dm, F16(sums.template replicate_w<16, 1>((P * MT + m) * 2 + L)), F16(y));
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

// The bits of GemvMRKernel<GGML_Q4_K>, y = W x or y += W x. w holds permuted tiles. false: nothing was launched.
inline bool launch_exact_fp32(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y, int M, int N, int K,
                              bool add_to_y = false) {
    if (!valid_launch(q, type, w, x, y, M, N, K)) return false;
    const dev::Geometry a{reinterpret_cast<const uint32_t*>(w), x, y, M, N, K, add_to_y};
    if (M == 1) submit<dev::Q4kExactKernel<1>, 1>(q, a);
    else if (M <= 4) submit<dev::Q4kExactKernel<4>, 4>(q, a);
    else if (M <= 8) submit<dev::Q4kExactKernel<8>, 8>(q, a);
    else submit<dev::Q4kExactKernel<16>, 16>(q, a);
    return true;
}

// LOSSY from M = 2 on, y = W x or y += W x. w holds permuted tiles. One row goes to the exact kernel. false: nothing was launched.
inline bool launch_fast_dpas(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y, int M, int N, int K,
                             bool add_to_y = false) {
    if (M == 1) return launch_exact_fp32(q, type, w, x, y, M, N, K, add_to_y);
    if (!valid_launch(q, type, w, x, y, M, N, K)) return false;
    const dev::Geometry a{reinterpret_cast<const uint32_t*>(w), x, y, M, N, K, add_to_y};
    if (M <= 8) submit<dev::Q4kDpasKernel<8, 1>, 8>(q, a);
    else if (!wide_dpas(M)) submit<dev::Q4kDpasKernel<16, 1>, 16>(q, a);
    else submit<dev::Q4kDpasKernel<16, 2>, 16>(q, a);
    return true;
}

#elif !defined(B70_SHARED_HOST_ONLY)   // Xe-LPG builds have no kernels: can_dispatch() is false and matrices stay raw.

inline bool permute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool unpermute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool launch_exact_fp32(sycl::queue&, uint32_t, const uint8_t*, const float*, float*, int, int, int, bool = false) { return false; }
inline bool launch_fast_dpas(sycl::queue&, uint32_t, const uint8_t*, const float*, float*, int, int, int, bool = false) { return false; }

#endif

} // namespace b70::muse::q4kraw
