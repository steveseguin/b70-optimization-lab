#pragma once
// Wave-2AJ, 2AK: dense GEMMs for the I-quants of Muse Glimmer 1.5 GSQ-RCO-IQ3_XXS, y[M, N] = W[N, K] x[M, K]: IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S,
// IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, and Q2_0.
//
// Tiles. permute_matrix_*() reorders the halfwords of a GGUF matrix in place into tiles of 16 rows x 256 columns, one band of 16 rows after
// another. It is a bijection: no extra weight memory, and unpermute_matrix_*() returns the GGUF bytes. IQ4_XS and Q2_0 are laid out below,
// the others as in xe2_iq3_moe_dpas_m8.hpp and xe2_iq12_moe_dpas_m8.hpp. Both launches read the same tiles, so a mode switch costs
// nothing. Nothing else reads them: never hand permuted weights to launch_gemm.
//
//   launch_exact_fp32  the roundings of iquant_detail::GemmKernel (Q2_0: Q20GemmKernel): 16 chains over K, one per subgroup lane, then the
//                      8-4-2-1 tree of reduce_over_group. FP32 activations, FP32 fma, denormals kept, no DPAS. Every output gets + 0.0f,
//                      so a -0.0f of GemmKernel comes out as +0.0f and nothing else differs. NaN payloads are not promised.
//                      IQ4_XS is the exception, for launch_gemm does not run GemmKernel for it. It has the bits of
//                      launch_gemm_typed<GGML_IQ4_XS, 8> (xe2_gemv.hpp), the kernel of raw prefill, or with match_iq4xs_gemv those of
//                      GemvIq4xsMrKernel, the kernel of raw M = 1 and verify mode. The three differ in their chains and roundings.
//   launch_fast_dpas   LOSSY: activations rounded to FP16 (clamped to +-65504) and DPAS. Weights are exact. Never for Lossless.
//
// Grids are copied to SLM once per work-group (at most 16 KiB) as FP16 values. A core has 128 KiB of SLM and 64 threads, so a group of 8
// threads must not take more than 16 KiB if groups are to fill the core: where grid and partial sums together would, the sums take the
// place of the grid, after a barrier behind the loop over K. The grid of the IQ1 types would take 32 KiB as FP16 and has 16 KiB as int8;
// its values are -1, 0 and 1, so SLM gets 2 bits of each, 4 KiB. Q2_0 has no grid. x is read with 2D block loads whose surface ends at row M, so the rows of a tile past M read as
// zero and are not written. x must be 64-byte aligned, and y 16-byte aligned: es::block_store<float, 16> without an alignment property
// assumes an OWORD boundary.
#include "xe2_iquant_gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#endif

namespace b70::muse::iqfast {

// Wave-2AK: both default ON (verified 2.88x Plain LL / 2.57x DF2 LL / 3.86x DF2 Bal, 0-ULP, 0 faults on GSQ-RCO-IQ3_XXS;
// 0 B / iq_permuted=0 on Q5/Q4). Set B70_MUSE_IQ_FAST=0 or B70_MUSE_IQ_DPAS=0 to roll back.
// Callers cache once per graph construction.
inline bool env_iq_fast_enabled() {
    return env_flag("B70_MUSE_IQ_FAST", true);
}
inline bool env_iq_dpas_enabled() {
    return env_iq_fast_enabled() && env_flag("B70_MUSE_IQ_DPAS", true);
}
// From 25 rows of x on launch_fast_dpas runs work-groups of two teams. B70_MUSE_IQ_DPAS_MT16=1 goes back to those of one team and 16 rows; the
// bits of y are the same.
inline bool wide_dpas(int M) { return M >= 25 && !env_flag("B70_MUSE_IQ_DPAS_MT16", false); }
// Rows of x per tile there. Tiles of 32 are 1.1 to 1.3 times faster than those of 16 for IQ4_XS, and mostly slower for the others.
inline constexpr int wide_rows(uint32_t t) { return t == GGML_IQ4_XS ? 32 : 16; }

inline constexpr bool supported_type(uint32_t t) {
    return t == GGML_IQ3_S || t == GGML_IQ3_XXS || t == GGML_IQ2_S || t == GGML_IQ4_XS || t == GGML_IQ2_XS || t == GGML_IQ2_XXS ||
           t == GGML_Q2_0 || t == GGML_IQ1_M || t == GGML_IQ1_S;
}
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
//   IQ3_S    dw 0-15 qs (ib, step), 16-23 signs (ib), 24-25 qh (ib / 4), 26 scales; hw d
//   IQ3_XXS  dw 0-15 qs (ib, step), 16-23 scale and signs (ib);                     hw d
//   IQ2_S    dw 0-7 qs (ib), 8-15 signs (ib), 16-17 qh (ib / 4), 18-19 scales;      hw d
//   IQ4_XS   dw 0-31 qs (ib, 4 dwords), 32 low scale bits;                          hw d, high scale bits
//   IQ2_XS   dw 0-15 qs with signs (ib, step), 16-17 scales (ib / 4);               hw d
//   IQ2_XXS  dw 0-7 qs (ib), 8-15 scale and signs (ib);                             hw d
//   IQ1_M    dw 0-7 qs (ib), 8-11 qh (ib / 2), 12-13 scales and d (ib / 4)
//   IQ1_S    dw 0-7 qs (ib), 8-11 qh (ib / 2);                                      hw d
//   Q2_0     dw 0-15 codes (ib, step);                                              hw d of columns 0-63, 64-127, 128-191, 192-255
// ---------------------------------------------------------------------------------------------------------------------
// Halfwords of 256 columns of one row: a GGUF block, or four of Q2_0.
inline constexpr size_t block_hw(uint32_t t) { return iquant_detail::block_bytes(t) / 2 * (t == GGML_Q2_0 ? 4 : 1); }
inline constexpr size_t tile_dw(uint32_t t) { return block_hw(t) * 8; }
inline constexpr size_t dword_fields(uint32_t t) {
    switch (t) {
        case GGML_IQ3_S:   return 27;
        case GGML_IQ3_XXS: return 24;
        case GGML_IQ2_S:   return 20;
        case GGML_IQ2_XS:  return 18;
        case GGML_IQ2_XXS:
        case GGML_Q2_0:    return 16;
        case GGML_IQ1_M:   return 14;
        case GGML_IQ1_S:   return 12;
        default:           return 33;
    }
}
// First halfword, within the 256 columns, of dword field d.
inline constexpr size_t raw_field(uint32_t t, size_t d) {
    switch (t) {
        case GGML_IQ3_S:   return d < 16 ? 1 + 2 * d : d < 24 ? 37 + 2 * (d - 16) : d < 26 ? 33 + 2 * (d - 24) : 53;
        case GGML_IQ3_XXS:
        case GGML_IQ2_S:
        case GGML_IQ2_XS:
        case GGML_IQ1_S:   return 1 + 2 * d;
        case GGML_IQ2_XXS: return d < 8 ? 1 + 4 * d : 3 + 4 * (d - 8);
        case GGML_IQ1_M:   return 2 * d;
        case GGML_Q2_0:    return d / 4 * 9 + 1 + 2 * (d % 4);
        default:           return d < 32 ? 4 + 2 * d : 2;
    }
}
struct RawPos { size_t row, field; };
// Where halfword i of a tile comes from.
inline constexpr RawPos raw_pos(uint32_t t, size_t i) {
    const size_t dws = dword_fields(t) * 32;
    if (i < dws) return {(i % 32) / 2, raw_field(t, i / 32) + (i & 1)};
    return {(i - dws) % 16, (i - dws) / 16 * (t == GGML_Q2_0 ? 9 : 1)};
}
inline constexpr bool bijective(uint32_t t) {
    std::array<bool, 16 * 68> seen{};
    const size_t n = 16 * block_hw(t);
    for (size_t i = 0; i < n; ++i) {
        const RawPos p = raw_pos(t, i);
        if (p.row >= 16 || p.field >= block_hw(t) || seen[p.row * block_hw(t) + p.field]) return false;
        seen[p.row * block_hw(t) + p.field] = true;
    }
    return true;
}
static_assert(bijective(GGML_IQ3_S) && bijective(GGML_IQ3_XXS) && bijective(GGML_IQ2_S) && bijective(GGML_IQ4_XS));
static_assert(bijective(GGML_IQ2_XS) && bijective(GGML_IQ2_XXS) && bijective(GGML_Q2_0) && bijective(GGML_IQ1_M) && bijective(GGML_IQ1_S));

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

// Grids of FP16 values, 2 per dword, and of int8 values, 4 per dword (IQ1).
// Noncopyable handle bound to the SYCL context/device that allocated it.
// Call free_luts(q, l) (or let caller destroy after synchronizing the queue).
struct MuseIquantLuts {
    static constexpr size_t kIq3s = 1024, kIq3xxs = 512, kIq2s = 4096, kIq4xs = 256;   // dwords
    static constexpr size_t kIq2xs = 2048, kIq2xxs = 1024, kIq1s = 4096;
    static constexpr size_t kBytes = (kIq3s + kIq3xxs + kIq2s + kIq4xs + kIq2xs + kIq2xxs + kIq1s) * 4;   // 51 KiB
    uint32_t* base = nullptr;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    sycl::context ctx{};
    sycl::device dev{};
    bool bound = false;
#endif
    MuseIquantLuts() = default;
    MuseIquantLuts(const MuseIquantLuts&) = delete;
    MuseIquantLuts& operator=(const MuseIquantLuts&) = delete;
    MuseIquantLuts(MuseIquantLuts&& o) noexcept
        : base(std::exchange(o.base, nullptr))
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        , ctx(o.ctx), dev(o.dev), bound(std::exchange(o.bound, false))
#endif
    {}
    // Moves into an empty handle only. A handle that holds grids cannot free them here, for kernels may still read them and there is no
    // queue to wait for: both handles then stay as they are, o.base says so, and nothing is leaked. Call free_luts() on the target first.
    MuseIquantLuts& operator=(MuseIquantLuts&& o) noexcept {
        if (this != &o && !base) {
            base = std::exchange(o.base, nullptr);
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            ctx = o.ctx;
            dev = o.dev;
            bound = std::exchange(o.bound, false);
#endif
        }
        return *this;
    }
    const uint32_t* iq3s_hf() const { return base; }                        // [512][4 values]
    const uint32_t* iq3xxs_hf() const { return base + kIq3s; }              // [256][4]
    const uint32_t* iq2s_hf() const { return base + kIq3s + kIq3xxs; }      // [1024][8]
    const uint32_t* iq4xs_hf() const { return base + kIq3s + kIq3xxs + kIq2s; }   // [code of the 2nd value * 16 + code of the 1st][2]
    const uint32_t* iq2xs_hf() const { return iq4xs_hf() + kIq4xs; }        // [512][8]
    const uint32_t* iq2xxs_hf() const { return iq2xs_hf() + kIq2xs; }       // [256][8]
    const uint32_t* iq1s_i8() const { return iq2xxs_hf() + kIq2xxs; }       // [2048][8] int8, of IQ1_M and IQ1_S
    // nullptr for Q2_0, which has no grid. Its launches still ask for initialized grids, like all the others.
    const uint32_t* grid(uint32_t t) const {
        if (!base) return nullptr;
        switch (t) {
            case GGML_IQ3_S:   return iq3s_hf();
            case GGML_IQ3_XXS: return iq3xxs_hf();
            case GGML_IQ2_S:   return iq2s_hf();
            case GGML_IQ4_XS:  return iq4xs_hf();
            case GGML_IQ2_XS:  return iq2xs_hf();
            case GGML_IQ2_XXS: return iq2xxs_hf();
            case GGML_IQ1_M:
            case GGML_IQ1_S:   return iq1s_i8();
            default:           return nullptr;
        }
    }
};

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

inline void free_luts(sycl::queue& q, MuseIquantLuts& l) {
    if (!l.base) return;
    if (l.bound && (l.ctx != q.get_context() || l.dev != q.get_device())) {
        // Refuse mismatched cross-context free; caller must pass the owning queue.
        return;
    }
    try {
        q.wait();
    } catch (...) {
    }
    sycl::free(l.base, q);
    l.base = nullptr;
    l.bound = false;
}

// Allocates 51 KiB on the device, on the first call for l. A model without I-quants never calls it.
// Uses a local in-order init queue so caller's unrelated queued work is neither stalled nor re-thrown.
inline bool init_luts(sycl::queue& q, MuseIquantLuts& l) {
    if (l.base) {
        return !l.bound || (l.ctx == q.get_context() && l.dev == q.get_device());
    }
    std::vector<uint32_t> h;
    h.reserve(MuseIquantLuts::kBytes / 4);
    auto pair = [&](int a, int b) {
        h.push_back(uint32_t(sycl::bit_cast<uint16_t>(sycl::half(float(a)))) |
                    uint32_t(sycl::bit_cast<uint16_t>(sycl::half(float(b)))) << 16);
    };
    auto grid = [&](const auto& g, int values) {
        for (const auto v : g)
            for (int j = 0; j < values; j += 2) pair(int(v >> (8 * j) & 255u), int(v >> (8 * j + 8) & 255u));
    };
    grid(iquant_detail::iq3s_grid, 4);
    grid(iquant_detail::iq3xxs_grid, 4);
    grid(iquant_detail::iq2s_grid, 8);
    for (int i = 0; i < 256; ++i) pair(iquant_detail::kvalues_iq4nl[i & 15], iquant_detail::kvalues_iq4nl[i >> 4]);
    grid(iquant_detail::iq2xs_grid, 8);
    grid(iquant_detail::iq2xxs_grid, 8);
    for (const uint64_t v : iquant_detail::iq1s_grid) h.push_back(uint32_t(v)), h.push_back(uint32_t(v >> 32));
    if (h.size() * 4 != MuseIquantLuts::kBytes) return false;
    sycl::queue init_q(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    auto* p = sycl::malloc_device<uint32_t>(h.size(), init_q);
    if (!p) return false;
    try {
        init_q.memcpy(p, h.data(), MuseIquantLuts::kBytes);
        init_q.wait_and_throw();
    } catch (...) {
        try { init_q.wait(); } catch (...) {}
        sycl::free(p, init_q);
        throw;
    }
    l.base = p;
    l.ctx = q.get_context();
    l.dev = q.get_device();
    l.bound = true;
    return true;
}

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

// Through a scratch buffer of at most 64 MiB (or one band), freed on return.
// Requires 4-byte alignment (matching GEMM launchers) and an in-order queue.
// Returns false without modifying data on precondition/allocation failure.
// Note: if a device copy/kernel throws mid-loop, earlier bands may already be converted; caller must treat data as invalid.
template <bool Inverse>
inline bool convert_gpu(sycl::queue& q, uint32_t t, void* data, int N, int K) {
    if (!data || (reinterpret_cast<uintptr_t>(data) & 3u) || !valid_shape(t, N, K) || !q.is_in_order()) return false;
    const auto map = band_map(t, K);
    const size_t nb = size_t(K / 256), band = nb * map.size(), bands = size_t(N / 16);
    const size_t step = std::min(bands, std::max<size_t>(1, (size_t(32) << 20) / band));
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

// ---------------------------------------------------------------------------------------------------------------------
// Decoding. One ib is 32 columns of the 16 rows; its two steps are 16 columns each, as VNNI pairs of FP16 for DPAS.
// ---------------------------------------------------------------------------------------------------------------------
namespace dev {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;
using Vnni = es::simd<hf, 256>;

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
// One 256-byte piece of a tile. Threads 0 to 7 together fetch (nearly) all of it.
template <int DW>
ESIMD_INLINE void prefetch_piece(const uint32_t* tile, int thread) SYCL_ESIMD_FUNCTION {
    es::prefetch<uint32_t, 64>(tile + (thread == 7 ? DW - 64 : std::min(thread * 64, DW - 64)),
                               es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
}
inline constexpr int AHEAD = 3;   // tiles
// The IQ1 grid in SLM: 8 codes v + 2 of 2 bits per entry, in place of 8 int8 v.
inline constexpr bool packed_grid(uint32_t t) { return t == GGML_IQ1_M || t == GGML_IQ1_S; }
static_assert([] {
    for (const uint64_t v : iquant_detail::iq1s_grid)
        for (int j = 0; j < 64; j += 8)
            if ((((v >> j) + 1) & 255u) > 2) return false;
    return true;
}(), "the values of iq1s_grid are -1, 0 and 1");
ESIMD_INLINE es::simd<uint32_t, 16> pack_grid(es::simd<uint32_t, 64> g) SYCL_ESIMD_FUNCTION {
    g = (g & 0x03030303u) ^ 0x02020202u;
    g |= g >> 6u;                      // 2 codes in the low 4 bits of each halfword
    g = (g & 0xfu) | ((g >> 12u) & 0xf0u);
    es::simd<uint32_t, 32> e = g.select<32, 2>(0) | (g.select<32, 2>(1) << 8u);
    return e.select<16, 2>(0) | (e.select<16, 2>(1) << 16u);
}
// All threads of the group, together: copies the grid and waits for it.
template <int LUT_DW, int THREADS, bool PACK>
ESIMD_INLINE void grid_to_slm(const uint32_t* grid, int tid) SYCL_ESIMD_FUNCTION {
    if constexpr (LUT_DW > 0) {
        constexpr int per = LUT_DW / THREADS, step = per < 64 ? per : 64;
        static_assert(per * THREADS == LUT_DW && per % step == 0 && (!PACK || step == 64));
        #pragma unroll
        for (int i = 0; i < per; i += step) {
            const int at = tid * per + i;
            if constexpr (PACK) es::slm_block_store<uint32_t, 16>(uint32_t(at), pack_grid(load<64>(grid + at)));
            else es::slm_block_store<uint32_t, step>(uint32_t(at) * 4u, load<step>(grid + at));
        }
        es::barrier();
    }
}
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
// Two 16-bit lanes per row for a pair of values: s and s >> 1, so that bit J of them is the sign of values J and J + 1.
ESIMD_INLINE U16 sign_lanes(U16 s) SYCL_ESIMD_FUNCTION { return merge_bits(s, s << 15u, 0xffffu); }
template <int J>
ESIMD_INLINE es::simd<uint16_t, 32> negate(es::simd<uint16_t, 32> pairs, U16 lanes) SYCL_ESIMD_FUNCTION {
    constexpr es::bfn_t F = es::bfn_t::x ^ (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint16_t, 32> s = lanes.template bit_cast_view<uint16_t>();
    s <<= uint16_t(15 - J);
    return es::bfn<F>(pairs, s, es::simd<uint16_t, 32>(uint16_t(0x8000)));
}

// Eight dwords are 16 FP16.
ESIMD_INLINE F16 to_f16(es::simd<uint32_t, 8> v) SYCL_ESIMD_FUNCTION { return es::simd<hf, 16>(v.bit_cast_view<hf>()); }

template <uint32_t WType> struct Fmt;

// Four columns per grid entry, 16 signs per step.
template <class Ix>
ESIMD_INLINE void unpack_grid4(U16 sg, Vnni& w, Ix ix) SYCL_ESIMD_FUNCTION {
    auto u = w.template bit_cast_view<uint16_t>();
    const U16 lanes = sign_lanes(sg);
    each<4>([&](auto c) SYCL_ESIMD_FUNCTION {
        constexpr int C = c;
        es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32, 2>(ix.template operator()<C>());
        auto v = g.template bit_cast_view<uint16_t>();
        u.template select<32, 1>(C * 64) = negate<4 * C>(v.template select<32, 1>(0), lanes);
        u.template select<32, 1>(C * 64 + 32) = negate<4 * C + 2>(v.template select<32, 1>(32), lanes);
    });
}

// Eight columns per grid entry. ix<G>() is the offset of the entry of columns 8 G to 8 G + 7; signs in the low 16 bits of sg.
template <class Ix>
ESIMD_INLINE void unpack_grid8(U16 sg, Vnni& w, Ix ix) SYCL_ESIMD_FUNCTION {
    auto u = w.template bit_cast_view<uint16_t>();
    const U16 lanes = sign_lanes(sg);
    each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
        constexpr int G = i;
        es::simd<uint32_t, 64> g = es::slm_gather<uint32_t, 64, 4>(ix.template operator()<G>());
        auto v = g.template bit_cast_view<uint16_t>();
        each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
            constexpr int P = j;
            u.template select<32, 1>(G * 128 + P * 32) = negate<8 * G + 2 * P>(v.template select<32, 1>(P * 32), lanes);
        });
    });
}
// Eight codes c of 2 bits per row, in the low halfwords of v. Two 16-bit lanes per row: all of them, and all but the first.
ESIMD_INLINE U16 code_lanes(U16 v) SYCL_ESIMD_FUNCTION { return merge_bits(v, v << 14u, 0xffffu); }
// 4 + c + bias of columns 2 P and 2 P + 1: 0x4400 with c in bits 8 and 9 is the FP16 4 + c.
template <int P>
ESIMD_INLINE es::simd<hf, 32> code_values(U16 lanes, es::simd<hf, 32> bias) SYCL_ESIMD_FUNCTION {
    constexpr es::bfn_t F = (es::bfn_t::x & es::bfn_t::y) | es::bfn_t::z;
    es::simd<uint16_t, 32> c = lanes.bit_cast_view<uint16_t>();
    if constexpr (P < 2) c <<= uint16_t(8 - 4 * P);
    else if constexpr (P > 2) c >>= uint16_t(4 * P - 8);
    c = es::bfn<F>(c, es::simd<uint16_t, 32>(uint16_t(0x0300)), es::simd<uint16_t, 32>(uint16_t(0x4400)));
    return es::simd<hf, 32>(c.bit_cast_view<hf>()) + bias;
}
// Entries of pack_grid(), at offset ix<G>(). The weight is v + 0.125, or v - 0.125 where bit 31 of minus<G>() is set: exact in FP16.
template <class Ix, class Minus>
ESIMD_INLINE void unpack_codes8(Vnni& w, Ix ix, Minus minus) SYCL_ESIMD_FUNCTION {
    each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
        constexpr int G = i;
        const U16 lanes = code_lanes(U16(es::slm_gather<uint16_t, 16>(ix.template operator()<G>())));
        U16 m = minus.template operator()<G>();
        // c = v + 2, so the bias is -6 + 0.125 = 0xc5e0 or -6 - 0.125 = 0xc620 = 0xc5e0 ^ 0x03c0.
        constexpr es::bfn_t D = (es::bfn_t::x & es::bfn_t::y) ^ es::bfn_t::z;
        U16 bits = es::bfn<D>(U16(es::simd<int32_t, 16>(m.template bit_cast_view<int32_t>()) >> 31), U16(0x03c003c0u), U16(0xc5e0c5e0u));
        const es::simd<hf, 32> bias = bits.template bit_cast_view<hf>();
        each<4>([&](auto j) SYCL_ESIMD_FUNCTION { w.template select<32, 1>(G * 128 + j * 32) = code_values<j>(lanes, bias); });
    });
}
// Seven signs per byte. The 8th makes the number of minus signs even (ksign_calc).
ESIMD_INLINE U16 eighth_signs(U16 sg) SYCL_ESIMD_FUNCTION {
    U16 p = sg ^ (sg >> 4u);
    p ^= p >> 2u;
    p ^= p >> 1u;
    return merge_bits(p << 7u, sg, 0x80808080u);
}
// The low 28 bits are four groups of 7 signs. To one byte each.
ESIMD_INLINE U16 signs_7x4(U16 sv) SYCL_ESIMD_FUNCTION {
    U16 sg = merge_bits(sv, sv << 1u, 0x7fu);
    sg = merge_bits(sg, sv << 2u, 0x7fffu);
    return eighth_signs(and_bits(merge_bits(sg, sv << 3u, 0x7fffffu), 0x7f7f7f7fu));
}

template <> struct Fmt<GGML_IQ3_S> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq3s, TILE = int(tile_dw(GGML_IQ3_S));
    static constexpr bool TWO_SCALES = false;
    es::simd<uint32_t, 32> qh;
    U16 sc;
    F16 d;
    es::simd<uint32_t, 32> q;
    U16 sg, qh_ib;
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        qh = load<32>(t + 384);
        sc = load<16>(t + 416);
        d = to_f16(load<8>(t + 432));
    }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<32>(t + ib * 32);
        sg = load<16>(t + 256 + ib * 16);
        qh_ib = U16(qh.select<16, 1>((ib >> 2) * 16)) >> uint32_t(8 * (ib & 3));
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION {
        // Direct FP32 multiply matching visit_block<GGML_IQ3_S> (avoids Inf * 0 = NaN).
        return d * F16(1u + 2u * and_bits(sc >> uint32_t(4 * ib), 15u));
    }
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        U16 qs = q.select<16, 1>(STEP * 16);
        unpack_grid4(shift_left<-16 * STEP>(sg), w, [&]<int C>() SYCL_ESIMD_FUNCTION -> U16 {
            constexpr int B = 4 * STEP + C;   // the bit of qh_ib that is bit 8 of the index. The offset is index * 8
            return and_bits(merge_bits(shift_left<3 - 8 * C>(qs), shift_left<11 - B>(qh_ib), 0x7ffu), 0xff8u);
        });
    }
};

template <> struct Fmt<GGML_IQ3_XXS> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq3xxs, TILE = int(tile_dw(GGML_IQ3_XXS));
    static constexpr bool TWO_SCALES = false;
    F16 d;
    es::simd<uint32_t, 32> q;
    U16 sv, sg;
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        d = to_f16(load<8>(t + 384));
        d *= 0.5f;
    }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<32>(t + ib * 32);
        sv = load<16>(t + 256 + ib * 16);
        sg = signs_7x4(sv);
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION {
        // Direct FP32 multiply matching visit_block<GGML_IQ3_XXS> (d already *= 0.5f; avoids Inf * 0 = NaN).
        return d * (F16(sv >> 28u) + 0.5f);
    }
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        U16 qs = q.select<16, 1>(STEP * 16);
        unpack_grid4(shift_left<-16 * STEP>(sg), w, [&]<int C>() SYCL_ESIMD_FUNCTION -> U16 {
            return and_bits(shift_left<3 - 8 * C>(qs), 0x7f8u);
        });
    }
};

template <> struct Fmt<GGML_IQ2_S> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq2s, TILE = int(tile_dw(GGML_IQ2_S));
    static constexpr bool TWO_SCALES = true;
    es::simd<uint32_t, 32> qh, sc;
    F16 d;
    U16 q, sg, qh_ib, sc_ib;
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        qh = load<32>(t + 256);
        sc = load<32>(t + 288);
        d = to_f16(load<8>(t + 320));
        d *= 0.25f;
    }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<16>(t + ib * 16);
        sg = load<16>(t + 128 + ib * 16);
        qh_ib = U16(qh.select<16, 1>((ib >> 2) * 16)) >> uint32_t(8 * (ib & 3));
        sc_ib = U16(sc.select<16, 1>((ib >> 2) * 16)) >> uint32_t(8 * (ib & 3));
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION {
        // Direct FP32 multiply matching visit_block<GGML_IQ2_S> (d already *= 0.25f; avoids Inf * 0 = NaN).
        return d * (F16(and_bits(shift_left<-4 * STEP>(sc_ib), 15u)) + 0.5f);
    }
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        unpack_grid8(shift_left<-16 * STEP>(sg), w, [&]<int G>() SYCL_ESIMD_FUNCTION -> U16 {
            constexpr int L = 2 * STEP + G;
            return and_bits(merge_bits(shift_left<4 - 8 * L>(q), shift_left<12 - 2 * L>(qh_ib), 0xfffu), 0x3ff0u);   // index * 16
        });
    }
};

template <> struct Fmt<GGML_IQ2_XS> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq2xs, TILE = int(tile_dw(GGML_IQ2_XS));
    static constexpr bool TWO_SCALES = true;
    es::simd<uint32_t, 32> sc, q;
    F16 d;
    U16 sc_ib;
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        sc = load<32>(t + 256);
        d = to_f16(load<8>(t + 288));
        d *= 0.25f;
    }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<32>(t + ib * 32);
        sc_ib = U16(sc.select<16, 1>((ib >> 2) * 16)) >> uint32_t(8 * (ib & 3));
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION {
        // d * 0.25 is exact, and so is this: visit_block<GGML_IQ2_XS> has the same product, +-Inf included.
        return d * (F16(and_bits(shift_left<-4 * STEP>(sc_ib), 15u)) + 0.5f);
    }
    // A dword is two times 9 bits of index and 7 signs.
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        U16 qs = q.select<16, 1>(STEP * 16);
        const U16 sg = eighth_signs(and_bits(merge_bits(qs >> 9u, qs >> 17u, 0x7fu), 0x7f7fu));
        unpack_grid8(sg, w, [&]<int G>() SYCL_ESIMD_FUNCTION -> U16 { return and_bits(shift_left<4 - 16 * G>(qs), 0x1ff0u); });
    }
};

template <> struct Fmt<GGML_IQ2_XXS> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq2xxs, TILE = int(tile_dw(GGML_IQ2_XXS));
    static constexpr bool TWO_SCALES = false;
    F16 d;
    U16 q, sv, sg;
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        d = to_f16(load<8>(t + 256));
        d *= 0.25f;
    }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<16>(t + ib * 16);
        sv = load<16>(t + 128 + ib * 16);
        sg = signs_7x4(sv);
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return d * (F16(sv >> 28u) + 0.5f); }   // as for IQ2_XS
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        unpack_grid8(shift_left<-16 * STEP>(sg), w, [&]<int G>() SYCL_ESIMD_FUNCTION -> U16 {
            return and_bits(shift_left<4 - 8 * (2 * STEP + G)>(q), 0xff0u);
        });
    }
};

template <> struct Fmt<GGML_IQ1_M> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq1s, TILE = int(tile_dw(GGML_IQ1_M));
    static constexpr bool TWO_SCALES = true;
    es::simd<uint32_t, 32> sc;
    F16 d;
    U16 q, qh, sc_ib;
    // Four halfwords of scales, each with 4 bits of d on top.
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        sc = load<32>(t + 192);
        const U16 lo = sc.select<16, 1>(0), hi = sc.select<16, 1>(16);
        const U16 bits = ((lo >> 12u) & 0xfu) | ((lo >> 24u) & 0xf0u) | ((hi >> 4u) & 0xf00u) | ((hi >> 16u) & 0xf000u);
        es::simd<uint16_t, 16> d16 = bits;
        d = es::simd<hf, 16>(d16.bit_cast_view<hf>());
    }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<16>(t + ib * 16);
        qh = load<16>(t + 128 + (ib >> 1) * 16) >> uint32_t(16 * (ib & 1));
        sc_ib = U16(sc.select<16, 1>((ib >> 2) * 16)) >> uint32_t(16 * ((ib >> 1) & 1) + 6 * (ib & 1));
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return d * F16(1u + 2u * and_bits(shift_left<-3 * STEP>(sc_ib), 7u)); }
    // Each nibble of qh: 3 bits of index and the sign of the delta.
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        unpack_codes8(
            w,
            [&]<int G>() SYCL_ESIMD_FUNCTION -> U16 {
                constexpr int L = 2 * STEP + G;
                return and_bits(merge_bits(shift_left<1 - 8 * L>(q), shift_left<9 - 4 * L>(qh), 0x1ffu), 0xffeu);   // index * 2
            },
            [&]<int G>() SYCL_ESIMD_FUNCTION -> U16 { return shift_left<28 - 4 * (2 * STEP + G)>(qh); });
    }
};

template <> struct Fmt<GGML_IQ1_S> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq1s, TILE = int(tile_dw(GGML_IQ1_S));
    static constexpr bool TWO_SCALES = false;
    F16 d;
    U16 q, qh;
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION { d = to_f16(load<8>(t + 192)); }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<16>(t + ib * 16);
        qh = load<16>(t + 128 + (ib >> 1) * 16) >> uint32_t(16 * (ib & 1));
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return d * F16(1u + 2u * and_bits(qh >> 12u, 7u)); }
    // qh: 4 times 3 bits of index, 3 bits of scale and the sign of all deltas.
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        unpack_codes8(
            w,
            [&]<int G>() SYCL_ESIMD_FUNCTION -> U16 {
                constexpr int L = 2 * STEP + G;
                return and_bits(merge_bits(shift_left<1 - 8 * L>(q), shift_left<9 - 3 * L>(qh), 0x1ffu), 0xffeu);
            },
            [&]<int G>() SYCL_ESIMD_FUNCTION -> U16 { return qh << 16u; });
    }
};

// The weight is (code - 1) * d.
template <> struct Fmt<GGML_Q2_0> {
    static constexpr int LUT_DW = 0, TILE = int(tile_dw(GGML_Q2_0));
    static constexpr bool TWO_SCALES = false;
    es::simd<uint32_t, 32> q;
    F16 d;
    ESIMD_INLINE void block(const uint32_t*) SYCL_ESIMD_FUNCTION {}
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        q = load<32>(t + ib * 32);
        d = to_f16(load<8>(t + 256 + (ib >> 1) * 8));
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return d; }
    template <int P>
    ESIMD_INLINE static es::simd<hf, 32> values(U16 lanes) SYCL_ESIMD_FUNCTION { return code_values<P>(lanes, es::simd<hf, 32>(hf(-5.0f))); }
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        U16 v = q.select<16, 1>(STEP * 16);
        each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int H = i;
            const U16 lanes = code_lanes(shift_left<-16 * H>(v));
            each<4>([&](auto j) SYCL_ESIMD_FUNCTION { w.template select<32, 1>((H * 4 + j) * 32) = values<j>(lanes); });
        });
    }
};

template <> struct Fmt<GGML_IQ4_XS> {
    static constexpr int LUT_DW = MuseIquantLuts::kIq4xs, TILE = int(tile_dw(GGML_IQ4_XS));
    static constexpr bool TWO_SCALES = false;
    F16 d;
    U16 sl, sh;
    es::simd<uint32_t, 64> q;
    ESIMD_INLINE void block(const uint32_t* t) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 32> h = load<32>(t + 512);
        sl = h.select<16, 1>(0);
        d = to_f16(h.select<8, 1>(16));
        es::simd<uint32_t, 8> hi = h.select<8, 1>(24);
        sh = es::simd<uint16_t, 16>(hi.bit_cast_view<uint16_t>());
    }
    ESIMD_INLINE void iblock(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION { q = load<64>(t + ib * 64); }
    template <int STEP>
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION {
        const U16 ls = ((sl >> uint32_t(4 * ib)) & 15u) | (((sh >> uint32_t(2 * ib)) & 3u) << 4u);
        return d * F16(es::simd<int32_t, 16>(ls) - 32);
    }
    // Columns 0-15 are the low nibbles of the 16 bytes, 16-31 the high ones.
    template <int STEP>
    ESIMD_INLINE void unpack(Vnni& w) SYCL_ESIMD_FUNCTION {
        auto u = w.template bit_cast_view<uint32_t>();
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i;
            const U16 v = q.template select<16, 1>(I * 16);
            es::simd<uint32_t, 32> ix;   // (code of byte 0 + 16 * code of byte 1) * 4, then of bytes 2 and 3
            constexpr int H = 4 * STEP;
            ix.template select<16, 1>(0) = and_bits(merge_bits(shift_left<2 - H>(v), shift_left<-2 - H>(v), 0x3fu), 0x3fcu);
            ix.template select<16, 1>(16) = and_bits(merge_bits(shift_left<-14 - H>(v), shift_left<-18 - H>(v), 0x3fu), 0x3fcu);
            u.template select<32, 1>(I * 32) = es::slm_gather<uint32_t, 32>(ix);
        });
    }
};

// Rows m .. m+R-1 of x, columns k .. k+C-1. Rows from M on lie outside the surface and read as zero. One message: 128-byte loads of single
// rows made both kernels up to 1.4 times slower.
template <int R, int C = 16>
ESIMD_INLINE es::simd<float, R * C> load_x(const float* x, int K, int M, int k, int m) SYCL_ESIMD_FUNCTION {
    const unsigned pitch = unsigned(K) * 4u - 1u;
    return esx::lsc_load_2d<float, C, R, 1, false, false, esx::cache_hint::cached, esx::cache_hint::cached>(
        x, pitch, unsigned(M) - 1u, pitch, k, m);
}

// FP16 clamped to +-65504.
template <int R>
ESIMD_INLINE es::simd<hf, R * 16> to_hf(es::simd<float, R * 16> x) SYCL_ESIMD_FUNCTION {
    es::simd<hf, R * 16> h = x;   // +-Inf past 65504
    return es::min(es::max(h, es::simd<hf, R * 16>(hf(-65504.0f))), es::simd<hf, R * 16>(hf(65504.0f)));
}
// Whether partial sums must take the place of the grid for groups of WG threads to fill a core: 2 KiB of SLM per thread.
inline constexpr bool share_slm(uint32_t grid, uint32_t sums, int wg) { return grid > 0 && grid + sums > uint32_t(wg) * 2048u; }

// Work-groups are BANDS bands of 16 rows by SPLIT threads by one tile of MT rows of x.
struct Geometry {
    const uint32_t *W, *grid;
    const float* X;
    float* Y;
    int M, N, K;
};
inline constexpr int SPLIT = 8;

// Halves n vectors of 16 at a time: lane l with lane l + n / 2, down to one.
template <int L>
ESIMD_INLINE F16 fold(es::simd<float, L * 16> v) SYCL_ESIMD_FUNCTION {
    if constexpr (L == 1) return v;
    else return fold<L / 2>(es::simd<float, L * 8>(v.template select<L * 8, 1>(0) + v.template select<L * 8, 1>(L * 8)));
}

// The partial sums of BANDS bands wait in SLM as [band][m][lane][16 rows]. WG threads share the sums out among them.
template <int MT, int LANES, int BANDS, int WG, bool PLUS_ZERO = true>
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
        F16 sum = fold<LANES>(v);
        if constexpr (PLUS_ZERO) sum = sum + 0.0f;
        es::block_store<float, 16>(a.Y + size_t(m0 + m) * a.N + size_t(band + n) * 16, sum);
    }
}

// LOSSY. Thread ib of a team takes ib of every block. At 188 and 512 rows of x it is x from L2 that takes the time, not W. With tiles of up to
// 16 rows a team has two bands of W, and one load of x serves both. With 32 it has registers for one band only, and weights are unpacked half as
// often. A second team has the next bands and finds x in L1: without it tiles of 32 rows were up to 1.6 times slower than those of 16.
// The sums, and so the bits, depend neither on MT nor on TEAMS.
template <uint32_t WType, int MT, int TEAMS>
struct DpasKernel {
    using F = Fmt<WType>;
    static constexpr int TEAM_BANDS = MT <= 16 ? 2 : 1, BANDS = TEAMS * TEAM_BANDS, WG = TEAMS * SPLIT;
    static constexpr uint32_t GRID_BYTES = F::LUT_DW * (packed_grid(WType) ? 1 : 4), TEAM_BYTES = TEAM_BANDS * MT * SPLIT * 64;
    static constexpr bool SHARE = share_slm(GRID_BYTES, TEAMS * TEAM_BYTES, WG);
    static constexpr uint32_t SUMS = SHARE ? 0 : GRID_BYTES, SLM = SHARE ? std::max(GRID_BYTES, TEAMS * TEAM_BYTES) : GRID_BYTES + TEAMS * TEAM_BYTES;
    static_assert((MT == 8 || MT == 16 || MT == 32) && WG <= 64 && SLM <= uint32_t(WG) * 2048);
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
        const size_t band_dw = size_t(a.K / 256) * F::TILE;
        const uint32_t* const tiles = nb ? a.W + size_t(band) * band_dw : a.W;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b >= nb) return;
            prefetch_piece<F::TILE>(tiles + size_t(b) * F::TILE, ib);
            if (both) prefetch_piece<F::TILE>(tiles + band_dw + size_t(b) * F::TILE, ib);
        };
        #pragma unroll
        for (int b = 0; b < AHEAD; ++b) prefetch(b);
        grid_to_slm<F::LUT_DW, WG, packed_grid(WType)>(a.grid, id);
        es::simd<float, TEAM_BANDS * MT * 16> acc = 0.0f;
        F f0, f1;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* const tile = tiles + size_t(b) * F::TILE;
            prefetch(b + AHEAD);
            es::simd<hf, MT * 16> h0, h1;
            if constexpr (MT <= 16) {
                es::simd<float, MT * 16> x0 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32, m0);
                es::simd<float, MT * 16> x1 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0);
                f0.block(tile);
                f0.iblock(tile, ib);
                if (both) {
                    f1.block(tile + band_dw);
                    f1.iblock(tile + band_dw, ib);
                }
                h0 = to_hf<MT>(x0), h1 = to_hf<MT>(x1);
            } else {   // 32 rows of both halves as FP32 would take 64 registers
                f0.block(tile);
                f0.iblock(tile, ib);
                each<MT / 16>([&](auto i) SYCL_ESIMD_FUNCTION {
                    constexpr int R = i * 16;
                    es::simd<float, 256> x0 = load_x<16>(a.X, a.K, a.M, b * 256 + ib * 32, m0 + R);
                    es::simd<float, 256> x1 = load_x<16>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0 + R);
                    h0.template select<256, 1>(R * 16) = to_hf<16>(x0);
                    h1.template select<256, 1>(R * 16) = to_hf<16>(x1);
                });
            }
            multiply<0>(f0, ib, h0, h1, acc);
            if constexpr (TEAM_BANDS == 2) if (both) multiply<1>(f1, ib, h0, h1, acc);
        }
        if constexpr (SHARE) es::barrier();   // the last lookup in the grid is done
        const uint32_t slm = SUMS + uint32_t(team) * TEAM_BYTES;
        #pragma unroll
        for (int i = 0; i < TEAM_BANDS * MT; ++i)
            es::slm_block_store<float, 16>(slm + uint32_t((i * SPLIT + ib) * 64), F16(acc.template select<16, 1>(i * 16)));
        finish<MT, SPLIT, TEAM_BANDS, SPLIT>(a, slm, band, m0, ib);
    }
    template <int BAND>
    ESIMD_INLINE static void multiply(F& f, int ib, es::simd<hf, MT * 16>& h0, es::simd<hf, MT * 16>& h1,
                                      es::simd<float, TEAM_BANDS * MT * 16>& acc) SYCL_ESIMD_FUNCTION {
        Vnni w0, w1;
        f.template unpack<0>(w0);
        f.template unpack<1>(w1);
        const F16 s0 = f.template scale<0>(ib), s1 = f.template scale<1>(ib);
        auto add = [&](es::simd<float, 128> p, F16 s, int m) SYCL_ESIMD_FUNCTION {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                auto y = acc.template select<16, 1>((BAND * MT + m + i) * 16);
                y = esx::fma(s, F16(p.template select<16, 1>(i * 16)), F16(y));
            }
        };
        #pragma unroll
        for (int m = 0; m < MT; m += 8) {
            es::simd<float, 128> p = xmx::dpas<8, 8, float>(w0, es::simd<hf, 128>(h0.template select<128, 1>(m * 16)));
            if constexpr (F::TWO_SCALES) {
                add(p, s0, m);
                p = xmx::dpas<8, 8, float>(w1, es::simd<hf, 128>(h1.template select<128, 1>(m * 16)));
            } else {
                p = xmx::dpas<8, 8, float>(p, w1, es::simd<hf, 128>(h1.template select<128, 1>(m * 16)));
            }
            add(p, s1, m);
        }
    }
};

#ifdef B70_TEST_MT64
// Probe, in test builds only: 64 rows of x and one band of W per team. The sums alone take 64 registers, so x passes by in slices of 8 rows, one
// half-ib after the other, and the sums go through SLM 16 rows at a time, in two buffers per team in turn.
template <uint32_t WType, int TEAMS>
struct DpasKernel64 {
    using F = Fmt<WType>;
    static constexpr int MT = 64, BANDS = TEAMS, WG = TEAMS * SPLIT;
    static constexpr uint32_t GRID_BYTES = F::LUT_DW * (packed_grid(WType) ? 1 : 4), PART = 16 * SPLIT * 64, SLM = TEAMS * 2 * PART;
    static_assert(GRID_BYTES <= SLM && SLM <= uint32_t(WG) * 2048);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), ib = id % SPLIT, team = id / SPLIT;
        const int band = int(it.get_group(0)) * BANDS + team, m0 = int(it.get_group(1)) * MT, nb = band < a.N / 16 ? a.K / 256 : 0;
        const uint32_t* const tiles = a.W + size_t(band) * size_t(a.K / 256) * F::TILE;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b < nb) prefetch_piece<F::TILE>(tiles + size_t(b) * F::TILE, ib);
        };
        #pragma unroll
        for (int b = 0; b < AHEAD; ++b) prefetch(b);
        grid_to_slm<F::LUT_DW, WG, packed_grid(WType)>(a.grid, id);
        es::simd<float, MT * 16> acc = 0.0f;
        F f;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* const tile = tiles + size_t(b) * F::TILE;
            prefetch(b + AHEAD);
            f.block(tile);
            f.iblock(tile, ib);
            each<2>([&](auto step) SYCL_ESIMD_FUNCTION {
                constexpr int STEP = step;
                Vnni w;
                f.template unpack<STEP>(w);
                const F16 s = f.template scale<STEP>(ib);
                #pragma unroll
                for (int m = 0; m < MT; m += 8) {
                    const es::simd<hf, 128> h = to_hf<8>(load_x<8>(a.X, a.K, a.M, b * 256 + ib * 32 + STEP * 16, m0 + m));
                    es::simd<float, 128> p = xmx::dpas<8, 8, float>(w, h);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        auto y = acc.template select<16, 1>((m + i) * 16);
                        y = esx::fma(s, F16(p.template select<16, 1>(i * 16)), F16(y));
                    }
                }
            });
        }
        es::barrier();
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

// The bits of iquant_detail::GemmKernel, + 0.0f. Its lanes 2 ib and 2 ib + 1 stay within ib of every block, so thread ib runs those two
// chains over all of K, 16 rows of W at a time. Lane l of Q20GemmKernel has columns 4 l to 4 l + 3 of every 64 instead: see q20_tile().
// Weights are products of few-bit numbers and exact in FP32 however they are multiplied.
template <uint32_t WType, int MT>
struct ExactKernel {
    using F = Fmt<WType>;
    static constexpr int BANDS = MT <= 8 ? 2 : 1, WG = BANDS * SPLIT;
    static constexpr uint32_t GRID_BYTES = F::LUT_DW * (packed_grid(WType) ? 1 : 4), BAND_BYTES = MT * 16 * 64;
    static constexpr bool SHARE = share_slm(GRID_BYTES, BANDS * BAND_BYTES, WG);
    static constexpr uint32_t SUMS = SHARE ? 0 : GRID_BYTES, SLM = SHARE ? std::max(GRID_BYTES, BANDS * BAND_BYTES) : GRID_BYTES + BANDS * BAND_BYTES;
    static_assert(WG <= 64 && SLM <= uint32_t(WG) * 2048);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    // Position I of a lane's 16 columns in visit_block: the column, from 0 to 31, of its ib.
    static constexpr int column(int lane, int i) {
        if constexpr (WType == GGML_IQ4_XS) return lane * 8 + i / 2 + (i & 1) * 16;                  // 0 16 1 17 ...
        else if constexpr (WType == GGML_IQ3_S || WType == GGML_IQ3_XXS)
            return lane * 16 + (i & 8) + (i & 7) / 2 + (i & 1) * 4;                                  // 0 4 1 5 2 6 3 7 8 12 ...
        else return lane * 16 + i;                                                                   // 0 1 2 ...
    }
    // Thread ib has the 8 columns from 8 ib of each of the 4 blocks of a tile: half of the codes of one dword field per block.
    ESIMD_INLINE void q20_tile(const uint32_t* tile, int k0, int m0, int ib, es::simd<float, MT * 32>& acc) const SYCL_ESIMD_FUNCTION {
        es::simd<float, MT * 32> xs;
        es::simd<uint32_t, 64> q;
        each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
            xs.template select<MT * 8, 1>(j * MT * 8) = load_x<MT, 8>(a.X, a.K, a.M, k0 + j * 64 + ib * 8, m0);
            q.template select<16, 1>(j * 16) = load<16>(tile + (j * 4 + (ib >> 1)) * 16);
        });
        es::simd<uint32_t, 32> db = load<32>(tile + 256);
        each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
            constexpr int B = j;
            const F16 d = to_f16(db.template select<8, 1>(B * 8));
            const U16 lanes = code_lanes(U16(q.template select<16, 1>(B * 16)) >> uint32_t(16 * (ib & 1)));
            es::simd<hf, 128> v;
            each<4>([&](auto p) SYCL_ESIMD_FUNCTION { v.template select<32, 1>(p * 32) = F::template values<p>(lanes); });
            each<8>([&](auto i) SYCL_ESIMD_FUNCTION {
                constexpr int LANE = i & 1, C = LANE * 4 + i / 2;
                const F16 w = F16(v.template select<16, 2>((C / 2) * 32 + (C & 1))) * d;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const F16 x = xs.template replicate_w<16, 1>((B * MT + m) * 8 + C);
                    auto y = acc.template select<16, 1>((m * 2 + LANE) * 16);
                    y = esx::fma(w, x, F16(y));
                }
            });
        });
    }
    // ESIMD flushes denormals by default and SIMT code does not. See EsimdFa2Attn128ExactKernel for why this is not fp_control<>.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), ib = id % SPLIT, wb = id / SPLIT;
        const int band = int(it.get_group(0)) * BANDS + wb, m0 = int(it.get_group(1)) * MT, nb = a.K / 256;
        const bool live = band < a.N / 16;
        const uint32_t* const tiles = a.W + size_t(band) * size_t(nb) * F::TILE;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b < nb) prefetch_piece<F::TILE>(tiles + size_t(b) * F::TILE, ib);
        };
        if (live) {
            #pragma unroll
            for (int b = 0; b < AHEAD; ++b) prefetch(b);
        }
        grid_to_slm<F::LUT_DW, WG, packed_grid(WType)>(a.grid, id);
        const uint32_t slm = SUMS + uint32_t(wb) * BAND_BYTES;
        es::simd<float, MT * 32> acc = 0.0f;   // [m][lane][16 rows]
        if (live) {
            F f;
            for (int b = 0; b < nb; ++b) {
                const uint32_t* const tile = tiles + size_t(b) * F::TILE;
                prefetch(b + AHEAD);
                if constexpr (WType == GGML_Q2_0) {
                    q20_tile(tile, b * 256, m0, ib, acc);
                    continue;
                }
                es::simd<float, MT * 16> x0 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32, m0);
                es::simd<float, MT * 16> x1 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0);
                f.block(tile);
                f.iblock(tile, ib);
                Vnni w0, w1;
                f.template unpack<0>(w0);
                f.template unpack<1>(w1);
                const F16 s0 = f.template scale<0>(ib), s1 = f.template scale<1>(ib);
                each<32>([&](auto i) SYCL_ESIMD_FUNCTION {
                    constexpr int LANE = i & 1, C = column(LANE, i / 2), J = C & 15;
                    F16 w;
                    if constexpr (C < 16) w = s0 * F16(w0.template select<16, 2>((J / 2) * 32 + (J & 1)));
                    else w = s1 * F16(w1.template select<16, 2>((J / 2) * 32 + (J & 1)));
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        F16 x;
                        if constexpr (C < 16) x = x0.template replicate_w<16, 1>(m * 16 + J);
                        else x = x1.template replicate_w<16, 1>(m * 16 + J);
                        acc.template select<16, 1>((m * 2 + LANE) * 16) =
                            esx::fma(w, x, F16(acc.template select<16, 1>((m * 2 + LANE) * 16)));
                    }
                });
            }
        }
        if constexpr (SHARE) es::barrier();   // the last lookup in the grid is done
        if (live) {
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                es::slm_block_store<float, 32>(slm + uint32_t((m * 16 + ib * 2) * 64), es::simd<float, 32>(acc.template select<32, 1>(m * 32)));
        }
        finish<MT, 16, 1, SPLIT>(a, slm, band, m0, ib);
    }
};

// One FP32 product, rounded once. In vISA, for VC contracts a product and a sum into a mad even under -ffp-contract=off.
ESIMD_INLINE F16 mul_rounded(F16 a, F16 b) SYCL_ESIMD_FUNCTION {
#ifdef __SYCL_DEVICE_ONLY__
    F16 r;
    asm("mul (M1, 16) %0 %1 %2" : "=rw"(r.data_ref()) : "rw"(a.data()), "rw"(b.data()));
    return r;
#else
    return a * b;
#endif
}

// The bits of GemvIq4xsMrKernel (xe2_gemv.hpp) from the same tiles. Its lane 4 s + j has columns 4 j to 4 j + 3 (low nibbles) and 16 more on
// (high nibbles) of ib s, then of ib s + 4, of every block. Thread t runs lanes 2 t and 2 t + 1. Every product and every sum is rounded:
//   s += lo * x[i] + hi * x[i + 16] over i = 0 .. 3,  res += d * (ls - 32) * s over the two ibs,  acc += res over the blocks,  8-4-2-1 tree
// All of them start from +0.0f and add, so none is ever -0.0f: the + 0.0f that GemvIq4xsMrKernel adds for a missing bias changes nothing.
template <int MT>
struct Iq4xsExactGemvKernel {
    using F = Fmt<GGML_IQ4_XS>;
    static constexpr int BANDS = MT <= 4 ? 2 : 1, WG = BANDS * SPLIT;
    static constexpr uint32_t GRID_BYTES = F::LUT_DW * 4, BAND_BYTES = MT * 16 * 64, SLM = GRID_BYTES + BANDS * BAND_BYTES;
    static_assert((MT == 1 || MT == 4 || MT == 8) && WG <= 64 && SLM <= 16 * 1024);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    // Denormals are kept, as in ExactKernel.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), t = id % SPLIT, wb = id / SPLIT;
        const int band = int(it.get_group(0)) * BANDS + wb, m0 = int(it.get_group(1)) * MT, nb = a.K / 256;
        const bool live = band < a.N / 16;
        const uint32_t* const tiles = a.W + size_t(band) * size_t(nb) * F::TILE;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b < nb) prefetch_piece<F::TILE>(tiles + size_t(b) * F::TILE, t);
        };
        if (live) {
            #pragma unroll
            for (int b = 0; b < AHEAD; ++b) prefetch(b);
        }
        grid_to_slm<F::LUT_DW, WG, false>(a.grid, id);
        const uint32_t slm = GRID_BYTES + uint32_t(wb) * BAND_BYTES;
        if (live) {
            es::simd<float, MT * 32> acc = 0.0f;   // [m][lane][16 rows]
            for (int b = 0; b < nb; ++b) {
                prefetch(b + AHEAD);
                acc += block(tiles + size_t(b) * F::TILE, b * 256, m0, t);
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                es::slm_block_store<float, 32>(slm + uint32_t((m * 16 + t * 2) * 64), es::simd<float, 32>(acc.template select<32, 1>(m * 32)));
        }
        finish<MT, 16, 1, SPLIT, false>(a, slm, band, m0, t);
    }
    ESIMD_INLINE es::simd<float, MT * 32> block(const uint32_t* tile, int k0, int m0, int t) const SYCL_ESIMD_FUNCTION {
        F f;
        f.block(tile);
        const int half = (t & 1) * 8;
        es::simd<float, MT * 16> xl, xh;   // [pass][m][8 columns]
        es::simd<uint32_t, 64> q;          // [pass][lane][row], 4 bytes each
        each<2>([&](auto pass) SYCL_ESIMD_FUNCTION {
            constexpr int P = pass;
            const int k = k0 + (P * 4 + (t >> 1)) * 32;
            q.template select<32, 1>(P * 32) = load<32>(tile + (P * 16 + t * 2) * 16);
            if constexpr (MT == 1) {   // one message for the 32 columns of the ib is faster than two 2D loads of 8
                es::simd<uint32_t, 32> v = load<32>(reinterpret_cast<const uint32_t*>(a.X + size_t(m0) * a.K + k));
                auto x = v.template bit_cast_view<float>();
                xl.template select<8, 1>(P * 8) = x.template select<8, 1>(half);
                xh.template select<8, 1>(P * 8) = x.template select<8, 1>(half + 16);
            } else {
                xl.template select<MT * 8, 1>(P * MT * 8) = load_x<MT, 8>(a.X, a.K, a.M, k + half, m0);
                xh.template select<MT * 8, 1>(P * MT * 8) = load_x<MT, 8>(a.X, a.K, a.M, k + half + 16, m0);
            }
        });
        // All lookups go out before the arithmetic. The entry of a byte has the value of its low nibble, then that of the high one.
        es::simd<uint32_t, 256> g;   // [pass][byte][lane][row]
        each<8>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int P = i / 4, B = i & 3;
            es::simd<uint32_t, 32> ix;
            each<2>([&](auto l) SYCL_ESIMD_FUNCTION {
                ix.template select<16, 1>(l * 16) = and_bits(shift_left<2 - 8 * B>(U16(q.template select<16, 1>(P * 32 + l * 16))), 0x3fcu);
            });
            g.template select<32, 1>(i * 32) = es::slm_gather<uint32_t, 32>(ix);
        });
        auto v = g.template bit_cast_view<hf>();
        es::simd<float, MT * 32> res = 0.0f;
        each<2>([&](auto pass) SYCL_ESIMD_FUNCTION {
            constexpr int P = pass;
            es::simd<float, MT * 32> s = 0.0f;
            each<8>([&](auto i) SYCL_ESIMD_FUNCTION {
                constexpr int B = i / 2, LANE = i & 1, G = (P * 128 + B * 32 + LANE * 16) * 2;
                const F16 lo = es::simd<hf, 16>(v.template select<16, 2>(G)), hi = es::simd<hf, 16>(v.template select<16, 2>(G + 1));
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int c = (P * MT + m) * 8 + LANE * 4 + B;
                    const F16 p = mul_rounded(lo, xl.template replicate_w<16, 1>(c)) + mul_rounded(hi, xh.template replicate_w<16, 1>(c));
                    s.template select<16, 1>((m * 2 + LANE) * 16) += p;
                }
            });
            const F16 dl = f.template scale<0>(P * 4 + (t >> 1));
            #pragma unroll
            for (int j = 0; j < MT * 2; ++j)
                res.template select<16, 1>(j * 16) += mul_rounded(dl, F16(s.template select<16, 1>(j * 16)));
        });
        return res;
    }
};

// The bits of launch_gemm_typed<GGML_IQ4_XS, 8> (xe2_gemv.hpp) from the same tiles. Its lane l has columns l (low nibble) and l + 16 (high
// nibble) of every ib. Thread t runs lanes 2 t and 2 t + 1: acc = fma(d * (ls - 32), lo * x[l] + hi * x[l + 16], acc), where both products and
// their sum are rounded, over ib = 0 .. 7 of every block, then the 8-4-2-1 tree. A sum can be -0.0f here (an fma that underflows), and
// launch_gemm_typed adds 0.0f for a missing bias, which makes it +0.0f: hence PLUS_ZERO.
// The sums take the place of the grid in SLM, once all threads are done with it: 16 rows of x fit in 16 KiB.
template <int MT>
struct Iq4xsExactPrefillKernel {
    using F = Fmt<GGML_IQ4_XS>;
    static constexpr int BANDS = MT <= 8 ? 2 : 1, WG = BANDS * SPLIT;
    static constexpr uint32_t GRID_BYTES = F::LUT_DW * 4, BAND_BYTES = MT * 16 * 64, SLM = std::max(GRID_BYTES, BANDS * BAND_BYTES);
    static_assert((MT == 4 || MT == 8 || MT == 16) && WG <= 64 && SLM <= 16 * 1024);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    // Denormals are kept, as in ExactKernel.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(1)), t = id % SPLIT, wb = id / SPLIT;
        const int band = int(it.get_group(0)) * BANDS + wb, m0 = int(it.get_group(1)) * MT, nb = a.K / 256;
        const bool live = band < a.N / 16;
        const uint32_t* const tiles = a.W + size_t(band) * size_t(nb) * F::TILE;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b < nb) prefetch_piece<F::TILE>(tiles + size_t(b) * F::TILE, t);
        };
        if (live) {
            #pragma unroll
            for (int b = 0; b < AHEAD; ++b) prefetch(b);
        }
        grid_to_slm<F::LUT_DW, WG, false>(a.grid, id);
        es::simd<float, MT * 32> acc = 0.0f;   // [m][lane][16 rows]
        if (live)
            for (int b = 0; b < nb; ++b) {
                const uint32_t* const tile = tiles + size_t(b) * F::TILE;
                prefetch(b + AHEAD);
                F f;
                f.block(tile);
                half_block<0>(f, tile, b * 256, m0, t, acc);
                half_block<4>(f, tile, b * 256, m0, t, acc);
            }
        es::barrier();   // the last lookup in the grid is done
        const uint32_t slm = uint32_t(wb) * BAND_BYTES;
        if (live) {
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                es::slm_block_store<float, 32>(slm + uint32_t((m * 16 + t * 2) * 64), es::simd<float, 32>(acc.template select<32, 1>(m * 32)));
        }
        finish<MT, 16, 1, SPLIT>(a, slm, band, m0, t);
    }
    // ib = FIRST .. FIRST + 3. All loads and lookups go out before the arithmetic.
    template <int FIRST>
    ESIMD_INLINE void half_block(F& f, const uint32_t* tile, int k0, int m0, int t, es::simd<float, MT * 32>& acc) const SYCL_ESIMD_FUNCTION {
        es::simd<float, MT * 16> x;   // [ib][columns l, then l + 16][m][lane]
        es::simd<uint32_t, 64> q;     // [ib][row], 4 bytes each: those of lanes 4 (t / 2) to 4 (t / 2) + 3
        es::simd<uint32_t, 128> g;    // [ib][lane][row]: the value of the low nibble, then that of the high one
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i;
            const int k = k0 + (FIRST + I) * 32 + t * 2;
            q.template select<16, 1>(I * 16) = load<16>(tile + ((FIRST + I) * 4 + (t >> 1)) * 16);
            x.template select<MT * 2, 1>(I * MT * 4) = load_x<MT, 2>(a.X, a.K, a.M, k, m0);
            x.template select<MT * 2, 1>(I * MT * 4 + MT * 2) = load_x<MT, 2>(a.X, a.K, a.M, k + 16, m0);
        });
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i;
            const U16 v = U16(q.template select<16, 1>(I * 16)) >> uint32_t(16 * (t & 1));
            es::simd<uint32_t, 32> ix;
            ix.template select<16, 1>(0) = and_bits(v << 2u, 0x3fcu);
            ix.template select<16, 1>(16) = and_bits(v >> 6u, 0x3fcu);
            g.template select<32, 1>(I * 32) = es::slm_gather<uint32_t, 32>(ix);
        });
        auto h = g.template bit_cast_view<hf>();
        each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i;
            const F16 dl = f.template scale<0>(FIRST + I);
            each<2>([&](auto l) SYCL_ESIMD_FUNCTION {
                constexpr int LANE = l, G = (I * 32 + LANE * 16) * 2;
                const F16 lo = es::simd<hf, 16>(h.template select<16, 2>(G)), hi = es::simd<hf, 16>(h.template select<16, 2>(G + 1));
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int c = I * MT * 4 + m * 2 + LANE;
                    const F16 sum = mul_rounded(lo, x.template replicate_w<16, 1>(c)) + mul_rounded(hi, x.template replicate_w<16, 1>(c + MT * 2));
                    acc.template select<16, 1>((m * 2 + LANE) * 16) = esx::fma(dl, sum, F16(acc.template select<16, 1>((m * 2 + LANE) * 16)));
                }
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

inline bool valid_launch(const sycl::queue& q, const MuseIquantLuts& l, uint32_t t, const void* w, const float* x, const float* y, int M, int N, int K) {
    return q.is_in_order() && can_dispatch(t, N, K, M) && l.base &&
           (!l.bound || (l.ctx == q.get_context() && l.dev == q.get_device())) &&
           w && x && y && !(reinterpret_cast<uintptr_t>(w) & 3u) &&
           !(reinterpret_cast<uintptr_t>(x) & 63u) && !(reinterpret_cast<uintptr_t>(y) & 15u);
}

template <class F>
inline bool with_type(uint32_t t, F f) {
    switch (t) {
        case GGML_IQ3_S:   f.template operator()<GGML_IQ3_S>(); return true;
        case GGML_IQ3_XXS: f.template operator()<GGML_IQ3_XXS>(); return true;
        case GGML_IQ2_S:   f.template operator()<GGML_IQ2_S>(); return true;
        case GGML_IQ4_XS:  f.template operator()<GGML_IQ4_XS>(); return true;
        case GGML_IQ2_XS:  f.template operator()<GGML_IQ2_XS>(); return true;
        case GGML_IQ2_XXS: f.template operator()<GGML_IQ2_XXS>(); return true;
        case GGML_Q2_0:    f.template operator()<GGML_Q2_0>(); return true;
        case GGML_IQ1_M:   f.template operator()<GGML_IQ1_M>(); return true;
        case GGML_IQ1_S:   f.template operator()<GGML_IQ1_S>(); return true;
        default:           return false;
    }
}

// LOSSY from M = 2 on, y = W x. One pass over the weights per tile of 8, 16 or 32 rows of x. false: nothing was launched.
// One row goes to the exact kernel, which is the faster of the two there.
inline bool launch_fast_dpas(sycl::queue& q, const MuseIquantLuts& l, uint32_t t, const void* w_perm, const float* x, float* y,
                             int M, int N, int K) {
    if (!valid_launch(q, l, t, w_perm, x, y, M, N, K)) return false;
    const dev::Geometry a{static_cast<const uint32_t*>(w_perm), l.grid(t), x, y, M, N, K};
    const bool wide = wide_dpas(M);
    return with_type(t, [&]<uint32_t T>() {
        if (M == 1) submit<dev::ExactKernel<T, 1>, 1>(q, a);
        else if (M <= 8) submit<dev::DpasKernel<T, 8, 1>, 8>(q, a);
        else if (!wide) submit<dev::DpasKernel<T, 16, 1>, 16>(q, a);
        else submit<dev::DpasKernel<T, wide_rows(T), 2>, wide_rows(T)>(q, a);
    });
}

// The bits of iquant_detail::GemmKernel (Q2_0: Q20GemmKernel) + 0.0f, y = W x. One pass over the weights per 16 rows of x.
// IQ4_XS: the bits of launch_gemm_typed<GGML_IQ4_XS, 8> for any M, or with match_iq4xs_gemv those of GemvIq4xsMrKernel, one pass per 8 rows
// of x. match_iq4xs_gemv changes nothing for the other types.
// false: nothing was launched.
inline bool launch_exact_fp32(sycl::queue& q, const MuseIquantLuts& l, uint32_t t, const void* w_perm, const float* x, float* y,
                              int M, int N, int K, bool match_iq4xs_gemv = false) {
    if (!valid_launch(q, l, t, w_perm, x, y, M, N, K)) return false;
    const dev::Geometry a{static_cast<const uint32_t*>(w_perm), l.grid(t), x, y, M, N, K};
    if (t == GGML_IQ4_XS && match_iq4xs_gemv) {
        if (M == 1) submit<dev::Iq4xsExactGemvKernel<1>, 1>(q, a);
        else if (M <= 4) submit<dev::Iq4xsExactGemvKernel<4>, 4>(q, a);
        else submit<dev::Iq4xsExactGemvKernel<8>, 8>(q, a);
        return true;
    }
    return with_type(t, [&]<uint32_t T>() {
        if constexpr (T == GGML_IQ4_XS) {
            if (M <= 4) submit<dev::Iq4xsExactPrefillKernel<4>, 4>(q, a);
            else if (M <= 8) submit<dev::Iq4xsExactPrefillKernel<8>, 8>(q, a);
            else submit<dev::Iq4xsExactPrefillKernel<16>, 16>(q, a);
        } else {
            if (M == 1) submit<dev::ExactKernel<T, 1>, 1>(q, a);
            else if (M <= 4) submit<dev::ExactKernel<T, 4>, 4>(q, a);
            else if (M <= 8) submit<dev::ExactKernel<T, 8>, 8>(q, a);
            else submit<dev::ExactKernel<T, 16>, 16>(q, a);
        }
    });
}

#elif !defined(B70_SHARED_HOST_ONLY)   // Xe-LPG builds have no kernels: can_dispatch() is false and matrices stay raw.

inline void free_luts(sycl::queue&, MuseIquantLuts&) {}
inline bool init_luts(sycl::queue&, MuseIquantLuts&) { return false; }
inline bool permute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool unpermute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool launch_fast_dpas(sycl::queue&, const MuseIquantLuts&, uint32_t, const void*, const float*, float*, int, int, int) { return false; }
inline bool launch_exact_fp32(sycl::queue&, const MuseIquantLuts&, uint32_t, const void*, const float*, float*, int, int, int, bool = false) { return false; }

#endif

} // namespace b70::muse::iqfast
