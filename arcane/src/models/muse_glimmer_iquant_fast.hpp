#pragma once
// Wave-2AJ: dense GEMMs for the I-quants of Muse Glimmer 1.5 GSQ-RCO-IQ3_XXS: IQ3_S, IQ3_XXS, IQ2_S and IQ4_XS, y[M, N] = W[N, K] x[M, K].
//
// Tiles. permute_matrix_*() reorders the halfwords of a GGUF matrix in place into tiles of 16 rows x 256 columns, one band of 16 rows after
// another. It is a bijection: no extra weight memory, and unpermute_matrix_*() returns the GGUF bytes. IQ3_S, IQ3_XXS and IQ2_S use the
// layouts of xe2_iq3_moe_dpas_m8.hpp and xe2_iq12_moe_dpas_m8.hpp; IQ4_XS is laid out below. Both launches read the same tiles, so a
// mode switch costs nothing. Nothing else reads them: never hand permuted weights to launch_gemm.
//
//   launch_exact_fp32  the roundings of iquant_detail::GemmKernel: 16 chains over K, one per subgroup lane, in visit_block's order, then the
//                      8-4-2-1 tree of reduce_over_group. FP32 activations, FP32 fma, denormals kept, no DPAS. Every output gets + 0.0f,
//                      so a -0.0f of GemmKernel comes out as +0.0f and nothing else differs. NaN payloads are not promised.
//   launch_fast_dpas   LOSSY: activations rounded to FP16 (clamped to +-65504) and DPAS. Weights are exact. Never for Lossless.
//
// Grids of FP16 values are copied to SLM once per work-group (at most 16 KiB; at most 32 KiB SLM in all). x is read with 2D block loads
// whose surface ends at row M, so the rows of a tile past M read as zero and are not written. x must be 64-byte aligned.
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

// Both are off until the graph has passed its live gates. Read once per process.
inline bool env_iq_fast_enabled() {
    static const bool on = env_flag("B70_MUSE_IQ_FAST", false);
    return on;
}
inline bool env_iq_dpas_enabled() {
    static const bool on = env_flag("B70_MUSE_IQ_DPAS", false);
    return env_iq_fast_enabled() && on;
}

inline constexpr bool supported_type(uint32_t t) {
    return t == GGML_IQ3_S || t == GGML_IQ3_XXS || t == GGML_IQ2_S || t == GGML_IQ4_XS;
}
inline constexpr bool valid_shape(uint32_t t, int N, int K) {
    return supported_type(t) && N > 0 && N % 16 == 0 && K > 0 && K % 256 == 0 && K <= (1 << 20);
}
inline constexpr bool can_dispatch([[maybe_unused]] uint32_t t, [[maybe_unused]] int N, [[maybe_unused]] int K, [[maybe_unused]] int M) {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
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
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t block_hw(uint32_t t) { return iquant_detail::block_bytes(t) / 2; }
inline constexpr size_t tile_dw(uint32_t t) { return block_hw(t) * 8; }
inline constexpr size_t dword_fields(uint32_t t) {
    return t == GGML_IQ3_S ? 27 : t == GGML_IQ3_XXS ? 24 : t == GGML_IQ2_S ? 20 : 33;
}
// First halfword, within a GGUF block, of dword field d.
inline constexpr size_t raw_field(uint32_t t, size_t d) {
    switch (t) {
        case GGML_IQ3_S:   return d < 16 ? 1 + 2 * d : d < 24 ? 37 + 2 * (d - 16) : d < 26 ? 33 + 2 * (d - 24) : 53;
        case GGML_IQ3_XXS:
        case GGML_IQ2_S:   return 1 + 2 * d;
        default:           return d < 32 ? 4 + 2 * d : 2;
    }
}
struct RawPos { size_t row, field; };
// Where halfword i of a tile comes from.
inline constexpr RawPos raw_pos(uint32_t t, size_t i) {
    const size_t dws = dword_fields(t) * 32;
    if (i < dws) return {(i % 32) / 2, raw_field(t, i / 32) + (i & 1)};
    return {(i - dws) % 16, (i - dws) / 16};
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

// FP16 grids: 2 values per dword.
// Noncopyable handle bound to the SYCL context/device that allocated it.
// Call free_luts(q, l) (or let caller destroy after synchronizing the queue).
struct MuseIquantLuts {
    static constexpr size_t kIq3s = 1024, kIq3xxs = 512, kIq2s = 4096, kIq4xs = 256;   // dwords
    static constexpr size_t kBytes = (kIq3s + kIq3xxs + kIq2s + kIq4xs) * 4;           // 23 KiB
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
    MuseIquantLuts& operator=(MuseIquantLuts&& o) noexcept {
        if (this != &o) {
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
    const uint32_t* grid(uint32_t t) const {
        return !base ? nullptr : t == GGML_IQ3_S ? iq3s_hf() : t == GGML_IQ3_XXS ? iq3xxs_hf() : t == GGML_IQ2_S ? iq2s_hf()
                     : t == GGML_IQ4_XS ? iq4xs_hf() : nullptr;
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

// Allocates 23 KiB on the device, on the first call for l. A model without I-quants never calls it.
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
            if (tmp) sycl::free(tmp, q);
            if (dmap) sycl::free(dmap, q);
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
template <int LUT_DW, int THREADS>
ESIMD_INLINE void grid_to_slm(const uint32_t* grid, int tid) SYCL_ESIMD_FUNCTION {
    constexpr int per = LUT_DW / THREADS, step = per < 64 ? per : 64;
    static_assert(per * THREADS == LUT_DW && per % step == 0);
    #pragma unroll
    for (int i = 0; i < per; i += step) es::slm_block_store<uint32_t, step>(uint32_t(tid * per + i) * 4u, load<step>(grid + tid * per + i));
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
        // Four groups of 7 signs, to one byte each. The 8th makes the number of minus signs even (ksign_calc).
        sg = merge_bits(sv, sv << 1u, 0x7fu);
        sg = merge_bits(sg, sv << 2u, 0x7fffu);
        sg = and_bits(merge_bits(sg, sv << 3u, 0x7fffffu), 0x7f7f7f7fu);
        U16 p = sg ^ (sg >> 4u);
        p ^= p >> 2u;
        p ^= p >> 1u;
        sg = merge_bits(p << 7u, sg, 0x80808080u);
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
        auto u = w.template bit_cast_view<uint16_t>();
        const U16 lanes = sign_lanes(shift_left<-16 * STEP>(sg));
        each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int G = i, L = 2 * STEP + G;
            const U16 ix = and_bits(merge_bits(shift_left<4 - 8 * L>(q), shift_left<12 - 2 * L>(qh_ib), 0xfffu), 0x3ff0u);   // index * 16
            es::simd<uint32_t, 64> g = es::slm_gather<uint32_t, 64, 4>(ix);
            auto v = g.template bit_cast_view<uint16_t>();
            each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
                constexpr int P = j;
                u.template select<32, 1>(G * 128 + P * 32) = negate<8 * G + 2 * P>(v.template select<32, 1>(P * 32), lanes);
            });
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

// Rows m .. m+R-1 of x, columns k .. k+15. Rows from M on lie outside the surface and read as zero. One message: 128-byte loads of single
// rows made both kernels up to 1.4 times slower.
template <int R>
ESIMD_INLINE es::simd<float, R * 16> load_x(const float* x, int K, int M, int k, int m) SYCL_ESIMD_FUNCTION {
    const unsigned pitch = unsigned(K) * 4u - 1u;
    return esx::lsc_load_2d<float, 16, R, 1, false, false, esx::cache_hint::cached, esx::cache_hint::cached>(
        x, pitch, unsigned(M) - 1u, pitch, k, m);
}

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
        es::block_store<float, 16>(a.Y + size_t(m0 + m) * a.N + size_t(band + n) * 16, F16(fold<LANES>(v) + 0.0f));
    }
}

// LOSSY. Thread ib takes ib of every block, MT rows of x and two bands of W: x comes from L2, and one load of it serves both bands.
template <uint32_t WType, int MT>
struct DpasKernel {
    using F = Fmt<WType>;
    static constexpr int BANDS = 2, WG = SPLIT;
    static constexpr uint32_t GRID_BYTES = F::LUT_DW * 4, BAND_BYTES = MT * SPLIT * 64, SLM = GRID_BYTES + BANDS * BAND_BYTES;
    static_assert(WG <= 64 && SLM <= 32 * 1024);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    ESIMD_INLINE static es::simd<hf, MT * 16> to_hf(es::simd<float, MT * 16> x) SYCL_ESIMD_FUNCTION {
        es::simd<hf, MT * 16> h = x;   // +-Inf past 65504
        return es::min(es::max(h, es::simd<hf, MT * 16>(hf(-65504.0f))), es::simd<hf, MT * 16>(hf(65504.0f)));
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int ib = int(it.get_local_id(1)), band = int(it.get_group(0)) * BANDS, m0 = int(it.get_group(1)) * MT, nb = a.K / 256;
        const bool both = band + 1 < a.N / 16;
        const size_t band_dw = size_t(nb) * F::TILE;
        const uint32_t* const tiles = a.W + size_t(band) * band_dw;
        auto prefetch = [&](int b) SYCL_ESIMD_FUNCTION {
            if (b >= nb) return;
            prefetch_piece<F::TILE>(tiles + size_t(b) * F::TILE, ib);
            if (both) prefetch_piece<F::TILE>(tiles + band_dw + size_t(b) * F::TILE, ib);
        };
        #pragma unroll
        for (int b = 0; b < AHEAD; ++b) prefetch(b);
        grid_to_slm<F::LUT_DW, WG>(a.grid, ib);
        es::barrier();
        es::simd<float, BANDS * MT * 16> acc = 0.0f;
        F f0, f1;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* const tile = tiles + size_t(b) * F::TILE;
            prefetch(b + AHEAD);
            es::simd<float, MT * 16> x0 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32, m0);
            es::simd<float, MT * 16> x1 = load_x<MT>(a.X, a.K, a.M, b * 256 + ib * 32 + 16, m0);
            f0.block(tile);
            f0.iblock(tile, ib);
            if (both) {
                f1.block(tile + band_dw);
                f1.iblock(tile + band_dw, ib);
            }
            es::simd<hf, MT * 16> h0 = to_hf(x0), h1 = to_hf(x1);
            multiply<0>(f0, ib, h0, h1, acc);
            if (both) multiply<1>(f1, ib, h0, h1, acc);
        }
        #pragma unroll
        for (int i = 0; i < BANDS * MT; ++i)
            es::slm_block_store<float, 16>(GRID_BYTES + uint32_t((i * SPLIT + ib) * 64), F16(acc.template select<16, 1>(i * 16)));
        finish<MT, SPLIT, BANDS, WG>(a, GRID_BYTES, band, m0, ib);
    }
    template <int BAND>
    ESIMD_INLINE static void multiply(F& f, int ib, es::simd<hf, MT * 16>& h0, es::simd<hf, MT * 16>& h1,
                                      es::simd<float, BANDS * MT * 16>& acc) SYCL_ESIMD_FUNCTION {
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

// The bits of iquant_detail::GemmKernel, + 0.0f. Its lanes 2 ib and 2 ib + 1 stay within ib of every block, so thread ib runs those two
// chains over all of K, 16 rows of W at a time. Weights are products of few-bit numbers and exact in FP32 however they are multiplied.
template <uint32_t WType, int MT>
struct ExactKernel {
    using F = Fmt<WType>;
    static constexpr int BANDS = MT <= 8 ? 2 : 1, WG = BANDS * SPLIT;
    static constexpr uint32_t GRID_BYTES = F::LUT_DW * 4, BAND_BYTES = MT * 16 * 64, SLM = GRID_BYTES + BANDS * BAND_BYTES;
    static_assert(WG <= 64 && SLM <= 32 * 1024);
    Geometry a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    // Position I of a lane's 16 columns in visit_block: the column, from 0 to 31, of its ib.
    static constexpr int column(int lane, int i) {
        if constexpr (WType == GGML_IQ2_S) return lane * 16 + i;                                     // 0 1 2 ...
        else if constexpr (WType == GGML_IQ4_XS) return lane * 8 + i / 2 + (i & 1) * 16;             // 0 16 1 17 ...
        else return lane * 16 + (i & 8) + (i & 7) / 2 + (i & 1) * 4;                                 // 0 4 1 5 2 6 3 7 8 12 ...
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
        grid_to_slm<F::LUT_DW, WG>(a.grid, id);
        es::barrier();
        const uint32_t slm = GRID_BYTES + uint32_t(wb) * BAND_BYTES;
        if (live) {
            es::simd<float, MT * 32> acc = 0.0f;   // [m][lane][16 rows]
            F f;
            for (int b = 0; b < nb; ++b) {
                const uint32_t* const tile = tiles + size_t(b) * F::TILE;
                prefetch(b + AHEAD);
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
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                es::slm_block_store<float, 32>(slm + uint32_t((m * 16 + ib * 2) * 64), es::simd<float, 32>(acc.template select<32, 1>(m * 32)));
        }
        finish<MT, 16, 1, SPLIT>(a, slm, band, m0, ib);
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
           !(reinterpret_cast<uintptr_t>(x) & 63u) && !(reinterpret_cast<uintptr_t>(y) & 3u);
}

template <class F>
inline bool with_type(uint32_t t, F f) {
    switch (t) {
        case GGML_IQ3_S:   f.template operator()<GGML_IQ3_S>(); return true;
        case GGML_IQ3_XXS: f.template operator()<GGML_IQ3_XXS>(); return true;
        case GGML_IQ2_S:   f.template operator()<GGML_IQ2_S>(); return true;
        case GGML_IQ4_XS:  f.template operator()<GGML_IQ4_XS>(); return true;
        default:           return false;
    }
}

// LOSSY from M = 2 on, y = W x. One pass over the weights per 16 rows of x. false: nothing was launched.
// One row goes to the exact kernel, which is the faster of the two there.
inline bool launch_fast_dpas(sycl::queue& q, const MuseIquantLuts& l, uint32_t t, const void* w_perm, const float* x, float* y,
                             int M, int N, int K) {
    if (!valid_launch(q, l, t, w_perm, x, y, M, N, K)) return false;
    const dev::Geometry a{static_cast<const uint32_t*>(w_perm), l.grid(t), x, y, M, N, K};
    return with_type(t, [&]<uint32_t T>() {
        if (M == 1) submit<dev::ExactKernel<T, 1>, 1>(q, a);
        else if (M <= 8) submit<dev::DpasKernel<T, 8>, 8>(q, a);
        else submit<dev::DpasKernel<T, 16>, 16>(q, a);
    });
}

// The bits of iquant_detail::GemmKernel + 0.0f, y = W x. One pass over the weights per 16 rows of x. false: nothing was launched.
inline bool launch_exact_fp32(sycl::queue& q, const MuseIquantLuts& l, uint32_t t, const void* w_perm, const float* x, float* y,
                              int M, int N, int K) {
    if (!valid_launch(q, l, t, w_perm, x, y, M, N, K)) return false;
    const dev::Geometry a{static_cast<const uint32_t*>(w_perm), l.grid(t), x, y, M, N, K};
    return with_type(t, [&]<uint32_t T>() {
        if (M == 1) submit<dev::ExactKernel<T, 1>, 1>(q, a);
        else if (M <= 4) submit<dev::ExactKernel<T, 4>, 4>(q, a);
        else if (M <= 8) submit<dev::ExactKernel<T, 8>, 8>(q, a);
        else submit<dev::ExactKernel<T, 16>, 16>(q, a);
    });
}

#elif !defined(B70_SHARED_HOST_ONLY)   // Xe-LPG builds have no kernels: can_dispatch() is false and matrices stay raw.

inline void free_luts(sycl::queue&, MuseIquantLuts&) {}
inline bool init_luts(sycl::queue&, MuseIquantLuts&) { return false; }
inline bool permute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool unpermute_matrix_gpu(sycl::queue&, uint32_t, void*, int, int) { return false; }
inline bool launch_fast_dpas(sycl::queue&, const MuseIquantLuts&, uint32_t, const void*, const float*, float*, int, int, int) { return false; }
inline bool launch_exact_fp32(sycl::queue&, const MuseIquantLuts&, uint32_t, const void*, const float*, float*, int, int, int) { return false; }

#endif

} // namespace b70::muse::iqfast
