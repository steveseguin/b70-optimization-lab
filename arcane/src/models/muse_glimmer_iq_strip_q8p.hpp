#pragma once
// Wave-2AP: prompt chunks on the permuted I-quant, Q2_0 and Q3_K matrices of Muse Glimmer 1.5 with s8 x s8 DPAS, y[M, N] = W[N, K] x[M, K].
//
// DpasKernel of muse_glimmer_iquant_fast.hpp decodes every weight once per 16 (32) rows of x and reads x as FP32. Here x is rounded to int8
// once, and the weights go through a strip in L2, up to 2048 rows by a part of K at a time:
//
//   QuantKernel          x -> int8 [M, K] and one FP32 scale per row and 32 K. Once, for all of K
//   UnpackKernel<T>      rows n0 .. n0 + n and k0 .. k0 + k of W -> int8 [n, k] and FP32 scales. Every weight is decoded once, whatever M is
//   StripQ8pTeamKernel   y[:, n0 .. n0 + n] from the two, in place with the pitch of y. k0 = 0 writes it, the later parts of K read it and go
//                        on with the sum. The order of every sum is that of one part, so the bits do not depend on the parts
//
// LOSSY, by the rounding of x alone: never for Lossless. Weights are exact, codes times scale with nothing rounded:
//
//   IQ3_S 1 .. 15, IQ3_XXS 4 .. 62, IQ2_* 8 / 25 / 43, all with a sign, IQ4_XS -127 .. 113, Q2_0 -1 .. 2      the values of the grids
//   IQ1_S, IQ1_M   v +- 0.125 with v = -1, 0, 1: eight times that is one of -9, -7, -1, 1, 7, 9, and the scale has the 1 / 8
//   Q3_K           d * (s - 32) * q, s - 32 = -32 .. 31, q = -4 .. 3: the code is (32 - s) * q = -128 .. 124 and the scale is -d. The other
//                  sign would not do: -32 * -4 is 128
//   IQ2_S, IQ2_XS, IQ1_M have a scale per 16 K whose ratio to the next does not fit a code. Their strips hold one per 16 K, and the 32 K of a
//                  DPAS take two of them, each with half of the weights zero (two_scales)
//   Q2_K           has mins. Not here: false, and the caller goes on with DpasKernel
//
// Scale planes are [block of K][row], not [row][block]: 16 rows are one cache line for the writer and for the reader, and nothing is transposed.
// No memory of its own: the caller lends dead buffers (Room), and plan() refuses what does not fit or overlaps. No switches are read here.
// Kernels: 10 UnpackKernel, 1 QuantKernel, 2 StripQ8pTeamKernel.
#include "muse_glimmer_iquant_fast.hpp"
#include "muse_glimmer_k23_fast.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace b70::muse::iqstrip {

inline constexpr int kMinRows = 256;       // default of Request::min_m. 188 rows lost to DpasKernel on every shape (0.44 - 0.90x)
inline constexpr int kMaxRows = 4096;      // of x
inline constexpr int kMaxK = 32768, kMaxN = 1 << 20;
inline constexpr int kMaxChunk = 2048;     // rows of W per strip: with 512 rows of x a thread for each of the 2048 places of the card
inline constexpr int kMinChunk = 128;      // smaller strips cost more in launches than they save, unless the matrix has no more rows
inline constexpr int kMinPart = 2048;      // K per strip, unless the matrix has less
inline constexpr int kCores = 32;
// What one GEMM launch touches: its strip, its part of the rounded x and its columns of y. L2 has 24 MiB, but the packed weights of the next
// strip and the other parts of x pass through it too. v1 let strip and x alone have 23.5 MiB: `down` fell from 68 to 33 TOPS.
inline constexpr size_t kL2Set = size_t(14) << 20;

inline constexpr bool supported_type(uint32_t t) noexcept { return iqfast::supported_type(t) || t == GGML_Q3_K; }
// Two scales per 32 K.
inline constexpr bool two_scales(uint32_t t) noexcept { return t == GGML_IQ2_S || t == GGML_IQ2_XS || t == GGML_IQ1_M; }
inline constexpr int pad32(int n) noexcept { return (n + 31) / 32 * 32; }   // rows of x
inline constexpr int pad64(int n) noexcept { return (n + 63) / 64 * 64; }   // rows of a strip: whole work-groups

// Bytes of the rounded x: codes, then scales.
inline constexpr size_t act_bytes(int M, int K) noexcept { return size_t(pad32(M)) * (size_t(K) + size_t(K / 32) * sizeof(float)); }
inline constexpr size_t strip_row_bytes(uint32_t t, int K) noexcept { return size_t(K) + size_t(K / (two_scales(t) ? 16 : 32)) * sizeof(float); }
inline constexpr size_t strip_bytes(uint32_t t, int n, int K) noexcept { return size_t(pad64(n)) * strip_row_bytes(t, K); }
inline constexpr size_t weight_bytes(uint32_t t, int N, int K) noexcept {
    return size_t(N) * size_t(K / 256) * iqfast::xt16::block_bytes_per_256(t);
}
static_assert(act_bytes(512, 6656) == 3833856 && act_bytes(512, 19968) == 11501568);
static_assert(strip_bytes(GGML_IQ3_S, 2048, 3328) == 7667712 && strip_bytes(GGML_IQ2_S, 1984, 3328) == 8253440);

// A work-group of StripQ8pTeamKernel: 256 rows of x by 64 columns of y on 32 threads. Two of them fill a core.
inline constexpr int kTeamRows = 256, kTeamCols = 64;

// Which work-group does what: panels of kPanel groups along N. Inside a panel the rows of x are the outer loop and the panel the inner one, so
// neighbours share x, and the weights of a panel are used up for all rows of x before the next panel. The last panel may be narrower.
inline constexpr int kPanel = 4;
struct GroupXY { int gx, gy; };   // along N, along M
inline constexpr GroupXY panel_swizzle(int g, int gx_tot, int gy_tot) noexcept {
    const int full = kPanel * gy_tot, p = g / full, r = g - p * full, left = gx_tot - p * kPanel, w = left < kPanel ? left : kPanel;
    return {p * kPanel + r % w, r / w};
}
inline constexpr bool swizzle_ok(int gx_tot, int gy_tot) noexcept {
    bool seen[64 * 16] = {};
    if (gx_tot * gy_tot > 64 * 16) return false;
    for (int g = 0; g < gx_tot * gy_tot; ++g) {
        const GroupXY i = panel_swizzle(g, gx_tot, gy_tot);
        if (i.gx < 0 || i.gx >= gx_tot || i.gy < 0 || i.gy >= gy_tot || seen[i.gx * gy_tot + i.gy]) return false;
        seen[i.gx * gy_tot + i.gy] = true;
    }
    return true;
}
static_assert(swizzle_ok(1, 1) && swizzle_ok(32, 2) && swizzle_ok(31, 2) && swizzle_ok(5, 3) && swizzle_ok(2, 16) && swizzle_ok(33, 1));

struct Split { int n = 0, k = 0; };   // rows and K per strip
// The parts of K, all of the same size but for the last one: 1, 2, .. of them down to kMinPart. f(parts, k).
template <class F>
inline constexpr void each_part(int K, F f) noexcept {
    for (int parts = 1;; ++parts) {
        const int k = (K / 256 + parts - 1) / parts * 256;
        if (parts > 1 && k < kMinPart) return;
        f(parts, k);
        if (k == 256) return;
    }
}
// The least room that pick_split() takes. One byte less is refused.
inline constexpr size_t min_strip_bytes(uint32_t t, int N, int K) noexcept {
    size_t least = SIZE_MAX;
    each_part(K, [&](int, int k) { least = std::min(least, strip_bytes(t, std::min(N, kMinChunk), k)); });
    return least;
}
// The strips with the lowest estimate, among those that fit `room` and kL2Set. Unit: an eighth of the time that a full card takes per K.
// One work-group per core takes 5 of these, not 4, since it leaves half of the threads out; and every strip costs kLaunch, for two launches.
// At 200 TOPS that is 20 us, half of what the host needs to submit two launches. Both numbers are estimates, not measurements. No choice changes
// a bit of y.
inline constexpr long long kLaunch = 16000;
inline constexpr Split pick_split(uint32_t t, int M, int N, int K, size_t room) noexcept {
    const int all = pad64(N), least = std::min(all, kMinChunk), gy = (M + kTeamRows - 1) / kTeamRows;
    const auto wave = [&](int n) {
        const int per_core = ((n + kTeamCols - 1) / kTeamCols * gy + kCores - 1) / kCores;
        return (long long)(per_core / 2 * 8 + per_core % 2 * 5);
    };
    Split best;
    long long best_cost = 0;
    each_part(K, [&](int parts, int k) {
        const size_t row = strip_row_bytes(t, k), act = act_bytes(M, k), y = size_t(M) * sizeof(float);
        const size_t l2 = std::max<size_t>(act < kL2Set ? (kL2Set - act) / (row + y) : 0, 256);
        const int most = int(std::min({room / row, l2, size_t(kMaxChunk), size_t(all)}) / 64 * 64);
        Split mine;
        long long mine_cost = 0;
        for (int n = most; n >= least; n -= 64) {   // the smallest n of equal ones: even strips
            const int rest = N % n;
            const long long cost = N / n * (wave(n) * K + parts * kLaunch) + (rest ? wave(rest) * K + parts * kLaunch : 0);
            if (!mine.n || cost <= mine_cost) mine = {n, k}, mine_cost = cost;
        }
        if (mine.n && (!best.n || mine_cost < best_cost)) best = mine, best_cost = mine_cost;
    });
    return best;
}
// The matrices of Muse at 512 rows: gate and up, Q and the attention gate, down, wo.
inline constexpr bool split_is(Split s, int n, int k) noexcept { return s.n == n && s.k == k; }
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 19968, 6656, size_t(8) << 20), 2048, 3328));
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 4096, 6656, size_t(8) << 20), 2048, 3328));
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 6656, 19968, size_t(28) << 20), 1664, 4096));
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 6656, 4096, size_t(36) << 20), 1664, 4096));

struct Room {
    void* p = nullptr;
    size_t bytes = 0;
};
struct Request {
    uint32_t type = 0;
    const void* w = nullptr;    // the permuted tiles of iqfast / k23fast
    const float* x = nullptr;   // [M, K]
    float* y = nullptr;         // [M, N]
    int M = 0, N = 0, K = 0;
    Room strip;                 // dead memory, 64-byte aligned
    Room act;                   // the same for the rounded x. Empty: it goes to the front of `strip`
    int min_m = kMinRows;
};
struct Plan {
    int chunk = 0;              // rows of W per strip, a multiple of 64. 0: refused
    int part = 0;               // K per strip, a multiple of 256
    int8_t *act = nullptr, *strip = nullptr;
    size_t act_bytes = 0, strip_bytes = 0;
    explicit operator bool() const noexcept { return chunk > 0; }
};

// Every condition but those of the queue and of the grids. Nothing is launched or read. `luts`: the whole allocation of the grids, if there is
// one. y, the strip and the rounded x must stay clear of it for every type, since other matrices read it.
inline Plan plan(const Request& r, const Room& luts = {}) noexcept {
    // The bounds come first: with them no product below leaves size_t.
    if (!supported_type(r.type) || r.M < 1 || r.M < r.min_m || r.M > kMaxRows || r.N < 16 || r.N > kMaxN || r.N % 16 || r.K < 256 || r.K > kMaxK ||
        r.K % 256)
        return {};
    if (!(r.type == GGML_Q3_K ? k23fast::can_dispatch(r.type, r.N, r.K, r.M) : iqfast::can_dispatch(r.type, r.N, r.K, r.M))) return {};
    const auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
    if (!r.w || !r.x || !r.y || !r.strip.p || (addr(r.w) & 3u) || ((addr(r.x) | addr(r.y) | addr(r.strip.p) | addr(r.act.p)) & 63u)) return {};

    const size_t act = act_bytes(r.M, r.K);   // a multiple of 64
    const bool inside = !r.act.p;
    if (act > (inside ? r.strip.bytes : r.act.bytes)) return {};
    const size_t room = r.strip.bytes - (inside ? act : 0);
    if (room < min_strip_bytes(r.type, r.N, r.K)) return {};
    const Split split = pick_split(r.type, r.M, r.N, r.K, room);
    if (!split.n) return {};
    const size_t strip = strip_bytes(r.type, split.n, split.k);
    if (strip > room) return {};

    struct Span { uintptr_t p; size_t n; };
    const Span spans[] = {{addr(r.x), size_t(r.M) * size_t(r.K) * sizeof(float)},
                          {addr(r.y), size_t(r.M) * size_t(r.N) * sizeof(float)},
                          {addr(r.w), weight_bytes(r.type, r.N, r.K)},
                          {addr(r.strip.p), inside ? act + strip : strip},
                          {addr(r.act.p), inside ? 0 : act},
                          {addr(luts.p), luts.p ? luts.bytes : 0}};
    for (const Span& a : spans)
        if (a.n > UINTPTR_MAX - a.p) return {};
    for (const Span& a : spans)
        for (const Span& b : spans)
            if (&a < &b && a.n && b.n && a.p < b.p + b.n && b.p < a.p + a.n) return {};
    // As integers: a caller that only plans may have made the addresses up.
    const uintptr_t s = addr(r.strip.p);
    return {split.n, split.k, reinterpret_cast<int8_t*>(inside ? s : addr(r.act.p)), reinterpret_cast<int8_t*>(inside ? s + act : s), act, strip};
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace dev {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace iqd = iqfast::dev;
using hf = sycl::half;
using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;
using Acc = es::simd<float, 128>;   // [8 rows of x][16 columns of y]

inline constexpr int kBias = 0x4b400000;   // the bits of 1.5 * 2^23. An integer below 2^22 on top of them is that FP32 plus the integer
inline constexpr float kBiasF = 12582912.0f;
static_assert(32 * 128 * 127 < (1 << 22));

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};
inline constexpr auto kAl64 = es::properties{es::alignment<64>};

// ---------------------------------------------------------------------------------------------------------------------
// x -> int8. One thread per 16 rows x 64 K. Rows from M on read as zero and become zeros, up to pad32(M). 32 K with Inf, NaN or a value past
// 1e30 get the scale NaN, and so reach y. Those below 1e-30 become zero.
// ---------------------------------------------------------------------------------------------------------------------
struct QuantKernel : Props {
    static constexpr int WG = 4;
    const float* X;
    int8_t* codes;    // [pad][K]
    float* scales;    // [K / 32][pad]
    int M, K, pad;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int m0 = int(it.get_global_id(0)) * 16, k0 = int(it.get_global_id(1)) * 64;
        const unsigned xw = unsigned(K) * 4u - 1u, cw = unsigned(K) - 1u;
        es::simd<int8_t, 1024> out;   // [16 rows][64 K]
        iqd::each<2>([&](auto half) SYCL_ESIMD_FUNCTION {
            constexpr int H = half;
            es::simd<float, 256> a = esx::lsc_load_2d<float, 16, 16, 1, false, false>(X, xw, unsigned(M) - 1u, xw, k0 + H * 32, m0);
            es::simd<float, 256> b = esx::lsc_load_2d<float, 16, 16, 1, false, false>(X, xw, unsigned(M) - 1u, xw, k0 + H * 32 + 16, m0);
            U16 top;   // the largest |x| of each row as bits: NaN > Inf > every number
            iqd::each<16>([&](auto row) SYCL_ESIMD_FUNCTION {
                constexpr int R = row;
                const U16 u = U16(a.template bit_cast_view<uint32_t>().template select<16, 1>(R * 16)) & 0x7fffffffu;
                const U16 v = U16(b.template bit_cast_view<uint32_t>().template select<16, 1>(R * 16)) & 0x7fffffffu;
                top[R] = es::hmax<uint32_t>(U16(es::max<uint32_t>(u, v)));
            });
            const es::simd_mask<16> bad = top > sycl::bit_cast<uint32_t>(1e30f);
            const es::simd_mask<16> none = bad | (top < sycl::bit_cast<uint32_t>(1e-30f));
            top.merge(sycl::bit_cast<uint32_t>(127.0f), none);
            F16 s = top.template bit_cast_view<float>();
            s *= 1.0f / 127.0f;
            // To the nearest multiple of 4 ulp: 127 gives 1, and x that are integers already stay what they are.
            U16 bits = (U16(s.template bit_cast_view<uint32_t>()) + 2u) & ~3u;
            s = bits.template bit_cast_view<float>();
            F16 inv = 1.0f / s;
            inv.merge(0.0f, none);
            s.merge(0.0f, none);
            s.merge(sycl::bit_cast<float>(0x7fc00000u), bad);
            iqd::each<16>([&](auto row) SYCL_ESIMD_FUNCTION {   // the low byte of 1.5 * 2^23 + q is q
                constexpr int R = row;
                const F16 i = float(inv[R]);
                F16 f = esx::fma<float, 16>(F16(a.template select<16, 1>(R * 16)), i, F16(kBiasF));
                F16 g = esx::fma<float, 16>(F16(b.template select<16, 1>(R * 16)), i, F16(kBiasF));
                out.template select<16, 1>(R * 64 + H * 32) = f.template bit_cast_view<int8_t>().template select<16, 4>(0);
                out.template select<16, 1>(R * 64 + H * 32 + 16) = g.template bit_cast_view<int8_t>().template select<16, 4>(0);
            });
            es::block_store<float, 16>(scales + size_t(k0 / 32 + H) * pad + m0, s, kAl64);
        });
        auto dw = out.template bit_cast_view<uint32_t>();
        iqd::each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i;
            esx::lsc_store_2d<uint32_t, 16, 8>(reinterpret_cast<uint32_t*>(codes), cw, unsigned(pad) - 1u, cw, k0 / 4, m0 + I * 8,
                                               es::simd<uint32_t, 128>(dw.template select<128, 1>(I * 128)));
        });
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Tiles -> strip. One thread per tile of 16 rows x 256 K, with the decoders of DpasKernel.
// ---------------------------------------------------------------------------------------------------------------------
// [16][16] halfwords transposed. V[64 i + j] goes to [4 j + i], which turns the four base-4 digits of an index by one place. Twice is by two.
ESIMD_INLINE es::simd<uint16_t, 256> transpose16(es::simd<uint16_t, 256> v) SYCL_ESIMD_FUNCTION {
    const auto turn = [](es::simd<uint16_t, 256> a) SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, 256> b;
        iqd::each<4>([&](auto i) SYCL_ESIMD_FUNCTION { b.template select<64, 4>(i) = a.template select<64, 1>(i * 64); });
        return b;
    };
    return turn(turn(v));
}

// The decoder of a type, its integer codes and their scale.
template <uint32_t WType>
struct Codes {
    static constexpr int LUT_DW = iqd::Fmt<WType>::LUT_DW, TILE = iqd::Fmt<WType>::TILE;
    static constexpr bool EIGHTHS = WType == GGML_IQ1_S || WType == GGML_IQ1_M;
    static_assert(iqd::Fmt<WType>::TWO_SCALES == two_scales(WType));
    iqd::Fmt<WType> f;
    ESIMD_INLINE void block(const uint32_t* tile) SYCL_ESIMD_FUNCTION { f.block(tile); }
    ESIMD_INLINE void iblock(const uint32_t* tile, int ib) SYCL_ESIMD_FUNCTION { f.iblock(tile, ib); }
    template <int STEP>
    ESIMD_INLINE void unpack(iqd::Vnni& w) SYCL_ESIMD_FUNCTION { f.template unpack<STEP>(w); }
    // FP16 whose low byte is the code: 1.5 * 2^10 + code, exact.
    template <int STEP>
    ESIMD_INLINE es::simd<hf, 32> biased(es::simd<hf, 32> v, int) SYCL_ESIMD_FUNCTION {
        if constexpr (EIGHTHS) v *= hf(8.0f);
        return v + hf(1536.0f);
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION {
        F16 s = f.template scale<STEP>(ib);
        if constexpr (EIGHTHS) s *= 0.125f;
        return s;
    }
};
template <>
struct Codes<GGML_Q3_K> {
    using F = k23fast::dev::Fmt<GGML_Q3_K>;
    static constexpr int LUT_DW = 0, TILE = int(k23fast::tile_dw(GGML_Q3_K));
    F f;
    es::simd<hf, 32> minus;   // 32 - s of the 16 rows, for both values of a pair
    ESIMD_INLINE void block(const uint32_t*) SYCL_ESIMD_FUNCTION {}
    ESIMD_INLINE void iblock(const uint32_t* tile, int ib) SYCL_ESIMD_FUNCTION { f.read(tile, ib); }
    template <int STEP>
    ESIMD_INLINE void unpack(iqd::Vnni& w) SYCL_ESIMD_FUNCTION { f.template unpack<STEP>(w); }
    // The 6 bits of Fmt::scale().
    template <int STEP>
    ESIMD_INLINE void sub_scale(int ib) SYCL_ESIMD_FUNCTION {
        const int sub = 2 * ib + STEP, byte = 8 * (sub & 3);
        const U16 sc = k23fast::dev::and_bits(
            k23fast::dev::merge_bits(f.lo >> uint32_t(byte + 4 * (sub >> 3)), (f.hi >> uint32_t(byte + 2 * (sub >> 2))) << 4u, 15u), 63u);
        const es::simd<hf, 16> m = F16(32 - es::simd<int32_t, 16>(sc));
        minus.select<16, 2>(0) = m;
        minus.select<16, 2>(1) = m;
    }
    template <int STEP>
    ESIMD_INLINE es::simd<hf, 32> biased(es::simd<hf, 32> v, int) SYCL_ESIMD_FUNCTION { return v * minus + hf(1536.0f); }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return -f.d; }
};

template <uint32_t WType>
struct UnpackKernel : Props {
    using C = Codes<WType>;
    static constexpr int WG = 32, TILE = C::TILE, DS = two_scales(WType) ? 2 : 1;
    static constexpr bool PACK = iqd::packed_grid(WType);
    static constexpr uint32_t SLM = uint32_t(C::LUT_DW) * (PACK ? 1 : 4);
    static_assert(SLM <= WG * 2048);
    const uint32_t *W, *grid;   // W: the first tile of the strip
    int8_t* codes;              // [n][K]
    float* scales;              // [K / 32 * DS][pad]
    int n, K, pad, band;        // K of the strip. band: tiles of 16 whole rows of W

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (SLM > 0) es::slm_init<SLM>();
        const int nb = K / 256, t = int(it.get_global_id(0));
        const bool live = t < n / 16 * nb;   // the others still copy their part of the grid
        const uint32_t* const tile = W + (live ? (size_t(t / nb) * band + t % nb) * TILE : 0);
        if (live)
            iqd::each<(TILE + 63) / 64>([&](auto i) SYCL_ESIMD_FUNCTION {
                constexpr int AT = i * 64 < TILE - 64 ? i * 64 : TILE - 64;
                es::prefetch<uint32_t, 64>(tile + AT, es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
            });
        iqd::grid_to_slm<C::LUT_DW, WG, PACK>(grid, int(it.get_local_id(0)));
        if (!live) return;
        const int row0 = t / nb * 16, b = t % nb;
        const unsigned width = unsigned(K) - 1u, height = unsigned(n) - 1u;
        C c;
        c.block(tile);
        iqd::each<4>([&](auto pair) SYCL_ESIMD_FUNCTION {   // 64 K: whole cache lines
            constexpr int P = pair;
            es::simd<uint16_t, 512> out;   // [16 rows][32 pairs of codes]
            iqd::each<2>([&](auto half) SYCL_ESIMD_FUNCTION {
                constexpr int H = half, IB = P * 2 + H;
                c.iblock(tile, IB);
                es::simd<uint16_t, 256> v;   // [16 pairs][16 rows]
                put<0, IB>(c, v);
                put<1, IB>(c, v);
                v = transpose16(v);
                iqd::each<16>([&](auto r) SYCL_ESIMD_FUNCTION { out.template select<16, 1>(r * 32 + H * 16) = v.template select<16, 1>(r * 16); });
                iqd::each<DS>([&](auto step) SYCL_ESIMD_FUNCTION {
                    constexpr int STEP = step;
                    es::block_store<float, 16>(scales + size_t((b * 8 + IB) * DS + STEP) * pad + row0, F16(c.template scale<STEP>(IB)), kAl64);
                });
            });
            auto dw = out.template bit_cast_view<uint32_t>();
            iqd::each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
                constexpr int I = i;
                esx::lsc_store_2d<uint32_t, 16, 8>(reinterpret_cast<uint32_t*>(codes), width, height, width, b * 64 + P * 16, row0 + I * 8,
                                                   es::simd<uint32_t, 128>(dw.template select<128, 1>(I * 128)));
            });
        });
        // The GEMM stages whole groups of 64 rows. Their codes from n on read as zero, their scales are made zero here, by the tiles of the last
        // 16 rows, each for its own 256 K.
        if (row0 + 16 == n) {
            #pragma unroll 1
            for (int row = n; row < pad; row += 16) {
                #pragma unroll 1
                for (int s = b * 8 * DS; s < (b + 1) * 8 * DS; ++s) es::block_store<float, 16>(scales + size_t(s) * pad + row, F16(0.0f), kAl64);
            }
        }
    }
    // 16 K of 16 rows, two codes to a halfword.
    template <int STEP, int IB>
    ESIMD_INLINE static void put(C& c, es::simd<uint16_t, 256>& v) SYCL_ESIMD_FUNCTION {
        iqd::Vnni w;   // [8 pairs][16 rows][2]
        c.template unpack<STEP>(w);
        if constexpr (WType == GGML_Q3_K) c.template sub_scale<STEP>(IB);
        iqd::each<8>([&](auto pair) SYCL_ESIMD_FUNCTION {
            constexpr int P = pair;
            es::simd<hf, 32> h = c.template biased<STEP>(es::simd<hf, 32>(w.template select<32, 1>(P * 32)), IB);
            const U16 two = h.template bit_cast_view<uint32_t>();
            U16 r = iqd::merge_bits(two, two >> 8u, 0xffu);
            v.template select<16, 1>((STEP * 8 + P) * 16) = r.template bit_cast_view<uint16_t>().template select<16, 2>(0);
        });
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The GEMM, after q8p::Q8TeamKernel: 32 threads for 256 rows x 64 columns of y. The weights of 256 K go from L2 through SLM once per work-group,
// in three buffers with a split barrier; the loading threads rotate. TWO: a scale of W per 16 K.
//
// What a DPAS costs: 4096 products, 16 clocks of XMX, and in mac() 16 FMAs of 16 lanes, 16 clocks of the FP32 pipe. Both would allow 360 TOPS.
// The FMAs are per 32 K, as the scales of W and x are, so more K per step does not save any. The loads are the tighter end:
//   Tall   32 rows x 16 columns per thread, v1   a byte of x serves 16 columns: 210 TOPS at the 7 TB/s of L2
//   Wide   16 rows x 32 columns                  32 columns, and whole cache lines of x. The weights are read twice as often, but from SLM
// Both have 2048 threads for 512 rows x 2048 columns and give the same bits. try_launch() takes Wide; Tall is there for the test to compare.
// ---------------------------------------------------------------------------------------------------------------------
template <int MT_, int NT_, int WM_, int XB_>
struct Tile { static constexpr int MT = MT_, NT = NT_, WM = WM_, XB = XB_; };   // 8 MT x 16 NT per thread, WM of them along M, 32 XB K of x per load
using Wide = Tile<2, 2, 16, 2>;
using Tall = Tile<4, 1, 8, 1>;

struct StripArgs {
    const int8_t* w;   // [n][K]
    const float* d;    // [K / 32 or K / 16][npad]
    const int8_t* x;   // [mpad][ldx], at the first K of the strip
    const float* s;    // [K / 32][mpad], the same
    float* y;          // [M][ldy], at the first column of the strip
    int M, n, K, ldx, ldy, npad, mpad;
    bool more;         // y holds the sum of the K before these
};

// acc += s * (d * dot) for eight rows. dot comes as the FP32 1.5 * 2^23 + dot and off is -1.5 * 2^23 * d, exact since d has at most 17
// significant bits. So the first fma is d * dot, rounded once, and takes the bias out on the way.
ESIMD_INLINE void mac(Acc& acc, const es::simd<int32_t, 128>& bias, const es::simd<int8_t, 512>& w, const es::simd<int8_t, 256>& x, const F16& d,
                      const F16& off, const es::simd<float, 8>& s) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> i = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, w, x);
    auto f = i.template bit_cast_view<float>();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const F16 p = esx::fma<float, 16>(F16(f.template select<16, 1>(r * 16)), d, off);
        acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(p, F16(float(s[r])), F16(acc.template select<16, 1>(r * 16)));
    }
}

template <class T, bool TWO>
struct StripQ8pTeamKernel : Props {
    static constexpr int MT = T::MT, NT = T::NT, WM = T::WM, XB = T::XB, WN = 2, WG = WM * WN, NB = 3, DS = TWO ? 2 : 1;
    static constexpr int ROWS = 8 * MT * WM, COLS = 16 * NT * WN, CT = NT * WN, KC = 256, KB = KC / 32, UNITS = CT * (KC / 64);
    static constexpr uint32_t DOFF = CT * KB * 512, BUF = DOFF + CT * KB * DS * 64, SLM = NB * BUF;
    static_assert(MT * NT == 4 && ROWS == kTeamRows && kTeamCols % COLS == 0 && KB % XB == 0);
    static_assert(UNITS <= WG && WG % UNITS == 0 && 64 % WG == 0 && SLM <= uint32_t(WG) * 2048);   // 64 threads and 128 KiB per core
    StripArgs a;

    ESIMD_INLINE void stage(int n0, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(a.n) - 1u;   // rows from n on read as zero
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % CT, j = u / CT * 2;   // blocks j and j + 1 of the step
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int block = step * KB + j + i;
                const uint32_t o = uint32_t((j + i) * CT + c);
                es::simd<uint32_t, 128> v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(   // 32 K x 16 columns, VNNI
                    reinterpret_cast<const uint32_t*>(a.w), width, height, width, block * 8, n0 + c * 16);
                es::slm_block_store<uint32_t, 64>(buf + o * 512u, es::simd<uint32_t, 64>(v.template select<64, 1>(0)), kAl64);
                es::slm_block_store<uint32_t, 64>(buf + o * 512u + 256u, es::simd<uint32_t, 64>(v.template select<64, 1>(64)), kAl64);
                #pragma unroll
                for (int e = 0; e < DS; ++e)   // up to npad, a multiple of 64: UnpackKernel has written zeros from n on
                    es::slm_block_store<float, 16>(buf + DOFF + (o * DS + e) * 64u,
                                                   F16(es::block_load<float, 16>(a.d + size_t(block * DS + e) * a.npad + n0 + c * 16, kAl64)), kAl64);
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(0)), ln = id % WN, M = a.M;
        const int gx_tot = (a.n + COLS - 1) / COLS, gy_tot = (M + ROWS - 1) / ROWS;
        const GroupXY g = panel_swizzle(int(it.get_group(0)), gx_tot, gy_tot);
        const int n0 = g.gx * COLS, m0 = g.gy * ROWS + id / WN * (8 * MT), n1 = n0 + ln * (16 * NT);
        const bool live = m0 < M && n1 < a.n;   // the others still load and meet every barrier
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u, pitch = unsigned(a.ldx) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        Acc acc[NT][MT];
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[c][i] = 0.0f;
        }
        if (live && a.more) {   // rows from M on and columns from n on read as zero
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    acc[c][i] = esx::lsc_load_2d<float, 16, 8, 1, false, false>(a.y, unsigned(a.n) * 4u - 1u, height, unsigned(a.ldy) * 4u - 1u,
                                                                                 n1 + c * 16, m0 + i * 8);
            }
        }
        es::simd<int8_t, 512> w0 = int8_t(0), w1 = int8_t(0);   // TWO: the second half of w0 and the first of w1 stay zero

        const int steps = a.K / KC;
        stage(n0, id, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < steps; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < steps) stage(n0, id, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KB; j += XB) {
                    es::simd<uint32_t, 64 * MT * XB> x = esx::lsc_load_2d<uint32_t, 8, 8 * MT, XB, false, false>(   // rows from M on read as zero
                        reinterpret_cast<const uint32_t*>(a.x), width, height, pitch, (b * KB + j) * 8, m0);
                    auto xb = x.template bit_cast_view<int8_t>();   // [XB][8 MT rows][32 K]
                    #pragma unroll
                    for (int h = 0; h < XB; ++h) {
                        es::simd<float, 8 * MT> s = es::block_load<float, 8 * MT>(a.s + size_t(b * KB + j + h) * a.mpad + m0, kAl64);
                        #pragma unroll
                        for (int c = 0; c < NT; ++c) {
                            const uint32_t o = uint32_t((j + h) * CT + ln * NT + c);
                            w0.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(buf + o * 512u, kAl64);
                            const F16 d0 = es::slm_block_load<float, 16>(buf + DOFF + o * DS * 64u, kAl64), off0 = d0 * -kBiasF;
                            if constexpr (TWO) {
                                w1.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, kAl64);
                                const F16 d1 = es::slm_block_load<float, 16>(buf + DOFF + (o * DS + 1) * 64u, kAl64), off1 = d1 * -kBiasF;
                                #pragma unroll
                                for (int i = 0; i < MT; ++i)
                                    mac(acc[c][i], bias, w0, xb.template select<256, 1>((h * MT + i) * 256), d0, off0, s.template select<8, 1>(i * 8));
                                #pragma unroll
                                for (int i = 0; i < MT; ++i)
                                    mac(acc[c][i], bias, w1, xb.template select<256, 1>((h * MT + i) * 256), d1, off1, s.template select<8, 1>(i * 8));
                            } else {
                                w0.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, kAl64);
                                #pragma unroll
                                for (int i = 0; i < MT; ++i)
                                    mac(acc[c][i], bias, w0, xb.template select<256, 1>((h * MT + i) * 256), d0, off0, s.template select<8, 1>(i * 8));
                            }
                        }
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            if (n1 + c * 16 >= a.n) continue;
            #pragma unroll
            for (int i = 0; i < MT; ++i) store(m0 + i * 8, n1 + c * 16, acc[c][i]);
        }
    }
    // The columns of the strip are the surface, the pitch is that of y. A cut-off tile goes row by row.
    ESIMD_INLINE void store(int m, int col, Acc v) const SYCL_ESIMD_FUNCTION {
        if (m + 8 <= a.M) {
            esx::lsc_store_2d<float, 16, 8>(a.y, unsigned(a.n) * 4u - 1u, unsigned(a.M) - 1u, unsigned(a.ldy) * 4u - 1u, col, m, v);
            return;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            if (m + r < a.M) es::block_store<float, 16>(a.y + size_t(m + r) * a.ldy + col, F16(v.template select<16, 1>(r * 16)), kAl64);
    }
};
} // namespace dev

template <class F>
inline bool with_type(uint32_t t, F f) {
    if (t == GGML_Q3_K) {
        f.template operator()<GGML_Q3_K>();
        return true;
    }
    return iqfast::with_type(t, f);
}

template <class Kernel>
inline sycl::event submit_team(sycl::queue& q, const dev::StripArgs& a) {
    const size_t gx = size_t(a.n + Kernel::COLS - 1) / Kernel::COLS, gy = size_t(a.M + Kernel::ROWS - 1) / Kernel::ROWS;
    return prof_emit(q.parallel_for(sycl::nd_range<1>(gx * gy * Kernel::WG, Kernel::WG), Kernel{{}, a}));
}

enum class Stage { quant, unpack, gemm };
struct NoWatch { void operator()(Stage, const sycl::event&) const noexcept {} };

// LOSSY, y = W x. The grids of `l` are only read for types that have one, but nothing is written over them for any type. The rooms are overwritten. false: nothing was launched and nothing written, and
// the caller takes launch_fast_dpas of the type. `watch` is handed the event of every launch, for a test that times them.
template <class Tile = dev::Wide, class Watch = NoWatch>
[[nodiscard]] inline bool try_launch(sycl::queue& q, const iqfast::MuseIquantLuts& l, const Request& r, Watch watch = {}) {
    if (!q.is_in_order()) return false;
    // An address of another context says nothing here. Grids of one are refused below.
    const bool ours = l.base && (!l.bound || l.ctx == q.get_context());
    const Plan p = plan(r, ours ? Room{l.base, iqfast::MuseIquantLuts::kBytes} : Room{});
    if (!p) return false;
    const bool has_grid = r.type != GGML_Q3_K && r.type != GGML_Q2_0;
    if (has_grid && (!l.grid(r.type) || (l.bound && (l.ctx != q.get_context() || l.dev != q.get_device())))) return false;

    const int mpad = pad32(r.M), K = r.K, band = K / 256;
    float* const xs = reinterpret_cast<float*>(p.act + size_t(mpad) * K);
    watch(Stage::quant, prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(mpad / 16), size_t(K / 64)}, {1, size_t(dev::QuantKernel::WG)}),
                                                 dev::QuantKernel{{}, r.x, p.act, xs, r.M, K, mpad})));
    const uint32_t* const grid = has_grid ? l.grid(r.type) : nullptr;
    // K is the inner loop: the columns of y of a strip stay in L2 from one part of K to the next.
    for (int n0 = 0; n0 < r.N; n0 += p.chunk) {
        const int n = std::min(p.chunk, r.N - n0), npad = pad64(n);
        for (int k0 = 0; k0 < K; k0 += p.part) {
            const int k = std::min(p.part, K - k0);
            float* const ds = reinterpret_cast<float*>(p.strip + size_t(npad) * k);
            with_type(r.type, [&]<uint32_t T>() {
                using Kernel = dev::UnpackKernel<T>;
                const size_t tiles = size_t(n / 16) * size_t(k / 256), wg = size_t(Kernel::WG);
                const auto* const w = static_cast<const uint32_t*>(r.w) + (size_t(n0 / 16) * band + k0 / 256) * Kernel::TILE;
                watch(Stage::unpack, prof_emit(q.parallel_for(sycl::nd_range<1>((tiles + wg - 1) / wg * wg, wg),
                                                              Kernel{{}, w, grid, p.strip, ds, n, k, npad, band})));
            });
            const dev::StripArgs a{p.strip, ds, p.act + k0, xs + size_t(k0 / 32) * mpad, r.y + n0, r.M, n, k, K, r.N, npad, mpad, k0 > 0};
            watch(Stage::gemm, two_scales(r.type) ? submit_team<dev::StripQ8pTeamKernel<Tile, true>>(q, a)
                                                  : submit_team<dev::StripQ8pTeamKernel<Tile, false>>(q, a));
        }
    }
    return true;
}

#elif !defined(B70_SHARED_HOST_ONLY)   // Xe-LPG builds have no kernels

[[nodiscard]] inline bool try_launch(sycl::queue&, const iqfast::MuseIquantLuts&, const Request&) { return false; }

#endif

} // namespace b70::muse::iqstrip
