#pragma once
// Wave-2AT: decode and verification, 2 to 16 rows of x, on the permuted I-quant, Q2_0, Q3_K and Q2_K tiles of muse_glimmer_iquant_fast.hpp and
// muse_glimmer_k23_fast.hpp, y[M, N] = W[N, K] x[M, K].
//
// DpasKernel there runs a work-group of 8 threads per two bands of 16 rows of W. Each copies the grid to SLM again, reads x as FP32 and rounds it
// again. Here
//   PackKernel    rounds x once, for all matrices that share it, into dead memory of the caller, in the order in which DPAS takes it
//   SplitKernel   fills the card with work-groups that stay: one copy of the grid each, then band after band. K is split over WK teams of 8
//                 threads, thread ib of a team has ib of every tile, and the last tiles of a band prefetch the first ones of the next
//
// LOSSY, never for Lossless. Weights are exact in both arithmetics:
//   FP16   x rounded to FP16 (clamped to +-65504), as in DpasKernel; only the order of the sum over K differs
//   INT8   x rounded to int8 with a scale per row and 32 K (p32), integer codes of W, s8 x s8 DPAS
// No memory of its own and no switches: the caller reads those. x and the room are 64-byte aligned, y is 16-byte aligned.
#include "muse_glimmer_iquant_fast.hpp"
#include "muse_glimmer_k23_fast.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace b70::muse::iqm16 {

inline constexpr int kMaxRows = 16, kMaxK = 32768, kThreads = 2048;   // 32 cores of 64 threads
enum class Arith { fp16, int8 };

inline constexpr bool is_k23(uint32_t t) noexcept { return k23fast::supported_type(t); }
inline constexpr bool supported_type(uint32_t t) noexcept { return iqfast::supported_type(t) || is_k23(t); }
inline constexpr bool two_scales(uint32_t t) noexcept { return t == GGML_IQ2_S || t == GGML_IQ2_XS || t == GGML_IQ1_M; }

// The packed x of 16 rows (8 up to M = 8), per 32 K: codes, then two dwords per row, the scale (INT8) or nothing, and at the end of all the sums
// over 16 K as FP32, which Q2_K needs for its mins. Offsets in bytes.
struct PackLayout { size_t scales, sums, bytes; };
inline constexpr int pad_rows(int M) noexcept { return M <= 8 ? 8 : 16; }
inline constexpr PackLayout pack_layout(int M, int K, Arith a) noexcept {
    const size_t mt = size_t(pad_rows(M)), blocks = size_t(K / 32), codes = blocks * mt * (a == Arith::int8 ? 32 : 64);
    const size_t scales = blocks * mt * sizeof(float);
    return {codes, codes + scales, codes + scales * 3};
}
inline constexpr size_t pack_bytes(int M, int K, Arith a) noexcept { return pack_layout(M, K, a).bytes; }
static_assert(pack_bytes(16, 19968, Arith::fp16) == 758784 && pack_bytes(16, 6656, Arith::int8) == 146432);

// Wave-2AV: x in both arithmetics, INT8 first, FP16 behind it, for the matrices of a group that do not agree on one. Each half has the bits of its
// own pack. 390 KiB for 16 rows and K = 6656.
inline constexpr size_t both_fp16_at(int M, int K) noexcept { return pack_bytes(M, K, Arith::int8); }
inline constexpr size_t both_bytes(int M, int K) noexcept { return both_fp16_at(M, K) + pack_bytes(M, K, Arith::fp16); }
static_assert(both_bytes(16, 6656) == 399360 && both_fp16_at(16, 6656) % 64 == 0 && both_fp16_at(2, 256) % 64 == 0);

inline bool span_ok(const void* p, size_t n) noexcept {
    return p && n <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(p);
}
inline bool overlap(const void* a, size_t an, const void* b, size_t bn) noexcept {
    if (!span_ok(a, an) || !span_ok(b, bn)) return true;
    const auto p = reinterpret_cast<uintptr_t>(a), q = reinterpret_cast<uintptr_t>(b);
    return p < q + bn && q < p + an;
}
inline bool shape_ok(uint32_t t, int M, int N, int K) noexcept {
    if (M < 2 || M > kMaxRows || K > kMaxK || !supported_type(t)) return false;
    return is_k23(t) ? k23fast::can_dispatch(t, N, K, M) : iqfast::can_dispatch(t, N, K, M);
}


// The arithmetic of a type: the faster one, or FP16 where they tie (test_muse_2at_iq_m16_gpu.cpp, 16 rows).
inline constexpr Arith arith_of(uint32_t t) noexcept {
    return t == GGML_IQ3_XXS || t == GGML_IQ1_S || is_k23(t) ? Arith::int8 : Arith::fp16;
}
// Bands of 16 rows of W that fill the card evenly with two teams per group (gate and up, Q, the attention gate), and those of few rows (K, V), for
// which the groups of DpasKernel leave most of the card empty (2 to 3.6 times faster here). `down` and `wo` have 416 bands, 3.25 per group: the
// I-quants but IQ1_S and Q2_0 lost or tied there and stay on DpasKernel, and so does the `wo` of Q3_K and IQ1_S.
inline constexpr bool two_teams(int N) noexcept { return (N / 16) % 128 == 0 || N / 16 > 1024; }
inline constexpr bool worth_it(uint32_t t, int N, int K) noexcept {
    return two_teams(N) || N / 16 <= 64 || t == GGML_Q2_K || ((t == GGML_Q3_K || t == GGML_IQ1_S) && K > 4096);
}
static_assert(worth_it(GGML_IQ2_S, 19968, 6656) && worth_it(GGML_IQ2_S, 512, 6656) && !worth_it(GGML_IQ3_XXS, 6656, 19968) &&
              worth_it(GGML_Q3_K, 6656, 19968) && !worth_it(GGML_Q3_K, 6656, 4096));

// Wave-2AV: whether the matrices of a group want both. Only for groups whose first matrix leaves the packed x in L2, that is Q and the attention gate:
// ff_gate streams its 26 to 57 MB through L2 before `up` reads the other half, and a new pack is cheaper (test_muse_2av_iq_m16_v2_gpu.cpp).
// Work-groups of 64 threads for `down` and `wo` (WK = 8: 13 even waves over 416 bands) lost there, for the barriers of their sums, and are not used:
// IQ3_S, IQ3_XXS, IQ2_S, Q3_K, Q2_K and IQ4_XS at 2, 8 and 16 rows, but for IQ4_XS `down` at 2 rows (4 to 6% faster).
inline constexpr bool two_ariths(uint32_t t, uint32_t u) noexcept { return supported_type(t) && supported_type(u) && arith_of(t) != arith_of(u); }

// What a room holds. The caller keeps one and clears it before x or the room is written by anything else.
struct PackKey {
    const float* x = nullptr;   // nullptr: nothing
    const void* room = nullptr;
    int M = 0, K = 0;
    Arith arith = Arith::fp16;  // of the last launch
    bool both = false;          // the room has both
    bool operator==(const PackKey&) const = default;
};
struct Request {
    uint32_t type = 0;
    const void* w = nullptr;    // the permuted tiles of iqfast / k23fast
    const float* x = nullptr;   // [M, K]
    float* y = nullptr;         // [M, N]
    int M = 0, N = 0, K = 0;
    void* room = nullptr;       // dead memory, 64-byte aligned
    size_t room_bytes = 0;
    bool both = false;          // Wave-2AV: pack x in both arithmetics, for another matrix of the group has the other one. The same for all of a group
};
// What a launch did beyond Wave-2AT.
struct V2Stats {
    size_t dispatches = 0;      // projections on a room with both arithmetics
    size_t packs_saved = 0;     // that found their x where Wave-2AT packs it again
};
inline constexpr size_t room_used(const Request& r) noexcept { return r.both ? both_bytes(r.M, r.K) : pack_bytes(r.M, r.K, arith_of(r.type)); }
// Every condition but those of the queue and of the grids.
inline bool can_launch(const Request& r) noexcept {
    if (!shape_ok(r.type, r.M, r.N, r.K) || !worth_it(r.type, r.N, r.K) || !r.w || !r.x || !r.y || !r.room) return false;
    const auto low = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
    if ((low(r.w) & 3u) || ((low(r.x) | low(r.room)) & 63u) || (low(r.y) & 15u)) return false;
    const size_t pack = room_used(r), x = size_t(r.M) * size_t(r.K) * 4, y = size_t(r.M) * size_t(r.N) * 4,
                 w = size_t(r.N) * size_t(r.K / 256) * iqfast::xt16::block_bytes_per_256(r.type);
    if (!span_ok(r.room, pack) || !span_ok(r.x, x) || !span_ok(r.y, y) || !span_ok(r.w, w)) return false;
    return pack <= r.room_bytes && !overlap(r.room, pack, r.x, x) && !overlap(r.room, pack, r.y, y) && !overlap(r.room, pack, r.w, w) &&
           !overlap(r.y, y, r.x, x) && !overlap(r.y, y, r.w, w);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace dev {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace iqd = iqfast::dev;
namespace kd = k23fast::dev;
using hf = sycl::half;
using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;
using Bytes = es::simd<uint32_t, 128>;   // [8][16 rows], columns 4 i to 4 i + 3 of 32 as int8

inline constexpr float kBiasF = 12582912.0f;   // 1.5 * 2^23: its bits plus an integer below 2^22 are that FP32 plus the integer
inline constexpr int kBias = 0x4b400000;
inline constexpr auto kCached = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<64>};

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// One thread per 32 K and MT rows, thread i has 32 K from 32 i on.
template <int MT>
ESIMD_INLINE void pack_fp16(es::simd<float, MT * 16> (&x)[2], uint8_t* out, size_t sums, int i) SYCL_ESIMD_FUNCTION {
    es::simd<float, MT * 2> sum;   // [step][row]
    iqd::each<2>([&](auto s) SYCL_ESIMD_FUNCTION {
        constexpr int S = s;
        es::simd<hf, MT * 16> h = iqd::to_hf<MT>(x[S]);
        sum.template select<MT, 1>(S * MT) = kd::sums<MT>(h);
        auto dw = h.template bit_cast_view<uint32_t>();
        iqd::each<MT / 8>([&](auto j) SYCL_ESIMD_FUNCTION {
            es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(out + (size_t(i) * 2 + S) * MT * 32 + j * 256),
                                          es::simd<uint32_t, 64>(dw.template select<64, 1>(j * 64)), es::properties{es::alignment<64>});
        });
    });
    es::block_store<float, MT * 2>(reinterpret_cast<float*>(out + sums) + size_t(i) * MT * 2, sum, es::properties{es::alignment<64>});
}
// As in iqstrip::dev::QuantKernel: 32 K with Inf, NaN or a value past 1e30 get the scale NaN.
template <int MT>
ESIMD_INLINE void pack_int8(es::simd<float, MT * 16> (&x)[2], uint8_t* out, size_t scales, size_t sums, int i) SYCL_ESIMD_FUNCTION {
    es::simd<float, MT * 2> sum;   // [step][row]
    es::simd<uint32_t, MT> top;
    iqd::each<MT>([&](auto r) SYCL_ESIMD_FUNCTION {
        constexpr int R = r;
        const U16 u = U16(x[0].template bit_cast_view<uint32_t>().template select<16, 1>(R * 16)) & 0x7fffffffu;
        const U16 v = U16(x[1].template bit_cast_view<uint32_t>().template select<16, 1>(R * 16)) & 0x7fffffffu;
        top[R] = es::hmax<uint32_t>(U16(es::max<uint32_t>(u, v)));
    });
    const es::simd_mask<MT> bad = top > sycl::bit_cast<uint32_t>(1e30f);
    const es::simd_mask<MT> none = bad | (top < sycl::bit_cast<uint32_t>(1e-30f));
    top.merge(sycl::bit_cast<uint32_t>(127.0f), none);
    es::simd<float, MT> s = top.template bit_cast_view<float>();
    s *= 1.0f / 127.0f;
    es::simd<uint32_t, MT> bits = (es::simd<uint32_t, MT>(s.template bit_cast_view<uint32_t>()) + 2u) & ~3u;
    s = bits.template bit_cast_view<float>();
    es::simd<float, MT> inv = 1.0f / s;
    inv.merge(0.0f, none);
    s.merge(0.0f, none);
    s.merge(sycl::bit_cast<float>(0x7fc00000u), bad);
    es::simd<int8_t, MT * 32> q;
    iqd::each<2>([&](auto h) SYCL_ESIMD_FUNCTION {
        constexpr int H = h;
        es::simd<float, MT * 16> n;
        iqd::each<MT>([&](auto r) SYCL_ESIMD_FUNCTION {
            constexpr int R = r;
            F16 f = esx::fma<float, 16>(F16(x[H].template select<16, 1>(R * 16)), F16(float(inv[R])), F16(kBiasF));
            q.template select<16, 1>(R * 32 + H * 16) = f.template bit_cast_view<int8_t>().template select<16, 4>(0);
            n.template select<16, 1>(R * 16) = f - kBiasF;
        });
        sum.template select<MT, 1>(H * MT) = kd::row_sums<MT, 16>(n) * s;
    });
    auto dw = q.template bit_cast_view<uint32_t>();
    iqd::each<MT / 8>([&](auto j) SYCL_ESIMD_FUNCTION {
        es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(out + size_t(i) * MT * 32 + j * 256),
                                      es::simd<uint32_t, 64>(dw.template select<64, 1>(j * 64)), es::properties{es::alignment<64>});
    });
    es::block_store<float, MT>(reinterpret_cast<float*>(out + scales) + size_t(i) * MT, s, es::properties{es::alignment<32>});
    es::block_store<float, MT * 2>(reinterpret_cast<float*>(out + sums) + size_t(i) * MT * 2, sum, es::properties{es::alignment<64>});
}
template <int MT, Arith A>
struct PackKernel : Props {
    const float* X;
    uint8_t* out;
    size_t scales, sums;
    int M, K;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int i = int(it.get_global_id(0));
        es::simd<float, MT * 16> x[2];
        x[0] = iqd::load_x<MT>(X, K, M, i * 32, 0);
        x[1] = iqd::load_x<MT>(X, K, M, i * 32 + 16, 0);
        if constexpr (A == Arith::fp16) pack_fp16<MT>(x, out, sums, i);
        else pack_int8<MT>(x, out, scales, sums, i);
    }
};
// Both from one read of x.
template <int MT>
struct PackBothKernel : Props {
    const float* X;
    uint8_t *i8, *f16;
    size_t i8_scales, i8_sums, f16_sums;
    int M, K;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int i = int(it.get_global_id(0));
        es::simd<float, MT * 16> x[2];
        x[0] = iqd::load_x<MT>(X, K, M, i * 32, 0);
        x[1] = iqd::load_x<MT>(X, K, M, i * 32 + 16, 0);
        pack_fp16<MT>(x, f16, f16_sums, i);
        pack_int8<MT>(x, i8, i8_scales, i8_sums, i);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Integer codes of 32 K x 16 rows, exact, and their scales. Four codes to a dword, as DPAS takes them.
// ---------------------------------------------------------------------------------------------------------------------
// Bits 0 to 3 to the lowest bit of a byte each.
ESIMD_INLINE U16 spread_signs(U16 v) SYCL_ESIMD_FUNCTION { return iqd::and_bits(iqd::and_bits(v, 15u) * 0x00204081u, 0x01010101u); }
// Bytes 1 .. 127, negated where the byte of m is 1: ~v + 1 never carries.
ESIMD_INLINE U16 negate_bytes(U16 v, U16 m) SYCL_ESIMD_FUNCTION { return U16(v ^ U16(U16(m << 8u) - m)) + m; }
ESIMD_INLINE U16 spread4(U16 v) SYCL_ESIMD_FUNCTION {   // four fields of 2 bits, in the low byte, to a byte each
    v = iqd::and_bits(v, 0xffu);
    v = iqd::and_bits(v | (v << 12u), 0x000f000fu);
    return iqd::and_bits(v | (v << 6u), 0x03030303u);
}

inline constexpr bool is_iq1(uint32_t t) { return t == GGML_IQ1_S || t == GGML_IQ1_M; }
inline constexpr bool is_iq3(uint32_t t) { return t == GGML_IQ3_S || t == GGML_IQ3_XXS; }

template <uint32_t T>
struct Codes {
    using F = iqd::Fmt<T>;
    static constexpr int TILE = F::TILE, LUT_DW = F::LUT_DW;
    // The grid as int8. IQ1: 8 v + 1 + 128 per value v, for the codes are 8 (v +- 0.125).
    // IQ3_XXS: 4096 entries of four codes with their signs, index q | signs << 8. Signs cost more than all else otherwise.
    static constexpr bool SIGNED = T == GGML_IQ3_XXS;
    static constexpr uint32_t GRID_BYTES = SIGNED ? 16384 : uint32_t(LUT_DW) * (is_iq1(T) ? 4 : 2);
    static constexpr bool TWO = F::TWO_SCALES, MINS = false;
    F f;
    ESIMD_INLINE void read(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION { f.block(t), f.iblock(t, ib); }
    template <int STEP>
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION {
        F16 s = f.template scale<STEP>(ib);
        if constexpr (is_iq1(T)) s *= 0.125f;
        return s;
    }
    template <int THREADS>
    ESIMD_INLINE static void grid(const uint32_t* g, int tid) SYCL_ESIMD_FUNCTION {
        if constexpr (SIGNED) {
            constexpr int per = 4096 / THREADS;   // of the 256 entries of one combination of signs
            static_assert(per % 32 == 0 && 256 % per == 0);
            const int at = tid * per;
            const uint32_t m = uint32_t(((at >> 8) * 0x00204081) & 0x01010101);
            #pragma unroll 1
            for (int i = 0; i < per; i += 32) {
                es::simd<uint32_t, 64> v = iqd::load<64>(g + ((at + i) & 255) * 2);
                es::simd<int16_t, 128> n = es::simd<hf, 128>(v.template bit_cast_view<hf>());
                es::simd<uint8_t, 128> b = n.template bit_cast_view<uint8_t>().template select<128, 2>(0);
                es::simd<uint32_t, 32> u = b.template bit_cast_view<uint32_t>();
                es::slm_block_store<uint32_t, 32>(uint32_t(at + i) * 4u, es::simd<uint32_t, 32>((u ^ (m * 255u)) + m));
            }
            es::barrier();
        } else if constexpr (LUT_DW > 0) {
            constexpr int per = LUT_DW / THREADS, step = per < 64 ? per : 64;
            static_assert(per * THREADS == LUT_DW && per % step == 0 && step >= 4);
            #pragma unroll
            for (int i = 0; i < per; i += step) {
                const int at = tid * per + i;
                es::simd<uint32_t, step> v = iqd::load<step>(g + at);
                if constexpr (is_iq1(T)) {
                    v = (((v & 0x03030303u) ^ 0x02020202u) << 3u) + 0x71717171u;
                    es::slm_block_store<uint32_t, step>(uint32_t(at) * 4u, v);
                } else {
                    es::simd<int16_t, step * 2> n = es::simd<hf, step * 2>(v.template bit_cast_view<hf>());
                    es::simd<uint8_t, step * 2> b = n.template bit_cast_view<uint8_t>().template select<step * 2, 2>(0);
                    es::slm_block_store<uint32_t, step / 2>(uint32_t(at) * 2u, es::simd<uint32_t, step / 2>(b.template bit_cast_view<uint32_t>()));
                }
            }
            es::barrier();
        }
    }
    template <int STEP>
    ESIMD_INLINE void unpack(Bytes& w) SYCL_ESIMD_FUNCTION {
        using iqd::and_bits, iqd::merge_bits, iqd::shift_left;
        const auto put = [&](int j, U16 v) SYCL_ESIMD_FUNCTION { w.template select<16, 1>((STEP * 4 + j) * 16) = v; };
        if constexpr (is_iq3(T)) {
            const U16 qs = f.q.template select<16, 1>(STEP * 16);
            iqd::each<4>([&](auto c) SYCL_ESIMD_FUNCTION {
                constexpr int C = c;
                if constexpr (SIGNED) {
                    const U16 ix = and_bits(merge_bits(shift_left<2 - 8 * C>(qs), shift_left<10 - 16 * STEP - 4 * C>(f.sg), 0x3ffu), 0x3ffcu);
                    put(C, U16(es::slm_gather<uint32_t, 16>(ix)));
                } else {
                    const U16 ix = and_bits(merge_bits(shift_left<2 - 8 * C>(qs), shift_left<10 - 4 * STEP - C>(f.qh_ib), 0x3ffu), 0x7fcu);
                    put(C, negate_bytes(U16(es::slm_gather<uint32_t, 16>(ix)), spread_signs(shift_left<-16 * STEP - 4 * C>(f.sg))));
                }
            });
        } else if constexpr (T == GGML_IQ2_S || T == GGML_IQ2_XS || T == GGML_IQ2_XXS) {
            U16 sg, qs;
            if constexpr (T == GGML_IQ2_XS) {
                qs = f.q.template select<16, 1>(STEP * 16);
                sg = iqd::eighth_signs(and_bits(merge_bits(qs >> 9u, qs >> 17u, 0x7fu), 0x7f7fu));
            } else {
                sg = shift_left<-16 * STEP>(f.sg);
            }
            iqd::each<2>([&](auto g) SYCL_ESIMD_FUNCTION {
                constexpr int G = g, L = 2 * STEP + G;
                U16 ix;
                if constexpr (T == GGML_IQ2_S) ix = and_bits(merge_bits(shift_left<3 - 8 * L>(f.q), shift_left<11 - 2 * L>(f.qh_ib), 0x7ffu), 0x1ff8u);
                else if constexpr (T == GGML_IQ2_XS) ix = and_bits(shift_left<3 - 16 * G>(qs), 0xff8u);
                else ix = and_bits(shift_left<3 - 8 * L>(f.q), 0x7f8u);
                es::simd<uint32_t, 32> v = es::slm_gather<uint32_t, 32, 2>(ix);
                iqd::each<2>([&](auto h) SYCL_ESIMD_FUNCTION {
                    put(2 * G + h, negate_bytes(U16(v.template select<16, 1>(h * 16)), spread_signs(shift_left<-8 * G - 4 * h>(sg))));
                });
            });
        } else if constexpr (is_iq1(T)) {
            iqd::each<2>([&](auto g) SYCL_ESIMD_FUNCTION {
                constexpr int G = g, L = 2 * STEP + G, UP = T == GGML_IQ1_M ? 11 - 4 * L : 11 - 3 * L;
                const U16 ix = and_bits(merge_bits(shift_left<3 - 8 * L>(f.q), shift_left<UP>(f.qh), 0x7ffu), 0x3ff8u);
                U16 s = T == GGML_IQ1_M ? U16(f.qh << uint32_t(28 - 4 * L)) : U16(f.qh << 16u);   // the sign on top
                const U16 two = and_bits(U16(es::simd<int32_t, 16>(s.template bit_cast_view<int32_t>()) >> 31), 0x02020202u);
                es::simd<uint32_t, 32> v = es::slm_gather<uint32_t, 32, 2>(ix);
                iqd::each<2>([&](auto h) SYCL_ESIMD_FUNCTION { put(2 * G + h, U16(U16(v.template select<16, 1>(h * 16)) - two) ^ 0x80808080u); });
            });
        } else if constexpr (T == GGML_Q2_0) {   // c - 1
            const U16 v = f.q.template select<16, 1>(STEP * 16);
            iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION { put(j, U16(spread4(U16(v >> uint32_t(8 * j))) + 0x7f7f7f7fu) ^ 0x80808080u); });
        } else {
            static_assert(T == GGML_IQ4_XS);
            iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
                constexpr int J = j, H = 4 * STEP;
                const U16 v = f.q.template select<16, 1>(J * 16);
                es::simd<uint32_t, 32> ix;   // (code of byte 0 + 16 * code of byte 1) * 2, then of bytes 2 and 3
                ix.template select<16, 1>(0) = and_bits(merge_bits(shift_left<1 - H>(v), shift_left<-3 - H>(v), 0x1fu), 0x1feu);
                ix.template select<16, 1>(16) = and_bits(merge_bits(shift_left<-15 - H>(v), shift_left<-19 - H>(v), 0x1fu), 0x1feu);
                es::simd<uint32_t, 32> two = es::slm_gather<uint16_t, 32>(ix);
                put(J, U16(two.template select<16, 1>(0)) | U16(U16(two.template select<16, 1>(16)) << 16u));
            });
        }
    }
};
// (q + 4 hbit - 4) (32 - s) times -d.
template <>
struct Codes<GGML_Q3_K> {
    static constexpr int TILE = int(k23fast::tile_dw(GGML_Q3_K)), LUT_DW = 0;
    static constexpr uint32_t GRID_BYTES = 0;
    static constexpr bool TWO = false, MINS = false;
    kd::Fmt<GGML_Q3_K> f;
    int ib_;
    ESIMD_INLINE void read(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION { f.read(t, ib), ib_ = ib; }
    template <int STEP> ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return -f.d; }
    template <int> ESIMD_INLINE static void grid(const uint32_t*, int) SYCL_ESIMD_FUNCTION {}
    template <int STEP>
    ESIMD_INLINE void unpack(Bytes& w) SYCL_ESIMD_FUNCTION {
        const int sub = 2 * ib_ + STEP, byte = 8 * (sub & 3);
        const U16 sc = kd::and_bits(kd::merge_bits(f.lo >> uint32_t(byte + 4 * (sub >> 3)), (f.hi >> uint32_t(byte + 2 * (sub >> 2))) << 4u, 15u), 63u);
        const U16 minus = 32u - sc;
        iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
            const U16 v = kd::and_bits(U16(f.c.template select<16, 1>((STEP * 4 + j) * 16)), 0x07070707u);
            w.template select<16, 1>((STEP * 4 + j) * 16) = U16(U16(U16(v - 0x04040404u) * minus) + 0x80808080u) ^ 0x80808080u;
        });
    }
};
// s q times d, and the mins on the sums of x.
template <>
struct Codes<GGML_Q2_K> {
    static constexpr int TILE = int(k23fast::tile_dw(GGML_Q2_K)), LUT_DW = 0;
    static constexpr uint32_t GRID_BYTES = 0;
    static constexpr bool TWO = false, MINS = true;
    kd::Fmt<GGML_Q2_K> f;
    int ib_;
    ESIMD_INLINE void read(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION { f.read(t, ib), ib_ = ib; }
    template <int STEP> ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return F16(f.dd.bit_cast_view<hf>().select<16, 2>(0)); }
    template <int STEP> ESIMD_INLINE F16 minus_min(int ib) SYCL_ESIMD_FUNCTION { return f.template minus_min<STEP>(ib); }
    template <int> ESIMD_INLINE static void grid(const uint32_t*, int) SYCL_ESIMD_FUNCTION {}
    template <int STEP>
    ESIMD_INLINE void unpack(Bytes& w) SYCL_ESIMD_FUNCTION {
        const U16 times = kd::and_bits(f.sc >> uint32_t(8 * (2 * (ib_ & 1) + STEP)), 15u);
        iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
            w.template select<16, 1>((STEP * 4 + j) * 16) = U16(kd::and_bits(U16(f.c.template select<16, 1>((STEP * 4 + j) * 16)), 0x03030303u) * times);
        });
    }
};

// The FP16 decoders of DpasKernel behind the same names.
template <uint32_t T>
struct Halves {
    static constexpr bool K23 = is_k23(T);
    template <bool B, uint32_t U> struct Pick { using F = iqd::Fmt<U>; static constexpr int LUT = F::LUT_DW; static constexpr bool TWO = F::TWO_SCALES, MINS = false; };
    template <uint32_t U> struct Pick<true, U> { using F = kd::Fmt<U>; static constexpr int LUT = 0; static constexpr bool TWO = true, MINS = F::MINS; };
    using P = Pick<K23, T>;
    static constexpr int TILE = int(K23 ? k23fast::tile_dw(T) : iqfast::tile_dw(T)), LUT_DW = P::LUT;
    static constexpr bool TWO = P::TWO, MINS = P::MINS, PACK = iqd::packed_grid(T);
    static constexpr uint32_t GRID_BYTES = uint32_t(LUT_DW) * (PACK ? 1 : 4);
    typename P::F f;
    ESIMD_INLINE void read(const uint32_t* t, int ib) SYCL_ESIMD_FUNCTION {
        if constexpr (K23) f.read(t, ib);
        else f.block(t), f.iblock(t, ib);
    }
    template <int THREADS> ESIMD_INLINE static void grid(const uint32_t* g, int tid) SYCL_ESIMD_FUNCTION { iqd::grid_to_slm<LUT_DW, THREADS, PACK>(g, tid); }
};

struct Args {
    const uint32_t *W, *grid;
    const uint8_t* x;       // PackLayout
    size_t scales, sums;
    float* y;
    int M, N, K, groups;    // groups: of the launch. Group g has bands g, g + groups, ..
};

// Partial sums go through SLM as [row][thread][16 columns of y].
template <uint32_t T, int MT, int WK, Arith A, int SR = (WK > 4 ? 2 : WK > 2 ? 8 : MT)>   // SR: rows of x whose sums are in SLM at a time
struct SplitKernel : Props {
    static constexpr bool I8 = A == Arith::int8;
    using D = std::conditional_t<I8, Codes<T>, Halves<T>>;
    static constexpr int WG = 8 * WK, TILE = D::TILE, AHEAD = 3;
    static constexpr uint32_t SUMS = D::GRID_BYTES, SLM = SUMS + SR * WG * 64;
    static_assert(SR > 0 && MT % SR == 0);   // or the last MT % SR rows of x would get no y
    static_assert(WG <= 64 && WG >= SR && (MT == 8 || MT == 16) && SLM <= uint32_t(WG) * 2048 && SLM <= (WG > 32 ? 65536 : 32768));
    Args a;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(0)), ib = id & 7, part = id >> 3, nb = a.K / 256, bands = a.N / 16;
        // Floor-partitioned WK over nb = K/256 blocks (exact disjoint union [0, nb); e.g. 13/13 for K=6656 WK=2, 6/7/6/7 for WK=4, 19/20/19/20 for down).
        const int b0 = nb * part / WK, b1 = nb * (part + 1) / WK;
        const auto tile_at = [&](int band, int b) SYCL_ESIMD_FUNCTION { return a.W + (size_t(band) * size_t(nb) + size_t(b)) * TILE; };
        const auto prefetch = [&](int band, int b) SYCL_ESIMD_FUNCTION {   // past the end of this band: the next one
            if (b >= b1) b -= b1 - b0, band += a.groups;
            if (band < bands && b < b1) iqd::prefetch_piece<TILE>(tile_at(band, b), ib, !iqd::long_k(a.K));
        };
        int band = int(it.get_group(0));
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i)
            if (b0 + i < b1) prefetch(band, b0 + i);
        D::template grid<WG>(a.grid, id);
        #pragma unroll 1
        for (bool first = true; band < bands; band += a.groups, first = false) {
            es::simd<float, MT * 16> acc = 0.0f;
            #pragma unroll 1
            for (int b = b0; b < b1; ++b) {
                prefetch(band, b + AHEAD);
                D d;
                d.read(tile_at(band, b), ib);
                step(d, b * 8 + ib, ib, acc);
            }
            iqd::each<MT / SR>([&](auto h) SYCL_ESIMD_FUNCTION {
                constexpr int M0 = h * SR;
                if (M0 > 0 || !first) es::barrier();   // the sums that are there have been read
                #pragma unroll
                for (int m = 0; m < SR; ++m)
                    es::slm_block_store<float, 16>(SUMS + uint32_t(m * WG + id) * 64u, F16(acc.template select<16, 1>((M0 + m) * 16)));
                es::barrier();
                const int rows = std::min(SR, a.M - M0);
                if (id < rows) {
                    F16 y;
                    if constexpr (WG <= 32) {
                        es::simd<float, WG * 16> v;
                        #pragma unroll
                        for (int l = 0; l < WG / 4; ++l) v.template select<64, 1>(l * 64) = es::slm_block_load<float, 64>(SUMS + uint32_t(id * WG + l * 4) * 64u);
                        y = iqd::fold<WG>(v);
                    } else {   // 16 threads at a time, then the sums of those: 16 registers and not 64
                        static_assert(WG % 32 == 0);
                        es::simd<float, WG> part;
                        iqd::each<WG / 16>([&](auto c) SYCL_ESIMD_FUNCTION {
                            constexpr int C = c;
                            es::simd<float, 256> v;
                            #pragma unroll
                            for (int l = 0; l < 4; ++l) v.template select<64, 1>(l * 64) = es::slm_block_load<float, 64>(SUMS + uint32_t(id * WG + C * 16 + l * 4) * 64u);
                            part.template select<16, 1>(C * 16) = iqd::fold<16>(v);
                        });
                        y = iqd::fold<WG / 16>(part);
                    }
                    es::block_store<float, 16>(a.y + size_t(M0 + id) * a.N + size_t(band) * 16, F16(y + 0.0f));
                }
            });
        }
    }
    template <int B>
    ESIMD_INLINE static es::simd<uint32_t, B / 4> bytes(const void* p) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, B / 4> v;
        iqd::each<B / 256>([&](auto i) SYCL_ESIMD_FUNCTION {
            v.template select<64, 1>(i * 64) = es::block_load<uint32_t, 64>(static_cast<const uint32_t*>(p) + i * 64, kCached);
        });
        return v;
    }
    ESIMD_INLINE void step(D& d, int block, int ib, es::simd<float, MT * 16>& acc) const SYCL_ESIMD_FUNCTION {
        es::simd<float, MT * 2> sum;
        if constexpr (D::MINS) sum = es::block_load<float, MT * 2>(reinterpret_cast<const float*>(a.x + a.sums) + size_t(block) * MT * 2, kCached);
        if constexpr (I8) {
            es::simd<uint32_t, MT * 8> xv = bytes<MT * 32>(a.x + size_t(block) * MT * 32);
            const es::simd<float, MT> s = es::block_load<float, MT>(reinterpret_cast<const float*>(a.x + a.scales) + size_t(block) * MT,
                es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<32>});
            Bytes w;
            d.template unpack<0>(w);
            d.template unpack<1>(w);
            if constexpr (D::TWO) {
                Bytes v = 0u;
                v.template select<64, 1>(0) = w.template select<64, 1>(0);
                w.template select<64, 1>(0) = 0u;
                mac(acc, v, xv, d.template scale<0>(ib), s);
                mac(acc, w, xv, d.template scale<1>(ib), s);
            } else {
                mac(acc, w, xv, d.template scale<0>(ib), s);
            }
        } else {
            iqd::Vnni w0, w1;
            es::simd<uint32_t, MT * 16> xv = bytes<MT * 64>(a.x + size_t(block) * MT * 64);
            auto h = xv.template bit_cast_view<hf>();
            d.f.template unpack<0>(w0);
            d.f.template unpack<1>(w1);
            const F16 s0 = d.f.template scale<0>(ib), s1 = d.f.template scale<1>(ib);
            iqd::each<MT / 8>([&](auto j) SYCL_ESIMD_FUNCTION {
                constexpr int J = j;
                es::simd<float, 128> p = xmx::dpas<8, 8, float>(w0, es::simd<hf, 128>(h.template select<128, 1>(J * 128)));
                if constexpr (D::TWO) {
                    add(acc, p, s0, J);
                    p = xmx::dpas<8, 8, float>(w1, es::simd<hf, 128>(h.template select<128, 1>(MT * 16 + J * 128)));
                } else {
                    p = xmx::dpas<8, 8, float>(p, w1, es::simd<hf, 128>(h.template select<128, 1>(MT * 16 + J * 128)));
                }
                add(acc, p, s1, J);
            });
        }
        if constexpr (D::MINS)
            iqd::each<2>([&](auto e) SYCL_ESIMD_FUNCTION {
                constexpr int S = e;
                F16 n;
                if constexpr (I8) n = d.template minus_min<S>(ib);
                else n = d.f.template minus_min<S>(ib);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    auto y = acc.template select<16, 1>(m * 16);
                    y = esx::fma(n, F16(sum.template replicate_w<16, 1>(S * MT + m)), F16(y));
                }
            });
    }
    ESIMD_INLINE static void add(es::simd<float, MT * 16>& acc, es::simd<float, 128> p, F16 s, int j) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            auto y = acc.template select<16, 1>((j * 8 + i) * 16);
            y = esx::fma(s, F16(p.template select<16, 1>(i * 16)), F16(y));
        }
    }
    // acc += s * (d * dot). The first fma rounds d * dot once and takes the bias out.
    ESIMD_INLINE static void mac(es::simd<float, MT * 16>& acc, Bytes& w, es::simd<uint32_t, MT * 8>& x, F16 d, es::simd<float, MT> s) SYCL_ESIMD_FUNCTION {
        const F16 off = d * -kBiasF;
        iqd::each<MT / 8>([&](auto j) SYCL_ESIMD_FUNCTION {
            constexpr int J = j;
            es::simd<uint32_t, 64> xj = x.template select<64, 1>(J * 64);
            es::simd<int32_t, 128> i = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(es::simd<int32_t, 128>(kBias),
                es::simd<int8_t, 512>(w.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(xj.template bit_cast_view<int8_t>()));
            auto f = i.template bit_cast_view<float>();
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const F16 p = esx::fma<float, 16>(F16(f.template select<16, 1>(r * 16)), d, off);
                auto y = acc.template select<16, 1>((J * 8 + r) * 16);
                y = esx::fma<float, 16>(p, F16(s.template replicate_w<16, 1>(J * 8 + r)), F16(y));
            }
        });
    }
};
} // namespace dev

template <Arith A>
inline sycl::event launch_pack(sycl::queue& q, const float* x, void* room, int M, int K) {
    const PackLayout l = pack_layout(M, K, A);
    const auto go = [&]<int MT>() {
        return q.parallel_for(sycl::nd_range<1>(size_t(K / 32), 8), dev::PackKernel<MT, A>{{}, x, static_cast<uint8_t*>(room), l.scales, l.sums, M, K});
    };
    return M <= 8 ? go.template operator()<8>() : go.template operator()<16>();
}
inline sycl::event launch_pack_both(sycl::queue& q, const float* x, void* room, int M, int K) {
    const PackLayout i8 = pack_layout(M, K, Arith::int8), f16 = pack_layout(M, K, Arith::fp16);
    uint8_t* const p = static_cast<uint8_t*>(room);
    const auto go = [&]<int MT>() {
        return q.parallel_for(sycl::nd_range<1>(size_t(K / 32), 8),
                              dev::PackBothKernel<MT>{{}, x, p, p + both_fp16_at(M, K), i8.scales, i8.sums, f16.sums, M, K});
    };
    return M <= 8 ? go.template operator()<8>() : go.template operator()<16>();
}
template <uint32_t T, int MT, int WK, Arith A, class Kernel = dev::SplitKernel<T, MT, WK, A>>
inline sycl::event launch_split(sycl::queue& q, const uint32_t* grid, const void* w, const void* room, float* y, int M, int N, int K) {
    const PackLayout l = pack_layout(M, K, A);
    const int groups = std::min(N / 16, kThreads / Kernel::WG);
    return q.parallel_for(sycl::nd_range<1>(size_t(groups) * Kernel::WG, Kernel::WG),
                          Kernel{{}, {static_cast<const uint32_t*>(w), grid, static_cast<const uint8_t*>(room), l.scales, l.sums, y, M, N, K, groups}});
}
template <uint32_t T, Arith A>
inline sycl::event launch_auto(sycl::queue& q, const uint32_t* grid, const void* w, const void* room, float* y, int M, int N, int K) {
    const bool two = two_teams(N);
    if (M <= 8) return two ? launch_split<T, 8, 2, A>(q, grid, w, room, y, M, N, K) : launch_split<T, 8, 4, A>(q, grid, w, room, y, M, N, K);
    return two ? launch_split<T, 16, 2, A>(q, grid, w, room, y, M, N, K) : launch_split<T, 16, 4, A>(q, grid, w, room, y, M, N, K);
}
// false: nothing was launched, and `kept` is as it was. A template, so that a program that does not call it gets no kernels.
// Only: the types it takes and has kernels for, for tests. None named: all.
template <uint32_t... Only>
inline bool try_launch(sycl::queue& q, const iqfast::MuseIquantLuts& l, const Request& r, PackKey& kept, V2Stats* stats = nullptr) {
    if (!q.is_in_order() || !can_launch(r) || (sizeof...(Only) > 0 && ((r.type != Only) && ...))) return false;
    const bool k23 = is_k23(r.type);
    if (!k23 && (!l.base || (l.bound && (l.ctx != q.get_context() || l.dev != q.get_device())))) return false;
    if (l.base && (!l.bound || (l.ctx == q.get_context() && l.dev == q.get_device()))) {
        const size_t pack = room_used(r), y_bytes = size_t(r.M) * size_t(r.N) * 4;
        if (overlap(r.room, pack, l.base, iqfast::MuseIquantLuts::kBytes) || overlap(r.y, y_bytes, l.base, iqfast::MuseIquantLuts::kBytes)) return false;
    }
    const Arith a = arith_of(r.type);
    const PackKey key{r.x, r.room, r.M, r.K, a, r.both};
    PackKey had = kept;
    if (r.both) had.arith = a;   // it has both, whichever the last launch took
    const bool hit = had == key, saved = hit && kept.arith != a;
    if (!hit) {
        kept = {};
        if (r.both) prof_emit(launch_pack_both(q, r.x, r.room, r.M, r.K));
        else prof_emit(a == Arith::int8 ? launch_pack<Arith::int8>(q, r.x, r.room, r.M, r.K) : launch_pack<Arith::fp16>(q, r.x, r.room, r.M, r.K));
    }
    kept = key;
    const void* const px = static_cast<const uint8_t*>(r.room) + (r.both && a == Arith::fp16 ? both_fp16_at(r.M, r.K) : 0);
    const auto go = [&]<uint32_t T>() {
        if constexpr (sizeof...(Only) == 0 || ((T == Only) || ...)) {
            prof_emit(launch_auto<T, arith_of(T)>(q, k23 ? nullptr : l.grid(T), r.w, px, r.y, r.M, r.N, r.K));
        }
    };
    const bool ok = k23 ? k23fast::with_type(r.type, go) : iqfast::with_type(r.type, go);
    if (ok && stats) stats->dispatches += r.both, stats->packs_saved += saved;
    return ok;
}
#endif
} // namespace b70::muse::iqm16
