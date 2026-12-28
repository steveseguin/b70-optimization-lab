#pragma once
// Wave-30A. Register-tiled ESIMD prefill (M > 8) of the raw Q8_0 projections and the Q5_K shared expert of DeepSeek V4.1
// Lossless. Every (row, token) output has the bits of the M = 1 kernels: the kernels keep their lane map, their FP32
// operation order, their sub-group reduction tree and their clamped SwiGLU
// (xe2_dsv41_lossless_q8_0.hpp, xe2_dsv41_lossless_q5k.hpp, xe2_dsv41_lossless_shexp.hpp). For Q8_0 that is mul, mul, add,
// mad per lane, token and row: four FP32 instructions for two MACs, so 11.5 TFLOP/s is the limit of any exact kernel here.
//
// What changes is where the operands live. One thread owns R rows x MT tokens with all R * MT * 16 lane accumulators in
// registers, and reads the tokens' next 32 (Q8_0) or 64 (Q5_K) columns and the rows' next block with 2D block loads. There
// is no SLM stage and no barrier: the threads of a work-group read the same tokens, so the L1 serves them. Tokens >= M
// lie below the 2D surfaces: they read as zero and their stores are dropped.
//
// Each try_* returns false before anything is submitted; the caller then runs its previous kernel.
// B70_DSV41_LL_PF_FAST=0 turns every try_* off.
//
// Wave-43A: raw Q6_K (wq_b, wo_b, wq_a, wo_a, dual QKV, engram_kv) with the bits of xe2_dsv41_lossless_q6k.hpp. Here a
// register holds 16 tokens of one lane, not 16 lanes of one token: transposed 2D loads deliver the columns in that shape,
// weights and scales are broadcast scalars, and the lane reduction is a vector tree. B70_DSV41_LL_PF_FAST_Q6K=0 turns only
// these off.
#include "gguf.hpp"
#include "platform.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::dsv41_ll_pf_fast {

enum class Family : int { wq_b = 0, wo_b, sh_down, wq_a, wo_a, shexp, dual_qkv, q5k_shexp, q5k_sh_down, none,
                          q6k_wq_b, q6k_wo_b, q6k_wq_a, q6k_wo_a, q6k_dual_qkv, q6k_engram };
enum class Mode : int { automatic = 0, off = 1, on = 2 };

inline constexpr int kMaxM = 512;
inline constexpr int kFf = 2304, kEmbd = 5120, kQa = 1280, kKv = 512;
inline constexpr int kWoaK = 4096, kWoaN = 1024, kWoaGroups = 8;

// Smallest M that takes the new kernel; never below the M from which the launcher ran a single prefill launch before
// (q8pf::min_m, kpf::min_m), because that launch is the baseline of the cold-DRAM ABBA (test_w30a_dsv41_ll_pf_fast_gpu).
// 0 = never.
inline constexpr int min_m(Family f) noexcept {
    switch (f) {
        case Family::wq_b: case Family::wo_b: case Family::sh_down: case Family::wo_a: return 17;
        case Family::wq_a: case Family::dual_qkv: case Family::q5k_shexp: return 32;
        case Family::shexp: case Family::q5k_sh_down: return 64;
        // Wave-43A, against the Q6_K prefill launch: tiles of 16 tokens lose at 17 for the short row counts, and engram_kv
        // had no single launch below 256 (kpf::min_m).
        case Family::q6k_wq_b: case Family::q6k_wo_a: return 17;
        case Family::q6k_dual_qkv: return 24;
        case Family::q6k_wo_b: case Family::q6k_wq_a: return 32;
        case Family::q6k_engram: return 256;
        default: return 0;
    }
}
// The fifth 16-token tile of dual QKV starts a second wave of threads: 0.93x until it is full.
inline constexpr bool in_gap(Family f, int M) noexcept { return f == Family::q6k_dual_qkv && M > 64 && M < 80; }

inline constexpr Family q8_multi_family(int N, int K) noexcept {
    return N == 32768 && K == 1280 ? Family::wq_b
         : N == 5120 && K == 8192 ? Family::wo_b
         : N == 5120 && K == kFf ? Family::sh_down
         : N == kQa && K == kEmbd ? Family::wq_a : Family::none;
}
inline constexpr size_t q8_rb(int K) noexcept { return size_t(K / 32) * 34; }
inline constexpr size_t q5_rb(int K) noexcept { return size_t(K / 256) * 176; }
inline constexpr bool is_q6k(Family f) noexcept { return int(f) > int(Family::none); }
inline constexpr Family q6k_multi_family(int N, int K) noexcept {
    return N == 32768 && K == 1280 ? Family::q6k_wq_b
         : N == 5120 && K == 8192 ? Family::q6k_wo_b
         : N == kQa && K == kEmbd ? Family::q6k_wq_a
         : N == 25600 && K == 6144 ? Family::q6k_engram : Family::none;
}
inline constexpr size_t q6_rb(int K) noexcept { return size_t(K / 256) * 210; }

inline bool env_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_FAST");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}
inline bool q6k_env_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_FAST_Q6K");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on && env_enabled();
#endif
}
// Wave-49B: barrier-free, zero-SLM Q6_K activation double-buffer (default ON, exact "0" W48 rollback).
inline bool q6_v2_enabled() noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_Q6_V2");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}
inline Mode& mode_override() noexcept {
    static thread_local Mode mode = Mode::automatic;
    return mode;
}
// Thread-local A/B override for tests (nests; restores on exit).
class ModeScope {
public:
    explicit ModeScope(Mode mode) noexcept : prev_(mode_override()) { mode_override() = mode; }
    ~ModeScope() { mode_override() = prev_; }
    ModeScope(const ModeScope&) = delete;
    ModeScope& operator=(const ModeScope&) = delete;

private:
    Mode prev_;
};
inline bool selected(Family f, int M) noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    (void)f; (void)M;
    return false;
#else
    if (f == Family::none || M <= 8 || M > kMaxM) return false;
    if (mode_override() != Mode::automatic) return mode_override() == Mode::on;
    const int m = min_m(f);
    return m > 0 && M >= m && !in_gap(f, M) && (is_q6k(f) ? q6k_env_enabled() : env_enabled());
#endif
}

struct Range {
    const void* p;
    size_t bytes;
};
// Non-null, 64-byte aligned (2D block surfaces), no address overflow, every pair disjoint.
template <size_t C>
inline bool ranges_ok(const Range (&r)[C]) noexcept {
    for (size_t i = 0; i < C; ++i) {
        const uintptr_t a = uintptr_t(r[i].p);
        if (!a || (a & 63u) || !r[i].bytes || r[i].bytes > UINTPTR_MAX - a) return false;
        for (size_t j = 0; j < i; ++j) {
            const uintptr_t b = uintptr_t(r[j].p);
            if (a < b + r[j].bytes && b < a + r[i].bytes) return false;
        }
    }
    return true;
}
inline constexpr size_t f32_bytes(int M, int pitch) noexcept { return size_t(M) * size_t(pitch) * sizeof(float); }
inline constexpr bool m_ok(bool in_order, int M) noexcept { return in_order && M > 8 && M <= kMaxM; }

inline bool q8_multi_ok(bool in_order, const void* w, const void* x, const void* y, int M, int N, int K) noexcept {
    if (!m_ok(in_order, M) || q8_multi_family(N, K) == Family::none) return false;
    const Range r[] = {{w, size_t(N) * q8_rb(K)}, {x, f32_bytes(M, K)}, {y, f32_bytes(M, N)}};
    return ranges_ok(r);
}
inline bool q8_woa_ok(bool in_order, const void* w, const void* x, const void* y, int M) noexcept {
    if (!m_ok(in_order, M)) return false;
    const Range r[] = {{w, size_t(kWoaGroups * kWoaN) * q8_rb(kWoaK)}, {x, f32_bytes(M, kWoaGroups * kWoaK)},
                       {y, f32_bytes(M, kWoaGroups * kWoaN)}};
    return ranges_ok(r);
}
inline bool q8_qkv_ok(bool in_order, const void* wq, const void* wkv, const void* x, const void* qa, const void* kv,
                      int M) noexcept {
    if (!m_ok(in_order, M)) return false;
    const Range r[] = {{wq, size_t(kQa) * q8_rb(kEmbd)}, {wkv, size_t(kKv) * q8_rb(kEmbd)}, {x, f32_bytes(M, kEmbd)},
                       {qa, f32_bytes(M, kQa)}, {kv, f32_bytes(M, kKv)}};
    return ranges_ok(r);
}
inline bool shexp_ok(bool in_order, size_t rb, const void* gate, const void* up, const void* x, const void* y, float limit,
                     int M, int FF, int K) noexcept {
    if (!m_ok(in_order, M) || FF != kFf || K != kEmbd || !(limit > 0.0f) || !std::isfinite(limit)) return false;
    const Range r[] = {{gate, size_t(FF) * rb}, {up, size_t(FF) * rb}, {x, f32_bytes(M, K)}, {y, f32_bytes(M, FF)}};
    return ranges_ok(r);
}
inline bool q5_multi_ok(bool in_order, const void* w, const void* x, const void* y, int M, int N, int K) noexcept {
    if (!m_ok(in_order, M) || N != kEmbd || K != kFf) return false;
    const Range r[] = {{w, size_t(N) * q5_rb(K)}, {x, f32_bytes(M, K)}, {y, f32_bytes(M, N)}};
    return ranges_ok(r);
}
inline bool q6_multi_ok(bool in_order, const void* w, const void* x, const void* y, int M, int N, int K) noexcept {
    if (!m_ok(in_order, M) || q6k_multi_family(N, K) == Family::none) return false;
    const Range r[] = {{w, size_t(N) * q6_rb(K)}, {x, f32_bytes(M, K)}, {y, f32_bytes(M, N)}};
    return ranges_ok(r);
}
inline bool q6_woa_ok(bool in_order, const void* w, const void* x, const void* y, int M) noexcept {
    if (!m_ok(in_order, M)) return false;
    const Range r[] = {{w, size_t(kWoaGroups * kWoaN) * q6_rb(kWoaK)}, {x, f32_bytes(M, kWoaGroups * kWoaK)},
                       {y, f32_bytes(M, kWoaGroups * kWoaN)}};
    return ranges_ok(r);
}
inline bool q6_qkv_ok(bool in_order, const void* wq, const void* wkv, const void* x, const void* qa, const void* kv,
                      int M) noexcept {
    if (!m_ok(in_order, M)) return false;
    const Range r[] = {{wq, size_t(kQa) * q6_rb(kEmbd)}, {wkv, size_t(kKv) * q6_rb(kEmbd)}, {x, f32_bytes(M, kEmbd)},
                       {qa, f32_bytes(M, kQa)}, {kv, f32_bytes(M, kKv)}};
    return ranges_ok(r);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

struct Args {
    const uint8_t *w0, *w1;   // weights; gate and up for a shared expert, wq_a and wkv for dual QKV
    const float* x;
    float *y0, *y1;           // y1: wkv output
    int M, N, K, x_pitch, y_pitch;
    float limit;              // the SwiGLU clamp; 1.0f, opaque likewise, for Q6_K
    float zero;               // + 0.0f, opaque to the compiler, which would otherwise drop the final addition
};

// Launch geometry. Threads per work-group read the same MT tokens; `band` row blocks run over every token tile before
// the next band starts, so the band's weights come from L2 after the first tile.
template <int MT_, int R_, int WGT_, int BAND_>
struct Cfg {
    static constexpr int MT = MT_, R = R_, WGT = WGT_, BAND = BAND_;
};
struct Swizzle {
    uint32_t mtiles, band, blocks;
    void at(uint32_t g, int& block, int& tile) const {
        const uint32_t span = band * mtiles, grp = g / span, first = grp * band;
        const uint32_t left = blocks - first, width = left < band ? left : band, in = g - grp * span;
        block = int(first + in % width);
        tile = int(in / width);
    }
};
inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}

// sycl::exp of the SPMD kernels, bit for bit (es::exp is not): dsv41_f32_fast::exp_spmd.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_spmd(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    es::simd<float, N> log2e = sycl::bit_cast<float>(0x3FB8AA3Bu);
    es::simd<float, N> ln2hi = sycl::bit_cast<float>(0xBF317200u), ln2lo = sycl::bit_cast<float>(0xB5BFBE8Eu);
    es::simd<float, N> w = es::trunc<float>(es::simd<float, N>(x * log2e));
    es::simd<float, N> f = esx::fma(w, ln2lo, esx::fma(w, ln2hi, x));
    es::simd<float, N> r = es::exp2(w) * es::exp2(es::simd<float, N>(f * log2e));
    r.merge(0.0f, x < -105.0f);
    r.merge(sycl::bit_cast<float>(0x7f800000u), x > 105.0f);
    return r;
}
// (gg / (1 + exp(-gg))) * uu with gg = min(g, limit), uu = max(-limit, min(u, limit)).
template <int N>
ESIMD_INLINE es::simd<float, N> swiglu(es::simd<float, N> g, es::simd<float, N> u, float limit) SYCL_ESIMD_FUNCTION {
    g = es::min<float>(g, es::simd<float, N>(limit));
    u = es::max<float>(es::simd<float, N>(-limit), es::simd<float, N>(es::min<float>(u, es::simd<float, N>(limit))));
    es::simd<float, N> den = exp_spmd<N>(es::simd<float, N>(-g)) + 1.0f;
    return es::simd<float, N>(es::div_ieee(g, den)) * u;
}
// reduce_over_group(plus<float>) of a 16-lane sub-group.
ESIMD_INLINE float reduce16(es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
    es::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
    es::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
    es::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
    return c[0] + c[1];
}
ESIMD_INLINE float reduce8(es::simd<float, 8> a) SYCL_ESIMD_FUNCTION {
    es::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
    es::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
    return c[0] + c[1];
}

// Row-major surface of 2D block loads.
struct Surface {
    const void* p;
    unsigned width, height, pitch;   // each minus one
};
template <class T, int W, int H>
ESIMD_INLINE auto load2d(const Surface& s, int col, int row) SYCL_ESIMD_FUNCTION {
    return esx::lsc_load_2d<T, W, H, 1, false, false>(static_cast<const T*>(s.p), s.width, s.height, s.pitch, col, row);
}
// v[tok * R + r] -> y[tok][row0 + r]; tokens >= M are below the surface.
template <int MT, int R>
ESIMD_INLINE void store_tile(float* y, int pitch, int M, int row0, int m0, es::simd<float, MT * R> v) SYCL_ESIMD_FUNCTION {
    static_assert(MT % 8 == 0);
    const unsigned pb = unsigned(pitch) * 4u - 1u;
#pragma unroll
    for (int h = 0; h < MT; h += 8)
        esx::lsc_store_2d<float, R, 8>(y, pb, unsigned(M) - 1u, pb, row0, m0 + h,
                                       es::simd<float, 8 * R>(v.template select<8 * R, 1>(h * R)));
}

// ---- Q8_0: acc = fma(d, w0 * x0 + w1 * x1, acc), blocks b = 0 .. K / 32 - 1 in order. ----
// Half-pairs: lane l owns columns 2 l, 2 l + 1 (GemvMRKernel) or l, l + 16 (gemv_kpar, the wkv rows).
template <int MT, bool KPAR>
struct Q8X {
    es::simd<float, MT * 16> x0, x1;
    ESIMD_INLINE void load(const Surface& s, int b, int m0) SYCL_ESIMD_FUNCTION {
        if constexpr (KPAR) {
            x0 = load2d<float, 16, MT>(s, b * 32, m0);
            x1 = load2d<float, 16, MT>(s, b * 32 + 16, m0);
        } else {
            es::simd<uint32_t, MT * 16> lo = load2d<uint32_t, 16, MT>(s, b * 32, m0);
            es::simd<uint32_t, MT * 16> hi = load2d<uint32_t, 16, MT>(s, b * 32 + 16, m0);
            auto e = x0.template bit_cast_view<uint32_t>();
            auto o = x1.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                e.template select<8, 1>(m * 16) = lo.template select<8, 2>(m * 16);
                e.template select<8, 1>(m * 16 + 8) = hi.template select<8, 2>(m * 16);
                o.template select<8, 1>(m * 16) = lo.template select<8, 2>(m * 16 + 1);
                o.template select<8, 1>(m * 16 + 8) = hi.template select<8, 2>(m * 16 + 1);
            }
        }
    }
};
template <int R, bool KPAR>
struct Q8W {
    es::simd<float, R * 16> w0, w1;
    es::simd<float, R> d;
    // 2D loads start on a dword: block b starts there when b is even and one uint16 later when it is odd.
    template <int ODD>
    ESIMD_INLINE void load(const Surface& s, int b, int row0) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, R * 16> dw = load2d<uint32_t, 16, R>(s, (b * 17) >> 1, row0);
        auto q = dw.template bit_cast_view<uint16_t>();
#pragma unroll
        for (int r = 0; r < R; ++r) {
            d.template select<1, 1>(r) = es::simd<sycl::half, 1>(
                q.template select<1, 1>(r * 32 + ODD).template bit_cast_view<sycl::half>());
            es::simd<int8_t, 32> c = q.template select<16, 1>(r * 32 + ODD + 1).template bit_cast_view<int8_t>();
            w0.template select<16, 1>(r * 16) = c.template select<16, KPAR ? 1 : 2>(0);
            w1.template select<16, 1>(r * 16) = c.template select<16, KPAR ? 1 : 2>(KPAR ? 16 : 1);
        }
    }
};
// One block of R rows x T tokens; the tokens are G .. G + T - 1 of the accumulators' MT.
template <int G, int T, int MT, int R, bool KPAR>
ESIMD_INLINE void q8_step(es::simd<float, MT * 16> (&acc)[R], Q8X<T, KPAR>& x, Q8W<R, KPAR>& w) SYCL_ESIMD_FUNCTION {
    constexpr int S = 4;   // tokens per scheduling group
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int g = 0; g < T; g += S) {
            es::simd<float, S * 16> a, b;
#pragma unroll
            for (int m = 0; m < S; ++m)
                a.template select<16, 1>(m * 16) =
                    w.w0.template select<16, 1>(r * 16) * x.x0.template select<16, 1>((g + m) * 16);
#pragma unroll
            for (int m = 0; m < S; ++m)
                b.template select<16, 1>(m * 16) =
                    w.w1.template select<16, 1>(r * 16) * x.x1.template select<16, 1>((g + m) * 16);
            a += b;
            const float d = w.d[r];
#pragma unroll
            for (int m = 0; m < S; ++m)
                acc[r].template select<16, 1>((G + g + m) * 16) = esx::fma(
                    es::simd<float, 16>(a.template select<16, 1>(m * 16)), es::simd<float, 16>(d),
                    es::simd<float, 16>(acc[r].template select<16, 1>((G + g + m) * 16)));
        }
}

enum : int { kMulti = 0, kWoa = 1, kShexp = 2, kQkv = 3, kMultiOdd = 4 };

template <int FAM, class C>
struct LlPfFastQ8Kernel {
    static constexpr int MT = C::MT, WGT = C::WGT;
    static constexpr int NA = FAM == kShexp ? 2 : 1;
    static constexpr int R = C::R / NA;                  // output rows per thread; C::R = weight rows per thread
    static constexpr int T = 8;                          // tokens whose columns are in registers at a time
    static constexpr int RK = 4;                         // wkv rows per thread, T tokens per pass
    static constexpr int WG_ROWS = WGT * R;
    static constexpr int QBLOCKS = kQa / WG_ROWS;        // dual QKV: row blocks of wq_a, then those of wkv
    static_assert(MT % T == 0);
    static_assert(FAM != kQkv || (kQa % WG_ROWS == 0 && kKv % (WGT * RK) == 0));
    Args a;
    Swizzle sw;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    static constexpr int blocks(int N) {
        return FAM == kQkv ? QBLOCKS + kKv / (WGT * RK) : N / WG_ROWS;
    }
    // Eight chains of blocks s, s + 8, ... in turn; each chain's sub-group sum is lane s of the final vector, whose
    // lanes 8 .. 15 are + 0.0f.
    ESIMD_INLINE void run_kv(int row0, int m0) const SYCL_ESIMD_FUNCTION {
        const Surface xs{a.x, kEmbd * 4u - 1u, unsigned(a.M) - 1u, kEmbd * 4u - 1u};
        const Surface ws{a.w1, unsigned(q8_rb(kEmbd)) - 1u, kKv - 1u, unsigned(q8_rb(kEmbd)) - 1u};
        es::simd<float, T * 8> part[RK];
        const auto chain = [&]<int ODD>(int s) SYCL_ESIMD_FUNCTION {
            es::simd<float, T * 16> acc[RK];
#pragma unroll
            for (int r = 0; r < RK; ++r) acc[r] = 0.0f;
#pragma unroll 1
            for (int b = s; b < kEmbd / 32; b += 8) {
                Q8X<T, true> x;
                Q8W<RK, true> w;
                x.load(xs, b, m0);
                w.template load<ODD>(ws, b, row0);
                q8_step<0, T, T, RK, true>(acc, x, w);
            }
#pragma unroll
            for (int r = 0; r < RK; ++r)
#pragma unroll
                for (int m = 0; m < T; ++m) {
                    const float p = reduce16(acc[r].template select<16, 1>(m * 16));
                    part[r].template select<1, 1>(m * 8 + s) = p;
                }
        };
#pragma unroll 1
        for (int s = 0; s < 8; s += 2) {
            chain.template operator()<0>(s);
            chain.template operator()<1>(s + 1);
        }
        es::simd<float, T * RK> out;
#pragma unroll
        for (int m = 0; m < T; ++m)
#pragma unroll
            for (int r = 0; r < RK; ++r) {
                es::simd<float, 8> v = part[r].template select<8, 1>(m * 8);
                v += a.zero;
                out[m * RK + r] = reduce8(v) + a.zero;
            }
        store_tile<T, RK>(a.y1, kKv, a.M, row0, m0, out);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int block, tile;
        sw.at(uint32_t(it.get_group(0)), block, tile);
        const int tid = int(it.get_local_id(0)), m0 = tile * MT;
        if constexpr (FAM == kQkv)
            if (block >= QBLOCKS) {
#pragma unroll 1
                for (int g = 0; g < MT; g += T)
                    if (m0 + g < a.M) run_kv((block - QBLOCKS) * (WGT * RK) + tid * RK, m0 + g);
                return;
            }
        const int row0 = block * WG_ROWS + tid * R;
        const float* xb = a.x;
        if constexpr (FAM == kWoa) xb += size_t(row0 / kWoaN) * kWoaK;
        const unsigned rb = unsigned(q8_rb(a.K));
        const Surface xs{xb, unsigned(a.K) * 4u - 1u, unsigned(a.M) - 1u, unsigned(a.x_pitch) * 4u - 1u};
        const Surface ws0{a.w0, rb - 1u, unsigned(a.N) - 1u, rb - 1u};
        const Surface ws1{a.w1, rb - 1u, unsigned(a.N) - 1u, rb - 1u};
        es::simd<float, MT * 16> acc[NA][R];
#pragma unroll
        for (int n = 0; n < NA; ++n)
#pragma unroll
            for (int r = 0; r < R; ++r) acc[n][r] = 0.0f;
        const auto step = [&]<int ODD>(int b) SYCL_ESIMD_FUNCTION {
            Q8W<R, false> w[NA];
            w[0].template load<ODD>(ws0, b, row0);
            if constexpr (NA == 2) w[1].template load<ODD>(ws1, b, row0);
            const auto tokens = [&]<int G>() SYCL_ESIMD_FUNCTION {
                Q8X<T, false> x;
                x.load(xs, b, m0 + G);
#pragma unroll
                for (int n = 0; n < NA; ++n) q8_step<G, T, MT, R, false>(acc[n], x, w[n]);
            };
            tokens.template operator()<0>();
            if constexpr (MT > T) tokens.template operator()<T>();
        };
        const int nb = a.K / 32;   // even for every shape
#pragma unroll 1
        for (int b = 0; b < nb; b += 2) {
            step.template operator()<0>(b);
            step.template operator()<1>(b + 1);
        }
        es::simd<float, MT * R> out[NA];
#pragma unroll
        for (int n = 0; n < NA; ++n)
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r)
                    out[n][m * R + r] = reduce16(acc[n][r].template select<16, 1>(m * 16)) + a.zero;
        if constexpr (NA == 2) out[0] = swiglu<MT * R>(out[0], out[1], a.limit);
        store_tile<MT, R>(a.y0, a.y_pitch, a.M, row0, m0, out[0]);
    }
};

// ---- Q5_K: per superblock and quartet J = 0 .. 3 in order, dot = fma(w3, x3, fma(w2, x2, fma(w1, x1, w0 * x0))),
// acc = fma(-min, x0 + x1 + x2 + x3, fma(scale, dot, acc)). Lane l owns columns
// 256 b + 128 (J / 2) + 64 (l >> 3) + 32 (J % 2) + 4 (l & 7) + 0 .. 3. ----
template <int FAM, class C>
struct LlPfFastQ5Kernel {
    static constexpr int MT = C::MT, WGT = C::WGT;
    static constexpr int NA = FAM == kShexp ? 2 : 1;
    static constexpr int R = C::R / NA, RT = C::R;       // output rows and weight rows per thread
    static constexpr int WG_ROWS = WGT * R;
    Args a;
    Swizzle sw;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }
    static constexpr int blocks(int N) { return N / WG_ROWS; }

    template <int J>
    ESIMD_INLINE void quartet(es::simd<float, MT * 16> (&acc)[RT], int b, int m0, const Surface (&ws)[2],
                              int row0) const SYCL_ESIMD_FUNCTION {
        constexpr int half = J / 2, side = J % 2, S = 4, D = NA == 2 ? 2 : 4;   // tokens per load / per dot group
        // Read again for every quartet (L1 hits), so neither is live in the token loop below.
        es::simd<uint32_t, RT * 16> head, qv;
#pragma unroll
        for (int n = 0; n < NA; ++n) {
            head.template select<R * 16, 1>(n * R * 16) = load2d<uint32_t, 16, R>(ws[n], b * 44, row0);
            qv.template select<R * 16, 1>(n * R * 16) = load2d<uint32_t, 16, R>(ws[n], b * 44 + 12 + half * 16, row0);
        }
        // Scale and minimum of every (row, lane half), in one pass over the rows.
        es::simd<uint32_t, RT> h0 = head.template select<RT, 16>(0), s0 = head.template select<RT, 16>(1),
                               s1 = head.template select<RT, 16>(2), s2 = head.template select<RT, 16>(3);
        auto hf = h0.template bit_cast_view<sycl::half>();
        es::simd<float, RT> d = hf.template select<RT, 2>(0), dmin = hf.template select<RT, 2>(1);
        es::simd<float, RT * 4> sm;   // [row][lane half] scales, then the negated minimums
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            constexpr int sh = 8 * side;
            es::simd<uint32_t, RT> a0 = s0 >> (16 * g + sh), a1 = s1 >> (16 * g + sh), si, mi;
            if constexpr (half) {
                es::simd<uint32_t, RT> a2 = s2 >> (16 * g + sh);
                si = (a2 & 15u) | ((a0 & 0xc0u) >> 2);
                mi = ((a2 >> 4) & 15u) | ((a1 & 0xc0u) >> 2);
            } else {
                si = a0 & 63u;
                mi = a1 & 63u;
            }
            sm.template select<RT, 2>(g) = d * es::simd<float, RT>(si);
            sm.template select<RT, 2>(RT * 2 + g) = -(dmin * es::simd<float, RT>(mi));
        }
        es::simd<float, 64> w[RT];
#pragma unroll
        for (int t = 0; t < RT; ++t) {
            es::simd<uint32_t, 16> hb, q = qv.template select<16, 1>(t * 16);
            hb.template select<8, 1>(0) = head.template select<8, 1>(t * 16 + 4) >> (4 * half + side);
            hb.template select<8, 1>(8) = head.template select<8, 1>(t * 16 + 4) >> (4 * half + side + 2);
            if constexpr (side) q >>= 4;
            q = (q & 0x0f0f0f0fu) | ((hb & 0x01010101u) << 4);
            auto qb = q.template bit_cast_view<uint8_t>();
#pragma unroll
            for (int i = 0; i < 4; ++i) w[t].template select<16, 1>(i * 16) = qb.template select<16, 4>(i);
        }
        es::simd<uint32_t, 16> off(0u, 16u);   // four adjacent columns per lane, one register per component
        off.template select<8, 1>(8) += 128u;
        off += uint32_t(b * 256 + half * 128 + side * 32) * 4u;
#pragma unroll
        for (int g = 0; g < MT; g += S) {
            es::simd<float, 64> x[S];
            es::simd<float, S * 16> sum;
#pragma unroll
            for (int m = 0; m < S; ++m) {
                const int tok = m0 + g + m;   // tokens >= M: any live row, never stored
                x[m] = es::gather<float, 64, 4>(a.x + size_t(tok < a.M ? tok : m0) * size_t(a.x_pitch), off);
            }
#pragma unroll
            for (int m = 0; m < S; ++m)
                sum.template select<16, 1>(m * 16) = x[m].template select<16, 1>(0) + x[m].template select<16, 1>(16);
#pragma unroll
            for (int i = 2; i < 4; ++i)
#pragma unroll
                for (int m = 0; m < S; ++m) sum.template select<16, 1>(m * 16) += x[m].template select<16, 1>(i * 16);
#pragma unroll
            for (int t = 0; t < RT; ++t)
#pragma unroll
                for (int e = 0; e < S; e += D) {
                    es::simd<float, D * 16> dot;
#pragma unroll
                    for (int m = 0; m < D; ++m)
                        dot.template select<16, 1>(m * 16) =
                            w[t].template select<16, 1>(0) * x[e + m].template select<16, 1>(0);
#pragma unroll
                    for (int i = 1; i < 4; ++i)
#pragma unroll
                        for (int m = 0; m < D; ++m)
                            dot.template select<16, 1>(m * 16) = esx::fma(
                                es::simd<float, 16>(w[t].template select<16, 1>(i * 16)),
                                es::simd<float, 16>(x[e + m].template select<16, 1>(i * 16)),
                                es::simd<float, 16>(dot.template select<16, 1>(m * 16)));
                    es::simd<float, 16> k = sm.template replicate_vs_w_hs<2, 1, 8, 0>(t * 2);
#pragma unroll
                    for (int m = 0; m < D; ++m)
                        acc[t].template select<16, 1>((g + e + m) * 16) = esx::fma(
                            k, es::simd<float, 16>(dot.template select<16, 1>(m * 16)),
                            es::simd<float, 16>(acc[t].template select<16, 1>((g + e + m) * 16)));
                    k = sm.template replicate_vs_w_hs<2, 1, 8, 0>(RT * 2 + t * 2);
#pragma unroll
                    for (int m = 0; m < D; ++m)
                        acc[t].template select<16, 1>((g + e + m) * 16) = esx::fma(
                            k, es::simd<float, 16>(sum.template select<16, 1>((e + m) * 16)),
                            es::simd<float, 16>(acc[t].template select<16, 1>((g + e + m) * 16)));
                }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int block, tile;
        sw.at(uint32_t(it.get_group(0)), block, tile);
        const int row0 = block * WG_ROWS + int(it.get_local_id(0)) * R, m0 = tile * MT;
        const unsigned rb = unsigned(q5_rb(a.K));
        const Surface ws[2] = {{a.w0, rb - 1u, unsigned(a.N) - 1u, rb - 1u}, {a.w1, rb - 1u, unsigned(a.N) - 1u, rb - 1u}};
        es::simd<float, MT * 16> acc[RT];
#pragma unroll
        for (int t = 0; t < RT; ++t) acc[t] = 0.0f;
        const int nb = a.K / 256;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            quartet<0>(acc, b, m0, ws, row0);
            quartet<1>(acc, b, m0, ws, row0);
            quartet<2>(acc, b, m0, ws, row0);
            quartet<3>(acc, b, m0, ws, row0);
        }
        es::simd<float, MT * R> out[NA];
#pragma unroll
        for (int n = 0; n < NA; ++n)
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r)
                    out[n][m * R + r] = reduce16(acc[n * R + r].template select<16, 1>(m * 16)) + a.zero;
        if constexpr (NA == 2) out[0] = swiglu<MT * R>(out[0], out[1], a.limit);
        store_tile<MT, R>(a.y0, a.y_pitch, a.M, row0, m0, out[0]);
    }
};

// ---- Q6_K: per superblock, half h and side s (columns + 64 s) in order, dot = fma(w3, x3, fma(w2, x2, fma(w1, x1,
// w0 * x0))), acc = fma(d * scale[8 h + 4 s + l / 4], dot, acc). Lane l owns columns 256 b + 128 h + 64 s + 4 l + 0 .. 3.
// acc[row] is [lane][token]. A superblock is ql[2][64] | qh[2][32] | scales[2][8] | d = 210 bytes, so every other one
// starts in the upper half of a dword (P = 1); its bytes always lie within 53 dwords and no load leaves those. ----
template <int FAM, class C, bool V2 = false>
struct LlPfFastQ6Kernel {
    static constexpr int MT = C::MT, R = C::R, WGT = C::WGT;
    static constexpr int WG_ROWS = WGT * R;
    static constexpr bool ALT = FAM == kMultiOdd;        // odd superblock count: P also alternates with the row
    static_assert(MT == 16 && (!ALT || R % 2 == 0));
    static_assert(FAM != kQkv || (kQa % WG_ROWS == 0 && kKv % WG_ROWS == 0));
    static_assert(FAM != kWoa || kWoaN % WG_ROWS == 0);
    Args a;
    Swizzle sw;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }
    static constexpr int blocks(int N) { return N / WG_ROWS; }

    template <int N>
    ESIMD_INLINE static es::simd<uint32_t, N> load(const uint8_t* p) SYCL_ESIMD_FUNCTION {
        return es::block_load<uint32_t, N>(reinterpret_cast<const uint32_t*>(p), es::properties{es::alignment<4>});
    }
    template <int P>
    ESIMD_INLINE static void load_ql(const uint8_t* blk, int half, es::simd<uint32_t, 16>& ql) SYCL_ESIMD_FUNCTION {
        if constexpr (P == 0) {
            ql = load<16>(blk + half * 64);
        } else {
            es::simd<uint32_t, 32> t = load<32>(blk - 2 + half * 64);
            ql.template bit_cast_view<uint16_t>() = t.template bit_cast_view<uint16_t>().template select<32, 1>(1);
        }
    }
    // qh of both halves and d * scale.
    template <int P>
    ESIMD_INLINE static void load_tail(const uint8_t* blk, es::simd<uint32_t, 16>& qh,
                                       es::simd<float, 16>& sc) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 32> t = load<32>(blk - 2 * P + 84);
        qh.template bit_cast_view<uint16_t>() = t.template bit_cast_view<uint16_t>().template select<32, 1>(22 + P);
        const es::simd<float, 1> dv =
            es::simd<sycl::half, 1>(t.template bit_cast_view<sycl::half>().template select<1, 1>(62 + P));
        const float d = dv[0];
        sc = es::simd<float, 16>(es::simd<int8_t, 16>(t.template bit_cast_view<int8_t>().template select<16, 1>(108 + 2 * P))) * d;
    }
    ESIMD_INLINE void dot_pair(int g, int half, int side_id, es::simd<float, 8 * MT>& x,
                               es::simd<float, 64> (&w)[R], es::simd<float, 16> (&sc)[R],
                               es::simd<float, MT * 16> (&acc)[R]) const SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, 2 * MT> dot;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const float w0 = w[r][(g + l) * 4];
                dot.template select<MT, 1>(l * MT) = x.template select<MT, 1>(l * 4 * MT) * w0;
            }
#pragma unroll
            for (int i = 1; i < 4; ++i)
#pragma unroll
                for (int l = 0; l < 2; ++l)
                    dot.template select<MT, 1>(l * MT) = esx::fma(
                        es::simd<float, MT>(w[r].template replicate_vs_w_hs<MT, 0, 1, 0>((g + l) * 4 + i)),
                        es::simd<float, MT>(x.template select<MT, 1>((l * 4 + i) * MT)),
                        es::simd<float, MT>(dot.template select<MT, 1>(l * MT)));
#pragma unroll
            for (int l = 0; l < 2; ++l)
                acc[r].template select<MT, 1>((g + l) * MT) = esx::fma(
                    es::simd<float, MT>(sc[r].template replicate_vs_w_hs<MT, 0, 1, 0>(half * 8 + side_id * 4 + (g + l) / 4)),
                    es::simd<float, MT>(dot.template select<MT, 1>(l * MT)),
                    es::simd<float, MT>(acc[r].template select<MT, 1>((g + l) * MT)));
        }
    }
    template <int S>
    ESIMD_INLINE void side(es::simd<float, MT * 16> (&acc)[R], int b, int half, const Surface& xs, int m0,
                           es::simd<uint32_t, 16> (&ql)[R], es::simd<uint32_t, 16> (&qh)[R],
                           es::simd<float, 16> (&sc)[R]) const SYCL_ESIMD_FUNCTION {
        es::simd<float, 64> w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<uint32_t, 16> hb, q = ql[r];
            es::simd<uint32_t, 8> h = qh[r].template select<8, 1>(half * 8);
            hb.template select<8, 1>(0) = h >> (4 * S);
            hb.template select<8, 1>(8) = h >> (4 * S + 2);
            if constexpr (S) q >>= 4;
            q = (q & 0x0f0f0f0fu) | ((hb & 0x03030303u) << 4);
            q = (q + 0x60606060u) ^ 0x80808080u;         // code - 32 in every byte
            w[r] = q.template bit_cast_view<int8_t>();
        }
        const int col = b * 256 + half * 128 + S * 64;
        const auto load_x = [&](int g, es::simd<float, 8 * MT>& x) SYCL_ESIMD_FUNCTION {
            if constexpr (V2)
                x = esx::lsc_load_2d<float, 8, MT, 1, true, false, esx::cache_hint::cached, esx::cache_hint::cached>(
                    static_cast<const float*>(xs.p), xs.width, xs.height, xs.pitch, col + g * 4, m0);
            else
                x = esx::lsc_load_2d<float, 8, MT, 1, true, false>(static_cast<const float*>(xs.p), xs.width, xs.height,
                                                                   xs.pitch, col + g * 4, m0);
        };
        if constexpr (V2) {
            // Named live tiles: acc=64, ql+qh+sc=12, w=16, two x buffers=16 GRF; dot_pair adds 2: 110 total.
            es::simd<float, 8 * MT> x0, x1;
            load_x(0, x0);
            load_x(2, x1);
            dot_pair(0, half, S, x0, w, sc, acc);
            load_x(4, x0);
            dot_pair(2, half, S, x1, w, sc, acc);
            load_x(6, x1);
            dot_pair(4, half, S, x0, w, sc, acc);
            load_x(8, x0);
            dot_pair(6, half, S, x1, w, sc, acc);
            load_x(10, x1);
            dot_pair(8, half, S, x0, w, sc, acc);
            load_x(12, x0);
            dot_pair(10, half, S, x1, w, sc, acc);
            load_x(14, x1);
            dot_pair(12, half, S, x0, w, sc, acc);
            dot_pair(14, half, S, x1, w, sc, acc);
        } else {
#pragma unroll
            for (int g = 0; g < 16; g += 2) {
                es::simd<float, 8 * MT> x;
                load_x(g, x);
                dot_pair(g, half, S, x, w, sc, acc);
            }
        }
    }
    // Superblock b of R rows; ODD = its P in row 0.
    template <int ODD>
    ESIMD_INLINE void superblock(es::simd<float, MT * 16> (&acc)[R], int b, const Surface& xs, int m0,
                                 const uint8_t* w) const SYCL_ESIMD_FUNCTION {
        const size_t rb = q6_rb(a.K);
        const uint8_t* blk = w + size_t(b) * 210;
        es::simd<uint32_t, 16> qh[R], ql[R];
        es::simd<float, 16> sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (((ALT ? r : 0) + ODD) & 1) load_tail<1>(blk + size_t(r) * rb, qh[r], sc[r]);
            else load_tail<0>(blk + size_t(r) * rb, qh[r], sc[r]);
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (((ALT ? r : 0) + ODD) & 1) load_ql<1>(blk + size_t(r) * rb, half, ql[r]);
                else load_ql<0>(blk + size_t(r) * rb, half, ql[r]);
            }
            side<0>(acc, b, half, xs, m0, ql, qh, sc);
            side<1>(acc, b, half, xs, m0, ql, qh, sc);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int block, tile;
        sw.at(uint32_t(it.get_group(0)), block, tile);
        const int row0 = block * WG_ROWS + int(it.get_local_id(0)) * R, m0 = tile * MT;
        const float* xb = a.x;
        if constexpr (FAM == kWoa) xb += size_t(row0 / kWoaN) * kWoaK;
        const bool kv = FAM == kQkv && row0 >= kQa;      // dual QKV: the rows of wq_a, then those of wkv
        const int wrow = kv ? row0 - kQa : row0;
        const uint8_t* w = (kv ? a.w1 : a.w0) + size_t(wrow) * q6_rb(a.K);
        const Surface xs{xb, unsigned(a.K) * 4u - 1u, unsigned(a.M) - 1u, unsigned(a.x_pitch) * 4u - 1u};
        es::simd<float, MT * 16> acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        const int nb = a.K / 256;                        // odd for ALT only
#pragma unroll 1
        for (int b = 0; b + 1 < nb; b += 2) {
            superblock<0>(acc, b, xs, m0, w);
            superblock<1>(acc, b + 1, xs, m0, w);
        }
        if constexpr (ALT) superblock<0>(acc, nb - 1, xs, m0, w);
        es::simd<float, MT * R> out;
#pragma unroll
        for (int r = 0; r < R; ++r) {                    // reduce16 over the lanes, 16 tokens at a time
#pragma unroll
            for (int n = 8; n >= 1; n /= 2)
#pragma unroll
                for (int l = 0; l < n; ++l)
                    // lane l + lane l + n. The compiler reorders a plain addition, and of two NaNs the hardware returns the
                    // first operand of an addition, the addend of a mad.
                    acc[r].template select<MT, 1>(l * MT) = esx::fma(
                        es::simd<float, MT>(acc[r].template select<MT, 1>((l + n) * MT)), es::simd<float, MT>(a.limit),
                        es::simd<float, MT>(acc[r].template select<MT, 1>(l * MT)));
            out.template select<MT, R>(r) = acc[r].template select<MT, 1>(0) + a.zero;
        }
        store_tile<MT, R>(kv ? a.y1 : a.y0, kv ? kKv : a.y_pitch, a.M, wrow, m0, out);
    }
};

template <int FAM, class C>
using LlPfFastQ6V2Kernel = LlPfFastQ6Kernel<FAM, C, true>;

template <template <int, class, bool...> class Kernel, int FAM, class C, bool... Flags>
inline void submit(sycl::queue& q, const Args& a) {
    using Kn = Kernel<FAM, C, Flags...>;
    const uint32_t blocks = uint32_t(Kn::blocks(a.N)), tiles = uint32_t((a.M + C::MT - 1) / C::MT);
    const uint32_t band = uint32_t(C::BAND) < blocks ? uint32_t(C::BAND) : blocks;
    q.parallel_for(sycl::nd_range<1>(size_t(blocks) * tiles * C::WGT, size_t(C::WGT)), Kn{a, Swizzle{tiles, band, blocks}});
}

using Q8MultiCfg = Cfg<8, 8, 32, 4>;
using Q8WoaCfg = Cfg<8, 8, 32, 4>;
using Q8ShexpCfg = Cfg<8, 8, 16, 16>;
using Q8QkvCfg = Cfg<8, 8, 16, 8>;
using Q5ShexpCfg = Cfg<16, 4, 16, 8>;
using Q5MultiCfg = Cfg<16, 4, 16, 8>;
using Q6Cfg = Cfg<16, 4, 8, 8>;
#endif

#ifndef B70_SHARED_HOST_ONLY
#ifdef B70_XE_LPG
[[nodiscard]] inline bool try_q8_multirow(sycl::queue&, const void*, const float*, float*, int, int, int) { return false; }
[[nodiscard]] inline bool try_q8_strided_woa(sycl::queue&, const void*, const float*, float*, int) { return false; }
[[nodiscard]] inline bool try_q8_dual_shexp(sycl::queue&, const void*, const void*, const float*, float*, float, int, int, int) { return false; }
[[nodiscard]] inline bool try_q8_dual_qkv(sycl::queue&, const void*, const void*, const float*, float*, float*, int) { return false; }
[[nodiscard]] inline bool try_q5k_dual_shexp(sycl::queue&, const void*, const void*, const float*, float*, float, int, int, int) { return false; }
[[nodiscard]] inline bool try_q5k_multirow(sycl::queue&, const void*, const float*, float*, int, int, int) { return false; }
[[nodiscard]] inline bool try_q6k_multirow(sycl::queue&, const void*, const float*, float*, int, int, int) { return false; }
[[nodiscard]] inline bool try_q6k_strided_woa(sycl::queue&, const void*, const float*, float*, int) { return false; }
[[nodiscard]] inline bool try_q6k_dual_qkv(sycl::queue&, const void*, const void*, const float*, float*, float*, int) { return false; }
#else
// wq_b, wo_b, sh_down, wq_a.
[[nodiscard]] inline bool try_q8_multirow(sycl::queue& q, const void* w, const float* x, float* y, int M, int N, int K) {
    if (!selected(q8_multi_family(N, K), M) || !q8_multi_ok(q.is_in_order(), w, x, y, M, N, K)) return false;
    submit<LlPfFastQ8Kernel, kMulti, Q8MultiCfg>(q, {static_cast<const uint8_t*>(w), nullptr, x, y, nullptr, M, N, K, K, N, 0.0f, 0.0f});
    return true;
}
[[nodiscard]] inline bool try_q8_strided_woa(sycl::queue& q, const void* w, const float* attn, float* cat, int M) {
    if (!selected(Family::wo_a, M) || !q8_woa_ok(q.is_in_order(), w, attn, cat, M)) return false;
    constexpr int N = kWoaGroups * kWoaN;
    submit<LlPfFastQ8Kernel, kWoa, Q8WoaCfg>(q, {static_cast<const uint8_t*>(w), nullptr, attn, cat, nullptr, M, N, kWoaK,
                                                 kWoaGroups * kWoaK, N, 0.0f, 0.0f});
    return true;
}
[[nodiscard]] inline bool try_q8_dual_shexp(sycl::queue& q, const void* gate, const void* up, const float* x, float* y,
                                            float limit, int M, int FF, int K) {
    if (!selected(Family::shexp, M) || !shexp_ok(q.is_in_order(), q8_rb(kEmbd), gate, up, x, y, limit, M, FF, K)) return false;
    submit<LlPfFastQ8Kernel, kShexp, Q8ShexpCfg>(q, {static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, y,
                                                     nullptr, M, FF, K, K, FF, limit, 0.0f});
    return true;
}
[[nodiscard]] inline bool try_q8_dual_qkv(sycl::queue& q, const void* wq, const void* wkv, const float* x, float* qa,
                                          float* kv, int M) {
    if (!selected(Family::dual_qkv, M) || !q8_qkv_ok(q.is_in_order(), wq, wkv, x, qa, kv, M)) return false;
    submit<LlPfFastQ8Kernel, kQkv, Q8QkvCfg>(q, {static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(wkv), x, qa, kv, M,
                                                 kQa, kEmbd, kEmbd, kQa, 0.0f, 0.0f});
    return true;
}
[[nodiscard]] inline bool try_q5k_dual_shexp(sycl::queue& q, const void* gate, const void* up, const float* x, float* y,
                                             float limit, int M, int FF, int K) {
    if (!selected(Family::q5k_shexp, M) || !shexp_ok(q.is_in_order(), q5_rb(kEmbd), gate, up, x, y, limit, M, FF, K)) return false;
    submit<LlPfFastQ5Kernel, kShexp, Q5ShexpCfg>(q, {static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, y,
                                                     nullptr, M, FF, K, K, FF, limit, 0.0f});
    return true;
}
// sh_down only (5120 x 2304).
[[nodiscard]] inline bool try_q5k_multirow(sycl::queue& q, const void* w, const float* x, float* y, int M, int N, int K) {
    if (!selected(Family::q5k_sh_down, M) || !q5_multi_ok(q.is_in_order(), w, x, y, M, N, K)) return false;
    submit<LlPfFastQ5Kernel, kMulti, Q5MultiCfg>(q, {static_cast<const uint8_t*>(w), nullptr, x, y, nullptr, M, N, K, K, N, 0.0f, 0.0f});
    return true;
}
// wq_b, wo_b, wq_a, engram_kv.
[[nodiscard]] inline bool try_q6k_multirow(sycl::queue& q, const void* w, const float* x, float* y, int M, int N, int K) {
    if (!selected(q6k_multi_family(N, K), M) || !q6_multi_ok(q.is_in_order(), w, x, y, M, N, K)) return false;
    const Args a{static_cast<const uint8_t*>(w), nullptr, x, y, nullptr, M, N, K, K, N, 1.0f, 0.0f};
    const bool v2 = q6_v2_enabled();
    if (K / 256 % 2) {
        if (v2) submit<LlPfFastQ6V2Kernel, kMultiOdd, Q6Cfg>(q, a);
        else submit<LlPfFastQ6Kernel, kMultiOdd, Q6Cfg, false>(q, a);
    } else {
        if (v2) submit<LlPfFastQ6V2Kernel, kMulti, Q6Cfg>(q, a);
        else submit<LlPfFastQ6Kernel, kMulti, Q6Cfg, false>(q, a);
    }
    return true;
}
[[nodiscard]] inline bool try_q6k_strided_woa(sycl::queue& q, const void* w, const float* attn, float* cat, int M) {
    if (!selected(Family::q6k_wo_a, M) || !q6_woa_ok(q.is_in_order(), w, attn, cat, M)) return false;
    constexpr int N = kWoaGroups * kWoaN;
    const Args a{static_cast<const uint8_t*>(w), nullptr, attn, cat, nullptr, M, N, kWoaK,
                 kWoaGroups * kWoaK, N, 1.0f, 0.0f};
    if (q6_v2_enabled()) submit<LlPfFastQ6V2Kernel, kWoa, Q6Cfg>(q, a);
    else submit<LlPfFastQ6Kernel, kWoa, Q6Cfg, false>(q, a);
    return true;
}
[[nodiscard]] inline bool try_q6k_dual_qkv(sycl::queue& q, const void* wq, const void* wkv, const float* x, float* qa,
                                           float* kv, int M) {
    if (!selected(Family::q6k_dual_qkv, M) || !q6_qkv_ok(q.is_in_order(), wq, wkv, x, qa, kv, M)) return false;
    const Args a{static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(wkv), x, qa, kv, M,
                 kQa + kKv, kEmbd, kEmbd, kQa, 1.0f, 0.0f};
    if (q6_v2_enabled()) submit<LlPfFastQ6V2Kernel, kQkv, Q6Cfg>(q, a);
    else submit<LlPfFastQ6Kernel, kQkv, Q6Cfg, false>(q, a);
    return true;
}
#endif
#endif
} // namespace b70::dsv41_ll_pf_fast
