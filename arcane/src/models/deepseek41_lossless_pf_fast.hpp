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

enum class Family : int { wq_b = 0, wo_b, sh_down, wq_a, wo_a, shexp, dual_qkv, q5k_shexp, q5k_sh_down, none };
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
        default: return 0;
    }
}

inline constexpr Family q8_multi_family(int N, int K) noexcept {
    return N == 32768 && K == 1280 ? Family::wq_b
         : N == 5120 && K == 8192 ? Family::wo_b
         : N == 5120 && K == kFf ? Family::sh_down
         : N == kQa && K == kEmbd ? Family::wq_a : Family::none;
}
inline constexpr size_t q8_rb(int K) noexcept { return size_t(K / 32) * 34; }
inline constexpr size_t q5_rb(int K) noexcept { return size_t(K / 256) * 176; }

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
    return m > 0 && M >= m && env_enabled();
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

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

struct Args {
    const uint8_t *w0, *w1;   // weights; gate and up for a shared expert, wq_a and wkv for dual QKV
    const float* x;
    float *y0, *y1;           // y1: wkv output
    int M, N, K, x_pitch, y_pitch;
    float limit;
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

enum : int { kMulti = 0, kWoa = 1, kShexp = 2, kQkv = 3 };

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

template <template <int, class> class Kernel, int FAM, class C>
inline void submit(sycl::queue& q, const Args& a) {
    using Kn = Kernel<FAM, C>;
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
#endif

#ifndef B70_SHARED_HOST_ONLY
#ifdef B70_XE_LPG
[[nodiscard]] inline bool try_q8_multirow(sycl::queue&, const void*, const float*, float*, int, int, int) { return false; }
[[nodiscard]] inline bool try_q8_strided_woa(sycl::queue&, const void*, const float*, float*, int) { return false; }
[[nodiscard]] inline bool try_q8_dual_shexp(sycl::queue&, const void*, const void*, const float*, float*, float, int, int, int) { return false; }
[[nodiscard]] inline bool try_q8_dual_qkv(sycl::queue&, const void*, const void*, const float*, float*, float*, int) { return false; }
[[nodiscard]] inline bool try_q5k_dual_shexp(sycl::queue&, const void*, const void*, const float*, float*, float, int, int, int) { return false; }
[[nodiscard]] inline bool try_q5k_multirow(sycl::queue&, const void*, const float*, float*, int, int, int) { return false; }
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
#endif
#endif
} // namespace b70::dsv41_ll_pf_fast
