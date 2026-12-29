#pragma once
// Wave-27D: XeBit4 target projections and shared expert for the 9..64 rows of a multi-slot verify step.
// As in qwen4_wide_verify_fast.hpp, every row keeps the bits of a serial M = 1 step: the same FP32 products, partial sums
// over K and order of additions as the shared launchers, which read the weights again for every 8 rows. Here one launch
// covers up to 32 rows (64 for the smaller weights). The splits of K per output column are fixed by the M = 1 kernels:
//   launch_gdn_qkv    [12288][2048]              4 partial sums, ascending
//   launch_out        [2048][4096]               16 partial sums, (p + p8) ascending: GDN and QSA output
//   launch_qsa_qkv    [8192 + 512 + 512][2048]   16 partial sums, four groups of four
//   launch_gate_up    [2 * 512][2048]            16 partial sums, ascending, then SiLU(gate) * up
//   launch_down       [2048][512]                8 partial sums, ascending, times the shared-expert gate, added to dst
// A launch that does not fill whole waves of 2048 threads costs as much as one that does, hence the row plans below. Rows
// left over run on the shared launchers. B70_QWEN4_WIDE_VERIFY_XB=0 = those for every row.
// Include after xe2_xebit4.hpp.
#include "kernel_plan_config.hpp"
#include "platform.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace b70::qwen4_wvx {

inline constexpr int kMinRows = 9, kMaxRows = 64;
inline constexpr int kGdnQkvMinRows = 15, kOutMinRows = 14;   // no gain below

inline bool enabled() {
#ifndef B70_XE_LPG
    // Without the ESIMD decode kernels an M = 1 step has other bits.
    static const bool on = ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_XB", true) && ::b70::env_flag("B70_ESIMD_DECODE", true);
    return on;
#else
    return false;
#endif
}

#ifndef B70_XE_LPG

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

inline constexpr int kTile = 8;      // rows of one thread
inline constexpr int kCols = 32;     // output columns of one thread

struct Grf128 {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

enum class Sum { seq, pair, quad };                    // order in which the KL partial sums are added
enum class Out { add_zero, plain, swiglu, gated_add };

struct Mat { const uint32_t* q; const uint16_t* u; const float* d; float* y; int n; };
inline Mat mat(const uint8_t* w, float* y, int n, int k) {
    return {reinterpret_cast<const uint32_t*>(w), reinterpret_cast<const uint16_t*>(w + ::b70::xebit4_u_offset(n, k)),
            reinterpret_cast<const float*>(w + ::b70::xebit4_d_offset(n, k)), y, n};
}

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, N> load_w(const void* p) {
    return es::block_load<uint32_t, N>(static_cast<const uint32_t*>(p),
        es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>});
}

// 8 rows x 32 columns per thread. Partial sum p takes the 64-column units p, p + KL, ... of K; a thread computes PP of the
// KL sums, a group TPW column tiles. swiglu: a.n / 2 gate columns, then as many up columns, both in one group.
template <int KL, int PP, int TPW, Sum S, Out P>
struct WideXb : Grf128 {
    static constexpr int MR = kTile, NT = kCols, TH = KL / PP, SLOTS = S == Sum::seq ? KL : TH, HALF = P == Out::swiglu ? 2 : 1,
                         WG = TPW * HALF * TH;
    static constexpr uint32_t PART = NT * 4, ROW = SLOTS * PART, TILE = MR * ROW;   // SLM bytes: [tile][row][partial sum]
    static_assert(KL % PP == 0 && (S != Sum::pair || (KL == 16 && PP == 2)) && (S != Sum::quad || (KL == 16 && PP == 4)) &&
                  (HALF == 1 || TPW == 1) && TPW * HALF * TILE <= 64 * 1024);
    Mat a, b, c;         // b, c: further matrices with the same input (n = 0: none)
    const float* x;      // [M][K], rotated
    const float* gate;   // gated_add: [M]
    int K, M, first;     // rows first.. in tiles of 8; M >= 8 counts from row 0
    float zero;          // a literal 0.0f would be folded away

    WideXb(Mat a_, Mat b_, Mat c_, const float* x_, const float* g_, int k, int m, int f)
        : a(a_), b(b_), c(c_), x(x_), gate(g_), K(k), M(m), first(f), zero(0.0f) {}

    static SYCL_ESIMD_FUNCTION es::simd<float, NT> total(uint32_t base) {
        es::simd<float, NT> s = es::slm_block_load<float, NT>(base);
#pragma unroll
        for (int t = 1; t < SLOTS; ++t) s += es::slm_block_load<float, NT>(base + static_cast<uint32_t>(t) * PART);
        return s;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<TPW * HALF * TILE>();
        const int lid = static_cast<int>(it.get_local_id(1)), th = lid % TH, area = lid / TH, gc = static_cast<int>(it.get_group(1));
        const int own = first + static_cast<int>(it.get_group(0)) * MR;
        const int m0 = own + MR <= M ? own : M - MR;   // a short last tile reruns rows of its neighbour
        const int tile = HALF == 2 ? gc : gc * TPW + area, ta = a.n / NT, tb = ta + b.n / NT;
        Mat w = a;
        int n0 = tile * NT;
        if (HALF == 2) n0 += area * (a.n / 2);
        else if (tile >= tb && c.n) { w = c; n0 -= tb * NT; }
        else if (tile >= ta && b.n) { w = b; n0 -= ta * NT; }
        const size_t n = static_cast<size_t>(w.n);
        const uint32_t* qp = w.q + n0;
        const uint16_t* up = w.u + n0;
        const unsigned pitch = static_cast<unsigned>(K) * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
        const uint32_t base = static_cast<uint32_t>(area) * TILE;
        const int steps = K / 64 / KL;                 // units of one partial sum
        const auto unit = [&](int i) SYCL_ESIMD_FUNCTION {
            const int j = i / steps, p = S == Sum::pair ? th + 8 * j : th * PP + j;
            return p + (i - j * steps) * KL;
        };
        const auto load_x = [&](int k) SYCL_ESIMD_FUNCTION {
            return esx::lsc_load_2d<float, 16, MR, 1, false, false>(x, pitch, xh, pitch, k, m0);
        };
        es::simd<float, NT> acc[MR], sum[S == Sum::seq ? 1 : MR];
        int ur = unit(0);
        // The words, scales and inputs of the next 16 columns are fetched while the current ones are used.
        es::simd<uint32_t, NT / 2> uw = load_w<NT / 2>(up + static_cast<size_t>(ur) * n);
        es::simd<uint32_t, NT> q0 = load_w<NT>(qp + static_cast<size_t>(ur * 8) * n);
        es::simd<uint32_t, NT> q1 = load_w<NT>(qp + static_cast<size_t>(ur * 8 + 1) * n);
        es::simd<float, MR * 16> xg = load_x(ur * 64);
#pragma unroll 1
        for (int i = 0; i < PP * steps; ++i) {
            if (i % steps == 0) {
#pragma unroll
                for (int m = 0; m < MR; ++m) acc[m] = 0.0f;
            }
            const es::simd<uint16_t, NT> u4 = uw.template bit_cast_view<uint16_t>();
            const int next = i + 1 < PP * steps ? unit(i + 1) : ur;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug = es::simd<float, NT>((u4 >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const es::simd<float, MR * 16> xc = xg;
                es::simd<uint32_t, NT> w0 = q0, w1 = q1;
                const int r = g < 3 ? ur * 8 + 2 * g + 2 : next * 8;
                q0 = load_w<NT>(qp + static_cast<size_t>(r) * n);
                q1 = load_w<NT>(qp + static_cast<size_t>(r + 1) * n);
                if (g == 3) uw = load_w<NT / 2>(up + static_cast<size_t>(next) * n);
                xg = load_x(g < 3 ? ur * 64 + g * 16 + 16 : next * 64);
                es::simd<float, NT> ga[MR];
                // Explicit fma: with a bare first product the compiler may fuse the other product of a pair.
                const auto eight = [&](es::simd<uint32_t, NT>& v, auto off) SYCL_ESIMD_FUNCTION {
                    constexpr int o = decltype(off)::value;
                    es::simd<uint32_t, NT> lo = v & 0x0F0F0F0Fu, hi = (v >> 4u) & 0x0F0F0F0Fu;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const es::simd<float, NT> ql = es::simd<float, NT>(lo.template bit_cast_view<uint8_t>().template select<NT, 4>(j));
                        const es::simd<float, NT> qh = es::simd<float, NT>(hi.template bit_cast_view<uint8_t>().template select<NT, 4>(j));
#pragma unroll
                        for (int m = 0; m < MR; ++m)
                            if (o + j == 0) ga[m] = ql * float(xc[m * 16]);   // 0 + p and p differ in the sign of a zero, which acc drops
                            else            ga[m] = esx::fma<float, NT>(ql, es::simd<float, NT>(float(xc[m * 16 + o + j])), ga[m]);
#pragma unroll
                        for (int m = 0; m < MR; ++m)
                            ga[m] = esx::fma<float, NT>(qh, es::simd<float, NT>(float(xc[m * 16 + o + 4 + j])), ga[m]);
                    }
                };
                eight(w0, std::integral_constant<int, 0>{});
                eight(w1, std::integral_constant<int, 8>{});
                es::simd<float, MR> sx;                // 8 * es::reduce<float, 16> of every row, by the same tree
                {
                    es::simd<float, MR * 16> t = xc;
                    es::simd<float, MR * 8> t8 = t.template bit_cast_view<float, MR, 16>().template select<MR, 1, 8, 1>(0, 0).read() +
                                                 t.template bit_cast_view<float, MR, 16>().template select<MR, 1, 8, 1>(0, 8).read();
                    es::simd<float, MR * 4> t4 = t8.template bit_cast_view<float, MR, 8>().template select<MR, 1, 4, 1>(0, 0).read() +
                                                 t8.template bit_cast_view<float, MR, 8>().template select<MR, 1, 4, 1>(0, 4).read();
                    es::simd<float, MR * 2> t2 = t4.template bit_cast_view<float, MR, 4>().template select<MR, 1, 2, 1>(0, 0).read() +
                                                 t4.template bit_cast_view<float, MR, 4>().template select<MR, 1, 2, 1>(0, 2).read();
                    sx = 8.0f * (t2.template select<MR, 2>(0) + t2.template select<MR, 2>(1));
                }
#pragma unroll
                for (int m = 0; m < MR; ++m) acc[m] += (ga[m] - float(sx[m])) * ug;
            }
            if (i % steps == steps - 1) {
                const int j = i / steps;
                if constexpr (S == Sum::seq) {
#pragma unroll
                    for (int m = 0; m < MR; ++m)
                        es::slm_block_store<float, NT>(base + static_cast<uint32_t>(m) * ROW + static_cast<uint32_t>(th * PP + j) * PART, acc[m]);
                } else if (j == 0) {
#pragma unroll
                    for (int m = 0; m < MR; ++m) sum[m] = acc[m];
                } else {
#pragma unroll
                    for (int m = 0; m < MR; ++m) sum[m] += acc[m];
                }
            }
            ur = next;
        }
        if constexpr (S != Sum::seq) {
#pragma unroll
            for (int m = 0; m < MR; ++m)
                es::slm_block_store<float, NT>(base + static_cast<uint32_t>(m) * ROW + static_cast<uint32_t>(th) * PART, sum[m]);
        }
        es::barrier();
        constexpr auto al = es::properties{es::alignment<4>};
        const int c0 = HALF == 2 ? tile * NT : n0;
        for (int m = HALF == 2 ? lid : th; m < MR; m += HALF * TH) {   // the threads of a tile share its rows
            if (m0 + m < own) continue;
            const uint32_t at = static_cast<uint32_t>(m) * ROW;
            if constexpr (P == Out::swiglu) {
                const int ff = a.n / 2;
                const es::simd<float, NT> gv = total(at) * es::block_load<float, NT>(a.d + c0, al);
                const es::simd<float, NT> uv = total(TILE + at) * es::block_load<float, NT>(a.d + ff + c0, al);
                const es::simd<float, NT> sig = 1.0f / (1.0f + es::exp(-gv));
                es::block_store<float, NT>(a.y + static_cast<size_t>(m0 + m) * static_cast<size_t>(ff) + c0, gv * sig * uv, al);
            } else {
                const es::simd<float, NT> dv = es::block_load<float, NT>(w.d + c0, al);
                float* y = w.y + static_cast<size_t>(m0 + m) * n + c0;
                es::simd<float, NT> s = total(base + at);
                if constexpr (P == Out::add_zero) {
                    s = s * dv + es::simd<float, NT>(zero);
                } else if constexpr (P == Out::plain) {
                    s = s * dv;
                } else {
                    const es::simd<float, NT> prev = es::block_load<float, NT>(y, al);
                    s = prev + (s * dv) * float(es::block_load<float, 1>(gate + m0 + m)[0]);
                }
                es::block_store<float, NT>(y, s, al);
            }
        }
    }
};

// One group per row: rot[m] = the rotated activation of the shared expert, gate[m] = sigmoid(x[m] . w).
struct DownPrep : Grf128 {
    static constexpr int WG = 4, E = 2048, FF = 512;
    const float *act, *x, *w;
    const int8_t* signs;
    float *rot, *gate;

    DownPrep(const float* a, const float* x_, const float* w_, const int8_t* s, float* r, float* g)
        : act(a), x(x_), w(w_), signs(s), rot(r), gate(g) {}

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<64>();
        const int m = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
        const float* xm = x + static_cast<size_t>(m) * E;
        es::simd<float, 4> part;                       // 4 of the 16 partial dots of 128 columns
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = (t * 4 + j) * 128;
            const es::simd<float, 64> v = es::block_load<float, 64>(xm + e, al) * es::block_load<float, 64>(w + e, al) +
                                          es::block_load<float, 64>(xm + e + 64, al) * es::block_load<float, 64>(w + e + 64, al);
            part[j] = es::reduce<float>(v, std::plus<>{});
        }
        es::slm_block_store<float, 4>(static_cast<uint32_t>(t) * 16u, part);
        const size_t at = static_cast<size_t>(m) * FF + static_cast<size_t>(t) * 128u;
        const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + t * 128);
        es::simd<float, 128> v = es::block_load<float, 128>(act + at, al);
        ::b70::detail::fwht_inplace_esimd<128>(v, s8);
        es::block_store<float, 128>(rot + at, v, al);
        es::barrier();
        if (t != 0) return;
        const float dot = es::reduce<float>(es::slm_block_load<float, 16>(0), std::plus<>{});
        const es::simd<float, 1> g = 1.0f / (1.0f + es::exp(-dot));
        es::block_store<float, 1>(gate + m, g, es::properties{es::alignment<4>});
    }
};

inline bool a64(const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; }
template <class... P>
inline bool ok(const sycl::queue& q, int M, const P*... p) {
    return M >= kMinRows && M <= kMaxRows && q.is_in_order() && !::b70::xebit4_is_multi_gpu() && (a64(p) && ...);
}

// Rows first .. first + 8 * tiles - 1, as far as they exist, of the M rows of x.
template <int KL, int PP, int TPW, Sum S, Out P>
inline void launch(sycl::queue& q, const Mat& a, const Mat& b, const Mat& c, const float* x, const float* gate, int K, int M, int first, int tiles) {
    using Kn = WideXb<KL, PP, TPW, S, P>;
    const int cols = (P == Out::swiglu ? a.n / 2 : a.n + b.n + c.n) / (kCols * TPW);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(tiles), static_cast<size_t>(cols * Kn::WG)}, {1, static_cast<size_t>(Kn::WG)}),
                                    Kn(a, b, c, x, gate, K, M, first)));
}
inline constexpr Mat kNone{nullptr, nullptr, nullptr, nullptr, 0};

// y [M][12288] = x [M][2048] . w^T, x rotated. False: nothing was launched.
inline bool launch_gdn_qkv(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M) {
    constexpr int N = 12288, K = 2048;
    if (!ok(q, M, w, x, y) || M < kGdnQkvMinRows) return false;
    const Mat a = mat(w, y, N, K);
    int off = 0;
    for (int left = M / 8 + (M % 8 == 7); left > 0;) {
        const int tiles = left >= 4 ? 4 : left >= 2 ? 2 : 1;   // 3, 0.75 (longer threads) and 0.75 waves
        if (tiles == 2) launch<4, 2, 8, Sum::seq, Out::add_zero>(q, a, kNone, kNone, x, nullptr, K, M, off, tiles);
        else            launch<4, 1, 4, Sum::seq, Out::add_zero>(q, a, kNone, kNone, x, nullptr, K, M, off, tiles);
        off += tiles * kTile;
        left -= tiles;
    }
    if (off < M) ::b70::launch_gemv_xebit4_prerotated(q, ::b70::kernel_plan::xebit4_plan(), w, x + static_cast<size_t>(off) * K, y + static_cast<size_t>(off) * N, N, K, M - off);
    return true;
}

// y [M][2048] = x [M][4096] . w^T, x rotated.
inline bool launch_out(sycl::queue& q, const uint8_t* w, const float* x, float* y, int M) {
    constexpr int N = 2048, K = 4096;
    if (!ok(q, M, w, x, y) || M < kOutMinRows) return false;
    const Mat a = mat(w, y, N, K);
    int off = 0;
    while (M - off > 12) {
        const int left = M - off, tiles = std::min(4, left / 8 + (left % 8 > 4));
        launch<16, 2, 1, Sum::pair, Out::add_zero>(q, a, kNone, kNone, x, nullptr, K, M, off, tiles);
        off += tiles * kTile;
    }
    if (off < M) ::b70::launch_gemv_xebit4_prerotated(q, ::b70::kernel_plan::xebit4_plan(), w, x + static_cast<size_t>(off) * K, y + static_cast<size_t>(off) * N, N, K, M - off);
    return true;
}

// yq [M][8192], yk and yv [M][512] = x [M][2048] . w^T, x rotated.
inline bool launch_qsa_qkv(sycl::queue& q, const uint8_t* wq, float* yq, const uint8_t* wk, float* yk, const uint8_t* wv, float* yv,
                           const float* x, int M) {
    constexpr int NQ = 8192, NK = 512, K = 2048;
    if (!ok(q, M, wq, wk, wv, yq, yk, yv, x)) return false;
    const int tiles = M / 8 + (M >= 16 && M % 8 > 4), off = std::min(M, tiles * kTile);
    launch<16, 4, 1, Sum::quad, Out::plain>(q, mat(wq, yq, NQ, K), mat(wk, yk, NK, K), mat(wv, yv, NK, K), x, nullptr, K, M, 0, tiles);
    const auto rest = [&](auto rows) {
        ::b70::launch_xebit4_qkv_gemv_m<decltype(rows)::value>(q, ::b70::kernel_plan::xebit4_plan(), wq, yq + static_cast<size_t>(off) * NQ, NQ, wk, yk + static_cast<size_t>(off) * NK, NK,
                                                               wv, yv + static_cast<size_t>(off) * NK, NK, x + static_cast<size_t>(off) * K, K);
    };
    switch (M - off) {
        case 0: break;
        case 1: rest(std::integral_constant<int, 1>{}); break;
        case 2: rest(std::integral_constant<int, 2>{}); break;
        case 3: rest(std::integral_constant<int, 3>{}); break;
        case 4: rest(std::integral_constant<int, 4>{}); break;
        case 5: rest(std::integral_constant<int, 5>{}); break;
        case 6: rest(std::integral_constant<int, 6>{}); break;
        default: rest(std::integral_constant<int, 7>{}); break;
    }
    return true;
}

// act [M][512] = SiLU(x . gate^T) * (x . up^T), w = [gate | up], x [M][2048] rotated.
inline bool launch_gate_up(sycl::queue& q, const uint8_t* w, const float* x, float* act, int M) {
    constexpr int K = 2048;
    if (!ok(q, M, w, x, act)) return false;
    const Mat a = mat(w, act, 1024, K);
    const int tiles = (M + kTile - 1) / kTile;
    if (tiles <= 4) launch<16, 1, 1, Sum::seq, Out::swiglu>(q, a, kNone, kNone, x, nullptr, K, M, 0, tiles);
    else            launch<16, 2, 1, Sum::seq, Out::swiglu>(q, a, kNone, kNone, x, nullptr, K, M, 0, tiles);
    return true;
}

// dst [M][2048] += (H(act) . w^T) * sigmoid(x . gate_w). scratch: down_scratch(M) floats.
inline constexpr size_t down_scratch(int M) { return static_cast<size_t>(M) * (DownPrep::FF + 1); }
inline bool launch_down(sycl::queue& q, const uint8_t* w, const float* act, const float* x, const float* gate_w, const int8_t* signs,
                        float* dst, float* scratch, int M) {
    constexpr int N = 2048, K = DownPrep::FF;
    if (!ok(q, M, w, act, x, dst, scratch) || !gate_w || (reinterpret_cast<uintptr_t>(gate_w) & 15u) != 0u ||
        !signs || (reinterpret_cast<uintptr_t>(signs) & 3u) != 0u) return false;
    float* gate = scratch + static_cast<size_t>(M) * K;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * DownPrep::WG, DownPrep::WG),
                                    DownPrep(act, x, gate_w, signs, scratch, gate)));
    const Mat a = mat(w, dst, N, K);
    const int tiles = (M + kTile - 1) / kTile;
    if (tiles <= 4) launch<8, 1, 1, Sum::seq, Out::gated_add>(q, a, kNone, kNone, scratch, gate, K, M, 0, tiles);
    else            launch<8, 2, 1, Sum::seq, Out::gated_add>(q, a, kNone, kNone, scratch, gate, K, M, 0, tiles);
    return true;
}

#endif  // !B70_XE_LPG

}  // namespace b70::qwen4_wvx
