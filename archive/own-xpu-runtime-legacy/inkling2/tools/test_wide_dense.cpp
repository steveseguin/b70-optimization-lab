// test_wide_dense: host-only checks of the compact wide attention-projection kernels (src/xmx_dense_wide.hpp, steps of
// 9-32 tokens). The kernel's own body (src/xmx_dense_wide_body.hpp, the source the card compiles) runs here on an
// emulation of its ESIMD API (block loads and stores checked against registered buffers, local memory with
// written-before-read checks, select / bit_cast_view regions bounds-checked, simd lanes poisoned until written); the
// path the engine runs past 8 tokens (xd::dense, engine.hpp mm_xe: XDense<4, 4|1, 2, 2, 4, false, 8, false, LE, BF, Q6>
// on 64 padded rows of xd::split parts) is mirrored from xmx_dense.hpp on its own addressing of the same weight bytes.
// Both share one DPAS model (exact products, every pair sum and stage addition rounded: order-sensitive), so a
// difference can only come from an index, an operand, an order, a scale, a missed or an extra write.
//  1. plan: refuse() on bad launches, refuse_jobs() on bad packed job tables (the launcher's own decode: packed kinds
//     3-15, among them 4, which a mask of 3 would read as Q8E; row blocks out of order; counts), mp_for / tiles_live /
//     ng_class / local memory sizes, the shapes table
//  2. coverage (the body with the arithmetic off) on every real attention shape (Q8E 3072 / 1024 / 384 x 2304 and
//     2304 x 3072, Q6E 3072 / 1024 / 384 x 2304, BFE 24 / 32 x 2304) x the four kernel shapes x 1-32 tokens: every
//     load inside its buffer, every (token < mst, row < rows) output written exactly once and nothing else, every
//     local-memory sum written once before the fold reads it, exactly 48 DPAS per (row block, group, live token tile)
//     in every launch (no tile past the step's tokens computed)
//  3. arithmetic: Q8E / Q6E / BFE x inputs 256 / 512 / 2,304 / 3,072 x 1-32 tokens x the four shapes x random and
//     witness inputs (-0, subnormal, overflow-scale +-2^118, NaN, +Inf, all -0) against the xd::dense mirror, every
//     word bitwise, plus red zones and the unwritten tail; the mirror against double sums of the dequantized weights
//  4. one launch of four mixed jobs (Q8E, BFE 24 rows, Q6E, BFE 32 rows; row strides past the rows) as the fused
//     attention-input launch would be
// Nothing here goes through formats.hpp's mac(): the FMA and -DINK_NO_FMA builds must print the same digest.
// Build from inkling2 (and repeat with -DINK_NO_FMA; UBSan fatal, so any report ends the run with a failure):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -Wno-unknown-pragmas -ffp-contract=off -fsanitize=address,undefined
//     -fno-sanitize-recover=all -fno-omit-frame-pointer tools/test_wide_dense.cpp -o /tmp/test_wide_dense && /tmp/test_wide_dense
#include "../src/xmx_dense_wide_body.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace ink::xdw;
int fails = 0;
uint64_t words = 0, launches = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails <= 40) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// ---- bf16 / half / split3 (bfsplit.hpp's expressions) ----
uint16_t bf_rn(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf_f(uint16_t b) { return std::bit_cast<float>((uint32_t)b << 16); }
void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}
float half_to_float(uint16_t h) { // IEEE binary16 -> binary32, exact
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0x1f) return std::bit_cast<float>(s | 0x7f800000u | (m << 13));
    if (e == 0) {
        if (m == 0) return std::bit_cast<float>(s);
        const float v = std::ldexp((float)m, -24);
        return s ? -v : v;
    }
    return std::bit_cast<float>(s | ((e + 112) << 23) | (m << 13));
}
uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }

// ---- the DPAS model shared by both arms: D[t][n] = C[t][n] + sum over stages d = 0..7 of (A[t][2d] B[2d][n] +
// A[t][2d+1] B[2d+1][n]), every pair sum and stage addition rounded to fp32 ----
void dpas_core(const float *C, const uint16_t A[8][16], const uint16_t B[16][16], float *D) {
    for (int t = 0; t < 8; ++t)
        for (int n = 0; n < 16; ++n) {
            float acc = C[16 * t + n];
            for (int d = 0; d < 8; ++d) {
                const float p0 = bf_f(A[t][2 * d]) * bf_f(B[2 * d][n]);
                const float p1 = bf_f(A[t][2 * d + 1]) * bf_f(B[2 * d + 1][n]);
                const float ps = p0 + p1;
                acc = acc + ps;
            }
            D[16 * t + n] = acc;
        }
}

// ---- the emulated API ----
namespace hs {
struct bf16 { uint16_t v; };
struct half { uint16_t v; };
template <class To, class From> To cvt(const From &f) {
    if constexpr (std::is_same_v<To, From>) return f;
    else if constexpr (std::is_same_v<From, half>) { static_assert(std::is_same_v<To, float>, "half -> float only"); return half_to_float(f.v); }
    else { static_assert(std::is_arithmetic_v<To> && std::is_arithmetic_v<From>, "arithmetic conversion"); return (To)f; }
}
template <class T, int M> struct view;
template <class T, int N> struct simd {
    alignas(64) unsigned char b[(size_t)N * sizeof(T)];
    simd() { std::memset(b, 0xA7, sizeof b); } // lanes read before they are written show as wrong values
    simd(const simd &) = default;
    simd &operator=(const simd &) = default;
    template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0> simd(S s) { for (int i = 0; i < N; ++i) set(i, (T)s); }
    template <class U, std::enable_if_t<!std::is_same_v<U, T>, int> = 0> simd(const simd<U, N> &o) { for (int i = 0; i < N; ++i) set(i, cvt<T>(o.get(i))); }
    template <class U> simd(const view<U, N> &v) { for (int i = 0; i < N; ++i) set(i, cvt<T>(v.get(i))); }
    template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0> simd &operator=(S s) { for (int i = 0; i < N; ++i) set(i, (T)s); return *this; }
    template <class U, std::enable_if_t<!std::is_same_v<U, T>, int> = 0> simd &operator=(const simd<U, N> &o) {
        for (int i = 0; i < N; ++i) set(i, cvt<T>(o.get(i)));
        return *this;
    }
    template <class U> simd &operator=(const view<U, N> &v) {
        simd tmp(v);
        *this = tmp;
        return *this;
    }
    T get(int i) const { T v; std::memcpy(&v, b + (size_t)i * sizeof(T), sizeof(T)); return v; }
    void set(int i, T v) { std::memcpy(b + (size_t)i * sizeof(T), &v, sizeof(T)); }
    template <int M, int S> view<T, M> select(int o) { return view<T, M>(b, sizeof b, o, S); }
    template <class U> view<U, (int)((size_t)N * sizeof(T) / sizeof(U))> bit_cast_view() {
        static_assert(((size_t)N * sizeof(T)) % sizeof(U) == 0, "bit_cast_view: whole elements");
        return view<U, (int)((size_t)N * sizeof(T) / sizeof(U))>(b, sizeof b, 0, 1);
    }
    friend simd operator+(const simd &a, const simd &c) {
        simd r;
        for (int i = 0; i < N; ++i) r.set(i, a.get(i) + c.get(i));
        return r;
    }
};
template <class T, int M> struct view {
    unsigned char *base; size_t cap; long off, stride;
    view(unsigned char *b, size_t c, long o, long s) : base(b), cap(c), off(o), stride(s) {
        const long n = (long)(cap / sizeof(T)), last = off + (long)(M - 1) * stride;
        CHECK(off >= 0 && stride >= 1 && last < n, "view region off %ld stride %ld x %d past %ld elements", off, stride, M, n);
    }
    view(const view &) = default;
    view &operator=(const view &r) { // element copy (through a copy: regions may overlap)
        T tmp[M];
        for (int i = 0; i < M; ++i) tmp[i] = r.get(i);
        for (int i = 0; i < M; ++i) set(i, tmp[i]);
        return *this;
    }
    template <class V> view &operator=(const V &src) {
        T tmp[M];
        for (int i = 0; i < M; ++i) tmp[i] = cvt<T>(src.get(i));
        for (int i = 0; i < M; ++i) set(i, tmp[i]);
        return *this;
    }
    size_t at(int i) const {
        const long e = off + (long)i * stride;
        if (e < 0 || (size_t)(e + 1) * sizeof(T) > cap) { CHECK(false, "view element %ld out of %zu bytes", e, cap); return 0; }
        return (size_t)e * sizeof(T);
    }
    T get(int i) const { T v; std::memcpy(&v, base + at(i), sizeof(T)); return v; }
    void set(int i, T v) const { std::memcpy(base + at(i), &v, sizeof(T)); }
    template <int M2, int S2> view<T, M2> select(int o) const { return view<T, M2>(base, cap, off + (long)o * stride, stride * S2); }
};
// registered buffers: loads must fall inside one readable buffer, stores inside one output (counted per word)
struct Region { const unsigned char *p; size_t n; bool out; std::vector<uint16_t> cnt; };
std::vector<Region> regions;
void reg_in(const void *p, size_t n) { regions.push_back({static_cast<const unsigned char *>(p), n, false, {}}); }
void reg_out(const float *p, size_t nf) { regions.push_back({reinterpret_cast<const unsigned char *>(p), nf * 4, true, std::vector<uint16_t>(nf, 0)}); }
// (integer addresses only: no pointer past a buffer is formed, and no two buffers' pointers are compared)
Region *find(const void *p, size_t n, bool out, size_t *off = nullptr) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (Region &r : regions) {
        const uintptr_t b = reinterpret_cast<uintptr_t>(r.p);
        if (r.out != out || a < b) continue;
        const uintptr_t o = a - b;
        if (o > r.n || n > r.n - o) continue; // [o, o + n) inside [0, r.n), the remaining length checked before any sum
        if (off) *off = (size_t)o;
        return &r;
    }
    return nullptr;
}
// local memory of the current work-group
std::vector<unsigned char> slm;
std::vector<uint8_t> slm_set; // per 512-byte slot: written in this work-group's first phase
uint64_t dpas_calls = 0;
template <bool MATH> struct Api {
    template <class T, int N> using simd = hs::simd<T, N>;
    using bf16 = hs::bf16;
    using half = hs::half;
    template <class T, int N> static simd<T, N> load(const T *p) {
        simd<T, N> r;
        const size_t n = (size_t)N * sizeof(T);
        CHECK(reinterpret_cast<uintptr_t>(p) % 16 == 0, "load of %zu bytes not 16-byte aligned", n);
        if (!find(p, n, false)) { CHECK(false, "load of %zu bytes outside every input buffer", n); return r; }
        std::memcpy(r.b, p, n);
        return r;
    }
    template <class T, int N> static void store(T *p, const simd<T, N> &v) {
        static_assert(std::is_same_v<T, float>, "stores are fp32");
        CHECK(reinterpret_cast<uintptr_t>(p) % 16 == 0, "store not 16-byte aligned");
        size_t o = 0;
        Region *r = find(p, (size_t)N * 4, true, &o);
        if (!r) { CHECK(false, "store of %d floats outside every output", N); return; }
        if (o % 4) { CHECK(false, "store at byte %zu of an output: not a whole word", o); return; }
        const size_t w0 = o / 4;
        for (int i = 0; i < N; ++i) ++r->cnt[w0 + i];
        std::memcpy(p, v.b, (size_t)N * 4);
    }
    static simd<float, 128> dpas(const simd<float, 128> &c, const simd<bf16, 256> &b, const simd<bf16, 128> &a) {
        ++dpas_calls;
        if constexpr (!MATH) return c;
        else {
            uint16_t A[8][16], B[16][16];
            float C[128], D[128];
            for (int t = 0; t < 8; ++t)
                for (int k = 0; k < 16; ++k) A[t][k] = a.get(16 * t + k).v;
            for (int k = 0; k < 16; ++k) // packed in pairs: (k, n) at (k / 2) * 32 + 2 n + k % 2
                for (int n = 0; n < 16; ++n) B[k][n] = b.get((k / 2) * 32 + 2 * n + k % 2).v;
            for (int i = 0; i < 128; ++i) C[i] = c.get(i);
            dpas_core(C, A, B, D);
            simd<float, 128> r;
            for (int i = 0; i < 128; ++i) r.set(i, D[i]);
            return r;
        }
    }
    static simd<float, 16> fma(const simd<float, 16> &a, const simd<float, 16> &b, const simd<float, 16> &c) {
        simd<float, 16> r;
        for (int i = 0; i < 16; ++i) r.set(i, std::fma(a.get(i), b.get(i), c.get(i)));
        return r;
    }
    static void slm_store(uint32_t off, const simd<float, 128> &v) {
        if (off % TILE_B || (size_t)off + TILE_B > slm.size()) { CHECK(false, "local store at %u past %zu", off, slm.size()); return; }
        std::memcpy(slm.data() + off, v.b, TILE_B);
        ++slm_set[off / TILE_B];
    }
    static simd<float, 128> slm_load(uint32_t off) {
        simd<float, 128> r;
        if (off % TILE_B || (size_t)off + TILE_B > slm.size()) { CHECK(false, "local load at %u past %zu", off, slm.size()); return r; }
        CHECK(slm_set[off / TILE_B] == 1, "local slot %u read with %d writes", off / TILE_B, slm_set[off / TILE_B]);
        std::memcpy(r.b, slm.data() + off, TILE_B);
        return r;
    }
};
} // namespace hs

// the jobs (xd::EJob / EJobs / ejob_add, xmx_esimd.hpp)
struct HJob { const uint8_t *W; const uint16_t *P; float *y; int lk; int rb0; };
struct HJobs { HJob j[JMAX]; int nj = 0, nrb = 0; };
bool hjob_add(HJobs &m, const uint8_t *W, int rows, const uint16_t *P, float *y, int ldy, int kind) {
    if (m.nj == JMAX || rows % (kind == WK_BF ? 8 : 16) || ldy >= (1 << 14) || rows >= (1 << 14)) return false;
    m.j[m.nj++] = HJob{W, P, y, ldy | rows << 14 | kind << 28, m.nrb};
    m.nrb += (rows + 15) / 16;
    return true;
}
// one launch of shape s on the host: every work-group's threads run phase 1, then (the barrier) phase 2
template <bool MATH, int NT, int TS, int NG> void run_shape(const HJobs &jb, int cols, int mst) {
    using Body = WideBody<hs::Api<MATH>, NT, TS, NG>;
    const int ng = cols / 256, nth = TS * ng;
    const uint64_t d0 = hs::dpas_calls;
    for (int w = 0; w < jb.nrb; ++w) {
        hs::slm.assign((size_t)slm_bytes(NG, Body::NTT), 0xC9);
        hs::slm_set.assign((size_t)NG * Body::NTT, 0);
        for (int lid = 0; lid < nth; ++lid) Body::phase1(jb, cm_pack(cols, mst), lid, w);
        for (int lid = 0; lid < nth; ++lid) Body::phase2(jb, cm_pack(cols, mst), lid, w);
    }
    // the work: 6 DPAS per block of 32 inputs for every (row block, group, live token tile) once, none for dead tiles
    const uint64_t want = (uint64_t)jb.nrb * ng * tiles_live(mst) * 8 * 6;
    CHECK(hs::dpas_calls - d0 == want, "launch of %d x %d tokens: %llu DPAS, want %llu", jb.nrb, mst, (unsigned long long)(hs::dpas_calls - d0),
          (unsigned long long)want);
    ++launches;
}
template <bool MATH> void run(int s, const HJobs &jb, int cols, int mst) {
    const bool g9 = ng_class(cols / 256) == 9;
    switch (s) {
    case 0: g9 ? run_shape<MATH, 2, 1, 9>(jb, cols, mst) : run_shape<MATH, 2, 1, 12>(jb, cols, mst); break;
    case 1: g9 ? run_shape<MATH, 1, 2, 9>(jb, cols, mst) : run_shape<MATH, 1, 2, 12>(jb, cols, mst); break;
    case 2: g9 ? run_shape<MATH, 4, 1, 9>(jb, cols, mst) : run_shape<MATH, 4, 1, 12>(jb, cols, mst); break;
    default: g9 ? run_shape<MATH, 2, 2, 9>(jb, cols, mst) : run_shape<MATH, 2, 2, 12>(jb, cols, mst); break;
    }
}

// ---- a matrix: logical weights, its card layout, the reference value of each weight ----
struct Mat {
    int kind = WK_Q8, rows = 0, cols = 0, rows_pad = 0;
    std::vector<int8_t> code;     // Q8 / Q6: [rows][cols]
    std::vector<uint16_t> d8;     // Q8: half scale [rows][cols / 32]
    std::vector<float> d6;        // Q6: float scale [rows][cols / 16]
    std::vector<uint16_t> wb;     // BF: [rows][cols]
    std::vector<uint8_t> lay;     // Q8E / Q6E / BFE bytes (rows_pad rows)
    double w(int r, int k) const {
        if (kind == WK_BF) return bf_f(wb[(size_t)r * cols + k]);
        if (kind == WK_Q6) return (double)d6[(size_t)r * (cols / 16) + k / 16] * code[(size_t)r * cols + k];
        return (double)half_to_float(d8[(size_t)r * (cols / 32) + k / 32]) * code[(size_t)r * cols + k];
    }
};
// xd::repack_q8e / repack_q6e / repack_bfe (xmx_esimd.hpp) on the host
Mat make_mat(int kind, int rows, int cols, std::mt19937 &rng) {
    Mat m;
    m.kind = kind; m.rows = rows; m.cols = cols;
    m.rows_pad = kind == WK_BF ? (rows + 31) / 32 * 32 : rows;
    const int ng = cols / 256;
    if (kind == WK_BF) {
        m.wb.resize((size_t)rows * cols);
        for (size_t i = 0; i < m.wb.size(); ++i) {
            const uint32_t r = rng();
            uint16_t v = (uint16_t)(0x3C00 + (r & 0x7ff) - 0x400) | (uint16_t)((r >> 16) & 0x8000); // |w| ~ 2^-8 .. 2^-6
            if (i % 211 == 5) v = 0x8000;        // -0
            else if (i % 211 == 17) v = 0x0001;  // the smallest subnormal
            if (i == (size_t)3 * cols + 5) v = 0x7F7F; // the largest finite (row 3 only: its outputs overflow)
            m.wb[i] = v;
        }
        m.lay.assign((size_t)(m.rows_pad / 16) * (cols / 16) * 512, 0);
        const int steps = cols / 16;
        for (int r = 0; r < m.rows_pad; ++r)
            for (int k = 0; k < cols; ++k) {
                const size_t o = (((size_t)(r / 16) * steps + k / 16) * 8 + (k % 16) / 2) * 32 + (r % 16) * 2 + k % 2;
                const uint16_t v = r < rows ? m.wb[(size_t)r * cols + k] : (uint16_t)0;
                std::memcpy(&m.lay[o * 2], &v, 2);
            }
        return m;
    }
    m.code.resize((size_t)rows * cols);
    for (size_t i = 0; i < m.code.size(); ++i)
        m.code[i] = kind == WK_Q6 ? (int8_t)((int)(rng() % 64) - 32) : (int8_t)((int)(rng() % 256) - 128); // -128 included
    if (kind == WK_Q8) {
        m.d8.resize((size_t)rows * (cols / 32));
        for (size_t i = 0; i < m.d8.size(); ++i) {
            uint16_t v = (uint16_t)(0x1800 + rng() % 0x400) | (uint16_t)(rng() % 2 ? 0x8000 : 0);
            if (i % 97 == 7) v = 0x0001;       // a subnormal scale
            else if (i % 97 == 13) v = 0x0000; // a zero scale
            else if (i % 97 == 41) v = 0x7BFF; // the largest finite half
            m.d8[i] = v;
        }
        m.lay.assign((size_t)(rows / 16) * ng * UNIT_Q8, 0);
        for (int r16 = 0; r16 < rows / 16; ++r16)
            for (int g = 0; g < ng; ++g) {
                uint8_t *o = &m.lay[unit_off(WK_Q8, r16, ng, g)];
                for (int n = 0; n < 16; ++n) {
                    const int r = r16 * 16 + n;
                    for (int j = 0; j < 8; ++j) {
                        for (int i = 0; i < 32; ++i) o[512 * j + 64 * (i / 4) + 4 * n + i % 4] = (uint8_t)m.code[(size_t)r * cols + (g * 8 + j) * 32 + i];
                        std::memcpy(o + 4096 + 32 * j + 2 * n, &m.d8[(size_t)r * (cols / 32) + g * 8 + j], 2);
                    }
                }
            }
        return m;
    }
    m.d6.resize((size_t)rows * (cols / 16));
    for (size_t i = 0; i < m.d6.size(); ++i) {
        float v = std::ldexp((float)(1 + rng() % 4095), -20) * (rng() % 2 ? -1.0f : 1.0f); // d * sc: at most 18 bits
        if (i % 89 == 3) v = 0.0f;
        m.d6[i] = v;
    }
    m.lay.assign((size_t)(rows / 16) * ng * UNIT_Q6, 0);
    for (int r16 = 0; r16 < rows / 16; ++r16)
        for (int g = 0; g < ng; ++g) {
            uint8_t *o = &m.lay[unit_off(WK_Q6, r16, ng, g)];
            for (int n = 0; n < 16; ++n) {
                const int r = r16 * 16 + n;
                for (int s = 0; s < 16; ++s) {
                    for (int k = 0; k < 16; ++k) o[256 * s + 64 * (k / 4) + 4 * n + k % 4] = (uint8_t)m.code[(size_t)r * cols + g * 256 + 16 * s + k];
                    std::memcpy(o + 4096 + 64 * s + 4 * n, &m.d6[(size_t)r * (cols / 16) + g * 16 + s], 4);
                }
            }
        }
    return m;
}

// ---- inputs: random (normal, x20 outliers, -0 and 2^-140 sprinkled) or witness rows by token % 6 ----
const char *const set_name[2] = {"random", "witness"};
std::vector<float> make_x(int set, int M, int cols, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)M * cols);
    for (int t = 0; t < M; ++t)
        for (int k = 0; k < cols; ++k) {
            const size_t i = (size_t)t * cols + k;
            float v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
            if (i % 257 == 3) v = -0.0f;
            else if (i % 257 == 11) v = std::ldexp(1.0f, -140);
            if (set == 1) switch (t % 6) {
                case 1: v = std::ldexp(1.0f + (float)(rng() % 1000) / 1000.0f, -(130 + k % 10)) * (rng() % 2 ? -1.0f : 1.0f); break; // subnormal sums
                case 2: if (k % 7 == 0) v = std::ldexp((k / 7) % 2 ? -1.0f : 1.0f, 118); break; // overflow / cancellation order
                case 3: if (k == (37 * t) % cols) v = std::numeric_limits<float>::quiet_NaN(); break;
                case 4: if (k == (53 * t + 5) % cols) v = std::numeric_limits<float>::infinity(); break;
                case 5: v = -0.0f; break;
                default: break;
                }
            x[i] = v;
        }
    return x;
}
bool plain_token(int set, int t) { return set == 0 || t % 6 == 0; }

// xd::split (P[p][t][cols], rows M .. Mpad - 1 zero) and xd::splite<MP> (PE) on the host
std::vector<uint16_t> split_p(const std::vector<float> &x, int M, int Mpad, int cols) {
    const size_t pp = (size_t)Mpad * cols;
    std::vector<uint16_t> P(3 * pp);
    for (int t = 0; t < Mpad; ++t)
        for (int c = 0; c < cols; ++c) {
            uint16_t a, b, d;
            split3(t < M ? x[(size_t)t * cols + c] : 0.0f, a, b, d);
            P[(size_t)t * cols + c] = a; P[pp + (size_t)t * cols + c] = b; P[2 * pp + (size_t)t * cols + c] = d;
        }
    return P;
}
std::vector<uint16_t> split_pe(const std::vector<float> &x, int M, int mp, int cols) {
    const size_t ps = pe_part(mp, cols);
    std::vector<uint16_t> P(3 * ps, 0x7FC1); // poison: splite writes every word
    std::vector<uint8_t> wr(ps, 0);
    for (int t = 0; t < mp; ++t)
        for (int k = 0; k < cols; ++k) {
            const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
            uint16_t a, b, d;
            split3(t < M ? x[(size_t)t * cols + k] : 0.0f, a, b, d);
            const size_t o = ((((size_t)g * 8 + j) * 2 + s) * mp + t) * 16 + e;
            CHECK(o == pe_index(mp, g, j, s, t, e), "pe_index differs from splite's formula");
            P[o] = a; P[ps + o] = b; P[2 * ps + o] = d;
            ++wr[o];
        }
    for (size_t i = 0; i < ps; ++i) CHECK(wr[i] == 1, "PE word %zu written %d times", i, wr[i]);
    return P;
}

// ---- the xd::dense mirror (XDense<SM, SR, NM = 2, NB = 2, KC = 4, C23 = false, G = 8, XS = false, LE / BF, Q6> on
// Mpad = 64): each 8-token x 16-row tile independently, its steps in order with xd::dense's addressing of the layout ----
void dense_mirror(const Mat &m, const std::vector<uint16_t> &P, int Mpad, int Mst, float *Y, int ldy) {
    const int cols = m.cols, steps = cols / 16, nb = cols / 32;
    const size_t pp = (size_t)Mpad * cols;
    const float zero[128] = {};
    for (int r16 = 0; r16 < m.rows_pad / 16; ++r16)
        for (int tm = 0; tm < Mpad / 8; ++tm) {
            float tot[128] = {}, gs[128] = {}, c1[128];
            for (int k = 0; k < steps; ++k) {
                uint16_t B[16][16];
                for (int n = 0; n < 16; ++n)
                    for (int i = 0; i < 16; ++i) {
                        if (m.kind == WK_BF) { // BF: (r16, step k) at 512 ((r16 * steps + k)); dword kk n, half i % 2
                            const size_t o = ((size_t)r16 * steps + k) * 512 + (size_t)((i / 2) * 16 + n) * 4 + (i % 2) * 2;
                            std::memcpy(&B[i][n], &m.lay[o], 2);
                        } else { // LE: sg.load<4> at ((r16 * (nb / 8) + k / 16) * GB + 256 (k % 16)): lane n dword q = codes 4q..4q+3
                            const size_t o = ((size_t)r16 * (nb / 8) + k / 16) * (size_t)unit_bytes(m.kind) + 256 * (k % 16) + 64 * (i / 4) + 4 * n + i % 4;
                            B[i][n] = (uint16_t)(fbits((float)(int8_t)m.lay[o]) >> 16);
                        }
                    }
                uint16_t A[3][8][16];
                for (int p = 0; p < 3; ++p)
                    for (int t = 0; t < 8; ++t)
                        for (int i = 0; i < 16; ++i) A[p][t][i] = P[p * pp + (size_t)(tm * 8 + t) * cols + (size_t)k * 16 + i];
                const bool q6 = m.kind == WK_Q6;
                dpas_core(q6 || k % 2 == 0 ? zero : c1, A[0], B, c1);
                dpas_core(c1, A[1], B, c1);
                dpas_core(c1, A[2], B, c1);
                if (q6 || k % 2 == 1) {
                    float dj[16];
                    for (int n = 0; n < 16; ++n) {
                        if (q6) std::memcpy(&dj[n], &m.lay[((size_t)r16 * (nb / 8) + k / 16) * UNIT_Q6 + 4096 + 64 * (k % 16) + 4 * n], 4);
                        else if (m.kind == WK_BF) dj[n] = 1.0f;
                        else {
                            uint16_t h;
                            const int b = k / 2;
                            std::memcpy(&h, &m.lay[((size_t)r16 * (nb / 8) + b / 8) * 4352 + 4096 + 32 * (b % 8) + 2 * n], 2);
                            dj[n] = half_to_float(h);
                        }
                    }
                    for (int t = 0; t < 8; ++t)
                        for (int n = 0; n < 16; ++n) gs[16 * t + n] = std::fma(dj[n], c1[16 * t + n], gs[16 * t + n]);
                }
                if ((k + 1) % 16 == 0) // a group's end (every 4 chunks of 4 steps)
                    for (int i = 0; i < 128; ++i) { tot[i] = tot[i] + gs[i]; gs[i] = 0.0f; }
            }
            for (int t = 0; t < 8; ++t) {
                const int tok = tm * 8 + t;
                if (tok >= Mst) continue;
                for (int n = 0; n < 16; ++n) {
                    const int row = r16 * 16 + n;
                    if (row < m.rows) Y[(size_t)tok * ldy + row] = tot[16 * t + n];
                }
            }
        }
}

uint64_t dig = 0x9E3779B97F4A7C15ull;
void digest(const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) { dig ^= fbits(p[i]); dig *= 0xFF51AFD7ED558CCDull; dig ^= dig >> 33; }
}

constexpr size_t GUARD = 64;
constexpr uint32_t POISON_W = 0x5A5A5A5Au, POISON_P = 0xA5A5A5A5u;

// ---- 1. plan ----
// the launcher's decode of packed job tables (xdw::refuse_jobs, which xdw::wide_ej calls before any submission)
void test_packed(uintptr_t ok, uintptr_t bad) {
    const uint8_t *W = reinterpret_cast<const uint8_t *>(ok);
    const uint16_t *P = reinterpret_cast<const uint16_t *>(ok);
    float *y = reinterpret_cast<float *>(ok);
    auto one = [&](int lk) { HJobs jb; jb.j[0] = HJob{W, P, y, lk, 0}; jb.nj = 1; jb.nrb = (lk_rows(lk) + 15) / 16; return jb; };
    for (int k : {WK_Q8, WK_BF, WK_Q6}) {
        const int lk = lk_pack(64, 64, k);
        CHECK(lk_kind(lk) == k && lk_rows(lk) == 64 && lk_ldy(lk) == 64, "lk_pack / decode kind %d", k);
        CHECK(!refuse_jobs(one(lk), 2304, 9, 16, 9), "packed kind %d refused", k);
        HJobs jb;
        CHECK(hjob_add(jb, W, 64, P, y, 64, k) && jb.j[0].lk == lk, "hjob_add packs as lk_pack (kind %d)", k);
    }
    // every invalid high nibble, 4 (= Q8E under a mask of 3) and 8-15 (the sign bit) among them, as itself and refused
    for (int k = 3; k < 16; ++k) {
        const int lk = lk_pack(64, 64, k);
        CHECK(lk_kind(lk) == k, "packed kind %d decoded as %d", k, lk_kind(lk));
        const char *why = refuse_jobs(one(lk), 2304, 9, 16, 9);
        CHECK(why && std::string(why) == "job kind", "packed kind %d accepted (%s)", k, why ? why : "no refusal");
    }
    { // a valid job followed by a packed kind 4: the whole launch refused
        HJobs jb;
        CHECK(hjob_add(jb, W, 64, P, y, 64, WK_Q8), "job");
        jb.j[1] = HJob{W, P, y, lk_pack(64, 64, 4), jb.nrb};
        jb.nj = 2; jb.nrb += 4;
        CHECK(refuse_jobs(jb, 2304, 9, 16, 9) != nullptr, "a packed kind 4 behind a valid job accepted");
    }
    HJobs good;
    CHECK(hjob_add(good, W, 64, P, y, 64, WK_Q8) && hjob_add(good, W, 24, P, y, 24, WK_BF) && hjob_add(good, W, 32, P, y, 32, WK_Q6), "jobs");
    CHECK(!refuse_jobs(good, 2304, 17, 32, 9), "a good packed table refused");
    CHECK(!refuse_jobs(good, 3072, 17, 32, 12), "a good packed table refused (3,072 inputs, NG 12)");
    struct BadT { HJobs jb; int cols, mst, mp, ngk; const char *what; };
    std::vector<BadT> bads;
    auto with = [&](auto f, int cols, int mst, int mp, int ngk, const char *what) { HJobs jb = good; f(jb); bads.push_back({jb, cols, mst, mp, ngk, what}); };
    with([](HJobs &) {}, 3072, 17, 32, 9, "3,072 inputs on NG 9 local memory");
    with([](HJobs &) {}, 2304, 17, 16, 9, "17 tokens on 16-token parts");
    with([](HJobs &j) { j.nj = 0; }, 2304, 9, 16, 9, "no jobs");
    with([](HJobs &j) { j.nj = JMAX + 1; }, 2304, 9, 16, 9, "nine jobs");
    with([](HJobs &j) { j.nj = -1; }, 2304, 9, 16, 9, "negative job count");
    with([](HJobs &j) { j.j[1].rb0 += 1; }, 2304, 9, 16, 9, "row blocks out of order");
    with([](HJobs &j) { j.nrb += 1; }, 2304, 9, 16, 9, "row block count");
    with([](HJobs &j) { j.j[2].lk = lk_pack(32, 32, 3); }, 2304, 9, 16, 9, "kind 3");
    with([](HJobs &j) { j.j[1].lk = lk_pack(28, 20, WK_BF); }, 2304, 9, 16, 9, "BF rows % 8");
    with([](HJobs &j) { j.j[0].lk = lk_pack(62, 64, WK_Q8); }, 2304, 9, 16, 9, "ldy < rows");
    with([](HJobs &j) { j.j[0].y = j.j[0].y + 1; }, 2304, 9, 16, 9, "y misaligned");
    with([](HJobs &j) { j.j[2].P = nullptr; }, 2304, 9, 16, 9, "P null");
    for (const BadT &b : bads) CHECK(refuse_jobs(b.jb, b.cols, b.mst, b.mp, b.ngk) != nullptr, "refuse_jobs accepted: %s", b.what);
    (void)bad;
}
void test_plan() {
    CHECK(mp_for(9) == 16 && mp_for(16) == 16 && mp_for(17) == 32 && mp_for(32) == 32, "mp_for");
    for (int n = 1; n <= 32; ++n) CHECK(tiles_live(n) == (n + 7) / 8 && tiles_live(n) * 8 >= n, "tiles_live %d", n);
    CHECK(ng_class(1) == 9 && ng_class(9) == 9 && ng_class(10) == 12 && ng_class(12) == 12, "ng_class");
    for (int s = 0; s < 4; ++s) {
        const int mp = shape_mp(s), ntt = mp / 8;
        CHECK(mp == 16 || mp == 32, "shape %d parts", s);
        CHECK(slm_bytes(12, ntt) <= 24 * 1024 && SHAPES[s].ts * 12 <= 24, "shape %d local memory / threads", s);
        for (int g = 0; g < 12; ++g)
            for (int t = 0; t < ntt; ++t) CHECK(slm_off(ntt, g, t) + TILE_B <= (uint32_t)slm_bytes(12, ntt), "slot %d %d", g, t);
    }
    CHECK(unit_bytes(WK_Q8) == 4352 && unit_bytes(WK_Q6) == 5120 && unit_bytes(WK_BF) == 8192, "unit bytes");
    for (int s = 0; s < 2; ++s)
        for (int kk = 0; kk < 8; ++kk)
            for (int h = 0; h < 2; ++h) { // pairs' regions: input 2kk + h of step s, row n at pair_off + h + 4n = code_byte
                for (int n = 0; n < 16; ++n) CHECK(pair_off(s, kk) + h + 4 * n == code_byte(16 * s + 2 * kk + h, n), "pair_off %d %d %d", s, kk, n);
            }
    for (int j = 0; j < 8; ++j)
        for (int s = 0; s < 2; ++s) CHECK(bf_step(j, s) == 512 * (2 * j + s) && q6_scale(j) + 64 * s == 4096 + 64 * (2 * j + s), "bf_step / q6_scale");
    alignas(16) static unsigned char buf[64];
    const uintptr_t ok = reinterpret_cast<uintptr_t>(buf), bad = ok + 4;
    const JobDesc good{WK_Q8, 64, 64, ok, ok, ok};
    CHECK(!refuse(&good, 1, 2304, 9, 16), "a good launch refused");
    CHECK(!refuse(&good, 1, 3072, 32, 32), "a good launch refused (3,072 inputs)");
    struct Bad { JobDesc j; int nj, cols, mst, mp; const char *what; };
    const Bad bads[] = {
        {good, 0, 2304, 9, 16, "no jobs"}, {good, 9, 2304, 9, 16, "nine jobs"}, {good, 1, 2300, 9, 16, "cols % 256"},
        {good, 1, 3328, 9, 16, "13 groups"}, {good, 1, 0, 9, 16, "no inputs"}, {good, 1, 2304, 0, 16, "no tokens"},
        {good, 1, 2304, 17, 16, "17 tokens on 16-token parts"}, {good, 1, 2304, 33, 32, "33 tokens"},
        {{WK_Q8, 24, 24, ok, ok, ok}, 1, 2304, 9, 16, "Q8 rows % 16"}, {{WK_BF, 20, 20, ok, ok, ok}, 1, 2304, 9, 16, "BF rows % 8"},
        {{WK_Q8, 64, 60, ok, ok, ok}, 1, 2304, 9, 16, "ldy < rows"}, {{WK_Q8, 64, 66, ok, ok, ok}, 1, 2304, 9, 16, "ldy % 4"},
        {{3, 64, 64, ok, ok, ok}, 1, 2304, 9, 16, "kind 3"}, {{WK_Q8, 64, 64, bad, ok, ok}, 1, 2304, 9, 16, "W misaligned"},
        {{WK_Q8, 64, 64, ok, bad, ok}, 1, 2304, 9, 16, "P misaligned"}, {{WK_Q8, 64, 64, ok, ok, bad}, 1, 2304, 9, 16, "y misaligned"},
        {{WK_Q8, 64, 64, 0, ok, ok}, 1, 2304, 9, 16, "W null"}, {{WK_Q8, 1 << 14, 1 << 14, ok, ok, ok}, 1, 2304, 9, 16, "rows 16384"},
    };
    for (const Bad &b : bads) {
        JobDesc js[JMAX + 1];
        for (auto &j : js) j = b.j;
        CHECK(refuse(js, b.nj, b.cols, b.mst, b.mp) != nullptr, "refuse accepted: %s", b.what);
    }
    test_packed(ok, bad);
    int rb0[JMAX] = {0, 3, 3, 7, 20, 21, 30, 31};
    for (int w = 0; w < 40; ++w) {
        int want = 0;
        for (int k = 0; k < 5; ++k) if (w >= rb0[k]) want = k;
        CHECK(job_of(rb0, 5, w) == want, "job_of %d", w); // (an empty job 1 is skipped by its successor)
    }
    std::printf("1. plan: refuse, packed job tables (kinds 3-15 refused as themselves), widths, local memory, pairs regions, job lookup checked\n");
}

// ---- 2. coverage on the real shapes (arithmetic off) ----
struct RealShape { int kind, rows, cols; const char *name; };
const RealShape REAL[] = {
    {WK_Q8, 3072, 2304, "Q8E attn_q / attn_gate"}, {WK_Q8, 1024, 2304, "Q8E attn_k / attn_v"}, {WK_Q8, 384, 2304, "Q8E attn_rel"},
    {WK_Q8, 2304, 3072, "Q8E attn_output"}, {WK_Q6, 3072, 2304, "Q6E attn_q / attn_gate"}, {WK_Q6, 1024, 2304, "Q6E attn_k"},
    {WK_Q6, 384, 2304, "Q6E attn_rel"}, {WK_BF, 24, 2304, "BFE attn_sink_proj"}, {WK_BF, 32, 2304, "BFE attn_k/v_conv_proj"},
};
void test_coverage() {
    long nrun = 0;
    for (const RealShape &rs : REAL) {
        const int rows_pad = rs.kind == WK_BF ? (rs.rows + 31) / 32 * 32 : rs.rows, ng = rs.cols / 256;
        std::vector<uint8_t> W((size_t)(rows_pad / 16) * ng * unit_bytes(rs.kind), 0);
        for (int s = 0; s < 4; ++s) {
            const int mp = shape_mp(s);
            std::vector<uint16_t> P(3 * pe_part(mp, rs.cols), 0);
            const int ldy = rs.rows;
            std::vector<float> Y((size_t)TOK_MAX * ldy);
            for (int mst : {1, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32}) {
                if (mst > mp) continue;
                hs::regions.clear();
                hs::reg_in(W.data(), W.size()); hs::reg_in(P.data(), P.size() * 2); hs::reg_out(Y.data(), Y.size());
                HJobs jb;
                CHECK(hjob_add(jb, W.data(), rs.rows, P.data(), Y.data(), ldy, rs.kind), "job");
                run<false>(s, jb, rs.cols, mst);
                const std::vector<uint16_t> &cnt = hs::regions.back().cnt;
                long bad = 0;
                for (int t = 0; t < TOK_MAX; ++t)
                    for (int r = 0; r < ldy; ++r) bad += cnt[(size_t)t * ldy + r] != (t < mst ? 1 : 0);
                CHECK(bad == 0, "%s %s %d tokens: %ld output words not written exactly once (or written past the step)", rs.name, SHAPE_NAME[s], mst, bad);
                words += (uint64_t)mst * ldy;
                ++nrun;
            }
        }
    }
    std::printf("2. coverage: %ld launches over the 9 real shapes x 4 kernel shapes x 1-32 tokens: loads in bounds, outputs once, local sums before use\n", nrun);
}

// ---- 3. / 4. arithmetic ----
// tokens < mst, rows < rows: bitwise; everything else of both buffers (red zones, the row-stride gap, tokens past the
// step) still its arm's poison (ref: the mirror's, got: the kernel's)
long compare_case(const char *what, const float *ref, const float *got, int mst, int ldy, int rows, size_t cap, uint32_t poison_ref, uint32_t poison_got) {
    long diff = 0, tail = 0, rtail = 0;
    for (size_t i = 0; i < cap; ++i) {
        const bool live = i >= GUARD && i < GUARD + (size_t)mst * ldy && (int)((i - GUARD) % (size_t)ldy) < rows;
        if (live) diff += fbits(ref[i]) != fbits(got[i]);
        else {
            tail += fbits(got[i]) != poison_got;
            rtail += fbits(ref[i]) != poison_ref;
        }
    }
    words += (uint64_t)mst * rows;
    CHECK(diff == 0 && tail == 0 && rtail == 0, "%s: %ld differing words, %ld kernel / %ld mirror red-zone, gap or tail words written", what, diff, tail, rtail);
    return diff + tail + rtail;
}
// the mirror against double sums of the dequantized weights (plain tokens: no witness rows)
long refs = 0; // reference outputs checked
void check_reference(const Mat &m, const std::vector<float> &x, int set, int mst, const float *y, int ldy, double &worst) {
    for (int t = 0; t < mst; ++t) {
        if (!plain_token(set, t)) continue;
        for (int r = 0; r < m.rows; ++r) {
            double ex = 0, ab = 0;
            bool fin = true;
            for (int k = 0; k < m.cols; ++k) {
                const double w = m.w(r, k), xv = x[(size_t)t * m.cols + k];
                ex += w * xv; ab += std::fabs(w * xv);
                fin = fin && std::isfinite(w * xv);
            }
            const float v = y[(size_t)t * ldy + r];
            if (!fin) continue;                  // an Inf / NaN product: no finite reference
            if (ab > std::ldexp(1.0, 120)) continue; // near the fp32 range: an overflow is allowed
            // a finite, bounded reference: the output must be finite, and exactly zero when every product is
            ++refs;
            CHECK(std::isfinite(v), "reference: kind %d row %d token %d: output %a for a finite reference (sum|w x| %g)", m.kind, r, t, (double)v, ab);
            if (!std::isfinite(v)) continue;
            if (ab == 0.0) {
                CHECK(v == 0.0f, "reference: kind %d row %d token %d: %a where every product is zero", m.kind, r, t, (double)v);
                continue;
            }
            const double e = std::fabs(v - ex) / (ab * std::ldexp(1.0, -24));
            worst = std::max(worst, e);
            CHECK(e <= 4096.0, "reference: kind %d row %d token %d: error %.1f x 2^-24 sum|w x|", m.kind, r, t, e);
        }
    }
}
void test_arith() {
    std::mt19937 rng(77);
    long ncase = 0;
    double worst = 0;
    struct Cfg { int kind, rows, cols; std::vector<int> toks; };
    std::vector<int> all;
    for (int n = 1; n <= 32; ++n) all.push_back(n);
    const std::vector<int> edge = {9, 15, 16, 17, 31, 32};
    const std::vector<Cfg> cfgs = {
        {WK_Q8, 32, 256, all}, {WK_Q8, 48, 512, all}, {WK_Q6, 32, 512, all}, {WK_BF, 24, 512, all}, {WK_BF, 32, 256, all},
        {WK_Q8, 32, 2304, edge}, {WK_Q8, 32, 3072, edge}, {WK_Q6, 32, 2304, edge}, {WK_BF, 24, 2304, edge}, {WK_BF, 32, 2304, edge},
    };
    for (const Cfg &cf : cfgs) {
        const Mat m = make_mat(cf.kind, cf.rows, cf.cols, rng);
        for (int set = 0; set < 2; ++set)
            for (int mst : cf.toks) {
                const std::vector<float> x = make_x(set, mst, cf.cols, rng);
                const int ldy = cf.rows;
                const size_t cap = 2 * GUARD + (size_t)TOK_MAX * ldy;
                std::vector<float> yp(cap), yw(cap);
                std::fill(yp.begin(), yp.end(), std::bit_cast<float>(POISON_P));
                const std::vector<uint16_t> P = split_p(x, mst, 64, cf.cols);
                dense_mirror(m, P, 64, mst, yp.data() + GUARD, ldy);
                check_reference(m, x, set, mst, yp.data() + GUARD, ldy, worst);
                digest(yp.data() + GUARD, (size_t)mst * ldy);
                for (int s = 0; s < 4; ++s) {
                    const int mp = shape_mp(s);
                    if (mst > mp) continue;
                    const std::vector<uint16_t> Pe = split_pe(x, mst, mp, cf.cols);
                    std::fill(yw.begin(), yw.end(), std::bit_cast<float>(POISON_W));
                    hs::regions.clear();
                    hs::reg_in(m.lay.data(), m.lay.size()); hs::reg_in(Pe.data(), Pe.size() * 2); hs::reg_out(yw.data() + GUARD, (size_t)TOK_MAX * ldy);
                    HJobs jb;
                    CHECK(hjob_add(jb, m.lay.data(), cf.rows, Pe.data(), yw.data() + GUARD, ldy, cf.kind), "job");
                    run<true>(s, jb, cf.cols, mst);
                    char what[160];
                    std::snprintf(what, sizeof what, "kind %d %d x %d, %d tokens, %s, %s", cf.kind, cf.rows, cf.cols, mst, set_name[set], SHAPE_NAME[s]);
                    compare_case(what, yp.data(), yw.data(), mst, ldy, cf.rows, cap, POISON_P, POISON_W);
                    ++ncase;
                }
            }
    }
    std::printf("3. arithmetic: %ld kernel runs against the xd::dense mirror, every word bitwise, both arms' red zones clean; mirror vs double: %ld "
                "bounded finite outputs, all finite, worst %.2f x 2^-24 sum|w x|\n", ncase, refs, worst);
}
void test_fused() {
    std::mt19937 rng(91);
    const int cols = 2304;
    const Mat ms[4] = {make_mat(WK_Q8, 48, cols, rng), make_mat(WK_BF, 24, cols, rng), make_mat(WK_Q6, 32, cols, rng), make_mat(WK_BF, 32, cols, rng)};
    const int ldys[4] = {52, 28, 32, 36};
    long ncase = 0;
    for (int mst : {9, 16, 17, 32})
        for (int set = 0; set < 2; ++set) {
            std::vector<float> xs[4];
            for (int k = 0; k < 4; ++k) xs[k] = make_x(set, mst, cols, rng);
            std::vector<float> yp[4];
            for (int k = 0; k < 4; ++k) {
                yp[k].assign(2 * GUARD + (size_t)TOK_MAX * ldys[k], std::bit_cast<float>(POISON_P));
                dense_mirror(ms[k], split_p(xs[k], mst, 64, cols), 64, mst, yp[k].data() + GUARD, ldys[k]);
                digest(yp[k].data() + GUARD, (size_t)mst * ldys[k]);
            }
            for (int s = 0; s < 4; ++s) {
                const int mp = shape_mp(s);
                if (mst > mp) continue;
                std::vector<uint16_t> pe[4];
                std::vector<float> yw[4];
                hs::regions.clear();
                HJobs jb;
                for (int k = 0; k < 4; ++k) {
                    pe[k] = split_pe(xs[k], mst, mp, cols);
                    yw[k].assign(2 * GUARD + (size_t)TOK_MAX * ldys[k], std::bit_cast<float>(POISON_W));
                    hs::reg_in(ms[k].lay.data(), ms[k].lay.size()); hs::reg_in(pe[k].data(), pe[k].size() * 2);
                    hs::reg_out(yw[k].data() + GUARD, (size_t)TOK_MAX * ldys[k]);
                    CHECK(hjob_add(jb, ms[k].lay.data(), ms[k].rows, pe[k].data(), yw[k].data() + GUARD, ldys[k], ms[k].kind), "job");
                }
                run<true>(s, jb, cols, mst);
                for (int k = 0; k < 4; ++k) {
                    char what[160];
                    std::snprintf(what, sizeof what, "fused job %d (kind %d, %d rows, ldy %d), %d tokens, %s, %s", k, ms[k].kind, ms[k].rows, ldys[k], mst,
                                  set_name[set], SHAPE_NAME[s]);
                    compare_case(what, yp[k].data(), yw[k].data(), mst, ldys[k], ms[k].rows, yw[k].size(), POISON_P, POISON_W);
                    digest(yw[k].data() + GUARD, (size_t)mst * ldys[k]);
                }
                ++ncase;
            }
        }
    std::printf("4. fused: %ld launches of 4 mixed jobs (Q8E 48, BFE 24, Q6E 32, BFE 32 rows; strides 52/28/32/36) bitwise\n", ncase);
}
} // namespace

int main() {
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "FMA";
#endif
    std::printf("test_wide_dense (%s build)\n", mode);
    test_plan();
    test_coverage();
    test_arith();
    test_fused();
    std::printf("%s: %d failures, %llu launches, %llu DPAS calls, %llu compared / covered words, digest %016llx\n", fails ? "FAIL" : "PASS", fails,
                (unsigned long long)launches, (unsigned long long)hs::dpas_calls, (unsigned long long)words, (unsigned long long)dig);
    return fails ? 1 : 0;
}
