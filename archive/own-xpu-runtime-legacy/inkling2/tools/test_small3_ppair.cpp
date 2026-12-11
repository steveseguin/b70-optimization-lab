// test_small3_ppair: host checks of src/xmx_small3_ppair.hpp, built with -DINK_SMALL3_PPAIR_HOST_ONLY. The test runs
// the card's own step schedule (s3p::run_sg / s3p::seg_body, the same template source the kernel instantiates) over a
// 16-lane host emulation of the sub-group (HostSG: per-row A loads with lane k <- row[k], nvd::DecPP's 8 words per lane
// as the B operand, the floatM accumulators as [lane][m]). It compares that against an independent line-by-line
// transcription of production xm::XSmall3<MMAX, MODE, 4, PF, 0, 2, false> with joint_matrix semantics: A M x 16
// row-major at stride cols, the B tile from xm::decode_vals' top halves in apply order (element e = k), C M x 16,
// joint_matrix_mad, the c1 + c23 apply and the row-major store at stride ncol.
// Both use the same DPAS model (acc, then the 16 exact bf16 products added in k order in fp32, so it is order
// sensitive), so any difference is a difference in operands, order, addresses or stores.
//  1. decoder: nvd::DecPP == nvd::DecInc (the incumbent's decode_vals / decode_raw, line for line) on every
//     (place, code, scale byte) = 65,536 cases plus 2^20 random steps, and DecPP's word halfword e == the top half of
//     decode_vals' value e (production's B apply order e = k), signed zero, 0x7F -> +0, 0xFF -> 240 x 2^15
//  2. index maps: width_of (cnt 1..8 -> 1, 2, 4, 4, 8, 8, 8, 8), shape_ok (production's rule), place / blkof / colof
//     over the whole grid of both shapes (every (row block, segment) once; gate|up 9 x 16 steps; down 4 x 16 + 8),
//     next_pass, s_base / s_off in bounds
//  3. A rows: for M in {1, 2, 4, 8}, both shapes, row0 / segment / step / part sweeps: lane k element r of the emulated
//     load at pa + a_off(p, pp, 0, cols, kk) is P[p pp + (row0 + r) cols + 16 (k0 + kk) + k] (successive rows cols
//     apart), every row address is an even halfword offset (4-byte aligned block reads), and the contiguous-across-rows
//     packing Codex warned about would select different words for every M > 1
//  4. kernels: gate|up (cols 2304, nff 1152, ncol 2304, nrb 72: 9 segments of 16 steps) and down (cols 1152, ncol 2304,
//     nrb 72: segments 16, 16, 16, 16 and a short last one of 8) with MMAX 8 tiles of cnt 1..8 (widths 1, 2, 4, 4, 8, 8,
//     8, 8, padded rows read and stored; the whole grid), tiles past ntiles (no store), `one`, PF 1 (production) and PF 4, MMAX 1,
//     synthetic weights in the tile layout with every scale byte (0x00, 0x7F, 0x80, 0xFF and the UE4M3 subnormals forced
//     often) and random codes (code 8 = -0), inputs with signed zeros: every word of S (poisoned) equal, written words
//     counted against the expected M x 16 x 2 per (tile, row block, segment)
//  5. sensitivity: 5 schedule mutants (seg_body MUT 1-5), 2 A-packing mutants and 2 decoder mutants each change S
//  6. build mode: MacFma / MacSep canary; the DIGEST line (all S words of section 4) must match the -DINK_NO_FMA build
// Build from inkling2, and again with -DINK_NO_FMA; both runs must pass and print the same DIGEST:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_small3_ppair.cpp -o /tmp/test_small3_ppair && /tmp/test_small3_ppair
#define INK_SMALL3_PPAIR_HOST_ONLY 1
#define INK_DOWN_TAIL_HOST_ONLY 1
#include "../src/xmx_small3_ppair.hpp"
#include "../src/xmx_moe_down_tail.hpp" // dt::MacFma / MacSep / MacBuild (the build-mode canary)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <type_traits>
#include <vector>

using namespace ink;
using H = nvd::HostOps;

static int fails = 0;
static long cases = 0;
#define CHECK(c, ...)                                                                                                      \
    do {                                                                                                                   \
        ++cases;                                                                                                           \
        if (!(c)) {                                                                                                        \
            if (++fails <= 40) {                                                                                           \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                           \
                std::printf(__VA_ARGS__);                                                                                  \
                std::puts("");                                                                                             \
            }                                                                                                              \
        }                                                                                                                  \
    } while (0)

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float fl(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static float bf2f(uint16_t h) { return fl((uint32_t)h << 16); }
static void fnv(uint64_t &h, uint32_t w) {
    for (int i = 0; i < 4; ++i) { h ^= (w >> (8 * i)) & 0xFFu; h *= 0x100000001B3ull; }
}
static constexpr uint32_t POISON = 0xA5A5A5A5u;

// ---- production's fetch (xm::fetch16t / fetch4t / fetchn, tile layout), host transcription ----
struct HRaw { uint64_t cw; uint32_t sc; };
static HRaw h_fetch16t(const uint8_t *wb, int k, int ln) {
    const int s = k & (s3p::TP - 1);
    const uint8_t *pb = wb + (size_t)(k - s) * s3p::TB;
    uint64_t cw;
    std::memcpy(&cw, pb + 128 * s + 8 * ln, 8);
    return HRaw{cw, pb[512 + 4 * ln + s]};
}
static void h_fetch4t(const uint8_t *wb, int k, int ln, HRaw *r) {
    const uint8_t *pb = wb + (size_t)k * s3p::TB;
    uint32_t sc;
    std::memcpy(&sc, pb + 512 + 4 * ln, 4);
    for (int i = 0; i < s3p::TP; ++i) {
        uint64_t cw;
        std::memcpy(&cw, pb + 128 * i + 8 * ln, 8);
        r[i] = HRaw{cw, (sc >> (8 * i)) & 0xFFu};
    }
}
template <int N> static void h_fetchn(const uint8_t *wb, int k, int ln, HRaw *r) {
    if constexpr (N % s3p::TP == 0) {
        for (int p = 0; p < N; p += s3p::TP) h_fetch4t(wb, k + p, ln, r + p);
    } else {
        for (int i = 0; i < N; ++i) r[i] = h_fetch16t(wb, k + i, ln);
    }
}

// ---- the DPAS model: acc, then the 16 exact bf16 x bf16 products in k order, fp32 adds (order sensitive) ----
static long dpas_calls = 0;
static float dpas_model(float acc, const uint16_t *a, const uint16_t *b) {
    float s = acc;
    for (int k = 0; k < 16; ++k) {
        const float p = bf2f(a[k]) * bf2f(b[k]); // exact (8 x 8 significant bits)
        s = s + p;
    }
    return s;
}

// ---- the candidate's operations: a 16-lane host emulation of s3p::DevSG ----
// Dec: the B decoder (DecPP, or a mutant). AMUT: 1 rows contiguous (p + 16 r, the wrong load), 2 rows reversed.
template <class Dec, int AMUT = 0> struct HostSG {
    int cols, ncol;
    struct Raw { HRaw l[16]; };
    template <int M> struct A { uint16_t v[16][M]; }; // lane k, component r = A[r][k]
    struct B { uint32_t w[16][8]; };                  // lane n, word j = B[2j][n] | B[2j + 1][n] << 16
    template <int M> struct C { float v[16][M]; };    // lane n, component m = C[m][n]
    template <int PF> void fetch(const uint8_t *w, int k, Raw *r) const {
        for (int n = 0; n < 16; ++n) {
            HRaw t[PF];
            h_fetchn<PF>(w, k, n, t);
            for (int i = 0; i < PF; ++i) r[i].l[n] = t[i];
        }
    }
    B bop(const Raw &r) const {
        B b;
        for (int n = 0; n < 16; ++n) Dec::words(r.l[n].cw, r.l[n].sc, b.w[n]);
        return b;
    }
    // the card's per-row sub-group block read: lane k <- row[k], row r at p + r cols
    template <int M> A<M> load_a(const uint16_t *p) const {
        A<M> a;
        for (int r = 0; r < M; ++r) {
            const uint16_t *row = p + (size_t)r * (size_t)cols;
            if constexpr (AMUT == 1) row = p + (size_t)r * 16;
            if constexpr (AMUT == 2) row = p + (size_t)(M - 1 - r) * (size_t)cols;
            for (int k = 0; k < 16; ++k) a.v[k][r] = row[k];
        }
        return a;
    }
    template <int M> C<M> dpas(const A<M> &a, const B &b, const C<M> &c) const {
        C<M> o;
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) {
                uint16_t ar[16], bc[16];
                for (int k = 0; k < 16; ++k) {
                    ar[k] = a.v[k][m];
                    bc[k] = (uint16_t)(b.w[n][k >> 1] >> (16 * (k & 1)));
                }
                o.v[n][m] = dpas_model(c.v[n][m], ar, bc);
            }
        ++dpas_calls;
        return o;
    }
    template <int M> static C<M> zero() {
        C<M> c;
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) c.v[n][m] = 0.0f;
        return c;
    }
    template <int M> static C<M> add(const C<M> &u, const C<M> &v) {
        C<M> o;
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) o.v[n][m] = u.v[n][m] + v.v[n][m];
        return o;
    }
    template <int M> void store(float *so, const C<M> &c) const {
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < 16; ++n) so[s3p::s_off(m, ncol, n)] = c.v[n][m];
    }
};
using HostPP = HostSG<nvd::DecPP<H>>;

// ---- the reference: production XSmall3<MMAX, MODE, SR, PF, 0, 2, false>::operator() + body<M>, transcribed ----
struct RefJob {
    const uint8_t *W; size_t estride; int cols, nff, ncol, ntiles;
    const int32_t *tile_n, *tile_s0, *tile_exp;
    const uint16_t *P; size_t pp; bool one; float *S;
};
// joint_matrix_mad on an M x 16 C with A [M][16] and the packed B [k][n]
static void jm_mad(float (*c)[16], const uint16_t (*a)[16], const uint16_t (*b)[16], int M) {
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < 16; ++n) {
            uint16_t bc[16];
            for (int k = 0; k < 16; ++k) bc[k] = b[k][n];
            c[m][n] = dpas_model(c[m][n], a[m], bc);
        }
}
template <int MMAX, int MODE, int SR, int PF> static void ref_sg(const RefJob &J, int t, int gi, int sgi) {
    if (t >= J.ntiles) return;
    const int steps = J.cols / 16, nseg = (steps + 16 - 1) / 16;
    const int seg = gi % nseg, rbk = (gi / nseg) * SR + sgi;
    const int k0 = seg * 16, ns = std::min(16, steps - k0), cnt = J.tile_n[t];
    auto blkof = [&](int rb, int j) { return MODE == 1 ? rb * 2 + j : j * (J.nff / 16) + rb; };
    auto colof = [&](int rb, int j) { return MODE == 1 ? rb * 32 + j * 16 : j * J.nff + rb * 16; };
    const uint8_t *We = J.W + (size_t)J.tile_exp[t] * J.estride;
    const uint8_t *w0 = We + (size_t)blkof(rbk, 0) * steps * 144, *w1 = We + (size_t)blkof(rbk, 1) * steps * 144;
    const size_t row0 = J.one ? 0 : (size_t)J.tile_s0[t];
    float *sb = J.S + (size_t)(t * nseg + seg) * MMAX * J.ncol, *so = sb + colof(rbk, 0), *so1 = sb + colof(rbk, 1);
    const int M = MMAX == 1 ? 1 : (cnt <= 1 ? 1 : cnt <= 2 ? 2 : cnt <= 4 ? 4 : 8);
    // body<M>
    HRaw r0[PF][16], r1[PF][16];
    for (int n = 0; n < 16; ++n) {
        HRaw a[PF], b[PF];
        h_fetchn<PF>(w0, k0, n, a);
        h_fetchn<PF>(w1, k0, n, b);
        for (int i = 0; i < PF; ++i) { r0[i][n] = a[i]; r1[i][n] = b[i]; }
    }
    float c1[2][8][16], c23[2][8][16];
    for (int j = 0; j < 2; ++j)
        for (int m = 0; m < 8; ++m)
            for (int n = 0; n < 16; ++n) c1[j][m][n] = c23[j][m][n] = 0.0f; // joint_matrix_fill(0.0f)
    const uint16_t *pa = J.P + row0 * (size_t)J.cols + (size_t)k0 * 16;
    for (int b = 0; b < ns; b += PF) {
        HRaw n0[PF][16], n1[PF][16];
        const int kn = k0 + std::min(b + PF, ns - PF);
        for (int n = 0; n < 16; ++n) {
            HRaw a[PF], c[PF];
            h_fetchn<PF>(w0, kn, n, a);
            h_fetchn<PF>(w1, kn, n, c);
            for (int i = 0; i < PF; ++i) { n0[i][n] = a[i]; n1[i][n] = c[i]; }
        }
        for (int i = 0; i < PF; ++i) {
            const int kk = b + i;
            uint16_t B0[16][16], B1[16][16]; // [k][n]: the apply writes element e = value e of lane n's decode_vals, top half
            for (int n = 0; n < 16; ++n) {
                float v0[16], v1[16];
                nvd::DecInc<H>::vals(r0[i][n].cw, r0[i][n].sc, v0);
                nvd::DecInc<H>::vals(r1[i][n].cw, r1[i][n].sc, v1);
                for (int e = 0; e < 16; ++e) { B0[e][n] = (uint16_t)(bits(v0[e]) >> 16); B1[e][n] = (uint16_t)(bits(v1[e]) >> 16); }
            }
            uint16_t X[3][8][16]; // joint_matrix_load(x_p, pa + p pp + kk 16, cols): A[r][k] = base[r cols + k]
            for (int p = 0; p < 3; ++p)
                for (int r = 0; r < M; ++r)
                    for (int k = 0; k < 16; ++k) X[p][r][k] = pa[(size_t)p * J.pp + (size_t)kk * 16 + (size_t)r * J.cols + k];
            jm_mad(c1[0], X[0], B0, M);
            jm_mad(c23[0], X[1], B0, M);
            jm_mad(c23[0], X[2], B0, M);
            jm_mad(c1[1], X[0], B1, M);
            jm_mad(c23[1], X[1], B1, M);
            jm_mad(c23[1], X[2], B1, M);
        }
        for (int i = 0; i < PF; ++i)
            for (int n = 0; n < 16; ++n) { r0[i][n] = n0[i][n]; r1[i][n] = n1[i][n]; }
    }
    for (int j = 0; j < 2; ++j) {
        float *o = j ? so1 : so;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < 16; ++n) {
                c1[j][m][n] = c1[j][m][n] + c23[j][m][n]; // joint_matrix_apply(c1, c23): u = u + v
                o[(size_t)m * J.ncol + n] = c1[j][m][n];  // joint_matrix_store(c1, o, ncol, row_major)
            }
    }
}

// ---- synthetic operands ----
// NVFP4 tile-layout weights: random code bytes (code 8 = -0) and scale bytes, with 0x00 / 0x7F / 0x80 / 0xFF and the
// UE4M3 subnormals 0x01..0x07 forced on a quarter of the scale bytes
static std::vector<uint8_t> make_weights(int ne, int rows, int cols, uint64_t seed) {
    const int steps = cols / 16, nblk = rows / 16;
    std::vector<uint8_t> w((size_t)ne * nblk * steps * s3p::TB);
    std::mt19937_64 rng(seed);
    for (auto &b : w) b = (uint8_t)rng();
    static const uint8_t special[] = {0x00, 0x7F, 0x80, 0xFF, 0x01, 0x07, 0x7E, 0xFE, 0x08, 0x38};
    for (size_t pass = 0; pass < w.size() / ((size_t)s3p::TP * s3p::TB); ++pass) {
        uint8_t *sc = w.data() + pass * s3p::TP * s3p::TB + 512;
        for (int i = 0; i < 64; ++i)
            if (rng() % 4 == 0) sc[i] = special[rng() % (sizeof special)];
    }
    return w;
}
// bf16 input parts: a quarter of the part-0 words +-0 scattered, parts 1 / 2 smaller (as split3's), random signs
static std::vector<uint16_t> make_parts(size_t pp, uint64_t seed) {
    std::vector<uint16_t> P(3 * pp);
    std::mt19937_64 rng(seed);
    for (int p = 0; p < 3; ++p)
        for (size_t i = 0; i < pp; ++i) {
            const uint64_t r = rng();
            uint16_t h;
            if (r % 16 == 0) h = (r & 0x100) ? 0x8000u : 0x0000u;
            else {
                const uint32_t e = 120u + (uint32_t)((r >> 8) % 15) - 8u * (uint32_t)p, m = (uint32_t)((r >> 16) & 0x7Fu), s = (uint32_t)((r >> 24) & 1u);
                h = (uint16_t)((s << 15) | (e << 7) | m);
            }
            P[(size_t)p * pp + i] = h;
        }
    return P;
}

// ---- 1. decoder ----
static int code_at(uint64_t cw, int i) { return (int)((cw >> (8 * (i & 7) + 4 * (i >> 3))) & 15u); }
static uint64_t make_cw(const int *code) {
    uint64_t cw = 0;
    for (int i = 0; i < 16; ++i) cw |= (uint64_t)(code[i] & 15) << (8 * (i & 7) + 4 * (i >> 3));
    return cw;
}
static void dec_step(uint64_t cw, uint32_t sc) {
    uint32_t wi[8], wp[8];
    float vi[16];
    nvd::DecInc<H>::words(cw, sc, wi);
    nvd::DecInc<H>::vals(cw, sc, vi);
    nvd::DecPP<H>::words(cw, sc, wp);
    for (int j = 0; j < 8; ++j) CHECK(wp[j] == wi[j], "cw %016llx sc %x word %d: PPAIR %08x INC %08x", (unsigned long long)cw, sc, j, wp[j], wi[j]);
    for (int e = 0; e < 16; ++e) // operand halfword e (word e / 2, low half for even e) == the apply's element e
        CHECK((uint16_t)(wp[e >> 1] >> (16 * (e & 1))) == (uint16_t)(bits(vi[e]) >> 16), "cw %016llx sc %x halfword %d", (unsigned long long)cw, sc, e);
}
static void test_decoder() {
    long n = 0;
    for (uint32_t sc = 0; sc < 256; ++sc)
        for (int pat = 0; pat < 2; ++pat)
            for (int r = 0; r < 16; ++r) {
                int code[16];
                for (int i = 0; i < 16; ++i) code[i] = pat == 0 ? (r + i) & 15 : (r + 5 * i + 3 * (i >> 3)) & 15;
                const uint64_t cw = make_cw(code);
                for (int i = 0; i < 16; ++i) CHECK(code_at(cw, i) == code[i], "place %d", i);
                dec_step(cw, sc);
                ++n;
            }
    std::mt19937_64 rng(0x5A11C0DEull);
    for (int t = 0; t < (1 << 20); ++t) dec_step(rng(), (t & 1) ? (uint32_t)(rng() & 0xFFu) : (uint32_t)rng());
    // the special scales on a code word holding every code twice (+-0 included)
    const uint64_t all = 0xFEDCBA9876543210ull;
    for (uint32_t sc : {0x00u, 0x7Fu, 0x80u, 0xFFu, 0xFFFFFF7Fu}) {
        uint32_t w[8];
        nvd::DecPP<H>::words(all, sc, w);
        const bool zero = (sc & 0xFFu) == 0x00u || (sc & 0xFFu) == 0x7Fu || (sc & 0xFFu) == 0x80u;
        for (int e = 0; e < 16; ++e) {
            const uint16_t h = (uint16_t)(w[e >> 1] >> (16 * (e & 1)));
            const int c = code_at(all, e);
            if (zero) CHECK(h == ((c & 8) ? 0x8000u : 0x0000u), "scale %x code %x: %04x (signed zero expected)", sc, c, h);
        }
    }
    uint32_t w[8];
    nvd::DecPP<H>::words(0x0000000000000007ull, 0xFFu, w); // code 7 (E2M1 6.0, kv 12) at value 0, scale 0xFF (UE4M3 480, ue4m3_bits 240)
    CHECK(bf2f((uint16_t)(w[0] & 0xFFFFu)) == 2880.0f, "0xFF scale: %a", (double)bf2f((uint16_t)(w[0] & 0xFFFFu))); // kv x ue4m3_bits = 6 x 480
    std::printf("1. decoder: DecPP == DecInc and operand halfword e == decode_vals' value e on %ld structured + 2^20 random steps\n", n);
}

// ---- 2. index maps ----
static void test_maps() {
    const int want[9] = {1, 1, 2, 4, 4, 8, 8, 8, 8};
    for (int c = 0; c <= 8; ++c) {
        CHECK(s3p::width_of(8, c) == want[c], "width_of(8, %d) = %d", c, s3p::width_of(8, c));
        CHECK(s3p::width_of(1, c) == 1, "width_of(1, %d)", c);
    }
    CHECK(s3p::wbit(1) == 0 && s3p::wbit(2) == 1 && s3p::wbit(4) == 2 && s3p::wbit(8) == 3, "wbit");
    CHECK(s3p::shape_ok(2304, 72, 4, 1) && s3p::shape_ok(1152, 72, 4, 1) && s3p::shape_ok(1152, 72, 4, 4) && s3p::shape_ok(2304, 72, 4, 16),
          "shape_ok accepts the engine's shapes");
    CHECK(!s3p::shape_ok(1150, 72, 4, 1) && !s3p::shape_ok(2304, 71, 4, 1) && !s3p::shape_ok(2304, 72, 4, 3) && !s3p::shape_ok(1152, 72, 4, 16) &&
              !s3p::shape_ok(0, 72, 4, 1) && !s3p::shape_ok(2304, 0, 4, 1),
          "shape_ok rejects bad shapes");
    struct Sh { int mode, cols, nff, ncol, nrb, blocks; };
    for (const Sh &s : {Sh{0, 2304, 1152, 2304, 72, 144}, Sh{1, 1152, 1152, 2304, 72, 144}}) {
        const int SR = 4, steps = s.cols / 16, nseg = (steps + 15) / 16, ngi = (s.nrb / SR) * nseg;
        std::vector<int> seen((size_t)s.nrb * nseg, 0), cov((size_t)s.nrb * steps, 0), colseen(s.ncol, 0);
        for (int gi = 0; gi < ngi; ++gi)
            for (int sgi = 0; sgi < SR; ++sgi) {
                const s3p::Place q = s3p::place(s.cols, gi, sgi, SR);
                CHECK(q.steps == steps && q.nseg == nseg && q.rbk >= 0 && q.rbk < s.nrb && q.seg >= 0 && q.seg < nseg && q.k0 == 16 * q.seg && q.ns > 0 &&
                          q.k0 + q.ns <= steps, "place(%d, %d, %d)", s.cols, gi, sgi);
                if (q.rbk < 0 || q.rbk >= s.nrb || q.seg < 0 || q.seg >= nseg) continue;
                ++seen[(size_t)q.rbk * nseg + q.seg];
                for (int k = q.k0; k < q.k0 + q.ns && k < steps; ++k) ++cov[(size_t)q.rbk * steps + k];
                for (int j = 0; j < 2; ++j) {
                    const int bl = s.mode ? s3p::blkof<1>(s.nff, q.rbk, j) : s3p::blkof<0>(s.nff, q.rbk, j);
                    const int co = s.mode ? s3p::colof<1>(s.nff, q.rbk, j) : s3p::colof<0>(s.nff, q.rbk, j);
                    CHECK(bl >= 0 && bl < s.blocks && co >= 0 && co + 16 <= s.ncol, "blkof / colof %d %d", q.rbk, j);
                    if (q.seg == 0 && co >= 0 && co + 16 <= s.ncol)
                        for (int c = co; c < co + 16; ++c) ++colseen[c];
                }
                if (q.seg == nseg - 1) CHECK(q.ns == (s.mode ? 8 : 16), "last segment %d steps", q.ns);
                // the passes of PF 1 and 4 stay inside the segment
                for (int pf : {1, 4})
                    if (q.ns % pf == 0)
                        for (int b = 0; b < q.ns; b += pf) {
                            const int kn = s3p::next_pass(q.k0, b, q.ns, pf);
                            CHECK(kn >= q.k0 && kn + pf <= q.k0 + q.ns && kn % pf == 0, "next_pass %d %d %d %d", q.k0, b, q.ns, pf);
                        }
            }
        CHECK(std::count(seen.begin(), seen.end(), 1) == (long)seen.size(), "MODE %d: every (row block, segment) once", s.mode);
        CHECK(std::count(cov.begin(), cov.end(), 1) == (long)cov.size(), "MODE %d: every step of every row block once", s.mode);
        CHECK(std::count(colseen.begin(), colseen.end(), 1) == (long)colseen.size(), "MODE %d: every output column once", s.mode);
        // S: the last row of the last slab stays inside tiles x nseg x MMAX x ncol
        const int tiles = 10;
        CHECK(s3p::s_base(tiles - 1, nseg, nseg - 1, 8, s.ncol) + s3p::s_off(7, s.ncol, 15) + (size_t)s.ncol - 16 < (size_t)tiles * nseg * 8 * s.ncol,
              "S bound");
    }
    std::printf("2. index maps: widths, shape rule, grid (gate|up 72 x 9 segments of 16, down 72 x (16, 16, 16, 16, 8)), passes, S bounds\n");
}

// ---- 3. A rows ----
template <int M> static void a_rows_case(const std::vector<uint16_t> &P, size_t pp, int cols, int row0, int k0, int kk, int p, long &n) {
    const HostPP o{cols, 0};
    const uint16_t *pa = P.data() + (size_t)row0 * cols + (size_t)k0 * 16;
    const auto a = o.load_a<M>(pa + s3p::a_off(p, pp, 0, cols, kk));
    const HostSG<nvd::DecPP<H>, 1> bad{cols, 0};
    const auto c = bad.load_a<M>(pa + s3p::a_off(p, pp, 0, cols, kk));
    long differ = 0;
    for (int r = 0; r < M; ++r) {
        const size_t base = (size_t)p * pp + (size_t)(row0 + r) * cols + (size_t)(k0 + kk) * 16;
        CHECK(base % 2 == 0, "row address %zu is not 4-byte aligned", base);
        for (int k = 0; k < 16; ++k) {
            CHECK(a.v[k][r] == P[base + k], "M %d cols %d row0 %d k0 %d kk %d part %d: lane %d component %d", M, cols, row0, k0, kk, p, k, r);
            differ += c.v[k][r] != P[base + k];
        }
    }
    if (M > 1) CHECK(differ > 0, "M %d: the contiguous-across-rows load selects the same words", M);
    ++n;
}
static void test_a_rows() {
    long n = 0;
    for (int cols : {2304, 1152}) {
        const int rows = 48;
        const size_t pp = (size_t)(rows + 2) * cols;
        std::vector<uint16_t> P(3 * pp);
        for (size_t i = 0; i < P.size(); ++i) P[i] = (uint16_t)((i * 2654435761u) >> 13); // a position hash (checked at exact positions)
        const int steps = cols / 16;
        for (int row0 : {0, 1, 5, 37, 40})
            for (int k0 = 0; k0 < steps; k0 += 16)
                for (int kk : {0, 1, 7, std::min(15, steps - k0 - 1)})
                    for (int p = 0; p < 3; ++p) {
                        a_rows_case<1>(P, pp, cols, row0, k0, kk, p, n);
                        a_rows_case<2>(P, pp, cols, row0, k0, kk, p, n);
                        a_rows_case<4>(P, pp, cols, row0, k0, kk, p, n);
                        a_rows_case<8>(P, pp, cols, row0, k0, kk, p, n);
                    }
    }
    std::printf("3. A rows: %ld (width, shape, row0, step, part) loads: lane k component r = row0 + r at cols stride, aligned\n", n);
}

// ---- 4. kernels ----
struct Case {
    const char *name;
    int mode, mmax, pf;
    bool one;
    std::vector<int> cnt;  // tile counts (ntiles = cnt.size())
    int tiles;             // launched tiles (>= ntiles: the rest return at once)
    std::vector<int> rbgs; // the work-group rows of the grid emulated (gi / nseg), all their segments
};
struct Operands {
    int cols, nff, ncol, nrb, rows, ne;
    std::vector<uint8_t> W;
    size_t estride;
};
static uint64_t digest_all = 0xCBF29CE484222325ull;
// the candidate (s3p::run_sg over O) and the reference over the case's grid; returns the S words that differ
template <int MMAX, int MODE, int PF, int MUT = 0, class O>
static long run_case(const Case &c, const Operands &w, const O &o, bool print, bool dig) {
    const int ntiles = (int)c.cnt.size(), steps = w.cols / 16, nseg = (steps + 15) / 16, SR = 4;
    std::vector<int32_t> tn(c.cnt.begin(), c.cnt.end()), ts0(ntiles), te(ntiles);
    int s0 = 0, maxrow = 0;
    for (int t = 0; t < ntiles; ++t) {
        ts0[t] = s0;
        te[t] = (int32_t)((7 * t + 1) % w.ne);
        maxrow = std::max(maxrow, (c.one ? 0 : s0) + s3p::width_of(MMAX, c.cnt[t]));
        s0 += c.cnt[t];
    }
    const size_t pp = (size_t)(maxrow + 2) * w.cols;
    const std::vector<uint16_t> P = make_parts(pp, 0x9000u + 16u * (unsigned)MODE + (unsigned)c.one);
    const size_t nS = (size_t)c.tiles * nseg * MMAX * w.ncol;
    std::vector<float> Sc(nS, fl(POISON)), Sr(nS, fl(POISON));
    const int32_t nt = ntiles;
    const s3p::Job job{w.W.data(), w.estride, w.cols, w.nff, w.ncol, &nt, tn.data(), ts0.data(), te.data(), P.data(), pp, c.one, Sc.data()};
    const RefJob ref{w.W.data(), w.estride, w.cols, w.nff, w.ncol, ntiles, tn.data(), ts0.data(), te.data(), P.data(), pp, c.one, Sr.data()};
    long expect = 0;
    for (int t = 0; t < c.tiles; ++t)
        for (int rbg : c.rbgs)
            for (int seg = 0; seg < nseg; ++seg)
                for (int sgi = 0; sgi < SR; ++sgi) {
                    const int gi = rbg * nseg + seg;
                    s3p::run_sg<MMAX, MODE, SR, PF, MUT>(o, job, t, gi, sgi);
                    ref_sg<MMAX, MODE, SR, PF>(ref, t, gi, sgi);
                    if (t < ntiles) expect += 2L * s3p::width_of(MMAX, c.cnt[t]) * 16;
                }
    long diff = 0, written = 0;
    for (size_t i = 0; i < nS; ++i) {
        diff += bits(Sc[i]) != bits(Sr[i]);
        written += bits(Sr[i]) != POISON;
        if (dig) fnv(digest_all, bits(Sc[i]));
    }
    if (print) {
        CHECK(diff == 0, "%s: %ld S words differ", c.name, diff);
        CHECK(written == expect, "%s: reference wrote %ld words, expected %ld", c.name, written, expect);
        int wh[9] = {0};
        for (int t = 0; t < ntiles; ++t) ++wh[s3p::width_of(MMAX, c.cnt[t])];
        std::printf("4. %-22s MODE %d MMAX %d PF %d one %d tiles %d/%d (M1 %d, M2 %d, M4 %d, M8 %d), %zu S words, %ld written: %s\n", c.name, MODE, MMAX, PF,
                    (int)c.one, ntiles, c.tiles, wh[1], wh[2], wh[4], wh[8], nS, written, diff ? "DIFF" : "same bits");
    }
    return diff;
}
static Operands make_ops(int mode) {
    Operands w;
    w.ne = 3;
    if (mode == 0) { w.cols = 2304; w.nff = 1152; w.ncol = 2304; w.nrb = 72; w.rows = 2 * 1152; }
    else { w.cols = 1152; w.nff = 1152; w.ncol = 2304; w.nrb = 72; w.rows = 2304; }
    w.estride = (size_t)(w.rows / 16) * (w.cols / 16) * s3p::TB;
    w.W = make_weights(w.ne, w.rows, w.cols, 0xBEEF0000u + (unsigned)mode);
    return w;
}
static void test_kernels(const Operands &gu, const Operands &dn) {
    const std::vector<int> all8 = {1, 2, 3, 4, 5, 6, 7, 8};
    const HostPP og{gu.cols, gu.ncol}, od{dn.cols, dn.ncol};
    std::vector<int> grid(18); // nrb / SR = 72 / 4 work-group rows: the whole grid
    for (int i = 0; i < 18; ++i) grid[i] = i;
    run_case<8, 0, 1>(Case{"gate|up cnt 1-8", 0, 8, 1, false, all8, 10, grid}, gu, og, true, true);
    run_case<8, 0, 1>(Case{"gate|up one", 0, 8, 1, true, {8, 3, 1, 2}, 4, {0, 17}}, gu, og, true, true);
    run_case<8, 0, 4>(Case{"gate|up PF 4", 0, 8, 4, false, {2, 5, 1}, 3, {4}}, gu, og, true, true);
    run_case<1, 0, 1>(Case{"gate|up MMAX 1", 0, 1, 1, false, {1, 1, 3}, 4, {0, 17}}, gu, og, true, true);
    run_case<8, 1, 1>(Case{"down cnt 1-8", 1, 8, 1, false, all8, 10, grid}, dn, od, true, true);
    run_case<8, 1, 1>(Case{"down one", 1, 8, 1, true, {7, 4, 2, 1}, 4, {0, 17}}, dn, od, true, true);
    run_case<8, 1, 4>(Case{"down PF 4", 1, 8, 4, false, {3, 8, 1}, 3, {11}}, dn, od, true, true);
    run_case<1, 1, 1>(Case{"down MMAX 1", 1, 1, 1, false, {1, 2, 1}, 3, {0, 17}}, dn, od, true, true);
}

// ---- 5. sensitivity ----
template <int MUT> static void mut_sched(const Operands &gu, const Operands &dn, const char *what) {
    const HostPP og{gu.cols, gu.ncol}, od{dn.cols, dn.ncol};
    const long a = run_case<8, 0, 1, MUT>(Case{"mut", 0, 8, 1, false, {1, 2, 3, 8}, 4, {3}}, gu, og, false, false);
    const long b = run_case<8, 1, 1, MUT>(Case{"mut", 1, 8, 1, false, {1, 2, 3, 8}, 4, {3}}, dn, od, false, false);
    CHECK(a > 0 && b > 0, "schedule mutant %d (%s) not detected (%ld / %ld)", MUT, what, a, b);
    std::printf("   schedule mutant %d %-34s gate|up %7ld  down %7ld words differ\n", MUT, what, a, b);
}
template <class O> static void mut_ops(const Operands &gu, const Operands &dn, const char *what) {
    const O og{gu.cols, gu.ncol}, od{dn.cols, dn.ncol};
    const long a = run_case<8, 0, 1>(Case{"mut", 0, 8, 1, false, {1, 2, 3, 8}, 4, {3}}, gu, og, false, false);
    const long b = run_case<8, 1, 1>(Case{"mut", 1, 8, 1, false, {1, 2, 3, 8}, 4, {3}}, dn, od, false, false);
    CHECK(a > 0 && b > 0, "operation mutant (%s) not detected (%ld / %ld)", what, a, b);
    std::printf("   operation mutant  %-34s gate|up %7ld  down %7ld words differ\n", what, a, b);
}
static void test_mutants(const Operands &gu, const Operands &dn) {
    std::puts("5. sensitivity (S words differing from the reference; tiles of 1, 2, 3 and 8 rows):");
    const HostPP og{gu.cols, gu.ncol};
    const long ctl = run_case<8, 0, 1>(Case{"mut", 0, 8, 1, false, {1, 2, 3, 8}, 4, {3}}, gu, og, false, false);
    CHECK(ctl == 0, "unmutated control differs in %ld words", ctl);
    mut_sched<1>(gu, dn, "c23: part 2 before part 1");
    mut_sched<2>(gu, dn, "the two B operands swapped");
    mut_sched<3>(gu, dn, "next pass one step late");
    mut_sched<4>(gu, dn, "x0 from part 1");
    mut_sched<5>(gu, dn, "fold drops the part-0 chain");
    mut_ops<HostSG<nvd::DecPP<H>, 1>>(gu, dn, "A rows contiguous (p + 16 r)");
    mut_ops<HostSG<nvd::DecPP<H>, 2>>(gu, dn, "A rows reversed");
    mut_ops<HostSG<nvd::DecPP<H, 4>>>(gu, dn, "decoder: no 0x7F -> 0 rule");
    mut_ops<HostSG<nvd::DecPP<H, 8>>>(gu, dn, "decoder: pair halves swapped");
}

int main() {
#ifdef INK_NO_FMA
    std::puts("build mode=INK_NO_FMA (dt::MacBuild = MacSep)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacSep>, "MacBuild");
#else
    std::puts("build mode=fma (dt::MacBuild = MacFma)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacFma>, "MacBuild");
#endif
    { // a product whose separate rounding differs from the fused one: no contraction of MacSep in this build
        const float a = 1.0f + 0x1p-12f, acc = -(1.0f + 0x1p-11f);
        const float f = dt::MacFma{}(acc, a, a), s = dt::MacSep{}(acc, a, a);
        CHECK(bits(f) == bits(0x1p-24f) && bits(s) == 0u, "MacFma %a MacSep %a (expected 0x1p-24 and 0)", (double)f, (double)s);
    }
    test_decoder();
    test_maps();
    test_a_rows();
    const Operands gu = make_ops(0), dn = make_ops(1);
    test_kernels(gu, dn);
    test_mutants(gu, dn);
    std::printf("DIGEST %016llx (%ld emulated DPAS calls)\n", (unsigned long long)digest_all, dpas_calls);
    std::printf("%s: %ld checks, %d failures\n", fails ? "FAIL" : "PASS", cases, fails);
    return fails ? 1 : 0;
}
