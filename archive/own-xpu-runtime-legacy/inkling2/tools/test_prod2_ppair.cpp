// test_prod2_ppair: host-only checks of src/xmx_prod2_ppair.hpp (Round 15 XPROD2-PPAIR), built with
// -DINK_PROD2_PPAIR_HOST_ONLY: the very pp2::Geo index functions and the pp2::put_words producer the kernels call, run with
// nvd::HostOps (an exact model of the card's fp16 -> fp32 and fp32 -> bf16), against XProd2's own expressions copied
// literally from src/xmx_moe.hpp (xm::XProd2: unit, fetch, put, B joint_matrix_load offset, A address, blkof, epilogue
// rows) and against an independent reference of the NVFP4 values.
//  1. producer: put_words (nvd::DecPP<HostOps>) == nvd::DecInc<HostOps>::words (xm::decode_raw's line-for-line host
//     copy) == the reference words, on every byte value at every one of the 8 byte positions of a step x all 256 scale
//     bytes (2 neighbour patterns: 1,048,576 steps), 2^20 random steps; the stride (os = 16) placement into a poisoned
//     tile; the -0 halves (code 8 at any scale, any negative code at the zero scales 0x00 / 0x7F / 0x80) and the 0x7F
//     (-> +0) / 0xFF (-> 240 x 2^15) scales by name
//  2. geometry: pp2::Geo<SM, SR, KC> == XProd2's literal expressions for every (sub-group, unit), buffer, tile, word and
//     lane, at 8 legal shapes including <4, 4, 4>; the units cover each (row block, matrix, step) once; every word index
//     lies inside the two buffers; the epilogue's SM SR 256 floats fit them
//  3. operands: for every tile word, B[k][n] through joint_matrix_load's ext_intel_packed model (bf16 element
//     off + (k / 2) 32 + 2 n + (k & 1), stride 32) == through ARM 2's lane words (word k / 2 of lane n, half k & 1)
//  4. work-group emulation (XProd2's schedule: fetch one chunk ahead, decode after the products, one barrier per chunk,
//     segments of 16 steps from +0, c1 / c23 chains, the folds, the epilogue alias, partial super-tiles and tiles, MODE 0
//     act + split3 into Hp with zero rows past the count, MODE 1 y of the tile's rows) with a host DPAS stand-in (exact
//     bf16 products, a double sum, one rounding per instruction: any deterministic function serves, every arm runs the
//     same one): INC (DecInc words at XProd2's addresses, joint_matrix models) vs PROD (put_words at Geo's addresses,
//     joint_matrix models) vs DIRECT (put_words, Geo, ARM 2's lane words / element order / c_slm store), each with the
//     consumers first and with the producers first between barriers (any interleaving a barrier allows); every output
//     word and every local-memory word after every decode phase equal; out-of-range indices are failures. Shapes: 2304 /
//     1152 (the model's, two row-block groups each), 576, 320, 256, 64 columns; super-tiles of 1-4 tiles, tiles of
//     1-16 slots, one chunk only, a short last segment
//  5. sensitivity: 8 decoder mutants (nvd::DecPP MUT 1-8) and 13 consumer / schedule mutants (lane shift, word stride,
//     pair halves, B tile, buffer parity, A row order, C store, 8-step segments, fold order, c23 order, decode into the
//     buffer being read, unit step, epilogue row) must each change the outputs or the local memory
//  6. build mode: dt::MacBuild canary (MacFma / MacSep actually differ); the D lines must equal the -DINK_NO_FMA build's
// Build from inkling2 (and again with -DINK_NO_FMA; the D lines must be identical in both builds):
//   g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_prod2_ppair.cpp -o /tmp/test_prod2_ppair && /tmp/test_prod2_ppair
#define INK_PROD2_PPAIR_HOST_ONLY 1
#define INK_NVFP4_DEC_HOST_ONLY 1
#define INK_DOWN_TAIL_HOST_ONLY 1
#include "../src/xmx_prod2_ppair.hpp"
#include "../src/xmx_moe_down_tail.hpp" // dt::MacFma / MacSep / MacBuild (the build-mode canary)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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
struct Fnv {
    uint64_t h = 0xCBF29CE484222325ull;
    void b(uint8_t x) { h ^= x; h *= 0x100000001B3ull; }
    void w(uint32_t x) { for (int i = 0; i < 4; ++i) b((uint8_t)(x >> (8 * i))); }
    void hw(uint16_t x) { b((uint8_t)x); b((uint8_t)(x >> 8)); }
};

// ---- the independent reference (the formats' definitions) ----
static const double E2M1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
static double ue4m3_ref(uint32_t sc) { // bias 7, bit 7 ignored, 0x7F read as 0 (as the incumbent)
    sc &= 0xFFu;
    if (sc == 0x7Fu) return 0.0;
    const int e = (int)((sc >> 3) & 15u), m = (int)(sc & 7u);
    return e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
}
// the incumbent's float: E2M1 x UE4M3 (exact), the code's sign (also on zeros)
static float val_ref(int c, uint32_t sc) { return (float)std::copysign(E2M1[c & 7] * ue4m3_ref(sc), (c & 8) ? -1.0 : 1.0); }
static uint16_t bf_ref(int c, uint32_t sc) { return (uint16_t)(bits(val_ref(c, sc)) >> 16); }
static int code_at(uint64_t cw, int i) { return (int)((cw >> (8 * (i & 7) + 4 * (i >> 3))) & 15u); } // value i: byte i & 7, nibble i >> 3
static void ref_words(uint64_t cw, uint32_t sc, uint32_t *o) {
    for (int j = 0; j < 8; ++j) o[j] = (uint32_t)bf_ref(code_at(cw, 2 * j), sc) | ((uint32_t)bf_ref(code_at(cw, 2 * j + 1), sc) << 16);
}
template <int MUT> static void pp_words(uint64_t cw, uint32_t sc, uint32_t *o) { pp2::put_words<H, MUT>(cw, sc, o, 1); }
using WordsFn = void (*)(uint64_t, uint32_t, uint32_t *);
static const WordsFn pp_mut[9] = {pp_words<0>, pp_words<1>, pp_words<2>, pp_words<3>, pp_words<4>,
                                  pp_words<5>, pp_words<6>, pp_words<7>, pp_words<8>};

// ---- 1. producer ----
static void producer(Fnv &dg) {
    long n = 0, bad_inc = 0, bad_ref = 0;
    auto one = [&](uint64_t cw, uint32_t sc) {
        uint32_t a[8], b[8], r[8];
        pp2::put_words<H>(cw, sc, a, 1);
        nvd::DecInc<H>::words(cw, sc, b);
        ref_words(cw, sc, r);
        for (int j = 0; j < 8; ++j) {
            bad_inc += a[j] != b[j];
            bad_ref += a[j] != r[j];
            dg.w(a[j]);
        }
        ++n;
    };
    for (uint32_t sc = 0; sc < 256; ++sc)
        for (int pos = 0; pos < 8; ++pos)
            for (uint32_t v = 0; v < 256; ++v)
                for (uint64_t fill : {0x0000000000000000ull, 0x9F3C61E8A75BD402ull}) {
                    const uint64_t cw = (fill & ~(0xFFull << (8 * pos))) | ((uint64_t)v << (8 * pos));
                    one(cw, sc);
                }
    std::mt19937_64 rng(0x5050A12u);
    for (int i = 0; i < (1 << 20); ++i) one(rng(), (uint32_t)(rng() & 0xFFu));
    CHECK(bad_inc == 0, "producer: %ld words differ from DecInc (decode_raw)", bad_inc);
    CHECK(bad_ref == 0, "producer: %ld words differ from the reference", bad_ref);
    // named edges: scales and signed zeros
    const float d7f = nvd::DecPP<H>::scale(0x7F), dff = nvd::DecPP<H>::scale(0xFF), d80 = nvd::DecPP<H>::scale(0x80), d00 = nvd::DecPP<H>::scale(0x00);
    CHECK(bits(d7f) == 0u && bits(d80) == 0u && bits(d00) == 0u, "scale: 0x7F / 0x80 / 0x00 are not +0 (%08x %08x %08x)", bits(d7f), bits(d80), bits(d00));
    CHECK(bits(dff) == bits(240.0f * 32768.0f), "scale: 0xFF is %08x, not 240 x 2^15", bits(dff));
    CHECK(bits(dff) == bits(nvd::ue4m3_bits<H>(0xFF) * 32768.0f) && bits(d7f) == bits(nvd::ue4m3_bits<H>(0x7F) * 32768.0f), "scale: 0x7F / 0xFF differ from ue4m3_bits");
    for (uint32_t sc = 0; sc < 256; ++sc) {
        uint32_t w[8];
        pp2::put_words<H>(0x8888888888888888ull, sc, w, 1); // code 8 everywhere: -0 (0x8000) halves at every scale
        bool ok = true;
        for (int j = 0; j < 8; ++j) ok &= w[j] == 0x80008000u;
        CHECK(ok, "code 8 at scale %02x: not -0 halves (%08x)", sc, w[0]);
        pp2::put_words<H>(0, sc, w, 1); // code 0: +0
        ok = true;
        for (int j = 0; j < 8; ++j) ok &= w[j] == 0u;
        CHECK(ok, "code 0 at scale %02x: not +0 halves (%08x)", sc, w[0]);
    }
    for (uint32_t sc : {0x00u, 0x7Fu, 0x80u}) { // every negative code at a zero scale: -0
        uint32_t w[8];
        pp2::put_words<H>(0xFEDCBA98FEDCBA98ull, sc, w, 1);
        bool ok = true;
        for (int j = 0; j < 8; ++j) ok &= w[j] == 0x80008000u;
        CHECK(ok, "negative codes at the zero scale %02x: not -0 halves (%08x)", sc, w[0]);
    }
    // the stride placement: o[jw * 16] for jw < 8 into a poisoned 128-word tile at lane n's base, every other word kept
    for (int ln = 0; ln < 16; ++ln) {
        uint32_t tile[128], r[8];
        for (uint32_t &x : tile) x = 0xA5A5A5A5u;
        const uint64_t cw = 0x0123456789ABCDEFull * (uint64_t)(ln + 1);
        pp2::put_words<H>(cw, 0x3Bu + (uint32_t)ln, tile + ln, 16);
        nvd::DecInc<H>::words(cw, 0x3Bu + (uint32_t)ln, r);
        bool ok = true;
        for (int i = 0; i < 128; ++i) ok &= (i % 16 == ln) ? tile[i] == r[i / 16] : tile[i] == 0xA5A5A5A5u;
        CHECK(ok, "put_words os 16: lane %d placement", ln);
    }
    // mutants: each of DecPP's 8 defects changes at least one word of the exhaustive sweep
    for (int mu = 1; mu <= 8; ++mu) {
        long d = 0;
        for (uint32_t sc = 0; sc < 256 && d == 0; ++sc)
            for (uint32_t v = 0; v < 256; ++v)
                for (int pos = 0; pos < 8; ++pos) {
                    const uint64_t cw = 0x9F3C61E8A75BD402ull ^ ((uint64_t)v << (8 * pos));
                    uint32_t a[8], b[8];
                    pp_mut[mu](cw, sc, a);
                    nvd::DecInc<H>::words(cw, sc, b);
                    for (int j = 0; j < 8; ++j) d += a[j] != b[j];
                }
        CHECK(d > 0, "producer mutant %d not detected", mu);
    }
    std::printf("1. producer: %ld steps (%ld words): PPAIR == decode_raw == reference: %s; scales 0x7F -> +0, 0xFF -> 240 x 2^15; -0 halves; mutants 1-8 detected\n",
                n, n * 8, bad_inc == 0 && bad_ref == 0 ? "yes" : "NO");
}

// ---- 2. geometry: Geo vs XProd2's literal expressions (src/xmx_moe.hpp, xm::XProd2) ----
template <int SM, int SR, int KC> static void geometry(Fnv &dg) {
    using G = pp2::Geo<SM, SR, KC>;
    constexpr int TILE = 128, BUF = SR * 2 * KC * TILE, NU = 2 * KC / SM; // XProd2: TILE, BUF, NU
    static_assert(G::TILE == TILE && G::BUF == BUF && G::NU == NU && G::SLM_BF == 2 * SR * 2 * KC * 256, "Geo constants");
    long bad = 0;
    std::vector<int> cover((size_t)SR * 2 * KC, 0);
    for (int sgi = 0; sgi < SM * SR; ++sgi)
        for (int i = 0; i < NU; ++i) {
            const int u = sgi + i * SM * SR, kk = u % KC, j = (u / KC) % 2, r = u / (2 * KC); // XProd2's fetch / put
            const typename G::Unit g = G::unit(sgi, i);
            bad += g.kk != kk || g.j != j || g.r != r;
            if (r >= 0 && r < SR) ++cover[(size_t)(r * 2 + j) * KC + kk];
            else ++bad;
            dg.w((uint32_t)(g.kk | g.j << 8 | g.r << 16));
        }
    for (int x : cover) bad += x != 1;
    for (int buf = 0; buf < 2; ++buf)
        for (int r = 0; r < SR; ++r)
            for (int j = 0; j < 2; ++j)
                for (int kk = 0; kk < KC; ++kk) {
                    // XProd2's B joint_matrix_load offset (bf16 elements) and put's decode_raw(.., bw + buf BUF + slot + ln, 16)
                    const size_t jmo = (size_t)buf * BUF * 2 + (size_t)((r * 2 + j) * KC + kk) * TILE * 2;
                    bad += G::jm_off(buf, r, j, kk) != jmo;
                    for (int jw = 0; jw < 8; ++jw)
                        for (int n = 0; n < 16; ++n) {
                            const int lit = buf * BUF + ((r * 2 + j) * KC + kk) * TILE + n + jw * 16;
                            const int gw = G::word(buf, r, j, kk, jw, n);
                            bad += gw != lit || gw < 0 || gw >= 2 * BUF;
                            bad += (size_t)gw * 2 != jmo + (size_t)jw * 32 + (size_t)n * 2; // the word = packed row jw, column n
                            bad += G::word(buf, r, j, kk, 0, 0) + pp2::bword(jw, n) != gw;
                        }
                }
    for (int mode = 0; mode < 2; ++mode)
        for (int nff : {64, 576, 1152})
            for (int rbk = 0; rbk < 72; ++rbk)
                for (int j = 0; j < 2; ++j) {
                    bad += G::blk(mode, nff, rbk, j) != (mode == 1 ? rbk * 2 + j : j * (nff / 16) + rbk);
                    for (int n = 0; n < 16; ++n) bad += G::out_row(mode, nff, rbk, j, n) != (mode == 1 ? rbk * 32 + j * 16 : j * nff + rbk * 16) + n;
                }
    for (int m = 0; m < 2; ++m)
        for (int i = 0; i < 8; ++i)
            for (int n = 0; n < 16; ++n) bad += pp2::c_slm(m, i, n) != m * 128 + i * 16 + n; // joint_matrix_store(lps(m 128), 16, row_major)
    bad += SM * SR * 256 > 2 * BUF;
    CHECK(bad == 0, "geometry <%d, %d, %d>: %ld mismatches", SM, SR, KC, bad);
    std::printf("2. geometry <%d, %d, %d>: units, words, B offsets, blocks, rows, epilogue words == XProd2's: %s\n", SM, SR, KC, bad ? "NO" : "yes");
}

// ---- 4. the work-group emulator ----
constexpr int SM = 4, SR = 4, KC = 4, NM = 2, SEG = 16, TB = 144, TP = 4;
using G = pp2::Geo<SM, SR, KC>;
constexpr uint32_t SLM_POISON = 0x7FA5C3E1u;
constexpr uint16_t HP_POISON = 0xA5C3u;
constexpr uint32_t Y_POISON = 0x7FC3A5E7u;

static uint16_t bf_rn(float f) { const uint32_t u = bits(f); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); } // bfsplit.hpp
static float bf_f(uint16_t b) { return fl((uint32_t)b << 16); }
static void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) { // bfsplit.hpp split3
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}
static float act_model(float g, float u, float s, bool sc, float beta, float lb) { // xm::act's expression (host libm)
    if (sc) { g = g * s; u = u * s; }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}

struct Prob {
    std::string name;
    int mode = 0, cols = 0, nff = 0, nrb = 0, ldy = 0, ne = 0, K = 0, ntiles = 0;
    size_t estride = 0;
    std::vector<uint8_t> W;                                       // tile layout, [expert][block][pass][576 bytes]
    std::vector<int> tile_exp, tile_s0, tile_n, slots, st_t0, st_n; // moe_group / super_tiles' outputs
    std::vector<uint16_t> P;                                      // [tile][3][16][cols]
    std::vector<float> escale;                                    // MODE 0
    std::vector<int> gys;                                         // work-groups along dim 1 to emulate
};
static Prob make_prob(const char *name, int mode, int cols, int nff, int nrb, int ldy, const std::vector<int> &counts,
                      std::vector<int> gys, unsigned seed) {
    Prob p;
    p.name = name; p.mode = mode; p.cols = cols; p.nff = nff; p.nrb = nrb; p.ldy = ldy; p.ne = (int)counts.size(); p.gys = std::move(gys);
    std::mt19937 rng(seed);
    const int steps = cols / 16, nblk = mode == 0 ? 2 * nff / 16 : nrb * 2;
    p.estride = (size_t)nblk * steps * TB;
    p.W.resize((size_t)p.ne * p.estride);
    for (auto &b : p.W) b = (uint8_t)(rng() & 0xFFu); // every code and every scale byte (0x00, 0x7F, 0x80, 0xFF, ...) occur
    for (int c : counts) p.K += c;
    std::vector<int> perm((size_t)p.K);
    for (int i = 0; i < p.K; ++i) perm[(size_t)i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    int s0 = 0;
    for (int e = 0; e < p.ne; ++e) {
        const int c = counts[(size_t)e];
        std::sort(perm.begin() + s0, perm.begin() + s0 + c); // ascending slots inside a group (moe_group)
        const int nt = (c + 15) / 16, first = (int)p.tile_exp.size();
        for (int i = 0; i < nt; ++i) { p.tile_exp.push_back(e); p.tile_s0.push_back(s0 + 16 * i); p.tile_n.push_back(std::min(16, c - 16 * i)); }
        for (int j = 0; j * SM < nt; ++j) { p.st_t0.push_back(first + j * SM); p.st_n.push_back(std::min(SM, nt - j * SM)); } // super_tiles
        s0 += c;
    }
    p.slots = perm;
    p.ntiles = (int)p.tile_exp.size();
    const size_t per = (size_t)16 * cols;
    p.P.assign((size_t)p.ntiles * 3 * per, 0);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < p.ntiles; ++t)
        for (int r = 0; r < p.tile_n[(size_t)t]; ++r) // rows past the count stay zero (split_gather8)
            for (int c = 0; c < cols; ++c) {
                float x = nd(rng) * ((rng() % 64) == 0 ? 20.0f : 1.0f);
                if (rng() % 257 == 3) x = -0.0f;
                uint16_t a, b, d;
                split3(x, a, b, d);
                const size_t o = (size_t)t * 3 * per + (size_t)r * cols + c;
                p.P[o] = a; p.P[o + per] = b; p.P[o + 2 * per] = d;
            }
    if (mode == 0) { p.escale.resize((size_t)p.ne); for (auto &s : p.escale) s = 0.25f + (float)(rng() % 1000) * (1.0f / 512.0f); }
    if (p.gys.empty()) for (int gy = 0; gy < nrb / SR; ++gy) p.gys.push_back(gy);
    return p;
}

enum Mut { M_NONE, M_BLANE, M_BSTRIDE, M_BHALF, M_BTILEJ, M_BBUF, M_AREV, M_CSTORE, M_SEG8, M_FOLD, M_C23ORD, M_PUTBUF, M_UNITKK, M_EROW, M_N };
static const char *const mut_name[M_N] = {"none", "B lane shift", "B word stride 8", "B pair halves", "B tile gate/up", "B buffer parity",
                                          "A row order", "C store", "segments of 8", "fold order", "c23 order", "decode into the read buffer",
                                          "unit step", "epilogue row"};
enum ProdKind { P_INC = 0, P_PP = 1 };
enum ConsKind { C_JM = 0, C_DIRECT = 1 };
struct Var { int prod = P_INC, cons = C_JM, dmut = 0, mut = M_NONE, order = 0; };
struct Out { std::vector<uint16_t> Hp; std::vector<float> Y; uint64_t slm = 0; long oob = 0; };

struct RawH { uint64_t cw; uint32_t sc; };
static RawH fetch16t(const uint8_t *wb, int k, int ln) { // xm::fetch16t
    const int s = k & (TP - 1);
    const uint8_t *pb = wb + (size_t)(k - s) * TB;
    uint64_t cw;
    std::memcpy(&cw, pb + 128 * s + 8 * ln, 8);
    return RawH{cw, pb[512 + 4 * ln + s]};
}
// put_words<HostOps, MUT> at o (stride 16), MUT from the variant
static void pp_put(int mut, const RawH &r, uint32_t *o) {
    switch (mut) {
    case 0: pp2::put_words<H, 0>(r.cw, r.sc, o, 16); return;
    case 1: pp2::put_words<H, 1>(r.cw, r.sc, o, 16); return;
    case 2: pp2::put_words<H, 2>(r.cw, r.sc, o, 16); return;
    case 3: pp2::put_words<H, 3>(r.cw, r.sc, o, 16); return;
    case 4: pp2::put_words<H, 4>(r.cw, r.sc, o, 16); return;
    case 5: pp2::put_words<H, 5>(r.cw, r.sc, o, 16); return;
    case 6: pp2::put_words<H, 6>(r.cw, r.sc, o, 16); return;
    case 7: pp2::put_words<H, 7>(r.cw, r.sc, o, 16); return;
    default: pp2::put_words<H, 8>(r.cw, r.sc, o, 16); return;
    }
}
// one dpas.8x8 stand-in: C[i][n] = fl(C[i][n] + sum_k A[i][k] B[k][n]), the bf16 products exact in double, one rounding
static void dpas(float C[8][16], const float A[8][16], const float B[16][16]) {
    for (int i = 0; i < 8; ++i)
        for (int n = 0; n < 16; ++n) {
            double s = C[i][n];
            for (int k = 0; k < 16; ++k) s += (double)A[i][k] * (double)B[k][n];
            C[i][n] = (float)s;
        }
}
struct Sg { float c1[2][NM][8][16], c23[2][NM][8][16], tot[2][NM][8][16]; RawH raw[G::NU][16]; };

static Out emulate(const Prob &pb, const Var &v) {
    Out o;
    const int steps = pb.cols / 16, nch = steps / KC, seg = v.mut == M_SEG8 ? 8 : SEG;
    const size_t per = (size_t)16 * pb.cols, ph = (size_t)16 * pb.nff;
    if (pb.mode == 0) o.Hp.assign((size_t)pb.ntiles * 3 * ph, HP_POISON);
    else o.Y.assign((size_t)pb.K * pb.ldy, fl(Y_POISON));
    Fnv slm;
    std::vector<Sg> sgs((size_t)G::NSG);
    std::vector<uint32_t> bs((size_t)2 * G::BUF);
    std::vector<float> spf((size_t)2 * G::BUF);
    auto slm_ok = [&](long i) { if (i < 0 || i >= (long)bs.size()) { ++o.oob; return false; } return true; };
    for (size_t w = 0; w < pb.st_t0.size(); ++w)
        for (int gy : pb.gys) {
            std::fill(bs.begin(), bs.end(), SLM_POISON);
            const int t0 = pb.st_t0[w], ntl = pb.st_n[w], e = pb.tile_exp[(size_t)t0], rb0 = gy * SR;
            const uint8_t *We = pb.W.data() + (size_t)e * pb.estride;
            auto fetch = [&](int sgi, int c) {
                for (int i = 0; i < G::NU; ++i) {
                    int kk, j, r;
                    if (v.prod == P_INC) { const int u = sgi + i * SM * SR; kk = u % KC; j = (u / KC) % 2; r = u / (2 * KC); } // XProd2
                    else { const G::Unit u = G::unit(sgi, i); kk = u.kk; j = u.j; r = u.r; }
                    if (v.mut == M_UNITKK) kk = (kk + 1) % KC;
                    const int blk = v.prod == P_INC ? (pb.mode == 1 ? (rb0 + r) * 2 + j : j * (pb.nff / 16) + rb0 + r) : G::blk(pb.mode, pb.nff, rb0 + r, j);
                    for (int ln = 0; ln < 16; ++ln) sgs[(size_t)sgi].raw[i][ln] = fetch16t(We + (size_t)blk * steps * TB, c * KC + kk, ln);
                }
            };
            auto put = [&](int sgi, int buf) {
                if (v.mut == M_PUTBUF) buf ^= 1;
                for (int i = 0; i < G::NU; ++i) {
                    const int u = sgi + i * SM * SR, kk = u % KC, j = (u / KC) % 2, r = u / (2 * KC);
                    for (int ln = 0; ln < 16; ++ln) {
                        const RawH &rw = sgs[(size_t)sgi].raw[i][ln];
                        if (v.prod == P_INC) { // decode_raw(raw[i], bw + buf * BUF + ((r * 2 + j) * KC + kk) * TILE + ln, 16)
                            uint32_t wd[8];
                            nvd::DecInc<H>::words(rw.cw, rw.sc, wd);
                            for (int jw = 0; jw < 8; ++jw) {
                                const long a = (long)buf * G::BUF + (long)((r * 2 + j) * KC + kk) * G::TILE + ln + 16 * jw;
                                if (slm_ok(a)) bs[(size_t)a] = wd[jw];
                            }
                        } else { // put_words<DevOps>(raw.cw, raw.sc, bw + G::word(buf, r, j, kk, 0, ln), 16)
                            const G::Unit gu = G::unit(sgi, i);
                            const long a0 = G::word(buf, gu.r, gu.j, gu.kk, 0, ln);
                            if (slm_ok(a0) && slm_ok(a0 + 7 * 16)) pp_put(v.dmut, rw, bs.data() + a0);
                        }
                    }
                }
            };
            auto consume = [&](int sgi, int c, int buf) {
                const int mt = sgi % SM, rbi = sgi / SM;
                if (mt >= ntl) return;
                const int t = t0 + mt;
                Sg &s = sgs[(size_t)sgi];
                for (int kk = 0; kk < KC; ++kk) {
                    const int k = c * KC + kk;
                    float B[2][16][16];
                    for (int j = 0; j < 2; ++j) {
                        const int jt = v.mut == M_BTILEJ ? 1 - j : j, bb = v.mut == M_BBUF ? buf ^ 1 : buf;
                        for (int kx = 0; kx < 16; ++kx)
                            for (int n = 0; n < 16; ++n) {
                                const int nn = v.mut == M_BLANE ? (n + 1) & 15 : n, hx = v.mut == M_BHALF ? (kx & 1) ^ 1 : kx & 1;
                                uint32_t wv = SLM_POISON;
                                if (v.cons == C_JM) { // joint_matrix_load(b, bs + off, 32), ext_intel_packed: element off + (k / 2) 32 + 2 n + (k & 1)
                                    const size_t off = v.prod == P_INC ? (size_t)bb * G::BUF * 2 + (size_t)((rbi * 2 + jt) * KC + kk) * G::TILE * 2 : G::jm_off(bb, rbi, jt, kk);
                                    const size_t h = off + (size_t)(kx >> 1) * (v.mut == M_BSTRIDE ? 16 : 32) + 2 * (size_t)nn + (size_t)hx;
                                    if (slm_ok((long)(h >> 1))) wv = bs[h >> 1] >> (16 * (h & 1));
                                } else { // ARM 2: lane nn's word kx / 2 of load_b(bw + G::word(buf, rbi, j, kk, 0, 0), ln)
                                    const long a = G::word(bb, rbi, jt, kk, 0, 0) + (v.mut == M_BSTRIDE ? (kx >> 1) * 8 + nn : pp2::bword(kx >> 1, nn));
                                    if (slm_ok(a)) wv = bs[(size_t)a] >> (16 * hx);
                                }
                                B[j][kx][n] = bf_f((uint16_t)(wv & 0xFFFFu));
                            }
                    }
                    for (int m = 0; m < NM; ++m) {
                        float A[3][8][16];
                        for (int p = 0; p < 3; ++p)
                            for (int i = 0; i < 8; ++i) {
                                const int ri = (v.cons == C_DIRECT && v.mut == M_AREV) ? 7 - i : i; // ARM 2: element i = row i
                                for (int kx = 0; kx < 16; ++kx)
                                    A[p][i][kx] = bf_f(pb.P[(size_t)t * 3 * per + (size_t)p * per + (size_t)(m * 8 + ri) * pb.cols + (size_t)k * 16 + kx]);
                            }
                        for (int j = 0; j < 2; ++j) {
                            dpas(s.c1[j][m], A[0], B[j]);
                            if (v.mut == M_C23ORD) { dpas(s.c23[j][m], A[2], B[j]); dpas(s.c23[j][m], A[1], B[j]); }
                            else { dpas(s.c23[j][m], A[1], B[j]); dpas(s.c23[j][m], A[2], B[j]); }
                        }
                    }
                }
            };
            for (int sgi = 0; sgi < G::NSG; ++sgi) {
                Sg &s = sgs[(size_t)sgi];
                std::memset(s.tot, 0, sizeof(s.tot)); // +0.0f
                fetch(sgi, 0);
                put(sgi, 0);
            }
            for (uint32_t x : bs) slm.w(x);
            int c = 0;
            for (int s0 = 0; s0 < steps; s0 += seg) {
                const int ce = std::min(steps, s0 + seg) / KC;
                for (Sg &s : sgs) { std::memset(s.c1, 0, sizeof(s.c1)); std::memset(s.c23, 0, sizeof(s.c23)); }
                for (; c < ce; ++c) {
                    const int buf = c & 1;
                    for (int sgi = 0; sgi < G::NSG; ++sgi) if (c + 1 < nch) fetch(sgi, c + 1);
                    if (v.order == 1) { // producers first: any interleaving between two barriers is legal
                        for (int sgi = 0; sgi < G::NSG; ++sgi) if (c + 1 < nch) put(sgi, buf ^ 1);
                        for (int sgi = 0; sgi < G::NSG; ++sgi) consume(sgi, c, buf);
                    } else {
                        for (int sgi = 0; sgi < G::NSG; ++sgi) consume(sgi, c, buf);
                        for (int sgi = 0; sgi < G::NSG; ++sgi) if (c + 1 < nch) put(sgi, buf ^ 1);
                    }
                    for (uint32_t x : bs) slm.w(x); // the barrier: local memory as every sub-group sees it
                }
                for (Sg &s : sgs)
                    for (int j = 0; j < 2; ++j)
                        for (int m = 0; m < NM; ++m)
                            for (int i = 0; i < 8; ++i)
                                for (int n = 0; n < 16; ++n) {
                                    if (v.mut == M_FOLD) { s.tot[j][m][i][n] = s.tot[j][m][i][n] + s.c1[j][m][i][n]; s.tot[j][m][i][n] = s.tot[j][m][i][n] + s.c23[j][m][i][n]; }
                                    else { s.c1[j][m][i][n] = s.c1[j][m][i][n] + s.c23[j][m][i][n]; s.tot[j][m][i][n] = s.tot[j][m][i][n] + s.c1[j][m][i][n]; }
                                }
            }
            // the epilogue in the first SM SR 256 floats of the buffers (the last barrier ended every B read)
            std::fill(spf.begin(), spf.end(), fl(SLM_POISON));
            for (int sgi = 0; sgi < G::NSG; ++sgi) {
                const int mt = sgi % SM, rbi = sgi / SM, rbk = rb0 + rbi;
                if (mt >= ntl) continue;
                const int t = t0 + mt, cnt = pb.tile_n[(size_t)t];
                Sg &s = sgs[(size_t)sgi];
                float *sp = spf.data() + (size_t)sgi * 256;
                auto cst = [&](int m, int i, int n) -> int { // C -> local memory: joint_matrix_store row_major 16 at m 128, or ARM 2's c_slm
                    if (v.cons == C_JM) return m * 128 + i * 16 + n;
                    return v.mut == M_CSTORE ? m * 128 + n * 8 + i : pp2::c_slm(m, i, n);
                };
                if (pb.mode == 0) {
                    const float sv = pb.escale[(size_t)e];
                    for (int m = 0; m < NM; ++m)
                        for (int i = 0; i < 8; ++i)
                            for (int n = 0; n < 16; ++n) sp[cst(m, i, n)] = act_model(s.tot[0][m][i][n], s.tot[1][m][i][n], sv, true, 4.0f, 25.0f);
                    for (int r = 0; r < 16; ++r)
                        for (int ln = 0; ln < 16; ++ln) {
                            const float x = r < cnt ? sp[r * 16 + ln] : 0.0f;
                            uint16_t a, b, d;
                            split3(x, a, b, d);
                            const int er = v.mut == M_EROW ? (r + 1) & 15 : r;
                            const size_t ho = (size_t)t * 3 * ph + (size_t)rbk * 16 + ln + (size_t)er * pb.nff;
                            if (ho + 2 * ph >= o.Hp.size()) { ++o.oob; continue; }
                            o.Hp[ho] = a; o.Hp[ho + ph] = b; o.Hp[ho + 2 * ph] = d;
                        }
                } else {
                    for (int j = 0; j < 2; ++j) {
                        for (int m = 0; m < NM; ++m)
                            for (int i = 0; i < 8; ++i)
                                for (int n = 0; n < 16; ++n) sp[cst(m, i, n)] = s.tot[j][m][i][n];
                        for (int ln = 0; ln < 16; ++ln) {
                            const int row = v.cons == C_JM && v.prod == P_INC ? (rbk * 32 + j * 16) + ln : G::out_row(1, pb.nff, rbk, j, ln);
                            for (int r = 0; r < cnt; ++r) {
                                const int er = v.mut == M_EROW ? (r + 1) % cnt : r;
                                const int slot = pb.slots[(size_t)pb.tile_s0[(size_t)t] + (size_t)er];
                                const size_t yo = (size_t)slot * pb.ldy + (size_t)row;
                                if (yo >= o.Y.size() || row >= pb.ldy) { ++o.oob; continue; }
                                o.Y[yo] = sp[r * 16 + ln];
                            }
                        }
                    }
                }
            }
        }
    o.slm = slm.h;
    return o;
}

// ---- 3. operands: joint_matrix_load's packed B == ARM 2's lane words, every element of every tile of both buffers ----
static void operands(Fnv &dg) {
    std::vector<uint32_t> bs((size_t)2 * G::BUF);
    std::mt19937 rng(77);
    for (auto &x : bs) x = (uint32_t)rng();
    long bad = 0;
    for (int buf = 0; buf < 2; ++buf)
        for (int r = 0; r < SR; ++r)
            for (int j = 0; j < 2; ++j)
                for (int kk = 0; kk < KC; ++kk)
                    for (int k = 0; k < 16; ++k)
                        for (int n = 0; n < 16; ++n) {
                            const size_t h = G::jm_off(buf, r, j, kk) + (size_t)(k >> 1) * 32 + 2 * (size_t)n + (size_t)(k & 1);
                            const uint16_t vj = (uint16_t)(bs[h >> 1] >> (16 * (h & 1)));
                            const uint32_t wd = bs[(size_t)G::word(buf, r, j, kk, 0, 0) + (size_t)pp2::bword(k >> 1, n)];
                            const uint16_t vd = (uint16_t)(wd >> (16 * (k & 1)));
                            bad += vj != vd;
                            dg.hw(vd);
                        }
    CHECK(bad == 0, "operands: %ld B elements differ between joint_matrix_load and the lane words", bad);
    std::printf("3. operands: B[k][n] through joint_matrix_load (ext_intel_packed, stride 32) == ARM 2's lane words: %s (%d elements)\n",
                bad ? "NO" : "yes", 2 * SR * 2 * KC * 256);
}

// ---- 4 / 5. cases, arms, mutants ----
static uint64_t out_digest(const Out &o) {
    Fnv f;
    for (uint16_t x : o.Hp) f.hw(x);
    for (float y : o.Y) f.w(bits(y));
    return f.h;
}
static long out_diff(const Out &a, const Out &b) {
    long d = 0;
    if (a.Hp.size() != b.Hp.size() || a.Y.size() != b.Y.size()) return -1;
    for (size_t i = 0; i < a.Hp.size(); ++i) d += a.Hp[i] != b.Hp[i];
    for (size_t i = 0; i < a.Y.size(); ++i) d += bits(a.Y[i]) != bits(b.Y[i]);
    return d;
}
static long written(const Out &o) {
    long w = 0;
    for (uint16_t x : o.Hp) w += x != HP_POISON;
    for (float y : o.Y) w += bits(y) != Y_POISON;
    return w;
}
static void run_case(const Prob &pb, bool mutants, Fnv &dg) {
    const Var inc{P_INC, C_JM, 0, M_NONE, 0};
    const Out ref = emulate(pb, inc);
    CHECK(ref.oob == 0, "%s: INC out-of-range indices %ld", pb.name.c_str(), ref.oob);
    // the reference writes what XProd2 writes: MODE 0 all 3 planes x 16 rows x nff of every tile; MODE 1 every slot's rows
    const long expect = pb.mode == 0 ? (long)pb.ntiles * 3 * 16 * pb.nff : (long)pb.K * (long)pb.gys.size() * SR * 32;
    CHECK(written(ref) <= expect && written(ref) > 0, "%s: INC wrote %ld words (expected <= %ld)", pb.name.c_str(), written(ref), expect);
    struct Arm { const char *name; Var v; };
    const Arm arms[] = {{"INC/producers-first", {P_INC, C_JM, 0, M_NONE, 1}},
                        {"PROD", {P_PP, C_JM, 0, M_NONE, 0}},
                        {"PROD/producers-first", {P_PP, C_JM, 0, M_NONE, 1}},
                        {"DIRECT", {P_PP, C_DIRECT, 0, M_NONE, 0}},
                        {"DIRECT/producers-first", {P_PP, C_DIRECT, 0, M_NONE, 1}}};
    std::printf("D %s mode=%d cols=%d tiles=%d supers=%zu slots=%d INC out=%016llx slm=%016llx\n", pb.name.c_str(), pb.mode, pb.cols,
                pb.ntiles, pb.st_t0.size(), pb.K, (unsigned long long)out_digest(ref), (unsigned long long)ref.slm);
    dg.w((uint32_t)out_digest(ref)); dg.w((uint32_t)(out_digest(ref) >> 32));
    for (const Arm &a : arms) {
        const Out o = emulate(pb, a.v);
        const long d = out_diff(ref, o);
        CHECK(o.oob == 0, "%s %s: out-of-range indices %ld", pb.name.c_str(), a.name, o.oob);
        CHECK(d == 0, "%s %s: %ld output words differ from INC", pb.name.c_str(), a.name, d);
        CHECK(o.slm == ref.slm, "%s %s: local memory differs from INC after a decode phase", pb.name.c_str(), a.name);
        std::printf("D %s %s out=%016llx slm=%016llx %s\n", pb.name.c_str(), a.name, (unsigned long long)out_digest(o), (unsigned long long)o.slm,
                    d == 0 && o.slm == ref.slm && o.oob == 0 ? "same bits" : "DIFF");
    }
    if (!mutants) return;
    int caught = 0, total = 0;
    for (int dm = 1; dm <= 8; ++dm)
        for (int cons : {C_JM, C_DIRECT}) {
            const Out o = emulate(pb, Var{P_PP, cons, dm, M_NONE, 0});
            const bool det = out_diff(ref, o) != 0 || o.slm != ref.slm || o.oob != 0;
            ++total; caught += det;
            CHECK(det, "%s: decoder mutant %d (%s consumer) not detected", pb.name.c_str(), dm, cons == C_JM ? "JM" : "DIRECT");
        }
    for (int mu = M_BLANE; mu < M_N; ++mu)
        for (int cons : {C_JM, C_DIRECT}) {
            if (mu == M_AREV && cons == C_JM) continue;   // the A element order is ARM 2's own
            if (mu == M_CSTORE && cons == C_JM) continue; // likewise the C store
            for (int order : {0, 1}) {
                const Out o = emulate(pb, Var{P_PP, cons, 0, mu, order});
                const bool det = out_diff(ref, o) != 0 || o.slm != ref.slm || o.oob != 0;
                ++total; caught += det;
                CHECK(det, "%s: mutant '%s' (%s consumer, %s) not detected", pb.name.c_str(), mut_name[mu], cons == C_JM ? "JM" : "DIRECT",
                      order ? "producers first" : "consumers first");
            }
        }
    std::printf("5. %s: %d of %d mutants detected\n", pb.name.c_str(), caught, total);
}

int main() {
#ifdef INK_NO_FMA
    std::puts("build mode=INK_NO_FMA (dt::MacBuild = MacSep)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacSep>, "MacBuild");
#else
    std::puts("build mode=fma (dt::MacBuild = MacFma)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacFma>, "MacBuild");
#endif
    { // the canary: the two mac forms differ on an inexact product, so the build mode is real (nothing below uses mac)
        volatile float a = 1.0f + 0x1p-12f, b = 1.0f + 0x1p-12f, c = -1.0f; // a b = 1 + 2^-11 + 2^-24: inexact in float
        const float f = dt::MacFma{}(c, a, b), s = dt::MacSep{}(c, a, b);
        CHECK(bits(f) != bits(s), "canary: MacFma == MacSep (%08x)", bits(f));
        std::printf("6. canary: MacFma %a, MacSep %a (differ: %s); this build's mac = %s\n", f, s, bits(f) != bits(s) ? "yes" : "NO",
                    std::is_same_v<dt::MacBuild, dt::MacSep> ? "MacSep" : "MacFma");
    }
    Fnv dg;
    producer(dg);
    geometry<4, 4, 4>(dg);
    geometry<8, 4, 4>(dg);
    geometry<2, 4, 4>(dg);
    geometry<1, 4, 4>(dg);
    geometry<4, 2, 4>(dg);
    geometry<4, 4, 2>(dg);
    geometry<8, 2, 4>(dg);
    geometry<2, 2, 1>(dg);
    operands(dg);
    // 4. cases (expert counts -> tiles of 1-16 slots, super-tiles of 1-4 tiles; rows past a count are P's zero rows)
    const std::vector<int> small = {16, 23, 1, 0, 9};                // supers {1}, {2: 16 + 7}, {1: 1}, -, {1: 9}
    const std::vector<int> mixed = {87, 1, 9, 16, 64, 65, 0, 33};    // {4}, {2}, {1}, {1}, {1}, {4}, {4}, {1}, -, {3}
    const std::vector<Prob> probs = {
        make_prob("gu-c320-mut", 0, 320, 64, 4, 0, small, {}, 11),          // steps 20: one full segment + 4 steps
        make_prob("dn-c320-mut", 1, 320, 320, 4, 128 + 8, small, {}, 12),   // ldy > rows
        make_prob("gu-c576", 0, 576, 64, 4, 0, mixed, {}, 13),              // steps 36: 16 + 16 + 4
        make_prob("dn-c576", 1, 576, 576, 4, 128, mixed, {}, 14),
        make_prob("gu-c256", 0, 256, 128, 8, 0, {5, 48, 17}, {}, 15),       // one segment, two row-block groups
        make_prob("dn-c64", 1, 64, 64, 8, 256, {3, 31, 16}, {}, 16),         // one chunk (nch 1: no fetch ahead)
        make_prob("gu-model", 0, 2304, 1152, 72, 0, {37, 16}, {0, 17}, 17), // the model's gate|up: 144 steps, 9 segments
        make_prob("dn-model", 1, 1152, 1152, 72, 2304, {37, 16}, {0, 17}, 18), // the model's down: 72 steps, 5 segments
    };
    for (const Prob &pb : probs) run_case(pb, pb.name.find("-mut") != std::string::npos, dg);
    std::printf("D summary digest=%016llx\n", (unsigned long long)dg.h);
    std::printf("test_prod2_ppair: %ld checks, %d failures\n", cases, fails);
    return fails ? 1 : 0;
}
