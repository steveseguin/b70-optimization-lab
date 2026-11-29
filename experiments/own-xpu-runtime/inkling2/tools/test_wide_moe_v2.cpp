// test_wide_moe_v2: host-only checks of the wide study kernels (src/xmx_moe_wide_v2.hpp: Arm A XSmall3W<MODE, PF>, Arm B
// XFullWide<MODE, PF, NB>) against the production wide chain (xw::XSmall3W<MODE> = XSmall3::body per (chunk, 4 units,
// segment) -> S -> fold_act_wide / fold_out_wide). The index arithmetic is the header's own (built with
// -DINK_WIDE_V2_HOST_ONLY: pf_ok, fk_next, xs_next, fk_units, fk_block, fk_col, code_off, scale_off); the kernels' loops,
// xm::fetch16t / fetch4t, xm::repack_tiles and the folds are mirrored on the host (as test_wide_moe) with a DPAS step model
// both arms share, so a difference can only come from an index, an order, a fetch or a missed / extra write.
//  1. shapes and maps: pf_ok against its definition (steps 1-400, PF 1-8); the real shapes (gate|up 144 steps, down 72)
//     legal for PF 1/2/4 and units % 4 == 0; every unit's blocks and output columns cover each 16-row block / column
//     exactly once (MODE 0, MODE 1 NB 1 / 2), equal to XSmall3's blkof / colof (NB 2) and XFull's blk (NB 1)
//  2. tile layout and fetches: a host repack of random file-layout rows; for every (block, step, row) fetch16t, fetch4t
//     (whole passes) and code_off / scale_off give the file's code word and scale byte; a pass is 9 whole 64-byte lines
//  3. pass schedules (XSmall3::body per segment, XFullWide across segments) for steps 8-400 x PF 1/2/4: every step
//     consumed once in order from the raw fetched for it, every fetch in bounds and (PF 4) at a multiple of 4, the
//     load count per 4 steps (PF 1: 8, PF 4: 5 per B tile)
//  4. arithmetic on NVFP4 weights in the tile layout (decoded per lane from each arm's own fetches and checked against
//     the file layout): baseline (XS PF 1 + folds), Arm A (XS PF 2 / 4 + folds), Arm B gate|up (every PF) into Hp and
//     Arm B down (every PF x NB 1 / 2) reading Arm B's Hp, and the cross chains (XS gate|up -> FK down, FK gate|up -> XS
//     down): every word of Hp (3 planes, valid rows, BF16-zero rounded tails, untouched capacity) and of y (valid rows;
//     invalid picks keep each arm's own poison, never written) and every word written exactly once; three segment
//     lengths (3, 8 and the kernels' 16), B 1-32, nine routings incl. invalid ids
//  5. FMA and no-FMA: the products of a bf16 part and an NVFP4 weight are exact in fp32 here, so the model's DPAS gives
//     the same bits with a fused or a rounded product; every case's baseline runs both ways and must match (and the
//     digest printed at the end is the same in an -DINK_NO_FMA build)
//  6. sensitivity: Arm B without the per-segment reset of c1 / c23, and with the segments added in reverse, must differ
//     (so the checks above can see a wrong fold)
// Build from inkling2 (and repeat with -DINK_NO_FMA):
//   g++ -std=c++20 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all tools/test_wide_moe_v2.cpp
//     -o /tmp/test_wide_moe_v2 && /tmp/test_wide_moe_v2
#define INK_WIDE_V2_HOST_ONLY 1
#include "../src/xmx_moe_wide_v2.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ink;
using xw2::SEG;
using xw2::TB;
using xw2::TP;
constexpr size_t GUARD = 32;
constexpr int32_t UNSET = 0x7EADBEEF, GUARD_V = 0x6B6B6B6B;
constexpr uint16_t P_POISON = 0x7FC1; // a bf16 NaN in every unwritten P / Hp word
constexpr uint32_t S_POISON = 0x7FC0DEADu;
int fails = 0;
long cases = 0, controls_seen[2] = {0, 0};
uint64_t words = 0;

#define CHECK(c, ...) do { if (!(c)) { if (++fails <= 40) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// ---- bfsplit.hpp, xm::act ----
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
uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
float from_bits(uint32_t u) { return std::bit_cast<float>(u); }
float act(float g, float u, float s, bool sc, float beta, float lb) {
    if (sc) { g = g * s; u = u * s; }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}
constexpr float BETA = 4.0f, LBETA = 25.0f;
#ifdef INK_NO_FMA
constexpr bool BUILD_FMA = false; // formats.hpp mac(): the rounded product, then the addition
#else
constexpr bool BUILD_FMA = true;  // one rounding per term
#endif
// the model's DPAS step: one row, one column, 16 products in k order (fused or rounded product)
inline float dpas16(bool fma, float c, const uint16_t *a, const float *w) {
    if (fma)
        for (int kk = 0; kk < 16; ++kk) c = std::fma(bf_f(a[kk]), w[kk], c);
    else
        for (int kk = 0; kk < 16; ++kk) { const float p = bf_f(a[kk]) * w[kk]; c = c + p; }
    return c;
}

// ---- NVFP4: planar.hpp ue4m3_bits, NVFP4P values (an E2M1 code's half x 2^15 x the scale: +-{0,1,2,3,4,6,8,12} x s) ----
float ue4m3(uint8_t x) {
    const int e = (x >> 3) & 0xF, m = x & 0x7;
    if (x == 0x7F) return 0.0f;
    if (e == 0) return (float)m * 0x1p-10f;
    return std::bit_cast<float>(((uint32_t)(e + 119) << 23) | ((uint32_t)m << 20));
}
constexpr float MAG[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
float wval(int c, uint8_t sc) { const float m = MAG[c & 7] * ue4m3(sc); return (c & 8) ? -m : m; }
struct Raw { uint64_t cw; uint32_t sc; };
// xm::decode_vals: value n < 8 = byte n's low nibble, 8 + n its high nibble (k order: lane = column of the B tile)
void decode_vals(const Raw &r, float *v) {
    for (int n = 0; n < 16; ++n) v[n] = wval((int)((r.cw >> (8 * (n & 7) + 4 * (n >> 3))) & 0xF), (uint8_t)r.sc);
}
// xm::repack_tiles (file rows [codes cols/2][scales cols/16] -> [block of 16 rows][pass of 4 steps][576 bytes])
void repack_tiles(const uint8_t *file, uint8_t *tile, size_t rb, int rows, int cols) {
    const int steps = cols / 16, nblk = rows / 16;
    if (rows % 16 || cols % 16 || rb != (size_t)cols / 2 + (size_t)cols / 16 || steps % TP) throw std::runtime_error("repack_tiles: shapes");
    for (int bk = 0; bk < nblk; ++bk)
        for (int k = 0; k < steps; ++k)
            for (int n = 0; n < 16; ++n) {
                const int s = k % TP;
                const uint8_t *row = file + (size_t)(bk * 16 + n) * rb;
                uint8_t *pb = tile + ((size_t)bk * steps + (k - s)) * TB;
                for (int b = 0; b < 8; ++b) pb[128 * s + 8 * n + b] = row[8 * k + b];
                pb[512 + 4 * n + s] = row[cols / 2 + k];
            }
}
// xm::fetch16t, xm::fetch4t (unaligned-safe loads)
Raw fetch16t(const uint8_t *wb, int k, int ln) {
    const int s = k & (TP - 1);
    const uint8_t *pb = wb + (size_t)(k - s) * TB;
    uint64_t c;
    std::memcpy(&c, pb + 128 * s + 8 * ln, 8);
    return Raw{c, pb[512 + 4 * ln + s]};
}
void fetch4t(const uint8_t *wb, int k, int ln, Raw *r) {
    const uint8_t *pb = wb + (size_t)k * TB;
    uint32_t sc;
    std::memcpy(&sc, pb + 512 + 4 * ln, 4);
    for (int i = 0; i < TP; ++i) {
        uint64_t c;
        std::memcpy(&c, pb + 128 * i + 8 * ln, 8);
        r[i] = Raw{c, (sc >> (8 * i)) & 0xFFu};
    }
}
// PF steps from k for the 16 lanes (rows) of a block (xm::fetchn): whole passes when PF % 4 == 0, else step by step
struct Pass { Raw r[4][16]{}; int k = -1; }; // value-initialized: PF 1 / 2 fill only rows [0, PF) before whole-Pass copies
bool fetch_pass(const uint8_t *wb, int steps, int PF, int k, Pass &p) {
    const bool ok = k >= 0 && k + PF <= steps && (PF % TP != 0 || k % TP == 0);
    CHECK(ok, "fetch of %d steps at %d (block of %d steps)", PF, k, steps);
    if (!ok) return false;
    p.k = k;
    for (int ln = 0; ln < 16; ++ln) {
        if (PF % TP == 0) {
            for (int q = 0; q < PF; q += TP) {
                Raw t[TP];
                fetch4t(wb, k + q, ln, t);
                for (int i = 0; i < TP; ++i) p.r[q + i][ln] = t[i];
            }
        } else
            for (int i = 0; i < PF; ++i) p.r[i][ln] = fetch16t(wb, k + i, ln);
    }
    return true;
}

// ---- 1. shapes and maps ----
bool pf_def(int steps, int PF, int segm) {
    return (PF == 1 || PF == 2 || PF == 4) && steps > 0 && steps % 4 == 0 && steps % PF == 0 && segm % PF == 0 && (steps % segm) % PF == 0;
}
void test_maps() {
    for (int steps = 1; steps <= 400; ++steps)
        for (int PF = 1; PF <= 8; ++PF) CHECK(xw2::pf_ok(steps, PF) == pf_def(steps, PF, SEG), "pf_ok(%d, %d)", steps, PF);
    for (int PF : {1, 2, 4}) CHECK(xw2::pf_ok(144, PF) && xw2::pf_ok(72, PF), "real shapes: PF %d", PF);
    CHECK(!xw2::pf_ok(18, 4) && !xw2::pf_ok(72, 8) && !xw2::pf_ok(70, 4), "pf_ok accepts an illegal pass");
    // incomplete four-step tiles: rejected at every PF, PF 1 included; and every such block would be overrun by fetch16t
    // (its last pass's scale bytes lie past steps x 144), while every accepted block's fetched bytes lie inside it
    for (int PF : {1, 2, 4})
        for (int steps : {1, 2, 3, 5, 6, 7, 18, 70, 142}) CHECK(!xw2::pf_ok(steps, PF), "pf_ok(%d, %d): an incomplete four-step tile accepted", steps, PF);
    for (int steps = 1; steps <= 64; ++steps) {
        const size_t blk = (size_t)steps * TB;
        bool inb = true;
        for (int k = 0; k < steps; ++k)
            for (int ln = 0; ln < 16; ++ln) inb &= xw2::code_off(k, ln) + 8 <= blk && xw2::scale_off(k, ln) + 1 <= blk;
        CHECK(inb == (steps % TP == 0), "steps %d: fetch bytes inside the block %d, steps %% 4 %d", steps, (int)inb, steps % TP);
        for (int PF : {1, 2, 4}) CHECK(!xw2::pf_ok(steps, PF) || inb, "pf_ok(%d, %d) accepts a block its fetches overrun", steps, PF);
    }
    CHECK(xw2::pf_compiled(1) && xw2::pf_compiled(4) && xw2::pf_compiled(2) == xw2::HAS_PF2 && !xw2::pf_compiled(3) && !xw2::pf_compiled(8), "pf_compiled");
    const int E = 2304, NFF = 1152;
    CHECK(xw2::fk_units(0, 2, NFF, 2 * NFF) == 72 && xw2::fk_units(1, 2, NFF, E) == 72 && xw2::fk_units(1, 1, NFF, E) == 144, "real units");
    for (int nb = 1; nb <= 2; ++nb) CHECK(xw2::fk_units(1, nb, NFF, E) % xw2::SR == 0 && xw2::fk_units(0, 2, NFF, 2 * NFF) % xw2::SR == 0, "units %% SR");
    for (const int nff : {64, 320, 1152}) { // MODE 0: gate block u, up block nff/16 + u: every block of 2 nff rows once
        std::vector<int> seen(2 * nff / 16, 0), col(nff / 16, 0);
        for (int u = 0; u < xw2::fk_units(0, 2, nff, 2 * nff); ++u) {
            for (int j = 0; j < 2; ++j) {
                const int b = xw2::fk_block(0, 2, nff, u, j);
                if (b < 0 || b >= (int)seen.size()) { CHECK(false, "MODE 0 block %d", b); continue; }
                ++seen[b];
                CHECK(b == j * (nff / 16) + u, "MODE 0 block != XSmall3 blkof (u %d j %d)", u, j); // XSmall3 MODE 0 blkof(rbk, j)
                CHECK(xw2::fk_col(0, 2, u, j) == 16 * u, "MODE 0 Hp column");
            }
            ++col[xw2::fk_col(0, 2, u, 0) / 16];
        }
        for (int v : seen) CHECK(v == 1, "MODE 0 nff %d: a block not covered once", nff);
        for (int v : col) CHECK(v == 1, "MODE 0 nff %d: an Hp column block not covered once", nff);
    }
    for (const int rows : {128, 384, 2304})
        for (int nb = 1; nb <= 2; ++nb) {
            std::vector<int> seen(rows / 16, 0);
            for (int u = 0; u < xw2::fk_units(1, nb, 0, rows); ++u)
                for (int j = 0; j < nb; ++j) {
                    const int b = xw2::fk_block(1, nb, 0, u, j), c = xw2::fk_col(1, nb, u, j);
                    if (b < 0 || b >= rows / 16) { CHECK(false, "MODE 1 block %d", b); continue; }
                    ++seen[b];
                    CHECK(c == 16 * b, "MODE 1 column != 16 x block");
                    if (nb == 2) CHECK(b == u * 2 + j && c == u * 32 + j * 16, "MODE 1 NB 2 != XSmall3 blkof / colof");
                    else CHECK(b == u, "MODE 1 NB 1 != XFull's blk");
                }
            for (int v : seen) CHECK(v == 1, "MODE 1 rows %d NB %d: a block not covered once", rows, nb);
        }
    xw2::Config c;
    CHECK(xw2::config_ok(c), "default config");
    c.gu_pf = 3; CHECK(!xw2::config_ok(c), "config PF 3 accepted");
    c = {}; c.dn_nb = 4; CHECK(!xw2::config_ok(c), "config NB 4 accepted");
}

// ---- 1b. launch-shape checks (the launchers' and moe_wide_v2's: the header's own functions, no submission) ----
void test_launch_checks() {
    const int E = 2304, NFF = 1152, K = 256, prs = xw::padded_bound(K), ch = xw::chunk_bound(K, 128);
    int32_t arr[7] = {0};
    const xw::Plan w{arr, arr + 1, arr + 2, arr + 3, arr + 4, arr + 5, arr + 6};
    const char byte = 0;
    const void *p = &byte;
    auto rb = [](int cols) { return (size_t)cols / 2 + (size_t)cols / 16; }; // the file's bytes per row = 9 x steps
    const size_t gs = rb(E) * 2 * NFF, ds = rb(NFF) * E, pp = (size_t)prs * E, hpp = (size_t)prs * NFF;
    long n = 0;
    auto xs0 = [&](int PF, size_t es, int cols, int nff, int ncol, int nrb, const xw::Plan &pl, size_t pps) {
        return xw2::xs_shape_ok(0, PF, p, es, cols, nff, ncol, nrb, pl, ch, p, pps, p, prs);
    };
    // the production shapes, at every pass length
    for (int PF : {1, 2, 4}) {
        CHECK(xs0(PF, gs, E, NFF, 2 * NFF, NFF / 16, w, pp), "XS gate|up PF %d rejected", PF);
        CHECK(xw2::xs_shape_ok(1, PF, p, ds, NFF, NFF, E, E / 32, w, ch, p, hpp, p, prs), "XS down PF %d rejected", PF);
        CHECK(xw2::fk_gu_shape_ok(PF, p, gs, E, NFF, w, ch, p, pp, prs, p, hpp), "FK gate|up PF %d rejected", PF);
        for (int nb = 1; nb <= 2; ++nb) CHECK(xw2::fk_dn_shape_ok(PF, nb, p, ds, NFF, E, w, ch, arr, p, hpp, prs, p, E), "FK down PF %d NB %d rejected", PF, nb);
        n += 5;
    }
    // incomplete four-step tiles (steps % 4 != 0) at every PF, PF 1 included (the dispatchers' PF 1 is production
    // small3_wide, which does not check it); the same construction with whole tiles passes
    for (int steps : {1, 2, 3, 5, 6, 7, 18, 70, 142, 4, 8, 20, 72, 144})
        for (int PF : {1, 2, 4}) {
            const int cols = 16 * steps;
            const bool want = xw2::pf_ok(steps, PF);
            CHECK(want == (steps % 4 == 0 && steps % PF == 0), "pf_ok(%d, %d)", steps, PF);
            CHECK(xs0(PF, rb(cols) * 2 * NFF, cols, NFF, 2 * NFF, NFF / 16, w, (size_t)prs * cols) == want, "XS gate|up steps %d PF %d", steps, PF);
            CHECK(xw2::xs_shape_ok(1, PF, p, rb(cols) * E, cols, cols, E, E / 32, w, ch, p, (size_t)prs * cols, p, prs) == want, "XS down steps %d PF %d", steps, PF);
            CHECK(xw2::fk_gu_shape_ok(PF, p, rb(cols) * 2 * NFF, cols, NFF, w, ch, p, (size_t)prs * cols, prs, p, hpp) == want, "FK gate|up steps %d PF %d", steps, PF);
            for (int nb = 1; nb <= 2; ++nb)
                CHECK(xw2::fk_dn_shape_ok(PF, nb, p, rb(cols) * E, cols, E, w, ch, arr, p, (size_t)prs * cols, prs, p, E) == want, "FK down steps %d PF %d NB %d", steps, PF, nb);
            n += 5;
        }
    // MODE 0 nff / nrb: nff > 0, nff % 16 == 0, nrb == nff / 16 (nff 64 / nrb 8 / ncol 128 would address gate|up blocks
    // 8-11 of 8 and S columns past 128); weights sized for the given nff, so only nff / nrb / ncol decide
    struct M0 { int nff, nrb, ncol; bool ok; };
    for (const M0 &m : {M0{64, 4, 128, true}, M0{1152, 72, 2304, true}, M0{1152, 72, 4096, true}, M0{64, 8, 128, false}, M0{64, 8, 256, false},
                        M0{0, 4, 128, false}, M0{-64, 4, 128, false}, M0{72, 4, 144, false}, M0{1168, 72, 2336, false}, M0{1152, 76, 2304, false},
                        M0{1152, 68, 2304, false}, M0{1152, 72, 2303, false}, M0{64, 0, 128, false}, M0{48, 3, 96, false}}) {
        const size_t es = m.nff > 0 ? rb(E) * 2 * (size_t)m.nff : gs;
        CHECK(xs0(1, es, E, m.nff, m.ncol, m.nrb, w, pp) == m.ok, "XS gate|up nff %d nrb %d ncol %d: %s", m.nff, m.nrb, m.ncol, m.ok ? "rejected" : "accepted");
        ++n;
    }
    for (int nff : {0, -64, 16, 32, 48, 72, 1160}) CHECK(!xw2::fk_gu_shape_ok(1, p, gs, E, nff, w, ch, p, pp, prs, p, hpp), "FK gate|up nff %d accepted", nff);
    // weights one byte short, strides one short, ldy, MODE 1 ncol / nrb, grid width past int, every required pointer
    CHECK(!xs0(1, gs - 1, E, NFF, 2 * NFF, NFF / 16, w, pp) && !xs0(1, gs, E, NFF, 2 * NFF, NFF / 16, w, pp - 1), "XS gate|up weights / P stride");
    CHECK(!xw2::xs_shape_ok(1, 1, p, ds - 1, NFF, NFF, E, E / 32, w, ch, p, hpp, p, prs) && !xw2::xs_shape_ok(1, 1, p, ds, NFF, NFF, E - 1, E / 32, w, ch, p, hpp, p, prs) &&
              !xw2::xs_shape_ok(1, 1, p, ds, NFF, NFF, E, E / 32 + 2, w, ch, p, hpp, p, prs) && !xw2::xs_shape_ok(1, 1, p, ds, NFF, NFF, E, E / 32, w, ch, p, hpp - 1, p, prs),
          "XS down weights / ncol / nrb / Hp stride");
    CHECK(!xw2::fk_gu_shape_ok(1, p, gs - 1, E, NFF, w, ch, p, pp, prs, p, hpp) && !xw2::fk_gu_shape_ok(1, p, gs, E, NFF, w, ch, p, pp - 1, prs, p, hpp) &&
              !xw2::fk_gu_shape_ok(1, p, gs, E, NFF, w, ch, p, pp, prs, p, hpp - 1), "FK gate|up weights / strides");
    CHECK(!xw2::fk_dn_shape_ok(1, 2, p, ds - 1, NFF, E, w, ch, arr, p, hpp, prs, p, E) && !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E, w, ch, arr, p, hpp - 1, prs, p, E) &&
              !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E, w, ch, arr, p, hpp, prs, p, E - 1) && !xw2::fk_dn_shape_ok(1, 3, p, ds, NFF, E, w, ch, arr, p, hpp, prs, p, E) &&
              !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E - 64, w, ch, arr, p, hpp, prs, p, E) && !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E, w, 0, arr, p, hpp, prs, p, E),
          "FK down weights / stride / ldy / NB / rows / chunks");
    { // XS down with every condition met but a grid of nrb x nseg x 16 = 2^34 work-items per chunk: rejected; 2^26 accepted
        const int cols = 16 * 16384;
        for (const int nrb : {1 << 20, 1 << 12})
            CHECK(xw2::xs_shape_ok(1, 1, p, 2 * (size_t)nrb * 16384 * TB, cols, cols, 32 * nrb, nrb, w, ch, p, (size_t)prs * cols, p, prs) == (nrb == 1 << 12),
                  "XS grid width nrb %d", nrb);
    }
    const void *np = nullptr;
    CHECK(!xw2::xs_shape_ok(0, 1, np, gs, E, NFF, 2 * NFF, NFF / 16, w, ch, p, pp, p, prs) && !xw2::xs_shape_ok(0, 1, p, gs, E, NFF, 2 * NFF, NFF / 16, w, ch, np, pp, p, prs) &&
              !xw2::xs_shape_ok(0, 1, p, gs, E, NFF, 2 * NFF, NFF / 16, w, ch, p, pp, np, prs), "XS null W / P / S accepted");
    CHECK(!xw2::fk_gu_shape_ok(1, np, gs, E, NFF, w, ch, p, pp, prs, p, hpp) && !xw2::fk_gu_shape_ok(1, p, gs, E, NFF, w, ch, np, pp, prs, p, hpp) &&
              !xw2::fk_gu_shape_ok(1, p, gs, E, NFF, w, ch, p, pp, prs, np, hpp), "FK gate|up null W / P / Hp accepted");
    CHECK(!xw2::fk_dn_shape_ok(1, 2, np, ds, NFF, E, w, ch, arr, p, hpp, prs, p, E) && !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E, w, ch, nullptr, p, hpp, prs, p, E) &&
              !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E, w, ch, arr, np, hpp, prs, p, E) && !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E, w, ch, arr, p, hpp, prs, np, E),
          "FK down null W / slots / Hp / y accepted");
    for (int i = 0; i < 7; ++i) { // each plan array
        xw::Plan v = w;
        int32_t **f[7] = {&v.count, &v.cexp, &v.cs0, &v.cn, &v.cp0, &v.spad, &v.spos};
        *f[i] = nullptr;
        CHECK(!xw2::plan_ok(v) && !xs0(1, gs, E, NFF, 2 * NFF, NFF / 16, v, pp) && !xw2::fk_gu_shape_ok(1, p, gs, E, NFF, v, ch, p, pp, prs, p, hpp) &&
                  !xw2::fk_dn_shape_ok(1, 2, p, ds, NFF, E, v, ch, arr, p, hpp, prs, p, E), "plan array %d null accepted", i);
    }
    // moe_wide_v2's slot count: positive operands, then ntok <= kmax / nu (ntok nu never formed past int)
    CHECK(xw2::slots_ok(32, 8, 256) && xw2::slots_ok(1, 8, 8) && xw2::slots_ok(268435455, 8, INT_MAX), "slots_ok rejects a legal count");
    CHECK(!xw2::slots_ok(33, 8, 256) && !xw2::slots_ok(0, 8, 256) && !xw2::slots_ok(-1, 8, 256) && !xw2::slots_ok(32, 0, 256) && !xw2::slots_ok(32, -8, 256) &&
              !xw2::slots_ok(32, 8, 0) && !xw2::slots_ok(1 << 28, 8, INT_MAX) && !xw2::slots_ok(INT_MAX, INT_MAX, INT_MAX),
          "slots_ok accepts an illegal count");
    std::printf("launch checks: %ld shape tuples (+ strides, pointers, grid, slots)\n", n);
}

// ---- 2. tile layout and fetches ----
void test_fetch() {
    std::mt19937 rng(321);
    for (const int cols : {128, 1152, 2304})
        for (const int rows : {16, 48}) {
            const size_t rb = (size_t)cols / 2 + cols / 16;
            const int steps = cols / 16;
            std::vector<uint8_t> file(rb * rows), tile(rb * rows, 0xEE);
            for (auto &b : file) b = (uint8_t)rng();
            repack_tiles(file.data(), tile.data(), rb, rows, cols);
            CHECK((size_t)steps * TB * (rows / 16) == tile.size(), "tile size");
            CHECK(TP * TB % 64 == 0 && TP * TB / 64 == 9, "a pass is 9 lines");
            long bad = 0;
            for (int bk = 0; bk < rows / 16; ++bk) {
                const uint8_t *wb = tile.data() + (size_t)bk * steps * TB;
                for (int k = 0; k < steps; ++k)
                    for (int ln = 0; ln < 16; ++ln) {
                        const uint8_t *row = file.data() + (size_t)(bk * 16 + ln) * rb;
                        uint64_t want;
                        std::memcpy(&want, row + 8 * k, 8);
                        const uint8_t wsc = row[cols / 2 + k];
                        const Raw a = fetch16t(wb, k, ln);
                        Raw p[TP];
                        fetch4t(wb, k & ~(TP - 1), ln, p);
                        const Raw b = p[k & (TP - 1)];
                        uint64_t c;
                        std::memcpy(&c, wb + xw2::code_off(k, ln), 8);
                        const uint8_t s = wb[xw2::scale_off(k, ln)];
                        bad += a.cw != want || a.sc != wsc || b.cw != want || b.sc != wsc || c != want || s != wsc;
                        words += 6;
                    }
            }
            CHECK(bad == 0, "cols %d rows %d: %ld fetched words differ from the file", cols, rows, bad);
        }
}

// ---- 3. pass schedules ----
void test_schedules() {
    // load messages per B tile over a whole block: [XS / FK][PF] at 144 (gate|up) and 72 (down) steps
    int lg[2][5] = {{0}}, ld[2][5] = {{0}};
    auto per_fetch = [](int PF) { return PF % TP == 0 ? 5 * (PF / TP) : 2 * PF; }; // fetch4t: 4 code + 1 scale; fetch16t: 2
    for (int steps = 8; steps <= 400; steps += 4)
        for (int PF : {1, 2, 4}) {
            if (!xw2::pf_ok(steps, PF)) continue;
            // XSmall3::body: per segment [k0, k0 + ns), r = fetch(k0), then per pass n = fetch(xs_next), use r, r = n
            std::vector<int> used(steps, 0);
            int loads = 0;
            for (int k0 = 0; k0 < steps; k0 += SEG) {
                const int ns = std::min(SEG, steps - k0);
                int rk = k0, next = k0, nf = 0, lastf = -1;
                auto fetch = [&](int k) {
                    CHECK(k >= k0 && k + PF <= k0 + ns && (PF < 4 || k % 4 == 0), "XS steps %d PF %d: fetch %d outside [%d, %d)", steps, PF, k, k0, k0 + ns);
                    loads += per_fetch(PF);
                    ++nf;
                    lastf = k;
                };
                fetch(k0);
                for (int b = 0; b < ns; b += PF) {
                    next = xw2::xs_next(k0, b, PF, ns);
                    // the following pass, and at the segment's last pass that same pass again (XSmall3::body's reload)
                    CHECK(next == (b + PF < ns ? k0 + b + PF : k0 + ns - PF), "XS steps %d PF %d: next of %d is %d", steps, PF, k0 + b, next);
                    fetch(next);
                    for (int i = 0; i < PF; ++i) {
                        CHECK(rk + i == k0 + b + i, "XS steps %d PF %d: step %d consumed from the raw of %d", steps, PF, k0 + b + i, rk + i);
                        ++used[k0 + b + i];
                    }
                    rk = next;
                }
                // exactly one reload per segment: ns / PF passes + the first fetch, the last one of the last pass itself
                CHECK(nf == ns / PF + 1 && lastf == k0 + ns - PF && rk == k0 + ns - PF, "XS steps %d PF %d segment at %d: %d fetches, last %d", steps, PF, k0, nf, lastf);
            }
            for (int k = 0; k < steps; ++k) CHECK(used[k] == 1, "XS steps %d PF %d: step %d used %d times", steps, PF, k, used[k]);
            if (steps == 144) lg[0][PF] = loads; // the extra (repeated) pass per segment included
            if (steps == 72) ld[0][PF] = loads;
            // XFullWide::body: r = fetch(0), across segments n = fetch(fk_next(kb)), use r, r = n
            std::fill(used.begin(), used.end(), 0);
            int rk = 0, last = -1, expect = 0, nfetch = 1;
            for (int k0 = 0; k0 < steps; k0 += SEG) {
                const int ns = std::min(SEG, steps - k0);
                for (int b = 0; b < ns; b += PF) {
                    const int kb = k0 + b, kn = xw2::fk_next(kb, PF, steps);
                    CHECK(kn >= 0 && kn + PF <= steps && (PF < 4 || kn % 4 == 0), "FK steps %d PF %d: fetch %d", steps, PF, kn);
                    CHECK(kn == (kb + PF < steps ? kb + PF : steps - PF), "FK steps %d PF %d: next of %d is %d", steps, PF, kb, kn);
                    ++nfetch;
                    for (int i = 0; i < PF; ++i) {
                        CHECK(rk + i == kb + i && kb + i == expect, "FK steps %d PF %d: step %d consumed from the raw of %d", steps, PF, kb + i, rk + i);
                        ++used[kb + i];
                        ++expect;
                    }
                    rk = kn;
                    last = kn;
                }
            }
            for (int k = 0; k < steps; ++k) CHECK(used[k] == 1, "FK steps %d PF %d: step %d used %d times", steps, PF, k, used[k]);
            CHECK(nfetch == steps / PF + 1 && last == steps - PF, "FK steps %d PF %d: %d fetches, last %d", steps, PF, nfetch, last);
            if (steps == 144) lg[1][PF] = nfetch * per_fetch(PF);
            if (steps == 72) ld[1][PF] = nfetch * per_fetch(PF);
        }
    std::printf("schedules: weight load messages per B tile, gate|up 144 steps XS PF1/2/4 %d/%d/%d, FK %d/%d/%d; down 72 steps XS %d/%d/%d, FK %d/%d/%d\n",
                lg[0][1], lg[0][2], lg[0][4], lg[1][1], lg[1][2], lg[1][4], ld[0][1], ld[0][2], ld[0][4], ld[1][1], ld[1][2], ld[1][4]);
    CHECK(lg[0][1] == 9 * 17 * 2 && lg[0][4] == 9 * 5 * 5 && lg[1][1] == 145 * 2 && lg[1][4] == 37 * 5, "gate|up load counts");
    CHECK(ld[0][1] == (4 * 17 + 9) * 2 && ld[0][4] == (4 * 5 + 3) * 5 && ld[1][1] == 73 * 2 && ld[1][4] == 19 * 5, "down load counts");
}

// ---- grouping (moe_group's output) and the plan (moe_wide_plan.hpp, as xw::plan_wide) ----
struct Group {
    int K = 0, ne = 0, nvalid = 0;
    std::vector<int32_t> ecount, slots;
};
Group group_ref(const std::vector<int32_t> &ids, int ne) {
    Group g;
    g.K = (int)ids.size(); g.ne = ne;
    g.ecount.assign(ne, 0);
    for (int e = 0; e < ne; ++e)
        for (int s = 0; s < g.K; ++s)
            if (ids[s] == e) { ++g.ecount[e]; g.slots.push_back(s); }
    g.nvalid = (int)g.slots.size();
    g.slots.resize(g.K, std::numeric_limits<int32_t>::min()); // past the grouped slots: never read
    return g;
}
struct GArr {
    std::vector<int32_t> v;
    size_t n = 0;
    explicit GArr(size_t n_ = 0) : v(2 * GUARD + n_, GUARD_V), n(n_) { std::fill(v.begin() + GUARD, v.begin() + GUARD + n, UNSET); }
    int32_t *p() { return v.data() + GUARD; }
    int32_t operator[](size_t i) const { return v.at(GUARD + i); }
    bool guards() const {
        for (size_t i = 0; i < GUARD; ++i)
            if (v[i] != GUARD_V || v[GUARD + n + i] != GUARD_V) return false;
        return true;
    }
};
struct HPlan {
    int nch = 0, nv = 0, npd = 0;
    GArr count, cexp, cs0, cn, cp0, spad, spos;
};
HPlan plan_host(const std::vector<int32_t> &ids, int ne, const Group &g) {
    HPlan h;
    const int chb = xw::chunk_bound(g.K, ne);
    h.count = GArr(xw::C_N);
    h.cexp = GArr(chb); h.cs0 = GArr(chb); h.cn = GArr(chb); h.cp0 = GArr(chb);
    h.spad = GArr(g.K); h.spos = GArr(g.K);
    const xw::Plan w{h.count.p(), h.cexp.p(), h.cs0.p(), h.cn.p(), h.cp0.p(), h.spad.p(), h.spos.p()};
    for (int s = 0; s < g.K; ++s) xw::plan_invalid(w, ids.data(), s, ne);
    int start = 0, c0 = 0, p0 = 0;
    for (int e = 0; e < ne; ++e) {
        const int cnt = g.ecount[e];
        if (cnt > 0) xw::plan_expert(w, e, cnt, start, c0, p0, g.slots.data());
        start += cnt; c0 += xw::chunks_of(cnt); p0 += xw::padded_of(cnt);
    }
    w.count[xw::C_CHUNKS] = c0; w.count[xw::C_VALID] = start; w.count[xw::C_PADDED] = p0;
    h.nch = c0; h.nv = start; h.npd = p0;
    CHECK(h.count.guards() && h.cexp.guards() && h.cs0.guards() && h.cn.guards() && h.cp0.guards() && h.spad.guards() && h.spos.guards(), "plan guards");
    CHECK(c0 <= chb && p0 <= xw::padded_bound(g.K) && start == g.nvalid, "plan bounds");
    for (int s = 0; s < g.K; ++s) CHECK((h.spad[s] < 0) == !xw::id_valid(ids[s], ne), "slot %d map", s);
    return h;
}

// ---- routings (test_wide_moe's generators) ----
enum Route { R_RANDOM, R_IDENTICAL, R_DISPERSED, R_SKEWED, R_HOT, R_HOT2, R_WORSTPAD, R_HOT16, R_INVALID, R_N };
const char *const rname[R_N] = {"random", "identical", "dispersed", "skewed", "hot", "hot2", "worstpad", "hot16", "invalid"};
void pick_distinct(std::vector<int32_t> &ids, int t, int nu, int ne, std::mt19937 &rng, std::vector<int> fixed = {}) {
    std::vector<int> pool(ne);
    std::iota(pool.begin(), pool.end(), 0);
    int k = 0;
    for (int f : fixed) {
        ids[(size_t)t * nu + k++] = f;
        pool.erase(std::find(pool.begin(), pool.end(), f));
    }
    for (; k < nu; ++k) {
        const int j = (int)(rng() % pool.size());
        ids[(size_t)t * nu + k] = pool[j];
        pool.erase(pool.begin() + j);
    }
}
std::vector<int32_t> realize(std::vector<int> left, int ntok, int nu, int ne) {
    std::vector<int32_t> ids((size_t)ntok * nu);
    for (int t = 0; t < ntok; ++t) {
        std::vector<int> ord(ne);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return left[a] > left[b]; });
        for (int k = 0; k < nu; ++k) {
            if (left[ord[k]] <= 0) throw std::runtime_error("realize: counts not realizable");
            --left[ord[k]];
            ids[(size_t)t * nu + k] = ord[k];
        }
    }
    for (auto &e : ids) e = (17 * e + 3) % ne;
    return ids;
}
std::vector<int32_t> make_route(int kind, int ntok, int nu, int ne, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)ntok * nu);
    switch (kind) {
    case R_IDENTICAL: {
        std::vector<int32_t> one((size_t)nu);
        pick_distinct(one, 0, nu, ne, rng);
        for (int t = 0; t < ntok; ++t) std::copy(one.begin(), one.end(), ids.begin() + (size_t)t * nu);
        break;
    }
    case R_DISPERSED:
        for (int t = 0; t < ntok; ++t)
            for (int k = 0; k < nu; ++k) ids[(size_t)t * nu + k] = (t * 13 + k * (ne / nu)) % ne;
        break;
    case R_SKEWED: {
        std::vector<double> wv(ne);
        for (int e = 0; e < ne; ++e) wv[e] = 1.0 / std::pow(1.0 + (double)((53 * e) % ne), 1.2);
        std::discrete_distribution<int> pick(wv.begin(), wv.end());
        for (int t = 0; t < ntok; ++t) {
            std::vector<char> used(ne, 0);
            for (int k = 0; k < nu; ++k) {
                int e;
                do e = pick(rng); while (used[e]);
                used[e] = 1;
                ids[(size_t)t * nu + k] = e;
            }
        }
        break;
    }
    case R_HOT:
        for (int t = 0; t < ntok; ++t) pick_distinct(ids, t, nu, ne, rng, {7 % ne});
        break;
    case R_HOT2:
        for (int t = 0; t < ntok; ++t) {
            std::vector<int> f = {7 % ne, 50 % ne};
            if (t % 2 && nu > 2) f.push_back(99 % ne);
            pick_distinct(ids, t, nu, ne, rng, f);
        }
        break;
    case R_HOT16: {
        std::vector<int> left(ne, 0);
        int rem = ntok * nu;
        for (int e = 0; e < ne && rem > 0; ++e) {
            const int c = std::min({rem, ntok, ntok >= 9 ? 8 * ((ntok - 1) / 8) + 1 : ntok});
            left[e] = c; rem -= c;
        }
        if (rem > 0) throw std::runtime_error("hot16: too few experts");
        return realize(left, ntok, nu, ne);
    }
    case R_WORSTPAD: {
        const int K = ntok * nu, c5 = std::min(5, ntok);
        std::vector<int> left(ne, 0);
        int rem = K;
        for (int e = 0; e < ne && rem > 0; ++e) { left[e] = std::min(c5, rem); rem -= left[e]; }
        if (rem > 0) throw std::runtime_error("worstpad: too few experts");
        return realize(left, ntok, nu, ne);
    }
    case R_INVALID: {
        for (int t = 0; t < ntok; ++t) pick_distinct(ids, t, nu, ne, rng);
        if (ntok >= 5 && nu >= 5) {
            ids[0] = -1; ids[(size_t)nu] = ne; ids[(size_t)2 * nu + nu / 2] = -1; ids[(size_t)3 * nu + nu / 2] = ne + 5;
            for (int k = 0; k < nu; ++k) ids[(size_t)4 * nu + k] = k & 1 ? ne : -1; // all-invalid token
        } else {
            const int32_t bad[4] = {-1, ne, ne + 5, std::numeric_limits<int32_t>::min()};
            for (size_t s = 0; s < ids.size(); ++s)
                if (rng() % 12 == 0) ids[s] = bad[rng() % 4];
        }
        break;
    }
    default:
        for (int t = 0; t < ntok; ++t) pick_distinct(ids, t, nu, ne, rng);
    }
    return ids;
}

// ---- the model: NVFP4 experts in the file layout and repacked to the tile layout ----
struct Shape {
    int E, NFF, SEGM, ne;
    const char *name;
    std::vector<int> gpf, dpf; // pass lengths legal for this segment length (gate|up, down)
};
struct Model {
    Shape sh{};
    int ge = 0, gd = 0; // steps: gate|up E / 16, down NFF / 16
    size_t grb = 0, drb = 0;
    std::vector<uint8_t> gfile, dfile, gtile, dtile; // [ne][rows][rb] and the same bytes in the tile layout
    std::vector<float> ges;
    size_t gstride() const { return grb * 2 * sh.NFF; }
    size_t dstride() const { return drb * sh.E; }
    // the weight of (row, input) from the file layout (MODE 0 gate|up rows 2 NFF x E, MODE 1 down rows E x NFF)
    float wfile(int mode, int e, int row, int col) const {
        const int cols = mode ? sh.NFF : sh.E;
        const size_t rb = mode ? drb : grb;
        const uint8_t *r = (mode ? dfile.data() + e * dstride() : gfile.data() + e * gstride()) + (size_t)row * rb;
        const int k = col / 16, n = col % 16;
        return wval((r[8 * k + (n & 7)] >> (4 * (n >> 3))) & 0xF, r[cols / 2 + k]);
    }
};
Model make_model(const Shape &sh, std::mt19937 &rng) {
    Model m;
    m.sh = sh; m.ge = sh.E / 16; m.gd = sh.NFF / 16;
    m.grb = (size_t)sh.E / 2 + sh.E / 16; m.drb = (size_t)sh.NFF / 2 + sh.NFF / 16;
    m.gfile.resize(m.gstride() * sh.ne); m.dfile.resize(m.dstride() * sh.ne);
    auto fill = [&](std::vector<uint8_t> &f, size_t rb, int cols) {
        for (size_t r = 0; r < f.size() / rb; ++r) {
            uint8_t *row = f.data() + r * rb;
            for (int i = 0; i < cols / 2; ++i) row[i] = (uint8_t)rng();
            for (int i = 0; i < cols / 16; ++i) row[cols / 2 + i] = (uint8_t)(((5 + rng() % 5) << 3) | (rng() & 7)); // scales 2^-2 .. 2^2 x 1.875
        }
    };
    fill(m.gfile, m.grb, sh.E);
    fill(m.dfile, m.drb, sh.NFF);
    m.gtile.assign(m.gfile.size(), 0xEE); m.dtile.assign(m.dfile.size(), 0xEE);
    for (int e = 0; e < sh.ne; ++e) {
        repack_tiles(m.gfile.data() + e * m.gstride(), m.gtile.data() + e * m.gstride(), m.grb, 2 * sh.NFF, sh.E);
        repack_tiles(m.dfile.data() + e * m.dstride(), m.dtile.data() + e * m.dstride(), m.drb, sh.E, sh.NFF);
    }
    m.ges.resize(sh.ne);
    for (int e = 0; e < sh.ne; ++e) m.ges[e] = 0.75f + 0.0625f * (float)(e % 9);
    return m;
}

// a buffer with a store count per word (stores in bounds, once; loads only of stored words)
template <class T> struct Tracked {
    std::vector<T> v;
    std::vector<uint8_t> w;
    Tracked(size_t n, T fill) : v(n, fill), w(n, 0) {}
    void put(size_t i, T x, const char *what) {
        if (i >= v.size()) throw std::runtime_error(std::string("out-of-bounds store: ") + what);
        if (w[i]++) CHECK(false, "duplicate store %s at %zu", what, i);
        v[i] = x;
    }
    T get(size_t i, const char *what) const {
        if (i >= v.size()) throw std::runtime_error(std::string("out-of-bounds load: ") + what);
        CHECK(w[i] == 1, "%s word %zu read with %d stores", what, i, (int)w[i]);
        return v[i];
    }
};
using T16 = Tracked<uint16_t>;
using TF = Tracked<float>;

struct Case {
    const Model *m = nullptr;
    std::vector<int32_t> ids;
    Group g;
    HPlan h;
    int K = 0, ntok = 0, prs = 0;
    size_t pp = 0, hpp = 0;
    std::vector<float> x;
};
// a chunk's M input rows (3 parts) from a padded-row buffer: every word must have been stored once
std::vector<uint16_t> chunk_rows(const T16 &in, size_t ip, int p0, int M, int cols, const char *what) {
    std::vector<uint16_t> a((size_t)M * 3 * cols);
    for (int r = 0; r < M; ++r)
        for (int p = 0; p < 3; ++p)
            for (int c = 0; c < cols; ++c) a[((size_t)r * 3 + p) * cols + c] = in.get(p * ip + (size_t)(p0 + r) * cols + c, what);
    return a;
}
// decoded weights of one pass step for the 16 lanes, checked against the file layout (row blk 16 + lane, step k)
void decode_pass(const Model &m, int mode, int e, int blk, int k, const Raw *r16, float w[16][16]) {
    long bad = 0;
    for (int ln = 0; ln < 16; ++ln) {
        decode_vals(r16[ln], w[ln]);
        for (int n = 0; n < 16; ++n) bad += bits(w[ln][n]) != bits(m.wfile(mode, e, blk * 16 + ln, k * 16 + n));
    }
    CHECK(bad == 0, "mode %d expert %d block %d step %d: %ld decoded weights differ from the file", mode, e, blk, k, bad);
}

// P: split_once_wide (valid picks at spad, chunks t, t + ntok, ... zero their rounded tails)
T16 make_P(const Case &c) {
    const int E = c.m->sh.E, nu = 8;
    T16 P(3 * c.pp, P_POISON);
    for (int t = 0; t < c.ntok; ++t) {
        for (int k = 0; k < nu; ++k) {
            const int p = c.h.spad[(size_t)t * nu + k];
            if (p < 0) continue;
            for (int col = 0; col < E; ++col) {
                uint16_t a, b, d;
                split3(c.x[(size_t)t * E + col], a, b, d);
                P.put((size_t)p * E + col, a, "P"); P.put(c.pp + (size_t)p * E + col, b, "P"); P.put(2 * c.pp + (size_t)p * E + col, d, "P");
            }
        }
        for (int ch = t; ch < c.h.nch; ch += c.ntok)
            for (int r = c.h.cn[ch]; r < xw::body_rows(c.h.cn[ch]); ++r)
                for (int col = 0; col < E; ++col)
                    for (int p = 0; p < 3; ++p) P.put(p * c.pp + (size_t)(c.h.cp0[ch] + r) * E + col, 0, "P pad");
    }
    for (int p = 0; p < 3; ++p)
        for (int row = 0; row < c.prs; ++row)
            for (int col = 0; col < E; ++col) CHECK(P.w[p * c.pp + (size_t)row * E + col] == (row < c.h.npd ? 1 : 0), "P row %d stores", row);
    return P;
}

// XSmall3W<MODE, PF> (XSmall3::body per (chunk, unit, segment)): segment sums to S[(seg prs + p0 + r) ncol + col]
void xs_stage(const Case &c, int mode, int PF, bool fma, const T16 &in, size_t ip, TF &S) {
    const Model &m = *c.m;
    const int E = m.sh.E, NFF = m.sh.NFF, SG = m.sh.SEGM, cols = mode ? NFF : E, steps = cols / 16, nseg = (steps + SG - 1) / SG;
    const int nrb = mode ? E / 32 : NFF / 16, ncol = mode ? E : 2 * NFF;
    const uint8_t *tile = mode ? m.dtile.data() : m.gtile.data();
    const size_t es = mode ? m.dstride() : m.gstride();
    for (int t = 0; t < c.h.nch; ++t) {
        const int e = c.h.cexp[t], M = xw::body_rows(c.h.cn[t]), p0 = c.h.cp0[t];
        const std::vector<uint16_t> a = chunk_rows(in, ip, p0, M, cols, mode ? "Hp (XS down)" : "P (XS gate|up)");
        for (int rbk = 0; rbk < nrb; ++rbk) {
            int blk[2], col[2];
            for (int j = 0; j < 2; ++j) {
                blk[j] = mode ? rbk * 2 + j : j * (NFF / 16) + rbk;  // XSmall3::blkof
                col[j] = mode ? rbk * 32 + j * 16 : j * NFF + rbk * 16; // XSmall3::colof
            }
            const uint8_t *wb[2] = {tile + e * es + (size_t)blk[0] * steps * TB, tile + e * es + (size_t)blk[1] * steps * TB};
            for (int seg = 0; seg < nseg; ++seg) {
                const int k0 = seg * SG, ns = std::min(SG, steps - k0);
                Pass r[2], n[2];
                for (int j = 0; j < 2; ++j) fetch_pass(wb[j], steps, PF, k0, r[j]);
                std::vector<float> c1((size_t)2 * M * 16, 0.0f), c23((size_t)2 * M * 16, 0.0f);
                for (int b = 0; b < ns; b += PF) {
                    const int kn = xw2::xs_next(k0, b, PF, ns);
                    CHECK(kn >= k0 && kn + PF <= k0 + ns, "XS next pass %d outside its segment", kn);
                    for (int j = 0; j < 2; ++j) fetch_pass(wb[j], steps, PF, kn, n[j]);
                    for (int i = 0; i < PF; ++i) {
                        const int k = k0 + b + i;
                        float w[2][16][16];
                        for (int j = 0; j < 2; ++j) {
                            CHECK(r[j].k + i == k, "XS step %d from the raw of %d", k, r[j].k + i);
                            decode_pass(m, mode, e, blk[j], k, r[j].r[i], w[j]);
                        }
                        for (int rr = 0; rr < M; ++rr) {
                            const uint16_t *a0 = &a[((size_t)rr * 3 + 0) * cols + 16 * k], *a1 = &a[((size_t)rr * 3 + 1) * cols + 16 * k],
                                           *a2 = &a[((size_t)rr * 3 + 2) * cols + 16 * k];
                            for (int j = 0; j < 2; ++j)
                                for (int ln = 0; ln < 16; ++ln) {
                                    float &x1 = c1[((size_t)j * M + rr) * 16 + ln], &x23 = c23[((size_t)j * M + rr) * 16 + ln];
                                    x1 = dpas16(fma, x1, a0, w[j][ln]);
                                    x23 = dpas16(fma, x23, a1, w[j][ln]);
                                    x23 = dpas16(fma, x23, a2, w[j][ln]);
                                }
                        }
                    }
                    r[0] = n[0]; r[1] = n[1];
                }
                CHECK(r[0].k == k0 + ns - PF && r[1].k == k0 + ns - PF, "XS segment at %d: final reload of %d / %d, not the last pass %d", k0, r[0].k, r[1].k, k0 + ns - PF);
                for (int j = 0; j < 2; ++j)
                    for (int rr = 0; rr < M; ++rr)
                        for (int ln = 0; ln < 16; ++ln) {
                            const size_t q = ((size_t)j * M + rr) * 16 + ln;
                            S.put(((size_t)seg * c.prs + p0 + rr) * ncol + col[j] + ln, c1[q] + c23[q], "S");
                        }
            }
        }
    }
}
// fold_act_wide: the segments added in order from 0, SITU, split3 -> Hp; rounded tails BF16 zeros
void fold_act(const Case &c, const TF &S, T16 &Hp) {
    const Model &m = *c.m;
    const int NFF = m.sh.NFF, ngu = (m.ge + m.sh.SEGM - 1) / m.sh.SEGM;
    for (int t = 0; t < c.h.nch; ++t) {
        const int e = c.h.cexp[t], cnt = c.h.cn[t], p0 = c.h.cp0[t];
        for (int r = 0; r < cnt; ++r)
            for (int i = 0; i < NFF; ++i) {
                float tg = 0.0f, tu = 0.0f;
                for (int s = 0; s < ngu; ++s) {
                    tg = tg + S.get(((size_t)s * c.prs + p0 + r) * 2 * NFF + i, "S (fold gate)");
                    tu = tu + S.get(((size_t)s * c.prs + p0 + r) * 2 * NFF + NFF + i, "S (fold up)");
                }
                uint16_t a, b, d;
                split3(act(tg, tu, m.ges[e], true, BETA, LBETA), a, b, d);
                const size_t o = (size_t)(p0 + r) * NFF + i;
                Hp.put(o, a, "Hp (fold)"); Hp.put(c.hpp + o, b, "Hp (fold)"); Hp.put(2 * c.hpp + o, d, "Hp (fold)");
            }
        for (int r = cnt; r < xw::body_rows(cnt); ++r)
            for (int i = 0; i < NFF; ++i)
                for (int p = 0; p < 3; ++p) Hp.put(p * c.hpp + (size_t)(p0 + r) * NFF + i, 0, "Hp pad (fold)");
    }
}
// fold_out_wide: y[s] = slot s's segments added in order from 0 (slots with a padded row)
void fold_out(const Case &c, const TF &S, TF &Y) {
    const Model &m = *c.m;
    const int E = m.sh.E, ndn = (m.gd + m.sh.SEGM - 1) / m.sh.SEGM;
    for (int s = 0; s < c.K; ++s) {
        const int p = c.h.spad[s];
        if (p < 0) continue;
        for (int col = 0; col < E; ++col) {
            float tot = 0.0f;
            for (int g = 0; g < ndn; ++g) tot = tot + S.get(((size_t)g * c.prs + p) * E + col, "S (fold_out)");
            Y.put((size_t)s * E + col, tot, "y (fold_out)");
        }
    }
}
// XFullWide<MODE, PF, NB>: per (chunk, unit) over all steps; per segment c1 = c23 = 0, then tot = tot + (c1 + c23)
// (ctl 1: no per-segment reset, tot = c1 + c23 once at the end; ctl 2: the segment sums added in reverse order)
void fk_stage(const Case &c, int mode, int PF, int NB, bool fma, const T16 &in, size_t ip, T16 *Hp, TF *Y, int ctl = 0) {
    const Model &m = *c.m;
    const int E = m.sh.E, NFF = m.sh.NFF, SG = m.sh.SEGM, cols = mode ? NFF : E, steps = cols / 16, nseg = (steps + SG - 1) / SG;
    const int units = xw2::fk_units(mode, NB, NFF, mode ? E : 2 * NFF);
    const uint8_t *tile = mode ? m.dtile.data() : m.gtile.data();
    const size_t es = mode ? m.dstride() : m.gstride();
    for (int t = 0; t < c.h.nch; ++t) {
        const int e = c.h.cexp[t], cnt = c.h.cn[t], M = xw::body_rows(cnt), p0 = c.h.cp0[t], s0 = c.h.cs0[t];
        const std::vector<uint16_t> a = chunk_rows(in, ip, p0, M, cols, mode ? "Hp (FK down)" : "P (FK gate|up)");
        for (int u = 0; u < units; ++u) {
            int blk[2];
            const uint8_t *wb[2];
            for (int j = 0; j < NB; ++j) {
                blk[j] = xw2::fk_block(mode, NB, NFF, u, j);
                wb[j] = tile + e * es + (size_t)blk[j] * steps * TB;
            }
            Pass r[2], n[2];
            for (int j = 0; j < NB; ++j) fetch_pass(wb[j], steps, PF, 0, r[j]);
            const size_t q = (size_t)NB * M * 16;
            std::vector<float> c1(q, 0.0f), c23(q, 0.0f), tot(q, 0.0f), segs((size_t)nseg * q, 0.0f);
            int expect = 0;
            for (int k0 = 0, seg = 0; k0 < steps; k0 += SG, ++seg) {
                const int ns = std::min(SG, steps - k0);
                if (ctl != 1 || k0 == 0) { std::fill(c1.begin(), c1.end(), 0.0f); std::fill(c23.begin(), c23.end(), 0.0f); }
                for (int b = 0; b < ns; b += PF) {
                    const int kb = k0 + b, kn = xw2::fk_next(kb, PF, steps);
                    for (int j = 0; j < NB; ++j) fetch_pass(wb[j], steps, PF, kn, n[j]);
                    for (int i = 0; i < PF; ++i) {
                        const int k = kb + i;
                        CHECK(k == expect++, "FK step %d out of order", k);
                        float w[2][16][16];
                        for (int j = 0; j < NB; ++j) {
                            CHECK(r[j].k + i == k, "FK step %d from the raw of %d", k, r[j].k + i);
                            decode_pass(m, mode, e, blk[j], k, r[j].r[i], w[j]);
                        }
                        for (int rr = 0; rr < M; ++rr) {
                            const uint16_t *a0 = &a[((size_t)rr * 3 + 0) * cols + 16 * k], *a1 = &a[((size_t)rr * 3 + 1) * cols + 16 * k],
                                           *a2 = &a[((size_t)rr * 3 + 2) * cols + 16 * k];
                            for (int j = 0; j < NB; ++j)
                                for (int ln = 0; ln < 16; ++ln) {
                                    const size_t z = ((size_t)j * M + rr) * 16 + ln;
                                    c1[z] = dpas16(fma, c1[z], a0, w[j][ln]);
                                    c23[z] = dpas16(fma, c23[z], a1, w[j][ln]);
                                    c23[z] = dpas16(fma, c23[z], a2, w[j][ln]);
                                }
                        }
                    }
                    for (int j = 0; j < NB; ++j) r[j] = n[j];
                }
                if (ctl == 1) continue;
                for (size_t z = 0; z < q; ++z) {
                    c1[z] = c1[z] + c23[z];         // the segment's sum
                    segs[(size_t)seg * q + z] = c1[z];
                    if (ctl == 0) tot[z] = tot[z] + c1[z]; // tot from +0, segments in order
                }
            }
            CHECK(expect == steps, "FK consumed %d of %d steps", expect, steps);
            for (int j = 0; j < NB; ++j) CHECK(r[j].k == steps - PF, "FK final reload of %d, not the last pass %d", r[j].k, steps - PF);
            if (ctl == 1)
                for (size_t z = 0; z < q; ++z) tot[z] = 0.0f + (c1[z] + c23[z]);
            if (ctl == 2)
                for (size_t z = 0; z < q; ++z)
                    for (int s = nseg - 1; s >= 0; --s) tot[z] = tot[z] + segs[(size_t)s * q + z];
            if (mode == 0) { // SITU of (gate, up), split3 to Hp at the padded rows; tails BF16 zero
                for (int rr = 0; rr < M; ++rr)
                    for (int ln = 0; ln < 16; ++ln) {
                        const size_t o = (size_t)(p0 + rr) * NFF + xw2::fk_col(0, NB, u, 0) + ln;
                        uint16_t pa = 0, pb = 0, pc = 0;
                        if (rr < cnt) split3(act(tot[(size_t)rr * 16 + ln], tot[((size_t)M + rr) * 16 + ln], m.ges[e], true, BETA, LBETA), pa, pb, pc);
                        Hp->put(o, pa, "Hp (FK)"); Hp->put(c.hpp + o, pb, "Hp (FK)"); Hp->put(2 * c.hpp + o, pc, "Hp (FK)");
                    }
            } else { // y[slots[cs0 + r]][col] for the chunk's valid rows
                for (int j = 0; j < NB; ++j)
                    for (int rr = 0; rr < cnt; ++rr) {
                        const int slot = c.g.slots.at((size_t)(s0 + rr));
                        for (int ln = 0; ln < 16; ++ln)
                            Y->put((size_t)slot * E + xw2::fk_col(1, NB, u, j) + ln, tot[((size_t)j * M + rr) * 16 + ln], "y (FK)");
                    }
            }
        }
    }
}

// Hp: rows < npd equal to the reference and stored once (3 planes); rows >= npd never stored, poison kept
long cmp_hp(const Case &c, const T16 &ref, const T16 &h, const char *what) {
    const int NFF = c.m->sh.NFF;
    long d = 0, bad = 0;
    for (int p = 0; p < 3; ++p)
        for (int row = 0; row < c.prs; ++row)
            for (int i = 0; i < NFF; ++i) {
                const size_t o = p * c.hpp + (size_t)row * NFF + i;
                if (row < c.h.npd) { d += ref.v[o] != h.v[o]; bad += h.w[o] != 1; }
                else bad += h.w[o] != 0 || h.v[o] != P_POISON;
            }
    words += 3 * (size_t)c.prs * NFF;
    CHECK(bad == 0, "%s: %ld Hp words stored a wrong number of times or past the padded rows", what, bad);
    return d;
}
// rounded tail rows of Hp are BF16 zeros
long hp_tails(const Case &c, const T16 &h) {
    long bad = 0;
    for (int t = 0; t < c.h.nch; ++t)
        for (int r = c.h.cn[t]; r < xw::body_rows(c.h.cn[t]); ++r)
            for (int p = 0; p < 3; ++p)
                for (int i = 0; i < c.m->sh.NFF; ++i) bad += h.v[p * c.hpp + (size_t)(c.h.cp0[t] + r) * c.m->sh.NFF + i] != 0;
    return bad;
}
// y: valid slots equal to the reference and stored once; invalid slots never stored, each arm's own poison kept
long cmp_y(const Case &c, const TF &ref, uint32_t rpo, const TF &y, uint32_t ypo, const char *what) {
    const int E = c.m->sh.E;
    long d = 0, bad = 0;
    for (int s = 0; s < c.K; ++s) {
        const bool valid = xw::id_valid(c.ids[s], c.m->sh.ne);
        for (int col = 0; col < E; ++col) {
            const size_t o = (size_t)s * E + col;
            if (valid) { d += bits(ref.v[o]) != bits(y.v[o]); bad += y.w[o] != 1; }
            else bad += y.w[o] != 0 || bits(y.v[o]) != ypo || bits(ref.v[o]) != rpo;
        }
    }
    words += (size_t)c.K * E;
    CHECK(bad == 0, "%s: %ld y words stored a wrong number of times, or an invalid pick's row lost its poison", what, bad);
    return d;
}
long route_cases[R_N] = {0};
uint64_t mix(uint64_t h, uint32_t v) { h ^= v; h *= 0xFF51AFD7ED558CCDull; return h ^ (h >> 33); }
uint64_t digest_all = 0x9E3779B97F4A7C15ull;

struct Chain { T16 Hp; TF Y; };
// the baseline: XS PF 1 gate|up + fold_act, XS PF 1 down + fold_out (the production wide chain)
Chain run_xs(const Case &c, const T16 &P, int gpf, int dpf, bool fma, uint32_t ypo) {
    const Model &m = *c.m;
    const int ngu = (m.ge + m.sh.SEGM - 1) / m.sh.SEGM, ndn = (m.gd + m.sh.SEGM - 1) / m.sh.SEGM;
    TF Sg((size_t)ngu * c.prs * 2 * m.sh.NFF, from_bits(S_POISON));
    xs_stage(c, 0, gpf, fma, P, c.pp, Sg);
    Chain o{T16(3 * c.hpp, P_POISON), TF((size_t)c.K * m.sh.E, from_bits(ypo))};
    fold_act(c, Sg, o.Hp);
    TF Sd((size_t)ndn * c.prs * m.sh.E, from_bits(S_POISON));
    xs_stage(c, 1, dpf, fma, o.Hp, c.hpp, Sd);
    fold_out(c, Sd, o.Y);
    return o;
}

void arith_case(const Model &m, int B, int route, unsigned seed, bool controls) {
    Case c;
    c.m = &m;
    std::mt19937 rng(seed);
    const int nu = 8, ne = m.sh.ne, E = m.sh.E;
    c.ids = make_route(route, B, nu, ne, rng);
    ++route_cases[route];
    c.ntok = B; c.K = B * nu;
    c.x.resize((size_t)B * E);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < c.x.size(); ++i) {
        float v = nd(rng) * ((rng() & 31) == 0 ? 24.0f : 1.0f);
        if (i % 97 == 5) v = -0.0f;
        else if (i % 101 == 7) v = std::ldexp(1.0f, -133); // a denormal: parts 2 and 3 zero
        c.x[i] = v;
    }
    c.g = group_ref(c.ids, ne);
    c.h = plan_host(c.ids, ne, c.g);
    c.prs = xw::padded_bound(c.K);
    c.pp = (size_t)c.prs * E; c.hpp = (size_t)c.prs * m.sh.NFF;
    const std::string name = std::string(m.sh.name) + " B" + std::to_string(B) + " " + rname[route];
    const T16 P = make_P(c);

    constexpr uint32_t YB = 0xA5A5A5A5u, YA = 0x5A5A5A5Au;
    const Chain base = run_xs(c, P, 1, 1, BUILD_FMA, YB);
    CHECK(hp_tails(c, base.Hp) == 0, "%s: baseline Hp tails are not BF16 zero", name.c_str());
    { // 5. the same chain with the other product rounding: the same bits (exact products)
        const Chain alt = run_xs(c, P, 1, 1, !BUILD_FMA, YA);
        const long dh = cmp_hp(c, base.Hp, alt.Hp, "alt"), dy = cmp_y(c, base.Y, YB, alt.Y, YA, "alt");
        CHECK(dh == 0 && dy == 0, "%s: FMA and no-FMA products differ (Hp %ld, y %ld)", name.c_str(), dh, dy);
    }
    long dH = 0, dY = 0;
    uint32_t po = 0x3C3C0000u;
    // Arm A: XS with PF 2 / 4 passes (gate|up and down each at its legal lengths)
    for (int gpf : m.sh.gpf)
        for (int dpf : m.sh.dpf) {
            if (gpf == 1 && dpf == 1) continue;
            if (gpf != dpf && !(gpf == m.sh.gpf.back() && dpf == 1) && !(dpf == m.sh.dpf.back() && gpf == 1)) continue;
            const uint32_t yp = ++po;
            const Chain a = run_xs(c, P, gpf, dpf, BUILD_FMA, yp);
            dH += cmp_hp(c, base.Hp, a.Hp, "XS PF");
            dY += cmp_y(c, base.Y, YB, a.Y, yp, "XS PF");
        }
    // Arm B gate|up at every legal PF; Arm B down at every PF x NB reading Arm B's Hp (gpf[i % n])
    std::vector<T16> hf;
    for (int gpf : m.sh.gpf) {
        T16 h(3 * c.hpp, P_POISON);
        fk_stage(c, 0, gpf, 2, BUILD_FMA, P, c.pp, &h, nullptr);
        dH += cmp_hp(c, base.Hp, h, "FK gate|up");
        CHECK(hp_tails(c, h) == 0, "%s: FK gate|up PF %d Hp tails are not BF16 zero", name.c_str(), gpf);
        hf.push_back(std::move(h));
    }
    int di = 0;
    for (int dpf : m.sh.dpf)
        for (int nb = 1; nb <= 2; ++nb, ++di) {
            const uint32_t yp = ++po;
            TF y((size_t)c.K * E, from_bits(yp));
            fk_stage(c, 1, dpf, nb, BUILD_FMA, hf[(size_t)di % hf.size()], c.hpp, nullptr, &y);
            dY += cmp_y(c, base.Y, YB, y, yp, "FK gate|up -> FK down");
        }
    { // cross chains: XS gate|up -> FK down (baseline Hp); FK gate|up -> XS down (Arm B Hp, production down + fold_out)
        const uint32_t yp = ++po;
        TF y((size_t)c.K * E, from_bits(yp));
        fk_stage(c, 1, m.sh.dpf.back(), 2, BUILD_FMA, base.Hp, c.hpp, nullptr, &y);
        dY += cmp_y(c, base.Y, YB, y, yp, "XS gate|up -> FK down");
        const int ndn = (m.gd + m.sh.SEGM - 1) / m.sh.SEGM;
        TF Sd((size_t)ndn * c.prs * E, from_bits(S_POISON));
        xs_stage(c, 1, 1, BUILD_FMA, hf.back(), c.hpp, Sd);
        const uint32_t yq = ++po;
        TF y2((size_t)c.K * E, from_bits(yq));
        fold_out(c, Sd, y2);
        dY += cmp_y(c, base.Y, YB, y2, yq, "FK gate|up -> XS down");
    }
    CHECK(dH == 0 && dY == 0, "%s: differing words Hp %ld, y %ld", name.c_str(), dH, dY);
    if (controls) { // 6. the checks can see a wrong fold
        const int ngu = (m.ge + m.sh.SEGM - 1) / m.sh.SEGM, ndn = (m.gd + m.sh.SEGM - 1) / m.sh.SEGM;
        if (ngu >= 2) {
            T16 h(3 * c.hpp, P_POISON);
            fk_stage(c, 0, 1, 2, BUILD_FMA, P, c.pp, &h, nullptr, 1);
            controls_seen[0] += cmp_hp(c, base.Hp, h, "control: no reset");
        }
        if (ndn >= 3) {
            const uint32_t yp = ++po;
            TF y((size_t)c.K * E, from_bits(yp));
            fk_stage(c, 1, 1, 2, BUILD_FMA, base.Hp, c.hpp, nullptr, &y, 2);
            controls_seen[1] += cmp_y(c, base.Y, YB, y, yp, "control: reverse");
        }
    }
    for (int s = 0; s < c.K; ++s)
        for (int col = 0; col < E; ++col) digest_all = mix(digest_all, bits(base.Y.v[(size_t)s * E + col]));
    for (int p = 0; p < 3; ++p)
        for (int row = 0; row < c.h.npd; ++row)
            for (int i = 0; i < m.sh.NFF; ++i) digest_all = mix(digest_all, base.Hp.v[p * c.hpp + (size_t)row * m.sh.NFF + i]);
    ++cases;
}
} // namespace

int main(int argc, char **argv) {
    const char *mode = BUILD_FMA ? "FMA (one rounding per term)" : "INK_NO_FMA (rounded product, then the addition)";
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        test_maps();
        test_launch_checks();
        test_fetch();
        test_schedules();
        std::printf("maps / fetches / schedules: %d failures so far\n", fails);
        std::mt19937 rng(77);
        // segments of 3 steps (gate|up 8 = 3 + 3 + 2, down 4 = 3 + 1): PF 1; many routings, 128 experts
        const Model ms = make_model(Shape{128, 64, 3, 128, "seg3", {1}, {1}}, rng);
        const std::vector<int> bsm = quick ? std::vector<int>{1, 9, 32} : std::vector<int>{1, 2, 5, 8, 9, 15, 16, 17, 24, 31, 32};
        for (int B : bsm)
            for (int r : {(int)R_RANDOM, (int)R_SKEWED, (int)R_INVALID, (int)R_HOT, (int)R_IDENTICAL, (int)R_WORSTPAD, (int)R_HOT16, (int)R_DISPERSED, (int)R_HOT2}) {
                if (r != R_RANDOM && r != R_SKEWED && r != R_INVALID && !(B == 9 || B == 16 || B == 17 || B == 32)) continue;
                arith_case(ms, B, r, 5000u + 31u * (unsigned)B + (unsigned)r, true);
            }
        // segments of 8 steps (gate|up 20 = 8 + 8 + 4, down 20 = 8 + 8 + 4): PF 1 / 2 / 4, 32 experts
        const Model mm = make_model(Shape{320, 320, 8, 32, "seg8", {1, 2, 4}, {1, 2, 4}}, rng);
        arith_case(mm, 5, R_RANDOM, 7001, true);
        arith_case(mm, 9, R_HOT, 7002, true);
        arith_case(mm, 10, R_HOT2, 7004, true);
        arith_case(mm, 7, R_DISPERSED, 7005, true);
        if (!quick) arith_case(mm, 12, R_IDENTICAL, 7003, true);
        // the kernels' segments of 16 (gate|up 40 = 16 + 16 + 8, down 24 = 16 + 8 like the model's 72 = 4 x 16 + 8): PF 1 / 2 / 4
        const Model mr = make_model(Shape{640, 384, 16, 16, "seg16", {1, 2, 4}, {1, 2, 4}}, rng);
        for (int PF : {1, 2, 4}) CHECK(xw2::pf_ok(mr.ge, PF) && xw2::pf_ok(mr.gd, PF), "seg16 shape: PF %d", PF);
        arith_case(mr, 4, R_INVALID, 9001, true);
        if (!quick) arith_case(mr, 9, R_HOT, 9002, true);
        for (int r = 0; r < R_N; ++r) CHECK(route_cases[r] > 0, "routing %s never exercised", rname[r]);
        CHECK(controls_seen[0] > 0, "control (no per-segment reset) gave the same Hp: the checks cannot see a wrong fold");
        CHECK(controls_seen[1] > 0, "control (segments in reverse) gave the same y: the checks cannot see a wrong fold order");
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::string rc;
        for (int r = 0; r < R_N; ++r) rc += std::string(r ? " " : "") + rname[r] + " " + std::to_string(route_cases[r]);
        std::printf("arithmetic: %ld cases (%s), %llu words compared; controls differ in %ld Hp / %ld y words (must be > 0); digest %016llx; %.1f s\n",
                    cases, rc.c_str(), (unsigned long long)words, controls_seen[0], controls_seen[1], (unsigned long long)digest_all, sec);
    } catch (const std::exception &e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++fails;
    }
    std::printf("test_wide_moe_v2 [%s]: %s (%d failures)\n", mode, fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
