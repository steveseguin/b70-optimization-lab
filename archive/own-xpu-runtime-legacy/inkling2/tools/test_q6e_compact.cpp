// test_q6e_compact: host-only checks of src/xmx_q6e_compact.hpp (Round 18 rank 4, the compact Q6_K tile "Q6C").
// No SYCL, no card. The incumbent is reproduced by verbatim host ports of its load chain (planar.hpp pl::Q6_KP::
// repack_block, pl::q6ku_from_p; xmx_esimd.hpp xd::repack_q6e), from the GGUF file's Q6_K blocks, with an independent
// IEEE half -> float (ldexp) for fmt::h2f. Compared with it:
//  1. layout: the region and index maps (every one of a tile's 26,880 bits holds exactly one source bit), Geo
//  2. bijection: pack -> fields back for random tiles; every single-bit flip of a tile changes its decoded operands
//  3. codes: every 6-bit value at every (step, input, row) place of a tile (64 tiles), through the card's expression
//     (codes4) and through the unpacker: the int8 code bytes, the step code dwords and the 128 B-operand words of
//     every step against the incumbent's Q6E bytes and XDGroupEJ's "pairs" model
//  4. scales: h2f_bits (the kernels' integer conversion) against the independent conversion for all 65,536 fp16
//     patterns (and GCC's _Float16 as a third opinion), and the scale word of every (d, sc) pair (65,536 x 256) against
//     the incumbent's d * (float)sc; edge tiles (+-0, subnormals, max, Inf, NaN, every sc) through the whole chain
//  5. the model: every Q6_K tensor of the GGUF among the attention matrices (18), the per-pass application count from
//     the metadata's schedule, Q6C from the file's blocks and from planar rows (identical), verify_matrix against
//     the incumbent chain's Q6E bytes on every tile: 0 differing bytes, code bytes, scale words, B-operand words
//  6. the kernels' arithmetic, emulated: XQ6C's dataflow (its job search over Plan's table, XDGroupEJ's group<K>
//     for Q8E / BFE / Q6E, group_c for Q6C / CF: DPAS chains in a deterministic model with exact products and every
//     pair sum and stage addition rounded, esx::fma as a fused multiply-add, the fold from +0 in group order, the
//     stores incl. BFE's half block) on Q6E, Q6C and CF weights, 1-8 tokens (one token split inside, as engine
//     dgroupej<1, 128, true, true>; 2-8 on xd::splite PE parts; mst 1..MR), mixed job lists with Q8E and BFE, real
//     matrices (row-block slices; Q6C_FULL=1: whole matrices), random and witness inputs (NaN, Inf, +-0,
//     subnormals); against a per-job reference without the job search; every output word, twice (outputs poisoned
//     with two patterns, so a word never written shows), red zones around every output, range checks on every load
//  7. Plan::make: each refusal alone (and acceptance of the valid launch), the job table it builds
//  8. mutants: 20 one-fault variants of the pack / decode / scale / addressing, each must change some compared bit
// Floating point here: NaN-propagating primitives (the first NaN operand, quieted) everywhere two NaNs could meet, so
// GCC's operand order cannot pick payloads; the Q6 chain is a fused multiply-add in both builds (esx::fma): nothing
// here goes through formats.hpp's mac(), and the FMA and -DINK_NO_FMA builds must print the same digest.
// Build from inkling2 (and repeat with -DINK_NO_FMA; UBSan fatal):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_q6e_compact.cpp -o build/q6c/test_q6e_compact && build/q6c/test_q6e_compact [model.gguf]
// (default model: /mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf; --no-gguf: section 5 and
// the real slices of 6 skipped, the run ends NO VERDICT, exit 5). Exit: 0 PASS, 1 FAIL, 2 usage, 5 NO VERDICT.
#ifdef INK_Q6C_HOST_ONLY
#include "../src/xmx_q6e_compact.hpp"
#define Q6C_TEST_CMDLINE_HOST_ONLY 1
#else
#define INK_Q6C_HOST_ONLY
#include "../src/xmx_q6e_compact.hpp"
#undef INK_Q6C_HOST_ONLY
#endif
#include "../src/gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#if defined(INK_Q6C_HOST_ONLY) && !defined(Q6C_TEST_CMDLINE_HOST_ONLY)
#error "INK_Q6C_HOST_ONLY leaked out of the include"
#endif

using namespace ink;
namespace q = ink::q6c;

namespace {
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif
int fails = 0;
uint64_t words = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails <= 60) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }
uint64_t digest = 0x9E3779B97F4A7C15ull;
void dig(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) { digest ^= b[i]; digest *= 0x100000001B3ull; }
}

// ---- independent references ----
// IEEE binary16 -> binary32 by value (ldexp), NaNs quieted: what pl / fmt's sycl::half conversion computes
float ref_h2f(uint16_t h) {
    const bool neg = h >> 15;
    const int e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) return bf((neg ? 0x80000000u : 0u) | 0x7f800000u | (m ? 0x00400000u | ((uint32_t)m << 13) : 0u));
    const float v = e == 0 ? std::ldexp((float)m, -24) : std::ldexp((float)(1024 + m), e - 25);
    return neg ? -v : v;
}
uint16_t ld16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
size_t round16(size_t b) { return (b + 15) / 16 * 16; }
// planar.hpp pl::Q6_KP::repack_block, verbatim (one super-block b of a row)
void ref_q6kp_block(const uint8_t *src, uint8_t *dst, int cols, int b) {
    const uint8_t *s = src + 210 * b;
    for (int i = 0; i < 128; ++i) dst[128 * b + i] = s[i];
    for (int i = 0; i < 64; ++i) dst[cols / 2 + 64 * b + i] = s[128 + i];
    for (int i = 0; i < 16; ++i) dst[cols / 2 + cols / 4 + 16 * b + i] = s[192 + i];
    dst[cols / 2 + cols / 4 + cols / 16 + 2 * b] = s[208];
    dst[cols / 2 + cols / 4 + cols / 16 + 2 * b + 1] = s[209];
}
// planar.hpp pl::q6ku_from_p's body, verbatim (fmt::h2f -> ref_h2f), for every (row, chunk)
void ref_q6ku_from_p(const uint8_t *src, size_t srb, uint8_t *dst, size_t drb, int cols, size_t nrows) {
    const int nc = cols / 32;
    for (size_t r = 0; r < nrows; ++r)
        for (int c = 0; c < nc; ++c) {
            const uint8_t *row = src + r * srb;
            uint8_t *out = dst + r * drb;
            const int sb = c >> 3, ib = c & 7, n = ib >> 2, w = ib & 3;
            const uint8_t *ql = row + 128 * sb + 64 * n + 32 * (w & 1);
            const uint8_t *qh = row + cols / 2 + 64 * sb + 32 * n;
            const int8_t *sc = (const int8_t *)(row + cols / 2 + cols / 4) + 16 * sb + 8 * n + 2 * w;
            const float d = ref_h2f(ld16(row + cols / 2 + cols / 4 + cols / 16 + 2 * sb));
            const int lo_shift = (w >> 1) * 4, hi_shift = 2 * w;
            for (int i = 0; i < 32; ++i) {
                const uint32_t q6 = ((ql[i] >> lo_shift) & 0xFu) | (((qh[i] >> hi_shift) & 3u) << 4);
                out[32 * c + i] = (uint8_t)(int8_t)((int)q6 - 32);
            }
            const float s0 = d * (float)sc[0], s1 = d * (float)sc[1];
            std::memcpy(out + cols + 4 * (2 * c), &s0, 4);
            std::memcpy(out + cols + 4 * (2 * c + 1), &s1, 4);
        }
}
// xmx_esimd.hpp xd::repack_q6e's body, verbatim, for every (tile, row)
void ref_repack_q6e(const uint8_t *src, size_t srb, int rows, int cols, uint8_t *dst) {
    const int ng = cols / 256;
    for (int u = 0; u < (rows / 16) * ng; ++u)
        for (int n = 0; n < 16; ++n) {
            const int r16 = u / ng, g = u % ng;
            const uint8_t *row = src + (size_t)(r16 * 16 + n) * srb;
            uint8_t *o = dst + (size_t)u * 5120;
            for (int s = 0; s < 16; ++s)
                for (int k = 0; k < 16; ++k) o[256 * s + 64 * (k / 4) + 4 * n + k % 4] = row[g * 256 + 16 * s + k];
            for (int s = 0; s < 16; ++s)
                for (int b = 0; b < 4; ++b) o[4096 + 64 * s + 4 * n + b] = row[cols + 4 * (g * 16 + s) + b];
        }
}
// the engine's chain from the file's rows: planar copy, Q6_KU, Q6E
struct Chain { std::vector<uint8_t> planar, q6ku, q6e; size_t prb = 0, urb = 0; };
Chain incumbent_chain(const uint8_t *raw, int rows, int cols) {
    Chain c;
    const size_t rb = (size_t)cols / 256 * 210;
    c.prb = round16(rb);
    c.urb = round16((size_t)cols + (size_t)cols / 4);
    c.planar.assign(c.prb * rows, 0);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 256; ++b) ref_q6kp_block(raw + (size_t)r * rb, c.planar.data() + (size_t)r * c.prb, cols, b);
    c.q6ku.assign(c.urb * rows, 0);
    ref_q6ku_from_p(c.planar.data(), c.prb, c.q6ku.data(), c.urb, cols, (size_t)rows);
    c.q6e.assign((size_t)rows / 16 * (cols / 256) * 5120, 0);
    ref_repack_q6e(c.q6ku.data(), c.urb, rows, cols, c.q6e.data());
    return c;
}
std::vector<uint8_t> pack_raw(const uint8_t *raw, int rows, int cols) {
    const q::Geo g = q::Geo::make(rows, cols);
    std::vector<uint8_t> out(g.bytes(), 0xEE);
    q::pack_matrix(raw, (size_t)cols / 256 * 210, q::SRC_RAW, rows, cols, out.data(), out.size());
    return out;
}

// ---- deterministic floating point (the first NaN operand, quieted) ----
float quiet(float x) { return bf(fb(x) | 0x00400000u); }
float r_add(float a, float b) {
    if (std::isnan(a)) return quiet(a);
    if (std::isnan(b)) return quiet(b);
    return a + b;
}
float r_mul(float a, float b) {
    if (std::isnan(a)) return quiet(a);
    if (std::isnan(b)) return quiet(b);
    return a * b;
}
float r_fma(float a, float b, float c) {
    if (std::isnan(a)) return quiet(a);
    if (std::isnan(b)) return quiet(b);
    if (std::isnan(c)) return quiet(c);
    return std::fma(a, b, c);
}
// bfsplit.hpp split3 (and XDGroupEJ::split16 lane by lane)
uint16_t bf_rn(float f) { const uint32_t u = fb(f); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
float bf_f(uint16_t b) { return bf((uint32_t)b << 16); }
void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}

// ---- memory with range checks ----
struct Mem {
    struct R { uint8_t *p; size_t n; std::unique_ptr<uint8_t[]> own; };
    std::vector<R> rs;
    uint8_t *alloc(size_t n, uint8_t fill = 0) {
        std::unique_ptr<uint8_t[]> o(new uint8_t[n + 128]);
        uint8_t *p = o.get() + (64 - reinterpret_cast<uintptr_t>(o.get()) % 64);
        std::memset(o.get(), fill, n + 128);
        rs.push_back(R{p, n, std::move(o)});
        return p;
    }
    void clear() { rs.clear(); }
    bool in(const void *a, size_t n) const {
        const uint8_t *p = static_cast<const uint8_t *>(a);
        for (const R &r : rs)
            if (p >= r.p && n <= r.n && (size_t)(p - r.p) <= r.n - n) return true;
        return false;
    }
};
Mem mem;
long oob = 0;
void need(const void *p, size_t n) {
    if (!mem.in(p, n)) ++oob;
}

// ---- the DPAS model (test_wide_dense's): D[t][n] = C[t][n] + sum over stages d of (A[t][2d] B[2d][n] + A[t][2d+1]
// B[2d+1][n]), every pair sum and stage addition rounded; B as XDGroupEJ's pairs words (dword 16 kk + n) ----
void dpas(int MR, const float *C, const uint32_t *B, const uint16_t A[8][16], float *D) {
    for (int t = 0; t < MR; ++t)
        for (int n = 0; n < 16; ++n) {
            float acc = C[16 * t + n];
            for (int d = 0; d < 8; ++d) {
                const uint32_t w = B[16 * d + n];
                const float p0 = r_mul(bf_f(A[t][2 * d]), bf_f((uint16_t)(w & 0xffffu)));
                const float p1 = r_mul(bf_f(A[t][2 * d + 1]), bf_f((uint16_t)(w >> 16)));
                acc = r_add(acc, r_add(p0, p1));
            }
            D[16 * t + n] = acc;
        }
}
// a group's parts as XDGroupEJ reads them: [part][token row][input of the group]
struct Parts { uint16_t v[3][8][256]; };
void load_parts(const q::Job &J, int gi, int cols, int MR, bool XS, bool UP, Parts &A) {
    if (XS) {
        const float *xp = reinterpret_cast<const float *>(J.P) + (size_t)gi * 256;
        need(xp, 1024);
        for (int k = 0; k < 256; ++k) {
            float x;
            std::memcpy(&x, xp + k, 4);
            split3(x, A.v[0][0][k], A.v[1][0][k], A.v[2][0][k]);
        }
        return;
    }
    const size_t ps = (size_t)cols * MR;
    const uint16_t *pg = J.P + (size_t)gi * 8 * 2 * MR * 16;
    for (int p = 0; p < 3; ++p) {
        if (UP) for (int h = 0; h < MR; ++h) need(pg + p * ps + 256 * h, 512);
        for (int j = 0; j < 8; ++j) {
            const uint16_t *b = pg + p * ps + (size_t)j * 2 * MR * 16;
            if (!UP) need(b, (size_t)MR * 32 * 2);
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < MR; ++t)
                    for (int e = 0; e < 16; ++e) std::memcpy(&A.v[p][t][32 * j + 16 * s + e], b + s * MR * 16 + t * 16 + e, 2);
        }
    }
}
void a_step(const Parts &A, int p, int S, uint16_t a[8][16]) {
    for (int t = 0; t < 8; ++t)
        for (int k = 0; k < 16; ++k) a[t][k] = A.v[p][t][16 * S + k];
}
// operands of step S of a K_Q6 tile of variant var (wt: the tile / body; dp: Q6C's d)
void q6_operands(int var, const uint8_t *wt, const uint8_t *dp, int S, uint32_t *B, float *ds) {
    uint32_t sw[16];
    if (var == q::V_Q6E) q::step_q6e(wt, S, B, sw);
    else if (var == q::V_Q6C) q::step_q6c(wt, dp, S, B, sw);
    else {
        uint32_t d64[64];
        q::step_dwords_q6c(wt, S, d64);
        q::pairs_words(d64, B);
        std::memcpy(sw, wt + q::CF_SC + 64 * S, 64);
    }
    for (int n = 0; n < 16; ++n) ds[n] = bf(sw[n]);
}
// one group's sums g[MR][16] of tile u of job J (kind kj), as XQ6C / XDGroupEJ compute them
void group_model(int kj, int var, const q::Job &J, int ng, size_t u, const Parts &A, int MR, float *g) {
    const int rv = (J.lk >> 14) & 0x3fff;
    const float zero[128] = {};
    for (int i = 0; i < 16 * MR; ++i) g[i] = 0.0f;
    float c[128];
    uint16_t a[8][16];
    if (kj == q::K_Q6) {
        const uint8_t *wt, *dp = nullptr;
        if (var == q::V_Q6E) { wt = J.W + u * q::Q6E_TILE; need(wt, q::Q6E_TILE); }
        else if (var == q::V_Q6C) {
            wt = J.W + u * q::BODY;
            dp = J.W + (size_t)(rv >> 4) * ng * q::BODY + u * q::DB;
            need(wt, q::BODY); need(dp, q::DB);
        } else { wt = J.W + u * q::CF_TILE; need(wt, q::CF_TILE); }
        for (int S = 0; S < 16; ++S) {
            uint32_t B[128];
            float ds[16];
            q6_operands(var, wt, dp, S, B, ds);
            for (int p = 0; p < 3; ++p) { a_step(A, p, S, a); dpas(MR, p == 0 ? zero : c, B, a, c); }
            for (int t = 0; t < MR; ++t)
                for (int n = 0; n < 16; ++n) g[16 * t + n] = r_fma(ds[n], c[16 * t + n], g[16 * t + n]);
        }
        return;
    }
    const bool BFk = kj == q::K_BFE;
    const uint8_t *wt = J.W + u * (BFk ? q::BFE_TILE : q::Q8E_TILE);
    need(wt, BFk ? q::BFE_TILE : q::Q8E_TILE);
    for (int j = 0; j < 8; ++j) {
        for (int s = 0; s < 2; ++s) {
            uint32_t B[128];
            if (BFk) std::memcpy(B, wt + 1024 * j + 512 * s, 512);
            else { // Q8E pairs: input k of block j, row n at 512 j + 64 (k / 4) + 4 n + k % 4
                uint32_t d64[64];
                for (int kq = 0; kq < 4; ++kq)
                    for (int n = 0; n < 16; ++n) std::memcpy(&d64[16 * kq + n], wt + 512 * j + 64 * (4 * s + kq) + 4 * n, 4);
                q::pairs_words(d64, B);
            }
            for (int p = 0; p < 3; ++p) { a_step(A, p, 2 * j + s, a); dpas(MR, s == 0 && p == 0 ? zero : c, B, a, c); }
        }
        for (int n = 0; n < 16; ++n) {
            const float dj = BFk ? 1.0f : ref_h2f(ld16(wt + 4096 + 32 * j + 2 * n));
            for (int t = 0; t < MR; ++t) g[16 * t + n] = r_fma(dj, c[16 * t + n], g[16 * t + n]);
        }
    }
}
// the kernel: XQ6C's operator() (job search, groups, fold from +0 in order, stores of tokens < mst, BFE half block)
void launch_model(const q::Plan &P, bool UP) {
    const q::Jobs &jb = P.jobs();
    const int ng = P.ng(), MR = P.mr(), mst = P.mst(), cols = P.cols();
    std::vector<float> gs((size_t)ng * 128);
    for (int w = 0; w < jb.nrb; ++w) {
        int jn = 0;
        for (int k = 1; k < q::JOBS_MAX; ++k) if (k < jb.nj && w >= jb.j[k].rb0) jn = k;
        const q::Job &J = jb.j[jn];
        const int r16 = w - J.rb0, ldy = J.lk & 0x3fff, rv = (J.lk >> 14) & 0x3fff, kj = (J.lk >> 28) & 3;
        for (int gi = 0; gi < ng; ++gi) {
            Parts A;
            std::memset(&A, 0, sizeof A);
            load_parts(J, gi, cols, MR, P.xs(), UP, A);
            group_model(kj, P.var(), J, ng, (size_t)r16 * ng + gi, A, MR, gs.data() + (size_t)gi * 128);
        }
        const bool half = rv - r16 * 16 < 16;
        for (int t = 0; t < MR; ++t) {
            if (t >= mst) continue;
            float *y = J.y + (size_t)t * ldy + r16 * 16;
            need(y, (half ? 8 : 16) * 4);
            for (int n = 0; n < (half ? 8 : 16); ++n) {
                float tot = 0.0f;
                for (int qq = 0; qq < ng; ++qq) tot = r_add(tot, gs[(size_t)qq * 128 + 16 * t + n]);
                std::memcpy(y + n, &tot, 4);
            }
        }
    }
}
// a per-job reference of the same values (no job table, no search): job k's row block r16 directly
void reference_model(int var, int MR, bool XS, bool UP, int cols, int mst, const q::JobSpec *js, int nj, std::vector<std::vector<float>> &out) {
    const int ng = cols / 256;
    out.assign(nj, {});
    for (int k = 0; k < nj; ++k) {
        const q::JobSpec &S = js[k];
        out[k].assign((size_t)(mst - 1) * S.ldy + S.rows, bf(0x7fbadbadu));
        q::Job J{static_cast<const uint8_t *>(S.w), static_cast<const uint16_t *>(S.p), nullptr, S.ldy | S.rows << 14 | S.kind << 28, 0};
        for (int r16 = 0; r16 < (S.rows + 15) / 16; ++r16) {
            std::vector<float> gs((size_t)ng * 128);
            for (int gi = 0; gi < ng; ++gi) {
                Parts A;
                std::memset(&A, 0, sizeof A);
                load_parts(J, gi, cols, MR, XS, UP, A);
                group_model(S.kind, var, J, ng, (size_t)r16 * ng + gi, A, MR, gs.data() + (size_t)gi * 128);
            }
            for (int t = 0; t < mst; ++t)
                for (int n = 0; n < 16 && r16 * 16 + n < S.rows; ++n) {
                    float tot = 0.0f;
                    for (int qq = 0; qq < ng; ++qq) tot = r_add(tot, gs[(size_t)qq * 128 + 16 * t + n]);
                    out[k][(size_t)t * S.ldy + r16 * 16 + n] = tot;
                }
        }
    }
}

// ---- synthetic matrices ----
// random Q6_K rows: codes uniform, sc uniform int8, d mostly fp16 subnormals as the model's (some normal, a few edges)
std::vector<uint8_t> random_q6k(int rows, int cols, std::mt19937 &rng, bool edges) {
    const size_t rb = (size_t)cols / 256 * 210;
    std::vector<uint8_t> v(rb * rows);
    for (auto &b : v) b = (uint8_t)rng();
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < cols / 256; ++g) {
            uint8_t *blk = v.data() + (size_t)r * rb + 210 * g;
            const uint32_t k = rng() % 16;
            uint16_t d = (uint16_t)(rng() & 0x83ffu);                    // subnormal (or 0), either sign
            if (k >= 12) d = (uint16_t)((rng() & 0x8000u) | (0x0400u + rng() % 0x7800u)); // normal
            if (edges && k == 15) {
                const uint16_t e[] = {0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfd55};
                d = e[rng() % 12];
            }
            blk[208] = (uint8_t)d; blk[209] = (uint8_t)(d >> 8);
        }
    return v;
}
struct XMat { int kind = q::K_Q6, rows = 0, cols = 0; std::vector<uint8_t> q6e, q6c, cf, other; };
XMat make_q6(const std::vector<uint8_t> &raw, int rows, int cols) {
    XMat m;
    m.kind = q::K_Q6; m.rows = rows; m.cols = cols;
    m.q6e = incumbent_chain(raw.data(), rows, cols).q6e;
    m.q6c = pack_raw(raw.data(), rows, cols);
    const q::Geo g = q::Geo::make(rows, cols);
    m.cf.assign(g.bytes(q::V_Q6CF), 0);
    q::make_cf(m.q6c.data(), m.q6e.data(), rows, cols, m.cf.data(), m.cf.size());
    return m;
}
XMat make_other(int kind, int rows, int cols, std::mt19937 &rng) {
    XMat m;
    m.kind = kind; m.rows = rows; m.cols = cols;
    const size_t nrb = (size_t)(rows + 15) / 16, ng = (size_t)cols / 256;
    m.other.assign(nrb * ng * (kind == q::K_BFE ? q::BFE_TILE : q::Q8E_TILE), 0);
    if (kind == q::K_BFE) {
        for (size_t i = 0; i + 1 < m.other.size(); i += 2) {
            const float v = std::ldexp((float)((int)(rng() % 2001) - 1000), -(int)(rng() % 12) - 6);
            const uint16_t h = bf_rn(v);
            m.other[i] = (uint8_t)h; m.other[i + 1] = (uint8_t)(h >> 8);
        }
    } else {
        for (size_t t = 0; t < nrb * ng; ++t) {
            uint8_t *o = m.other.data() + t * q::Q8E_TILE;
            for (int i = 0; i < 4096; ++i) o[i] = (uint8_t)rng();
            for (int i = 0; i < 128; ++i) {
                const uint16_t h = (uint16_t)((rng() & 0x8000u) | (0x1000u + rng() % 0x2000u));
                o[4096 + 2 * i] = (uint8_t)h; o[4096 + 2 * i + 1] = (uint8_t)(h >> 8);
            }
        }
    }
    return m;
}
// inputs of M tokens (row stride cols): random, or witness rows (NaN, +-Inf, +-0, subnormals, large)
std::vector<float> make_x(int M, int cols, std::mt19937 &rng, bool witness) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)M * cols);
    for (auto &v : x) v = nd(rng) * (rng() % 64 == 0 ? 30.0f : 1.0f);
    if (witness)
        for (int t = 0; t < M; ++t) {
            float *r = x.data() + (size_t)t * cols;
            const int w = t % 4;
            if (w == 0) r[rng() % cols] = bf(0x7fc12345u);
            if (w == 1) { r[rng() % cols] = INFINITY; r[rng() % cols] = -0.0f; }
            if (w == 2) for (int k = 0; k < cols; k += 7) r[k] = bf(0x00000001u + (uint32_t)(rng() % 0x7fffffu));
            if (w == 3) for (int k = 0; k < cols; ++k) r[k] = -0.0f;
        }
    return x;
}
// xd::splite<MP>'s PE layout: [part][group][block j][step s][token t < MP][16]; rows t >= M zero
void make_pe(const std::vector<float> &x, int M, int MP, int cols, uint16_t *pe) {
    const size_t ps = (size_t)cols * MP;
    for (int t = 0; t < MP; ++t)
        for (int k = 0; k < cols; ++k) {
            const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
            const float v = t < M ? x[(size_t)t * cols + k] : 0.0f;
            uint16_t a, b, c;
            split3(v, a, b, c);
            const size_t o = ((((size_t)g * 8 + j) * 2 + s) * MP + t) * 16 + e;
            pe[o] = a; pe[ps + o] = b; pe[2 * ps + o] = c;
        }
}
int mp_of(int M) { return M == 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8; }

// one launch of jobs (mats[k] from input slot slot[k]) on M tokens: Q6E, Q6C and CF arms (twice each, two poisons),
// against the per-job reference; every output word and the red zones
constexpr size_t GUARD = 32;
struct Launch { const XMat *m; int slot; int ldy; };
long run_launch(const std::vector<Launch> &L, int cols, int M, int mst, bool xs, bool up, const std::vector<std::vector<float>> &xin, const char *what) {
    const int MR = xs ? 1 : (M == 1 && up ? 1 : mp_of(M));
    long bad = 0;
    std::vector<std::vector<float>> ref_out;
    for (int var : {q::V_Q6E, q::V_Q6C, q::V_Q6CF}) {
        for (int pass = 0; pass < 2; ++pass) {
            const uint32_t poison = pass ? 0x7fc0cafeu : 0x7fc0beefu;
            mem.clear();
            // inputs per slot
            std::vector<const void *> pin(xin.size());
            std::vector<size_t> pbytes(xin.size());
            for (size_t s = 0; s < xin.size(); ++s) {
                if (xs) {
                    uint8_t *p = mem.alloc((size_t)cols * 4);
                    std::memcpy(p, xin[s].data(), (size_t)cols * 4);
                    pin[s] = p; pbytes[s] = (size_t)cols * 4;
                } else {
                    const size_t n = (size_t)3 * cols * MR;
                    uint16_t *p = reinterpret_cast<uint16_t *>(mem.alloc(n * 2));
                    make_pe(xin[s], M, MR, cols, p);
                    pin[s] = p; pbytes[s] = n * 2;
                }
            }
            std::vector<q::JobSpec> js(L.size());
            std::vector<float *> ys(L.size());
            std::vector<size_t> yn(L.size());
            for (size_t k = 0; k < L.size(); ++k) {
                const XMat &m = *L[k].m;
                const std::vector<uint8_t> &wsrc = m.kind != q::K_Q6 ? m.other : var == q::V_Q6E ? m.q6e : var == q::V_Q6C ? m.q6c : m.cf;
                uint8_t *w = mem.alloc(wsrc.size());
                std::memcpy(w, wsrc.data(), wsrc.size());
                yn[k] = (size_t)(mst - 1) * L[k].ldy + m.rows;
                float *yraw = reinterpret_cast<float *>(mem.alloc((yn[k] + 2 * GUARD) * 4));
                for (size_t i = 0; i < yn[k] + 2 * GUARD; ++i) std::memcpy(yraw + i, &poison, 4);
                ys[k] = yraw + GUARD;
                js[k] = q::JobSpec{w, wsrc.size(), m.kind, m.rows, pin[L[k].slot], pbytes[L[k].slot], ys[k], yn[k] * 4, L[k].ldy};
            }
            const q::Plan P = q::Plan::make(var, MR, xs, cols, mst, js.data(), (int)js.size());
            const long o0 = oob;
            launch_model(P, up);
            if (var == q::V_Q6E && pass == 0) reference_model(var, MR, xs, up, cols, mst, js.data(), (int)js.size(), ref_out);
            CHECK(oob == o0, "%s: %ld loads or stores outside their buffers (variant %d)", what, oob - o0, var);
            for (size_t k = 0; k < L.size(); ++k) {
                const XMat &m = *L[k].m;
                const float *yraw = ys[k] - GUARD;
                std::vector<uint32_t> got(yn[k] + 2 * GUARD);
                std::memcpy(got.data(), yraw, got.size() * 4);
                for (size_t i = 0; i < got.size(); ++i) {
                    const bool inside = i >= GUARD && i < GUARD + yn[k];
                    const size_t o = i - GUARD;
                    const bool written = inside && (o % L[k].ldy) < (size_t)m.rows && o / L[k].ldy < (size_t)mst;
                    if (written) {
                        const uint32_t want = fb(ref_out[k][o]);
                        if (got[i] != want) ++bad;
                        ++words;
                    } else if (got[i] != poison) ++bad;
                }
                dig(got.data() + GUARD, yn[k] * 4);
            }
        }
    }
    CHECK(bad == 0, "%s: %ld output words differ (M %d, mst %d, MR %d, %s)", what, bad, M, mst, MR, xs ? "split inside" : up ? "parts, all loaded" : "PE parts");
    return bad;
}
std::vector<Launch> one_job(const XMat &m) { return {Launch{&m, 0, m.rows}}; }

// ---- mutants: one fault each in a copy of the header's decode / pack / scale / addressing ----
// step operands of tile u of a Q6C matrix (g geometry) under mutant mu (0: the header's own functions)
void mutant_step(int mu, const q::Geo &g, const uint8_t *mat, size_t u, int s, uint32_t *B, uint32_t *sw) {
    const uint8_t *bd = mat + (mu == 18 ? u * q::TILE : g.body(u));
    const uint8_t *dd = mat + (mu == 16 ? g.dpos((u + 1) % g.nt) : g.dpos(u));
    if (mu == 0 || mu == 16 || mu == 18) { q::step_q6c(bd, dd, s, B, sw); return; }
    uint32_t d64[64];
    for (int n = 0; n < 16; ++n) {
        uint32_t n0, n1, cr;
        std::memcpy(&n0, bd + 128 * s + 4 * n, 4);
        std::memcpy(&n1, bd + 128 * s + 4 * (16 + n), 4);
        std::memcpy(&cr, bd + 2048 + 64 * s + 4 * n, 4);
        if (mu == 8) std::swap(n0, n1);
        for (int kq = 0; kq < 4; ++kq) {
            const uint32_t nib = kq < 2 ? n0 : n1;
            uint32_t lo = (kq % 2 == 0) ? nib & 0x0F0F0F0Fu : (nib >> (mu == 2 ? 3 : 4)) & 0x0F0F0F0Fu;
            if (mu == 1) lo &= 0x07070707u;
            const int sh = 4 - 2 * kq;
            uint32_t cs = sh >= 0 ? cr << sh : cr >> -sh;
            if (mu == 3 && kq == 0) cs = cr << 2;
            const uint32_t hi = cs & (mu == 6 ? 0x10101010u : 0x30303030u), sg = cs & 0x20202020u;
            uint32_t v = lo | hi | (sg * (mu == 4 ? 0u : mu == 5 ? 2u : 6u));
            if (mu == 7) v ^= 0x20202020u;
            d64[16 * kq + n] = v;
        }
    }
    if (mu == 17) { // pairs with the two inputs of a word swapped
        for (int kk = 0; kk < 8; ++kk)
            for (int n = 0; n < 16; ++n) {
                const int k0 = 2 * kk, k1 = 2 * kk + 1;
                const int8_t c0 = (int8_t)(uint8_t)(d64[16 * (k0 >> 2) + n] >> (8 * (k0 & 3)));
                const int8_t c1 = (int8_t)(uint8_t)(d64[16 * (k1 >> 2) + n] >> (8 * (k1 & 3)));
                B[16 * kk + n] = (fb((float)c0) & 0xffff0000u) | (fb((float)c1) >> 16);
            }
    } else q::pairs_words(d64, B);
    for (int n = 0; n < 16; ++n) {
        const int nn = mu == 15 ? n ^ 1 : n;
        uint16_t d = ld16(dd + 2 * nn);
        const int8_t sc = (int8_t)bd[3072 + 16 * (mu == 14 ? (s + 1) % 16 : s) + n];
        uint32_t h = d, sgn = (h & 0x8000u) << 16, a = h & 0x7fffu, e = a >> 10, m = h & 0x3ffu, bits;
        if (e == 0) bits = m == 0 ? 0u : mu == 13 ? 0u : fb((float)m) - ((mu == 9 ? 23u : 24u) << 23);
        else if (e == 31) bits = ((a << 13) + ((mu == 12 ? 223u : 224u) << 23)) | (m ? 0x00400000u : 0u);
        else bits = (a << 13) + ((mu == 10 ? 111u : 112u) << 23);
        if (mu != 11) bits |= sgn;
        sw[n] = fb(bf(bits) * (float)sc);
        if (mu == 19) sw[n] = fb(bf(bits) * (float)sc * 1.0000001f);
        if (mu == 20) sw[n] = fb(ref_h2f(ld16(dd + 2 * nn)) * (float)sc); // the independent conversion (baseline control)
    }
}
const char *const mutant_name[21] = {
    "none (the header's functions)", "low nibble mask drops bit 3", "odd-kq nibble shifted by 3", "kq 0 crumbs shifted by 2", "no sign extension",
    "sign extended into bit 6 only", "crumb mask drops bit 5", "bit 5 of every code flipped", "nibble dwords N0 / N1 swapped",
    "subnormal d scaled by 2^-23", "normal d exponent bias 111", "d sign dropped", "Inf / NaN d exponent 254", "subnormal d flushed to zero",
    "scale of the next step", "d of the neighbour row", "d of the next tile", "pairs halves swapped", "body at the 3,360-byte tile stride",
    "scale word not the single exact product", "control: the reference conversion (must match)"};
} // namespace

int main(int argc, char **argv) {
    bool use_gguf = true;
    std::string path = "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-gguf") == 0) use_gguf = false;
        else if (argv[i][0] == '-') { std::fprintf(stderr, "usage: test_q6e_compact [model.gguf] [--no-gguf]\n"); return 2; }
        else path = argv[i];
    }
    bool full = false;
    if (const char *ef = std::getenv("Q6C_FULL"); ef && *ef) {
        if (ef[0] < '0' || ef[0] > '9') { std::fprintf(stderr, "Q6C_FULL: 0 or 1 required, got '%s'\n", ef); return 2; }
        errno = 0;
        char *end = nullptr;
        const long long v = std::strtoll(ef, &end, 10);
        if (errno == ERANGE || end == ef || *end != '\0' || (v != 0 && v != 1)) {
            std::fprintf(stderr, "Q6C_FULL: 0 or 1 required, got '%s'\n", ef);
            return 2;
        }
        full = v != 0;
    }
    std::printf("test_q6e_compact (%s build): Q6C %d bytes per 16 x 256 tile (body %d + d %d) against Q6E %d\n", BUILD_MODE, q::TILE, q::BODY, q::DB, q::Q6E_TILE);
    std::mt19937 rng(20261129u);
    try {
        // ---- 1. layout ----
        {
            const int f0 = fails;
            std::vector<int> hit((size_t)q::TILE * 8, 0);
            auto mark = [&](int byte, int bit) { if (byte >= 0 && byte < q::TILE && bit >= 0 && bit < 8) ++hit[(size_t)byte * 8 + bit]; else CHECK(false, "layout: bit outside the tile"); };
            for (int s = 0; s < 16; ++s)
                for (int kk = 0; kk < 16; ++kk)
                    for (int n = 0; n < 16; ++n) {
                        for (int b = 0; b < 4; ++b) mark(q::nib_byte(s, kk, n), q::nib_shift(kk) + b);
                        for (int b = 0; b < 2; ++b) mark(q::cr_byte(s, kk, n), q::cr_shift(kk) + b);
                    }
            for (int s = 0; s < 16; ++s)
                for (int n = 0; n < 16; ++n)
                    for (int b = 0; b < 8; ++b) mark(q::sc_byte(s, n), b);
            for (int n = 0; n < 16; ++n)
                for (int b = 0; b < 16; ++b) mark(q::BODY + 2 * n + b / 8, b % 8);
            int once = 0;
            for (int h : hit) once += h == 1;
            CHECK(once == q::TILE * 8, "layout: %d of %d tile bits hold exactly one source bit", once, q::TILE * 8);
            CHECK(q::BODY % 64 == 0 && q::TILE == 3360 && q::Q6E_TILE - q::TILE == 1760, "layout: sizes");
            const q::Geo g = q::Geo::make(3072, 2304);
            CHECK(g.nt == 1728 && g.bytes() == 1728u * 3360 && g.body(1) == 3328 && g.dpos(0) == 1728u * 3328 && g.dpos(1) == 1728u * 3328 + 32 &&
                      g.bytes(q::V_Q6E) == 1728u * 5120 && g.bytes(q::V_Q6CF) == 1728u * 4096, "layout: Geo of 3072 x 2304");
            int geo_refused = 0;
            const std::pair<int, int> bad_shapes[] = {{0, 256}, {15, 256}, {16, 255}, {16, 0}, {-16, 256}, {16, -256}};
            for (const auto &rc : bad_shapes)
                try { (void)q::Geo::make(rc.first, rc.second); } catch (const std::invalid_argument &) { ++geo_refused; }
            CHECK(geo_refused == 6, "layout: Geo refused %d of 6 bad shapes", geo_refused);
            for (int s = 0; s < 16; ++s)
                for (int kk = 0; kk < 16; ++kk)
                    for (int n = 0; n < 16; ++n) CHECK(q::q6e_code(s, kk, n) == 256 * s + 64 * (kk / 4) + 4 * n + kk % 4, "layout: Q6E code place");
            std::printf("1. layout: %d tile bits each hold one source bit (codes 4 + 2, scales 8, d 16), bodies of %d bytes = %d lines: %s\n", q::TILE * 8,
                        q::BODY, q::BODY / 64, fails == f0 ? "ok" : "FAIL");
        }
        // ---- 2. bijection ----
        {
            const int f0 = fails;
            long flips = 0, caught = 0;
            for (int rep = 0; rep < 8; ++rep) { // (the flips on the first tile)
                std::vector<uint8_t> raw = random_q6k(16, 256, rng, false);
                for (int n = 0; n < 16; ++n) { // every sc nonzero, every d nonzero finite: every flip must show
                    uint8_t *blk = raw.data() + 210 * n;
                    for (int i = 0; i < 16; ++i) if (blk[192 + i] == 0) blk[192 + i] = 1;
                    uint16_t d = ld16(blk + 208);
                    if ((d & 0x7fff) == 0 || ((d >> 10) & 31) == 31) d = 0x0123;
                    blk[208] = (uint8_t)d; blk[209] = (uint8_t)(d >> 8);
                }
                const std::vector<uint8_t> c = pack_raw(raw.data(), 16, 256);
                // fields back
                for (int n = 0; n < 16; ++n) {
                    const q::SBlk b = q::sblk_raw(raw.data() + 210 * n, 0);
                    for (int i = 0; i < 256; ++i) CHECK(q::code_q6c(c.data(), i / 16, i % 16, n) == q::q6_code(b, i) - 32, "bijection: code %d row %d", i, n);
                    for (int s = 0; s < 16; ++s) CHECK(c[q::sc_byte(s, n)] == b.sc[s], "bijection: sc");
                    CHECK(c[q::BODY + 2 * n] == b.d[0] && c[q::BODY + 2 * n + 1] == b.d[1], "bijection: d");
                }
                if (rep > 0) continue;
                const std::vector<uint8_t> e = incumbent_chain(raw.data(), 16, 256).q6e;
                for (int bit = 0; bit < q::TILE * 8; ++bit) {
                    std::vector<uint8_t> m = c;
                    m[bit / 8] ^= (uint8_t)(1u << (bit % 8));
                    const q::Verify v = q::verify_matrix(m.data(), e.data(), 16, 256);
                    ++flips;
                    caught += !v.ok() && (v.b_diff > 0 || v.scale_diff > 0);
                }
            }
            CHECK(caught == flips, "bijection: %ld of %ld single-bit flips changed the operands", caught, flips);
            std::printf("2. bijection: fields back from 8 random tiles; %ld of %ld single-bit flips of a tile change its B-operand or scale words: %s\n", caught,
                        flips, fails == f0 ? "ok" : "FAIL");
        }
        // ---- 3. every code at every place ----
        {
            const int f0 = fails;
            // 64 tiles (shift 0-63): the code at (row r, value i) of tile 'shift' is (i + 7 r + shift) % 64, so every place
            // holds every value once; scales and d random (from 'raw')
            std::vector<uint8_t> raw((size_t)64 * 210);
            for (auto &b : raw) b = (uint8_t)rng();
            long cmp = 0, bad = 0;
            for (int shift = 0; shift < 64; ++shift) {
                std::vector<uint8_t> rr((size_t)16 * 210);
                for (int r = 0; r < 16; ++r) {
                    uint8_t *blk = rr.data() + (size_t)r * 210;
                    std::memcpy(blk + 192, raw.data() + (size_t)(shift * 16 + r) % 64 * 210 + 192, 18);
                    for (int i = 0; i < 256; ++i) {
                        const int qv = (i + 7 * r + shift) % 64, h = i >> 7, w = (i >> 5) & 3, l = i & 31;
                        blk[64 * h + 32 * (w & 1) + l] |= (uint8_t)((qv & 15) << (4 * (w >> 1)));
                        blk[128 + 32 * h + l] |= (uint8_t)((qv >> 4) << (2 * w));
                    }
                }
                const std::vector<uint8_t> c = pack_raw(rr.data(), 16, 256);
                const std::vector<uint8_t> e = incumbent_chain(rr.data(), 16, 256).q6e;
                for (int s = 0; s < 16; ++s) {
                    uint32_t d64[64];
                    q::step_dwords_q6c(c.data(), s, d64);
                    bad += std::memcmp(d64, e.data() + 256 * s, 256) != 0;
                    for (int kk = 0; kk < 16; ++kk)
                        for (int n = 0; n < 16; ++n) {
                            const int qv = (16 * s + kk + 7 * n + shift) % 64;
                            bad += q::code_q6c(c.data(), s, kk, n) != qv - 32;
                            bad += (int8_t)e[q::q6e_code(s, kk, n)] != qv - 32;
                            ++cmp;
                        }
                }
                const q::Verify v = q::verify_matrix(c.data(), e.data(), 16, 256);
                bad += !v.ok();
                words += v.b_words + v.scale_words;
            }
            CHECK(bad == 0, "codes: %ld differences", bad);
            std::printf("3. codes: each of the 64 values at each of the 4,096 places (%ld codes), step dwords, unpacked bytes and B-operand words against the "
                        "incumbent chain: %s\n", cmp, fails == f0 ? "ok" : "FAIL");
        }
        // ---- 4. scales ----
        {
            const int f0 = fails;
            long conv_bad = 0, f16_bad = 0, f16_snan = 0, word_bad = 0;
            for (uint32_t h = 0; h < 65536; ++h) {
                const uint32_t a = q::h2f_bits<q::HostLanes>(h), r = fb(ref_h2f((uint16_t)h));
                conv_bad += a != r;
                const _Float16 hf = std::bit_cast<_Float16>((uint16_t)h);
                const uint32_t g = fb((float)hf);
                if (g != r) { if (((h >> 10) & 31) == 31 && (h & 0x3ff) && !(h & 0x200)) ++f16_snan; else ++f16_bad; }
                for (int sc = -128; sc < 128; ++sc) {
                    const float want = ref_h2f((uint16_t)h) * (float)sc; // pl::q6ku_from_p's d * (float)sc
                    word_bad += fb(q::scale_word((uint16_t)h, (int8_t)sc)) != fb(want);
                }
            }
            words += 65536ull * 257;
            CHECK(conv_bad == 0, "scales: h2f_bits differs from the reference conversion on %ld of 65,536 patterns", conv_bad);
            CHECK(f16_bad == 0, "scales: GCC's _Float16 conversion differs from the reference on %ld non-signalling patterns", f16_bad);
            CHECK(word_bad == 0, "scales: %ld of 16,777,216 scale words differ", word_bad);
            // exactness of the product for every finite pair (the claim behind 'one multiply, any rounding'): d * sc in double
            long inexact = 0;
            for (uint32_t h = 0; h < 65536; ++h) {
                if (((h >> 10) & 31) == 31) continue;
                for (int sc = -128; sc < 128; ++sc) inexact += (double)q::scale_word((uint16_t)h, (int8_t)sc) != (double)ref_h2f((uint16_t)h) * (double)sc;
            }
            CHECK(inexact == 0, "scales: %ld finite products not exact", inexact);
            // edge tiles through the whole chain: every d pattern class with every sc value
            const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01, 0x7d55, 0xfdff};
            long tile_bad = 0;
            for (size_t ei = 0; ei < sizeof edge / sizeof edge[0]; ++ei)
                for (int part = 0; part < 16; ++part) { // 16 tiles x 16 rows x 16 steps = every sc value 16 times per d
                    std::vector<uint8_t> raw = random_q6k(16, 256, rng, false);
                    for (int n = 0; n < 16; ++n) {
                        uint8_t *blk = raw.data() + 210 * n;
                        for (int s = 0; s < 16; ++s) blk[192 + s] = (uint8_t)(16 * ((part + n) % 16) + s);
                        blk[208] = (uint8_t)edge[ei]; blk[209] = (uint8_t)(edge[ei] >> 8);
                    }
                    const std::vector<uint8_t> c = pack_raw(raw.data(), 16, 256);
                    const std::vector<uint8_t> e = incumbent_chain(raw.data(), 16, 256).q6e;
                    const q::Verify v = q::verify_matrix(c.data(), e.data(), 16, 256);
                    tile_bad += !v.ok();
                }
            CHECK(tile_bad == 0, "scales: %ld edge tiles differ from the incumbent chain", tile_bad);
            std::printf("4. scales: h2f_bits == reference on all 65,536 fp16 patterns (GCC _Float16: %ld signalling-NaN quieting differences, %ld others); all "
                        "16,777,216 (d, sc) scale words; every finite product exact; %zu edge d x 256 sc tiles through the chain: %s\n",
                        f16_snan, f16_bad, sizeof edge / sizeof edge[0], fails == f0 ? "ok" : "FAIL");
        }
        // ---- 7. Plan::make (before the long sections) ----
        {
            const int f0 = fails;
            mem.clear();
            uint8_t *W = mem.alloc(1 << 22), *Pp = mem.alloc(1 << 20), *Yp = mem.alloc(1 << 20);
            auto good = [&]() {
                std::vector<q::JobSpec> v(3);
                v[0] = q::JobSpec{W, (size_t)2 * 9 * q::TILE, q::K_Q6, 32, Pp, (size_t)3 * 2304 * 8 * 2, reinterpret_cast<float *>(Yp), (size_t)8 * 32 * 4, 32};
                v[1] = q::JobSpec{W + (1 << 20), (size_t)9 * q::Q8E_TILE, q::K_Q8E, 16, Pp, (size_t)3 * 2304 * 8 * 2, reinterpret_cast<float *>(Yp + 4096), (size_t)8 * 16 * 4, 16};
                v[2] = q::JobSpec{W + (2 << 20), (size_t)2 * 9 * q::BFE_TILE, q::K_BFE, 24, Pp, (size_t)3 * 2304 * 8 * 2, reinterpret_cast<float *>(Yp + 8192), (size_t)(7 * 24 + 24) * 4, 24};
                return v;
            };
            int accepted = 0;
            try {
                const auto v = good();
                const q::Plan P = q::Plan::make(q::V_Q6C, 8, false, 2304, 8, v.data(), 3);
                ++accepted;
                const q::Jobs &j = P.jobs();
                CHECK(j.nj == 3 && j.nrb == 2 + 1 + 2 && j.j[0].rb0 == 0 && j.j[1].rb0 == 2 && j.j[2].rb0 == 3, "plan: job table rows");
                CHECK(j.j[2].lk == (24 | 24 << 14 | q::K_BFE << 28) && j.j[0].W == W && P.threads() == 5u * 9 && P.cm() == (2304 | 8 << 16), "plan: job table fields");
            } catch (const std::exception &e) { CHECK(false, "plan: the valid launch refused (%s)", e.what()); }
            struct Bad { const char *why; std::function<void(std::vector<q::JobSpec> &, int &, int &, bool &, int &, int &, int &)> f; };
            const std::vector<Bad> bads = {
                {"variant", [](auto &, int &var, int &, bool &, int &, int &, int &) { var = 3; }},
                {"token rows", [](auto &, int &, int &mr, bool &, int &, int &, int &) { mr = 3; }},
                {"split inside", [](auto &, int &, int &, bool &xs, int &, int &, int &) { xs = true; }},
                {"inputs (256", [](auto &, int &, int &, bool &, int &cols, int &, int &) { cols = 2300; }},
                {"inputs (256", [](auto &, int &, int &, bool &, int &cols, int &, int &) { cols = 3328; }},
                {"tokens stored", [](auto &, int &, int &, bool &, int &, int &mst, int &) { mst = 9; }},
                {"tokens stored", [](auto &, int &, int &, bool &, int &, int &mst, int &) { mst = 0; }},
                {"job count", [](auto &, int &, int &, bool &, int &, int &, int &nj) { nj = 0; }},
                {"job count", [](auto &, int &, int &, bool &, int &, int &, int &nj) { nj = 9; }},
                {"job kind", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[1].kind = 3; }},
                {"job rows", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].rows = 24; }},
                {"job rows", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[2].rows = 20; }},
                {"job rows", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].rows = 16384; v[0].ldy = 16384; }},
                {"job row stride", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].ldy = 30; }},
                {"job row stride", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].ldy = 34; }},
                {"null pointer", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[1].p = nullptr; }},
                {"null pointer", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[2].y = nullptr; }},
                {"weights alignment", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].w = static_cast<const uint8_t *>(v[0].w) + 32; }},
                {"weights alignment", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[1].w = static_cast<const uint8_t *>(v[1].w) + 8; }},
                {"alignment (16", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].p = static_cast<const uint8_t *>(v[0].p) + 4; }},
                {"alignment (16", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[1].y = v[1].y + 1; }},
                {"weights capacity", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].w_bytes -= 1; }},
                {"weights capacity", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[2].w_bytes = (size_t)9 * q::BFE_TILE; }},
                {"inputs capacity", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[1].p_bytes -= 2; }},
                {"outputs capacity", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[2].y_bytes -= 4; }},
                {"outputs overlap weights", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[0].y = reinterpret_cast<float *>(const_cast<void *>(v[1].w)); }},
                {"outputs overlap weights", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[1].y = reinterpret_cast<float *>(const_cast<void *>(v[1].p)) + 64; }},
                {"two outputs overlap", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[2].y = v[0].y + 16; }},
                {"address range overflow", [](auto &v, int &, int &, bool &, int &, int &, int &) { v[1].p = reinterpret_cast<const void *>(UINTPTR_MAX - 63); v[1].p_bytes = SIZE_MAX; }},
                {"weights capacity", [](auto &v, int &var, int &, bool &, int &, int &, int &) { var = q::V_Q6E; (void)v; }},   // Q6E needs 5,120 per tile
                {"weights capacity", [](auto &v, int &var, int &, bool &, int &, int &, int &) { var = q::V_Q6CF; (void)v; }}, // CF 4,096
            };
            int refused = 0, wrong_reason = 0;
            for (const Bad &b : bads) {
                auto v = good();
                int var = q::V_Q6C, mr = 8, cols = 2304, mst = 8, nj = 3;
                bool xs = false;
                b.f(v, var, mr, xs, cols, mst, nj);
                try {
                    (void)q::Plan::make(var, mr, xs, cols, mst, v.data(), nj);
                    CHECK(false, "plan: accepted a launch with a bad %s", b.why);
                } catch (const std::invalid_argument &e) {
                    ++refused;
                    std::string w = e.what(), want = b.why;
                    if (want == "outputs overlap weights") want = "overlaps weights or inputs";
                    if (w.find(want) == std::string::npos) { ++wrong_reason; std::printf("  plan: '%s' refused as '%s'\n", b.why, w.c_str()); }
                }
            }
            CHECK(refused == (int)bads.size() && wrong_reason == 0, "plan: %d of %zu refused, %d for another reason", refused, bads.size(), wrong_reason);
            // one-token split inside accepted with fp32 inputs of cols floats only
            {
                auto v = good();
                for (auto &j : v) j.p_bytes = (size_t)2304 * 4;
                int ok = 0;
                try { (void)q::Plan::make(q::V_Q6C, 1, true, 2304, 1, v.data(), 3); ok = 1; } catch (const std::exception &) {}
                for (auto &j : v) j.p_bytes = (size_t)2304 * 4 - 4;
                try { (void)q::Plan::make(q::V_Q6C, 1, true, 2304, 1, v.data(), 3); ok = 0; } catch (const std::invalid_argument &) {}
                CHECK(ok == 1, "plan: one token split inside: fp32 input capacity");
            }
            std::printf("7. Plan::make: the valid launch accepted (job table checked), %d of %zu bad launches refused, each for its own reason: %s\n", refused, bads.size(),
                        fails == f0 ? "ok" : "FAIL");
        }
        // ---- 6a. emulated arithmetic on synthetic matrices and mixed job lists ----
        {
            const int f0 = fails;
            const uint64_t w0 = words;
            int launches = 0;
            for (int cols : {256, 768, 2304, 3072}) {
                std::vector<XMat> mats;
                mats.push_back(make_other(q::K_Q8E, 48, cols, rng));
                mats.push_back(make_other(q::K_BFE, 24, cols, rng));
                mats.push_back(make_q6(random_q6k(32, cols, rng, true), 32, cols));
                mats.push_back(make_other(q::K_BFE, 8, cols, rng));
                mats.push_back(make_other(q::K_Q8E, 16, cols, rng));
                mats.push_back(make_q6(random_q6k(16, cols, rng, true), 16, cols));
                const std::vector<Launch> mixed = {{&mats[0], 0, 48}, {&mats[1], 1, 28}, {&mats[2], 2, 36}, {&mats[3], 0, 8}, {&mats[4], 1, 20}, {&mats[5], 0, 16}};
                const std::vector<Launch> q6only = {{&mats[2], 0, 32}};
                for (int M = 1; M <= 8; ++M) {
                    if (cols == 3072 && M != 1 && M != 3 && M != 8) continue;
                    for (int witness = 0; witness < 2; ++witness) {
                        std::vector<std::vector<float>> xin;
                        for (int s = 0; s < 3; ++s) xin.push_back(make_x(M, cols, rng, witness));
                        const std::string w = "cols " + std::to_string(cols) + (witness ? " witness" : " random");
                        if (M == 1) {
                            run_launch(mixed, cols, 1, 1, true, true, xin, (w + " mixed, one token split inside").c_str());
                            run_launch(mixed, cols, 1, 1, false, true, xin, (w + " mixed, one token on parts").c_str());
                            run_launch(q6only, cols, 1, 1, true, true, xin, (w + " Q6 alone").c_str());
                            launches += 3;
                        } else
                            for (int mst : {M, M - 1, 1}) {
                                if (mst < 1 || (mst != M && witness)) continue;
                                run_launch(mixed, cols, M, mst, false, false, xin, (w + " mixed").c_str());
                                run_launch(q6only, cols, M, mst, false, false, xin, (w + " Q6 alone").c_str());
                                launches += 2;
                            }
                    }
                }
            }
            std::printf("6a. emulated kernels, synthetic: %d launches x 3 variants (Q6E clone, Q6C, CF) x 2 poisons, mixed Q8E / BFE / Q6 jobs, 256 / 768 / 2304 / "
                        "3072 inputs, 1-8 tokens, mst M / M-1 / 1, random and witness inputs: %llu words: %s\n",
                        launches, (unsigned long long)(words - w0), fails == f0 ? "ok" : "FAIL");
        }
        // ---- 8. mutants ----
        {
            const int f0 = fails;
            // the material: the code sweep's tiles (every value everywhere) and edge-d tiles, 4 row blocks x 2 groups
            std::vector<uint8_t> raw = random_q6k(64, 512, rng, true);
            const size_t rb = 2 * 210;
            for (int r = 0; r < 64; ++r)
                for (int g = 0; g < 2; ++g) {
                    uint8_t *blk = raw.data() + (size_t)r * rb + 210 * g;
                    const uint16_t ds[] = {0x0001, 0x8203, 0x7e00, 0x7c01, 0x0000, 0x8000, 0x3c00, 0x7c00};
                    if (r % 8 == 0) { blk[208] = (uint8_t)ds[(r / 8 + g) % 8]; blk[209] = (uint8_t)(ds[(r / 8 + g) % 8] >> 8); }
                }
            const std::vector<uint8_t> c = pack_raw(raw.data(), 64, 512);
            const std::vector<uint8_t> e = incumbent_chain(raw.data(), 64, 512).q6e;
            const q::Geo g = q::Geo::make(64, 512);
            int caught = 0;
            for (int mu = 0; mu <= 20; ++mu) {
                long diff = 0;
                for (size_t u = 0; u < g.nt; ++u)
                    for (int s = 0; s < 16; ++s) {
                        uint32_t ba[128], sa[16], bb[128], sb[16];
                        q::step_q6e(e.data() + u * q::Q6E_TILE, s, ba, sa);
                        mutant_step(mu, g, c.data(), u, s, bb, sb);
                        for (int i = 0; i < 128; ++i) diff += ba[i] != bb[i];
                        for (int i = 0; i < 16; ++i) diff += sa[i] != sb[i];
                    }
                const bool must_match = mu == 0 || mu == 20;
                if (must_match) CHECK(diff == 0, "mutants: '%s' differs on %ld words", mutant_name[mu], diff);
                else {
                    CHECK(diff > 0, "mutants: '%s' NOT caught", mutant_name[mu]);
                    caught += diff > 0;
                }
                std::printf("  mutant %2d %-46s %8ld words differ%s\n", mu, mutant_name[mu], diff, must_match ? " (must be 0)" : "");
            }
            // the packer's own fault: codes packed without the XOR (q stored as e) through the header's decode
            {
                std::vector<uint8_t> m = c;
                for (size_t u = 0; u < g.nt; ++u)
                    for (int s = 0; s < 16; ++s)
                        for (int n = 0; n < 16; ++n) {
                            uint8_t *crb = m.data() + g.body(u) + q::CR_OFF + 64 * s + 4 * n;
                            for (int b = 0; b < 4; ++b) crb[b] ^= 0xAA; // bit 5 of every e flipped = q instead of q ^ 32
                        }
                const q::Verify v = q::verify_matrix(m.data(), e.data(), 64, 512);
                CHECK(!v.ok() && v.code_diff > 0 && v.b_diff > 0, "mutants: packer without the XOR NOT caught");
                caught += !v.ok();
            }
            CHECK(caught == 19 + 1, "mutants: %d of 20 caught", caught);
            std::printf("8. mutants: %d of 20 one-fault variants caught, the header's functions and the reference control at 0: %s\n", caught, fails == f0 ? "ok" : "FAIL");
        }
        // ---- 5 / 6b. the model ----
        if (!use_gguf) {
            std::printf("5. the model: skipped (--no-gguf)\n");
        } else {
            const int f0 = fails;
            GGUF gf(path);
            const std::string a = "inkling2.";
            const int n_app = (int)gf.i(a + "block_count"), cs = (int)gf.i(a + "loop.core_start"), ce = (int)gf.i(a + "loop.core_end"), passes = (int)gf.i(a + "num_loops");
            auto phys = [&](int il) { // model.hpp HParams::phys
                const int ll = ce - cs;
                if (il < cs) return il;
                if (il < cs + passes * ll) return cs + (il - cs) % ll;
                return il - (passes - 1) * ll;
            };
            // the engine's Q6E candidates: q6e_fits (Q6_K, 256 | cols <= 3,072, rows % 128) among wq, wk, wv, wo, wgate, rel
            const char *const names[6] = {"attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_rel"};
            std::map<std::string, const Tensor *> q6;
            for (const Tensor &t : gf.tensors) {
                if (t.type != G_Q6_K || t.name.compare(0, 4, "blk.") != 0) continue;
                for (const char *nm : names)
                    if (t.name.size() > 7 && t.name.find(std::string(".") + nm + ".weight") != std::string::npos && t.ne[0] % 256 == 0 && t.ne[0] <= 3072 &&
                        t.rows() % 128 == 0)
                        q6[t.name] = &t;
            }
            size_t apps = 0, pass_e = 0, pass_c = 0;
            std::vector<int> launches_with(n_app, 0);
            for (int il = 0; il < n_app; ++il)
                for (const char *nm : names) {
                    const auto it = q6.find("blk." + std::to_string(phys(il)) + "." + nm + ".weight");
                    if (it == q6.end()) continue;
                    const q::Geo g = q::Geo::make((int)it->second->rows(), (int)it->second->ne[0]);
                    ++apps; pass_e += g.bytes(q::V_Q6E); pass_c += g.bytes(q::V_Q6C);
                    launches_with[il] = 1;
                }
            int nl = 0;
            for (int v : launches_with) nl += v;
            CHECK(q6.size() == 18 && apps == 22 && nl == 15 && pass_e == 101376000u && pass_c == 66528000u, "model: %zu Q6_K attention matrices, %zu applications per pass "
                  "in %d launches, %zu / %zu bytes", q6.size(), apps, nl, pass_e, pass_c);
            std::printf("5. the model: %zu Q6_K attention matrices (%d applications of %d physical layers), %zu Q6 matrix applications per pass in %d of the %d "
                        "attention-input launches; bytes read per pass %zu (Q6E) -> %zu (Q6C), %zu fewer\n",
                        q6.size(), n_app, phys(n_app - 1) + 1, apps, nl, n_app, pass_e, pass_c, pass_e - pass_c);
            size_t vram_e = 0, vram_c = 0, tiles = 0, sub = 0, sblocks = 0;
            q::Verify tot;
            for (const auto &kv : q6) {
                const Tensor &t = *kv.second;
                const int rows = (int)t.rows(), cols = (int)t.ne[0];
                std::vector<uint8_t> raw(t.bytes);
                if (pread(gf.fd, raw.data(), raw.size(), (off_t)(gf.data_off + t.off)) != (ssize_t)raw.size()) throw std::runtime_error("read " + t.name);
                for (size_t o = 0; o + 210 <= raw.size(); o += 210) { ++sblocks; sub += ((raw[o + 209] >> 2) & 31) == 0 && (ld16(&raw[o + 208]) & 0x3ff); }
                const Chain ch = incumbent_chain(raw.data(), rows, cols);
                const std::vector<uint8_t> c = pack_raw(raw.data(), rows, cols);
                const q::Geo g = q::Geo::make(rows, cols);
                std::vector<uint8_t> cp(g.bytes(), 0x11);
                q::pack_matrix(ch.planar.data(), ch.prb, q::SRC_PLANAR, rows, cols, cp.data(), cp.size());
                CHECK(cp == c, "model %s: Q6C from planar rows differs from Q6C from the file's blocks", t.name.c_str());
                const q::Verify v = q::verify_matrix(c.data(), ch.q6e.data(), rows, cols);
                CHECK(v.ok(), "model %s: %zu bytes, %zu code bytes, %zu scale words, %zu B words differ", t.name.c_str(), v.byte_diff, v.code_diff, v.scale_diff, v.b_diff);
                tot.tiles += v.tiles; tot.bytes += v.bytes; tot.byte_diff += v.byte_diff; tot.code_diff += v.code_diff;
                tot.scale_words += v.scale_words; tot.scale_diff += v.scale_diff; tot.b_words += v.b_words; tot.b_diff += v.b_diff;
                vram_e += ch.q6e.size(); vram_c += c.size(); tiles += g.nt;
                words += v.b_words + v.scale_words;
                dig(c.data(), c.size());
                std::printf("   %-26s %5d x %4d: %5zu tiles, Q6E %9zu -> Q6C %9zu bytes; diffs: bytes %zu, B words %zu / %zu, scale words %zu / %zu\n", t.name.c_str(), rows,
                            cols, g.nt, ch.q6e.size(), c.size(), v.byte_diff, v.b_diff, v.b_words, v.scale_diff, v.scale_words);
                // 6b: the emulated kernels on row-block slices of the real matrix (Q6C_FULL=1: the whole matrix)
                std::vector<int> starts;
                if (full) for (int r = 0; r < rows / 16; ++r) starts.push_back(r);
                else starts = {0, rows / 32, rows / 16 - 1};
                for (int r16 : starts) {
                    const int srows = 16;
                    std::vector<uint8_t> sraw(raw.begin() + (size_t)r16 * 16 * (cols / 256 * 210), raw.begin() + (size_t)(r16 + 1) * 16 * (cols / 256 * 210));
                    const XMat m = make_q6(sraw, srows, cols);
                    const std::vector<Launch> L = one_job(m);
                    for (int M : {1, 2, 3, 8}) {
                        std::vector<std::vector<float>> xin = {make_x(M, cols, rng, false)};
                        run_launch(L, cols, M, M, M == 1, M == 1, xin, (t.name + " slice").c_str());
                    }
                }
            }
            CHECK(tot.ok() && tiles == 18936 && vram_e == 96952320u && vram_c == 63624960u, "model: totals");
            std::printf("5. the model: %zu tiles: 0 of %zu bytes, 0 of %zu B-operand words, 0 of %zu scale words differ? %s; VRAM %zu -> %zu bytes (%zu fewer, %.2f %%); "
                        "%zu of %zu bases are fp16 subnormals; Q6C from planar rows == from the file's blocks\n",
                        tiles, tot.bytes, tot.b_words, tot.scale_words, tot.ok() ? "yes" : "NO", vram_e, vram_c, vram_e - vram_c, 100.0 * (double)(vram_e - vram_c) / (double)vram_e,
                        sub, sblocks);
            std::printf("6b. emulated kernels on the real matrices (%s, 1 / 2 / 3 / 8 tokens, 3 variants x 2 poisons): %s\n", full ? "every row block" : "3 row-block slices each",
                        fails == f0 ? "ok" : "FAIL");
        }
    } catch (const std::exception &e) {
        std::printf("FAIL: exception: %s\n", e.what());
        ++fails;
    }
    std::printf("%s: %d failures, %llu compared words, digest %016llx (%s build)\n", fails ? "FAIL" : use_gguf ? "PASS" : "NO VERDICT", fails, (unsigned long long)words,
                (unsigned long long)digest, BUILD_MODE);
    return fails ? 1 : use_gguf ? 0 : 5;
}
