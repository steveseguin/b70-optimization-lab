// test_s3p_scale4.cpp: Host ASan/UBSan test of src/xmx_small3_scale4.hpp (Round 18 Rank #2, ink::s3s4).
// Tests:
//  0. Macro hygiene + build-mode canary (FMA vs -DINK_NO_FMA).
//  1. Exact SCALE4 decode & byte selection across every K step 0..143 (gate|up, 9 x 16) and 0..71 (down, 4 x 16 +
//     tail segment 4 of 8 steps), plus general step counts (4, 8, 12, 16, 20, 24, 28, 32) across all 16 lanes,
//     against incumbent s3p / xm::fetch16t byte reads, AND direct seg_body fetch-index assertions inside HostS3S4
//     on exact-sized 2-block buffers (catching any extra discarded lookahead or OOB read directly inside seg_body).
//  2. Full-grid host emulation of s3s4::run_sg vs incumbent s3p::run_sg AND independent xm::XSmall3 reference on
//     gate|up (MODE=0) and down (MODE=1), MMAX=8 (cnt 1..8) and MMAX=1, one=false/true, tiles > ntiles, poisoned S,
//     exact written word counts, and cross-build FMA == -DINK_NO_FMA DIGEST.
//  3. Exhaustive Plan::make validation + validate_tile_metadata boundary tests (valid/empty/ABR=0/MMAX=1, shapes,
//     nulls, capacities, alignment, overflow, wrap, overlaps, and untrusted tile metadata boundaries incl.
//     tile_exp == n_expert and padded-row cnt=5 -> width=8 overflows).
//  4. Negative mutation tests: all 12 mutants (seg_body MUT 1..8 incl. SCALE4-specific mutants on full and tail
//     segments, A-load AMUT 1..2, decoder DecPP MUT 4 & 8) killed on BOTH MODE=0 and MODE=1.
//
// Build & run (both FMA and -DINK_NO_FMA):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_s3p_scale4.cpp -o /tmp/test_s3p_scale4_fma && /tmp/test_s3p_scale4_fma
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -DINK_NO_FMA -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_s3p_scale4.cpp -o /tmp/test_s3p_scale4_nofma && /tmp/test_s3p_scale4_nofma

#define INK_S3S4_HOST_ONLY 1
#ifdef INK_NVFP4_DEC_HOST_ONLY
#error "INK_NVFP4_DEC_HOST_ONLY should not be defined prior to xmx_small3_scale4.hpp"
#endif
#include "../src/xmx_small3_scale4.hpp"
#ifdef INK_NVFP4_DEC_HOST_ONLY
#error "xmx_small3_scale4.hpp leaked INK_NVFP4_DEC_HOST_ONLY"
#endif
#ifdef INK_S3S4_OWNED_NVD_HOST_ONLY
#error "xmx_small3_scale4.hpp leaked INK_S3S4_OWNED_NVD_HOST_ONLY"
#endif

#define INK_SMALL3_PPAIR_HOST_ONLY 1
#define INK_DOWN_TAIL_HOST_ONLY 1
#include "../src/xmx_small3_ppair.hpp"
#include "../src/xmx_moe_down_tail.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace ink;
using H = nvd::HostOps;

namespace {

int fails = 0;
long checks = 0;
long dpas_calls = 0;
uint64_t digest_all = 0xCBF29CE484222325ull;
constexpr uint32_t POISON = 0xA5A5A5A5u;

#define CHECK(c, ...)                                                                                                      \
    do {                                                                                                                   \
        ++checks;                                                                                                          \
        if (!(c)) {                                                                                                        \
            if (++fails <= 40) {                                                                                           \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                           \
                std::printf(__VA_ARGS__);                                                                                  \
                std::puts("");                                                                                             \
            }                                                                                                              \
        }                                                                                                                  \
    } while (0)

uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }
float f32(uint32_t u) { return std::bit_cast<float>(u); }
float bf2f(uint16_t h) { return f32(static_cast<uint32_t>(h) << 16); }
void fnv(uint64_t &h, uint32_t w) {
    for (int i = 0; i < 4; ++i) {
        h ^= (w >> (8 * i)) & 0xFFu;
        h *= 0x100000001B3ull;
    }
}

// ---- Incumbent xm::fetch16t host transcription ----
struct HRaw {
    uint64_t cw;
    uint32_t sc;
};

HRaw h_fetch16t(const uint8_t *wb, int k, int ln) {
    const int s = k & (s3p::TP - 1);
    const uint8_t *pb = wb + static_cast<size_t>(k - s) * s3p::TB;
    uint64_t cw = 0;
    std::memcpy(&cw, pb + 128 * s + 8 * ln, 8);
    return HRaw{cw, pb[512 + 4 * ln + s]};
}

// ---- Order-sensitive DPAS model (exact bf16*bf16 products accumulated in k order in FP32) ----
float dpas_model(float acc, const uint16_t *a, const uint16_t *b) {
    float s = acc;
    for (int k = 0; k < 16; ++k) {
        const float p = bf2f(a[k]) * bf2f(b[k]);
        s = s + p;
    }
    return s;
}

// ---- HostSG for candidate s3s4 with direct seg_body fetch-index & call-count assertions ----
template <class Dec, int AMUT = 0>
struct HostS3S4 {
    int cols = 0, ncol = 0;
    bool strict_bounds = false;
    int seg_k0 = 0, seg_ns = 0, total_steps = 0;
    mutable long code_reads = 0;
    mutable long scale4_reads = 0;
    mutable std::vector<int> *code_ks = nullptr;
    mutable std::vector<int> *scale4_ks = nullptr;

    struct Code { uint64_t l[16]; };
    struct Scale4 { uint32_t l[16]; };
    template <int M> struct A { uint16_t v[16][M]; };
    struct B { uint32_t w[16][8]; };
    template <int M> struct C { float v[16][M]; };

    Code fetch_code(const uint8_t *w, int k) const {
        if (strict_bounds) {
            CHECK(k >= seg_k0 && k < seg_k0 + seg_ns && k < total_steps,
                  "seg_body fetch_code OOB: k=%d not in [%d, %d) (steps=%d)", k, seg_k0, seg_k0 + seg_ns, total_steps);
        }
        if (code_ks) code_ks->push_back(k);
        Code c{};
        for (int n = 0; n < 16; ++n) c.l[n] = s3s4::fetch_code1(w, k, n);
        ++code_reads;
        return c;
    }
    Scale4 fetch_scale4(const uint8_t *w, int k) const {
        if (strict_bounds) {
            CHECK(k >= seg_k0 && k < seg_k0 + seg_ns && k < total_steps && (k & 3) == 0,
                  "seg_body fetch_scale4 OOB/unaligned: k=%d not in [%d, %d) (steps=%d)",
                  k, seg_k0, seg_k0 + seg_ns, total_steps);
        }
        if (scale4_ks) scale4_ks->push_back(k);
        Scale4 s{};
        for (int n = 0; n < 16; ++n) s.l[n] = s3s4::fetch_scale4(w, k, n);
        ++scale4_reads;
        return s;
    }
    B bop(const Code &c, const Scale4 &s4, int k) const {
        B b{};
        for (int n = 0; n < 16; ++n) {
            const uint32_t sc = s3s4::scale4_byte(s4.l[n], k);
            Dec::words(c.l[n], sc, b.w[n]);
        }
        return b;
    }
    template <int M> A<M> load_a(const uint16_t *p) const {
        A<M> a{};
        for (int r = 0; r < M; ++r) {
            const uint16_t *row = p + static_cast<size_t>(r) * static_cast<size_t>(cols);
            if constexpr (AMUT == 1) row = p + static_cast<size_t>(r) * 16u;
            if constexpr (AMUT == 2) row = p + static_cast<size_t>(M - 1 - r) * static_cast<size_t>(cols);
            for (int k = 0; k < 16; ++k) a.v[k][r] = row[k];
        }
        return a;
    }
    template <int M> C<M> dpas(const A<M> &a, const B &b, const C<M> &c) const {
        C<M> o{};
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) {
                uint16_t ar[16], bc[16];
                for (int k = 0; k < 16; ++k) {
                    ar[k] = a.v[k][m];
                    bc[k] = static_cast<uint16_t>(b.w[n][k >> 1] >> (16 * (k & 1)));
                }
                o.v[n][m] = dpas_model(c.v[n][m], ar, bc);
            }
        ++dpas_calls;
        return o;
    }
    template <int M> static C<M> zero() {
        C<M> c{};
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) c.v[n][m] = 0.0f;
        return c;
    }
    template <int M> static C<M> add(const C<M> &u, const C<M> &v) {
        C<M> o{};
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) o.v[n][m] = u.v[n][m] + v.v[n][m];
        return o;
    }
    template <int M> void store(float *so, const C<M> &c) const {
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < 16; ++n) so[s3s4::s_off(m, ncol, n)] = c.v[n][m];
    }
};

// ---- HostSG for incumbent s3p::run_sg ----
struct HostS3P {
    int cols, ncol;
    struct Raw { HRaw l[16]; };
    template <int M> struct A { uint16_t v[16][M]; };
    struct B { uint32_t w[16][8]; };
    template <int M> struct C { float v[16][M]; };

    template <int PF> void fetch(const uint8_t *w, int k, Raw *r) const {
        for (int i = 0; i < PF; ++i)
            for (int n = 0; n < 16; ++n) r[i].l[n] = h_fetch16t(w, k + i, n);
    }
    B bop(const Raw &r) const {
        B b{};
        for (int n = 0; n < 16; ++n) nvd::DecPP<H>::words(r.l[n].cw, r.l[n].sc, b.w[n]);
        return b;
    }
    template <int M> A<M> load_a(const uint16_t *p) const {
        A<M> a{};
        for (int r = 0; r < M; ++r) {
            const uint16_t *row = p + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (int k = 0; k < 16; ++k) a.v[k][r] = row[k];
        }
        return a;
    }
    template <int M> C<M> dpas(const A<M> &a, const B &b, const C<M> &c) const {
        C<M> o{};
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) {
                uint16_t ar[16], bc[16];
                for (int k = 0; k < 16; ++k) {
                    ar[k] = a.v[k][m];
                    bc[k] = static_cast<uint16_t>(b.w[n][k >> 1] >> (16 * (k & 1)));
                }
                o.v[n][m] = dpas_model(c.v[n][m], ar, bc);
            }
        return o;
    }
    template <int M> static C<M> zero() {
        C<M> c{};
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) c.v[n][m] = 0.0f;
        return c;
    }
    template <int M> static C<M> add(const C<M> &u, const C<M> &v) {
        C<M> o{};
        for (int n = 0; n < 16; ++n)
            for (int m = 0; m < M; ++m) o.v[n][m] = u.v[n][m] + v.v[n][m];
        return o;
    }
    template <int M> void store(float *so, const C<M> &c) const {
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < 16; ++n) so[s3p::s_off(m, ncol, n)] = c.v[n][m];
    }
};

// ---- Independent reference transcription of xm::XSmall3 (DecInc + fetch16t) ----
template <int MMAX, int MODE, int SR>
void ref_sg(const s3s4::Job &J, int t, int gi, int sgi) {
    if (t >= J.ntiles[0]) return;
    const int steps = J.cols / 16, nseg = (steps + 15) / 16;
    const int seg = gi % nseg, rbk = (gi / nseg) * SR + sgi;
    const int k0 = seg * 16, ns = std::min(16, steps - k0), cnt = J.tile_n[t];
    auto blkof = [&](int rb, int j) { return MODE == 1 ? rb * 2 + j : j * (J.nff / 16) + rb; };
    auto colof = [&](int rb, int j) { return MODE == 1 ? rb * 32 + j * 16 : j * J.nff + rb * 16; };
    const uint8_t *We = J.W + static_cast<size_t>(J.tile_exp[t]) * J.estride;
    const uint8_t *w0 = We + static_cast<size_t>(blkof(rbk, 0)) * static_cast<size_t>(steps) * 144u;
    const uint8_t *w1 = We + static_cast<size_t>(blkof(rbk, 1)) * static_cast<size_t>(steps) * 144u;
    const size_t row0 = J.one ? 0u : static_cast<size_t>(J.tile_s0[t]);
    float *sb = J.S + (static_cast<size_t>(t) * static_cast<size_t>(nseg) + static_cast<size_t>(seg)) *
                          static_cast<size_t>(MMAX) * static_cast<size_t>(J.ncol);
    float *so = sb + colof(rbk, 0), *so1 = sb + colof(rbk, 1);
    const int M = MMAX == 1 ? 1 : (cnt <= 1 ? 1 : cnt <= 2 ? 2 : cnt <= 4 ? 4 : 8);

    float c1[2][8][16] = {}, c23[2][8][16] = {};
    const uint16_t *pa = J.P + row0 * static_cast<size_t>(J.cols) + static_cast<size_t>(k0) * 16u;
    for (int b = 0; b < ns; ++b) {
        uint16_t B0[16][16], B1[16][16];
        for (int n = 0; n < 16; ++n) {
            const HRaw r0 = h_fetch16t(w0, k0 + b, n), r1 = h_fetch16t(w1, k0 + b, n);
            float v0[16], v1[16];
            nvd::DecInc<H>::vals(r0.cw, r0.sc, v0);
            nvd::DecInc<H>::vals(r1.cw, r1.sc, v1);
            for (int e = 0; e < 16; ++e) {
                B0[e][n] = static_cast<uint16_t>(fbits(v0[e]) >> 16);
                B1[e][n] = static_cast<uint16_t>(fbits(v1[e]) >> 16);
            }
        }
        uint16_t X[3][8][16];
        for (int p = 0; p < 3; ++p)
            for (int r = 0; r < M; ++r)
                for (int k = 0; k < 16; ++k)
                    X[p][r][k] = pa[static_cast<size_t>(p) * J.pp + static_cast<size_t>(b) * 16u +
                                    static_cast<size_t>(r) * static_cast<size_t>(J.cols) + static_cast<size_t>(k)];
        auto mad = [&](float (*c)[16], const uint16_t (*a)[16], const uint16_t (*bm)[16]) {
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < 16; ++n) {
                    uint16_t bc[16];
                    for (int k = 0; k < 16; ++k) bc[k] = bm[k][n];
                    c[m][n] = dpas_model(c[m][n], a[m], bc);
                }
        };
        mad(c1[0], X[0], B0);
        mad(c23[0], X[1], B0);
        mad(c23[0], X[2], B0);
        mad(c1[1], X[0], B1);
        mad(c23[1], X[1], B1);
        mad(c23[1], X[2], B1);
    }
    for (int j = 0; j < 2; ++j) {
        float *o = j ? so1 : so;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < 16; ++n)
                o[static_cast<size_t>(m) * static_cast<size_t>(J.ncol) + static_cast<size_t>(n)] = c1[j][m][n] + c23[j][m][n];
    }
}

std::vector<uint8_t> make_weights(int ne, int rows, int cols, uint64_t seed) {
    const int steps = cols / 16, nblk = rows / 16;
    std::vector<uint8_t> w(static_cast<size_t>(ne) * static_cast<size_t>(nblk) * static_cast<size_t>(steps) * s3s4::TB);
    std::mt19937_64 rng(seed);
    for (auto &b : w) b = static_cast<uint8_t>(rng());
    static const uint8_t special[] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x38, 0x7E, 0x7F, 0x80, 0xFE, 0xFF};
    for (size_t pass = 0; pass < w.size() / static_cast<size_t>(s3s4::TPB); ++pass) {
        uint8_t *sc = w.data() + pass * static_cast<size_t>(s3s4::TPB) + 512;
        for (int i = 0; i < 64; ++i) {
            if (rng() % 3 == 0) sc[i] = special[rng() % sizeof(special)];
        }
    }
    return w;
}

std::vector<uint16_t> make_parts(size_t pp, uint64_t seed) {
    std::vector<uint16_t> P(3 * pp);
    std::mt19937_64 rng(seed);
    for (int p = 0; p < 3; ++p)
        for (size_t i = 0; i < pp; ++i) {
            const uint64_t r = rng();
            uint16_t h = 0;
            if (r % 16 == 0) h = (r & 0x100) ? 0x8000u : 0x0000u;
            else {
                const uint32_t e = 120u + static_cast<uint32_t>((r >> 8) % 15) - 8u * static_cast<uint32_t>(p);
                const uint32_t m = static_cast<uint32_t>((r >> 16) & 0x7Fu);
                const uint32_t s = static_cast<uint32_t>((r >> 24) & 1u);
                h = static_cast<uint16_t>((s << 15) | (e << 7) | m);
            }
            P[static_cast<size_t>(p) * pp + i] = h;
        }
    return P;
}

// ---- Section 1: Exact SCALE4 byte selection, direct seg_body fetch-index trace, and FP32/BF16 operands ----
void test_scale4_exact() {
    long total_steps_checked = 0;
    long total_operands_checked = 0;

    // Exact block-sized allocations so ASan traps any 1-byte OOB read immediately, BOTH in direct helper
    // verification AND directly inside s3s4::seg_body via HostS3S4 strict_bounds!
    for (int steps : {4, 8, 12, 16, 20, 24, 28, 32, 72, 144}) {
        const int cols = steps * 16;
        const int nseg = (steps + s3s4::SEG - 1) / s3s4::SEG;
        std::vector<uint8_t> wb0(static_cast<size_t>(steps) * s3s4::TB);
        std::vector<uint8_t> wb1(static_cast<size_t>(steps) * s3s4::TB);
        std::mt19937_64 rng(0x5C41E400ull + static_cast<uint64_t>(steps));
        for (auto &b : wb0) b = static_cast<uint8_t>(rng());
        for (auto &b : wb1) b = static_cast<uint8_t>(rng());
        static const uint8_t corners[] = {0x00, 0x01, 0x07, 0x7F, 0x80, 0xFF, 0x04, 0x7E, 0xFE, 0x08};
        for (int k = 0; k < steps; ++k) {
            for (int ln = 0; ln < 16; ++ln) {
                if (((k + ln) & 3) == 0) {
                    wb0[s3s4::scale_off(k, ln)] = corners[(k * 7 + ln) % sizeof(corners)];
                    wb1[s3s4::scale_off(k, ln)] = corners[(k * 11 + ln) % sizeof(corners)];
                }
            }
        }
        const uint64_t edge_cw = 0xFEDCBA9876543210ull;
        for (int seg = 0; seg < nseg; ++seg) {
            const int k0 = seg * s3s4::SEG;
            const int ns = std::min(s3s4::SEG, steps - k0);
            for (int ln = 0; ln < 16; ++ln) {
                std::memcpy(wb0.data() + s3s4::code_off(k0, ln), &edge_cw, 8);
                std::memcpy(wb0.data() + s3s4::code_off(k0 + ns - 1, ln), &edge_cw, 8);
            }
        }

        // (a) Direct seg_body invocation with exact-sized separate wb0/wb1 buffers + strict_bounds fetch-index audit
        const size_t pp_loc = static_cast<size_t>(8) * static_cast<size_t>(cols);
        const std::vector<uint16_t> P_loc = make_parts(pp_loc, 0x3333u + static_cast<uint64_t>(steps));
        std::vector<float> S_loc(8u * 32u, 0.0f);
        long seg_body_total_code = 0, seg_body_total_scale4 = 0;
        for (int seg = 0; seg < nseg; ++seg) {
            const int k0 = seg * s3s4::SEG;
            const int ns = std::min(s3s4::SEG, steps - k0);
            std::vector<int> cks, sks;
            HostS3S4<nvd::DecPP<H>> o{cols, 32, true, k0, ns, steps, 0, 0, &cks, &sks};
            s3s4::seg_body<8, 0>(o, wb0.data(), wb1.data(), k0, ns, P_loc.data() + static_cast<size_t>(k0) * 16u,
                                 pp_loc, cols, S_loc.data(), S_loc.data() + 16);
            // Exactly 2 streams x (ns + 1) code fetches and 2 streams x (ns / 4) scale4 fetches!
            CHECK(o.code_reads == 2L * s3s4::code_loads(ns),
                  "seg_body code_reads steps=%d seg=%d: got %ld want %ld", steps, seg, o.code_reads, 2L * s3s4::code_loads(ns));
            CHECK(o.scale4_reads == 2L * s3s4::scale4_loads(ns),
                  "seg_body scale4_reads steps=%d seg=%d: got %ld want %ld", steps, seg, o.scale4_reads, 2L * s3s4::scale4_loads(ns));
            // Verify exact expected sequence of scale4 k indices from seg_body
            std::vector<int> want_sks;
            for (int p = 0; p < ns; p += 4) {
                want_sks.push_back(k0 + p);
                want_sks.push_back(k0 + p);
            }
            CHECK(sks == want_sks, "seg_body scale4 k sequence mismatch steps=%d seg=%d", steps, seg);
            // Verify exact expected sequence of code k indices from seg_body (init k0, then k0+1..k0+ns-1, final repeat k0+ns-1)
            std::vector<int> want_cks;
            want_cks.push_back(k0); want_cks.push_back(k0);
            for (int b = 0; b < ns; ++b) {
                const int kn = std::min(k0 + b + 1, k0 + ns - 1);
                want_cks.push_back(kn); want_cks.push_back(kn);
            }
            CHECK(cks == want_cks, "seg_body code k sequence mismatch steps=%d seg=%d", steps, seg);
            if (steps == 72 && seg == 4) {
                // Explicitly assert down tail segment 4 reads scale4 ONLY at {64, 64, 68, 68}
                const std::vector<int> tail4 = {64, 64, 68, 68};
                CHECK(sks == tail4, "down tail seg 4 scale4 indices must be {64,64,68,68}");
            }
            seg_body_total_code += o.code_reads / 2;
            seg_body_total_scale4 += o.scale4_reads / 2;
        }
        if (cols == 2304) {
            CHECK(seg_body_total_scale4 == 36 && seg_body_total_code == 153,
                  "seg_body gate|up per-stream loads: code=%ld scale4=%ld", seg_body_total_code, seg_body_total_scale4);
        }
        if (cols == 1152) {
            CHECK(seg_body_total_scale4 == 18 && seg_body_total_code == 77,
                  "seg_body down per-stream loads: code=%ld scale4=%ld", seg_body_total_code, seg_body_total_scale4);
        }

        // (b) Byte-for-byte & operand-for-operand check across all 16 lanes and unique-byte coverage
        std::vector<uint8_t> touched(wb0.size(), 0);
        for (int seg = 0; seg < nseg; ++seg) {
            const int k0 = seg * s3s4::SEG;
            const int ns = std::min(s3s4::SEG, steps - k0);
            for (int ln = 0; ln < 16; ++ln) {
                uint64_t cur_c = s3s4::fetch_code1(wb0.data(), k0, ln);
                for (size_t z = 0; z < 8; ++z) touched[s3s4::code_off(k0, ln) + z] = 1;
                uint32_t cur_s4 = s3s4::fetch_scale4(wb0.data(), k0, ln);
                for (size_t z = 0; z < 4; ++z) touched[s3s4::scale4_off(k0, ln) + z] = 1;
                for (int b = 0; b < ns; ++b) {
                    const int k = k0 + b;
                    const int kn = s3s4::next_pass(k0, b, ns);
                    const uint64_t next_c = s3s4::fetch_code1(wb0.data(), kn, ln);
                    for (size_t z = 0; z < 8; ++z) touched[s3s4::code_off(kn, ln) + z] = 1;
                    const uint32_t sc_s4 = s3s4::scale4_byte(cur_s4, k);
                    const HRaw inc = h_fetch16t(wb0.data(), k, ln);
                    CHECK(cur_c == inc.cw && sc_s4 == inc.sc, "code/scale mismatch steps=%d k=%d ln=%d", steps, k, ln);
                    float v_inc[16], v_s4[16];
                    uint32_t w_inc[8], w_s4[8];
                    nvd::DecInc<H>::vals(inc.cw, inc.sc, v_inc);
                    nvd::DecPP<H>::vals(cur_c, sc_s4, v_s4);
                    nvd::DecInc<H>::words(inc.cw, inc.sc, w_inc);
                    nvd::DecPP<H>::words(cur_c, sc_s4, w_s4);
                    for (int e = 0; e < 16; ++e) CHECK(fbits(v_s4[e]) == fbits(v_inc[e]), "FP32 operand diff");
                    for (int j = 0; j < 8; ++j) CHECK(w_s4[j] == w_inc[j], "BF16 word diff");
                    ++total_steps_checked;
                    total_operands_checked += 24;
                    cur_c = next_c;
                    if (s3s4::scale4_advance(b, ns)) {
                        cur_s4 = s3s4::fetch_scale4(wb0.data(), k + 1, ln);
                        for (size_t z = 0; z < 4; ++z) touched[s3s4::scale4_off(k + 1, ln) + z] = 1;
                    }
                }
            }
        }
        const size_t unique = static_cast<size_t>(std::count(touched.begin(), touched.end(), uint8_t{1}));
        CHECK(unique == wb0.size(), "steps=%d: touched %zu of %zu unique bytes", steps, unique, wb0.size());
    }

    // Explicit 0x00 / 0x01..0x07 subnormals / 0x7F -> +0 / 0x80 -> +0 / 0xFF -> 240*2^15 / signed-zero check via scale4_byte
    const uint32_t packed_special = 0xFF807F00u;
    const uint32_t packed_subnorm = 0x07050301u;
    const uint64_t all_codes = 0xFEDCBA9876543210ull;
    for (int k = 0; k < 4; ++k) {
        const uint32_t sc = s3s4::scale4_byte(packed_special, k);
        uint32_t w_inc[8], w_s4[8];
        nvd::DecInc<H>::words(all_codes, sc, w_inc);
        nvd::DecPP<H>::words(all_codes, sc, w_s4);
        for (int j = 0; j < 8; ++j) CHECK(w_s4[j] == w_inc[j], "special scale4 byte %d word %d", k, j);
        const bool is_zero = (k < 3);
        for (int e = 0; e < 16; ++e) {
            const uint16_t h = static_cast<uint16_t>(w_s4[e >> 1] >> (16 * (e & 1)));
            const int code = static_cast<int>((all_codes >> (8 * (e & 7) + 4 * (e >> 3))) & 15u);
            if (is_zero) {
                CHECK(h == ((code & 8) ? 0x8000u : 0x0000u), "special k=%d code=%d: signed zero %04x", k, code, h);
            } else if ((code & 7) != 0) {
                CHECK((h & 0x7FFFu) != 0u && (((h >> 15) & 1u) == static_cast<uint16_t>((code >> 3) & 1)),
                      "0xFF k=%d code=%d: non-zero magnitude and sign", k, code);
            }
        }
        const uint32_t sub = s3s4::scale4_byte(packed_subnorm, k);
        nvd::DecInc<H>::words(all_codes, sub, w_inc);
        nvd::DecPP<H>::words(all_codes, sub, w_s4);
        for (int j = 0; j < 8; ++j) CHECK(w_s4[j] == w_inc[j], "subnormal scale4 byte %d word %d", k, j);
    }

    std::printf("1. scale4 decode + direct seg_body index trace: %ld (step, lane) checks, %ld FP32/BF16 operands, gate|up 36 vs 153 scale loads, down 18 vs 77 (tail seg 4 ONLY {64,68}): OK\n",
                total_steps_checked, total_operands_checked);
}

// ---- Section 2: Full-grid emulation against s3p::run_sg and independent reference ----
struct Operands {
    int cols, nff, ncol, nrb, rows, ne;
    std::vector<uint8_t> W;
    size_t estride;
};

Operands make_ops(int mode) {
    Operands w{};
    w.ne = 3;
    if (mode == 0) {
        w.cols = 2304; w.nff = 1152; w.ncol = 2304; w.nrb = 72; w.rows = 2 * 1152;
    } else {
        w.cols = 1152; w.nff = 1152; w.ncol = 2304; w.nrb = 72; w.rows = 2304;
    }
    w.estride = static_cast<size_t>(w.rows / 16) * static_cast<size_t>(w.cols / 16) * s3s4::TB;
    w.W = make_weights(w.ne, w.rows, w.cols, 0xBEEF1800u + static_cast<uint64_t>(mode));
    return w;
}

struct Case {
    const char *name;
    int mode, mmax;
    bool one;
    std::vector<int> cnt;
    int tiles;
    std::vector<int> rbgs;
};

template <int MMAX, int MODE, int MUT = 0, class O>
long run_case(const Case &c, const Operands &w, const O &o, bool print, bool dig) {
    const int ntiles = static_cast<int>(c.cnt.size());
    const int steps = w.cols / 16;
    const int nseg = (steps + s3s4::SEG - 1) / s3s4::SEG;
    constexpr int SR = 4;

    std::vector<int32_t> tn(c.cnt.begin(), c.cnt.end()), ts0(static_cast<size_t>(ntiles)), te(static_cast<size_t>(ntiles));
    int s0 = 0, maxrow = 0;
    for (int t = 0; t < ntiles; ++t) {
        ts0[static_cast<size_t>(t)] = s0;
        te[static_cast<size_t>(t)] = static_cast<int32_t>((7 * t + 1) % w.ne);
        maxrow = std::max(maxrow, (c.one ? 0 : s0) + s3s4::width_of(MMAX, c.cnt[static_cast<size_t>(t)]));
        s0 += c.cnt[static_cast<size_t>(t)];
    }
    const size_t pp = static_cast<size_t>(maxrow + 2) * static_cast<size_t>(w.cols);
    const std::vector<uint16_t> P = make_parts(pp, 0x9100u + 16u * static_cast<uint64_t>(MODE) + static_cast<uint64_t>(c.one));
    const size_t nS = static_cast<size_t>(c.tiles) * static_cast<size_t>(nseg) * static_cast<size_t>(MMAX) * static_cast<size_t>(w.ncol);
    std::vector<float> Sc(nS, f32(POISON)), Sp(nS, f32(POISON)), Sr(nS, f32(POISON));
    const int32_t nt = ntiles;

    tn.resize(static_cast<size_t>(c.tiles), 1);
    ts0.resize(static_cast<size_t>(c.tiles), 0);
    te.resize(static_cast<size_t>(c.tiles), 0);

    // Validate both Plan::make and validate_tile_metadata!
    s3s4::Input pin{};
    pin.W = w.W.data(); pin.estride = w.estride; pin.cols = w.cols; pin.nff = w.nff;
    pin.ncol = w.ncol; pin.nrb = w.nrb; pin.n_expert = w.ne; pin.tiles = c.tiles;
    pin.mmax = MMAX; pin.mode = MODE; pin.sr = SR; pin.abr = s3s4::ABR_DEF;
    pin.ntiles = &nt; pin.tile_n = tn.data(); pin.tile_s0 = ts0.data(); pin.tile_exp = te.data();
    pin.P = P.data(); pin.pp = pp; pin.p_rows = maxrow + 2; pin.one = c.one; pin.S = Sc.data();
    pin.w_bytes = w.W.size(); pin.ntiles_i32 = 1;
    pin.tile_n_i32 = static_cast<size_t>(c.tiles);
    pin.tile_s0_i32 = static_cast<size_t>(c.tiles);
    pin.tile_exp_i32 = static_cast<size_t>(c.tiles);
    pin.p_u16 = P.size(); pin.s_floats = Sc.size();

    const s3s4::Plan plan = s3s4::Plan::make(pin);
    CHECK(plan.valid() && !plan.empty(), "%s: Plan::make valid", c.name);
    if (MMAX == 8) {
        s3s4::validate_tile_metadata(nt, te.data(), ts0.data(), tn.data(), c.tiles, w.ne, pin.p_rows, MMAX, c.one);
    }
    const s3s4::Job job_c = plan.job();
    const s3p::Job job_p{w.W.data(), w.estride, w.cols, w.nff, w.ncol, &nt, tn.data(), ts0.data(), te.data(), P.data(), pp, c.one, Sp.data()};
    s3s4::Job job_r = job_c;
    job_r.S = Sr.data();
    const HostS3P op_p{w.cols, w.ncol};

    long expect = 0;
    for (int t = 0; t < c.tiles; ++t)
        for (int rbg : c.rbgs)
            for (int seg = 0; seg < nseg; ++seg)
                for (int sgi = 0; sgi < SR; ++sgi) {
                    const int gi = rbg * nseg + seg;
                    s3s4::run_sg<MMAX, MODE, SR, MUT>(o, job_c, t, gi, sgi);
                    s3p::run_sg<MMAX, MODE, SR, 1>(op_p, job_p, t, gi, sgi);
                    ref_sg<MMAX, MODE, SR>(job_r, t, gi, sgi);
                    if (t < ntiles) expect += 2L * s3s4::width_of(MMAX, c.cnt[static_cast<size_t>(t)]) * 16L;
                }

    long diff_p = 0, diff_r = 0, written = 0;
    for (size_t i = 0; i < nS; ++i) {
        diff_p += fbits(Sc[i]) != fbits(Sp[i]);
        diff_r += fbits(Sc[i]) != fbits(Sr[i]);
        written += fbits(Sr[i]) != POISON;
        if (dig) fnv(digest_all, fbits(Sc[i]));
    }
    if (print) {
        CHECK(diff_p == 0 && diff_r == 0, "%s: diff vs s3p=%ld vs ref=%ld", c.name, diff_p, diff_r);
        CHECK(written == expect, "%s: written=%ld expected=%ld", c.name, written, expect);
        std::printf("2. %-20s MODE %d MMAX %d one %d tiles %d/%d, %zu S words, %ld written: %s\n",
                    c.name, MODE, MMAX, static_cast<int>(c.one), ntiles, c.tiles, nS, written,
                    (diff_p || diff_r) ? "DIFF" : "same bits (s3s4 == s3p == ref)");
    }
    return diff_p;
}

void test_kernels(const Operands &gu, const Operands &dn) {
    const std::vector<int> all8 = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int> grid(18);
    for (int i = 0; i < 18; ++i) grid[static_cast<size_t>(i)] = i;

    const HostS3S4<nvd::DecPP<H>> og{gu.cols, gu.ncol}, od{dn.cols, dn.ncol};
    run_case<8, 0>(Case{"gate|up cnt 1-8", 0, 8, false, all8, 10, grid}, gu, og, true, true);
    run_case<8, 0>(Case{"gate|up one", 0, 8, true, {8, 3, 1, 2}, 4, {0, 17}}, gu, og, true, true);
    run_case<1, 0>(Case{"gate|up MMAX 1", 0, 1, false, {1, 1, 3}, 4, {0, 17}}, gu, og, true, true);
    run_case<8, 1>(Case{"down cnt 1-8", 1, 8, false, all8, 10, grid}, dn, od, true, true);
    run_case<8, 1>(Case{"down one", 1, 8, true, {7, 4, 2, 1}, 4, {0, 17}}, dn, od, true, true);
    run_case<1, 1>(Case{"down MMAX 1", 1, 1, false, {1, 2, 1}, 3, {0, 17}}, dn, od, true, true);
}

// ---- Section 3: Exhaustive Plan::make & validate_tile_metadata validation ----
template <class Fn>
void expect_throw(const char *label, Fn &&fn, const char *substr = nullptr) {
    bool threw = false;
    std::string msg;
    try {
        fn();
    } catch (const std::invalid_argument &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw, "did not reject: %s", label);
    if (threw && substr) {
        CHECK(msg.find(substr) != std::string::npos, "%s: wrong exception '%s' (expected '%s')", label, msg.c_str(), substr);
    }
}

void test_plan_and_metadata_validation() {
    constexpr int NE = 4, TILES = 8, E = 2304, NFF = 1152;
    const size_t gub = static_cast<size_t>(2 * NFF / 16) * static_cast<size_t>(E / 16) * s3s4::TB;
    const size_t dnb = static_cast<size_t>(E / 16) * static_cast<size_t>(NFF / 16) * s3s4::TB;
    std::vector<uint8_t> Wg(static_cast<size_t>(NE) * gub + 64, 0);
    std::vector<uint8_t> Wd(static_cast<size_t>(NE) * dnb + 64, 0);
    std::vector<int32_t> ntiles(4, TILES), tn(TILES + 4, 1), ts0(TILES + 4, 0), te(TILES + 4, 0);
    const size_t pp_g = static_cast<size_t>(16) * E;
    const size_t pp_d = static_cast<size_t>(16) * NFF;
    std::vector<uint16_t> Pg(3 * pp_g + 16, 0), Pd(3 * pp_d + 16, 0);
    std::vector<float> Sg(static_cast<size_t>(TILES) * 9 * 8 * (2 * NFF) + 16, 0.0f);
    std::vector<float> Sd(static_cast<size_t>(TILES) * 5 * 8 * E + 16, 0.0f);

    auto make_valid = [&](int mode) {
        s3s4::Input in{};
        in.mode = mode; in.mmax = 8; in.sr = 4; in.abr = 0x3;
        in.n_expert = NE; in.tiles = TILES;
        in.ntiles = ntiles.data(); in.tile_n = tn.data(); in.tile_s0 = ts0.data(); in.tile_exp = te.data();
        in.ntiles_i32 = 1; in.tile_n_i32 = TILES; in.tile_s0_i32 = TILES; in.tile_exp_i32 = TILES;
        in.p_rows = 16; in.one = false;
        if (mode == 0) {
            in.W = Wg.data(); in.estride = gub; in.w_bytes = static_cast<size_t>(NE) * gub;
            in.cols = E; in.nff = NFF; in.ncol = 2 * NFF; in.nrb = NFF / 16;
            in.P = Pg.data(); in.pp = pp_g; in.p_u16 = 3 * pp_g;
            in.S = Sg.data(); in.s_floats = static_cast<size_t>(TILES) * 9 * 8 * (2 * NFF);
        } else {
            in.W = Wd.data(); in.estride = dnb; in.w_bytes = static_cast<size_t>(NE) * dnb;
            in.cols = NFF; in.nff = NFF; in.ncol = E; in.nrb = E / 32;
            in.P = Pd.data(); in.pp = pp_d; in.p_u16 = 3 * pp_d;
            in.S = Sd.data(); in.s_floats = static_cast<size_t>(TILES) * 5 * 8 * E;
        }
        return in;
    };

    // Valid plans
    {
        const auto p0 = s3s4::Plan::make(make_valid(0));
        const auto p1 = s3s4::Plan::make(make_valid(1));
        CHECK(p0.valid() && !p0.empty() && p0.steps() == 144 && p0.nseg() == 9, "valid MODE 0 plan");
        CHECK(p1.valid() && !p1.empty() && p1.steps() == 72 && p1.nseg() == 5, "valid MODE 1 plan");
        auto em = make_valid(0); em.tiles = 0; em.W = nullptr; em.P = nullptr; em.S = nullptr;
        const auto pe = s3s4::Plan::make(em);
        CHECK(pe.valid() && pe.empty(), "empty tiles=0 plan");
        auto a0 = make_valid(0); a0.abr = 0; a0.P = Pg.data() + 1; a0.pp = pp_g + 1; a0.p_u16 = 3 * a0.pp;
        const auto pa0 = s3s4::Plan::make(a0);
        CHECK(pa0.valid() && pa0.abr() == 0, "ABR=0 allows 2-byte aligned P and odd pp");
        auto m1 = make_valid(1); m1.mmax = 1; m1.p_rows = 1;
        const auto pm1 = s3s4::Plan::make(m1);
        CHECK(pm1.valid() && pm1.mmax() == 1, "MMAX=1 valid");
    }

    // Bad discrete / shape parameters
    expect_throw("mode=-1", [&] { auto x = make_valid(0); x.mode = -1; (void)s3s4::Plan::make(x); });
    expect_throw("mode=2", [&] { auto x = make_valid(0); x.mode = 2; (void)s3s4::Plan::make(x); });
    expect_throw("mmax=4", [&] { auto x = make_valid(0); x.mmax = 4; (void)s3s4::Plan::make(x); });
    expect_throw("sr=0", [&] { auto x = make_valid(0); x.sr = 0; (void)s3s4::Plan::make(x); });
    expect_throw("sr=65", [&] { auto x = make_valid(0); x.sr = 65; (void)s3s4::Plan::make(x); });
    expect_throw("abr=-1", [&] { auto x = make_valid(0); x.abr = -1; (void)s3s4::Plan::make(x); });
    expect_throw("abr=16", [&] { auto x = make_valid(0); x.abr = 16; (void)s3s4::Plan::make(x); });
    expect_throw("tiles=-1", [&] { auto x = make_valid(0); x.tiles = -1; (void)s3s4::Plan::make(x); });
    expect_throw("cols=0", [&] { auto x = make_valid(0); x.cols = 0; (void)s3s4::Plan::make(x); });
    expect_throw("cols=16", [&] { auto x = make_valid(0); x.cols = 16; (void)s3s4::Plan::make(x); });
    expect_throw("cols=48", [&] { auto x = make_valid(0); x.cols = 48; (void)s3s4::Plan::make(x); });
    expect_throw("cols=1168", [&] { auto x = make_valid(1); x.cols = 1168; (void)s3s4::Plan::make(x); });
    expect_throw("nrb%sr!=0", [&] { auto x = make_valid(1); x.nrb = 70; (void)s3s4::Plan::make(x); });
    expect_throw("n_expert=0", [&] { auto x = make_valid(0); x.n_expert = 0; (void)s3s4::Plan::make(x); });
    expect_throw("mode0 nff=0", [&] { auto x = make_valid(0); x.nff = 0; (void)s3s4::Plan::make(x); });
    expect_throw("mode0 nrb!=nff/16", [&] { auto x = make_valid(0); x.nrb = 68; (void)s3s4::Plan::make(x); });
    expect_throw("mode0 ncol<2*nff", [&] { auto x = make_valid(0); x.ncol = 2 * NFF - 1; (void)s3s4::Plan::make(x); });
    expect_throw("mode1 ncol<32*nrb", [&] { auto x = make_valid(1); x.ncol = E - 1; (void)s3s4::Plan::make(x); });
    expect_throw("p_rows<mmax", [&] { auto x = make_valid(0); x.p_rows = 7; (void)s3s4::Plan::make(x); });
    expect_throw("pp<p_rows*cols", [&] { auto x = make_valid(0); x.pp = pp_g - 2; (void)s3s4::Plan::make(x); });
    expect_throw("estride too small", [&] { auto x = make_valid(0); x.estride = gub - 8; (void)s3s4::Plan::make(x); });
    expect_throw("estride misaligned", [&] { auto x = make_valid(0); x.estride = gub + 4; (void)s3s4::Plan::make(x); });

    // Null pointers (each mutates ONLY the target pointer from a valid Input)
    expect_throw("null W", [&] { auto x = make_valid(0); x.W = nullptr; (void)s3s4::Plan::make(x); }, "null W");
    expect_throw("null ntiles", [&] { auto x = make_valid(0); x.ntiles = nullptr; (void)s3s4::Plan::make(x); }, "null ntiles");
    expect_throw("null tile_n", [&] { auto x = make_valid(0); x.tile_n = nullptr; (void)s3s4::Plan::make(x); }, "null tile_n");
    expect_throw("null tile_s0", [&] { auto x = make_valid(0); x.tile_s0 = nullptr; (void)s3s4::Plan::make(x); }, "null tile_s0");
    expect_throw("null tile_exp", [&] { auto x = make_valid(0); x.tile_exp = nullptr; (void)s3s4::Plan::make(x); }, "null tile_exp");
    expect_throw("null P", [&] { auto x = make_valid(0); x.P = nullptr; (void)s3s4::Plan::make(x); }, "null P");
    expect_throw("null S", [&] { auto x = make_valid(0); x.S = nullptr; (void)s3s4::Plan::make(x); }, "null S");

    // Explicit capacities
    expect_throw("w_bytes=0", [&] { auto x = make_valid(0); x.w_bytes = 0; (void)s3s4::Plan::make(x); });
    expect_throw("w_bytes short", [&] { auto x = make_valid(0); x.w_bytes -= 1; (void)s3s4::Plan::make(x); });
    expect_throw("ntiles_i32=0", [&] { auto x = make_valid(0); x.ntiles_i32 = 0; (void)s3s4::Plan::make(x); });
    expect_throw("tile_n_i32 short", [&] { auto x = make_valid(0); x.tile_n_i32 = TILES - 1; (void)s3s4::Plan::make(x); });
    expect_throw("tile_s0_i32 short", [&] { auto x = make_valid(0); x.tile_s0_i32 = TILES - 1; (void)s3s4::Plan::make(x); });
    expect_throw("tile_exp_i32 short", [&] { auto x = make_valid(0); x.tile_exp_i32 = TILES - 1; (void)s3s4::Plan::make(x); });
    expect_throw("p_u16 short", [&] { auto x = make_valid(0); x.p_u16 -= 1; (void)s3s4::Plan::make(x); });
    expect_throw("s_floats short", [&] { auto x = make_valid(0); x.s_floats -= 1; (void)s3s4::Plan::make(x); });

    // Alignment
    expect_throw("W misaligned +4", [&] { auto x = make_valid(0); x.W = Wg.data() + 4; (void)s3s4::Plan::make(x); });
    expect_throw("ntiles misaligned", [&] {
        auto x = make_valid(0);
        x.ntiles = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(ntiles.data()) + 2);
        (void)s3s4::Plan::make(x);
    });
    expect_throw("tile_n misaligned", [&] {
        auto x = make_valid(0);
        x.tile_n = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(tn.data()) + 1);
        (void)s3s4::Plan::make(x);
    });
    expect_throw("P misaligned +2 with ABR=0x3", [&] { auto x = make_valid(0); x.P = Pg.data() + 1; (void)s3s4::Plan::make(x); });
    expect_throw("pp odd with ABR=0x3", [&] { auto x = make_valid(0); x.pp = pp_g + 1; x.p_u16 = 3 * x.pp; (void)s3s4::Plan::make(x); });
    expect_throw("S misaligned", [&] {
        auto x = make_valid(0);
        x.S = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(Sg.data()) + 2);
        (void)s3s4::Plan::make(x);
    });

    // Overflows & address wrap
    expect_throw("tiles*nseg overflow", [&] { auto x = make_valid(0); x.tiles = INT_MAX / 2; (void)s3s4::Plan::make(x); });
    expect_throw("w_need overflow", [&] {
        auto x = make_valid(0);
        x.estride = (std::numeric_limits<size_t>::max() / 2u) & ~size_t{7};
        x.w_bytes = std::numeric_limits<size_t>::max();
        (void)s3s4::Plan::make(x);
    });
    expect_throw("pp*3 overflow", [&] {
        auto x = make_valid(0);
        x.pp = (std::numeric_limits<size_t>::max() / 2u) & ~size_t{1};
        x.p_u16 = std::numeric_limits<size_t>::max();
        (void)s3s4::Plan::make(x);
    });
    expect_throw("S address wrap", [&] {
        auto x = make_valid(0);
        x.S = reinterpret_cast<float *>(std::numeric_limits<std::uintptr_t>::max() - 15u);
        (void)s3s4::Plan::make(x);
    });

    // Overlaps between output S and every input buffer
    std::vector<uint8_t> shared(Sg.size() * sizeof(float) + Wg.size() + 128, 0);
    auto make_overlap = [&](size_t s_off_bytes) {
        auto x = make_valid(0);
        x.S = reinterpret_cast<float *>(shared.data() + s_off_bytes);
        return x;
    };
    expect_throw("S overlaps W", [&] { auto x = make_overlap(0); x.W = shared.data() + 64; (void)s3s4::Plan::make(x); }, "overlaps W");
    expect_throw("S overlaps P", [&] { auto x = make_overlap(64); x.P = reinterpret_cast<const uint16_t *>(shared.data()); (void)s3s4::Plan::make(x); }, "overlaps P");
    expect_throw("S overlaps ntiles", [&] { auto x = make_overlap(0); x.ntiles = reinterpret_cast<const int32_t *>(shared.data() + 128); (void)s3s4::Plan::make(x); });
    expect_throw("S overlaps tile_n", [&] { auto x = make_overlap(0); x.tile_n = reinterpret_cast<const int32_t *>(shared.data() + 128); (void)s3s4::Plan::make(x); });
    expect_throw("S overlaps tile_s0", [&] { auto x = make_overlap(0); x.tile_s0 = reinterpret_cast<const int32_t *>(shared.data() + 128); (void)s3s4::Plan::make(x); });
    expect_throw("S overlaps tile_exp", [&] { auto x = make_overlap(0); x.tile_exp = reinterpret_cast<const int32_t *>(shared.data() + 128); (void)s3s4::Plan::make(x); });
    {
        auto x = make_valid(0);
        const size_t sb = x.s_floats * sizeof(float);
        std::vector<uint8_t> adj(sb + x.p_u16 * sizeof(uint16_t) + 64, 0);
        x.S = reinterpret_cast<float *>(adj.data());
        x.P = reinterpret_cast<const uint16_t *>(adj.data() + sb);
        const auto pa = s3s4::Plan::make(x);
        CHECK(pa.valid() && !pa.empty(), "adjacent non-overlapping S and P accepted");
    }

    // ---- validate_tile_metadata positive & negative boundary tests ----
    {
        // Valid exact boundary: cnt=5 -> dispatched_width=8, s0=12, p_rows=20 -> 12+8 == 20 OK!
        const int32_t m_exp[2] = {0, 127};
        const int32_t m_s0[2] = {0, 12};
        const int32_t m_n[2] = {3, 5}; // width 4 (0+4<=20), width 8 (12+8<=20)
        s3s4::validate_tile_metadata(2, m_exp, m_s0, m_n, 8, 128, 20);
        // Valid ntiles == 0 even with null pointers
        s3s4::validate_tile_metadata(0, nullptr, nullptr, nullptr, 8, 128, 20);
        // Valid one=true with null tile_s0 and p_rows=8
        s3s4::validate_tile_metadata(2, m_exp, nullptr, m_n, 8, 128, 8, 8, true);

        // Negative boundary cases
        expect_throw("meta ntiles < 0", [&] { s3s4::validate_tile_metadata(-1, m_exp, m_s0, m_n, 8, 128, 20); });
        expect_throw("meta ntiles > tiles", [&] { s3s4::validate_tile_metadata(9, m_exp, m_s0, m_n, 8, 128, 20); });
        expect_throw("meta null tile_exp", [&] { s3s4::validate_tile_metadata(2, nullptr, m_s0, m_n, 8, 128, 20); });
        expect_throw("meta null tile_s0 (!one)", [&] { s3s4::validate_tile_metadata(2, m_exp, nullptr, m_n, 8, 128, 20); });
        expect_throw("meta null tile_n", [&] { s3s4::validate_tile_metadata(2, m_exp, m_s0, nullptr, 8, 128, 20); });

        // Exact expert boundary: tile_exp[t] == n_expert and -1
        const int32_t bad_exp_hi[2] = {0, 128};
        const int32_t bad_exp_lo[2] = {-1, 0};
        expect_throw("meta tile_exp == n_expert", [&] { s3s4::validate_tile_metadata(2, bad_exp_hi, m_s0, m_n, 8, 128, 20); }, "tile_exp");
        expect_throw("meta tile_exp == -1", [&] { s3s4::validate_tile_metadata(2, bad_exp_lo, m_s0, m_n, 8, 128, 20); }, "tile_exp");

        // Exact padded-row boundary: cnt=5 -> dispatched width 8; s0=13 with p_rows=20 has 13+5=18<=20 BUT 13+8=21>20!
        const int32_t bad_s0_pad8[2] = {0, 13};
        expect_throw("meta cnt=5 padded width 8 exceeds p_rows",
                     [&] { s3s4::validate_tile_metadata(2, m_exp, bad_s0_pad8, m_n, 8, 128, 20); }, "dispatched_width");
        // cnt=3 -> dispatched width 4; s0=17 with p_rows=20 has 17+3=20<=20 BUT 17+4=21>20!
        const int32_t bad_s0_pad4[2] = {17, 0};
        expect_throw("meta cnt=3 padded width 4 exceeds p_rows",
                     [&] { s3s4::validate_tile_metadata(2, m_exp, bad_s0_pad4, m_n, 8, 128, 20); }, "dispatched_width");
        // Negative tile_s0
        const int32_t bad_s0_neg[2] = {-1, 0};
        expect_throw("meta tile_s0 < 0", [&] { s3s4::validate_tile_metadata(2, m_exp, bad_s0_neg, m_n, 8, 128, 20); }, "tile_s0");
        // tile_n out of [1, mmax]
        const int32_t bad_n_zero[2] = {0, 1};
        const int32_t bad_n_hi[2] = {1, 9};
        expect_throw("meta tile_n == 0", [&] { s3s4::validate_tile_metadata(2, m_exp, m_s0, bad_n_zero, 8, 128, 20); }, "tile_n");
        expect_throw("meta tile_n > mmax", [&] { s3s4::validate_tile_metadata(2, m_exp, m_s0, bad_n_hi, 8, 128, 20); }, "tile_n");
        // one=true with p_rows=7 and cnt=5 (dispatched width 8 > 7)
        expect_throw("meta one=true p_rows=7 < width 8",
                     [&] { s3s4::validate_tile_metadata(2, m_exp, nullptr, m_n, 8, 128, 7, 8, true); }, "dispatched_width");
    }

    std::printf("3. Plan::make + validate_tile_metadata: valid/empty/ABR=0/MMAX=1 + 60 negative checks (incl. tile_exp==n_expert & cnt=5 padded-row boundaries): OK\n");
}

// ---- Section 4: Negative mutation tests (all 12 mutants killed) ----
template <int MUT>
void check_sched_mut(const Operands &gu, const Operands &dn, const char *what) {
    const HostS3S4<nvd::DecPP<H>> og{gu.cols, gu.ncol}, od{dn.cols, dn.ncol};
    const long a = run_case<8, 0, MUT>(Case{"mut", 0, 8, false, {1, 2, 3, 8}, 4, {3}}, gu, og, false, false);
    const long b = run_case<8, 1, MUT>(Case{"mut", 1, 8, false, {1, 2, 3, 8}, 4, {3}}, dn, od, false, false);
    CHECK(a > 0 && b > 0, "schedule mutant %d (%s) survived (%ld / %ld)", MUT, what, a, b);
    std::printf("   mutant %2d %-38s gate|up %7ld  down %7ld words differ -> KILLED\n", MUT, what, a, b);
}

template <class O>
void check_op_mut(const Operands &gu, const Operands &dn, const char *what) {
    const O og{gu.cols, gu.ncol}, od{dn.cols, dn.ncol};
    const long a = run_case<8, 0>(Case{"mut", 0, 8, false, {1, 2, 3, 8}, 4, {3}}, gu, og, false, false);
    const long b = run_case<8, 1>(Case{"mut", 1, 8, false, {1, 2, 3, 8}, 4, {3}}, dn, od, false, false);
    CHECK(a > 0 && b > 0, "op mutant (%s) survived (%ld / %ld)", what, a, b);
    std::printf("   op mutant %-38s gate|up %7ld  down %7ld words differ -> KILLED\n", what, a, b);
}

void test_mutants(const Operands &gu, const Operands &dn) {
    std::puts("4. negative mutation tests (all 12 mutants must differ on both gate|up and down):");
    const HostS3S4<nvd::DecPP<H>> og{gu.cols, gu.ncol};
    const long ctl = run_case<8, 0>(Case{"ctl", 0, 8, false, {1, 2, 3, 8}, 4, {3}}, gu, og, false, false);
    CHECK(ctl == 0, "unmutated control differed in %ld words", ctl);

    check_sched_mut<1>(gu, dn, "c23: part 2 before part 1");
    check_sched_mut<2>(gu, dn, "the two B operands swapped");
    check_sched_mut<3>(gu, dn, "code lookahead one step late");
    check_sched_mut<4>(gu, dn, "x0 read from part 1");
    check_sched_mut<5>(gu, dn, "fold drops part-0 chain");
    check_sched_mut<6>(gu, dn, "scale4_byte wrong step index (k+1)");
    check_sched_mut<7>(gu, dn, "scale4 never reloads across 4-step pass");
    check_sched_mut<8>(gu, dn, "scale4 reloads 1 step early ((b&3)==2)");

    check_op_mut<HostS3S4<nvd::DecPP<H>, 1>>(gu, dn, "A rows contiguous (p + 16*r)");
    check_op_mut<HostS3S4<nvd::DecPP<H>, 2>>(gu, dn, "A rows reversed");
    check_op_mut<HostS3S4<nvd::DecPP<H, 4>>>(gu, dn, "decoder: no 0x7F -> +0 rule");
    check_op_mut<HostS3S4<nvd::DecPP<H, 8>>>(gu, dn, "decoder: pair halves swapped");

    // Dedicated tail-segment-4 (ns = 8, steps 64..71) kill check for SCALE4 mutants 6, 7, 8
    const HostS3S4<nvd::DecPP<H>> od{dn.cols, dn.ncol};
    const size_t pp = 10u * static_cast<size_t>(dn.cols);
    const std::vector<uint16_t> P = make_parts(pp, 0x7A11u);
    const uint8_t *w0 = dn.W.data();
    const uint8_t *w1 = dn.W.data() + static_cast<size_t>(dn.cols / 16) * s3s4::TB;
    const uint16_t *pa = P.data() + 64u * 16u;
    std::vector<float> s_ok(8u * static_cast<size_t>(dn.ncol), f32(POISON));
    s3s4::seg_body<8, 0>(od, w0, w1, 64, 8, pa, pp, dn.cols, s_ok.data(), s_ok.data() + 16);
    auto tail_diff = [&](auto fn, const char *tag) {
        std::vector<float> s_m(s_ok.size(), f32(POISON));
        fn(s_m.data());
        long d = 0;
        for (size_t i = 0; i < s_ok.size(); ++i) d += fbits(s_m[i]) != fbits(s_ok[i]);
        CHECK(d > 0, "tail seg4 (ns=8) mutant %s survived", tag);
    };
    tail_diff([&](float *p) { s3s4::seg_body<8, 6>(od, w0, w1, 64, 8, pa, pp, dn.cols, p, p + 16); }, "MUT=6");
    tail_diff([&](float *p) { s3s4::seg_body<8, 7>(od, w0, w1, 64, 8, pa, pp, dn.cols, p, p + 16); }, "MUT=7");
    tail_diff([&](float *p) { s3s4::seg_body<8, 8>(od, w0, w1, 64, 8, pa, pp, dn.cols, p, p + 16); }, "MUT=8");
    std::puts("   tail segment 4 (down k0=64, ns=8) SCALE4 mutants 6/7/8 -> ALL KILLED");
}

} // namespace

int main() {
#ifdef INK_NO_FMA
    std::puts("0. build mode=INK_NO_FMA (dt::MacBuild = MacSep); zero leaked macros verified");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacSep>, "MacBuild");
#else
    std::puts("0. build mode=fma (dt::MacBuild = MacFma); zero leaked macros verified");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacFma>, "MacBuild");
#endif
    {
        const float a = 1.0f + 0x1p-12f, acc = -(1.0f + 0x1p-11f);
        const float f = dt::MacFma{}(acc, a, a), s = dt::MacSep{}(acc, a, a);
        CHECK(fbits(f) == fbits(0x1p-24f) && fbits(s) == 0u,
              "MacFma %a MacSep %a (expected 0x1p-24 and 0)", static_cast<double>(f), static_cast<double>(s));
    }

    test_scale4_exact();
    const Operands gu = make_ops(0), dn = make_ops(1);
    test_kernels(gu, dn);
    test_plan_and_metadata_validation();
    test_mutants(gu, dn);

    std::printf("DIGEST %016llx (%ld emulated DPAS calls)\n",
                static_cast<unsigned long long>(digest_all), dpas_calls);
    std::printf("%s: %ld checks, %d failures\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
