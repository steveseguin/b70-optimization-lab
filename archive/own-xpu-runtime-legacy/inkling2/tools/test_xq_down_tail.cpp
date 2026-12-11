// test_xq_down_tail: standalone host ASan/UBSan test for src/xmx_q_down_tail.hpp (Round 17 Bonus:
// 4-layer XQ layers 20..23 1-token fused moe_down + ffn_tail).
//
// Tests (in BOTH FMA and -DINK_NO_FMA builds):
//   1. Build-mode canary & [[gnu::noinline]] IEEE arithmetic helpers (explicit std::fma in XQ down even under
//      -DINK_NO_FMA vs ink::mac in fz::conv_out switching between FMA and separate mul+add).
//   2. Geometry, SLM budget (512 B handoff + 4096 B Q5_0 / 1024 B IQ4_NL LUT), WG/SG coverage bijection,
//      us4 A-read schedule equivalence, and 8-block fold points for nff=1152 (nb=36).
//   3. Immutable Plan type traits & exhaustive Plan::make validation matrix (formats, eligibility, dimensions,
//      alignments, explicit capacities, stride/extent overflow, address-wrap, and pairwise buffer overlaps).
//   4. Full Q5_0 and IQ4_NL host dequant + XQ repack + DPAS/fold + ffn_tail oracle comparing incumbent
//      (xqd::full1<1, 5> + fz::ffn_tail) vs fused WG (XqDownTailK) bit-for-bit across normal, scale==null,
//      scale!=null, duplicate experts, +-0.0f signed-zero witness, subnormals, massive cancellation, +-Inf,
//      qNaN/sNaN payloads, and chained 2-step state ping-pong.
//   5. 10 genuine negative mutants (exact 10/10 caught in BOTH FMA and -DINK_NO_FMA).
//
// Build & run from inkling2:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_xq_down_tail.cpp -o /tmp/test_xq_down_tail && /tmp/test_xq_down_tail
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_xq_down_tail.cpp -o /tmp/test_xq_down_tail_nofma && /tmp/test_xq_down_tail_nofma

#define INK_XQDT_HOST_ONLY 1
#define INK_XQ_DIRECT_HOST_ONLY 1
#include "../src/xmx_q_down_tail.hpp"
#include "../src/xmx_q_direct.hpp"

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
#include <type_traits>
#include <vector>

namespace {

using namespace ink;

int fails = 0;
long long checks = 0;

#define CHECK(cond, ...)                                                                                                   \
    do {                                                                                                                   \
        ++checks;                                                                                                          \
        if (!(cond)) {                                                                                                     \
            if (++fails <= 40) {                                                                                           \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                           \
                std::printf(__VA_ARGS__);                                                                                  \
                std::puts("");                                                                                             \
            }                                                                                                              \
        }                                                                                                                  \
    } while (0)

// ---- [[gnu::noinline]] IEEE arithmetic helpers (prevent any compiler contraction or constant-folding) ----------

[[gnu::noinline]] float ieee_fma(float a, float b, float c) { return std::fma(a, b, c); }
[[gnu::noinline]] float ieee_mul(float a, float b) { return a * b; }
[[gnu::noinline]] float ieee_add(float a, float b) { return a + b; }
[[gnu::noinline]] float ieee_mac_fma(float acc, float a, float b) { return ieee_fma(a, b, acc); }
[[gnu::noinline]] float ieee_mac_sep(float acc, float a, float b) { return ieee_add(acc, ieee_mul(a, b)); }
[[gnu::noinline]] float ieee_mac_build(float acc, float a, float b) {
#ifdef INK_NO_FMA
    return ieee_mac_sep(acc, a, b);
#else
    return ieee_mac_fma(acc, a, b);
#endif
}

uint32_t bits_of(float f) { return std::bit_cast<uint32_t>(f); }
float float_of(uint32_t u) { return std::bit_cast<float>(u); }

uint64_t fnv1a64_init() { return 14695981039346656037ull; }
uint64_t fnv1a64_u32(uint64_t h, uint32_t w) {
    for (int i = 0; i < 4; ++i) {
        h ^= static_cast<uint8_t>((w >> (8 * i)) & 0xFFu);
        h *= 1099511628211ull;
    }
    return h;
}

// IEEE binary16 -> binary32 (exact, preserving subnormals, signed zero, Inf, NaN)
float h2f_exact(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return float_of(s);
        return float_of(bits_of(static_cast<float>(m) * 0x1p-24f) | s);
    }
    if (e == 31) return float_of(s | 0x7F800000u | (m << 13));
    return float_of(s | ((e + 112u) << 23) | (m << 13));
}

// Exact host transcription of production ink::bf_rn / bf_f / split3 (src/bfsplit.hpp:9-19).
uint16_t bf_rn(float f) {
    const uint32_t u = bits_of(f);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float bf_f(uint16_t b) { return float_of(static_cast<uint32_t>(b) << 16); }

void split3_val(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}

// ---- Host model of xmx_q.hpp Q5_0 / IQ4_NL layout, LUT, fetch, scale, b_words, and DPAS -----------------------

constexpr int8_t KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

template <int F>
int host_pval(int nib, int hb) {
    if constexpr (F == xqdt::F_IQ4_NL) return KV_IQ4NL[nib];
    else return (nib | (hb << 4)) - 16;
}

template <int F>
uint32_t host_lut_pair(int i) {
    const int b = i & 255, h = i >> 8;
    const uint32_t lo = bits_of(static_cast<float>(host_pval<F>(b & 15, h & 1))) >> 16;
    const uint32_t hi = bits_of(static_cast<float>(host_pval<F>(b >> 4, h >> 1))) & 0xFFFF0000u;
    return lo | hi;
}

struct HostQRaw {
    uint32_t c[4];
    uint32_t hb;
    uint32_t rd;
};

uint16_t rd16(const uint8_t *p) { uint16_t v = 0; std::memcpy(&v, p, 2); return v; }
uint32_t rd32(const uint8_t *p) { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }

template <int F>
size_t host_planar_stride(int cols) {
    const size_t raw = (F == xqdt::F_Q5_0) ? (size_t)(cols / 32) * 22 : (size_t)(cols / 32) * 18;
    return (raw + 15) / 16 * 16;
}

// Host transcription of xq::repack_t<F> for a 16-row block of Q5_0 or IQ4_NL.
template <int F>
void host_repack16(const uint8_t *planar_16rows, size_t srb, int cols, uint8_t *blk_dst) {
    constexpr int UB = xqdt::unit_bytes(F);
    constexpr int RD0 = (F == xqdt::F_Q5_0) ? 320 : 256;
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        uint8_t *u = blk_dst + (size_t)b * UB;
        for (int n = 0; n < 16; ++n) {
            const uint8_t *row = planar_16rows + (size_t)n * srb;
            const uint8_t *nib = row + 16 * b;
            for (int s = 0; s < 2; ++s) {
                for (int j = 0; j < 8; ++j) {
                    const int k0 = 16 * s + 2 * j, k1 = k0 + 1;
                    const int c0 = k0 < 16 ? (nib[k0] & 0xF) : (nib[k0 - 16] >> 4);
                    const int c1 = k1 < 16 ? (nib[k1] & 0xF) : (nib[k1 - 16] >> 4);
                    u[128 * s + 8 * n + j] = static_cast<uint8_t>(c0 | (c1 << 4));
                }
            }
            if constexpr (F == xqdt::F_Q5_0) {
                for (int j = 0; j < 4; ++j) u[256 + 4 * n + j] = row[cols / 2 + 4 * b + j];
                u[RD0 + 2 * n] = row[cols / 2 + cols / 8 + 2 * b];
                u[RD0 + 2 * n + 1] = row[cols / 2 + cols / 8 + 2 * b + 1];
            } else {
                u[RD0 + 2 * n] = row[cols / 2 + 2 * b];
                u[RD0 + 2 * n + 1] = row[cols / 2 + 2 * b + 1];
            }
        }
    }
}

template <int F>
HostQRaw host_fetch(const uint8_t *u, int ln) {
    constexpr int RD0 = (F == xqdt::F_Q5_0) ? 320 : 256;
    HostQRaw r{};
    r.c[0] = rd32(u + 8 * ln);
    r.c[1] = rd32(u + 8 * ln + 4);
    r.c[2] = rd32(u + 128 + 8 * ln);
    r.c[3] = rd32(u + 128 + 8 * ln + 4);
    r.hb = (F == xqdt::F_Q5_0) ? rd32(u + 256 + 4 * ln) : 0u;
    r.rd = rd16(u + RD0 + 2 * ln);
    return r;
}

template <int F>
void host_b_words(const HostQRaw &r, int st, const uint32_t *lut, uint32_t o[8]) {
    const uint32_t lo = r.c[2 * st], hi = r.c[2 * st + 1], h16 = r.hb >> (16 * st);
    for (int j = 0; j < 8; ++j) {
        uint32_t idx = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
        if constexpr (F == xqdt::F_Q5_0) idx |= ((h16 >> (2 * j)) & 3u) << 8;
        o[j] = lut[idx];
    }
}

// Model DPAS (16 bf16 products in k = 0..15 order into FP32 accumulator c).
float host_dpas1(const uint16_t a_lane[16], const uint32_t b_words[8], float c) {
    for (int k = 0; k < 16; ++k) {
        const uint32_t w = b_words[k >> 1];
        const uint16_t b_bf = static_cast<uint16_t>((k & 1) ? (w >> 16) : (w & 0xFFFFu));
        c = ieee_fma(bf_f(a_lane[k]), bf_f(b_bf), c);
    }
    return c;
}

// ---- Mutant IDs (>= 8 genuine mutants: 10 total) ---------------------------------------------------------------

enum Mutant {
    MUT_NONE = 0,
    MUT_NON_FMA_SCALE = 1,   // replace explicit sycl::fma(s, c, gs) with separate s*c + gs
    MUT_FOLD_EVERY_4 = 2,    // fold gs -> tot every 4 blocks instead of 8
    MUT_US4_ELEM_SWAP = 3,   // swap a4_elem(i, h) to 2*h + i
    MUT_PART_ORDER = 4,      // DPAS parts in reverse order q = 2, 1, 0
    MUT_DESC_SLOTS = 5,      // combine slots 7..0 instead of 0..7
    MUT_ACC_START_POS0 = 6,  // combine acc = +0.0f; acc = acc + v even at k=0 (breaks -0.0f)
    MUT_COMBINE_MAC = 7,     // combine uses mac(acc, v, w) instead of acc + (v * w)
    MUT_DROP_ESCALE = 8,     // drop escale multiply when escale != nullptr
    MUT_WRONG_CONV_MAC = 9,  // wrong MAC mode in conv_out (sep in FMA build, fma in NO_FMA build)
    MUT_CONV_SHIFT_ST = 10,  // conv_save writes win[0..2] instead of win[1..3]
    MUT_COUNT = 11
};

const char *const MUT_NAME[MUT_COUNT] = {
    "none",
    "non-FMA scale accumulate (must stay explicit fma)",
    "fold every 4 blocks instead of 8",
    "us4 a4_elem swapped (2*h + i)",
    "DPAS part order reversed (2, 1, 0)",
    "combine descending slot order (7..0)",
    "combine acc starts at +0.0f on k=0 (-0 witness)",
    "combine uses mac(acc, v, w) instead of acc + v*w",
    "drop escale multiply when escale != nullptr",
    "wrong MAC mode in conv_out (opposite of build)",
    "conv_save writes shifted window win[0..2]"
};

// ---- Incumbent model: xqd::full1<1, 5> (to global yk) + fz::ffn_tail ------------------------------------------

template <int F>
void run_incumbent_host(const uint8_t *W, size_t estride, int nff, int E,
                        const int32_t *ids, const uint16_t *Hp, size_t hpp,
                        const float *escale, const float *wts,
                        const float *st_in, float *st_out, int off,
                        const float *cw, float scale,
                        float *ffn_out, const float *fi, float *out) {
    constexpr int UB = xqdt::unit_bytes(F);
    const size_t r16 = xqdt::rb16_bytes(F, nff);
    const int nb = nff / 32;
    const int nblk = E / 16;

    std::vector<uint32_t> lut(xqdt::lut_entries(F));
    for (size_t i = 0; i < lut.size(); ++i) lut[i] = host_lut_pair<F>(static_cast<int>(i));

    // Step 1: xqd::full1<1, 5> writes yk[8][E]
    std::vector<float> yk((size_t)xqdt::NU * E, 0.0f);
    for (int k = 0; k < xqdt::NU; ++k) {
        const int e = ids[k];
        const uint16_t *pa = Hp + (size_t)k * nff;
        for (int blk = 0; blk < nblk; ++blk) {
            const uint8_t *w = W + (size_t)e * estride + (size_t)blk * r16;
            float tot[16] = {}, gs[16] = {};
            for (int b0 = 0; b0 < nb; b0 += 2) {
                uint16_t au[3][16][4];
                for (int q = 0; q < 3; ++q) {
                    const size_t base = xqd::a4_off(b0, q, hpp);
                    for (int ln = 0; ln < 16; ++ln)
                        for (int el = 0; el < 4; ++el)
                            au[q][ln][el] = pa[base + 16 * (size_t)el + ln];
                }
                for (int i = 0; i < 2; ++i) {
                    const int b = b0 + i;
                    HostQRaw r[16];
                    float s[16], c[16];
                    for (int ln = 0; ln < 16; ++ln) {
                        r[ln] = host_fetch<F>(w + (size_t)b * UB, ln);
                        s[ln] = h2f_exact(static_cast<uint16_t>(r[ln].rd));
                        c[ln] = 0.0f;
                    }
                    for (int h = 0; h < 2; ++h) {
                        uint32_t bw[16][8];
                        for (int ln = 0; ln < 16; ++ln) host_b_words<F>(r[ln], h, lut.data(), bw[ln]);
                        uint16_t a_step[3][16];
                        for (int q = 0; q < 3; ++q)
                            for (int ln = 0; ln < 16; ++ln)
                                a_step[q][ln] = au[q][ln][xqd::a4_elem(i, h)];
                        for (int q = 0; q < 3; ++q) {
                            const int qq = xqd::chain_q(xqd::chain_index(h, q));
                            for (int ln = 0; ln < 16; ++ln) c[ln] = host_dpas1(a_step[qq], bw[ln], c[ln]);
                        }
                    }
                    for (int ln = 0; ln < 16; ++ln) {
                        // Explicit sycl::fma even in -DINK_NO_FMA!
                        gs[ln] = ieee_fma(s[ln], c[ln], gs[ln]);
                        if (xqd::fold_after(b, nb)) {
                            tot[ln] = ieee_add(tot[ln], gs[ln]);
                            gs[ln] = 0.0f;
                        }
                    }
                }
            }
            for (int ln = 0; ln < 16; ++ln) yk[(size_t)k * E + blk * 16 + ln] = tot[ln];
        }
    }

    // Step 2: fz::ffn_tail (ntok = 1, nu = 8, mr = nullptr)
    for (int c = 0; c < E; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < xqdt::NU; ++k) {
            float v = yk[(size_t)k * E + c];
            if (escale) v = ieee_mul(v, escale[ids[k]]);
            v = ieee_mul(v, wts[k]);
            acc = (k == 0) ? v : ieee_add(acc, v);
        }
        const float win[4] = {
            st_in[xqdt::st_index(off, c, 0)],
            st_in[xqdt::st_index(off, c, 1)],
            st_in[xqdt::st_index(off, c, 2)],
            acc
        };
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s = ieee_mac_build(s, win[i], cw[c * 4 + i]);
        const float o = ieee_mul(ieee_add(win[3], s), scale);
        ffn_out[c] = o;
        out[c] = ieee_add(fi[c], o);
        for (int j = 0; j < 3; ++j) st_out[xqdt::st_index(off, c, j)] = win[1 + j];
    }
}

// ---- Fused WG model: XqDownTailK<F> (with optional mutant injection for sensitivity checks) --------------------

template <int F>
void run_fused_host(const xqdt::Plan &p, Mutant mut) {
    constexpr int UB = xqdt::unit_bytes(F);
    const int nb = p.nff() / 32;
    const int nwg = p.nwg();

    for (int wg = 0; wg < nwg; ++wg) {
        // SLM allocations per WG: LUT + handoff[8][16]
        std::vector<uint32_t> lt(xqdt::lut_entries(F), 0u);
        for (int lid = 0; lid < xqdt::WG_ITEMS; ++lid) {
            for (int i = lid; i < xqdt::lut_entries(F); i += xqdt::WG_ITEMS) {
                lt[i] = host_lut_pair<F>(i);
            }
        }
        float handoff[xqdt::NU * xqdt::STRIP];
        std::fill(std::begin(handoff), std::end(handoff), float_of(0x7fc0dead));

        // 8 SGs (k = 0..7) run concurrently and write handoff[k * 16 + ln]
        for (int k = 0; k < xqdt::NU; ++k) {
            const int e = p.ids()[k];
            float tot[16] = {};
            if (e >= 0 && e < p.n_expert()) {
                const uint8_t *w = p.W() + xqdt::wblock_off(F, e, p.estride(), wg, p.nff());
                const uint16_t *pa = p.Hp() + (size_t)k * (size_t)p.nff();

                float gs[16] = {};
                uint16_t an[3][16][4] = {}, au[3][16][4] = {};
                auto load_a4_host = [&](int b0, uint16_t (&dst)[3][16][4]) {
                    for (int q = 0; q < 3; ++q) {
                        const size_t base = xqdt::a4_off(b0, q, p.hpp());
                        for (int ln = 0; ln < 16; ++ln)
                            for (int el = 0; el < 4; ++el)
                                dst[q][ln][el] = pa[base + 16 * (size_t)el + ln];
                    }
                };
                load_a4_host(0, an);

                for (int b0 = 0; b0 < nb; b0 += xqdt::PB) {
                    std::memcpy(au, an, sizeof(au));
                    const int b1 = std::min(b0 + xqdt::PB, nb - xqdt::PB);
                    load_a4_host(b1, an);

                    for (int i = 0; i < xqdt::PB; ++i) {
                        const int bi = b0 + i;
                        HostQRaw r[16];
                        float s[16], c[16];
                        for (int ln = 0; ln < 16; ++ln) {
                            r[ln] = host_fetch<F>(w + (size_t)bi * UB, ln);
                            s[ln] = h2f_exact(static_cast<uint16_t>(r[ln].rd));
                            c[ln] = 0.0f;
                        }
                        for (int h = 0; h < 2; ++h) {
                            uint32_t bw[16][8];
                            for (int ln = 0; ln < 16; ++ln) host_b_words<F>(r[ln], h, lt.data(), bw[ln]);
                            uint16_t a_step[3][16];
                            const int elem = (mut == MUT_US4_ELEM_SWAP) ? (2 * h + i) : xqdt::a4_elem(i, h);
                            for (int q = 0; q < 3; ++q)
                                for (int ln = 0; ln < 16; ++ln)
                                    a_step[q][ln] = au[q][ln][elem];
                            for (int q = 0; q < 3; ++q) {
                                const int qq = (mut == MUT_PART_ORDER) ? (2 - q) : xqdt::chain_q(xqdt::chain_index(h, q));
                                for (int ln = 0; ln < 16; ++ln) c[ln] = host_dpas1(a_step[qq], bw[ln], c[ln]);
                            }
                        }
                        const bool do_fold = (mut == MUT_FOLD_EVERY_4) ? ((bi & 3) == 3 || bi == nb - 1)
                                                                       : xqdt::fold_after(bi, nb);
                        for (int ln = 0; ln < 16; ++ln) {
                            if (mut == MUT_NON_FMA_SCALE) gs[ln] = ieee_add(gs[ln], ieee_mul(s[ln], c[ln]));
                            else gs[ln] = ieee_fma(s[ln], c[ln], gs[ln]);
                            if (do_fold) {
                                tot[ln] = ieee_add(tot[ln], gs[ln]);
                                gs[ln] = 0.0f;
                            }
                        }
                    }
                }
            }
            for (int ln = 0; ln < 16; ++ln) handoff[xqdt::handoff_index(k, ln)] = tot[ln];
        }

        // Local-space barrier -> SG 0 runs tail across ln = 0..15
        for (int ln = 0; ln < 16; ++ln) {
            const int c = xqdt::channel_of(wg, ln);
            float win[4] = {
                p.st_in()[xqdt::st_index(p.off(), c, 0)],
                p.st_in()[xqdt::st_index(p.off(), c, 1)],
                p.st_in()[xqdt::st_index(p.off(), c, 2)],
                0.0f
            };
            const float fi_v = p.fi()[c];

            float acc = 0.0f;
            for (int idx = 0; idx < xqdt::NU; ++idx) {
                const int k = (mut == MUT_DESC_SLOTS) ? (xqdt::NU - 1 - idx) : idx;
                const int eid = p.ids()[k];
                const bool id_ok = (eid >= 0 && eid < p.n_expert());
                float v = handoff[xqdt::handoff_index(k, ln)];
                if (p.escale() != nullptr && mut != MUT_DROP_ESCALE) {
                    const float ev = id_ok ? p.escale()[eid] : 0.0f;
                    v = ieee_mul(v, ev);
                }
                if (mut == MUT_COMBINE_MAC) {
                    acc = (idx == 0) ? ieee_mul(v, p.wts()[k]) : ieee_mac_fma(acc, v, p.wts()[k]);
                } else {
                    v = ieee_mul(v, p.wts()[k]);
                    if (mut == MUT_ACC_START_POS0) acc = ieee_add(acc, v);
                    else acc = (idx == 0) ? v : ieee_add(acc, v);
                }
            }
            win[3] = acc;

            float s = 0.0f;
            for (int i = 0; i < 4; ++i) {
                if (mut == MUT_WRONG_CONV_MAC) {
#ifdef INK_NO_FMA
                    s = ieee_mac_fma(s, win[i], p.cw()[c * 4 + i]);
#else
                    s = ieee_mac_sep(s, win[i], p.cw()[c * 4 + i]);
#endif
                } else {
                    s = ieee_mac_build(s, win[i], p.cw()[c * 4 + i]);
                }
            }
            const float o = ieee_mul(ieee_add(win[3], s), p.scale());
            p.ffn_out()[c] = o;
            p.out()[c] = ieee_add(fi_v, o);
            for (int j = 0; j < 3; ++j) {
                p.st_out()[xqdt::st_index(p.off(), c, j)] = (mut == MUT_CONV_SHIFT_ST) ? win[j] : win[1 + j];
            }
        }
    }
}

// ---- Test 1: Build-mode canary ---------------------------------------------------------------------------------

void test_build_canary() {
    volatile float va = 1.0f + 0x1p-23f;
    volatile float vc = -(1.0f + 0x1p-22f);
    const float a = va, c = vc;
    const float f = ieee_mac_fma(c, a, a);
    const float s = ieee_mac_sep(c, a, a);
    const float b = ieee_mac_build(c, a, a);
    const float h = xqdt::mac_f32(c, a, a);
    CHECK(bits_of(f) != bits_of(s), "FMA canary must separate fma vs mul+add");
    CHECK(bits_of(b) == bits_of(h), "header mac_f32 must match build mode");
#ifdef INK_NO_FMA
    CHECK(bits_of(h) == bits_of(s), "INK_NO_FMA build must use separate mul+add in mac_f32");
#else
    CHECK(bits_of(h) == bits_of(f), "FMA build must use fused fma in mac_f32");
#endif
    std::printf("T1 canary: fma=%08x sep=%08x header_mac=%08x\n", bits_of(f), bits_of(s), bits_of(h));
}

// ---- Test 2: Geometry, SLM budget, coverage bijection, schedule ------------------------------------------------

void test_geometry_and_schedule() {
    CHECK(xqdt::handoff_bytes() == 512, "handoff SLM must be 512 B");
    CHECK(xqdt::lut_bytes(xqdt::F_Q5_0) == 4096, "Q5_0 LUT SLM must be 4096 B");
    CHECK(xqdt::lut_bytes(xqdt::F_IQ4_NL) == 1024, "IQ4_NL LUT SLM must be 1024 B");
    CHECK(xqdt::slm_bytes(xqdt::F_Q5_0) == 4608, "Q5_0 total SLM must be 4608 B");
    CHECK(xqdt::slm_bytes(xqdt::F_IQ4_NL) == 1536, "IQ4_NL total SLM must be 1536 B");
    CHECK(xqdt::groups(2304) == 144, "E=2304 must launch 144 WGs");
    CHECK(xqdt::groups(2304) * xqdt::WG_SG == 1152, "144 WGs x 8 SGs == 1152 SGs");
    CHECK(xqdt::WG_ITEMS == 128, "128 work-items per WG");

    // Coverage bijection for E=2304: every (channel, slot) covered exactly once.
    std::vector<int> seen((size_t)2304 * xqdt::NU, 0);
    for (int wg = 0; wg < xqdt::groups(2304); ++wg) {
        std::array<int, xqdt::NU * xqdt::STRIP> slm_seen{};
        for (int sg = 0; sg < xqdt::WG_SG; ++sg) {
            for (int ln = 0; ln < xqdt::SG_SIZE; ++ln) {
                const int c = xqdt::channel_of(wg, ln);
                const int hi = xqdt::handoff_index(sg, ln);
                CHECK(c >= 0 && c < 2304, "channel bounds");
                CHECK(hi >= 0 && hi < 128, "handoff bounds");
                seen[(size_t)c * xqdt::NU + sg] += 1;
                slm_seen[hi] += 1;
            }
        }
        for (int v : slm_seen) CHECK(v == 1, "each handoff cell written exactly once");
    }
    for (int v : seen) CHECK(v == 1, "each (channel, slot) covered exactly once");

    // Schedule equivalence with xqd for nff = 1152 (nb = 36)
    const int nb = 1152 / 32;
    int folds = 0;
    for (int b = 0; b < nb; ++b) {
        CHECK(xqdt::fold_after(b, nb) == xqd::fold_after(b, nb), "fold_after parity at b=%d", b);
        folds += xqdt::fold_after(b, nb);
    }
    CHECK(folds == 5, "nb=36 must have 5 folds (7,15,23,31,35)");

    const size_t hpp = (size_t)72 * 1152;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        for (int q = 0; q < 3; ++q) {
            for (int i = 0; i < 2; ++i) {
                for (int h = 0; h < 2; ++h) {
                    const int e = xqdt::a4_elem(i, h);
                    CHECK(e == xqd::a4_elem(i, h), "a4_elem parity");
                    for (int ln = 0; ln < 16; ++ln) {
                        const size_t a4 = xqdt::a4_off(b0, q, hpp) + 16 * (size_t)e + ln;
                        const size_t a1 = xqd::a1_off(b0 + i, h, q, hpp) + ln;
                        CHECK(a4 == a1, "us4 address mismatch");
                    }
                }
            }
        }
    }
    std::printf("T2 geometry & schedule: SLM Q5_0=%zu B / IQ4_NL=%zu B, 144x8=1152 SGs, us4 & fold parity PASS\n",
                xqdt::slm_bytes(xqdt::F_Q5_0), xqdt::slm_bytes(xqdt::F_IQ4_NL));
}

// ---- Test 3: Immutable Plan & exhaustive Plan::make validation -------------------------------------------------

void test_plan_validation() {
    static_assert(!std::is_default_constructible_v<xqdt::Plan>, "Plan must delete default ctor");
    static_assert(!std::is_copy_assignable_v<xqdt::Plan>, "Plan must delete copy assignment");
    static_assert(!std::is_move_assignable_v<xqdt::Plan>, "Plan must delete move assignment");
    static_assert(std::is_copy_constructible_v<xqdt::Plan>, "Plan must be copy-constructible");
    static_assert(std::is_move_constructible_v<xqdt::Plan>, "Plan must be move-constructible");

    constexpr int E = 2304, NFF = 1152, NE = 4, OFF = 4352;
    const size_t estride_q5 = (size_t)(E / 16) * xqdt::rb16_bytes(xqdt::F_Q5_0, NFF);
    const size_t estride_iq4 = (size_t)(E / 16) * xqdt::rb16_bytes(xqdt::F_IQ4_NL, NFF);
    const size_t hpp = (size_t)72 * NFF;

    alignas(64) std::vector<uint8_t> W_buf((size_t)NE * estride_q5 + 64, 0);
    // Guarantee 16-byte aligned pointers inside vectors.
    auto align_ptr = [](uint8_t *p, size_t a) -> uint8_t * {
        const auto x = reinterpret_cast<std::uintptr_t>(p);
        return reinterpret_cast<uint8_t *>((x + a - 1) & ~(a - 1));
    };
    uint8_t *W_base = align_ptr(W_buf.data(), 16);

    std::vector<uint8_t> Hp_raw(3 * hpp * sizeof(uint16_t) + 64, 0);
    uint16_t *Hp_base = reinterpret_cast<uint16_t *>(align_ptr(Hp_raw.data(), 16));

    std::vector<int32_t> ids(xqdt::NU + 4, 0);
    std::vector<float> wts(xqdt::NU + 4, 0.125f);
    std::vector<float> esc(NE + 4, 1.0f);
    std::vector<float> st_in(3 * (size_t)(OFF + E) + 16, 0.0f);
    std::vector<float> st_out(3 * (size_t)(OFF + E) + 16, 0.0f);
    std::vector<float> cw(4 * (size_t)E + 16, 0.0f);
    std::vector<float> ffn_out(E + 16, 0.0f);
    std::vector<float> fi(E + 16, 0.0f);
    std::vector<float> out(E + 16, 0.0f);

    xqdt::PlanInput base{};
    base.fmt = xqdt::F_Q5_0;
    base.ntok = 1;
    base.n_used = xqdt::NU;
    base.n_expert = NE;
    base.E = E;
    base.nff = NFF;
    base.conv_w = xqdt::CONV_W;
    base.off = OFF;
    base.W = W_base;
    base.estride = estride_q5;
    base.w_bytes = (size_t)NE * estride_q5;
    base.ids = ids.data();
    base.ids_elems = xqdt::NU;
    base.Hp = Hp_base;
    base.hpp = hpp;
    base.hp_elems = 3 * hpp;
    base.escale = esc.data();
    base.escale_elems = NE;
    base.wts = wts.data();
    base.wts_elems = xqdt::NU;
    base.st_in = st_in.data();
    base.st_in_elems = 3 * (size_t)(OFF + E);
    base.st_out = st_out.data();
    base.st_out_elems = 3 * (size_t)(OFF + E);
    base.cw = cw.data();
    base.cw_elems = 4 * (size_t)E;
    base.scale = 1.0f / std::sqrt(5.0f);
    base.ffn_out = ffn_out.data();
    base.ffn_out_elems = E;
    base.fi = fi.data();
    base.fi_elems = E;
    base.out = out.data();
    base.out_elems = E;

    auto expect_ok = [&](const xqdt::PlanInput &in, const char *label) {
        CHECK(xqdt::Plan::eligible(in), "Plan::eligible unexpectedly rejected: %s", label);
        bool threw = false;
        try {
            const xqdt::Plan p = xqdt::Plan::make(in);
            CHECK(p.E() == in.E && p.nff() == in.nff && p.fmt() == in.fmt, "Plan getters mismatch: %s", label);
        } catch (...) {
            threw = true;
        }
        CHECK(!threw, "Plan::make unexpectedly threw: %s", label);
    };
    auto expect_bad = [&](const xqdt::PlanInput &in, const char *label) {
        const char *why = nullptr;
        CHECK(!xqdt::Plan::validate(in, &why) && why != nullptr, "Plan::validate unexpectedly accepted: %s", label);
        bool threw = false;
        try {
            (void)xqdt::Plan::make(in);
        } catch (const std::invalid_argument &) {
            threw = true;
        } catch (...) {
            threw = false;
        }
        CHECK(threw, "Plan::make did not throw std::invalid_argument: %s", label);
    };

    expect_ok(base, "valid Q5_0 with escale");
    { auto x = base; x.escale = nullptr; x.escale_elems = 0; expect_ok(x, "valid Q5_0 with null escale"); }
    { auto x = base; x.fmt = xqdt::F_IQ4_NL; x.estride = estride_iq4; x.w_bytes = (size_t)NE * estride_iq4; expect_ok(x, "valid IQ4_NL"); }
    { auto x = base; x.off = 0; expect_ok(x, "valid off == 0"); }

    // Default-initialized PlanInput must be rejected (0 capacities).
    expect_bad(xqdt::PlanInput{}, "default empty PlanInput");

    // Eligibility & shape rejections
    { auto x = base; x.fmt = -1; expect_bad(x, "fmt -1"); }
    { auto x = base; x.fmt = 2; expect_bad(x, "fmt IQ4_XS"); }
    { auto x = base; x.ntok = 2; expect_bad(x, "ntok 2"); }
    { auto x = base; x.n_used = 4; expect_bad(x, "n_used 4"); }
    { auto x = base; x.conv_w = 3; expect_bad(x, "conv_w 3"); }
    { auto x = base; x.mr = ids.data(); expect_bad(x, "non-null mr"); }
    { auto x = base; x.st_tok = st_out.data(); expect_bad(x, "non-null st_tok"); }
    { auto x = base; x.n_expert = 0; expect_bad(x, "n_expert 0"); }
    { auto x = base; x.n_expert = 129; expect_bad(x, "n_expert 129"); }
    { auto x = base; x.E = 0; expect_bad(x, "E 0"); }
    { auto x = base; x.E = 2300; expect_bad(x, "E not multiple of 16"); }
    { auto x = base; x.nff = 0; expect_bad(x, "nff 0"); }
    { auto x = base; x.nff = 1120; expect_bad(x, "nff not multiple of 64"); }
    { auto x = base; x.off = -1; expect_bad(x, "off -1"); }
    { auto x = base; x.off = INT_MAX - E + 1; expect_bad(x, "off + E overflow INT_MAX"); }

    // Null required pointers
    { auto x = base; x.W = nullptr; expect_bad(x, "null W"); }
    { auto x = base; x.ids = nullptr; expect_bad(x, "null ids"); }
    { auto x = base; x.Hp = nullptr; expect_bad(x, "null Hp"); }
    { auto x = base; x.wts = nullptr; expect_bad(x, "null wts"); }
    { auto x = base; x.st_in = nullptr; expect_bad(x, "null st_in"); }
    { auto x = base; x.st_out = nullptr; expect_bad(x, "null st_out"); }
    { auto x = base; x.cw = nullptr; expect_bad(x, "null cw"); }
    { auto x = base; x.ffn_out = nullptr; expect_bad(x, "null ffn_out"); }
    { auto x = base; x.fi = nullptr; expect_bad(x, "null fi"); }
    { auto x = base; x.out = nullptr; expect_bad(x, "null out"); }

    // Alignment rejections
    { auto x = base; x.W = W_base + 4; expect_bad(x, "W misaligned 4 B"); }
    { auto x = base; x.estride = estride_q5 + 4; x.w_bytes = (size_t)NE * x.estride; expect_bad(x, "estride not 8 B aligned"); }
    { auto x = base; x.Hp = Hp_base + 1; expect_bad(x, "Hp misaligned 2 B"); }
    { auto x = base; x.Hp = Hp_base + 4; expect_bad(x, "Hp misaligned 8 B"); }
    { auto x = base; x.hpp = hpp + 4; x.hp_elems = 3 * x.hpp; expect_bad(x, "hpp not multiple of 8"); }

    // Explicit capacity & stride rejections
    { auto x = base; x.estride = estride_q5 - 8; expect_bad(x, "estride < min_estride"); }
    { auto x = base; x.w_bytes = (size_t)NE * estride_q5 - 1; expect_bad(x, "short w_bytes"); }
    { auto x = base; x.hpp = (size_t)xqdt::NU * NFF - 8; x.hp_elems = 3 * x.hpp; expect_bad(x, "short hpp"); }
    { auto x = base; x.hp_elems = 3 * hpp - 1; expect_bad(x, "short hp_elems"); }
    { auto x = base; x.ids_elems = 7; expect_bad(x, "short ids_elems"); }
    { auto x = base; x.wts_elems = 7; expect_bad(x, "short wts_elems"); }
    { auto x = base; x.escale_elems = NE - 1; expect_bad(x, "short escale_elems"); }
    { auto x = base; x.st_in_elems = 3 * (size_t)(OFF + E) - 1; expect_bad(x, "short st_in_elems"); }
    { auto x = base; x.st_out_elems = 3 * (size_t)(OFF + E) - 1; expect_bad(x, "short st_out_elems"); }
    { auto x = base; x.cw_elems = 4 * (size_t)E - 1; expect_bad(x, "short cw_elems"); }
    { auto x = base; x.fi_elems = E - 1; expect_bad(x, "short fi_elems"); }
    { auto x = base; x.ffn_out_elems = E - 1; expect_bad(x, "short ffn_out_elems"); }
    { auto x = base; x.out_elems = E - 1; expect_bad(x, "short out_elems"); }

    // Overflow & address-wrap rejections
    { auto x = base; x.estride = (std::numeric_limits<size_t>::max() / NE) & ~size_t{7}; x.estride += 8; expect_bad(x, "estride * NE overflow"); }
    { auto x = base; x.hpp = (std::numeric_limits<size_t>::max() / 3) & ~size_t{7}; x.hpp += 8; expect_bad(x, "3 * hpp overflow"); }
    {
        auto x = base;
        x.ffn_out = reinterpret_cast<float *>(std::numeric_limits<std::uintptr_t>::max() - 15u);
        expect_bad(x, "ffn_out address wrap");
    }

    // Overlap rejections (including FULL st_out capacity span [st_out, st_out + st_out_elems) so out == st_out
    // cannot clobber the attention-state prefix!) + adjacent non-overlap acceptance.
    { auto x = base; x.out = x.ffn_out; expect_bad(x, "out == ffn_out"); }
    { auto x = base; x.out = const_cast<float *>(x.fi); expect_bad(x, "out == fi"); }
    { auto x = base; x.st_out = const_cast<float *>(x.st_in); expect_bad(x, "st_out == st_in"); }
    { auto x = base; x.out = x.st_out; expect_bad(x, "out == st_out (state prefix clobber)"); }
    { auto x = base; x.ffn_out = x.st_out; expect_bad(x, "ffn_out == st_out (state prefix clobber)"); }
    { auto x = base; x.out = x.st_out + 128; expect_bad(x, "out overlaps st_out prefix [0, 3*off)"); }
    { auto x = base; x.ffn_out = const_cast<float *>(x.cw); expect_bad(x, "ffn_out overlaps cw"); }
    { auto x = base; x.out = const_cast<float *>(x.wts); expect_bad(x, "out overlaps wts"); }
    { auto x = base; x.ffn_out = const_cast<float *>(x.escale); expect_bad(x, "ffn_out overlaps escale"); }
    {
        std::vector<float> big(3 * (size_t)(OFF + E) + E, 0.0f);
        auto x = base;
        x.st_out = big.data();
        x.fi = big.data() + 3 * (size_t)(OFF + E) - 1;
        expect_bad(x, "fi overlaps last float of st_out");
        x.fi = big.data() + 3 * (size_t)(OFF + E);
        expect_ok(x, "fi immediately after st_out full capacity span");
    }

    std::printf("T3 Plan validation: traits + full rejection/acceptance matrix PASS\n");
}

// ---- Test 4 & 5: Full Q5_0 & IQ4_NL end-to-end oracle + 10 negative mutants -----------------------------------

template <int F>
void run_format_suite(uint64_t &digest, std::array<int, MUT_COUNT> &mut_caught) {
    // Use real nff = 1152 (nb = 36 blocks, 5 folds) and E = 64 (4 strips of 16 channels) for fast exhaustive ASan/UBSan.
    constexpr int E = 64, NFF = 1152, NE = 12, OFF = 24;
    const size_t srb = host_planar_stride<F>(NFF);
    const size_t r16 = xqdt::rb16_bytes(F, NFF);
    const size_t estride = (size_t)(E / 16) * r16;
    const size_t hpp = (size_t)16 * NFF; // >= 8 * 1152, divisible by 8

    std::mt19937 rng(F == xqdt::F_Q5_0 ? 0x5011u : 0x4022u);

    // Build realistic XQ-repacked weights for NE experts.
    std::vector<uint8_t> W_raw((size_t)NE * estride + 64, 0);
    const auto w_addr = (reinterpret_cast<std::uintptr_t>(W_raw.data()) + 15u) & ~std::uintptr_t{15u};
    uint8_t *W = reinterpret_cast<uint8_t *>(w_addr);
    for (int e = 0; e < NE; ++e) {
        for (int blk = 0; blk < E / 16; ++blk) {
            std::vector<uint8_t> p16(16 * srb);
            for (auto &b : p16) b = static_cast<uint8_t>(rng());
            for (int n = 0; n < 16; ++n) {
                uint8_t *row = p16.data() + (size_t)n * srb;
                const int nb = NFF / 32;
                const size_t d_off = (F == xqdt::F_Q5_0) ? (size_t)(NFF / 2 + NFF / 8) : (size_t)(NFF / 2);
                for (int b = 0; b < nb; ++b) {
                    const uint16_t h = static_cast<uint16_t>(((2 + rng() % 11) << 10) | (rng() & 0x3FFu) | ((rng() & 1u) << 15));
                    std::memcpy(row + d_off + 2 * b, &h, 2);
                }
            }
            host_repack16<F>(p16.data(), srb, NFF, W + (size_t)e * estride + (size_t)blk * r16);
        }
    }

    std::vector<uint8_t> Hp_raw(3 * hpp * sizeof(uint16_t) + 64, 0);
    const auto hp_addr = (reinterpret_cast<std::uintptr_t>(Hp_raw.data()) + 15u) & ~std::uintptr_t{15u};
    uint16_t *Hp = reinterpret_cast<uint16_t *>(hp_addr);

    std::vector<float> cw(4 * E);
    for (int i = 0; i < 4 * E; ++i) {
        cw[i] = static_cast<float>(static_cast<int>(rng() % 512) - 256) * (1.0f / 256.0f);
    }
    // Channel 0 exact FMA vs non-FMA witness in conv_out:
    //   i = 0: s = mac(0, -(1 + 2^-22), 1.0) = -(1 + 2^-22)  (exact)
    //   i = 1: s = mac(-(1 + 2^-22), 1 + 2^-23, 1 + 2^-23):
    //          FMA -> +2^-46 (0x28800000); separate mul+add -> +0.0f (0x00000000)!
    cw[0] = 1.0f;
    cw[1] = 1.0f + 0x1p-23f;
    cw[2] = 0.0f;
    cw[3] = 0.0f;

    const float scale = 1.0f / std::sqrt(5.0f);
    constexpr uint32_t POISON_PRE = 0x7fc0a11eu;
    const size_t st_elems = 3 * (size_t)(OFF + E);

    struct Scenario {
        const char *name;
        bool has_escale;
        std::array<int32_t, 8> ids;
        std::array<float, 8> wts;
        int kind; // 0=normal, 1=dup, 2=signed_zero, 3=subnorm_cancel, 4=inf, 5=nan_payloads, 6=conv_fma_witness
    };
    const Scenario scenarios[8] = {
        {"normal_escale",    true,  {0, 1, 2, 3, 4, 5, 6, 7},     {0.25f, 0.1875f, 0.15625f, 0.125f, 0.09375f, 0.078125f, 0.0625f, 0.046875f}, 0},
        {"normal_nullsc",    false, {11, 9, 7, 5, 3, 1, 10, 8},   {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f}, 0},
        {"dup_experts",      true,  {2, 2, 2, 5, 5, 9, 11, 2},    {0.5f, -0.25f, 0.125f, 0.375f, -0.125f, 0.25f, -0.0625f, 0.1875f}, 1},
        {"signed_zero",      true,  {0, 1, 2, 3, 4, 5, 6, 7},     {-0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f}, 2},
        {"subnorm_canc",     true,  {3, 4, 5, 6, 7, 8, 9, 10},    {1.0f + 0x1p-23f, -(1.0f - 0x1p-23f), 0x1p-140f, -0x1p-149f, 1.0f, -1.0f, 0.5f, -0.5f}, 3},
        {"inf_mix",          true,  {1, 2, 3, 4, 5, 6, 7, 8},     {0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f}, 4},
        {"nan_payloads",     true,  {0, 2, 4, 6, 8, 10, 1, 3},    {0.25f, 0.125f, 0.25f, 0.125f, 0.25f, 0.125f, 0.25f, 0.125f}, 5},
        {"conv_fma_witness", true,  {0, 1, 2, 3, 4, 5, 6, 7},     {0.25f, 0.1875f, 0.15625f, 0.125f, 0.09375f, 0.078125f, 0.0625f, 0.046875f}, 6},
    };

    for (const Scenario &sc : scenarios) {
        std::vector<float> esc(NE, 1.0f);
        for (int e = 0; e < NE; ++e) esc[e] = 0.75f + 0.0625f * static_cast<float>(e);
        std::vector<float> st_in(st_elems, 0.0f), fi(E, 0.0f);
        std::vector<float> h_flat((size_t)xqdt::NU * NFF, 0.0f);

        if (sc.kind == 2) { // signed zero
            std::fill(h_flat.begin(), h_flat.end(), 0.0f);
            std::fill(st_in.begin(), st_in.end(), -0.0f);
            std::fill(fi.begin(), fi.end(), -0.0f);
            std::fill(esc.begin(), esc.end(), 1.0f);
        } else if (sc.kind == 6) { // pure conv_out FMA vs non-FMA witness on channel 0 (h_flat == 0 -> win[3] == 0)
            std::fill(h_flat.begin(), h_flat.end(), 0.0f);
            std::fill(st_in.begin(), st_in.end(), 0.0f);
            std::fill(fi.begin(), fi.end(), 0.0f);
            st_in[xqdt::st_index(OFF, 0, 0)] = -(1.0f + 0x1p-22f);
            st_in[xqdt::st_index(OFF, 0, 1)] = 1.0f + 0x1p-23f;
            st_in[xqdt::st_index(OFF, 0, 2)] = 0.0f;
        } else if (sc.kind == 3) { // subnormals + cancellation + FMA witness
            for (size_t i = 0; i < h_flat.size(); ++i) {
                if ((i & 3u) == 0) h_flat[i] = 1.0f + 0x1p-23f;
                else if ((i & 3u) == 1) h_flat[i] = -(1.0f - 0x1p-23f);
                else if ((i & 3u) == 2) h_flat[i] = std::ldexp(1.0f, -138);
                else h_flat[i] = -std::ldexp(1.0f, -145);
            }
            for (size_t i = 0; i < st_elems; ++i) st_in[i] = (i & 1u) ? (1.0f + 0x1p-23f) : -(1.0f + 0x1p-22f);
            st_in[xqdt::st_index(OFF, 0, 0)] = -(1.0f + 0x1p-22f);
            st_in[xqdt::st_index(OFF, 0, 1)] = 1.0f + 0x1p-23f;
            st_in[xqdt::st_index(OFF, 0, 2)] = 0.0f;
            for (int c = 0; c < E; ++c) fi[c] = (c & 1) ? std::ldexp(1.0f, -140) : -std::ldexp(1.0f, -140);
        } else {
            // Populate all 23 mantissa bits so split3 part 2 (p2) is genuinely nonzero!
            for (float &v : h_flat) {
                const uint32_t r = static_cast<uint32_t>(rng());
                const uint32_t sign = r & 0x80000000u;
                const uint32_t exp = 123u + ((r >> 28) & 3u);
                const uint32_t mant = (r & 0x007FFFFFu) | 0x00000015u;
                v = float_of(sign | (exp << 23) | mant);
            }
            for (float &v : st_in) v = static_cast<float>(static_cast<int>(rng() % 512) - 256) * (1.0f / 128.0f);
            for (float &v : fi) v = static_cast<float>(static_cast<int>(rng() % 512) - 256) * (1.0f / 128.0f);
            if (sc.kind == 0) {
                st_in[xqdt::st_index(OFF, 0, 0)] = -(1.0f + 0x1p-22f);
                st_in[xqdt::st_index(OFF, 0, 1)] = 1.0f + 0x1p-23f;
                st_in[xqdt::st_index(OFF, 0, 2)] = 0.0f;
            }
            if (sc.kind == 4) {
                h_flat[0] = std::numeric_limits<float>::infinity();
                h_flat[NFF + 13] = -std::numeric_limits<float>::infinity();
                st_in[xqdt::st_index(OFF, 3, 1)] = std::numeric_limits<float>::infinity();
                fi[5] = -std::numeric_limits<float>::infinity();
            } else if (sc.kind == 5) {
                h_flat[7] = float_of(0x7fc12345u);
                h_flat[2 * NFF + 9] = float_of(0xffc0cafeu);
                st_in[xqdt::st_index(OFF, 4, 2)] = float_of(0x7fa01234u);
                fi[6] = float_of(0x7fd54321u);
                esc[sc.ids[2]] = float_of(0x7fc99999u);
            }
        }

        // Fill Hp with poisoned gaps
        std::fill(Hp, Hp + 3 * hpp, static_cast<uint16_t>(0xDEADu));
        for (int k = 0; k < xqdt::NU; ++k) {
            for (int c = 0; c < NFF; ++c) {
                uint16_t a = 0, b = 0, d = 0;
                split3_val(h_flat[(size_t)k * NFF + c], a, b, d);
                const size_t idx = (size_t)k * NFF + c;
                Hp[idx] = a;
                Hp[hpp + idx] = b;
                Hp[2 * hpp + idx] = d;
            }
        }

        const float *esc_p = sc.has_escale ? esc.data() : nullptr;

        std::vector<float> inc_ffn(E, float_of(POISON_PRE)), inc_out(E, float_of(POISON_PRE)), inc_st(st_elems, float_of(POISON_PRE));
        std::vector<float> fus_ffn(E, float_of(POISON_PRE)), fus_out(E, float_of(POISON_PRE)), fus_st(st_elems, float_of(POISON_PRE));

        run_incumbent_host<F>(W, estride, NFF, E, sc.ids.data(), Hp, hpp, esc_p, sc.wts.data(),
                              st_in.data(), inc_st.data(), OFF, cw.data(), scale,
                              inc_ffn.data(), fi.data(), inc_out.data());

        xqdt::PlanInput in{};
        in.fmt = F;
        in.ntok = 1;
        in.n_used = xqdt::NU;
        in.n_expert = NE;
        in.E = E;
        in.nff = NFF;
        in.conv_w = xqdt::CONV_W;
        in.off = OFF;
        in.W = W;
        in.estride = estride;
        in.w_bytes = (size_t)NE * estride;
        in.ids = sc.ids.data();
        in.ids_elems = xqdt::NU;
        in.Hp = Hp;
        in.hpp = hpp;
        in.hp_elems = 3 * hpp;
        in.escale = esc_p;
        in.escale_elems = esc_p ? (size_t)NE : 0;
        in.wts = sc.wts.data();
        in.wts_elems = xqdt::NU;
        in.st_in = st_in.data();
        in.st_in_elems = st_elems;
        in.st_out = fus_st.data();
        in.st_out_elems = st_elems;
        in.cw = cw.data();
        in.cw_elems = 4 * (size_t)E;
        in.scale = scale;
        in.ffn_out = fus_ffn.data();
        in.ffn_out_elems = E;
        in.fi = fi.data();
        in.fi_elems = E;
        in.out = fus_out.data();
        in.out_elems = E;

        const xqdt::Plan plan = xqdt::Plan::make(in);
        run_fused_host<F>(plan, MUT_NONE);

        // Bit-for-bit equality across ffn_out, l_out, and entire st_out (including untouched prefix [0, 3*OFF))!
        for (int c = 0; c < E; ++c) {
            CHECK(bits_of(inc_ffn[c]) == bits_of(fus_ffn[c]), "fmt=%d %s ffn_out[%d] mismatch", F, sc.name, c);
            CHECK(bits_of(inc_out[c]) == bits_of(fus_out[c]), "fmt=%d %s l_out[%d] mismatch", F, sc.name, c);
            digest = fnv1a64_u32(digest, bits_of(fus_ffn[c]));
            digest = fnv1a64_u32(digest, bits_of(fus_out[c]));
        }
        for (size_t i = 0; i < st_elems; ++i) {
            CHECK(bits_of(inc_st[i]) == bits_of(fus_st[i]), "fmt=%d %s st_out[%zu] mismatch", F, sc.name, i);
            if (i < 3 * (size_t)OFF) CHECK(bits_of(fus_st[i]) == POISON_PRE, "fmt=%d %s st_out prefix clobbered at %zu", F, sc.name, i);
            else digest = fnv1a64_u32(digest, bits_of(fus_st[i]));
        }

        // Chained 2-step state ping-pong check on scenario 0
        if (sc.kind == 0 && sc.has_escale) {
            std::vector<float> inc_ffn2(E), inc_out2(E), inc_st2(st_elems, float_of(POISON_PRE));
            std::vector<float> fus_ffn2(E), fus_out2(E), fus_st2(st_elems, float_of(POISON_PRE));
            run_incumbent_host<F>(W, estride, NFF, E, sc.ids.data(), Hp, hpp, esc_p, sc.wts.data(),
                                  inc_st.data(), inc_st2.data(), OFF, cw.data(), scale,
                                  inc_ffn2.data(), fi.data(), inc_out2.data());
            xqdt::PlanInput in2 = in;
            in2.st_in = fus_st.data();
            in2.st_out = fus_st2.data();
            in2.ffn_out = fus_ffn2.data();
            in2.out = fus_out2.data();
            run_fused_host<F>(xqdt::Plan::make(in2), MUT_NONE);
            for (int c = 0; c < E; ++c) {
                CHECK(bits_of(inc_ffn2[c]) == bits_of(fus_ffn2[c]), "fmt=%d step2 ffn_out[%d]", F, c);
                CHECK(bits_of(inc_out2[c]) == bits_of(fus_out2[c]), "fmt=%d step2 l_out[%d]", F, c);
            }
            for (size_t i = 0; i < st_elems; ++i) {
                CHECK(bits_of(inc_st2[i]) == bits_of(fus_st2[i]), "fmt=%d step2 st_out[%zu]", F, i);
            }
        }

        // Direct assertion on the planted conv_out FMA witness (channel 0): FMA vs non-FMA must differ bit-for-bit!
        if (sc.kind == 6) {
            const float win_w[4] = {
                st_in[xqdt::st_index(OFF, 0, 0)],
                st_in[xqdt::st_index(OFF, 0, 1)],
                st_in[xqdt::st_index(OFF, 0, 2)],
                0.0f
            };
            const float o_fma = xqdt::conv_out_ref(win_w, cw.data(), scale, ieee_mac_fma);
            const float o_sep = xqdt::conv_out_ref(win_w, cw.data(), scale, ieee_mac_sep);
            CHECK(bits_of(o_fma) != bits_of(o_sep),
                  "fmt=%d planted conv FMA witness failed to separate FMA (%08x) vs sep (%08x)",
                  F, bits_of(o_fma), bits_of(o_sep));
#ifdef INK_NO_FMA
            CHECK(bits_of(fus_ffn[0]) == bits_of(o_sep) && bits_of(fus_ffn[0]) != bits_of(o_fma),
                  "fmt=%d INK_NO_FMA conv witness expected sep=%08x, got %08x", F, bits_of(o_sep), bits_of(fus_ffn[0]));
#else
            CHECK(bits_of(fus_ffn[0]) == bits_of(o_fma) && bits_of(fus_ffn[0]) != bits_of(o_sep),
                  "fmt=%d FMA conv witness expected fma=%08x, got %08x", F, bits_of(o_fma), bits_of(fus_ffn[0]));
#endif
        }

        // Check header's tail_channel_ref parity on channel 0 for normal scenario (independent oracle cross-check).
        if (sc.kind == 0) {
            // Reconstruct slot down values by zeroing other slots isn't needed; verify conv_out_ref + combine_ref directly.
            const float st3[3] = {st_in[xqdt::st_index(OFF, 0, 0)], st_in[xqdt::st_index(OFF, 0, 1)], st_in[xqdt::st_index(OFF, 0, 2)]};
            const float y_dummy[8] = {1.25f, -0.75f, 0.5f, -0.25f, 2.0f, -1.5f, 0.125f, -0.0625f};
            float es_slot[8];
            for (int k = 0; k < 8; ++k) es_slot[k] = esc[sc.ids[k]];
            const auto to = xqdt::tail_channel_ref(y_dummy, esc_p ? es_slot : nullptr, sc.wts.data(), st3, cw.data(),
                                                   scale, fi[0], ieee_mac_build);
            float acc = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float v = y_dummy[k];
                if (esc_p) v = ieee_mul(v, es_slot[k]);
                v = ieee_mul(v, sc.wts[k]);
                acc = (k == 0) ? v : ieee_add(acc, v);
            }
            const float win[4] = {st3[0], st3[1], st3[2], acc};
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) s = ieee_mac_build(s, win[i], cw[i]);
            const float o = ieee_mul(ieee_add(win[3], s), scale);
            CHECK(bits_of(to.ffn) == bits_of(o) && bits_of(to.out) == bits_of(ieee_add(fi[0], o)),
                  "tail_channel_ref parity");
        }

        // Mutant sensitivity sweep across all 10 genuine mutants!
        for (int m = 1; m < MUT_COUNT; ++m) {
            std::vector<float> m_ffn(E, float_of(POISON_PRE)), m_out(E, float_of(POISON_PRE)), m_st(st_elems, float_of(POISON_PRE));
            xqdt::PlanInput inm = in;
            inm.ffn_out = m_ffn.data();
            inm.out = m_out.data();
            inm.st_out = m_st.data();
            run_fused_host<F>(xqdt::Plan::make(inm), static_cast<Mutant>(m));

            bool diff = false;
            for (int c = 0; c < E && !diff; ++c) {
                if (bits_of(inc_ffn[c]) != bits_of(m_ffn[c]) || bits_of(inc_out[c]) != bits_of(m_out[c])) diff = true;
            }
            for (size_t i = 0; i < st_elems && !diff; ++i) {
                if (bits_of(inc_st[i]) != bits_of(m_st[i])) diff = true;
            }
            if (diff) mut_caught[m] += 1;
        }
    }

    // Runtime out-of-bounds router ID guard check (under ASan/UBSan: zero OOB reads on W or escale!).
    {
        const std::array<int32_t, 8> bad_ids = {-1, NE, INT_MAX, INT_MIN, -42, NE + 99, -7, NE + 1};
        const std::array<float, 8> wts_ok = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
        std::vector<float> esc(NE, 1.5f), st_in(st_elems, 0.0f), fi(E, 0.25f);
        std::vector<float> oob_ffn(E, float_of(POISON_PRE)), oob_out(E, float_of(POISON_PRE)), oob_st(st_elems, float_of(POISON_PRE));
        std::fill(Hp, Hp + 3 * hpp, static_cast<uint16_t>(0x3F80u));
        xqdt::PlanInput in_oob{};
        in_oob.fmt = F; in_oob.ntok = 1; in_oob.n_used = xqdt::NU; in_oob.n_expert = NE;
        in_oob.E = E; in_oob.nff = NFF; in_oob.conv_w = xqdt::CONV_W; in_oob.off = OFF;
        in_oob.W = W; in_oob.estride = estride; in_oob.w_bytes = (size_t)NE * estride;
        in_oob.ids = bad_ids.data(); in_oob.ids_elems = xqdt::NU;
        in_oob.Hp = Hp; in_oob.hpp = hpp; in_oob.hp_elems = 3 * hpp;
        in_oob.escale = esc.data(); in_oob.escale_elems = NE;
        in_oob.wts = wts_ok.data(); in_oob.wts_elems = xqdt::NU;
        in_oob.st_in = st_in.data(); in_oob.st_in_elems = st_elems;
        in_oob.st_out = oob_st.data(); in_oob.st_out_elems = st_elems;
        in_oob.cw = cw.data(); in_oob.cw_elems = 4 * (size_t)E;
        in_oob.scale = scale;
        in_oob.ffn_out = oob_ffn.data(); in_oob.ffn_out_elems = E;
        in_oob.fi = fi.data(); in_oob.fi_elems = E;
        in_oob.out = oob_out.data(); in_oob.out_elems = E;
        run_fused_host<F>(xqdt::Plan::make(in_oob), MUT_NONE);
        for (int c = 0; c < E; ++c) {
            CHECK(bits_of(oob_ffn[c]) == bits_of(0.0f) && bits_of(oob_out[c]) == bits_of(0.25f),
                  "fmt=%d OOB router IDs did not cleanly zero-contribute at c=%d", F, c);
        }
    }
}

} // namespace

int main() {
#ifdef INK_NO_FMA
    std::puts("test_xq_down_tail build: INK_NO_FMA");
#else
    std::puts("test_xq_down_tail build: fma");
#endif
    test_build_canary();
    test_geometry_and_schedule();
    test_plan_validation();

    uint64_t digest = fnv1a64_init();
    std::array<int, MUT_COUNT> mut_caught{};
    run_format_suite<xqdt::F_Q5_0>(digest, mut_caught);
    run_format_suite<xqdt::F_IQ4_NL>(digest, mut_caught);

    int caught = 0;
    for (int m = 1; m < MUT_COUNT; ++m) {
        CHECK(mut_caught[m] > 0, "mutant %d (%s) was NOT detected!", m, MUT_NAME[m]);
        if (mut_caught[m] > 0) ++caught;
        std::printf("  T5 mutant %2d %-52s caught on %2d/16 scenarios\n", m, MUT_NAME[m], mut_caught[m]);
    }
    std::printf("T4 oracle Q5_0 + IQ4_NL: DIGEST=%016llx\n", static_cast<unsigned long long>(digest));
    std::printf("T5 sensitivity: %d/%d mutants caught\n", caught, MUT_COUNT - 1);
    std::printf("test_xq_down_tail: %lld checks, %d failures -> %s\n", checks, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
