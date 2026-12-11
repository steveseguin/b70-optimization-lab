// test_xmx_q_slm.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for Win #52B (src/xmx_q_slm.hpp).
// Note: like xq::XFullQ, XSmallQSlm uses explicit std::fma / sycl::fma + DPAS (no formats.hpp mac()),
// so -DINK_NO_FMA exercises the exact same arithmetic path and produces bit-identical digests.
// Compile & run in BOTH FMA and -DINK_NO_FMA modes:
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror tools/test_xmx_q_slm.cpp -o /tmp/test_xmx_q_slm && /tmp/test_xmx_q_slm
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -DINK_NO_FMA tools/test_xmx_q_slm.cpp -o /tmp/test_xmx_q_slm_nf && /tmp/test_xmx_q_slm_nf

#define INK_XQS_HOST_ONLY 1
#include "../src/xmx_q_slm.hpp"
#undef INK_XQS_HOST_ONLY

#if defined(INK_XQS_UNROLL)
#error "Macro leaked from xmx_q_slm.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace xqs = ink::xqs;

namespace {

int g_pass = 0, g_fail = 0;
uint64_t g_digest = 14695981039346656037ull;

void check(bool cond, const char *what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

template <class Fn>
void expect_throw(Fn &&fn, const char *what) {
    try {
        fn();
        ++g_fail;
        std::fprintf(stderr, "FAIL (did not throw invalid_argument): %s\n", what);
    } catch (const std::invalid_argument &) {
        ++g_pass;
    } catch (const std::exception &e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL (wrong exception '%s'): %s\n", e.what(), what);
    }
}

void mix_bytes(const void *p, size_t n) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        g_digest ^= static_cast<uint64_t>(b[i]);
        g_digest *= 1099511628211ull;
    }
}

template <class T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T *ptr = nullptr;
    size_t count = 0;
    void alloc(size_t n, size_t align = 64) {
        count = n;
        raw.assign(n * sizeof(T) + align + 64u, 0u);
        const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t aligned = (base + align - 1u) & ~(align - 1u);
        ptr = reinterpret_cast<T *>(aligned);
    }
    T *data() { return ptr; }
    const T *data() const { return ptr; }
    size_t size() const { return count; }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

// Independent sequential reference mirror of xq::XFullQ<F, 8, 0> (single loop b = 0..nb-1 with (b&7)==7 || b==nb-1 fold).
template <int F>
void ref_xfull_q_gu(const xqs::SmallQSlmGuArgs &a) {
    using LF = xqs::Lay<F>;
    const int nt = a.g.ntiles[0];
    const int nb = a.cols / 32;
    const int nrb = a.nff / 16;
    std::array<uint32_t, 1024> lut{};
    const int lut_n = LF::HB ? 1024 : 256;
    for (int i = 0; i < lut_n; ++i) lut[static_cast<size_t>(i)] = xqs::lut_pair<F>(i);

    for (int t = 0; t < a.tiles && t < nt; ++t) {
        const int cnt = a.g.tile_n[t];
        const int hp_s0 = a.g.tile_s0[t];
        const int s0 = a.one ? 0 : hp_s0;
        const int e = a.g.tile_exp[t];
        const uint8_t *We = a.W + static_cast<size_t>(e) * a.estride;
        const bool sc = (a.escale != nullptr);
        const float es = sc ? a.escale[e] : 1.0f;

        for (int rbk = 0; rbk < nrb; ++rbk) {
            const uint8_t *w[2] = {We + static_cast<size_t>(rbk) * LF::rb16(a.cols),
                                   We + static_cast<size_t>(nrb + rbk) * LF::rb16(a.cols)};
            for (int r = 0; r < cnt; ++r) {
                const int tok = (a.one || !LF::KQ) ? 0 : (a.slots[hp_s0 + r] / a.xdiv);
                const size_t prow = a.one ? 0u : static_cast<size_t>(s0 + r);
                for (int ln = 0; ln < 16; ++ln) {
                    float tot[2] = {0.0f, 0.0f};
                    for (int br = 0; br < 2; ++br) {
                        float gs = 0.0f;
                        for (int b = 0; b < nb; ++b) {
                            const auto rq = xqs::host::fetch_host<F>(w[br] + LF::unit(b), LF::GD ? (w[br] + LF::garea(b)) : nullptr, ln);
                            float s_f = 0.0f, nm_f = 0.0f;
                            xqs::host::scale_host<F>(rq, s_f, nm_f);
                            float c = 0.0f;
                            for (int h = 0; h < 2; ++h) {
                                uint32_t bw[8];
                                const uint32_t lo = rq.c[2 * h], hi = rq.c[2 * h + 1], h16 = rq.hb >> (16 * h);
                                for (int j = 0; j < 8; ++j) {
                                    uint32_t idx = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
                                    if constexpr (LF::HB) idx |= ((h16 >> (2 * j)) & 3u) << 8;
                                    bw[j] = lut[idx];
                                }
                                const uint16_t *pa = a.P + prow * static_cast<size_t>(a.cols) + static_cast<size_t>(2 * b + h) * 16u;
                                c = xqs::host::dpas16_host(pa, bw, c);
                                c = xqs::host::dpas16_host(pa + a.pp, bw, c);
                                c = xqs::host::dpas16_host(pa + 2u * a.pp, bw, c);
                            }
                            gs = std::fma(s_f, c, gs);
                            if constexpr (LF::KQ) {
                                gs = std::fma(nm_f, a.X[static_cast<size_t>(tok) * static_cast<size_t>(nb) + static_cast<size_t>(b)], gs);
                            }
                            if ((b & 7) == 7 || b == nb - 1) {
                                tot[br] = tot[br] + gs;
                                gs = 0.0f;
                            }
                        }
                    }
                    const float v = xqs::host::act_host(tot[0], tot[1], es, sc, a.beta, a.lb);
                    xqs::host::split3_store_host(v, a.Hp + static_cast<size_t>(hp_s0 + r) * static_cast<size_t>(a.nff) +
                                                        static_cast<size_t>(rbk) * 16u + static_cast<size_t>(ln),
                                                 a.hpp);
                }
            }
        }
    }
}

// Independent sequential reference mirror of xq::XFullQ<F, 8, 1> (down).
template <int F>
void ref_xfull_q_dn(const xqs::SmallQSlmDnArgs &a) {
    using LF = xqs::Lay<F>;
    const int nt = a.g.ntiles[0];
    const int nb = a.cols / 32;
    const int nblk = a.E / 16;
    std::array<uint32_t, 1024> lut{};
    const int lut_n = LF::HB ? 1024 : 256;
    for (int i = 0; i < lut_n; ++i) lut[static_cast<size_t>(i)] = xqs::lut_pair<F>(i);

    for (int t = 0; t < a.tiles && t < nt; ++t) {
        const int cnt = a.g.tile_n[t];
        const int slot_s0 = a.g.tile_s0[t];
        const int s0 = a.one ? 0 : slot_s0;
        const int e = a.g.tile_exp[t];
        const uint8_t *We = a.W + static_cast<size_t>(e) * a.estride;

        for (int bk = 0; bk < nblk; ++bk) {
            const uint8_t *w = We + static_cast<size_t>(bk) * LF::rb16(a.cols);
            for (int r = 0; r < cnt; ++r) {
                const int orig_slot = a.slots[slot_s0 + r];
                if (orig_slot < 0 || orig_slot >= a.y_rows) continue;
                const size_t prow = a.one ? 0u : static_cast<size_t>(s0 + r);
                for (int ln = 0; ln < 16; ++ln) {
                    float tot = 0.0f, gs = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const auto rq = xqs::host::fetch_host<F>(w + LF::unit(b), nullptr, ln);
                        float s_f = 0.0f, nm_f = 0.0f;
                        xqs::host::scale_host<F>(rq, s_f, nm_f);
                        float c = 0.0f;
                        for (int h = 0; h < 2; ++h) {
                            uint32_t bw[8];
                            const uint32_t lo = rq.c[2 * h], hi = rq.c[2 * h + 1], h16 = rq.hb >> (16 * h);
                            for (int j = 0; j < 8; ++j) {
                                uint32_t idx = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
                                if constexpr (LF::HB) idx |= ((h16 >> (2 * j)) & 3u) << 8;
                                bw[j] = lut[idx];
                            }
                            const uint16_t *pa = a.P + prow * static_cast<size_t>(a.cols) + static_cast<size_t>(2 * b + h) * 16u;
                            c = xqs::host::dpas16_host(pa, bw, c);
                            c = xqs::host::dpas16_host(pa + a.pp, bw, c);
                            c = xqs::host::dpas16_host(pa + 2u * a.pp, bw, c);
                        }
                        gs = std::fma(s_f, c, gs);
                        if ((b & 7) == 7 || b == nb - 1) {
                            tot = tot + gs;
                            gs = 0.0f;
                        }
                    }
                    a.Y[static_cast<size_t>(orig_slot) * static_cast<size_t>(a.ldy) + static_cast<size_t>(bk * 16 + ln)] = tot;
                }
            }
        }
    }
}

template <int F>
void fill_xq_weights(uint8_t *W, size_t estride, int ne, int nblk, int cols, uint64_t seed) {
    using LF = xqs::Lay<F>;
    std::mt19937_64 rng(seed);
    const uint16_t fp16_pool[8] = {0x2800u, 0x2c00u, 0x3000u, 0x3400u, 0xac00u, 0xb000u, 0x0001u, 0x8000u};
    const int nb = cols / 32;
    const size_t r16 = LF::rb16(cols);
    for (int e = 0; e < ne; ++e) {
        uint8_t *We = W + static_cast<size_t>(e) * estride;
        for (size_t i = 0; i < estride; ++i) We[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int bk = 0; bk < nblk; ++bk) {
            uint8_t *blk = We + static_cast<size_t>(bk) * r16;
            for (int b = 0; b < nb; ++b) {
                uint8_t *u = blk + LF::unit(b);
                uint8_t *rd = u + LF::RD0;
                if constexpr (F == xqs::F_Q5_0 || F == xqs::F_IQ4_NL) {
                    for (int ln = 0; ln < 16; ++ln) {
                        const uint16_t d = fp16_pool[(rng() + static_cast<uint64_t>(b + ln)) & 7u];
                        rd[2 * ln] = static_cast<uint8_t>(d & 0xFFu);
                        rd[2 * ln + 1] = static_cast<uint8_t>(d >> 8);
                    }
                } else if constexpr (F == xqs::F_Q4_K || F == xqs::F_Q5_K) {
                    for (int ln = 0; ln < 16; ++ln) {
                        rd[2 * ln] = static_cast<uint8_t>(rng() & 0x3Fu);
                        rd[2 * ln + 1] = static_cast<uint8_t>(rng() & 0x3Fu);
                    }
                    if ((b & 7) == 0) {
                        uint8_t *ga = blk + LF::garea(b);
                        for (int ln = 0; ln < 16; ++ln) {
                            const uint16_t d = fp16_pool[(rng() + static_cast<uint64_t>(ln)) & 7u];
                            const uint16_t dm = fp16_pool[(rng() + static_cast<uint64_t>(ln + 3)) & 7u];
                            ga[4 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
                            ga[4 * ln + 1] = static_cast<uint8_t>(d >> 8);
                            ga[4 * ln + 2] = static_cast<uint8_t>(dm & 0xFFu);
                            ga[4 * ln + 3] = static_cast<uint8_t>(dm >> 8);
                        }
                    }
                } else if constexpr (F == xqs::F_IQ4_XS) {
                    if ((b & 7) == 0) {
                        uint8_t *ga = blk + LF::garea(b);
                        for (int ln = 0; ln < 16; ++ln) {
                            const uint16_t d = fp16_pool[(rng() + static_cast<uint64_t>(ln)) & 7u];
                            ga[2 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
                            ga[2 * ln + 1] = static_cast<uint8_t>(d >> 8);
                        }
                    }
                }
            }
        }
    }
}

void test_direct_decoders_and_bounds() {
    // 1. Exhaustive direct_pair vs lut_pair bit-identity for ALL Q5_K / Q5_0 (1,024 entries) and Q4_K (256 entries)
    int q5k_diff = 0, q50_diff = 0, q4k_diff = 0;
    for (int i = 0; i < 1024; ++i) {
        const uint32_t b = static_cast<uint32_t>(i & 255);
        const uint32_t h2 = static_cast<uint32_t>(i >> 8);
        for (int j = 0; j < 8; ++j) {
            const uint32_t lo = (j < 4) ? (b << (8 * j)) : 0u;
            const uint32_t hi = (j >= 4) ? (b << (8 * (j - 4))) : 0u;
            const uint32_t h16 = h2 << (2 * j);
            q5k_diff += (xqs::direct_pair<xqs::F_Q5_K>(lo, hi, h16, j) != xqs::lut_pair<xqs::F_Q5_K>(i));
            q50_diff += (xqs::direct_pair<xqs::F_Q5_0>(lo, hi, h16, j) != xqs::lut_pair<xqs::F_Q5_0>(i));
            if (i < 256) {
                q4k_diff += (xqs::direct_pair<xqs::F_Q4_K>(lo, hi, 0u, j) != xqs::lut_pair<xqs::F_Q4_K>(i));
            }
        }
    }
    check(q5k_diff == 0 && q50_diff == 0 && q4k_diff == 0,
          "direct_pair 100% bit-identical to lut_pair for ALL Q5_K/Q5_0 (1024) & Q4_K (256)");

    // 2. slm_max_tiles exact production values (1xB70 ne=128, TP=2 ne=64, TP=4 ne=32)
    check(xqs::slm_max_tiles(64, 128) == 64 && xqs::slm_max_tiles(64, 64) == 64 && xqs::slm_max_tiles(64, 32) == 36,
          "slm_max_tiles exact for 1xB70 (64), TP=2 (64), TP=4 (36)");
    check(xqs::slm_max_tiles(32, 32) == 32 && xqs::slm_max_tiles(40, 32) == 33 && xqs::slm_max_tiles(0, 32) == 0,
          "slm_max_tiles edge cases");
}

void test_plan_validation() {
    const int ne = 4, nff = 32, E = 64, tiles = 2, p_rows = 24, hp_rows = 16;
    const size_t es_gu = static_cast<size_t>(2 * (nff / 16)) * xqs::rb16_of(xqs::F_Q5_K, xqs::GU_COLS);
    const size_t es_dn = static_cast<size_t>(E / 16) * xqs::rb16_of(xqs::F_Q5_0, xqs::DN_COLS);
    AlignedBuf<uint8_t> Wg, Wd;
    Wg.alloc(static_cast<size_t>(ne) * es_gu, 64);
    Wd.alloc(static_cast<size_t>(ne) * es_dn, 64);
    AlignedBuf<int32_t> nt, te, ts0, tn, slots;
    nt.alloc(1, 64); te.alloc(4, 64); ts0.alloc(4, 64); tn.alloc(4, 64); slots.alloc(32, 64);
    AlignedBuf<uint16_t> Pg, Hp, Pd;
    const size_t ppg = static_cast<size_t>(p_rows) * static_cast<size_t>(xqs::GU_COLS);
    const size_t hpp = static_cast<size_t>(hp_rows) * static_cast<size_t>(nff);
    const size_t ppd = static_cast<size_t>(p_rows) * static_cast<size_t>(xqs::DN_COLS);
    Pg.alloc(3u * ppg, 64); Hp.alloc(3u * hpp, 64); Pd.alloc(3u * ppd, 64);
    AlignedBuf<float> X, Esc, Y;
    X.alloc(8u * static_cast<size_t>(xqs::GU_COLS / 32), 64);
    Esc.alloc(static_cast<size_t>(ne), 64);
    Y.alloc(static_cast<size_t>(hp_rows) * static_cast<size_t>(E + 16), 64);

    xqs::SmallQSlmGuArgs ga{};
    ga.fmt = xqs::F_Q5_K; ga.W = Wg.data(); ga.estride = es_gu; ga.w_bytes = Wg.size(); ga.n_expert = ne;
    ga.cols = xqs::GU_COLS; ga.nff = nff; ga.tiles = tiles;
    ga.g = {nt.data(), te.data(), ts0.data(), tn.data(), 4u};
    ga.slots = slots.data(); ga.slots_cap = slots.size();
    ga.P = Pg.data(); ga.pp = ppg; ga.p_cap = Pg.size(); ga.p_rows = p_rows; ga.one = false;
    ga.X = X.data(); ga.x_cap = X.size(); ga.x_rows = 8; ga.xdiv = 8;
    ga.escale = Esc.data(); ga.escale_cap = Esc.size(); ga.beta = 1.0f; ga.lb = 5.0f;
    ga.Hp = Hp.data(); ga.hpp = hpp; ga.hp_cap = Hp.size(); ga.hp_rows = hp_rows;

    check(xqs::SmallQSlmGuPlan::make(ga).valid(), "valid SmallQSlmGuPlan");
    expect_throw([&] { auto s = ga; s.fmt = xqs::F_Q5_0; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject DN fmt");
    expect_throw([&] { auto s = ga; s.cols = 1152; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject cols != 2304");
    expect_throw([&] { auto s = ga; s.nff = 24; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject nff % 16 != 0");
    expect_throw([&] { auto s = ga; s.estride = es_gu - 16u; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject short estride");
    expect_throw([&] { auto s = ga; s.W = Wg.data() + 4; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject misaligned W");
    expect_throw([&] { auto s = ga; s.w_bytes = static_cast<size_t>(ne) * es_gu - 1u; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject short w_bytes");
    expect_throw([&] { auto s = ga; s.P = Pg.data() + 1; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject misaligned P");
    expect_throw([&] { auto s = ga; s.pp = ppg - 1u; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject short pp");
    expect_throw([&] { auto s = ga; s.X = nullptr; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU KQ reject null X");
    expect_throw([&] { auto s = ga; s.slots = nullptr; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU KQ !one reject null slots");
    expect_throw([&] { auto s = ga; s.beta = 0.0f; (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject beta <= 0");
    expect_throw([&] { auto s = ga; s.lb = std::numeric_limits<float>::infinity(); (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject non-finite lb");
    expect_throw([&] { auto s = ga; s.Hp = Pg.data(); s.hp_cap = Pg.size(); (void)xqs::SmallQSlmGuPlan::make(s); }, "GU reject Hp overlapping P");

    xqs::SmallQSlmDnArgs da{};
    da.fmt = xqs::F_Q5_0; da.W = Wd.data(); da.estride = es_dn; da.w_bytes = Wd.size(); da.n_expert = ne;
    da.cols = xqs::DN_COLS; da.E = E; da.tiles = tiles;
    da.g = {nt.data(), te.data(), ts0.data(), tn.data(), 4u};
    da.slots = slots.data(); da.slots_cap = slots.size();
    da.P = Pd.data(); da.pp = ppd; da.p_cap = Pd.size(); da.p_rows = p_rows; da.one = false;
    da.Y = Y.data(); da.ldy = E + 16; da.y_rows = hp_rows; da.y_cap = Y.size();

    check(xqs::SmallQSlmDnPlan::make(da).valid(), "valid SmallQSlmDnPlan");
    expect_throw([&] { auto s = da; s.fmt = xqs::F_Q5_K; (void)xqs::SmallQSlmDnPlan::make(s); }, "DN reject GU fmt");
    expect_throw([&] { auto s = da; s.cols = 2304; (void)xqs::SmallQSlmDnPlan::make(s); }, "DN reject cols != 1152");
    expect_throw([&] { auto s = da; s.E = 48; (void)xqs::SmallQSlmDnPlan::make(s); }, "DN reject E % 32 != 0");
    expect_throw([&] { auto s = da; s.ldy = E - 1; (void)xqs::SmallQSlmDnPlan::make(s); }, "DN reject ldy < E");
    expect_throw([&] { auto s = da; s.slots = nullptr; (void)xqs::SmallQSlmDnPlan::make(s); }, "DN reject null slots");
    expect_throw([&] { auto s = da; s.y_cap = static_cast<size_t>(hp_rows - 1) * static_cast<size_t>(da.ldy) + static_cast<size_t>(E) - 1u; (void)xqs::SmallQSlmDnPlan::make(s); }, "DN reject short y_cap");
    expect_throw([&] { auto s = da; s.Y = reinterpret_cast<float *>(Pd.data()); s.y_cap = Pd.size() / 2u; (void)xqs::SmallQSlmDnPlan::make(s); }, "DN reject Y overlapping P");
}

template <int F>
void test_gu_format(uint64_t seed) {
    constexpr uint16_t CANARY_U16 = 0xBEEFu;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const int ne = 3, nff = 32, cols = xqs::GU_COLS, nb = cols / 32;
    const size_t es = static_cast<size_t>(2 * (nff / 16)) * xqs::rb16_of(F, cols) + 32u; // non-minimal estride
    AlignedBuf<uint8_t> W;
    W.alloc(static_cast<size_t>(ne) * es, 64);
    fill_xq_weights<F>(W.data(), es, ne, 2 * (nff / 16), cols, seed + 17u);

    // Exercise ALL cnt in [1, 16] (including two-pass overflow counts 9..16!) plus multi-tile & escale/lb combos
    for (int cnt : {1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 15, 16}) {
        const int K = cnt + 3; // 2 tiles: tile 0 has cnt rows, tile 1 has 3 rows
        const int p_rows = K + 16;
        const size_t pp = static_cast<size_t>(p_rows) * static_cast<size_t>(cols) + 16u; // padded pp
        const size_t hpp = static_cast<size_t>(K + 4) * static_cast<size_t>(nff) + 16u;   // padded hpp with trailing canaries

        AlignedBuf<uint16_t> P, Hp_ref, Hp_got;
        P.alloc(3u * pp, 64);
        Hp_ref.alloc(3u * hpp, 64);
        Hp_got.alloc(3u * hpp, 64);
        std::fill_n(Hp_ref.data(), Hp_ref.size(), CANARY_U16);
        std::fill_n(Hp_got.data(), Hp_got.size(), CANARY_U16);

        // Populate P via split3_host and X via Neumaier-style sums (exact finite floats)
        AlignedBuf<float> X, Esc;
        X.alloc(8u * static_cast<size_t>(nb), 64);
        Esc.alloc(static_cast<size_t>(ne), 64);
        for (int e = 0; e < ne; ++e) Esc[static_cast<size_t>(e)] = 0.75f + 0.25f * static_cast<float>(e);
        for (int r = 0; r < p_rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = (r == 0 && (c % 64) == 0) ? -0.0f : dist(rng);
                xqs::host::split3_store_host(v, P.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c), pp);
            }
        }
        for (size_t i = 0; i < X.size(); ++i) X[i] = dist(rng);

        AlignedBuf<int32_t> nt, te, ts0, tn, slots;
        nt.alloc(1, 64); te.alloc(4, 64); ts0.alloc(4, 64); tn.alloc(4, 64); slots.alloc(static_cast<size_t>(K), 64);
        nt[0] = 2;
        te[0] = 1; ts0[0] = 0; tn[0] = cnt;
        te[1] = 2; ts0[1] = cnt; tn[1] = 3;
        for (int i = 0; i < K; ++i) slots[static_cast<size_t>(i)] = (i * 5) % 64; // tokens in 0..7 with xdiv=8

        for (int cfg = 0; cfg < 2; ++cfg) {
            const bool use_esc = (cfg == 1);
            const float lb = (cfg == 1) ? 5.0f : 0.0f;
            std::fill_n(Hp_ref.data(), Hp_ref.size(), CANARY_U16);
            std::fill_n(Hp_got.data(), Hp_got.size(), CANARY_U16);

            xqs::SmallQSlmGuArgs a{};
            a.fmt = F; a.W = W.data(); a.estride = es; a.w_bytes = W.size(); a.n_expert = ne;
            a.cols = cols; a.nff = nff; a.tiles = 3; // tiles > nt[0]=2 tests inactive tile guard!
            a.g = {nt.data(), te.data(), ts0.data(), tn.data(), 4u};
            a.slots = slots.data(); a.slots_cap = slots.size();
            a.P = P.data(); a.pp = pp; a.p_cap = P.size(); a.p_rows = p_rows; a.one = false;
            a.X = xqs::is_kq_fmt(F) ? X.data() : nullptr;
            a.x_cap = xqs::is_kq_fmt(F) ? X.size() : 0u;
            a.x_rows = xqs::is_kq_fmt(F) ? 8 : 0;
            a.xdiv = xqs::is_kq_fmt(F) ? 8 : 0;
            a.escale = use_esc ? Esc.data() : nullptr;
            a.escale_cap = use_esc ? Esc.size() : 0u;
            a.beta = 1.0f; a.lb = lb;
            a.Hp = Hp_ref.data(); a.hpp = hpp; a.hp_cap = Hp_ref.size(); a.hp_rows = K;

            ref_xfull_q_gu<F>(a);
            a.Hp = Hp_got.data();
            const auto plan = xqs::SmallQSlmGuPlan::make(a);
            xqs::host::eval_gu_host<F, 0>(plan);

            int diffs = 0, canary_err = 0;
            for (size_t i = 0; i < Hp_ref.size(); ++i) diffs += (Hp_ref[i] != Hp_got[i]);
            for (int p = 0; p < 3; ++p) {
                for (size_t i = static_cast<size_t>(K) * static_cast<size_t>(nff); i < hpp; ++i) {
                    canary_err += (Hp_got[static_cast<size_t>(p) * hpp + i] != CANARY_U16);
                }
            }
            check(diffs == 0 && canary_err == 0, "XSmallQSlmGu 0-ULP bit-exact vs XFullQ (incl. cnt=9..16 & canaries)");
            if (cnt == 9 && cfg == 1) mix_bytes(Hp_got.data(), Hp_got.size() * sizeof(uint16_t));

            // Mutation sensitivity checks on cnt=9, cfg=1 (MUT=1 part order, MUT=2 dropped KQ X sum, MUT=3 reversed fold)
            if (cnt == 9 && cfg == 1) {
                AlignedBuf<uint16_t> Hp_mut;
                Hp_mut.alloc(3u * hpp, 64);
                auto am = a; am.Hp = Hp_mut.data();

                std::fill_n(Hp_mut.data(), Hp_mut.size(), CANARY_U16);
                xqs::host::eval_gu_host<F, 1>(xqs::SmallQSlmGuPlan::make(am)); // swapped bf16 part order
                int mdiff1 = 0;
                for (size_t i = 0; i < Hp_ref.size(); ++i) mdiff1 += (Hp_ref[i] != Hp_mut[i]);
                check(mdiff1 > 0, "GU mutation MUT=1 (swapped bf16 part order) caught by 0-ULP check");

                std::fill_n(Hp_mut.data(), Hp_mut.size(), CANARY_U16);
                xqs::host::eval_gu_host<F, 3>(xqs::SmallQSlmGuPlan::make(am)); // reversed segment fold
                int mdiff3 = 0;
                for (size_t i = 0; i < Hp_ref.size(); ++i) mdiff3 += (Hp_ref[i] != Hp_mut[i]);
                check(mdiff3 > 0, "GU mutation MUT=3 (reversed fold order) caught by 0-ULP check");
                if constexpr (xqs::is_kq_fmt(F)) {
                    std::fill_n(Hp_mut.data(), Hp_mut.size(), CANARY_U16);
                    xqs::host::eval_gu_host<F, 2>(xqs::SmallQSlmGuPlan::make(am)); // dropped X sum
                    int mdiff2 = 0;
                    for (size_t i = 0; i < Hp_ref.size(); ++i) mdiff2 += (Hp_ref[i] != Hp_mut[i]);
                    check(mdiff2 > 0, "GU KQ mutation MUT=2 (dropped X block sum) caught");
                }
            }
        }
    }
}

template <int F>
void test_dn_format(uint64_t seed) {
    constexpr uint32_t CANARY_F32 = 0x7fc0deadu;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const int ne = 3, E = 64, cols = xqs::DN_COLS;
    const size_t es = static_cast<size_t>(E / 16) * xqs::rb16_of(F, cols) + 32u;
    AlignedBuf<uint8_t> W;
    W.alloc(static_cast<size_t>(ne) * es, 64);
    fill_xq_weights<F>(W.data(), es, ne, E / 16, cols, seed + 29u);

    for (int cnt : {1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 15, 16}) {
        const int K = cnt + 3;
        const int p_rows = K + 16;
        const int ldy = E + 13; // padded ldy with trailing canaries
        const size_t pp = static_cast<size_t>(p_rows) * static_cast<size_t>(cols) + 16u;

        AlignedBuf<uint16_t> P;
        P.alloc(3u * pp, 64);
        for (int r = 0; r < p_rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = (r == 0 && (c % 32) == 0) ? -0.0f : dist(rng);
                xqs::host::split3_store_host(v, P.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c), pp);
            }
        }

        AlignedBuf<int32_t> nt, te, ts0, tn, slots;
        nt.alloc(1, 64); te.alloc(4, 64); ts0.alloc(4, 64); tn.alloc(4, 64); slots.alloc(static_cast<size_t>(K), 64);
        nt[0] = 2;
        te[0] = 1; ts0[0] = 0; tn[0] = cnt;
        te[1] = 2; ts0[1] = cnt; tn[1] = 3;
        // Permuted scatter indices across [0, K-1]
        for (int i = 0; i < K; ++i) slots[static_cast<size_t>(i)] = (K - 1) - i;

        AlignedBuf<float> Y_ref, Y_got;
        Y_ref.alloc(static_cast<size_t>(K) * static_cast<size_t>(ldy), 64);
        Y_got.alloc(static_cast<size_t>(K) * static_cast<size_t>(ldy), 64);
        std::fill_n(Y_ref.data(), Y_ref.size(), std::bit_cast<float>(CANARY_F32));
        std::fill_n(Y_got.data(), Y_got.size(), std::bit_cast<float>(CANARY_F32));

        xqs::SmallQSlmDnArgs a{};
        a.fmt = F; a.W = W.data(); a.estride = es; a.w_bytes = W.size(); a.n_expert = ne;
        a.cols = cols; a.E = E; a.tiles = 3;
        a.g = {nt.data(), te.data(), ts0.data(), tn.data(), 4u};
        a.slots = slots.data(); a.slots_cap = slots.size();
        a.P = P.data(); a.pp = pp; a.p_cap = P.size(); a.p_rows = p_rows; a.one = false;
        a.Y = Y_ref.data(); a.ldy = ldy; a.y_rows = K; a.y_cap = Y_ref.size();

        ref_xfull_q_dn<F>(a);
        a.Y = Y_got.data();
        xqs::host::eval_dn_host<F, 0>(xqs::SmallQSlmDnPlan::make(a));

        int diffs = 0, canary_err = 0, poison_err = 0;
        for (int r = 0; r < K; ++r) {
            for (int c = 0; c < ldy; ++c) {
                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(ldy) + static_cast<size_t>(c);
                const uint32_t br = std::bit_cast<uint32_t>(Y_ref[idx]);
                const uint32_t bg = std::bit_cast<uint32_t>(Y_got[idx]);
                diffs += (br != bg);
                if (c < E) poison_err += (bg == CANARY_F32);
                else canary_err += (bg != CANARY_F32);
            }
        }
        check(diffs == 0 && canary_err == 0 && poison_err == 0,
              "XSmallQSlmDn 0-ULP bit-exact vs XFullQ (incl. cnt=9..16, scatter & canaries)");
        if (cnt == 9) {
            mix_bytes(Y_got.data(), Y_got.size() * sizeof(float));
            AlignedBuf<float> Y_mut;
            Y_mut.alloc(Y_ref.size(), 64);
            std::fill_n(Y_mut.data(), Y_mut.size(), std::bit_cast<float>(CANARY_F32));
            auto am = a; am.Y = Y_mut.data();
            xqs::host::eval_dn_host<F, 3>(xqs::SmallQSlmDnPlan::make(am));
            int mdiff = 0;
            for (size_t i = 0; i < Y_ref.size(); ++i)
                mdiff += (std::bit_cast<uint32_t>(Y_ref[i]) != std::bit_cast<uint32_t>(Y_mut[i]));
            check(mdiff > 0, "DN mutation MUT=3 (reversed fold order) caught by 0-ULP check");
        }
    }
}

void test_signed_zero_fold() {
    // All-zero weights (d = -0.0f) x -0.0f inputs -> strict +0.0f ascending fold must match XFullQ bit-for-bit!
    const int ne = 1, E = 32, cols = xqs::DN_COLS;
    const size_t es = static_cast<size_t>(E / 16) * xqs::rb16_of(xqs::F_Q5_0, cols);
    AlignedBuf<uint8_t> W;
    W.alloc(es, 64);
    std::memset(W.data(), 0, es);
    for (int bk = 0; bk < E / 16; ++bk) {
        uint8_t *blk = W.data() + static_cast<size_t>(bk) * xqs::rb16_of(xqs::F_Q5_0, cols);
        for (int b = 0; b < cols / 32; ++b) {
            uint8_t *rd = blk + xqs::Lay<xqs::F_Q5_0>::unit(b) + xqs::Lay<xqs::F_Q5_0>::RD0;
            for (int ln = 0; ln < 16; ++ln) { rd[2 * ln] = 0x00u; rd[2 * ln + 1] = 0x80u; } // -0.0f
        }
    }
    const size_t pp = 16u * static_cast<size_t>(cols);
    AlignedBuf<uint16_t> P;
    P.alloc(3u * pp, 64);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < cols; ++c)
            xqs::host::split3_store_host(-0.0f, P.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c), pp);

    AlignedBuf<int32_t> nt, te, ts0, tn, slots;
    nt.alloc(1, 64); te.alloc(1, 64); ts0.alloc(1, 64); tn.alloc(1, 64); slots.alloc(4, 64);
    nt[0] = 1; te[0] = 0; ts0[0] = 0; tn[0] = 4;
    for (int i = 0; i < 4; ++i) slots[static_cast<size_t>(i)] = i;

    AlignedBuf<float> Yr, Yg;
    Yr.alloc(4u * static_cast<size_t>(E), 64); Yg.alloc(4u * static_cast<size_t>(E), 64);
    xqs::SmallQSlmDnArgs a{xqs::F_Q5_0, W.data(), es, W.size(), ne, cols, E, 1,
                           {nt.data(), te.data(), ts0.data(), tn.data(), 1u},
                           slots.data(), slots.size(), P.data(), pp, P.size(), 16, false, Yr.data(), E, 4, Yr.size()};
    ref_xfull_q_dn<xqs::F_Q5_0>(a);
    a.Y = Yg.data();
    xqs::host::eval_dn_host<xqs::F_Q5_0, 0>(xqs::SmallQSlmDnPlan::make(a));
    int diffs = 0;
    for (size_t i = 0; i < Yr.size(); ++i) diffs += (std::bit_cast<uint32_t>(Yr[i]) != std::bit_cast<uint32_t>(Yg[i]));
    check(diffs == 0, "signed-zero fold matches XFullQ bit-for-bit");
}

} // namespace

int main() {
    test_direct_decoders_and_bounds();
    test_plan_validation();
    test_gu_format<xqs::F_Q5_K>(0x52B1001ull);
    test_gu_format<xqs::F_Q4_K>(0x52B2002ull);
    test_gu_format<xqs::F_IQ4_XS>(0x52B3003ull);
    test_dn_format<xqs::F_Q5_0>(0x52B4004ull);
    test_dn_format<xqs::F_IQ4_NL>(0x52B5005ull);
    test_signed_zero_fold();

    std::printf("[test_xmx_q_slm] mode=%s digest=0x%016llx PASS=%d FAIL=%d\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                (unsigned long long)g_digest, g_pass, g_fail);
    return g_fail ? 1 : 0;
}
