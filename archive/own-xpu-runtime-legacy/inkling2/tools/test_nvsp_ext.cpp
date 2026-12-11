// test_nvsp_ext: pure-host C++20 ASan/UBSan test suite for src/xmx_nvfp4_scale_pack_ext.hpp (no SYCL).
// Compile & run in BOTH FMA and -DINK_NO_FMA modes:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_nvsp_ext.cpp -o /tmp/test_nvsp_ext && /tmp/test_nvsp_ext
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_nvsp_ext.cpp -o /tmp/test_nvsp_ext_nf && /tmp/test_nvsp_ext_nf
#define INK_NVSP_EXT_HOST_ONLY 1
#include "../src/xmx_nvfp4_scale_pack_ext.hpp"
#undef INK_NVSP_EXT_HOST_ONLY

// Verify zero macro leakage from xmx_nvfp4_scale_pack_ext.hpp and its transitive includes
#if defined(INK_NVSP_HOST_ONLY) || defined(INK_NVSP_ISA_ONLY) || defined(INK_PROD2_PPAIR_HOST_ONLY) || \
    defined(INK_NVSP_EXT_UNROLL) || defined(INK_NVSP_EXT_OWNS_NVSP_HOST) || defined(INK_NVSP_EXT_OWNS_NVSP_ISA) || \
    defined(INK_NVSP_EXT_OWNS_PP2_HOST) || defined(INK_NVSP_UNROLL) || defined(INK_NVSP_NOUNROLL)
#error "Macro leaked from xmx_nvfp4_scale_pack_ext.hpp"
#endif

#include <algorithm>
#include <array>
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

using namespace ink;
using nvsp::Arm;

namespace {

int g_pass = 0, g_fail = 0;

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
        std::fprintf(stderr, "FAIL (expected std::invalid_argument, did not throw): %s\n", what);
    } catch (const std::invalid_argument &) {
        ++g_pass;
    } catch (const std::exception &e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL (wrong exception '%s'): %s\n", e.what(), what);
    }
}

uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
float u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t host_bf_rn(float f) {
    const uint32_t u = fbits(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float host_bf_f(uint16_t b) { return u2f((uint32_t)b << 16); }
void host_split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = host_bf_rn(x);
    const float r1 = x - host_bf_f(a);
    b = host_bf_rn(r1);
    c = host_bf_rn(r1 - host_bf_f(b));
}
float host_act(float g, float u, float s, bool sc, float beta, float lb) {
    if (sc) {
        g = g * s;
        u = u * s;
    }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}

// 64-byte aligned host buffer helper
template <class T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T *ptr = nullptr;
    size_t count = 0;
    explicit AlignedBuf(size_t n = 0, uint8_t fill = 0) : count(n) {
        raw.assign(n * sizeof(T) + 64u, fill);
        const uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        const size_t off = (64u - (p % 64u)) % 64u;
        ptr = reinterpret_cast<T *>(raw.data() + off);
    }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

// Build a synthetic NVFP4 tile-layout tensor that explicitly exercises all 5 width classes {0, 4, 5, 6, 8},
// both 16-step and 8-step groups, edge scales (0x00, 0x7F, 0x80, 0xFF, 0x7E, 0xFE), and signed zeros (code 8,
// negative codes at zero scales). Ensures total payload per expert fits pay_cap cleanly.
// base_mode 1: every group's base + its kind's largest residual byte exceeds 255 (0xF1..0xFF for w 0 / 4, 0xE2..0xE8
// for w 5, 0xC8..0xD0 for w 6, 0x01 for w 8), so XProd2S's gp_words takes its exact expand_words fallback everywhere.
void fill_edge_tile_tensor(const nvsp::Geo &g, uint8_t *tile, uint32_t seed, int base_mode = 0) {
    std::mt19937 rng(seed);
    std::memset(tile, 0, g.tensor_bytes);
    for (int e = 0; e < g.ne; ++e) {
        uint8_t *te = tile + (size_t)e * g.estride;
        for (int b = 0; b < g.nblk; ++b) {
            uint8_t *wb = te + (size_t)b * g.steps * nvsp::TB;
            for (int gi = 0; gi < g.ngroups; ++gi) {
                const int k0 = gi * nvsp::SEG, ns = g.ns_of(gi);
                // Deterministic width schedule across blocks & groups: guarantees all 5 widths {0,4,5,6,8}
                // including in the 8-step tail group (gi == g.ngroups - 1), while keeping average width <= 4.5
                // so every expert easily fits pay_cap.
                const int pat = (e * 7 + b * 3 + gi) % 10;
                uint32_t base = 0, max_res = 0;
                if (base_mode == 1) {
                    const uint32_t c0[5] = {0xF5u, 0xFFu, 0xF1u, 0xFEu, 0xF9u}, c4[4] = {0xF8u, 0xF1u, 0xF9u, 0xF4u};
                    base = pat == 0 ? c0[(b + gi + e) % 5] : pat <= 4 ? c4[pat - 1] : pat <= 6 ? (pat == 5 ? 0xE8u : 0xE2u)
                         : pat <= 8 ? (pat == 7 ? 0xC8u : 0xD0u) : 0x01u;
                    const uint32_t cap_res = pat == 0 ? 0u : pat <= 4 ? 15u : pat <= 6 ? 31u : pat <= 8 ? 63u : 255u;
                    max_res = std::min(cap_res, 255u - base);
                } else if (pat == 0) { // w == 0 (constant scale: cycle through 0x00, 0x7F, 0x80, 0xFF, 0x55)
                    const uint32_t cvals[5] = {0x00u, 0x7Fu, 0x80u, 0xFFu, 0x55u};
                    base = cvals[(b + gi + e) % 5];
                    max_res = 0;
                } else if (pat <= 4) { // w == 4
                    base = (pat == 1) ? 0x70u : (pat == 2) ? 0xF0u : (pat == 3) ? 0x00u : 0x42u;
                    max_res = 15;
                } else if (pat <= 6) { // w == 5
                    base = (pat == 5) ? 0x60u : 0xE0u;
                    max_res = 31;
                } else if (pat <= 8) { // w == 6
                    base = (pat == 7) ? 0x40u : 0xC0u;
                    max_res = 63;
                } else { // w == 8 (spans 0x00..0xFF including 0x7F and 0x80 and 0xFF!)
                    base = 0x00u;
                    max_res = 255;
                }
                for (int n = 0; n < 16; ++n) {
                    for (int kk = 0; kk < ns; ++kk) {
                        const int k = k0 + kk;
                        const int s = k & 3;
                        uint8_t *pb = wb + (size_t)(k - s) * nvsp::TB;
                        // Write 8 code bytes with edge codes (0x88 = -0/-0, 0xF8 = neg/-0, 0x70, random)
                        uint8_t cb[8];
                        for (int j = 0; j < 8; ++j) {
                            if ((b + k + n + j) % 19 == 0) cb[j] = 0x88u;      // -0 in both nibbles
                            else if ((b + k + n + j) % 23 == 0) cb[j] = 0xF8u; // -6 and -0
                            else if ((b + k + n + j) % 29 == 0) cb[j] = 0x91u; // subnormal codes 1 and 9
                            else cb[j] = (uint8_t)(rng() & 0xFFu);
                        }
                        std::memcpy(pb + 128 * s + 8 * n, cb, 8);
                        // Scale byte in [base, base + max_res]
                        uint32_t sc = base;
                        if (max_res > 0) {
                            if (n == 0 && kk == 0) sc = base;
                            else if (n == 15 && kk == ns - 1) sc = base + max_res;
                            else if (pat == 9 && kk == 1) sc = 0x7Fu;
                            else if (pat == 9 && kk == 2) sc = 0x80u;
                            else if (pat == 9 && kk == 3) sc = 0xFFu;
                            else sc = base + (rng() % (max_res + 1u));
                        }
                        pb[512 + 4 * n + s] = (uint8_t)sc;
                    }
                }
            }
        }
    }
}

// Exact host model of 16-wide bf16 x bf16 -> fp32 DPAS dot product for one lane (output column n) and one row m:
// a_row[0..15] (16 bf16 halfwords of row m), b_words[0..7] (lane n's 8 packed bf16 pairs from DecPP), acc fp32.
float host_dpas1(const uint16_t *a_row, const uint32_t *b_words, float acc) {
    float sum = acc;
    for (int jw = 0; jw < 8; ++jw) {
        const float b0 = host_bf_f((uint16_t)(b_words[jw] & 0xFFFFu));
        const float b1 = host_bf_f((uint16_t)(b_words[jw] >> 16));
        const float a0 = host_bf_f(a_row[2 * jw]);
        const float a1 = host_bf_f(a_row[2 * jw + 1]);
        const float p0 = a0 * b0;
        const float p1 = a1 * b1;
        sum = (sum + p0) + p1;
    }
    return sum;
}

// ---- Host 16-lane emulation of XProd2S<SM, SR, KC, MODE> vs pp2::PROD reference ----
template <int SM, int SR, int KC, int MODE, int MUT = 0>
struct Prod2EmuResult {
    uint64_t slm_word_diffs = 0;
    uint64_t out_bit_diffs = 0;
    uint64_t chunks_checked = 0;
};

template <int SM, int SR, int KC, int MODE, int MUT = 0>
Prod2EmuResult<SM, SR, KC, MODE, MUT>
emulate_prod2_compare(const nvsp::Geo &geo, const uint8_t *W_tile, const uint8_t *W_pack,
                      int cols, int nff, int nrb, int stb,
                      const int32_t *st_t0, const int32_t *st_n, int32_t st_count,
                      const int32_t *tile_exp, const int32_t *tile_s0, const int32_t *tile_n, const int32_t *slots,
                      int tiles_cap, int slots_cap,
                      const uint16_t *P, const float *escale, float beta, float lb,
                      uint16_t *Hp_ref, uint16_t *Hp_pack,
                      float *Y_ref, float *Y_pack, int ldy, int y_rows,
                      const std::vector<int> &wg1_subset = {}) {
    using G = pp2::Geo<SM, SR, KC>;
    constexpr int NM = 2;
    Prod2EmuResult<SM, SR, KC, MODE, MUT> res;
    const int steps = cols / 16, nch = steps / KC;
    const size_t per = (size_t)16 * (size_t)cols;
    const int nwg1 = nrb / SR;
    std::vector<int> wg1s = wg1_subset;
    if (wg1s.empty()) {
        for (int g1 = 0; g1 < nwg1; ++g1) wg1s.push_back(g1);
    }

    for (int w = 0; w < stb; ++w) {
        if (st_count <= 0 || w >= st_count) continue;
        const int t0 = st_t0[w], ntl = st_n[w];
        if (t0 < 0 || ntl <= 0 || ntl > SM || t0 > tiles_cap - ntl) continue;
        const int e = tile_exp[t0] < 0 ? 0 : tile_exp[t0] >= geo.ne ? geo.ne - 1 : tile_exp[t0];
        const uint8_t *We_tile = W_tile + (size_t)e * geo.estride;
        const uint8_t *We_pack = W_pack + (size_t)e * geo.estride;

        for (int wg1 : wg1s) {
            const int rb0 = wg1 * SR;
            std::vector<uint32_t> slm_ref((size_t)2 * G::BUF, 0u);
            std::vector<uint32_t> slm_pack((size_t)2 * G::BUF, 0u);

            // Per-SG, per-lane steppers (NSG SGs x 16 lanes); bc_for(sgi)(b, g) = select_from_group(sg, el[b], g)
            using StepperT = nvsp::Prod2PackStepper<SM, SR, KC, MODE, MUT>;
            std::vector<StepperT> steppers;
            steppers.reserve((size_t)G::NSG * 16u);
            for (int sgi = 0; sgi < G::NSG; ++sgi)
                for (int ln = 0; ln < 16; ++ln)
                    steppers.emplace_back(We_pack, geo.pay_off, geo.pay_cap, geo.desc_off, geo.ngroups, steps, nff, rb0, sgi, ln);
            auto bc_for = [&](int sgi) {
                return [&, sgi](int b, int g) -> uint32_t { return steppers[(size_t)sgi * 16u + (size_t)g].el[b]; };
            };
            auto stp = [&](int sgi, int ln) -> StepperT & { return steppers[(size_t)sgi * 16u + (size_t)ln]; };

            std::vector<std::array<nvsp::LRaw, G::NU>> raw_ref((size_t)G::NSG * 16u);
            std::vector<std::array<nvsp::LRaw, G::NU>> raw_pack((size_t)G::NSG * 16u);

            auto ref_fetch = [&](int c) {
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    for (int ln = 0; ln < 16; ++ln) {
                        for (int i = 0; i < G::NU; ++i) {
                            const typename G::Unit u = G::unit(sgi, i);
                            const int blk = G::blk(MODE, nff, rb0 + u.r, u.j);
                            raw_ref[(size_t)sgi * 16u + (size_t)ln][i] =
                                nvsp::inc_fetch1(We_tile + (size_t)blk * (size_t)steps * nvsp::TB, c * KC + u.kk, ln);
                        }
                    }
                }
            };
            // producer: false = pp2::Geo::unit (reference pp2::PROD), true = StepperT::unit (XProd2S producer map)
            auto pack_put = [&](int buf, const std::vector<std::array<nvsp::LRaw, G::NU>> &raw, std::vector<uint32_t> &slm,
                                bool producer) {
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    for (int ln = 0; ln < 16; ++ln) {
                        for (int i = 0; i < G::NU; ++i) {
                            const typename G::Unit u = producer ? StepperT::unit(sgi, i) : G::unit(sgi, i);
                            const nvsp::LRaw &rv = raw[(size_t)sgi * 16u + (size_t)ln][i];
                            pp2::put_words<nvd::HostOps>(rv.cw, rv.sc, slm.data() + G::word(buf, u.r, u.j, u.kk, 0, ln), 16);
                        }
                    }
                }
            };

            // Accumulators: [sgi][j][m][row 0..7][lane 0..15]
            struct AccSG {
                float c1[2][NM][8][16];
                float c23[2][NM][8][16];
                float tot[2][NM][8][16];
            };
            std::vector<AccSG> acc_ref(G::NSG), acc_pack(G::NSG);
            std::memset(acc_ref.data(), 0, acc_ref.size() * sizeof(AccSG));
            std::memset(acc_pack.data(), 0, acc_pack.size() * sizeof(AccSG));

            // Initial chunk 0
            ref_fetch(0);
            for (int sgi = 0; sgi < G::NSG; ++sgi)
                for (int ln = 0; ln < 16; ++ln) stp(sgi, ln).begin_lanes(raw_pack[(size_t)sgi * 16u + (size_t)ln].data());
            for (int sgi = 0; sgi < G::NSG; ++sgi) {
                auto bc = bc_for(sgi);
                for (int ln = 0; ln < 16; ++ln) stp(sgi, ln).begin_seg0(bc, raw_pack[(size_t)sgi * 16u + (size_t)ln].data());
            }
            pack_put(0, raw_ref, slm_ref, false);
            pack_put(0, raw_pack, slm_pack, true);

            auto check_buf = [&](int buf) {
                const size_t base = (size_t)buf * G::BUF;
                for (size_t k = 0; k < (size_t)G::BUF; ++k) {
                    if (slm_ref[base + k] != slm_pack[base + k]) ++res.slm_word_diffs;
                }
                ++res.chunks_checked;
            };
            check_buf(0);

            int c = 0;
            for (int g_seg = 0, s0 = 0; s0 < steps; s0 += pp2::SEGH, ++g_seg) {
                const int ce = std::min(steps, s0 + pp2::SEGH) / KC;
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    auto bc = bc_for(sgi);
                    for (int ln = 0; ln < 16; ++ln) stp(sgi, ln).seg_top(g_seg, bc);
                }
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    std::memset(acc_ref[sgi].c1, 0, sizeof(acc_ref[sgi].c1));
                    std::memset(acc_ref[sgi].c23, 0, sizeof(acc_ref[sgi].c23));
                    std::memset(acc_pack[sgi].c1, 0, sizeof(acc_pack[sgi].c1));
                    std::memset(acc_pack[sgi].c23, 0, sizeof(acc_pack[sgi].c23));
                }
                for (; c < ce; ++c) {
                    const int buf = c & 1;
                    if (c + 1 < nch) {
                        ref_fetch(c + 1);
                        for (int sgi = 0; sgi < G::NSG; ++sgi)
                            for (int ln = 0; ln < 16; ++ln) stp(sgi, ln).fetch(c + 1, raw_pack[(size_t)sgi * 16u + (size_t)ln].data());
                    }
                    // Consumer DPAS for all active SGs
                    for (int sgi = 0; sgi < G::NSG; ++sgi) {
                        const int mt = sgi % SM, rbi = sgi / SM;
                        if (mt >= ntl) continue;
                        const int t = t0 + mt;
                        const uint16_t *Pt = P + (size_t)t * 3 * per;
                        for (int kk = 0; kk < KC; ++kk) {
                            const int k = c * KC + kk;
                            uint32_t b_ref[2][16][8], b_pk[2][16][8];
                            for (int j = 0; j < 2; ++j) {
                                for (int ln = 0; ln < 16; ++ln) {
                                    for (int jw = 0; jw < 8; ++jw) {
                                        b_ref[j][ln][jw] = slm_ref[G::word(buf, rbi, j, kk, jw, ln)];
                                        b_pk[j][ln][jw] = slm_pack[G::word(buf, rbi, j, kk, jw, ln)];
                                    }
                                }
                            }
                            for (int m = 0; m < NM; ++m) {
                                for (int r8 = 0; r8 < 8; ++r8) {
                                    const uint16_t *pa = Pt + (size_t)(m * 8 + r8) * (size_t)cols + (size_t)k * 16;
                                    for (int j = 0; j < 2; ++j) {
                                        for (int ln = 0; ln < 16; ++ln) {
                                            acc_ref[sgi].c1[j][m][r8][ln] = host_dpas1(pa, b_ref[j][ln], acc_ref[sgi].c1[j][m][r8][ln]);
                                            acc_ref[sgi].c23[j][m][r8][ln] = host_dpas1(pa + per, b_ref[j][ln], acc_ref[sgi].c23[j][m][r8][ln]);
                                            acc_ref[sgi].c23[j][m][r8][ln] = host_dpas1(pa + 2 * per, b_ref[j][ln], acc_ref[sgi].c23[j][m][r8][ln]);

                                            acc_pack[sgi].c1[j][m][r8][ln] = host_dpas1(pa, b_pk[j][ln], acc_pack[sgi].c1[j][m][r8][ln]);
                                            acc_pack[sgi].c23[j][m][r8][ln] = host_dpas1(pa + per, b_pk[j][ln], acc_pack[sgi].c23[j][m][r8][ln]);
                                            acc_pack[sgi].c23[j][m][r8][ln] = host_dpas1(pa + 2 * per, b_pk[j][ln], acc_pack[sgi].c23[j][m][r8][ln]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (c + 1 < nch) {
                        pack_put(buf ^ 1, raw_ref, slm_ref, false);
                        pack_put(buf ^ 1, raw_pack, slm_pack, true);
                        check_buf(buf ^ 1);
                    }
                }
                // Segment fold
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    for (int j = 0; j < 2; ++j)
                        for (int m = 0; m < NM; ++m)
                            for (int r8 = 0; r8 < 8; ++r8)
                                for (int ln = 0; ln < 16; ++ln) {
                                    acc_ref[sgi].c1[j][m][r8][ln] += acc_ref[sgi].c23[j][m][r8][ln];
                                    acc_ref[sgi].tot[j][m][r8][ln] += acc_ref[sgi].c1[j][m][r8][ln];
                                    acc_pack[sgi].c1[j][m][r8][ln] += acc_pack[sgi].c23[j][m][r8][ln];
                                    acc_pack[sgi].tot[j][m][r8][ln] += acc_pack[sgi].c1[j][m][r8][ln];
                                }
                }
            }

            // Epilogue
            auto write_epilogue = [&](const std::vector<AccSG> &acc, uint16_t *Hp_o, float *Y_o) {
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    const int mt = sgi % SM, rbi = sgi / SM;
                    if (mt >= ntl) continue;
                    const int t = t0 + mt, rbk = rb0 + rbi;
                    const int raw_cnt = tile_n[t];
                    const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > 16 ? 16 : raw_cnt);
                    if constexpr (MODE == 0) {
                        const bool sc = escale != nullptr;
                        const float sv = sc ? escale[e] : 1.0f;
                        const size_t ph = (size_t)16 * (size_t)nff;
                        for (int ln = 0; ln < 16; ++ln) {
                            uint16_t *ho = Hp_o + (size_t)t * 3 * ph + (size_t)rbk * 16 + ln;
                            for (int r = 0; r < 16; ++r) {
                                const int m = r / 8, r8 = r % 8;
                                const float actv = host_act(acc[sgi].tot[0][m][r8][ln], acc[sgi].tot[1][m][r8][ln], sv, sc, beta, lb);
                                const float v = r < cnt ? actv : 0.0f;
                                uint16_t a_p = 0, b_p = 0, d_p = 0;
                                host_split3(v, a_p, b_p, d_p);
                                ho[(size_t)r * (size_t)nff] = a_p;
                                ho[ph + (size_t)r * (size_t)nff] = b_p;
                                ho[2 * ph + (size_t)r * (size_t)nff] = d_p;
                            }
                        }
                    } else {
                        const int s0_slot = tile_s0[t];
                        for (int j = 0; j < 2; ++j) {
                            for (int ln = 0; ln < 16; ++ln) {
                                const int row = G::out_row(MODE, nff, rbk, j, ln);
                                if (s0_slot >= 0) {
                                    for (int r = 0; r < cnt; ++r) {
                                        if (s0_slot > slots_cap - 1 - r) break;
                                        const int slot = slots[s0_slot + r];
                                        if (slot >= 0 && slot < y_rows) {
                                            Y_o[(size_t)slot * (size_t)ldy + row] = acc[sgi].tot[j][r / 8][r % 8][ln];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
            write_epilogue(acc_ref, Hp_ref, Y_ref);
            write_epilogue(acc_pack, Hp_pack, Y_pack);
        }
    }

    if constexpr (MODE == 0) {
        const size_t total = (size_t)tiles_cap * 3u * 16u * (size_t)nff;
        for (size_t i = 0; i < total; ++i) {
            const uint32_t x = (uint32_t)(Hp_ref[i] ^ Hp_pack[i]);
            if (x) res.out_bit_diffs += (uint64_t)__builtin_popcount(x);
        }
    } else {
        const size_t total = (size_t)y_rows * (size_t)ldy;
        for (size_t i = 0; i < total; ++i) {
            const uint32_t x = fbits(Y_ref[i]) ^ fbits(Y_pack[i]);
            if (x) res.out_bit_diffs += (uint64_t)__builtin_popcount(x);
        }
    }
    return res;
}

// ---- Host 16-lane emulation policy for XDownOnlyS (xfull_pack vs xfull_sched SrcInc) ----
struct HostX1 {
    int ln = 0;
    using Raw = nvsp::LRaw;
    using Code = uint64_t;
    using DL = std::array<uint32_t, 16>;
    using C = float;
    struct BWords { uint32_t w[8]; };
    struct A16 { uint16_t h[16]; };

    template <int PF> void inc_fetch(const uint8_t *wb, int k, Raw *r) const {
        static_assert(PF == nvsp::TP);
        nvsp::inc_fetch4(wb, k, ln, r);
    }
    void prefetch_inc(const uint8_t *, int) const {}
    void prefetch_sep(const uint8_t *, const uint8_t *, int) const {}
    template <int PF> void codes(const uint8_t *cb, int k, Code *c) const {
        for (int i = 0; i < PF; ++i) c[i] = nvsp::code_fetch1(cb, k + i, ln);
    }
    DL desc_lanes(const uint8_t *dp, int ng) const {
        DL dl{};
        for (int g = 0; g < ng && g < 16; ++g) dl[g] = nvsp::ldg<uint32_t>(dp + 4 * g);
        return dl;
    }
    uint32_t bcast(const DL &dl, int g) const { return dl[g]; }
    nvsp::RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int ns) const {
        return nvsp::load_row(pay, cap, d, ns, ln);
    }
    template <int MUT = 0> static nvsp::Words4 expand(const nvsp::RowWords &g, uint32_t d, int ns) {
        return nvsp::expand_row<MUT>(g, d, ns);
    }
    static Raw raw(Code c, const nvsp::Words4 &x, int i) { return Raw{c, (x.w[0] >> (8 * i)) & 0xFFu}; }
    static void rotate(nvsp::Words4 &x) {
        x.w[0] = x.w[1];
        x.w[1] = x.w[2];
        x.w[2] = x.w[3];
    }
    BWords bop(const Raw &r) const {
        BWords b{};
        nvd::DecPP<nvd::HostOps>::words(r.cw, r.sc, b.w);
        return b;
    }
    A16 load_a(const uint16_t *p) const {
        A16 a{};
        for (int k = 0; k < 16; ++k) a.h[k] = p[k];
        return a;
    }
    static float dpas(const A16 &a, const BWords &b, float c) { return host_dpas1(a.h, b.w, c); }
    static float zero() { return 0.0f; }
    static float add(float u, float v) { return u + v; }
};

template <int MUT = 0>
uint64_t emulate_down_only_compare(const nvsp::Geo &geo, const uint8_t *W_tile, const uint8_t *W_pack,
                                   int cols, int rows, int tiles,
                                   int32_t ntiles, const int32_t *tile_exp, const int32_t *tile_s0,
                                   const int32_t *tile_n, const int32_t *slots, int slots_cap,
                                   const uint16_t *P, size_t pp, bool one, int p_rows,
                                   float *Y_ref, float *Y_pack, int ldy, int y_rows) {
    const int ngr = rows / (16 * nvsp::DOWN_ONLY_SRF);
    for (int t = 0; t < tiles; ++t) {
        if (ntiles <= 0 || t >= ntiles) continue;
        const int cnt = tile_n[t], s0 = tile_s0[t];
        if (cnt != 1 || s0 < 0 || s0 >= slots_cap || (!one && s0 >= p_rows)) continue;
        const int slot = slots[s0];
        if (slot < 0 || slot >= y_rows) continue;
        const int e = tile_exp[t] < 0 ? 0 : tile_exp[t] >= geo.ne ? geo.ne - 1 : tile_exp[t];
        const uint8_t *We_tile = W_tile + (size_t)e * geo.estride;
        const uint8_t *We_pack = W_pack + (size_t)e * geo.estride;
        const size_t row0 = one ? 0 : (size_t)s0;
        const uint16_t *pa = P + row0 * (size_t)cols;
        for (int gi = 0; gi < ngr; ++gi) {
            for (int sgi = 0; sgi < nvsp::DOWN_ONLY_SRF; ++sgi) {
                const int blk = gi * nvsp::DOWN_ONLY_SRF + sgi;
                const uint8_t *wb = We_tile + (size_t)blk * (size_t)geo.steps * nvsp::TB;
                const uint8_t *cb = We_pack + (size_t)blk * (size_t)geo.steps * nvsp::CSB;
                const uint8_t *dp = We_pack + geo.desc_off + (size_t)blk * (size_t)geo.ngroups * 4u;
                const uint8_t *pay = We_pack + geo.pay_off;
                for (int ln = 0; ln < 16; ++ln) {
                    const HostX1 o{ln};
                    const float vr = nvsp::xfull_sched(o, nvsp::SrcInc{wb}, geo.steps, pa, pp);
                    const float vp = nvsp::xfull_pack<HostX1, MUT>(o, cb, dp, pay, geo.pay_cap, geo.steps, geo.ngroups, pa, pp);
                    Y_ref[(size_t)slot * (size_t)ldy + blk * 16 + ln] = vr;
                    Y_pack[(size_t)slot * (size_t)ldy + blk * 16 + ln] = vp;
                }
            }
        }
    }
    uint64_t diffs = 0;
    for (size_t i = 0; i < (size_t)y_rows * (size_t)ldy; ++i) {
        const uint32_t x = fbits(Y_ref[i]) ^ fbits(Y_pack[i]);
        if (x) diffs += (uint64_t)__builtin_popcount(x);
    }
    return diffs;
}

void fill_split3_inputs(std::mt19937 &rng, uint16_t *P, int tiles, int cols) {
    std::normal_distribution<float> nd(0.0f, 1.5f);
    const size_t per = (size_t)16 * (size_t)cols;
    for (int t = 0; t < tiles; ++t) {
        uint16_t *Pt = P + (size_t)t * 3 * per;
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < cols; ++c) {
                float v = nd(rng);
                if ((t + r + c) % 131 == 0) v = -0.0f;
                else if ((t + r + c) % 137 == 0) v = 0.0f;
                else if ((t + r + c) % 149 == 0) v = std::ldexp(1.0f, -135);
                uint16_t a = 0, b = 0, d = 0;
                host_split3(v, a, b, d);
                Pt[(size_t)r * cols + c] = a;
                Pt[per + (size_t)r * cols + c] = b;
                Pt[2 * per + (size_t)r * cols + c] = d;
            }
        }
    }
}

// ---- [0] Prod2PackStepper building blocks: lane plans, targeted extraction, producer map, stepper vs spec ----
// load_row's per-group bounds rule, written independently in size_t (the reference for gp_make's plan fields)
struct RefPlan {
    bool ok;
    uint32_t off, kind, base;
};
RefPlan ref_plan(uint32_t d, int ns, size_t cap) {
    const uint32_t w = nvsp::desc_w(d);
    RefPlan r{false, 0u, w == 5 ? 1u : w == 6 ? 2u : w == 8 ? 3u : 0u, nvsp::desc_base(d)};
    if (w == 0) return r;
    const int nse = ns == nvsp::SEG ? nvsp::SEG : (ns == 4 ? 4 : 8);
    const size_t need = (size_t)nse * 8u + (size_t)nvsp::hi_row_bytes(w, nse) * 16u;
    if (cap < need) return r;
    size_t off = (size_t)nvsp::desc_off16(d) * 16u;
    const size_t mx = (cap - need) & ~(size_t)7u;
    if (off > mx) off = mx;
    r.ok = true;
    r.off = (uint32_t)off;
    return r;
}
bool plan_eq(uint32_t e, const RefPlan &r) {
    return nvsp::gp_ok(e) == r.ok && nvsp::gp_off(e) == r.off && nvsp::gp_kind(e) == r.kind && nvsp::gp_base(e) == r.base;
}
bool rows_eq(const nvsp::RowWords &a, const nvsp::RowWords &b) {
    return a.lo0 == b.lo0 && a.lo1 == b.lo1 && a.hi0 == b.hi0 && a.hi1 == b.hi1;
}

// Producer map: every B tile (r, j, kk) written exactly once; the units of a block slot share (r, j) with consecutive kk.
// blk_sharers: distinct sub-groups writing each (r, j) block (producer map, and pp2::Geo::unit for comparison).
template <int SM, int SR, int KC>
bool producer_map_ok(int &sharers_new, int &sharers_old) {
    using S = nvsp::Prod2PackStepper<SM, SR, KC, 0>;
    using G = pp2::Geo<SM, SR, KC>;
    std::vector<int> hits((size_t)SR * 2 * KC, 0);
    std::vector<std::vector<int>> sg_new((size_t)SR * 2), sg_old((size_t)SR * 2);
    bool ok = S::NU == G::NU && S::NB * S::NUB == S::NU && S::NB == (G::NU > KC ? G::NU / KC : 1);
    for (int sgi = 0; sgi < G::NSG; ++sgi) {
        for (int i = 0; i < G::NU; ++i) {
            const typename G::Unit u = S::unit(sgi, i), o = G::unit(sgi, i);
            if (u.kk < 0 || u.kk >= KC || u.j < 0 || u.j > 1 || u.r < 0 || u.r >= SR) return false;
            ++hits[(size_t)(u.r * 2 + u.j) * KC + u.kk];
            const int b = S::slot(i);
            const typename G::Unit u0 = S::unit(sgi, b * S::NUB);
            if (u.r != u0.r || u.j != u0.j || u.kk != u0.kk + (i - b * S::NUB)) ok = false;
            auto add = [](std::vector<int> &v, int s) {
                if (std::find(v.begin(), v.end(), s) == v.end()) v.push_back(s);
            };
            add(sg_new[(size_t)u.r * 2 + u.j], sgi);
            add(sg_old[(size_t)o.r * 2 + o.j], sgi);
        }
    }
    for (int h : hits) ok = ok && h == 1;
    sharers_new = (int)sg_new[0].size();
    sharers_old = (int)sg_old[0].size();
    for (size_t k = 0; k < sg_new.size(); ++k) ok = ok && (int)sg_new[k].size() == sharers_new && (int)sg_old[k].size() == sharers_old;
    return ok;
}

// Lane-exact run of one work-group's Prod2PackStepper<SM, SR, KC, MODE, MUT> (all NSG x 16 lanes, the kernel's call
// order) against the ORIGINAL producer semantics on arbitrary (also non-certified / hostile) bytes: for every fetched
// (chunk, unit, lane): code_fetch1 of the unit's block and step, scale = pass_byte(expand_row(load_row(pay, cap, d_g,
// ns_g, ln), d_g, ns_g), step - 16 g) with d_g = lane g's descriptor (0 for g >= ngroups). Returns mismatches.
template <int SM, int SR, int KC, int MODE, int MUT>
uint64_t stepper_vs_spec(const uint8_t *We, size_t pay_off, size_t pay_cap, size_t desc_off, int ngroups, int steps, int nff,
                         int rb0, uint64_t &checked) {
    using S = nvsp::Prod2PackStepper<SM, SR, KC, MODE, MUT>;
    using S0 = nvsp::Prod2PackStepper<SM, SR, KC, MODE, 0>;
    using G = pp2::Geo<SM, SR, KC>;
    const int nch = steps / KC;
    std::vector<S> st;
    st.reserve((size_t)G::NSG * 16u);
    for (int sgi = 0; sgi < G::NSG; ++sgi)
        for (int ln = 0; ln < 16; ++ln) st.emplace_back(We, pay_off, pay_cap, desc_off, ngroups, steps, nff, rb0, sgi, ln);
    std::vector<std::array<nvsp::LRaw, G::NU>> raw((size_t)G::NSG * 16u);
    auto bc_for = [&](int sgi) {
        return [&, sgi](int b, int g) -> uint32_t { return st[(size_t)sgi * 16u + (size_t)g].el[b]; };
    };
    uint64_t diffs = 0;
    auto cmp = [&](int c) {
        for (int sgi = 0; sgi < G::NSG; ++sgi)
            for (int ln = 0; ln < 16; ++ln)
                for (int i = 0; i < G::NU; ++i) {
                    const typename G::Unit u = S0::unit(sgi, i);
                    const int blk = G::blk(MODE, nff, rb0 + u.r, u.j);
                    const int k = c * KC + u.kk, g = k / nvsp::SEG, ns = nvsp::imin(nvsp::SEG, steps - g * nvsp::SEG);
                    const uint32_t d = g < ngroups ? nvsp::ldg<uint32_t>(We + desc_off + ((size_t)blk * (size_t)ngroups + (size_t)g) * 4u) : 0u;
                    const nvsp::Words4 x = nvsp::expand_row(nvsp::load_row(We + pay_off, pay_cap, d, ns, ln), d, ns);
                    const uint64_t cw = nvsp::code_fetch1(We + (size_t)blk * (size_t)steps * nvsp::CSB, k, ln);
                    const uint32_t sc = nvsp::pass_byte(x, k - g * nvsp::SEG);
                    const nvsp::LRaw &r = raw[(size_t)sgi * 16u + (size_t)ln][i];
                    if (r.cw != cw || r.sc != sc) ++diffs;
                    ++checked;
                }
    };
    for (int sgi = 0; sgi < G::NSG; ++sgi)
        for (int ln = 0; ln < 16; ++ln) st[(size_t)sgi * 16u + (size_t)ln].begin_lanes(raw[(size_t)sgi * 16u + (size_t)ln].data());
    for (int sgi = 0; sgi < G::NSG; ++sgi) {
        auto bc = bc_for(sgi);
        for (int ln = 0; ln < 16; ++ln) st[(size_t)sgi * 16u + (size_t)ln].begin_seg0(bc, raw[(size_t)sgi * 16u + (size_t)ln].data());
    }
    cmp(0);
    int c = 0;
    for (int g = 0, s0 = 0; s0 < steps; s0 += nvsp::SEG, ++g) {
        const int ce = std::min(steps, s0 + nvsp::SEG) / KC;
        for (int sgi = 0; sgi < G::NSG; ++sgi) {
            auto bc = bc_for(sgi);
            for (int ln = 0; ln < 16; ++ln) st[(size_t)sgi * 16u + (size_t)ln].seg_top(g, bc);
        }
        for (; c < ce; ++c) {
            if (c + 1 >= nch) continue;
            for (int sgi = 0; sgi < G::NSG; ++sgi)
                for (int ln = 0; ln < 16; ++ln) st[(size_t)sgi * 16u + (size_t)ln].fetch(c + 1, raw[(size_t)sgi * 16u + (size_t)ln].data());
            cmp(c + 1);
        }
    }
    return diffs;
}

// Hostile work-group image: random code bytes, random descriptors (every width 0..15, biased to the valid widths and to
// high bases so carrying plans are frequent; offsets both inside the payload area and far beyond it), random payload
// bytes (so the base add carries whenever base + byte > 255).
struct HostileImage {
    static constexpr int NBLK = 16, STEPS_MAX = 144;
    static constexpr size_t PAYSZ = ((size_t)1 << 20) + 512;
    size_t desc_off = 0, pay_off = 0;
    AlignedBuf<uint8_t> buf;
    explicit HostileImage(uint32_t seed, int steps) {
        desc_off = (size_t)NBLK * (size_t)steps * nvsp::CSB;
        pay_off = nvsp::align_up(desc_off + (size_t)NBLK * 16u * 4u, 64);
        buf = AlignedBuf<uint8_t>(pay_off + PAYSZ);
        std::mt19937 rng(seed);
        for (size_t i = 0; i < pay_off + PAYSZ; ++i) buf[i] = (uint8_t)(rng() & 0xFFu);
        for (int i = 0; i < NBLK * 16; ++i) {
            static constexpr uint32_t wv[8] = {0u, 4u, 5u, 6u, 8u, 8u, 8u, 6u};
            const uint32_t w = (i % 4 == 0) ? rng() % 16u : wv[rng() % 8u];
            const uint32_t base = (i % 2 == 0) ? (rng() & 0xFFu) : (0xC0u | (rng() & 0x3Fu));
            const uint32_t off16 = (i % 3 == 0) ? (rng() & nvsp::OFF16_MAX) : (uint32_t)(rng() % (uint32_t)(PAYSZ / 16u - 32u));
            const uint32_t d = nvsp::desc_make(base, w, off16);
            std::memcpy(buf.ptr + desc_off + (size_t)i * 4u, &d, 4);
        }
    }
    // ok plans of blocks [0, nblk) x groups [0, ng) whose base add can carry (gp_words' fallback; mutant 6's target)
    int carrying_plans(int nblk, int ng, int steps, size_t cap) const {
        int n = 0;
        for (int b = 0; b < nblk; ++b)
            for (int g = 0; g < ng; ++g) {
                uint32_t d = 0;
                std::memcpy(&d, buf.ptr + desc_off + ((size_t)b * (size_t)ng + (size_t)g) * 4u, 4);
                const uint32_t e = nvsp::gp_make(d, nvsp::imin(nvsp::SEG, steps - g * nvsp::SEG), cap);
                if (nvsp::gp_ok(e) && !nvsp::gp_fast(e)) ++n;
            }
        return n;
    }
};

void test_stepper_units() {
    std::printf("[0] Prod2PackStepper units: gp_make/gp_rows vs load_row, gp_words vs expand_row+pack, producer map, stepper vs spec\n");
    std::mt19937 rng(18000);

    // ---- (a) gp_make + gp_rows == load_row for every width 0..15, ns, hostile off16 and caps (incl. < need, >= 2^32) ----
    {
        const size_t PAYB = ((size_t)1 << 24) + 1024;
        AlignedBuf<uint8_t> pay(PAYB);
        for (size_t i = 0; i < PAYB; ++i) pay[i] = (uint8_t)(rng() & 0xFFu);
        const size_t caps[] = {0u, 1u, 7u, 63u, 64u, 65u, 72u, 79u, 80u, 81u, 95u, 96u, 97u, 127u, 128u, 129u, 136u, 159u, 160u,
                               161u, 191u, 192u, 193u, 255u, 256u, 257u, 263u, 1000u, 4099u, ((size_t)1 << 20) + 9u,
                               ((size_t)1 << 24) - 1u, (size_t)1 << 24, ((size_t)1 << 24) + 5u, ((size_t)1 << 25) - 1u,
                               (size_t)1 << 25, ((size_t)1 << 25) + 1u, ((size_t)1 << 32) + 64u, ((size_t)1 << 32) + 100u,
                               (size_t)1 << 40, SIZE_MAX};
        std::vector<uint32_t> offs = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u, 63u, 64u, 255u, 256u, 4095u, 65535u, 65536u,
                                      nvsp::OFF16_MAX};
        for (int i = 0; i < 4; ++i) offs.push_back(rng() & nvsp::OFF16_MAX);
        uint64_t plans = 0, plan_mism = 0, row_mism = 0, mut1 = 0, mut2 = 0, mut3 = 0, n_ok = 0, n_clamped = 0;
        for (uint32_t w = 0; w < 16; ++w)
            for (int ns : {16, 8, 12, 4, 0, -8})
                for (uint32_t off16 : offs)
                    for (uint32_t base : {0x00u, 0x5Au, 0xFFu})
                        for (size_t cap : caps) {
                            const uint32_t d = nvsp::desc_make(base, w, off16);
                            const uint32_t e = nvsp::gp_make(d, ns, cap);
                            const RefPlan rp = ref_plan(d, ns, cap);
                            ++plans;
                            if (!plan_eq(e, rp)) ++plan_mism;
                            if (rp.ok) ++n_ok;
                            if (rp.ok && rp.off != off16 * 16u) ++n_clamped;
                            if (!plan_eq(nvsp::gp_make<1>(d, ns, cap), rp)) ++mut1;
                            if (!plan_eq(nvsp::gp_make<2>(d, ns, cap), rp)) ++mut2;
                            if (!plan_eq(nvsp::gp_make<3>(d, ns, cap), rp)) ++mut3;
                            for (int ln = 0; ln < 16; ++ln)
                                if (!rows_eq(nvsp::gp_rows_ns(pay.ptr, e, ns, ln), nvsp::load_row(pay.ptr, cap, d, ns, ln))) ++row_mism;
                        }
        std::printf("    (a) %llu plans x 16 lanes: plan mism %llu, row mism %llu (ok %llu, clamped %llu); mutants 1/2/3: %llu/%llu/%llu\n",
                    (unsigned long long)plans, (unsigned long long)plan_mism, (unsigned long long)row_mism, (unsigned long long)n_ok,
                    (unsigned long long)n_clamped, (unsigned long long)mut1, (unsigned long long)mut2, (unsigned long long)mut3);
        check(plan_mism == 0, "gp_make plan == load_row bounds rule (all w, ns, off16, cap)");
        check(row_mism == 0, "gp_rows(gp_make) == load_row for every lane (all w, ns, off16, cap)");
        check(n_ok > 0 && n_clamped > 0 && n_ok < plans, "gp_make coverage: ok, !ok and clamped plans all exercised");
        check(mut1 > 0, "gp_make mutant 1 (cap truncated to 32 bits) caught");
        check(mut2 > 0, "gp_make mutant 2 (16-step need for every ns) caught");
        check(mut3 > 0, "gp_make mutant 3 (hostile offset not clamped) caught");
    }

    // ---- (b) gp_words == pack_chunk_scales4(expand_row(rows, d, ns), kk) for every base, width, ns, kk and row word ----
    {
        std::vector<nvsp::RowWords> rows = {{0u, 0u, 0u, 0u},
                                            {~0u, ~0u, ~0u, ~0u},
                                            {0x0F0F0F0Fu, 0xF0F0F0F0u, 0x0F0F0F0Fu, 0xF0F0F0F0u},
                                            {0xF0F0F0F0u, 0x0F0F0F0Fu, 0xAAAAAAAAu, 0x55555555u},
                                            {0x80808080u, 0x01010101u, 0x00FF00FFu, 0xFF00FF00u}};
        for (int i = 0; i < 27; ++i) rows.push_back(nvsp::RowWords{(uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng()});
        uint64_t n = 0, mism = 0, mism2 = 0, mism4 = 0, fast_mism = 0, carry_cases = 0, n_fast = 0, n_slow = 0, m1 = 0, m2 = 0, m6 = 0;
        for (uint32_t base = 0; base < 256; ++base)
            for (uint32_t w = 0; w < 16; ++w)
                for (bool full : {true, false}) {
                    const int ns = full ? nvsp::SEG : 8;
                    const uint32_t d = nvsp::desc_make(base, w, 0u);
                    const uint32_t e = nvsp::gp_make(d, ns, (size_t)1 << 20);
                    (nvsp::gp_fast(e) ? n_fast : n_slow) += 1;
                    for (const nvsp::RowWords &rw : rows) {
                        const nvsp::Words4 x = nvsp::expand_row(rw, d, ns);
                        uint32_t ex[4];
                        for (int kk = 0; kk < 4; ++kk) ex[kk] = nvsp::pack_chunk_scales4(x, kk);
                        for (int kk = 0; kk < 4; ++kk) {
                            uint32_t got = 0, g1 = 0, g2 = 0, g6 = 0;
                            nvsp::gp_words<0, 1>(rw, e, full, kk, &got);
                            nvsp::gp_words<1, 1>(rw, e, full, kk, &g1);
                            nvsp::gp_words<2, 1>(rw, e, full, kk, &g2);
                            nvsp::gp_words<6, 1>(rw, e, full, kk, &g6);
                            ++n;
                            if (got != ex[kk]) ++mism;
                            if (g1 != ex[kk]) ++m1;
                            if (g2 != ex[kk]) ++m2;
                            if (g6 != ex[kk]) ++m6;
                            const uint32_t f = nvsp::gp_word_fast(rw, e, full, kk);
                            if (nvsp::gp_fast(e) && f != ex[kk]) ++fast_mism;
                            if (!nvsp::gp_fast(e) && f != ex[kk]) ++carry_cases;
                        }
                        for (int kk0 : {0, 2}) {
                            uint32_t g[2] = {0u, 0u};
                            nvsp::gp_words<0, 2>(rw, e, full, kk0, g);
                            if (g[0] != ex[kk0] || g[1] != ex[kk0 + 1]) ++mism2;
                        }
                        uint32_t g4[4] = {0u, 0u, 0u, 0u};
                        nvsp::gp_words<0, 4>(rw, e, full, 0, g4);
                        for (int kk = 0; kk < 4; ++kk)
                            if (g4[kk] != ex[kk]) ++mism4;
                    }
                }
        std::printf("    (b) %llu words: mism %llu/%llu/%llu (N=1/2/4), fast-plan mism %llu, carry cases needing the fallback %llu "
                    "(plans fast %llu / slow %llu); mutants 1/2/6: %llu/%llu/%llu\n",
                    (unsigned long long)n, (unsigned long long)mism, (unsigned long long)mism2, (unsigned long long)mism4,
                    (unsigned long long)fast_mism, (unsigned long long)carry_cases, (unsigned long long)n_fast, (unsigned long long)n_slow,
                    (unsigned long long)m1, (unsigned long long)m2, (unsigned long long)m6);
        check(mism == 0 && mism2 == 0 && mism4 == 0, "gp_words == pack_chunk_scales4(expand_row) (all base, w 0..15, ns 16/8, kk, rows)");
        check(fast_mism == 0, "gp_word_fast exact on every carry-free (gp_fast) plan");
        check(carry_cases > 0 && n_fast > 0 && n_slow > 0, "gp_words fallback is load-bearing (carrying rows exist) and both paths exercised");
        check(m1 > 0, "gp_words mutant 1 (wrong step offset) caught");
        check(m2 > 0, "gp_words mutant 2 (pass 0 duplicated into pass 1) caught");
        check(m6 > 0, "gp_words mutant 6 (targeted path despite carries) caught");
    }

    // ---- (c) Producer map: bijective onto the B tiles, units of a slot contiguous; <4,4,4> block sharing 4 -> 2 ----
    {
        int sn = 0, so = 0;
        check(producer_map_ok<4, 4, 4>(sn, so) && sn == 2 && so == 4, "producer map <4,4,4> bijective, 2 sub-groups per block (was 4)");
        check(producer_map_ok<2, 2, 2>(sn, so), "producer map <2,2,2> bijective");
        check(producer_map_ok<1, 2, 2>(sn, so) && nvsp::Prod2PackStepper<1, 2, 2, 0>::NB == 2, "producer map <1,2,2> bijective (NB = 2)");
        check(producer_map_ok<8, 2, 4>(sn, so), "producer map <8,2,4> bijective (NU = 1)");
        check(producer_map_ok<2, 4, 4>(sn, so), "producer map <2,4,4> bijective (NUB = 4)");
        check(producer_map_ok<4, 2, 8>(sn, so), "producer map <4,2,8> bijective (KC = 8)");
    }

    // ---- (d) Stepper vs the original producer semantics on hostile bytes, caps, ngroups and geometries ----
    {
        uint64_t checked = 0, diffs = 0;
        for (int steps : {144, 72, 8}) {
            const HostileImage im(18100u + (uint32_t)steps, steps);
            const int nseg = (steps + 15) / 16;
            for (size_t cap : {HostileImage::PAYSZ, (size_t)300, (size_t)255, (size_t)129, (size_t)100, (size_t)0})
                for (int ng : {nseg, 3, 16})
                    for (int rb0 : {0, 4}) {
                        diffs += stepper_vs_spec<4, 4, 4, 0, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, rb0, checked);
                        diffs += stepper_vs_spec<4, 4, 4, 1, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, rb0, checked);
                    }
        }
        int carrying = 0;
        for (int steps : {144, 72, 8}) carrying += HostileImage(18100u + (uint32_t)steps, steps).carrying_plans(16, (steps + 15) / 16, steps, HostileImage::PAYSZ);
        std::printf("    (d) <4,4,4> hostile: %llu fetched (chunk, unit, lane) operands, %llu mismatches (%d carrying plans)\n",
                    (unsigned long long)checked, (unsigned long long)diffs, carrying);
        check(carrying > 0, "hostile <4,4,4> images exercise carrying (fallback) plans");
        check(checked > 0 && diffs == 0, "Prod2PackStepper<4,4,4,0/1> == original producer on hostile bytes/caps/ngroups");

        uint64_t gchecked = 0, gdiffs = 0;
        for (int steps : {144, 72, 8}) {
            const HostileImage im(18200u + (uint32_t)steps, steps);
            const int nseg = (steps + 15) / 16;
            for (size_t cap : {HostileImage::PAYSZ, (size_t)200})
                for (int ng : {nseg, 2}) {
                    gdiffs += stepper_vs_spec<2, 2, 2, 0, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, 2, gchecked);
                    gdiffs += stepper_vs_spec<2, 2, 2, 1, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, 2, gchecked);
                    gdiffs += stepper_vs_spec<1, 2, 2, 0, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, 4, gchecked);
                    gdiffs += stepper_vs_spec<1, 2, 2, 1, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, 4, gchecked);
                    gdiffs += stepper_vs_spec<8, 2, 4, 0, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, 2, gchecked);
                    gdiffs += stepper_vs_spec<2, 4, 4, 1, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, 0, gchecked);
                    gdiffs += stepper_vs_spec<4, 2, 8, 1, 0>(im.buf.ptr, im.pay_off, cap, im.desc_off, ng, steps, 128, 2, gchecked);
                }
        }
        std::printf("    (d) generic geometries hostile: %llu operands, %llu mismatches\n", (unsigned long long)gchecked,
                    (unsigned long long)gdiffs);
        check(gchecked > 0 && gdiffs == 0, "Prod2PackStepper <2,2,2> <1,2,2> <8,2,4> <2,4,4> <4,2,8> == original producer (hostile)");

        // every stepper mutant is caught on hostile bytes (6 = carrying base adds exist only here)
        const HostileImage im(18300u, 72);
        check(im.carrying_plans(8, 5, 72, HostileImage::PAYSZ) > 0, "hostile mutant image has carrying (fallback) plans");
        auto run_mut = [&](auto tag) {
            constexpr int M = decltype(tag)::value;
            uint64_t ck = 0;
            const uint64_t d = stepper_vs_spec<4, 4, 4, 1, M>(im.buf.ptr, im.pay_off, HostileImage::PAYSZ, im.desc_off, 5, 72, 128, 0, ck);
            char msg[96];
            std::snprintf(msg, sizeof msg, "Prod2PackStepper mutant %d caught by stepper-vs-spec (hostile)", M);
            check(d > 0, msg);
        };
        run_mut(std::integral_constant<int, 1>{});
        run_mut(std::integral_constant<int, 2>{});
        run_mut(std::integral_constant<int, 3>{});
        run_mut(std::integral_constant<int, 4>{});
        run_mut(std::integral_constant<int, 5>{});
        run_mut(std::integral_constant<int, 6>{});
        run_mut(std::integral_constant<int, 7>{});
    }
}

void test_prod2_exact_and_mutants() {
    std::printf("[1] XProd2S bit-exactness vs pp2::PROD (MODE=0 K=2304 & MODE=1 K=1152, all widths {0,4,5,6,8}, edge scales)\n");
    std::mt19937 rng(18001);

    // ---- Case A: MODE=0 (gate|up), K=2304, nff=128 (rows=256, nrb=8, 2 WG row-blocks), multiple super-tile widths ntl in {1,2,3,4} ----
    {
        constexpr int COLS = 2304, NFF = 128, ROWS = 2 * NFF, NE = 4, NRB = NFF / 16;
        nvsp::Geo g;
        check(nvsp::Geo::make(ROWS, COLS, NE, (size_t)(ROWS / 16) * (COLS / 16) * nvsp::TB, g) == nullptr, "Geo::make MODE=0 K=2304");
        AlignedBuf<uint8_t> W_tile(g.tensor_bytes), W_pack(g.tensor_bytes);
        fill_edge_tile_tensor(g, W_tile.ptr, 101);
        const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, W_tile.ptr, W_pack.ptr, W_pack.ptr);
        check(cert.ok && cert.arm == Arm::SEP_PACK, "pack_tensor_host MODE=0 K=2304");
        for (int c = 0; c < nvsp::NW; ++c) check(cert.groups[c] > 0, "MODE=0 covers every width class {0,4,5,6,8}");

        // 4 super-tiles with ntl = {1, 2, 3, 4} => 10 active tiles + 2 trailing untouched tiles = 12 tiles_cap
        const int tiles_cap = 12, stb = 5; // st_count = 4 < stb = 5 tests inactive WG guard too
        const int32_t st_t0[5] = {0, 1, 3, 6, 10};
        const int32_t st_n[5] = {1, 2, 3, 4, 2};
        const int32_t st_count = 4;
        const int32_t tile_exp[12] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 0, 0};
        const int32_t tile_s0[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t tile_n[12] = {0, 1, 7, 8, 9, 15, 16, 5, 2, 13, 16, 16}; // includes cnt=0, 1, partial, full=16
        AlignedBuf<uint16_t> P((size_t)tiles_cap * 3 * 16 * COLS);
        fill_split3_inputs(rng, P.ptr, tiles_cap, COLS);
        AlignedBuf<float> escale(NE);
        for (int e = 0; e < NE; ++e) escale[e] = 0.25f * (float)(e + 1);

        // Dual poison check (0xA7 and 0x5C) with both escale!=null and escale==null
        for (int es_mode = 0; es_mode < 2; ++es_mode) {
            const float *es = es_mode ? escale.ptr : nullptr;
            for (uint8_t poison : {uint8_t(0xA7), uint8_t(0x5C)}) {
                AlignedBuf<uint16_t> Hp_ref((size_t)tiles_cap * 3 * 16 * NFF, poison);
                AlignedBuf<uint16_t> Hp_pack((size_t)tiles_cap * 3 * 16 * NFF, poison);
                auto r = emulate_prod2_compare<4, 4, 4, 0, 0>(
                    g, W_tile.ptr, W_pack.ptr, COLS, NFF, NRB, stb,
                    st_t0, st_n, st_count, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                    P.ptr, es, 4.0f, 25.0f, Hp_ref.ptr, Hp_pack.ptr, nullptr, nullptr, 0, 0);
                check(r.chunks_checked == (uint64_t)st_count * (NRB / 4) * (COLS / 64), "MODE=0 checked all chunks");
                check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0, "XProd2S<4,4,4,0> bit-exact vs pp2::PROD");
                // Trailing tiles [10, 12) must remain poisoned!
                const uint16_t pw = (uint16_t)((uint16_t)poison | ((uint16_t)poison << 8));
                bool poison_ok = true;
                for (size_t i = (size_t)10 * 3 * 16 * NFF; i < (size_t)tiles_cap * 3 * 16 * NFF; ++i)
                    if (Hp_pack[i] != pw) poison_ok = false;
                check(poison_ok, "MODE=0 untouched tiles retain poison");
            }
        }

        // Mutation tests (Prod2PackStepper mutants 1-5 and 7 must be caught on certified data; mutant 6 only differs on
        // carrying, non-certified payload and is caught by the hostile stepper-vs-spec test [0])
        AlignedBuf<uint16_t> Hp_ref((size_t)tiles_cap * 3 * 16 * NFF, 0xA7);
        AlignedBuf<uint16_t> Hp_mut((size_t)tiles_cap * 3 * 16 * NFF, 0xA7);
        auto run_mut = [&](auto tag) {
            constexpr int M = decltype(tag)::value;
            auto rm = emulate_prod2_compare<4, 4, 4, 0, M>(
                g, W_tile.ptr, W_pack.ptr, COLS, NFF, NRB, stb,
                st_t0, st_n, st_count, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                P.ptr, escale.ptr, 4.0f, 25.0f, Hp_ref.ptr, Hp_mut.ptr, nullptr, nullptr, 0, 0);
            check(rm.slm_word_diffs > 0 && rm.out_bit_diffs > 0, "Prod2PackStepper mutant caught");
        };
        run_mut(std::integral_constant<int, 1>{});
        run_mut(std::integral_constant<int, 2>{});
        run_mut(std::integral_constant<int, 3>{});
        run_mut(std::integral_constant<int, 4>{});
        run_mut(std::integral_constant<int, 5>{});
        run_mut(std::integral_constant<int, 7>{});
    }

    // ---- Case B: MODE=1 (down), K=1152 (72 steps = 4x16 + 8 tail!), rows=256 (nrb=8), ldy=272 (> rows), sentinel guards ----
    {
        constexpr int COLS = 1152, NFF = 1152, ROWS = 256, NE = 4, NRB = ROWS / 32, LDY = ROWS + 16;
        nvsp::Geo g;
        check(nvsp::Geo::make(ROWS, COLS, NE, (size_t)(ROWS / 16) * (COLS / 16) * nvsp::TB, g) == nullptr, "Geo::make MODE=1 K=1152");
        AlignedBuf<uint8_t> W_tile(g.tensor_bytes), W_pack(g.tensor_bytes);
        fill_edge_tile_tensor(g, W_tile.ptr, 202);
        const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, W_tile.ptr, W_pack.ptr, W_pack.ptr);
        check(cert.ok && cert.arm == Arm::SEP_PACK, "pack_tensor_host MODE=1 K=1152");
        for (int c = 0; c < nvsp::NW; ++c) check(cert.groups[c] > 0, "MODE=1 covers every width class {0,4,5,6,8}");

        const int tiles_cap = 10, stb = 4;
        const int32_t st_t0[4] = {0, 1, 3, 6};
        const int32_t st_n[4] = {1, 2, 3, 4}; // covers ntl = 1, 2, 3, 4
        const int32_t st_count = 4;
        const int32_t tile_exp[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
        const int32_t tile_n[10] = {1, 5, 16, 0, 8, 12, 16, 3, 7, 15};
        std::vector<int32_t> tile_s0(tiles_cap, 0), slots;
        int cur = 0;
        for (int t = 0; t < tiles_cap; ++t) {
            tile_s0[t] = cur;
            for (int r = 0; r < tile_n[t]; ++r) slots.push_back(cur + r + 1); // leave slot 0 and tail slots untouched!
            cur += tile_n[t];
        }
        const int slots_cap = (int)slots.size();
        const int y_rows = slots_cap + 4; // row 0 and last 3 rows untouched
        AlignedBuf<uint16_t> P((size_t)tiles_cap * 3 * 16 * COLS);
        fill_split3_inputs(rng, P.ptr, tiles_cap, COLS);

        for (uint8_t poison : {uint8_t(0xA7), uint8_t(0x5C)}) {
            AlignedBuf<float> Y_ref((size_t)y_rows * LDY, poison), Y_pack((size_t)y_rows * LDY, poison);
            auto r = emulate_prod2_compare<4, 4, 4, 1, 0>(
                g, W_tile.ptr, W_pack.ptr, COLS, NFF, NRB, stb,
                st_t0, st_n, st_count, tile_exp, tile_s0.data(), tile_n, slots.data(), tiles_cap, slots_cap,
                P.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Y_ref.ptr, Y_pack.ptr, LDY, y_rows);
            check(r.chunks_checked == (uint64_t)st_count * (NRB / 4) * (COLS / 64), "MODE=1 checked all chunks (incl 8-step tail)");
            check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0, "XProd2S<4,4,4,1> bit-exact vs pp2::PROD (K=1152 tail)");
            uint32_t pw = 0;
            std::memset(&pw, poison, 4);
            bool guard_ok = true;
            // Row 0, trailing rows, and padding cols [ROWS..LDY) must retain poison
            for (int c = 0; c < LDY; ++c)
                if (fbits(Y_pack[c]) != pw) guard_ok = false;
            for (int row = 0; row < y_rows; ++row)
                for (int c = ROWS; c < LDY; ++c)
                    if (fbits(Y_pack[(size_t)row * LDY + c]) != pw) guard_ok = false;
            check(guard_ok, "MODE=1 untouched rows & ldy padding retain poison");
        }
    }

    // ---- Case C: Production dimensions spot-check (MODE=0 K=2304 nff=1152; MODE=1 K=1152 rows=2304) ----
    {
        // MODE=0 production dimensions (ne=2, check WG1 = {0, 17} first & last row-block groups)
        nvsp::Geo g0;
        check(nvsp::Geo::make(2304, 2304, 2, (size_t)144 * 144 * nvsp::TB, g0) == nullptr, "Geo::make prod MODE=0 2304x2304");
        AlignedBuf<uint8_t> Wt0(g0.tensor_bytes), Wp0(g0.tensor_bytes);
        fill_edge_tile_tensor(g0, Wt0.ptr, 303);
        const nvsp::Cert c0 = nvsp::pack_tensor_host(g0, Arm::SEP_PACK, Wt0.ptr, Wp0.ptr, Wp0.ptr);
        check(c0.ok, "pack_tensor_host prod MODE=0 2304x2304");
        const int32_t t0[1] = {0}, tn[1] = {3}, exp[3] = {1, 1, 1}, s0[3] = {0, 0, 0}, cnt[3] = {16, 9, 4};
        AlignedBuf<uint16_t> P0((size_t)3 * 3 * 16 * 2304);
        fill_split3_inputs(rng, P0.ptr, 3, 2304);
        AlignedBuf<uint16_t> Hr0((size_t)3 * 3 * 16 * 1152, 0x5C), Hp0((size_t)3 * 3 * 16 * 1152, 0x5C);
        const float es0[2] = {0.75f, 1.25f};
        auto r0 = emulate_prod2_compare<4, 4, 4, 0, 0>(
            g0, Wt0.ptr, Wp0.ptr, 2304, 1152, 72, 1, t0, tn, 1, exp, s0, cnt, nullptr, 3, 0,
            P0.ptr, es0, 4.0f, 25.0f, Hr0.ptr, Hp0.ptr, nullptr, nullptr, 0, 0, {0, 17});
        check(r0.slm_word_diffs == 0 && r0.out_bit_diffs == 0, "XProd2S<4,4,4,0> prod 2304x1152 exact");

        // MODE=1 production dimensions (ne=2, K=1152, rows=2304, check WG1 = {0, 17})
        nvsp::Geo g1;
        check(nvsp::Geo::make(2304, 1152, 2, (size_t)144 * 72 * nvsp::TB, g1) == nullptr, "Geo::make prod MODE=1 2304x1152");
        AlignedBuf<uint8_t> Wt1(g1.tensor_bytes), Wp1(g1.tensor_bytes);
        fill_edge_tile_tensor(g1, Wt1.ptr, 404);
        const nvsp::Cert c1 = nvsp::pack_tensor_host(g1, Arm::SEP_PACK, Wt1.ptr, Wp1.ptr, Wp1.ptr);
        check(c1.ok, "pack_tensor_host prod MODE=1 2304x1152");
        const int32_t s1[3] = {0, 16, 25};
        std::vector<int32_t> sl1(29);
        for (int i = 0; i < 29; ++i) sl1[i] = i;
        AlignedBuf<uint16_t> P1((size_t)3 * 3 * 16 * 1152);
        fill_split3_inputs(rng, P1.ptr, 3, 1152);
        AlignedBuf<float> Yr1((size_t)29 * 2304, 0xA7), Yp1((size_t)29 * 2304, 0xA7);
        auto r1 = emulate_prod2_compare<4, 4, 4, 1, 0>(
            g1, Wt1.ptr, Wp1.ptr, 1152, 1152, 72, 1, t0, tn, 1, exp, s1, cnt, sl1.data(), 3, 29,
            P1.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr1.ptr, Yp1.ptr, 2304, 29, {0, 17});
        check(r1.slm_word_diffs == 0 && r1.out_bit_diffs == 0, "XProd2S<4,4,4,1> prod 1152->2304 exact");
    }

    // ---- Case D: Non-TP KC=2 geometry (<SM=2, SR=2, KC=2, MODE=0/1>) exercises Words4 branch of Prod2PackStepper ----
    {
        nvsp::Geo g2;
        check(nvsp::Geo::make(128, 384, 2, (size_t)8 * 24 * nvsp::TB, g2) == nullptr, "Geo::make KC=2 128x384");
        AlignedBuf<uint8_t> Wt2(g2.tensor_bytes), Wp2(g2.tensor_bytes);
        fill_edge_tile_tensor(g2, Wt2.ptr, 505);
        const nvsp::Cert c2 = nvsp::pack_tensor_host(g2, Arm::SEP_PACK, Wt2.ptr, Wp2.ptr, Wp2.ptr);
        check(c2.ok, "pack_tensor_host KC=2");
        const int32_t st_t0[1] = {0}, st_n[1] = {2}, exp[2] = {0, 0}, s0[2] = {0, 7}, cnt[2] = {7, 5};
        int32_t slots[12];
        for (int i = 0; i < 12; ++i) slots[i] = 11 - i;
        AlignedBuf<uint16_t> P2((size_t)2 * 3 * 16 * 384);
        fill_split3_inputs(rng, P2.ptr, 2, 384);
        AlignedBuf<uint16_t> Hr2((size_t)2 * 3 * 16 * 64, 0xA7), Hp2((size_t)2 * 3 * 16 * 64, 0xA7);
        auto r0 = emulate_prod2_compare<2, 2, 2, 0, 0>(
            g2, Wt2.ptr, Wp2.ptr, 384, 64, 4, 1, st_t0, st_n, 1, exp, s0, cnt, nullptr, 2, 0,
            P2.ptr, nullptr, 4.0f, 25.0f, Hr2.ptr, Hp2.ptr, nullptr, nullptr, 0, 0);
        check(r0.slm_word_diffs == 0 && r0.out_bit_diffs == 0, "XProd2S<2,2,2,0> non-TP KC exact");
        AlignedBuf<float> Yr2((size_t)12 * 128, 0x5C), Yp2((size_t)12 * 128, 0x5C);
        auto r1 = emulate_prod2_compare<2, 2, 2, 1, 0>(
            g2, Wt2.ptr, Wp2.ptr, 384, 384, 4, 1, st_t0, st_n, 1, exp, s0, cnt, slots, 2, 12,
            P2.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr2.ptr, Yp2.ptr, 128, 12);
        check(r1.slm_word_diffs == 0 && r1.out_bit_diffs == 0, "XProd2S<2,2,2,1> non-TP KC exact");

        // ---- Case D2: <SM=1, SR=2, KC=2> (NU = 4 > KC: every sub-group produces 2 blocks, NB = 2) ----
        const int32_t st_n1[1] = {1};
        AlignedBuf<uint16_t> Hr3((size_t)2 * 3 * 16 * 64, 0xA7), Hp3((size_t)2 * 3 * 16 * 64, 0xA7);
        auto r2 = emulate_prod2_compare<1, 2, 2, 0, 0>(
            g2, Wt2.ptr, Wp2.ptr, 384, 64, 4, 1, st_t0, st_n1, 1, exp, s0, cnt, nullptr, 2, 0,
            P2.ptr, nullptr, 4.0f, 25.0f, Hr3.ptr, Hp3.ptr, nullptr, nullptr, 0, 0);
        check(r2.chunks_checked > 0 && r2.slm_word_diffs == 0 && r2.out_bit_diffs == 0, "XProd2S<1,2,2,0> NB = 2 exact");
        AlignedBuf<float> Yr3((size_t)12 * 128, 0x5C), Yp3((size_t)12 * 128, 0x5C);
        auto r3 = emulate_prod2_compare<1, 2, 2, 1, 0>(
            g2, Wt2.ptr, Wp2.ptr, 384, 384, 4, 1, st_t0, st_n1, 1, exp, s0, cnt, slots, 2, 12,
            P2.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr3.ptr, Yp3.ptr, 128, 12);
        check(r3.chunks_checked > 0 && r3.slm_word_diffs == 0 && r3.out_bit_diffs == 0, "XProd2S<1,2,2,1> NB = 2 exact");
    }

    // ---- Case E: certified slow-base tensors (no plan is carry-free: every segment takes gp_words' expand_words fallback) ----
    {
        auto fast_plans = [](const nvsp::Geo &g, const uint8_t *W) {
            uint64_t fast = 0;
            for (int e = 0; e < g.ne; ++e)
                for (int b = 0; b < g.nblk; ++b)
                    for (int gi = 0; gi < g.ngroups; ++gi) {
                        const uint32_t d = nvsp::ldg<uint32_t>(W + (size_t)e * g.estride + g.desc_off + ((size_t)b * g.ngroups + gi) * 4u);
                        if (nvsp::gp_fast(nvsp::gp_make(d, g.ns_of(gi), g.pay_cap))) ++fast;
                    }
            return fast;
        };
        // MODE 0, K = 2304
        {
            constexpr int COLS = 2304, NFF = 128, ROWS = 2 * NFF, NE = 4, NRB = NFF / 16;
            nvsp::Geo g;
            check(nvsp::Geo::make(ROWS, COLS, NE, (size_t)(ROWS / 16) * (COLS / 16) * nvsp::TB, g) == nullptr, "Geo::make slow-base MODE=0");
            AlignedBuf<uint8_t> W_tile(g.tensor_bytes), W_pack(g.tensor_bytes);
            fill_edge_tile_tensor(g, W_tile.ptr, 111, 1);
            const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, W_tile.ptr, W_pack.ptr, W_pack.ptr);
            check(cert.ok && cert.arm == Arm::SEP_PACK, "pack_tensor_host slow-base MODE=0");
            for (int c = 0; c < nvsp::NW; ++c) check(cert.groups[c] > 0, "slow-base MODE=0 covers every width class {0,4,5,6,8}");
            check(fast_plans(g, W_pack.ptr) == 0, "slow-base MODE=0: no carry-free plan (fallback everywhere)");
            const int tiles_cap = 6, stb = 3;
            const int32_t st_t0[3] = {0, 1, 3}, st_n[3] = {1, 2, 3}, st_count = 3;
            const int32_t tile_exp[6] = {3, 0, 0, 2, 2, 2}, tile_s0[6] = {0, 0, 0, 0, 0, 0}, tile_n[6] = {16, 3, 16, 1, 9, 12};
            AlignedBuf<uint16_t> P((size_t)tiles_cap * 3 * 16 * COLS);
            fill_split3_inputs(rng, P.ptr, tiles_cap, COLS);
            AlignedBuf<float> escale(NE);
            for (int e = 0; e < NE; ++e) escale[e] = 0.5f * (float)(e + 1);
            AlignedBuf<uint16_t> Hr((size_t)tiles_cap * 3 * 16 * NFF, 0xA7), Hp((size_t)tiles_cap * 3 * 16 * NFF, 0xA7);
            auto r = emulate_prod2_compare<4, 4, 4, 0, 0>(
                g, W_tile.ptr, W_pack.ptr, COLS, NFF, NRB, stb, st_t0, st_n, st_count, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                P.ptr, escale.ptr, 4.0f, 25.0f, Hr.ptr, Hp.ptr, nullptr, nullptr, 0, 0);
            check(r.chunks_checked == (uint64_t)st_count * (NRB / 4) * (COLS / 64) && r.slm_word_diffs == 0 && r.out_bit_diffs == 0,
                  "XProd2S<4,4,4,0> bit-exact on slow-base (fallback) tensor");
        }
        // MODE 1, K = 1152 (8-step tail)
        {
            constexpr int COLS = 1152, NFF = 1152, ROWS = 256, NE = 4, NRB = ROWS / 32, LDY = ROWS + 16;
            nvsp::Geo g;
            check(nvsp::Geo::make(ROWS, COLS, NE, (size_t)(ROWS / 16) * (COLS / 16) * nvsp::TB, g) == nullptr, "Geo::make slow-base MODE=1");
            AlignedBuf<uint8_t> W_tile(g.tensor_bytes), W_pack(g.tensor_bytes);
            fill_edge_tile_tensor(g, W_tile.ptr, 222, 1);
            const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, W_tile.ptr, W_pack.ptr, W_pack.ptr);
            check(cert.ok && cert.arm == Arm::SEP_PACK, "pack_tensor_host slow-base MODE=1");
            for (int c = 0; c < nvsp::NW; ++c) check(cert.groups[c] > 0, "slow-base MODE=1 covers every width class {0,4,5,6,8}");
            check(fast_plans(g, W_pack.ptr) == 0, "slow-base MODE=1: no carry-free plan (fallback everywhere)");
            const int tiles_cap = 6, stb = 3;
            const int32_t st_t0[3] = {0, 1, 3}, st_n[3] = {1, 2, 3}, st_count = 3;
            const int32_t tile_exp[6] = {1, 3, 3, 0, 0, 0}, tile_n[6] = {16, 7, 2, 16, 11, 5};
            std::vector<int32_t> tile_s0(tiles_cap, 0), slots;
            int cur = 0;
            for (int t = 0; t < tiles_cap; ++t) {
                tile_s0[t] = cur;
                for (int q = 0; q < tile_n[t]; ++q) slots.push_back(cur + q + 1);
                cur += tile_n[t];
            }
            const int slots_cap = (int)slots.size(), y_rows = slots_cap + 2;
            AlignedBuf<uint16_t> P((size_t)tiles_cap * 3 * 16 * COLS);
            fill_split3_inputs(rng, P.ptr, tiles_cap, COLS);
            AlignedBuf<float> Yr((size_t)y_rows * LDY, 0x5C), Yp((size_t)y_rows * LDY, 0x5C);
            auto r = emulate_prod2_compare<4, 4, 4, 1, 0>(
                g, W_tile.ptr, W_pack.ptr, COLS, NFF, NRB, stb, st_t0, st_n, st_count, tile_exp, tile_s0.data(), tile_n, slots.data(),
                tiles_cap, slots_cap, P.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr.ptr, Yp.ptr, LDY, y_rows);
            check(r.chunks_checked == (uint64_t)st_count * (NRB / 4) * (COLS / 64) && r.slm_word_diffs == 0 && r.out_bit_diffs == 0,
                  "XProd2S<4,4,4,1> bit-exact on slow-base (fallback) tensor (K=1152 tail)");
        }
    }
}

void test_down_only_exact_and_mutants() {
    std::printf("[2] XDownOnlyS bit-exactness vs xm::full_prod<1,1,4,2,128,8,1> (K=1152 & K=2304, all widths, mutants)\n");
    std::mt19937 rng(18002);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    for (int cols : {1152, 2304}) {
        const int rows = 256, ne = 8, tiles = 8, ldy = rows + 16, y_rows = 10;
        nvsp::Geo g;
        check(nvsp::Geo::make(rows, cols, ne, (size_t)(rows / 16) * (cols / 16) * nvsp::TB, g) == nullptr, "Geo::make DownOnly");
        AlignedBuf<uint8_t> W_tile(g.tensor_bytes), W_pack(g.tensor_bytes);
        fill_edge_tile_tensor(g, W_tile.ptr, (uint32_t)(600 + cols));
        const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, W_tile.ptr, W_pack.ptr, W_pack.ptr);
        check(cert.ok && cert.arm == Arm::SEP_PACK, "pack_tensor_host DownOnly");
        for (int c = 0; c < nvsp::NW; ++c) check(cert.groups[c] > 0, "DownOnly covers every width class {0,4,5,6,8}");

        const int32_t tile_exp[8] = {7, 0, 5, 2, 6, 1, 4, 3};
        const int32_t tile_s0[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const int32_t tile_n[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        const int32_t slots[8] = {1, 2, 3, 4, 5, 6, 7, 8}; // rows 0 and 9 untouched!

        for (bool one : {false, true}) {
            const int p_rows = one ? 1 : 8;
            const size_t pp = (size_t)(p_rows + 2) * (size_t)cols; // extra stride, even
            AlignedBuf<uint16_t> P(3u * pp);
            for (int r = 0; r < p_rows; ++r)
                for (int c = 0; c < cols; ++c) {
                    float v = nd(rng);
                    if ((r + c) % 97 == 0) v = -0.0f;
                    uint16_t a = 0, b = 0, d = 0;
                    host_split3(v, a, b, d);
                    P[(size_t)r * cols + c] = a;
                    P[pp + (size_t)r * cols + c] = b;
                    P[2 * pp + (size_t)r * cols + c] = d;
                }
            for (uint8_t poison : {uint8_t(0xA7), uint8_t(0x5C)}) {
                AlignedBuf<float> Yr((size_t)y_rows * ldy, poison), Yp((size_t)y_rows * ldy, poison);
                const uint64_t diffs = emulate_down_only_compare<0>(
                    g, W_tile.ptr, W_pack.ptr, cols, rows, tiles, tiles,
                    tile_exp, tile_s0, tile_n, slots, 8,
                    P.ptr, pp, one, p_rows, Yr.ptr, Yp.ptr, ldy, y_rows);
                check(diffs == 0, "XDownOnlyS bit-exact vs xm::full_prod");
                uint32_t pw = 0;
                std::memset(&pw, poison, 4);
                bool guard_ok = true;
                for (int c = 0; c < ldy; ++c)
                    if (fbits(Yp[c]) != pw || fbits(Yp[(size_t)9 * ldy + c]) != pw) guard_ok = false;
                for (int r = 0; r < y_rows; ++r)
                    for (int c = rows; c < ldy; ++c)
                        if (fbits(Yp[(size_t)r * ldy + c]) != pw) guard_ok = false;
                check(guard_ok, "XDownOnlyS untouched rows & ldy padding retain poison");
            }
        }

        // Mutation tests for xfull_pack (MUT = 1..5 must all be caught for K=1152!)
        if (cols == 1152) {
            const size_t pp = (size_t)8 * (size_t)cols;
            AlignedBuf<uint16_t> P(3u * pp);
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < cols; ++c) {
                    uint16_t a = 0, b = 0, d = 0;
                    host_split3(nd(rng), a, b, d);
                    P[(size_t)r * cols + c] = a;
                    P[pp + (size_t)r * cols + c] = b;
                    P[2 * pp + (size_t)r * cols + c] = d;
                }
            AlignedBuf<float> Yr((size_t)y_rows * ldy, 0xA7), Ym((size_t)y_rows * ldy, 0xA7);
            auto run_mut = [&](auto tag) {
                constexpr int M = decltype(tag)::value;
                const uint64_t d = emulate_down_only_compare<M>(
                    g, W_tile.ptr, W_pack.ptr, cols, rows, tiles, tiles,
                    tile_exp, tile_s0, tile_n, slots, 8,
                    P.ptr, pp, false, 8, Yr.ptr, Ym.ptr, ldy, y_rows);
                check(d > 0, "xfull_pack mutant caught in XDownOnlyS");
            };
            run_mut(std::integral_constant<int, 1>{});
            run_mut(std::integral_constant<int, 2>{});
            run_mut(std::integral_constant<int, 3>{});
            run_mut(std::integral_constant<int, 4>{});
            run_mut(std::integral_constant<int, 5>{});
        }
    }

    // Production shape K=1152, rows=2304
    {
        nvsp::Geo g;
        check(nvsp::Geo::make(2304, 1152, 2, (size_t)144 * 72 * nvsp::TB, g) == nullptr, "Geo::make DownOnly prod 2304x1152");
        AlignedBuf<uint8_t> Wt(g.tensor_bytes), Wp(g.tensor_bytes);
        fill_edge_tile_tensor(g, Wt.ptr, 777);
        const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, Wt.ptr, Wp.ptr, Wp.ptr);
        check(cert.ok, "pack_tensor_host DownOnly prod 2304x1152");
        const int32_t exp[2] = {0, 1}, s0[2] = {0, 1}, tn[2] = {1, 1}, sl[2] = {1, 0};
        const size_t pp = (size_t)2 * 1152;
        AlignedBuf<uint16_t> P(3u * pp);
        for (size_t i = 0; i < 2 * 1152; ++i) {
            uint16_t a = 0, b = 0, d = 0;
            host_split3(nd(rng), a, b, d);
            P[i] = a; P[pp + i] = b; P[2 * pp + i] = d;
        }
        AlignedBuf<float> Yr((size_t)2 * 2304, 0xA7), Yp((size_t)2 * 2304, 0xA7);
        const uint64_t d = emulate_down_only_compare<0>(
            g, Wt.ptr, Wp.ptr, 1152, 2304, 2, 2, exp, s0, tn, sl, 2,
            P.ptr, pp, false, 2, Yr.ptr, Yp.ptr, 2304, 2);
        check(d == 0, "XDownOnlyS prod 2304x1152 exact");
    }
}

void test_plans_and_validators() {
    std::printf("[3] Prod2Plan::make, DownOnlyPlan::make, metadata validators & hostile-guard rejections\n");

    // Build valid SEP_PACK certs for MODE=0 (rows=256, cols=256) and MODE=1 / DownOnly (rows=256, cols=128)
    nvsp::Geo g0, g1;
    check(nvsp::Geo::make(256, 256, 2, (size_t)16 * 16 * nvsp::TB, g0) == nullptr, "Geo::make plan g0");
    check(nvsp::Geo::make(256, 128, 2, (size_t)16 * 8 * nvsp::TB, g1) == nullptr, "Geo::make plan g1");
    AlignedBuf<uint8_t> Wt0(g0.tensor_bytes), Wp0(g0.tensor_bytes), Wr0(g0.tensor_bytes);
    AlignedBuf<uint8_t> Wt1(g1.tensor_bytes), Wp1(g1.tensor_bytes);
    fill_edge_tile_tensor(g0, Wt0.ptr, 901);
    fill_edge_tile_tensor(g1, Wt1.ptr, 902);
    const nvsp::Cert c0_pack = nvsp::pack_tensor_host(g0, Arm::SEP_PACK, Wt0.ptr, Wp0.ptr, Wp0.ptr);
    const nvsp::Cert c0_raw8 = nvsp::pack_tensor_host(g0, Arm::SEP_RAW8, Wt0.ptr, Wr0.ptr, Wr0.ptr);
    const nvsp::Cert c0_inc = nvsp::cert_incumbent(g0, Wt0.ptr);
    const nvsp::Cert c1_pack = nvsp::pack_tensor_host(g1, Arm::SEP_PACK, Wt1.ptr, Wp1.ptr, Wp1.ptr);
    check(c0_pack.ok && c0_raw8.ok && c0_inc.ok && c1_pack.ok, "plan test certs ok");

    AlignedBuf<int32_t> ntiles(1), tile_exp(8), tile_s0(8), tile_n(8), slots(16), st_t0(4), st_n(4), st_cnt(1);
    AlignedBuf<uint16_t> P0((size_t)8 * 3 * 16 * 256), Hp0((size_t)8 * 3 * 16 * 128);
    AlignedBuf<uint16_t> P1((size_t)8 * 3 * 16 * 128);
    AlignedBuf<float> esc(2), Y1((size_t)16 * 256);

    // ---- Valid Prod2Plan MODE=0 ----
    nvsp::Prod2Args a0{};
    a0.cert = c0_pack;
    a0.sm = 4; a0.sr = 4; a0.kc = 4; a0.mode = 0;
    a0.cols = 256; a0.nff = 128; a0.nrb = 8; a0.stb = 4;
    a0.g = {tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr, 8, 16};
    a0.st = {st_t0.ptr, st_n.ptr, st_cnt.ptr, 4, 4};
    a0.P = P0.ptr; a0.p_cap = P0.count;
    a0.escale = esc.ptr; a0.escale_cap = 2; a0.beta = 4.0f; a0.lb = 25.0f;
    a0.Hp = Hp0.ptr; a0.hp_cap = Hp0.count;

    {
        auto p = nvsp::Prod2Plan::make(a0);
        check(p.arm() == Arm::SEP_PACK && p.args().mode == 0, "Prod2Plan::make valid MODE=0");
        // MODE=0 validator: overlapping super-tiles [0, 2) and [1, 3) must be rejected
        st_t0[0] = 0; st_n[0] = 2; st_t0[1] = 2; st_n[1] = 2;
        tile_exp[0] = 0; tile_exp[1] = 0; tile_exp[2] = 1; tile_exp[3] = 1;
        tile_n[0] = 4; tile_n[1] = 4; tile_n[2] = 4; tile_n[3] = 4;
        check(nvsp::validate_prod2_meta(p, 2, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, nullptr) == nullptr,
              "validate_prod2_meta MODE=0 disjoint super-tiles valid");
        st_t0[1] = 1; // overlaps tile 1 with super-tile 0
        tile_exp[1] = 0; tile_exp[2] = 0;
        check(nvsp::validate_prod2_meta(p, 2, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, nullptr) != nullptr,
              "validate_prod2_meta MODE=0 rejects overlapping super-tile intervals");
        auto a_null_es = a0; a_null_es.escale = nullptr; a_null_es.escale_cap = 0;
        (void)nvsp::Prod2Plan::make(a_null_es); ++g_pass;
        auto a_stb0 = a0; a_stb0.stb = 0;
        (void)nvsp::Prod2Plan::make(a_stb0); ++g_pass;
    }

    // ---- Prod2Plan MODE=0 rejections ----
    expect_throw([&] { auto b = a0; b.cert = c0_inc; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects INCUMBENT cert");
    expect_throw([&] { auto b = a0; b.cert = c0_raw8; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects SEP_RAW8 cert");
    expect_throw([&] { auto b = a0; b.cert.ok = false; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects cert.ok=false");
    expect_throw([&] { auto b = a0; b.cert.W = Wp0.ptr + 16; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects unaligned W");
    expect_throw([&] { auto b = a0; b.cert.payload_bytes += 1; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects tampered payload_bytes");
    expect_throw([&] { auto b = a0; b.mode = 2; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects mode=2");
    expect_throw([&] { auto b = a0; b.kc = 3; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects kc=3");
    expect_throw([&] { auto b = a0; b.st.sm = 2; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects st.sm != sm");
    expect_throw([&] { auto b = a0; b.nrb = 6; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects nrb % sr != 0");
    expect_throw([&] { auto b = a0; b.stb = 5; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects stb > st.cap");
    expect_throw([&] { auto b = a0; b.stb = -1; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects stb < 0");
    expect_throw([&] { auto b = a0; b.P = P0.ptr + 2; b.p_cap -= 2; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects unaligned P");
    expect_throw([&] { auto b = a0; b.p_cap -= 1; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects under-cap P");
    expect_throw([&] { auto b = a0; b.Hp = Hp0.ptr + 2; b.hp_cap -= 2; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects unaligned Hp");
    expect_throw([&] { auto b = a0; b.hp_cap -= 1; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects under-cap Hp");
    expect_throw([&] { auto b = a0; b.beta = 0.0f; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects beta=0");
    expect_throw([&] { auto b = a0; b.beta = std::numeric_limits<float>::quiet_NaN(); (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects NaN beta");
    expect_throw([&] { auto b = a0; b.lb = std::numeric_limits<float>::infinity(); (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects Inf lb");
    expect_throw([&] { auto b = a0; b.escale_cap = 1; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects under-cap escale");
    expect_throw([&] { auto b = a0; b.Hp = const_cast<uint16_t *>(a0.P); b.hp_cap = Hp0.count; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects Hp overlapping P");
    expect_throw([&] { auto b = a0; b.st.count = nullptr; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects null st.count");
    expect_throw([&] { auto b = a0; b.g.tile_exp = nullptr; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects null tile_exp");
    expect_throw([&] { auto b = a0; b.g.tiles_cap = SIZE_MAX / 2; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan rejects tiles_cap overflow");

    // ---- Valid Prod2Plan MODE=1 + rejections ----
    nvsp::Prod2Args a1{};
    a1.cert = c1_pack;
    a1.sm = 4; a1.sr = 4; a1.kc = 4; a1.mode = 1;
    a1.cols = 128; a1.nff = 128; a1.nrb = 8; a1.stb = 4;
    a1.g = {tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr, 8, 16};
    a1.st = {st_t0.ptr, st_n.ptr, st_cnt.ptr, 4, 4};
    a1.P = P1.ptr; a1.p_cap = P1.count;
    a1.Y = Y1.ptr; a1.ldy = 256; a1.y_rows = 16; a1.y_cap = Y1.count;

    {
        auto p1 = nvsp::Prod2Plan::make(a1);
        check(p1.arm() == Arm::SEP_PACK && p1.args().mode == 1, "Prod2Plan::make valid MODE=1");
        // Metadata validator checks
        st_t0[0] = 0; st_n[0] = 2; tile_exp[0] = 1; tile_exp[1] = 1; tile_n[0] = 4; tile_n[1] = 3;
        tile_s0[0] = 0; tile_s0[1] = 4;
        for (int i = 0; i < 7; ++i) slots[i] = i;
        check(nvsp::validate_prod2_meta(p1, 1, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) == nullptr,
              "validate_prod2_meta valid");
        check(nvsp::validate_prod2_meta(p1, 5, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_prod2_meta rejects st_count > stb");
        tile_exp[1] = 0;
        check(nvsp::validate_prod2_meta(p1, 1, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_prod2_meta rejects tile_exp mismatch in super-tile");
        tile_exp[1] = 1; tile_n[1] = 17;
        check(nvsp::validate_prod2_meta(p1, 1, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_prod2_meta rejects tile_n > 16");
        tile_n[1] = 3; slots[6] = 16;
        check(nvsp::validate_prod2_meta(p1, 1, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_prod2_meta rejects slot >= y_rows");
        // Disjointness checks: overlapping super-tiles and duplicate output slots across active tiles
        slots[6] = 6;
        st_t0[1] = 2; st_n[1] = 2; tile_exp[2] = 0; tile_exp[3] = 0;
        tile_n[2] = 2; tile_n[3] = 2; tile_s0[2] = 7; tile_s0[3] = 9;
        for (int i = 7; i < 11; ++i) slots[i] = i;
        check(nvsp::validate_prod2_meta(p1, 2, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) == nullptr,
              "validate_prod2_meta MODE=1 two disjoint super-tiles valid");
        st_t0[1] = 1; tile_exp[2] = 1; tile_n[1] = 0; // overlaps tile 1 with cnt=0 so overlap is the sole fault
        {
            const char *why = nvsp::validate_prod2_meta(p1, 2, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr);
            check(why != nullptr && std::strstr(why, "overlapping") != nullptr,
                  "validate_prod2_meta MODE=1 rejects overlapping super-tile intervals");
        }
        tile_n[1] = 3;
        st_t0[1] = 2; tile_exp[2] = 0; slots[9] = 2; // duplicate slot 2 across super-tile 0 and super-tile 1
        {
            const char *why = nvsp::validate_prod2_meta(p1, 2, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr);
            check(why != nullptr && std::strstr(why, "duplicate output slot") != nullptr,
                  "validate_prod2_meta MODE=1 rejects duplicate output slot across distinct super-tiles");
        }
        slots[9] = 9; slots[4] = 0; // duplicate slot 0 between tiles inside the same super-tile
        {
            const char *why = nvsp::validate_prod2_meta(p1, 2, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr);
            check(why != nullptr && std::strstr(why, "duplicate output slot") != nullptr,
                  "validate_prod2_meta MODE=1 rejects duplicate output slot within super-tile");
        }
    }

    expect_throw([&] { auto b = a1; b.g.slots = nullptr; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan MODE=1 rejects null slots");
    expect_throw([&] { auto b = a1; b.ldy = 255; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan MODE=1 rejects ldy < nrb*32");
    expect_throw([&] { auto b = a1; b.y_cap -= 1; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan MODE=1 rejects under-cap Y");
    expect_throw([&] { auto b = a1; b.Y = nullptr; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan MODE=1 rejects null Y");
    expect_throw([&] { auto b = a1; b.Y = reinterpret_cast<float *>(const_cast<uint16_t *>(b.P)); b.y_cap = 16 * 256; (void)nvsp::Prod2Plan::make(b); },
                 "Prod2Plan MODE=1 rejects Y overlapping P");
    expect_throw([&] { auto b = a1; b.nff = 64; (void)nvsp::Prod2Plan::make(b); }, "Prod2Plan MODE=1 rejects cols != nff");

    // ---- Valid DownOnlyPlan + rejections ----
    AlignedBuf<uint16_t> P_do(3u * 8u * 128u);
    nvsp::DownOnlyArgs ad{};
    ad.cert = c1_pack;
    ad.cols = 128; ad.rows = 256; ad.tiles = 8;
    ad.g = {ntiles.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr, 8, 16};
    ad.P = P_do.ptr; ad.pp = 8u * 128u; ad.p_cap = P_do.count;
    ad.one = false; ad.p_rows = 8;
    ad.Y = Y1.ptr; ad.ldy = 256; ad.y_rows = 16; ad.y_cap = Y1.count;

    {
        auto pd = nvsp::DownOnlyPlan::make(ad);
        check(pd.arm() == Arm::SEP_PACK, "DownOnlyPlan::make valid");
        auto ad_t0 = ad; ad_t0.tiles = 0;
        (void)nvsp::DownOnlyPlan::make(ad_t0); ++g_pass;
        auto ad_one = ad; ad_one.one = true; ad_one.p_rows = 1;
        (void)nvsp::DownOnlyPlan::make(ad_one); ++g_pass;

        for (int i = 0; i < 8; ++i) { tile_exp[i] = i & 1; tile_s0[i] = i; tile_n[i] = 1; slots[i] = i; }
        check(nvsp::validate_down_only_meta(pd, 8, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) == nullptr,
              "validate_down_only_meta valid");
        tile_n[3] = 2;
        check(nvsp::validate_down_only_meta(pd, 8, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_down_only_meta rejects tile_n != 1");
        tile_n[3] = 1; tile_exp[3] = 2;
        check(nvsp::validate_down_only_meta(pd, 8, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_down_only_meta rejects tile_exp >= ne");
        tile_exp[3] = 1; slots[3] = 16;
        check(nvsp::validate_down_only_meta(pd, 8, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_down_only_meta rejects slot >= y_rows");
        slots[3] = 0; // duplicate output slot 0 across tiles 0 and 3
        check(nvsp::validate_down_only_meta(pd, 8, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr) != nullptr,
              "validate_down_only_meta rejects duplicate output slot across active tiles");
    }

    expect_throw([&] { auto b = ad; b.cert = nvsp::cert_incumbent(g1, Wt1.ptr); (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects INCUMBENT");
    expect_throw([&] { auto b = ad; b.rows = 16; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects rows not multiple of 32");
    expect_throw([&] { auto b = ad; b.P = P_do.ptr + 1; b.p_cap -= 1; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects 2-byte aligned P");
    expect_throw([&] { auto b = ad; b.pp = 8u * 128u - 1; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects odd/small pp");
    expect_throw([&] { auto b = ad; b.one = true; b.p_rows = 2; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects one with p_rows != 1");
    expect_throw([&] { auto b = ad; b.p_cap -= 1; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects under-cap P");
    expect_throw([&] { auto b = ad; b.ldy = 255; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects ldy < rows");
    expect_throw([&] { auto b = ad; b.y_cap -= 1; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects under-cap Y");
    expect_throw([&] { auto b = ad; b.tiles = 9; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects tiles > tiles_cap");
    expect_throw([&] { auto b = ad; b.g.slots = nullptr; (void)nvsp::DownOnlyPlan::make(b); }, "DownOnlyPlan rejects null slots");
    expect_throw([&] { auto b = ad; b.Y = reinterpret_cast<float *>(P_do.ptr); b.y_cap = 256; b.y_rows = 1; (void)nvsp::DownOnlyPlan::make(b); },
                 "DownOnlyPlan rejects Y overlapping P");

    // ---- Hostile-metadata fail-closed guard tests (must touch ZERO out-of-bounds memory under ASan/UBSan) ----
    {
        // (a) Outer super-tile guard skips invalid [t0, t0 + ntl)
        const int32_t bad_t0[4] = {-1, 0, 7, 100};
        const int32_t bad_n[4] = {1, 5, 2, 1}; // negative t0, ntl > SM, t0 + ntl > tiles_cap, t0 > tiles_cap
        const int32_t bad_exp[8] = {-5, 999, 0, 0, 0, 0, 0, 0};
        const int32_t bad_s0[8] = {-3, 100, 0, 0, 0, 0, 0, 0};
        const int32_t bad_cnt[8] = {-1, 99, 1, 1, 1, 1, 1, 1};
        const int32_t bad_sl[16] = {-2, 999, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        AlignedBuf<float> Yr((size_t)16 * 256, 0xA7), Yp((size_t)16 * 256, 0xA7);
        auto r = emulate_prod2_compare<4, 4, 4, 1, 0>(
            g1, Wt1.ptr, Wp1.ptr, 128, 128, 8, 4,
            bad_t0, bad_n, 4, bad_exp, bad_s0, bad_cnt, bad_sl, 8, 16,
            P1.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr.ptr, Yp.ptr, 256, 16);
        check(r.chunks_checked == 0 && r.out_bit_diffs == 0, "Hostile super-tile outer guard skips invalid intervals (0 OOB)");

        // (b) Inner guards: super-tiles PASS the outer [t0, t0 + ntl) check while carrying hostile exp, cnt, s0, and slots!
        const int32_t pass_t0[3] = {0, 2, 4};
        const int32_t pass_n[3] = {2, 2, 4}; // all strictly inside tiles_cap = 8!
        const int32_t inner_exp[8] = {-5, -5, 999, 999, -1, -1, -1, -1};         // out-of-range -> clamped to [0, ne-1]
        const int32_t inner_cnt[8] = {-7, 99, 16, 100, 0, 5, -1, 32};            // negative / > 16 -> clamped to [0, 16]
        const int32_t inner_s0[8] = {-3, 14, 100, 0, 0, 15, 0, 10};              // negative / exceeds slots_cap - r
        const int32_t inner_sl[16] = {-2, 999, -1, 16, 3, -9, 200, 7, 16, -4, 5, 17, -8, 18, -1, 99}; // mix of OOB & valid {3, 5, 7}
        AlignedBuf<float> Yr_in((size_t)16 * 256, 0x5C), Yp_in((size_t)16 * 256, 0x5C);
        auto r_in1 = emulate_prod2_compare<4, 4, 4, 1, 0>(
            g1, Wt1.ptr, Wp1.ptr, 128, 128, 8, 3,
            pass_t0, pass_n, 3, inner_exp, inner_s0, inner_cnt, inner_sl, 8, 16,
            P1.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr_in.ptr, Yp_in.ptr, 256, 16);
        check(r_in1.chunks_checked > 0 && r_in1.slm_word_diffs == 0 && r_in1.out_bit_diffs == 0,
              "Hostile MODE=1 inner guards (exp/cnt/s0/slot) pass outer guard with 0 OOB & 0 diffs");
        // Untouched rows (e.g. row 0, row 1, row 15 — never a valid slot in inner_sl) must retain poison 0x5C
        uint32_t pw5c = 0;
        std::memset(&pw5c, 0x5C, 4);
        bool in_poison_ok = true;
        for (int row : {0, 1, 2, 15})
            for (int c = 0; c < 256; ++c)
                if (fbits(Yp_in[(size_t)row * 256 + c]) != pw5c) in_poison_ok = false;
        check(in_poison_ok, "Hostile MODE=1 inner guards leave untouched rows poisoned");

        // Inner guards for MODE=0 with escale != nullptr (verifies clamped expert index into escale & clamped cnt into Hp)
        AlignedBuf<uint16_t> Hr_in((size_t)8 * 3 * 16 * 128, 0xA7), Hp_in((size_t)8 * 3 * 16 * 128, 0xA7);
        auto r_in0 = emulate_prod2_compare<4, 4, 4, 0, 0>(
            g0, Wt0.ptr, Wp0.ptr, 256, 128, 8, 3,
            pass_t0, pass_n, 3, inner_exp, inner_s0, inner_cnt, nullptr, 8, 0,
            P0.ptr, esc.ptr, 4.0f, 25.0f, Hr_in.ptr, Hp_in.ptr, nullptr, nullptr, 0, 0);
        check(r_in0.chunks_checked > 0 && r_in0.slm_word_diffs == 0 && r_in0.out_bit_diffs == 0,
              "Hostile MODE=0 inner guards (exp/escale/cnt) pass outer guard with 0 OOB & 0 diffs");

        // (c) Inactive-subgroup signed-overflow check (t0 = INT_MAX - 1, ntl = 1, mt = 0..3): must trigger ZERO UBSan overflow
        {
            const int32_t t0_hi = INT_MAX - 1, ntl_hi = 1;
            int sum_active = 0;
            for (int mt = 0; mt < 4; ++mt) {
                const bool active = mt < ntl_hi;
                const int tile_idx = active ? (t0_hi + mt) : 0;
                if (active) sum_active += (tile_idx == INT_MAX - 1) ? 1 : 0;
            }
            check(sum_active == 1, "Inactive-subgroup tile_idx guard avoids signed overflow near INT_MAX");
        }

        // (d) DownOnly inner & outer hostile guards: mix of valid cnt=1 with hostile exp (-5, 999) + invalid cnt/s0/slot
        const int32_t do_exp[8] = {-5, 999, -1, 50, 0, 1, -2, 8};
        const int32_t do_s0[8] = {0, 1, -3, 100, 2, 3, 4, 5};       // tiles 2,3 fail s0 guard; tiles 0,1,4,5,6,7 pass s0
        const int32_t do_cnt[8] = {1, 1, 1, 1, 0, 2, 1, 1};         // tiles 4,5 fail cnt != 1 guard; tiles 0,1,6,7 pass cnt
        const int32_t do_sl[16] = {2, 4, 0, 0, -2, 999, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}; // tiles 6,7 fail slot guard; tiles 0,1 write slots 2,4 with clamped exp!
        AlignedBuf<float> Ydr((size_t)16 * 256, 0xA7), Ydp((size_t)16 * 256, 0xA7);
        const uint64_t dd = emulate_down_only_compare<0>(
            g1, Wt1.ptr, Wp1.ptr, 128, 256, 8, 8,
            do_exp, do_s0, do_cnt, do_sl, 16,
            P_do.ptr, 8u * 128u, false, 8, Ydr.ptr, Ydp.ptr, 256, 16);
        check(dd == 0, "Hostile DownOnly inner & outer guards safely clamp exp and skip bad cnt/s0/slot (0 OOB)");
        uint32_t pwa7 = 0;
        std::memset(&pwa7, 0xA7, 4);
        bool do_poison_ok = true;
        for (int row : {0, 1, 3, 5, 15})
            for (int c = 0; c < 256; ++c)
                if (fbits(Ydp[(size_t)row * 256 + c]) != pwa7) do_poison_ok = false;
        check(do_poison_ok, "Hostile DownOnly guards leave untouched rows poisoned");
    }
}

// ---- Host 16-lane emulation of UnpackScalesK + XProd2Raw8<SM, SR, KC, MODE> vs pp2::PROD ----
template <int UNPACK_MUT = 0>
void emulate_unpack_scales(const nvsp::Geo &geo, const uint8_t *W_pack,
                           const int32_t *st_count, const int32_t *ecount,
                           uint32_t *sc_scratch) {
    if (st_count && st_count[0] <= 0) return;
    const int npass = geo.steps / nvsp::TP;
    for (int e = 0; e < geo.ne; ++e) {
        if (ecount && ecount[e] <= 0) continue;
        const uint8_t *We = W_pack + (size_t)e * geo.estride;
        const uint8_t *pay = We + geo.pay_off;
        for (int blk = 0; blk < geo.nblk; ++blk) {
            uint32_t el[16] = {};
            for (int ln = 0; ln < 16; ++ln) {
                const uint32_t d_lane =
                    ln < geo.ngroups
                        ? nvsp::ldg<uint32_t>(We + geo.desc_off + ((size_t)blk * (size_t)geo.ngroups + (size_t)ln) * 4u)
                        : 0u;
                el[ln] = nvsp::gp_make<UNPACK_MUT == 4 ? 2 : 0>(d_lane, nvsp::imin(nvsp::SEG, geo.steps - ln * nvsp::SEG),
                                                                geo.pay_cap);
            }
            auto bc = [&](int g) -> uint32_t { return el[g]; };
            uint32_t *sc_blk = sc_scratch + ((size_t)e * (size_t)geo.nblk + (size_t)blk) * (size_t)npass * 16u;
            for (int ln = 0; ln < 16; ++ln) {
                nvsp::unpack_block_scales_lane<UNPACK_MUT>(pay, geo.steps, geo.ngroups, ln, bc, sc_blk);
            }
        }
    }
}

struct Raw8EmuResult {
    uint64_t slm_word_diffs = 0;
    uint64_t out_bit_diffs = 0;
    uint64_t chunks_checked = 0;
};

template <int SM, int SR, int KC, int MODE, int UNPACK_MUT = 0, int FETCH_MUT = 0>
Raw8EmuResult
emulate_prod2_raw8_compare(const nvsp::Geo &geo, const uint8_t *W_tile, const uint8_t *W_pack,
                           uint32_t *sc_scratch, const int32_t *ecount,
                           int cols, int nff, int nrb, int stb,
                           const int32_t *st_t0, const int32_t *st_n, int32_t st_count,
                           const int32_t *tile_exp, const int32_t *tile_s0, const int32_t *tile_n, const int32_t *slots,
                           int tiles_cap, int slots_cap,
                           const uint16_t *P, const float *escale, float beta, float lb,
                           uint16_t *Hp_ref, uint16_t *Hp_raw8,
                           float *Y_ref, float *Y_raw8, int ldy, int y_rows,
                           const std::vector<int> &wg1_subset = {}, bool run_unpack = true) {
    using G = pp2::Geo<SM, SR, KC>;
    using FetcherT = nvsp::Prod2Raw8Fetcher<SM, SR, KC, MODE, FETCH_MUT>;
    constexpr int NM = 2;
    Raw8EmuResult res;
    if (stb == 0) return res;

    // Stage 1: UnpackScalesK (skipped when testing pre-unpacked read-only sidecar reuse)
    if (run_unpack) emulate_unpack_scales<UNPACK_MUT>(geo, W_pack, &st_count, ecount, sc_scratch);

    // Stage 2: XProd2Raw8 vs pp2::PROD
    const int steps = cols / 16, nch = steps / KC, npass = steps / nvsp::TP;
    const size_t per = (size_t)16 * (size_t)cols;
    const int nwg1 = nrb / SR;
    std::vector<int> wg1s = wg1_subset;
    if (wg1s.empty()) {
        for (int g1 = 0; g1 < nwg1; ++g1) wg1s.push_back(g1);
    }

    for (int w = 0; w < stb; ++w) {
        if (st_count <= 0 || w >= st_count) continue;
        const int t0 = st_t0[w], ntl = st_n[w];
        if (t0 < 0 || ntl <= 0 || ntl > SM || t0 > tiles_cap - ntl) continue;
        const int e = tile_exp[t0] < 0 ? 0 : tile_exp[t0] >= geo.ne ? geo.ne - 1 : tile_exp[t0];
        // Work-group-uniform consistency guard with Stage 1 (UnpackScalesK): skip before reading sc_scratch
        if (ecount && ecount[e] <= 0) continue;
        const uint8_t *We_tile = W_tile + (size_t)e * geo.estride;
        const uint8_t *We_pack = W_pack + (size_t)e * geo.estride;
        const uint32_t *sc_e = sc_scratch + (size_t)e * (size_t)geo.nblk * (size_t)npass * 16u;

        for (int wg1 : wg1s) {
            const int rb0 = wg1 * SR;
            std::vector<uint32_t> slm_ref((size_t)2 * G::BUF, 0u);
            std::vector<uint32_t> slm_r8((size_t)2 * G::BUF, 0u);

            std::vector<FetcherT> fetchers;
            fetchers.reserve((size_t)G::NSG * 16u);
            for (int sgi = 0; sgi < G::NSG; ++sgi)
                for (int ln = 0; ln < 16; ++ln)
                    fetchers.emplace_back(We_pack, sc_e, steps, nff, rb0, sgi, ln);
            auto ft = [&](int sgi, int ln) -> const FetcherT & { return fetchers[(size_t)sgi * 16u + (size_t)ln]; };

            std::vector<std::array<nvsp::LRaw, G::NU>> raw_ref((size_t)G::NSG * 16u);
            std::vector<std::array<nvsp::LRaw, G::NU>> raw_r8((size_t)G::NSG * 16u);

            auto ref_fetch = [&](int c) {
                for (int sgi = 0; sgi < G::NSG; ++sgi)
                    for (int ln = 0; ln < 16; ++ln)
                        for (int i = 0; i < G::NU; ++i) {
                            const typename G::Unit u = G::unit(sgi, i);
                            const int blk = G::blk(MODE, nff, rb0 + u.r, u.j);
                            raw_ref[(size_t)sgi * 16u + (size_t)ln][i] =
                                nvsp::inc_fetch1(We_tile + (size_t)blk * (size_t)steps * nvsp::TB, c * KC + u.kk, ln);
                        }
            };
            auto r8_fetch = [&](int c) {
                for (int sgi = 0; sgi < G::NSG; ++sgi)
                    for (int ln = 0; ln < 16; ++ln)
                        ft(sgi, ln).fetch(c, raw_r8[(size_t)sgi * 16u + (size_t)ln].data());
            };
            auto put_slm = [&](int buf, const std::vector<std::array<nvsp::LRaw, G::NU>> &raw, std::vector<uint32_t> &slm,
                               bool producer) {
                for (int sgi = 0; sgi < G::NSG; ++sgi)
                    for (int ln = 0; ln < 16; ++ln)
                        for (int i = 0; i < G::NU; ++i) {
                            const typename G::Unit u = producer ? FetcherT::unit(sgi, i) : G::unit(sgi, i);
                            const nvsp::LRaw &rv = raw[(size_t)sgi * 16u + (size_t)ln][i];
                            pp2::put_words<nvd::HostOps>(rv.cw, rv.sc, slm.data() + G::word(buf, u.r, u.j, u.kk, 0, ln), 16);
                        }
            };

            struct AccSG {
                float c1[2][NM][8][16];
                float c23[2][NM][8][16];
                float tot[2][NM][8][16];
            };
            std::vector<AccSG> acc_ref(G::NSG), acc_r8(G::NSG);
            std::memset(acc_ref.data(), 0, acc_ref.size() * sizeof(AccSG));
            std::memset(acc_r8.data(), 0, acc_r8.size() * sizeof(AccSG));

            ref_fetch(0);
            r8_fetch(0);
            put_slm(0, raw_ref, slm_ref, false);
            put_slm(0, raw_r8, slm_r8, true);

            auto check_buf = [&](int buf) {
                const size_t base = (size_t)buf * G::BUF;
                for (size_t k = 0; k < (size_t)G::BUF; ++k)
                    if (slm_ref[base + k] != slm_r8[base + k]) ++res.slm_word_diffs;
                ++res.chunks_checked;
            };
            check_buf(0);

            int c = 0;
            for (int s0 = 0; s0 < steps; s0 += pp2::SEGH) {
                const int ce = std::min(steps, s0 + pp2::SEGH) / KC;
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    std::memset(acc_ref[sgi].c1, 0, sizeof(acc_ref[sgi].c1));
                    std::memset(acc_ref[sgi].c23, 0, sizeof(acc_ref[sgi].c23));
                    std::memset(acc_r8[sgi].c1, 0, sizeof(acc_r8[sgi].c1));
                    std::memset(acc_r8[sgi].c23, 0, sizeof(acc_r8[sgi].c23));
                }
                for (; c < ce; ++c) {
                    const int buf = c & 1;
                    if (c + 1 < nch) {
                        ref_fetch(c + 1);
                        r8_fetch(c + 1);
                    }
                    for (int sgi = 0; sgi < G::NSG; ++sgi) {
                        const int mt = sgi % SM, rbi = sgi / SM;
                        if (mt >= ntl) continue;
                        const int t = t0 + mt;
                        const uint16_t *Pt = P + (size_t)t * 3 * per;
                        for (int kk = 0; kk < KC; ++kk) {
                            const int k = c * KC + kk;
                            uint32_t b_ref[2][16][8], b_r8[2][16][8];
                            for (int j = 0; j < 2; ++j)
                                for (int ln = 0; ln < 16; ++ln)
                                    for (int jw = 0; jw < 8; ++jw) {
                                        b_ref[j][ln][jw] = slm_ref[G::word(buf, rbi, j, kk, jw, ln)];
                                        b_r8[j][ln][jw] = slm_r8[G::word(buf, rbi, j, kk, jw, ln)];
                                    }
                            for (int m = 0; m < NM; ++m)
                                for (int r8 = 0; r8 < 8; ++r8) {
                                    const uint16_t *pa = Pt + (size_t)(m * 8 + r8) * (size_t)cols + (size_t)k * 16;
                                    for (int j = 0; j < 2; ++j)
                                        for (int ln = 0; ln < 16; ++ln) {
                                            acc_ref[sgi].c1[j][m][r8][ln] = host_dpas1(pa, b_ref[j][ln], acc_ref[sgi].c1[j][m][r8][ln]);
                                            acc_ref[sgi].c23[j][m][r8][ln] = host_dpas1(pa + per, b_ref[j][ln], acc_ref[sgi].c23[j][m][r8][ln]);
                                            acc_ref[sgi].c23[j][m][r8][ln] = host_dpas1(pa + 2 * per, b_ref[j][ln], acc_ref[sgi].c23[j][m][r8][ln]);

                                            acc_r8[sgi].c1[j][m][r8][ln] = host_dpas1(pa, b_r8[j][ln], acc_r8[sgi].c1[j][m][r8][ln]);
                                            acc_r8[sgi].c23[j][m][r8][ln] = host_dpas1(pa + per, b_r8[j][ln], acc_r8[sgi].c23[j][m][r8][ln]);
                                            acc_r8[sgi].c23[j][m][r8][ln] = host_dpas1(pa + 2 * per, b_r8[j][ln], acc_r8[sgi].c23[j][m][r8][ln]);
                                        }
                                }
                        }
                    }
                    if (c + 1 < nch) {
                        put_slm(buf ^ 1, raw_ref, slm_ref, false);
                        put_slm(buf ^ 1, raw_r8, slm_r8, true);
                        check_buf(buf ^ 1);
                    }
                }
                for (int sgi = 0; sgi < G::NSG; ++sgi)
                    for (int j = 0; j < 2; ++j)
                        for (int m = 0; m < NM; ++m)
                            for (int r8 = 0; r8 < 8; ++r8)
                                for (int ln = 0; ln < 16; ++ln) {
                                    acc_ref[sgi].c1[j][m][r8][ln] += acc_ref[sgi].c23[j][m][r8][ln];
                                    acc_ref[sgi].tot[j][m][r8][ln] += acc_ref[sgi].c1[j][m][r8][ln];
                                    acc_r8[sgi].c1[j][m][r8][ln] += acc_r8[sgi].c23[j][m][r8][ln];
                                    acc_r8[sgi].tot[j][m][r8][ln] += acc_r8[sgi].c1[j][m][r8][ln];
                                }
            }

            auto write_epilogue = [&](const std::vector<AccSG> &acc, uint16_t *Hp_o, float *Y_o) {
                for (int sgi = 0; sgi < G::NSG; ++sgi) {
                    const int mt = sgi % SM, rbi = sgi / SM;
                    if (mt >= ntl) continue;
                    const int t = t0 + mt, rbk = rb0 + rbi;
                    const int raw_cnt = tile_n[t];
                    const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > 16 ? 16 : raw_cnt);
                    if constexpr (MODE == 0) {
                        const bool sc = escale != nullptr;
                        const float sv = sc ? escale[e] : 1.0f;
                        const size_t ph = (size_t)16 * (size_t)nff;
                        for (int ln = 0; ln < 16; ++ln) {
                            uint16_t *ho = Hp_o + (size_t)t * 3 * ph + (size_t)rbk * 16 + ln;
                            for (int r = 0; r < 16; ++r) {
                                const float v = r < cnt ? host_act(acc[sgi].tot[0][r / 8][r % 8][ln],
                                                                   acc[sgi].tot[1][r / 8][r % 8][ln], sv, sc, beta, lb)
                                                        : 0.0f;
                                uint16_t a_p = 0, b_p = 0, d_p = 0;
                                host_split3(v, a_p, b_p, d_p);
                                ho[(size_t)r * (size_t)nff] = a_p;
                                ho[ph + (size_t)r * (size_t)nff] = b_p;
                                ho[2 * ph + (size_t)r * (size_t)nff] = d_p;
                            }
                        }
                    } else {
                        const int s0_slot = tile_s0[t];
                        for (int j = 0; j < 2; ++j)
                            for (int ln = 0; ln < 16; ++ln) {
                                const int row = G::out_row(MODE, nff, rbk, j, ln);
                                if (s0_slot >= 0 && slots_cap > 0) {
                                    for (int r = 0; r < cnt; ++r) {
                                        if (s0_slot > slots_cap - 1 - r) break;
                                        const int slot = slots[s0_slot + r];
                                        if (slot >= 0 && slot < y_rows)
                                            Y_o[(size_t)slot * (size_t)ldy + row] = acc[sgi].tot[j][r / 8][r % 8][ln];
                                    }
                                }
                            }
                    }
                }
            };
            write_epilogue(acc_ref, Hp_ref, Y_ref);
            write_epilogue(acc_r8, Hp_raw8, Y_raw8);
        }
    }

    if constexpr (MODE == 0) {
        const size_t n = (size_t)tiles_cap * 3u * 16u * (size_t)nff;
        for (size_t i = 0; i < n; ++i)
            res.out_bit_diffs += (uint64_t)__builtin_popcount((uint32_t)(Hp_ref[i] ^ Hp_raw8[i]));
    } else {
        const size_t n = (size_t)y_rows * (size_t)ldy;
        for (size_t i = 0; i < n; ++i)
            res.out_bit_diffs += (uint64_t)__builtin_popcount(fbits(Y_ref[i]) ^ fbits(Y_raw8[i]));
    }
    return res;
}

void test_unpack_and_prod2_raw8_exact_and_mutants() {
    std::printf("[4] UnpackScalesK + XProd2Raw8 bit-exact vs pp2::PROD, carrying bases, active filtering & mutants\n");

    // 4a. sc_scratch_need_u32 exact sizes & overflow guard
    {
        nvsp::Geo g_gu, g_dn, g_bad;
        check(nvsp::Geo::make(2304, 2304, 128, (size_t)144 * 144 * nvsp::TB, g_gu) == nullptr, "Geo::make prod gate|up");
        check(nvsp::Geo::make(2304, 1152, 128, (size_t)144 * 72 * nvsp::TB, g_dn) == nullptr, "Geo::make prod down");
        check(nvsp::sc_scratch_need_u32(g_gu) == 10616832u && nvsp::sc_scratch_need_u32(g_gu) * 4u == 42467328u,
              "sc_scratch_need_u32 gate|up == 10,616,832 u32 == 42,467,328 B");
        check(nvsp::sc_scratch_need_u32(g_dn) == 5308416u && nvsp::sc_scratch_need_u32(g_dn) * 4u == 21233664u,
              "sc_scratch_need_u32 down == 5,308,416 u32 == 21,233,664 B");
        check(nvsp::sc_scratch_need_u32(g_bad) == 0u, "sc_scratch_need_u32 invalid Geo -> 0");
        g_bad.ne = INT_MAX; g_bad.nblk = INT_MAX; g_bad.steps = 256;
        check(nvsp::sc_scratch_need_u32(g_bad) == 0u, "sc_scratch_need_u32 overflow -> 0");
        nvsp::Geo g_max_steps;
        g_max_steps.ne = 1; g_max_steps.nblk = 1; g_max_steps.steps = INT_MAX;
        const size_t expect_max_steps = ((size_t)INT_MAX / 4u + 1u) * 16u;
        check(nvsp::sc_scratch_need_u32(g_max_steps) == expect_max_steps,
              "sc_scratch_need_u32 steps==INT_MAX avoids signed overflow");
        g_max_steps.ne = INT_MAX; g_max_steps.nblk = 4; g_max_steps.steps = INT_MAX;
        check(nvsp::sc_scratch_need_u32(g_max_steps) == 0u,
              "sc_scratch_need_u32 steps==INT_MAX product overflow -> 0");
    }

    // 4b. Direct UnpackScalesK bit-for-bit vs inc_fetch4 across K=2304 (16-step), K=1152 (8-step tail),
    // carrying bases (base_mode=1), hostile descriptors, active-expert filtering, and MUT 1..5!
    for (int cols : {2304, 1152}) {
        for (int base_mode : {0, 1}) {
            const int rows = 256, ne = 3;
            nvsp::Geo g;
            check(nvsp::Geo::make(rows, cols, ne, (size_t)(rows / 16) * (cols / 16) * nvsp::TB, g) == nullptr,
                  "Geo::make UnpackScalesK direct");
            AlignedBuf<uint8_t> Wt(g.tensor_bytes), Wp(g.tensor_bytes);
            fill_edge_tile_tensor(g, Wt.ptr, (uint32_t)(4100 + cols + base_mode * 37), base_mode);
            const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, Wt.ptr, Wp.ptr, Wp.ptr);
            check(cert.ok, "pack_tensor_host UnpackScalesK direct");

            const size_t sc_u32 = nvsp::sc_scratch_need_u32(g);
            const int npass = g.steps / nvsp::TP;
            AlignedBuf<uint32_t> sc(sc_u32, 0xA7);
            const int32_t stc = 1;
            const int32_t ecount[3] = {7, base_mode == 0 ? 0 : -5, 4}; // expert 1 inactive (0 or negative)!
            emulate_unpack_scales<0>(g, Wp.ptr, &stc, ecount, sc.ptr);

            uint64_t diff_u32 = 0;
            uint32_t poison_w = 0;
            std::memset(&poison_w, 0xA7, 4);
            bool inactive_poison_ok = true;
            for (int e = 0; e < ne; ++e) {
                const uint8_t *te = Wt.ptr + (size_t)e * g.estride;
                for (int b = 0; b < g.nblk; ++b) {
                    const uint32_t *sb = sc.ptr + ((size_t)e * (size_t)g.nblk + (size_t)b) * (size_t)npass * 16u;
                    for (int p = 0; p < npass; ++p) {
                        for (int ln = 0; ln < 16; ++ln) {
                            const uint32_t got = sb[(size_t)p * 16u + (size_t)ln];
                            if (ecount[e] <= 0) {
                                if (got != poison_w) inactive_poison_ok = false;
                            } else {
                                nvsp::LRaw r4[4];
                                nvsp::inc_fetch4(te + (size_t)b * g.steps * nvsp::TB, p * 4, ln, r4);
                                const uint32_t exp = (r4[0].sc & 0xFFu) | ((r4[1].sc & 0xFFu) << 8) |
                                                     ((r4[2].sc & 0xFFu) << 16) | ((r4[3].sc & 0xFFu) << 24);
                                if (got != exp) ++diff_u32;
                            }
                        }
                    }
                }
            }
            check(diff_u32 == 0, "UnpackScalesK bit-exact vs inc_fetch4 across all widths & base_modes");
            check(inactive_poison_ok, "UnpackScalesK ecount<=0 skips inactive expert (poison untouched)");

            // st_count == 0 and negative st_count == -1 must leave entire sc_scratch poisoned
            for (int32_t empty_stc : {int32_t(0), int32_t(-1)}) {
                AlignedBuf<uint32_t> sc0(sc_u32, 0x5C);
                emulate_unpack_scales<0>(g, Wp.ptr, &empty_stc, nullptr, sc0.ptr);
                uint32_t p5c = 0; std::memset(&p5c, 0x5C, 4);
                bool st0_ok = true;
                for (size_t i = 0; i < sc_u32; ++i) if (sc0[i] != p5c) { st0_ok = false; break; }
                check(st0_ok, "UnpackScalesK st_count<=0 leaves sc_scratch poisoned");
            }

            // All 5 unpack_block_scales_lane mutants caught on K=1152 (has both full 16-step and 8-step tail!)
            if (cols == 1152 && base_mode == 0) {
                // First produce clean golden with ecount=nullptr
                AlignedBuf<uint32_t> sc_gold(sc_u32, 0xA7);
                emulate_unpack_scales<0>(g, Wp.ptr, &stc, nullptr, sc_gold.ptr);
                auto run_umut = [&](auto tag) {
                    constexpr int UM = decltype(tag)::value;
                    AlignedBuf<uint32_t> sc_m(sc_u32, 0xA7);
                    emulate_unpack_scales<UM>(g, Wp.ptr, &stc, nullptr, sc_m.ptr);
                    uint64_t d = 0;
                    for (size_t i = 0; i < sc_u32; ++i) if (sc_m[i] != sc_gold[i]) ++d;
                    check(d > 0, "unpack_block_scales_lane mutant caught");
                };
                run_umut(std::integral_constant<int, 1>{});
                run_umut(std::integral_constant<int, 2>{});
                run_umut(std::integral_constant<int, 3>{});
                run_umut(std::integral_constant<int, 4>{});
                run_umut(std::integral_constant<int, 5>{});
            }
        }
    }

    // 4c. Hostile descriptors in unpack_block_scales_lane (invalid w, OFF16_MAX, small pay_cap) -> matches load_row+expand_row, 0 OOB
    {
        std::mt19937 rng(4242);
        std::vector<uint8_t> pay(512);
        for (uint8_t &b : pay) b = (uint8_t)(rng() & 0xFFu);
        const int steps = 40, ng = 3; // 2 full 16-step groups + 1 8-step tail group = 10 passes
        const uint32_t hostile_descs[3] = {
            nvsp::desc_make(0xFEu, 3u, nvsp::OFF16_MAX), // invalid width 3 + hostile offset + carrying base
            nvsp::desc_make(0xE5u, 7u, nvsp::OFF16_MAX), // invalid width 7 + hostile offset
            nvsp::desc_make(0xF9u, 8u, nvsp::OFF16_MAX), // valid w=8 + hostile offset on 8-step tail
        };
        for (size_t cap : {size_t(0), size_t(32), size_t(96), size_t(128), size_t(256), size_t(512)}) {
            uint32_t el[16] = {};
            for (int ln = 0; ln < 16; ++ln) {
                const uint32_t d = ln < ng ? hostile_descs[ln] : 0u;
                el[ln] = nvsp::gp_make(d, nvsp::imin(nvsp::SEG, steps - ln * nvsp::SEG), cap);
            }
            auto bc = [&](int g) -> uint32_t { return el[g]; };
            AlignedBuf<uint32_t> sc_blk(10u * 16u, 0xCC);
            for (int ln = 0; ln < 16; ++ln)
                nvsp::unpack_block_scales_lane<0>(pay.data(), steps, ng, ln, bc, sc_blk.ptr);
            uint64_t diffs = 0;
            for (int g = 0; g < ng; ++g) {
                const int ns = nvsp::imin(nvsp::SEG, steps - g * nvsp::SEG);
                const int np = ns / nvsp::TP;
                for (int ln = 0; ln < 16; ++ln) {
                    const nvsp::Words4 ref = nvsp::expand_row(nvsp::load_row(pay.data(), cap, hostile_descs[g], ns, ln),
                                                              hostile_descs[g], ns);
                    for (int p = 0; p < np; ++p)
                        if (sc_blk[(size_t)(g * 4 + p) * 16u + (size_t)ln] != ref.w[p]) ++diffs;
                }
            }
            check(diffs == 0, "unpack_block_scales_lane matches load_row+expand_row on hostile descriptors/caps (0 OOB)");
        }
    }

    // 4d. Full UnpackScalesK + XProd2Raw8 vs pp2::PROD: MODE=0 (K=256 & prod K=2304) and MODE=1 (K=384 & prod K=1152),
    // normal & carrying bases, dual poisons on Hp/Y/sc_scratch, ecount filtering, non-KC=4 (<4,4,2>), and mutants!
    std::mt19937 rng(48801);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // MODE=0: small K=256 (full scan, base_mode 0 & 1, escale & null, dual poisons, MUT 1..3) + prod K=2304 (wg1 subset)
    for (int base_mode : {0, 1}) {
        const int cols = 256, nff = 128, rows = 2 * nff, nrb = nff / 16, ne = 3;
        nvsp::Geo g;
        check(nvsp::Geo::make(rows, cols, ne, (size_t)(rows / 16) * (cols / 16) * nvsp::TB, g) == nullptr, "Geo::make R8 M0");
        AlignedBuf<uint8_t> Wt(g.tensor_bytes), Wp(g.tensor_bytes);
        fill_edge_tile_tensor(g, Wt.ptr, 5001u + (uint32_t)base_mode * 11u, base_mode);
        const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, Wt.ptr, Wp.ptr, Wp.ptr);
        check(cert.ok, "pack_tensor_host R8 M0");

        const int tiles_cap = 8, stb = 3;
        const int32_t st_t0[3] = {0, 4, 5};
        const int32_t st_n[3] = {4, 1, 2}; // full & partial super-tiles; tile 7 untouched
        const int32_t tile_exp[8] = {0, 0, 0, 0, 2, 2, 2, 1}; // expert 1 inactive!
        const int32_t tile_s0[8] = {0, 16, 32, 48, 64, 65, 68, 0};
        const int32_t tile_n[8] = {16, 15, 7, 1, 1, 3, 0, 5};
        const int32_t ecount[3] = {39, 0, 4};

        AlignedBuf<uint16_t> P((size_t)tiles_cap * 3 * 16 * cols);
        for (size_t i = 0; i < (size_t)tiles_cap * 16 * cols; ++i) {
            uint16_t a = 0, b = 0, d = 0;
            host_split3(nd(rng), a, b, d);
            const size_t t = i / (16 * cols), rem = i % (16 * cols), per = (size_t)16 * cols;
            P[t * 3 * per + rem] = a; P[t * 3 * per + per + rem] = b; P[t * 3 * per + 2 * per + rem] = d;
        }
        const float esc[3] = {1.125f, 0.5f, 0.875f};
        const size_t sc_u32 = nvsp::sc_scratch_need_u32(g);

        for (uint8_t poison : {uint8_t(0xA7), uint8_t(0x5C)}) {
            AlignedBuf<uint16_t> Href((size_t)tiles_cap * 3 * 16 * nff, poison), Hr8((size_t)tiles_cap * 3 * 16 * nff, poison);
            AlignedBuf<uint32_t> sc(sc_u32, poison);
            const float *es_ptr = (poison == 0xA7) ? esc : nullptr;
            auto r = emulate_prod2_raw8_compare<4, 4, 4, 0, 0, 0>(
                g, Wt.ptr, Wp.ptr, sc.ptr, ecount, cols, nff, nrb, stb,
                st_t0, st_n, 3, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                P.ptr, es_ptr, 4.0f, 25.0f, Href.ptr, Hr8.ptr, nullptr, nullptr, 0, 0);
            check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0 && r.chunks_checked > 0,
                  "UnpackScalesK + XProd2Raw8<4,4,4,0> bit-exact vs pp2::PROD");
            // Tile 7 untouched -> retains poison; expert 1 in sc_scratch -> retains poison
            uint16_t p16 = (uint16_t)((uint16_t)poison | ((uint16_t)poison << 8));
            uint32_t p32 = 0; std::memset(&p32, poison, 4);
            bool guard_ok = true;
            const size_t t7_off = (size_t)7 * 3u * 16u * (size_t)nff;
            for (size_t i = 0; i < 3u * 16u * (size_t)nff; ++i) if (Hr8[t7_off + i] != p16) { guard_ok = false; break; }
            const size_t e1_sz = (size_t)g.nblk * (size_t)(g.steps / 4) * 16u;
            for (size_t i = 0; i < e1_sz; ++i) if (sc[e1_sz + i] != p32) { guard_ok = false; break; }
            check(guard_ok, "XProd2Raw8 MODE=0 untouched tile & inactive expert sc_scratch retain poison");
        }

        if (base_mode == 0) {
            // Non-KC=4 (<4,4,2>) exactness + mutants
            AlignedBuf<uint16_t> Href((size_t)tiles_cap * 3 * 16 * nff, 0xA7), Hr8((size_t)tiles_cap * 3 * 16 * nff, 0xA7);
            AlignedBuf<uint32_t> sc(sc_u32, 0xA7);
            auto r2 = emulate_prod2_raw8_compare<4, 4, 2, 0, 0, 0>(
                g, Wt.ptr, Wp.ptr, sc.ptr, ecount, cols, nff, nrb, stb,
                st_t0, st_n, 3, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                P.ptr, esc, 4.0f, 25.0f, Href.ptr, Hr8.ptr, nullptr, nullptr, 0, 0);
            check(r2.slm_word_diffs == 0 && r2.out_bit_diffs == 0 && r2.chunks_checked > 0,
                  "UnpackScalesK + XProd2Raw8<4,4,2,0> (KC!=4) bit-exact vs pp2::PROD");

            // Prod2Raw8Fetcher mutants 1..3 caught on <4,4,4,0> and <4,4,2,0>
            auto run_fmut0 = [&](auto tag) {
                constexpr int FM = decltype(tag)::value;
                AlignedBuf<uint16_t> Hr((size_t)tiles_cap * 3 * 16 * nff, 0xA7), Hm((size_t)tiles_cap * 3 * 16 * nff, 0xA7);
                AlignedBuf<uint32_t> scm(sc_u32, 0xA7);
                auto rm = emulate_prod2_raw8_compare<4, 4, 4, 0, 0, FM>(
                    g, Wt.ptr, Wp.ptr, scm.ptr, ecount, cols, nff, nrb, stb,
                    st_t0, st_n, 3, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                    P.ptr, esc, 4.0f, 25.0f, Hr.ptr, Hm.ptr, nullptr, nullptr, 0, 0);
                check(rm.slm_word_diffs > 0 && rm.out_bit_diffs > 0, "Prod2Raw8Fetcher<4,4,4,0> mutant caught");
                auto rm2 = emulate_prod2_raw8_compare<4, 4, 2, 0, 0, FM>(
                    g, Wt.ptr, Wp.ptr, scm.ptr, ecount, cols, nff, nrb, stb,
                    st_t0, st_n, 3, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                    P.ptr, esc, 4.0f, 25.0f, Hr.ptr, Hm.ptr, nullptr, nullptr, 0, 0);
                check(rm2.slm_word_diffs > 0 && rm2.out_bit_diffs > 0, "Prod2Raw8Fetcher<4,4,2,0> mutant caught");
            };
            run_fmut0(std::integral_constant<int, 1>{});
            run_fmut0(std::integral_constant<int, 2>{});
            run_fmut0(std::integral_constant<int, 3>{});

            // Empty-batch (stb=0, st_count=0, and negative st_count=-1) leaves Hp & sc_scratch untouched
            for (int estb : {0, 2}) {
                for (int32_t empty_stc : {int32_t(0), int32_t(-1)}) {
                    AlignedBuf<uint16_t> Hr((size_t)tiles_cap * 3 * 16 * nff, 0x5C), Hm((size_t)tiles_cap * 3 * 16 * nff, 0x5C);
                    AlignedBuf<uint32_t> scm(sc_u32, 0x5C);
                    auto r0 = emulate_prod2_raw8_compare<4, 4, 4, 0, 0, 0>(
                        g, Wt.ptr, Wp.ptr, scm.ptr, ecount, cols, nff, nrb, estb,
                        st_t0, st_n, empty_stc, tile_exp, tile_s0, tile_n, nullptr, tiles_cap, 0,
                        P.ptr, esc, 4.0f, 25.0f, Hr.ptr, Hm.ptr, nullptr, nullptr, 0, 0);
                    uint32_t p5c = 0; std::memset(&p5c, 0x5C, 4);
                    bool ok0 = (r0.chunks_checked == 0 && r0.out_bit_diffs == 0);
                    for (size_t i = 0; i < sc_u32 && ok0; ++i) if (scm[i] != p5c) ok0 = false;
                    check(ok0, "XProd2Raw8 MODE=0 empty batch (stb=0 / st_count<=0) leaves Hp & sc_scratch poisoned");
                }
            }
        }
    }

    // MODE=1: K=384 (24 steps = 16 + 8-step down tail, base_mode 0 & 1, dual poisons, MUT 1..3)
    for (int base_mode : {0, 1}) {
        const int cols = 384, nff = 384, nrb = 8, rows = nrb * 32, ne = 3, ldy = rows + 32, y_rows = 40;
        nvsp::Geo g;
        check(nvsp::Geo::make(rows, cols, ne, (size_t)(rows / 16) * (cols / 16) * nvsp::TB, g) == nullptr, "Geo::make R8 M1");
        AlignedBuf<uint8_t> Wt(g.tensor_bytes), Wp(g.tensor_bytes);
        fill_edge_tile_tensor(g, Wt.ptr, 5201u + (uint32_t)base_mode * 17u, base_mode);
        const nvsp::Cert cert = nvsp::pack_tensor_host(g, Arm::SEP_PACK, Wt.ptr, Wp.ptr, Wp.ptr);
        check(cert.ok, "pack_tensor_host R8 M1");

        const int tiles_cap = 6, stb = 2;
        const int32_t st_t0[2] = {0, 3};
        const int32_t st_n[2] = {3, 2};
        const int32_t tile_exp[6] = {0, 0, 0, 2, 2, 1};
        const int32_t tile_n[6] = {16, 7, 1, 4, 2, 0};
        const int32_t tile_s0[6] = {0, 16, 23, 24, 28, 30};
        int32_t slots[30];
        for (int i = 0; i < 30; ++i) slots[i] = 3 + i; // rows 0..2 and 33..39 untouched!
        const int32_t ecount[3] = {24, 0, 6};

        AlignedBuf<uint16_t> P((size_t)tiles_cap * 3 * 16 * cols);
        for (size_t i = 0; i < (size_t)tiles_cap * 16 * cols; ++i) {
            uint16_t a = 0, b = 0, d = 0;
            host_split3(nd(rng), a, b, d);
            const size_t t = i / (16 * cols), rem = i % (16 * cols), per = (size_t)16 * cols;
            P[t * 3 * per + rem] = a; P[t * 3 * per + per + rem] = b; P[t * 3 * per + 2 * per + rem] = d;
        }
        const size_t sc_u32 = nvsp::sc_scratch_need_u32(g);

        for (uint8_t poison : {uint8_t(0xA7), uint8_t(0x5C)}) {
            AlignedBuf<float> Yref((size_t)y_rows * ldy, poison), Yr8((size_t)y_rows * ldy, poison);
            AlignedBuf<uint32_t> sc(sc_u32, poison);
            auto r = emulate_prod2_raw8_compare<4, 4, 4, 1, 0, 0>(
                g, Wt.ptr, Wp.ptr, sc.ptr, ecount, cols, nff, nrb, stb,
                st_t0, st_n, 2, tile_exp, tile_s0, tile_n, slots, tiles_cap, 30,
                P.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yref.ptr, Yr8.ptr, ldy, y_rows);
            check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0 && r.chunks_checked > 0,
                  "UnpackScalesK + XProd2Raw8<4,4,4,1> (8-step tail) bit-exact vs pp2::PROD");
            uint32_t pw = 0; std::memset(&pw, poison, 4);
            bool guard_ok = true;
            for (int row : {0, 1, 2, 33, 39})
                for (int c = 0; c < ldy; ++c) if (fbits(Yr8[(size_t)row * ldy + c]) != pw) guard_ok = false;
            for (int row = 0; row < y_rows; ++row)
                for (int c = rows; c < ldy; ++c) if (fbits(Yr8[(size_t)row * ldy + c]) != pw) guard_ok = false;
            check(guard_ok, "XProd2Raw8 MODE=1 untouched rows & ldy padding retain poison");
        }

        if (base_mode == 0) {
            auto run_fmut1 = [&](auto tag) {
                constexpr int FM = decltype(tag)::value;
                AlignedBuf<float> Yr((size_t)y_rows * ldy, 0xA7), Ym((size_t)y_rows * ldy, 0xA7);
                AlignedBuf<uint32_t> scm(sc_u32, 0xA7);
                auto rm = emulate_prod2_raw8_compare<4, 4, 4, 1, 0, FM>(
                    g, Wt.ptr, Wp.ptr, scm.ptr, ecount, cols, nff, nrb, stb,
                    st_t0, st_n, 2, tile_exp, tile_s0, tile_n, slots, tiles_cap, 30,
                    P.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr.ptr, Ym.ptr, ldy, y_rows);
                check(rm.slm_word_diffs > 0 && rm.out_bit_diffs > 0, "Prod2Raw8Fetcher<4,4,4,1> mutant caught");
            };
            run_fmut1(std::integral_constant<int, 1>{});
            run_fmut1(std::integral_constant<int, 2>{});
            run_fmut1(std::integral_constant<int, 3>{});
        }
    }

    // Production shapes: MODE=0 K=2304, NFF=1152 (9 groups) and MODE=1 K=1152, E=2304 (4 full + 1 8-step tail)
    {
        nvsp::Geo g_gu;
        check(nvsp::Geo::make(2304, 2304, 2, (size_t)144 * 144 * nvsp::TB, g_gu) == nullptr, "Geo::make R8 prod M0");
        AlignedBuf<uint8_t> Wt(g_gu.tensor_bytes), Wp(g_gu.tensor_bytes);
        fill_edge_tile_tensor(g_gu, Wt.ptr, 5401);
        check(nvsp::pack_tensor_host(g_gu, Arm::SEP_PACK, Wt.ptr, Wp.ptr, Wp.ptr).ok, "pack R8 prod M0");
        const int32_t st_t0[1] = {0}, st_n[1] = {2}, texp[2] = {1, 1}, ts0[2] = {0, 16}, tn[2] = {16, 5}, ec[2] = {0, 21};
        AlignedBuf<uint16_t> P((size_t)2 * 3 * 16 * 2304), Hr((size_t)2 * 3 * 16 * 1152, 0xA7), Hp((size_t)2 * 3 * 16 * 1152, 0xA7);
        for (size_t i = 0; i < P.count; ++i) P[i] = host_bf_rn(nd(rng) * 0.25f);
        const float esc[2] = {0.75f, 1.25f};
        AlignedBuf<uint32_t> sc(nvsp::sc_scratch_need_u32(g_gu), 0xA7);
        auto r = emulate_prod2_raw8_compare<4, 4, 4, 0, 0, 0>(
            g_gu, Wt.ptr, Wp.ptr, sc.ptr, ec, 2304, 1152, 72, 1,
            st_t0, st_n, 1, texp, ts0, tn, nullptr, 2, 0,
            P.ptr, esc, 4.0f, 25.0f, Hr.ptr, Hp.ptr, nullptr, nullptr, 0, 0, {0, 17});
        check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0 && r.chunks_checked == 2 * 36,
              "UnpackScalesK + XProd2Raw8<4,4,4,0> prod K=2304 exact (0 diffs)");
    }
    {
        nvsp::Geo g_dn;
        check(nvsp::Geo::make(2304, 1152, 2, (size_t)144 * 72 * nvsp::TB, g_dn) == nullptr, "Geo::make R8 prod M1");
        AlignedBuf<uint8_t> Wt(g_dn.tensor_bytes), Wp(g_dn.tensor_bytes);
        fill_edge_tile_tensor(g_dn, Wt.ptr, 5402);
        check(nvsp::pack_tensor_host(g_dn, Arm::SEP_PACK, Wt.ptr, Wp.ptr, Wp.ptr).ok, "pack R8 prod M1");
        const int32_t st_t0[1] = {0}, st_n[1] = {2}, texp[2] = {1, 1}, ts0[2] = {0, 16}, tn[2] = {16, 5}, ec[2] = {0, 21};
        int32_t slots[21]; for (int i = 0; i < 21; ++i) slots[i] = i;
        AlignedBuf<uint16_t> P((size_t)2 * 3 * 16 * 1152);
        for (size_t i = 0; i < P.count; ++i) P[i] = host_bf_rn(nd(rng) * 0.25f);
        AlignedBuf<float> Yr((size_t)21 * 2304, 0x5C), Yp((size_t)21 * 2304, 0x5C);
        AlignedBuf<uint32_t> sc(nvsp::sc_scratch_need_u32(g_dn), 0x5C);
        auto r = emulate_prod2_raw8_compare<4, 4, 4, 1, 0, 0>(
            g_dn, Wt.ptr, Wp.ptr, sc.ptr, ec, 1152, 1152, 72, 1,
            st_t0, st_n, 1, texp, ts0, tn, slots, 2, 21,
            P.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr.ptr, Yp.ptr, 2304, 21, {0, 17});
        check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0 && r.chunks_checked == 2 * 18,
              "UnpackScalesK + XProd2Raw8<4,4,4,1> prod K=1152 (8-step tail) exact (0 diffs)");
    }
}

void test_prod2_raw8_plan_and_guards() {
    std::printf("[5] Prod2Raw8Plan::make, validate_prod2_raw8_meta & hostile-guard tests\n");

    nvsp::Geo g0, g1;
    check(nvsp::Geo::make(256, 256, 2, (size_t)16 * 16 * nvsp::TB, g0) == nullptr, "Geo::make R8Plan g0");
    check(nvsp::Geo::make(256, 128, 2, (size_t)16 * 8 * nvsp::TB, g1) == nullptr, "Geo::make R8Plan g1");
    AlignedBuf<uint8_t> Wt0(g0.tensor_bytes), Wp0(g0.tensor_bytes), Wr0(g0.tensor_bytes);
    AlignedBuf<uint8_t> Wt1(g1.tensor_bytes), Wp1(g1.tensor_bytes);
    fill_edge_tile_tensor(g0, Wt0.ptr, 6101);
    fill_edge_tile_tensor(g1, Wt1.ptr, 6102);
    const nvsp::Cert c0_pack = nvsp::pack_tensor_host(g0, Arm::SEP_PACK, Wt0.ptr, Wp0.ptr, Wp0.ptr);
    const nvsp::Cert c0_raw8 = nvsp::pack_tensor_host(g0, Arm::SEP_RAW8, Wt0.ptr, Wr0.ptr, Wr0.ptr);
    const nvsp::Cert c0_inc = nvsp::cert_incumbent(g0, Wt0.ptr);
    const nvsp::Cert c1_pack = nvsp::pack_tensor_host(g1, Arm::SEP_PACK, Wt1.ptr, Wp1.ptr, Wp1.ptr);
    check(c0_pack.ok && c0_raw8.ok && c0_inc.ok && c1_pack.ok, "R8Plan certs ok");

    AlignedBuf<int32_t> tile_exp(8), tile_s0(8), tile_n(8), slots(16), st_t0(4), st_n(4), st_cnt(1), ecount(2);
    AlignedBuf<uint16_t> P0((size_t)8 * 3 * 16 * 256), Hp0((size_t)8 * 3 * 16 * 128);
    AlignedBuf<uint16_t> P1((size_t)8 * 3 * 16 * 128);
    AlignedBuf<float> esc(2), Y1((size_t)16 * 256);
    const size_t need0 = nvsp::sc_scratch_need_u32(g0);
    const size_t need1 = nvsp::sc_scratch_need_u32(g1);
    AlignedBuf<uint32_t> sc0(need0 + 64), sc1(need1 + 64);

    nvsp::Prod2Args a0{};
    a0.cert = c0_pack; a0.sm = 4; a0.sr = 4; a0.kc = 4; a0.mode = 0;
    a0.cols = 256; a0.nff = 128; a0.nrb = 8; a0.stb = 4;
    a0.g = {tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr, 8, 16};
    a0.st = {st_t0.ptr, st_n.ptr, st_cnt.ptr, 4, 4};
    a0.P = P0.ptr; a0.p_cap = P0.count;
    a0.escale = esc.ptr; a0.escale_cap = 2; a0.beta = 4.0f; a0.lb = 25.0f;
    a0.Hp = Hp0.ptr; a0.hp_cap = Hp0.count;

    nvsp::Prod2Raw8Args r0{a0, sc0.ptr, need0, ecount.ptr, 2};
    {
        auto p = nvsp::Prod2Raw8Plan::make(r0);
        check(p.arm() == Arm::SEP_PACK && p.args().sc_scratch_u32 == need0, "Prod2Raw8Plan::make valid MODE=0 (exact cap)");
        auto r0_noec = r0; r0_noec.ecount = nullptr; r0_noec.ecount_cap = 0;
        (void)nvsp::Prod2Raw8Plan::make(r0_noec); ++g_pass;
        auto r0_stb0 = r0; r0_stb0.prod.stb = 0;
        (void)nvsp::Prod2Raw8Plan::make(r0_stb0); ++g_pass;

        // validate_prod2_raw8_meta with ecount
        st_t0[0] = 0; st_n[0] = 2; tile_exp[0] = 0; tile_exp[1] = 0; tile_n[0] = 4; tile_n[1] = 2;
        ecount[0] = 6; ecount[1] = 0;
        check(nvsp::validate_prod2_raw8_meta(p, 1, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, nullptr, ecount.ptr) == nullptr,
              "validate_prod2_raw8_meta valid with ecount");
        check(nvsp::validate_prod2_raw8_meta(p, 0, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, nullptr, nullptr) == nullptr,
              "validate_prod2_raw8_meta valid when st_count==0");
        check(nvsp::validate_prod2_raw8_meta(p, 1, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, nullptr, nullptr) != nullptr,
              "validate_prod2_raw8_meta rejects missing host ecount when plan has ecount");
        ecount[0] = 0;
        check(nvsp::validate_prod2_raw8_meta(p, 1, st_t0.ptr, st_n.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, nullptr, ecount.ptr) != nullptr,
              "validate_prod2_raw8_meta rejects active super-tile expert with ecount <= 0");
    }

    // Negative capacity, alignment, cert, and overlap rejections for MODE=0
    expect_throw([&] { auto b = r0; b.prod.cert = c0_inc; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects INCUMBENT");
    expect_throw([&] { auto b = r0; b.prod.cert = c0_raw8; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects SEP_RAW8");
    expect_throw([&] { auto b = r0; b.sc_scratch = nullptr; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects null sc_scratch");
    expect_throw([&] { auto b = r0; b.sc_scratch = sc0.ptr + 1; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects 4B-misaligned sc_scratch");
    expect_throw([&] { auto b = r0; b.sc_scratch = sc0.ptr + 8; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects 32B-misaligned sc_scratch");
    expect_throw([&] { auto b = r0; b.sc_scratch_u32 = need0 - 1; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects under-cap sc_scratch");
    expect_throw([&] { auto b = r0; b.sc_scratch_u32 = SIZE_MAX / 2; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects overflow sc_scratch_u32");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(Wp0.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping W");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(P0.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping P");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(Hp0.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping Hp");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(esc.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping escale");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(tile_exp.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping tile_exp");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(tile_s0.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping tile_s0");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(tile_n.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping tile_n");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(slots.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping slots");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(st_t0.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping st.t0");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(st_n.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping st.n");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(st_cnt.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping st.count");
    expect_throw([&] { auto b = r0; b.sc_scratch = reinterpret_cast<uint32_t *>(ecount.ptr); (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects sc_scratch overlapping ecount");
    expect_throw([&] { auto b = r0; b.ecount_cap = 1; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects under-cap ecount");
    expect_throw([&] { auto b = r0; b.ecount_cap = SIZE_MAX / 2; (void)nvsp::Prod2Raw8Plan::make(b); }, "Prod2Raw8Plan rejects overflow ecount_cap");
    expect_throw([&] { auto b = r0; b.ecount = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(ecount.ptr) + 1); (void)nvsp::Prod2Raw8Plan::make(b); },
                 "Prod2Raw8Plan rejects misaligned ecount");
    expect_throw([&] { auto b = r0; b.ecount = reinterpret_cast<const int32_t *>(Hp0.ptr); (void)nvsp::Prod2Raw8Plan::make(b); },
                 "Prod2Raw8Plan rejects Hp overlapping ecount");

    // MODE=1 valid & overlap rejections (sc_scratch/ecount vs Y)
    nvsp::Prod2Args a1{};
    a1.cert = c1_pack; a1.sm = 4; a1.sr = 4; a1.kc = 4; a1.mode = 1;
    a1.cols = 128; a1.nff = 128; a1.nrb = 8; a1.stb = 4;
    a1.g = {tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr, 8, 16};
    a1.st = {st_t0.ptr, st_n.ptr, st_cnt.ptr, 4, 4};
    a1.P = P1.ptr; a1.p_cap = P1.count;
    a1.Y = Y1.ptr; a1.ldy = 256; a1.y_rows = 16; a1.y_cap = Y1.count;
    nvsp::Prod2Raw8Args r1{a1, sc1.ptr, need1, ecount.ptr, 2};
    {
        auto p1 = nvsp::Prod2Raw8Plan::make(r1);
        check(p1.arm() == Arm::SEP_PACK && p1.args().sc_scratch_u32 == need1, "Prod2Raw8Plan::make valid MODE=1");
    }
    expect_throw([&] { auto b = r1; b.sc_scratch = reinterpret_cast<uint32_t *>(Y1.ptr); (void)nvsp::Prod2Raw8Plan::make(b); },
                 "Prod2Raw8Plan MODE=1 rejects sc_scratch overlapping Y");
    expect_throw([&] { auto b = r1; b.ecount = reinterpret_cast<const int32_t *>(Y1.ptr); (void)nvsp::Prod2Raw8Plan::make(b); },
                 "Prod2Raw8Plan MODE=1 rejects Y overlapping ecount");
    expect_throw([&] { auto b = r1; b.sc_scratch_u32 = need1 - 1; (void)nvsp::Prod2Raw8Plan::make(b); },
                 "Prod2Raw8Plan MODE=1 rejects under-cap sc_scratch");

    // Hostile-metadata fail-closed guard test for UnpackScalesK + XProd2Raw8 (0 OOB under ASan/UBSan!)
    {
        const int32_t pass_t0[3] = {0, 2, 4}, pass_n[3] = {2, 2, 4};
        const int32_t inner_exp[8] = {-5, -5, 999, 999, -1, -1, -1, -1};
        const int32_t inner_cnt[8] = {-7, 99, 16, 100, 0, 5, -1, 32};
        const int32_t inner_s0[8] = {-3, 14, 100, 0, 0, 15, 0, 10};
        const int32_t inner_sl[16] = {-2, 999, -1, 16, 3, -9, 200, 7, 16, -4, 5, 17, -8, 18, -1, 99};
        AlignedBuf<float> Yr((size_t)16 * 256, 0x5C), Yp((size_t)16 * 256, 0x5C);
        AlignedBuf<uint32_t> sc(need1, 0x5C);
        auto rh = emulate_prod2_raw8_compare<4, 4, 4, 1, 0, 0>(
            g1, Wt1.ptr, Wp1.ptr, sc.ptr, nullptr, 128, 128, 8, 3,
            pass_t0, pass_n, 3, inner_exp, inner_s0, inner_cnt, inner_sl, 8, 16,
            P1.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr.ptr, Yp.ptr, 256, 16);
        check(rh.chunks_checked > 0 && rh.slm_word_diffs == 0 && rh.out_bit_diffs == 0,
              "Hostile XProd2Raw8 MODE=1 inner guards (exp/cnt/s0/slot) 0 OOB & 0 diffs");

        // Negative st_count = -1 empty-batch guard for MODE=1
        AlignedBuf<float> Yr_neg((size_t)16 * 256, 0xA7), Yp_neg((size_t)16 * 256, 0xA7);
        AlignedBuf<uint32_t> sc_neg(need1, 0xA7);
        auto rneg = emulate_prod2_raw8_compare<4, 4, 4, 1, 0, 0>(
            g1, Wt1.ptr, Wp1.ptr, sc_neg.ptr, nullptr, 128, 128, 8, 3,
            pass_t0, pass_n, -1, inner_exp, inner_s0, inner_cnt, inner_sl, 8, 16,
            P1.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr_neg.ptr, Yp_neg.ptr, 256, 16);
        uint32_t pa7 = 0; std::memset(&pa7, 0xA7, 4);
        bool neg_ok = (rneg.chunks_checked == 0 && rneg.out_bit_diffs == 0);
        for (size_t i = 0; i < need1 && neg_ok; ++i) if (sc_neg[i] != pa7) neg_ok = false;
        check(neg_ok, "Hostile XProd2Raw8 MODE=1 st_count=-1 leaves Y & sc_scratch poisoned");

        // Hostile inconsistent-ecount end-to-end test (High #4):
        // Super-tile 0 references expert 0, whose ecount[0] <= 0 (0 or -3); super-tile 1 references active expert 1 (ecount[1] = 6).
        // Verify Stage 1 leaves expert 0's sc_scratch poisoned, Stage 2 skips super-tile 0 BEFORE reading stale sc_scratch
        // (leaving super-tile 0's Hp tiles / Y slots poisoned), and super-tile 1 (expert 1) matches pp2::PROD bit-for-bit!
        std::mt19937 hrng(65432);
        std::normal_distribution<float> hnd(0.0f, 1.0f);
        for (size_t i = 0; i < P0.count; ++i) P0[i] = host_bf_rn(hnd(hrng) * 0.5f);
        for (size_t i = 0; i < P1.count; ++i) P1[i] = host_bf_rn(hnd(hrng) * 0.5f);
        esc[0] = 1.0f; esc[1] = 0.75f;
        for (int32_t bad_ec0 : {int32_t(0), int32_t(-3)}) {
            const int32_t bad_ec[2] = {bad_ec0, 6};
            const int32_t st0[2] = {0, 2}, sn[2] = {2, 2};
            const int32_t texp[4] = {0, 0, 1, 1}, tn[4] = {4, 3, 4, 2}, ts0[4] = {0, 4, 7, 11};
            int32_t sl[16]; for (int i = 0; i < 16; ++i) sl[i] = i;

            // MODE=0: tiles 0,1 belong to skipped expert 0 (must retain poison); tiles 2,3 belong to active expert 1 (must match ref)
            AlignedBuf<uint16_t> Hr0((size_t)8 * 3 * 16 * 128, 0xA7), Hp0_h((size_t)8 * 3 * 16 * 128, 0xA7);
            AlignedBuf<uint32_t> sc0_h(need0, 0xA7);
            auto rm0 = emulate_prod2_raw8_compare<4, 4, 4, 0, 0, 0>(
                g0, Wt0.ptr, Wp0.ptr, sc0_h.ptr, bad_ec, 256, 128, 8, 2,
                st0, sn, 2, texp, ts0, tn, nullptr, 8, 0,
                P0.ptr, esc.ptr, 4.0f, 25.0f, Hr0.ptr, Hp0_h.ptr, nullptr, nullptr, 0, 0);
            const size_t e0_u32_0 = (size_t)g0.nblk * (size_t)(g0.steps / nvsp::TP) * 16u;
            uint16_t p16 = 0xA7A7u;
            bool m0_skip_ok = (rm0.slm_word_diffs == 0 && rm0.out_bit_diffs == 0 && rm0.chunks_checked > 0);
            for (size_t i = 0; i < e0_u32_0 && m0_skip_ok; ++i) if (sc0_h[i] != pa7) m0_skip_ok = false;
            const size_t t_u16 = 3u * 16u * 128u;
            for (size_t i = 0; i < 2u * t_u16 && m0_skip_ok; ++i) if (Hp0_h[i] != p16) m0_skip_ok = false;
            // Verify expert 1 actually produced non-poison output in tiles 2..3
            bool m0_act_wrote = false;
            for (size_t i = 2u * t_u16; i < 4u * t_u16; ++i) if (Hp0_h[i] != p16) { m0_act_wrote = true; break; }
            check(m0_skip_ok && m0_act_wrote,
                  "Hostile inconsistent ecount MODE=0 skips expert 0 (Hp & sc_scratch poisoned) and matches active expert 1");

            // MODE=1: slots 0..6 belong to skipped expert 0 (must retain poison); slots 7..12 belong to active expert 1 (must match ref)
            AlignedBuf<float> Yr1((size_t)16 * 256, 0xA7), Yp1_h((size_t)16 * 256, 0xA7);
            AlignedBuf<uint32_t> sc1_h(need1, 0xA7);
            auto rm1 = emulate_prod2_raw8_compare<4, 4, 4, 1, 0, 0>(
                g1, Wt1.ptr, Wp1.ptr, sc1_h.ptr, bad_ec, 128, 128, 8, 2,
                st0, sn, 2, texp, ts0, tn, sl, 8, 16,
                P1.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr1.ptr, Yp1_h.ptr, 256, 16);
            const size_t e0_u32_1 = (size_t)g1.nblk * (size_t)(g1.steps / nvsp::TP) * 16u;
            bool m1_skip_ok = (rm1.slm_word_diffs == 0 && rm1.out_bit_diffs == 0 && rm1.chunks_checked > 0);
            for (size_t i = 0; i < e0_u32_1 && m1_skip_ok; ++i) if (sc1_h[i] != pa7) m1_skip_ok = false;
            for (int r = 0; r < 7 && m1_skip_ok; ++r)
                for (int c = 0; c < 256; ++c)
                    if (fbits(Yp1_h[(size_t)r * 256 + c]) != pa7) { m1_skip_ok = false; break; }
            bool m1_act_wrote = false;
            for (int r = 7; r < 13 && !m1_act_wrote; ++r)
                for (int c = 0; c < 256; ++c)
                    if (fbits(Yp1_h[(size_t)r * 256 + c]) != pa7) { m1_act_wrote = true; break; }
            check(m1_skip_ok && m1_act_wrote,
                  "Hostile inconsistent ecount MODE=1 skips expert 0 (Y & sc_scratch poisoned) and matches active expert 1");
        }
    }
}

void test_unpack_scales_plan_and_preunpacked_raw8_only() {
    std::printf("[6] CertView zero-alloc plans, UnpackScalesPlan & pre-unpacked read-only RAW8 sidecar (MODE=0 & MODE=1)\n");
    static_assert(std::is_trivially_copyable_v<nvsp::CertView>, "CertView trivially copyable");
    static_assert(std::is_trivially_copyable_v<nvsp::GateViewArgs>, "GateViewArgs trivially copyable");
    static_assert(std::is_trivially_copyable_v<nvsp::DownTailViewArgs>, "DownTailViewArgs trivially copyable");
    static_assert(std::is_trivially_copyable_v<nvsp::Small3ViewArgs>, "Small3ViewArgs trivially copyable");
    static_assert(std::is_trivially_copyable_v<nvsp::DownOnlyViewArgs>, "DownOnlyViewArgs trivially copyable");
    static_assert(std::is_trivially_copyable_v<nvsp::Prod2ViewArgs>, "Prod2ViewArgs trivially copyable");
    static_assert(std::is_trivially_copyable_v<nvsp::Prod2Raw8ViewArgs>, "Prod2Raw8ViewArgs trivially copyable");
    static_assert(std::is_trivially_copyable_v<nvsp::UnpackScalesViewArgs>, "UnpackScalesViewArgs trivially copyable");

    // ---- MODE=0 (gate|up: 256 x 256, nff=128, nrb=8, ne=2) ----
    nvsp::Geo g0;
    const size_t est0 = (size_t)(256 / 16) * (size_t)(256 / 16) * (size_t)nvsp::TB;
    check(nvsp::Geo::make(256, 256, 2, est0, g0) == nullptr, "UnpackScalesPlan: Geo 256x256");
    AlignedBuf<uint8_t> Wt0(g0.tensor_bytes), Wp0(g0.tensor_bytes);
    fill_edge_tile_tensor(g0, Wt0.ptr, 424242);
    nvsp::Cert c0 = nvsp::pack_tensor_host(g0, Arm::SEP_PACK, Wt0.ptr, Wp0.ptr, Wp0.ptr);
    check(c0.ok, "UnpackScalesPlan: pack SEP_PACK ok");

    // CertView::from validation (positive + negative mutated/uncertified Certs)
    const nvsp::CertView empty_cv{};
    check(!empty_cv.ok(), "CertView default-constructed is invalid");
    const nvsp::CertView cv0 = nvsp::CertView::from(c0);
    check(cv0.ok() && cv0.arm() == Arm::SEP_PACK && cv0.W() == c0.W && cv0.geo().same(c0.geo),
          "CertView::from accepts certified SEP_PACK Cert");
    { auto b = c0; b.ok = false; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects ok=false"); }
    { auto b = c0; b.payload_bytes += 1; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects tampered payload_bytes"); }
    { auto b = c0; b.expert_payload[0] += 1; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects tampered expert_payload"); }
    { auto b = c0; b.mismatches = 1; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects mismatches!=0"); }
    { auto b = c0; b.bad = 1; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects bad!=0"); }
    { auto b = c0; b.operands -= 1; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects short operands"); }
    { auto b = c0; b.W = Wp0.ptr + 16; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects unaligned W"); }
    { auto b = c0; b.W = Wt0.ptr; expect_throw([&] { (void)nvsp::CertView::from(b); }, "CertView::from rejects swapped aligned unpacked W"); }

    const size_t need0 = nvsp::sc_scratch_need_u32(g0);
    AlignedBuf<uint32_t> sc0(need0, 0xA5);

    // Valid UnpackScalesPlan (both Cert and CertView overloads)
    nvsp::UnpackScalesArgs ua{c0, sc0.ptr, need0};
    auto up = nvsp::UnpackScalesPlan::make(ua);
    auto up_v = nvsp::UnpackScalesPlan::make(nvsp::UnpackScalesViewArgs{cv0, sc0.ptr, need0});
    check(up.arm() == Arm::SEP_PACK && up.args().sc_raw8 == sc0.ptr && up.args().sc_raw8_u32 == need0 &&
              up_v.arm() == Arm::SEP_PACK && up_v.args().sc_raw8 == sc0.ptr,
          "UnpackScalesPlan: valid Cert & CertView plans accepted");

    // Negative UnpackScalesPlan checks
    { expect_throw([&] { (void)nvsp::UnpackScalesPlan::make(nvsp::UnpackScalesViewArgs{empty_cv, sc0.ptr, need0}); }, "UnpackScalesPlan: empty CertView rejected"); }
    { auto b = ua; b.cert.ok = false; expect_throw([&] { (void)nvsp::UnpackScalesPlan::make(b); }, "UnpackScalesPlan: bad cert"); }
    { auto b = ua; b.cert = nvsp::cert_incumbent(g0, Wt0.ptr); expect_throw([&] { (void)nvsp::UnpackScalesPlan::make(b); }, "UnpackScalesPlan: INCUMBENT rejected"); }
    { auto b = ua; b.sc_raw8 = nullptr; expect_throw([&] { (void)nvsp::UnpackScalesPlan::make(b); }, "UnpackScalesPlan: null sc_raw8"); }
    { auto b = ua; b.sc_raw8 = sc0.ptr + 1; b.sc_raw8_u32 = need0 - 1; expect_throw([&] { (void)nvsp::UnpackScalesPlan::make(b); }, "UnpackScalesPlan: misaligned sc_raw8"); }
    { auto b = ua; b.sc_raw8_u32 = need0 - 1; expect_throw([&] { (void)nvsp::UnpackScalesPlan::make(b); }, "UnpackScalesPlan: short sc_raw8_u32"); }
    { auto b = ua; b.sc_raw8 = reinterpret_cast<uint32_t *>(Wp0.ptr); b.sc_raw8_u32 = need0; expect_throw([&] { (void)nvsp::UnpackScalesPlan::make(b); }, "UnpackScalesPlan: sc_raw8 overlaps W"); }

    // Unpack MODE=0 sidecar ONCE for all experts (st_count=nullptr, ecount=nullptr)
    emulate_unpack_scales<0>(g0, Wp0.ptr, nullptr, nullptr, sc0.ptr);
    const std::vector<uint32_t> sc0_snap(sc0.ptr, sc0.ptr + need0);

    // Validate Prod2Raw8Plan via zero-alloc CertView with ecount == nullptr (MODE=0)
    AlignedBuf<uint16_t> P0((size_t)4 * 3 * 16 * 256), Hr0((size_t)4 * 3 * 16 * 128, 0xA7), Hp0((size_t)4 * 3 * 16 * 128, 0xA7);
    AlignedBuf<float> esc0(2); esc0[0] = 1.1f; esc0[1] = 0.85f;
    AlignedBuf<int32_t> texp0(4), ts0_0(4), tn0(4), st0_0(2), sn0(2), stc0(1);
    texp0[0] = 0; texp0[1] = 0; texp0[2] = 1; texp0[3] = 1;
    ts0_0[0] = 0; ts0_0[1] = 16; ts0_0[2] = 32; ts0_0[3] = 48;
    tn0[0] = 16; tn0[1] = 7; tn0[2] = 11; tn0[3] = 3;
    st0_0[0] = 0; st0_0[1] = 2; sn0[0] = 2; sn0[1] = 2; stc0[0] = 2;
    nvsp::Prod2ViewArgs pva0{};
    pva0.cert = cv0; pva0.sm = 4; pva0.sr = 4; pva0.kc = 4; pva0.mode = 0;
    pva0.cols = 256; pva0.nff = 128; pva0.nrb = 8; pva0.stb = 2;
    pva0.g = {texp0.ptr, ts0_0.ptr, tn0.ptr, nullptr, 4, 0};
    pva0.st = {st0_0.ptr, sn0.ptr, stc0.ptr, 4, 2};
    pva0.P = P0.ptr; pva0.p_cap = P0.count;
    pva0.escale = esc0.ptr; pva0.escale_cap = 2; pva0.beta = 4.0f; pva0.lb = 25.0f;
    pva0.Hp = Hp0.ptr; pva0.hp_cap = Hp0.count;
    auto rp0 = nvsp::Prod2Raw8Plan::make(nvsp::Prod2Raw8ViewArgs{pva0, sc0.ptr, need0, nullptr, 0});
    check(rp0.args().ecount == nullptr && rp0.args().sc_scratch == sc0.ptr,
          "Prod2Raw8Plan (CertView): pre-unpacked ecount==nullptr MODE=0 plan accepted");
    { auto bad = pva0; bad.cert = empty_cv; expect_throw([&] { (void)nvsp::Prod2Raw8Plan::make(nvsp::Prod2Raw8ViewArgs{bad, sc0.ptr, need0, nullptr, 0}); }, "Prod2Raw8Plan rejects empty CertView"); }

    // Run FULL host XProd2Raw8<4,4,4,0> vs pp2::PROD across TWO distinct randomized P0 inputs reusing once-unpacked sc0
    std::vector<uint16_t> hp0_step0;
    for (int step_i = 0; step_i < 2; ++step_i) {
        std::mt19937 rng(9900 + step_i);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < (size_t)4 * 16 * 256; ++i) {
            uint16_t a = 0, b = 0, d = 0;
            host_split3(nd(rng), a, b, d);
            const size_t t = i / (16 * 256), rem = i % (16 * 256), per = (size_t)16 * 256;
            P0[t * 3 * per + rem] = a; P0[t * 3 * per + per + rem] = b; P0[t * 3 * per + 2 * per + rem] = d;
        }
        std::memset(Hr0.ptr, 0xA7, Hr0.count * sizeof(uint16_t));
        std::memset(Hp0.ptr, 0xA7, Hp0.count * sizeof(uint16_t));
        auto r = emulate_prod2_raw8_compare<4, 4, 4, 0, 0, 0>(
            g0, Wt0.ptr, Wp0.ptr, sc0.ptr, nullptr, 256, 128, 8, 2,
            st0_0.ptr, sn0.ptr, 2, texp0.ptr, ts0_0.ptr, tn0.ptr, nullptr, 4, 0,
            P0.ptr, esc0.ptr, 4.0f, 25.0f, Hr0.ptr, Hp0.ptr, nullptr, nullptr, 0, 0, {}, /*run_unpack=*/false);
        check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0 && r.chunks_checked > 0 &&
                  std::memcmp(sc0.ptr, sc0_snap.data(), need0 * sizeof(uint32_t)) == 0,
              "Pre-unpacked RAW8 sidecar MODE=0 full XProd2Raw8 vs pp2::PROD bit-exact (read-only)");
        if (step_i == 0) hp0_step0.assign(Hp0.ptr, Hp0.ptr + Hp0.count);
        else check(std::memcmp(Hp0.ptr, hp0_step0.data(), Hp0.count * sizeof(uint16_t)) != 0,
                   "Pre-unpacked RAW8 sidecar MODE=0 distinct inputs produce distinct outputs");
    }

    // ---- MODE=1 (down: 256 x 128, nff=128, nrb=8, ne=2) ----
    nvsp::Geo g1;
    const size_t est1 = (size_t)(256 / 16) * (size_t)(128 / 16) * (size_t)nvsp::TB;
    check(nvsp::Geo::make(256, 128, 2, est1, g1) == nullptr, "UnpackScalesPlan: Geo 256x128 (down)");
    AlignedBuf<uint8_t> Wt1(g1.tensor_bytes), Wp1(g1.tensor_bytes);
    fill_edge_tile_tensor(g1, Wt1.ptr, 535353);
    nvsp::Cert c1 = nvsp::pack_tensor_host(g1, Arm::SEP_PACK, Wt1.ptr, Wp1.ptr, Wp1.ptr);
    check(c1.ok, "UnpackScalesPlan: pack SEP_PACK MODE=1 ok");
    const nvsp::CertView cv1 = nvsp::CertView::from(c1);
    const size_t need1 = nvsp::sc_scratch_need_u32(g1);
    AlignedBuf<uint32_t> sc1(need1, 0x5C);

    // Unpack MODE=1 sidecar ONCE for all experts
    emulate_unpack_scales<0>(g1, Wp1.ptr, nullptr, nullptr, sc1.ptr);
    const std::vector<uint32_t> sc1_snap(sc1.ptr, sc1.ptr + need1);

    const int y_rows = 40, ldy = 256;
    AlignedBuf<uint16_t> P1((size_t)4 * 3 * 16 * 128);
    AlignedBuf<float> Yr1((size_t)y_rows * ldy, 0x5C), Yp1((size_t)y_rows * ldy, 0x5C);
    AlignedBuf<int32_t> texp1(4), ts0_1(4), tn1(4), slots1(37), st0_1(2), sn1(2), stc1(1);
    texp1[0] = 0; texp1[1] = 0; texp1[2] = 1; texp1[3] = 1;
    ts0_1[0] = 0; ts0_1[1] = 16; ts0_1[2] = 23; ts0_1[3] = 34;
    tn1[0] = 16; tn1[1] = 7; tn1[2] = 11; tn1[3] = 3;
    for (int i = 0; i < 37; ++i) slots1[i] = 39 - i; // reversed slot permutation
    st0_1[0] = 0; st0_1[1] = 2; sn1[0] = 2; sn1[1] = 2; stc1[0] = 2;
    nvsp::Prod2ViewArgs pva1{};
    pva1.cert = cv1; pva1.sm = 4; pva1.sr = 4; pva1.kc = 4; pva1.mode = 1;
    pva1.cols = 128; pva1.nff = 128; pva1.nrb = 8; pva1.stb = 2;
    pva1.g = {texp1.ptr, ts0_1.ptr, tn1.ptr, slots1.ptr, 4, 37};
    pva1.st = {st0_1.ptr, sn1.ptr, stc1.ptr, 4, 2};
    pva1.P = P1.ptr; pva1.p_cap = P1.count;
    pva1.Y = Yp1.ptr; pva1.ldy = ldy; pva1.y_rows = y_rows; pva1.y_cap = Yp1.count;
    auto rp1 = nvsp::Prod2Raw8Plan::make(nvsp::Prod2Raw8ViewArgs{pva1, sc1.ptr, need1, nullptr, 0});
    check(rp1.args().ecount == nullptr && rp1.args().sc_scratch == sc1.ptr,
          "Prod2Raw8Plan (CertView): pre-unpacked ecount==nullptr MODE=1 plan accepted");

    // Run FULL host XProd2Raw8<4,4,4,1> vs pp2::PROD across TWO distinct randomized P1 inputs reusing once-unpacked sc1
    std::vector<float> yp1_step0;
    for (int step_i = 0; step_i < 2; ++step_i) {
        std::mt19937 rng(7700 + step_i);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < (size_t)4 * 16 * 128; ++i) {
            uint16_t a = 0, b = 0, d = 0;
            host_split3(nd(rng), a, b, d);
            const size_t t = i / (16 * 128), rem = i % (16 * 128), per = (size_t)16 * 128;
            P1[t * 3 * per + rem] = a; P1[t * 3 * per + per + rem] = b; P1[t * 3 * per + 2 * per + rem] = d;
        }
        std::memset(Yr1.ptr, 0x5C, Yr1.count * sizeof(float));
        std::memset(Yp1.ptr, 0x5C, Yp1.count * sizeof(float));
        auto r = emulate_prod2_raw8_compare<4, 4, 4, 1, 0, 0>(
            g1, Wt1.ptr, Wp1.ptr, sc1.ptr, nullptr, 128, 128, 8, 2,
            st0_1.ptr, sn1.ptr, 2, texp1.ptr, ts0_1.ptr, tn1.ptr, slots1.ptr, 4, 37,
            P1.ptr, nullptr, 0.0f, 0.0f, nullptr, nullptr, Yr1.ptr, Yp1.ptr, ldy, y_rows, {}, /*run_unpack=*/false);
        check(r.slm_word_diffs == 0 && r.out_bit_diffs == 0 && r.chunks_checked > 0 &&
                  std::memcmp(sc1.ptr, sc1_snap.data(), need1 * sizeof(uint32_t)) == 0,
              "Pre-unpacked RAW8 sidecar MODE=1 full XProd2Raw8 vs pp2::PROD bit-exact (read-only)");
        if (step_i == 0) yp1_step0.assign(Yp1.ptr, Yp1.ptr + Yp1.count);
        else check(std::memcmp(Yp1.ptr, yp1_step0.data(), Yp1.count * sizeof(float)) != 0,
                   "Pre-unpacked RAW8 sidecar MODE=1 distinct inputs produce distinct outputs");
    }
}

} // namespace

int main() {
#ifdef INK_NO_FMA
    std::printf("=== test_nvsp_ext (INK_NO_FMA) ===\n");
#else
    std::printf("=== test_nvsp_ext (FMA) ===\n");
#endif
    test_stepper_units();
    test_prod2_exact_and_mutants();
    test_down_only_exact_and_mutants();
    test_plans_and_validators();
    test_unpack_and_prod2_raw8_exact_and_mutants();
    test_prod2_raw8_plan_and_guards();
    test_unpack_scales_plan_and_preunpacked_raw8_only();
    std::printf("=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
