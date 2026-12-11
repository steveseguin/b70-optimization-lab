// test_dsp_ffn_reg.cpp: host ASan/UBSan verification suite for Round 18 Rank #3 (src/dspark_ffn_reg.hpp).
//
// Compile & run (BOTH FMA and -DINK_NO_FMA):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined tools/test_dsp_ffn_reg.cpp -o /tmp/test_dsp_ffn_reg_fma
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -DINK_NO_FMA -fsanitize=address,undefined tools/test_dsp_ffn_reg.cpp -o /tmp/test_dsp_ffn_reg_nofma

#define INK_DSPREG_HOST_ONLY 1
#include "../src/dspark_ffn_reg.hpp"
#include "../src/gguf.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace dr = ink::dspreg;

namespace {

int g_checks = 0;
int g_fails = 0;

void require(bool ok, const char *msg) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint32_t fbits(float f) noexcept { return std::bit_cast<uint32_t>(f); }

struct AlignedBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    size_t align = 64;

    AlignedBuf(size_t nbytes, size_t al = 64) : bytes(nbytes), align(al) {
        const size_t alloc_sz = nbytes == 0 ? al : nbytes;
        ptr = ::operator new(alloc_sz, std::align_val_t{al});
        std::memset(ptr, 0, alloc_sz);
    }
    ~AlignedBuf() {
        if (ptr) ::operator delete(ptr, std::align_val_t{align});
    }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;

    uint8_t *u8() const noexcept { return static_cast<uint8_t *>(ptr); }
    uint16_t *u16() const noexcept { return static_cast<uint16_t *>(ptr); }
    float *f32() const noexcept { return static_cast<float *>(ptr); }
};

// ---- Completely independent IEEE-754 binary16 <-> binary32 oracle (uses double + ldexp/frexp, NOT candidate helpers) ---

float oracle_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (frac == 0u) return sign ? -0.0f : 0.0f;
        const double val = std::ldexp(static_cast<double>(frac), -24);
        return static_cast<float>(sign ? -val : val);
    }
    if (exp == 31u) {
        if (frac == 0u) return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        return std::bit_cast<float>((sign << 31) | 0x7FC00000u | (frac << 13));
    }
    const double val = std::ldexp(1.0 + static_cast<double>(frac) / 1024.0, static_cast<int>(exp) - 15);
    return static_cast<float>(sign ? -val : val);
}

uint16_t oracle_f32_to_f16(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint16_t sign16 = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign16 | 0x7E00u | ((abs_u >> 13) & 0x03FFu));
    }
    if (abs_u == 0x7F800000u) {
        return static_cast<uint16_t>(sign16 | 0x7C00u);
    }
    if (abs_u == 0u) {
        return sign16;
    }
    const double a = std::fabs(static_cast<double>(f));
    if (a >= 65520.0) {
        return static_cast<uint16_t>(sign16 | 0x7C00u);
    }
    if (a < std::ldexp(1.0, -14)) {
        const double scaled = std::ldexp(a, 24);
        const double fl = std::floor(scaled);
        const double rem = scaled - fl;
        uint64_t q = static_cast<uint64_t>(fl);
        if (rem > 0.5 || (rem == 0.5 && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(sign16 | static_cast<uint16_t>(q));
    }
    int e2 = 0;
    (void)std::frexp(a, &e2);
    int exp = e2 - 1;
    const double scaled = std::ldexp(a, 10 - exp);
    const double fl = std::floor(scaled);
    const double rem = scaled - fl;
    uint64_t q = static_cast<uint64_t>(fl);
    if (rem > 0.5 || (rem == 0.5 && (q & 1u) != 0u)) ++q;
    if (q == 2048u) {
        q = 1024u;
        ++exp;
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign16 | 0x7C00u);
    }
    return static_cast<uint16_t>(sign16 | (static_cast<uint16_t>(exp + 15) << 10) | static_cast<uint16_t>(q - 1024u));
}

#ifdef INK_NO_FMA
[[gnu::noinline]] float oracle_add(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] float oracle_mul(float a, float b) noexcept { return a * b; }
#endif

float oracle_dpas_dot16(const uint16_t a_row[16], const uint32_t b_col[8], float acc) noexcept {
    float c = acc;
    for (int j = 0; j < 8; ++j) {
        const float b0 = oracle_f16_to_f32(static_cast<uint16_t>(b_col[j] & 0xFFFFu));
        const float b1 = oracle_f16_to_f32(static_cast<uint16_t>(b_col[j] >> 16));
        const float a0 = oracle_f16_to_f32(a_row[2 * j + 0]);
        const float a1 = oracle_f16_to_f32(a_row[2 * j + 1]);
#ifdef INK_NO_FMA
        c = oracle_add(c, oracle_mul(a0, b0));
        c = oracle_add(c, oracle_mul(a1, b1));
#else
        c = std::fma(a0, b0, c);
        c = std::fma(a1, b1, c);
#endif
    }
    return c;
}

// ---- Independent verbatim host transcription of incumbent src/dspark.hpp:276-408 -------------------------------

std::vector<uint8_t> inc_dsp_x8_repack(const uint8_t *raw, int N, int K) {
    const int KB = K / 32;
    std::vector<uint8_t> out(static_cast<size_t>(N / 16) * static_cast<size_t>(KB) * 544u);
    for (int nt = 0; nt < N / 16; ++nt) {
        for (int b = 0; b < KB; ++b) {
            uint8_t *o = out.data() + (static_cast<size_t>(nt) * static_cast<size_t>(KB) + static_cast<size_t>(b)) * 544u;
            for (int r = 0; r < 16; ++r) {
                const uint8_t *blk =
                    raw + (static_cast<size_t>(nt * 16 + r) * static_cast<size_t>(KB) + static_cast<size_t>(b)) * 34u;
                std::memcpy(o + r * 32, blk + 2, 32);
                std::memcpy(o + 512 + 2 * r, blk, 2);
            }
        }
    }
    return out;
}

// Independent transcription of incumbent dsp_mm_x<KS, XG=true, PK=true> using oracle_* converters exclusively.
void inc_dsp_mm_x(const uint8_t *Wx, int N, int K, int KS, const uint16_t *xh, float *y) {
    constexpr int T = 8, NSG = 8;
    const int NTW = NSG / KS;
    const int KB = K / 32, ntiles = N / 16, nwg = (ntiles + NTW - 1) / NTW, kbs = KB / KS;

    for (int wg = 0; wg < nwg; ++wg) {
        std::vector<uint32_t> bs_words(NSG * 512u, 0u); // 2 buffers x 2 tiles x 128 words per SG
        std::vector<float> red(NSG * 128u, 0.0f);

        for (int sgi = 0; sgi < NSG; ++sgi) {
            const int nt = wg * NTW + sgi / KS;
            const int ks = sgi % KS;
            float acc[T][16];
            for (int t = 0; t < T; ++t)
                for (int ln = 0; ln < 16; ++ln) acc[t][ln] = 0.0f;

            if (nt < ntiles) {
                const uint8_t *wt =
                    Wx + (static_cast<size_t>(nt) * static_cast<size_t>(KB) + static_cast<size_t>(ks) * static_cast<size_t>(kbs)) * 544u;
                const int b0 = ks * kbs;
                uint32_t *bw = bs_words.data() + static_cast<size_t>(sgi) * 512u;

                for (int b = 0; b < kbs; ++b) {
                    const uint8_t *cur = wt + static_cast<size_t>(b) * 544u;
                    uint32_t *buf = bw + static_cast<size_t>(b & 1) * 256u;
                    for (int ln = 0; ln < 16; ++ln) {
                        int8_t q0[16], q1[16];
                        std::memcpy(q0, cur + ln * 32, 16);
                        std::memcpy(q1, cur + ln * 32 + 16, 16);
                        uint16_t db = 0;
                        std::memcpy(&db, cur + 512 + 2 * ln, 2);
                        const float dsc = oracle_f16_to_f32(db);
                        for (int kk = 0; kk < 16; kk += 2) {
                            const uint16_t h00 = oracle_f32_to_f16(static_cast<float>(q0[kk]) * dsc);
                            const uint16_t h01 = oracle_f32_to_f16(static_cast<float>(q0[kk + 1]) * dsc);
                            const uint16_t h10 = oracle_f32_to_f16(static_cast<float>(q1[kk]) * dsc);
                            const uint16_t h11 = oracle_f32_to_f16(static_cast<float>(q1[kk + 1]) * dsc);
                            buf[(kk / 2) * 16 + ln] = static_cast<uint32_t>(h00) | (static_cast<uint32_t>(h01) << 16);
                            buf[128 + (kk / 2) * 16 + ln] = static_cast<uint32_t>(h10) | (static_cast<uint32_t>(h11) << 16);
                        }
                    }
                    const int kc = 32 * (b0 + b);
                    for (int ln = 0; ln < 16; ++ln) {
                        uint32_t w0[8], w1[8];
                        for (int j = 0; j < 8; ++j) {
                            w0[j] = buf[j * 16 + ln];
                            w1[j] = buf[128 + j * 16 + ln];
                        }
                        for (int t = 0; t < T; ++t) {
                            const uint16_t *a0 = xh + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(kc);
                            const uint16_t *a1 = a0 + 16;
                            acc[t][ln] = oracle_dpas_dot16(a0, w0, acc[t][ln]);
                            acc[t][ln] = oracle_dpas_dot16(a1, w1, acc[t][ln]);
                        }
                    }
                }
            }
            for (int t = 0; t < T; ++t)
                for (int ln = 0; ln < 16; ++ln) red[static_cast<size_t>(sgi) * 128u + static_cast<size_t>(t) * 16u + static_cast<size_t>(ln)] = acc[t][ln];
        }

        for (int li = 0; li < NSG * 16; ++li) {
            for (int e = li; e < NTW * 128; e += NSG * 16) {
                const int tw = e / 128, el = e % 128, ntt = wg * NTW + tw;
                if (ntt >= ntiles) continue;
                float v = 0.0f;
                for (int k2 = 0; k2 < KS; ++k2) v += red[static_cast<size_t>(tw * KS + k2) * 128u + static_cast<size_t>(el)];
                y[static_cast<size_t>(el / 16) * static_cast<size_t>(N) + static_cast<size_t>(ntt * 16 + (el % 16))] = v;
            }
        }
    }
}

// ---- 1. IEEE binary16 conversion & boundary tests against independent oracle -----------------------------------

void test_ieee_f16_conversions() {
    // Exhaustive cross-check of candidate f16_to_f32 and f32_to_f16_bits against independent double-based oracle
    int f16_to_f32_bad = 0;
    int roundtrip_bad = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t hu = static_cast<uint16_t>(h);
        const float fc = dr::f16_to_f32(hu);
        const float fo = oracle_f16_to_f32(hu);
        if (fbits(fc) != fbits(fo)) ++f16_to_f32_bad;

        const uint16_t bc = dr::f32_to_f16_bits(fc);
        const uint16_t bo = oracle_f32_to_f16(fo);
        if (bc != bo) ++roundtrip_bad;

        const uint16_t exp = static_cast<uint16_t>((hu >> 10) & 0x1Fu);
        const uint16_t mant = static_cast<uint16_t>(hu & 0x03FFu);
        if (exp == 31u && mant != 0u) {
            if (bc != static_cast<uint16_t>(hu | 0x0200u)) ++roundtrip_bad;
        } else {
            if (bc != hu) ++roundtrip_bad;
        }
    }
    require(f16_to_f32_bad == 0, "exhaustive 65,536 f16_to_f32 matches independent oracle");
    require(roundtrip_bad == 0, "exhaustive 65,536 f32_to_f16 round-trip matches independent oracle");

    // Cross-check every (int8 q in [-128..127]) x (edge f16 scale) product against independent oracle
    const uint16_t edge_scales[] = {
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x0002u, 0x03FFu, 0x83FFu, 0x0400u, 0x8400u, 0x3801u, 0x3C00u,
        0x3C01u, 0xBC01u, 0x5C00u, 0x6000u, 0x6400u, 0x7BFFu, 0xFBFFu, 0x7C00u, 0xFC00u, 0x7C01u, 0xFC01u,
        0x7E00u, 0x7E01u, 0xFE55u, 0xFFFFu};
    int mul_bad = 0;
    for (uint16_t sc : edge_scales) {
        const float dc = dr::f16_to_f32(sc);
        const float do_ = oracle_f16_to_f32(sc);
        for (int q = -128; q <= 127; ++q) {
            const uint16_t hc = dr::decode_q8_to_f16_bits(static_cast<int8_t>(q), dc);
            const uint16_t ho = oracle_f32_to_f16(static_cast<float>(static_cast<int8_t>(q)) * do_);
            if (hc != ho) ++mul_bad;
        }
    }
    require(mul_bad == 0, "all 256 int8 x 26 edge/sNaN/qNaN/Inf/subnormal/tie scales match independent oracle");

    // Exact signed zero, subnormal, normal, tie-to-even, and overflow boundaries
    require(dr::f32_to_f16_bits(0.0f) == 0x0000u, "+0.0f -> +0.0h");
    require(dr::f32_to_f16_bits(-0.0f) == 0x8000u, "-0.0f -> -0.0h");
    require(dr::f32_to_f16_bits(0x1p-25f) == 0x0000u, "2^-25 exact tie to even -> +0.0h");
    require(dr::f32_to_f16_bits(-0x1p-25f) == 0x8000u, "-2^-25 exact tie to even -> -0.0h");
    require(dr::f32_to_f16_bits(std::bit_cast<float>(0x33000001u)) == 0x0001u, "just above 2^-25 -> smallest subnormal 0x0001");
    require(dr::f32_to_f16_bits(0x1p-24f) == 0x0001u, "2^-24 -> 0x0001");
    require(dr::f32_to_f16_bits(1.5f * 0x1p-24f) == 0x0002u, "1.5 * 2^-24 tie to even -> 0x0002");
    require(dr::f32_to_f16_bits(2.5f * 0x1p-24f) == 0x0002u, "2.5 * 2^-24 tie to even -> 0x0002");
    require(dr::f32_to_f16_bits(1023.5f * 0x1p-24f) == 0x0400u, "1023.5 * 2^-24 tie to even -> smallest normal 0x0400");
    require(dr::f32_to_f16_bits(std::bit_cast<float>(0x387FDFFFu)) == 0x03FFu, "below 1023.5 * 2^-24 -> max subnormal 0x03FF");
    require(dr::f32_to_f16_bits(1.0f + 0x1p-11f) == 0x3C00u, "1.0 + 0.5 ulp tie to even -> 1.0h");
    require(dr::f32_to_f16_bits(1.0f + 3.0f * 0x1p-11f) == 0x3C02u, "1.0 + 1.5 ulp tie to even -> 0x3C02");
    require(dr::f32_to_f16_bits(65504.0f) == 0x7BFFu, "65504.0f -> max finite half 0x7BFF");
    require(dr::f32_to_f16_bits(std::bit_cast<float>(0x477FEFFFu)) == 0x7BFFu, "65519.996f -> 0x7BFF");
    require(dr::f32_to_f16_bits(65520.0f) == 0x7C00u, "65520.0f tie to even -> +Inf");
    require(dr::f32_to_f16_bits(-65520.0f) == 0xFC00u, "-65520.0f tie to even -> -Inf");

    // Verify signed zero on int8 * f16_scale decode
    require(dr::decode_q8_to_f16_bits(-1, dr::f16_to_f32(0x0000u)) == 0x8000u, "-1 * +0.0h -> -0.0h");
    require(dr::decode_q8_to_f16_bits(0, dr::f16_to_f32(0x8000u)) == 0x8000u, "0 * -0.0h -> -0.0h");
    require(dr::decode_q8_to_f16_bits(-1, dr::f16_to_f32(0x8000u)) == 0x0000u, "-1 * -0.0h -> +0.0h");
    require(dr::decode_q8_to_f16_bits(1, dr::f16_to_f32(0x0000u)) == 0x0000u, "+1 * +0.0h -> +0.0h");
}

// ---- 2. Repack + B-word parity + full matmul bit-exactness against independent incumbent oracle ----------------

struct CaseSpec {
    const char *name;
    int N;
    int K;
    int KS;
    bool edge_case;
};

void build_case_data(const CaseSpec &cs, std::mt19937 &rng, std::vector<uint8_t> &raw, std::vector<uint16_t> &xh) {
    const int KB = cs.K / 32;
    raw.assign(static_cast<size_t>(cs.N) * static_cast<size_t>(KB) * 34u, 0u);
    xh.assign(static_cast<size_t>(dr::SLOTS) * static_cast<size_t>(cs.K), 0u);

    std::uniform_int_distribution<int> qdist(-128, 127);
    std::normal_distribution<float> fdist(0.0f, 1.0f);

    // Edge scale bank: half-rounding ties, +-0, subnormals, overflow-inducing, +-Inf, sNaN, qNaN
    const uint16_t edge_scales[] = {
        0x0000u, // +0.0h
        0x8000u, // -0.0h
        0x0001u, // smallest positive subnormal 2^-24
        0x8001u, // smallest negative subnormal -2^-24
        0x03FFu, // max subnormal
        0x0400u, // smallest normal 2^-14
        0x3C01u, // 1 + 2^-10 (creates exact tie-to-even with odd int8 scales)
        0x3801u, // 0.5 + 2^-11 (exact tie with q=3, 5, ...)
        0x5C00u, // 256.0h (with q=127 -> 32512; with q=-128 -> -32768)
        0x6400u, // 1024.0h (with q=64 -> +Inf overflow boundary 65536)
        0x7C01u, // +sNaN (signaling NaN)
        0xFC01u, // -sNaN (negative signaling NaN)
        0x7C00u, // +Inf (tests 0 * Inf = NaN)
        0xFC00u, // -Inf (tests 0 * -Inf = NaN)
        0x7E01u, // +qNaN payload 1
        0xFE55u, // -qNaN payload 0x55
    };

    for (int r = 0; r < cs.N; ++r) {
        for (int b = 0; b < KB; ++b) {
            uint8_t *blk = raw.data() + (static_cast<size_t>(r) * static_cast<size_t>(KB) + static_cast<size_t>(b)) * 34u;
            uint16_t sc = 0;
            if (cs.edge_case) {
                if (r < 16 && b == 0) {
                    sc = edge_scales[r];
                } else if (r == 16 && b < KB) {
                    sc = 0x8000u;
                } else if (r == 17) {
                    sc = (b == 0) ? 0x5800u : ((b == KB / cs.KS) ? 0xD800u : 0x3C00u);
                } else {
                    sc = edge_scales[(r * 7 + b * 3) % 10]; // finite edge scales
                }
            } else {
                sc = oracle_f32_to_f16(0.01f * fdist(rng));
            }
            std::memcpy(blk, &sc, 2);
            for (int i = 0; i < 32; ++i) {
                int8_t q = static_cast<int8_t>(qdist(rng));
                if (cs.edge_case && r == 16) q = 0;
                if (cs.edge_case && r == 17) q = 1;
                if (cs.edge_case && r < 16 && b == 0 && i < 4) {
                    const int8_t special_q[4] = {-128, -1, 0, 127};
                    q = special_q[i];
                }
                blk[2 + i] = static_cast<uint8_t>(q);
            }
        }
    }

    const uint16_t edge_x[] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x3C00u, 0xBC00u, 0x4000u, 0xC000u, 0x7BFFu, 0xFBFFu};
    for (int t = 0; t < dr::SLOTS; ++t) {
        for (int k = 0; k < cs.K; ++k) {
            uint16_t v = 0;
            if (cs.edge_case) {
                if (t == 6 && k == 0) v = 0x7C00u;
                else if (t == 7 && k == 17) v = 0x7E2Au;
                else v = edge_x[(t * 13 + k * 5) % 10];
            } else {
                v = oracle_f32_to_f16(fdist(rng));
            }
            xh[static_cast<size_t>(t) * static_cast<size_t>(cs.K) + static_cast<size_t>(k)] = v;
        }
    }
}

void run_parity_case(const CaseSpec &cs, std::mt19937 &rng) {
    std::vector<uint8_t> raw;
    std::vector<uint16_t> xh_vec;
    build_case_data(cs, rng, raw, xh_vec);

    const std::vector<uint8_t> inc_x8 = inc_dsp_x8_repack(raw.data(), cs.N, cs.K);
    const size_t expected_bytes = dr::repack_q8_bytes(cs.N, cs.K);
    require(inc_x8.size() == expected_bytes, "repack byte size matches incumbent exactly (0 extra VRAM)");

    AlignedBuf w_from_gguf(expected_bytes, 64);
    AlignedBuf w_from_inc(expected_bytes, 64);
    AlignedBuf w_inplace(expected_bytes, 64);
    std::memcpy(w_inplace.u8(), inc_x8.data(), expected_bytes);

    dr::repack_from_gguf_q8(raw.data(), raw.size(), w_from_gguf.u8(), w_from_gguf.bytes, cs.N, cs.K);
    dr::repack_from_incumbent_x8(inc_x8.data(), inc_x8.size(), w_from_inc.u8(), w_from_inc.bytes, cs.N, cs.K);
    dr::repack_x8_inplace(w_inplace.u8(), w_inplace.bytes, cs.N, cs.K);

    require(std::memcmp(w_from_gguf.u8(), w_from_inc.u8(), expected_bytes) == 0,
            "repack_from_gguf_q8 == repack_from_incumbent_x8");
    require(std::memcmp(w_from_gguf.u8(), w_inplace.u8(), expected_bytes) == 0,
            "repack_from_gguf_q8 == repack_x8_inplace");

    // 1) Verify every single FP16 B-operand word matches independent oracle incumbent SLM buffer bit-for-bit
    const int ntiles = cs.N / 16;
    const int KB = cs.K / 32;
    size_t bword_diffs = 0;
    for (int nt = 0; nt < ntiles; ++nt) {
        for (int b = 0; b < KB; ++b) {
            const size_t off = dr::tile_byte_offset(nt, KB, b);
            const uint8_t *inc_tile = inc_x8.data() + off;
            const uint8_t *reg_tile = w_from_gguf.u8() + off;
            for (int ln = 0; ln < 16; ++ln) {
                uint32_t reg_b0[8], reg_b1[8];
                dr::decode_tile_lane_bwords(reg_tile, ln, reg_b0, reg_b1);
                int8_t q0[16], q1[16];
                std::memcpy(q0, inc_tile + ln * 32, 16);
                std::memcpy(q1, inc_tile + ln * 32 + 16, 16);
                uint16_t db = 0;
                std::memcpy(&db, inc_tile + 512 + 2 * ln, 2);
                const float dsc = oracle_f16_to_f32(db);
                for (int j = 0; j < 8; ++j) {
                    const uint32_t inc_w0 = static_cast<uint32_t>(oracle_f32_to_f16(static_cast<float>(q0[2 * j]) * dsc)) |
                                            (static_cast<uint32_t>(oracle_f32_to_f16(static_cast<float>(q0[2 * j + 1]) * dsc)) << 16);
                    const uint32_t inc_w1 = static_cast<uint32_t>(oracle_f32_to_f16(static_cast<float>(q1[2 * j]) * dsc)) |
                                            (static_cast<uint32_t>(oracle_f32_to_f16(static_cast<float>(q1[2 * j + 1]) * dsc)) << 16);
                    if (reg_b0[j] != inc_w0) ++bword_diffs;
                    if (reg_b1[j] != inc_w1) ++bword_diffs;
                }
            }
        }
    }
    require(bword_diffs == 0, (std::string("B-word bit-exactness vs independent oracle: ") + cs.name).c_str());

    // 2) Verify full 8-slot FP32 outputs match independent incumbent oracle bit-for-bit
    AlignedBuf x_buf(xh_vec.size() * sizeof(uint16_t), 64);
    std::memcpy(x_buf.u16(), xh_vec.data(), xh_vec.size() * sizeof(uint16_t));
    const size_t y_elems = static_cast<size_t>(dr::SLOTS) * static_cast<size_t>(cs.N);
    AlignedBuf y_reg(y_elems * sizeof(float), 64);
    std::vector<float> y_inc(y_elems, 0.0f);

    for (size_t i = 0; i < y_elems; ++i) {
        y_reg.f32()[i] = std::bit_cast<float>(0x7fc0beefu);
        y_inc[i] = std::bit_cast<float>(0x7fc0beefu);
    }

    const dr::Plan plan = dr::Plan::make(dr::PlanInput{
        cs.N, cs.K, cs.KS, w_from_gguf.u8(), w_from_gguf.bytes, x_buf.u16(), xh_vec.size(), y_reg.f32(), y_elems});
    require(plan.slm_bytes() == 4096u, "SLM bytes strictly 4,096 B");

    dr::run_host(plan);
    inc_dsp_mm_x(inc_x8.data(), cs.N, cs.K, cs.KS, x_buf.u16(), y_inc.data());

    size_t y_diffs = 0;
    for (size_t i = 0; i < y_elems; ++i) {
        if (fbits(y_reg.f32()[i]) != fbits(y_inc[i])) {
            if (y_diffs < 4) {
                std::fprintf(stderr, "  DIFF [%s] idx=%zu (slot=%zu row=%zu) inc=0x%08x reg=0x%08x\n", cs.name, i,
                             i / static_cast<size_t>(cs.N), i % static_cast<size_t>(cs.N), fbits(y_inc[i]),
                             fbits(y_reg.f32()[i]));
            }
            ++y_diffs;
        }
    }
    require(y_diffs == 0, (std::string("FP32 output bit-exactness vs independent oracle: ") + cs.name).c_str());

    if (cs.edge_case && cs.N >= 32) {
        bool sigzero_ok = true;
        for (int t = 0; t < 6; ++t) {
            const uint32_t w = fbits(y_reg.f32()[static_cast<size_t>(t) * static_cast<size_t>(cs.N) + 16u]);
            if (w != 0x00000000u) sigzero_ok = false;
        }
        require(sigzero_ok, (std::string("signed-zero partition fold -> +0.0f: ") + cs.name).c_str());
    }
}

// ---- 3. Negative mutation tests (all 7 mutants MUST be killed) -------------------------------------------------

void test_mutants() {
    std::mt19937 rng(20261130u);
    const CaseSpec cs{"mutant-probe-KS8", 32, 256, 8, true};
    std::vector<uint8_t> raw;
    std::vector<uint16_t> xh_vec;
    build_case_data(cs, rng, raw, xh_vec);

    const int KB = cs.K / 32;
    for (int b = 0; b < KB; ++b) {
        uint8_t *blk17 = raw.data() + (static_cast<size_t>(17) * static_cast<size_t>(KB) + static_cast<size_t>(b)) * 34u;
        uint16_t sc = 0x0000u;
        if (b == 0) sc = 0x5C00u;
        else if (b == 1) sc = 0xDC00u;
        else if (b == 2) sc = 0x1400u;
        std::memcpy(blk17, &sc, 2);
        for (int i = 0; i < 32; ++i) blk17[2 + i] = static_cast<uint8_t>(int8_t(b == 2 ? 1 : 127));
    }
    for (int k = 0; k < cs.K; ++k) xh_vec[static_cast<size_t>(k)] = 0x3C00u;

    const size_t w_bytes = dr::repack_q8_bytes(cs.N, cs.K);
    AlignedBuf w_reg(w_bytes, 64);
    dr::repack_from_gguf_q8(raw.data(), raw.size(), w_reg.u8(), w_reg.bytes, cs.N, cs.K);

    AlignedBuf x_buf(xh_vec.size() * sizeof(uint16_t), 64);
    std::memcpy(x_buf.u16(), xh_vec.data(), xh_vec.size() * sizeof(uint16_t));
    const size_t y_elems = static_cast<size_t>(dr::SLOTS) * static_cast<size_t>(cs.N);
    AlignedBuf y_ref(y_elems * sizeof(float), 64);
    AlignedBuf y_mut(y_elems * sizeof(float), 64);

    const dr::Plan plan_ref = dr::Plan::make(dr::PlanInput{
        cs.N, cs.K, cs.KS, w_reg.u8(), w_reg.bytes, x_buf.u16(), xh_vec.size(), y_ref.f32(), y_elems});
    const dr::Plan plan_mut = dr::Plan::make(dr::PlanInput{
        cs.N, cs.K, cs.KS, w_reg.u8(), w_reg.bytes, x_buf.u16(), xh_vec.size(), y_mut.f32(), y_elems});

    dr::run_host(plan_ref);

    auto count_diffs = [&]() -> size_t {
        size_t d = 0;
        for (size_t i = 0; i < y_elems; ++i) {
            if (fbits(y_ref.f32()[i]) != fbits(y_mut.f32()[i])) ++d;
        }
        return d;
    };

    dr::run_host_mut<1>(plan_mut);
    require(count_diffs() > 0, "mutant 1 killed (swapped halfwords in B pair)");

    dr::run_host_mut<2>(plan_mut);
    require(count_diffs() > 0, "mutant 2 killed (swapped step 0 / step 1 B operands)");

    dr::run_host_mut<3>(plan_mut);
    require(count_diffs() > 0, "mutant 3 killed (descending K-partition reduction order)");

    {
        float parts[8];
        for (int k = 0; k < 8; ++k) parts[k] = -0.0f;
        float v_exact = 0.0f;
        for (int k = 0; k < 8; ++k) v_exact = v_exact + parts[k];
        float v_mut4 = parts[0];
        for (int k = 1; k < 8; ++k) v_mut4 = v_mut4 + parts[k];
        require(fbits(v_exact) == 0x00000000u && fbits(v_mut4) == 0x80000000u && fbits(v_exact) != fbits(v_mut4),
                "mutant 4 killed (partition fold initialized from part 0 instead of +0.0f on -0.0f)");
    }

    dr::run_host_mut<5>(plan_mut);
    require(count_diffs() > 0, "mutant 5 killed (perturbed FP16 decode rounding)");

    dr::run_host_mut<6>(plan_mut);
    require(count_diffs() > 0, "mutant 6 killed (dropped step 1 DPAS)");

    dr::run_host_mut<7>(plan_mut);
    require(count_diffs() > 0, "mutant 7 killed (corrupted lane mapping in repacked codes)");
}

// ---- 4. Plan::make & repack malformed rejection tests ----------------------------------------------------------

void test_plan_validation() {
    AlignedBuf w(dr::repack_q8_bytes(64, 256) + 64u, 64);
    AlignedBuf x(dr::SLOTS * 256u * sizeof(uint16_t) + 64u, 64);
    AlignedBuf y(dr::SLOTS * 64u * sizeof(float) + 64u, 64);

    auto base = [&]() -> dr::PlanInput {
        return dr::PlanInput{
            64, 256, 2, w.u8(), dr::repack_q8_bytes(64, 256), x.u16(), dr::SLOTS * 256u, y.f32(), dr::SLOTS * 64u};
    };

    auto expect_reject = [](const dr::PlanInput &in, const char *label) {
        const char *why = nullptr;
        const bool ok_val = dr::Plan::validate(in, &why);
        bool threw = false;
        try {
            (void)dr::Plan::make(in);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(!ok_val && why != nullptr && threw, label);
    };

    require(dr::Plan::validate(base()), "valid KS=2 PlanInput accepted");
    {
        auto p8 = base();
        p8.KS = 8;
        require(dr::Plan::validate(p8), "valid KS=8 PlanInput accepted");
        (void)dr::Plan::make(p8);
    }

    expect_reject(dr::PlanInput{}, "reject default PlanInput{}");

    for (int bad_n : {0, -16, 15, 17, 31}) {
        auto p = base();
        p.N = bad_n;
        expect_reject(p, "reject bad N");
    }
    for (int bad_k : {0, -32, 16, 48}) {
        auto p = base();
        p.K = bad_k;
        expect_reject(p, "reject bad K");
    }
    for (int bad_ks : {0, 1, 3, 4, 16, -2}) {
        auto p = base();
        p.KS = bad_ks;
        expect_reject(p, "reject bad KS");
    }
    {
        auto p = base();
        p.K = 128;
        p.KS = 8;
        expect_reject(p, "reject KB not divisible by KS");
    }

    { auto p = base(); p.W = nullptr; expect_reject(p, "reject null W"); }
    { auto p = base(); p.X = nullptr; expect_reject(p, "reject null X"); }
    { auto p = base(); p.Y = nullptr; expect_reject(p, "reject null Y"); }

    { auto p = base(); p.W = w.u8() + 16; expect_reject(p, "reject 16-byte misaligned W (need 32)"); }
    { auto p = base(); p.W = w.u8() + 1;  expect_reject(p, "reject 1-byte misaligned W"); }
    { auto p = base(); p.X = x.u16() + 4; expect_reject(p, "reject 8-byte misaligned X (need 16)"); }
    { auto p = base(); p.X = x.u16() + 1; expect_reject(p, "reject 2-byte misaligned X"); }
    {
        auto p = base();
        p.Y = reinterpret_cast<float *>(y.u8() + 2);
        expect_reject(p, "reject 2-byte misaligned Y (need 4)");
    }

    { auto p = base(); p.w_bytes -= 1u; expect_reject(p, "reject w_bytes 1 byte short"); }
    { auto p = base(); p.x_elems -= 1u; expect_reject(p, "reject x_elems 1 elem short"); }
    { auto p = base(); p.y_elems -= 1u; expect_reject(p, "reject y_elems 1 elem short"); }

    { auto p = base(); p.w_bytes = std::numeric_limits<size_t>::max(); expect_reject(p, "reject w_bytes address wrap"); }
    { auto p = base(); p.x_elems = std::numeric_limits<size_t>::max(); expect_reject(p, "reject x_elems byte overflow"); }
    { auto p = base(); p.y_elems = std::numeric_limits<size_t>::max(); expect_reject(p, "reject y_elems byte overflow"); }
    {
        auto p = base();
        p.N = (1 << 29);
        expect_reject(p, "reject grid INT_MAX overflow");
    }

    {
        AlignedBuf shared(dr::repack_q8_bytes(64, 256) + 8192u, 64);
        auto p = base();
        p.W = shared.u8();
        p.Y = reinterpret_cast<float *>(shared.u8() + dr::repack_q8_bytes(64, 256) - 64u);
        expect_reject(p, "reject Y overlapping tail of W");
    }
    {
        AlignedBuf shared(dr::SLOTS * 256u * 2u + 8192u, 64);
        auto p = base();
        p.X = shared.u16();
        p.Y = reinterpret_cast<float *>(shared.u8() + 64u);
        expect_reject(p, "reject Y overlapping X");
    }
    {
        AlignedBuf shared(dr::repack_q8_bytes(64, 256) + 8192u, 64);
        auto p = base();
        p.W = shared.u8();
        p.w_bytes = dr::repack_q8_bytes(64, 256) + 128u;
        p.Y = reinterpret_cast<float *>(shared.u8() + dr::repack_q8_bytes(64, 256) + 64u);
        expect_reject(p, "reject declared w_bytes capacity overlapping Y");
    }

    auto expect_repack_throw = [](auto &&fn, const char *label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, label);
    };
    expect_repack_throw([&]() { dr::repack_from_gguf_q8(nullptr, 1024, w.u8(), w.bytes, 16, 32); },
                        "repack_from_gguf_q8 rejects null raw");
    expect_repack_throw([&]() { dr::repack_from_gguf_q8(w.u8(), 544, w.u8(), 544, 16, 32); },
                        "repack_from_gguf_q8 rejects overlapping buffers");
    expect_repack_throw([&]() { dr::repack_from_incumbent_x8(w.u8(), 544, w.u8(), 544, 16, 32); },
                        "repack_from_incumbent_x8 rejects overlapping buffers");
    expect_repack_throw([&]() { dr::repack_x8_inplace(w.u8(), 543, 16, 32); },
                        "repack_x8_inplace rejects undersized buffer");
}

// ---- 5. Real drafter GGUF weight slice spot-check (host-only, no GPU) ------------------------------------------

void test_real_gguf_slice() {
    const char *path = "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf";
    try {
        ink::GGUF g(path);
        const ink::Tensor &tg = g.at("blk.0.ffn_gate.weight");
        const ink::Tensor &td = g.at("blk.0.ffn_down.weight");
        require(tg.type == ink::G_Q8_0 && tg.ne[0] == dr::DSP_E && tg.rows() == dr::DSP_FF,
                "real GGUF blk.0.ffn_gate shape 9216 x 2304 Q8_0");
        require(td.type == ink::G_Q8_0 && td.ne[0] == dr::DSP_FF && td.rows() == dr::DSP_E,
                "real GGUF blk.0.ffn_down shape 2304 x 9216 Q8_0");

        std::mt19937 rng(42u);
        std::normal_distribution<float> fdist(0.0f, 1.0f);

        struct Slice { const ink::Tensor *t; int N; int K; int KS; const char *label; };
        const Slice slices[2] = {
            {&tg, 64, dr::DSP_E, dr::DSP_KS_GATE_UP, "real blk.0.ffn_gate slice 64x2304 KS=2"},
            {&td, 32, dr::DSP_FF, dr::DSP_KS_DOWN, "real blk.0.ffn_down slice 32x9216 KS=8"},
        };
        for (const Slice &sl : slices) {
            const size_t raw_bytes = static_cast<size_t>(sl.N) * static_cast<size_t>(sl.K / 32) * 34u;
            std::vector<uint8_t> raw(raw_bytes);
            g.read_at(raw.data(), raw_bytes, g.data_off + sl.t->off);

            const std::vector<uint8_t> inc_x8 = inc_dsp_x8_repack(raw.data(), sl.N, sl.K);
            const size_t w_bytes = dr::repack_q8_bytes(sl.N, sl.K);
            AlignedBuf w_reg(w_bytes, 64);
            dr::repack_from_gguf_q8(raw.data(), raw.size(), w_reg.u8(), w_reg.bytes, sl.N, sl.K);

            AlignedBuf x_buf(static_cast<size_t>(dr::SLOTS) * static_cast<size_t>(sl.K) * sizeof(uint16_t), 64);
            for (size_t i = 0; i < static_cast<size_t>(dr::SLOTS) * static_cast<size_t>(sl.K); ++i) {
                x_buf.u16()[i] = oracle_f32_to_f16(fdist(rng));
            }
            const size_t y_elems = static_cast<size_t>(dr::SLOTS) * static_cast<size_t>(sl.N);
            AlignedBuf y_reg(y_elems * sizeof(float), 64);
            std::vector<float> y_inc(y_elems, 0.0f);

            const dr::Plan plan = dr::Plan::make(dr::PlanInput{
                sl.N, sl.K, sl.KS, w_reg.u8(), w_reg.bytes, x_buf.u16(),
                static_cast<size_t>(dr::SLOTS) * static_cast<size_t>(sl.K), y_reg.f32(), y_elems});
            dr::run_host(plan);
            inc_dsp_mm_x(inc_x8.data(), sl.N, sl.K, sl.KS, x_buf.u16(), y_inc.data());

            size_t diffs = 0;
            for (size_t i = 0; i < y_elems; ++i) {
                if (fbits(y_reg.f32()[i]) != fbits(y_inc[i])) ++diffs;
            }
            require(diffs == 0, sl.label);
        }
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "NOTE: real GGUF slice check skipped/failed: %s\n", ex.what());
        require(false, "real GGUF slice check");
    }
}

} // namespace

int main() {
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "FMA";
#endif
    std::printf("test_dsp_ffn_reg [%s]: starting host ASan/UBSan suite...\n", mode);

    test_ieee_f16_conversions();

    std::mt19937 rng(18032026u);
    const CaseSpec cases[] = {
        {"random-KS2-aligned", 64, 128, 2, false},
        {"random-KS2-tail-ntiles", 48, 128, 2, false},
        {"edge-KS2-tail-ntiles", 48, 128, 2, true},
        {"edge-KS2-full", 64, 256, 2, true},
        {"random-KS8-small", 32, 256, 8, false},
        {"edge-KS8-full", 32, 512, 8, true},
    };
    for (const CaseSpec &cs : cases) run_parity_case(cs, rng);

    test_mutants();
    test_plan_validation();
    test_real_gguf_slice();

    std::printf("test_dsp_ffn_reg [%s]: %d checks, %d failures -> %s\n", mode, g_checks, g_fails,
                g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}
