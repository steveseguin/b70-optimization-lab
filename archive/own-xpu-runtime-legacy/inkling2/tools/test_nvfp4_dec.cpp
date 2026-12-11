// test_nvfp4_dec: host-only checks of the R14-A1 decoders in src/xmx_nvfp4_dec.hpp (built with -DINK_NVFP4_DEC_HOST_ONLY:
// the very templates the card instantiates, run with nvd::HostOps, an exact model of the card's fp16 -> fp32 and
// fp32 -> bf16 conversions) against the incumbent (nvd::DecInc, a line-by-line copy of xm::decode_vals / decode_raw with
// pl::ue4m3_bits and pl::NVFP4P::pair) and against an independent reference written from the formats' definitions
// (E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} with the sign bit, UE4M3 2^(e-7)(1 + m/8) / 2^-6 m/8 with bit 7 ignored
// and byte 0x7F -> 0, the product in double, its float and bf16).
//  1. conversions: HostOps::h2f on all 65,536 halves (subnormals, signed zeros, Inf / NaN) == ldexp; HostOps::f2bf ==
//     an independent round-to-nearest-even on 2^24 + edge floats
//  2. scale: all 256 scale bytes: PPAIR's half-trick d == ue4m3_bits(sc) x 32768 == reference / 2 x 32768, bit for bit
//     (0x00 / 0x80 -> +0, 0x7F -> +0, 0xFF -> 240 x 2^15, the 7 UE4M3 subnormals)
//  3. pairs: every (place, code, scale byte) = 16 x 16 x 256 = 65,536 cases (all 4,096 (code, scale) pairs at each of the
//     16 places of a step, two neighbour patterns): every arm's bf16 == reference, the full 16-value DPAS-order words
//     (word j = bf16(value 2j) | bf16(value 2j + 1) << 16) == reference words == INC words; PPAIR's floats == INC's
//     floats bit for bit; the invariants the arms use (low 16 product bits zero, no float subnormal, |v| in
//     [2^-10, 2880] or a zero with the code's sign) on every pair
//  4. random: 2^21 random code words x random 32-bit scale words (and structured all-same-code / alternating words)
//  5. sensitivity: 11 decoder mutants (scale bit 7 kept, UE4M3 subnormals flushed, a binade off, no 0x7F rule, 0xFF
//     zeroed, a dropped sign, a misplaced code field, swapped pair halves, a broken k order) each change >= 1 word
//  6. build mode: MacFma / MacSep canary (no contraction); the DIGEST line (all words) must match the -DINK_NO_FMA build
// Build from inkling2 (and again with -DINK_NO_FMA; the DIGEST line must be the same in both builds):
//   g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_nvfp4_dec.cpp -o /tmp/test_nvfp4_dec && /tmp/test_nvfp4_dec
#define INK_NVFP4_DEC_HOST_ONLY 1
#define INK_DOWN_TAIL_HOST_ONLY 1
#include "../src/xmx_nvfp4_dec.hpp"
#include "../src/xmx_moe_down_tail.hpp" // dt::MacFma / MacSep / MacBuild (the build-mode canary)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

using namespace ink;
using H = nvd::HostOps;

static int fails = 0;
static long cases = 0;
static unsigned long long nwords = 0;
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
static void fnv(uint64_t &h, uint32_t w) {
    for (int i = 0; i < 4; ++i) { h ^= (w >> (8 * i)) & 0xFFu; h *= 0x100000001B3ull; }
}

// ---- the independent reference ----
static const double E2M1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
// UE4M3 (bias 7, no sign: bit 7 ignored as the incumbent does), 0x7F (the E4M3 NaN pattern) read as 0 as the incumbent does
static double ue4m3_ref(uint32_t sc) {
    sc &= 0xFFu;
    if (sc == 0x7Fu) return 0.0;
    const int e = (int)((sc >> 3) & 15u), m = (int)(sc & 7u);
    return e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
}
// the NVFP4 value of (code, scale byte) as the incumbent's float (block scale only; the tensor scale is applied later)
static float val_ref(int c, uint32_t sc) {
    const double v = std::copysign(E2M1[c & 7] * ue4m3_ref(sc), (c & 8) ? -1.0 : 1.0);
    return (float)v;
}
static uint16_t bf_ref(int c, uint32_t sc) { return (uint16_t)(bits(val_ref(c, sc)) >> 16); }
// value i of a step: i < 8 the low nibble of byte i, 8 + i its high nibble
static int code_at(uint64_t cw, int i) { return (int)((cw >> (8 * (i & 7) + 4 * (i >> 3))) & 15u); }
static uint64_t make_cw(const int *code) {
    uint64_t cw = 0;
    for (int i = 0; i < 16; ++i) cw |= (uint64_t)(code[i] & 15) << (8 * (i & 7) + 4 * (i >> 3));
    return cw;
}
static void ref_words(uint64_t cw, uint32_t sc, uint32_t *o) {
    for (int j = 0; j < 8; ++j) o[j] = (uint32_t)bf_ref(code_at(cw, 2 * j), sc) | ((uint32_t)bf_ref(code_at(cw, 2 * j + 1), sc) << 16);
}

// ---- 1. conversions ----
static void test_conv() {
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint32_t e = (h >> 10) & 31u, m = h & 0x3FFu;
        const bool neg = (h & 0x8000u) != 0;
        const float f = H::h2f((uint16_t)h);
        if (e == 31) {
            CHECK(m ? std::isnan(f) : (std::isinf(f) && std::signbit(f) == neg), "h2f(%04x) Inf / NaN", h);
            continue;
        }
        const double r = std::copysign(e ? std::ldexp(1024.0 + m, (int)e - 25) : std::ldexp((double)m, -24), neg ? -1.0 : 1.0);
        CHECK(bits(f) == bits((float)r) && (double)f == r, "h2f(%04x) = %a, ldexp %a", h, (double)f, r);
    }
    // f2bf: an independent RNE (truncate, then up when the remainder is over half or half with an odd kept part)
    auto rne = [](uint32_t u) -> uint16_t {
        uint32_t hi = u >> 16;
        const uint32_t rem = u & 0xFFFFu;
        if (rem > 0x8000u || (rem == 0x8000u && (hi & 1u))) ++hi;
        return (uint16_t)hi;
    };
    std::mt19937_64 rng(0xBF16);
    std::vector<uint32_t> us = {0u, 0x80000000u, 0x00008000u, 0x00018000u, 0x7F7F8000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u,
                                0xFF800000u, 0x3F808000u, 0x3F818000u, 0x00007FFFu, 0x3F800001u, 0x3F807FFFu, 0x3F80FFFFu};
    for (int i = 0; i < (1 << 24); ++i) us.push_back((uint32_t)rng());
    for (uint32_t u : us) {
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu)) continue; // NaN: never produced by a decoder
        CHECK(H::f2bf(fl(u)) == rne(u), "f2bf(%08x) = %04x, RNE %04x", u, H::f2bf(fl(u)), rne(u));
    }
}

// ---- 2. scale ----
static void test_scale() {
    for (uint32_t sc = 0; sc < 256; ++sc) {
        const float pp = nvd::DecPP<H>::scale(sc), inc = nvd::ue4m3_bits<H>((uint8_t)sc) * 32768.0f;
        const double r = ue4m3_ref(sc) / 2.0 * 32768.0;
        CHECK(bits(pp) == bits(inc) && bits(inc) == bits((float)r) && (double)inc == r, "scale %02x: PPAIR %a INC %a ref %a", sc,
              (double)pp, (double)inc, r);
        CHECK(!std::signbit(pp), "scale %02x negative", sc);
    }
    CHECK(bits(nvd::DecPP<H>::scale(0x7F)) == 0u && bits(nvd::DecPP<H>::scale(0x00)) == 0u && bits(nvd::DecPP<H>::scale(0x80)) == 0u,
          "scale zeros");
    CHECK(nvd::DecPP<H>::scale(0xFF) == 240.0f * 32768.0f && nvd::DecPP<H>::scale(0x7E) == 224.0f * 32768.0f &&
              nvd::DecPP<H>::scale(0xFE) == 224.0f * 32768.0f, "scale 0xFF / 0x7E / 0xFE");
    CHECK(nvd::DecPP<H>::scale(0x01) == 0x1p-10f * 32768.0f && nvd::DecPP<H>::scale(0x07) == 7 * 0x1p-10f * 32768.0f,
          "scale UE4M3 subnormals");
}

// ---- 3. pairs, 4. random: one (cw, sc) through every arm ----
template <class PP, class PP2> static long arm_diffs(uint64_t cw, uint32_t sc, const uint32_t *wi) {
    uint32_t wp[8], wq[8];
    PP::words(cw, sc, wp);
    PP2::words(cw, sc, wq);
    long n = 0;
    for (int j = 0; j < 8; ++j) n += (wp[j] != wi[j]) + (wq[j] != wi[j]);
    return n;
}
static void check_step(uint64_t cw, uint32_t sc, uint64_t &dig, bool with_ref) {
    float vi[16], vp[16];
    uint32_t wi[8], wp[8], wq[8], wr[8];
    uint16_t hq[16];
    nvd::DecInc<H>::vals(cw, sc, vi);
    nvd::DecInc<H>::words(cw, sc, wi);
    nvd::DecPP<H>::vals(cw, sc, vp);
    nvd::DecPP<H>::words(cw, sc, wp);
    nvd::DecPP2<H>::halves(cw, sc, hq);
    nvd::DecPP2<H>::words(cw, sc, wq);
    for (int e = 0; e < 16; ++e) CHECK(bits(vp[e]) == bits(vi[e]), "cw %016llx sc %x value %d: PPAIR %08x INC %08x", (unsigned long long)cw, sc, e, bits(vp[e]), bits(vi[e]));
    for (int j = 0; j < 8; ++j) {
        CHECK(wp[j] == wi[j] && wq[j] == wi[j], "cw %016llx sc %x word %d: INC %08x PPAIR %08x PPAIR2 %08x", (unsigned long long)cw, sc, j, wi[j], wp[j], wq[j]);
        CHECK(wq[j] == ((uint32_t)hq[2 * j] | ((uint32_t)hq[2 * j + 1] << 16)), "PPAIR2 halves / words %d", j);
        fnv(dig, wi[j]);
        fnv(dig, wp[j]);
        fnv(dig, wq[j]);
    }
    nwords += 24;
    if (with_ref) {
        ref_words(cw, sc, wr);
        for (int j = 0; j < 8; ++j) CHECK(wi[j] == wr[j], "cw %016llx sc %x word %d: INC %08x reference %08x", (unsigned long long)cw, sc, j, wi[j], wr[j]);
        nwords += 8;
    }
}
static void test_pairs(uint64_t &dig) {
    static bool cov[16][16][256];
    std::memset(cov, 0, sizeof cov);
    for (uint32_t sc = 0; sc < 256; ++sc) {
        // the (code, scale) invariants the arms rely on
        for (int c = 0; c < 16; ++c) {
            const float v = val_ref(c, sc);
            const uint32_t u = bits(v);
            CHECK((double)v == std::copysign(E2M1[c & 7] * ue4m3_ref(sc), (c & 8) ? -1.0 : 1.0), "pair %x/%02x not exact in float", c, sc);
            CHECK((u & 0xFFFFu) == 0u, "pair %x/%02x: low 16 bits %04x", c, sc, u & 0xFFFFu);
            CHECK(std::signbit(v) == ((c & 8) != 0), "pair %x/%02x: sign", c, sc);
            CHECK(v == 0.0f || (std::fabs(v) >= 0x1p-10f && std::fabs(v) <= 2880.0f && std::isnormal(v)), "pair %x/%02x: range %a", c, sc, (double)v);
            CHECK(H::f2bf(v) == (uint16_t)(u >> 16), "pair %x/%02x: RNE != truncation", c, sc);
        }
        for (int pat = 0; pat < 2; ++pat)
            for (int r = 0; r < 16; ++r) {
                int code[16];
                for (int i = 0; i < 16; ++i) code[i] = pat == 0 ? (r + i) & 15 : (r + 5 * i + 3 * (i >> 3)) & 15;
                const uint64_t cw = make_cw(code);
                float vi[16], vp[16];
                uint16_t hq[16];
                nvd::DecInc<H>::vals(cw, sc, vi);
                nvd::DecPP<H>::vals(cw, sc, vp);
                nvd::DecPP2<H>::halves(cw, sc, hq);
                for (int i = 0; i < 16; ++i) {
                    const int c = code[i];
                    CHECK(code_at(cw, i) == c, "place %d", i);
                    const float ref = val_ref(c, sc);
                    const uint16_t br = bf_ref(c, sc);
                    CHECK(bits(vi[i]) == bits(ref), "INC place %d code %x sc %02x: %08x ref %08x", i, c, sc, bits(vi[i]), bits(ref));
                    CHECK(bits(vp[i]) == bits(ref), "PPAIR place %d code %x sc %02x: %08x ref %08x", i, c, sc, bits(vp[i]), bits(ref));
                    CHECK((uint16_t)(bits(vi[i]) >> 16) == br && (uint16_t)(bits(vp[i]) >> 16) == br && hq[i] == br,
                          "bf16 place %d code %x sc %02x: INC %04x PPAIR %04x PPAIR2 %04x ref %04x", i, c, sc,
                          (unsigned)(bits(vi[i]) >> 16), (unsigned)(bits(vp[i]) >> 16), hq[i], br);
                    cov[i][c][sc] = true;
                }
                check_step(cw, sc, dig, true);
            }
    }
    long miss = 0;
    for (int i = 0; i < 16; ++i)
        for (int c = 0; c < 16; ++c)
            for (int s = 0; s < 256; ++s) miss += !cov[i][c][s];
    CHECK(miss == 0, "%ld (place, code, scale) cases not covered", miss);
    std::printf("pairs: 16 places x 4,096 (code, scale) pairs covered, %ld missing\n", miss);
}
static void test_random(uint64_t &dig) {
    std::mt19937_64 rng(0xA1D0C0DEull);
    for (int t = 0; t < (1 << 21); ++t) {
        const uint64_t cw = rng();
        const uint32_t sc = (t & 1) ? (uint32_t)(rng() & 0xFFu) : (uint32_t)rng(); // fetch4t's byte; any word (the arms read 8 bits)
        check_step(cw, sc, dig, (t & 7) == 0);
    }
    const uint64_t pats[] = {0ull, ~0ull, 0x8888888888888888ull, 0x7777777777777777ull, 0x1111111111111111ull, 0x9999999999999999ull,
                             0xF0F0F0F0F0F0F0F0ull, 0x0F0F0F0F0F0F0F0Full, 0x8080808080808080ull, 0x0808080808080808ull,
                             0x0123456789ABCDEFull, 0xFEDCBA9876543210ull};
    for (uint64_t cw : pats)
        for (uint32_t sc = 0; sc < 256; ++sc) check_step(cw, sc, dig, true);
}

// ---- 5. sensitivity ----
template <class PP, class PP2> static long sweep_diffs() {
    long n = 0;
    for (uint32_t sc = 0; sc < 256; ++sc)
        for (int r = 0; r < 16; ++r) {
            int code[16];
            for (int i = 0; i < 16; ++i) code[i] = (r + i) & 15;
            const uint64_t cw = make_cw(code);
            uint32_t wi[8];
            nvd::DecInc<H>::words(cw, sc, wi);
            n += arm_diffs<PP, PP2>(cw, sc, wi);
        }
    return n;
}
template <int M> static void mutant_pp(const char *what) {
    const long n = sweep_diffs<nvd::DecPP<H, M>, nvd::DecPP2<H>>();
    CHECK(n > 0, "PPAIR mutant %d (%s) not detected", M, what);
    std::printf("  PPAIR  mutant %d %-34s %6ld words differ\n", M, what, n);
}
template <int M> static void mutant_pp2(const char *what) {
    const long n = sweep_diffs<nvd::DecPP<H>, nvd::DecPP2<H, M>>();
    CHECK(n > 0, "PPAIR2 mutant %d (%s) not detected", M, what);
    std::printf("  PPAIR2 mutant %d %-34s %6ld words differ\n", M, what, n);
}
static void test_mutants() {
    const long base = sweep_diffs<nvd::DecPP<H>, nvd::DecPP2<H>>();
    CHECK(base == 0, "the unmutated arms differ in %ld words", base);
    std::puts("sensitivity (words differing from INC over the 4,096-pair x 16-place sweep):");
    mutant_pp<1>("scale bit 7 kept");
    mutant_pp<2>("UE4M3 subnormal scales flushed");
    mutant_pp<3>("scale one binade low");
    mutant_pp<4>("no 0x7F -> 0 rule");
    mutant_pp<5>("0xFF zeroed too");
    mutant_pp<6>("p9 signs dropped");
    mutant_pp<7>("p1 code field misplaced");
    mutant_pp<8>("pair halves swapped");
    mutant_pp2<1>("p9 signs dropped");
    mutant_pp2<2>("k order broken");
    mutant_pp2<3>("scale one binade high");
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
    test_conv();
    test_scale();
    uint64_t dig = 0xCBF29CE484222325ull;
    test_pairs(dig);
    test_random(dig);
    test_mutants();
    std::printf("DIGEST %016llx\n", (unsigned long long)dig);
    std::printf("%s: %ld cases, %llu words compared, %d failures\n", fails ? "FAIL" : "PASS", cases, nwords, fails);
    return fails ? 1 : 0;
}
