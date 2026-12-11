// test_wide_moe_v3: host ASan/UBSan validation of src/xmx_moe_wide_v3.hpp, with no SYCL or engine.hpp dependency.
// Checks all code/scale byte positions, PPAIR words and signed zero, SCALE4 lookahead/load counts and unique bytes,
// direct M=1/2/4/8 per-row A packing, real 144-step gate|up and 72-step down products, SEG=16 resets/folds (down tail 8),
// every cnt=1..8, padded-H +0 stores and down live-only stores. Both product-rounding models run in each build; the digest
// is also an external FMA versus -DINK_NO_FMA comparison point.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_wide_moe_v3.cpp -o /tmp/test_wide_moe_v3 && /tmp/test_wide_moe_v3
// Repeat with -DINK_NO_FMA.
#define INK_WIDE_V3_HOST_ONLY 1
#include "../src/xmx_moe_wide_v3.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using ink::nvd::DecInc;
using ink::nvd::DecPP;
using ink::nvd::HostOps;
using ink::xw2::code_off;
using ink::xw2::scale_off;
using ink::xw2::TB;
using ink::xw3::a_row_offset;
using ink::xw3::fetch_code1;
using ink::xw3::fetch_scale4;
using ink::xw3::scale4_advance;
using ink::xw3::scale4_byte;
constexpr int SEG = ink::xw3::SEG;
constexpr int E = 2304, NFF = 1152;
constexpr uint16_t HPOISON = 0x7FC1u;
constexpr uint32_t YPOISON = 0xA5A5A5A5u;
int fails = 0;
long checks = 0, compared = 0;
uint64_t digest = 0x9E3779B97F4A7C15ull;

#define CHECK(c, ...) do { ++checks; if (!(c)) { if (++fails <= 40) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)
uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
float f32(uint32_t u) { return std::bit_cast<float>(u); }
void mix(uint32_t w) {
    digest ^= w;
    digest *= 0xFF51AFD7ED558CCDull;
    digest ^= digest >> 33;
}
uint16_t bf_bits(float f) { return (uint16_t)(bits(f) >> 16); } // decoder products have zero low 16 bits
float bf_float(uint16_t h) { return f32((uint32_t)h << 16); }
uint16_t bf_rn(float f) {
    const uint32_t u = bits(f);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Independent NVFP4 definition: E2M1 magnitudes in the incumbent's 2|code| units, UE4M3 / 2, byte 0x7F -> zero.
const double MAG[8] = {0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0};
float ref_value(int code, uint32_t sc) {
    const uint32_t x = sc & 0x7Fu;
    const int e = (x >> 3) & 15, m = x & 7;
    double s = e ? std::ldexp(1.0 + m / 8.0, e - 8) : std::ldexp(m / 8.0, -7);
    if ((sc & 0xFFu) == 0x7Fu) s = 0.0;
    double v = MAG[code & 7] * s;
    if (code & 8) v = -v;
    return (float)v;
}
int code_at(uint64_t cw, int i) { return (int)((cw >> (8 * (i & 7) + 4 * (i >> 3))) & 15u); }
void ref_words(uint64_t cw, uint32_t sc, uint32_t *o) {
    for (int j = 0; j < 8; ++j)
        o[j] = (uint32_t)bf_bits(ref_value(code_at(cw, 2 * j), sc)) |
               ((uint32_t)bf_bits(ref_value(code_at(cw, 2 * j + 1), sc)) << 16);
}
void check_decoder(uint64_t cw, uint32_t sc, bool independent) {
    float vi[16], vp[16];
    uint32_t wi[8], wp[8];
    DecInc<HostOps>::vals(cw, sc, vi); DecPP<HostOps>::vals(cw, sc, vp);
    DecInc<HostOps>::words(cw, sc, wi); DecPP<HostOps>::words(cw, sc, wp);
    long bad = 0;
    for (int i = 0; i < 16; ++i) {
        bad += bits(vi[i]) != bits(vp[i]);
        bad += (bits(vi[i]) & 0xFFFFu) != 0; // exact fp32 product required by the packed-B representation
        if (independent) bad += bits(vi[i]) != bits(ref_value(code_at(cw, (int)i), sc));
    }
    uint32_t wr[8];
    if (independent) ref_words(cw, sc, wr);
    for (int j = 0; j < 8; ++j) {
        bad += wi[j] != wp[j];
        if (independent) bad += wi[j] != wr[j];
        mix(wp[j]);
    }
    CHECK(bad == 0, "decoder cw=%016llx sc=%02x: %ld differences", (unsigned long long)cw, sc & 0xFFu, bad);
    compared += 48;
}
void test_decoder() {
    for (uint32_t sc = 0; sc < 256; ++sc) {
        const float a = ink::nvd::ue4m3_bits<HostOps>((uint8_t)sc) * 32768.0f;
        const float b = DecPP<HostOps>::scale(sc);
        CHECK(bits(a) == bits(b), "scale %02x: INC %08x PPAIR %08x", sc, bits(a), bits(b));
        if (sc == 0x7F || sc == 0x80 || sc == 0) CHECK(bits(b) == 0, "scale %02x is not +0", sc);
        if (sc == 0xFF) CHECK(bits(b) == bits(240.0f * 32768.0f), "0xFF scale changed");
    }
    // Every code and scale at every one of the 16 k positions; both neighbours zero.
    for (int pos = 0; pos < 16; ++pos)
        for (int code = 0; code < 16; ++code)
            for (uint32_t sc = 0; sc < 256; ++sc) {
                const int shift = 8 * (pos & 7) + 4 * (pos >> 3);
                check_decoder((uint64_t)code << shift, sc, true);
            }
    // Signed zero, including a negative code at a zero scale, and the 0x7F/0xFF distinction.
    for (uint32_t sc : {0x00u, 0x80u, 0x7Fu, 0xFFu}) {
        uint32_t o[8];
        DecPP<HostOps>::words(sc == 0xFFu ? 0x9u : 0x8u, sc, o);
        if (sc == 0xFF) CHECK((o[0] & 0x7FFFu) != 0 && (o[0] & 0x8000u), "0xFF incorrectly zeroed or lost the code sign");
        else CHECK((o[0] & 0xFFFFu) == 0x8000u, "sc %02x: negative zero lost (%08x)", sc, o[0]);
    }
    std::mt19937_64 rng(0x2718);
    for (int i = 0; i < 65536; ++i) check_decoder(rng(), (uint32_t)rng(), false);
    for (int code = 0; code < 16; ++code) {
        uint64_t cw = 0;
        for (int p = 0; p < 16; ++p) cw |= (uint64_t)code << (8 * (p & 7) + 4 * (p >> 3));
        for (uint32_t sc : {0x00u, 0x01u, 0x7Fu, 0x80u, 0xFFu}) check_decoder(cw, sc, true);
    }
}

struct RawH { uint64_t cw; uint32_t sc; };
RawH fetch_inc(const uint8_t *w, int k, int ln) {
    uint64_t cw;
    std::memcpy(&cw, w + code_off(k, ln), 8);
    return RawH{cw, w[scale_off(k, ln)]};
}
std::vector<uint8_t> make_block(int steps, uint32_t seed) {
    std::vector<uint8_t> w((size_t)steps * TB);
    std::mt19937_64 rng(seed);
    const uint8_t special[12] = {0x00, 0x80, 0x7F, 0xFF, 0x01, 0x07, 0x08, 0x0F, 0x70, 0x77, 0x78, 0xFE};
    for (int k = 0; k < steps; ++k)
        for (int ln = 0; ln < 16; ++ln) {
            const uint64_t cw = rng();
            std::memcpy(w.data() + code_off(k, ln), &cw, 8);
            w[scale_off(k, ln)] = k < 12 ? special[(k + ln) % 12] : (uint8_t)rng();
        }
    return w;
}
void test_scale4_and_schedule() {
    CHECK(std::endian::native == std::endian::little, "packed scale test requires little endian");
    const uint32_t p = 0xFF7F8000u;
    for (int k = 0; k < 4; ++k) CHECK(scale4_byte(p, k) == (uint32_t)(uint8_t)(p >> (8 * k)), "packed byte %d", k);
    for (int steps = 4; steps <= 400; steps += 4) {
        CHECK(ink::xw3::scale4_loads(steps) == steps / 4, "scale count steps %d", steps);
        CHECK(ink::xw3::code_loads(steps) == steps + 1, "code count steps %d", steps);
        for (int k = 0; k < steps; ++k)
            CHECK(scale4_advance(k, steps) == ((k & 3) == 3 && k + 1 < steps), "scale advance steps %d k %d", steps, k);
    }
    for (int steps : {8, 72, 144}) {
        const std::vector<uint8_t> w = make_block(steps, 1000u + (uint32_t)steps);
        int nc = 0, ns = 0;
        uint64_t code = fetch_code1(w.data(), 0, 0); ++nc;
        uint32_t scales = fetch_scale4(w.data(), 0, 0); ++ns;
        for (int k = 0; k < steps; ++k) {
            const RawH inc = fetch_inc(w.data(), k, 0);
            CHECK(code == inc.cw && scale4_byte(scales, k) == inc.sc, "SCALE4 mapping steps %d k %d", steps, k);
            const int kn = ink::xw2::fk_next(k, 1, steps);
            const uint64_t next = fetch_code1(w.data(), kn, 0); ++nc;
            if (scale4_advance(k, steps)) { scales = fetch_scale4(w.data(), k + 1, 0); ++ns; }
            code = next;
        }
        CHECK(nc == steps + 1 && ns == steps / 4, "steps %d: code loads %d scale loads %d", steps, nc, ns);
        for (int k = 0; k < steps; ++k)
            for (int ln = 0; ln < 16; ++ln) {
                const RawH inc = fetch_inc(w.data(), k, ln);
                CHECK(fetch_code1(w.data(), k, ln) == inc.cw && scale4_byte(fetch_scale4(w.data(), k, ln), k) == inc.sc,
                      "fetch helper steps %d k %d lane %d", steps, k, ln);
            }
    }
    // One four-step tile: 16 lanes x (4 x 8 code bytes + 4 packed scale bytes) = the layout's exact 576 unique bytes.
    const std::vector<uint8_t> w = make_block(4, 42);
    std::vector<uint8_t> seen(4 * TB, 0);
    int unique = 0;
    auto mark = [&](size_t o) { if (!seen[o]) { seen[o] = 1; ++unique; } };
    for (int ln = 0; ln < 16; ++ln) {
        for (int k = 0; k < 4; ++k)
            for (size_t b = 0; b < 8; ++b) mark(code_off(k, ln) + b);
        const uint32_t sw = fetch_scale4(w.data(), 0, ln);
        for (int k = 0; k < 4; ++k) {
            CHECK(scale4_byte(sw, k) == w[scale_off(k, ln)], "packed pass lane %d step %d", ln, k);
            mark(scale_off(k, ln));
        }
    }
    CHECK(unique == 576, "four-step tile unique bytes %d, expected 576", unique);
    std::printf("SCALE4: per-stream loads gate|up code 145 + scale 36 (incumbent 290); down code 73 + scale 18 (incumbent 146); 576 unique bytes/pass\n");
}

uint16_t aval(int row, int part, int col) {
    uint32_t x = (uint32_t)(row * 0x1F1F + part * 0x4141 + col * 0x101 + 0x3C00);
    x ^= x >> 16;
    uint16_t h = (uint16_t)x;
    if ((h & 0x7F80u) == 0x7F80u) h ^= 0x0080u; // finite BF16 inputs
    return h;
}
void test_a_rows() {
    for (int cols : {NFF, E}) {
        const int p0 = 3, M = 8, pp = 16 * cols;
        std::vector<uint16_t> p((size_t)3 * pp);
        for (int part = 0; part < 3; ++part)
            for (int row = 0; row < 16; ++row)
                for (int col = 0; col < cols; ++col) p[(size_t)part * pp + (size_t)row * cols + col] = aval(row, part, col);
        for (int k : {0, 15, 16, cols / 16 - 1})
            for (int r = 0; r < M; ++r)
                for (int part = 0; part < 3; ++part)
                    for (int lane = 0; lane < 16; ++lane) {
                        const size_t off = (size_t)part * pp + a_row_offset(p0, r, cols, k) + lane;
                        CHECK(off < p.size() && p[off] == aval(p0 + r, part, 16 * k + lane), "A row cols %d r %d part %d k %d lane %d", cols, r, part, k, lane);
                    }
        // The wrong contiguous-eight-row shortcut selects row r's neighbouring halfwords, not row r at the same lane.
        const size_t right = a_row_offset(p0, 1, cols, 0) + 7, wrong = a_row_offset(p0, 0, cols, 0) + 16 + 7;
        CHECK(right != wrong && p[right] != p[wrong], "A row-stride mutation is invisible");
    }
}

float dpas16(bool fma, float acc, const uint16_t *a, const float *w) {
    if (fma)
        for (int k = 0; k < 16; ++k) acc = std::fma(bf_float(a[k]), w[k], acc);
    else
        for (int k = 0; k < 16; ++k) { const float p = bf_float(a[k]) * w[k]; acc = acc + p; }
    return acc;
}
void decode16(const RawH &r, bool pp, float *w) {
    uint32_t o[8];
    if (pp) DecPP<HostOps>::words(r.cw, r.sc, o);
    else DecInc<HostOps>::words(r.cw, r.sc, o);
    for (int k = 0; k < 16; ++k) w[k] = bf_float((uint16_t)(o[k / 2] >> (16 * (k & 1))));
}
// Host mirror of one XFullWide unit (two B streams, 16 output columns). SCALE4 changes only the source of the Raw scale;
// PPAIR changes only the B words. DPAS/fold order is identical in every arm.
template <int M, int ARM> std::vector<float> product(int cols, const std::vector<uint16_t> &in,
                                                      const std::vector<uint8_t> &w0, const std::vector<uint8_t> &w1, bool fma) {
    static_assert(ARM >= 0 && ARM <= 3, "host ARM 0 is the incumbent control");
    const int steps = cols / 16;
    const size_t pp = (size_t)M * cols;
    std::vector<float> tot((size_t)2 * M * 16, 0.0f);
    for (int k0 = 0; k0 < steps; k0 += SEG) {
        const int ns = std::min(SEG, steps - k0);
        std::vector<float> c1(tot.size(), 0.0f), c23(tot.size(), 0.0f);
        for (int b = 0; b < ns; ++b) {
            const int k = k0 + b;
            for (int ln = 0; ln < 16; ++ln) {
                float wl[2][16];
                for (int j = 0; j < 2; ++j) {
                    const uint8_t *wb = j ? w1.data() : w0.data();
                    RawH q;
                    if constexpr (ARM == 1 || ARM == 3)
                        q = RawH{fetch_code1(wb, k, ln), scale4_byte(fetch_scale4(wb, k, ln), k)};
                    else q = fetch_inc(wb, k, ln);
                    decode16(q, ARM >= 2, wl[j]);
                }
                for (int j = 0; j < 2; ++j)
                    for (int row = 0; row < M; ++row) {
                        const size_t z = ((size_t)j * M + row) * 16 + ln;
                        const uint16_t *a0 = in.data() + (size_t)row * cols + 16 * k;
                        const uint16_t *a1 = a0 + pp, *a2 = a1 + pp;
                        c1[z] = dpas16(fma, c1[z], a0, wl[j]);
                        c23[z] = dpas16(fma, c23[z], a1, wl[j]);
                        c23[z] = dpas16(fma, c23[z], a2, wl[j]);
                    }
            }
        }
        for (size_t z = 0; z < tot.size(); ++z) {
            c1[z] = c1[z] + c23[z];
            tot[z] = tot[z] + c1[z];
        }
    }
    return tot;
}

float situ(float g, float u, float es) {
    g = g * es; u = u * es;
    const float a = (std::tanh(g * (1.0f / 4.0f)) * 4.0f) * (1.0f / (1.0f + std::exp(-g)));
    u = std::tanh(u * (1.0f / 25.0f)) * 25.0f;
    return a * u;
}
void split3(float x, uint16_t *o, size_t hpp) {
    o[0] = bf_rn(x);
    const float r1 = x - bf_float(o[0]);
    o[hpp] = bf_rn(r1);
    o[2 * hpp] = bf_rn(r1 - bf_float(o[hpp]));
}
template <int M> std::vector<uint16_t> store_gu(const std::vector<float> &tot, int cnt) {
    const size_t hpp = (size_t)(M + 2) * 16;
    std::vector<uint16_t> h(3 * hpp, HPOISON);
    for (int r = 0; r < M; ++r)
        for (int ln = 0; ln < 16; ++ln) {
            uint16_t *o = h.data() + (size_t)r * 16 + ln;
            if (r < cnt) split3(situ(tot[((size_t)0 * M + r) * 16 + ln], tot[((size_t)1 * M + r) * 16 + ln], 1.25f), o, hpp);
            else { o[0] = 0; o[hpp] = 0; o[2 * hpp] = 0; }
        }
    return h;
}
template <int M> std::vector<float> store_dn(const std::vector<float> &tot, int cnt) {
    std::vector<float> y((size_t)(2 * M + 2) * 32, f32(YPOISON));
    for (int r = 0; r < cnt; ++r)
        for (int j = 0; j < 2; ++j)
            for (int ln = 0; ln < 16; ++ln)
                y[(size_t)(2 * r + 1) * 32 + 16 * j + ln] = tot[((size_t)j * M + r) * 16 + ln];
    return y;
}
long diff_bits(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    long d = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d += a[i] != b[i];
    compared += (long)std::min(a.size(), b.size());
    return d;
}
long diff_bits(const std::vector<float> &a, const std::vector<float> &b) {
    long d = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d += bits(a[i]) != bits(b[i]);
    compared += (long)std::min(a.size(), b.size());
    return d;
}
std::vector<uint16_t> make_input(int M, int cols, uint32_t seed) {
    (void)seed;
    std::vector<uint16_t> p((size_t)3 * M * cols);
    for (int part = 0; part < 3; ++part)
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < cols; ++c) p[((size_t)part * M + r) * cols + c] = aval(r, part, c);
    for (int r = 0; r < M; ++r) p[(size_t)r * cols] = r & 1 ? 0x8000u : 0; // signed-zero inputs
    return p;
}
void check_hp(const std::vector<uint16_t> &h, int M, int cnt) {
    const size_t hpp = (size_t)(M + 2) * 16;
    for (int p = 0; p < 3; ++p) {
        for (int r = cnt; r < M; ++r)
            for (int ln = 0; ln < 16; ++ln) CHECK(h[(size_t)p * hpp + (size_t)r * 16 + ln] == 0, "padded H is not +0");
        for (int r = M; r < M + 2; ++r)
            for (int ln = 0; ln < 16; ++ln) CHECK(h[(size_t)p * hpp + (size_t)r * 16 + ln] == HPOISON, "capacity H overwritten");
    }
}
void check_y(const std::vector<float> &y, int M, int cnt) {
    for (int r = 0; r < M; ++r)
        if (r >= cnt)
            for (int c = 0; c < 32; ++c) CHECK(bits(y[(size_t)(2 * r + 1) * 32 + c]) == YPOISON, "down padded slot written");
}
void digest_out(const std::vector<uint16_t> &h) { for (uint16_t x : h) mix(x); }
void digest_out(const std::vector<float> &y) { for (float x : y) mix(bits(x)); }

bool cnt_seen[9] = {};
template <int M> void run_m(const std::vector<uint8_t> &g0, const std::vector<uint8_t> &g1,
                            const std::vector<uint8_t> &d0, const std::vector<uint8_t> &d1) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8, "DPAS row width");
    const std::vector<uint16_t> gi = make_input(M, E, 100 + M), di = make_input(M, NFF, 200 + M);
    for (bool fma : {false, true}) {
        const auto gc = product<M, 0>(E, gi, g0, g1, fma), dc = product<M, 0>(NFF, di, d0, d1, fma);
        for (int arm = 0; arm <= 3; ++arm) {
            std::vector<float> gt, dt;
            switch (arm) {
            case 0: gt = gc; dt = dc; break;
            case 1: gt = product<M, 1>(E, gi, g0, g1, fma); dt = product<M, 1>(NFF, di, d0, d1, fma); break;
            case 2: gt = product<M, 2>(E, gi, g0, g1, fma); dt = product<M, 2>(NFF, di, d0, d1, fma); break;
            default: gt = product<M, 3>(E, gi, g0, g1, fma); dt = product<M, 3>(NFF, di, d0, d1, fma); break;
            }
            CHECK(diff_bits(gc, gt) == 0 && diff_bits(dc, dt) == 0, "M %d ARM %d fma %d: product bits differ", M, arm, (int)fma);
            for (int cnt = 1; cnt <= 8; ++cnt) {
                if (ink::xw::body_rows(cnt) != M) continue;
                cnt_seen[cnt] = true;
                const auto gh = store_gu<M>(gc, cnt), th = store_gu<M>(gt, cnt);
                const auto dyc = store_dn<M>(dc, cnt), dyt = store_dn<M>(dt, cnt);
                CHECK(diff_bits(gh, th) == 0 && diff_bits(dyc, dyt) == 0, "M %d cnt %d ARM %d: epilogue bits differ", M, cnt, arm);
                check_hp(th, M, cnt); check_y(dyt, M, cnt);
                if (arm == 0 && !fma) { digest_out(gh); digest_out(dyc); }
            }
        }
    }
    std::printf("arithmetic M=%d: gate|up 144 steps (9 x SEG16), down 72 steps (4 x SEG16 + 8), all four arms bit-exact\n", M);
}
} // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "FMA";
#endif
    try {
        test_decoder();
        test_scale4_and_schedule();
        test_a_rows();
        const auto g0 = make_block(E / 16, 11), g1 = make_block(E / 16, 12);
        const auto d0 = make_block(NFF / 16, 21), d1 = make_block(NFF / 16, 22);
        run_m<1>(g0, g1, d0, d1); run_m<2>(g0, g1, d0, d1); run_m<4>(g0, g1, d0, d1); run_m<8>(g0, g1, d0, d1);
        for (int cnt = 1; cnt <= 8; ++cnt) CHECK(cnt_seen[cnt], "partial tile cnt %d not exercised", cnt);
    } catch (const std::exception &e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++fails;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_wide_moe_v3 [%s]: %s, %d failures, %ld checks, %ld words compared, digest %016llx, %.2f s\n",
                mode, fails ? "FAIL" : "PASS", fails, checks, compared, (unsigned long long)digest, sec);
    return fails ? 1 : 0;
}
