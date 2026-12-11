// Host-only ASan/UBSan checks for INK_PREP_OPT and INK_CTL_REUSE.
// Build twice, with and without -DINK_NO_FMA:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined tools/test_prep_ctl.cpp -o /tmp/test_prep_ctl
//   /tmp/test_prep_ctl
// The arithmetic models retain ctl_norm_tiles' 16 x 16-lane reduction order and attn_prep's ascending 16-term MAC chain.
// Full live buffers and distinct poisoned guards are compared as FP32 words, including padded tiles.
#include "../src/live_plan.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr std::uint32_t P0 = 0x7fc5a17eu, P1 = 0xff8b39d7u;
constexpr float POISON0 = std::bit_cast<float>(P0), POISON1 = std::bit_cast<float>(P1);
int fails = 0, configurations = 0;
std::size_t words = 0;

#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}
std::uint32_t fb(float f) { return std::bit_cast<std::uint32_t>(f); }
float bf(std::uint32_t u) { return std::bit_cast<float>(u); }
float mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}
float generated(std::size_t i, std::uint32_t salt) {
    switch ((i + 7u * salt) % 41u) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return bf(0x00000001u);
    case 3: return bf(0x80000001u);
    case 4: return bf(0x007fffffu);
    case 5: return bf(0x807fffffu);
    case 6: return bf(0x00800000u);
    case 7: return bf(0x80800000u);
    case 8: return bf(0x3f7fffffu); // values around one-ulp / rounding ties
    case 9: return bf(0x3f800000u);
    case 10: return bf(0x3f800001u);
    case 11: return bf(0x3f800002u);
    case 12: return bf(0xbf800001u);
    case 13: return bf(0x3f7ffffeu);
    case 14: return bf(0x3f801000u); // true FP16 midpoints, sign mirrors and immediate binary32 neighbors
    case 15: return bf(0x3f803000u);
    case 16: return bf(0xbf801000u);
    case 17: return bf(0xbf803000u);
    case 18: return bf(0x3f800fffu);
    case 19: return bf(0x3f801001u);
    case 20: return bf(0x3f802fffu);
    case 21: return bf(0x3f803001u);
    case 22: return bf(0xbf800fffu);
    case 23: return bf(0xbf801001u);
    case 24: return bf(0xbf802fffu);
    case 25: return bf(0xbf803001u);
    default: break;
    }
    std::uint32_t x = (std::uint32_t)i * 0x9e3779b9u + salt * 0x85ebca6bu;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    return (float)((int)(x % 4001u) - 2000) / 509.0f;
}

void test_fp16_witnesses() {
    struct Witness { std::uint32_t f; std::uint16_t h; };
    constexpr Witness ws[] = {
        {0x3f801000u, 0x3c00}, {0x3f800fffu, 0x3c00}, {0x3f801001u, 0x3c01},
        {0x3f803000u, 0x3c02}, {0x3f802fffu, 0x3c01}, {0x3f803001u, 0x3c02},
        {0xbf801000u, 0xbc00}, {0xbf800fffu, 0xbc00}, {0xbf801001u, 0xbc01},
        {0xbf803000u, 0xbc02}, {0xbf802fffu, 0xbc01}, {0xbf803001u, 0xbc02},
        {0x00000000u, 0x0000}, {0x80000000u, 0x8000},
        {0x00000001u, 0x0000}, {0x80000001u, 0x8000},
        {0x33800000u, 0x0001}, {0x33800001u, 0x0001}, {0xb3800000u, 0x8001}, {0xb3800001u, 0x8001},
    };
    for (const auto &w : ws) {
        const _Float16 h = static_cast<_Float16>(bf(w.f)); // host IEEE binary16; the GPU bench checks the actual KV store
        const std::uint16_t got = std::bit_cast<std::uint16_t>(h);
        ++words;
        CHECK(got == w.h, "FP16 conversion %08x: %04x != %04x", w.f, got, w.h);
    }
    ++configurations;
}

void test_flags_and_null_kv() {
    for (const char *name : {"INK_PREP_OPT", "INK_CTL_REUSE"}) {
        CHECK(ink::live_parse_flag(name, nullptr, true), "%s unset default", name);
        CHECK(!ink::live_parse_flag(name, "0", true), "%s zero", name);
        CHECK(ink::live_parse_flag(name, "1", false), "%s one", name);
        for (const char *s : {"", "00", "01", "2", "-1", "true", " 1", "1 "})
            CHECK(throws([&] { ink::live_parse_flag(name, s, true); }), "%s accepted '%s'", name, s);
        setenv(name, "0", 1);
        CHECK(!ink::live_env_flag(name, true), "%s live zero", name);
        setenv(name, "1", 1);
        CHECK(ink::live_env_flag(name, false), "%s live one", name);
        unsetenv(name);
        CHECK(ink::live_env_flag(name, true), "%s live unset", name);
    }
    float k[4] = {POISON0, POISON0, POISON0, POISON0}, v[4] = {POISON1, POISON1, POISON1, POISON1};
    for (bool opt : {false, true})
        for (bool dump : {false, true}) {
            float *kp = ink::prep_kv_ptr(k, opt, dump), *vp = ink::prep_kv_ptr(v, opt, dump);
            CHECK((kp == nullptr) == (opt && !dump), "Kx pointer opt %d dump %d", opt, dump);
            CHECK((vp == nullptr) == (opt && !dump), "Vx pointer opt %d dump %d", opt, dump);
            ink::prep_kv_store(kp, 2, -0.0f);
            ink::prep_kv_store(vp, 3, bf(0x00000001u));
            const float want_k = opt && !dump ? POISON0 : -0.0f, want_v = opt && !dump ? POISON1 : bf(0x00000001u);
            CHECK(fb(k[2]) == fb(want_k), "Kx null store opt %d dump %d", opt, dump);
            CHECK(fb(v[3]) == fb(want_v), "Vx null store opt %d dump %d", opt, dump);
            k[2] = POISON0; v[3] = POISON1;
        }
}

void test_reuse_state() {
    using ink::CtlNormReuse;
    float cur[1] = {}, other[1] = {}, xd[1] = {}, other_xd[1] = {};
    constexpr float eps = 1e-6f;
    CtlNormReuse s;
    CHECK(!s.take(cur, xd, 3127, 2304, eps), "fresh state reused");
    s.arm(cur, xd, 3127, 2304, eps);
    CHECK(s.matches(cur, xd, 3127, 2304, eps), "armed state did not match");
    CHECK(!s.matches(other, xd, 3127, 2304, eps), "cur mismatch accepted");
    CHECK(!s.matches(cur, other_xd, 3127, 2304, eps), "Xd owner mismatch accepted");
    CHECK(!s.matches(cur, xd, 3126, 2304, eps), "n mismatch accepted");
    CHECK(!s.matches(cur, xd, 3127, 2305, eps), "E mismatch accepted");
    CHECK(!s.matches(cur, xd, 3127, 2304, std::nextafter(eps, 1.0f)), "eps mismatch accepted");
    CHECK(s.take(cur, xd, 3127, 2304, eps), "valid take refused");
    CHECK(!s.matches(cur, xd, 3127, 2304, eps), "take did not consume");
    CHECK(!s.take(cur, xd, 3127, 2304, eps), "consumed state reused twice");
    s.arm(cur, xd, 1, 2304, 0.0f);
    CHECK(!s.matches(cur, xd, 1, 2304, -0.0f), "+0 eps matched -0");
    s.arm(cur, xd, 1, 2304, bf(0x7fc00001u));
    CHECK(s.matches(cur, xd, 1, 2304, bf(0x7fc00001u)), "same NaN eps payload refused");
    CHECK(!s.matches(cur, xd, 1, 2304, bf(0x7fc00002u)), "different NaN eps payload accepted");
    s.reset();
    CHECK(!s.matches(cur, xd, 1, 2304, eps), "reset retained proof");

    // The engine's state machine: consume on entry; arm only tiled calls returning through ctl_out_r64.
    auto control = [](CtlNormReuse &st, const float *c, const float *owner, int n, int E, float ep,
                      bool tiled, bool direct_r64, bool enabled = true) {
        const bool match = st.take(c, owner, n, E, ep);
        if (tiled && direct_r64 && enabled) st.arm(c, owner, n, E, ep);
        return tiled && enabled && match;
    };
    CHECK(!control(s, cur, xd, 3127, 2304, eps, true, true), "module 0 reused");
    CHECK(control(s, cur, xd, 3127, 2304, eps, true, true), "module 1 did not reuse");
    CHECK(control(s, cur, xd, 3127, 2304, eps, true, true), "module 2 did not reuse");
    s.reset(); // the engine constructs a fresh state object for the next application
    CHECK(!control(s, cur, xd, 3127, 2304, eps, true, true), "new application reused old state");
    CHECK(!control(s, other, xd, 3127, 2304, eps, true, true), "changed cur reused");
    CHECK(control(s, other, xd, 3127, 2304, eps, true, true), "re-armed changed cur not reused by next module");
    CHECK(!control(s, other, xd, 3127, 2304, eps, false, true), "non-tiled fallback reused");
    CHECK(!control(s, other, xd, 3127, 2304, eps, true, true), "non-tiled fallback retained state");
    s.reset();
    CHECK(!control(s, other, xd, 3127, 2304, eps, true, true), "fallback-test module 0 reused");
    CHECK(control(s, other, xd, 3127, 2304, eps, true, false), "valid half was not reused before a non-r64 exit");
    CHECK(!control(s, other, xd, 3127, 2304, eps, true, true), "dense_gather/non-r64 exit retained state");
    CHECK(!control(s, other, xd, 3127, 2304, eps, true, true, false), "disabled feature reused");
    CHECK(!control(s, other, xd, 3127, 2304, eps, true, true), "disabled feature armed state");
    ++configurations;
}

// ctl_norm_tiles' scale for one source row: p[i]'s per-lane u order, xor butterflies, then i ascending from +0.
float ctl_scale(const float *x, int E, float eps) {
    constexpr int SG = 16, WG = 256, NSG = 16, MV = 9;
    float p[NSG][SG] = {};
    for (int u = 0; u < MV; ++u)
        for (int i = 0; i < NSG; ++i)
            for (int lane = 0; lane < SG; ++lane) {
                const float v = x[WG * u + SG * i + lane];
                p[i][lane] = mac(p[i][lane], v, v);
            }
    float tot = 0.0f;
    for (int i = 0; i < NSG; ++i) {
        float v[SG];
        std::copy_n(p[i], SG, v);
        for (int off = SG / 2; off; off >>= 1) {
            float next[SG];
            for (int lane = 0; lane < SG; ++lane) next[lane] = v[lane] + v[lane ^ off];
            std::copy_n(next, SG, v);
        }
        tot += v[0];
    }
    return 1.0f / std::sqrt(tot / E + eps);
}

void ctl_norm_host(const float *a, const float *b, int E, int M, float eps, float *out, bool reuse_a) {
    constexpr int TS = 16;
    const int tiles = (M + TS - 1) / TS;
    for (int tile = 0; tile < tiles; ++tile)
        for (int half = 0; half < 2; ++half) {
            if (reuse_a && half == 0) continue;
            const float *x = half ? b : a;
            for (int lane = 0; lane < TS; ++lane) {
                const int tok = tile * TS + lane, source_tok = std::min(tok, M - 1);
                const float *row = x + (std::size_t)source_tok * E, s = ctl_scale(row, E, eps);
                for (int c = 0; c < E; ++c)
                    out[((std::size_t)tile * 2 * E + half * E + c) * TS + lane] = tok < M ? row[c] * s : 0.0f;
            }
        }
}

void compare_live(const std::vector<float> &ref, const std::vector<float> &got, std::size_t live, std::size_t guard, int M, int mod) {
    CHECK(ref.size() == got.size() && ref.size() == live + 2 * guard, "buffer size M %d mod %d", M, mod);
    for (std::size_t i = 0; i < live; ++i) {
        ++words;
        if (fb(ref[guard + i]) == fb(got[guard + i])) continue;
        CHECK(false, "ctl output M %d mod %d word %zu: %08x != %08x", M, mod, i, fb(ref[guard + i]), fb(got[guard + i]));
        return;
    }
    for (std::size_t i = 0; i < guard; ++i) {
        CHECK(fb(ref[i]) == P0 && fb(ref[guard + live + i]) == P0, "reference guard M %d mod %d at %zu", M, mod, i);
        CHECK(fb(got[i]) == P1 && fb(got[guard + live + i]) == P1, "optimized guard M %d mod %d at %zu", M, mod, i);
    }
}

void test_ctl_three_modules() {
    constexpr int E = 2304, TS = 16, GUARD = 16;
    constexpr float eps = 1e-6f;
    for (int M : {1, 2, 15, 16, 17, 31}) {
        ++configurations;
        std::vector<float> cur((std::size_t)M * E);
        std::array<std::vector<float>, 3> msg;
        for (std::size_t i = 0; i < cur.size(); ++i) cur[i] = generated(i, 101);
        for (int mod = 0; mod < 3; ++mod) {
            msg[mod].resize(cur.size());
            for (std::size_t i = 0; i < cur.size(); ++i) msg[mod][i] = generated(i, 131 + mod * 17);
        }
        const std::size_t live = (std::size_t)((M + TS - 1) / TS) * 2 * E * TS;
        std::vector<float> ref(live + 2 * GUARD, POISON0), got(live + 2 * GUARD, POISON1);
        ink::CtlNormReuse state;
        for (int mod = 0; mod < 3; ++mod) {
            ctl_norm_host(cur.data(), msg[mod].data(), E, M, eps, ref.data() + GUARD, false);
            const bool reuse = state.take(cur.data(), got.data(), M, E, eps);
            CHECK(reuse == (mod > 0), "three-module reuse M %d mod %d", M, mod);
            ctl_norm_host(cur.data(), msg[mod].data(), E, M, eps, got.data() + GUARD, reuse);
            state.arm(cur.data(), got.data(), M, E, eps); // dense_t reads Xd; ctl_out_r64 leaves it untouched
            compare_live(ref, got, live, GUARD, M, mod);
        }
    }
}
} // namespace

int main() {
    test_fp16_witnesses();
    test_flags_and_null_kv();
    test_reuse_state();
    test_ctl_three_modules();
    if (fails) std::printf("prep_ctl: %d checks failed across %d configurations\n", fails, configurations);
    else std::printf("prep_ctl: PASS (%d configurations, %zu bitwise words, FMA %s)\n", configurations, words,
#ifdef INK_NO_FMA
                     "off"
#else
                     "on"
#endif
    );
    return fails != 0;
}
