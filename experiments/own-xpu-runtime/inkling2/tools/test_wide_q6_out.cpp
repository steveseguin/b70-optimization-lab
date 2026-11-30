// prod/test_wide_q6_out.cpp: Host ASan+UBSan exactness test for production lean wide_q6_out.hpp (nl = 17..32).
#define INK_WQ6O_HOST_ONLY 1
#include "../src/wide_q6_out.hpp"
#undef INK_WQ6O_HOST_ONLY

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace ink::wq6o;
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif
int g_fails = 0; long g_checks = 0; uint64_t g_words = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fails <= 30) { std::printf("FAIL:%d ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)
uint32_t u32(float f) { return std::bit_cast<uint32_t>(f); }
float f32(uint32_t u) { return std::bit_cast<float>(u); }
uint64_t fnv_add(uint64_t h, const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t w = u32(p[i]);
        for (int b = 0; b < 4; ++b) { h ^= static_cast<uint8_t>((w >> (8 * b)) & 0xffu); h *= 1099511628211ull; }
    }
    return h;
}
[[gnu::noinline]] float ref_add(float a, float b) { return a + b; }
[[gnu::noinline]] float ref_mul(float a, float b) { return a * b; }
[[gnu::noinline]] float ref_sub(float a, float b) { return a - b; }
[[gnu::noinline]] float ref_mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = ref_mul(a, b); return ref_add(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
float ref_h2f(const uint8_t *p) {
    const uint16_t h = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return f32(s);
        uint32_t mm = m; int ee = -14;
        while ((mm & 0x0400u) == 0u) { mm <<= 1; --ee; }
        return f32(s | (static_cast<uint32_t>(ee + 127) << 23) | ((mm & 0x03FFu) << 13));
    }
    if (e == 31u) return f32(m == 0u ? (s | 0x7F800000u) : (s | 0x7FC00000u | (m << 13)));
    return f32(s | ((e + 112u) << 23) | (m << 13));
}
void ref_gemv_q6kp(const uint8_t *W, size_t rb, int rows, int cols, const float *x, int ldx, int nl, float *y, int ldy) {
    const int nc = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row = W + static_cast<size_t>(r) * rb;
        for (int t = 0; t < nl; ++t) {
            float lane_acc[16];
            for (int l = 0; l < 16; ++l) {
                float acc = 0.0f;
                for (int c = l; c < nc; c += 16) {
                    const int sb = c >> 3, ib = c & 7, n = ib >> 2, w = ib & 3;
                    const uint8_t *ql = row + 128 * sb + 64 * n + 32 * (w & 1);
                    const uint8_t *qh = row + cols / 2 + 64 * sb + 32 * n;
                    const int8_t *sc = reinterpret_cast<const int8_t *>(row + cols / 2 + cols / 4) + 16 * sb + 8 * n + 2 * w;
                    const float d = ref_h2f(row + cols / 2 + cols / 4 + cols / 16 + 2 * sb);
                    const int lo_sh = (w >> 1) * 4, hi_sh = 2 * w;
                    const float ds[2] = {ref_mul(d, static_cast<float>(sc[0])), ref_mul(d, static_cast<float>(sc[1]))};
                    float s = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const uint32_t q6 = ((ql[i] >> lo_sh) & 0xFu) | (((qh[i] >> hi_sh) & 3u) << 4);
                        const float ov = ref_mul(ds[i >> 4], ref_sub(static_cast<float>(q6), 32.0f));
                        s = ref_mac(s, ov, x[static_cast<size_t>(t) * static_cast<size_t>(ldx) + static_cast<size_t>(32 * c + i)]);
                    }
                    acc = ref_add(acc, s);
                }
                lane_acc[l] = acc;
            }
            for (int o = 8; o > 0; o >>= 1) {
                float nxt[16];
                for (int l = 0; l < 16; ++l) nxt[l] = ref_add(lane_acc[l], lane_acc[l ^ o]);
                for (int l = 0; l < 16; ++l) lane_acc[l] = nxt[l];
            }
            y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] = lane_acc[0];
        }
    }
}
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return static_cast<uint32_t>((s * 2685821657736338717ull) >> 32); }
};
} // namespace

int main() {
    // 1. Plan & 64-bit check_wview_dims refusals
    {
        alignas(16) std::array<uint8_t, 4096> W{};
        alignas(16) std::array<float, 32 * 256> x{}, xd{};
        alignas(16) std::array<float, 32 * 16> y{};
        auto base = [&]() {
            Spec s{};
            s.W = W.data(); s.rb = 224; s.w_bytes = 16 * 224; s.rows = 16; s.cols = 256;
            s.kind = KIND_Q6_KP; s.gtype = TYPE_Q6_K; s.x = x.data(); s.ldx = 256; s.x_floats = x.size();
            s.xd = xd.data(); s.xd_floats = xd_tile_floats(256); s.y = y.data(); s.ldy = 16; s.y_floats = y.size();
            s.nl = 17; return s;
        };
        CHECK(Plan::make(base()).valid(), "baseline nl=17 failed");
        { Spec s = base(); s.x = nullptr; s.ldx = 0; s.x_floats = 0; CHECK(Plan::make(s).valid(), "optional null x failed"); }
        auto rej = [&](const char *t, auto fn) {
            Spec s = base(); fn(s);
            bool ok = false; try { (void)Plan::make(s); } catch (const std::invalid_argument &) { ok = true; }
            CHECK(ok, "not rejected: %s", t);
        };
        rej("nl=16", [](Spec &s) { s.nl = 16; });
        rej("nl=33", [](Spec &s) { s.nl = 33; });
        rej("bad kind", [](Spec &s) { s.kind = 0; });
        rej("xd small", [](Spec &s) { s.xd_floats = xd_tile_floats(256) - 1; });
        rej("y overlaps xd", [&](Spec &s) { s.y = xd.data(); s.y_floats = 512; });
        auto rej_dims = [&](const char *t, int nd, std::array<int64_t, 4> ne) {
            bool ok = false; try { check_wview_dims(nd, ne.data()); } catch (const std::invalid_argument &) { ok = true; }
            CHECK(ok, "dims not rejected: %s", t);
        };
        rej_dims("64b cols wrap", 2, {(1LL << 32) + 2304LL, 16, 1, 1});
        rej_dims("64b rows wrap", 2, {2304, (1LL << 32) + 16LL, 1, 1});
        rej_dims("ne2*ne3 overflow", 2, {2304, 16, 1LL << 40, 1LL << 40});
    }

    // 2. Bit-exactness across nl = 17..32 (incl. tail rows=19, padded ldx/ldy, special NaN/Inf/subnormal/FMA witness)
    uint64_t digest = 14695981039346656037ull;
    Rng rng{0xfeedface00001234ull};
    for (int nl : {17, 18, 24, 31, 32}) {
        const int rows = 19, cols = 2304, ldx = 2368, ldy = 32;
        const size_t rb = q6kp_min_rb(cols);
        std::vector<uint8_t> W_al(rows * rb + 32, 0xa5u);
        uint8_t *W = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(W_al.data()) + 15u) & ~uintptr_t(15u));
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = W + static_cast<size_t>(r) * rb;
            for (int i = 0; i < cols / 2 + cols / 4 + cols / 16; ++i) row[i] = static_cast<uint8_t>(rng.next() & 0xffu);
            for (int sb = 0; sb < cols / 256; ++sb) {
                uint16_t dh = static_cast<uint16_t>(((rng.next() & 1u) << 15) | ((10u + rng.next() % 11u) << 10) | (rng.next() & 0x3ffu));
                if (r == 0 && sb == 0) dh = 0x7e55u; // qNaN payload
                row[cols / 2 + cols / 4 + cols / 16 + 2 * sb] = static_cast<uint8_t>(dh & 0xffu);
                row[cols / 2 + cols / 4 + cols / 16 + 2 * sb + 1] = static_cast<uint8_t>(dh >> 8);
            }
        }
        const size_t x_live = static_cast<size_t>(nl - 1) * ldx + cols;
        const size_t y_live = static_cast<size_t>(nl - 1) * ldy + rows;
        std::vector<float> x(x_live), yref(y_live, f32(0x7fc000a5u)), yarm(y_live + 32, f32(0x7fc0015au));
        for (size_t i = 0; i < x_live; ++i) x[i] = (static_cast<float>(static_cast<int>(rng.next() & 1023u) - 512)) * (1.0f / 128.0f);
        x[0] = 1.00000011920928955078f; x[1] = -0.99999994039535522461f; // FMA witness
        ref_gemv_q6kp(W, rb, rows, cols, x.data(), ldx, nl, yref.data(), ldy);

        std::vector<float> xd_al(xd_tile_floats(cols) + 32, f32(0x7fc0beefu));
        float *xd = reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(xd_al.data()) + 15u) & ~uintptr_t(15u));
        Spec s{};
        s.W = W; s.rb = rb; s.w_bytes = rows * rb; s.rows = rows; s.cols = cols; s.kind = KIND_Q6_KP; s.gtype = TYPE_Q6_K;
        s.x = x.data(); s.ldx = ldx; s.x_floats = x_live; s.xd = xd; s.xd_floats = xd_tile_floats(cols);
        s.y = yarm.data() + 16; s.ldy = ldy; s.y_floats = y_live; s.nl = nl;
        eval_host(Plan::make(s));

        for (int t = 0; t < nl; ++t) {
            for (int r = 0; r < rows; ++r) {
                ++g_words;
                const size_t idx = static_cast<size_t>(t) * ldy + r;
                CHECK(u32(yref[idx]) == u32(s.y[idx]), "nl=%d t=%d r=%d", nl, t, r);
            }
        }
        digest = fnv_add(digest, s.y, y_live);
    }
    std::printf("prod/test_wide_q6_out (%s): checks=%ld words=%llu digest=%016llx fails=%d\n",
                BUILD_MODE, g_checks, static_cast<unsigned long long>(g_words),
                static_cast<unsigned long long>(digest), g_fails);
    return g_fails ? 1 : 0;
}
