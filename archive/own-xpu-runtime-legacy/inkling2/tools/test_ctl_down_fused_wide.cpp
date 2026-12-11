// prod/test_ctl_down_fused_wide.cpp: Host ASan+UBSan exactness test for production lean ctl_down_fused_wide.hpp (TOK2 <32,3> & <16,1>).
#define INK_CDFW_HOST_ONLY 1
#include "../src/ctl_down_fused_wide.hpp"
#undef INK_CDFW_HOST_ONLY

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace ink::cdfw;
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
[[gnu::noinline]] float ref_mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = ref_mul(a, b); return ref_add(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
void ref_rms(const float *x, float *y, int M, int ldy, float eps) {
    for (int t = 0; t < M; ++t) {
        const float *xr = x + static_cast<size_t>(t) * E;
        float *yr = y + static_cast<size_t>(t) * ldy;
        float xv[256][9], slm[16];
        for (int sid = 0; sid < 16; ++sid) {
            float sgv[16];
            for (int lane = 0; lane < 16; ++lane) {
                const int l = sid * 16 + lane;
                float s = 0.0f;
                for (int u = 0; u < 9; ++u) { xv[l][u] = xr[l + 256 * u]; s = ref_mac(s, xv[l][u], xv[l][u]); }
                sgv[lane] = s;
            }
            for (int o = 8; o > 0; o >>= 1) {
                float nxt[16];
                for (int lane = 0; lane < 16; ++lane) nxt[lane] = ref_add(sgv[lane], sgv[lane ^ o]);
                for (int lane = 0; lane < 16; ++lane) sgv[lane] = nxt[lane];
            }
            slm[sid] = sgv[0];
        }
        float tot = 0.0f; for (int i = 0; i < 16; ++i) tot = ref_add(tot, slm[i]);
        const float sc = 1.0f / std::sqrt(tot / 2304.0f + eps);
        for (int l = 0; l < 256; ++l) for (int u = 0; u < 9; ++u) yr[l + 256 * u] = ref_mul(xv[l][u], sc);
    }
}
void ref_down(const uint8_t *W, const float *x, int M, float *z, int ld_z) {
    for (int r = 0; r < 64; ++r) {
        const uint8_t *row = W + static_cast<size_t>(r) * ROW_BYTES_F32H;
        for (int t = 0; t < M; ++t) {
            const float *xt = x + static_cast<size_t>(t) * COLS;
            float lacc[16];
            for (int l = 0; l < 16; ++l) {
                float acc = 0.0f;
                for (int c = l; c < 144; c += 16) {
                    const uint8_t *rp = row + static_cast<size_t>(16 * c) * 4;
                    float s = 0.0f;
                    for (int q = 0; q < 4; ++q) {
                        uint32_t v[4]; std::memcpy(v, rp + static_cast<size_t>(4 * q) * 4, 16);
                        for (int k = 0; k < 4; ++k) {
                            const int idx = 32 * c + 8 * q + 2 * k;
                            s = ref_mac(s, f32(v[k] << 16), xt[idx]);
                            s = ref_mac(s, f32(v[k] & 0xFFFF0000u), xt[idx + 1]);
                        }
                    }
                    acc = ref_add(acc, s);
                }
                lacc[l] = acc;
            }
            for (int o = 8; o > 0; o >>= 1) {
                float nxt[16];
                for (int l = 0; l < 16; ++l) nxt[l] = ref_add(lacc[l], lacc[l ^ o]);
                for (int l = 0; l < 16; ++l) lacc[l] = nxt[l];
            }
            z[static_cast<size_t>(t) * ld_z + r] = lacc[0];
        }
    }
}
struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
    uint32_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return static_cast<uint32_t>((s * 2685821657736338717ull) >> 32); }
};
template <int NM> void run_case(int M, int ld_z, bool share_a, uint64_t &dig, uint64_t seed) {
    Rng rng{seed};
    const size_t ab_f = static_cast<size_t>(M) * E, z_span = static_cast<size_t>(M - 1) * ld_z + ROWS;
    std::array<std::vector<float>, NM> a, b, zref, zarm;
    std::array<std::vector<uint8_t>, NM> W_al;
    std::array<const float *, NM> ap{}, bp{};
    std::array<const uint8_t *, NM> wp{};
    std::array<ModuleInput, NM> mis{};
    for (int m = 0; m < NM; ++m) {
        a[m].resize(ab_f); b[m].resize(ab_f);
        W_al[m].assign(W_BYTES_F32H + 32, 0xa5u);
        uint8_t *Wp = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(W_al[m].data()) + 15u) & ~uintptr_t(15u));
        wp[m] = Wp;
        for (size_t i = 0; i < ab_f; ++i) {
            a[m][i] = (static_cast<float>(static_cast<int>(rng.next() & 1023u) - 512)) * 0.0078125f;
            b[m][i] = (static_cast<float>(static_cast<int>(rng.next() & 1023u) - 512)) * 0.0078125f;
        }
        for (size_t i = 0; i < W_BYTES_F32H; i += 2) {
            uint16_t hi = static_cast<uint16_t>(0x3c00u + (rng.next() & 0x3ffu));
            if (rng.next() & 1u) hi |= 0x8000u;
            Wp[i] = static_cast<uint8_t>(hi & 0xffu); Wp[i + 1] = static_cast<uint8_t>(hi >> 8);
        }
        ap[m] = (share_a && m > 0) ? ap[0] : a[m].data();
        bp[m] = b[m].data();
        std::vector<float> h(static_cast<size_t>(M) * COLS);
        ref_rms(ap[m], h.data(), M, COLS, DEFAULT_EPS);
        ref_rms(bp[m], h.data() + E, M, COLS, DEFAULT_EPS);
        zref[m].assign(z_span, f32(0x7fc000a5u));
        ref_down(wp[m], h.data(), M, zref[m].data(), ld_z);
        zarm[m].assign(z_span + 32, f32(0x7fc0015au));
        ModuleInput &mi = mis[m];
        mi.a = ap[m]; mi.b = bp[m]; mi.W = wp[m]; mi.z = zarm[m].data() + 16;
        mi.rb = ROW_BYTES_F32H; mi.rows = ROWS; mi.cols = COLS; mi.kind = KIND_F32H; mi.gtype = TYPE_F32;
        mi.ld_z = ld_z; mi.a_floats = ab_f; mi.b_floats = ab_f; mi.w_bytes = W_BYTES_F32H; mi.z_floats = z_span;
    }
    eval_fused_host(Plan<NM>::make(mis, M, DEFAULT_EPS));
    for (int m = 0; m < NM; ++m) {
        const float *za = zarm[m].data() + 16;
        for (int t = 0; t < M; ++t) for (int r = 0; r < ROWS; ++r) {
            ++g_words;
            const size_t idx = static_cast<size_t>(t) * ld_z + r;
            CHECK(u32(zref[m][idx]) == u32(za[idx]), "NM=%d M=%d m=%d t=%d r=%d", NM, M, m, t, r);
        }
        dig = fnv_add(dig, za, z_span);
    }
}
} // namespace

int main() {
    // Refusals: M=8 and M=33 must throw
    {
        std::vector<float> a(32 * E), b(32 * E), z(32 * ROWS);
        std::vector<uint8_t> W(W_BYTES_F32H + 32);
        const uint8_t *Wp = reinterpret_cast<const uint8_t *>((reinterpret_cast<uintptr_t>(W.data()) + 15u) & ~uintptr_t(15u));
        ModuleInput mi{a.data(), b.data(), Wp, z.data(), ROW_BYTES_F32H, ROWS, COLS, KIND_F32H, TYPE_F32, ROWS, a.size(), b.size(), W_BYTES_F32H, z.size()};
        for (int badM : {8, 33}) {
            bool ok = false; try { (void)Plan<1>::make({mi}, badM); } catch (const std::invalid_argument &) { ok = true; }
            CHECK(ok, "badM=%d not rejected", badM);
        }
    }
    uint64_t dig = 14695981039346656037ull, seed = 0xabcdef0100000001ull;
    for (int M : {9, 10, 15, 16, 17, 24, 31, 32}) {
        run_case<1>(M, 64, false, dig, seed++);
        run_case<3>(M, 96, true, dig, seed++);
    }
    std::printf("prod/test_ctl_down_fused_wide (%s): checks=%ld words=%llu digest=%016llx fails=%d\n",
                BUILD_MODE, g_checks, static_cast<unsigned long long>(g_words),
                static_cast<unsigned long long>(dig), g_fails);
    return g_fails ? 1 : 0;
}
