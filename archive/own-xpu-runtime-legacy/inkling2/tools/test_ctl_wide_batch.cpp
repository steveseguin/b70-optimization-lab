// test_ctl_wide_batch: host-only IEEE/order/addressing checks for the R14-B3 wide CTL3 batch kernels (src/ctl_wide_batch.hpp).
// No SYCL or GPU is needed. The launch bodies are source-checked here and compiled/executed by bench_wide_b2_b3.
// Build twice, from inkling2 (UBSan is fatal; the default build and INK_NO_FMA each require exact parity):
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -Wno-unknown-pragmas -ffp-contract=off
//     -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
//     tools/test_ctl_wide_batch.cpp -o /tmp/test_ctl_wide_batch && /tmp/test_ctl_wide_batch
//   (repeat with -DINK_NO_FMA)
#include "../src/swa_ring_plan.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int SG = 16, AW = 128, GH = 3, HD = 128, WG = 1024, PVB = 128;
constexpr int E = 2304, R64 = 64, TS = 16, GUARD = 32;
long checks = 0, failures = 0;
std::uint64_t cases = 0, words = 0, digest = 0xcbf29ce484222325ull;
#define CHECK(c, ...)                                                                                                      \
    do {                                                                                                                   \
        ++checks;                                                                                                          \
        if (!(c)) {                                                                                                        \
            if (++failures <= 40) {                                                                                        \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                          \
                std::printf(__VA_ARGS__);                                                                                  \
                std::printf("\n");                                                                                       \
            }                                                                                                              \
        }                                                                                                                  \
    } while (0)

std::uint32_t bits(float x) { return std::bit_cast<std::uint32_t>(x); }
float from_bits(std::uint32_t x) { return std::bit_cast<float>(x); }
float mac_host(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}
void mix_word(float x) {
    digest ^= bits(x);
    digest *= 0x100000001b3ull;
    digest ^= digest >> 29;
    ++words;
}
void compare(const float *a, const float *b, std::size_t n, const char *what) {
    for (std::size_t i = 0; i < n; ++i) {
        if (bits(a[i]) != bits(b[i])) {
            CHECK(false, "%s word %zu: %08x / %08x", what, i, bits(a[i]), bits(b[i]));
            return;
        }
        mix_word(a[i]);
    }
    ++checks;
}

std::array<float, SG> sg_sum_host(std::array<float, SG> v) {
    for (int o = SG / 2; o > 0; o >>= 1) {
        const auto old = v;
        for (int lane = 0; lane < SG; ++lane) v[lane] = old[lane] + old[lane ^ o];
    }
    return v;
}
float max64_ref(const float *r) {
    float m = -INFINITY;
    for (int i = 0; i < 64; ++i) m = std::fmax(m, r[i]);
    return m;
}
float max64_opt(const float *r) {
    bool edge = false;
    for (int i = 0; i < 64; ++i) edge |= r[i] == 0.0f || std::isnan(r[i]);
    if (edge) return max64_ref(r);
    std::array<float, SG> v{};
    for (int lane = 0; lane < SG; ++lane) {
        float m = -INFINITY;
        for (int u = 0; u < 4; ++u) m = std::fmax(m, r[SG * u + lane]);
        v[lane] = m;
    }
    for (int o = SG / 2; o > 0; o >>= 1) {
        const auto old = v;
        for (int lane = 0; lane < SG; ++lane) v[lane] = std::fmax(old[lane], old[lane ^ o]);
    }
    return v[0];
}
float denom8_ref(const float *r) {
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t += r[i];
    return t;
}
float denom8_opt(const float *r) {
    std::array<float, SG> v{};
    for (int lane = 0; lane < 8; ++lane) v[lane] = r[lane];
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t += v[i]; // lane zero; every select was subgroup-uniform on the device
    return t;
}

void test_max_edges() {
    constexpr std::array<std::uint32_t, 18> sp = {
        0x00000000u, 0x80000000u, 0xff800000u, 0x7f800000u, 0x00000001u, 0x80000001u,
        0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u,
        0x7f7fffffu, 0xff7fffffu, 0x7fc00001u, 0xffc12345u, 0x7fa00001u, 0xffa00001u};
    std::array<float, 64> a{};
    auto one = [&]() {
        const float x = max64_ref(a.data()), y = max64_opt(a.data());
        CHECK(bits(x) == bits(y), "max64 edge: %08x / %08x", bits(x), bits(y));
        ++cases;
    };
    a.fill(from_bits(0xff800000u)); one();
    for (int mask = 0; mask < 256; ++mask) {
        for (int i = 0; i < 64; ++i) a[i] = from_bits((mask >> (i & 7)) & 1 ? 0u : 0x80000000u);
        one();
    }
    const int pos[] = {0, 1, 15, 16, 31, 32, 47, 48, 63};
    for (std::uint32_t x : sp)
        for (std::uint32_t y : sp)
            for (int px : pos)
                for (int py : pos) {
                    a.fill(from_bits(0xff800000u));
                    a[px] = from_bits(x); a[py] = from_bits(y);
                    one();
                }
    std::mt19937 rng(0x14b2u);
    for (int k = 0; k < 6000; ++k) {
        for (float &x : a) x = from_bits(rng());
        one();
        std::array<float, 8> d{};
        for (float &x : d) x = from_bits(rng());
        CHECK(bits(denom8_ref(d.data())) == bits(denom8_opt(d.data())), "denominator fold changed");
    }
    // Directed NaN positions: the serial scan begins at numeric -Inf and therefore never adopts a NaN payload.
    for (int p = 0; p < 64; ++p) {
        a.fill(1.0f); a[p] = from_bits(0x7fc12345u); one();
    }
}

struct AttnFixture {
    int nt, nk, R, base;
    bool ring9;
    std::vector<float> Q, tab, sink, gate, K, V;
    int pos(int t) const { return base + t; }
    int lo(int t) const { return pos(t) - nk + 1; }
    int ad(int p) const { return ring9 ? ink::swa9::ring_slot_mod9(p) : p & (R - 1); }
};

AttnFixture make_attn(int nt, int nk, bool ring9, bool wide) {
    AttnFixture f;
    f.nt = nt; f.nk = nk; f.ring9 = ring9; f.R = ring9 ? ink::swa9::RING : 2048;
    f.base = wide ? 2030 : nk - 1;
    const std::size_t nr = (std::size_t)nt * GH;
    f.Q.resize(nr * HD); f.tab.resize(nr * 1024); f.sink.resize(nr); f.gate.resize(nr * HD);
    f.K.resize((std::size_t)f.R * HD); f.V.resize((std::size_t)f.R * HD);
    std::mt19937 rng((unsigned)(0x9000 + nt * 131 + nk * 7 + ring9 * 100003 + wide));
    auto fill = [&](std::vector<float> &v, float scale) {
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = ((int)(rng() & 1023u) - 512) * scale / 512.0f;
            switch (i % 509) {
            case 3: v[i] = 0.0f; break;
            case 5: v[i] = -0.0f; break;
            case 7: v[i] = std::ldexp(1.0f, -149); break;
            case 11: v[i] = -std::ldexp(1.0f, -149); break;
            default: break;
            }
        }
    };
    fill(f.Q, 0.35f); fill(f.tab, 0.2f); fill(f.sink, 1.0f); fill(f.gate, 2.0f);
    fill(f.K, 0.5f); fill(f.V, 1.5f);
    return f;
}

struct Prepared {
    std::vector<float> S = std::vector<float>(GH * WG, -INFINITY);
    std::vector<float> red = std::vector<float>(GH * 64);
};
Prepared prepare_attn(const AttnFixture &f, int t) {
    Prepared p;
    const int lo = f.lo(t), nk = f.nk;
    for (int g = 0; g < GH; ++g) {
        const std::size_t row = (std::size_t)t * GH + g;
        for (int j = 0; j < nk; ++j) {
            float sc = 0.0f;
            const int slot = f.ad(lo + j);
            for (int d = 0; d < HD; ++d) sc = mac_host(sc, f.Q[row * HD + d], f.K[(std::size_t)slot * HD + d]);
            float v = sc * (1.0f / std::sqrt((float)HD));
            v = v + f.tab[row * 1024 + (f.pos(t) - (lo + j))];
            p.S[g * WG + j] = v;
        }
        for (int sgi = 0; sgi < 64; ++sgi) {
            float m = -INFINITY;
            for (int lane = 0; lane < SG; ++lane) m = std::fmax(m, p.S[g * WG + sgi * SG + lane]);
            p.red[g * 64 + sgi] = m;
        }
    }
    return p;
}

struct AttnResult {
    std::vector<float> P = std::vector<float>(GH * WG);
    std::array<float, GH> inv{};
    std::vector<float> out = std::vector<float>(GH * HD);
};
AttnResult run_attn(const AttnFixture &f, int t, const Prepared &p, bool opt) {
    AttnResult r;
    const int lo = f.lo(t), pp = f.pos(t), nk = f.nk;
    for (int g = 0; g < GH; ++g) {
        const std::size_t row = (std::size_t)t * GH + g;
        const float mx0 = opt ? max64_opt(p.red.data() + g * 64) : max64_ref(p.red.data() + g * 64);
        const float mx = std::fmax(mx0, f.sink[row]);
        std::array<float, AW> av{};
        for (int a = 0; a < AW; ++a) {
            float acc = 0.0f;
            for (int i = a; i < nk; i += AW) {
                const float e = std::exp(p.S[g * WG + i] - mx);
                r.P[g * WG + i] = e;
                acc += e;
            }
            av[a] = acc;
        }
        std::array<float, 8> partial{};
        for (int s = 0; s < 8; ++s) {
            std::array<float, SG> v{};
            for (int lane = 0; lane < SG; ++lane) v[lane] = av[s * SG + lane];
            partial[s] = sg_sum_host(v)[0];
        }
        const float tt = opt ? denom8_opt(partial.data()) : denom8_ref(partial.data());
        r.inv[g] = 1.0f / (tt + std::exp(f.sink[row] - mx));
    }
    const int nb = pp / PVB - lo / PVB + 1;
    std::vector<float> part((std::size_t)GH * nb * HD, 0.0f);
    for (int bi = 0; bi < nb; ++bi)
        for (int c = 0; c < HD; ++c) {
            const int kb = (lo / PVB + bi) * PVB, ja = std::max(lo, kb), jb = std::min(pp, kb + PVB - 1);
            for (int g = 0; g < GH; ++g) {
                float acc = 0.0f;
                for (int j = ja; j <= jb; ++j)
                    acc = mac_host(acc, r.P[g * WG + j - lo] * r.inv[g], f.V[(std::size_t)c * f.R + f.ad(j)]);
                part[((std::size_t)g * nb + bi) * HD + c] = acc;
            }
        }
    for (int g = 0; g < GH; ++g)
        for (int c = 0; c < HD; ++c) {
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[((std::size_t)g * nb + bi) * HD + c];
            const std::size_t row = (std::size_t)t * GH + g, i = row * HD + c;
            r.out[(std::size_t)g * HD + c] = acc * (1.0f / (1.0f + std::exp(-f.gate[i])));
        }
    return r;
}

void one_attn(int nt, int nk, bool ring9, bool wide) {
    AttnFixture f = make_attn(nt, nk, ring9, wide);
    CHECK(f.lo(0) >= 0, "negative attention fixture window");
    for (int t = 0; t < nt; ++t) {
        const Prepared p = prepare_attn(f, t);
        const AttnResult a = run_attn(f, t, p, false), b = run_attn(f, t, p, true);
        compare(a.P.data(), b.P.data(), GH * WG, "attn P");
        compare(a.inv.data(), b.inv.data(), GH, "attn inv");
        compare(a.out.data(), b.out.data(), GH * HD, "attn out");
    }
    ++cases;
}
void test_attention() {
    for (bool ring9 : {false, true})
        for (int nk = 1; nk <= 1024; ++nk) one_attn(1, nk, ring9, false);
    for (bool ring9 : {false, true})
        for (int nt : {16, 32})
            for (int nk : {512, 1024}) one_attn(nt, nk, ring9, true);
}

float norm_scale(const float *x, int tok) {
    const float *xr = x + (std::size_t)tok * E;
    float total = 0.0f;
    for (int i = 0; i < SG; ++i) {
        std::array<float, SG> v{};
        for (int lane = 0; lane < SG; ++lane) {
            float p = 0.0f;
            for (int u = 0; u < 9; ++u) {
                const float q = xr[256 * u + SG * i + lane];
                p = mac_host(p, q, q);
            }
            v[lane] = p;
        }
        total += sg_sum_host(v)[0];
    }
    return 1.0f / std::sqrt(total / E + 1e-6f);
}

struct Guarded {
    std::vector<float> v;
    Guarded() : Guarded(0) {}
    explicit Guarded(std::size_t n, std::uint32_t poison = 0x7fa0c0deu)
        : v(n + 2 * GUARD, from_bits(poison)) {}
    float *p() { return v.data() + GUARD; }
    const float *p() const { return v.data() + GUARD; }
    std::size_t n() const { return v.size() - 2 * GUARD; }
    void compare_to(const Guarded &o, const char *what) const {
        CHECK(v.size() == o.v.size(), "%s size", what);
        compare(p(), o.p(), n(), what);
        for (int i = 0; i < GUARD; ++i) {
            CHECK(bits(v[i]) == 0x7fa0c0deu && bits(v[v.size() - 1 - i]) == 0x7fa0c0deu,
                  "%s reference guard", what);
            CHECK(bits(o.v[i]) == 0x7fb0beefu && bits(o.v[o.v.size() - 1 - i]) == 0x7fb0beefu,
                  "%s optimized guard", what);
        }
    }
};

void fill_norm_ref(const float *a, const float *b, int M, float *Xd) {
    const int tiles = (M + TS - 1) / TS;
    for (int t = 0; t < tiles * TS; ++t) {
        const int src = std::min(t, M - 1), tile = t / TS, lane = t % TS;
        const float sa = norm_scale(a, src), sb = norm_scale(b, src);
        for (int c = 0; c < 2 * E; ++c) {
            const float v = t < M ? (c < E ? a[(std::size_t)src * E + c] * sa : b[(std::size_t)src * E + c - E] * sb) : 0.0f;
            Xd[((std::size_t)tile * 2 * E + c) * TS + lane] = v;
        }
    }
}
void fill_norm_opt(const std::array<const float *, 3> &a, const std::array<const float *, 3> &b, int M,
                   std::array<float *, 3> Xd) {
    const int tiles = (M + TS - 1) / TS;
    for (int mod = 0; mod < 3; ++mod)
        for (int tile = 0; tile < tiles; ++tile)
            for (int jb = 0; jb < 2; ++jb) {
                const float *x = jb ? b[mod] : a[mod];
                std::array<float, TS> sc{};
                for (int sgi = 0; sgi < TS; ++sgi) sc[sgi] = norm_scale(x, std::min(tile * TS + sgi, M - 1));
                for (int sgi = 0; sgi < TS; ++sgi)
                    for (int lane = 0; lane < SG; ++lane) {
                        const int tok = tile * TS + lane, src = std::min(tok, M - 1);
                        for (int c = sgi * 144; c < (sgi + 1) * 144; ++c) {
                            const float v = tok < M ? x[(std::size_t)src * E + c] * sc[lane] : 0.0f;
                            Xd[mod][((std::size_t)tile * 2 * E + jb * E + c) * TS + lane] = v;
                        }
                    }
            }
}

float dense_dot(const float *W, const float *Xd, int tok, int row) {
    const int tile = tok / TS, lane = tok % TS, nc = 2 * E / 32;
    const float *xt = Xd + (std::size_t)tile * 2 * E * TS;
    std::array<float, 4> st{};
    float result = 0.0f;
    for (int vi = 0; vi < 16; ++vi) {
        const int v = ((vi & 1) << 3) | ((vi & 2) << 1) | ((vi & 4) >> 1) | ((vi & 8) >> 3);
        float acc = 0.0f;
        for (int c = v; c < nc; c += SG) {
            float s = 0.0f;
            for (int i = 0; i < 32; ++i)
                s = mac_host(s, W[(std::size_t)row * 2 * E + 32 * c + i], xt[((std::size_t)32 * c + i) * TS + lane]);
            acc += s;
        }
        float val = acc;
        int lev = 0;
        for (int tt = vi; tt & 1; tt >>= 1) val = st[lev++] + val;
        if (lev < 4) st[lev] = val;
        else result = val;
    }
    return result;
}
void dense_ref(const std::array<const float *, 3> &W, const std::array<const float *, 3> &Xd, int M,
               std::array<float *, 3> z) {
    for (int mod = 0; mod < 3; ++mod)
        for (int tok = 0; tok < M; ++tok)
            for (int r = 0; r < R64; ++r) z[mod][(std::size_t)tok * R64 + r] = dense_dot(W[mod], Xd[mod], tok, r);
}
void dense_opt(const std::array<const float *, 3> &W, const std::array<const float *, 3> &Xd, int M,
               std::array<float *, 3> z, bool pair) {
    constexpr int R = 4, sgw = 4;
    const int tiles = (M + 15) / 16, ngr = (R64 / R + sgw - 1) / sgw;
    for (int mod = 0; mod < 3; ++mod)
        for (int tg = 0; tg < (pair ? (tiles + 1) / 2 : tiles); ++tg)
            for (int gr = 0; gr < ngr; ++gr)
                for (int sgi = 0; sgi < sgw; ++sgi)
                    for (int j = 0; j < R; ++j) {
                        const int row = (gr * sgw + sgi) * R + j;
                        if (row >= R64) continue;
                        const int lim = pair ? std::min(2 * tg + 2, tiles) : tg + 1;
                        for (int tile = pair ? 2 * tg : tg; tile < lim; ++tile)
                            for (int lane = 0; lane < SG; ++lane) {
                                const int tok = tile * TS + lane;
                                if (tok < M) z[mod][(std::size_t)tok * R64 + row] = dense_dot(W[mod], Xd[mod], tok, row);
                            }
                    }
}

template <class WT> float weight_word(WT w) {
    if constexpr (sizeof(WT) == 2) return from_bits((std::uint32_t)w << 16);
    else return w;
}
template <class WT>
float ctl_value(const WT *wg, const WT *wf, const float *z, const float *cur, const float *msg, int tok, int row) {
    float g0 = 0.0f, g1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        g0 = mac_host(g0, weight_word(wg[(std::size_t)row * R64 + i]), z[(std::size_t)tok * R64 + i]);
        f0 = mac_host(f0, weight_word(wf[(std::size_t)row * R64 + i]), z[(std::size_t)tok * R64 + i]);
        g1 = mac_host(g1, weight_word(wg[(std::size_t)row * R64 + 32 + i]), z[(std::size_t)tok * R64 + 32 + i]);
        f1 = mac_host(f1, weight_word(wf[(std::size_t)row * R64 + 32 + i]), z[(std::size_t)tok * R64 + 32 + i]);
    }
    const float g = (0.0f + g0) + (0.0f + g1), f = (0.0f + f0) + (0.0f + f1);
    const std::size_t j = (std::size_t)tok * E + row;
    return (std::tanh(f) * -1.0f + 1.0f) * cur[j] + std::tanh(g) * msg[j];
}
template <class WT>
void ctl_ref(const std::array<const WT *, 3> &wg, const std::array<const WT *, 3> &wf,
             const std::array<const float *, 3> &z, const float *cur, const std::array<const float *, 3> &msg, int M,
             std::array<float *, 3> y) {
    for (int mod = 0; mod < 3; ++mod)
        for (int tok = 0; tok < M; ++tok)
            for (int row = 0; row < E; ++row) y[mod][(std::size_t)tok * E + row] = ctl_value(wg[mod], wf[mod], z[mod], cur, msg[mod], tok, row);
}
template <class WT>
void ctl_opt(const std::array<const WT *, 3> &wg, const std::array<const WT *, 3> &wf,
             const std::array<const float *, 3> &z, const float *cur, const std::array<const float *, 3> &msg, int M,
             std::array<float *, 3> y) {
    constexpr int NSG = 8;
    const int tiles = (M + 15) / 16, ngr = (E + 16 * NSG - 1) / (16 * NSG);
    for (int mod = 0; mod < 3; ++mod)
        for (int tile = 0; tile < tiles; ++tile)
            for (int gr = 0; gr < ngr; ++gr)
                for (int sgi = 0; sgi < NSG; ++sgi)
                    for (int j = 0; j < 16; ++j) {
                        const int row = (gr * NSG + sgi) * 16 + j;
                        for (int tl = 0; tl < std::min(16, M - tile * 16); ++tl)
                            y[mod][(std::size_t)(tile * 16 + tl) * E + row] =
                                ctl_value(wg[mod], wf[mod], z[mod], cur, msg[mod], tile * 16 + tl, row);
                    }
}

struct CtlFixture {
    std::vector<float> cur = std::vector<float>((std::size_t)32 * E);
    std::array<std::vector<float>, 3> msg, down, gain, forget;
    CtlFixture() {
        std::mt19937 rng(0x14b3u);
        auto fill = [&](std::vector<float> &v, float scale) {
            for (std::size_t i = 0; i < v.size(); ++i) {
                v[i] = ((int)(rng() & 2047u) - 1024) * scale / 1024.0f;
                switch (i % 521) {
                case 1: v[i] = 0.0f; break;
                case 3: v[i] = -0.0f; break;
                case 7: v[i] = std::ldexp(1.0f, -149); break;
                case 9: v[i] = -std::ldexp(1.0f, -149); break;
                default: break;
                }
            }
        };
        fill(cur, 0.8f);
        for (int mod = 0; mod < 3; ++mod) {
            msg[mod].resize((std::size_t)32 * E); down[mod].resize((std::size_t)R64 * 2 * E);
            gain[mod].resize((std::size_t)E * R64); forget[mod].resize((std::size_t)E * R64);
            fill(msg[mod], 0.4f + 0.1f * mod); fill(down[mod], 0.02f); fill(gain[mod], 0.02f); fill(forget[mod], 0.02f);
        }
    }
};

void run_ctl_shape(const CtlFixture &f, int M, bool pair) {
    const int tiles = (M + 15) / 16;
    const std::size_t xn = (std::size_t)tiles * 2 * E * TS, zn = (std::size_t)M * R64, yn = (std::size_t)M * E;
    std::array<Guarded, 3> xr{}, xo{}, zr{}, zo{}, yr{}, yo{};
    std::array<float *, 3> xrp{}, xop{}, zrp{}, zop{}, yrp{}, yop{};
    std::array<const float *, 3> a{}, b{}, W{}, Xr{}, Xo{}, Zr{}, Zo{}, msg{};
    for (int mod = 0; mod < 3; ++mod) {
        xr[mod] = Guarded(xn); xo[mod] = Guarded(xn, 0x7fb0beefu);
        zr[mod] = Guarded(zn); zo[mod] = Guarded(zn, 0x7fb0beefu);
        yr[mod] = Guarded(yn); yo[mod] = Guarded(yn, 0x7fb0beefu);
        a[mod] = f.cur.data(); b[mod] = f.msg[mod].data(); W[mod] = f.down[mod].data(); msg[mod] = f.msg[mod].data();
        xrp[mod] = xr[mod].p(); xop[mod] = xo[mod].p(); zrp[mod] = zr[mod].p(); zop[mod] = zo[mod].p();
        yrp[mod] = yr[mod].p(); yop[mod] = yo[mod].p(); Xr[mod] = xr[mod].p(); Xo[mod] = xo[mod].p();
        Zr[mod] = zr[mod].p(); Zo[mod] = zo[mod].p();
    }
    for (int mod = 0; mod < 3; ++mod) fill_norm_ref(a[mod], b[mod], M, xrp[mod]);
    fill_norm_opt(a, b, M, xop);
    for (int mod = 0; mod < 3; ++mod) xr[mod].compare_to(xo[mod], "ctl_norm_tiles_3 Xd");
    dense_ref(W, Xr, M, zrp); dense_opt(W, Xo, M, zop, pair);
    for (int mod = 0; mod < 3; ++mod) zr[mod].compare_to(zo[mod], "dense_t_3 z");
    std::array<const float *, 3> wg{f.gain[0].data(), f.gain[1].data(), f.gain[2].data()};
    std::array<const float *, 3> wf{f.forget[0].data(), f.forget[1].data(), f.forget[2].data()};
    ctl_ref(wg, wf, Zr, f.cur.data(), msg, M, yrp); ctl_opt(wg, wf, Zo, f.cur.data(), msg, M, yop);
    for (int mod = 0; mod < 3; ++mod) yr[mod].compare_to(yo[mod], "ctl_out_3 y");
    ++cases;
}

void test_ctl_cert(const CtlFixture &f) {
    constexpr int M = 32;
    const std::size_t yn = (std::size_t)M * E;
    std::array<std::vector<std::uint16_t>, 3> gh{}, fh{};
    std::array<const std::uint16_t *, 3> wg{}, wf{};
    std::array<Guarded, 3> z{}, yr{}, yo{};
    std::array<const float *, 3> zp{}, msg{};
    std::array<float *, 3> yrp{}, yop{};
    for (int mod = 0; mod < 3; ++mod) {
        gh[mod].resize(f.gain[mod].size()); fh[mod].resize(f.forget[mod].size());
        for (std::size_t i = 0; i < gh[mod].size(); ++i) {
            gh[mod][i] = (std::uint16_t)(bits(f.gain[mod][i]) >> 16);
            fh[mod][i] = (std::uint16_t)(bits(f.forget[mod][i]) >> 16);
        }
        wg[mod] = gh[mod].data(); wf[mod] = fh[mod].data();
        z[mod] = Guarded((std::size_t)M * R64); yr[mod] = Guarded(yn); yo[mod] = Guarded(yn, 0x7fb0beefu);
        for (std::size_t i = 0; i < z[mod].n(); ++i) z[mod].p()[i] = f.down[mod][i % f.down[mod].size()];
        zp[mod] = z[mod].p(); msg[mod] = f.msg[mod].data(); yrp[mod] = yr[mod].p(); yop[mod] = yo[mod].p();
    }
    ctl_ref(wg, wf, zp, f.cur.data(), msg, M, yrp); ctl_opt(wg, wf, zp, f.cur.data(), msg, M, yop);
    for (int mod = 0; mod < 3; ++mod) yr[mod].compare_to(yo[mod], "ctl_out_3 certified y");
    ++cases;
}

std::string slurp(const std::string &path) {
    std::ifstream f(path);
    std::ostringstream s; s << f.rdbuf();
    CHECK(f.good() || f.eof(), "cannot read %s", path.c_str());
    return s.str();
}
void need_source(const std::string &s, const char *needle, const char *file) {
    CHECK(s.find(needle) != std::string::npos, "%s missing source invariant: %s", file, needle);
}
void test_sources(const std::string &root) {
    for (int M = 16; M <= 32; ++M) {
        const std::size_t tiles = (std::size_t)(M + 15) / 16;
        const std::size_t need = 2 * tiles * 2 * E * TS + 2 * (std::size_t)M * R64;
        CHECK(need <= 1024u * 24u * 16u, "zero-new-VRAM P alias does not fit at M=%d", M);
        if (M == 32) CHECK(need == 299008, "c=32 alias ledger changed: %zu", need);
    }
    const std::string c = slurp(root + "/src/ctl_wide_batch.hpp");
    need_source(c, "ctl_wide_scratch3(float *Xd0, float *z0, float *alias", "ctl_wide_batch.hpp");
    need_source(c, "sycl::nd_item<3>", "ctl_wide_batch.hpp");
    need_source(c, "tile_dots<D, R>", "ctl_wide_batch.hpp");
    need_source(c, "tile_dots2<D, R>", "ctl_wide_batch.hpp");
    need_source(c, "for (int i = 0; i < 32; ++i)", "ctl_wide_batch.hpp");
    need_source(c, "sycl::range<3>((size_t)tiles, (size_t)2 * WG, 3)", "ctl_wide_batch.hpp");
    need_source(c, "sycl::range<3>((size_t)tiles, (size_t)ngr * KS::NSG * SG, 3)", "ctl_wide_batch.hpp");
    need_source(c, "validate_weight_view(mod[0].w, cols)", "ctl_wide_batch.hpp");
    need_source(c, "weight view kind disagrees with tensor type", "ctl_wide_batch.hpp");
    need_source(c, "weight row stride is misaligned for its decoder", "ctl_wide_batch.hpp");
    need_source(c, "weight pointer is misaligned for its decoder", "ctl_wide_batch.hpp");
}
} // namespace

int main(int argc, char **argv) {
    if (argc > 2) { std::fprintf(stderr, "usage: test_ctl_wide_batch [inkling2 dir]\n"); return 2; }
    const std::string root = argc == 2 ? argv[1] : ".";
    test_sources(root);
    test_max_edges();
    test_attention();
    const CtlFixture ctl;
    for (int M : {16, 17, 24, 32}) run_ctl_shape(ctl, M, false);
    run_ctl_shape(ctl, 17, true); run_ctl_shape(ctl, 32, true);
    test_ctl_cert(ctl);
    std::printf("test_ctl_wide_batch: %s, %llu cases, %llu compared words, %ld checks, DIGEST=%016llx: %s\n",
#ifdef INK_NO_FMA
                "INK_NO_FMA",
#else
                "FMA",
#endif
                (unsigned long long)cases, (unsigned long long)words, checks, (unsigned long long)digest,
                failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
