// Host-only bit-exact model of attn_win_fused and attn_win_fused_short. The device header is intentionally not
// included here: ASan/UBSan check independent CPU models, while bench_attn_win_short.cpp checks the SYCL kernels.
// Build (and repeat with -DINK_NO_FMA):
// g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined tools/test_attn_win_short.cpp -o /tmp/test_attn_win_short && /tmp/test_attn_win_short
#include "../src/live_plan.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ink;
namespace {
constexpr int HD = 128, G = 3, SG = 16, AW = 128, PVB = 128, EXT = 1024;
constexpr uint32_t OUT_POISON = 0x7fc5a17eu;
constexpr uint16_t PE_POISON = 0xa5a5u;
int fails = 0;
uint64_t cases = 0, comparisons = 0, output_words = 0, pe_halfwords = 0;

float bf(uint32_t u) { return std::bit_cast<float>(u); }
uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float mac(float a, float b, float c) {
#ifdef INK_NO_FMA
    const float p = b * c;
    return a + p;
#else
    return std::fma(b, c, a);
#endif
}
float half_f(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        const float v = std::ldexp((float)m, -24);
        return sign ? -v : v;
    }
    if (e == 31) return bf(sign | 0x7f800000u | (m << 13));
    return bf(sign | ((e + 112u) << 23) | (m << 13));
}
float group_max(const float *v) {
    // Only live groups reach a different maximum in the short kernel. Their lane values and order are identical.
    float m = v[0];
    for (int i = 1; i < SG; ++i) m = m < v[i] ? v[i] : m;
    return m;
}
void sg_sum(float *v) {
    for (int o = SG / 2; o; o >>= 1) {
        std::array<float, SG> old;
        std::copy_n(v, SG, old.data());
        for (int lane = 0; lane < SG; ++lane) v[lane] = old[lane] + old[lane ^ o];
    }
}

uint16_t bf_rn(float f) { return uint16_t((fb(f) + 0x7fffu + ((fb(f) >> 16) & 1u)) >> 16); }
float bf_f(uint16_t b) { return bf(uint32_t(b) << 16); }
void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}
void model_pe_store(const PeOut &o, int t, int k, float v) {
    const size_t ps = (size_t)o.cols * o.mp;
    uint16_t a, b, c;
    split3(v, a, b, c);
    const size_t at = pe_index(o.mp, o.t0 + t, k);
    o.pe[at] = a; o.pe[ps + at] = b; o.pe[2 * ps + at] = c;
    if (o.t0 + t == 0)
        for (int u = o.m; u < o.mp; ++u) {
            const size_t z = pe_index(o.mp, u, k);
            o.pe[z] = o.pe[ps + z] = o.pe[2 * ps + z] = 0;
        }
}

struct Row { int pos; const uint16_t *K, *V; };
struct Args {
    const float *Q, *tab, *sink, *gate;
    const uint16_t *K, *V;
    int vld, pos0, ntok, nh, nkvh, ext, win, km;
    float scale;
    const Row *mr = nullptr;
};

// Direct fixed-geometry model of fused.hpp's 1,024-thread incumbent. S includes dead lanes so all 64 subgroup maxima
// are explicitly folded. PV is evaluated key-by-key: the incumbent's whole/partial 16-lane paths have this same order.
void incumbent(const Args &a, float *out, PeOut pe = {}) {
    for (int t = 0; t < a.ntok; ++t)
        for (int kvh = 0; kvh < a.nkvh; ++kvh) {
            const int p = a.mr ? a.mr[t].pos : a.pos0 + t, lo = std::max(0, p - a.win + 1), nk = p - lo + 1;
            const uint16_t *Kb = a.mr ? a.mr[t].K : a.K, *Vb = a.mr ? a.mr[t].V : a.V;
            const size_t row0 = (size_t)t * a.nh + kvh * G;
            float S[G][1024], red[G][64], st[2 * G], part[G][9][HD];
            for (int g = 0; g < G; ++g) {
                std::fill_n(S[g], 1024, -INFINITY);
                for (int i = 0; i < nk; ++i) {
                    const int j = lo + i;
                    float sc = 0.0f;
                    for (int d = 0; d < HD; ++d)
                        sc = mac(sc, a.Q[(row0 + g) * HD + d], half_f(Kb[(size_t)(j & a.km) * a.nkvh * HD + kvh * HD + d]));
                    float v = sc * a.scale;
                    if (p - j < a.ext) v = v + a.tab[(row0 + g) * a.ext + p - j];
                    S[g][i] = v;
                }
                for (int s = 0; s < 64; ++s) red[g][s] = group_max(S[g] + s * SG);
                float mx = -INFINITY;
                for (int s = 0; s < 64; ++s) mx = std::fmax(mx, red[g][s]);
                st[g] = std::fmax(mx, a.sink[row0 + g]);
                for (int s = 0; s < AW / SG; ++s) {
                    float v[SG];
                    for (int lane = 0; lane < SG; ++lane) {
                        const int aa = s * SG + lane;
                        float acc = 0.0f;
                        for (int i = aa; i < nk; i += AW) {
                            const float e = std::exp(S[g][i] - st[g]);
                            S[g][i] = e;
                            acc += e;
                        }
                        v[lane] = acc;
                    }
                    sg_sum(v);
                    red[g][s] = v[0];
                }
                float tt = 0.0f;
                for (int s = 0; s < AW / SG; ++s) tt += red[g][s];
                st[G + g] = 1.0f / (tt + std::exp(a.sink[row0 + g] - st[g]));
            }
            const int nb = p / PVB - lo / PVB + 1;
            for (int g = 0; g < G; ++g)
                for (int c = 0; c < HD; ++c)
                    for (int bi = 0; bi < nb; ++bi) {
                        const int kb = (lo / PVB + bi) * PVB, ja = std::max(lo, kb), jb = std::min(p, kb + PVB - 1);
                        float acc = 0.0f;
                        for (int j = ja; j <= jb; ++j)
                            acc = mac(acc, S[g][j - lo] * st[G + g],
                                      half_f(Vb[(size_t)(kvh * HD + c) * a.vld + (j & a.km)]));
                        part[g][bi][c] = acc;
                    }
            for (int g = 0; g < G; ++g)
                for (int c = 0; c < HD; ++c) {
                    float acc = 0.0f;
                    for (int bi = 0; bi < nb; ++bi) acc += part[g][bi][c];
                    const size_t i = (row0 + g) * HD + c;
                    const float v = acc * (1.0f / (1.0f + std::exp(-a.gate[i])));
                    out[i] = v;
                    if (pe.pe) model_pe_store(pe, t, (int)(i - (size_t)t * a.nh * HD), v);
                }
        }
}

// Independent short-geometry model: NS is 32/16, NB is 5/3 and part owns only CH channels. At WG=256, w=0..255 and
// w=256..383 are the two physical softmax passes; each s loop below is one whole xor-reducing subgroup.
template <int WG, int CS>
void short_model(const Args &a, float *out, PeOut pe = {}) {
    constexpr int NS = WG / SG, NB = WG / PVB + 1, CH = HD / CS;
    for (int t = 0; t < a.ntok; ++t)
        for (int kvh = 0; kvh < a.nkvh; ++kvh) {
            const int p = a.mr ? a.mr[t].pos : a.pos0 + t, lo = std::max(0, p - a.win + 1), nk = p - lo + 1;
            if (nk > WG) throw std::runtime_error("short_model: row exceeds geometry");
            const uint16_t *Kb = a.mr ? a.mr[t].K : a.K, *Vb = a.mr ? a.mr[t].V : a.V;
            const size_t row0 = (size_t)t * a.nh + kvh * G;
            float S[G][WG], red[G][NS], st[2 * G], part[G][NB][CH];
            for (int g = 0; g < G; ++g) {
                std::fill_n(S[g], WG, -INFINITY);
                for (int i = 0; i < nk; ++i) {
                    const int j = lo + i;
                    float sc = 0.0f;
                    for (int d = 0; d < HD; ++d)
                        sc = mac(sc, a.Q[(row0 + g) * HD + d], half_f(Kb[(size_t)(j & a.km) * a.nkvh * HD + kvh * HD + d]));
                    float v = sc * a.scale;
                    if (p - j < a.ext) v = v + a.tab[(row0 + g) * a.ext + p - j];
                    S[g][i] = v;
                }
                for (int s = 0; s < NS; ++s) red[g][s] = group_max(S[g] + s * SG);
                float mx = -INFINITY;
                for (int s = 0; s < NS; ++s) mx = std::fmax(mx, red[g][s]);
                st[g] = std::fmax(mx, a.sink[row0 + g]);
                // Heads 0/1 use physical pass 0 at WG=256 and head 2 uses pass 1. Each s loop is one whole
                // 16-lane subgroup; no operation or reduction depends on the other heads' passes.
                for (int s = 0; s < AW / SG; ++s) {
                    float v[SG];
                    for (int lane = 0; lane < SG; ++lane) {
                        const int aa = s * SG + lane;
                        float acc = 0.0f;
                        for (int i = aa; i < nk; i += AW) {
                            const float e = std::exp(S[g][i] - st[g]);
                            S[g][i] = e;
                            acc += e;
                        }
                        v[lane] = acc;
                    }
                    sg_sum(v);
                    red[g][s] = v[0];
                }
                float tt = 0.0f;
                for (int s = 0; s < AW / SG; ++s) tt += red[g][s];
                st[G + g] = 1.0f / (tt + std::exp(a.sink[row0 + g] - st[g]));
            }
            const int nb = p / PVB - lo / PVB + 1;
            if (nb > NB) throw std::runtime_error("short_model: PV block exceeds geometry");
            for (int cs = 0; cs < CS; ++cs) {
                for (int g = 0; g < G; ++g)
                    for (int lc = 0; lc < CH; ++lc)
                        for (int bi = 0; bi < nb; ++bi) {
                            const int c = cs * CH + lc, kb = (lo / PVB + bi) * PVB;
                            const int ja = std::max(lo, kb), jb = std::min(p, kb + PVB - 1);
                            float acc = 0.0f;
                            for (int j = ja; j <= jb; ++j)
                                acc = mac(acc, S[g][j - lo] * st[G + g],
                                          half_f(Vb[(size_t)(kvh * HD + c) * a.vld + (j & a.km)]));
                            part[g][bi][lc] = acc;
                        }
                for (int g = 0; g < G; ++g)
                    for (int lc = 0; lc < CH; ++lc) {
                        float acc = 0.0f;
                        for (int bi = 0; bi < nb; ++bi) acc += part[g][bi][lc];
                        const size_t i = (row0 + g) * HD + cs * CH + lc;
                        const float v = acc * (1.0f / (1.0f + std::exp(-a.gate[i])));
                        out[i] = v;
                        if (pe.pe) model_pe_store(pe, t, (int)(i - (size_t)t * a.nh * HD), v);
                    }
            }
        }
}

float crafted_f(size_t i, float x) {
    switch (i % 257) {
    case 3: return 0.0f;
    case 5: return -0.0f;
    case 7: return std::ldexp(1.0f, -149);
    case 11: return -std::ldexp(1.0f, -149);
    case 13: return 1.0e30f;
    case 17: return -1.0e30f;
    default: return x;
    }
}
uint16_t crafted_h(size_t i) {
    static constexpr uint16_t v[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x0200, 0x8200, 0x03ff, 0x83ff,
                                     0x0400, 0x8400, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400};
    return i % 131 == 9 ? uint16_t(0x7bff) : i % 137 == 11 ? uint16_t(0xfbff) : v[i % (sizeof(v) / sizeof(v[0]))];
}

void compare(const char *tag, int nk, int nt, int km, const std::vector<float> &ref, const std::vector<float> &got,
             const std::vector<uint16_t> &pr, const std::vector<uint16_t> &pg, bool check_pe) {
    ++comparisons;
    output_words += ref.size();
    size_t bad = ref.size();
    for (size_t i = 0; i < ref.size(); ++i)
        if (fb(ref[i]) != fb(got[i])) { bad = i; break; }
    if (bad != ref.size()) {
        ++fails;
        std::printf("FAIL %s nk=%d nt=%d km=%d out[%zu]: %08x != %08x\n", tag, nk, nt, km, bad, fb(ref[bad]), fb(got[bad]));
    }
    if (check_pe) {
        pe_halfwords += pr.size();
        bad = pr.size();
        for (size_t i = 0; i < pr.size(); ++i)
            if (pr[i] != pg[i]) { bad = i; break; }
        if (bad != pr.size()) {
            ++fails;
            std::printf("FAIL %s nk=%d nt=%d km=%d PE[%zu]: %04x != %04x\n", tag, nk, nt, km, bad, pr[bad], pg[bad]);
        }
    }
}

void run_case(int nk, int nt, int pos_last, int win, int km, uint32_t seed) {
    ++cases;
    const int nh = 3, nkvh = 1, kd = HD, pos0 = pos_last - nt + 1;
    const int cap = km == 2047 ? 2048 : (pos_last + 32 + 15) / 16 * 16;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<float> Q((size_t)nt * nh * HD), tab((size_t)nt * nh * EXT), sink((size_t)nt * nh), gate((size_t)nt * nh * HD);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = crafted_f(i, nd(rng));
    for (size_t i = 0; i < tab.size(); ++i) tab[i] = crafted_f(i + 5, nd(rng) * 0.2f);
    for (size_t i = 0; i < sink.size(); ++i) sink[i] = crafted_f(i + 3, nd(rng) * 2.0f);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = crafted_f(i + 7, nd(rng) * 3.0f);
    std::vector<uint16_t> K((size_t)cap * kd), V((size_t)kd * cap);
    for (size_t i = 0; i < K.size(); ++i) K[i] = crafted_h(i + seed);
    for (size_t i = 0; i < V.size(); ++i) V[i] = crafted_h(i * 3 + seed);
    Args a{Q.data(), tab.data(), sink.data(), gate.data(), K.data(), V.data(), cap, pos0, nt, nh, nkvh, EXT, win, km,
           1.0f / std::sqrt((float)HD)};
    const size_t on = (size_t)nt * nh * HD, ps = (size_t)nh * HD * pe_mp(nt);
    std::vector<float> ref(on, bf(OUT_POISON)), got(on, bf(OUT_POISON));
    std::vector<uint16_t> pr(3 * ps + 32, PE_POISON), pg(pr.size(), PE_POISON);
    incumbent(a, ref.data(), PeOut{pr.data() + 16, pe_mp(nt), nt, 0, nh * HD});
    auto run = [&](auto wg, auto cs, const char *tag) {
        constexpr int WG = decltype(wg)::value, CS = decltype(cs)::value;
        std::fill(got.begin(), got.end(), bf(OUT_POISON));
        std::fill(pg.begin(), pg.end(), PE_POISON);
        short_model<WG, CS>(a, got.data(), PeOut{pg.data() + 16, pe_mp(nt), nt, 0, nh * HD});
        compare(tag, nk, nt, km, ref, got, pr, pg, true);
    };
    run(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, "short512/cs2");
    run(std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, "short512/cs1");
    if (nk <= 256) {
        run(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, "short256/cs2");
        run(std::integral_constant<int, 256>{}, std::integral_constant<int, 1>{}, "short256/cs1");
    }
}

void run_mrows(const std::array<int, 8> &lengths, int max_nk, uint32_t seed) {
    ++cases;
    constexpr int nt = 8, nh = 6, nkvh = 2, kd = nkvh * HD, cap = 2048;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> Q(nt * nh * HD), tab(nt * nh * EXT), sink(nt * nh), gate(nt * nh * HD);
    for (auto &x : Q) x = nd(rng);
    for (auto &x : tab) x = nd(rng) * 0.2f;
    for (auto &x : sink) x = nd(rng);
    for (auto &x : gate) x = nd(rng) * 2.0f;
    std::array<std::vector<uint16_t>, 2> K, V;
    for (int r = 0; r < 2; ++r) {
        K[r].resize((size_t)cap * kd); V[r].resize((size_t)kd * cap);
        for (size_t i = 0; i < K[r].size(); ++i) K[r][i] = crafted_h(i + r + seed);
        for (size_t i = 0; i < V[r].size(); ++i) V[r][i] = crafted_h(i * 5 + r + seed);
    }
    std::array<Row, nt> rows{};
    for (int t = 0; t < nt; ++t) rows[t] = Row{lengths[t] - 1, K[t & 1].data(), V[t & 1].data()};
    Args a{Q.data(), tab.data(), sink.data(), gate.data(), nullptr, nullptr, cap, 0, nt, nh, nkvh, EXT, 1024, 2047,
           1.0f / std::sqrt((float)HD), rows.data()};
    std::vector<float> ref((size_t)nt * nh * HD, bf(OUT_POISON)), got(ref.size());
    std::vector<uint16_t> none;
    incumbent(a, ref.data());
    auto run = [&](auto wg, auto cs, const char *tag) {
        constexpr int WG = decltype(wg)::value, CS = decltype(cs)::value;
        std::fill(got.begin(), got.end(), bf(OUT_POISON));
        short_model<WG, CS>(a, got.data());
        compare(tag, max_nk, nt, 2047, ref, got, none, none, false);
    };
    if (max_nk <= 512) {
        run(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, "mr/short512/cs2");
        run(std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, "mr/short512/cs1");
    }
    if (max_nk <= 256) {
        run(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, "mr/short256/cs2");
        run(std::integral_constant<int, 256>{}, std::integral_constant<int, 1>{}, "mr/short256/cs1");
    }
}
} // namespace

int main() {
    static constexpr int lengths[] = {1, 2, 15, 16, 17, 63, 64, 127, 128, 129, 255, 256, 257, 383, 384, 511, 512};
    static constexpr int tokens[] = {1, 2, 3, 4, 7, 8};
    uint32_t seed = 1;
    for (int nk : lengths)
        for (int nt : tokens) {
            if (nt > nk) continue; // a nonnegative step of nt rows cannot end at a row shorter than nt
            run_case(nk, nt, nk - 1, 1024, (nk + nt) & 1 ? 2047 : 0x7fffffff, seed++);
        }
    // Ring edges on both sides of 2,047, plus the same short windows without ring masking. win=nk keeps the last row
    // at the requested boundary length even at a large absolute position. Every step here has eight tokens.
    for (int nk : {15, 16, 17, 127, 128, 129, 255, 256, 257, 383, 384, 511, 512}) {
        run_case(nk, 8, 2047, nk, 2047, seed++);
        run_case(nk, 8, 2051, nk, 2047, seed++);
        run_case(nk, 8, 700, nk, 0x7fffffff, seed++);
    }
    run_mrows({1, 2, 15, 127, 256, 300, 384, 512}, 512, seed++);
    run_mrows({1, 2, 15, 16, 127, 128, 129, 256}, 256, seed++);
    if (fails) {
        std::printf("FAIL: %d differences; %llu cases, %llu comparisons\n", fails, (unsigned long long)cases,
                    (unsigned long long)comparisons);
        return 1;
    }
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "FMA";
#endif
    std::printf("PASS %s: %llu cases, %llu comparisons, 0/%llu differing FP32 words, 0/%llu differing PE halfwords\n",
                mode, (unsigned long long)cases, (unsigned long long)comparisons, (unsigned long long)output_words,
                (unsigned long long)pe_halfwords);
    return 0;
}
