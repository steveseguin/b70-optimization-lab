// test_attn_win_norm: exhaustive host ASan/UBSan test of src/attn_win_norm_once.hpp (host-only mode).
// Verifies:
//   1. Static invariants, zero macro leakage, immutable Plan contract, and SLM budgets (zero extra SLM).
//   2. Bit-exactness (0 differing uint32_t FP32 words + 0 differing uint16_t BF16 PeOut halfwords + untouched red zones)
//      against an independent verbatim transcription of incumbent fz::attn_win_fused & fz::attn_win_fused_short across:
//        - positions on both sides of 128, 256, 512, 1024 and ring wrap (ring=2048, km=2047) plus non-ring & 3K (pos~3127)
//        - M = 1..8 (including PeOut with mp = pe_mp(M) = 1, 2, 4, 8 and zero-padding rows M..mp-1)
//        - both Arm::LONG_NORM (WG=1024) and Arm::SHORT_NORM (WG=512), both CS=1 and CS=2, both skip=true and skip=false
//        - sink-dominant, equal-score, extreme/subnormal/signed-zero, and FMA-vs-NO_FMA divergence witness inputs
//   3. Strict Plan::make malformed rejection tests (nulls, alignment, capacities, overflow, km, vld, window, PeOut, overlaps).
//   4. 10 deliberate negative mutation tests proving every mutant is killed.
//
// Build & run in BOTH FMA and -DINK_NO_FMA:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_attn_win_norm.cpp -o /tmp/test_attn_win_norm && /tmp/test_attn_win_norm
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_attn_win_norm.cpp -o /tmp/test_attn_win_norm_nf && /tmp/test_attn_win_norm_nf

#define INK_AWN_HOST_ONLY 1
#include "../src/attn_win_norm_once.hpp"
#undef INK_AWN_HOST_ONLY

#ifdef INK_AWN_HOST_ONLY
#error "INK_AWN_HOST_ONLY leaked"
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
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace ink;
using namespace ink::awn;

#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

constexpr size_t GUARD_F32 = 32;
constexpr size_t GUARD_U16 = 32;
constexpr uint32_t OUT_POISON_REF = 0x7fc5a17eu;
constexpr uint32_t OUT_POISON_ARM = 0x7fc5b28fu;
constexpr uint16_t PE_POISON_REF = 0xa5a5u;
constexpr uint16_t PE_POISON_ARM = 0x5a5au;

int g_fails = 0;
uint64_t g_checks = 0;
uint64_t g_cases = 0;
uint64_t g_comparisons = 0;
uint64_t g_out_words = 0;
uint64_t g_pe_halfwords = 0;
uint64_t g_reject_tests = 0;
uint64_t g_mutants_killed = 0;

#define CHECK(cond, ...)                                                                         \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            if (++g_fails <= 40) {                                                               \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                 \
                std::printf(__VA_ARGS__);                                                        \
                std::printf("\n");                                                               \
            }                                                                                    \
        }                                                                                        \
    } while (0)

uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }

uint64_t fnv_init() { return 14695981039346656037ull; }
uint64_t fnv_u32(uint64_t h, const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t w = fb(p[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint8_t>((w >> (8 * b)) & 0xffu);
            h *= 1099511628211ull;
        }
    }
    return h;
}
uint64_t fnv_u16(uint64_t h, const uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint8_t>(p[i] & 0xffu);
        h *= 1099511628211ull;
        h ^= static_cast<uint8_t>((p[i] >> 8) & 0xffu);
        h *= 1099511628211ull;
    }
    return h;
}

// 32-byte aligned buffer wrapper for K and Vt under ASan/UBSan.
struct AlignedU16 {
    std::vector<uint8_t> raw;
    uint16_t *ptr = nullptr;
    size_t count = 0;

    void resize(size_t n) {
        count = n;
        raw.assign(n * sizeof(uint16_t) + 64, 0);
        std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(raw.data());
        std::uintptr_t aligned = (addr + 31u) & ~std::uintptr_t(31u);
        ptr = reinterpret_cast<uint16_t *>(aligned);
    }
    uint16_t *data() { return ptr; }
    const uint16_t *data() const { return ptr; }
    size_t size() const { return count; }
    uint16_t &operator[](size_t i) { return ptr[i]; }
    uint16_t operator[](size_t i) const { return ptr[i]; }
};

// ---- Independent verbatim transcription of incumbent fz::attn_win_fused (multiplies S[g][j-lo] * iv[g] in P.V) ----

float ref_mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

float ref_half_f(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    if (e == 0u) {
        if (m == 0u) return bf(s);
        const float v = std::ldexp(static_cast<float>(m), -24);
        return s ? -v : v;
    }
    if (e == 31u) return bf(s | 0x7f800000u | (m ? (0x00400000u | (m << 13)) : 0u));
    return bf(s | ((e + 112u) << 23) | (m << 13));
}

void ref_sg_sum(float v[16]) {
    for (int o = 8; o > 0; o >>= 1) {
        float tmp[16];
        for (int i = 0; i < 16; ++i) tmp[i] = v[i] + v[i ^ o];
        for (int i = 0; i < 16; ++i) v[i] = tmp[i];
    }
}

uint16_t ref_bf_rn(float f) {
    const uint32_t u = fb(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float ref_bf_f(uint16_t b) { return bf(static_cast<uint32_t>(b) << 16); }
void ref_pe_store(const PeOut &o, int t, int k, float v) {
    const uint16_t a = ref_bf_rn(v);
    const float r1 = v - ref_bf_f(a);
    const uint16_t b = ref_bf_rn(r1);
    const uint16_t c = ref_bf_rn(r1 - ref_bf_f(b));
    const size_t ps = static_cast<size_t>(o.cols) * static_cast<size_t>(o.mp);
    const int tg = o.t0 + t;
    const size_t at = pe_index(o.mp, tg, k);
    o.pe[at] = a;
    o.pe[ps + at] = b;
    o.pe[2 * ps + at] = c;
    if (tg == 0) {
        for (int u = o.m; u < o.mp; ++u) {
            const size_t z = pe_index(o.mp, u, k);
            o.pe[z] = o.pe[ps + z] = o.pe[2 * ps + z] = 0;
        }
    }
}

struct RefArgs {
    const float *Q, *tab, *sink, *gate;
    const uint16_t *K, *Vt;
    int vld, pos0, ntok, nh, nkvh, ext, win, km;
    float scale;
};

void ref_incumbent(const RefArgs &a, float *out, PeOut pe = {}) {
    std::vector<float> S(3 * 1024);
    std::vector<float> red(3 * 64);
    std::vector<float> part(3 * 9 * 128);
    float st[6];

    for (int t = 0; t < a.ntok; ++t) {
        const int p = a.pos0 + t;
        const int lo = std::max(0, p - a.win + 1);
        const int nk = p - lo + 1;
        const int nb = p / 128 - lo / 128 + 1;
        for (int kvh = 0; kvh < a.nkvh; ++kvh) {
            const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(a.nh) + static_cast<size_t>(kvh) * 3;
            for (int g = 0; g < 3; ++g) {
                std::fill_n(&S[static_cast<size_t>(g * 1024)], 1024, -INFINITY);
                for (int i = 0; i < nk; ++i) {
                    const int j = lo + i;
                    float sc = 0.0f;
                    const uint16_t *kr = a.K + static_cast<size_t>(j & a.km) * static_cast<size_t>(a.nkvh) * 128 +
                                         static_cast<size_t>(kvh) * 128;
                    for (int d = 0; d < 128; ++d) {
                        sc = ref_mac(sc, a.Q[(row0 + static_cast<size_t>(g)) * 128 + static_cast<size_t>(d)], ref_half_f(kr[d]));
                    }
                    float v = sc * a.scale;
                    if (p - j < a.ext) {
                        v = v + a.tab[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(a.ext) + static_cast<size_t>(p - j)];
                    }
                    S[static_cast<size_t>(g * 1024 + i)] = v;
                }
                for (int s = 0; s < 64; ++s) {
                    float m = S[static_cast<size_t>(g * 1024 + s * 16)];
                    for (int u = 1; u < 16; ++u) m = std::fmax(m, S[static_cast<size_t>(g * 1024 + s * 16 + u)]);
                    red[static_cast<size_t>(g * 64 + s)] = m;
                }
                float mx = -INFINITY;
                for (int s = 0; s < 64; ++s) mx = std::fmax(mx, red[static_cast<size_t>(g * 64 + s)]);
                st[g] = std::fmax(mx, a.sink[row0 + static_cast<size_t>(g)]);

                for (int s = 0; s < 8; ++s) {
                    float sgv[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        const int aa = s * 16 + lane;
                        float acc = 0.0f;
                        for (int i = aa; i < nk; i += 128) {
                            const float e = std::exp(S[static_cast<size_t>(g * 1024 + i)] - st[g]);
                            S[static_cast<size_t>(g * 1024 + i)] = e;
                            acc += e;
                        }
                        sgv[lane] = acc;
                    }
                    ref_sg_sum(sgv);
                    red[static_cast<size_t>(g * 64 + s)] = sgv[0];
                }
                float tt = 0.0f;
                for (int s = 0; s < 8; ++s) tt += red[static_cast<size_t>(g * 64 + s)];
                st[3 + g] = 1.0f / (tt + std::exp(a.sink[row0 + static_cast<size_t>(g)] - st[g]));
            }

            // Incumbent P.V: multiplies S[g][j - lo] * st[3 + g] on every channel.
            for (int g = 0; g < 3; ++g) {
                for (int c = 0; c < 128; ++c) {
                    const uint16_t *vr = a.Vt + static_cast<size_t>(kvh * 128 + c) * static_cast<size_t>(a.vld);
                    for (int bi = 0; bi < nb; ++bi) {
                        const int kb = (lo / 128 + bi) * 128;
                        const int ja = std::max(lo, kb);
                        const int jb = std::min(p, kb + 127);
                        float acc = 0.0f;
                        for (int j = ja; j <= jb; ++j) {
                            const int rel = j - lo;
                            const float prob = S[static_cast<size_t>(g * 1024 + rel)] * st[3 + g];
                            acc = ref_mac(acc, prob, ref_half_f(vr[j & a.km]));
                        }
                        part[static_cast<size_t>((g * 9 + bi) * 128 + c)] = acc;
                    }
                }
            }
            for (int g = 0; g < 3; ++g) {
                for (int c = 0; c < 128; ++c) {
                    float acc = 0.0f;
                    for (int bi = 0; bi < nb; ++bi) acc += part[static_cast<size_t>((g * 9 + bi) * 128 + c)];
                    const size_t i = (row0 + static_cast<size_t>(g)) * 128 + static_cast<size_t>(c);
                    const float v = acc * (1.0f / (1.0f + std::exp(-a.gate[i])));
                    out[i] = v;
                    if (pe.pe) ref_pe_store(pe, t, static_cast<int>(i - static_cast<size_t>(t) * static_cast<size_t>(a.nh) * 128), v);
                }
            }
        }
    }
}

// ---- Data generators (normal, sink-dominant, equal-score, extreme/subnormal) -----------------------------------

enum class DistKind { NORMAL, SINK_DOM, EQUAL_SCORE, EXTREME_SUBNORMAL, FMA_WITNESS };

const char *dist_name(DistKind d) {
    switch (d) {
    case DistKind::NORMAL: return "normal";
    case DistKind::SINK_DOM: return "sink_dom";
    case DistKind::EQUAL_SCORE: return "equal_score";
    case DistKind::EXTREME_SUBNORMAL: return "extreme_sub";
    case DistKind::FMA_WITNESS: return "fma_witness";
    }
    return "?";
}

uint16_t crafted_h(size_t i) {
    static constexpr uint16_t v[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x8002, 0x03ff, 0x83ff,
        0x0400, 0x8400, 0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000,
        0x4200, 0xc200, 0x4400, 0xc400, 0x3555, 0xb555, 0x3999, 0xb999,
    };
    if (i % 131 == 9) return 0x7bffu;  // max finite FP16
    if (i % 137 == 11) return 0xfbffu; // -max finite FP16
    return v[i % (sizeof(v) / sizeof(v[0]))];
}

float crafted_f(size_t i, float x) {
    switch (i % 257) {
    case 3: return 0.0f;
    case 5: return -0.0f;
    case 7: return std::ldexp(1.0f, -149);
    case 11: return -std::ldexp(1.0f, -149);
    case 13: return 24.0f;
    case 17: return -24.0f;
    default: return x;
    }
}

uint16_t f32_to_half_simple(float x) {
    // Simple finite normal conversion for witness construction.
    const uint32_t u = fb(x);
    const uint16_t s = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int e = static_cast<int>((u >> 23) & 0xffu) - 127;
    const uint32_t m = u & 0x7fffffu;
    if (e < -14) return s;
    if (e > 15) return static_cast<uint16_t>(s | 0x7bffu);
    return static_cast<uint16_t>(s | static_cast<uint16_t>((e + 15) << 10) | static_cast<uint16_t>(m >> 13));
}

void fill_inputs(DistKind kind, int nt, int nh, int nkvh, int ext, int cap, uint32_t seed,
                 std::vector<float> &Q, std::vector<float> &tab, std::vector<float> &sink, std::vector<float> &gate,
                 AlignedU16 &K, AlignedU16 &Vt) {
    const size_t qn = static_cast<size_t>(nt) * static_cast<size_t>(nh) * HD;
    const size_t tn = static_cast<size_t>(nt) * static_cast<size_t>(nh) * static_cast<size_t>(ext);
    const size_t sn = static_cast<size_t>(nt) * static_cast<size_t>(nh);
    const size_t kn = static_cast<size_t>(cap) * static_cast<size_t>(nkvh) * HD;
    const size_t vn = static_cast<size_t>(nkvh) * HD * static_cast<size_t>(cap);
    Q.resize(qn);
    tab.resize(tn);
    sink.resize(sn);
    gate.resize(qn);
    K.resize(kn);
    Vt.resize(vn);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    if (kind == DistKind::NORMAL) {
        for (size_t i = 0; i < qn; ++i) Q[i] = nd(rng);
        for (size_t i = 0; i < tn; ++i) tab[i] = nd(rng) * 0.2f;
        for (size_t i = 0; i < sn; ++i) sink[i] = nd(rng) * 1.5f;
        for (size_t i = 0; i < qn; ++i) gate[i] = nd(rng) * 2.0f;
        for (size_t i = 0; i < kn; ++i) K[i] = f32_to_half_simple(nd(rng));
        for (size_t i = 0; i < vn; ++i) Vt[i] = f32_to_half_simple(nd(rng));
    } else if (kind == DistKind::SINK_DOM) {
        for (size_t i = 0; i < qn; ++i) Q[i] = nd(rng) * 0.1f;
        for (size_t i = 0; i < tn; ++i) tab[i] = -2.0f + nd(rng) * 0.05f;
        for (size_t i = 0; i < sn; ++i) sink[i] = (i & 1u) ? 95.0f : -1.0e30f; // alternate extreme positive & negative sink
        for (size_t i = 0; i < qn; ++i) gate[i] = nd(rng) * 4.0f;
        for (size_t i = 0; i < kn; ++i) K[i] = crafted_h(i + seed);
        for (size_t i = 0; i < vn; ++i) Vt[i] = crafted_h(i * 3 + seed);
    } else if (kind == DistKind::EQUAL_SCORE) {
        std::fill(Q.begin(), Q.end(), 0.25f);
        std::fill(tab.begin(), tab.end(), -0.5f);
        std::fill(sink.begin(), sink.end(), 0.25f);
        for (size_t i = 0; i < qn; ++i) gate[i] = (i & 1u) ? 0.0f : -0.0f;
        for (size_t i = 0; i < kn; ++i) K[i] = 0x3800u; // 0.5
        for (size_t i = 0; i < vn; ++i) Vt[i] = crafted_h(i + seed);
    } else if (kind == DistKind::EXTREME_SUBNORMAL) {
        for (size_t i = 0; i < qn; ++i) Q[i] = crafted_f(i, nd(rng));
        for (size_t i = 0; i < tn; ++i) tab[i] = crafted_f(i + 5, nd(rng) * 0.25f);
        for (size_t i = 0; i < sn; ++i) sink[i] = crafted_f(i + 3, nd(rng) * 3.0f);
        for (size_t i = 0; i < qn; ++i) gate[i] = crafted_f(i + 7, nd(rng) * 5.0f);
        for (size_t i = 0; i < kn; ++i) K[i] = crafted_h(i + seed);
        for (size_t i = 0; i < vn; ++i) Vt[i] = crafted_h(i * 5 + seed);
    } else { // FMA_WITNESS: cancellation pairs that force std::fma(a, b, acc) != (acc + (a * b))
        for (size_t i = 0; i < qn; ++i) {
            const size_t d = i % HD;
            if ((d & 1u) == 0u) Q[i] = -(1.0f + std::ldexp(1.0f, -10));
            else Q[i] = 1.0f + std::ldexp(1.0f, -23);
        }
        for (size_t i = 0; i < tn; ++i) tab[i] = 0.0f;
        for (size_t i = 0; i < sn; ++i) sink[i] = -5.0f;
        for (size_t i = 0; i < qn; ++i) gate[i] = 0.5f;
        for (size_t i = 0; i < kn; ++i) {
            const size_t d = i % HD;
            K[i] = ((d & 1u) == 0u) ? 0x3c00u : 0x3c01u; // 1.0 and 1 + 2^-10
        }
        for (size_t i = 0; i < vn; ++i) Vt[i] = (i & 1u) ? 0x3c01u : 0xbc01u;
    }
}

void compare_case(const char *tag, int pos0, int nt, int win, int km, Arm arm, int cs, bool with_pe,
                  const std::vector<float> &ref_raw, const std::vector<float> &got_raw,
                  const std::vector<uint16_t> &pr_raw, const std::vector<uint16_t> &pg_raw,
                  size_t live_out, size_t live_pe) {
    ++g_comparisons;
    g_out_words += live_out;
    for (size_t i = 0; i < ref_raw.size(); ++i) {
        const bool live = i >= GUARD_F32 && i < GUARD_F32 + live_out;
        if (live) {
            if (fb(ref_raw[i]) != fb(got_raw[i])) {
                CHECK(false, "%s arm=%s cs=%d pos0=%d nt=%d win=%d km=%d out[%zu]: ref=%08x got=%08x",
                      tag, arm_name(arm), cs, pos0, nt, win, km, i - GUARD_F32, fb(ref_raw[i]), fb(got_raw[i]));
                return;
            }
        } else {
            CHECK(fb(ref_raw[i]) == OUT_POISON_REF, "%s ref out guard corrupted at %zu", tag, i);
            CHECK(fb(got_raw[i]) == OUT_POISON_ARM, "%s arm out guard corrupted at %zu", tag, i);
        }
    }
    if (with_pe) {
        g_pe_halfwords += live_pe;
        for (size_t i = 0; i < pr_raw.size(); ++i) {
            const bool live = i >= GUARD_U16 && i < GUARD_U16 + live_pe;
            if (live) {
                if (pr_raw[i] != pg_raw[i]) {
                    CHECK(false, "%s arm=%s cs=%d pos0=%d nt=%d win=%d km=%d PE[%zu]: ref=%04x got=%04x",
                          tag, arm_name(arm), cs, pos0, nt, win, km, i - GUARD_U16, pr_raw[i], pg_raw[i]);
                    return;
                }
            } else {
                CHECK(pr_raw[i] == PE_POISON_REF, "%s ref PE guard corrupted at %zu", tag, i);
                CHECK(pg_raw[i] == PE_POISON_ARM, "%s arm PE guard corrupted at %zu", tag, i);
            }
        }
    }
}

uint64_t run_case(int pos0, int nt, int nkvh, int win, int km, DistKind dist, bool with_pe, uint32_t seed) {
    ++g_cases;
    const int nh = nkvh * G;
    const int ext = 1024;
    const int p_last = pos0 + nt - 1;
    const int lo_last = std::max(0, p_last - win + 1);
    const int nk_max = p_last - lo_last + 1;
    const int cap = (km == 2047) ? 2048 : ((p_last + 32 + 15) / 16 * 16);

    std::vector<float> Q, tab, sink, gate;
    AlignedU16 K, Vt;
    fill_inputs(dist, nt, nh, nkvh, ext, cap, seed, Q, tab, sink, gate, K, Vt);

    const size_t on = static_cast<size_t>(nt) * static_cast<size_t>(nh) * HD;
    const int mp = pe_mp(nt);
    const size_t pe_n = with_pe ? static_cast<size_t>(3) * static_cast<size_t>(nh * HD) * static_cast<size_t>(mp) : 0;

    std::vector<float> ref_raw(on + 2 * GUARD_F32, bf(OUT_POISON_REF));
    std::vector<float> got_raw(on + 2 * GUARD_F32, bf(OUT_POISON_ARM));
    std::vector<uint16_t> pr_raw(with_pe ? pe_n + 2 * GUARD_U16 : 0, PE_POISON_REF);
    std::vector<uint16_t> pg_raw(with_pe ? pe_n + 2 * GUARD_U16 : 0, PE_POISON_ARM);

    PeOut pe_ref = with_pe ? PeOut{pr_raw.data() + GUARD_U16, mp, nt, 0, nh * HD} : PeOut{};
    PeOut pe_arm = with_pe ? PeOut{pg_raw.data() + GUARD_U16, mp, nt, 0, nh * HD} : PeOut{};

    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    RefArgs ra{Q.data(), tab.data(), sink.data(), gate.data(), K.data(), Vt.data(),
               cap, pos0, nt, nh, nkvh, ext, win, km, scale};
    ref_incumbent(ra, ref_raw.data() + GUARD_F32, pe_ref);

    auto run_arm = [&](Arm arm, int cs, bool skip) {
        std::fill(got_raw.begin(), got_raw.end(), bf(OUT_POISON_ARM));
        if (with_pe) std::fill(pg_raw.begin(), pg_raw.end(), PE_POISON_ARM);
        Input in{};
        in.Q = Q.data();
        in.K = K.data();
        in.tab = tab.data();
        in.Vt = Vt.data();
        in.sink = sink.data();
        in.gate = gate.data();
        in.out = got_raw.data() + GUARD_F32;
        in.pe = pe_arm;
        in.vld = cap;
        in.pos0 = pos0;
        in.ntok = nt;
        in.nh = nh;
        in.nkvh = nkvh;
        in.hd = HD;
        in.ext = ext;
        in.win = win;
        in.scale = scale;
        in.km = km;
        in.skip = skip;
        in.cs = cs;
        in.arm = arm;
        in.q_floats = Q.size();
        in.k_halves = K.size();
        in.tab_floats = tab.size();
        in.vt_halves = Vt.size();
        in.sink_floats = sink.size();
        in.gate_floats = gate.size();
        in.out_floats = on;
        in.pe_halfwords = pe_n;
        const Plan plan = Plan::make(in);
        eval_host(plan);
        compare_case(dist_name(dist), pos0, nt, win, km, arm, cs, with_pe, ref_raw, got_raw, pr_raw, pg_raw, on, pe_n);
    };

    if (p_last <= safe_pos_max(WG_LONG)) {
        run_arm(Arm::LONG_NORM, 2, true);
        run_arm(Arm::LONG_NORM, 1, true);
        if ((seed & 3u) == 0u) run_arm(Arm::LONG_NORM, 2, false);
    }
    if (nk_max <= WG_SHORT && p_last <= safe_pos_max(WG_SHORT)) {
        run_arm(Arm::SHORT_NORM, 2, true);
        run_arm(Arm::SHORT_NORM, 1, true);
        if ((seed & 3u) == 0u) run_arm(Arm::SHORT_NORM, 2, false);
    }

    uint64_t h = fnv_u32(fnv_init(), ref_raw.data() + GUARD_F32, on);
    if (with_pe) h = fnv_u16(h, pr_raw.data() + GUARD_U16, pe_n);
    return h;
}

// ---- 1. Static & layout invariants -----------------------------------------------------------------------------

void test_static_invariants() {
    static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
    static_assert(!std::is_copy_assignable_v<Plan> && !std::is_move_assignable_v<Plan>, "Plan must be immutable");
    static_assert(slm_bytes(512, 2) == 11928, "SHORT CS=2 SLM");
    static_assert(slm_bytes(512, 1) == 15768, "SHORT CS=1 SLM");
    static_assert(slm_bytes(1024, 2) == 21528, "LONG CS=2 SLM");
    static_assert(slm_bytes(1024, 1) == 28440, "LONG CS=1 SLM");
    CHECK(parse_arm("LONG_NORM") == Arm::LONG_NORM, "parse LONG_NORM");
    CHECK(parse_arm("SHORT_NORM") == Arm::SHORT_NORM, "parse SHORT_NORM");
    CHECK(parse_arm("INCUMBENT") == Arm::INCUMBENT, "parse INCUMBENT");
    bool threw = false;
    try { (void)parse_arm("bogus"); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw, "parse_arm must reject bogus");
}

// ---- 2. Exhaustive Plan::make malformed rejection tests --------------------------------------------------------

void expect_reject(const char *what, const Input &in) {
    ++g_reject_tests;
    bool threw = false;
    try {
        (void)Plan::make(in);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw, "Plan::make failed to reject: %s", what);
}

void test_plan_validation() {
    constexpr int nt = 3, nkvh = 2, nh = nkvh * G, ext = 1024, cap = 2048;
    const size_t qn = static_cast<size_t>(nt) * nh * HD;
    const size_t tn = static_cast<size_t>(nt) * nh * ext;
    const size_t sn = static_cast<size_t>(nt) * nh;
    const size_t mp = static_cast<size_t>(pe_mp(nt));
    const size_t pen = static_cast<size_t>(3) * static_cast<size_t>(nh * HD) * mp;

    std::vector<float> Q(qn, 0.0f), tab(tn, 0.0f), sink(sn, 0.0f), gate(qn, 0.0f), out(qn, 0.0f);
    AlignedU16 K, Vt;
    K.resize(static_cast<size_t>(cap) * nkvh * HD);
    Vt.resize(static_cast<size_t>(nkvh) * HD * cap);
    std::vector<uint16_t> pe_buf(pen + 4, 0);

    Input base{};
    base.Q = Q.data();
    base.K = K.data();
    base.tab = tab.data();
    base.Vt = Vt.data();
    base.sink = sink.data();
    base.gate = gate.data();
    base.out = out.data();
    base.pe = PeOut{pe_buf.data(), static_cast<int>(mp), nt, 0, nh * HD};
    base.vld = cap;
    base.pos0 = 100;
    base.ntok = nt;
    base.nh = nh;
    base.nkvh = nkvh;
    base.hd = HD;
    base.ext = ext;
    base.win = 1024;
    base.scale = 1.0f / std::sqrt(static_cast<float>(HD));
    base.km = 2047;
    base.skip = true;
    base.cs = 2;
    base.arm = Arm::SHORT_NORM;
    base.q_floats = Q.size();
    base.k_halves = K.size();
    base.tab_floats = tab.size();
    base.vt_halves = Vt.size();
    base.sink_floats = sink.size();
    base.gate_floats = gate.size();
    base.out_floats = out.size();
    base.pe_halfwords = pen;

    // Valid baseline must succeed.
    {
        const Plan ok = Plan::make(base);
        CHECK(ok.valid() && ok.wg() == 512 && ok.cs() == 2, "valid baseline Plan::make");
    }
    // nb_max() across all rows (not only the last row):
    //   win=1024, pos0=1150, ntok=2: row 0 [127..1150] touches 9 blocks; row 1 [128..1151] touches 8 blocks -> nb_max == 9.
    //   win=512,  pos0=638,  ntok=2: row 0 [127..638] touches 5 blocks;  row 1 [128..639] touches 4 blocks  -> nb_max == 5.
    {
        Input x = base;
        x.arm = Arm::LONG_NORM;
        x.pos0 = 1150;
        x.ntok = 2;
        x.win = 1024;
        x.pe = PeOut{};
        x.pe_halfwords = 0;
        const Plan p = Plan::make(x);
        CHECK(p.nb_max() == 9, "LONG_NORM nb_max at win=1024 pos0=1150 ntok=2 expected 9, got %d", p.nb_max());
    }
    {
        Input x = base;
        x.arm = Arm::SHORT_NORM;
        x.pos0 = 638;
        x.ntok = 2;
        x.win = 512;
        x.pe = PeOut{};
        x.pe_halfwords = 0;
        const Plan p = Plan::make(x);
        CHECK(p.nb_max() == 5, "SHORT_NORM nb_max at win=512 pos0=638 ntok=2 expected 5, got %d", p.nb_max());
    }
    // Exact signed-int parity boundary at safe_pos_max(wg) and +1 rejection for BOTH LONG_NORM and SHORT_NORM.
    for (Arm arm : {Arm::LONG_NORM, Arm::SHORT_NORM}) {
        const int wg = arm_wg(arm);
        const int max_p = safe_pos_max(wg);
        {
            Input x = base;
            x.arm = arm;
            x.ntok = 1;
            x.win = 1;
            x.pos0 = max_p;
            x.pe = PeOut{};
            x.pe_halfwords = 0;
            const Plan p = Plan::make(x);
            CHECK(p.valid() && p.pos0() == max_p, "safe_pos_max(%d) must be accepted", wg);
        }
        {
            Input x = base;
            x.arm = arm;
            x.ntok = 1;
            x.win = 1;
            x.pos0 = max_p + 1;
            x.pe = PeOut{};
            x.pe_halfwords = 0;
            expect_reject("pos0 == safe_pos_max + 1", x);
        }
        {
            Input x = base;
            x.arm = arm;
            x.ntok = 3;
            x.win = 1;
            x.pos0 = max_p - 2;
            x.pe = PeOut{};
            x.pe_halfwords = 0;
            const Plan p = Plan::make(x);
            CHECK(p.valid(), "pos0 + ntok - 1 == safe_pos_max must be accepted");
        }
        {
            Input x = base;
            x.arm = arm;
            x.ntok = 3;
            x.win = 1;
            x.pos0 = max_p - 1;
            x.pe = PeOut{};
            x.pe_halfwords = 0;
            expect_reject("pos0 + ntok - 1 == safe_pos_max + 1", x);
        }
    }
    // Legal read-only aliasing (Q == gate) must succeed.
    {
        Input alias = base;
        alias.gate = Q.data();
        const Plan ok = Plan::make(alias);
        CHECK(ok.valid(), "legal read-only aliasing Q==gate rejected");
    }

    // Arm / cs / shape rejections
    { Input x = base; x.arm = Arm::INCUMBENT; expect_reject("arm=INCUMBENT", x); }
    { Input x = base; x.arm = static_cast<Arm>(99); expect_reject("arm=99", x); }
    { Input x = base; x.cs = 0; expect_reject("cs=0", x); }
    { Input x = base; x.cs = 3; expect_reject("cs=3", x); }
    { Input x = base; x.hd = 64; expect_reject("hd=64", x); }
    { Input x = base; x.nkvh = 0; expect_reject("nkvh=0", x); }
    { Input x = base; x.nh = nh + 1; expect_reject("nh != nkvh*3", x); }
    { Input x = base; x.ntok = 0; expect_reject("ntok=0", x); }
    { Input x = base; x.ntok = 9; expect_reject("ntok=9", x); }
    { Input x = base; x.ext = 0; expect_reject("ext=0", x); }
    { Input x = base; x.win = 0; expect_reject("win=0", x); }
    { Input x = base; x.win = 1025; expect_reject("win=1025", x); }
    { Input x = base; x.pos0 = -1; expect_reject("pos0=-1", x); }
    { Input x = base; x.arm = Arm::LONG_NORM; x.pos0 = std::numeric_limits<int>::max() - 10; expect_reject("pos0 int overflow", x); }
    { Input x = base; x.arm = Arm::SHORT_NORM; x.pos0 = 510; x.ntok = 3; expect_reject("SHORT_NORM nk_max=513", x); }
    { Input x = base; x.scale = std::numeric_limits<float>::quiet_NaN(); expect_reject("NaN scale", x); }
    { Input x = base; x.scale = INFINITY; expect_reject("Inf scale", x); }

    // km & vld rejections
    { Input x = base; x.km = 0; expect_reject("km=0", x); }
    { Input x = base; x.km = 7; expect_reject("km=7 < 15", x); }
    { Input x = base; x.km = 100; expect_reject("km=100 not pow2-1", x); }
    { Input x = base; x.km = 2048; expect_reject("km=2048 not pow2-1", x); }
    { Input x = base; x.vld = 0; expect_reject("vld=0", x); }
    { Input x = base; x.vld = 2040; expect_reject("vld not mult of 16", x); }
    { Input x = base; x.pos0 = 200; x.vld = 192; expect_reject("vld < need_slots unwrapped", x); }
    { Input x = base; x.arm = Arm::LONG_NORM; x.pos0 = 2050; x.vld = 1024; expect_reject("vld < need_slots wrapped", x); }

    // Null pointer rejections
    { Input x = base; x.Q = nullptr; expect_reject("null Q", x); }
    { Input x = base; x.K = nullptr; expect_reject("null K", x); }
    { Input x = base; x.tab = nullptr; expect_reject("null tab", x); }
    { Input x = base; x.Vt = nullptr; expect_reject("null Vt", x); }
    { Input x = base; x.sink = nullptr; expect_reject("null sink", x); }
    { Input x = base; x.gate = nullptr; expect_reject("null gate", x); }
    { Input x = base; x.out = nullptr; expect_reject("null out", x); }

    // Misaligned pointer rejections
    { Input x = base; x.Q = reinterpret_cast<const float *>(reinterpret_cast<std::uintptr_t>(Q.data()) + 2u); expect_reject("misaligned Q", x); }
    { Input x = base; x.K = K.data() + 8; expect_reject("misaligned K (16B != 32B)", x); }
    { Input x = base; x.Vt = Vt.data() + 8; expect_reject("misaligned Vt (16B != 32B)", x); }
    { Input x = base; x.out = reinterpret_cast<float *>(reinterpret_cast<std::uintptr_t>(out.data()) + 2u); expect_reject("misaligned out", x); }
    { Input x = base; x.pe.pe = reinterpret_cast<uint16_t *>(reinterpret_cast<std::uintptr_t>(pe_buf.data()) + 1u); expect_reject("misaligned pe", x); }

    // Explicit capacity off-by-1 rejections (zero-defaulted capacities must never silently pass!)
    { Input x = base; x.q_floats = qn - 1; expect_reject("q_floats short", x); }
    { Input x = base; x.k_halves = static_cast<size_t>(103) * nkvh * HD - 1; expect_reject("k_halves short", x); }
    { Input x = base; x.tab_floats = tn - 1; expect_reject("tab_floats short", x); }
    { Input x = base; x.vt_halves = static_cast<size_t>(nkvh) * HD * cap - 1; expect_reject("vt_halves short", x); }
    { Input x = base; x.sink_floats = sn - 1; expect_reject("sink_floats short", x); }
    { Input x = base; x.gate_floats = qn - 1; expect_reject("gate_floats short", x); }
    { Input x = base; x.out_floats = qn - 1; expect_reject("out_floats short", x); }
    { Input x = base; x.pe_halfwords = pen - 1; expect_reject("pe_halfwords short", x); }

    // PeOut shape rejections
    { Input x = base; x.pe.t0 = 1; expect_reject("pe.t0 != 0", x); }
    { Input x = base; x.pe.m = nt - 1; expect_reject("pe.m != ntok", x); }
    { Input x = base; x.pe.mp = 8; expect_reject("pe.mp != pe_mp(m)", x); }
    { Input x = base; x.nkvh = 1; x.nh = 3; x.pe.cols = 384; expect_reject("pe cols not mult of 256", x); }

    // Address-range wrap-around rejection
    {
        Input x = base;
        x.out = reinterpret_cast<float *>(std::numeric_limits<std::uintptr_t>::max() - 15u);
        expect_reject("out address wrap", x);
    }

    // Overlap rejections (out vs all inputs + pe; pe vs all inputs)
    { Input x = base; x.out = Q.data(); expect_reject("out overlaps Q", x); }
    { Input x = base; x.out = reinterpret_cast<float *>(K.data()); expect_reject("out overlaps K", x); }
    { Input x = base; x.out = tab.data(); expect_reject("out overlaps tab", x); }
    { Input x = base; x.out = reinterpret_cast<float *>(Vt.data()); expect_reject("out overlaps Vt", x); }
    { Input x = base; x.out = sink.data(); expect_reject("out overlaps sink", x); }
    { Input x = base; x.out = gate.data(); expect_reject("out overlaps gate", x); }
    { Input x = base; x.pe.pe = reinterpret_cast<uint16_t *>(out.data()); expect_reject("pe overlaps out", x); }
    { Input x = base; x.pe.pe = reinterpret_cast<uint16_t *>(Q.data()); expect_reject("pe overlaps Q", x); }
    { Input x = base; x.pe.pe = K.data(); expect_reject("pe overlaps K", x); }
    { Input x = base; x.pe.pe = reinterpret_cast<uint16_t *>(tab.data()); expect_reject("pe overlaps tab", x); }
    { Input x = base; x.pe.pe = Vt.data(); expect_reject("pe overlaps Vt", x); }
    { Input x = base; x.pe.pe = reinterpret_cast<uint16_t *>(sink.data()); expect_reject("pe overlaps sink", x); }
    { Input x = base; x.pe.pe = reinterpret_cast<uint16_t *>(gate.data()); expect_reject("pe overlaps gate", x); }
}

// ---- 3. Negative mutation suite (10 deliberate bugs — EVERY mutant MUST be killed!) ----------------------------

enum class Mutant {
    SKIP_LAST_NORM = 1,
    DOUBLE_NORM_PV = 2,
    STALE_EDGE_NORM = 3,
    DROP_SINK_TERM = 4,
    REVERSE_SOFTMAX_FOLD = 5,
    REVERSE_PV_BLOCK_FOLD = 6,
    SKIP_PE_ZEROPAD = 7,
    WRONG_FMA_MODE = 8,
    WRONG_PE_STRIDE = 9,
    WRONG_S_HEAD_STRIDE = 10,
};

const char *mutant_name(Mutant m) {
    switch (m) {
    case Mutant::SKIP_LAST_NORM: return "SKIP_LAST_NORM";
    case Mutant::DOUBLE_NORM_PV: return "DOUBLE_NORM_PV";
    case Mutant::STALE_EDGE_NORM: return "STALE_EDGE_NORM";
    case Mutant::DROP_SINK_TERM: return "DROP_SINK_TERM";
    case Mutant::REVERSE_SOFTMAX_FOLD: return "REVERSE_SOFTMAX_FOLD";
    case Mutant::REVERSE_PV_BLOCK_FOLD: return "REVERSE_PV_BLOCK_FOLD";
    case Mutant::SKIP_PE_ZEROPAD: return "SKIP_PE_ZEROPAD";
    case Mutant::WRONG_FMA_MODE: return "WRONG_FMA_MODE";
    case Mutant::WRONG_PE_STRIDE: return "WRONG_PE_STRIDE";
    case Mutant::WRONG_S_HEAD_STRIDE: return "WRONG_S_HEAD_STRIDE";
    }
    return "?";
}

void eval_mutant(const Plan &plan, Mutant mut) {
    const int wg = plan.wg();
    const int cs_total = plan.cs();
    const int nb_cap = num_blocks_cap(wg);
    const int ns = num_sgs(wg);
    const int ch = ch_per_split(cs_total);

    std::vector<float> qs(static_cast<size_t>(GH * HD));
    std::vector<float> S(static_cast<size_t>(GH * wg));
    std::vector<float> S_unnorm(static_cast<size_t>(GH * wg));
    std::vector<float> part(static_cast<size_t>(GH * nb_cap * ch));
    std::vector<float> red(static_cast<size_t>(GH * ns));
    std::array<float, 2 * GH> st{};

    auto mmac = [&](float acc, float a, float b) {
        if (mut == Mutant::WRONG_FMA_MODE) {
#ifdef INK_NO_FMA
            return std::fma(a, b, acc);
#else
            const float p = a * b;
            return acc + p;
#endif
        }
        return mac_f32(acc, a, b);
    };

    for (size_t gq = 0; gq < plan.total_wgs(); ++gq) {
        const int cs = static_cast<int>(gq % static_cast<size_t>(cs_total));
        const int grp = static_cast<int>(gq / static_cast<size_t>(cs_total));
        const int t = grp / plan.nkvh();
        const int kvh = grp % plan.nkvh();
        const int p = plan.pos0() + t;
        const int lo = std::max(0, p - plan.win() + 1);
        const int nk = p - lo + 1;
        const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(plan.nh()) + static_cast<size_t>(kvh) * G;
        const int s_stride = (mut == Mutant::WRONG_S_HEAD_STRIDE) ? std::max(1, nk - 1) : wg;

        for (int l = 0; l < GH * HD; ++l) qs[static_cast<size_t>(l)] = plan.Q()[row0 * HD + static_cast<size_t>(l)];

        for (int sgi = 0; sgi < ns; ++sgi) {
            float sg_max[GH] = {-INFINITY, -INFINITY, -INFINITY};
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int l = sgi * SG_SIZE + lane;
                const int j = lo + l;
                const bool in = l < nk;
                float sc[GH] = {0.0f, 0.0f, 0.0f};
                if (in) {
                    const uint16_t *kr = plan.K() +
                                         static_cast<size_t>(j & plan.km()) * static_cast<size_t>(plan.nkvh()) * HD +
                                         static_cast<size_t>(kvh) * HD;
                    for (int d = 0; d < HD; ++d) {
                        const float kf = half_bits_to_f32(kr[d]);
                        for (int g = 0; g < GH; ++g) sc[g] = mmac(sc[g], qs[static_cast<size_t>(g * HD + d)], kf);
                    }
                }
                const int dist = p - j;
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * plan.scale();
                    if (in && dist < plan.ext()) {
                        v = v + plan.tab()[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(plan.ext()) + static_cast<size_t>(dist)];
                    }
                    v = in ? v : -INFINITY;
                    if (in && g * s_stride + l < GH * wg) S[static_cast<size_t>(g * s_stride + l)] = v;
                    sg_max[g] = (lane == 0) ? v : std::fmax(sg_max[g], v);
                }
            }
            for (int g = 0; g < GH; ++g) red[static_cast<size_t>(g * ns + sgi)] = sg_max[g];
        }
        for (int g = 0; g < GH; ++g) {
            float mx = -INFINITY;
            for (int i = 0; i < ns; ++i) mx = std::fmax(mx, red[static_cast<size_t>(g * ns + i)]);
            st[static_cast<size_t>(g)] = std::fmax(mx, plan.sink()[row0 + static_cast<size_t>(g)]);
        }
        for (int g = 0; g < GH; ++g) {
            const float mx = st[static_cast<size_t>(g)];
            for (int s = 0; s < AW / SG_SIZE; ++s) {
                float sgv[SG_SIZE];
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int a = s * SG_SIZE + lane;
                    float acc = 0.0f;
                    for (int i = a; i < nk; i += AW) {
                        const float e = std::exp(S[static_cast<size_t>(g * s_stride + i)] - mx);
                        S[static_cast<size_t>(g * s_stride + i)] = e;
                        S_unnorm[static_cast<size_t>(g * wg + i)] = e;
                        acc += e;
                    }
                    sgv[lane] = acc;
                }
                sg_xor_sum_host(sgv);
                red[static_cast<size_t>(g * ns + s)] = sgv[0];
            }
        }
        for (int g = 0; g < GH; ++g) {
            float tt = 0.0f;
            if (mut == Mutant::REVERSE_SOFTMAX_FOLD) {
                for (int i = AW / SG_SIZE - 1; i >= 0; --i) tt += red[static_cast<size_t>(g * ns + i)];
            } else {
                for (int i = 0; i < AW / SG_SIZE; ++i) tt += red[static_cast<size_t>(g * ns + i)];
            }
            const float sink_e = (mut == Mutant::DROP_SINK_TERM)
                                     ? 0.0f
                                     : std::exp(plan.sink()[row0 + static_cast<size_t>(g)] - st[static_cast<size_t>(g)]);
            st[static_cast<size_t>(GH + g)] = 1.0f / (tt + sink_e);
        }

        const int norm_end = (mut == Mutant::SKIP_LAST_NORM) ? std::max(0, nk - 1) : nk;
        for (int l = 0; l < norm_end; ++l) {
            for (int g = 0; g < GH; ++g) {
                const size_t idx = static_cast<size_t>(g * s_stride + l);
                S[idx] = S[idx] * st[static_cast<size_t>(GH + g)];
            }
        }

        const int nb = p / PVB - lo / PVB + 1;
        for (int bi = 0; bi < nb; ++bi) {
            for (int lc = 0; lc < ch; ++lc) {
                const int c = cs * ch + lc;
                const int kb = (lo / PVB + bi) * PVB;
                const int ja = std::max(lo, kb);
                const int jb = std::min(p, kb + PVB - 1);
                const uint16_t *vr = plan.Vt() + static_cast<size_t>(kvh * HD + c) * static_cast<size_t>(plan.vld());
                float acc[GH] = {0.0f, 0.0f, 0.0f};
                for (int j = ja; j <= jb; ++j) {
                    const float vf = half_bits_to_f32(vr[j & plan.km()]);
                    for (int g = 0; g < GH; ++g) {
                        float pr = S[static_cast<size_t>(g * s_stride + j - lo)];
                        if (mut == Mutant::DOUBLE_NORM_PV) pr *= st[static_cast<size_t>(GH + g)];
                        if (mut == Mutant::STALE_EDGE_NORM && (ja != kb || jb != kb + PVB - 1)) {
                            pr = S_unnorm[static_cast<size_t>(g * wg + j - lo)];
                        }
                        acc[g] = mmac(acc[g], pr, vf);
                    }
                }
                for (int g = 0; g < GH; ++g) part[static_cast<size_t>((g * nb_cap + bi) * ch + lc)] = acc[g];
            }
        }

        for (int l = 0; l < GH * ch; ++l) {
            const int g = l / ch;
            const int lc = l % ch;
            const int c = cs * ch + lc;
            float acc = 0.0f;
            if (mut == Mutant::REVERSE_PV_BLOCK_FOLD) {
                for (int bi = nb - 1; bi >= 0; --bi) acc += part[static_cast<size_t>((g * nb_cap + bi) * ch + lc)];
            } else {
                for (int bi = 0; bi < nb; ++bi) acc += part[static_cast<size_t>((g * nb_cap + bi) * ch + lc)];
            }
            const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(c);
            const float v = acc * (1.0f / (1.0f + std::exp(-plan.gate()[i])));
            plan.out()[i] = v;
            if (plan.pe().pe) {
                const int k = static_cast<int>(i - static_cast<size_t>(t) * static_cast<size_t>(plan.nh()) * HD);
                if (mut == Mutant::SKIP_PE_ZEROPAD) {
                    const size_t ps = static_cast<size_t>(plan.pe().cols) * static_cast<size_t>(plan.pe().mp);
                    uint16_t a0 = 0, b0 = 0, c0 = 0;
                    split3_host(v, a0, b0, c0);
                    const size_t at = pe_index(plan.pe().mp, t, k);
                    plan.pe().pe[at] = a0;
                    plan.pe().pe[ps + at] = b0;
                    plan.pe().pe[2 * ps + at] = c0;
                } else if (mut == Mutant::WRONG_PE_STRIDE) {
                    const size_t ps = static_cast<size_t>(plan.pe().cols) * static_cast<size_t>(plan.pe().m); // wrong: m instead of mp!
                    uint16_t a0 = 0, b0 = 0, c0 = 0;
                    split3_host(v, a0, b0, c0);
                    const size_t at = pe_index(plan.pe().mp, t, k);
                    plan.pe().pe[at] = a0;
                    plan.pe().pe[ps + at] = b0;
                    plan.pe().pe[2 * ps + at] = c0;
                } else {
                    pe_store_host(plan.pe(), t, k, v);
                }
            }
        }
    }
}

void test_mutants() {
    // Use pos0=2049, ntok=3 (mp=4 -> non-empty zero-pad row 3!), win=1024, km=2047 (ring wrap + partial edge blocks!).
    constexpr int pos0 = 2049, nt = 3, nkvh = 2, nh = nkvh * G, ext = 1024, win = 1024, km = 2047, cap = 2048;
    const size_t on = static_cast<size_t>(nt) * nh * HD;
    const int mp = pe_mp(nt);
    const size_t pen = static_cast<size_t>(3) * static_cast<size_t>(nh * HD) * static_cast<size_t>(mp);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> Q, tab, sink, gate;
    AlignedU16 K, Vt;
    fill_inputs(DistKind::NORMAL, nt, nh, nkvh, ext, cap, 777u, Q, tab, sink, gate, K, Vt);
    // Boost dynamic range slightly so non-associative folds differ visibly.
    for (size_t i = 0; i < Q.size(); ++i) Q[i] *= (i % 7 == 0) ? 3.7f : 0.7f;
    for (size_t i = 0; i < Vt.size(); ++i) Vt[i] = f32_to_half_simple(((i % 13) - 6.3f) * 0.31f);

    std::vector<float> ref_out(on, bf(OUT_POISON_REF));
    std::vector<uint16_t> ref_pe(pen, PE_POISON_REF);
    RefArgs ra{Q.data(), tab.data(), sink.data(), gate.data(), K.data(), Vt.data(),
               cap, pos0, nt, nh, nkvh, ext, win, km, scale};
    ref_incumbent(ra, ref_out.data(), PeOut{ref_pe.data(), mp, nt, 0, nh * HD});

    static constexpr Mutant all_mutants[] = {
        Mutant::SKIP_LAST_NORM,
        Mutant::DOUBLE_NORM_PV,
        Mutant::STALE_EDGE_NORM,
        Mutant::DROP_SINK_TERM,
        Mutant::REVERSE_SOFTMAX_FOLD,
        Mutant::REVERSE_PV_BLOCK_FOLD,
        Mutant::SKIP_PE_ZEROPAD,
        Mutant::WRONG_FMA_MODE,
        Mutant::WRONG_PE_STRIDE,
        Mutant::WRONG_S_HEAD_STRIDE,
    };

    for (Mutant mut : all_mutants) {
        std::vector<float> mut_out(on, bf(OUT_POISON_ARM));
        std::vector<uint16_t> mut_pe(pen, PE_POISON_ARM);
        Input in{};
        in.Q = Q.data();
        in.K = K.data();
        in.tab = tab.data();
        in.Vt = Vt.data();
        in.sink = sink.data();
        in.gate = gate.data();
        in.out = mut_out.data();
        in.pe = PeOut{mut_pe.data(), mp, nt, 0, nh * HD};
        in.vld = cap;
        in.pos0 = pos0;
        in.ntok = nt;
        in.nh = nh;
        in.nkvh = nkvh;
        in.hd = HD;
        in.ext = ext;
        in.win = win;
        in.scale = scale;
        in.km = km;
        in.skip = true;
        in.cs = 2;
        in.arm = Arm::LONG_NORM;
        in.q_floats = Q.size();
        in.k_halves = K.size();
        in.tab_floats = tab.size();
        in.vt_halves = Vt.size();
        in.sink_floats = sink.size();
        in.gate_floats = gate.size();
        in.out_floats = on;
        in.pe_halfwords = pen;
        const Plan plan = Plan::make(in);
        eval_mutant(plan, mut);

        size_t diffs = 0;
        for (size_t i = 0; i < on; ++i) {
            if (fb(ref_out[i]) != fb(mut_out[i])) ++diffs;
        }
        for (size_t i = 0; i < pen; ++i) {
            if (ref_pe[i] != mut_pe[i]) ++diffs;
        }
        CHECK(diffs > 0, "Mutant %s SURVIVED (0 diffs)!", mutant_name(mut));
        if (diffs > 0) ++g_mutants_killed;
    }
}

} // namespace

int main() {
    test_static_invariants();
    test_plan_validation();

    uint32_t seed = 1001;
    // 1. Positions on BOTH sides of 128, 256, 512, 1024 with M=1..8 (both ring km=2047 and non-ring km=0x7fffffff).
    static constexpr int boundary_nks[] = {
        1, 2, 15, 16, 17, 63, 64, 65,
        127, 128, 129,
        255, 256, 257, 300,
        511, 512, 513,
        1023, 1024
    };
    for (int nk : boundary_nks) {
        for (int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
            if (nt > nk) continue;
            const int pos0 = nk - nt;
            const int km = ((nk + nt) & 1) ? 2047 : 0x7fffffff;
            const bool with_pe = ((seed & 1u) == 0u);
            const int nkvh = with_pe ? 2 : 1; // nkvh=2 -> cols=768 (mult of 256 for PeOut)
            (void)run_case(pos0, nt, nkvh, 1024, km, DistKind::NORMAL, with_pe, seed++);
        }
    }

    // 2. Ring wrap around 2048 (km=2047) and saturated 3K (pos ~ 3127) across M=1..8 with PeOut.
    for (int pos0 : {1023, 1024, 1025, 2045, 2047, 2048, 2050, 3120, 3127}) {
        for (int nt : {1, 2, 3, 4, 7, 8}) {
            (void)run_case(pos0, nt, 2, 1024, 2047, DistKind::NORMAL, true, seed++);
        }
    }
    // Short window (win=512 & win=256) crossing ring wrap 2048 so SHORT_NORM is tested across ring wrap too!
    for (int win : {256, 512}) {
        for (int pos0 : {2044, 2047, 2051, 3127}) {
            for (int nt : {1, 2, 4, 8}) {
                (void)run_case(pos0, nt, 2, win, 2047, DistKind::NORMAL, true, seed++);
            }
        }
    }

    // 3. Special / adversarial numerical distributions (sink-dominant, equal-score, extreme/subnormal, FMA witness).
    for (DistKind dist : {DistKind::SINK_DOM, DistKind::EQUAL_SCORE, DistKind::EXTREME_SUBNORMAL}) {
        for (int pos0 : {0, 127, 256, 511, 1023, 2047, 3127}) {
            const int nt = (pos0 == 0) ? 1 : ((pos0 & 1) ? 3 : 4);
            (void)run_case(pos0, nt, 2, 1024, 2047, dist, true, seed++);
        }
    }
    // Exact signed-int parity boundary execution under UBSan (scalar edge win=1 & full window at safe_pos_max).
    (void)run_case(safe_pos_max(WG_LONG), 1, 2, 1, 2047, DistKind::NORMAL, true, seed++);
    (void)run_case(safe_pos_max(WG_LONG), 1, 2, 1024, 2047, DistKind::NORMAL, true, seed++);
    (void)run_case(safe_pos_max(WG_SHORT), 1, 2, 1, 2047, DistKind::NORMAL, true, seed++);
    (void)run_case(safe_pos_max(WG_SHORT), 1, 2, 512, 2047, DistKind::NORMAL, true, seed++);
    // Multi-row nb_max boundary execution (row 0 touches 9/5 blocks, row 1 touches 8/4 blocks).
    (void)run_case(1150, 2, 2, 1024, 2047, DistKind::NORMAL, true, seed++);
    (void)run_case(638, 2, 2, 512, 2047, DistKind::NORMAL, true, seed++);
    const uint64_t fma_digest = run_case(3127, 4, 2, 1024, 2047, DistKind::FMA_WITNESS, true, seed++);

    // 4. Negative mutation suite (all 10 mutants must be killed).
    test_mutants();

    if (g_fails != 0) {
        std::printf("FAIL (%s): %d failures across %llu checks (%llu cases, %llu comparisons)\n",
                    BUILD_MODE, g_fails, static_cast<unsigned long long>(g_checks),
                    static_cast<unsigned long long>(g_cases), static_cast<unsigned long long>(g_comparisons));
        return 1;
    }
    std::printf("PASS %s: cases=%llu comparisons=%llu out_words=%llu pe_halfwords=%llu rejects=%llu mutants_killed=%llu/10 fma_witness_fnv1a64=%016llx\n",
                BUILD_MODE,
                static_cast<unsigned long long>(g_cases),
                static_cast<unsigned long long>(g_comparisons),
                static_cast<unsigned long long>(g_out_words),
                static_cast<unsigned long long>(g_pe_halfwords),
                static_cast<unsigned long long>(g_reject_tests),
                static_cast<unsigned long long>(g_mutants_killed),
                static_cast<unsigned long long>(fma_digest));
    return 0;
}
