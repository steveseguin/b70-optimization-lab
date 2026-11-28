// Host-only bit-exact model of split_gather8 and split_gather8_once. The loops mirror the two device kernels,
// including the original slot -> token lookup, sloc inverse scatter, tile-pitch padding and modulo-token pad owner.
// Build from inkling2 (and repeat with -DINK_NO_FMA):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//     tools/test_split_once.cpp -o /tmp/test_split_once && /tmp/test_split_once
#include "../src/live_plan.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int TS = 16;
constexpr size_t GUARD = 64;
constexpr uint16_t POISON = 0xd39bu;
int fails = 0, cases_run = 0;
uint64_t values_checked = 0;

#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static uint16_t bf_rn(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float bf_f(uint16_t b) { return std::bit_cast<float>((uint32_t)b << 16); }
static void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}
static float from_bits(uint32_t u) { return std::bit_cast<float>(u); }

struct Groups {
    int ne = 0, ntok = 0, xdiv = 0, K = 0, ntiles = 0;
    std::vector<int32_t> ecount, exp, off, slots, tile_exp, tile_s0, tile_n, sloc;
};

// The reference's ascending-expert, ascending-original-slot scan. sloc[s] is written exactly when slots receives s.
static Groups group_reference(const int32_t *ids, int ntok, int ne, int xdiv) {
    if (ntok <= 0 || ne <= 0 || xdiv <= 0 || xdiv > ne || ntok > std::numeric_limits<int>::max() / xdiv)
        throw std::runtime_error("group_reference: shape");
    Groups g;
    g.ne = ne; g.ntok = ntok; g.xdiv = xdiv; g.K = ntok * xdiv;
    g.ecount.assign(ne, 0); g.sloc.assign(g.K, -1); g.off.push_back(0);
    for (int e = 0; e < ne; ++e) {
        const int start = (int)g.slots.size();
        for (int s = 0; s < g.K; ++s) {
            if (ids[s] != e) continue;
            const int r = g.ecount[e]++;
            if (r % TS == 0) {
                g.tile_exp.push_back(e);
                g.tile_s0.push_back(start + r);
                g.tile_n.push_back(0);
            }
            const int tile = (int)g.tile_n.size() - 1;
            g.slots.push_back(s);
            g.sloc[s] = (tile << 4) | (r & 15);
            ++g.tile_n.back();
        }
        if (g.ecount[e]) {
            g.exp.push_back(e);
            g.off.push_back((int)g.slots.size());
        }
    }
    g.ntiles = (int)g.tile_n.size();
    if ((int)g.slots.size() != g.K) throw std::runtime_error("group_reference: lost slot");
    return g;
}

static void check_inverse(const Groups &g, const char *name) {
    std::vector<int> seen(g.K, 0);
    CHECK(g.ntiles <= g.ne + g.K / TS, "%s: tile bound %d", name, g.ntiles);
    for (int t = 0; t < g.ntiles; ++t) {
        CHECK(g.tile_n[t] >= 1 && g.tile_n[t] <= TS, "%s: tile %d count %d", name, t, g.tile_n[t]);
        CHECK(g.tile_s0[t] >= 0 && g.tile_s0[t] + g.tile_n[t] <= g.K, "%s: tile %d slot range", name, t);
        for (int r = 0; r < g.tile_n[t]; ++r) {
            const int s = g.slots[g.tile_s0[t] + r];
            if (s < 0 || s >= g.K) {
                CHECK(false, "%s: invalid slot %d at tile %d row %d", name, s, t, r);
                continue;
            }
            ++seen[s];
            CHECK(g.sloc[s] == ((t << 4) | r), "%s: sloc[%d] = 0x%x, expected 0x%x", name, s, g.sloc[s], (t << 4) | r);
        }
    }
    for (int s = 0; s < g.K; ++s) {
        CHECK(seen[s] == 1, "%s: slot %d appears %d times", name, s, seen[s]);
        const int loc = g.sloc[s], t = loc >> 4, r = loc & 15;
        CHECK(t >= 0 && t < g.ntiles && r < g.tile_n[t], "%s: sloc[%d] out of live destination bounds", name, s);
    }
}

struct Output {
    std::vector<uint16_t> data;
    std::vector<uint32_t> writes;
    size_t n = 0;
    Output(size_t n_, uint16_t fill) : data(GUARD + n_ + GUARD, POISON), writes(n_, 0), n(n_) {
        std::fill(data.begin() + GUARD, data.begin() + GUARD + n, fill);
    }
    uint16_t *p() { return data.data() + GUARD; }
    const uint16_t *p() const { return data.data() + GUARD; }
    void store(size_t i, uint16_t v) {
        if (i >= n) throw std::runtime_error("packed output out-of-bounds store");
        if (++writes[i] != 1) throw std::runtime_error("packed output duplicate write");
        p()[i] = v;
    }
    void guards(const char *name, const char *arm) const {
        for (size_t i = 0; i < GUARD; ++i) {
            CHECK(data[i] == POISON, "%s %s: leading guard %zu = 0x%04x", name, arm, i, data[i]);
            CHECK(data[GUARD + n + i] == POISON, "%s %s: trailing guard %zu = 0x%04x", name, arm, i,
                  data[GUARD + n + i]);
        }
    }
};

static size_t packed_index(int tile, int part, int row, int col, int cols) {
    const size_t per = (size_t)TS * cols;
    return ((size_t)tile * 3 + part) * per + (size_t)row * cols + col;
}
struct Stats { size_t reads = 0, splits = 0; };

// Exact host mirror of today's split_gather8. Padded rows execute split3(+0), as the device does.
static void baseline(const Groups &g, const float *x, int ldx, int cols, Output &out, Stats &st) {
    for (int t = 0; t < g.ntiles; ++t)
        for (int r = 0; r < TS; ++r)
            for (int c = 0; c < cols; c += 8) {
                uint16_t a[8], b[8], d[8];
                for (int j = 0; j < 8; ++j) {
                    float v = 0.0f;
                    if (r < g.tile_n[t]) {
                        const int s = g.slots[g.tile_s0[t] + r];
                        v = x[(size_t)(s / g.xdiv) * ldx + c + j];
                        ++st.reads;
                    }
                    split3(v, a[j], b[j], d[j]);
                    ++st.splits;
                }
                for (int j = 0; j < 8; ++j) {
                    out.store(packed_index(t, 0, r, c + j, cols), a[j]);
                    out.store(packed_index(t, 1, r, c + j, cols), b[j]);
                    out.store(packed_index(t, 2, r, c + j, cols), d[j]);
                }
            }
}

// Exact host mirror of split_gather8_once: one source read/split, xdiv scatters, then this token's owned pad tiles.
static void split_once(const Groups &g, const float *x, int ldx, int cols, Output &out, Stats &st) {
    const int tiles = g.ne + g.K / TS;
    for (int t = 0; t < g.ntok; ++t)
        for (int c = 0; c < cols; c += 8) {
            uint16_t a[8], b[8], d[8];
            for (int j = 0; j < 8; ++j) {
                split3(x[(size_t)t * ldx + c + j], a[j], b[j], d[j]);
                ++st.reads;
                ++st.splits;
            }
            for (int k = 0; k < g.xdiv; ++k) {
                const int loc = g.sloc[(size_t)t * g.xdiv + k], tile = loc >> 4, r = loc & 15;
                for (int j = 0; j < 8; ++j) {
                    out.store(packed_index(tile, 0, r, c + j, cols), a[j]);
                    out.store(packed_index(tile, 1, r, c + j, cols), b[j]);
                    out.store(packed_index(tile, 2, r, c + j, cols), d[j]);
                }
            }
            for (int tile = t; tile < tiles && tile < g.ntiles; tile += g.ntok)
                for (int r = g.tile_n[tile]; r < TS; ++r)
                    for (int j = 0; j < 8; ++j) {
                        out.store(packed_index(tile, 0, r, c + j, cols), 0);
                        out.store(packed_index(tile, 1, r, c + j, cols), 0);
                        out.store(packed_index(tile, 2, r, c + j, cols), 0);
                    }
        }
}

enum class Dist { Random, Identical, Skewed, Dispersed };
static const char *dist_name(Dist d) {
    switch (d) {
    case Dist::Random: return "random";
    case Dist::Identical: return "identical";
    case Dist::Skewed: return "skewed";
    case Dist::Dispersed: return "dispersed";
    }
    return "unknown";
}
static std::vector<int32_t> make_ids(int ntok, int ne, int xdiv, Dist dist, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)ntok * xdiv);
    std::vector<int> pool(ne);
    std::iota(pool.begin(), pool.end(), 0);
    std::vector<double> weights(ne);
    for (int e = 0; e < ne; ++e) weights[e] = 1.0 / (5.0 + (e * 53) % ne);
    if (dist == Dist::Identical) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int t = 0; t < ntok; ++t)
            for (int k = 0; k < xdiv; ++k) ids[(size_t)t * xdiv + k] = pool[k];
        return ids;
    }
    for (int t = 0; t < ntok; ++t) {
        if (dist == Dist::Dispersed) {
            const int step = std::max(1, ne / xdiv);
            for (int k = 0; k < xdiv; ++k) ids[(size_t)t * xdiv + k] = (t * 13 + k * step) % ne;
        } else if (dist == Dist::Random) {
            for (int k = 0; k < xdiv; ++k) {
                const int j = k + (int)(rng() % (ne - k));
                std::swap(pool[k], pool[j]);
                ids[(size_t)t * xdiv + k] = pool[k];
            }
        } else {
            std::vector<char> used(ne, 0);
            for (int k = 0; k < xdiv; ++k) {
                int e = 0;
                do {
                    std::discrete_distribution<int> pick(weights.begin(), weights.end());
                    e = pick(rng);
                } while (used[e]);
                used[e] = 1;
                ids[(size_t)t * xdiv + k] = e;
            }
        }
    }
    return ids;
}

static std::vector<float> make_x(int ntok, int ldx, int cols, std::mt19937 &rng) {
    static constexpr uint32_t witness[] = {
        0x00000000u, 0x80000000u, // signed zeros
        0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu, 0x00800000u, // subnormals / normal boundary
        0x3f808000u, 0x3f818000u, 0xbf808000u, 0xbf818000u, // BF16 ties, both parities and signs
        0x7f7f8000u, 0xff7f8000u, // rounding at the finite / infinity boundary
        0x7f800000u, 0xff800000u, // infinities
        0x7fc00000u, 0xffc12345u, 0x7fa00001u, // quiet, payload and signaling NaNs
        0x3f800000u, 0xbf800000u, 0x4b123456u, 0xcb123456u
    };
    std::vector<float> x((size_t)ntok * ldx);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < ntok; ++t) {
        for (int c = 0; c < ldx; ++c) {
            float v = from_bits(0xdeadbeefu); // row-pitch poison: never read
            if (c < cols) {
                v = nd(rng) * ((rng() & 63) == 0 ? 20.0f : 1.0f);
                const size_t i = (size_t)t * cols + c;
                if (i % 251 == 0) v = from_bits(rng()); // raw exponent/significand coverage
                if (i < std::size(witness)) v = from_bits(witness[i]);
            }
            x[(size_t)t * ldx + c] = v;
        }
    }
    return x;
}

static void run_case(const std::string &name, int global_ntok, int first, int ntok, int ne, int xdiv, int cols, int ldx,
                     Dist dist, uint32_t seed) {
    if (first < 0 || ntok <= 0 || first + ntok > global_ntok || cols <= 0 || cols % 8 || ldx < cols)
        throw std::runtime_error("run_case: shape");
    std::mt19937 rng(seed);
    const std::vector<int32_t> all_ids = make_ids(global_ntok, ne, xdiv, dist, rng);
    const std::vector<float> all_x = make_x(global_ntok, ldx, cols, rng);
    const int32_t *ids = all_ids.data() + (size_t)first * xdiv;
    const float *x = all_x.data() + (size_t)first * ldx;
    const Groups g = group_reference(ids, ntok, ne, xdiv);
    check_inverse(g, name.c_str());
    const size_t n = (size_t)g.ntiles * 3 * TS * cols;
    Output expected(n, 0x1551u), actual(n, 0x2aa2u);
    Stats sb, sn;
    baseline(g, x, ldx, cols, expected, sb);
    split_once(g, x, ldx, cols, actual, sn);
    expected.guards(name.c_str(), "baseline");
    actual.guards(name.c_str(), "once");
    CHECK(sb.reads == (size_t)g.K * cols, "%s: baseline reads %zu", name.c_str(), sb.reads);
    CHECK(sb.splits == (size_t)g.ntiles * TS * cols, "%s: baseline splits %zu", name.c_str(), sb.splits);
    CHECK(sn.reads == (size_t)ntok * cols, "%s: once reads %zu", name.c_str(), sn.reads);
    CHECK(sn.splits == (size_t)ntok * cols, "%s: once splits %zu", name.c_str(), sn.splits);
    size_t bad_writes = 0;
    for (size_t i = 0; i < n; ++i) bad_writes += expected.writes[i] != 1 || actual.writes[i] != 1;
    CHECK(bad_writes == 0, "%s: %zu halfwords not written exactly once", name.c_str(), bad_writes);
    size_t diff = n, pad_bad = 0;
    for (size_t i = 0; i < n; ++i)
        if (expected.p()[i] != actual.p()[i]) { diff = i; break; }
    if (diff < n) {
        const size_t per = (size_t)TS * cols, tile = diff / (3 * per), rem = diff % (3 * per);
        CHECK(false, "%s: DIFF at tile %zu part %zu row %zu col %zu: baseline 0x%04x once 0x%04x", name.c_str(), tile,
              rem / per, (rem % per) / cols, rem % cols, expected.p()[diff], actual.p()[diff]);
    }
    for (int t = 0; t < g.ntiles; ++t)
        for (int r = g.tile_n[t]; r < TS; ++r)
            for (int p = 0; p < 3; ++p)
                for (int c = 0; c < cols; ++c) {
                    const uint16_t v = actual.p()[packed_index(t, p, r, c, cols)];
                    pad_bad += v != 0; // positive zero in every part, never poison or negative zero
                }
    CHECK(pad_bad == 0, "%s: %zu nonzero padded halfwords", name.c_str(), pad_bad);
    values_checked += n;
    ++cases_run;
    std::printf("  ok %-30s first %4d ntok %4d ne %3d routes %d cols %4d tiles %4d (%s)\n", name.c_str(), first,
                ntok, ne, xdiv, cols, g.ntiles, dist_name(dist));
}

template <class F> static bool throws(F f) {
    try { f(); } catch (const std::runtime_error &) { return true; }
    return false;
}
static void test_flag() {
    const char *name = "INK_MOE_SPLIT_ONCE";
    const char *old_text = std::getenv(name);
    const std::string old = old_text ? old_text : "";
    CHECK(unsetenv(name) == 0 && ink::live_env_flag(name, true), "flag unset default 1");
    CHECK(!ink::live_env_flag(name, false), "flag unset respects false argument");
    CHECK(setenv(name, "0", 1) == 0 && !ink::live_env_flag(name, true), "flag 0");
    CHECK(setenv(name, "1", 1) == 0 && ink::live_env_flag(name, false), "flag 1");
    for (const char *bad : {"", "2", "yes", "00", "-1", " 1"}) {
        CHECK(setenv(name, bad, 1) == 0, "set invalid flag '%s'", bad);
        CHECK(throws([&] { (void)ink::live_env_flag(name, true); }), "flag accepted invalid '%s'", bad);
    }
    CHECK(old_text ? setenv(name, old.c_str(), 1) == 0 : unsetenv(name) == 0, "restore flag environment");
}
} // namespace

int main() {
    try {
        test_flag();
        run_case("partial-one-token", 1, 0, 1, 8, 8, 24, 32, Dist::Dispersed, 1);
        run_case("partial-route-count-1", 3, 0, 3, 5, 1, 24, 24, Dist::Random, 2);
        run_case("partial-route-count-3", 5, 0, 5, 7, 3, 40, 48, Dist::Skewed, 3);
        run_case("identical-across-token", 37, 0, 37, 32, 8, 32, 40, Dist::Identical, 4);
        run_case("random-cols-not-16", 31, 0, 31, 17, 5, 24, 32, Dist::Random, 5);
        run_case("skewed", 127, 0, 127, 128, 8, 32, 32, Dist::Skewed, 6);
        run_case("dispersed", 129, 0, 129, 128, 8, 40, 48, Dist::Dispersed, 7);
        run_case("app47-seven-row-suffix", 3127, 3120, 7, 128, 8, 24, 32, Dist::Skewed, 8);
        run_case("app47-eight-row-suffix", 3127, 3119, 8, 128, 8, 24, 32, Dist::Skewed, 12);
        run_case("suffix14-first-chunk9", 14, 0, 9, 128, 8, 24, 32, Dist::Dispersed, 13);
        run_case("suffix14-second-chunk5", 14, 9, 5, 128, 8, 24, 32, Dist::Dispersed, 13);
        run_case("chunk-compact-tail", 37, 32, 5, 29, 8, 40, 40, Dist::Dispersed, 9);
        run_case("many-tiles-one-token-owner", 1, 0, 1, 32, 32, 8, 16, Dist::Dispersed, 10);
        run_case("large-route-map", 3127, 0, 3127, 128, 8, 24, 24, Dist::Random, 11);
        for (int i = 0; i < 80; ++i) {
            std::mt19937 rng(1000 + i);
            const int ne = 1 + (int)(rng() % 32), xdiv = 1 + (int)(rng() % std::min(8, ne));
            const int ntok = 1 + (int)(rng() % 80), cols = 8 * (1 + (int)(rng() % 9));
            const Dist dist = (Dist)(i % 4);
            run_case("stress-" + std::to_string(i), ntok, 0, ntok, ne, xdiv, cols, cols + (i % 2) * 8, dist,
                     2000 + i);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test_split_once: exception: %s\n", e.what());
        return 2;
    }
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "default FMA";
#endif
    std::printf("test_split_once (%s): %d cases, %llu packed halfwords, %s\n", mode, cases_run,
                (unsigned long long)values_checked, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
