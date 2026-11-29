// test_wide_moe: host-only checks of the compact wide NVFP4 expert chain (src/xmx_moe_wide.hpp, steps of 9-32 tokens).
// The plan comes from the functions the device planner runs (src/moe_wide_plan.hpp: plan_expert, plan_invalid,
// chunks_of, padded_of); the kernels' loops are mirrored on the host (as test_split_once) with a DPAS step model whose
// per-row arithmetic both arms share, so a difference can only come from an index, an order or a missed / extra write.
//  1. chunk functions: body_rows / chunks_of / padded_of against their definitions for 0-64 slots, padded_of(n) <=
//     8 n / 5 to 4,096; padded_bound / chunk_bound against an exact dynamic program over every count multiset of each
//     B = 1..32 (counts <= B, <= 128 experts, sum 8 B: every such multiset is a routing by Gale-Ryser), tight at
//     B 16 (204 rows, 128 chunks) and B 32 (409 rows, 144 chunks)
//  2. the plan, B = 1..32 x 9 routings x 4 seeds with 128 experts (random, identical, dispersed, skewed, hot, two hot,
//     worst padding, hot-16, invalid ids), 16 and 256 experts too: counts, chunk order / contiguity / rows, padded rows
//     disjoint and in bounds, inverse maps written once per slot, every (token, pick) recovered, guards and unwritten
//     entries intact; and exhaustively over every routing of tiny shapes (2 x 1 for B 1-17, 3 x 2 for B 1-10, 4 x 2 for
//     B 1-6, 5 x 1 for B 1-7, 3 x 3), with and without an invalid id
//  3. the arithmetic: the prompt path (16-slot tiles, register totals over segments, act, y scatter) against the wide
//     chain (both gathers, chunk bodies of 1/2/4/8 rows over padded P/Hp with exact BF16-zero tails, padded segment
//     sums, the folds, fold_out by spad, flat and segmented combine with missing-pick handling) on every word of P, H,
//     y and the combine: a small shape (segments of 2 steps; 128 experts) for B 1..32 and the real segment length
//     (16 steps: gate|up 16 + 16 + 8, down 16 + 2; 16 experts, hot counts up to 32)
// Build from inkling2 (and repeat with -DINK_NO_FMA):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//     tools/test_wide_moe.cpp -o /tmp/test_wide_moe && /tmp/test_wide_moe
#include "../src/moe_wide_plan.hpp"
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
using namespace ink;
constexpr int TS = 16;                 // the prompt path's tile (MOE_TS)
constexpr size_t GUARD = 32;
constexpr int32_t UNSET = 0x7EADBEEF, GUARD_V = 0x6B6B6B6B;
constexpr uint16_t P_POISON = 0x7FC1;  // a bf16 NaN in every unwritten P / Hp word
constexpr uint32_t S_POISON = 0x7FC0DEADu;
constexpr uint32_t Y_POISON[3] = {0xA5A5A5A5u, 0x5A5A5A5Au, 0x3C3C3C3Cu}; // prompt, gather, once
int fails = 0;
long plan_cases = 0, exh_cases = 0, arith_cases = 0;
uint64_t words = 0;

#define CHECK(c, ...) do { if (!(c)) { if (++fails <= 40) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// bfsplit.hpp
uint16_t bf_rn(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf_f(uint16_t b) { return std::bit_cast<float>((uint32_t)b << 16); }
void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}
uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
float from_bits(uint32_t u) { return std::bit_cast<float>(u); }
// formats.hpp mac(): the model's one product-accumulate (both arms use it at the same places)
float mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}
// xm::act (SituOp::act)
float act(float g, float u, float s, bool sc, float beta, float lb) {
    if (sc) { g = g * s; u = u * s; }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}

// ---- 1. chunk functions and bounds ----
int ref_body(int n) { int m = 1; while (m < n) m *= 2; return m; } // the smallest of 1, 2, 4, 8 holding n (1 <= n <= 8)
void test_functions() {
    int over = 0; // the rows a body reads past its chunk's last slot
    for (int n = 1; n <= 8; ++n) {
        CHECK(xw::body_rows(n) == ref_body(n), "body_rows(%d)", n);
        over = std::max(over, xw::body_rows(n) - n);
    }
    CHECK(over == 3, "body over-read %d rows", over);
    for (int c = 0; c <= 64; ++c) {
        int ch = 0, pd = 0;
        for (int r = c; r > 0; r -= xw::CH) { ++ch; pd += r >= xw::CH ? xw::CH : ref_body(r); }
        CHECK(xw::chunks_of(c) == ch, "chunks_of(%d) = %d, expected %d", c, xw::chunks_of(c), ch);
        CHECK(xw::padded_of(c) == pd, "padded_of(%d) = %d, expected %d", c, xw::padded_of(c), pd);
        CHECK(pd >= c && (c == 0 || pd - c < xw::CH), "padded_of(%d) range", c);
    }
    for (int n = 1; n <= 4096; ++n) CHECK(5 * xw::padded_of(n) <= 8 * n, "padded_of(%d) > 8n/5", n);
    CHECK(xw::padded_bound(0) == 0 && xw::chunk_bound(0, 128) == 0, "empty bounds");
}
// the largest sum of f(n) over count multisets with counts 1..cap, at most nmax experts, total K
int dp_max(int K, int cap, int nmax, int (*f)(int)) {
    std::vector<int> best(K + 1, -1), nxt;
    best[0] = 0;
    int m = -1;
    for (int j = 0; j < nmax; ++j) {
        nxt.assign(K + 1, -1);
        for (int k = 0; k <= K; ++k)
            if (best[k] >= 0)
                for (int n = 1; n <= cap && k + n <= K; ++n) nxt[k + n] = std::max(nxt[k + n], best[k] + f(n));
        best.swap(nxt);
        m = std::max(m, best[K]);
    }
    return m;
}
int f_pad(int n) { return xw::padded_of(n); }
int f_ch(int n) { return xw::chunks_of(n); }
void test_bounds() {
    for (int B = 1; B <= xw::TOK_MAX; ++B) {
        const int K = 8 * B, mp = dp_max(K, B, 128, f_pad), mc = dp_max(K, B, 128, f_ch);
        CHECK(mp >= K && mp <= xw::padded_bound(K), "B %d: max padded %d outside [K, bound %d]", B, mp, xw::padded_bound(K));
        CHECK(mc >= 8 && mc <= xw::chunk_bound(K, 128), "B %d: max chunks %d > bound %d", B, mc, xw::chunk_bound(K, 128));
        if (B == 16 || B == 32) {
            std::printf("bounds B=%d K=%d: worst padded rows %d (bound %d), worst chunks %d (bound %d)\n", B, K, mp, xw::padded_bound(K), mc,
                        xw::chunk_bound(K, 128));
            CHECK(mp == (B == 16 ? 204 : 409) && mp == xw::padded_bound(K), "B %d: padded bound not tight", B);
            CHECK(mc == (B == 16 ? 128 : 144) && mc == xw::chunk_bound(K, 128), "B %d: chunk bound not tight", B);
        }
    }
}

// ---- grouping (moe_group's output), the plan, its checks ----
struct Group {
    int K = 0, ne = 0, nvalid = 0;
    std::vector<int32_t> ecount, slots, tile_exp, tile_s0, tile_n;
};
Group group_ref(const std::vector<int32_t> &ids, int ne) {
    Group g;
    g.K = (int)ids.size(); g.ne = ne;
    g.ecount.assign(ne, 0);
    for (int e = 0; e < ne; ++e) {
        const int start = (int)g.slots.size();
        for (int s = 0; s < g.K; ++s) {
            if (ids[s] != e) continue;
            const int r = g.ecount[e]++;
            if (r % TS == 0) { g.tile_exp.push_back(e); g.tile_s0.push_back(start + r); g.tile_n.push_back(0); }
            ++g.tile_n.back();
            g.slots.push_back(s);
        }
    }
    g.nvalid = (int)g.slots.size();
    g.slots.resize(g.K, std::numeric_limits<int32_t>::min()); // past the grouped slots: never read
    return g;
}
struct GArr { // an int array with guard words on both sides, every entry UNSET until written
    std::vector<int32_t> v;
    size_t n = 0;
    explicit GArr(size_t n_ = 0) : v(2 * GUARD + n_, GUARD_V), n(n_) { std::fill(v.begin() + GUARD, v.begin() + GUARD + n, UNSET); }
    int32_t *p() { return v.data() + GUARD; }
    int32_t operator[](size_t i) const { return v.at(GUARD + i); }
    bool guards() const {
        for (size_t i = 0; i < GUARD; ++i)
            if (v[i] != GUARD_V || v[GUARD + n + i] != GUARD_V) return false;
        return true;
    }
};
struct HPlan {
    int K = 0, chb = 0;
    GArr count, cexp, cs0, cn, cp0, spad, spos;
    xw::Plan view() { return xw::Plan{count.p(), cexp.p(), cs0.p(), cn.p(), cp0.p(), spad.p(), spos.p()}; }
};
// xw::plan_wide on the host: lane e's three exclusive scans over the lower experts, plan_expert, plan_invalid per slot
HPlan plan_host(const std::vector<int32_t> &ids, int ne, const Group &g) {
    HPlan h;
    h.K = g.K; h.chb = xw::chunk_bound(g.K, ne);
    h.count = GArr(xw::C_N);
    h.cexp = GArr(h.chb); h.cs0 = GArr(h.chb); h.cn = GArr(h.chb); h.cp0 = GArr(h.chb);
    h.spad = GArr(g.K); h.spos = GArr(g.K);
    const xw::Plan w = h.view();
    for (int s = 0; s < g.K; ++s) xw::plan_invalid(w, ids.data(), s, ne);
    int start = 0, c0 = 0, p0 = 0;
    for (int e = 0; e < ne; ++e) {
        const int cnt = g.ecount[e];
        if (cnt > 0) xw::plan_expert(w, e, cnt, start, c0, p0, g.slots.data());
        start += cnt; c0 += xw::chunks_of(cnt); p0 += xw::padded_of(cnt);
    }
    w.count[xw::C_CHUNKS] = c0; w.count[xw::C_VALID] = start; w.count[xw::C_PADDED] = p0;
    return h;
}
struct PlanStats { int chunks = 0, padded = 0, unique = 0, m[9] = {0}; };
PlanStats check_plan(const std::vector<int32_t> &ids, int ne, int nu, const Group &g, const HPlan &h, const char *name) {
    PlanStats st;
    const int K = g.K, nch = h.count[xw::C_CHUNKS], nv = h.count[xw::C_VALID], npd = h.count[xw::C_PADDED];
    st.chunks = nch; st.padded = npd;
    CHECK(h.count.guards() && h.cexp.guards() && h.cs0.guards() && h.cn.guards() && h.cp0.guards() && h.spad.guards() && h.spos.guards(),
          "%s: guard word overwritten", name);
    int vexp = 0, vch = 0, vpd = 0, nvalid = 0;
    for (int e = 0; e < ne; ++e) {
        vexp += g.ecount[e] > 0; vch += xw::chunks_of(g.ecount[e]); vpd += xw::padded_of(g.ecount[e]);
    }
    for (int s = 0; s < K; ++s) nvalid += xw::id_valid(ids[s], ne);
    st.unique = vexp;
    CHECK(nch == vch && nv == nvalid && nv == g.nvalid && npd == vpd, "%s: counts %d/%d/%d, expected %d/%d/%d", name, nch, nv, npd, vch, nvalid, vpd);
    CHECK(nch <= h.chb && npd <= xw::padded_bound(K), "%s: %d chunks (bound %d), %d padded rows (bound %d)", name, nch, h.chb, npd,
          xw::padded_bound(K));
    for (int t = nch; t < h.chb; ++t)
        CHECK(h.cexp[t] == UNSET && h.cs0[t] == UNSET && h.cn[t] == UNSET && h.cp0[t] == UNSET, "%s: chunk %d past the count written", name, t);
    std::vector<int> seen(K, 0);
    int ps = 0, pp = 0;
    for (int t = 0; t < nch; ++t) {
        const int e = h.cexp[t], s0 = h.cs0[t], n = h.cn[t], p0 = h.cp0[t];
        if (e < 0 || e >= ne || n < 1 || n > xw::CH) { CHECK(false, "%s: chunk %d expert %d rows %d", name, t, e, n); continue; }
        const int m = xw::body_rows(n);
        ++st.m[m];
        CHECK(s0 == ps && p0 == pp, "%s: chunk %d starts (%d, %d), expected (%d, %d): not contiguous", name, t, s0, p0, ps, pp);
        CHECK(t == 0 || e >= h.cexp[t - 1], "%s: chunk %d expert %d after %d", name, t, e, t ? h.cexp[t - 1] : -1);
        const bool last = t == nch - 1 || h.cexp[t + 1] != e;
        CHECK(n == xw::CH || last, "%s: chunk %d of %d rows is not its expert's last", name, t, n);
        CHECK(p0 + m <= npd, "%s: chunk %d padded rows to %d past %d", name, t, p0 + m, npd);
        for (int r = 0; r < n; ++r) {
            const int s = g.slots.at((size_t)(s0 + r));
            if (s < 0 || s >= K) { CHECK(false, "%s: chunk %d row %d slot %d", name, t, r, s); continue; }
            ++seen[s];
            CHECK(ids[s] == e, "%s: slot %d (expert %d) in a chunk of expert %d", name, s, ids[s], e);
            CHECK(h.spad[s] == p0 + r && h.spos[s] == s0 + r, "%s: slot %d maps (%d, %d), expected (%d, %d)", name, s, h.spad[s], h.spos[s], p0 + r,
                  s0 + r);
        }
        ps = s0 + n; pp = p0 + m;
    }
    CHECK(ps == nv && pp == npd, "%s: chunks cover %d slots / %d rows, counts %d / %d", name, ps, pp, nv, npd);
    for (int e = 0; e < ne; ++e) { // each expert's chunks: chunks_of(cnt), together exactly its slots
        int c = 0, rows = 0;
        for (int t = 0; t < nch; ++t)
            if (h.cexp[t] == e) { ++c; rows += h.cn[t]; }
        CHECK(c == xw::chunks_of(g.ecount[e]) && rows == g.ecount[e], "%s: expert %d has %d chunks / %d rows for %d slots", name, e, c, rows, g.ecount[e]);
    }
    for (int s = 0; s < K; ++s) {
        if (xw::id_valid(ids[s], ne)) CHECK(seen[s] == 1, "%s: valid slot %d in %d chunk rows", name, s, seen[s]);
        else CHECK(seen[s] == 0 && h.spad[s] == -1 && h.spos[s] == -1, "%s: invalid slot %d (id %d) maps (%d, %d)", name, s, ids[s], h.spad[s], h.spos[s]);
    }
    // every (token, pick) recovered in pick order: spad -> its chunk row -> the slot itself
    const int ntok = K / nu;
    for (int t = 0; t < ntok; ++t)
        for (int k = 0; k < nu; ++k) {
            const int s = t * nu + k, p = h.spad[s];
            if (p < 0) continue;
            int hit = -1;
            for (int c = 0; c < nch; ++c)
                if (p >= h.cp0[c] && p < h.cp0[c] + h.cn[c]) hit = g.slots.at((size_t)(h.cs0[c] + (p - h.cp0[c])));
            CHECK(hit == s, "%s: token %d pick %d: padded row %d holds slot %d", name, t, k, p, hit);
        }
    return st;
}

// ---- routings ----
enum Route { R_RANDOM, R_IDENTICAL, R_DISPERSED, R_SKEWED, R_HOT, R_HOT2, R_WORSTPAD, R_HOT16, R_INVALID, R_N };
const char *const rname[R_N] = {"random", "identical", "dispersed", "skewed", "hot", "hot2", "worstpad", "hot16", "invalid"};
void pick_distinct(std::vector<int32_t> &ids, int t, int nu, int ne, std::mt19937 &rng, std::vector<int> fixed = {}) {
    std::vector<int> pool(ne);
    std::iota(pool.begin(), pool.end(), 0);
    int k = 0;
    for (int f : fixed) {
        ids[(size_t)t * nu + k++] = f;
        pool.erase(std::find(pool.begin(), pool.end(), f));
    }
    for (; k < nu; ++k) {
        const int j = (int)(rng() % pool.size());
        ids[(size_t)t * nu + k] = pool[j];
        pool.erase(pool.begin() + j);
    }
}
// counts realized token by token: each token takes the nu experts with the most slots left (ties: lowest id); for
// counts <= ntok summing to ntok nu this never runs short (Gale-Ryser, uniform token degree)
std::vector<int32_t> realize(std::vector<int> left, int ntok, int nu, int ne) {
    std::vector<int32_t> ids((size_t)ntok * nu);
    for (int t = 0; t < ntok; ++t) {
        std::vector<int> ord(ne);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return left[a] > left[b]; });
        for (int k = 0; k < nu; ++k) {
            if (left[ord[k]] <= 0) throw std::runtime_error("realize: counts not realizable");
            --left[ord[k]];
            ids[(size_t)t * nu + k] = ord[k];
        }
    }
    for (int v : left)
        if (v) throw std::runtime_error("realize: counts left over");
    for (auto &e : ids) e = (17 * e + 3) % ne; // spread the experts (17 is odd: a permutation for ne a power of two or coprime)
    return ids;
}
std::vector<int32_t> make_route(int kind, int ntok, int nu, int ne, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)ntok * nu);
    switch (kind) {
    case R_IDENTICAL: {
        std::vector<int32_t> one((size_t)nu);
        pick_distinct(one, 0, nu, ne, rng);
        for (int t = 0; t < ntok; ++t) std::copy(one.begin(), one.end(), ids.begin() + (size_t)t * nu);
        break;
    }
    case R_DISPERSED:
        for (int t = 0; t < ntok; ++t)
            for (int k = 0; k < nu; ++k) ids[(size_t)t * nu + k] = (t * 13 + k * (ne / nu)) % ne;
        break;
    case R_SKEWED: { // Zipf 1.2 over a fixed permutation of the experts
        std::vector<double> wv(ne);
        for (int e = 0; e < ne; ++e) wv[e] = 1.0 / std::pow(1.0 + (double)((53 * e) % ne), 1.2);
        std::discrete_distribution<int> pick(wv.begin(), wv.end());
        for (int t = 0; t < ntok; ++t) {
            std::vector<char> used(ne, 0);
            for (int k = 0; k < nu; ++k) {
                int e;
                do e = pick(rng); while (used[e]);
                used[e] = 1;
                ids[(size_t)t * nu + k] = e;
            }
        }
        break;
    }
    case R_HOT: // one expert in every token (count = B), the rest random
        for (int t = 0; t < ntok; ++t) pick_distinct(ids, t, nu, ne, rng, {7 % ne});
        break;
    case R_HOT2: // two experts in every token, a third in every other token
        for (int t = 0; t < ntok; ++t) {
            std::vector<int> f = {7 % ne, 50 % ne};
            if (t % 2 && nu > 2) f.push_back(99 % ne);
            pick_distinct(ids, t, nu, ne, rng, f);
        }
        break;
    case R_HOT16: { // every count a multiple of 8 plus 1 where possible (9, 17, 25: chunks of 8 + a 1-row remainder)
        std::vector<int> left(ne, 0);
        int rem = ntok * nu;
        for (int e = 0; e < ne && rem > 0; ++e) {
            int c = std::min({rem, ntok, ntok >= 9 ? 8 * ((ntok - 1) / 8) + 1 : ntok});
            left[e] = c; rem -= c;
        }
        if (rem > 0) throw std::runtime_error("hot16: too few experts");
        return realize(left, ntok, nu, ne);
    }
    case R_WORSTPAD: { // counts of 5 (8 padded rows each) and the remainder: the padded bound
        const int K = ntok * nu, c5 = std::min(5, ntok);
        std::vector<int> left(ne, 0);
        int rem = K;
        for (int e = 0; e < ne && rem > 0; ++e) { left[e] = std::min(c5, rem); rem -= left[e]; }
        if (rem > 0) throw std::runtime_error("worstpad: too few experts");
        return realize(left, ntok, nu, ne);
    }
    case R_INVALID: { // deterministic first/middle/all-invalid coverage at B >= 5; random sentinels on smaller shapes
        for (int t = 0; t < ntok; ++t) pick_distinct(ids, t, nu, ne, rng);
        if (ntok >= 5 && nu >= 5) {
            ids[0] = -1;                         // negative, first pick
            ids[(size_t)nu] = ne;                // high, first pick
            ids[(size_t)2 * nu + nu / 2] = -1;   // negative, middle pick
            ids[(size_t)3 * nu + nu / 2] = ne + 5; // high, middle pick
            for (int k = 0; k < nu; ++k) ids[(size_t)4 * nu + k] = k & 1 ? ne : -1; // all-invalid token
        } else {
            const int32_t bad[4] = {-1, ne, ne + 5, std::numeric_limits<int32_t>::min()};
            for (size_t s = 0; s < ids.size(); ++s)
                if (rng() % 12 == 0) ids[s] = bad[rng() % 4];
        }
        break;
    }
    default:
        for (int t = 0; t < ntok; ++t) pick_distinct(ids, t, nu, ne, rng);
    }
    return ids;
}

// ---- 2. the plan ----
void test_plans() {
    for (int ne : {128, 16, 256}) {
        const int nu = 8;
        for (int B = 1; B <= xw::TOK_MAX; ++B)
            for (int r = 0; r < R_N; ++r)
                for (int seed = 0; seed < (ne == 128 ? 4 : 1); ++seed) {
                    if (r == R_WORSTPAD && B * nu > ne * std::min(B, 5)) continue; // too few experts for counts of 5
                    std::mt19937 rng(1000u * (unsigned)B + 37u * (unsigned)r + (unsigned)seed + (unsigned)ne);
                    const std::vector<int32_t> ids = make_route(r, B, nu, ne, rng);
                    const Group g = group_ref(ids, ne);
                    const HPlan h = plan_host(ids, ne, g);
                    const std::string name = "ne" + std::to_string(ne) + " B" + std::to_string(B) + " " + rname[r] + " s" + std::to_string(seed);
                    const PlanStats st = check_plan(ids, ne, nu, g, h, name.c_str());
                    ++plan_cases;
                    if (ne == 128 && r == R_WORSTPAD && (B == 16 || B == 32))
                        CHECK(st.padded == xw::padded_bound(B * nu), "%s: worst padding %d != bound %d", name.c_str(), st.padded, xw::padded_bound(B * nu));
                    if (ne == 128 && (r == R_IDENTICAL || r == R_HOT) && B >= 9) { // the hot expert's chunks (9: 8 + 1, ..., 32: 4 x 8)
                        int hot = 0;
                        for (int c = 0; c < h.count[xw::C_CHUNKS]; ++c) hot = std::max(hot, h.cn[c]);
                        CHECK(hot == xw::CH, "%s: no full chunk", name.c_str());
                    }
                    if (ne == 128 && seed == 0 && (B == 16 || B == 32) && r <= R_WORSTPAD)
                        std::printf("plan ne=%d B=%d %-9s: %3d unique experts, %3d chunks (M1 %3d M2 %2d M4 %2d M8 %2d), %3d padded rows for %d slots "
                                    "(%.1f%% unused; 16-row tiles %zu: %.1f%% unused)\n",
                                    ne, B, rname[r], st.unique, st.chunks, st.m[1], st.m[2], st.m[4], st.m[8], st.padded, B * nu,
                                    100.0 * (st.padded - B * nu) / st.padded, g.tile_n.size(), 100.0 * (1.0 - (double)B * nu / (16.0 * g.tile_n.size())));
                }
    }
}
// every routing of ntok tokens x nu distinct picks among ne experts (+ the same with slot 0's id invalid)
void exhaustive(int ne, int nu, int bmax) {
    std::vector<std::vector<int32_t>> combos;
    for (int m = 0; m < (1 << ne); ++m) {
        if (__builtin_popcount((unsigned)m) != nu) continue;
        std::vector<int32_t> c;
        for (int e = 0; e < ne; ++e)
            if (m >> e & 1) c.push_back(e);
        combos.push_back(c);
    }
    for (int B = 1; B <= bmax; ++B) {
        std::vector<int> digit(B, 0);
        for (;;) {
            std::vector<int32_t> ids((size_t)B * nu);
            for (int t = 0; t < B; ++t) std::copy(combos[digit[t]].begin(), combos[digit[t]].end(), ids.begin() + (size_t)t * nu);
            for (int inv = 0; inv < 2; ++inv) {
                if (inv) ids[0] = -1;
                const Group g = group_ref(ids, ne);
                const HPlan h = plan_host(ids, ne, g);
                check_plan(ids, ne, nu, g, h, "exhaustive");
                ++exh_cases;
            }
            int d = 0;
            while (d < B && ++digit[d] == (int)combos.size()) digit[d++] = 0;
            if (d == B) break;
        }
    }
}

// ---- 3. the arithmetic ----
struct Shape { int E, NFF, SEGM, ne; const char *name; };
struct Model {
    Shape sh{};
    int ngu = 0, ndn = 0;
    std::vector<float> gu, dn, ges, des; // [ne][2 NFF][E], [ne][E][NFF] (exact bf16 values, as an NVFP4 value x scale), scales [ne]
};
int nseg_of(int cols, int segm) { return (cols / 16 + segm - 1) / segm; }
Model make_model(const Shape &sh, std::mt19937 &rng) {
    Model m;
    m.sh = sh; m.ngu = nseg_of(sh.E, sh.SEGM); m.ndn = nseg_of(sh.NFF, sh.SEGM);
    static const float kv[15] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    auto wv = [&]() { return kv[rng() % 15] * std::ldexp(1.0f, -(int)(rng() % 9) - 3); };
    m.gu.resize((size_t)sh.ne * 2 * sh.NFF * sh.E);
    m.dn.resize((size_t)sh.ne * sh.E * sh.NFF);
    for (auto &v : m.gu) v = wv();
    for (auto &v : m.dn) v = wv();
    m.ges.resize(sh.ne); m.des.resize(sh.ne);
    for (int e = 0; e < sh.ne; ++e) { m.ges[e] = 0.75f + 0.0625f * (float)(e % 9); m.des[e] = 0.5f + 0.125f * (float)(e % 7); }
    return m;
}
// one output of one row over steps [k0, k0 + ns): per segment c1 = 0, c23 = 0, three DPAS per step (parts 1, 2, 3)
// of 16 products in k order, then c1 + c23 (XProd2 / XSmall3::body / XFull)
float seg_sum(const uint16_t *a0, const uint16_t *a1, const uint16_t *a2, const float *wr, int k0, int ns) {
    float c1 = 0.0f, c23 = 0.0f;
    for (int k = k0; k < k0 + ns; ++k)
        for (int part = 0; part < 3; ++part) {
            const uint16_t *a = (part == 0 ? a0 : part == 1 ? a1 : a2) + 16 * k;
            float c = part == 0 ? c1 : c23;
            for (int kk = 0; kk < 16; ++kk) c = mac(c, bf_f(a[kk]), wr[16 * k + kk]);
            (part == 0 ? c1 : c23) = c;
        }
    return c1 + c23;
}
constexpr float BETA = 4.0f, LBETA = 25.0f; // the model's SITU metadata (activation.situ_beta / situ_linear_beta)

struct PromptOut { std::vector<uint16_t> H; std::vector<float> Y; }; // H [K][3][NFF] by slot, Y [K][E]
// the prompt path: 16-slot tiles, totals over the segments in registers, act + split3, y[slot][row]
PromptOut run_prompt(const Model &m, const Group &g, const std::vector<float> &x, int nu) {
    const int E = m.sh.E, NFF = m.sh.NFF, SG = m.sh.SEGM, K = g.K, ge = E / 16, gd = NFF / 16;
    const int ntok = K / nu;
    std::vector<uint16_t> xs((size_t)ntok * 3 * E);
    for (int t = 0; t < ntok; ++t)
        for (int c = 0; c < E; ++c) {
            uint16_t a, b, d;
            split3(x[(size_t)t * E + c], a, b, d);
            xs[((size_t)t * 3 + 0) * E + c] = a; xs[((size_t)t * 3 + 1) * E + c] = b; xs[((size_t)t * 3 + 2) * E + c] = d;
        }
    PromptOut o;
    o.H.assign((size_t)K * 3 * NFF, P_POISON);
    o.Y.assign((size_t)K * E, from_bits(Y_POISON[0]));
    for (size_t t = 0; t < g.tile_n.size(); ++t) {
        const int e = g.tile_exp[t];
        for (int r = 0; r < g.tile_n[t]; ++r) {
            const int s = g.slots.at((size_t)(g.tile_s0[t] + r)), tok = s / nu;
            const uint16_t *a = &xs[(size_t)tok * 3 * E];
            for (int j = 0; j < NFF; ++j) {
                const float *wg = &m.gu[((size_t)e * 2 * NFF + j) * E], *wu = &m.gu[((size_t)e * 2 * NFF + NFF + j) * E];
                float tg = 0.0f, tu = 0.0f;
                for (int k0 = 0; k0 < ge; k0 += SG) {
                    const int ns = std::min(SG, ge - k0);
                    tg = tg + seg_sum(a, a + E, a + 2 * E, wg, k0, ns);
                    tu = tu + seg_sum(a, a + E, a + 2 * E, wu, k0, ns);
                }
                uint16_t p0, p1, p2;
                split3(act(tg, tu, m.ges[e], true, BETA, LBETA), p0, p1, p2);
                uint16_t *h = &o.H[(size_t)s * 3 * NFF];
                h[j] = p0; h[NFF + j] = p1; h[2 * NFF + j] = p2;
            }
        }
        for (int r = 0; r < g.tile_n[t]; ++r) {
            const int s = g.slots.at((size_t)(g.tile_s0[t] + r));
            const uint16_t *a = &o.H[(size_t)s * 3 * NFF];
            for (int c = 0; c < E; ++c) {
                const float *wd = &m.dn[((size_t)e * E + c) * NFF];
                float tot = 0.0f;
                for (int k0 = 0; k0 < gd; k0 += SG) tot = tot + seg_sum(a, a + NFF, a + 2 * NFF, wd, k0, std::min(SG, gd - k0));
                o.Y[(size_t)s * E + c] = tot;
            }
        }
    }
    return o;
}
// a buffer with a write count per word (writes into it are checked: in bounds, once per phase)
template <class T> struct Tracked {
    std::vector<T> v;
    std::vector<uint8_t> w;
    Tracked(size_t n, T fill) : v(n, fill), w(n, 0) {}
    void put(size_t i, T x, const char *what) {
        if (i >= v.size()) throw std::runtime_error(std::string("out-of-bounds store: ") + what);
        if (w[i]++) { CHECK(false, "duplicate store %s at %zu", what, i); }
        v[i] = x;
    }
    T get_written(size_t i, const char *what) const {
        if (i >= v.size()) throw std::runtime_error(std::string("out-of-bounds load: ") + what);
        CHECK(w[i] == 1, "%s word %zu read with %d stores", what, i, (int)w[i]);
        return v[i];
    }
    void clear_marks() { std::fill(w.begin(), w.end(), 0); }
};
struct WideOut { std::vector<uint16_t> P; std::vector<uint16_t> Hp; std::vector<float> S, Y; int prs = 0; size_t rows = 0; };
// the wide chain: gather (0 per sorted position, 1 split once), gate|up bodies, fold_act, down bodies, fold_out
WideOut run_wide(const Model &m, const Group &g, HPlan &h, const std::vector<int32_t> &ids, const std::vector<float> &x, int nu, int gather) {
    const int E = m.sh.E, NFF = m.sh.NFF, SG = m.sh.SEGM, K = g.K, ge = E / 16, gd = NFF / 16, ntok = K / nu;
    const int nch = h.count[xw::C_CHUNKS], nv = h.count[xw::C_VALID], npd = h.count[xw::C_PADDED], prs = xw::padded_bound(K);
    const size_t rows = (size_t)prs, pp = rows * E, hpp = rows * NFF;
    (void)ids;
    Tracked<uint16_t> P(3 * pp, P_POISON);
    auto store8 = [&](size_t p, int tok, const char *what) {
        for (int c = 0; c < E; ++c) {
            uint16_t a, b, d;
            split3(x[(size_t)tok * E + c], a, b, d);
            P.put(p * E + c, a, what); P.put(pp + p * E + c, b, what); P.put(2 * pp + p * E + c, d, what);
        }
    };
    auto zero8 = [&](size_t p, const char *what) {
        for (int c = 0; c < E; ++c) {
            P.put(p * E + c, 0, what); P.put(pp + p * E + c, 0, what); P.put(2 * pp + p * E + c, 0, what);
        }
    };
    if (gather == 0) { // split_gather_wide: valid sorted rows plus chunks s, s+K, ... for zero tails
        for (int s = 0; s < K; ++s) {
            if (s < nv) {
                const int slot = g.slots.at((size_t)s);
                if (slot < 0 || slot >= K || h.spad[slot] < 0) { CHECK(false, "gather: sorted %d slot %d", s, slot); continue; }
                store8((size_t)h.spad[slot], slot / nu, "P (gather)");
            }
            for (int t = s; t < nch; t += K)
                for (int r = h.cn[t]; r < xw::body_rows(h.cn[t]); ++r) zero8((size_t)(h.cp0[t] + r), "P pad (gather)");
        }
    } else { // split_once_wide: valid token picks plus chunks t, t+ntok, ... for zero tails
        for (int t = 0; t < ntok; ++t) {
            for (int k = 0; k < nu; ++k) {
                const int p = h.spad[(size_t)t * nu + k];
                if (p < 0) continue;
                store8((size_t)p, t, "P (once)");
            }
            for (int ch = t; ch < nch; ch += ntok)
                for (int r = h.cn[ch]; r < xw::body_rows(h.cn[ch]); ++r) zero8((size_t)(h.cp0[ch] + r), "P pad (once)");
        }
    }
    for (size_t p = 0; p < rows; ++p) // every planned padded row written once; capacity slack retains poison
        for (int c = 0; c < E; ++c)
            for (int part = 0; part < 3; ++part) {
                const size_t i = part * pp + p * E + c;
                CHECK(P.w[i] == ((int)p < npd ? 1 : 0), "P word (part %d, row %zu, col %d) stores %d", part, p, c, (int)P.w[i]);
                if ((int)p >= npd) CHECK(P.v[i] == P_POISON, "P slack word overwritten");
            }
    for (int t = 0; t < nch; ++t)
        for (int r = h.cn[t]; r < xw::body_rows(h.cn[t]); ++r)
            for (int part = 0; part < 3; ++part)
                for (int c = 0; c < E; ++c)
                    CHECK(P.get_written(part * pp + (size_t)(h.cp0[t] + r) * E + c, "P pad") == 0, "P pad is not BF16 zero");

    const size_t ns_gu = (size_t)m.ngu * prs * 2 * NFF, ns_dn = (size_t)m.ndn * prs * E;
    Tracked<float> S(std::max(ns_gu, ns_dn), from_bits(S_POISON));
    std::vector<uint16_t> arow(3 * (size_t)E);
    // gate|up: chunk t's body<M> reads only its padded rows, including explicit zero tail rows
    for (int t = 0; t < nch; ++t) {
        const int e = h.cexp[t], cnt = h.cn[t], M = xw::body_rows(cnt), p0 = h.cp0[t];
        for (int r = 0; r < M; ++r) {
            for (int part = 0; part < 3; ++part)
                for (int c = 0; c < E; ++c) arow[(size_t)part * E + c] = P.get_written(part * pp + (size_t)(p0 + r) * E + c, "P (body)");
            for (int k0 = 0, seg = 0; k0 < ge; k0 += SG, ++seg)
                for (int j = 0; j < 2 * NFF; ++j) {
                    const float v = seg_sum(arow.data(), arow.data() + E, arow.data() + 2 * E, &m.gu[((size_t)e * 2 * NFF + j) * E], k0, std::min(SG, ge - k0));
                    if (p0 + r >= prs) throw std::runtime_error("gate|up: padded row past prs");
                    S.put(((size_t)seg * prs + p0 + r) * 2 * NFF + j, v, "S (gate|up)");
                }
        }
    }
    // fold_act_wide: valid rows and rounded zero tails are both padded-row addressed
    Tracked<uint16_t> Hp(3 * hpp, P_POISON);
    for (int t = 0; t < nch; ++t) {
        const int e = h.cexp[t], cnt = h.cn[t], M = xw::body_rows(cnt), p0 = h.cp0[t];
        for (int r = 0; r < cnt; ++r)
            for (int i = 0; i < NFF; ++i) {
                float tg = 0.0f, tu = 0.0f;
                for (int s = 0; s < m.ngu; ++s) {
                    tg = tg + S.get_written(((size_t)s * prs + p0 + r) * 2 * NFF + i, "S (fold gate)");
                    tu = tu + S.get_written(((size_t)s * prs + p0 + r) * 2 * NFF + NFF + i, "S (fold up)");
                }
                uint16_t a, b, d;
                split3(act(tg, tu, m.ges[e], true, BETA, LBETA), a, b, d);
                Hp.put((size_t)(p0 + r) * NFF + i, a, "Hp"); Hp.put(hpp + (size_t)(p0 + r) * NFF + i, b, "Hp");
                Hp.put(2 * hpp + (size_t)(p0 + r) * NFF + i, d, "Hp");
            }
        for (int r = cnt; r < M; ++r)
            for (int i = 0; i < NFF; ++i) {
                Hp.put((size_t)(p0 + r) * NFF + i, 0, "Hp pad"); Hp.put(hpp + (size_t)(p0 + r) * NFF + i, 0, "Hp pad");
                Hp.put(2 * hpp + (size_t)(p0 + r) * NFF + i, 0, "Hp pad");
            }
    }
    for (size_t p = 0; p < rows; ++p)
        for (int i = 0; i < NFF; ++i)
            for (int part = 0; part < 3; ++part) {
                const size_t j = part * hpp + p * NFF + i;
                CHECK(Hp.w[j] == ((int)p < npd ? 1 : 0), "Hp word (part %d, row %zu, col %d) stores %d", part, p, i, (int)Hp.w[j]);
                if ((int)p >= npd) CHECK(Hp.v[j] == P_POISON, "Hp slack word overwritten");
            }
    for (int t = 0; t < nch; ++t)
        for (int r = h.cn[t]; r < xw::body_rows(h.cn[t]); ++r)
            for (int part = 0; part < 3; ++part)
                for (int i = 0; i < NFF; ++i)
                    CHECK(Hp.get_written(part * hpp + (size_t)(h.cp0[t] + r) * NFF + i, "Hp pad") == 0, "Hp pad is not BF16 zero");

    // down: the same S (the gate|up sums are dead), chunk bodies over padded Hp rows
    S.clear_marks();
    std::vector<uint16_t> hrow(3 * (size_t)NFF);
    for (int t = 0; t < nch; ++t) {
        const int e = h.cexp[t], M = xw::body_rows(h.cn[t]), p0 = h.cp0[t];
        for (int r = 0; r < M; ++r) {
            for (int part = 0; part < 3; ++part)
                for (int i = 0; i < NFF; ++i) hrow[(size_t)part * NFF + i] = Hp.get_written(part * hpp + (size_t)(p0 + r) * NFF + i, "Hp (body)");
            for (int k0 = 0, seg = 0; k0 < gd; k0 += SG, ++seg)
                for (int c = 0; c < E; ++c) {
                    const float v = seg_sum(hrow.data(), hrow.data() + NFF, hrow.data() + 2 * NFF, &m.dn[((size_t)e * E + c) * NFF], k0, std::min(SG, gd - k0));
                    S.put(((size_t)seg * prs + p0 + r) * E + c, v, "S (down)");
                }
        }
    }
    // fold_out_wide: y[s] for slots with a row; invalid slots retain this arm's own poison
    WideOut o;
    o.Y.assign((size_t)K * E, from_bits(Y_POISON[gather + 1]));
    for (int s = 0; s < K; ++s) {
        const int p = h.spad[s];
        if (p < 0) continue;
        for (int c = 0; c < E; ++c) {
            float tot = 0.0f;
            for (int gg = 0; gg < m.ndn; ++gg) tot = tot + S.get_written(((size_t)gg * prs + p) * E + c, "S (fold_out)");
            o.Y[(size_t)s * E + c] = tot;
        }
    }
    o.P = std::move(P.v); o.Hp = std::move(Hp.v); o.S = std::move(S.v); o.prs = prs; o.rows = rows;
    return o;
}
// fz::combine's arithmetic (flat y) and combine_seg_wide's (segments at padded rows)
float combine_flat(const std::vector<float> &y, const float *es, const int32_t *ids, const float *w, int nu, int ne, int n, int t, int c) {
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        const int s = t * nu + k;
        if (!xw::id_valid(ids[s], ne)) continue; // missing pick: no y, scale or routing-weight read
        float v = y[(size_t)s * n + c];
        if (es) v = v * es[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}
float combine_seg_wide(const std::vector<float> &ys, const int32_t *spad, int nseg, int prs, const float *es, const int32_t *ids, const float *w, int nu,
                       int ne, int n, int t, int c) {
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        const int s = t * nu + k, p = spad[s];
        if (p < 0 || !xw::id_valid(ids[s], ne)) continue;
        float v = 0.0f;
        for (int g = 0; g < nseg; ++g) v = v + ys.at(((size_t)g * prs + p) * n + c);
        if (es) v = v * es[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}
uint64_t mix(uint64_t h, uint32_t v) { h ^= v; h *= 0xFF51AFD7ED558CCDull; return h ^ (h >> 33); }
uint64_t digest_all = 0x9E3779B97F4A7C15ull;

void arith_case(const Model &m, int B, int route, unsigned seed) {
    const int nu = 8, ne = m.sh.ne, E = m.sh.E, NFF = m.sh.NFF, K = B * nu;
    std::mt19937 rng(seed);
    const std::vector<int32_t> ids = make_route(route, B, nu, ne, rng);
    std::vector<float> x((size_t)B * E);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        float v = nd(rng) * ((rng() & 31) == 0 ? 24.0f : 1.0f);
        if (i % 97 == 5) v = -0.0f;
        else if (i % 101 == 7) v = std::ldexp(1.0f, -133); // a denormal: parts 2 and 3 zero
        x[i] = v;
    }
    const Group g = group_ref(ids, ne);
    HPlan h = plan_host(ids, ne, g);
    const std::string name = std::string(m.sh.name) + " B" + std::to_string(B) + " " + rname[route];
    check_plan(ids, ne, nu, g, h, name.c_str());
    const PromptOut ref = run_prompt(m, g, x, nu);
    const WideOut w0 = run_wide(m, g, h, ids, x, nu, 0), w1 = run_wide(m, g, h, ids, x, nu, 1);
    long dP = 0, dH = 0, dY = 0, dC = 0;
    for (size_t i = 0; i < w0.P.size(); ++i) dP += w0.P[i] != w1.P[i];
    words += w0.P.size();
    for (int s = 0; s < K; ++s) {
        const int sp = h.spad[s];
        for (int c = 0; c < E; ++c) {
            const uint32_t a = bits(ref.Y[(size_t)s * E + c]);
            for (int arm = 0; arm < 2; ++arm) {
                const WideOut *w = arm == 0 ? &w0 : &w1;
                const uint32_t b = bits(w->Y[(size_t)s * E + c]);
                if (sp < 0) {
                    CHECK(a == Y_POISON[0], "%s: prompt invalid slot %d row written", name.c_str(), s);
                    CHECK(b == Y_POISON[arm + 1], "%s: wide arm %d invalid slot %d row differs from its own poison", name.c_str(), arm, s);
                } else dY += a != b;
            }
            digest_all = mix(digest_all, a);
        }
        words += 2 * (size_t)E;
        if (sp < 0) continue;
        for (int part = 0; part < 3; ++part)
            for (int i = 0; i < NFF; ++i)
                for (const WideOut *w : {&w0, &w1}) dH += ref.H[((size_t)s * 3 + part) * NFF + i] != w->Hp[part * w->rows * NFF + (size_t)sp * NFF + i];
        words += 6 * (size_t)NFF;
    }
    { // flat and segmented combine on both arms, including missing picks and every all-invalid output word
        std::vector<float> wts(K);
        for (auto &v : wts) v = 0.03125f + (float)(rng() % 1000) * 0.0009765625f;
        for (int t = 0; t < B; ++t)
            for (int c = 0; c < E; ++c) {
                const float a = combine_flat(ref.Y, m.des.data(), ids.data(), wts.data(), nu, ne, E, t, c);
                const float f0 = combine_flat(w0.Y, m.des.data(), ids.data(), wts.data(), nu, ne, E, t, c);
                const float f1 = combine_flat(w1.Y, m.des.data(), ids.data(), wts.data(), nu, ne, E, t, c);
                const float s0 = combine_seg_wide(w0.S, h.spad.p(), m.ndn, w0.prs, m.des.data(), ids.data(), wts.data(), nu, ne, E, t, c);
                const float s1 = combine_seg_wide(w1.S, h.spad.p(), m.ndn, w1.prs, m.des.data(), ids.data(), wts.data(), nu, ne, E, t, c);
                dC += (bits(a) != bits(f0)) + (bits(a) != bits(f1)) + (bits(a) != bits(s0)) + (bits(a) != bits(s1));
                if (route == R_INVALID && B >= 5 && t == 4) CHECK(bits(a) == 0, "%s: all-invalid token combine is not +0", name.c_str());
            }
        words += 4 * (size_t)B * E;
    }
    CHECK(dP == 0 && dH == 0 && dY == 0 && dC == 0, "%s: differing words P %ld H %ld y %ld combine %ld", name.c_str(), dP, dH, dY, dC);
    ++arith_cases;
}
} // namespace

int main() {
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA (rounded product, then the addition)";
#else
    const char *mode = "FMA (one rounding per term)";
#endif
    try {
        test_functions();
        test_bounds();
        test_plans();
        exhaustive(2, 1, 17);
        exhaustive(3, 2, 10);
        exhaustive(4, 2, 6);
        exhaustive(5, 1, 7);
        exhaustive(3, 3, 12);
        std::printf("plan: %ld routings (B 1-32), %ld exhaustive tiny routings, %d failures so far\n", plan_cases, exh_cases, fails);
        std::mt19937 rng(77);
        const Model ms = make_model(Shape{80, 48, 2, 128, "small"}, rng);   // gate|up 5 steps (2 + 2 + 1), down 3 (2 + 1)
        for (int B : {1, 2, 5, 8, 9, 15, 16, 17, 24, 31, 32})
            for (int r : {(int)R_RANDOM, (int)R_IDENTICAL, (int)R_SKEWED, (int)R_HOT, (int)R_HOT16, (int)R_WORSTPAD, (int)R_INVALID})
                arith_case(ms, B, r, 5000u + 31u * (unsigned)B + (unsigned)r);
        const Model mr = make_model(Shape{640, 288, 16, 16, "real-seg"}, rng); // gate|up 40 steps (16 + 16 + 8), down 18 (16 + 2)
        arith_case(mr, 9, R_HOT, 9001);
        arith_case(mr, 17, R_RANDOM, 9002);
        arith_case(mr, 32, R_IDENTICAL, 9003);
        std::printf("arithmetic: %ld cases, %llu words compared (P, H, y, combine), y digest %016llx\n", arith_cases, (unsigned long long)words,
                    (unsigned long long)digest_all);
    } catch (const std::exception &e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++fails;
    }
    std::printf("test_wide_moe [%s]: %s (%d failures)\n", mode, fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
