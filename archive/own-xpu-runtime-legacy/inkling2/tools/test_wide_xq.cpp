// test_wide_xq: host-only ASan/UBSan checks of src/xmx_q_wide.hpp's plan, scratch, padding and XQ arithmetic model.
// The DPAS body model is shared by the prompt/wide arms; differences therefore expose indexing, omitted writes, sum
// selection, fold order or bounds bugs. XQ's scale/min operations are explicit std::fma in both builds because xmx_q.hpp
// uses sycl::fma unconditionally (including INK_NO_FMA production builds).
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined
//     -fno-sanitize-recover=all -fno-omit-frame-pointer tools/test_wide_xq.cpp -o /tmp/test_wide_xq
//   /tmp/test_wide_xq                    # repeat both commands with -DINK_NO_FMA
#define INK_XQ_WIDE_HOST_ONLY
#include "../src/xmx_q_wide.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace ink;
constexpr int TS = 16, GUARD = 32;
constexpr int32_t UNSET = 0x7EADBEEF, GV = 0x6B6B6B6B;
constexpr uint16_t NAN16 = 0x7FC1;
constexpr uint32_t YPOISON[3] = {0xA5A5A5A5u, 0x5A5A5A5Au, 0x3C3C3C3Cu};
int fails = 0, plan_cases = 0, arith_cases = 0;
uint64_t compared = 0, digest_all = 0x9E3779B97F4A7C15ull;
#define CHECK(c, ...) do { if (!(c)) { if (++fails <= 40) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)
uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
float from_bits(uint32_t u) { return std::bit_cast<float>(u); }
uint16_t bf_rn(float f) {
    const uint32_t u = bits(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf_f(uint16_t b) { return from_bits((uint32_t)b << 16); }
void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x); const float r = x - bf_f(a); b = bf_rn(r); c = bf_rn(r - bf_f(b));
}
void mix(uint32_t v) { digest_all ^= v; digest_all *= 0xFF51AFD7ED558CCDull; digest_all ^= digest_all >> 33; }
float nsum32(const float *v) { // bfsplit.hpp: input-order Neumaier sum
    float sm = 0.0f, cm = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float t = sm + v[i];
        cm += std::fabs(sm) >= std::fabs(v[i]) ? (sm - t) + v[i] : (v[i] - t) + sm;
        sm = t;
    }
    return sm + cm;
}
float act(float g, float u, float s, bool scaled) {
    if (scaled) { g = g * s; u = u * s; }
    const float a = (std::tanh(g * (1.0f / 4.0f)) * 4.0f) * (1.0f / (1.0f + std::exp(-g)));
    u = std::tanh(u * (1.0f / 25.0f)) * 25.0f;
    return a * u;
}

// ---- routes, production grouping, and the exact planner functions used on device ----
enum Route { R_RANDOM, R_SKEWED, R_HOT, R_IDENTICAL, R_WORSTPAD, R_DISPERSED, R_INVALID, R_N };
const char *const rname[R_N] = {"random", "skewed", "hot", "identical", "worstpad", "dispersed", "invalid"};
void pick_distinct(std::vector<int32_t> &ids, int t, int nu, int ne, std::mt19937 &rng, std::vector<int> fixed = {}) {
    std::vector<int> pool(ne); std::iota(pool.begin(), pool.end(), 0);
    int k = 0;
    for (int e : fixed) { ids[(size_t)t * nu + k++] = e; pool.erase(std::find(pool.begin(), pool.end(), e)); }
    for (; k < nu; ++k) {
        const int j = (int)(rng() % pool.size()); ids[(size_t)t * nu + k] = pool[j]; pool.erase(pool.begin() + j);
    }
}
std::vector<int32_t> realize(std::vector<int> left, int B, int nu, int ne) {
    std::vector<int32_t> ids((size_t)B * nu);
    for (int t = 0; t < B; ++t) {
        std::vector<int> ord(ne); std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return left[a] > left[b]; });
        for (int k = 0; k < nu; ++k) {
            if (left[ord[k]] <= 0) throw std::runtime_error("unrealizable route");
            ids[(size_t)t * nu + k] = (17 * ord[k] + 3) % ne; --left[ord[k]];
        }
    }
    return ids;
}
std::vector<int32_t> make_route(int kind, int B, int nu, int ne, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)B * nu);
    switch (kind) {
    case R_SKEWED: {
        std::vector<double> wt(ne);
        for (int e = 0; e < ne; ++e) wt[e] = 1.0 / std::pow(1.0 + (double)((53 * e) % ne), 1.2);
        for (int t = 0; t < B; ++t) {
            std::vector<double> left = wt;
            for (int k = 0; k < nu; ++k) {
                std::discrete_distribution<int> pick(left.begin(), left.end());
                const int e = pick(rng); ids[(size_t)t * nu + k] = e; left[e] = 0.0;
            }
        }
        return ids;
    }
    case R_HOT: for (int t = 0; t < B; ++t) pick_distinct(ids, t, nu, ne, rng, {7 % ne}); return ids;
    case R_IDENTICAL: {
        std::vector<int32_t> one(nu); pick_distinct(one, 0, nu, ne, rng);
        for (int t = 0; t < B; ++t) std::copy(one.begin(), one.end(), ids.begin() + (size_t)t * nu);
        return ids;
    }
    case R_WORSTPAD: {
        std::vector<int> left(ne, 0); int rem = B * nu;
        for (int e = 0; e < ne && rem; ++e) { left[e] = std::min({5, B, rem}); rem -= left[e]; }
        if (rem) throw std::runtime_error("worstpad shape");
        return realize(left, B, nu, ne);
    }
    case R_DISPERSED:
        for (int t = 0; t < B; ++t) for (int k = 0; k < nu; ++k) ids[(size_t)t * nu + k] = (t * 13 + k * (ne / nu)) % ne;
        return ids;
    case R_INVALID:
        for (int t = 0; t < B; ++t) pick_distinct(ids, t, nu, ne, rng);
        ids[0] = -1; ids[nu] = ne; ids[(size_t)2 * nu + nu / 2] = -1; ids[(size_t)3 * nu + nu / 2] = ne + 5;
        for (int k = 0; k < nu; ++k) ids[(size_t)4 * nu + k] = k & 1 ? ne : -1;
        return ids;
    default: for (int t = 0; t < B; ++t) pick_distinct(ids, t, nu, ne, rng); return ids;
    }
}
struct Group {
    int K = 0, ne = 0, nv = 0;
    std::vector<int32_t> cnt, slots, te, ts0, tn;
};
Group group_ref(const std::vector<int32_t> &ids, int ne) {
    Group g; g.K = (int)ids.size(); g.ne = ne; g.cnt.assign(ne, 0);
    for (int e = 0; e < ne; ++e) {
        const int start = (int)g.slots.size();
        for (int s = 0; s < g.K; ++s) if (ids[s] == e) {
            const int r = g.cnt[e]++;
            if (r % TS == 0) { g.te.push_back(e); g.ts0.push_back(start + r); g.tn.push_back(0); }
            ++g.tn.back(); g.slots.push_back(s);
        }
    }
    g.nv = (int)g.slots.size(); g.slots.resize(g.K, std::numeric_limits<int32_t>::min());
    return g;
}
struct HPlan {
    int K = 0, cb = 0;
    std::array<int32_t, xw::C_N> count{};
    std::vector<int32_t> ce, cs0, cn, cp0, spad, spos;
    xw::Plan view() { return {count.data(), ce.data(), cs0.data(), cn.data(), cp0.data(), spad.data(), spos.data()}; }
};
HPlan plan_host(const std::vector<int32_t> &ids, int ne, const Group &g) {
    HPlan h; h.K = g.K; h.cb = xw::chunk_bound(g.K, ne);
    h.ce.assign(h.cb, UNSET); h.cs0.assign(h.cb, UNSET); h.cn.assign(h.cb, UNSET); h.cp0.assign(h.cb, UNSET);
    h.spad.assign(g.K, UNSET); h.spos.assign(g.K, UNSET);
    xw::Plan w = h.view();
    for (int s = 0; s < g.K; ++s) xw::plan_invalid(w, ids.data(), s, ne);
    int start = 0, c0 = 0, p0 = 0;
    for (int e = 0; e < ne; ++e) {
        if (g.cnt[e]) xw::plan_expert(w, e, g.cnt[e], start, c0, p0, g.slots.data());
        start += g.cnt[e]; c0 += xw::chunks_of(g.cnt[e]); p0 += xw::padded_of(g.cnt[e]);
    }
    h.count[xw::C_CHUNKS] = c0; h.count[xw::C_VALID] = start; h.count[xw::C_PADDED] = p0;
    return h;
}
void check_plan(const std::vector<int32_t> &ids, int ne, int nu, const Group &g, const HPlan &h) {
    const int K = g.K, nc = h.count[xw::C_CHUNKS], np = h.count[xw::C_PADDED];
    CHECK(nc <= h.cb && np <= xw::padded_bound(K) && h.count[xw::C_VALID] == g.nv, "plan counts/bounds");
    std::vector<int> seen(K, 0); int ps = 0, pp = 0;
    for (int c = 0; c < nc; ++c) {
        const int n = h.cn[c], m = xw::body_rows(n), p0 = h.cp0[c];
        CHECK(h.cs0[c] == ps && p0 == pp && n >= 1 && n <= 8 && p0 + m <= np, "chunk %d contiguity/rows", c);
        for (int r = 0; r < n; ++r) {
            const int s = g.slots.at((size_t)h.cs0[c] + r); ++seen.at(s);
            CHECK(ids[s] == h.ce[c] && h.spad[s] == p0 + r && h.spos[s] == h.cs0[c] + r, "slot/chunk inverse map");
        }
        ps += n; pp += m;
    }
    CHECK(ps == g.nv && pp == np, "plan coverage");
    for (int s = 0; s < K; ++s) {
        const bool valid = xw::id_valid(ids[s], ne);
        CHECK(seen[s] == (valid ? 1 : 0), "slot %d occurrences %d", s, seen[s]);
        if (!valid) CHECK(h.spad[s] == -1 && h.spos[s] == -1, "invalid slot map");
    }
    for (int c = nc; c < h.cb; ++c) CHECK(h.ce[c] == UNSET && h.cs0[c] == UNSET && h.cn[c] == UNSET && h.cp0[c] == UNSET, "unused plan write");
    for (int t = 0; t < K / nu; ++t) for (int k = 0; k < nu; ++k) {
        const int s = t * nu + k, p = h.spad[s];
        if (p >= 0) CHECK(g.slots.at((size_t)h.spos[s]) == s, "token/pick recovery");
    }
}

// ---- bounds and checked scratch carving ----
int dp_max(int K, int cap, int nmax, bool chunks) {
    std::vector<int> best(K + 1, -1), next; best[0] = 0; int result = -1;
    for (int j = 0; j < nmax; ++j) {
        next.assign(K + 1, -1);
        for (int k = 0; k <= K; ++k) if (best[k] >= 0)
            for (int n = 1; n <= cap && k + n <= K; ++n)
                next[k + n] = std::max(next[k + n], best[k] + (chunks ? xw::chunks_of(n) : xw::padded_of(n)));
        best.swap(next); result = std::max(result, best[K]);
    }
    return result;
}
void test_bounds_layout() {
    for (int n = 1; n <= 4096; ++n) CHECK(5 * xw::padded_of(n) <= 8 * n, "padded bound at %d", n);
    for (int B : {16, 32}) {
        const int K = 8 * B;
        CHECK(dp_max(K, B, 128, false) == xw::padded_bound(K), "tight padded bound B%d", B);
        CHECK(dp_max(K, B, 128, true) == xw::chunk_bound(K, 128), "tight chunk bound B%d", B);
    }
    for (int K : {128, 256}) {
        const auto l = xqw::scratch_layout(128, K, 2304, 1152);
        CHECK(xqw::fits_prompt_scratch(128, K, 2304, 1152), "wide scratch exceeds prompt P/Hp at K=%d", K);
        CHECK(l.p_off == 0 && l.hp_off % 256 == 0 && l.plan_off % 256 == 0 && l.total >= l.plan_off + l.plan_bytes, "scratch offsets");
        std::vector<uint8_t> mem(l.total + 2 * GUARD + 256, 0xA7);
        uint8_t *base = (uint8_t *)(((uintptr_t)mem.data() + GUARD + 255) / 256 * 256);
        auto c = xqw::scratch_carve(128, K, 2304, 1152, base, l.total);
        CHECK(c.P == base && c.Hp == base + l.hp_off && (uint8_t *)c.plan.count == base + l.plan_off, "scratch carve pointers");
        const size_t lead = (size_t)(base - mem.data()), tail = mem.size() - lead - l.total;
        CHECK(std::all_of(mem.begin(), mem.begin() + lead, [](uint8_t v) { return v == 0xA7; }) &&
              std::all_of(mem.begin() + lead + l.total, mem.end(), [](uint8_t v) { return v == 0xA7; }) && tail >= GUARD, "scratch guards");
        bool threw = false;
        try { (void)xqw::scratch_carve(128, K, 2304, 1152, base + 1, l.total); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "misaligned carve accepted"); threw = false;
        try { (void)xqw::scratch_carve(128, K, 2304, 1152, base, l.total - 1); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "short carve accepted");
        std::printf("scratch K=%d: P %zu + Hp %zu + plan %zu = %zu bytes; fits prompt P/Hp\n", K, l.p_bytes, l.hp_bytes, l.plan_bytes, l.total);
    }
}
void test_plans() {
    for (int B : {9, 15, 16, 17, 31, 32}) for (int r = 0; r < R_N; ++r) {
        if (r == R_INVALID && B < 9) continue;
        std::mt19937 rng(1000u + 31u * (unsigned)B + (unsigned)r);
        const auto ids = make_route(r, B, 8, 128, rng); const Group g = group_ref(ids, 128); const HPlan h = plan_host(ids, 128, g);
        check_plan(ids, 128, 8, g, h); ++plan_cases;
        if ((r == R_HOT || r == R_IDENTICAL) && B >= 9) {
            bool full = false; for (int c = 0; c < h.count[xw::C_CHUNKS]; ++c) full |= h.cn[c] == 8;
            CHECK(full, "B%d %s has no full chunk after >8 picks", B, rname[r]);
        }
    }
    // Exhaustive tiny routing with invalid-slot variants.
    for (int B = 1; B <= 8; ++B) {
        std::vector<int> d(B, 0);
        for (;;) {
            std::vector<int32_t> ids((size_t)B * 2);
            for (int t = 0; t < B; ++t) {
                const int mask = d[t]; ids[(size_t)t * 2] = mask & 1 ? 0 : 1; ids[(size_t)t * 2 + 1] = mask & 2 ? 2 : (mask & 1 ? 1 : 0);
                if (ids[(size_t)t * 2] == ids[(size_t)t * 2 + 1]) ids[(size_t)t * 2 + 1] = 2;
            }
            for (int inv = 0; inv < 2; ++inv) {
                if (inv) ids[0] = -1;
                const Group g = group_ref(ids, 3); check_plan(ids, 3, 2, g, plan_host(ids, 3, g)); ++plan_cases;
            }
            int t = 0; while (t < B && ++d[t] == 4) d[t++] = 0; if (t == B) break;
        }
    }
}

// ---- all five actual XQ formats: raw scale/min fields and exact small-integer codes ----
enum Fmt { Q5_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K };
const char *const fname[5] = {"Q5_0", "IQ4_NL", "IQ4_XS", "Q4_K", "Q5_K"};
struct QBlock { uint32_t rd = 0, gd = 0; std::array<uint8_t, 32> q{}; };
struct QModel {
    int f = 0, cols = 0, rows = 0, ne = 0, nb = 0;
    std::vector<QBlock> w; // [expert][output row][32-input block]
    std::vector<float> escale;
};
float h2f(uint16_t b) {
    const int e = (b >> 10) & 31, m = b & 1023; float v;
    if (e == 0) v = std::ldexp((float)m, -24);
    else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp((float)(1024 + m), e - 25);
    return b & 0x8000 ? -v : v;
}
int nl_code(int i) {
    const uint32_t w = (i & 8) ? ((i & 4) ? 0x71594535u : 0x26190D01u) : ((i & 4) ? 0xF6EADDCFu : 0xBFAD9881u);
    return (int8_t)(uint8_t)(w >> (8 * (i & 3)));
}
int qcode(int f, int q) {
    if (f == IQ4_NL || f == IQ4_XS) return nl_code(q);
    if (f == Q4_K) return q - 8;
    return q - 16; // Q5_0 and Q5_K include their high bit in q
}
void qscale(int f, const QBlock &b, float &s, float &nm) {
    if (f == Q5_0 || f == IQ4_NL) { s = h2f((uint16_t)b.rd); nm = 0.0f; }
    else if (f == IQ4_XS) { s = h2f((uint16_t)b.gd) * (float)(int8_t)(uint8_t)b.rd; nm = 0.0f; }
    else {
        s = h2f((uint16_t)b.gd) * (float)(b.rd & 0xFFu);
        const float m1 = h2f((uint16_t)(b.gd >> 16)) * (float)(b.rd >> 8);
        nm = std::fma(s, f == Q5_K ? 16.0f : 8.0f, -m1); // xq::scale, explicit FMA in both build modes
    }
}
QModel make_model(int f, int cols, int rows, int ne, unsigned seed) {
    QModel m; m.f = f; m.cols = cols; m.rows = rows; m.ne = ne; m.nb = cols / 32;
    m.w.resize((size_t)ne * rows * m.nb); m.escale.resize(ne); std::mt19937 rng(seed);
    for (auto &b : m.w) {
        const uint16_t dh = (uint16_t)(0x1800 + rng() % 0x1000), mh = (uint16_t)(0x1000 + rng() % 0x1000);
        if (f == Q5_0 || f == IQ4_NL) b.rd = dh;
        else if (f == IQ4_XS) { b.rd = (uint8_t)(int8_t)(-16 + (int)(rng() % 31)); b.gd = dh; }
        else { b.rd = (rng() % 63 + 1) | ((rng() % 63 + 1) << 8); b.gd = (uint32_t)dh | ((uint32_t)mh << 16); }
        const int lim = f == Q5_0 || f == Q5_K ? 32 : 16;
        for (auto &q : b.q) q = (uint8_t)(rng() % lim);
    }
    for (float &s : m.escale) s = 0.75f + 0.0625f * (float)(rng() % 9);
    return m;
}
struct Parts {
    int rows = 0, cols = 0; size_t ps = 0;
    std::vector<uint16_t> v; // [part][row][col]
    const uint16_t *row(int part, int r, int c) const { return v.data() + (size_t)part * ps + (size_t)r * cols + c; }
};
std::vector<float> token_sums(const std::vector<float> &x, int B, int E) {
    std::vector<float> X((size_t)B * (E / 32));
    for (int t = 0; t < B; ++t) for (int b = 0; b < E / 32; ++b) X[(size_t)t * (E / 32) + b] = nsum32(x.data() + (size_t)t * E + 32 * b);
    return X;
}
Parts input_prompt(const std::vector<float> &x, int E, int nu, const Group &g) {
    Parts p; p.rows = (int)g.tn.size() * TS; p.cols = E; p.ps = (size_t)p.rows * E; p.v.assign(3 * p.ps, NAN16);
    for (size_t t = 0; t < g.tn.size(); ++t) for (int r = 0; r < TS; ++r) {
        const int s = r < g.tn[t] ? g.slots[g.ts0[t] + r] : -1;
        for (int c = 0; c < E; ++c) for (int part = 0; part < 3; ++part) {
            uint16_t *o = const_cast<uint16_t *>(p.row(part, (int)t * TS + r, c));
            if (s < 0) *o = 0;
            else { uint16_t a, b, d; split3(x[(size_t)(s / nu) * E + c], a, b, d); *o = part == 0 ? a : part == 1 ? b : d; }
        }
    }
    return p;
}
Parts input_wide(const std::vector<float> &x, int E, int nu, const HPlan &h) {
    const int prs = xw::padded_bound(h.K); Parts p; p.rows = prs; p.cols = E; p.ps = (size_t)prs * E; p.v.assign(3 * p.ps, NAN16);
    std::vector<uint8_t> writes(3 * p.ps, 0);
    for (int s = 0; s < h.K; ++s) {
        const int r = h.spad[s]; if (r < 0) continue;
        for (int c = 0; c < E; ++c) {
            uint16_t a, b, d; split3(x[(size_t)(s / nu) * E + c], a, b, d); const uint16_t z[3] = {a, b, d};
            for (int part = 0; part < 3; ++part) {
                const size_t i = (size_t)part * p.ps + (size_t)r * E + c; p.v[i] = z[part]; ++writes[i];
            }
        }
    }
    for (int c = 0; c < h.count[xw::C_CHUNKS]; ++c) for (int r = h.cn[c]; r < xw::body_rows(h.cn[c]); ++r)
        for (int k = 0; k < E; ++k) for (int part = 0; part < 3; ++part) {
            const size_t i = (size_t)part * p.ps + (size_t)(h.cp0[c] + r) * E + k; p.v[i] = 0; ++writes[i];
        }
    for (int r = 0; r < prs; ++r) for (int c = 0; c < E; ++c) for (int part = 0; part < 3; ++part) {
        const size_t i = (size_t)part * p.ps + (size_t)r * E + c;
        CHECK(writes[i] == (r < h.count[xw::C_PADDED] ? 1 : 0), "wide P write count at row %d", r);
        if (r >= h.count[xw::C_PADDED]) CHECK(p.v[i] == NAN16, "wide P slack overwritten");
    }
    return p;
}
// One output row at one input row. The operation order is XFullQ::body and XProdQ: two 16-value steps, three parts,
// scale FMA, optional per-block min FMA, then the ordered eight-block group fold. xv points to all token block sums.
float qdot(const QModel &m, int e, int row, const Parts &p, int pr, const float *xv, bool apply_min) {
    float tot = 0.0f, gs = 0.0f;
    for (int b = 0; b < m.nb; ++b) {
        const QBlock &qb = m.w[((size_t)e * m.rows + row) * m.nb + b]; float c = 0.0f;
        for (int h = 0; h < 2; ++h) for (int part = 0; part < 3; ++part) {
            const uint16_t *a = p.row(part, pr, 32 * b + 16 * h);
            for (int k = 0; k < 16; ++k) c = std::fma(bf_f(a[k]), (float)qcode(m.f, qb.q[16 * h + k]), c);
        }
        float s, nm; qscale(m.f, qb, s, nm); gs = std::fma(s, c, gs);
        if (apply_min && (m.f == Q4_K || m.f == Q5_K)) gs = std::fma(nm, xv[b], gs);
        if ((b & 7) == 7 || b == m.nb - 1) { tot = tot + gs; gs = 0.0f; }
    }
    return tot;
}
std::vector<float> prompt_product(const QModel &m, const Group &g, int nu, const Parts &p, const std::vector<float> &X, bool mins) {
    std::vector<float> out((size_t)g.K * m.rows, from_bits(YPOISON[0]));
    for (size_t t = 0; t < g.tn.size(); ++t) for (int r = 0; r < g.tn[t]; ++r) {
        const int s = g.slots[g.ts0[t] + r], tok = s / nu;
        const float *xv = mins && (m.f == Q4_K || m.f == Q5_K) ? X.data() + (size_t)tok * m.nb : nullptr;
        for (int row = 0; row < m.rows; ++row)
            out[(size_t)s * m.rows + row] = qdot(m, g.te[t], row, p, (int)t * TS + r, xv, mins);
    }
    return out;
}
// Wide product, including every rounded body row. Tail P is checked as zero; tail results never escape as H or Y.
std::vector<float> wide_product(const QModel &m, const Group &g, int nu, const HPlan &h, const Parts &p, const std::vector<float> &X, bool mins) {
    std::vector<float> out((size_t)p.rows * m.rows, from_bits(YPOISON[1]));
    for (int ch = 0; ch < h.count[xw::C_CHUNKS]; ++ch) {
        const int e = h.ce[ch], cnt = h.cn[ch], M = xw::body_rows(cnt), p0 = h.cp0[ch], s0 = h.cs0[ch];
        for (int r = 0; r < M; ++r) {
            const int rr = std::min(r, cnt - 1), tok = g.slots[s0 + rr] / nu;
            const float *xv = mins && (m.f == Q4_K || m.f == Q5_K) ? X.data() + (size_t)tok * m.nb : nullptr;
            if (r >= cnt) for (int part = 0; part < 3; ++part) for (int k = 0; k < m.cols; ++k)
                CHECK(*p.row(part, p0 + r, k) == 0, "nonzero padded body input");
            for (int row = 0; row < m.rows; ++row)
                out[(size_t)(p0 + r) * m.rows + row] = qdot(m, e, row, p, p0 + r, xv, mins);
        }
    }
    return out;
}
Parts activation_prompt(const QModel &gu, const Group &g, const std::vector<float> &raw, const float *escale) {
    const int nff = gu.rows / 2; Parts h; h.rows = (int)g.tn.size() * TS; h.cols = nff; h.ps = (size_t)h.rows * nff; h.v.assign(3 * h.ps, NAN16);
    for (size_t t = 0; t < g.tn.size(); ++t) for (int r = 0; r < TS; ++r) for (int i = 0; i < nff; ++i) {
        uint16_t z[3] = {0, 0, 0};
        if (r < g.tn[t]) {
            const int s = g.slots[g.ts0[t] + r], e = g.te[t];
            split3(act(raw[(size_t)s * gu.rows + i], raw[(size_t)s * gu.rows + nff + i], escale ? escale[e] : 1.0f, escale != nullptr), z[0], z[1], z[2]);
        }
        for (int part = 0; part < 3; ++part) *const_cast<uint16_t *>(h.row(part, (int)t * TS + r, i)) = z[part];
    }
    return h;
}
Parts activation_wide(const QModel &gu, const HPlan &hp, const std::vector<float> &raw, const float *escale) {
    const int nff = gu.rows / 2; Parts h; h.rows = xw::padded_bound(hp.K); h.cols = nff; h.ps = (size_t)h.rows * nff; h.v.assign(3 * h.ps, NAN16);
    std::vector<uint8_t> writes(3 * h.ps, 0);
    for (int c = 0; c < hp.count[xw::C_CHUNKS]; ++c) for (int r = 0; r < xw::body_rows(hp.cn[c]); ++r) for (int i = 0; i < nff; ++i) {
        uint16_t z[3] = {0, 0, 0};
        if (r < hp.cn[c]) {
            const int e = hp.ce[c];
            split3(act(raw[(size_t)(hp.cp0[c] + r) * gu.rows + i], raw[(size_t)(hp.cp0[c] + r) * gu.rows + nff + i], escale ? escale[e] : 1.0f, escale != nullptr), z[0], z[1], z[2]);
        }
        for (int part = 0; part < 3; ++part) {
            const size_t j = (size_t)part * h.ps + (size_t)(hp.cp0[c] + r) * nff + i; h.v[j] = z[part]; ++writes[j];
        }
    }
    for (int r = 0; r < h.rows; ++r) for (int i = 0; i < nff; ++i) for (int part = 0; part < 3; ++part) {
        const size_t j = (size_t)part * h.ps + (size_t)r * nff + i;
        CHECK(writes[j] == (r < hp.count[xw::C_PADDED] ? 1 : 0), "Hp write count at row %d", r);
        if (r >= hp.count[xw::C_PADDED]) CHECK(h.v[j] == NAN16, "Hp slack overwritten");
    }
    return h;
}
void scatter_wide_y(const QModel &dn, const Group &g, const HPlan &h, const std::vector<float> &pad, std::vector<float> &y) {
    y.assign((size_t)g.K * dn.rows, from_bits(YPOISON[1]));
    for (int s = 0; s < g.K; ++s) {
        const int p = h.spad[s]; if (p < 0) continue;
        for (int row = 0; row < dn.rows; ++row) y[(size_t)s * dn.rows + row] = pad[(size_t)p * dn.rows + row];
    }
}
void arithmetic_case(int layer, int fg, int fd, int B, int route, bool scales, unsigned seed) {
    constexpr int E = 32, NFF = 64, NE = 16, NU = 8; // two down blocks exercise nb>=1 and the tail fold
    std::mt19937 rng(seed); const auto ids = make_route(route, B, NU, NE, rng); const Group g = group_ref(ids, NE); const HPlan hp = plan_host(ids, NE, g);
    check_plan(ids, NE, NU, g, hp);
    std::vector<float> x((size_t)B * E); std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * ((rng() & 31) == 0 ? 24.0f : 1.0f);
    std::vector<float> X = token_sums(x, B, E);
    if (fg == Q4_K || fg == Q5_K) for (int t = 0; t < B; ++t) for (int b = 0; b < E / 32; ++b) {
        float v[32];
        for (int i = 0; i < 32; ++i) {
            uint16_t a, c, d; split3(x[(size_t)t * E + 32 * b + i], a, c, d);
            v[i] = bf_f(a) + (bf_f(c) + bf_f(d)); // psum32's exact reconstruction, then the same Neumaier sum
        }
        CHECK(bits(nsum32(v)) == bits(X[(size_t)t * (E / 32) + b]), "part/token compensated sum mismatch");
    } else std::fill(X.begin(), X.end(), std::numeric_limits<float>::quiet_NaN()); // IQ4_XS must not read X
    const Parts pp = input_prompt(x, E, NU, g), pw = input_wide(x, E, NU, hp);
    const QModel gu = make_model(fg, E, 2 * NFF, NE, seed + 1), dn = make_model(fd, NFF, E, NE, seed + 2);
    const float *gscale = scales ? gu.escale.data() : nullptr, *dscale = scales ? dn.escale.data() : nullptr;
    const auto rg0 = prompt_product(gu, g, NU, pp, X, true), rgw = wide_product(gu, g, NU, hp, pw, X, true);
    long diffs = 0;
    for (int s = 0; s < g.K; ++s) if (hp.spad[s] >= 0) for (int i = 0; i < 2 * NFF; ++i) {
        diffs += bits(rg0[(size_t)s * 2 * NFF + i]) != bits(rgw[(size_t)hp.spad[s] * 2 * NFF + i]); ++compared;
    }
    const Parts h0 = activation_prompt(gu, g, rg0, gscale), hw = activation_wide(gu, hp, rgw, gscale);
    for (int s = 0; s < g.K; ++s) {
        const int p = hp.spad[s]; if (p < 0) continue;
        int tile = -1, row = -1;
        for (size_t t = 0; t < g.tn.size(); ++t) for (int r = 0; r < g.tn[t]; ++r) if (g.slots[g.ts0[t] + r] == s) { tile = (int)t; row = r; }
        CHECK(tile >= 0, "missing prompt tile map");
        for (int part = 0; part < 3; ++part) for (int i = 0; i < NFF; ++i) {
            diffs += *h0.row(part, tile * TS + row, i) != *hw.row(part, p, i); ++compared;
        }
    }
    const std::vector<float> nox; // down has no min sums
    const auto y0 = prompt_product(dn, g, NU, h0, nox, false), yd = wide_product(dn, g, NU, hp, hw, nox, false);
    std::vector<float> yw; scatter_wide_y(dn, g, hp, yd, yw);
    for (int s = 0; s < g.K; ++s) for (int i = 0; i < E; ++i) {
        const float v = y0[(size_t)s * E + i];
        const uint32_t a = bits(v), b = bits(yw[(size_t)s * E + i]);
        if (hp.spad[s] < 0) { CHECK(a == YPOISON[0] && b == YPOISON[1], "invalid output row written"); }
        else {
            diffs += a != b;
            CHECK(std::isfinite(v) && v != 0.0f, "valid down output is not finite/nonzero at slot %d channel %d", s, i);
        }
        mix(a); ++compared;
    }
    auto first_valid = [&](int t) {
        for (int k = 0; k < NU; ++k) if (hp.spad[t * NU + k] >= 0) return t * NU + k;
        return -1;
    };
    for (int t = 0; t < B; ++t) for (int u = t + 1; u < B; ++u) {
        const int s = first_valid(t), v = first_valid(u); if (s < 0 || v < 0) continue;
        bool distinct = false;
        for (int i = 0; i < E; ++i) distinct |= bits(y0[(size_t)s * E + i]) != bits(y0[(size_t)v * E + i]);
        CHECK(distinct, "valid down outputs for tokens %d and %d are indistinguishable", t, u);
    }
    std::vector<float> wt(g.K); for (float &v : wt) v = 0.03125f + (float)(rng() % 1000) * 0.0009765625f;
    auto combine = [&](const std::vector<float> &y, int t, int c) {
        float acc = 0.0f;
        for (int k = 0; k < NU; ++k) {
            const int s = t * NU + k; if (!xw::id_valid(ids[s], NE)) continue;
            float v = y[(size_t)s * E + c]; if (dscale) v = v * dscale[ids[s]]; v = v * wt[s];
            acc = k == 0 ? v : acc + v;
        }
        return acc;
    };
    std::vector<float> combined((size_t)B * E, 0.0f);
    for (int t = 0; t < B; ++t) for (int c = 0; c < E; ++c) {
        const float a = combine(y0, t, c), b = combine(yw, t, c); diffs += bits(a) != bits(b); ++compared;
        combined[(size_t)t * E + c] = a;
        if (first_valid(t) >= 0) CHECK(std::isfinite(a) && a != 0.0f, "valid combined output is not finite/nonzero at token %d channel %d", t, c);
        if (route == R_INVALID && t == 4) CHECK(bits(a) == 0 && bits(b) == 0, "all-invalid combine is not +0");
        mix(bits(a)); mix(bits(b));
    }
    for (int t = 0; t < B; ++t) for (int u = t + 1; u < B; ++u) if (first_valid(t) >= 0 && first_valid(u) >= 0) {
        bool distinct = false;
        for (int c = 0; c < E; ++c) distinct |= bits(combined[(size_t)t * E + c]) != bits(combined[(size_t)u * E + c]);
        CHECK(distinct, "combined outputs for valid tokens %d and %d are indistinguishable", t, u);
    }
    CHECK(diffs == 0, "L%d B%d %s scales=%s: %ld differing gate/H/y/combine words", layer, B, rname[route], scales ? "present" : "absent", diffs); ++arith_cases;
}
// Independent 1,152-column oracle: five separately accumulated groups (8,8,8,8,4 blocks), then an ordered group sum.
// It deliberately shares neither qdot nor either product driver; std::fma matches production in both FMA build modes.
float fold_oracle(const QModel &m, int e, int row, const Parts &p, int pr, const float *xv) {
    std::array<float, 5> groups{};
    for (int b = 0; b < m.nb; ++b) {
        const QBlock &qb = m.w[((size_t)e * m.rows + row) * m.nb + b];
        float dot = 0.0f;
        for (int half = 0; half < 2; ++half) for (int part = 0; part < 3; ++part) {
            const uint16_t *in = p.row(part, pr, 32 * b + 16 * half);
            for (int k = 0; k < 16; ++k) dot = std::fma(bf_f(in[k]), (float)qcode(m.f, qb.q[16 * half + k]), dot);
        }
        float scale, min; qscale(m.f, qb, scale, min);
        float &dst = groups[(size_t)b / 8]; dst = std::fma(scale, dot, dst);
        if (xv && (m.f == Q4_K || m.f == Q5_K)) dst = std::fma(min, xv[b], dst);
    }
    float result = 0.0f;
    for (int group = 0; group < (m.nb + 7) / 8; ++group) result = result + groups[(size_t)group];
    return result;
}
void fold_case(int f, int cols, unsigned seed) {
    // 2,304 inputs = nine exact groups of eight blocks; 1,152 = four groups plus four blocks. One hot expert has 9 slots,
    // forcing an 8+1 chunk split while exercising the final group boundary and original-token sums.
    constexpr int B = 9, NU = 1, NE = 4, ROWS = 16;
    std::vector<int32_t> ids(B, 2); const Group g = group_ref(ids, NE); const HPlan hp = plan_host(ids, NE, g);
    std::vector<float> x(B * cols); std::mt19937 rng(seed);
    for (float &v : x) {
        const float integer = (float)(int)(rng() % 33) - 16.0f;
        v = integer + from_bits(0x3B800000u | (rng() & 0x7FFFu) | 0xFu); // non-integral, with low BF16 residual bits
    }
    const auto X = token_sums(x, B, cols); const Parts pp = input_prompt(x, cols, NU, g), pw = input_wide(x, cols, NU, hp);
    const QModel m = make_model(f, cols, ROWS, NE, seed + 9);
    const auto a = prompt_product(m, g, NU, pp, X, true), pad = wide_product(m, g, NU, hp, pw, X, true);
    long d = 0;
    for (int s = 0; s < B; ++s) for (int r = 0; r < ROWS; ++r) {
        const uint32_t av = bits(a[(size_t)s * ROWS + r]), wv = bits(pad[(size_t)hp.spad[s] * ROWS + r]);
        d += av != wv; mix(av); mix(wv);
        if (cols == 1152) {
            const int pr = s; // production has one 16-row tile for all nine hot slots; only the wide arm splits 8+1
            const float *xv = (f == Q4_K || f == Q5_K) ? X.data() + (size_t)s * m.nb : nullptr;
            const uint32_t ref = bits(fold_oracle(m, 2, r, pp, pr, xv));
            d += ref != av; d += ref != wv; mix(ref);
        }
    }
    compared += (uint64_t)(cols == 1152 ? 6 : 2) * B * ROWS;
    if (cols == 1152) {
        // Isolate one coordinate in each final block so each sensitivity check is exact rather than lost in a large dot product.
        for (int b = 32; b < 36; ++b) {
            const size_t bi = ((size_t)2 * ROWS) * m.nb + b;
            int k = 0; while (k < 32 && qcode(f, m.w[bi].q[k]) == 0) ++k;
            CHECK(k < 32, "%s final block %d has no nonzero code", fname[f], b);
            if (k == 32) continue;
            Parts one = pp; std::fill(one.v.begin(), one.v.end(), 0);
            for (int part = 0; part < 3; ++part) *const_cast<uint16_t *>(one.row(part, 0, 32 * b + k)) = *pp.row(part, 0, 32 * b + k);
            QModel changed = m; changed.w[bi].q[k] ^= 1;
            const float before = fold_oracle(m, 2, 0, one, 0, nullptr), after = fold_oracle(changed, 2, 0, one, 0, nullptr);
            CHECK(bits(before) != bits(after), "%s final block %d does not affect independent oracle", fname[f], b); compared += 2;
        }
        int rc = -1;
        for (int c = 32 * 32; c < cols && rc < 0; ++c) {
            const QBlock &qb = m.w[((size_t)2 * ROWS) * m.nb + c / 32];
            if (qcode(f, qb.q[c % 32]) != 0 && *pp.row(1, 0, c) != 0 && *pp.row(2, 0, c) != 0) rc = c;
        }
        CHECK(rc >= 0, "%s has no final-block coordinate with two residual BF16 parts", fname[f]);
        if (rc >= 0) {
            Parts residual = pp; std::fill(residual.v.begin(), residual.v.end(), 0);
            for (int part = 1; part < 3; ++part) *const_cast<uint16_t *>(residual.row(part, 0, rc)) = *pp.row(part, 0, rc);
            const float both = fold_oracle(m, 2, 0, residual, 0, nullptr);
            CHECK(std::isfinite(both) && both != 0.0f, "%s residual-only oracle is zero/nonfinite", fname[f]);
            for (int part = 1; part < 3; ++part) {
                Parts without = residual; *const_cast<uint16_t *>(without.row(part, 0, rc)) = 0;
                const float one = fold_oracle(m, 2, 0, without, 0, nullptr);
                CHECK(bits(one) != bits(both), "%s residual BF16 part %d does not affect independent oracle", fname[f], part); compared += 2;
            }
        }
    }
    CHECK(d == 0, "%s cols=%d ordered fold/oracle: %ld diffs", fname[f], cols, d); ++arith_cases;
}
} // namespace

int main() {
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA (production XQ explicit FMAs retained)";
#else
    const char *mode = "FMA";
#endif
    try {
        test_bounds_layout(); test_plans();
        const int formats[4][2] = {{Q5_K, Q5_0}, {Q5_K, Q5_0}, {Q4_K, Q5_0}, {IQ4_XS, IQ4_NL}};
        for (int l = 0; l < 4; ++l) for (int scales = 0; scales < 2; ++scales) {
            for (int r = 0; r < R_N; ++r) arithmetic_case(20 + l, formats[l][0], formats[l][1], 9, r, scales != 0, 4000u + 100u * l + r);
            for (int B : {16, 32}) for (int r : {(int)R_SKEWED, (int)R_HOT, (int)R_IDENTICAL, (int)R_DISPERSED})
                arithmetic_case(20 + l, formats[l][0], formats[l][1], B, r, scales != 0, 5000u + 100u * l + 31u * B + r);
        }
        for (int f = 0; f < 5; ++f) { fold_case(f, 2304, 8000u + f); fold_case(f, 1152, 9000u + f); }
        std::printf("test_wide_xq [%s]: %s; %d plan cases, %d arithmetic cases, %llu words, digest %016llx, %d failures\n",
                    mode, fails ? "FAIL" : "PASS", plan_cases, arith_cases, (unsigned long long)compared, (unsigned long long)digest_all, fails);
    } catch (const std::exception &e) { std::printf("FAIL exception: %s\n", e.what()); return 1; }
    return fails ? 1 : 0;
}
