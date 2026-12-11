// bench_wide_moe_v2: Tier-1 study of the wide NVFP4 expert levers of src/xmx_moe_wide_v2.hpp (steps of 9-32 tokens) on the
// model's 20 NVFP4 layers, against the production wide chain (xw::moe_wide: moe_group, plan_wide, split_once_wide,
// XSmall3W<0> PF 1 -> S -> fold_act_wide -> Hp, XSmall3W<1> PF 1 -> S -> fold_out_wide -> yk) = "baseline".
// Stage variants (xw2::moe_wide_v2; any gate|up with any down):
//   gate|up  xs1 (production), xs4 (Arm A: XSmall3W PF 4 + fold), fk1 / fk4 (Arm B: XFullWide PF 1 / 4, no S, no fold)
//   down     xs1 (production), xs4, fk1b2 / fk1b1 / fk4b2 / fk4b1 (XFullWide PF 1 / 4 with 2 or 1 B tiles per sub-group)
//  M. the model (as bench_wide_moe): metadata, NVFP4 rank-3 layers, all 40 F32 [128] scales, tile layout in place
//  R. arguments, private and spill bytes of every product kernel compiled here (machine code: isa_wide_moe_v2)
//  A. exactness, BENCH_EXACT_SHAPES (default B 16 / 32 random + skewed, B 9 random + invalid ids, 15 / 17 / 31 random +
//     skewed, 16 hot, 32 worstpad, 32 identical) x layers: the prompt path (XProd2) anchors the baseline's yk; then all
//     24 gate|up x down configs, each with independently poisoned P / Hp / S (guarded allocations), plan, grouping and yk:
//     yk valid words equal to the baseline's, invalid picks keep each config's own poison, yk red zones (every yk buffer,
//     the prompt oracle's included: the guard before it and all of [K E, KM E + guard) after); Hp all 3 planes of every
//     padded row (valid + BF16-zero tails) equal, unused capacity rows keep the poison; P likewise; S words outside the
//     segment-sum rows an XS stage owns keep the poison (both stages FK: all of S untouched); guards; plan counts.
//     Digest lines (the prompt yk, the format of bench_wide_moe, and the baseline Hp), one of each per (shape, layer),
//     counted on the "A. EXACT" line, for an external FMA vs -DINK_NO_FMA diff. Exit 1 on any difference.
//  B. unprofiled reciprocal speed per (B, route), µs per layer of experts + production flat combine + a 16 MiB follower
//     read by every sub-group. Every arm is timed in pairs against the baseline, the slot order alternating by round
//     (AB, BA, ...: balanced ABBA for even BENCH_ROUNDS), its own adjacent baseline per pair.
//     Phase 1 (components): pf4_gu, pf4_dn, fk1_gu, fk1_dn_b2, fk1_dn_b1, fk4_gu, fk4_dn_b2, fk4_dn_b1.
//     Phase 2 (chains): pf4 (xs4 + xs4), fullk_pf1 (fk1 + fk1b<NB>), fullk_pf4 (fk4 + fk4b<NB>), hybrid (the best gate|up
//     and the best down of phase 1 by summed paired gain over the four main shapes, none slower than 1 % on any; NB per PF
//     likewise), unless BENCH_FK_NB / BENCH_HYBRID fix them.
//     Gates per main shape (B 16 / 32 x random / skewed): random median paired gain >= max(5 us, 1 %) and faster in >= 3/4
//     rounds, skewed not slower than 1 %. A phase-2 arm passes Tier-1 with all four gates, spill-free kernels and every
//     layer's combine output identical to the baseline's (checked after timing; every word outside the layers' B x E
//     outputs, each layer's slack to BMAX x E included, keeps its poison).
//  Verdict (0 / 3) only with the four distinct main speed keys 16:random 16:skewed 32:random 32:skewed, all 15 distinct
//  default exactness keys EXACT over all 20 layers, BENCH_DIGEST=1 with every digest line, no INK_PROF and even
//  BENCH_ROUNDS >= 4. Every waited copy checks the queue's asynchronous errors before the host reads it, and the queue
//  is drained (with that check) before "A. EXACT" and before every exit status 0 / 3 / 5.
//  P. INK_PROF=1: returned-event times per kernel label per layer for every arm (diagnostic only).
// Exit: 0 TIER1 PASS (at least one phase-2 arm), 1 DIFF / ERROR, 2 usage, 3 qualifying TIER1 KILL, 5 NO VERDICT (diagnostic).
//   bench_wide_moe_v2 <model.gguf> <card>   (BENCH_NL 20, BENCH_EXACT 1, BENCH_SPEED 1, BENCH_ITERS 10, BENCH_ROUNDS 8,
//   BENCH_DIGEST 1, BENCH_HCHECK first|all, BENCH_SKEW 1.2, BENCH_EXACT_SHAPES full | B:route,..., BENCH_SPEED_BS 16,32,
//   BENCH_ARMS <phase-1 names>, BENCH_PHASE1 1, BENCH_PHASE2 1, BENCH_FK_NB auto|1|2, BENCH_HYBRID auto|<gu>,<dn>)
//   scripts/build.sh bench_wide_moe_v2 /tmp/bench_wide_moe_v2
//   INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_wide_moe_v2 /tmp/bench_wide_moe_v2_nofma
#define INK_WIDE_V2_BENCH 1
#include "../../src/xmx_moe_wide_v2.hpp"
#include "../../src/fused.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <string>

using namespace ink;

namespace {
constexpr int NE = 128, KU = 8, E = 2304, NFF = 1152, NLMAX = 20, BMAX = xw::TOK_MAX, KM = BMAX * KU;
constexpr int NSG = (E / 16 + xm::SEG - 1) / xm::SEG, NSD = (NFF / 16 + xm::SEG - 1) / xm::SEG; // 9 and 5 segments
constexpr size_t GUARD = 64;    // red-zone words before and after each yk / combine buffer
constexpr size_t SGUARD = 4096; // guard bytes around the exactness scratch pieces
enum Route { R_RANDOM, R_SKEWED, R_HOT, R_IDENTICAL, R_WORSTPAD, R_DISPERSED, R_INVALID, R_N }; // bench_wide_moe's order (seeds)
const char *const rname[R_N] = {"random", "skewed", "hot", "identical", "worstpad", "dispersed", "invalid"};

// ---- stage variants ----
enum GuV { GU_XS1, GU_XS4, GU_FK1, GU_FK4, GU_N };
enum DnV { DN_XS1, DN_XS4, DN_FK1B2, DN_FK1B1, DN_FK4B2, DN_FK4B1, DN_N };
const char *const guname[GU_N] = {"xs1", "xs4", "fk1", "fk4"};
const char *const dnname[DN_N] = {"xs1", "xs4", "fk1b2", "fk1b1", "fk4b2", "fk4b1"};
xw2::Config cfg_of(int g, int dv) {
    xw2::Config c;
    c.gu = g >= GU_FK1 ? xw2::FK : xw2::XS;
    c.gu_pf = (g == GU_XS4 || g == GU_FK4) ? 4 : 1;
    c.dn = dv >= DN_FK1B2 ? xw2::FK : xw2::XS;
    c.dn_pf = (dv == DN_XS4 || dv == DN_FK4B2 || dv == DN_FK4B1) ? 4 : 1;
    c.dn_nb = (dv == DN_FK1B1 || dv == DN_FK4B1) ? 1 : 2;
    return c;
}
struct Arm { std::string name; int g = GU_XS1, d = DN_XS1; };

int envi(const char *n, int def) {
    const char *v = std::getenv(n);
    return v && *v ? std::atoi(v) : def;
}
std::string envs(const char *n, const char *def) {
    const char *v = std::getenv(n);
    return v && *v ? std::string(v) : std::string(def);
}
std::vector<std::string> split_list(const std::string &s) {
    std::vector<std::string> v;
    std::string cur;
    for (char ch : s) {
        if (ch == ',' || ch == ' ') { if (!cur.empty()) v.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}
std::vector<int> envlist(const char *n, std::vector<int> def, int lo, int hi) {
    const char *s = std::getenv(n);
    if (!s || !*s) return def;
    std::vector<int> v;
    for (const std::string &t : split_list(s)) {
        char *e = nullptr;
        const long x = std::strtol(t.c_str(), &e, 10);
        if (e == t.c_str() || *e || x < lo || x > hi) throw std::runtime_error(std::string(n) + ": comma-separated values " + std::to_string(lo) + "-" + std::to_string(hi));
        v.push_back((int)x);
    }
    return v;
}
// the bench's own asynchronous error handler: Device's queue has none (the runtime's default ends the process)
struct BenchAsync {
    mutable std::mutex mu;
    std::exception_ptr first;
    long n = 0;
    void operator()(sycl::exception_list list) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mu);
            for (const auto &ep : list) { if (!first) first = ep; ++n; }
        } catch (...) {}
    }
    void check() const {
        std::exception_ptr ep;
        { std::lock_guard<std::mutex> lock(mu); ep = first; }
        if (ep) std::rethrow_exception(ep);
    }
};
// waited transfers: wait_and_throw hands asynchronous errors to the handler, which only records them, so check() rethrows
// the first one before the caller reads a copied word (an in-order queue: the copy also waited for every earlier launch)
template <class T> void put_w(sycl::queue &q, const BenchAsync &a, T *dst, const T *src, size_t n) {
    q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
    a.check();
}
template <class T> void get_w(sycl::queue &q, const BenchAsync &a, T *dst, const T *src, size_t n) {
    q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
    a.check();
}

// exactness-only allocations with poisoned guard bytes on both sides
struct GBuf { uint8_t *raw = nullptr, *base = nullptr; size_t bytes = 0, lead = 0, tail = 0, total = 0; };
GBuf galloc(Device &d, size_t bytes) {
    GBuf g;
    g.bytes = bytes; g.total = bytes + 2 * SGUARD + 256;
    g.raw = d.alloc<uint8_t>(g.total);
    g.base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(g.raw) + SGUARD + 255) / 256 * 256);
    g.lead = (size_t)(g.base - g.raw); g.tail = g.total - g.lead - bytes;
    return g;
}
inline void bump(int32_t *c) {
    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*c).fetch_add(1);
}
// bytes [p, p + n) that differ from v
sycl::event ne_bytes(sycl::queue &q, const uint8_t *p, size_t n, uint8_t v, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { if (p[i] != v) bump(cnt); });
}
sycl::event diff_count_f(sycl::queue &q, const float *a, const float *b, size_t n, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        if (sycl::bit_cast<uint32_t>(a[i]) != sycl::bit_cast<uint32_t>(b[i])) bump(cnt);
    });
}
// valid yk words compare across arms; every invalid row is checked against each arm's own poison
sycl::event diff_count_y(sycl::queue &q, const float *a, const float *b, const int32_t *ids, int K, int ne, int ncol, uint32_t pa, uint32_t pb, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>((size_t)K * ncol), [=](sycl::id<1> i) {
        const int s = (int)(i[0] / ncol);
        const uint32_t av = sycl::bit_cast<uint32_t>(a[i]), bv = sycl::bit_cast<uint32_t>(b[i]);
        const bool bad = xw::id_valid(ids[s], ne) ? av != bv : av != pa || bv != pb;
        if (bad) bump(cnt);
    });
}
// three planes (stride ps) of rows [0, rows) x cols: a != b
sycl::event diff_planes(sycl::queue &q, const uint16_t *a, const uint16_t *b, size_t ps, int rows, int cols, int32_t *cnt) {
    const size_t n = (size_t)rows * cols;
    return q.parallel_for(sycl::range<2>(3, n), [=](sycl::id<2> id) {
        const size_t o = id[0] * ps + id[1];
        if (a[o] != b[o]) bump(cnt);
    });
}
// three planes of rows [r0, r1) x cols: a != v
sycl::event ne_planes(sycl::queue &q, const uint16_t *a, size_t ps, int r0, int r1, int cols, uint16_t v, int32_t *cnt) {
    const size_t n = (size_t)(r1 - r0) * cols, off = (size_t)r0 * cols;
    return q.parallel_for(sycl::range<2>(3, n), [=](sycl::id<2> id) { if (a[id[0] * ps + off + id[1]] != v) bump(cnt); });
}
// the listed (tail) rows of three planes: not BF16 zero
sycl::event tails_nonzero(sycl::queue &q, const uint16_t *a, size_t ps, const int32_t *rows, int nrows, int cols, int32_t *cnt) {
    return q.parallel_for(sycl::range<2>((size_t)nrows * 3, (size_t)cols), [=](sycl::id<2> id) {
        const int i = (int)(id[0] / 3), p = (int)(id[0] % 3);
        if (a[(size_t)p * ps + (size_t)rows[i] * cols + id[1]] != 0) bump(cnt);
    });
}
// S words outside the rows [0, npd) of the segment-sum slabs an XS stage owns (gate|up: ngu slabs of prs rows x gcols,
// down: ndn slabs x dcols; n = 0 for an FK stage) that differ from the poison word
sycl::event s_untouched(sycl::queue &q, const uint32_t *S, size_t n, uint32_t pw, size_t gn, int gcols, size_t dn, int dcols, int prs, int npd, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const bool own = (i < gn && (int)((i / (size_t)gcols) % (size_t)prs) < npd) || (i < dn && (int)((i / (size_t)dcols) % (size_t)prs) < npd);
        if (!own && S[i] != pw) bump(cnt);
    });
}

// ---- routings (bench_wide_moe's generators and seeds) ----
void pick_distinct(std::vector<int32_t> &ids, int t, std::mt19937 &rng, std::vector<int> fixed = {}) {
    std::vector<int> pool(NE);
    std::iota(pool.begin(), pool.end(), 0);
    int k = 0;
    for (int f : fixed) { ids[(size_t)t * KU + k++] = f; pool.erase(std::find(pool.begin(), pool.end(), f)); }
    for (; k < KU; ++k) {
        const int j = (int)(rng() % pool.size());
        ids[(size_t)t * KU + k] = pool[j];
        pool.erase(pool.begin() + j);
    }
}
std::vector<int32_t> realize(std::vector<int> left, int ntok) {
    std::vector<int32_t> ids((size_t)ntok * KU);
    for (int t = 0; t < ntok; ++t) {
        std::vector<int> ord(NE);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return left[a] > left[b]; });
        for (int k = 0; k < KU; ++k) {
            if (left[ord[k]] <= 0) throw std::runtime_error("realize: counts not realizable");
            --left[ord[k]];
            ids[(size_t)t * KU + k] = (17 * ord[k] + 3) % NE;
        }
    }
    return ids;
}
std::vector<int32_t> make_route(int kind, int B, std::mt19937 &rng, double skew) {
    std::vector<int32_t> ids((size_t)B * KU);
    switch (kind) {
    case R_SKEWED: {
        std::vector<double> wv(NE);
        for (int e = 0; e < NE; ++e) wv[e] = 1.0 / std::pow(1.0 + (double)((53 * e) % NE), skew);
        for (int t = 0; t < B; ++t) {
            std::vector<double> left = wv;
            for (int k = 0; k < KU; ++k) {
                std::discrete_distribution<int> pick(left.begin(), left.end());
                const int e = pick(rng);
                left[e] = 0.0;
                ids[(size_t)t * KU + k] = e;
            }
        }
        return ids;
    }
    case R_HOT:
        for (int t = 0; t < B; ++t) pick_distinct(ids, t, rng, {7});
        return ids;
    case R_IDENTICAL: {
        std::vector<int32_t> one(KU);
        pick_distinct(one, 0, rng);
        for (int t = 0; t < B; ++t) std::copy(one.begin(), one.end(), ids.begin() + (size_t)t * KU);
        return ids;
    }
    case R_WORSTPAD: {
        std::vector<int> left(NE, 0);
        int rem = B * KU;
        for (int e = 0; e < NE && rem > 0; ++e) { left[e] = std::min({5, B, rem}); rem -= left[e]; }
        return realize(left, B);
    }
    case R_DISPERSED:
        for (int t = 0; t < B; ++t)
            for (int k = 0; k < KU; ++k) ids[(size_t)t * KU + k] = (t * 13 + k * (NE / KU)) % NE;
        return ids;
    case R_INVALID: {
        for (int t = 0; t < B; ++t) pick_distinct(ids, t, rng);
        ids[0] = -1;
        ids[(size_t)KU] = NE;
        ids[(size_t)2 * KU + KU / 2] = -1;
        ids[(size_t)3 * KU + KU / 2] = NE + 5;
        for (int k = 0; k < KU; ++k) ids[(size_t)4 * KU + k] = k & 1 ? NE : -1;
        return ids;
    }
    default:
        for (int t = 0; t < B; ++t) pick_distinct(ids, t, rng);
        return ids;
    }
}
// moe_group's grouping and the wide plan on the host (moe_wide_plan.hpp, as the device planner)
struct HostPlan { int nch = 0, nv = 0, npd = 0, unique = 0, m[9] = {0}; std::vector<int32_t> cexp, cs0, cn, cp0, spad, spos, tails; };
HostPlan host_plan(const std::vector<int32_t> &ids) {
    const int K = (int)ids.size();
    std::vector<int32_t> cnt(NE, 0), slots;
    for (int e = 0; e < NE; ++e)
        for (int s = 0; s < K; ++s)
            if (ids[s] == e) { ++cnt[e]; slots.push_back(s); }
    slots.resize(K, -1);
    HostPlan h;
    const int cb = xw::chunk_bound(K, NE);
    h.cexp.assign(cb, -7); h.cs0.assign(cb, -7); h.cn.assign(cb, -7); h.cp0.assign(cb, -7);
    h.spad.assign(K, -7); h.spos.assign(K, -7);
    xw::Plan w{nullptr, h.cexp.data(), h.cs0.data(), h.cn.data(), h.cp0.data(), h.spad.data(), h.spos.data()};
    for (int s = 0; s < K; ++s) xw::plan_invalid(w, ids.data(), s, NE);
    int start = 0, c0 = 0, p0 = 0;
    for (int e = 0; e < NE; ++e) {
        if (cnt[e] > 0) xw::plan_expert(w, e, cnt[e], start, c0, p0, slots.data());
        start += cnt[e]; c0 += xw::chunks_of(cnt[e]); p0 += xw::padded_of(cnt[e]);
        h.unique += cnt[e] > 0;
    }
    h.nch = c0; h.nv = start; h.npd = p0;
    for (int t = 0; t < c0; ++t) {
        ++h.m[xw::body_rows(h.cn[t])];
        for (int r = h.cn[t]; r < xw::body_rows(h.cn[t]); ++r) h.tails.push_back(h.cp0[t] + r);
    }
    return h;
}
uint64_t digest(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    uint64_t h = 0x9E3779B97F4A7C15ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h ^= w;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
    }
    for (; i < n; ++i) { h ^= b[i]; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 29; }
    h ^= (uint64_t)n;
    h *= 0xFF51AFD7ED558CCDull;
    return h ^ (h >> 33);
}
template <class KN> bool kinfo(Device &d, const char *label) {
    bool ok = true;
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        std::printf("R. %-34s", label);
        try { std::printf(" arguments %u", k.get_info<sycl::info::kernel::num_args>()); } catch (const std::exception &) { std::printf(" arguments n/a"); }
        try { std::printf("  private %zu B", k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev)); } catch (const std::exception &) { std::printf("  private n/a"); }
        try {
            if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
                const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
                std::printf("  spill %zu B", spill);
                ok = spill == 0;
            } else { std::printf("  spill n/a"); ok = false; }
        } catch (const std::exception &) { std::printf("  spill n/a"); ok = false; }
        std::printf("\n");
    } catch (const std::exception &e) { std::printf("R. %s: kernel query failed (%s)\n", label, e.what()); return false; }
    return ok;
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n ? (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0.0;
}
struct Stat { double base_med = 0, base_min = 0, arm_med = 0, arm_min = 0, gain = 0, pct = 0; int wins = 0, rounds = 0; bool ok = false, measured = false; };
} // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: bench_wide_moe_v2 <model.gguf> <card>\n"); return 2; }
    try {
        const int NL = envi("BENCH_NL", NLMAX), ITERS = envi("BENCH_ITERS", 10), ROUNDS = envi("BENCH_ROUNDS", 8);
        const bool exact = envi("BENCH_EXACT", 1) != 0, speed = envi("BENCH_SPEED", 1) != 0, dig = envi("BENCH_DIGEST", 1) != 0;
        const bool ph1 = envi("BENCH_PHASE1", 1) != 0, ph2 = envi("BENCH_PHASE2", 1) != 0;
        const char *hc = std::getenv("BENCH_HCHECK");
        const bool hall = hc && std::strcmp(hc, "all") == 0;
        const double skew = std::getenv("BENCH_SKEW") ? std::atof(std::getenv("BENCH_SKEW")) : 1.2;
        if (NL < 1 || NL > NLMAX || ITERS < 1 || ROUNDS < 2 || !std::isfinite(skew) || !(skew > 0.0))
            throw std::runtime_error("BENCH_NL 1-20, BENCH_ITERS >= 1, BENCH_ROUNDS >= 2, finite BENCH_SKEW > 0");
        if (!exact && !speed) throw std::runtime_error("BENCH_EXACT=0 and BENCH_SPEED=0: nothing to run");
        std::vector<int> sbs; // distinct speed sizes (BENCH_SPEED_BS=16,16 measures B 16 once)
        for (int B : envlist("BENCH_SPEED_BS", {16, 32}, 9, BMAX))
            if (std::find(sbs.begin(), sbs.end(), B) == sbs.end()) sbs.push_back(B);
        // exactness shapes (the 15 distinct defaults are required for a verdict; "full" includes them)
        struct Shp { int B, r; };
        const std::vector<Shp> xdefault = {{16, R_RANDOM}, {16, R_SKEWED},  {32, R_RANDOM},  {32, R_SKEWED}, {9, R_RANDOM},
                                           {9, R_INVALID}, {15, R_RANDOM},  {15, R_SKEWED},  {17, R_RANDOM}, {17, R_SKEWED},
                                           {31, R_RANDOM}, {31, R_SKEWED},  {16, R_HOT},     {32, R_WORSTPAD}, {32, R_IDENTICAL}};
        std::set<std::pair<int, int>> xreq;
        for (const Shp &x : xdefault) xreq.insert({x.B, x.r});
        if (xreq.size() != 15) throw std::runtime_error("internal: the default exactness shapes are not 15 distinct keys");
        std::vector<Shp> xshapes;
        {
            const std::string xs = envs("BENCH_EXACT_SHAPES", "");
            if (xs.empty()) xshapes = xdefault;
            else if (xs == "full") {
                for (int B : {9, 15, 16, 17, 24, 31, 32})
                    for (int r = 0; r < R_N; ++r) xshapes.push_back({B, r});
            } else
                for (const std::string &t : split_list(xs)) {
                    const size_t c = t.find(':');
                    const int B = c == std::string::npos ? 0 : std::atoi(t.substr(0, c).c_str());
                    int r = -1;
                    for (int i = 0; i < R_N && c != std::string::npos; ++i)
                        if (t.substr(c + 1) == rname[i]) r = i;
                    if (B < 9 || B > BMAX || r < 0) throw std::runtime_error("BENCH_EXACT_SHAPES: full or B:route,... (B 9-32, route random|skewed|hot|identical|worstpad|dispersed|invalid)");
                    xshapes.push_back({B, r});
                }
        }
#ifdef INK_NO_FMA
        std::puts("M. build mode=INK_NO_FMA");
#else
        std::puts("M. build mode=fma");
#endif
        // ---- M. the model ----
        GGUF gf(argv[1]);
        {
            const std::string a = "inkling2.";
            const long ne_ = (long)gf.i(a + "expert_count"), nu_ = (long)gf.i(a + "expert_used_count");
            const long ff_ = (long)gf.i(a + "expert_feed_forward_length"), em_ = (long)gf.i(a + "embedding_length");
            const float sb = (float)gf.f(a + "activation.situ_beta"), sl = (float)gf.f(a + "activation.situ_linear_beta");
            if (ne_ != NE || nu_ != KU || ff_ != NFF || em_ != E || sb != 4.0f || sl != 25.0f)
                throw std::runtime_error("model metadata: experts " + std::to_string(ne_) + " used " + std::to_string(nu_) + " ff " + std::to_string(ff_) +
                                         " embd " + std::to_string(em_) + " (expected 128 / 8 / 1152 / 2304 / SITU 4 / 25)");
            std::printf("M. metadata: %d experts, %d used, %d x %d, SITU beta %.0f, linear beta %.0f\n", NE, KU, E, NFF, sb, sl);
        }
        const float situ_beta = 4.0f, situ_lbeta = 25.0f;
        BenchAsync async;
        Device d(std::atoi(argv[2]));
        {
            auto handler = [&async](sycl::exception_list list) { async(list); };
            if (d.q.has_property<sycl::property::queue::enable_profiling>())
                d.q = sycl::queue(d.ctx, d.dev, handler, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
            else d.q = sycl::queue(d.ctx, d.dev, handler, sycl::property_list{sycl::property::queue::in_order{}});
        }
        auto drain = [&]() { d.q.wait_and_throw(); async.check(); };
        std::printf("M. card %s (%s)\n", argv[2], d.name().c_str());
        Weights wt;
        wt.upload(d, gf, false);
        drain();
        auto views = planarize(d, gf, wt, false);
        drain();
        std::vector<WView> gu(NLMAX), dn(NLMAX);
        std::vector<const float *> gus(NLMAX), dns(NLMAX);
        auto scale = [&](int l, const char *what) -> const float * {
            const std::string nm = "blk." + std::to_string(l) + "." + what;
            const auto it = views.find(nm);
            if (it == views.end() || !it->second.t || !it->second.p) throw std::runtime_error(nm + ": missing (the experts need all 40 F32 rank-1 [128] scales)");
            const WView &v = it->second;
            if (v.t->type != G_F32 || v.kind != K_RAW || v.t->n_dims != 1 || v.t->ne[0] != NE || v.t->nel() != NE)
                throw std::runtime_error(nm + ": not F32 rank-1 [128] in the file layout");
            std::vector<float> h(NE);
            get_w(d.q, async, h.data(), reinterpret_cast<const float *>(v.p), (size_t)NE);
            for (float f : h)
                if (!std::isfinite(f)) throw std::runtime_error(nm + ": a scale is not finite");
            return reinterpret_cast<const float *>(v.p);
        };
        for (int l = 0; l < NLMAX; ++l) {
            gus[l] = scale(l, "ffn_gate_up_exps.scale");
            dns[l] = scale(l, "ffn_down_exps.scale");
        }
        for (int l = 0; l < NL; ++l) {
            gu[l] = views.at("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
            dn[l] = views.at("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            if (gu[l].kind != K_NVFP4P || dn[l].kind != K_NVFP4P || gu[l].t->n_dims != 3 || dn[l].t->n_dims != 3 ||
                gu[l].t->ne[0] != E || gu[l].t->ne[1] != 2 * NFF || gu[l].t->ne[2] != NE || gu[l].t->ne[3] != 1 ||
                dn[l].t->ne[0] != NFF || dn[l].t->ne[1] != E || dn[l].t->ne[2] != NE || dn[l].t->ne[3] != 1)
                throw std::runtime_error("layer " + std::to_string(l) + " is not rank-3 NVFP4 (2304, 2304, 128) / (1152, 2304, 128)");
        }
        std::printf("M. layers 0-%d: NVFP4 gate|up and down; all 40 F32 scales are rank-1 [128] and finite\n", NL - 1);
        const size_t gub = gu[0].rb * (size_t)gu[0].t->ne[1], dnb = dn[0].rb * (size_t)dn[0].t->ne[1];
        {
            uint8_t *tmp = d.alloc<uint8_t>(std::max(gub, dnb));
            for (int l = 0; l < NL; ++l) {
                xm::repack_tiles(d.q, const_cast<uint8_t *>(gu[l].p), gu[l].rb, 2 * NFF, E, NE, tmp);
                xm::repack_tiles(d.q, const_cast<uint8_t *>(dn[l].p), dn[l].rb, E, NFF, NE, tmp);
            }
            drain();
            d.release(tmp);
        }

        // ---- buffers ----
        std::mt19937 rng(12);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx((size_t)BMAX * E), hw(KM);
        for (size_t i = 0; i < hx.size(); ++i) {
            float v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
            if (i % 257 == 3) v = -0.0f;
            else if (i % 257 == 11) v = std::ldexp(1.0f, -140);
            hx[i] = v;
        }
        for (auto &v : hw) v = 0.03125f + (float)(rng() % 1000) * 0.0009765625f;
        float *dx = d.alloc<float>(hx.size()), *dw = d.alloc<float>(KM);
        put_w(d.q, async, dx, hx.data(), hx.size());
        put_w(d.q, async, dw, hw.data(), (size_t)KM);
        int32_t *dids = d.alloc<int32_t>(KM), *cnt = d.alloc<int32_t>(16), *dtails = d.alloc<int32_t>((size_t)KM * 8);
        MoeGroups grp;
        grp.alloc(d, NE, KM);
        grp.sloc = d.alloc<int32_t>(KM);
        xm::Super xst;
        xst.alloc(d, NE, KM, 4);
        const int tmax = MoeGroups::max_tiles(NE, KM);
        uint16_t *Pi = d.alloc<uint16_t>((size_t)tmax * 3 * MOE_TS * E), *Hi = d.alloc<uint16_t>((size_t)tmax * 3 * MOE_TS * NFF);
        // timed scratch: production carving (P, Hp, S in one span, plan in its own arrays)
        const xw::Wide::Ledger lw = xw::Wide::ledger(NE, KM, E, NFF);
        const size_t wspan = (lw.P + 255) / 256 * 256 + (lw.Hp + 255) / 256 * 256 + lw.S;
        uint8_t *wraw = d.alloc<uint8_t>(wspan + 256);
        uint8_t *wbase = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(wraw) + 255) / 256 * 256);
        xw::Wide wd;
        wd.carve(d, NE, KM, E, NFF, wbase, wspan);
        // exactness scratch: P, Hp and S in separate guarded allocations
        GBuf wgp = galloc(d, lw.P), wgh = galloc(d, lw.Hp), wgs = galloc(d, lw.S);
        xw::Wide wx;
        wx.shape(NE, KM, E, NFF);
        wx.alloc_meta(d);
        wx.P = reinterpret_cast<uint16_t *>(wgp.base); wx.Hp = reinterpret_cast<uint16_t *>(wgh.base); wx.S = reinterpret_cast<float *>(wgs.base);
        const int cap = xw::padded_bound(KM); // rows per part of P / Hp
        uint16_t *Pref = d.alloc<uint16_t>(3 * wx.pp), *Href = d.alloc<uint16_t>(3 * wx.hpp);
        float *Yraw[3], *Y[3]; // 0 prompt, 1 baseline, 2 the config under test
        for (int a = 0; a < 3; ++a) { Yraw[a] = d.alloc<float>((size_t)KM * E + 2 * GUARD); Y[a] = Yraw[a] + GUARD; }

        // ---- the chains ----
        using Ev = xw::Events;
        auto chain_prompt = [&](int l, int B) { // the engine's path past 8 tokens without INK_WIDE_MULTI (XProd2)
            const int K = B * KU, tiles = MoeGroups::max_tiles(NE, K), stb = xm::Super::bound(NE, K, 4);
            const xm::ActOp aop{gus[l], situ_beta, situ_lbeta};
            moe_group(d.q, dids, K, NE, grp);
            xm::super_tiles(d.q, grp, NE, xst);
            xm::split_gather8(d.q, grp, tiles, dx, E, KU, E, Pi);
            xm::prod2<4, 4, 4, 0>(d.q, gu[l].p, gub, E, NFF, NFF / 16, grp, xst, stb, Pi, aop, Hi, nullptr, 0);
            xm::prod2<4, 4, 4, 1>(d.q, dn[l].p, dnb, NFF, NFF, E / 32, grp, xst, stb, Hi, aop, nullptr, Y[0], E);
        };
        auto chain_v2 = [&](xw::Wide &w, int l, int B, int g, int dv, float *yk, Ev *ev) {
            xw2::moe_wide_v2(d.q, dids, B, KU, NE, grp, w, dx, E, gu[l].p, gub, dn[l].p, dnb, xm::ActOp{gus[l], situ_beta, situ_lbeta}, yk, E,
                             cfg_of(g, dv), true, ev);
        };
        auto poison_group = [&](uint8_t p) {
            d.q.memset(grp.count, p, 4); d.q.memset(grp.exp, p, NE * 4); d.q.memset(grp.off, p, (NE + 1) * 4);
            d.q.memset(grp.slots, p, (size_t)KM * 4); d.q.memset(grp.ecount, p, NE * 4); d.q.memset(grp.ntiles, p, 4);
            d.q.memset(grp.tile_exp, p, (size_t)tmax * 4); d.q.memset(grp.tile_s0, p, (size_t)tmax * 4); d.q.memset(grp.tile_n, p, (size_t)tmax * 4);
            d.q.memset(grp.sloc, p, (size_t)KM * 4);
        };
        auto poison_plan = [&](xw::Wide &w, uint8_t p) {
            const int cb = xw::chunk_bound(KM, NE);
            d.q.memset(w.p.count, p, xw::C_N * 4);
            d.q.memset(w.p.cexp, p, (size_t)cb * 4); d.q.memset(w.p.cs0, p, (size_t)cb * 4);
            d.q.memset(w.p.cn, p, (size_t)cb * 4); d.q.memset(w.p.cp0, p, (size_t)cb * 4);
            d.q.memset(w.p.spad, p, (size_t)KM * 4); d.q.memset(w.p.spos, p, (size_t)KM * 4);
        };

        // ---- R. resources ----
        bool clean_g[GU_N], clean_d[DN_N];
        clean_g[GU_XS1] = kinfo<xw::XSmall3W<0>>(d, "xs1 gate|up xw::XSmall3W<0>");
        clean_g[GU_XS4] = kinfo<xw2::XSmall3W<0, 4>>(d, "xs4 gate|up xw2::XSmall3W<0,4>");
        clean_g[GU_FK1] = kinfo<xw2::XFullWide<0, 1>>(d, "fk1 gate|up xw2::XFullWide<0,1>");
        clean_g[GU_FK4] = kinfo<xw2::XFullWide<0, 4>>(d, "fk4 gate|up xw2::XFullWide<0,4>");
        clean_d[DN_XS1] = kinfo<xw::XSmall3W<1>>(d, "xs1 down xw::XSmall3W<1>");
        clean_d[DN_XS4] = kinfo<xw2::XSmall3W<1, 4>>(d, "xs4 down xw2::XSmall3W<1,4>");
        clean_d[DN_FK1B2] = kinfo<xw2::XFullWide<1, 1, 2>>(d, "fk1b2 down xw2::XFullWide<1,1,2>");
        clean_d[DN_FK1B1] = kinfo<xw2::XFullWide<1, 1, 1>>(d, "fk1b1 down xw2::XFullWide<1,1,1>");
        clean_d[DN_FK4B2] = kinfo<xw2::XFullWide<1, 4, 2>>(d, "fk4b2 down xw2::XFullWide<1,4,2>");
        clean_d[DN_FK4B1] = kinfo<xw2::XFullWide<1, 4, 1>>(d, "fk4b1 down xw2::XFullWide<1,4,1>");
        kinfo<xm::XProd2<4, 4, 4, 0>>(d, "prompt prod2<4,4,4,0> gate|up");
        kinfo<xm::XProd2<4, 4, 4, 1>>(d, "prompt prod2<4,4,4,1> down");

        // ---- A. exactness ----
        std::set<std::pair<int, int>> xdone; // (B, route) keys checked over all NL layers with no difference
        long ndig = 0, ndig2 = 0;            // digest (prompt yk) and digest2 (baseline Hp) lines printed
        if (exact) {
            std::printf("A. %zu shapes x layers 0-%d: prompt (XProd2) anchors the baseline; %d gate|up x %d down configs vs the baseline: yk (valid, "
                        "invalid poison, red zones), Hp / P 3 planes (rows, tails, capacity), S untouched rows, guards, plan\n",
                        xshapes.size(), NL - 1, GU_N, DN_N);
            long total = 0;
            std::vector<float> yh((size_t)KM * E);
            std::vector<uint16_t> hh(3 * wx.hpp);
            const uint8_t PY_PROMPT = 0xA5;
            for (const Shp &sh : xshapes) {
                const int B = sh.B, r = sh.r, K = B * KU, prs = xw::Wide::prs_of(K);
                std::mt19937 rr(4000u + 64u * (unsigned)B + (unsigned)r);
                const std::vector<int32_t> ids = make_route(r, B, rr, skew);
                put_w(d.q, async, dids, ids.data(), (size_t)K);
                const HostPlan hp = host_plan(ids);
                if (!hp.tails.empty()) put_w(d.q, async, dtails, hp.tails.data(), hp.tails.size());
                long dcfg[GU_N][DN_N] = {{0}};
                long dprompt = 0, dbase = 0;
                for (int l = 0; l < NL; ++l) {
                    // the prompt path's yk (XProd2), poisoned independently
                    d.q.memset(Yraw[0], PY_PROMPT, ((size_t)KM * E + 2 * GUARD) * 4);
                    d.q.memset(Pi, 0x96, (size_t)tmax * 3 * MOE_TS * E * 2);
                    d.q.memset(Hi, 0x97, (size_t)tmax * 3 * MOE_TS * NFF * 2);
                    poison_group(0x98);
                    {
                        const int stn = xm::Super::bound(NE, KM, 4);
                        d.q.memset(xst.t0, 0x99, (size_t)stn * 4); d.q.memset(xst.n, 0x99, (size_t)stn * 4); d.q.memset(xst.count, 0x99, 4);
                    }
                    drain();
                    chain_prompt(l, B);
                    drain();
                    for (int g = 0; g < GU_N; ++g)
                        for (int dv = 0; dv < DN_N; ++dv) {
                            const int ci = g * DN_N + dv, slot = ci == 0 ? 1 : 2;
                            const uint8_t py = (uint8_t)(0xB0 + ci), sp = (uint8_t)(0x40 + ci), mp = (uint8_t)(0xE0 + ci), gp = (uint8_t)(0x60 + ci);
                            const uint16_t sp16 = (uint16_t)(sp | (uint16_t)(sp << 8));
                            uint32_t pw, sw, ppw, pbw;
                            std::memset(&pw, py, 4); std::memset(&sw, sp, 4); std::memset(&ppw, PY_PROMPT, 4); std::memset(&pbw, 0xB0, 4);
                            d.q.memset(Yraw[slot], py, ((size_t)KM * E + 2 * GUARD) * 4);
                            d.q.memset(wgp.raw, sp, wgp.total); d.q.memset(wgh.raw, sp, wgh.total); d.q.memset(wgs.raw, sp, wgs.total);
                            poison_plan(wx, mp);
                            poison_group(gp);
                            drain();
                            chain_v2(wx, l, B, g, dv, Y[slot], nullptr);
                            drain();
                            // one counter per check: 0 yk, 1 yk red zones, 2 Hp rows, 3 Hp capacity, 4 P rows, 5 P capacity,
                            // 6 guards, 7 S outside owned rows, 8 tails (baseline), 9 yk vs prompt (baseline), 10 the prompt
                            // oracle's red zones (baseline). Red zones of a yk buffer: the GUARD words before it and all of
                            // [K E, KM E + GUARD) after its row 0 (the inactive rows through the physical guard).
                            const size_t ysuf = ((size_t)(KM - K) * E + GUARD) * 4;
                            d.q.memset(cnt, 0, 16 * 4);
                            if (ci == 0) {
                                diff_count_y(d.q, Y[0], Y[1], dids, K, NE, E, ppw, pw, cnt + 9);
                                ne_bytes(d.q, reinterpret_cast<const uint8_t *>(Yraw[0]), GUARD * 4, PY_PROMPT, cnt + 10);
                                ne_bytes(d.q, reinterpret_cast<const uint8_t *>(Y[0] + (size_t)K * E), ysuf, PY_PROMPT, cnt + 10);
                            } else {
                                diff_count_y(d.q, Y[1], Y[2], dids, K, NE, E, pbw, pw, cnt + 0);
                                diff_planes(d.q, Href, wx.Hp, wx.hpp, hp.npd, NFF, cnt + 2);
                                diff_planes(d.q, Pref, wx.P, wx.pp, hp.npd, E, cnt + 4);
                            }
                            ne_bytes(d.q, reinterpret_cast<const uint8_t *>(Yraw[slot]), GUARD * 4, py, cnt + 1);
                            ne_bytes(d.q, reinterpret_cast<const uint8_t *>(Y[slot] + (size_t)K * E), ysuf, py, cnt + 1);
                            if (hp.npd < cap) {
                                ne_planes(d.q, wx.Hp, wx.hpp, hp.npd, cap, NFF, sp16, cnt + 3);
                                ne_planes(d.q, wx.P, wx.pp, hp.npd, cap, E, sp16, cnt + 5);
                            }
                            for (const GBuf *gb : {&wgp, &wgh, &wgs}) {
                                ne_bytes(d.q, gb->raw, gb->lead, sp, cnt + 6);
                                ne_bytes(d.q, gb->base + gb->bytes, gb->tail, sp, cnt + 6);
                            }
                            const xw2::Config c = cfg_of(g, dv);
                            const size_t gn = c.gu == xw2::XS ? (size_t)NSG * prs * 2 * NFF : 0, dn_ = c.dn == xw2::XS ? (size_t)NSD * prs * E : 0;
                            s_untouched(d.q, reinterpret_cast<const uint32_t *>(wx.S), lw.S / 4, sw, gn, 2 * NFF, dn_, E, prs, hp.npd, cnt + 7);
                            if (ci == 0 && !hp.tails.empty()) {
                                tails_nonzero(d.q, wx.Hp, wx.hpp, dtails, (int)hp.tails.size(), NFF, cnt + 8);
                                tails_nonzero(d.q, wx.P, wx.pp, dtails, (int)hp.tails.size(), E, cnt + 8);
                            }
                            int32_t cv[16];
                            get_w(d.q, async, cv, cnt, 16);
                            int32_t c3[xw::C_N];
                            get_w(d.q, async, c3, wx.p.count, (size_t)xw::C_N);
                            long bad = 0;
                            for (int k = 0; k <= 8; ++k) bad += cv[k];
                            bad += c3[xw::C_CHUNKS] != hp.nch || c3[xw::C_VALID] != hp.nv || c3[xw::C_PADDED] != hp.npd;
                            if (ci == 0) {
                                dprompt += cv[9] + cv[10];
                                dbase += bad;
                                // the references for every other config, and the deep plan check
                                d.q.memcpy(Pref, wx.P, 3 * wx.pp * 2);
                                d.q.memcpy(Href, wx.Hp, 3 * wx.hpp * 2);
                                drain();
                                if (l == 0 || hall) {
                                    const int cb = xw::chunk_bound(KM, NE);
                                    int32_t meta_poison;
                                    std::memset(&meta_poison, mp, 4);
                                    std::vector<int32_t> v(cb);
                                    const int32_t *dvp[4] = {wx.p.cexp, wx.p.cs0, wx.p.cn, wx.p.cp0};
                                    const std::vector<int32_t> *hvp[4] = {&hp.cexp, &hp.cs0, &hp.cn, &hp.cp0};
                                    long pl = 0;
                                    for (int k = 0; k < 4; ++k) {
                                        get_w(d.q, async, v.data(), dvp[k], (size_t)cb);
                                        for (int t = 0; t < cb; ++t) pl += v[t] != (t < hp.nch ? (*hvp[k])[t] : meta_poison);
                                    }
                                    std::vector<int32_t> sm(KM), so(KM);
                                    get_w(d.q, async, sm.data(), wx.p.spad, (size_t)KM);
                                    get_w(d.q, async, so.data(), wx.p.spos, (size_t)KM);
                                    for (int s = 0; s < KM; ++s) pl += sm[s] != (s < K ? hp.spad[s] : meta_poison) || so[s] != (s < K ? hp.spos[s] : meta_poison);
                                    dbase += pl;
                                }
                            } else dcfg[g][dv] += bad;
                        }
                    if (dig) {
                        get_w(d.q, async, yh.data(), Y[0], (size_t)K * E);
                        std::printf("digest B=%02d %-9s L=%02d yk %016llx\n", B, rname[r], l, (unsigned long long)digest(yh.data(), (size_t)K * E * 4));
                        ++ndig;
                        get_w(d.q, async, hh.data(), Href, 3 * wx.hpp);
                        uint64_t hd = 0;
                        for (int p = 0; p < 3; ++p) hd ^= digest(hh.data() + (size_t)p * wx.hpp, (size_t)hp.npd * NFF * 2) * (uint64_t)(2 * p + 1);
                        std::printf("digest2 B=%02d %-9s L=%02d hp %016llx\n", B, rname[r], l, (unsigned long long)hd);
                        ++ndig2;
                    }
                }
                long dd = dprompt + dbase;
                std::string worst;
                for (int g = 0; g < GU_N; ++g)
                    for (int dv = 0; dv < DN_N; ++dv) {
                        dd += dcfg[g][dv];
                        if (dcfg[g][dv]) worst += std::string(" ") + guname[g] + "+" + dnname[dv] + "=" + std::to_string(dcfg[g][dv]);
                    }
                total += dd;
                if (!dd) xdone.insert({B, r});
                std::printf("A. B=%2d %-9s experts %3d chunks %3d padded %3d (M1/2/4/8 %d/%d/%d/%d): baseline vs prompt %ld, baseline checks %ld, "
                            "23 configs %ld%s -> %s\n",
                            B, rname[r], hp.unique, hp.nch, hp.npd, hp.m[1], hp.m[2], hp.m[4], hp.m[8], dprompt, dbase, dd - dprompt - dbase,
                            worst.c_str(), dd ? "DIFF" : "same bits");
            }
            drain(); // no asynchronous error may stand behind the verdict
            std::printf("A. %s: %ld differing words or guard/plan/poison faults; digests yk %ld hp %ld (expected %zu shapes x %d layers = %zu each%s)\n",
                        total ? "DIFF" : "EXACT", total, ndig, ndig2, xshapes.size(), NL, dig ? xshapes.size() * NL : (size_t)0, dig ? "" : ", BENCH_DIGEST=0");
            if (total) return 1;
        }
        if (!speed) {
            drain();
            std::printf("B. NO VERDICT (diagnostic): speed disabled\n");
            return 5;
        }

        // ---- B. speed ----
        std::vector<Arm> arms = {{"baseline", GU_XS1, DN_XS1}};
        const std::vector<Arm> p1all = {{"pf4_gu", GU_XS4, DN_XS1},       {"pf4_dn", GU_XS1, DN_XS4},       {"fk1_gu", GU_FK1, DN_XS1},
                                        {"fk1_dn_b2", GU_XS1, DN_FK1B2}, {"fk1_dn_b1", GU_XS1, DN_FK1B1}, {"fk4_gu", GU_FK4, DN_XS1},
                                        {"fk4_dn_b2", GU_XS1, DN_FK4B2}, {"fk4_dn_b1", GU_XS1, DN_FK4B1}};
        std::vector<int> phase1;
        {
            const std::vector<std::string> want = split_list(envs("BENCH_ARMS", ""));
            for (const Arm &a : p1all)
                if (ph1 && (want.empty() || std::find(want.begin(), want.end(), a.name) != want.end())) { phase1.push_back((int)arms.size()); arms.push_back(a); }
        }
        constexpr int NARM_MAX = 16;
        const size_t layerC = (size_t)BMAX * E;
        std::array<float *, NARM_MAX> Yt{}, Ctraw{}, Ct{};
        for (int a = 0; a < NARM_MAX; ++a) {
            Yt[a] = d.alloc<float>((size_t)KM * E);
            Ctraw[a] = d.alloc<float>((size_t)NLMAX * layerC + 2 * GUARD);
            Ct[a] = Ctraw[a] + GUARD;
        }
        const size_t FN = (size_t)4 << 20; // the follower: a 16 MiB plain read (uint32), one of four buffers in turn
        std::vector<uint32_t *> fb(4);
        for (auto &b : fb) { b = d.alloc<uint32_t>(FN); d.q.memset(b, 1, FN * 4); }
        uint32_t *fo = d.alloc<uint32_t>(FN / 256);
        drain();
        auto follower = [&](int i) {
            const uint32_t *buf = fb[i & 3];
            return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
                uint32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += buf[base + k * 16 + sg.get_local_id()[0]];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
                if (sg.leader()) fo[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
            });
        };
        auto flat_combine = [&](int l, int B, const float *y, float *out, Ev *ev) {
            const float *des = dns[l], *wv = dw;
            const int32_t *idv = dids;
            const sycl::event e = d.q.parallel_for(sycl::range<2>((size_t)B, (size_t)E), [=](sycl::id<2> id) {
                const int t = (int)id[0], c = (int)id[1];
                out[(size_t)t * E + c] = fz::combine(y, des, idv, wv, KU, E, t, c);
            });
            if (ev) ev->emplace_back("moe_combine_flat", e);
        };
        auto app = [&](int ai, int B, int it, Ev *ev) {
            const Arm &a = arms[ai];
            for (int l = 0; l < NL; ++l) {
                chain_v2(wd, l, B, a.g, a.d, Yt[ai], ev);
                flat_combine(l, B, Yt[ai], Ct[ai] + (size_t)l * layerC, ev);
                const sycl::event f = follower(it * NL + l);
                if (ev) ev->emplace_back("follower", f);
            }
        };
        auto slot_us = [&](int ai, int B) {
            const double t0 = now_s();
            for (int i = 0; i < ITERS; ++i) app(ai, B, i, nullptr);
            drain();
            return (now_s() - t0) / ((double)ITERS * NL) * 1e6;
        };
        const bool prof = d.q.has_property<sycl::property::queue::enable_profiling>();
        std::vector<std::pair<int, int>> sshapes; // (B, route)
        for (int B : sbs)
            for (int r : {(int)R_RANDOM, (int)R_SKEWED}) sshapes.push_back({B, r});
        auto is_main = [](int B, int r) { return (B == 16 || B == 32) && (r == R_RANDOM || r == R_SKEWED); };
        // Qualification: the four distinct main speed keys; all 15 distinct default exactness keys EXACT over all 20 layers,
        // with one yk and one hp digest line per (shape, layer) (BENCH_DIGEST=1); unprofiled; even BENCH_ROUNDS >= 4.
        const std::set<std::pair<int, int>> main_keys = {{16, R_RANDOM}, {16, R_SKEWED}, {32, R_RANDOM}, {32, R_SKEWED}};
        const std::set<std::pair<int, int>> skeys(sshapes.begin(), sshapes.end());
        const bool all_main = std::includes(skeys.begin(), skeys.end(), main_keys.begin(), main_keys.end());
        const long xreq_done = std::count_if(xreq.begin(), xreq.end(), [&](const std::pair<int, int> &k) { return xdone.count(k) > 0; });
        const bool all_exact = xreq_done == (long)xreq.size();
        const bool digests = dig && ndig == (long)(xshapes.size() * NL) && ndig2 == ndig;
        const bool qualifying = !prof && exact && NL == NLMAX && all_main && all_exact && digests && ROUNDS >= 4 && ROUNDS % 2 == 0;
        std::map<std::pair<int, int>, std::map<int, Stat>> stats; // (B, route) -> arm -> stat
        long output_faults = 0;
        auto run_phase = [&](const std::vector<int> &pa, const char *label) {
            if (pa.empty()) return;
            std::printf("B. %s: %zu arms vs baseline, layers 0-%d, %d rounds x %d apps per slot%s\n", label, pa.size(), NL - 1, ROUNDS, ITERS,
                        prof ? " (profiled diagnostic)" : "");
            for (auto [B, r] : sshapes) {
                std::mt19937 rr(9000u + 64u * (unsigned)B + (unsigned)r);
                const std::vector<int32_t> ids = make_route(r, B, rr, skew);
                put_w(d.q, async, dids, ids.data(), ids.size());
                const HostPlan hp = host_plan(ids);
                std::vector<int> all = {0};
                all.insert(all.end(), pa.begin(), pa.end());
                for (int ai : all) d.q.memset(Ctraw[ai], 0x91 + ai, ((size_t)NLMAX * layerC + 2 * GUARD) * 4);
                drain();
                for (int i = 0; i < 2; ++i)
                    for (int ai : all) app(ai, B, i, nullptr);
                drain();
                std::map<int, std::vector<double>> ub, ua, gn;
                std::map<int, int> wins;
                for (int rnd = 0; rnd < ROUNDS; ++rnd)
                    for (int ai : pa) {
                        double u0, u1;
                        if (rnd & 1) { u1 = slot_us(ai, B); u0 = slot_us(0, B); }
                        else { u0 = slot_us(0, B); u1 = slot_us(ai, B); }
                        ub[ai].push_back(u0); ua[ai].push_back(u1); gn[ai].push_back(u0 - u1);
                        wins[ai] += u1 < u0;
                    }
                std::printf("B. B=%d %-7s experts %d chunks %d padded %d (M1/2/4/8 %d/%d/%d/%d)\n", B, rname[r], hp.unique, hp.nch, hp.npd, hp.m[1], hp.m[2],
                            hp.m[4], hp.m[8]);
                for (int ai : pa) {
                    Stat s;
                    s.measured = true;
                    s.base_med = median(ub[ai]); s.base_min = *std::min_element(ub[ai].begin(), ub[ai].end());
                    s.arm_med = median(ua[ai]); s.arm_min = *std::min_element(ua[ai].begin(), ua[ai].end());
                    s.gain = median(gn[ai]); s.pct = 100.0 * s.gain / s.base_med; s.wins = wins[ai]; s.rounds = ROUNDS;
                    s.ok = r == R_RANDOM ? (s.gain >= std::max(5.0, 0.01 * s.base_med) && 4 * s.wins >= 3 * ROUNDS) : (s.gain >= -0.01 * s.base_med);
                    stats[{B, r}][ai] = s;
                    const Arm &a = arms[ai];
                    std::printf("   %-10s (%s+%s) baseline min/med %.1f/%.1f us, arm %.1f/%.1f | paired gain %+.1f us (%+.2f%%), faster %d/%d -> %s%s\n",
                                a.name.c_str(), guname[a.g], dnname[a.d], s.base_min, s.base_med, s.arm_min, s.arm_med, s.gain, s.pct, s.wins, ROUNDS,
                                s.ok ? "pass" : "fail", is_main(B, r) ? "" : " (diagnostic shape)");
                }
                // every layer's combine output against the baseline's, and the red zones (outside timing)
                long cf = 0;
                for (int ai : pa)
                    for (int l = 0; l < NL; ++l) {
                        d.q.memset(cnt, 0, 4);
                        diff_count_f(d.q, Ct[0] + (size_t)l * layerC, Ct[ai] + (size_t)l * layerC, (size_t)B * E, cnt);
                        int32_t n = 0;
                        get_w(d.q, async, &n, cnt, 1);
                        cf += n;
                    }
                // every word outside the NL layers' [0, B E) outputs keeps its poison: the GUARD words before, each
                // layer's slack [B E, BMAX E), and the unused layers through the physical guard after
                for (int ai : all) {
                    const uint8_t cp = (uint8_t)(0x91 + ai);
                    d.q.memset(cnt, 0, 4);
                    ne_bytes(d.q, reinterpret_cast<const uint8_t *>(Ctraw[ai]), GUARD * 4, cp, cnt);
                    if (B < BMAX)
                        for (int l = 0; l < NL; ++l)
                            ne_bytes(d.q, reinterpret_cast<const uint8_t *>(Ct[ai] + (size_t)l * layerC + (size_t)B * E), (layerC - (size_t)B * E) * 4, cp, cnt);
                    ne_bytes(d.q, reinterpret_cast<const uint8_t *>(Ct[ai] + (size_t)NL * layerC), ((size_t)(NLMAX - NL) * layerC + GUARD) * 4, cp, cnt);
                    int32_t n = 0;
                    get_w(d.q, async, &n, cnt, 1);
                    cf += n;
                }
                drain();
                output_faults += cf;
                std::printf("   combine observable: every layer/word vs baseline + red zones, layer slack and unused layers: %ld faults\n", cf);
                if (prof) {
                    namespace ep = sycl::info::event_profiling;
                    for (int ai : all) {
                        Ev ev;
                        app(ai, B, 0, &ev);
                        drain();
                        std::map<std::string, double> kt;
                        for (auto &[n, e] : ev) kt[n] += (e.get_profiling_info<ep::command_end>() - e.get_profiling_info<ep::command_start>()) * 1e-3;
                        std::printf("   P. %-10s us per layer:", arms[ai].name.c_str());
                        double sum = 0.0;
                        for (auto &[n, t] : kt) {
                            std::printf("  %s %.2f", n.c_str(), t / NL);
                            if (n != "follower") sum += t / NL;
                        }
                        std::printf("  (returned-event chain %.2f; moe_group pass 1 not returned)\n", sum);
                    }
                }
            }
        };
        run_phase(phase1, "phase 1 (stage components)");

        // ---- phase 2: chains ----
        auto sum_gain = [&](int ai, bool &safe) {
            double s = 0.0;
            safe = true;
            int seen = 0;
            for (auto &[key, m] : stats) {
                if (all_main && !is_main(key.first, key.second)) continue;
                const auto it = m.find(ai);
                if (it == m.end() || !it->second.measured) continue;
                ++seen;
                s += it->second.gain;
                safe &= it->second.gain >= -0.01 * it->second.base_med;
            }
            if (!seen) safe = false;
            return s;
        };
        auto arm_of = [&](const char *name) {
            for (size_t i = 0; i < arms.size(); ++i)
                if (arms[i].name == name) return (int)i;
            return -1;
        };
        auto pick_nb = [&](const char *b2, const char *b1, const char *pf) {
            const std::string fix = envs("BENCH_FK_NB", "auto");
            if (fix == "1" || fix == "2") return std::atoi(fix.c_str());
            if (fix != "auto") throw std::runtime_error("BENCH_FK_NB: auto, 1 or 2");
            const int i2 = arm_of(b2), i1 = arm_of(b1);
            bool s2 = false, s1 = false;
            const double g2 = i2 >= 0 ? sum_gain(i2, s2) : -1e30, g1 = i1 >= 0 ? sum_gain(i1, s1) : -1e30;
            const int nb = (i1 >= 0 && (i2 < 0 || g1 > g2)) ? 1 : 2;
            std::printf("B. %s down B tiles per sub-group: NB %d (phase-1 summed gain NB2 %.1f us, NB1 %.1f us)\n", pf, nb, i2 >= 0 ? g2 : 0.0, i1 >= 0 ? g1 : 0.0);
            return nb;
        };
        int hy_g = GU_XS1, hy_d = DN_XS1;
        {
            const std::string fix = envs("BENCH_HYBRID", "auto");
            if (fix != "auto") {
                const std::vector<std::string> p = split_list(fix);
                hy_g = hy_d = -1;
                for (int g = 0; g < GU_N; ++g)
                    if (p.size() == 2 && p[0] == guname[g]) hy_g = g;
                for (int dv = 0; dv < DN_N; ++dv)
                    if (p.size() == 2 && p[1] == dnname[dv]) hy_d = dv;
                if (hy_g < 0 || hy_d < 0) throw std::runtime_error("BENCH_HYBRID: auto or <xs1|xs4|fk1|fk4>,<xs1|xs4|fk1b2|fk1b1|fk4b2|fk4b1>");
            } else {
                double bg = 0.0, bd = 0.0; // the production stage: gain 0
                for (const Arm &a : arms) {
                    if (a.name == "baseline") continue;
                    bool safe = false;
                    const double s = sum_gain(arm_of(a.name.c_str()), safe);
                    if (!safe) continue;
                    if (a.d == DN_XS1 && a.g != GU_XS1 && s > bg) { bg = s; hy_g = a.g; }
                    if (a.g == GU_XS1 && a.d != DN_XS1 && s > bd) { bd = s; hy_d = a.d; }
                }
                std::printf("B. hybrid (auto from phase 1, summed paired gain over %s shapes, none slower than 1%%): gate|up %s (%.1f us), down %s (%.1f us)\n",
                            all_main ? "the four main" : "all speed", guname[hy_g], bg, dnname[hy_d], bd);
            }
        }
        std::vector<int> phase2;
        if (ph2) {
            const int nb1 = pick_nb("fk1_dn_b2", "fk1_dn_b1", "fullk_pf1"), nb4 = pick_nb("fk4_dn_b2", "fk4_dn_b1", "fullk_pf4");
            const std::vector<Arm> p2 = {{"pf4", GU_XS4, DN_XS4}, {"fullk_pf1", GU_FK1, nb1 == 1 ? DN_FK1B1 : DN_FK1B2},
                                         {"fullk_pf4", GU_FK4, nb4 == 1 ? DN_FK4B1 : DN_FK4B2}};
            for (const Arm &a : p2) { phase2.push_back((int)arms.size()); arms.push_back(a); }
            if (hy_g != GU_XS1 || hy_d != DN_XS1) { phase2.push_back((int)arms.size()); arms.push_back({"hybrid", hy_g, hy_d}); }
            else std::printf("B. hybrid: no stage variant beat production in phase 1; the hybrid is the baseline (not timed)\n");
        }
        if ((int)arms.size() > NARM_MAX) throw std::runtime_error("too many arms");
        run_phase(phase2, "phase 2 (chains)");

        // ---- verdict ----
        std::printf("B. summary (median paired gain us per layer, %% of baseline, rounds faster; * = gate pass):\n");
        std::printf("   %-10s %-12s", "arm", "stages");
        for (auto [B, r] : sshapes) std::printf(" | B%d %-6s", B, rname[r]);
        std::printf(" | kernels\n");
        int passes = 0;
        std::string passed;
        for (size_t ai = 1; ai < arms.size(); ++ai) {
            const Arm &a = arms[ai];
            const bool clean = clean_g[a.g] && clean_d[a.d];
            std::printf("   %-10s %-12s", a.name.c_str(), (std::string(guname[a.g]) + "+" + dnname[a.d]).c_str());
            std::set<std::pair<int, int>> main_seen, main_ok; // distinct main keys measured / passed
            for (auto [B, r] : sshapes) {
                const auto it = stats[{B, r}].find((int)ai);
                if (it == stats[{B, r}].end()) { std::printf(" | %-10s", "-"); continue; }
                const Stat &s = it->second;
                std::printf(" | %+6.1f %+5.2f%% %d/%d%s", s.gain, s.pct, s.wins, s.rounds, s.ok ? "*" : " ");
                if (is_main(B, r)) {
                    main_seen.insert({B, r});
                    if (s.ok) main_ok.insert({B, r});
                }
            }
            std::printf(" | %s\n", clean ? "spill-free" : "SPILL/unknown");
            const bool p2arm = std::find(phase2.begin(), phase2.end(), (int)ai) != phase2.end();
            if (p2arm && main_seen == main_keys && main_ok == main_keys && clean && output_faults == 0) { ++passes; passed += " " + a.name; }
        }
        drain(); // no asynchronous error may stand behind a verdict
        if (!qualifying) {
            std::printf("B. NO VERDICT (diagnostic): need !INK_PROF, BENCH_EXACT=1 covering the 15 default shapes EXACT (%ld/15), BENCH_DIGEST=1 with "
                        "every digest (%s), NL=20, speed keys 16/32 x random/skewed (%s), even BENCH_ROUNDS>=4; output faults %ld\n",
                        xreq_done, digests ? "yes" : "no", all_main ? "yes" : "no", output_faults);
            return 5;
        }
        if (!passes || output_faults) {
            std::printf("B. TIER1 KILL: no phase-2 arm passed all four gates with spill-free kernels (output faults %ld)\n", output_faults);
            return 3;
        }
        std::printf("B. TIER1 PASS:%s (4/4 gates, spill-free, combine outputs identical); external -DINK_NO_FMA digest diff and ISA review still required\n",
                    passed.c_str());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_wide_moe_v2: %s\n", e.what());
        return 1;
    }
}
