// bench_wide_moe: Tier-1 for the compact wide NVFP4 expert chain (src/xmx_moe_wide.hpp, steps of 9-32 independent
// tokens) against the path the engine runs past 8 tokens (engine.hpp, NVFP4 layers, ntok > SB_MAX: moe_group,
// xm::super_tiles, xm::split_gather8, xm::prod2<4, 4, 4, 0> gate|up, xm::prod2<4, 4, 4, 1> down -> yk), on the model's
// 20 NVFP4 layers. Only this source and the new headers are needed: nothing of ink_run changes.
//  M. the model: GGUF metadata (2304 embedding, 1152 expert rows, 128 experts, 8 used, SITU beta 4 and linear beta 25),
//     NVFP4 gate|up/down weights with strict physical rank and all 40 F32 rank-one [128] expert scales, finite
//  R. argument count, private and spill bytes of the wide and the production product kernels (machine code:
//     isa_wide_moe)
//  A. exactness over BENCH_BS x routings plus a deterministic B=9 invalid-route case: prompt, both wide gathers and
//     small3 have independently poisoned scratch/output. Valid words compare across arms; invalid rows retain their
//     own arm poison. Each wide arm is deeply checked before reuse: full plan and metadata canaries, valid P/Hp words,
//     exact BF16-zero P/Hp tails, unused-row canaries, per-piece scratch guards and combine with that layer's down
//     scale. Gather order alternates, so a no-op gather fails in either order. Exit 1 on any mismatch.
//  B. unprofiled reciprocal speed: prompt+production flat combine vs wide+flat combine, then a separate wide-fused
//     diagnostic using combine_seg_wide directly from S. Combine outputs for every layer and their red zones are
//     checked outside timing. A full qualifying matrix prints TIER1 PASS only with four passing gates and clean
//     outputs/resources; a qualifying KILL exits 3. Every diagnostic configuration prints NO VERDICT and exits 5.
//  P. INK_PROF=1: returned-event times per layer. moe_group has two kernels but returns only pass 2's event; wall time
//     includes both.
//   bench_wide_moe <model.gguf> <card>   (BENCH_NL 20, BENCH_EXACT 1, BENCH_SPEED 1, BENCH_ITERS 10, BENCH_ROUNDS 8,
//   BENCH_DIGEST 1, BENCH_HCHECK first|all, BENCH_WIDE_SPLIT 1 (the speed arm's gather: 1 split once, 0 per sorted
//   position), BENCH_SKEW 1.2 (finite Zipf exponent; sampling without replacement))
//   scripts/build.sh bench_wide_moe /tmp/bench_wide_moe; INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_wide_moe ...
#include "../../src/xmx_moe_wide.hpp"
#include "../../src/fused.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>

using namespace ink;

namespace {
constexpr int NE = 128, KU = 8, E = 2304, NFF = 1152, NLMAX = 20, BMAX = xw::TOK_MAX, KM = BMAX * KU, KS = 8 * KU;
constexpr int NSG = (E / 16 + xm::SEG - 1) / xm::SEG, NSD = (NFF / 16 + xm::SEG - 1) / xm::SEG; // 9 and 5 segments
constexpr size_t GUARD = 64;      // red-zone words before and after each compared buffer
constexpr size_t SGUARD = 4096;   // guard bytes around the carved wide scratch
enum Route { R_RANDOM, R_SKEWED, R_HOT, R_IDENTICAL, R_WORSTPAD, R_DISPERSED, R_INVALID, R_N };
const char *const rname[R_N] = {"random", "skewed", "hot", "identical", "worstpad", "dispersed", "invalid"};
enum Arm { A_PROMPT, A_WIDE0, A_WIDE1, A_SMALL, A_N };
const char *const aname[A_N] = {"prompt", "wide/gather", "wide/once", "small3"};
const uint8_t poison_of[A_N] = {0xA5, 0x5A, 0x3C, 0xC3};

int envi(const char *n, int def) {
    const char *v = std::getenv(n);
    return v && *v ? std::atoi(v) : def;
}
std::vector<int> envlist(const char *n, std::vector<int> def, int lo, int hi) {
    const char *s = std::getenv(n);
    if (!s || !*s) return def;
    std::vector<int> v;
    while (*s) {
        char *e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s || x < lo || x > hi) throw std::runtime_error(std::string(n) + ": comma/space-separated values " + std::to_string(lo) + "-" + std::to_string(hi));
        v.push_back((int)x);
        s = e;
        while (*s == ',' || *s == ' ') ++s;
    }
    return v;
}
template <class T> void put_w(sycl::queue &q, T *dst, const T *src, size_t n) { q.memcpy(dst, src, n * sizeof(T)).wait_and_throw(); }
template <class T> void get_w(sycl::queue &q, T *dst, const T *src, size_t n) { q.memcpy(dst, src, n * sizeof(T)).wait_and_throw(); }

// Exactness-only allocation with independently guarded P, Hp and S boundaries. The timed chain still uses Wide::carve.
struct GBuf { uint8_t *raw = nullptr, *base = nullptr; size_t bytes = 0, lead = 0, tail = 0, total = 0; };
GBuf galloc(Device &d, size_t bytes) {
    GBuf g;
    g.bytes = bytes; g.total = bytes + 2 * SGUARD + 256;
    g.raw = d.alloc<uint8_t>(g.total);
    g.base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(g.raw) + SGUARD + 255) / 256 * 256);
    g.lead = (size_t)(g.base - g.raw); g.tail = g.total - g.lead - bytes;
    return g;
}
long guard_diff(sycl::queue &q, const GBuf &g, uint8_t poison) {
    std::vector<uint8_t> h(std::max(g.lead, g.tail));
    get_w(q, h.data(), g.raw, g.lead);
    long n = 0;
    for (size_t i = 0; i < g.lead; ++i) n += h[i] != poison;
    get_w(q, h.data(), g.base + g.bytes, g.tail);
    for (size_t i = 0; i < g.tail; ++i) n += h[i] != poison;
    return n;
}
// Missing-pick reference for exactness only. Timed valid routes call production fz::combine directly.
inline float combine_flat_checked(const float *y, const float *escale, const int32_t *ids, const float *w, int nu, int ne, int n, int t, int c) {
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        const int s = t * nu + k;
        if (!xw::id_valid(ids[s], ne)) continue;
        float v = y[(size_t)s * n + c];
        if (escale) v = v * escale[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}

// ---- routings (B tokens x 8 distinct experts; the host test's generators) ----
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
std::vector<int32_t> realize(std::vector<int> left, int ntok) { // each token takes the 8 experts with the most slots left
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
    case R_SKEWED: { // Zipf over a fixed permutation (1.2: ~51 / ~72 distinct experts at 16 / 32 tokens)
        std::vector<double> wv(NE);
        for (int e = 0; e < NE; ++e) wv[e] = 1.0 / std::pow(1.0 + (double)((53 * e) % NE), skew);
        for (int t = 0; t < B; ++t) {
            std::vector<double> left = wv;
            for (int k = 0; k < KU; ++k) { // zero selected weights: eight draws, no rejection loop
                std::discrete_distribution<int> pick(left.begin(), left.end());
                const int e = pick(rng);
                left[e] = 0.0;
                ids[(size_t)t * KU + k] = e;
            }
        }
        return ids;
    }
    case R_HOT: // one expert in every token (B slots: chunks of 8 and a remainder), the rest random
        for (int t = 0; t < B; ++t) pick_distinct(ids, t, rng, {7});
        return ids;
    case R_IDENTICAL: { // 8 experts of B slots each
        std::vector<int32_t> one(KU);
        pick_distinct(one, 0, rng);
        for (int t = 0; t < B; ++t) std::copy(one.begin(), one.end(), ids.begin() + (size_t)t * KU);
        return ids;
    }
    case R_WORSTPAD: { // experts of 5 slots (8 padded rows) and the remainder: the padded bound at B 16 / 32
        std::vector<int> left(NE, 0);
        int rem = B * KU;
        for (int e = 0; e < NE && rem > 0; ++e) { left[e] = std::min({5, B, rem}); rem -= left[e]; }
        return realize(left, B);
    }
    case R_DISPERSED:
        for (int t = 0; t < B; ++t)
            for (int k = 0; k < KU; ++k) ids[(size_t)t * KU + k] = (t * 13 + k * (NE / KU)) % NE;
        return ids;
    case R_INVALID: { // B >= 5: both sentinel classes at first/middle picks and one all-invalid token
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
struct HostPlan { int nch = 0, nv = 0, npd = 0, unique = 0, tiles = 0, m[9] = {0}; std::vector<int32_t> cexp, cs0, cn, cp0, spad, spos; };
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
        h.unique += cnt[e] > 0; h.tiles += (cnt[e] + MOE_TS - 1) / MOE_TS;
    }
    h.nch = c0; h.nv = start; h.npd = p0;
    for (int t = 0; t < c0; ++t) ++h.m[xw::body_rows(h.cn[t])];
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
sycl::event diff_count_f(sycl::queue &q, const float *a, const float *b, size_t n, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        if (sycl::bit_cast<uint32_t>(a[i]) != sycl::bit_cast<uint32_t>(b[i]))
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*cnt).fetch_add(1);
    });
}
// Valid yk words compare across arms; every invalid row is checked against each arm's own poison, not the other arm.
sycl::event diff_count_y(sycl::queue &q, const float *a, const float *b, const int32_t *ids, int K, int ne, int ncol,
                         uint32_t pa, uint32_t pb, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>((size_t)K * ncol), [=](sycl::id<1> i) {
        const int s = (int)i[0] / ncol;
        const uint32_t av = sycl::bit_cast<uint32_t>(a[i]), bv = sycl::bit_cast<uint32_t>(b[i]);
        const bool bad = xw::id_valid(ids[s], ne) ? av != bv : av != pa || bv != pb;
        if (bad) sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*cnt).fetch_add(1);
    });
}
template <class KN> bool kinfo(Device &d, const char *label) {
    bool ok = true;
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        std::printf("R. %-28s", label);
        try { std::printf(" arguments %u", k.get_info<sycl::info::kernel::num_args>()); } catch (const std::exception &) { std::printf(" arguments n/a"); }
        try {
            std::printf("  private %zu B", k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev));
        } catch (const std::exception &) { std::printf("  private n/a"); }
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
} // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: bench_wide_moe <model.gguf> <card>\n"); return 2; }
    try {
        const int NL = envi("BENCH_NL", NLMAX), ITERS = envi("BENCH_ITERS", 10), ROUNDS = envi("BENCH_ROUNDS", 8);
        const bool exact = envi("BENCH_EXACT", 1) != 0, speed = envi("BENCH_SPEED", 1) != 0, dig = envi("BENCH_DIGEST", 1) != 0;
        const int wsplit = envi("BENCH_WIDE_SPLIT", 1);
        const char *hc = std::getenv("BENCH_HCHECK");
        const bool hall = hc && std::strcmp(hc, "all") == 0;
        const double skew = std::getenv("BENCH_SKEW") ? std::atof(std::getenv("BENCH_SKEW")) : 1.2;
        if (NL < 1 || NL > NLMAX || ITERS < 1 || ROUNDS < 2 || (wsplit != 0 && wsplit != 1) || !std::isfinite(skew) || !(skew > 0.0))
            throw std::runtime_error("BENCH_NL 1-20, BENCH_ITERS >= 1, BENCH_ROUNDS >= 2, BENCH_WIDE_SPLIT 0/1, finite BENCH_SKEW > 0");
        if (!exact && !speed) throw std::runtime_error("BENCH_EXACT=0 and BENCH_SPEED=0: nothing to run");
        const std::vector<int> bs = envlist("BENCH_BS", {2, 8, 9, 15, 16, 17, 24, 31, 32}, 1, BMAX);
        const std::vector<int> sbs = envlist("BENCH_SPEED_BS", {16, 32}, 1, BMAX);

        // ---- M. the model ----
        GGUF gf(argv[1]);
        {
            const std::string a = "inkling2.";
            const long ne_ = (long)gf.i(a + "expert_count"), nu_ = (long)gf.i(a + "expert_used_count");
            const long ff_ = (long)gf.i(a + "expert_feed_forward_length"), em_ = (long)gf.i(a + "embedding_length");
            const float sb = (float)gf.f(a + "activation.situ_beta"), sl = (float)gf.f(a + "activation.situ_linear_beta");
            if (ne_ != NE || nu_ != KU || ff_ != NFF || em_ != E || sb != 4.0f || sl != 25.0f)
                throw std::runtime_error("model metadata: experts " + std::to_string(ne_) + " used " + std::to_string(nu_) + " ff " + std::to_string(ff_) +
                                         " embd " + std::to_string(em_) + " situ " + std::to_string(sb) + "/" + std::to_string(sl) +
                                         " (expected 128 / 8 / 1152 / 2304 / 4 / 25)");
            std::printf("M. metadata: %d experts, %d used, %d x %d, SITU beta %.0f, linear beta %.0f\n", NE, KU, E, NFF, sb, sl);
        }
        const float situ_beta = 4.0f, situ_lbeta = 25.0f;
        Device d(std::atoi(argv[2]));
        Weights wt;
        wt.upload(d, gf, false);
        d.q.wait_and_throw();
        auto views = planarize(d, gf, wt, false);
        d.q.wait_and_throw();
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
            get_w(d.q, h.data(), reinterpret_cast<const float *>(v.p), (size_t)NE);
            for (float f : h)
                if (!std::isfinite(f)) throw std::runtime_error(nm + ": a scale is not finite");
            return reinterpret_cast<const float *>(v.p);
        };
        for (int l = 0; l < NLMAX; ++l) { // qualification validates all 40 scales even in a reduced-layer diagnostic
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
        { // the tile layout, in place (as the engine)
            uint8_t *tmp = d.alloc<uint8_t>(std::max(gub, dnb));
            for (int l = 0; l < NL; ++l) {
                xm::repack_tiles(d.q, const_cast<uint8_t *>(gu[l].p), gu[l].rb, 2 * NFF, E, NE, tmp);
                xm::repack_tiles(d.q, const_cast<uint8_t *>(dn[l].p), dn[l].rb, E, NFF, NE, tmp);
            }
            d.q.wait_and_throw();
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
        put_w(d.q, dx, hx.data(), hx.size());
        put_w(d.q, dw, hw.data(), (size_t)KM);
        int32_t *dids = d.alloc<int32_t>(KM), *cnt = d.alloc<int32_t>(1);
        MoeGroups grp;
        grp.alloc(d, NE, KM);
        grp.sloc = d.alloc<int32_t>(KM);
        xm::Super xst;
        xst.alloc(d, NE, KM, 4);
        const int tmax = MoeGroups::max_tiles(NE, KM);
        uint16_t *Pi = d.alloc<uint16_t>((size_t)tmax * 3 * MOE_TS * E), *Hi = d.alloc<uint16_t>((size_t)tmax * 3 * MOE_TS * NFF);
        // Timed scratch uses production carving. Exactness uses separate guards around P, Hp and S to catch internal overruns.
        const xw::Wide::Ledger lw = xw::Wide::ledger(NE, KM, E, NFF);
        const size_t wspan = (lw.P + 255) / 256 * 256 + (lw.Hp + 255) / 256 * 256 + lw.S;
        uint8_t *wraw = d.alloc<uint8_t>(wspan + 256);
        uint8_t *wbase = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(wraw) + 255) / 256 * 256);
        xw::Wide wd;
        wd.carve(d, NE, KM, E, NFF, wbase, wspan);
        GBuf wgp = galloc(d, lw.P), wgh = galloc(d, lw.Hp), wgs = galloc(d, lw.S);
        xw::Wide wx;
        wx.shape(NE, KM, E, NFF); wx.alloc_meta(d);
        wx.P = reinterpret_cast<uint16_t *>(wgp.base); wx.Hp = reinterpret_cast<uint16_t *>(wgh.base); wx.S = reinterpret_cast<float *>(wgs.base);
        if (xw::Wide::ledger(NE, 16 * KU, E, NFF).total != 21153804 || xw::Wide::ledger(NE, KM, E, NFF).total != 42409484)
            throw std::runtime_error("wide ledger does not match the padded B16/B32 byte totals");
        for (int kb : {16 * KU, KM}) {
            const xw::Wide::Ledger lb = xw::Wide::ledger(NE, kb, E, NFF);
            std::printf("M. wide scratch for B=%d (%d slots, %d padded rows, %d chunks): P %zu + Hp %zu + S %zu + plan %zu = %zu B (%.2f MiB)\n", kb / KU, kb,
                        xw::padded_bound(kb), xw::chunk_bound(kb, NE), lb.P, lb.Hp, lb.S, lb.meta, lb.total, lb.total / 1048576.0);
        }
        // the engine's 2-8-token chain (B <= 8): P / Hp by sorted position + 8 rows, S of tiles x 8 rows
        const size_t ppS = (size_t)(KS + 8) * E, hppS = (size_t)(KS + 8) * NFF;
        const size_t nSS = std::max((size_t)KS * NSG * 8 * 2 * NFF, (size_t)KS * NSD * 8 * E);
        uint16_t *Ps = d.alloc<uint16_t>(3 * ppS), *Hs = d.alloc<uint16_t>(3 * hppS);
        float *Ss = d.alloc<float>(nSS);
        std::array<float *, A_N> Yraw{}, Y{};
        for (int a = 0; a < A_N; ++a) { Yraw[a] = d.alloc<float>((size_t)KM * E + 2 * GUARD); Y[a] = Yraw[a] + GUARD; }
        constexpr int T_N = 3; // timed prompt+flat, wide+flat, wide+fused diagnostic
        const char *const tname[T_N] = {"prompt-flat", "wide-flat", "wide-fused"};
        const size_t layerY = (size_t)KM * E;
        std::array<float *, T_N> Craw{}, C{};
        for (int a = 0; a < T_N; ++a) { Craw[a] = d.alloc<float>((size_t)NLMAX * layerY + 2 * GUARD); C[a] = Craw[a] + GUARD; }

        // ---- the chains ----
        using Ev = xw::Events;
        auto chain_prompt = [&](int l, int B, Ev *ev) {
            const int K = B * KU, tiles = MoeGroups::max_tiles(NE, K), stb = xm::Super::bound(NE, K, 4);
            const xm::ActOp aop{gus[l], situ_beta, situ_lbeta};
            auto pr = [&](const char *n, sycl::event e) { if (ev) ev->emplace_back(n, e); };
            pr("moe_group.pass2", moe_group(d.q, dids, K, NE, grp));
            pr("moe_super", xm::super_tiles(d.q, grp, NE, xst));
            pr("moe_tiles", B >= 64 ? xm::split_gather8_once(d.q, grp, tiles, B, dx, E, KU, E, Pi) : xm::split_gather8(d.q, grp, tiles, dx, E, KU, E, Pi));
            pr("moe_gate_up", xm::prod2<4, 4, 4, 0>(d.q, gu[l].p, gub, E, NFF, NFF / 16, grp, xst, stb, Pi, aop, Hi, nullptr, 0));
            pr("moe_down", xm::prod2<4, 4, 4, 1>(d.q, dn[l].p, dnb, NFF, NFF, E / 32, grp, xst, stb, Hi, aop, nullptr, Y[A_PROMPT], E));
        };
        auto chain_wide = [&](xw::Wide &w, int l, int B, int gather, float *yk, Ev *ev) {
            xw::moe_wide(d.q, dids, B, KU, NE, grp, w, dx, E, gu[l].p, gub, dn[l].p, dnb, xm::ActOp{gus[l], situ_beta, situ_lbeta}, yk, E, gather, true, ev);
        };
        auto chain_small = [&](int l, int B) { // engine.hpp, NVFP4 layers, 2 <= ntok <= SB_MAX (moe_group form)
            const int K = B * KU;
            const xm::ActOp aop{gus[l], situ_beta, situ_lbeta};
            moe_group(d.q, dids, K, NE, grp);
            xm::split_gather_c(d.q, grp, K, dx, E, KU, E, Ps, ppS);
            xm::small3<8, 0, 4, 1, 0, 2>(d.q, gu[l].p, gub, E, NFF, 2 * NFF, NFF / 16, grp, K, Ps, ppS, false, Ss);
            xm::small_fold_act_c(d.q, grp, K, NSG, 8, Ss, NFF, aop, Hs, hppS);
            xm::small3<8, 1, 4, 1, 0, 2>(d.q, dn[l].p, dnb, NFF, NFF, E, E / 32, grp, K, Hs, hppS, false, Ss);
            xm::small_fold_out_c(d.q, grp, K, NSD, 8, Ss, E, Y[A_SMALL], E);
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
        auto poison_prompt = [&]() {
            d.q.memset(Pi, 0x96, (size_t)tmax * 3 * MOE_TS * E * 2);
            d.q.memset(Hi, 0x97, (size_t)tmax * 3 * MOE_TS * NFF * 2);
            poison_group(0x98);
            const int stn = xm::Super::bound(NE, KM, 4);
            d.q.memset(xst.t0, 0x99, (size_t)stn * 4); d.q.memset(xst.n, 0x99, (size_t)stn * 4); d.q.memset(xst.count, 0x99, 4);
        };
        const bool rwide0 = kinfo<xw::XSmall3W<0>>(d, "wide XSmall3W<0> gate|up");
        const bool rwide1 = kinfo<xw::XSmall3W<1>>(d, "wide XSmall3W<1> down");
        kinfo<xm::XSmall3<8, 0, 4, 1, 0, 2, false>>(d, "small3<8,0,4,1,0,2>");
        kinfo<xm::XSmall3<8, 1, 4, 1, 0, 2, false>>(d, "small3<8,1,4,1,0,2>");
        kinfo<xm::XProd2<4, 4, 4, 0>>(d, "prod2<4,4,4,0> gate|up");
        kinfo<xm::XProd2<4, 4, 4, 1>>(d, "prod2<4,4,4,1> down");

        // ---- A. exactness ----
        if (exact) {
            std::printf("A. prompt/wide(both gathers)/small3 yk; per-arm P, Hp, pads, plan, combine and guards; layers 0-%d\n", NL - 1);
            long total = 0;
            std::vector<float> yh((size_t)KM * E);
            auto y_guard_diff = [&](int a, int K) {
                uint32_t pw, rz[2 * GUARD];
                std::memset(&pw, poison_of[a], 4);
                get_w(d.q, reinterpret_cast<float *>(rz), Yraw[a], GUARD);
                get_w(d.q, reinterpret_cast<float *>(rz + GUARD), Y[a] + (size_t)K * E, GUARD);
                long n = 0;
                for (size_t i = 0; i < 2 * GUARD; ++i) n += rz[i] != pw;
                return n;
            };
            for (int B : bs)
                for (int r = 0; r < R_N; ++r) {
                    if (r == R_WORSTPAD && B < 5) continue;
                    if (r == R_INVALID && B != 9) continue; // one deterministic invalid case keeps the qualifying digest matrix fixed
                    std::mt19937 rr(4000u + 64u * (unsigned)B + (unsigned)r);
                    const std::vector<int32_t> ids = make_route(r, B, rr, skew);
                    const int K = B * KU, prs = xw::Wide::prs_of(K);
                    put_w(d.q, dids, ids.data(), (size_t)K);
                    const HostPlan hp = host_plan(ids);
                    long dY[A_N] = {0, 0, 0, 0}, dP[2] = {0, 0}, dH[2] = {0, 0}, dC[2] = {0, 0}, dPl[2] = {0, 0}, dG[A_N] = {0, 0, 0, 0};
                    for (int l = 0; l < NL; ++l) {
                        // Prompt scratch, grouping and output are rearmed independently of every other arm.
                        d.q.memset(Yraw[A_PROMPT], poison_of[A_PROMPT], ((size_t)KM * E + 2 * GUARD) * 4);
                        poison_prompt();
                        d.q.wait_and_throw();
                        chain_prompt(l, B, nullptr);
                        d.q.wait_and_throw();
                        dG[A_PROMPT] += y_guard_diff(A_PROMPT, K);
                        const bool deep = l == 0 || hall;
                        std::vector<uint16_t> ppi, hpi;
                        std::vector<int32_t> sloc;
                        if (deep) { // capture prompt P/H and tile locations before a wide arm reuses grouping
                            const int ntl = hp.tiles;
                            ppi.resize((size_t)ntl * 3 * MOE_TS * E); hpi.resize((size_t)ntl * 3 * MOE_TS * NFF);
                            get_w(d.q, ppi.data(), Pi, ppi.size()); get_w(d.q, hpi.data(), Hi, hpi.size());
                            sloc.resize(K); get_w(d.q, sloc.data(), grp.sloc, (size_t)K);
                        }
                        // Alternate gather order; each arm is fully poisoned and deeply checked before any reuse.
                        for (int wi = 0; wi < 2; ++wi) {
                            const int wa = (B + r + l) & 1 ? 1 - wi : wi, a = A_WIDE0 + wa;
                            const uint8_t sp = wa == 0 ? 0x5A : 0x3C, mp = wa == 0 ? 0xFE : 0xFD;
                            d.q.memset(Yraw[a], poison_of[a], ((size_t)KM * E + 2 * GUARD) * 4);
                            d.q.memset(wgp.raw, sp, wgp.total); d.q.memset(wgh.raw, sp, wgh.total); d.q.memset(wgs.raw, sp, wgs.total);
                            poison_plan(wx, mp); poison_group(wa == 0 ? 0x55 : 0x33);
                            d.q.wait_and_throw();
                            chain_wide(wx, l, B, wa, Y[a], nullptr);
                            d.q.wait_and_throw();
                            uint32_t pp, pw;
                            std::memset(&pp, poison_of[A_PROMPT], 4); std::memset(&pw, poison_of[a], 4);
                            d.q.memset(cnt, 0, 4).wait_and_throw();
                            diff_count_y(d.q, Y[A_PROMPT], Y[a], dids, K, NE, E, pp, pw, cnt).wait_and_throw();
                            int32_t nd = 0; get_w(d.q, &nd, cnt, 1); dY[a] += nd;
                            dG[a] += y_guard_diff(a, K) + guard_diff(d.q, wgp, sp) + guard_diff(d.q, wgh, sp) + guard_diff(d.q, wgs, sp);
                            if (deep) {
                                int32_t c3[xw::C_N], meta_poison;
                                std::memset(&meta_poison, mp, 4);
                                get_w(d.q, c3, wx.p.count, (size_t)xw::C_N);
                                dPl[wa] += c3[xw::C_CHUNKS] != hp.nch || c3[xw::C_VALID] != hp.nv || c3[xw::C_PADDED] != hp.npd;
                                const int cb = xw::chunk_bound(KM, NE);
                                std::vector<int32_t> v(cb);
                                const int32_t *dv[4] = {wx.p.cexp, wx.p.cs0, wx.p.cn, wx.p.cp0};
                                const std::vector<int32_t> *hv[4] = {&hp.cexp, &hp.cs0, &hp.cn, &hp.cp0};
                                for (int k = 0; k < 4; ++k) {
                                    get_w(d.q, v.data(), dv[k], (size_t)cb);
                                    for (int t = 0; t < cb; ++t) dPl[wa] += v[t] != (t < hp.nch ? (*hv[k])[t] : meta_poison);
                                }
                                std::vector<int32_t> sm(KM), so(KM);
                                get_w(d.q, sm.data(), wx.p.spad, (size_t)KM); get_w(d.q, so.data(), wx.p.spos, (size_t)KM);
                                for (int s = 0; s < KM; ++s)
                                    dPl[wa] += sm[s] != (s < K ? hp.spad[s] : meta_poison) || so[s] != (s < K ? hp.spos[s] : meta_poison);

                                std::vector<uint16_t> pwP(3 * wx.pp), pwH(3 * wx.hpp);
                                get_w(d.q, pwP.data(), wx.P, pwP.size()); get_w(d.q, pwH.data(), wx.Hp, pwH.size());
                                for (int s = 0; s < K; ++s) { // valid P/H words against this layer's prompt arm
                                    if (!xw::id_valid(ids[s], NE)) continue;
                                    const int t = sloc[s] >> 4, rw = sloc[s] & 15, q = hp.spad[s];
                                    if (sloc[s] < 0 || t >= hp.tiles || q < 0 || q >= prs) { ++dP[wa]; ++dH[wa]; continue; }
                                    for (int p = 0; p < 3; ++p) {
                                        for (int c = 0; c < E; ++c)
                                            dP[wa] += ppi[(((size_t)t * 3 + p) * MOE_TS + rw) * E + c] != pwP[(size_t)p * wx.pp + (size_t)q * E + c];
                                        for (int i = 0; i < NFF; ++i)
                                            dH[wa] += hpi[(((size_t)t * 3 + p) * MOE_TS + rw) * NFF + i] != pwH[(size_t)p * wx.hpp + (size_t)q * NFF + i];
                                    }
                                }
                                for (int t = 0; t < hp.nch; ++t) // every rounded tail word is an exact BF16 zero
                                    for (int rr = hp.cn[t]; rr < xw::body_rows(hp.cn[t]); ++rr)
                                        for (int p = 0; p < 3; ++p) {
                                            for (int c = 0; c < E; ++c) dP[wa] += pwP[(size_t)p * wx.pp + (size_t)(hp.cp0[t] + rr) * E + c] != 0;
                                            for (int i = 0; i < NFF; ++i) dH[wa] += pwH[(size_t)p * wx.hpp + (size_t)(hp.cp0[t] + rr) * NFF + i] != 0;
                                        }
                                const uint16_t scratch_poison = (uint16_t)(sp | (uint16_t)(sp << 8));
                                for (int q = hp.npd; q < xw::padded_bound(KM); ++q) // unused capacity is an internal canary
                                    for (int p = 0; p < 3; ++p) {
                                        for (int c = 0; c < E; ++c) dP[wa] += pwP[(size_t)p * wx.pp + (size_t)q * E + c] != scratch_poison;
                                        for (int i = 0; i < NFF; ++i) dH[wa] += pwH[(size_t)p * wx.hpp + (size_t)q * NFF + i] != scratch_poison;
                                    }
                            }
                            // Every layer exercises its own down scale, even when the heavier deep checks are first-layer-only.
                            const float *yk = Y[A_PROMPT], *des = dns[l], *wv = dw;
                            const int32_t *idv = dids;
                            const xw::YSegW ys{wx.S, wx.p.spad, NSD, prs, NE};
                            int32_t *cc = cnt;
                            d.q.memset(cnt, 0, 4).wait_and_throw();
                            d.q.parallel_for(sycl::range<2>((size_t)B, (size_t)E), [=](sycl::id<2> id) {
                                const int t = (int)id[0], c = (int)id[1];
                                const float a = combine_flat_checked(yk, des, idv, wv, KU, NE, E, t, c);
                                const float b = xw::combine_seg_wide(ys, des, idv, wv, KU, E, t, c);
                                if (sycl::bit_cast<uint32_t>(a) != sycl::bit_cast<uint32_t>(b))
                                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*cc).fetch_add(1);
                            }).wait_and_throw();
                            int32_t nc = 0; get_w(d.q, &nc, cnt, 1); dC[wa] += nc;
                        }
                        if (K <= KS) {
                            d.q.memset(Yraw[A_SMALL], poison_of[A_SMALL], ((size_t)KM * E + 2 * GUARD) * 4);
                            d.q.memset(Ps, 0xC3, 3 * ppS * 2); d.q.memset(Hs, 0xC4, 3 * hppS * 2); d.q.memset(Ss, 0xC5, nSS * 4);
                            poison_group(0xC6); d.q.wait_and_throw();
                            chain_small(l, B); d.q.wait_and_throw();
                            uint32_t pp, pw;
                            std::memset(&pp, poison_of[A_PROMPT], 4); std::memset(&pw, poison_of[A_SMALL], 4);
                            d.q.memset(cnt, 0, 4).wait_and_throw();
                            diff_count_y(d.q, Y[A_PROMPT], Y[A_SMALL], dids, K, NE, E, pp, pw, cnt).wait_and_throw();
                            int32_t nd = 0; get_w(d.q, &nd, cnt, 1); dY[A_SMALL] += nd;
                            dG[A_SMALL] += y_guard_diff(A_SMALL, K);
                        }
                        if (dig) {
                            get_w(d.q, yh.data(), Y[A_PROMPT], (size_t)K * E);
                            std::printf("digest B=%02d %-9s L=%02d yk %016llx\n", B, rname[r], l, (unsigned long long)digest(yh.data(), (size_t)K * E * 4));
                        }
                    }
                    long dd = dY[A_WIDE0] + dY[A_WIDE1] + dY[A_SMALL];
                    for (int a = 0; a < A_N; ++a) dd += dG[a];
                    for (int wa = 0; wa < 2; ++wa) dd += dP[wa] + dH[wa] + dC[wa] + dPl[wa];
                    total += dd;
                    std::printf("A. B=%2d %-9s experts %d chunks %d padded %d: yk g/o/s %ld/%ld/%ld, P g/o %ld/%ld, H g/o %ld/%ld, combine g/o %ld/%ld, plan g/o %ld/%ld, guards p/g/o/s %ld/%ld/%ld/%ld -> %s\n",
                                B, rname[r], hp.unique, hp.nch, hp.npd, dY[A_WIDE0], dY[A_WIDE1], dY[A_SMALL], dP[0], dP[1], dH[0], dH[1], dC[0], dC[1],
                                dPl[0], dPl[1], dG[A_PROMPT], dG[A_WIDE0], dG[A_WIDE1], dG[A_SMALL], dd ? "DIFF" : "same bits");
                }
            std::printf("A. %s: %ld differing words or guard/plan faults\n", total ? "DIFF" : "EXACT", total);
            if (total) return 1;
        }
        if (!speed) { std::printf("B. NO VERDICT (diagnostic): speed disabled\n"); return 5; }

        // ---- B. speed ----
        const size_t FN = (size_t)4 << 20; // the follower: a 16 MiB plain read (uint32 values), one of four buffers in turn
        std::vector<uint32_t *> fb(4);
        for (auto &b : fb) { b = d.alloc<uint32_t>(FN); d.q.memset(b, 1, FN * 4).wait_and_throw(); }
        uint32_t *fo = d.alloc<uint32_t>(FN / 256);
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
        const bool prof = d.q.has_property<sycl::property::queue::enable_profiling>();
        const bool speed_matrix = sbs.size() == 2 && ((sbs[0] == 16 && sbs[1] == 32) || (sbs[0] == 32 && sbs[1] == 16));
        const bool qualifying = !prof && exact && NL == NLMAX && speed_matrix && ROUNDS >= 4 && ROUNDS % 2 == 0;
        auto flat_combine = [&](int l, int B, const float *y, float *out, Ev *ev) {
            const float *des = dns[l], *wv = dw;
            const int32_t *idv = dids;
            const sycl::event e = d.q.parallel_for(sycl::range<2>((size_t)B, (size_t)E), [=](sycl::id<2> id) {
                const int t = (int)id[0], c = (int)id[1];
                out[(size_t)t * E + c] = fz::combine(y, des, idv, wv, KU, E, t, c);
            });
            if (ev) ev->emplace_back("moe_combine_flat", e);
        };
        auto fused_combine = [&](int l, int B, float *out, Ev *ev) {
            const float *des = dns[l], *wv = dw;
            const int32_t *idv = dids;
            const xw::YSegW ys{wd.S, wd.p.spad, NSD, xw::Wide::prs_of(B * KU), NE};
            const sycl::event e = d.q.parallel_for(sycl::range<2>((size_t)B, (size_t)E), [=](sycl::id<2> id) {
                const int t = (int)id[0], c = (int)id[1];
                out[(size_t)t * E + c] = xw::combine_seg_wide(ys, des, idv, wv, KU, E, t, c);
            });
            if (ev) ev->emplace_back("moe_combine_fused", e);
        };
        auto app = [&](int arm, int B, int it, Ev *ev) {
            for (int l = 0; l < NL; ++l) {
                float *out = C[arm] + (size_t)l * layerY;
                if (arm == 0) {
                    chain_prompt(l, B, ev);
                    flat_combine(l, B, Y[A_PROMPT], out, ev);
                } else if (arm == 1) {
                    chain_wide(wd, l, B, wsplit, Y[A_WIDE1], ev);
                    flat_combine(l, B, Y[A_WIDE1], out, ev);
                } else {
                    chain_wide(wd, l, B, wsplit, nullptr, ev); // no fold_out or flat-yk round trip
                    fused_combine(l, B, out, ev);
                }
                const sycl::event f = follower(it * NL + l);
                if (ev) ev->emplace_back("follower", f);
            }
        };
        std::printf("B. per layer: experts + production flat combine (both main arms) + follower; third arm fuses combine from S; layers 0-%d, %d rounds x %d apps; gather %s%s\n",
                    NL - 1, ROUNDS, ITERS, wsplit ? "split once" : "per sorted position", prof ? " (profiled diagnostic)" : "");
        int gates = 0, passed = 0;
        long output_faults = 0;
        const uint8_t cpoison[T_N] = {0x91, 0x92, 0x93};
        for (int B : sbs)
            for (int r : {(int)R_RANDOM, (int)R_SKEWED}) {
                std::mt19937 rr(9000u + 64u * (unsigned)B + (unsigned)r);
                const std::vector<int32_t> ids = make_route(r, B, rr, skew);
                put_w(d.q, dids, ids.data(), ids.size());
                const HostPlan hp = host_plan(ids);
                for (int a = 0; a < T_N; ++a) d.q.memset(Craw[a], cpoison[a], ((size_t)NLMAX * layerY + 2 * GUARD) * 4);
                for (int i = 0; i < 2; ++i) { app(0, B, i, nullptr); app(1, B, i, nullptr); app(2, B, i, nullptr); }
                d.q.wait_and_throw();
                std::vector<double> us[2], gain;
                int wins = 0;
                for (int rnd = 0; rnd < ROUNDS; ++rnd) {
                    double u[2];
                    for (int j = 0; j < 2; ++j) {
                        const int arm = (rnd & 1) ? 1 - j : j; // balanced 01, 10, 01, ... for qualifying runs
                        const double t0 = now_s();
                        for (int i = 0; i < ITERS; ++i) app(arm, B, i, nullptr);
                        d.q.wait_and_throw();
                        u[arm] = (now_s() - t0) / ((double)ITERS * NL) * 1e6;
                    }
                    us[0].push_back(u[0]); us[1].push_back(u[1]);
                    gain.push_back(u[0] - u[1]);
                    wins += u[1] < u[0];
                }
                // Diagnostic fused timing is separate: it cannot perturb the reciprocal flat-arm measurements.
                std::vector<double> uf;
                for (int rnd = 0; rnd < ROUNDS; ++rnd) {
                    const double t0 = now_s();
                    for (int i = 0; i < ITERS; ++i) app(2, B, i, nullptr);
                    d.q.wait_and_throw();
                    uf.push_back((now_s() - t0) / ((double)ITERS * NL) * 1e6);
                }
                const double m0 = median(us[0]), m1 = median(us[1]), mf = median(uf), g = median(gain);
                std::printf("B. B=%d %-7s experts %d chunks %d padded %d: prompt-flat min/med %.1f/%.1f us, wide-flat %.1f/%.1f, wide-fused med %.1f | paired flat gain %.1f us (%.1f%%), wins %d/%d\n",
                            B, rname[r], hp.unique, hp.nch, hp.npd, *std::min_element(us[0].begin(), us[0].end()), m0,
                            *std::min_element(us[1].begin(), us[1].end()), m1, mf, g, 100.0 * g / m0, wins, ROUNDS);
                const bool rnd_case = r == R_RANDOM;
                const bool ok = rnd_case ? (g >= std::max(25.0, 0.05 * m0) && 4 * wins >= 3 * ROUNDS) : (g >= -0.02 * m0);
                ++gates; passed += ok;
                std::printf("   %s B=%d %s: %s (%s)\n", qualifying ? "TIER1" : "DIAG", B, rname[r], ok ? "PASS" : "KILL",
                            rnd_case ? "gain >= max(25 us, 5%) per layer, wide faster in >= 3/4 rounds" : "not slower than 2% per layer");

                // Observable per-layer combine outputs and red zones are checked only after every timed interval.
                long cf = 0;
                for (int l = 0; l < NL; ++l)
                    for (int a = 1; a < T_N; ++a) {
                        d.q.memset(cnt, 0, 4).wait_and_throw();
                        diff_count_f(d.q, C[0] + (size_t)l * layerY, C[a] + (size_t)l * layerY, (size_t)B * E, cnt).wait_and_throw();
                        int32_t n = 0; get_w(d.q, &n, cnt, 1); cf += n;
                    }
                for (int a = 0; a < T_N; ++a) {
                    uint32_t pw, rz[2 * GUARD];
                    std::memset(&pw, cpoison[a], 4);
                    get_w(d.q, reinterpret_cast<float *>(rz), Craw[a], GUARD);
                    get_w(d.q, reinterpret_cast<float *>(rz + GUARD), C[a] + (size_t)NL * layerY, GUARD);
                    for (size_t i = 0; i < 2 * GUARD; ++i) cf += rz[i] != pw;
                }
                output_faults += cf;
                std::printf("   combine observable: %s vs %s and %s, every layer/word + red zones: %ld faults\n", tname[0], tname[1], tname[2], cf);
                if (prof) {
                    namespace ep = sycl::info::event_profiling;
                    std::printf("   P. note: moe_group runs two kernels; only pass 2's event is returned, while wall clock includes both.\n");
                    for (int arm = 0; arm < T_N; ++arm) {
                        Ev ev;
                        app(arm, B, 0, &ev);
                        d.q.wait_and_throw();
                        std::map<std::string, double> kt;
                        for (auto &[n, e] : ev) kt[n] += (e.get_profiling_info<ep::command_end>() - e.get_profiling_info<ep::command_start>()) * 1e-3;
                        std::printf("   P. %-12s us per layer:", tname[arm]);
                        double sum = 0.0;
                        for (auto &[n, t] : kt) {
                            std::printf("  %s %.2f", n.c_str(), t / NL);
                            if (n != "follower") sum += t / NL;
                        }
                        std::printf("  (returned-event chain %.2f)\n", sum);
                    }
                }
            }
        if (!qualifying) {
            std::printf("B. NO VERDICT (diagnostic): need !INK_PROF, BENCH_EXACT=1, NL=20, speed sizes {16,32}, even BENCH_ROUNDS>=4; local gates %d/%d, output faults %ld\n",
                        passed, gates, output_faults);
            return 5;
        }
        if (passed != gates || gates != 4 || output_faults || !rwide0 || !rwide1) {
            std::printf("B. TIER1 KILL: %d/%d speed gates, combine output faults %ld, wide resource evidence %s\n", passed, gates, output_faults,
                        rwide0 && rwide1 ? "clean" : "missing/spilled");
            return 3;
        }
        std::printf("B. TIER1 PASS: 4/4 speed gates and observable combines; external no-FMA digest and ISA evidence still required\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_wide_moe: %s\n", e.what());
        return 1;
    }
}
