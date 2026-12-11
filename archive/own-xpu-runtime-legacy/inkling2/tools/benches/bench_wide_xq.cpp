// bench_wide_xq: real-GGUF Tier-1 for compact 1/2/4/8-row XQ experts on physical layers 20-23. Arms: production
// XProdQ, XSmallQWide (both gathers in exactness, split-once by default in timing), and diagnostic chunk8 (the existing
// xq::full on <=8-token slices). Every application includes gate|up, down, production flat combine and a 16 MiB follower.
//   env -u INK_CFLAGS scripts/build.sh bench_wide_xq /tmp/bench_wide_xq
//   env -u INK_CFLAGS INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_wide_xq /tmp/bench_wide_xq_nofma
//   bench_wide_xq <model.gguf> <card>     (defaults: exact B 9/15/16/17/31/32 x six routes, speed B 16/32, 8 rounds)
//   g++ -DINK_XQ_WIDE_GGUF_HOST_ONLY tools/benches/bench_wide_xq.cpp -o /tmp/check_wide_xq_gguf
// Exit: 0 TIER1 PASS, 1 DIFF/ERROR, 2 usage, 3 qualifying TIER1 KILL, 5 diagnostic NO VERDICT.
#include "../../src/gguf.hpp"
#ifndef INK_XQ_WIDE_GGUF_HOST_ONLY
#include "../../src/xmx_q_wide.hpp"
#include "../../src/fused.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ink;
namespace {
constexpr int NE = 128, KU = 8, E = 2304, NFF = 1152, NLMAX = 4, BMAX = 32, KM = BMAX * KU;
struct LayerDescriptor {
    uint32_t gu_type = 0, dn_type = 0;
    std::vector<float> gu_scale, dn_scale; // empty means the optional device pointer must be nullptr
};
std::vector<float> model_scale(const GGUF &gf, const std::string &name) {
    const Tensor *t = gf.find(name);
    if (!t) return {};
    if (t->type != G_F32 || t->n_dims != 1 || t->ne[0] != NE || t->nel() != NE)
        throw std::runtime_error(name + ": expected raw F32 rank-1 [128]");
    std::vector<float> h(NE);
    gf.read_at(h.data(), h.size() * sizeof(float), gf.data_off + t->off);
    for (float x : h) if (!std::isfinite(x)) throw std::runtime_error(name + ": nonfinite scale");
    return h;
}
std::array<LayerDescriptor, NLMAX> validate_model(const GGUF &gf) {
    const std::string a = "inkling2.";
    if ((long)gf.i(a + "expert_count") != NE || (long)gf.i(a + "expert_used_count") != KU ||
        (long)gf.i(a + "expert_feed_forward_length") != NFF || (long)gf.i(a + "embedding_length") != E ||
        (float)gf.f(a + "activation.situ_beta") != 4.0f || (float)gf.f(a + "activation.situ_linear_beta") != 25.0f)
        throw std::runtime_error("model metadata is not Inkling-2-Mini XQ (128/8, 2304/1152, SITU 4/25)");
    constexpr uint32_t wg[NLMAX] = {G_Q5_K, G_Q5_K, G_Q4_K, G_IQ4_XS}, wd[NLMAX] = {G_Q5_0, G_Q5_0, G_Q5_0, G_IQ4_NL};
    std::array<LayerDescriptor, NLMAX> out;
    for (int i = 0; i < NLMAX; ++i) {
        const std::string p = "blk." + std::to_string(20 + i) + ".";
        const Tensor &gu = gf.at(p + "ffn_gate_up_exps.weight"), &dn = gf.at(p + "ffn_down_exps.weight");
        if (gu.n_dims != 3 || dn.n_dims != 3 || gu.ne[0] != E || gu.ne[1] != 2 * NFF || gu.ne[2] != NE ||
            dn.ne[0] != NFF || dn.ne[1] != E || dn.ne[2] != NE || gu.type != wg[i] || dn.type != wd[i])
            throw std::runtime_error("layer " + std::to_string(20 + i) + ": wrong XQ shapes/formats");
        out[i].gu_type = gu.type; out[i].dn_type = dn.type;
        out[i].gu_scale = model_scale(gf, p + "ffn_gate_up_exps.scale");
        out[i].dn_scale = model_scale(gf, p + "ffn_down_exps.scale");
    }
    return out;
}
} // namespace

#ifdef INK_XQ_WIDE_GGUF_HOST_ONLY
int main(int argc, char **argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: check_wide_xq_gguf <model.gguf>\n"); return 2; }
    try {
        GGUF gf(argv[1]); const auto model = validate_model(gf);
        for (int i = 0; i < NLMAX; ++i)
            std::printf("M. L%d gate|up %s down %s; scales gate|up=%s down=%s\n", 20 + i, type_name(model[i].gu_type),
                        type_name(model[i].dn_type), model[i].gu_scale.empty() ? "absent" : "F32[128]",
                        model[i].dn_scale.empty() ? "absent" : "F32[128]");
        std::puts("GGUF HOST PASS: all L20-23 descriptors validated before upload/repack");
        return 0;
    } catch (const std::exception &e) { std::fprintf(stderr, "check_wide_xq_gguf: %s\n", e.what()); return 1; }
}
#else
namespace {
constexpr int KS = 8 * KU;
constexpr size_t GUARD = 64, SGUARD = 4096;
enum Route { R_RANDOM, R_SKEWED, R_HOT, R_IDENTICAL, R_WORSTPAD, R_DISPERSED, R_INVALID, R_N };
const char *const rname[R_N] = {"random", "skewed", "hot", "identical", "worstpad", "dispersed", "invalid"};
enum Arm { A_PROD, A_WGATHER, A_WONCE, A_CHUNK, A_N };
const uint8_t arm_poison[A_N] = {0xA5, 0x5A, 0x3C, 0xC3};
int envi(const char *n, int def) { const char *v = std::getenv(n); return v && *v ? std::atoi(v) : def; }
std::vector<int> envlist(const char *n, std::vector<int> def, int lo, int hi) {
    const char *s = std::getenv(n); if (!s || !*s) return def;
    std::vector<int> v;
    while (*s) {
        char *e = nullptr; const long x = std::strtol(s, &e, 10);
        if (e == s || x < lo || x > hi) throw std::runtime_error(std::string(n) + ": expected values " + std::to_string(lo) + "-" + std::to_string(hi));
        v.push_back((int)x); s = e; while (*s == ',' || *s == ' ') ++s;
    }
    return v;
}
template <class T> void put_w(sycl::queue &q, T *d, const T *h, size_t n) { q.memcpy(d, h, n * sizeof(T)).wait_and_throw(); }
template <class T> void get_w(sycl::queue &q, T *h, const T *d, size_t n) { q.memcpy(h, d, n * sizeof(T)).wait_and_throw(); }
struct GBuf { uint8_t *raw = nullptr, *base = nullptr; size_t bytes = 0, lead = 0, tail = 0, total = 0; };
GBuf galloc(Device &d, size_t bytes) {
    GBuf g; g.bytes = bytes; g.total = bytes + 2 * SGUARD + 256; g.raw = d.alloc<uint8_t>(g.total);
    g.base = (uint8_t *)(((uintptr_t)g.raw + SGUARD + 255) / 256 * 256);
    g.lead = (size_t)(g.base - g.raw); g.tail = g.total - g.lead - bytes; return g;
}
long guard_diff(sycl::queue &q, const GBuf &g, uint8_t poison) {
    std::vector<uint8_t> h(std::max(g.lead, g.tail)); get_w(q, h.data(), g.raw, g.lead); long n = 0;
    for (size_t i = 0; i < g.lead; ++i) n += h[i] != poison;
    get_w(q, h.data(), g.base + g.bytes, g.tail); for (size_t i = 0; i < g.tail; ++i) n += h[i] != poison; return n;
}
void pick_distinct(std::vector<int32_t> &ids, int t, std::mt19937 &rng, std::vector<int> fixed = {}) {
    std::vector<int> pool(NE); std::iota(pool.begin(), pool.end(), 0); int k = 0;
    for (int e : fixed) { ids[(size_t)t * KU + k++] = e; pool.erase(std::find(pool.begin(), pool.end(), e)); }
    for (; k < KU; ++k) { const int j = (int)(rng() % pool.size()); ids[(size_t)t * KU + k] = pool[j]; pool.erase(pool.begin() + j); }
}
std::vector<int32_t> realize(std::vector<int> left, int B) {
    std::vector<int32_t> ids((size_t)B * KU);
    for (int t = 0; t < B; ++t) {
        std::vector<int> ord(NE); std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return left[a] > left[b]; });
        for (int k = 0; k < KU; ++k) { if (left[ord[k]] <= 0) throw std::runtime_error("unrealizable route"); --left[ord[k]]; ids[(size_t)t * KU + k] = (17 * ord[k] + 3) % NE; }
    }
    return ids;
}
std::vector<int32_t> make_route(int kind, int B, std::mt19937 &rng, double skew) {
    std::vector<int32_t> ids((size_t)B * KU);
    switch (kind) {
    case R_SKEWED: {
        std::vector<double> wt(NE); for (int e = 0; e < NE; ++e) wt[e] = 1.0 / std::pow(1.0 + (double)((53 * e) % NE), skew);
        for (int t = 0; t < B; ++t) { std::vector<double> left = wt; for (int k = 0; k < KU; ++k) {
            std::discrete_distribution<int> pick(left.begin(), left.end()); const int e = pick(rng); left[e] = 0.0; ids[(size_t)t * KU + k] = e;
        } } return ids;
    }
    case R_HOT: for (int t = 0; t < B; ++t) pick_distinct(ids, t, rng, {7}); return ids;
    case R_IDENTICAL: {
        std::vector<int32_t> one(KU); pick_distinct(one, 0, rng);
        for (int t = 0; t < B; ++t) std::copy(one.begin(), one.end(), ids.begin() + (size_t)t * KU);
        return ids;
    }
    case R_WORSTPAD: {
        std::vector<int> left(NE, 0); int rem = B * KU;
        for (int e = 0; e < NE && rem; ++e) { left[e] = std::min({5, B, rem}); rem -= left[e]; }
        if (rem) throw std::runtime_error("worstpad route");
        return realize(left, B);
    }
    case R_DISPERSED:
        for (int t = 0; t < B; ++t) for (int k = 0; k < KU; ++k) ids[(size_t)t * KU + k] = (t * 13 + k * (NE / KU)) % NE;
        return ids;
    case R_INVALID:
        for (int t = 0; t < B; ++t) pick_distinct(ids, t, rng);
        ids[0] = -1; ids[KU] = NE; ids[2 * KU + KU / 2] = -1; ids[3 * KU + KU / 2] = NE + 5;
        for (int k = 0; k < KU; ++k) ids[4 * KU + k] = k & 1 ? NE : -1;
        return ids;
    default: for (int t = 0; t < B; ++t) pick_distinct(ids, t, rng); return ids;
    }
}
struct HostPlan {
    int nch = 0, nv = 0, npd = 0, unique = 0, tiles = 0; std::array<int, 9> m{};
    std::vector<int32_t> ce, cs0, cn, cp0, spad, spos;
};
HostPlan host_plan(const std::vector<int32_t> &ids) {
    const int K = (int)ids.size(); std::vector<int32_t> cnt(NE, 0), slots;
    for (int e = 0; e < NE; ++e) for (int s = 0; s < K; ++s) if (ids[s] == e) { ++cnt[e]; slots.push_back(s); }
    slots.resize(K, -1); HostPlan h; const int cb = xw::chunk_bound(KM, NE);
    h.ce.assign(cb, -7); h.cs0.assign(cb, -7); h.cn.assign(cb, -7); h.cp0.assign(cb, -7); h.spad.assign(KM, -7); h.spos.assign(KM, -7);
    xw::Plan w{nullptr, h.ce.data(), h.cs0.data(), h.cn.data(), h.cp0.data(), h.spad.data(), h.spos.data()};
    for (int s = 0; s < K; ++s) xw::plan_invalid(w, ids.data(), s, NE);
    int start = 0, c0 = 0, p0 = 0;
    for (int e = 0; e < NE; ++e) {
        if (cnt[e]) xw::plan_expert(w, e, cnt[e], start, c0, p0, slots.data());
        start += cnt[e]; c0 += xw::chunks_of(cnt[e]); p0 += xw::padded_of(cnt[e]); h.unique += cnt[e] > 0; h.tiles += (cnt[e] + 15) / 16;
    }
    h.nch = c0; h.nv = start; h.npd = p0; for (int c = 0; c < c0; ++c) ++h.m[xw::body_rows(h.cn[c])]; return h;
}
uint64_t digest(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p); uint64_t h = 0x9E3779B97F4A7C15ull; size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; std::memcpy(&w, b + i, 8); h ^= w; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 33; }
    for (; i < n; ++i) { h ^= b[i]; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 29; }
    h ^= (uint64_t)n; h *= 0xFF51AFD7ED558CCDull; return h ^ (h >> 33);
}
void atomic_bad(int32_t *cnt, bool bad) {
    if (bad) sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*cnt).fetch_add(1);
}
sycl::event diff_f(sycl::queue &q, const float *a, const float *b, size_t n, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { atomic_bad(cnt, sycl::bit_cast<uint32_t>(a[i]) != sycl::bit_cast<uint32_t>(b[i])); });
}
sycl::event diff_y(sycl::queue &q, const float *a, const float *b, const int32_t *ids, int K, uint32_t pa, uint32_t pb, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>((size_t)K * E), [=](sycl::id<1> i) {
        const int s = (int)i[0] / E; const uint32_t av = sycl::bit_cast<uint32_t>(a[i]), bv = sycl::bit_cast<uint32_t>(b[i]);
        atomic_bad(cnt, xw::id_valid(ids[s], NE) ? av != bv : av != pa || bv != pb);
    });
}
sycl::event diff_p(sycl::queue &q, const uint16_t *a, const uint16_t *b, const int32_t *sloc, const int32_t *spad,
                   int K, size_t wpp, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>((size_t)K * 3 * E), [=](sycl::id<1> id) {
        const int s = (int)(id[0] / (3 * E)), rem = (int)(id[0] % (3 * E)), part = rem / E, c = rem % E, sl = sloc[s], p = spad[s];
        if (sl < 0 || p < 0) { atomic_bad(cnt, (sl < 0) != (p < 0)); return; }
        const size_t ai = ((size_t)((sl >> 4) * 3 + part) * MOE_TS + (sl & 15)) * E + c, bi = (size_t)part * wpp + (size_t)p * E + c;
        atomic_bad(cnt, a[ai] != b[bi]);
    });
}
sycl::event diff_h(sycl::queue &q, const uint16_t *a, const uint16_t *b, const int32_t *sloc, const int32_t *spad,
                   int K, size_t whpp, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>((size_t)K * 3 * NFF), [=](sycl::id<1> id) {
        const int s = (int)(id[0] / (3 * NFF)), rem = (int)(id[0] % (3 * NFF)), part = rem / NFF, c = rem % NFF, sl = sloc[s], p = spad[s];
        if (sl < 0 || p < 0) { atomic_bad(cnt, (sl < 0) != (p < 0)); return; }
        const size_t ai = ((size_t)((sl >> 4) * 3 + part) * MOE_TS + (sl & 15)) * NFF + c, bi = (size_t)part * whpp + (size_t)p * NFF + c;
        atomic_bad(cnt, a[ai] != b[bi]);
    });
}
sycl::event check_wide_rows(sycl::queue &q, const xqw::WideQ &w, int chmax, uint16_t poison, int32_t *cnt) {
    const int maxp = xw::padded_bound(w.kmax); xw::Plan p = w.p; const uint16_t *P = w.P, *Hp = w.Hp; const size_t pp = w.pp, hpp = w.hpp;
    q.parallel_for(sycl::range<2>((size_t)chmax, E), [=](sycl::id<2> id) {
        const int c = (int)id[0], col = (int)id[1]; if (c >= p.count[xw::C_CHUNKS]) return;
        for (int r = p.cn[c]; r < xw::body_rows(p.cn[c]); ++r) for (int part = 0; part < 3; ++part) {
            atomic_bad(cnt, P[(size_t)part * pp + (size_t)(p.cp0[c] + r) * E + col] != 0);
            if (col < NFF) atomic_bad(cnt, Hp[(size_t)part * hpp + (size_t)(p.cp0[c] + r) * NFF + col] != 0);
        }
    });
    return q.parallel_for(sycl::range<2>((size_t)maxp, E), [=](sycl::id<2> id) {
        const int r = (int)id[0], col = (int)id[1]; if (r < p.count[xw::C_PADDED]) return;
        for (int part = 0; part < 3; ++part) {
            atomic_bad(cnt, P[(size_t)part * pp + (size_t)r * E + col] != poison);
            if (col < NFF) atomic_bad(cnt, Hp[(size_t)part * hpp + (size_t)r * NFF + col] != poison);
        }
    });
}
inline float combine_reference(const float *y, const float *escale, const int32_t *ids, const float *wt, int s0, int c,
                               bool mask_invalid) {
    float acc = 0.0f;
    for (int k = 0; k < KU; ++k) {
        const int s = s0 + k; if (mask_invalid && !xw::id_valid(ids[s], NE)) continue;
        float v = y[(size_t)s * E + c];
        if (escale) v = v * escale[ids[s]];
        v = v * wt[s]; acc = k == 0 ? v : acc + v;
    }
    return acc;
}
sycl::event combine_actual(sycl::queue &q, const float *y, const float *es, const int32_t *ids, const float *wt, int B,
                           float *out) {
    return q.parallel_for(sycl::range<2>((size_t)B, E), [=](sycl::id<2> id) {
        const int t = (int)id[0], c = (int)id[1]; out[(size_t)t * E + c] = fz::combine(y, es, ids, wt, KU, E, t, c);
    });
}
sycl::event check_combine_unused(sycl::queue &q, const float *out, int nl, int B, size_t layer_y, uint32_t poison,
                                 int32_t *cnt) {
    return q.parallel_for(sycl::range<1>((size_t)nl * layer_y), [=](sycl::id<1> i) {
        if ((size_t)i[0] % layer_y >= (size_t)B * E) atomic_bad(cnt, sycl::bit_cast<uint32_t>(out[i]) != poison);
    });
}
struct BenchAsync {
    mutable std::mutex mu;
    std::exception_ptr first;
    void operator()(sycl::exception_list list) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mu);
            for (const auto &ep : list) if (!first) first = ep;
        } catch (...) { /* a SYCL async handler must never terminate the process */ }
    }
    void check() const {
        std::exception_ptr ep;
        { std::lock_guard<std::mutex> lock(mu); ep = first; }
        if (ep) std::rethrow_exception(ep);
    }
};
template <class KN> bool kinfo(Device &d, const char *label) {
    bool ok = true;
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>(); auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id); std::printf("R. %-34s", label);
        try { std::printf(" arguments %u", k.get_info<sycl::info::kernel::num_args>()); } catch (const std::exception &) { std::printf(" arguments n/a"); }
        try { std::printf(" private %zu B", k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev)); } catch (const std::exception &) { std::printf(" private n/a"); }
        try {
            if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
                const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev); std::printf(" spill %zu B\n", spill); ok = spill == 0;
            } else { std::printf(" spill n/a\n"); ok = false; }
        } catch (const std::exception &) { std::printf(" spill n/a\n"); ok = false; }
    } catch (const std::exception &e) { std::printf("R. %s: query failed: %s\n", label, e.what()); return false; }
    return ok;
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.size() & 1 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]); }
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: bench_wide_xq <model.gguf> <card>\n"); return 2; }
    try {
        const int NL = envi("BENCH_NL", NLMAX), ITERS = envi("BENCH_ITERS", 10), ROUNDS = envi("BENCH_ROUNDS", 8), wsplit = envi("BENCH_WIDE_SPLIT", 1);
        const bool exact = envi("BENCH_EXACT", 1) != 0, speed = envi("BENCH_SPEED", 1) != 0, dig = envi("BENCH_DIGEST", 1) != 0;
        const double skew = std::getenv("BENCH_SKEW") ? std::atof(std::getenv("BENCH_SKEW")) : 1.2;
        const std::vector<int> required_bs{9, 15, 16, 17, 31, 32}, bs = envlist("BENCH_BS", required_bs, 9, BMAX), sbs = envlist("BENCH_SPEED_BS", {16, 32}, 9, BMAX);
        if (NL < 1 || NL > NLMAX || ITERS < 1 || ROUNDS < 1 || (wsplit != 0 && wsplit != 1) || !std::isfinite(skew) || skew <= 0 || (!exact && !speed))
            throw std::runtime_error("bad BENCH_NL/ITERS/ROUNDS/WIDE_SPLIT/SKEW, or no exact/speed work");
#ifdef INK_NO_FMA
        std::puts("M. build mode=INK_NO_FMA");
#else
        std::puts("M. build mode=fma");
#endif
        GGUF gf(argv[1]);
        const auto model = validate_model(gf); // every L20-23 descriptor and present scale is checked before any upload
        std::printf("M. metadata: 128 experts, 8 used, E 2304, nff 1152, SITU 4/25\n");
        BenchAsync async;
        Device d(std::atoi(argv[2]));
        auto handler = [&async](sycl::exception_list list) { async(list); };
        if (d.q.has_property<sycl::property::queue::enable_profiling>())
            d.q = sycl::queue(d.ctx, d.dev, handler,
                              sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        else d.q = sycl::queue(d.ctx, d.dev, handler, sycl::property::queue::in_order{});
        auto drain = [&]() { d.q.wait_and_throw(); async.check(); };
        Weights weights; weights.upload(d, gf, false); drain();
        auto views = planarize(d, gf, weights, false); drain();
        std::array<WView, NLMAX> gu, dn; std::array<const float *, NLMAX> gus, dns; std::array<bool, NLMAX> gu_own{}, dn_own{};
        auto scale = [&](int L, const char *suffix) -> const float * {
            const std::string name = "blk." + std::to_string(L) + "." + suffix;
            const auto it = views.find(name); if (it == views.end()) return nullptr;
            const WView &v = it->second;
            if (!v.p || !v.t || v.kind != K_RAW || v.t->type != G_F32 || v.t->n_dims != 1 || v.t->ne[0] != NE || v.t->nel() != NE)
                throw std::runtime_error(name + ": expected raw F32 rank-1 [128]");
            std::vector<float> h(NE); get_w(d.q, h.data(), (const float *)v.p, NE);
            for (float x : h) if (!std::isfinite(x)) throw std::runtime_error(name + ": nonfinite scale");
            return (const float *)v.p;
        };
        auto decode = [&](WView v, bool &own) {
            if (!v.t) throw std::runtime_error("missing tensor descriptor");
            if (v.kind == K_RAW) {
                if (!v.p) throw std::runtime_error("missing raw tensor");
                v.kind = dec_kind(*v.t); v.rb = dec_stride(*v.t);
                uint8_t *p = d.alloc<uint8_t>(v.rb * (size_t)v.t->rows()); dec_repack(d.q, *v.t, v.p, p).wait_and_throw(); v.p = p; own = true;
            }
            if (v.kind != dec_kind(*v.t)) throw std::runtime_error("unexpected planar XQ kind");
            return v;
        };
        const int want_g[NLMAX] = {xq::F_Q5_K, xq::F_Q5_K, xq::F_Q4_K, xq::F_IQ4_XS}, want_d[NLMAX] = {xq::F_Q5_0, xq::F_Q5_0, xq::F_Q5_0, xq::F_IQ4_NL};
        for (int i = 0; i < NLMAX; ++i) {
            const int L = 20 + i; gus[i] = scale(L, "ffn_gate_up_exps.scale"); dns[i] = scale(L, "ffn_down_exps.scale");
            gu[i] = decode(views.at("blk." + std::to_string(L) + ".ffn_gate_up_exps.weight"), gu_own[i]);
            dn[i] = decode(views.at("blk." + std::to_string(L) + ".ffn_down_exps.weight"), dn_own[i]);
            if (gu[i].t->n_dims != 3 || dn[i].t->n_dims != 3 || gu[i].t->ne[0] != E || gu[i].t->ne[1] != 2 * NFF || gu[i].t->ne[2] != NE ||
                dn[i].t->ne[0] != NFF || dn[i].t->ne[1] != E || dn[i].t->ne[2] != NE || gu[i].t->type != model[i].gu_type ||
                dn[i].t->type != model[i].dn_type || xq::fmt_of(gu[i].t->type) != want_g[i] || xq::fmt_of(dn[i].t->type) != want_d[i])
                throw std::runtime_error("layer " + std::to_string(L) + ": wrong XQ shapes/formats");
            if ((gus[i] == nullptr) != model[i].gu_scale.empty() || (dns[i] == nullptr) != model[i].dn_scale.empty())
                throw std::runtime_error("layer " + std::to_string(L) + ": scale view disagrees with GGUF directory");
            std::printf("M. L%d gate|up %s, down %s; scales gate|up=%s down=%s\n", L, type_name(gu[i].t->type), type_name(dn[i].t->type),
                        gus[i] ? "F32[128]" : "absent", dns[i] ? "F32[128]" : "absent");
        }
        std::array<size_t, NLMAX> gubs{}, dnbs{}; size_t tmpb = 0;
        for (int i = 0; i < NL; ++i) { gubs[i] = gu[i].rb * (size_t)(2 * NFF); dnbs[i] = dn[i].rb * (size_t)E; tmpb = std::max({tmpb, gubs[i], dnbs[i]}); }
        {
            uint8_t *tmp = d.alloc<uint8_t>(tmpb);
            for (int i = 0; i < NL; ++i) {
                xq::repack(d.q, want_g[i], const_cast<uint8_t *>(gu[i].p), gu[i].rb, 2 * NFF, E, NE, tmp); d.q.wait_and_throw();
                xq::repack(d.q, want_d[i], const_cast<uint8_t *>(dn[i].p), dn[i].rb, E, NFF, NE, tmp); d.q.wait_and_throw();
            }
            d.release(tmp);
        }
        std::mt19937 rng(12); std::normal_distribution<float> nd(0.0f, 1.0f); std::vector<float> hx((size_t)BMAX * E), hw(KM);
        for (size_t i = 0; i < hx.size(); ++i) {
            float v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f); if (i % 257 == 3) v = -0.0f; else if (i % 257 == 11) v = std::ldexp(1.0f, -140); hx[i] = v;
        }
        for (float &v : hw) v = 0.03125f + (float)(rng() % 1000) * 0.0009765625f;
        float *dx = d.alloc<float>(hx.size()), *dw = d.alloc<float>(KM); put_w(d.q, dx, hx.data(), hx.size()); put_w(d.q, dw, hw.data(), KM);
        int32_t *dids = d.alloc<int32_t>(KM), *cnt = d.alloc<int32_t>(1), *sloc_ref = d.alloc<int32_t>(KM);
        MoeGroups grp; grp.alloc(d, NE, KM); grp.sloc = d.alloc<int32_t>(KM); xm::Super super; super.alloc(d, NE, KM, 4);
        const int tmax = MoeGroups::max_tiles(NE, KM), stmax = xm::Super::bound(NE, KM, 4);
        uint16_t *Pi = d.alloc<uint16_t>((size_t)tmax * 3 * MOE_TS * E), *Hi = d.alloc<uint16_t>((size_t)tmax * 3 * MOE_TS * NFF);
        float *Xp = d.alloc<float>((size_t)BMAX * (E / 32)), *XG = d.alloc<float>((size_t)tmax * (E / 32) * 16), *Xw = d.alloc<float>((size_t)BMAX * (E / 32));
        const auto wl = xqw::WideQ::ledger(NE, KM, E, NFF); GBuf wmem = galloc(d, wl.total); xqw::WideQ wx; wx.carve_all(NE, KM, E, NFF, wmem.base, wmem.bytes);
        uint8_t *wtime_raw = d.alloc<uint8_t>(wl.total + 256), *wtime_base = (uint8_t *)(((uintptr_t)wtime_raw + 255) / 256 * 256);
        xqw::WideQ wd; wd.carve_all(NE, KM, E, NFF, wtime_base, wl.total);
        if (!xqw::fits_prompt_scratch(NE, 16 * KU, E, NFF) || !xqw::fits_prompt_scratch(NE, KM, E, NFF)) throw std::runtime_error("wide ledger exceeds prompt scratch");
        for (int K : {16 * KU, KM}) { const auto l = xqw::WideQ::ledger(NE, K, E, NFF);
            std::printf("M. B%d scratch: P %zu + Hp %zu + plan %zu = %zu B (%.3f MiB), no S/XG; xqX unchanged\n", K / KU, l.P, l.Hp, l.meta, l.total, l.total / 1048576.0); }
        const size_t ppS = (size_t)(KS + 8) * E, hppS = (size_t)(KS + 8) * NFF;
        uint16_t *Ps = d.alloc<uint16_t>(3 * ppS), *Hs = d.alloc<uint16_t>(3 * hppS); float *Xs = d.alloc<float>((size_t)8 * (E / 32));
        std::array<float *, A_N> Yraw{}, Y{};
        for (int a = 0; a < A_N; ++a) { Yraw[a] = d.alloc<float>((size_t)KM * E + 2 * GUARD); Y[a] = Yraw[a] + GUARD; }
        using Ev = xqw::Events;
        auto chain_prod = [&](int l, int B, Ev *ev) {
            const int K = B * KU, tiles = MoeGroups::max_tiles(NE, K), stb = xm::Super::bound(NE, K, 4); const xm::ActOp op{gus[l], 4.0f, 25.0f};
            auto pr = [&](const char *n, sycl::event e) { if (ev) ev->emplace_back(n, e); };
            pr("moe_group.pass2", moe_group(d.q, dids, K, NE, grp)); pr("moe_super", xm::super_tiles(d.q, grp, NE, super));
            pr("moe_tiles", B >= 64 ? xm::split_gather8_once(d.q, grp, tiles, B, dx, E, KU, E, Pi) : xm::split_gather8(d.q, grp, tiles, dx, E, KU, E, Pi));
            if (want_g[l] == xq::F_Q4_K || want_g[l] == xq::F_Q5_K) {
                pr("moe_xsum", xq::xsum(d.q, dx, E, nullptr, 0, B, E, Xp)); pr("moe_xgather", xq::xgather(d.q, grp, tiles, Xp, KU, E / 32, XG));
            }
            pr("moe_gate_up", xq::prod<0>(d.q, want_g[l], gu[l].p, gubs[l], E, NFF, NFF / 16, grp, super, stb, Pi, XG, op, Hi, nullptr, 0));
            pr("moe_down", xq::prod<1>(d.q, want_d[l], dn[l].p, dnbs[l], NFF, NFF, E / 32, grp, super, stb, Hi, nullptr, op, nullptr, Y[A_PROD], E));
        };
        auto chain_wide = [&](xqw::WideQ &w, int l, int B, int gather, Ev *ev) {
            xqw::moe_wide_q(d.q, dids, B, KU, NE, grp, w, dx, E, want_g[l], gu[l].p, gubs[l], want_d[l], dn[l].p, dnbs[l], Xw,
                            xm::ActOp{gus[l], 4.0f, 25.0f}, Y[gather ? A_WONCE : A_WGATHER], E, gather, true, ev);
        };
        auto chain_chunk = [&](int l, int B, Ev *ev) {
            const xm::ActOp op{gus[l], 4.0f, 25.0f}; auto pr = [&](const char *n, sycl::event e) { if (ev) ev->emplace_back(n, e); };
            for (int t0 = 0; t0 < B; t0 += 8) {
                const int nt = std::min(8, B - t0), K = nt * KU;
                pr("moe_group.pass2", moe_group(d.q, dids + (size_t)t0 * KU, K, NE, grp));
                pr("moe_tiles", xm::split_gather_c(d.q, grp, K, dx + (size_t)t0 * E, E, KU, E, Ps, ppS));
                if (want_g[l] == xq::F_Q4_K || want_g[l] == xq::F_Q5_K) pr("moe_xsum", xq::xsum(d.q, dx + (size_t)t0 * E, E, nullptr, 0, nt, E, Xs));
                pr("moe_gate_up", xq::full<8, 0>(d.q, want_g[l], gu[l].p, gubs[l], E, NFF, 2 * NFF, grp, K, Ps, ppS, false, Xs, KU, op, Hs, hppS, nullptr, 0));
                pr("moe_down", xq::full<8, 1>(d.q, want_d[l], dn[l].p, dnbs[l], NFF, NFF, E, grp, K, Hs, hppS, false, nullptr, KU, op, nullptr, 0,
                                                Y[A_CHUNK] + (size_t)t0 * KU * E, E));
            }
        };
        auto poison_group = [&](uint8_t p) {
            d.q.memset(grp.count, p, 4); d.q.memset(grp.exp, p, NE * 4); d.q.memset(grp.off, p, (NE + 1) * 4); d.q.memset(grp.slots, p, KM * 4);
            d.q.memset(grp.ecount, p, NE * 4); d.q.memset(grp.ntiles, p, 4); d.q.memset(grp.tile_exp, p, tmax * 4);
            d.q.memset(grp.tile_s0, p, tmax * 4); d.q.memset(grp.tile_n, p, tmax * 4); d.q.memset(grp.sloc, p, KM * 4);
        };
        bool resources = true;
        resources &= kinfo<xqw::XSmallQWide<xq::F_Q5_K, 0>>(d, "XSmallQWide Q5_K gate|up");
        resources &= kinfo<xqw::XSmallQWide<xq::F_Q4_K, 0>>(d, "XSmallQWide Q4_K gate|up");
        resources &= kinfo<xqw::XSmallQWide<xq::F_IQ4_XS, 0>>(d, "XSmallQWide IQ4_XS gate|up");
        resources &= kinfo<xqw::XSmallQWide<xq::F_Q5_0, 1>>(d, "XSmallQWide Q5_0 down");
        resources &= kinfo<xqw::XSmallQWide<xq::F_IQ4_NL, 1>>(d, "XSmallQWide IQ4_NL down");
        if (exact) {
            std::printf("A. exact bits: production vs wide gather/once and chunk8; P/Hp/plans/tails/slack/actual-combine/guards on layers 20-23\n");
            long total = 0; const size_t layerY = (size_t)KM * E, exactCY = (size_t)BMAX * E;
            std::array<float *, A_N> ECraw{}, EC{}; const uint8_t ecp[A_N] = {0x71, 0x72, 0x73, 0x74};
            for (int a = 0; a < A_N; ++a) { ECraw[a] = d.alloc<float>(exactCY + 2 * GUARD); EC[a] = ECraw[a] + GUARD; }
            std::vector<float> yh(layerY), ref(exactCY), co(exactCY); std::vector<int32_t> slh(KM);
            auto y_guards = [&](int a, int K) {
                uint32_t pw, rz[2 * GUARD]; std::memset(&pw, arm_poison[a], 4); get_w(d.q, (float *)rz, Yraw[a], GUARD);
                get_w(d.q, (float *)(rz + GUARD), Y[a] + layerY, GUARD); long n = 0; for (size_t i = 0; i < 2 * GUARD; ++i) n += rz[i] != pw; return n;
            };
            auto count_now = [&]() { int32_t n = 0; get_w(d.q, &n, cnt, 1); return (long)n; };
            auto check_y_storage = [&](int a, int K) {
                uint32_t pw; std::memset(&pw, arm_poison[a], 4); d.q.memset(cnt, 0, 4).wait_and_throw();
                check_combine_unused(d.q, Y[a], 1, K, layerY, pw, cnt).wait_and_throw(); return count_now() + y_guards(a, K);
            };
            for (int B : bs) for (int r = 0; r < R_N; ++r) {
                if (r == R_INVALID && B != 9) continue; // one deterministic invalid route; chunk8 is valid-route-only
                std::mt19937 rr((r == R_INVALID ? 777u : 4000u) + (r == R_INVALID ? 0u : 64u * (unsigned)B + (unsigned)r));
                const auto ids = make_route(r, B, rr, skew); put_w(d.q, dids, ids.data(), ids.size());
                const HostPlan hp = host_plan(ids); const int K = B * KU, chmax = xw::chunk_bound(K, NE); long dY[A_N] = {}, dG[A_N] = {}, dP[2] = {}, dH[2] = {}, dPlan[2] = {}, dRows[2] = {}, dC[A_N] = {}, dInvalid = 0;
                auto verify_combine = [&](int a, int l) {
                    get_w(d.q, yh.data(), Y[a], (size_t)K * E);
                    const float *es = model[l].dn_scale.empty() ? nullptr : model[l].dn_scale.data();
                    if (r != R_INVALID) {
                        d.q.memset(ECraw[a], ecp[a], (exactCY + 2 * GUARD) * 4).wait_and_throw();
                        combine_actual(d.q, Y[a], dns[l], dids, dw, B, EC[a]).wait_and_throw(); drain();
                        get_w(d.q, co.data(), EC[a], (size_t)B * E);
                        for (int t = 0; t < B; ++t) for (int c = 0; c < E; ++c) {
                            const float want = combine_reference(yh.data(), es, ids.data(), hw.data(), t * KU, c, false);
                            dC[a] += sycl::bit_cast<uint32_t>(co[(size_t)t * E + c]) != sycl::bit_cast<uint32_t>(want);
                        }
                        uint32_t pw, rz[2 * GUARD]; std::memset(&pw, ecp[a], 4); d.q.memset(cnt, 0, 4).wait_and_throw();
                        check_combine_unused(d.q, EC[a], 1, B, exactCY, pw, cnt).wait_and_throw(); dC[a] += count_now();
                        get_w(d.q, (float *)rz, ECraw[a], GUARD); get_w(d.q, (float *)(rz + GUARD), EC[a] + exactCY, GUARD);
                        for (size_t i = 0; i < 2 * GUARD; ++i) dC[a] += rz[i] != pw;
                    } else {
                        // fz::combine assumes valid ids (it preloads escale[ids[k]]), so invalid routes use the masked host oracle.
                        for (int t = 0; t < B; ++t) {
                            bool any = false; for (int k = 0; k < KU; ++k) any |= xw::id_valid(ids[(size_t)t * KU + k], NE);
                            for (int c = 0; c < E; ++c) {
                                const float v = combine_reference(yh.data(), es, ids.data(), hw.data(), t * KU, c, true);
                                if (a == A_PROD) ref[(size_t)t * E + c] = v;
                                else dC[a] += sycl::bit_cast<uint32_t>(v) != sycl::bit_cast<uint32_t>(ref[(size_t)t * E + c]);
                                if (!any) dC[a] += sycl::bit_cast<uint32_t>(v) != 0u;
                            }
                        }
                    }
                };
                for (int l = 0; l < NL; ++l) {
                    d.q.memset(Yraw[A_PROD], arm_poison[A_PROD], (layerY + 2 * GUARD) * 4); d.q.memset(Pi, 0x96, (size_t)tmax * 3 * MOE_TS * E * 2);
                    d.q.memset(Hi, 0x97, (size_t)tmax * 3 * MOE_TS * NFF * 2); d.q.memset(Xp, 0x98, (size_t)BMAX * (E / 32) * 4);
                    d.q.memset(XG, 0x99, (size_t)tmax * (E / 32) * 16 * 4); poison_group(0x9A); d.q.memset(super.t0, 0x9B, stmax * 4);
                    d.q.memset(super.n, 0x9B, stmax * 4); d.q.memset(super.count, 0x9B, 4); drain(); chain_prod(l, B, nullptr); drain();
                    d.q.memcpy(sloc_ref, grp.sloc, K * 4).wait_and_throw(); get_w(d.q, slh.data(), sloc_ref, K);
                    dG[A_PROD] += check_y_storage(A_PROD, K); verify_combine(A_PROD, l);
                    if (dig) std::printf("digest B=%02d %-9s L=%d yk %016llx\n", B, rname[r], 20 + l, (unsigned long long)digest(yh.data(), (size_t)K * E * 4));
                    for (int wi = 0; wi < 2; ++wi) {
                        const int gather = (B + r + l) & 1 ? 1 - wi : wi, a = gather ? A_WONCE : A_WGATHER; const uint8_t sp = gather ? 0x3C : 0x5A;
                        d.q.memset(Yraw[a], arm_poison[a], (layerY + 2 * GUARD) * 4); d.q.memset(wmem.raw, sp, wmem.total);
                        d.q.memset(Xw, gather ? 0xFD : 0xFE, (size_t)BMAX * (E / 32) * 4); poison_group(gather ? 0x33 : 0x55); drain();
                        chain_wide(wx, l, B, gather, nullptr); drain();
                        uint32_t pa, pb; std::memset(&pa, arm_poison[A_PROD], 4); std::memset(&pb, arm_poison[a], 4);
                        d.q.memset(cnt, 0, 4).wait_and_throw(); diff_y(d.q, Y[A_PROD], Y[a], dids, K, pa, pb, cnt).wait_and_throw(); dY[a] += count_now();
                        dG[a] += check_y_storage(a, K);
                        // Validate every count/index against the independent host plan before any P/H/row verifier can dereference it.
                        bool safe = true; int32_t c3[xw::C_N]; get_w(d.q, c3, wx.p.count, xw::C_N);
                        const bool counts = c3[xw::C_CHUNKS] == hp.nch && c3[xw::C_VALID] == hp.nv && c3[xw::C_PADDED] == hp.npd;
                        dPlan[gather] += !counts; safe &= counts;
                        const int cb = xw::chunk_bound(KM, NE); const int32_t meta_poison = (int32_t)((uint32_t)sp * 0x01010101u);
                        std::vector<int32_t> v(cb); const int32_t *dv[4] = {wx.p.cexp, wx.p.cs0, wx.p.cn, wx.p.cp0};
                        const std::vector<int32_t> *hv[4] = {&hp.ce, &hp.cs0, &hp.cn, &hp.cp0};
                        for (int k = 0; k < 4; ++k) {
                            get_w(d.q, v.data(), dv[k], cb);
                            for (int c = 0; c < cb; ++c) { const bool ok = v[c] == (c < hp.nch ? (*hv[k])[c] : meta_poison); dPlan[gather] += !ok; safe &= ok; }
                        }
                        std::vector<int32_t> sm(KM), so(KM); get_w(d.q, sm.data(), wx.p.spad, KM); get_w(d.q, so.data(), wx.p.spos, KM);
                        for (int s = 0; s < KM; ++s) {
                            const bool ok = sm[s] == (s < K ? hp.spad[s] : meta_poison) && so[s] == (s < K ? hp.spos[s] : meta_poison);
                            dPlan[gather] += !ok; safe &= ok;
                            if (s < K && !xw::id_valid(ids[s], NE)) {
                                const bool inv = sm[s] == -1 && so[s] == -1; dInvalid += !inv; safe &= inv && slh[s] < 0;
                            } else if (s < K) safe &= sm[s] >= 0 && sm[s] < hp.npd && so[s] >= 0 && so[s] < K && slh[s] >= 0 && slh[s] < tmax * MOE_TS;
                        }
                        if (safe) {
                            d.q.memset(cnt, 0, 4).wait_and_throw(); diff_p(d.q, Pi, wx.P, sloc_ref, wx.p.spad, K, wx.pp, cnt).wait_and_throw(); dP[gather] += count_now();
                            d.q.memset(cnt, 0, 4).wait_and_throw(); diff_h(d.q, Hi, wx.Hp, sloc_ref, wx.p.spad, K, wx.hpp, cnt).wait_and_throw(); dH[gather] += count_now();
                            d.q.memset(cnt, 0, 4).wait_and_throw(); check_wide_rows(d.q, wx, chmax, (uint16_t)(sp | sp << 8), cnt).wait_and_throw(); dRows[gather] += count_now();
                        }
                        dG[a] += guard_diff(d.q, wmem, sp); drain(); verify_combine(a, l);
                    }
                    if (r != R_INVALID) {
                        d.q.memset(Yraw[A_CHUNK], arm_poison[A_CHUNK], (layerY + 2 * GUARD) * 4); d.q.memset(Ps, 0xC4, 3 * ppS * 2);
                        d.q.memset(Hs, 0xC5, 3 * hppS * 2); d.q.memset(Xs, 0xC6, (size_t)8 * (E / 32) * 4); poison_group(0xC7); drain();
                        chain_chunk(l, B, nullptr); drain(); uint32_t pa, pb; std::memset(&pa, arm_poison[A_PROD], 4); std::memset(&pb, arm_poison[A_CHUNK], 4);
                        d.q.memset(cnt, 0, 4).wait_and_throw(); diff_y(d.q, Y[A_PROD], Y[A_CHUNK], dids, K, pa, pb, cnt).wait_and_throw(); dY[A_CHUNK] += count_now();
                        dG[A_CHUNK] += check_y_storage(A_CHUNK, K); verify_combine(A_CHUNK, l);
                    }
                }
                long dd = dInvalid; for (int a = 0; a < A_N; ++a) dd += dY[a] + dG[a] + dC[a]; for (int k = 0; k < 2; ++k) dd += dP[k] + dH[k] + dPlan[k] + dRows[k]; total += dd;
                std::printf("A. B=%2d %-9s experts %d chunks %d padded %d: y g/o/c %ld/%ld/%ld P %ld/%ld H %ld/%ld plan %ld/%ld rows %ld/%ld combine %ld/%ld/%ld guards %ld/%ld/%ld/%ld invalid-map %ld -> %s\n",
                            B, rname[r], hp.unique, hp.nch, hp.npd, dY[A_WGATHER], dY[A_WONCE], dY[A_CHUNK], dP[0], dP[1], dH[0], dH[1], dPlan[0], dPlan[1], dRows[0], dRows[1],
                            dC[A_WGATHER], dC[A_WONCE], dC[A_CHUNK], dG[A_PROD], dG[A_WGATHER], dG[A_WONCE], dG[A_CHUNK], dInvalid, dd ? "DIFF" : "same bits");
            }
            std::printf("A. %s: %ld faults\n", total ? "DIFF" : "EXACT", total); if (total) return 1;
        }
        if (!speed) { drain(); std::printf("B. NO VERDICT: speed disabled\n"); return 5; }
        const size_t FN = (size_t)4 << 20; std::vector<uint32_t *> fb(4);
        for (auto &b : fb) { b = d.alloc<uint32_t>(FN); d.q.memset(b, 1, FN * 4).wait_and_throw(); } uint32_t *fo = d.alloc<uint32_t>(FN / 256);
        auto follower = [&](int i) {
            const uint32_t *buf = fb[i & 3]; return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group(); const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16; uint32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += buf[base + k * 16 + sg.get_local_id()[0]];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>()); if (sg.leader()) fo[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
            });
        };
        constexpr int T_N = 3, T_PROD = 0, T_WIDE = 1, T_CHUNK = 2; const char *const tname[T_N] = {"prod-flat", "wide-flat", "chunk8-flat"};
        const size_t layerY = (size_t)KM * E; std::array<float *, T_N> Craw{}, C{}; const uint8_t cp[T_N] = {0x91, 0x92, 0x93};
        for (int a = 0; a < T_N; ++a) { Craw[a] = d.alloc<float>((size_t)NLMAX * layerY + 2 * GUARD); C[a] = Craw[a] + GUARD; }
        auto flat = [&](int l, int B, const float *y, float *out, Ev *ev) {
            const sycl::event e = combine_actual(d.q, y, dns[l], dids, dw, B, out); if (ev) ev->emplace_back("moe_combine_flat", e);
        };
        auto app = [&](int arm, int B, int it, Ev *ev) {
            for (int l = 0; l < NL; ++l) {
                float *out = C[arm] + (size_t)l * layerY;
                if (arm == T_PROD) { chain_prod(l, B, ev); flat(l, B, Y[A_PROD], out, ev); }
                else if (arm == T_WIDE) { chain_wide(wd, l, B, wsplit, ev); flat(l, B, Y[wsplit ? A_WONCE : A_WGATHER], out, ev); }
                else { chain_chunk(l, B, ev); flat(l, B, Y[A_CHUNK], out, ev); }
                const sycl::event f = follower(it * NL + l); if (ev) ev->emplace_back("follower", f);
            }
        };
        const bool prof = d.q.has_property<sycl::property::queue::enable_profiling>();
        const bool speed_matrix = sbs.size() == 2 && ((sbs[0] == 16 && sbs[1] == 32) || (sbs[0] == 32 && sbs[1] == 16));
        const bool qualifying = !prof && exact && dig && NL == NLMAX && bs == required_bs && speed_matrix && ROUNDS >= 4 && ROUNDS % 4 == 0 &&
                                skew == 1.2 && wsplit == 1;
        std::printf("B. unprofiled paired ABBA: prod/wide and chunk8/wide, %d rounds x %d iterations; combine+16 MiB follower per layer%s\n", ROUNDS, ITERS, prof ? " (PROFILED DIAGNOSTIC)" : "");
        int gates = 0, passed = 0; long output_faults = 0;
        auto timed = [&](int arm, int B) {
            const double t0 = now_s(); for (int i = 0; i < ITERS; ++i) app(arm, B, i, nullptr); drain(); return (now_s() - t0) * 1e3 / ITERS; // ms per 4-layer step
        };
        for (int B : sbs) for (int r : {(int)R_RANDOM, (int)R_SKEWED}) {
            std::mt19937 rr(9000u + 64u * (unsigned)B + (unsigned)r); const auto ids = make_route(r, B, rr, skew); put_w(d.q, dids, ids.data(), ids.size());
            for (int a = 0; a < T_N; ++a) d.q.memset(Craw[a], cp[a], ((size_t)NLMAX * layerY + 2 * GUARD) * 4);
            for (int i = 0; i < 2; ++i) { app(T_PROD, B, i, nullptr); app(T_WIDE, B, i, nullptr); app(T_CHUNK, B, i, nullptr); } drain();
            bool case_ok = true;
            for (int baseline : {T_PROD, T_CHUNK}) {
                std::vector<double> ub, uw, gain; int wins = 0;
                for (int rnd = 0; rnd < ROUNDS; ++rnd) {
                    const bool wide_first = rnd % 4 == 1 || rnd % 4 == 2; double b = 0.0, w = 0.0; // baseline wide wide baseline = ABBA
                    if (wide_first) { w = timed(T_WIDE, B); b = timed(baseline, B); } else { b = timed(baseline, B); w = timed(T_WIDE, B); }
                    ub.push_back(b); uw.push_back(w); gain.push_back(b - w); wins += w < b;
                }
                const double mb = median(ub), mw = median(uw), g = median(gain), app_gain_us = g * 1000.0 / NL;
                const bool positive = g > 0.0 && 4 * wins >= 3 * ROUNDS;
                const bool threshold = r != R_RANDOM || (baseline == T_PROD ? app_gain_us >= std::max(25.0, 0.05 * (mb * 1000.0 / NL)) : g >= 0.02 * mb);
                const bool ok = positive && threshold; ++gates; passed += ok; case_ok &= ok;
                std::printf("B. B=%d %-7s %s vs wide: step %.3f/%.3f ms, saved %.3f ms (%.3f us/app, %.1f%%), wins %d/%d -> %s\n",
                            B, rname[r], tname[baseline], mb, mw, g, app_gain_us, 100.0 * g / mb, wins, ROUNDS, ok ? "PASS" : "KILL");
            }
            if (prof) {
                namespace ep = sycl::info::event_profiling;
                for (int a = 0; a < T_N; ++a) { Ev ev; app(a, B, 0, &ev); drain(); std::map<std::string, double> kt;
                    for (auto &[n, e] : ev) kt[n] += (e.get_profiling_info<ep::command_end>() - e.get_profiling_info<ep::command_start>()) * 1e-3;
                    std::printf("   P. %s us/app:", tname[a]); for (auto &[n, t] : kt) std::printf(" %s %.2f", n.c_str(), t / NL); std::printf("\n"); }
            }
            // Timing/warmup outputs are not evidence. Re-poison every output and all shared scratch, then replay each arm once.
            long cf = 0;
            for (int a = 0; a < T_N; ++a) {
                for (int ya = 0; ya < A_N; ++ya) d.q.memset(Yraw[ya], arm_poison[ya], (layerY + 2 * GUARD) * 4);
                d.q.memset(Craw[a], cp[a], ((size_t)NLMAX * layerY + 2 * GUARD) * 4);
                const uint8_t sp = (uint8_t)(0xD1 + a); d.q.memset(wtime_raw, sp, wl.total + 256); d.q.memset(Pi, sp, (size_t)tmax * 3 * MOE_TS * E * 2);
                d.q.memset(Hi, sp + 1, (size_t)tmax * 3 * MOE_TS * NFF * 2); d.q.memset(Xp, sp + 2, (size_t)BMAX * (E / 32) * 4);
                d.q.memset(XG, sp + 3, (size_t)tmax * (E / 32) * 16 * 4); d.q.memset(Xw, sp + 4, (size_t)BMAX * (E / 32) * 4);
                d.q.memset(Ps, sp + 5, 3 * ppS * 2); d.q.memset(Hs, sp + 6, 3 * hppS * 2); d.q.memset(Xs, sp + 7, (size_t)8 * (E / 32) * 4);
                d.q.memset(fo, sp + 8, (FN / 256) * 4); poison_group(sp + 9); d.q.memset(super.t0, sp + 10, stmax * 4);
                d.q.memset(super.n, sp + 10, stmax * 4); d.q.memset(super.count, sp + 10, 4); drain();
                app(a, B, 0, nullptr); drain();
                uint32_t pw; std::memset(&pw, cp[a], 4); int32_t nv = 0;
                d.q.memset(cnt, 0, 4).wait_and_throw(); check_combine_unused(d.q, C[a], NLMAX, B, layerY, pw, cnt).wait_and_throw();
                get_w(d.q, &nv, cnt, 1); cf += nv;
                if (a != T_PROD) for (int l = 0; l < NL; ++l) {
                    d.q.memset(cnt, 0, 4).wait_and_throw(); diff_f(d.q, C[T_PROD] + (size_t)l * layerY, C[a] + (size_t)l * layerY,
                                                                  (size_t)B * E, cnt).wait_and_throw(); get_w(d.q, &nv, cnt, 1); cf += nv;
                }
                uint32_t rz[2 * GUARD]; get_w(d.q, (float *)rz, Craw[a], GUARD); get_w(d.q, (float *)(rz + GUARD), C[a] + (size_t)NLMAX * layerY, GUARD);
                for (size_t i = 0; i < 2 * GUARD; ++i) cf += rz[i] != pw;
                const int ya = a == T_PROD ? A_PROD : a == T_WIDE ? (wsplit ? A_WONCE : A_WGATHER) : A_CHUNK;
                std::memset(&pw, arm_poison[ya], 4); d.q.memset(cnt, 0, 4).wait_and_throw();
                check_combine_unused(d.q, Y[ya], 1, B * KU, layerY, pw, cnt).wait_and_throw(); get_w(d.q, &nv, cnt, 1); cf += nv;
                get_w(d.q, (float *)rz, Yraw[ya], GUARD); get_w(d.q, (float *)(rz + GUARD), Y[ya] + layerY, GUARD);
                for (size_t i = 0; i < 2 * GUARD; ++i) cf += rz[i] != pw;
            }
            output_faults += cf; std::printf("   re-poisoned replay: every layer, full per-layer unused spans, Y/combine red zones: %ld faults; perf case %s\n",
                                             cf, case_ok ? "qualified" : "KILL");
        }
        drain(); // pending asynchronous errors always take the error exit, including diagnostic/perf paths
        if (output_faults) {
            std::printf("B. DIFF/ERROR: re-poisoned replay output faults %ld (precedence over perf/diagnostic exits)\n", output_faults); return 1;
        }
        if (!qualifying) {
            std::printf("B. NO VERDICT: need exact default matrix+digests, 4 layers, !INK_PROF, speed B={16,32}, rounds>=4 divisible by 4, skew=1.2, wide split-once; gates %d/%d, faults %ld\n", passed, gates, output_faults); return 5;
        }
        if (passed != gates || gates != 8 || !resources) {
            std::printf("B. TIER1 KILL: %d/%d gates, resource evidence %s\n", passed, gates, resources ? "clean" : "missing/spilled"); return 3;
        }
        for (int i = 0; i < NL; ++i) { if (gu_own[i]) d.release(const_cast<uint8_t *>(gu[i].p)); if (dn_own[i]) d.release(const_cast<uint8_t *>(dn[i].p)); }
        drain();
        std::printf("B. TIER1 PASS: wide beats XProdQ and chunk8 in all 4 route/size cases; exact bits, actual combines, fresh replays, redzones and spill queries clean. External FMA/no-FMA digest and ISA checks still required.\n");
        return 0;
    } catch (const std::exception &e) { std::fprintf(stderr, "bench_wide_xq: %s\n", e.what()); return 1; }
}
#endif
