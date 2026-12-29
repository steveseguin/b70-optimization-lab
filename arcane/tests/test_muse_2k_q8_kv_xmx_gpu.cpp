// Muse Glimmer 1.5 on one B70, wave 2K: prompt attention (src/models/muse_glimmer_fa2_128.hpp, EsimdFa2Attn128Q8Kernel) and decode /
// verification attention (src/models/muse_glimmer_gqa16_decode.hpp, EsimdGqa16SplitKQ8) on a Q8_0 K/V cache.
//   host     refusals, switches, and the geometry copied from the FP16 kernel
//   tile     k_tile, v_tile and the scales alone, over all 256 int8 values: every value must be the exact one
//   fa2      against FP64 and the kernels it replaces
//   gqa16    the same, for linear rows and trees, up to 32 rows, and the merge with gate and rounding behind it
//   bench    ABBA times on a cold cache: 13 layers that differ, L2 flushed before every pass
//   (no flag)    everything. The last line is GPU_MUSE_2K PASS or FAIL.
//   --host   no device     --no-bench     --only NAME     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
// -DB70_MUSE_2K_SWEEP adds the variants that the graph does not use. All data is synthetic.
//
// Every scale outside the keys that some row of the call sees is NaN, so a read outside the window reaches the output.
#include "../src/models/muse_glimmer_fa2_128.hpp"
#include "../src/models/muse_glimmer_gqa16_decode.hpp"
#include "xe2_gqa_fa_xmx_ext.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mu = b70::muse;
namespace kq = b70::muse::kq;
using namespace b70;
using half = sycl::half;

namespace {
int checks = 0, failures = 0, stages = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
void must(bool ok) { if (!ok) throw std::runtime_error("a launch was refused"); }
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t) pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) { return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u)); }
half half_bits(uint16_t b) { half h; std::memcpy(&h, &b, 2); return h; }

constexpr int kHd = 128, kRows = 16384 + 512 + 64;
const float kScale = 1.0f / std::sqrt(float(kHd));
struct Options { bool host = false, bench = true; int rounds = 5; std::string only; bool runs(const char* n) const { return only.empty() || only == n; } };

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) { if (!p) throw std::runtime_error("device allocation failed"); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("Buffer::put");
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

// ---- cases ------------------------------------------------------------------------------------------------------------------
struct Shape { int H, KV; int ratio() const { return H / KV; } };
struct Tree { std::string name; mu::df2::DdTreePlan plan; };
struct Case {
    Shape s;
    int M, pos, swa;
    const mu::df2::DdTreePlan* plan = nullptr;
    int depth(int m) const { return plan ? plan->depth[m] : m; }
    int end(int m) const { return pos + depth(m) + 1; }                       // logical
    int start(int m) const { return swa > 0 && end(m) > swa ? end(m) - swa : 0; }
    // Physical row of logical key t of row m.
    int key(int m, int t) const { return !plan || t < pos ? t : pos + plan->anc_row[m][t - pos]; }
    int first() const { int lo = start(0); for (int m = 1; m < M; ++m) lo = std::min(lo, start(m)); return lo; }
    size_t size() const { return size_t(M) * s.H * kHd; }
    std::string name() const {
        return "H=" + std::to_string(s.H) + "/" + std::to_string(s.KV) + " M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " swa=" + std::to_string(swa) + (plan ? " tree" : "");
    }
};
mu::df2::DdTreePlan plan_of(const std::vector<int>& parents) {
    mu::df2::DdTreePlan plan;
    plan.n = int(parents.size());
    for (int i = 0; i < plan.n; ++i) plan.parent[i] = int8_t(parents[i]);
    mu::df2::finalize_tree_plan(plan);
    return plan;
}
std::vector<Tree> trees(int M) {
    std::vector<int> comb(M), rnd(M, -1), depth(M);
    comb[0] = -1;
    for (int i = 1; i < M; ++i) comb[i] = i == 1 ? 0 : i % 2 ? i - 2 : i - 1;
    if (M > 28) for (int i = 28; i < M; ++i) comb[i] = 0;
    for (int i = 1; i < M; ++i) {   // DFS: extend the previous row or go back to one of its ancestors
        int at = i - 1;
        for (uint32_t back = mix(100u + uint32_t(i)) % 4u; at && (back || depth[at] >= 14); back -= back > 0) at = rnd[at];
        rnd[i] = at, depth[i] = depth[at] + 1;
    }
    return {{"comb", plan_of(comb)}, {"random", plan_of(rnd)}};
}

// ---- data -------------------------------------------------------------------------------------------------------------------
enum Profile { kNormal, kCorners, kSubnormalV, kLargeV, kLargeK, kHugeK, kPoison, kProfiles };
const char* const kProfileName[] = {"normal", "corners", "subnormal-V", "large-V", "large-K", "huge-K", "poison"};
// [row][K/V head][128] for two heads. One head reads the same values as [2 * kRows][1][128].
struct Cache {
    std::vector<int8_t> k, v;
    std::vector<half> ks, vs;
    float q_scale = 1.0f;
    explicit Cache(Profile what) : k(size_t(kRows) * 2 * kHd), v(k.size()), ks(k.size() / 32), vs(ks.size()) {
        q_scale = what == kLargeK ? 1.0f / 5000.0f : what == kHugeK ? 1.0f / 40000.0f : 1.0f;
        parallel(size_t(kRows) * 2, [this, what](size_t row) {
            for (int d = 0; d < kHd; ++d) {
                const size_t i = row * kHd + d;
                const auto value = [&](uint32_t salt) {
                    const uint32_t u = mix(uint32_t(i) * 4u + salt + 77u);
                    if (what == kCorners) { const int8_t c[] = {-128, 127, -128, 127, -127, 0, -1, 1}; return c[u % 8]; }
                    if (u % 64 == 0) return int8_t(u & 64 ? -128 : 127);
                    return int8_t(std::clamp(40.0f * normal(uint32_t(i) * 4u + salt), -128.0f, 127.0f));
                };
                k[i] = value(2), v[i] = value(3);
            }
            for (int b = 0; b < 4; ++b) {
                const size_t i = row * 4 + b;
                const uint32_t u = mix(uint32_t(i) + 5u);
                float a = 0.015f + 0.02f * uniform01(uint32_t(i) * 2u), c = 0.015f + 0.02f * uniform01(uint32_t(i) * 2u + 1u);
                if (what == kCorners) a *= 0.3f, c *= 0.3f;
                if (what == kLargeK) a *= 5000.0f;
                if (what == kHugeK) a = u % 5 ? a * 40000.0f : 511.75f;   // 600 .. 1400: value * scale leaves FP16, and Q / 40000 is not yet lost in its subnormals
                if (what == kLargeV) c = u % 3 == 0 ? 100.0f + 411.0f * uniform01(u) : u % 3 == 1 ? 511.75f : 512.0f + 60000.0f * uniform01(u);
                ks[i] = half(a), vs[i] = half(c);
                if (what == kSubnormalV) vs[i] = half_bits(uint16_t(1u + u % 1023u));
                if (u % 16 == 3) ks[i] = 0.0f;
                if (u % 16 == 5) vs[i] = 0.0f;
                if (u % 64 == 9) ks[i] = half_bits(uint16_t(1u + u / 64 % 1023u));
            }
        });
    }
    double key(size_t row, int d) const { return double(float(ks[row * 4 + d / 32])) * k[row * kHd + d]; }
};
// Flat rows, and rows with one key that stands out a little or a lot.
std::vector<float> queries(const Case& c, const Cache& kv) {
    std::vector<float> q(c.size());
    const float s = kv.q_scale;
    parallel(size_t(c.M) * c.s.H, [&, s](size_t i) {
        const int m = int(i) / c.s.H, h = int(i) % c.s.H;
        const uint32_t id = mix(uint32_t(i) * 977u + uint32_t(c.pos) * 31u + 5u);
        const float pull = id % 4 == 0 ? 0.4f : id % 4 == 1 ? 1.5f : 0.0f;
        const int t = c.start(m) + int(mix(id) % uint32_t(c.end(m) - c.start(m)));
        const size_t row = size_t(c.key(m, t)) * c.s.KV + h / c.s.ratio();
        for (int d = 0; d < kHd; ++d) q[i * kHd + d] = (normal(id + uint32_t(d) * 0x9e3779b9u) + pull * s * float(kv.key(row, d))) * s;
    });
    return q;
}
// FP64 on what the cache means. poison: physical rows; a row of the call that sees one is left at NaN here.
std::vector<double> reference(const Case& c, const std::vector<float>& q, const Cache& kv, const std::vector<int>& poison) {
    std::vector<double> out(c.size());
    parallel(size_t(c.M) * c.s.H, [&](size_t i) {
        const int m = int(i) / c.s.H, kvh = int(i) % c.s.H / c.s.ratio(), lo = c.start(m), n = c.end(m) - lo;
        const float* x = q.data() + i * kHd;
        double* o = out.data() + i * kHd;
        for (int t = 0; t < n; ++t)
            if (std::find(poison.begin(), poison.end(), c.key(m, lo + t)) != poison.end()) { std::fill(o, o + kHd, NAN); return; }
        std::vector<double> s(n);
        double top = -INFINITY, sum = 0;
        for (int t = 0; t < n; ++t) {
            const size_t row = size_t(c.key(m, lo + t)) * c.s.KV + kvh;
            double all = 0;
            for (int b = 0; b < 4; ++b) {
                double part[8] = {};
                for (int d = 0; d < 32; d += 8) for (int j = 0; j < 8; ++j) part[j] += double(x[b * 32 + d + j]) * kv.k[row * kHd + b * 32 + d + j];
                for (int j = 1; j < 8; ++j) part[0] += part[j];
                all += part[0] * double(float(kv.ks[row * 4 + b]));
            }
            top = std::max(top, s[t] = all * kScale);
        }
        for (int t = 0; t < n; ++t) {
            const double w = std::exp(s[t] - top);
            const size_t row = size_t(c.key(m, lo + t)) * c.s.KV + kvh;
            sum += w;
            for (int b = 0; b < 4; ++b) {
                const double f = w * double(float(kv.vs[row * 4 + b]));
                for (int d = 0; d < 32; ++d) o[b * 32 + d] += f * kv.v[row * kHd + b * 32 + d];
            }
        }
        for (int d = 0; d < kHd; ++d) o[d] /= sum;
    });
    return out;
}
struct Err { double rel = INFINITY, max = INFINITY; int skipped = 0; };
Err compare(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0, den = 0, top = 0;
    int skipped = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::isnan(want[i])) { ++skipped; continue; }
        if (!std::isfinite(got[i])) return {INFINITY, INFINITY, skipped};
        const double e = std::abs(double(got[i]) - want[i]);
        num += e * e, den += want[i] * want[i], top = std::max(top, e);
    }
    if (skipped == int(want.size())) return {0, 0, skipped};
    return {den > 0 ? std::sqrt(num / den) : num > 0 ? INFINITY : 0.0, top, skipped};
}
constexpr double kRelCap = 5e-3, kAbsCap = 2e-2;

constexpr size_t kGuard = 4096;
struct Rig {
    sycl::queue& q;
    std::vector<std::unique_ptr<Cache>> kv;
    Buffer<int8_t> k, v;
    Buffer<half> ks, vs;
    Buffer<float> x, out;
    int loaded = -1;
    b70::GqaSplitKWorkspace splitk_ws;
    Rig(sycl::queue& q)
        : q(q), kv(kProfiles), k(q, size_t(kRows) * 2 * kHd), v(q, k.n), ks(q, k.n / 32), vs(q, k.n / 32), x(q, size_t(512) * 32 * kHd), out(q, x.n + kGuard / 4) {
        splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    }
    const Cache& cache(Profile p) {
        if (!kv[p]) kv[p] = std::make_unique<Cache>(p);
        return *kv[p];
    }
    mu::GqaQ8Cache args() const { return {k.p, ks.p, v.p, vs.p}; }
    // Scales are NaN outside the rows that the call sees, and at the poisoned ones: NaN, Inf and -Inf in turn, in one K/V block each.
    void load(const Case& c, Profile p, const std::vector<float>& qs, const std::vector<int>& poison) {
        const Cache& h = cache(p);
        if (loaded != p) k.put(h.k), v.put(h.v), loaded = p;
        const size_t row = size_t(c.s.KV) * 4, lo = size_t(c.first()) * row, end = size_t(c.pos + c.M) * row;
        for (int i = 0; i < 2; ++i) {
            std::vector<half> s = i ? h.vs : h.ks;
            const half bad[] = {std::numeric_limits<half>::quiet_NaN(), std::numeric_limits<half>::infinity(), -std::numeric_limits<half>::infinity()};
            for (size_t j = 0; j < s.size(); ++j) if (j < lo || j >= end) s[j] = bad[0];
            for (size_t n = 0; n < poison.size(); ++n) for (size_t j = 0; j < row; ++j) s[size_t(poison[n]) * row + j] = bad[(n + j + size_t(i)) % 3];
            (i ? vs : ks).put(s);
        }
        x.put(qs);
    }
    // The output of one launch. It starts as NaN, and nothing behind it may change.
    template <class Launch>
    std::vector<float> run(const Case& c, const std::string& what, Launch launch) {
        q.memset(out.p, 0xff, c.size() * 4);
        q.memset(out.p + c.size(), 0x5a, kGuard);
        const bool taken = launch();
        q.wait_and_throw();
        check(taken, what + " was refused");
        auto got = out.get(c.size() + kGuard / 4);
        const auto* tail = reinterpret_cast<const uint8_t*>(got.data() + c.size());
        check(std::all_of(tail, tail + kGuard, [](uint8_t b) { return b == 0x5a; }), what + " writes past its output");
        got.resize(c.size());
        return got;
    }
};
// A key in the middle of the call, which earlier rows (or other branches) do not see, and the first key of row 0 in a full window,
// which later rows do not see.
std::vector<int> poison_of(const Case& c) {
    std::vector<int> p{c.pos + c.M / 2};
    if (c.M > 2) p.push_back(c.pos + c.M - 1);
    if (c.start(0) > 0 && c.M > 1) p.push_back(c.start(0));
    return p;
}

// ---- host -------------------------------------------------------------------------------------------------------------------
void host_tests() {
    ++stages;
    for (int i = 0; i < 16; ++i) {
        const bool sw = i & 1, ll = i & 2, q8 = i & 4, ver = i & 8;
        check(mu::fa2_128_q8_policy_enabled(sw, ll, q8, ver) == (sw && !ll && q8 && !ver), "fa2_128_q8_policy_enabled");
        check(mu::fa2_128_policy_enabled(sw, ll, q8, ver) == (sw && !ll && !q8 && !ver), "fa2_128_policy_enabled is as before");
        for (int M : {0, 1, 15, 16, 17, 32, 33}) {
            check(mu::gqa16_xmx_q8_policy_enabled(sw, ll, q8, ver, M) == (sw && !ll && q8 && M >= 1 && M <= (ver ? 16 : 15)), "gqa16_xmx_q8_policy_enabled");
            check(mu::gqa16_xmx_q8_policy_enabled(sw, ll, q8, ver, M, 32) == (sw && !ll && q8 && M >= 1 && M <= (ver ? 32 : 15)), "gqa16_xmx_q8_policy_enabled, wide");
            check(mu::gqa16_xmx_policy_enabled(sw, ll, q8, ver, M) == (sw && !ll && !q8 && M >= 1 && M <= (ver ? 16 : 15)), "gqa16_xmx_policy_enabled is as before");
        }
    }
    alignas(64) static float f[32];
    alignas(64) static int8_t b[128];
    alignas(64) static half h[32];
    constexpr int kTop = 1 << 24;
    const mu::Fa2Q8Args good{f, b, b, h, h, f, 256, 1792, 32, 2, 2048, kScale};
    const auto fa2 = [&](const char* what, bool want, auto change, int hd = 128) {
        mu::Fa2Q8Args a = good;
        change(a);
        check(mu::fa2_128_q8_ok(a, hd) == want, std::string("fa2_128_q8_ok: ") + what);
    };
    using A = mu::Fa2Q8Args;
    fa2("the Muse shape", true, [](A&) {});
    fa2("256-wide heads", false, [](A&) {}, 256);
    fa2("16 rows", true, [](A& a) { a.M = 16; });
    fa2("15 rows", false, [](A& a) { a.M = 15; });
    fa2("a negative position", false, [](A& a) { a.pos0 = -1; });
    fa2("a negative window", false, [](A& a) { a.swa_window = -1; });
    fa2("the last position", true, [](A& a) { a.pos0 = kTop - 64 - 256; });
    fa2("one more", false, [](A& a) { a.pos0 = kTop - 63 - 256; });
    fa2("INT_MAX", false, [](A& a) { a.pos0 = std::numeric_limits<int>::max(); });
    fa2("8 to 1", true, [](A& a) { a.n_heads = 16; });
    fa2("4 to 1", false, [](A& a) { a.n_heads = 8; });
    fa2("33 heads", false, [](A& a) { a.n_heads = 33; });
    fa2("one K/V head", true, [](A& a) { a.n_heads = 16, a.n_kv_heads = 1; });
    fa2("no K/V heads", false, [](A& a) { a.n_kv_heads = 0; });
    fa2("no heads", false, [](A& a) { a.n_heads = 0; });
    fa2("null Q", false, [](A& a) { a.Q = nullptr; });
    fa2("null K", false, [](A& a) { a.K = nullptr; });
    fa2("null V", false, [](A& a) { a.V = nullptr; });
    fa2("null K scales", false, [](A& a) { a.Ksc = nullptr; });
    fa2("null V scales", false, [](A& a) { a.Vsc = nullptr; });
    fa2("null out", false, [](A& a) { a.out = nullptr; });
    fa2("unaligned Q", false, [](A& a) { a.Q += 8; });
    fa2("unaligned K", false, [](A& a) { a.K += 32; });
    fa2("unaligned V", false, [](A& a) { a.V += 32; });
    fa2("unaligned out", false, [](A& a) { a.out += 8; });
    fa2("scales on 8 bytes", true, [](A& a) { a.Ksc += 4, a.Vsc += 4; });
    fa2("K scales on 2 bytes", false, [](A& a) { a.Ksc += 1; });
    fa2("V scales on 4 bytes", false, [](A& a) { a.Vsc += 2; });

    const mu::GqaQ8Cache c{b, h, b, h};
    const auto ok = [&](int M, int pos, int H, int KV, int hd = 128, int swa = 2048) { return mu::gqa16_xmx_q8_ok(f, c, f, M, pos, H, KV, hd, swa); };
    check(ok(1, 0, 32, 2) && ok(16, 0, 16, 1) && ok(32, 2047, 32, 2) && ok(16, kTop - 80, 32, 2), "gqa16_xmx_q8_ok takes the shapes of Muse");
    check(!ok(0, 0, 32, 2) && !ok(33, 0, 32, 2) && !ok(1, -1, 32, 2) && !ok(16, kTop - 79, 32, 2) && !ok(1, std::numeric_limits<int>::max(), 32, 2) && !ok(1, 0, 16, 2) &&
          !ok(1, 0, 8, 1) && !ok(1, 0, 64, 4) && !ok(1, 0, 32, 0) && !ok(1, 0, 32, 2, 256) && !ok(1, 0, 32, 2, 128, -1), "gqa16_xmx_q8_ok refuses the others");
    const auto ptr = [&](const float* Q, mu::GqaQ8Cache k, const float* out) { return mu::gqa16_xmx_q8_ok(Q, k, out, 4, 0, 32, 2, 128, 0); };
    check(ptr(f, c, f) && ptr(f, {b, h + 4, b, h + 4}, f), "gqa16_xmx_q8_ok: scales on 8 bytes");
    check(!ptr(nullptr, c, f) && !ptr(f + 1, c, f) && !ptr(f, c, nullptr) && !ptr(f, c, f + 8) && !ptr(f, {b + 32, h, b, h}, f) && !ptr(f, {b, h + 1, b, h}, f) &&
          !ptr(f, {b, h, b + 8, h}, f) && !ptr(f, {b, h, b, h + 2}, f) && !ptr(f, {nullptr, h, b, h}, f) && !ptr(f, {b, nullptr, b, h}, f) &&
          !ptr(f, {b, h, nullptr, h}, f) && !ptr(f, {b, h, b, nullptr}, f), "gqa16_xmx_q8_ok refuses bad pointers");

    // The geometry must be that of the FP16 kernel.
    for (int M : {1, 7, 16, 17, 32}) for (int swa : {0, 16, 2048}) for (int pos : {0, 15, 2047, 5000}) for (int t = 0; t < 3; ++t) {
        if (t && M < 3) continue;
        const auto shapes = M >= 3 ? trees(M) : std::vector<Tree>{};
        const std::string at = "geometry M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " tree " + std::to_string(t);
        const auto same = [&](const auto& a, const auto& w) {
            return a.lo == w.lo && a.prefix == w.prefix && a.window == w.window && a.depth == w.depth && a.splits == w.splits && a.see0 == w.see0 &&
                   a.see1 == w.see1 && a.see2 == w.see2 && a.see3 == w.see3 && a.M == M && a.kv_pos == pos && a.n_heads == 32 && a.n_kv_heads == 2;
        };
        if (M <= 16) {
            const auto meta = t ? mu::tree_device_meta(shapes[t - 1].plan) : mu::TreeDeviceMeta{};
            mu::GqaXmxQ8Args a;
            mu::GqaXmxArgs w;
            check(mu::gqa16_xmx_q8_prepare<false>(a, f, c, f, M, pos, 32, 2, 128, kScale, swa, t ? &meta : nullptr) &&
                  mu::gqa16_xmx_prepare(w, f, h, h, f, M, pos, 32, 2, 128, kScale, swa, t ? &meta : nullptr) && same(a, w), at);
            check(!mu::gqa16_xmx_q8_prepare<false>(a, f, c, f, M, pos, 32, 2, 128, kScale, swa, t ? &meta : nullptr, 33), at + ": 33 splits");
        } else {
            const auto meta = t ? mu::tree_wide_meta(shapes[t - 1].plan) : mu::TreeWideMeta{};
            mu::GqaXmxQ8WideArgs a;
            mu::GqaXmxWideArgs w;
            check(mu::gqa16_xmx_q8_prepare<true>(a, f, c, f, M, pos, 32, 2, 128, kScale, swa, t ? &meta : nullptr) &&
                  mu::gqa16_xmx_prepare(w, f, h, h, f, M, pos, 32, 2, 128, kScale, swa, t ? &meta : nullptr) && same(a, w) && a.depth_hi == w.depth_hi &&
                  a.deep == w.deep && a.wsee0 == w.wsee0 && a.wsee1 == w.wsee1 && a.wsee2 == w.wsee2 && a.wsee3 == w.wsee3 && a.wsee4 == w.wsee4 &&
                  a.wsee5 == w.wsee5 && a.wsee6 == w.wsee6 && a.wsee7 == w.wsee7, at);
        }
    }
}

// ---- tiles ------------------------------------------------------------------------------------------------------------------
struct TileKernel {
    const int8_t* data;
    const half* sc;
    half *k, *v, *s, *s1;
    int last, key, n_kv;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int dt = int(it.get_global_id(0));
        const unsigned pitch = unsigned(n_kv * kHd) - 1u;
        es::simd<half, 64> w = mu::q8kv::scales(sc, uint32_t(n_kv) * 8u, key, last);
        es::block_store<half, 256>(k + dt * 256, mu::q8kv::k_tile(reinterpret_cast<const uint32_t*>(data), pitch, unsigned(last), key, dt, es::simd<half, 16>(w.template select<16, 4>(dt >> 1))));
        es::block_store<half, 256>(v + dt * 256, mu::q8kv::v_tile(data, pitch, unsigned(last), key, dt, es::simd<half, 16>(w.template select<16, 4>(dt >> 1))));
        if (dt) return;
        es::block_store<half, 64>(s, w);
        es::block_store<half, 64>(s1, mu::q8kv::scales_by_key(sc, uint32_t(n_kv) * 8u, key, last));
    }
};
void tile_tests(sycl::queue& q) {
    ++stages;
    constexpr int R = 48;
    std::vector<int8_t> h(size_t(R) * 2 * kHd);
    std::vector<half> sc(size_t(R) * 2 * 4);
    for (size_t i = 0; i < h.size(); ++i) h[i] = int8_t(uint8_t(i * 5 + i / 256 * 3));   // every byte, in every row of two heads
    Buffer<int8_t> d(q, h.size());
    Buffer<half> s(q, sc.size()), k(q, 2048), v(q, 2048), g(q, 64), g1(q, 64);
    d.put(h);
    for (int kind = 0; kind < 3; ++kind) {
        for (size_t i = 0; i < sc.size(); ++i) {
            const uint32_t u = mix(uint32_t(i) + 9u);
            sc[i] = kind == 0 ? half(0.01f + uniform01(u) * 0.05f) : kind == 1 ? half_bits(uint16_t(u % 1024)) : i % 3 ? half(511.75f) : half(256.0f * uniform01(u));
        }
        s.put(sc);
        for (int n_kv : {1, 2}) for (int key : {0, 5, 16}) for (int last : {key + 15, key + 9, key}) {
            for (auto* b : {&k, &v, &g, &g1}) q.memset(b->p, 0x5a, b->n * 2);
            q.parallel_for(sycl::nd_range<1>(8, 1), TileKernel{d.p, s.p, k.p, v.p, g.p, g1.p, last, key, n_kv}).wait_and_throw();
            const auto gk = k.get(2048), gv = v.get(2048), gs = g.get(64), gs1 = g1.get(64);
            int bad_k = 0, bad_v = 0, bad_s = 0;
            for (int t = 0; t < 16; ++t) {
                const bool in = key + t <= last;
                const size_t row = size_t(key + t) * n_kv;
                for (int b = 0; b < 4; ++b) {
                    const half want = in ? sc[row * 4 + b] : half(0.0f);
                    bad_s += std::memcmp(&gs[t * 4 + b], &want, 2) != 0 || std::memcmp(&gs1[t * 4 + b], &want, 2) != 0;
                }
                for (int x = 0; x < kHd; ++x) {
                    const int dt = x / 16, e = x % 16;
                    const int value = in ? h[row * kHd + x] : 0;
                    const half want = in ? half(float(value) * float(sc[row * 4 + x / 32])) : half(0.0f);
                    bad_k += float(gk[dt * 256 + e / 2 * 32 + t * 2 + e % 2]) != float(want);
                    bad_v += float(gv[dt * 256 + t / 2 * 32 + e * 2 + t % 2]) != float(want);
                }
            }
            const std::string at = " kind=" + std::to_string(kind) + " n_kv=" + std::to_string(n_kv) + " key=" + std::to_string(key) + " last=" + std::to_string(last) + " wrong values ";
            check(!bad_k, "k_tile" + at + std::to_string(bad_k));
            check(!bad_v, "v_tile" + at + std::to_string(bad_v));
            check(!bad_s, "scales" + at + std::to_string(bad_s));
        }
    }
}

// ---- prompt attention -------------------------------------------------------------------------------------------------------
struct Fa2Variant { const char* name; int h_wg; void (*submit)(sycl::queue&, const mu::Fa2Q8Args&); };
const std::vector<Fa2Variant> kFa2Variants = {
#ifdef B70_MUSE_2K_SWEEP
    {"q8-bykey", 8, mu::submit_fa2_128_q8<8, 8, 128, mu::kQ8ByKey>},
#endif
};
bool fa2_old(sycl::queue& q, const mu::Fa2Q8Args& a) {   // GqaFlashAttnExtXmxKernel<true>, from 32 rows
    return launch_gqa_fa_xmx_ext_if_applicable<true>(q, a.Q, nullptr, nullptr, a.K, a.Ksc, a.V, a.Vsc, a.out, a.M, a.pos0, a.n_heads, a.n_kv_heads, kHd, a.scale, a.swa_window,
                                                     ::b70::kernel_plan::gqa_fa_xmx_plan<true>(), ::b70::prof_emit);
}
bool any_old(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const mu::Fa2Q8Args& a) {
    launch_gqa_attn_impl<true>(q, a.Q, nullptr, nullptr, a.K, a.Ksc, a.V, a.Vsc, a.out, a.M, a.pos0, a.n_heads, a.n_kv_heads, kHd, a.scale, a.swa_window, nullptr, 0, &splitk_ws);
    return true;
}
void fa2_tests(Rig& r) {
    ++stages;
    double worst[kProfiles][3] = {};
    int cases = 0;
    const auto one = [&](const Case& c, Profile p) {
        const std::string at = std::string("fa2 ") + kProfileName[p] + " " + c.name();
        const auto poison = p == kPoison ? poison_of(c) : std::vector<int>{};
        const Cache& kv = r.cache(p);
        const auto qs = queries(c, kv);
        const auto want = reference(c, qs, kv, poison);
        r.load(c, p, qs, poison);
        const mu::Fa2Q8Args a{r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p, c.M, c.pos, c.s.H, c.s.KV, c.swa, kScale};
        const auto judge = [&](const std::string& what, const std::vector<float>& got) {
            const Err e = compare(got, want);
            const bool abs = p == kNormal || p == kCorners || p == kPoison || p == kSubnormalV || p == kLargeK || p == kHugeK;
            check(e.rel < kRelCap && (!abs || e.max < kAbsCap), at + " " + what + " relL2 " + std::to_string(e.rel) + " max " + std::to_string(e.max));
            check(p != kPoison || (e.skipped > 0 && e.skipped < int(want.size())), at + " " + what + ": some rows see the poison and some do not");
            worst[p][0] = std::max(worst[p][0], e.rel), worst[p][1] = std::max(worst[p][1], e.max);
        };
        judge("", r.run(c, at, [&] { return mu::try_launch_fa2_128_q8(r.q, a, kHd); }));
        for (const auto& v : kFa2Variants) if (c.s.ratio() % v.h_wg == 0) judge(v.name, r.run(c, at, [&] { v.submit(r.q, a); return true; }));
        if (p == kNormal) {
            const Err e = compare(r.run(c, at + " old", [&] { return c.M >= 32 ? fa2_old(r.q, a) : any_old(r.q, r.splitk_ws, a); }), want);
            check(e.rel < kRelCap && e.max < kAbsCap, at + " old kernel relL2 " + std::to_string(e.rel));
            worst[p][2] = std::max(worst[p][2], e.rel);
        }
        ++cases;
    };
    for (Shape s : {Shape{32, 2}, {16, 1}, {16, 2}, {8, 1}})
        for (int swa : {0, 2048})
            for (int M : {16, 17, 255, 256, 512})
                for (int pos : {0, 1, 127, 2048, 16384}) one({s, M, pos, swa}, kNormal);
    for (int p = kCorners; p < kProfiles; ++p)
        for (Shape s : {Shape{32, 2}, {16, 1}, {16, 2}})
            for (const auto& [M, pos, swa] : {std::tuple{16, 0, 0}, {17, 1, 0}, {33, 2040, 2048}, {255, 127, 0}, {256, 2048, 2048}, {41, 7, 16}, {512, 1900, 2048}})
                one({s, M, pos, swa}, Profile(p));
    for (int p = 0; p < kProfiles; ++p)
        std::printf("NUM fa2 %-12s worst relL2 %.2e max_abs %.2e%s\n", kProfileName[p], worst[p][0], worst[p][1],
                    p == kNormal ? (" | old kernel relL2 " + std::to_string(worst[p][2])).c_str() : "");
    std::printf("NUM fa2 %d cases\n", cases);
    std::fflush(stdout);
    sycl::queue loose(r.q.get_context(), r.q.get_device());
    check(!mu::try_launch_fa2_128_q8(loose, {r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p, 64, 0, 32, 2, 0, kScale}, kHd), "fa2 refuses an out-of-order queue");
}

// ---- decode and verification attention --------------------------------------------------------------------------------------
template <int GRF, int AHEAD>
void submit_decode(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const mu::GqaXmxQ8Args* a, const mu::GqaXmxQ8WideArgs* w, float* out) {
    if (w) mu::submit_gqa16_xmx_q8<16, GRF, AHEAD, true>(q, *w, out, splitk_ws);
    else mu::submit_gqa16_xmx_q8<16, GRF, AHEAD, false>(q, *a, out, splitk_ws);
}
struct DecodeVariant { const char* name; void (*submit)(sycl::queue&, b70::GqaSplitKWorkspace&, const mu::GqaXmxQ8Args*, const mu::GqaXmxQ8WideArgs*, float*); };
const std::vector<DecodeVariant> kDecodeVariants = {
    {"graph", submit_decode<mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead>},
#ifdef B70_MUSE_2K_SWEEP
    {"a0", submit_decode<128, 0>},
#endif
};
bool decode(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const float* x, const mu::GqaQ8Cache& kv, float* out, const DecodeVariant& v, int splits) {
    if (c.M > 16) {
        const auto meta = c.plan ? mu::tree_wide_meta(*c.plan) : mu::TreeWideMeta{};
        mu::GqaXmxQ8WideArgs a;
        if (!mu::gqa16_xmx_q8_prepare<true>(a, x, kv, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, c.plan ? &meta : nullptr, splits)) return false;
        v.submit(q, splitk_ws, nullptr, &a, out);
        return true;
    }
    const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
    mu::GqaXmxQ8Args a;
    if (!mu::gqa16_xmx_q8_prepare<false>(a, x, kv, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, c.plan ? &meta : nullptr, splits)) return false;
    v.submit(q, splitk_ws, &a, nullptr, out);
    return true;
}
bool decode_graph(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const float* x, const mu::GqaQ8Cache& kv, float* out, const mu::GqaGateQuant& gq = {}, bool* merged = nullptr) {
    if (c.M > 16) {
        const auto meta = c.plan ? mu::tree_wide_meta(*c.plan) : mu::TreeWideMeta{};
        return mu::try_launch_muse_gqa16_xmx_q8_wide(q, splitk_ws, x, kv, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, c.plan ? &meta : nullptr, gq, merged);
    }
    const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
    return mu::try_launch_muse_gqa16_xmx_q8(q, splitk_ws, x, kv, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, c.plan ? &meta : nullptr, gq, merged);
}
// What the graph ran before: MuseGqa16PartKernel<true>, and behind it the kernels for short rows.
bool decode_old(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const float* x, const mu::GqaQ8Cache& kv, float* out) {
    const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
    if (mu::try_launch_muse_gqa16<true>(q, splitk_ws, x, nullptr, nullptr, kv.k, kv.k_sc, kv.v, kv.v_sc, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, c.plan ? &meta : nullptr,
                                        mu::Schedule::Wide)) return true;
    if (c.plan) mu::launch_muse_gqa_tree<true>(q, splitk_ws, x, nullptr, nullptr, kv.k, kv.k_sc, kv.v, kv.v_sc, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, meta);
    else launch_gqa_attn_impl<true>(q, x, nullptr, nullptr, kv.k, kv.k_sc, kv.v, kv.v_sc, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, nullptr, 0, &splitk_ws);
    return true;
}
void decode_tests(Rig& r) {
    ++stages;
    double worst[kProfiles][3] = {};
    int cases = 0, launches = 0;
    const auto one = [&](const Case& c, Profile p) {
        const std::string at = std::string("gqa16 ") + kProfileName[p] + " " + c.name();
        const auto poison = p == kPoison ? poison_of(c) : std::vector<int>{};
        const Cache& kv = r.cache(p);
        const auto qs = queries(c, kv);
        const auto want = reference(c, qs, kv, poison);
        r.load(c, p, qs, poison);
        const auto judge = [&](const std::string& what, const std::vector<float>& got) {
            const Err e = compare(got, want);
            check(e.rel < kRelCap && (p == kLargeV || e.max < kAbsCap), at + " " + what + " relL2 " + std::to_string(e.rel) + " max " + std::to_string(e.max));
            worst[p][0] = std::max(worst[p][0], e.rel), worst[p][1] = std::max(worst[p][1], e.max);
            ++launches;
        };
        judge("dispatch", r.run(c, at, [&] { return decode_graph(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p); }));
        const int tiles = (c.pos - c.first() + 15) / 16 + (c.M + 15) / 16;
        for (const auto& v : kDecodeVariants)
            for (int splits : {0, 1, 2, 8, 16}) {
                if (splits <= tiles && splits <= mu::gqa16_max_splits(c.M, c.s.H))
                    judge(std::string(v.name) + " s" + std::to_string(splits), r.run(c, at, [&] { return decode(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p, v, splits); }));
                else check(!decode(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p, v, splits), at + " refuses " + std::to_string(splits) + " splits");
            }
        if (p == kNormal && c.M <= 16) {
            const Err e = compare(r.run(c, at + " old", [&] { return decode_old(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p); }), want);
            check(e.rel < kRelCap, at + " old kernel relL2 " + std::to_string(e.rel));
            worst[p][2] = std::max(worst[p][2], e.rel);
        }
        ++cases;
    };
    for (int M : {1, 2, 7, 8, 9, 15, 16, 17, 25, 32}) {
        const auto shapes = M >= 3 ? trees(M) : std::vector<Tree>{};
        for (Shape s : {Shape{32, 2}, {16, 1}})
            for (int swa : {0, 2048}) {
                for (int pos : {0, 15, 127, 128, 2047, 16384}) {
                    one({s, M, pos, swa}, kNormal);
                    for (const Tree& t : shapes) one({s, M, pos, swa, &t.plan}, kNormal);
                }
                for (int p = kCorners; p < kProfiles; ++p)
                    for (int pos : {15, 2047}) {
                        one({s, M, pos, swa}, Profile(p));
                        for (const Tree& t : shapes) one({s, M, pos, swa, &t.plan}, Profile(p));
                    }
            }
    }
    for (int p = 0; p < kProfiles; ++p)
        std::printf("NUM gqa16 %-12s worst relL2 %.2e max_abs %.2e%s\n", kProfileName[p], worst[p][0], worst[p][1],
                    p == kNormal ? (" | old kernel relL2 " + std::to_string(worst[p][2])).c_str() : "");
    std::printf("NUM gqa16 %d cases, %d launches\n", cases, launches);

    // The rows for `wo` from the merge: the bits of the attention output, the gate and the rounding in launches of their own.
    constexpr int kWo = 4096;
    const size_t cap = std::max(kq::p32_scratch_bytes(32, kWo), kq::scratch_bytes(16, kWo)) + 65536;
    Buffer<float> gate(r.q, size_t(32) * kWo), copy(r.q, size_t(32) * kWo);
    Buffer<uint8_t> rec(r.q, cap), ref(r.q, cap);
    std::vector<float> g(gate.n);
    for (size_t i = 0; i < g.size(); ++i) g[i] = 2.0f * normal(uint32_t(i) + 23u);
    gate.put(g);
    int fused = 0;
    for (int M : {1, 2, 7, 8, 9, 15, 16, 17, 25, 32})
        for (int pos : {0, 127, 2047, 16384})
            for (int tree = 0; tree <= (M >= 3); ++tree)
                for (bool p32 : {false, true}) {
                    const auto shapes = M >= 3 ? trees(M) : std::vector<Tree>{};
                    const Case c{{32, 2}, M, pos, 2048, tree ? &shapes[1].plan : nullptr};
                    const std::string at = std::string("gate and quant p32=") + (p32 ? "1 " : "0 ") + c.name();
                    const auto qs = queries(c, r.cache(kNormal));
                    r.load(c, kNormal, qs, {});
                    const auto plain = r.run(c, at, [&] { return decode_graph(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p); });
                    const bool shape_ok = p32 ? kq::p32_shape_ok(M, kWo) : kq::int8_shape_ok(M, kWo);
                    const int tiles = (pos - c.first() + 15) / 16 + (M + 15) / 16;
                    const bool expect = shape_ok && mu::gqa16_xmx_splits(M, tiles) >= 2;
                    r.q.memset(rec.p, 0x5a, cap), r.q.memset(ref.p, 0x5a, cap);
                    if (expect) {
                        r.q.memcpy(copy.p, r.out.p, c.size() * 4);
                        must(mu::try_attn_gate_kq_quant(r.q, copy.p, gate.p, ref.p, cap, M, kWo, p32));
                    }
                    bool merged = false;
                    const auto got = r.run(c, at, [&] { return decode_graph(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p, {gate.p, rec.p, cap, mu::i8fast::Mode::p256, true, p32}, &merged); });
                    check(merged == expect, at + ": merged");
                    check(rec.get(cap) == ref.get(cap), at + ": the rows differ from those of separate launches");
                    if (merged) {
                        std::vector<uint8_t> sent(c.size() * 4);
                        std::memcpy(sent.data(), got.data(), sent.size());
                        // r.run() fills out with 0xff before launching; a merged launch must not touch it.
                        check(std::all_of(sent.begin(), sent.end(), [](uint8_t b) { return b == 0xff; }),
                              at + ": a merged launch wrote the attention output");
                    } else {
                        check(!std::memcmp(got.data(), plain.data(), got.size() * 4), at + ": a refused merge leaves the attention output");
                    }
                    fused += merged;
                }
    std::printf("NUM gqa16 gate and quant: %d merged launches\n", fused);
    std::fflush(stdout);
    {   // One K/V head: the merge that rounds knows 32 heads only.
        const Case c{{16, 1}, 8, 2047, 2048};
        r.load(c, kNormal, queries(c, r.cache(kNormal)), {});
        const auto plain = r.run(c, "16 heads", [&] { return decode_graph(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p); });
        bool merged = true;
        const auto got = r.run(c, "16 heads", [&] { return decode_graph(r.q, r.splitk_ws, c, r.x.p, r.args(), r.out.p, {gate.p, rec.p, cap, mu::i8fast::Mode::p256, true, true}, &merged); });
        check(!merged && plain == got, "16 heads: no merge with the gate");
    }
    sycl::queue loose(r.q.get_context(), r.q.get_device());
    check(!decode_graph(loose, r.splitk_ws, {{32, 2}, 8, 128, 0}, r.x.p, r.args(), r.out.p), "gqa16 refuses an out-of-order queue");
}

// ---- times ------------------------------------------------------------------------------------------------------------------
constexpr int kLayers = 13, kBenchRows = 32768 + 32;   // the global layers of Muse
constexpr size_t kFlush = size_t(128) << 20;
struct Layers {
    std::vector<std::unique_ptr<Buffer<int8_t>>> k, v;
    std::vector<std::unique_ptr<Buffer<half>>> ks, vs, k16, v16;
    explicit Layers(sycl::queue& q) {
        const size_t n = size_t(kBenchRows) * 2 * kHd;
        for (int l = 0; l < kLayers; ++l)
            for (int i = 0; i < 2; ++i) {
                std::vector<int8_t> d(n);
                std::vector<half> s(n / 32), f(n);
                parallel(1024, [&](size_t t) {
                    for (size_t j = t * (n / 32) / 1024; j < (t + 1) * (n / 32) / 1024; ++j) {
                        s[j] = half(0.015f + 0.02f * uniform01(uint32_t(j) + uint32_t(l * 2 + i) * 0x1000193u));
                        for (size_t e = j * 32; e < j * 32 + 32; ++e) {
                            d[e] = int8_t(mix(uint32_t(e) ^ (uint32_t(l * 2 + i + 1) << 26)) & 0xffu);
                            f[e] = half(float(s[j]) * d[e]);
                        }
                    }
                });
                (i ? v : k).push_back(std::make_unique<Buffer<int8_t>>(q, n));
                (i ? v : k).back()->put(d);
                (i ? vs : ks).push_back(std::make_unique<Buffer<half>>(q, n / 32));
                (i ? vs : ks).back()->put(s);
                (i ? v16 : k16).push_back(std::make_unique<Buffer<half>>(q, n));
                (i ? v16 : k16).back()->put(f);
            }
    }
};
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
struct Arm { std::string name; std::function<void(int layer)> launch; };
// Median microseconds per layer. Forward and backward in every round, the first round only warms up, L2 flushed every time.
void bench(sycl::queue& q, Buffer<uint8_t>& flush, const std::string& at, const std::vector<Arm>& arms, int rounds) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush.p, 0x5a ^ (i & 1), flush.n).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < kLayers; ++l) arms[a].launch(l);
            q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / kLayers);
        }
    const double base = median(t[0]);
    for (int a = 0; a < n; ++a) {
        const auto [lo, hi] = std::minmax_element(t[a].begin(), t[a].end());
        std::printf("ABBA %-24s %-22s %9.1f us/L (%.1f .. %.1f)  x%.2f\n", at.c_str(), arms[a].name.c_str(), median(t[a]), *lo, *hi, base / median(t[a]));
    }
    std::fflush(stdout);
}
void bench_tests(sycl::queue& q, const Options& o) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    ++stages;
    Buffer<uint8_t> flush(q, kFlush);
    Layers kv(q);
    Buffer<float> x(q, size_t(512) * 32 * kHd), out(q, x.n);
    std::vector<float> h(x.n);
    parallel(1024, [&](size_t t) { for (size_t i = t * h.size() / 1024; i < (t + 1) * h.size() / 1024; ++i) h[i] = normal(uint32_t(i)); });
    x.put(h);
    for (int pos : {0, 4096, 8192, 16384}) {
        const auto args = [&, pos](int l) { return mu::Fa2Q8Args{x.p, kv.k[l]->p, kv.v[l]->p, kv.ks[l]->p, kv.vs[l]->p, out.p, 512, pos, 32, 2, 0, kScale}; };
        std::vector<Arm> arms{{"old q8 (ext xmx)", [&](int l) { must(fa2_old(q, args(l))); }},
                              {"q8 (graph)", [&](int l) { must(mu::try_launch_fa2_128_q8(q, args(l), kHd)); }},
                              {"f16 fa2-128", [&](int l) { must(mu::try_launch_fa2_128(q, {x.p, kv.k16[l]->p, kv.v16[l]->p, out.p, 512, pos, 32, 2, 0, kScale}, kHd)); }}};
        for (const auto& v : kFa2Variants) arms.push_back({v.name, [&](int l) { v.submit(q, args(l)); }});
        bench(q, flush, "fa2 M=512 pos=" + std::to_string(pos), arms, o.rounds);
    }
    for (int M : {1, 8, 16})
        for (int pos : {2048, 8192, 16384, 32768}) {
            const Case c{{32, 2}, M, pos, 0};
            const auto cache = [&](int l) { return mu::GqaQ8Cache{kv.k[l]->p, kv.ks[l]->p, kv.v[l]->p, kv.vs[l]->p}; };
            std::vector<Arm> arms{{"old q8 (gqa16 simt)", [&](int l) { must(decode_old(q, splitk_ws, c, x.p, cache(l), out.p)); }},
                                  {"q8 (graph)", [&](int l) { must(decode_graph(q, splitk_ws, c, x.p, cache(l), out.p)); }},
                                  {"f16 xmx", [&](int l) { must(mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x.p, kv.k16[l]->p, kv.v16[l]->p, out.p, M, pos, 32, 2, kHd, kScale, 0, nullptr)); }}};
            for (size_t i = 1; i < kDecodeVariants.size(); ++i) arms.push_back({kDecodeVariants[i].name, [&, i](int l) { must(decode(q, splitk_ws, c, x.p, cache(l), out.p, kDecodeVariants[i], 0)); }});
            bench(q, flush, "gqa16 M=" + std::to_string(M) + " pos=" + std::to_string(pos), arms, o.rounds);
        }
}
} // namespace

// Codex P1 regression: a masked future key with scale >= 512 triggers k_cold/v_cold; visible safe keys must stay bit-identical.
void causal_invariance_test(sycl::queue& q) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    constexpr int H = 32, KV = 2, M = 16, T = 16;
    Buffer<float> x(q, size_t(M) * H * kHd), out0(q, size_t(M) * H * kHd), out1(q, size_t(M) * H * kHd);
    Buffer<int8_t> k(q, size_t(T) * KV * kHd), v(q, size_t(T) * KV * kHd);
    Buffer<sycl::half> ks(q, size_t(T) * KV * 4), vs(q, size_t(T) * KV * 4);
    std::vector<float> hx(x.n, 1.0f);
    std::vector<int8_t> hk(k.n, 0), hv(v.n, 0);
    std::vector<sycl::half> hks(ks.n, sycl::half(1.0f)), hvs(vs.n, sycl::half(1.0f));
    for (int kh = 0; kh < KV; ++kh) {
        for (int d = 0; d < kHd; ++d) {
            hk[(size_t(0) * KV + kh) * kHd + d] = 3;
            hk[(size_t(1) * KV + kh) * kHd + d] = 4;
            hv[(size_t(0) * KV + kh) * kHd + d] = 1;
        }
        for (int sb = 0; sb < 4; ++sb) {
            hks[(size_t(0) * KV + kh) * 4 + sb] = sycl::half(511.75f);
            hks[(size_t(1) * KV + kh) * 4 + sb] = sycl::half(383.75f);
        }
    }
    x.put(hx); k.put(hk); v.put(hv); vs.put(hvs);
    const auto run_both = [&](bool poison_k2) {
        auto sc = hks;
        if (poison_k2) {
            for (int kh = 0; kh < KV; ++kh)
                for (int sb = 0; sb < 4; ++sb) sc[(size_t(2) * KV + kh) * 4 + sb] = sycl::half(512.0f);
        }
        ks.put(sc);
        must(mu::try_launch_fa2_128_q8(q, {x.p, k.p, v.p, ks.p, vs.p, out0.p, M, 0, H, KV, 0, 1.0f / 128.0f}, kHd));
        must(mu::try_launch_muse_gqa16_xmx_q8(q, splitk_ws, x.p, {k.p, ks.p, v.p, vs.p}, out1.p, M, 0, H, KV, kHd, 1.0f / 128.0f, 0, nullptr));
        q.wait_and_throw();
        return std::pair{out0.get(out0.n), out1.get(out1.n)};
    };
    const auto [fa2_a, gqa_a] = run_both(false);
    const auto [fa2_b, gqa_b] = run_both(true);
    const size_t row1 = size_t(1) * H * kHd;
    check(std::memcmp(fa2_a.data() + row1, fa2_b.data() + row1, size_t(H) * kHd * 4) == 0,
          "fa2 causal invariance: masked K2 scale=512 altered row 1");
    check(std::memcmp(gqa_a.data() + row1, gqa_b.data() + row1, size_t(H) * kHd * 4) == 0,
          "gqa16 causal invariance: masked K2 scale=512 altered row 1");
}

int main(int argc, char** argv) {
    Options o;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--host") o.host = true;
            else if (a == "--no-bench") o.bench = false;
            else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
            else if (a == "--rounds" && i + 1 < argc) o.rounds = std::max(1, std::atoi(argv[++i]));
            else throw std::invalid_argument("unknown argument " + a);
        }
        if (o.runs("host")) host_tests();
        if (!o.host && o.only != "host") {
            sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
            const auto dev = q.get_device().get_info<sycl::info::device::name>();
            std::printf("DEV %s driver %s\n", dev.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
            check(dev.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + dev);
            if (o.runs("tile")) { tile_tests(q); causal_invariance_test(q); }
            if (o.runs("fa2") || o.runs("gqa16")) {
                Rig r(q);
                if (o.runs("fa2")) fa2_tests(r);
                if (o.runs("gqa16")) decode_tests(r);
            }
            if (o.bench && o.runs("bench")) bench_tests(q, o);
        }
        if (!stages) throw std::invalid_argument("--only selects nothing");
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    std::printf("GPU_MUSE_2K %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
