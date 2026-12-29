// Muse Glimmer 1.5 on one B70, wave 1F: verification attention on the XMX units (muse_glimmer_gqa16_decode.hpp), tuning of the
// prompt attention (muse_glimmer_fa2_128.hpp), and the weight bandwidth of the int8 kernels (muse_glimmer_int8_fast.hpp).
//
//   (no flag)    host checks, numerics on the first GPU, then the ABBA times. The last line is GPU_MUSE_W1F PASS or FAIL.
//   --host       host checks only. Opens no device.
//   --no-bench   numerics only          --no-num     times only          --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --only NAME  attn, fa2, split or team            --sweep      attn: times for fixed split counts and work-group shapes too
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//
// Times are never a check. A PICK line names the fastest arm of a cell and the one that the graph runs. K, V, weights and
// activations are synthetic, so the errors compare the arms here and are not the errors on model activations.
#include "gemma4_swa_kv_ring.hpp"
#include "muse_glimmer_fa2_128.hpp"
#include "muse_glimmer_gqa16_decode.hpp"
#include "muse_glimmer_int8_fast.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mu = b70::muse;
namespace i8 = b70::muse::i8fast;
namespace vn = b70::q4k_muse_vnni;
namespace ring = b70::gemma4_ring;
using half = sycl::half;
using i8::Mode;
using i8::Read;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}
template <class F>
void parallel(int n, F f) {
    const int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 32);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (int i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}

constexpr int kHeads = 32, kKv = 2, kHd = 128, kWindow = 2048, kCap = ring::ring_cap(kWindow), kRows = 2 * kCap, kLayers = 52;
constexpr size_t kGuard = 4096, kFlush = size_t(128) << 20;
const float kScale = 1.0f / std::sqrt(float(kHd));

struct Options {
    bool host = false, bench = true, num = true, sweep = false;
    int rounds = 5;
    std::string only;
    bool runs(const char* name) const { return only.empty() || only == name; }
};

// ---- trees --------------------------------------------------------------------------------------------------------------
struct Tree {
    std::string name;
    mu::TreeDeviceMeta meta;
};
mu::TreeDeviceMeta tree(const std::vector<int>& parents) {
    mu::df2::DdTreePlan plan;
    plan.n = int(parents.size());
    for (int i = 0; i < plan.n; ++i) plan.parent[i] = int8_t(parents[i]);
    mu::df2::finalize_tree_plan(plan);
    return mu::tree_device_meta(plan);
}
std::vector<Tree> trees(int M) {
    std::vector<int> chain(M), star(M), comb(M), deep(M);
    for (int i = 0; i < M; ++i) {
        chain[i] = i - 1;
        star[i] = i ? 0 : -1;
        comb[i] = i < 2 ? i - 1 : i % 2 ? i - 2 : i - 1;              // a leaf at every second node of the spine
        deep[i] = i == M / 2 + 1 ? 0 : i - 1;                         // two long branches from the root
    }
    std::vector<Tree> out{{"chain", tree(chain)}, {"star", tree(star)}, {"comb", tree(comb)}, {"deep", tree(deep)}};
    for (uint32_t seed : {1u, 2u, 3u}) {
        std::vector<int> p(M, -1);
        for (int i = 1; i < M; ++i) {   // DFS: extend the previous row or go back to one of its ancestors
            int at = i - 1;
            for (uint32_t back = mix(seed * 100u + uint32_t(i)) % 4u; back && at; --back) at = p[at];
            p[i] = at;
        }
        out.push_back({"random" + std::to_string(seed), tree(p)});
    }
    return out;
}
struct Case {
    int M, pos, swa;
    const mu::TreeDeviceMeta* meta = nullptr;
    std::string kind = "linear";
    int end(int m) const { return pos + (meta ? meta->node_depth(m) : m) + 1; }
    int start(int m) const { return swa > 0 && end(m) > swa ? end(m) - swa : 0; }
    size_t key(int m, int t) const { return meta ? mu::TreeDeviceMeta::physical(meta->ancestors(m), pos, t) : size_t(t); }
    size_t size() const { return size_t(M) * kHeads * kHd; }
    std::string name() const {
        return kind + " M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " swa=" + std::to_string(swa);
    }
};

// ---- host checks ----------------------------------------------------------------------------------------------------------
void host_attention() {
    for (int sw = 0; sw <= 1; ++sw)
        for (int ll = 0; ll <= 1; ++ll)
            for (int q8 = 0; q8 <= 1; ++q8)
                for (int ver = 0; ver <= 1; ++ver)
                    for (int M = -1; M <= 40; ++M)
                        check(mu::gqa16_xmx_policy_enabled(sw, ll, q8, ver, M) == (sw && !ll && !q8 && M >= 1 && M <= (ver ? 16 : 15)),
                              "gqa16_xmx_policy_enabled");

    alignas(64) static float f[32];
    alignas(64) static half h[32];
    struct In {
        const float* q = f;
        const half *k = h, *v = h;
        const float* out = f;
        int M = 16, pos = 2048, H = 32, KV = 2, hd = 128, swa = 2048, splits = 0;
        const mu::TreeDeviceMeta* meta = nullptr;
    };
    const auto ok = [](const In& i, mu::GqaXmxArgs* got = nullptr) {
        mu::GqaXmxArgs a;
        const bool r = mu::gqa16_xmx_prepare(a, i.q, i.k, i.v, i.out, i.M, i.pos, i.H, i.KV, i.hd, kScale, i.swa, i.meta, i.splits);
        if (got) *got = a;
        return r;
    };
    check(ok({}), "the Muse shape is accepted");
    const auto refuse = [&](const char* what, auto change) {
        In i;
        change(i);
        check(!ok(i), std::string("gqa16 xmx refuses ") + what);
    };
    refuse("null Q", [](In& i) { i.q = nullptr; });
    refuse("null K", [](In& i) { i.k = nullptr; });
    refuse("null V", [](In& i) { i.v = nullptr; });
    refuse("a null output", [](In& i) { i.out = nullptr; });
    refuse("unaligned Q", [](In& i) { i.q += 1; });
    refuse("unaligned K", [](In& i) { i.k += 16; });
    refuse("unaligned V", [](In& i) { i.v += 1; });
    refuse("an unaligned output", [](In& i) { i.out += 8; });
    for (int M : {-1, 0, 17, 512}) refuse("M", [M](In& i) { i.M = M; });
    for (int H : {0, 16, 31, 64}) refuse("query heads", [H](In& i) { i.H = H; });
    for (int KV : {0, 1, 4, 32}) refuse("K/V heads", [KV](In& i) { i.KV = KV; });
    for (int hd : {0, 64, 256}) refuse("a head width", [hd](In& i) { i.hd = hd; });
    for (int pos : {-1, (1 << 24) - 63, std::numeric_limits<int>::max()}) refuse("a position", [pos](In& i) { i.pos = pos; });
    refuse("a negative window", [](In& i) { i.swa = -1; });
    refuse("more splits than the scratch holds", [](In& i) { i.splits = 32; });
    refuse("negative splits", [](In& i) { i.splits = -1; });
    refuse("a split without keys", [](In& i) { i.pos = 32; i.splits = 4; });
    check(ok({.M = 15, .splits = 32}) && ok({.splits = 31}) && ok({.pos = 32, .splits = 3}), "the most splits that fit");

    // Trees. nib: ancestor rows of one node, the root first.
    const auto nib = [](std::initializer_list<int> rows) {
        uint64_t v = 0;
        int at = 0;
        for (int r : rows) v |= uint64_t(r) << (4 * at++);
        return v;
    };
    mu::TreeDeviceMeta t{};
    t.depth_nibbles = nib({0, 1, 2, 1});
    t.anc_nibbles[0] = nib({0}), t.anc_nibbles[1] = nib({0, 1}), t.anc_nibbles[2] = nib({0, 1, 2}), t.anc_nibbles[3] = nib({0, 3});
    const auto with = [&](auto change) {
        mu::TreeDeviceMeta b = t;
        change(b);
        In i;
        i.M = 4;
        i.meta = &b;
        return ok(i);
    };
    check(with([](auto&) {}), "a tree of four rows is accepted");
    check(!with([&](auto& b) { b.anc_nibbles[3] = nib({9, 3}); }), "a parent past M");
    check(!with([&](auto& b) { b.anc_nibbles[2] = nib({0, 3, 2}); }), "a parent behind its child");
    check(!with([&](auto& b) { b.anc_nibbles[2] = nib({1, 0, 2}); }), "ancestors out of order");
    check(!with([&](auto& b) { b.anc_nibbles[2] = nib({0, 0, 2}); }), "an ancestor listed twice");
    check(!with([&](auto& b) { b.anc_nibbles[3] = nib({0, 2}); }), "a row that does not see itself");
    check(!with([&](auto& b) { b.depth_nibbles = nib({0, 2, 2, 1}); }), "a depth beyond the row");
    check(!with([&](auto& b) { b.depth_nibbles = nib({0, 0, 2, 1}); }), "a second root");
    check(!with([&](auto& b) { b.depth_nibbles = nib({1, 1, 2, 1}); }), "a root below depth 0");
    check(!with([&](auto& b) {   // row 3 claims 1 and 2 as ancestors but not the root
        b.depth_nibbles = nib({0, 1, 2, 2});
        b.anc_nibbles[3] = nib({1, 2, 3});
    }), "a path that is not that of the parent");

    // Geometry against the definition: the keys that a row sees, by tiles, are the keys of Case.
    for (int M : {1, 2, 3, 7, 8, 9, 15, 16})
        for (int swa : {0, 5, 16, 40, 2048})
            for (int pos : {0, 1, 15, 16, 17, 63, 2040, 2048, 2500}) {
                std::vector<Tree> ts = trees(M);
                ts.push_back({"linear", {}});
                for (const Tree& tr : ts) {
                    const Case c{M, pos, swa, tr.name == "linear" ? nullptr : &tr.meta, tr.name};
                    mu::GqaXmxArgs a;
                    In i;
                    i.M = M, i.pos = pos, i.swa = swa, i.meta = c.meta;
                    bool good = ok(i, &a) && a.lo >= 0 && a.lo <= pos && a.lo + a.prefix * 16 >= pos &&
                                a.splits >= 1 && a.splits <= a.prefix + 1 && size_t(M) * 32 * 130 * size_t(a.splits) <= b70::detail::kGqaSplitkRowCapFloats;
                    const uint64_t see[4] = {a.see0, a.see1, a.see2, a.see3};
                    for (int m = 0; good && m < M; ++m) {
                        std::vector<int> want(size_t(pos + 16)), got = want;
                        for (int k = c.start(m); k < c.end(m); ++k) want[c.key(m, k)] = 1;
                        const int lo = std::max(0, a.window + int((a.depth >> (4 * m)) & 15u));
                        for (int k = std::max(lo, a.lo); k < pos; ++k) got[size_t(k)] = 1;
                        good = lo >= a.lo || lo >= pos;
                        for (int j = 0; j < 16; ++j)
                            if (see[m / 4] >> (16 * (m % 4) + j) & 1u) got[size_t(pos + j)] = 1;
                        good = good && want == got;
                    }
                    check(good, "gqa16 xmx geometry " + c.name());
                }
            }
    // A window of the ring is one piece of its 2 * cap rows, wherever the text is: no tile wraps.
    bool one_piece = true;
    for (int pos = 0; pos < 5 * kCap; ++pos)
        for (int M : {1, 16}) {
            const int at = pos - ring::ring_shift(pos, kWindow, kCap), lo = std::max(0, at + 1 - kWindow);
            one_piece = one_piece && ring::ring_span_ok(pos, M, kWindow, kCap) && at + M <= kRows && lo <= kCap &&
                        (pos + 1 < kWindow || at + 1 >= kWindow);
        }
    check(one_piece, "the ring gives every call one contiguous range");
}

void host_int8() {
    for (int ks : {0, 1, 2, 3, 4, 6, 8}) check(i8::ks_ok(ks, 6656), "ks_ok");
    for (int ks : {-1, 5, 7, 9}) check(!i8::ks_ok(ks, 6656), "ks_ok refuses");
    i8::Config c = i8::parse_config(nullptr, nullptr, nullptr);
    check(!c.tune && !c.split_ks(19968, 6656, true) && !c.split_ks(6656, 19968, false) && c.gate_up_team() == i8::Team::whole,
          "without the switch every split is that of select_ks");
    c.tune = true;
    check(c.split_ks(19968, 6656, true) == 6 && c.split_ks(6656, 19968, false) == 3 && c.gate_up_team() == i8::Team::balanced, "the measured splits");
    check(!c.split_ks(19968, 6656, false) && !c.split_ks(6656, 19968, true) && !c.split_ks(6656, 4096, false) && !c.split_ks(9984, 6656, true) &&
          !c.split_ks(8704, 6656, false), "no other shape is touched");
}

// ---- device ----------------------------------------------------------------------------------------------------------------
template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    void put(const std::vector<T>& v) { q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw(); }
};
struct Err {
    double rel = INFINITY, max = INFINITY;
};
template <class A, class B>
Err distance(const std::vector<A>& got, const std::vector<B>& want) {
    double num = 0, den = 0, top = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(double(got[i]))) return {};
        const double e = std::abs(double(got[i]) - double(want[i]));
        num += e * e;
        den += double(want[i]) * double(want[i]);
        top = std::max(top, e);
    }
    return {std::sqrt(num / std::max(den, 1e-300)), top};
}
struct Arm {
    std::string name;
    std::function<void(int layer)> launch;
};
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
// Median microseconds per arm for all layers, in the order 1 2 .. n n .. 2 1, the first round only warms up, L2 flushed every time.
std::vector<double> abba(sycl::queue& q, uint8_t* flush, const std::vector<Arm>& arms, int layers, int rounds) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < layers; ++l) arms[a].launch(l);
            q.wait_and_throw();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (round >= 0) t[a].push_back(us);
        }
    std::vector<double> med;
    for (auto& v : t) med.push_back(median(v));
    return med;
}
// gb: weight bytes of one launch times 1e-9, 0 for attention.
size_t report(const std::string& cell, const std::vector<Arm>& arms, const std::vector<double>& us, int layers, double gb, const std::string& graph) {
    size_t best = 0;
    for (size_t a = 0; a < arms.size(); ++a) {
        if (us[a] < us[best]) best = a;
        std::printf("ABBA %-26s %-24s %8.1f us/launch %7.3f ms/52L  x%.3f", cell.c_str(), arms[a].name.c_str(), us[a] / layers,
                    us[a] / layers * kLayers * 1e-3, us[0] / us[a]);
        if (gb > 0) std::printf("  %6.1f GB/s", gb * layers / us[a] * 1e6);
        std::printf("\n");
    }
    std::printf("PICK %-26s fastest %s, the graph runs %s\n", cell.c_str(), arms[best].name.c_str(), graph.c_str());
    std::fflush(stdout);
    return best;
}

// ---- 1. verification attention ------------------------------------------------------------------------------------------
struct Cache {
    std::vector<half> k, v;
    explicit Cache(bool outliers) : k(size_t(kRows) * kKv * kHd), v(k.size()) {
        parallel(kRows * kKv, [&, outliers](int row) {
            for (int d = 0; d < kHd; ++d) {
                const size_t i = size_t(row) * kHd + d;
                float a = normal(uint32_t(i) * 4u), b = normal(uint32_t(i) * 4u + 1u);
                if (outliers) {
                    if (d == 17 || d == 90) a *= 12.0f;                       // massive dimensions of K
                    if (mix(uint32_t(i) + 77u) % 200 == 0) b *= 400.0f;       // single values of V
                    if (mix(uint32_t(row) + 5u) % 64 == 0) b *= 50.0f;        // whole rows of V
                }
                k[i] = half(a);
                v[i] = half(b);
            }
        });
    }
};
// Flat rows, and rows with one key that stands out a little or a lot.
std::vector<float> queries(const Case& c, const Cache& kv, bool outliers) {
    std::vector<float> q(c.size());
    parallel(c.M * kHeads, [&](int i) {
        const int m = i / kHeads, h = i % kHeads;
        const uint32_t id = mix(uint32_t(i) * 977u + uint32_t(c.pos) * 31u + 5u);
        const float pull = id % 4 == 0 ? 0.4f : id % 4 == 1 ? 1.5f : 0.0f;
        const int t = c.start(m) + int(mix(id) % uint32_t(c.end(m) - c.start(m)));
        const half* key = kv.k.data() + (c.key(m, t) * kKv + size_t(h) / 16) * kHd;
        for (int d = 0; d < kHd; ++d) {
            float v = normal(id + uint32_t(d) * 0x9e3779b9u) + (outliers ? 0.1f : 1.0f) * pull * float(key[d]);
            if (outliers && d == 17) v *= 4.0f;
            q[size_t(i) * kHd + d] = v;
        }
    });
    return q;
}
std::vector<double> reference(const Case& c, const std::vector<float>& q, const Cache& kv) {
    std::vector<double> out(c.size());
    parallel(c.M * kHeads, [&](int i) {
        const int m = i / kHeads, kvh = i % kHeads / 16, lo = c.start(m), n = c.end(m) - lo;
        std::vector<double> s(n);
        double top = -INFINITY, sum = 0;
        const float* x = q.data() + size_t(i) * kHd;
        for (int t = 0; t < n; ++t) {
            const half* k = kv.k.data() + (c.key(m, lo + t) * kKv + kvh) * kHd;
            double d = 0;
            for (int j = 0; j < kHd; ++j) d += double(x[j]) * double(float(k[j]));
            top = std::max(top, s[t] = d * double(kScale));
        }
        double* o = out.data() + size_t(i) * kHd;
        for (int t = 0; t < n; ++t) {
            const double w = std::exp(s[t] - top);
            const half* v = kv.v.data() + (c.key(m, lo + t) * kKv + kvh) * kHd;
            sum += w;
            for (int d = 0; d < kHd; ++d) o[d] += w * double(float(v[d]));
        }
        for (int d = 0; d < kHd; ++d) o[d] /= sum;
    });
    return out;
}

struct XmxVariant {
    const char* name;
    decltype(&mu::submit_gqa16_xmx<16, 1, 2, 1>) submit;
};
constexpr XmxVariant kXmx[] = {
    {"h16-t1-f2-a1", mu::submit_gqa16_xmx<16, 1, 2, 1>}, {"h16-t1-f2-a2", mu::submit_gqa16_xmx<16, 1, 2, 2>},
    {"h16-t2-f2-a1", mu::submit_gqa16_xmx<16, 2, 2, 1>}, {"h16-t1-f1-a1", mu::submit_gqa16_xmx<16, 1, 1, 1>},
    {"h16-t1-f2", mu::submit_gqa16_xmx<16, 1, 2>},       {"h16-t1-f1", mu::submit_gqa16_xmx<16, 1, 1>},
    {"h8-t1-f2", mu::submit_gqa16_xmx<8, 1, 2>},         {"h8-t1-f2-a1", mu::submit_gqa16_xmx<8, 1, 2, 1>},
};
void run_xmx(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const XmxVariant& v, const Case& c, const float* x, const half* k, const half* val, float* out, int splits) {
    mu::GqaXmxArgs a;
    if (!mu::gqa16_xmx_prepare(a, x, k, val, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, c.meta, splits))
        throw std::runtime_error("gqa16 xmx refused " + c.name());
    v.submit(q, a, out, splitk_ws, {});
}
bool run_graph(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const float* x, const half* k, const half* v, float* out) {
    return mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x, k, v, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, c.meta);
}
bool run_gqa16(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const float* x, const half* k, const half* v, float* out, mu::Schedule s) {
    return mu::try_launch_muse_gqa16<false>(q, splitk_ws, x, k, v, nullptr, nullptr, nullptr, nullptr, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa,
                                            c.meta, s);
}
// MuseGqa16PartKernel with Schedule::Serial. It leaves linear rows and trees below 128 keys to others: there the tree kernel.
void run_serial(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const float* x, const half* k, const half* v, float* out) {
    if (run_gqa16(q, splitk_ws, c, x, k, v, out, mu::Schedule::Serial)) return;
    const auto meta = c.meta ? *c.meta : trees(c.M)[0].meta;
    mu::launch_muse_gqa_tree<false>(q, splitk_ws, x, k, v, nullptr, nullptr, nullptr, nullptr, out, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, meta);
}

struct Rig {
    sycl::queue& q;
    Buffer<half> k, v;
    Buffer<float> x, out;
    b70::GqaSplitKWorkspace splitk_ws;
    explicit Rig(sycl::queue& q)
        : q(q), k(q, size_t(kRows) * kKv * kHd), v(q, k.n), x(q, size_t(512) * kHeads * kHd), out(q, x.n + kGuard / 4) {
        splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    }
    // NaN outside the rows that some query of the call sees.
    void load(const Case& c, const Cache& kv, const std::vector<float>& qs) {
        int lo = c.start(0);
        for (int m = 1; m < c.M; ++m) lo = std::min(lo, c.start(m));
        lo = std::min(lo, c.pos);
        const size_t row = size_t(kKv) * kHd, end = size_t(c.pos + c.M) * row;
        for (auto [b, from] : {std::pair{&k, &kv.k}, {&v, &kv.v}}) {
            q.memset(b->p, 0xff, b->n * 2);
            q.memcpy(b->p + size_t(lo) * row, from->data() + size_t(lo) * row, (end - size_t(lo) * row) * 2);
        }
        x.put(qs);
        q.wait_and_throw();
    }
    template <class Launch>
    std::vector<float> run(size_t n, const std::string& what, Launch launch) {
        q.memset(out.p, 0xff, n * 4);
        q.memset(out.p + n, 0x5a, kGuard);
        launch();
        q.wait_and_throw();
        std::vector<float> got(n + kGuard / 4);
        q.memcpy(got.data(), out.p, got.size() * 4).wait_and_throw();
        const auto* tail = reinterpret_cast<const uint8_t*>(got.data() + n);
        check(std::all_of(tail, tail + kGuard, [](uint8_t b) { return b == 0x5a; }), what + " writes past its output");
        got.resize(n);
        return got;
    }
};

constexpr double kCap2e3 = 2e-3, kCapNormal = 3e-4;   // the second one on data without outliers
void attention_numerics(Rig& r) {
    for (int data = 0; data <= 1; ++data) {
        const bool outliers = data == 1;
        const Cache kv(outliers);
        Err worst_serial{0, 0}, worst_fp64{0, 0}, base_fp64{0, 0};
        std::string worst_at;
        int cases = 0;
        std::map<int, Err> by_pos;
        const auto one = [&](const Case& c, bool all) {
            const std::string at = std::string(outliers ? "outliers " : "") + c.name();
            const auto qs = queries(c, kv, outliers);
            r.load(c, kv, qs);
            const auto want = reference(c, qs, kv);
            const auto serial = r.run(c.size(), at + " serial", [&] { run_serial(r.q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, r.out.p); });
            const Err b = distance(serial, want);
            const auto judge = [&](const std::string& arm, const std::vector<float>& got) {
                const Err s = distance(got, serial), f = distance(got, want);
                check(s.rel < (outliers ? kCap2e3 : kCapNormal) && f.rel < (outliers ? kCap2e3 : kCapNormal), at + " " + arm + " relL2 " + std::to_string(s.rel) + " against serial, " +
                                                                std::to_string(f.rel) + " against FP64");
                if (s.rel > worst_serial.rel) worst_at = at + " " + arm;
                worst_serial = {std::max(worst_serial.rel, s.rel), std::max(worst_serial.max, s.max)};
                worst_fp64 = {std::max(worst_fp64.rel, f.rel), std::max(worst_fp64.max, f.max)};
                Err& p = by_pos.try_emplace(c.pos, Err{0, 0}).first->second;
                p = {std::max(p.rel, s.rel), std::max(p.max, s.max)};
            };
            base_fp64 = {std::max(base_fp64.rel, b.rel), std::max(base_fp64.max, b.max)};
            bool taken = false;
            judge("graph", r.run(c.size(), at + " graph", [&] { taken = run_graph(r.q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, r.out.p); }));
            check(taken, at + " was refused");
            if (all) {
                mu::GqaXmxArgs a;
                (void)mu::gqa16_xmx_prepare(a, r.x.p, r.k.p, r.v.p, r.out.p, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, c.meta);
                const int most = std::min(a.prefix + 1, mu::gqa16_max_splits(c.M, kHeads));
                for (int splits : {1, 2, 3, 7, most}) {
                    if (splits > most) continue;
                    std::vector<float> first;
                    for (const XmxVariant& v : kXmx) {
                        const std::string arm = std::string(v.name) + " splits=" + std::to_string(splits);
                        const auto got = r.run(c.size(), at + " " + arm, [&] { run_xmx(r.q, r.splitk_ws, v, c, r.x.p, r.k.p, r.v.p, r.out.p, splits); });
                        if (first.empty()) judge(arm, first = got);
                        else check(std::memcmp(got.data(), first.data(), got.size() * 4) == 0, at + " " + arm + " has the bits of the first shape");
                    }
                }
            }
            ++cases;
        };
        for (int M : {1, 2, 3, 4, 7, 8, 9, 15, 16}) {
            const auto shapes = trees(M);
            for (int pos : {0, 1, 15, 16, 17, 63, 64, 316, 1024, 2048, 2500, kCap - 7, kRows - M})
                for (int swa : {0, kWindow}) {
                    if (swa && pos < 1024) continue;   // no row has a full window: the case above
                    if (!swa && pos > 2500) continue;
                    const bool all = !outliers && (M == 3 || M == 9 || M == 16) && (pos == 17 || pos == 316 || pos == 2500);
                    one({M, pos, swa}, all);
                    if (M < 3) continue;
                    for (size_t t = 0; t < shapes.size(); ++t)
                        if (t >= 1 && (!outliers || t == 3 || t == 5)) one({M, pos, swa, &shapes[t].meta, shapes[t].name}, all && t == 4);
                }
        }
        for (int swa : {5, 20, 300})   // windows shorter than the tail, than two tiles, and than the history
            for (int pos : {0, 3, 33, 700}) {
                one({16, pos, swa}, false);
                const auto shapes = trees(16);
                one({16, pos, swa, &shapes[4].meta, shapes[4].name}, false);
            }
        for (const auto& [pos, e] : by_pos) std::printf("NUM  attn %-8s pos=%-5d against serial: relL2 %.2e max_abs %.2e\n", outliers ? "outliers" : "normal", pos, e.rel, e.max);
        std::printf("NUM  attn %-8s %d cases | worst relL2/max_abs: xmx against serial %.2e/%.2e, xmx against FP64 %.2e/%.2e, serial against FP64 %.2e/%.2e | at %s\n",
                    outliers ? "outliers" : "normal", cases, worst_serial.rel, worst_serial.max, worst_fp64.rel, worst_fp64.max, base_fp64.rel, base_fp64.max,
                    worst_at.c_str());
        std::fflush(stdout);
        if (outliers) continue;

        // Masked future nonfinite V (+Inf / -Inf / NaN) must never contaminate row 0 via 0 * Inf DPAS.
        {
            const Case c{2, 16, 0};
            const auto qs = queries(c, kv, false);
            r.load(c, kv, qs);
            const size_t row = size_t(kKv) * kHd;
            std::vector<half> poison(row, half(std::numeric_limits<float>::infinity()));
            r.q.memcpy(r.v.p + size_t(c.pos + 1) * row, poison.data(), row * sizeof(half)).wait_and_throw();
            const auto want = reference(c, qs, kv);
            const auto got = r.run(c.size(), "masked inf future V", [&] { run_xmx(r.q, r.splitk_ws, kXmx[0], c, r.x.p, r.k.p, r.v.p, r.out.p, 1); });
            bool ok = true;
            for (int h = 0; h < kHeads * kHd; ++h) {
                const float g = got[size_t(h)], w = want[size_t(h)];
                if (!std::isfinite(g) || std::fabs(g - w) > 5e-3f * (1.0f + std::fabs(w))) { ok = false; break; }
            }
            check(ok, "masked inf future V does not contaminate row 0");
        }

        // The limit rejects a window that is short by one key, and a row that sees the leaf beside it.
        {
            const auto shapes = trees(16);
            const Case good{16, 316, 300, &shapes[2].meta, "comb"};
            Case window = good, linear = good;
            window.swa = 299;
            linear.meta = nullptr;
            const auto qs = queries(good, kv, false);
            r.load(good, kv, qs);
            const auto want = reference(good, qs, kv);
            for (const Case& c : {window, linear}) {
                const Err e = distance(r.run(c.size(), "control", [&] { check(run_graph(r.q, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, r.out.p), "control accepted"); }), want);
                std::printf("NUM  attn control %-8s relL2 %.2e\n", c.meta ? "window" : "mask", e.rel);
                check(e.rel > 3 * kCapNormal, "the limit must reject a wrong window or mask");
            }
        }

        // The same text in a ring, with its twin rows and NaN in every other row: the bits of the flat history.
        Buffer<half> rk(r.q, r.k.n), rv(r.q, r.k.n);
        const size_t row = size_t(kKv) * kHd;
        for (int pos : {2500, 4090, 4096, 5000, 6143, 6500, kRows - 16})
            for (int M : {3, 16}) {
                const auto shapes = trees(M);
                const Case flat{M, pos, kWindow, &shapes[4].meta, "ring"};
                const int at = pos - ring::ring_shift(pos, kWindow, kCap);
                const Case wrapped{M, at, kWindow, &shapes[4].meta, "ring"};
                const auto qs = queries(flat, kv, false);
                r.load(flat, kv, qs);
                std::vector<half> hk(r.k.n), hv(r.k.n);
                std::memset(static_cast<void*>(hk.data()), 0xff, hk.size() * 2);
                hv = hk;
                for (int t = std::max(0, pos + 1 - kWindow); t < pos + M; ++t)
                    for (int copy : {t % kCap, t % kCap + kCap}) {
                        std::copy_n(kv.k.data() + size_t(t) * row, row, hk.data() + size_t(copy) * row);
                        std::copy_n(kv.v.data() + size_t(t) * row, row, hv.data() + size_t(copy) * row);
                    }
                rk.put(hk);
                rv.put(hv);
                r.q.wait_and_throw();
                const auto a = r.run(flat.size(), "flat", [&] { check(run_graph(r.q, r.splitk_ws, flat, r.x.p, r.k.p, r.v.p, r.out.p), "flat accepted"); });
                const auto b = r.run(flat.size(), "ring", [&] { check(run_graph(r.q, r.splitk_ws, wrapped, r.x.p, rk.p, rv.p, r.out.p), "ring accepted"); });
                check(std::isfinite(distance(a, a).rel) && std::memcmp(a.data(), b.data(), a.size() * 4) == 0,
                      "ring pos=" + std::to_string(pos) + " at row " + std::to_string(at) + " has the bits of the flat history");
            }
    }
    sycl::queue loose(r.q.get_context(), r.q.get_device());
    const Case c{16, 2048, kWindow};
    check(!run_graph(loose, r.splitk_ws, c, r.x.p, r.k.p, r.v.p, r.out.p), "gqa16 xmx refuses an out-of-order queue");
    check(!run_graph(r.q, r.splitk_ws, c, r.x.p + 4, r.k.p, r.v.p, r.out.p), "gqa16 xmx refuses unaligned Q on the device");
}

// K and V of 52 layers, as in the model.
struct Layers {
    std::vector<std::unique_ptr<Buffer<half>>> k, v;
    Layers(sycl::queue& q, const Cache& kv, int rows) {
        const size_t n = size_t(rows) * kKv * kHd;
        for (int l = 0; l < kLayers; ++l) {
            k.push_back(std::make_unique<Buffer<half>>(q, n));
            v.push_back(std::make_unique<Buffer<half>>(q, n));
            q.memcpy(k.back()->p, kv.k.data(), n * 2);
            q.memcpy(v.back()->p, kv.v.data(), n * 2);
        }
        q.wait_and_throw();
    }
};
void attention_bench(Rig& r, const Cache& kv, const Layers& w, uint8_t* flush, const Options& o) {
    struct Cell { int M, pos; bool tree; };
    for (const Cell& cell : {Cell{16, 316, false}, {16, 316, true}, {3, 2048, true}, {16, 2048, true}, {8, 1024, true}, {4, 316, true}, {1, 316, false}, {1, 2048, false}}) {
        const auto shapes = trees(cell.M);
        const Case c{cell.M, cell.pos, kWindow, cell.tree ? &shapes[4].meta : nullptr, cell.tree ? "tree" : "linear"};
        r.x.put(queries(c, kv, false));
        r.q.wait_and_throw();
        const auto must = [](bool ok) { if (!ok) throw std::runtime_error("a kernel refused the benchmark shape"); };
        std::vector<Arm> arms{{"serial", [&](int l) { run_serial(r.q, r.splitk_ws, c, r.x.p, w.k[l]->p, w.v[l]->p, r.out.p); }},
                              {"wide (1E)", [&](int l) { must(run_gqa16(r.q, r.splitk_ws, c, r.x.p, w.k[l]->p, w.v[l]->p, r.out.p, mu::Schedule::Wide)); }},
                              {"graph", [&](int l) { must(run_graph(r.q, r.splitk_ws, c, r.x.p, w.k[l]->p, w.v[l]->p, r.out.p)); }}};
        mu::GqaXmxArgs a;
        must(mu::gqa16_xmx_prepare(a, r.x.p, r.k.p, r.v.p, r.out.p, c.M, c.pos, kHeads, kKv, kHd, kScale, c.swa, c.meta));
        const int most = std::min(a.prefix + 1, mu::gqa16_max_splits(c.M, kHeads));
        std::vector<int> counts{a.splits};
        if (o.sweep) counts = {1, 2, 4, 6, 8, 11, 16, 21, 24, most};
        for (const XmxVariant& v : kXmx)
            for (int s : counts)
                if (s <= most) arms.push_back({std::string(v.name) + " s=" + std::to_string(s), [&, s](int l) { run_xmx(r.q, r.splitk_ws, v, c, r.x.p, w.k[l]->p, w.v[l]->p, r.out.p, s); }});
        report(c.name(), arms, abba(r.q, flush, arms, kLayers, o.rounds), kLayers, 0, "splits=" + std::to_string(a.splits));
    }
}

// ---- 2. prompt attention ------------------------------------------------------------------------------------------------
struct Fa2Variant {
    const char* name;
    bool same_bits;   // as the kernel of wave 1C
    void (*submit)(sycl::queue&, const mu::Fa2Args&);
};
constexpr int kE = mu::kFa2Exp2, kS = mu::kFa2Skip;
constexpr Fa2Variant kFa2[] = {
    {"h8 (1C)", true, mu::submit_fa2_128<8, 16, 128>},             {"h16", true, mu::submit_fa2_128<16, 16, 128>},
    {"h8 skip", true, mu::submit_fa2_128<8, 16, 128, kS>},         {"h8 exp2", false, mu::submit_fa2_128<8, 16, 128, kE>},
    {"h16 exp2", false, mu::submit_fa2_128<16, 16, 128, kE>},      {"h8 exp2 skip", false, mu::submit_fa2_128<8, 16, 128, kE | kS>},
};
void fa2_numerics(Rig& r, const Cache& kv) {
    for (const auto& [M, pos, swa] : {std::tuple{512, 0, kWindow}, {512, 512, kWindow}, {512, 1536, kWindow}, {512, 2048, kWindow}, {512, 1536, 0},
                                      {17, 0, 0}, {255, 1900, kWindow}, {41, 7, 16}, {24, 2040, kWindow}, {188, 100, 0}}) {
        const Case c{M, pos, swa, nullptr, "fa2"};
        const auto qs = queries(c, kv, false);
        const auto want = reference(c, qs, kv);
        r.load(c, kv, qs);
        const mu::Fa2Args a{r.x.p, r.k.p, r.v.p, r.out.p, M, pos, kHeads, kKv, swa, kScale};
        std::vector<float> old;
        std::printf("NUM  %-28s relL2/max_abs against FP64", c.name().c_str());
        const auto judge = [&](const Fa2Variant& v, const std::vector<float>& got) {
            const Err e = distance(got, want);
            check(e.rel < kCap2e3 && e.max < 5e-3, c.name() + " " + v.name + " relL2 " + std::to_string(e.rel) + " max " + std::to_string(e.max));
            if (old.empty()) old = got;
            else if (v.same_bits) check(std::memcmp(old.data(), got.data(), old.size() * 4) == 0, c.name() + " " + v.name + " has the bits of wave 1C");
            if (&v == kFa2 || !v.same_bits) std::printf(" | %s %.2e/%.2e", v.name, e.rel, e.max);
        };
        for (const Fa2Variant& v : kFa2) judge(v, r.run(c.size(), c.name() + " " + v.name, [&] { v.submit(r.q, a); }));
        const auto got = r.run(c.size(), c.name() + " graph", [&] { check(mu::try_launch_fa2_128(r.q, a, kHd), c.name() + " refused"); });
        const Err g = distance(got, want);
        check(g.rel < kCap2e3, c.name() + " graph relL2 " + std::to_string(g.rel));
        std::printf(" | graph %.2e/%.2e\n", g.rel, g.max);
        std::fflush(stdout);
    }
}
void fa2_bench(Rig& r, const Cache& kv, const Layers& w, uint8_t* flush, const Options& o) {
    std::vector<double> sum(1 + std::size(kFa2));
    std::vector<Arm> arms;
    for (int pos : {0, 512, 1024, 1536}) {
        const Case c{512, pos, kWindow, nullptr, "fa2"};
        r.x.put(queries(c, kv, false));
        r.q.wait_and_throw();
        const auto args = [&, pos](int l) { return mu::Fa2Args{r.x.p, w.k[l]->p, w.v[l]->p, r.out.p, 512, pos, kHeads, kKv, kWindow, kScale}; };
        arms.clear();
        for (const Fa2Variant& v : kFa2) arms.push_back({v.name, [&v, &r, args](int l) { v.submit(r.q, args(l)); }});
        arms.push_back({"graph", [&r, args](int l) { if (!mu::try_launch_fa2_128(r.q, args(l), kHd)) throw std::runtime_error("fa2 refused"); }});
        const auto us = abba(r.q, flush, arms, kLayers, o.rounds);
        for (size_t i = 0; i < us.size(); ++i) sum[i] += us[i];
        report(c.name(), arms, us, kLayers, 0, "graph");
    }
    for (size_t i = 0; i < sum.size(); ++i)
        std::printf("SUM  fa2 P2048 (4 x 512, 52L)   %-24s %8.3f ms  x%.3f\n", arms[i].name.c_str(), sum[i] * 1e-3, sum[0] / sum[i]);
}

// ---- Q4_K weights, as in the wave 1D test ---------------------------------------------------------------------------------
std::vector<float> activations(int M, int K, bool heavy, uint32_t seed) {
    std::vector<float> x(size_t(M) * K);
    parallel(M, [&](int m) {
        for (int k = 0; k < K; ++k) {
            const uint32_t id = mix(seed + uint32_t(m) * 65537u) + uint32_t(k);
            float v = normal(id) * std::exp(0.5f * normal(uint32_t(k) ^ 0x5bd1e995u));
            if (heavy) v *= normal(id ^ 0x35a1u);
            else if (k % 2411 == 77) v *= 30.0f;
            x[size_t(m) * K + k] = v;
        }
    });
    return x;
}
uint16_t half_bits(float v) {   // truncates; normal range only
    const uint32_t u = std::bit_cast<uint32_t>(v);
    return uint16_t(((u >> 16) & 0x8000u) | ((((u >> 23) & 255u) - 112u) << 10) | ((u >> 13) & 1023u));
}
std::vector<vn::PackedUniformQ4KTile16x256> weights(int n, int k, uint32_t seed) {
    std::vector<uint8_t> raw(size_t(n) * (k / 256) * 144);
    parallel(n, [&](int row) {
        for (int b = 0; b < k / 256; ++b) {
            uint8_t* p = raw.data() + (size_t(row) * (k / 256) + b) * 144;
            const uint32_t id = mix(seed * 7919u + uint32_t(row) * 1024u + uint32_t(b));
            const uint32_t m = 24u + (id >> 10) % 16u;
            const uint16_t d = uint16_t(0x1400u | (id & 1023u) | ((id >> 20) & 1u) << 15);
            const uint16_t dm = half_bits(7.5f * b70::f16_bits_to_f32(d) / float(m));   // codes centred on zero
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            const uint32_t h[3] = {0x01010101u, (m | ((m & 48u) << 2)) * 0x01010101u, (1u | ((m & 15u) << 4)) * 0x01010101u};
            std::memcpy(p + 4, h, 12);
            for (uint32_t i = 0; i < 128; ++i) {
                const uint32_t r = mix(id + i * 0x9e3779b9u);
                const uint32_t lo = (r & 7u) + ((r >> 3) & 7u) + ((r >> 6) & 1u), hi = ((r >> 7) & 7u) + ((r >> 10) & 7u) + ((r >> 13) & 1u);
                p[16 + i] = uint8_t(lo | (hi << 4));
            }
        }
    });
    std::vector<vn::PackedUniformQ4KTile16x256> tiles(vn::packed_bytes(n, k) / vn::kTileBytes);
    if (!vn::uniform_rows(raw.data(), n, k) || !vn::pack_uniform_q4k_rows_to_vnni(raw.data(), n, k, reinterpret_cast<uint8_t*>(tiles.data())))
        throw std::runtime_error("the production packer refused the weights");
    return tiles;
}

struct GemmCase {
    const char* name;
    std::vector<int> n;   // one matrix, four, or gate = up
    int K;
    bool gate_up, heavy;
    double gb() const {
        size_t b = 0;
        for (int v : n) b += vn::packed_bytes(v, K);
        return double(b) * (gate_up ? 2 : 1) * 1e-9;
    }
};
const GemmCase kGemm[] = {
    {"gate_up", {19968}, 6656, true, false}, {"down", {6656}, 19968, false, true},
    {"qkv_gate", {4096, 256, 256, 4096}, 6656, false, false}, {"wo", {6656}, 4096, false, false},
};
const GemmCase kOdd{"gate_up odd", {80}, 1280, true, false};   // odd numbers of column tiles and of 256-K blocks
// `copies` layers of one case: the same numbers at other addresses, so every launch reads DRAM.
struct Gemm {
    sycl::queue& q;
    const GemmCase& c;
    int copies, width = 0;
    std::vector<std::unique_ptr<Buffer<uint8_t>>> w;
    size_t cap;
    Buffer<float> x, y;
    Buffer<uint8_t> rec;
    Gemm(sycl::queue& q, const GemmCase& c, int copies, int rows)
        : q(q), c(c), copies(copies), cap(i8::prefill_packed_bytes(c.K)), x(q, size_t(rows) * c.K),
          y(q, size_t(rows) * total(c) + kGuard / 4), rec(q, cap) {
        width = int(total(c));
        x.put(activations(rows, c.K, c.heavy, 21));
        q.wait_and_throw();
        const int count = c.gate_up ? 2 : int(c.n.size());
        for (int j = 0; j < count; ++j) {
            const auto t = weights(c.gate_up ? c.n[0] : c.n[size_t(j)], c.K, 11u + 13u * uint32_t(j));
            for (int l = 0; l < copies; ++l) {
                w.push_back(std::make_unique<Buffer<uint8_t>>(q, t.size() * sizeof(t[0])));
                q.memcpy(w.back()->p, t.data(), t.size() * sizeof(t[0]));
            }
            q.wait_and_throw();
        }
    }
    static size_t total(const GemmCase& c) {
        size_t s = 0;
        for (int n : c.n) s += size_t(n);
        return s;
    }
    const uint8_t* at(int j, int layer) { return w[size_t(j * copies + layer)]->p; }
    // The rounded rows are made once: only the products are timed.
    void quant(Mode mode, int M) {
        if (!i8::try_quant_act(q, x.p, rec.p, cap, M, c.K, mode)) throw std::runtime_error("quant_act refused");
        q.wait_and_throw();
    }
    i8::Args args(int M, int layer) {
        i8::Args a{};
        a.w0 = at(0, layer), a.y0 = y.p, a.n0 = c.n[0];
        if (c.gate_up) a.w1 = at(1, layer);
        if (c.n.size() == 4) {
            a.w1 = at(1, layer), a.w2 = at(2, layer), a.w3 = at(3, layer);
            a.y1 = a.y0 + size_t(M) * c.n[0], a.y2 = a.y1 + size_t(M) * c.n[1], a.y3 = a.y2 + size_t(M) * c.n[2];
            a.n1 = c.n[1], a.n2 = c.n[2], a.n3 = c.n[3];
        }
        a.rec = rec.p, a.K = c.K, a.M = M, a.mtiles = i8::pad_rows(M) / 8;
        return a;
    }
    // The call of the graph, without the quantizer. tune: B70_MUSE_INT8_BW_TUNE.
    void graph(Mode mode, int M, int layer, bool tune = true) {
        const auto a = args(M, layer);
        i8::Config s;
        s.tune = tune;
        bool ok;
        if (c.gate_up) ok = i8::try_gate_up_swiglu(q, a.w0, a.w1, x.p, rec.p, cap, a.y0, a.n0, c.K, M, mode, true, s.split_ks(a.n0, c.K, true), s.gate_up_team());
        else if (c.n.size() == 4) ok = i8::try_project4(q, {a.w0, a.w1, a.w2, a.w3}, x.p, rec.p, cap, {a.y0, a.y1, a.y2, a.y3}, {a.n0, a.n1, a.n2, a.n3}, c.K, M, mode, true, 0, i8::Team::balanced);
        else ok = i8::try_project(q, a.w0, x.p, rec.p, cap, a.y0, a.n0, c.K, M, mode, true, s.split_ks(a.n0, c.K, false), i8::Team::balanced);
        if (!ok) throw std::runtime_error("the graph's call was refused");
    }
    template <class F>
    std::vector<float> result(int M, const std::string& what, F launch) {
        const size_t n = size_t(M) * width;
        q.memset(y.p, 0x5a, n * 4 + kGuard);
        launch();
        q.wait_and_throw();
        std::vector<float> v(n + kGuard / 4);
        q.memcpy(v.data(), y.p, v.size() * 4).wait_and_throw();
        const auto* tail = reinterpret_cast<const uint8_t*>(v.data() + n);
        check(std::all_of(tail, tail + kGuard, [](uint8_t b) { return b == 0x5a; }), what + " writes past its output");
        v.resize(n);
        return v;
    }
};
struct GemmVariant {
    std::string name;
    bool same_bits;   // as the kernel of wave 1E
    std::function<void(sycl::queue&, const i8::Args&)> run;
};
constexpr double kOtherSum = 5e-4;
void gemm_numerics(Gemm& g, Mode mode, int M, const std::vector<GemmVariant>& vs) {
    const std::string at = std::string(g.c.name) + " " + i8::mode_name(mode) + " M=" + std::to_string(M);
    g.quant(mode, M);
    const auto want = g.result(M, at + " " + vs[0].name, [&] { vs[0].run(g.q, g.args(M, 0)); });
    check(std::isfinite(distance(want, want).rel), at + " is finite");
    const auto off = g.result(M, at + " tune=0", [&] { g.graph(mode, M, 0, false); });
    check(std::memcmp(off.data(), want.data(), off.size() * 4) == 0, at + " B70_MUSE_INT8_BW_TUNE=0 has the bits of wave 1E");
    double worst = 0;
    int equal = 0;
    for (size_t i = 1; i <= vs.size(); ++i) {   // the last one: the graph
        const bool graph = i == vs.size();
        const std::string arm = at + " " + (graph ? "graph" : vs[i].name);
        const auto got = g.result(M, arm, [&] { graph ? g.graph(mode, M, 0) : vs[i].run(g.q, g.args(M, 0)); });
        const bool same = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
        const Err e = distance(got, want);
        equal += same;
        worst = std::max(worst, e.rel);
        if (!graph && vs[i].same_bits) check(same, arm + " has the bits of " + vs[0].name);
        else check(e.rel < kOtherSum, arm + " relL2 " + std::to_string(e.rel) + " against " + vs[0].name);
        if (graph) std::printf("NUM  %-24s %zu arms, %d with the bits of %s, worst relL2 %.2e | tune=0: the bits of wave 1E | graph %s relL2 %.2e max_abs %.2e\n", at.c_str(), vs.size(), equal, vs[0].name.c_str(), worst,
                               same ? "0-ULP" : "other bits", e.rel, e.max);
    }
    std::fflush(stdout);
}
void gemm_bench(Gemm& g, Mode mode, int M, const std::vector<GemmVariant>& vs, uint8_t* flush, int rounds) {
    g.quant(mode, M);
    std::vector<Arm> arms;
    for (const auto& v : vs) arms.push_back({v.name, [&g, &v, M](int l) { v.run(g.q, g.args(M, l)); }});
    arms.push_back({"graph", [&g, mode, M](int l) { g.graph(mode, M, l); }});
    report(std::string(g.c.name) + " " + i8::mode_name(mode) + " M=" + std::to_string(M), arms, abba(g.q, flush, arms, g.copies, rounds), g.copies, g.c.gb(), "graph");
}

// ---- 3. split kernels ---------------------------------------------------------------------------------------------------
const char* read_name(Read r) {
    switch (r) {
        case Read::streaming: return "streaming";
        case Read::plain: return "plain";
        case Read::cached: return "cached";
        case Read::uncached: return "uncached";
        case Read::ahead: return "ahead";
    }
    return "?";
}
template <Mode MO, int MT, bool GU>
std::vector<GemmVariant> split_variants(int ks0) {
    std::vector<GemmVariant> v;
    const auto add = [&]<int KS, Read R>() {
        GemmVariant g{"ks" + std::to_string(KS) + " " + read_name(R), KS == ks0,
                      [](sycl::queue& q, const i8::Args& a) { i8::submit<i8::SplitKernel<MO, MT, KS, GU, R>>(q, a); }};
        if (KS == ks0 && R == Read::streaming) v.insert(v.begin(), std::move(g));   // wave 1E
        else v.push_back(std::move(g));
    };
    const auto widths = [&]<Read R>() {
        add.template operator()<1, R>();
        if constexpr (R == Read::streaming) add.template operator()<2, R>();
        add.template operator()<3, R>();
        add.template operator()<4, R>();
        add.template operator()<6, R>();
        add.template operator()<8, R>();
    };
    widths.template operator()<Read::streaming>();
    if constexpr (MT == 2) {
        widths.template operator()<Read::plain>();
        widths.template operator()<Read::cached>();
        widths.template operator()<Read::uncached>();
    }
    widths.template operator()<Read::ahead>();
    return v;
}
void split_tests(sycl::queue& q, uint8_t* flush, const Options& o) {
    for (const GemmCase& c : kGemm) {
        Gemm g(q, c, c.gate_up ? 3 : 6, 16);
        const int ks = i8::select_ks(g.width, c.K);
        for (Mode mode : {Mode::p256, Mode::p32})
            for (int M : {16, 3}) {
                const auto vs = mode == Mode::p256
                    ? c.gate_up ? M > 8 ? split_variants<Mode::p256, 2, true>(ks) : split_variants<Mode::p256, 1, true>(ks)
                                : M > 8 ? split_variants<Mode::p256, 2, false>(ks) : split_variants<Mode::p256, 1, false>(ks)
                    : c.gate_up ? M > 8 ? split_variants<Mode::p32, 2, true>(ks) : split_variants<Mode::p32, 1, true>(ks)
                                : M > 8 ? split_variants<Mode::p32, 2, false>(ks) : split_variants<Mode::p32, 1, false>(ks);
                if (o.num) gemm_numerics(g, mode, M, vs);
                if (!o.bench) continue;
                gemm_bench(g, mode, M, vs, flush, o.rounds);
                gemm_bench(g, mode, M, {vs[0]}, flush, o.rounds);   // the old and the new split alone, next to each other
            }
    }
}

// ---- 4. gate / up of a prompt chunk ----------------------------------------------------------------------------------------
template <Mode MO>
std::vector<GemmVariant> team_variants() {
    std::vector<GemmVariant> v{{"team 512", true, [](sycl::queue& q, const i8::Args& a) { i8::submit<i8::TeamKernel<MO, 512, true>>(q, a); }}};
    const auto add = [&]<int ROWS, int NC, int KP>() {
        using Kernel = i8::TeamTileKernel<MO, ROWS, NC, KP, false, true>;
        if constexpr (Kernel::kFits)
            v.push_back({"nc" + std::to_string(NC) + (KP == 2 ? "-k2" : "") + " x " + std::to_string(ROWS), KP == 1,
                         [](sycl::queue& q, const i8::Args& a) { i8::submit_tile<Kernel>(q, a); }});
    };
    const auto rows = [&]<int ROWS>() {
        add.template operator()<ROWS, 16, 1>();
        add.template operator()<ROWS, 32, 1>();
        add.template operator()<ROWS, 16, 2>();
        add.template operator()<ROWS, 32, 2>();
    };
    rows.template operator()<128>();
    rows.template operator()<256>();
    rows.template operator()<512>();
    return v;
}
void team_tests(sycl::queue& q, uint8_t* flush, const Options& o) {
    Gemm g(q, kGemm[0], 3, 512);
    Gemm odd(q, kOdd, 1, 512);
    const std::vector<GemmVariant> vs[2] = {team_variants<Mode::p256>(), team_variants<Mode::p32>()};
    for (int i = 0; i < 2; ++i) {
        const Mode mode = i ? Mode::p32 : Mode::p256;
        if (o.num)
            for (int M : {512, 511, 300, 257}) {
                gemm_numerics(g, mode, M, vs[i]);
                gemm_numerics(odd, mode, M, vs[i]);
            }
        if (!o.bench) continue;
        gemm_bench(g, mode, 512, vs[i], flush, o.rounds);
        gemm_bench(g, mode, 512, {vs[i][0]}, flush, o.rounds);   // the old and the new kernel alone, next to each other
    }
}

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                  sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    const std::string name = dev.get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s, %u compute units, %llu bytes of SLM\n", name.c_str(), dev.get_info<sycl::info::device::driver_version>().c_str(),
                dev.get_info<sycl::info::device::max_compute_units>(), (unsigned long long)dev.get_info<sycl::info::device::local_mem_size>());
    check(name.find("Intel") != std::string::npos && name.find("B70") != std::string::npos, "expected Intel Arc Pro B70 GPU, got " + name);
    check(dev.get_info<sycl::info::device::max_compute_units>() == 256, "expected 256 compute units");
    Buffer<uint8_t> flush(q, kFlush);
    int stages = 0;
    const auto stage = [&](const char* what, const auto& run) {
        if (!o.runs(what)) return;
        ++stages;
        const auto start = std::chrono::steady_clock::now();
        run();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
    if (o.runs("attn") || o.runs("fa2")) {
        Rig r(q);
        const Cache kv(false);
        std::unique_ptr<Layers> w;
        if (o.bench) w = std::make_unique<Layers>(q, kv, 2048 + 16);
        stage("attn", [&] {
            if (o.num) attention_numerics(r);
            if (o.bench) attention_bench(r, kv, *w, flush.p, o);
        });
        stage("fa2", [&] {
            if (o.num) fa2_numerics(r, kv);
            if (o.bench) fa2_bench(r, kv, *w, flush.p, o);
        });
    }
    stage("split", [&] { split_tests(q, flush.p, o); });
    stage("team", [&] { team_tests(q, flush.p, o); });
    check(stages > 0, "at least one stage executed");
}
} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--host") o.host = true;
        else if (a == "--no-bench") o.bench = false;
        else if (a == "--no-num") o.num = false;
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else {
            if (a == "--rounds" && i + 1 < argc) {
                const std::string s = argv[++i];
                const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), o.rounds);
                if (ec == std::errc{} && end == s.data() + s.size() && o.rounds >= 1 && o.rounds <= 1000) continue;
            }
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        host_attention();
        host_int8();
        std::printf("HOST_MUSE_W1F %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
        if (!o.host) device_tests(o);
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    const bool partial = !o.only.empty() || !o.bench || !o.num;
    if (!o.host) std::printf("GPU_MUSE_W1F%s %s checks=%d failures=%d\n", partial ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
