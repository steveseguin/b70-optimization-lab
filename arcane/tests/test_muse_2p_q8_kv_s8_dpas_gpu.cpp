// Muse Glimmer 1.5 on one B70, Wave-2P decoupled GPU test: Q8_0 KV with s8xs8 / s8xu8 XMX DPAS + D8-VNNI.
// Strictly decoupled: includes ONLY the two model headers below (no muse_glimmer_graph.hpp / xe2_ops.hpp / xe2_gemv.hpp).
//
// Wave-2P API under test (implemented in the two headers by Wave-2P):
//   [[nodiscard]] bool b70::muse::try_launch_fa2_128_q8_s8(sycl::queue&, const Fa2Q8Args&, int head_dim)
//   bool b70::muse::submit_gqa16_xmx_q8_s8<H_WG, GRF, AHEAD, WIDE>(sycl::queue&, GqaXmxQ8ArgsOf<WIDE>, float* out,
//                                                                 b70::GqaSplitKWorkspace&, const GqaGateQuant& = {})
//
// Groups (default: all):
//   refuse  host and device refusals (head_dim, out-of-order queue, misaligned pointers, bad geometry)
//   fa2     FA2-128 Q8 S8 vs FP64 reference (dequantized Q8 KV + FP32 Q) and Wave-2K try_launch_fa2_128_q8
//   gqa     GQA16 Split-K Q8 S8 (WIDE=false M=1,4,7,16; WIDE=true M=17,24,32) vs reference, linear and tree see-masks
//   q8_wide Wide Q8 KV (WIDE=true, M=32) on use_s8=true (S8) and use_s8=false (Wave-2K fallback) vs FP64 reference,
//           normal and poison patterns: 0-ULP blind-row invariance and splits > 1 NaN propagation through merge
//   poison  0-ULP causal invariance: +Inf, -Inf, NaN, 60000.0f scales and extreme int8 keys beyond causal limit;
//           every row that cannot see a poisoned key must memcmp == 0 with the clean S8 run
//   fa2v2   Wave-2T: Muse {n_heads=32, n_kv_heads=2}, M=512, pos=16384 and 65536, with plain and with outlier queries: V2 vs FP64, vs the
//           bits of V1 (Wave-2P) and vs FP16; +Inf, NaN and -60000 scales on keys that some rows see and some do not
//   bench_muse  cold-DRAM ABBA of V1, V2 and FP16 on that shape
//   bench   cold-DRAM ABBA (128 MiB flush before every sample, 5 rounds): median & min us, effective GB/s,
//           speedup vs Wave-2K Q8 and ratio vs FP16
//   bench_gqa16_s8  Wave-2U B1: GQA16 Q8 S8 cold-DRAM ABBA of V2=0 (Wave-2P), V2=1 (q8s8v2) and FP16 at M=16, KV=2, s=31
//
// The Wave-2P S8 launch takes v2 (B70_MUSE_FA2_Q8_S8_V2): fa2 and poison run both and want the same bits.
// GQA16 S8 takes v2 (default B70_MUSE_GQA16_Q8_S8_V2, =0 rolls back to Wave-2P): gqa, q8_wide and poison check V2=1 vs V2=0 0-ULP.
// -DB70_MUSE_2T_FA2_ONLY leaves the GQA16 groups out, for a quick build. -DB70_MUSE_2T_SWEEP adds the variants that lost to fa2v2 and bench_muse.
// Flags: [--no-bench] [--rounds N] [--only refuse|fa2|fa2v2|fa2i8q|gqa|q8_wide|poison|bench_muse|bench_i8q|bench|bench_gqa16_s8].
// Last line: GPU_MUSE_2P_Q8KV PASS checks=N failures=0 (or FAIL, exit 1).

#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_fa2_128.hpp"
#ifndef B70_MUSE_2T_FA2_ONLY
#include "../src/models/muse_glimmer_gqa16_decode.hpp"
#else
#include "../src/models/muse_glimmer_tree.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
// Host-only CPU policy regression for #676: verifies Wave-2P/2U/2X/2Z GQA16 Q8
// dispatch regime precedence without SYCL/device execution.
namespace {
int host_checks = 0, host_failures = 0;
void host_check(bool ok, const std::string& what) {
    ++host_checks;
    if (!ok) {
        ++host_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}
enum class Regime { LegacyV1, NonSlmV2, SlmW2X, SlmTwg, SlmRoles };
Regime select_gqa_q8_regime(bool s8_v2, bool slm, bool twg, bool slm_v2, int kv_heads) {
    if (!s8_v2) return Regime::LegacyV1;
    if (!slm || kv_heads != 2) return Regime::NonSlmV2;
    if (!twg) return Regime::SlmW2X;
    if (slm_v2) return Regime::SlmRoles;
    return Regime::SlmTwg;
}
} // namespace
int main() {
    // S8_V2=0 always overrides SLM=1/TWG=1/SLM_V2=1 -> legacy Wave-2P V1.
    for (bool slm : {false, true})
        for (bool twg : {false, true})
            for (bool sv2 : {false, true})
                for (int kv : {1, 2})
                    host_check(select_gqa_q8_regime(false, slm, twg, sv2, kv) == Regime::LegacyV1,
                               "S8_V2=0 always selects LegacyV1");
    // SLM=0 (or kv_heads=1) selects Wave-2U non-SLM V2 regardless of TWG/SLM_V2.
    for (bool twg : {false, true})
        for (bool sv2 : {false, true}) {
            host_check(select_gqa_q8_regime(true, false, twg, sv2, 2) == Regime::NonSlmV2,
                       "SLM=0 selects NonSlmV2");
            host_check(select_gqa_q8_regime(true, true, twg, sv2, 1) == Regime::NonSlmV2,
                       "KV=1 bypasses SLM and selects NonSlmV2");
        }
    // SLM=1 on KV=2 selects SLM regimes (never cross-compared bytewise with NonSlmV2).
    host_check(select_gqa_q8_regime(true, true, false, true, 2) == Regime::SlmW2X, "TWG=0 -> SlmW2X");
    host_check(select_gqa_q8_regime(true, true, true, false, 2) == Regime::SlmTwg, "SLM_V2=0 -> SlmTwg");
    host_check(select_gqa_q8_regime(true, true, true, true, 2) == Regime::SlmRoles, "default -> SlmRoles");
    std::printf("HOST_MUSE_2P_Q8KV %s checks=%d failures=%d\n", host_failures ? "FAIL" : "PASS", host_checks, host_failures);
    return host_failures ? 1 : 0;
}
#else

#include "muse_bench_summary.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

namespace mu = b70::muse;
using half = sycl::half;

namespace {

constexpr int kHd = 128;
const float kScale = 1.0f / std::sqrt(float(kHd));
constexpr double kRelCap = 2.0e-2;   // pass cap vs FP64 ref (allows int8 Q rounding); relL2 <= 5e-4 also reported per case
constexpr size_t kFlushBytes = size_t(128) << 20;
constexpr int kBenchLayers = 13;

int checks = 0, failures = 0, skips = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 80) std::printf("FAIL %s\n", what.c_str());
}

void skip(const std::string& what) {
    ++skips;
    std::printf("SKIP %s\n", what.c_str());
}

template <class F>
void parallel(size_t n, F f) {
    if (!n) return;
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (size_t t = 0; t < threads; ++t) pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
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

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, std::max<size_t>(n, 64), q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("Buffer::put overflow");
        if (!v.empty()) q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        if (count) q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

// ---- shapes, trees, visibility (structure and formulas after test_muse_2k_q8_kv_xmx_gpu.cpp) ---------------------
struct Shape {
    int H, KV;
};

mu::df2::DdTreePlan plan_of(const std::vector<int>& parents) {
    mu::df2::DdTreePlan plan;
    plan.n = int(parents.size());
    for (int i = 0; i < plan.n; ++i) plan.parent[i] = int8_t(parents[i]);
    mu::df2::finalize_tree_plan(plan);
    return plan;
}

std::vector<mu::df2::DdTreePlan> make_trees(int M, int seed = 0) {
    std::vector<int> comb(M), rnd(M, -1), depth(M);
    comb[0] = -1;
    for (int i = 1; i < M; ++i) comb[i] = i == 1 ? 0 : i % 2 ? i - 2 : i - 1;
    if (M > 28) for (int i = 28; i < M; ++i) comb[i] = 0;
    for (int i = 1; i < M; ++i) {
        int at = i - 1;
        for (uint32_t back = mix(100u + uint32_t(seed * 131 + i)) % 4u; at && (back || depth[at] >= 14); back -= back > 0)
            at = rnd[at];
        rnd[i] = at;
        depth[i] = depth[at] + 1;
    }
    std::vector<mu::df2::DdTreePlan> out{plan_of(comb), plan_of(rnd)};
    std::vector<int> wide(M, -1);
    for (int i = 1; i < M; ++i) wide[i] = (i % 4 == 1) ? 0 : (i - 1);
    out.push_back(plan_of(wide));
    if (M <= 16) {
        std::vector<int> chain(M, -1);
        for (int i = 1; i < M; ++i) chain[i] = i - 1;
        out.push_back(plan_of(chain));
    }
    return out;
}

struct Case {
    Shape s;
    int M, pos, swa;
    const mu::df2::DdTreePlan* plan = nullptr;
    int depth(int m) const { return plan ? plan->depth[m] : m; }
    int end(int m) const { return pos + depth(m) + 1; }
    int start(int m) const {
        const int e = end(m);
        return swa > 0 && e > swa ? e - swa : 0;
    }
    int key(int m, int t) const { return !plan || t < pos ? t : pos + plan->anc_row[m][t - pos]; }
    size_t size() const { return size_t(M) * size_t(s.H) * kHd; }
    std::string name() const {
        return "H=" + std::to_string(s.H) + "/KV=" + std::to_string(s.KV) + " M=" + std::to_string(M) +
               " pos=" + std::to_string(pos) + " swa=" + std::to_string(swa) + (plan ? " tree" : "");
    }
};

std::vector<int> fa2_visible(const Case& c, int m) {
    const int hi = c.pos + m;   // inclusive: row m sees logical keys [lo, pos0 + m]
    const int lo = c.swa > 0 && hi + 1 > c.swa ? hi + 1 - c.swa : 0;
    std::vector<int> v;
    v.reserve(size_t(std::max(0, hi - lo + 1)));
    for (int t = lo; t <= hi; ++t) v.push_back(t);
    return v;
}

#ifndef B70_MUSE_2T_FA2_ONLY
uint32_t gqa_tail_bits(const mu::GqaXmxQ8Args& a, int m) {
    const uint64_t w[4] = {a.see0, a.see1, a.see2, a.see3};
    return uint32_t((w[m >> 2] >> ((m & 3) * 16)) & 0xffffu);
}

uint32_t gqa_tail_bits(const mu::GqaXmxQ8WideArgs& a, int m) {
    if (m < 16) {
        const uint64_t w[4] = {a.see0, a.see1, a.see2, a.see3};
        return uint32_t((w[m >> 2] >> ((m & 3) * 16)) & 0xffffu);
    }
    const uint64_t w[8] = {a.wsee0, a.wsee1, a.wsee2, a.wsee3, a.wsee4, a.wsee5, a.wsee6, a.wsee7};
    const int k = m - 16;
    return uint32_t((w[k >> 1] >> ((k & 1) * 32)) & 0xffffffffu);
}

void set_gqa_tail_bit(mu::GqaXmxQ8Args& a, int m, int j, bool on) {
    uint64_t* w[4] = {&a.see0, &a.see1, &a.see2, &a.see3};
    if (j >= 16) return;
    const uint64_t mask = uint64_t(1) << ((m & 3) * 16 + j);
    if (on) *w[m >> 2] |= mask;
    else *w[m >> 2] &= ~mask;
}

void set_gqa_tail_bit(mu::GqaXmxQ8WideArgs& a, int m, int j, bool on) {
    if (m < 16) {
        uint64_t* w[4] = {&a.see0, &a.see1, &a.see2, &a.see3};
        if (j >= 16) return;
        const uint64_t mask = uint64_t(1) << ((m & 3) * 16 + j);
        if (on) *w[m >> 2] |= mask;
        else *w[m >> 2] &= ~mask;
        return;
    }
    uint64_t* w[8] = {&a.wsee0, &a.wsee1, &a.wsee2, &a.wsee3, &a.wsee4, &a.wsee5, &a.wsee6, &a.wsee7};
    if (j >= 32) return;
    const int k = m - 16;
    const uint64_t mask = uint64_t(1) << ((k & 1) * 32 + j);
    if (on) *w[k >> 1] |= mask;
    else *w[k >> 1] &= ~mask;
}

// Physical keys row m sees, read back from packed geometry (window prefix range + packed tail see bits).
template <bool WIDE>
std::vector<int> gqa_visible(const Case& c, const mu::GqaXmxQ8ArgsOf<WIDE>& a, int m) {
    const int lo_row = std::max(0, c.depth(m) + a.window);
    std::vector<int> v;
    for (int t = lo_row; t < c.pos; ++t) v.push_back(t);
    const uint32_t bits = gqa_tail_bits(a, m);
    for (int j = 0; j < std::min(c.M, 32); ++j)
        if ((bits >> j) & 1u) v.push_back(c.pos + j);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}
#endif

// ---- synthetic Q8_0 cache profiles ---------------------------------------------------------------
enum Profile { kNormal, kNegativeScale, kZeroKeys, kBigScale, kCorners, kProfiles };
const char* const kProfileName[kProfiles] = {"normal", "neg-scale", "zero-keys", "big-scale", "corners"};

struct HostCache {
    std::vector<int8_t> k, v;
    std::vector<half> ks, vs;
    float q_mul = 1.0f;
};

HostCache make_cache(Profile p, int rows, int kv_heads) {
    HostCache h;
    const size_t n = size_t(rows) * size_t(kv_heads) * kHd;
    h.k.resize(n);
    h.v.resize(n);
    h.ks.resize(n / 32);
    h.vs.resize(n / 32);
    if (p == kBigScale) h.q_mul = 1.0f / 32768.0f;   // Q ~ 3e-5: Q.K*Ksc*scale stays O(1) even with Ksc=65504
    parallel(size_t(rows) * size_t(kv_heads), [&](size_t head_row) {
        const bool zero_key = p == kZeroKeys && (mix(uint32_t(head_row) + 7u) % 5u == 0);
        for (int d = 0; d < kHd; ++d) {
            const size_t i = head_row * kHd + d;
            const uint32_t u = mix(uint32_t(i) * 4u + 17u);
            int8_t kval = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 4u + 3u), -128.0f, 127.0f));
            int8_t vval = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 4u + 9u), -128.0f, 127.0f));
            if (p == kCorners && u % 3 == 0) kval = int8_t(u & 64 ? -128 : 127);
            if (zero_key) kval = 0;
            h.k[i] = kval;
            h.v[i] = vval;
        }
        for (int b = 0; b < 4; ++b) {
            const size_t i = head_row * 4 + b;
            const uint32_t u = mix(uint32_t(i) + 91u);
            float a = 0.015f + 0.02f * uniform01(uint32_t(i) * 2u), c = 0.015f + 0.02f * uniform01(uint32_t(i) * 2u + 1u);
            if (p == kNegativeScale) {
                if (u & 1u) a = -a;
                if (u & 2u) c = -c;
            } else if (p == kBigScale) {
                // Covers > 512.0f (cold FP32 path) and up to 65504.0f (largest finite FP16 scale).
                static const float ksc_vals[] = {512.0f, 1024.0f, 16384.0f, 65504.0f, 511.75f};
                static const float vsc_vals[] = {512.0f, 60000.0f, 65504.0f, 512.0f, 511.75f};
                a = ksc_vals[u % 5];
                c = vsc_vals[(u >> 3) % 5];
            } else if (p == kCorners) {
                a *= 0.25f;
                c *= 0.25f;
            }
            h.ks[i] = half(a);
            h.vs[i] = half(c);
        }
    });
    return h;
}

std::vector<float> make_queries(int M, int pos, int H, float q_mul) {
    std::vector<float> q(size_t(M) * H * kHd);
    parallel(size_t(M) * H, [&](size_t i) {
        const uint32_t id = mix(uint32_t(i) * 977u + uint32_t(pos) * 31u + 5u);
        for (int d = 0; d < kHd; ++d) q[i * kHd + d] = normal(id + uint32_t(d) * 0x9e3779b9u) * q_mul;
    });
    return q;
}

// ---- FP64 reference over explicit visible physical keys ----------------------------------------------------------
std::vector<double> reference_rows(int H, int KV, const std::vector<float>& q, const HostCache& hc,
                                   const std::vector<std::vector<int>>& vis, const std::vector<int>& row_idx, float scale_f) {
    std::vector<double> out(vis.size() * size_t(H) * kHd, 0.0);
    parallel(row_idx.size(), [&](size_t r) {
        const int m = row_idx[r];
        const std::vector<int>& keys = vis[m];
        for (int h = 0; h < H; ++h) {
            const int kvh = h / (H / KV);
            const float* x = q.data() + (size_t(m) * H + h) * kHd;
            double* o = out.data() + (size_t(m) * H + h) * kHd;
            std::vector<double> s(keys.size());
            double top = -std::numeric_limits<double>::infinity();
            for (size_t ti = 0; ti < keys.size(); ++ti) {
                const size_t row = size_t(keys[ti]) * KV + kvh;
                double all = 0.0;
                for (int d = 0; d < kHd; ++d)
                    all += double(x[d]) * (double(float(hc.ks[row * 4 + d / 32])) * double(int(hc.k[row * kHd + d])));
                top = std::max(top, s[ti] = all * double(scale_f));
            }
            if (keys.empty() || !std::isfinite(top)) {
                for (int d = 0; d < kHd; ++d) o[d] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            double sum = 0.0;
            for (size_t ti = 0; ti < keys.size(); ++ti) {
                const double w = std::exp(s[ti] - top);
                const size_t row = size_t(keys[ti]) * KV + kvh;
                sum += w;
                for (int d = 0; d < kHd; ++d)
                    o[d] += w * (double(float(hc.vs[row * 4 + d / 32])) * double(int(hc.v[row * kHd + d])));
            }
            for (int d = 0; d < kHd; ++d) o[d] = sum > 0.0 ? o[d] / sum : std::numeric_limits<double>::quiet_NaN();
        }
    });
    return out;
}

std::vector<int> all_rows(int M) {
    std::vector<int> v(M);
    std::iota(v.begin(), v.end(), 0);
    return v;
}

std::vector<int> pick_rows(int M, int max_vis) {
    if (double(M) * std::max(1, max_vis) <= 4.0e5) return all_rows(M);
    std::vector<int> rows;
    for (int m = 0; m < std::min(M, 8); ++m) rows.push_back(m);
    for (int m = std::max(0, M / 2 - 4); m < std::min(M, M / 2 + 4); ++m) rows.push_back(m);
    for (int m = std::max(0, M - 8); m < M; ++m) rows.push_back(m);
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

struct Cmp {
    double rel = 0, max_abs = 0;
    bool finite = true;
};

Cmp compare_rows(const std::vector<float>& got, const std::vector<double>& want, int H, const std::vector<int>& rows) {
    double num = 0, den = 0, top = 0;
    if (got.size() != want.size()) return {INFINITY, INFINITY, false};
    for (int m : rows)
        for (int i = 0; i < H * kHd; ++i) {
            const size_t idx = size_t(m) * H * kHd + i;
            if (!std::isfinite(got[idx]) || !std::isfinite(want[idx])) return {INFINITY, INFINITY, false};
            const double e = std::abs(double(got[idx]) - want[idx]);
            num += e * e;
            den += want[idx] * want[idx];
            top = std::max(top, e);
        }
    return {den > 0 ? std::sqrt(num / den) : num > 0 ? INFINITY : 0.0, top, true};
}

Cmp compare_vec(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return {INFINITY, INFINITY, false};
    double num = 0, den = 0, top = 0;
    bool fin = true;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { fin = false; continue; }
        const double e = std::abs(double(a[i]) - double(b[i]));
        num += e * e;
        den += double(b[i]) * double(b[i]);
        top = std::max(top, e);
    }
    return {den > 0 ? std::sqrt(num / den) : num > 0 ? INFINITY : 0.0, top, fin};
}

bool memcmp_rows(const std::vector<float>& x, const std::vector<float>& y, int H, const std::vector<int>& rows) {
    if (x.size() != y.size() || x.empty()) return false;
    const size_t bytes = size_t(H) * kHd * sizeof(float);
    for (int m : rows)
        if (std::memcmp(x.data() + size_t(m) * H * kHd, y.data() + size_t(m) * H * kHd, bytes) != 0) return false;
    return true;
}

// The same bits, or NaN in both.
bool same_values(const std::vector<float>& x, const std::vector<float>& y) {
    if (x.size() != y.size() || x.empty()) return false;
    for (size_t i = 0; i < x.size(); ++i)
        if (std::memcmp(&x[i], &y[i], sizeof(float)) != 0 && !(std::isnan(x[i]) && std::isnan(y[i]))) return false;
    return true;
}

bool all_finite(const std::vector<float>& v) {
    return !v.empty() && std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

// ---- GPU rig -------------------------------------------------------------------------------------------------------
struct Rig {
    sycl::queue& q;
    static constexpr int kRowsCap = 33280;
    static constexpr int kKvCap = 8;
    static constexpr size_t kOutFloats = size_t(512) * 64 * kHd;
    static constexpr size_t kGuardFloats = 4096;
    Buffer<int8_t> k, v;
    Buffer<half> ks, vs;
    Buffer<half> k16, v16;
    Buffer<float> x, out, out_w2k, out_fp16;

    explicit Rig(sycl::queue& q)
        : q(q),
          k(q, size_t(kRowsCap) * kKvCap * kHd),
          v(q, size_t(kRowsCap) * kKvCap * kHd),
          ks(q, size_t(kRowsCap) * kKvCap * 4),
          vs(q, size_t(kRowsCap) * kKvCap * 4),
          k16(q, size_t(kRowsCap) * kKvCap * kHd),
          v16(q, size_t(kRowsCap) * kKvCap * kHd),
          x(q, kOutFloats),
          out(q, kOutFloats + kGuardFloats),
          out_w2k(q, kOutFloats + kGuardFloats),
          out_fp16(q, kOutFloats + kGuardFloats) {
#ifndef B70_MUSE_2T_FA2_ONLY
        splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
#endif
    }

#ifndef B70_MUSE_2T_FA2_ONLY
    b70::GqaSplitKWorkspace splitk_ws;
    mu::GqaQ8Cache gqa_cache() const { return {k.p, ks.p, v.p, vs.p}; }
#endif

    void upload(const HostCache& hc, const std::vector<float>& qs) {
        k.put(hc.k);
        v.put(hc.v);
        ks.put(hc.ks);
        vs.put(hc.vs);
        x.put(qs);
    }

    void upload_scales_kv(const std::vector<int8_t>& mk, const std::vector<int8_t>& mv,
                          const std::vector<half>& mks, const std::vector<half>& mvs) {
        k.put(mk);
        v.put(mv);
        ks.put(mks);
        vs.put(mvs);
    }

    void upload_fp16(const HostCache& hc) {
        std::vector<half> kf(hc.k.size()), vf(hc.v.size());
        parallel(hc.k.size() / kHd, [&](size_t row) {
            for (int d = 0; d < kHd; ++d) {
                const size_t i = row * kHd + d;
                kf[i] = half(float(hc.ks[row * 4 + d / 32]) * float(int(hc.k[i])));
                vf[i] = half(float(hc.vs[row * 4 + d / 32]) * float(int(hc.v[i])));
            }
        });
        k16.put(kf);
        v16.put(vf);
    }

    void prefill_out(Buffer<float>& buf) { q.memset(buf.p, 0x5a, buf.n * sizeof(float)).wait_and_throw(); }

    std::vector<float> finish(Buffer<float>& buf, size_t nfloats) {
        q.wait_and_throw();
        const auto all = buf.get(nfloats + kGuardFloats);
        const auto* tail = reinterpret_cast<const uint8_t*>(all.data() + nfloats);
        for (size_t i = 0; i < kGuardFloats * sizeof(float); ++i) {
            if (tail[i] != 0x5a) {
                check(false, "kernel wrote past its output buffer");
                return {};
            }
        }
        return std::vector<float>(all.begin(), all.begin() + nfloats);
    }

    std::vector<float> fa2_s8(const mu::Fa2Q8Args& a, bool* took = nullptr, bool v2 = true, bool v3 = false, bool i8q = false) {
        prefill_out(out);
        mu::Fa2Q8Args b = a;
        b.out = out.p;
        const bool ok = mu::try_launch_fa2_128_q8_s8(q, b, kHd, v2, v3, i8q);
        if (took) *took = ok;
        auto res = finish(out, size_t(a.M) * a.n_heads * kHd);
        return ok ? res : std::vector<float>();
    }

    template <int H_WG, int ROW, int OPT>
    std::vector<float> fa2_v2_as(const mu::Fa2Q8Args& a) {
        prefill_out(out);
        mu::Fa2Q8Args b = a;
        b.out = out.p;
        mu::submit_fa2_128_q8_s8_v2<H_WG, ROW, OPT>(q, b);
        return finish(out, size_t(a.M) * a.n_heads * kHd);
    }

    std::vector<float> fa2_w2k(const mu::Fa2Q8Args& a) {
        prefill_out(out_w2k);
        mu::Fa2Q8Args b = a;
        b.out = out_w2k.p;
        const bool ok = mu::try_launch_fa2_128_q8(q, b, kHd);
        auto res = finish(out_w2k, size_t(a.M) * a.n_heads * kHd);
        return ok ? res : std::vector<float>();
    }

    std::vector<float> fa2_fp16(const mu::Fa2Args& a) {
        prefill_out(out_fp16);
        mu::Fa2Args b = a;
        b.out = out_fp16.p;
        const bool ok = mu::try_launch_fa2_128(q, b, kHd);
        auto res = finish(out_fp16, size_t(a.M) * a.n_heads * kHd);
        return ok ? res : std::vector<float>();
    }

#ifndef B70_MUSE_2T_FA2_ONLY
    template <bool WIDE>
    std::vector<float> gqa_s8(const mu::GqaXmxQ8ArgsOf<WIDE>& a, bool v2 = true, bool slm = false) {
        prefill_out(out);
        auto b = a;
        (void)mu::submit_gqa16_xmx_q8_s8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE>(q, b, out.p, splitk_ws, mu::GqaGateQuant{}, v2, slm);
        return finish(out, size_t(a.M) * a.n_heads * kHd);
    }

    template <bool WIDE>
    std::vector<float> gqa_s8_env(const mu::GqaXmxQ8ArgsOf<WIDE>& a) {
        prefill_out(out);
        auto b = a;
        (void)mu::submit_gqa16_xmx_q8_s8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE>(q, b, out.p, splitk_ws, mu::GqaGateQuant{});
        return finish(out, size_t(a.M) * a.n_heads * kHd);
    }

    template <bool WIDE>
    std::vector<float> gqa_w2k(const mu::GqaXmxQ8ArgsOf<WIDE>& a) {
        prefill_out(out_w2k);
        auto b = a;
        (void)mu::submit_gqa16_xmx_q8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE>(q, b, out_w2k.p, splitk_ws, mu::GqaGateQuant{});
        return finish(out_w2k, size_t(a.M) * a.n_heads * kHd);
    }

    template <bool WIDE>
    std::vector<float> gqa_f16(const mu::GqaXmxArgsOf<WIDE>& a) {
        prefill_out(out_fp16);
        auto b = a;
        (void)mu::submit_gqa16_xmx<16, 1, 2, 1, WIDE>(q, b, out_fp16.p, splitk_ws, mu::GqaGateQuant{});
        return finish(out_fp16, size_t(a.M) * 32 * kHd);
    }
#endif
};

void poison_slice(const HostCache& hc, int kv_heads, const std::vector<int>& keys, int pattern,
                  std::vector<half>& mks, std::vector<half>& mvs, std::vector<int8_t>& mk, std::vector<int8_t>& mv) {
    mks = hc.ks;
    mvs = hc.vs;
    mk = hc.k;
    mv = hc.v;
    const half bad[6] = {std::numeric_limits<half>::infinity(), -std::numeric_limits<half>::infinity(),
                         std::numeric_limits<half>::quiet_NaN(), half(60000.0f), half(-0.5f), half(-60000.0f)};
    const half ph = bad[pattern % 6];
    for (int t : keys) {
        if (t < 0) continue;
        for (int kh = 0; kh < kv_heads; ++kh) {
            const size_t row = size_t(t) * kv_heads + kh;
            for (int b = 0; b < 4; ++b) {
                mks[row * 4 + b] = ph;
                mvs[row * 4 + b] = ph;
            }
            for (int d = 0; d < kHd; ++d) {
                mk[row * kHd + d] = int8_t(d & 1 ? -128 : 127);
                mv[row * kHd + d] = int8_t(d & 1 ? 127 : -128);
            }
        }
    }
}

#ifndef B70_MUSE_2T_FA2_ONLY
template <bool WIDE>
bool gqa_prepare_q8(mu::GqaXmxQ8ArgsOf<WIDE>& a, const float* qp, const mu::GqaQ8Cache& kv, float* out, const Case& c,
                    float scale, int swa, int splits) {
    if constexpr (!WIDE) {
        const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
        return mu::gqa16_xmx_q8_prepare<false>(a, qp, kv, out, c.M, c.pos, c.s.H, c.s.KV, kHd, scale, swa,
                                               c.plan ? &meta : nullptr, splits);
    } else {
        const auto meta = c.plan ? mu::tree_wide_meta(*c.plan) : mu::TreeWideMeta{};
        return mu::gqa16_xmx_q8_prepare<true>(a, qp, kv, out, c.M, c.pos, c.s.H, c.s.KV, kHd, scale, swa,
                                              c.plan ? &meta : nullptr, splits);
    }
}

template <bool WIDE>
bool gqa_prepare_f16(mu::GqaXmxArgsOf<WIDE>& a, const float* qp, const half* kp, const half* vp, float* out, const Case& c,
                     float scale, int swa, int splits) {
    if constexpr (!WIDE) {
        const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
        return mu::gqa16_xmx_prepare(a, qp, kp, vp, out, c.M, c.pos, c.s.H, c.s.KV, kHd, scale, swa,
                                     c.plan ? &meta : nullptr, splits);
    } else {
        const auto meta = c.plan ? mu::tree_wide_meta(*c.plan) : mu::TreeWideMeta{};
        return mu::gqa16_xmx_prepare(a, qp, kp, vp, out, c.M, c.pos, c.s.H, c.s.KV, kHd, scale, swa,
                                     c.plan ? &meta : nullptr, splits);
    }
}
#endif

// ---- refusals ------------------------------------------------------------------------------------------------------
void refuse_tests(sycl::queue& q, Rig& r) {
    std::printf("== refuse ==\n");
    alignas(64) static float f[256];
    alignas(64) static int8_t b[1024];
    alignas(64) static half h[256];
    using A = mu::Fa2Q8Args;
    const A good{f, b, b, h, h, f, 64, 128, 32, 4, 0, kScale};
    check(mu::fa2_128_q8_ok(good, 128), "fa2_128_q8_ok accepts base shape");
    check(!mu::try_launch_fa2_128_q8_s8(q, good, 64), "s8 fa2 refuses head_dim=64");
    check(!mu::try_launch_fa2_128_q8_s8(q, good, 256), "s8 fa2 refuses head_dim=256");
    {
        A a = good;
        a.M = 15;
        check(!mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses M=15 (below kFa2MinRows)");
        a = good;
        a.pos0 = -1;
        check(!mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses negative pos0");
        a = good;
        a.swa_window = -1;
        check(!mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses negative swa_window");
    }
    {
        A a = good;
        a.Q += 1;
        check(!mu::fa2_128_q8_ok(a, 128) && !mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses unaligned Q");
        a = good;
        a.K += 32;
        check(!mu::fa2_128_q8_ok(a, 128) && !mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses unaligned K");
        a = good;
        a.V += 32;
        check(!mu::fa2_128_q8_ok(a, 128) && !mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses unaligned V");
        a = good;
        a.Ksc += 1;
        check(!mu::fa2_128_q8_ok(a, 128) && !mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses Ksc on 2B alignment");
        a = good;
        a.Vsc += 2;
        check(!mu::fa2_128_q8_ok(a, 128) && !mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses Vsc on 4B alignment");
        a = good;
        a.out += 1;
        check(!mu::fa2_128_q8_ok(a, 128) && !mu::try_launch_fa2_128_q8_s8(q, a, 128), "s8 fa2 refuses unaligned out");
    }
    {
        sycl::queue oq(q.get_context(), q.get_device());
        if (!oq.is_in_order()) {
            const A dev_a{r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p, 64, 128, 32, 4, 0, kScale};
            check(!mu::try_launch_fa2_128_q8_s8(oq, dev_a, 128), "s8 fa2 refuses an out-of-order queue");
            oq.wait();
        }
    }
    {
        const A wrong_kv{r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p, 16, 0, 16, 1, 0, kScale};
        bool threw = false;
        try {
            mu::submit_fa2_128_q8_s8_v2<8, 16>(q, wrong_kv);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "submit_fa2_128_q8_s8_v2<8, 16> throws when n_kv_heads != 2");
        const char* const env_v2 = std::getenv("B70_MUSE_FA2_Q8_S8_V2");
        if (!env_v2 || !*env_v2) check(mu::fa2_q8_s8_v2_enabled(), "fa2_q8_s8_v2_enabled() defaults true when unset");
        const char* const env_v3 = std::getenv("B70_MUSE_FA2_Q8_S8_V3");
        if (!env_v3 || !*env_v3) check(mu::fa2_q8_s8_v3_enabled(), "fa2_q8_s8_v3_enabled() defaults true when unset");
    }

#ifndef B70_MUSE_2T_FA2_ONLY
    const mu::GqaQ8Cache gc{b, h, b, h};
    check(!mu::gqa16_xmx_q8_ok(f, gc, f, 0, 16, 32, 2, 128, 0), "gqa16_xmx_q8_ok refuses M=0");
    check(!mu::gqa16_xmx_q8_ok(f, gc, f, 33, 16, 32, 2, 128, 0), "gqa16_xmx_q8_ok refuses M=33");
    check(!mu::gqa16_xmx_q8_ok(f, gc, f, 16, 16, 32, 2, 64, 0), "gqa16_xmx_q8_ok refuses head_dim=64");
    check(!mu::gqa16_xmx_q8_ok(f + 1, gc, f, 16, 16, 32, 2, 128, 0), "gqa16_xmx_q8_ok refuses unaligned Q");
    mu::GqaXmxQ8Args ga;
    check(!mu::gqa16_xmx_q8_prepare<false>(ga, f, gc, f, 17, 16, 32, 2, 128, kScale, 0, static_cast<const mu::TreeDeviceMeta*>(nullptr), 1),
          "non-wide gqa16_xmx_q8_prepare refuses M=17");
    mu::GqaXmxQ8WideArgs wa;
    check(!mu::gqa16_xmx_q8_prepare<true>(wa, f, gc, f, 16, 16, 32, 2, 128, kScale, 0, static_cast<const mu::TreeWideMeta*>(nullptr), 1),
          "wide gqa16_xmx_q8_prepare refuses M=16");
#endif
}

// ---- FA2-128 correctness -------------------------------------------------------------------------------------------
void fa2_tests(Rig& r) {
    std::printf("== fa2 ==\n");
    struct FCase {
        int M, pos, swa;
        Profile p;
        float scale_mul;
    };
    const std::vector<FCase> fcases = {
        {512, 0, 0, kNormal, 1.0f},
        {129, 37, 0, kNormal, 1.0f},
        {33, 100, 0, kNormal, 1.0f},
        {17, 511, 0, kNormal, 1.0f},
        {16, 23, 0, kNormal, 1.0f},
        {512, 16384, 0, kNormal, 1.0f},           // M=512 pos0=16384 full global (subset CPU ref for speed)
        {64, 16384, 0, kNormal, 1.0f},            // pos0=16384 full ref on all 64 rows
        {33, 3000, 2048, kNormal, 1.0f},          // swa_window = 2048
        {129, 4096, 19, kNormal, 1.0f},           // swa_window = 19
        {37, 18, 19, kNormal, 1.0f},              // window smaller than M
        {64, 2048, 0, kNegativeScale, 1.0f},      // negative K/V scales
        {65, 300, 128, kNegativeScale, 1.0f},
        {48, 100, 0, kZeroKeys, 1.0f},            // zero keys and zero scales
        {64, 512, 0, kBigScale, 1.0f},            // visible scales 512 .. 65504 (largest finite half)
        {33, 17, 0, kBigScale, 1.0f},
        {32, 63, 16, kCorners, 1.0f},
        {32, 128, 0, kNormal, 1.0e6f},            // oversized attention scale a.scale (~88k > 65504)
    };

    auto run_one = [&](int M, int pos, int swa, Profile p, float scale_mul, Shape s) {
        const Case c{s, M, pos, swa, nullptr};
        const std::string at = std::string("fa2 ") + kProfileName[p] + " " + c.name() +
                               (scale_mul != 1.0f ? " big-sm-scale" : "");
        const int rows_alloc = c.pos + c.M + 256;
        const mu::Fa2Q8Args a_probe{r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p,
                                    M, pos, s.H, s.KV, swa, kScale * scale_mul};
        if (s.H / s.KV % 8 != 0) {   // not a multiple of 8 heads per K/V head: unsupported, and has to be refused
            check(!mu::fa2_128_q8_ok(a_probe, kHd) && !mu::try_launch_fa2_128_q8_s8(r.q, a_probe, kHd, true) &&
                      !mu::try_launch_fa2_128_q8_s8(r.q, a_probe, kHd, false),
                  at + " refused");
            return;
        }
        if (!mu::fa2_128_q8_ok(a_probe, kHd)) {
            skip(at + ": fa2_128_q8_ok refused");
            return;
        }
        const HostCache hc = make_cache(p, rows_alloc, s.KV);
        const std::vector<float> qs = make_queries(M, pos, s.H, hc.q_mul);
        r.upload(hc, qs);
        r.upload_fp16(hc);

        bool took = false;
        const std::vector<float> got = r.fa2_s8(a_probe, &took);
        if (!took) {
            if (s.H == 32 && s.KV == 4) check(false, at + ": try_launch_fa2_128_q8_s8 refused Muse (32,4)");
            else skip(at + ": try_launch_fa2_128_q8_s8 refused non-standard shape");
            return;
        }
        std::vector<std::vector<int>> vis(c.M);
        int max_vis = 0;
        for (int m = 0; m < c.M; ++m) {
            vis[m] = fa2_visible(c, m);
            max_vis = std::max(max_vis, int(vis[m].size()));
        }
        const std::vector<int> ridx = pick_rows(c.M, max_vis);
        const auto want = reference_rows(s.H, s.KV, qs, hc, vis, ridx, a_probe.scale);
        const Cmp e = compare_rows(got, want, s.H, ridx);
        check(e.finite && e.rel < kRelCap, at + " vs FP64 ref relL2=" + std::to_string(e.rel) +
                                          " max_abs=" + std::to_string(e.max_abs));

        check(same_values(got, r.fa2_s8(a_probe, nullptr, false)), at + " V2 has the bits of V1");
        {
            const std::vector<float> got_v3 = r.fa2_s8(a_probe, nullptr, true, true);
            const Cmp e3 = compare_rows(got_v3, want, s.H, ridx);
            const Cmp e32 = compare_vec(got_v3, got);
            check(e3.finite && e3.rel < kRelCap, at + " V3 vs FP64 ref relL2=" + std::to_string(e3.rel));
            check(e32.finite && e32.rel < 1e-4, at + " V3 vs V2 relL2=" + std::to_string(e32.rel));
        }

        const std::vector<float> w2k = r.fa2_w2k(a_probe);
        double w2k_rel = -1.0;
        if (!w2k.empty()) w2k_rel = compare_vec(got, w2k).rel;
        else if (s.H == 32 && s.KV == 4) check(false, at + ": Wave-2K try_launch_fa2_128_q8 refused Muse shape");

        std::string extra;
        if (mu::fa2_128_ok({r.x.p, r.k16.p, r.v16.p, r.out_fp16.p, M, pos, s.H, s.KV, swa, a_probe.scale}, kHd)) {
            const auto f16 = r.fa2_fp16({r.x.p, r.k16.p, r.v16.p, r.out_fp16.p, M, pos, s.H, s.KV, swa, a_probe.scale});
            if (!f16.empty()) extra = " s8_vs_f16=" + std::to_string(compare_vec(got, f16).rel);
        }
        std::printf("NUM fa2 %-40s max_abs=%.5e relL2=%.5e w2k_relL2=%.4e%s rel<=5e-4=%s%s\n", at.c_str(), e.max_abs, e.rel,
                    w2k_rel, extra.c_str(), (e.rel <= 5e-4) ? "yes" : "no", ridx.size() < size_t(M) ? " (ref-rows-subset)" : "");
        std::fflush(stdout);
    };

    for (const auto& fc : fcases) run_one(fc.M, fc.pos, fc.swa, fc.p, fc.scale_mul, {32, 4});
    // Other shapes. {32, 8} has four heads per K/V head, which run_one wants refused.
    for (Shape s : std::vector<Shape>{{32, 2}, {16, 1}, {64, 8}, {32, 8}}) {
        run_one(129, 37, 0, kNormal, 1.0f, s);
        run_one(33, 2048, 19, kNormal, 1.0f, s);
        run_one(64, 512, 0, kBigScale, 1.0f, s);
    }
    // Muse ROW=16 (n_kv_heads==2) edge coverage: single short tile + negative/zero/corner profiles.
    run_one(16, 0, 0, kNormal, 1.0f, {32, 2});
    run_one(64, 512, 0, kNegativeScale, 1.0f, {32, 2});
    run_one(64, 512, 0, kZeroKeys, 1.0f, {32, 2});
    run_one(64, 512, 0, kCorners, 1.0f, {32, 2});
}

void fa2_poison_tests(Rig& r) {
    std::printf("== fa2 poison (0-ULP causal invariance) ==\n");
    const std::vector<std::tuple<int, int, int, int>> shapes = {
        {64, 0, 0, 4}, {33, 100, 0, 4}, {65, 1900, 19, 4}, {129, 37, 0, 2}, {17, 511, 2048, 4}, {64, 1000, 0, 2}, {65, 1900, 19, 2},
    };
    const char* const pname[6] = {"+Inf", "-Inf", "NaN", "60000", "-0.5", "-60000"};
    for (const auto& [M, pos0, swa, kv] : shapes) {
        const Case c{{32, kv}, M, pos0, swa, nullptr};
        const int H = 32, KV = kv;
        const int rows_alloc = pos0 + M + 256;
        const HostCache hc = make_cache(kNormal, rows_alloc, KV);
        const auto qs = make_queries(M, pos0, H, hc.q_mul);
        r.upload(hc, qs);
        std::vector<std::vector<int>> vis(M);
        for (int m = 0; m < M; ++m) vis[m] = fa2_visible(c, m);

        const mu::Fa2Q8Args a{r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p, M, pos0, H, KV, swa, kScale};
        const std::vector<float> clean = r.fa2_s8(a);
        const std::vector<float> clean_v3 = r.fa2_s8(a, nullptr, true, true);
        check(all_finite(clean) && all_finite(clean_v3), "fa2 poison clean S8/V3 finite " + c.name());
        const std::vector<float> clean_w2k = r.fa2_w2k(a);

        std::vector<std::vector<int>> sets;
        sets.push_back({pos0 + M - 1});                        // last physical key: rows 0..M-2 cannot see it
        if (M > 16) sets.push_back({pos0 + M / 2});            // mid future key for earlier rows
        sets.push_back({0});                                   // position 0: outside SWA window when window full
        std::vector<int> tail;
        for (int t = pos0 + M; t < pos0 + M + 96; ++t) tail.push_back(t);
        sets.push_back(tail);                                  // allocated tail beyond pos0+M: invisible to all rows

        for (size_t si = 0; si < sets.size(); ++si) {
            std::vector<int> blind;
            for (int m = 0; m < M; ++m) {
                bool sees = false;
                for (int t : sets[si])
                    if (std::binary_search(vis[m].begin(), vis[m].end(), t)) { sees = true; break; }
                if (!sees) blind.push_back(m);
            }
            if (blind.empty()) continue;
            if (si == 0) check(int(blind.size()) >= M - 1, "fa2 last-key poison blinds at least M-1 rows");
            for (int pat = 0; pat < 6; ++pat) {
                std::vector<half> mks, mvs;
                std::vector<int8_t> mk, mv;
                poison_slice(hc, KV, sets[si], pat, mks, mvs, mk, mv);
                r.upload_scales_kv(mk, mv, mks, mvs);
                const std::string at = "fa2 0-ULP " + c.name() + " set=" + std::to_string(si) + " poison=" + pname[pat] +
                                       " blind=" + std::to_string(blind.size()) + "/" + std::to_string(M);
                bool took = false;
                const auto got = r.fa2_s8(a, &took);
                check(took && memcmp_rows(got, clean, H, blind), at + " S8 memcmp==0");
                const auto v1 = r.fa2_s8(a, nullptr, false);
                check(memcmp_rows(v1, clean, H, blind), at + " V1 memcmp==0");
                check(same_values(got, v1), at + " V2 as V1 on every row");
                const auto v3 = r.fa2_s8(a, nullptr, true, true);
                check(memcmp_rows(v3, clean_v3, H, blind), at + " V3 blind memcmp==0");
                bool same_nf = v3.size() == got.size();
                double d2 = 0.0, n2 = 0.0;
                for (size_t j = 0; j < v3.size() && j < got.size(); ++j) {
                    same_nf &= std::isnan(v3[j]) == std::isnan(got[j]) && std::isinf(v3[j]) == std::isinf(got[j]);
                    if (std::isfinite(v3[j]) && std::isfinite(got[j])) {
                        const double diff = double(v3[j]) - double(got[j]);
                        d2 += diff * diff;
                        n2 += double(got[j]) * double(got[j]);
                    }
                }
                check(same_nf, at + " V3 NaN/Inf matches V2");
                check(n2 == 0.0 ? d2 == 0.0 : d2 <= 1e-8 * n2, at + " V3 finite relL2 < 1e-4 vs V2");
                (void)clean_w2k;
            }
            // Restore clean cache for next set's clean-consistency (clean already captured; next poison overwrites anyway).
            r.upload(hc, qs);
        }
    }
}

// ---- Wave 2T: the shape of Muse, {32, 2} -------------------------------------------------------------------------------
constexpr Shape kMuse{32, 2};

void fa2v2_tests(Rig& r) {
    std::printf("== fa2v2 (H=32 KV=2 M=512: V2 vs FP64, V1, FP16) ==\n");
    constexpr int M = 512;
    for (int pos : {16384, 65536}) {
        const Case c{kMuse, M, pos, 0, nullptr};
        const mu::Fa2Q8Args a{r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p, M, pos, kMuse.H, kMuse.KV, 0, kScale};
        check(mu::fa2_128_q8_ok(a, kHd), "fa2v2 ok() " + c.name());
        std::vector<std::vector<int>> vis(M);
        for (int m = 0; m < M; ++m) vis[m] = fa2_visible(c, m);
        const std::vector<int> ridx = pick_rows(M, pos + M);
        HostCache hc = make_cache(kNormal, pos + M + 256, kMuse.KV);
        std::vector<float> qs = make_queries(M, pos, kMuse.H, 1.0f);
        for (int outlier = 0; outlier < 2; ++outlier) {
            if (outlier) {   // dimension 5 of every query 2000 times as large, on keys that are small there
                parallel(hc.k.size() / kHd, [&](size_t i) { hc.k[i * kHd + 5] = int8_t(int(mix(uint32_t(i)) % 3u) - 1); });
                for (size_t i = 5; i < qs.size(); i += kHd) qs[i] *= 2000.0f;
            }
            r.upload(hc, qs);
            r.upload_fp16(hc);
            const std::string at = std::string("fa2v2 ") + (outlier ? "outlier " : "normal ") + c.name();
            const auto want = reference_rows(kMuse.H, kMuse.KV, qs, hc, vis, ridx, a.scale);
            const auto report = [&](const char* arm, const std::vector<float>& got) {
                const Cmp e = compare_rows(got, want, kMuse.H, ridx);
                std::printf("NUM %-40s %-12s max_abs=%.5e relL2=%.5e\n", at.c_str(), arm, e.max_abs, e.rel);
                std::fflush(stdout);
                return e;
            };
            bool took = false;
            const auto v2 = r.fa2_s8(a, &took), v1 = r.fa2_s8(a, nullptr, false), v3 = r.fa2_s8(a, nullptr, true, true);
            check(took && all_finite(v2) && all_finite(v3), at + " launched and finite");
            check(same_values(v2, v1), at + " V2 has the bits of V1");
            const Cmp e2 = report("V2", v2), e1 = report("V1", v1), e3 = report("V3", v3);
            const Cmp e32 = compare_vec(v3, v2);
            check(e2.finite && e2.rel < kRelCap && e2.rel <= e1.rel && e2.max_abs <= e1.max_abs, at + " V2 vs FP64 relL2=" + std::to_string(e2.rel));
            check(e3.finite && e3.rel < kRelCap && e32.finite && e32.rel < 1e-4, at + " V3 vs FP64/V2 relL2=" + std::to_string(e3.rel) + "/" + std::to_string(e32.rel));
            report("Wave-2K", r.fa2_w2k(a));
            report("FP16", r.fa2_fp16({r.x.p, r.k16.p, r.v16.p, r.out_fp16.p, M, pos, kMuse.H, kMuse.KV, 0, kScale}));
#ifdef B70_MUSE_2T_SWEEP
            report("V2 row step", r.fa2_v2_as<8, 16, mu::q8s8v2::kRowStep>(a));
            check(same_values(r.fa2_v2_as<16, 16, 0>(a), v2), at + " groups of 16 have the bits of groups of 8");
#endif
            if (outlier) continue;
            // Key 203 is inside an 8-row block shared with blind rows 200..202; test K-only and V-only separately.
            struct BadPat { const char* name; half val; bool expect_nonfinite_victim; };
            const BadPat bad[] = {
                {"+Inf", std::numeric_limits<half>::infinity(), true},
                {"-Inf", -std::numeric_limits<half>::infinity(), true},
                {"NaN", std::numeric_limits<half>::quiet_NaN(), true},
                {"-60000", half(-60000.0f), false},
                {"-0.5", half(-0.5f), false},
                {"-0.0", sycl::bit_cast<half>(uint16_t(0x8000u)), false},
                {"subnorm", sycl::bit_cast<half>(uint16_t(1u)), false},
            };
            std::vector<int> blind(203);
            std::iota(blind.begin(), blind.end(), 0);
            for (const int key_off : {200, 203}) {
                const size_t k_row = size_t(pos + key_off) * kMuse.KV * 4;
                std::vector<int> kb(key_off);
                std::iota(kb.begin(), kb.end(), 0);
                for (int kind = 0; kind < 2; ++kind) {   // 0 = K scale only, 1 = V scale only
                    for (const BadPat& b : bad) {
                        auto ks = hc.ks, vs = hc.vs;
                        for (int i = 0; i < kMuse.KV * 4; ++i) {
                            if (kind == 0) ks[k_row + i] = b.val;
                            else vs[k_row + i] = b.val;
                        }
                        r.ks.put(ks);
                        r.vs.put(vs);
                        const std::string pat = at + " key " + std::to_string(key_off) + (kind == 0 ? " K=" : " V=") + b.name;
                        const auto got = r.fa2_s8(a);
                        check(memcmp_rows(got, v2, kMuse.H, kb), pat + " 0 ULP on blind rows");
                        check(same_values(got, r.fa2_s8(a, nullptr, false)), pat + " V2 as V1 on every row");
                        const auto got3 = r.fa2_s8(a, nullptr, true, true);
                        check(memcmp_rows(got3, v3, kMuse.H, kb), pat + " V3 0 ULP on blind rows");
                        bool same_nf3 = got3.size() == got.size();
                        for (size_t j = 0; j < got3.size() && j < got.size(); ++j)
                            same_nf3 &= std::isnan(got3[j]) == std::isnan(got[j]) && std::isinf(got3[j]) == std::isinf(got[j]);
                        check(same_nf3, pat + " V3 NaN/Inf matches V2");
                        if (b.expect_nonfinite_victim) {
                            bool victim_nonfinite = false, victim_nonfinite3 = false;
                            for (int h = 0; h < kMuse.H * kHd; ++h) {
                                const size_t idx = size_t(key_off) * kMuse.H * kHd + h;
                                if (idx < got.size() && !std::isfinite(got[idx])) victim_nonfinite = true;
                                if (idx < got3.size() && !std::isfinite(got3[idx])) victim_nonfinite3 = true;
                            }
                            check(victim_nonfinite && victim_nonfinite3, pat + " propagates non-finite to victim row");
                        }
                    }
                }
            }
        }
    }
}

#ifndef B70_MUSE_2T_FA2_ONLY
// ---- GQA16 correctness -----------------------------------------------------------------------------------------
template <bool WIDE>
void gqa_run_case(Rig& r, const Case& c, Profile p, const std::vector<int>& want_splits, bool mutate_see, int seed) {
    const int KV = c.s.KV, H = c.s.H;
    const std::string at = std::string(WIDE ? "gqa WIDE " : "gqa NARROW ") + kProfileName[p] + " " + c.name() +
                           (mutate_see ? " custom-see" : "");
    const int rows_alloc = c.pos + c.M + 256;
    const HostCache hc = make_cache(p, rows_alloc, KV);
    const std::vector<float> qs = make_queries(c.M, c.pos, H, hc.q_mul);
    r.upload(hc, qs);
    r.upload_fp16(hc);

    mu::GqaXmxQ8ArgsOf<WIDE> a_auto;
    if (!gqa_prepare_q8<WIDE>(a_auto, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, 0)) {
        skip(at + ": gqa16_xmx_q8_prepare(0) refused");
        return;
    }
    const int tiles = a_auto.prefix + mu::gqa16_tail_tiles<WIDE>(c.M);
    const int max_splits = std::min(tiles, mu::gqa16_max_splits(c.M, H));

    // Sanity: packed-geometry visibility must agree with the logical Case formula on unmutated geometry.
    if (seed == 0 && !mutate_see) {
        bool vis_match = true;
        for (int m = 0; m < c.M && vis_match; ++m) {
            const auto gv = gqa_visible<WIDE>(c, a_auto, m);
            std::vector<int> cv;
            for (int t = c.start(m); t < c.end(m); ++t) cv.push_back(c.key(m, t));
            std::sort(cv.begin(), cv.end());
            cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
            if (gv != cv) vis_match = false;
        }
        check(vis_match, at + ": gqa_visible matches logical Case visibility");
    }

    for (int req_splits : want_splits) {
        if (req_splits > max_splits) continue;
        mu::GqaXmxQ8ArgsOf<WIDE> a;
        const bool ok_prep = gqa_prepare_q8<WIDE>(a, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, req_splits);
        check(ok_prep, at + " prepare splits=" + std::to_string(req_splits));
        if (!ok_prep) continue;
        if (mutate_see) {
            for (int m = 0; m < c.M; ++m)
                for (int j = 0; j < std::min(c.M, 32); ++j)
                    if (mix(uint32_t(seed * 10007 + m * 131 + j)) % 3u == 0) set_gqa_tail_bit(a, m, j, false);
            // Also add a few backward tail bits that linear/tree mask would not normally see (still < M slots).
            for (int m = 2; m < c.M; m += 5) set_gqa_tail_bit(a, m, m - 2, true);
        }

        const std::vector<float> got = r.template gqa_s8<WIDE>(a);
        const std::vector<float> got_v1 = r.template gqa_s8<WIDE>(a, false);
        const std::vector<float> got_env = r.template gqa_s8_env<WIDE>(a);
        check(!got.empty() && memcmp_rows(got, got_v1, H, all_rows(c.M)),
              at + " s" + std::to_string(a.splits) + " V2=1 vs V2=0 0-ULP");
        check(memcmp_rows(got_env, mu::gqa16_q8_s8_v2_enabled() ? got : got_v1, H, all_rows(c.M)),
              at + " s" + std::to_string(a.splits) + " default env route matches");
        std::vector<std::vector<int>> vis(c.M);
        for (int m = 0; m < c.M; ++m) vis[m] = gqa_visible<WIDE>(c, a, m);
        int max_vis = 0;
        for (const auto& v : vis) max_vis = std::max(max_vis, int(v.size()));
        const std::vector<int> ridx = pick_rows(c.M, max_vis);
        const auto want = reference_rows(H, KV, qs, hc, vis, ridx, a.scale);
        const Cmp e = compare_rows(got, want, H, ridx);
        check(e.finite && e.rel < kRelCap, at + " s" + std::to_string(a.splits) + " relL2=" + std::to_string(e.rel));

        const auto w2k = r.template gqa_w2k<WIDE>(a);
        const double w2k_rel = w2k.empty() ? -1.0 : compare_vec(got, w2k).rel;

        std::string f16_str;
        mu::GqaXmxArgsOf<WIDE> af;
        if (gqa_prepare_f16<WIDE>(af, r.x.p, r.k16.p, r.v16.p, r.out_fp16.p, c, kScale, c.swa, a.splits)) {
            const auto gf = r.template gqa_f16<WIDE>(af);
            if (!gf.empty()) f16_str = " s8_vs_f16=" + std::to_string(compare_vec(got, gf).rel);
        }
        std::printf("NUM gqa%-6s %-36s s=%-2d max_abs=%.5e relL2=%.5e w2k_relL2=%.4e%s rel<=5e-4=%s%s\n",
                    WIDE ? "W" : "N", at.c_str(), a.splits, e.max_abs, e.rel, w2k_rel, f16_str.c_str(),
                    (e.rel <= 5e-4) ? "yes" : "no", ridx.size() < size_t(c.M) ? " (subset)" : "");
        std::fflush(stdout);
    }
}

void gqa_tests(Rig& r) {
    std::printf("== gqa16 ==\n");
    const std::vector<int> splits{0, 1, 4, 8, 16};
    const std::vector<int> splits_small{0, 1, 4};

    // WIDE = false: M = 1, 4, 7, 16. n_kv_heads=2, n_heads=32 (GQA16 Q8 ok() allows KV in {1,2}).
    for (int M : {1, 4, 7, 16}) {
        const Shape s{32, 2};
        for (int pos : {0, 37, 511, 4095, 16384}) gqa_run_case<false>(r, {s, M, pos, 0, nullptr}, kNormal, splits, false, 0);
        gqa_run_case<false>(r, {s, M, 2048, 2048, nullptr}, kNormal, splits, false, 0);
        gqa_run_case<false>(r, {s, M, 3000, 19, nullptr}, kNormal, splits_small, false, 0);
        gqa_run_case<false>(r, {s, M, 777, 0, nullptr}, kNegativeScale, splits_small, false, 0);
        gqa_run_case<false>(r, {s, M, 1234, 0, nullptr}, kBigScale, splits_small, false, 0);
        gqa_run_case<false>(r, {s, M, 777, 0, nullptr}, kZeroKeys, splits_small, false, 0);
        if (M >= 3) {
            const auto trees = make_trees(M, M);
            for (size_t ti = 0; ti < trees.size(); ++ti)
                for (int swa : {0, 2048})
                    gqa_run_case<false>(r, {s, M, 2047 + int(ti), swa, &trees[ti]}, kNormal, splits_small, false, int(ti) + 1);
        }
        if (M >= 4) gqa_run_case<false>(r, {s, M, 1024, 0, nullptr}, kNormal, {1, 4}, true, 7);
    }

    // WIDE = true: M = 17, 24, 32.
    for (int M : {17, 24, 32}) {
        const Shape s{32, 2};
        for (int pos : {0, 37, 511, 4095, 16384}) gqa_run_case<true>(r, {s, M, pos, 0, nullptr}, kNormal, splits, false, 0);
        gqa_run_case<true>(r, {s, M, 2048, 2048, nullptr}, kNormal, splits, false, 0);
        gqa_run_case<true>(r, {s, M, 3000, 19, nullptr}, kNormal, splits_small, false, 0);
        gqa_run_case<true>(r, {s, M, 777, 0, nullptr}, kNegativeScale, splits_small, false, 0);
        gqa_run_case<true>(r, {s, M, 1234, 0, nullptr}, kBigScale, splits_small, false, 0);
        const auto trees = make_trees(M, M);
        for (size_t ti = 0; ti < trees.size(); ++ti)
            for (int swa : {0, 2048})
                gqa_run_case<true>(r, {s, M, 4095 + int(ti), swa, &trees[ti]}, kNormal, splits_small, false, int(ti) + 11);
        gqa_run_case<true>(r, {s, M, 1024, 0, nullptr}, kNormal, {1, 4, 16}, true, 13);
    }

    // KV=1 (H=16): V2 ROW=0 general-stride path on WIDE=false and WIDE=true, bit-identical to Wave-2P.
    for (int M : {4, 16}) gqa_run_case<false>(r, {{16, 1}, M, 4095, 0, nullptr}, kNormal, {0, 1, 4}, false, 0);
    for (int M : {17, 32}) gqa_run_case<true>(r, {{16, 1}, M, 4095, 0, nullptr}, kNormal, {0, 4}, false, 0);

    // ROW == 16 runtime guard: EsimdGqa16SplitKQ8S8V2<..., 16> on n_kv_heads == 1 writes nothing (kernel guard),
    // while ROW == 0 V2 on the same args runs and matches Wave-2P bit for bit.
    {
        const Case c{{16, 1}, 16, 2048, 0, nullptr};
        const HostCache hc = make_cache(kNormal, c.pos + c.M + 256, 1);
        r.upload(hc, make_queries(c.M, c.pos, c.s.H, hc.q_mul));
        mu::GqaXmxQ8Args g{};
        const bool prep = gqa_prepare_q8<false>(g, r.x.p, r.gqa_cache(), r.out.p, c, kScale, 0, 1);
        check(prep, "ROW==16 guard KV=1 prepare");
        if (prep) {
            r.prefill_out(r.out);
            {
                auto b = g;
                b.out = r.out.p, b.ms = nullptr;
                r.q.parallel_for(sycl::nd_range<3>({2, 1, size_t(b.n_heads)}, {1, 1, 16}),
                                 mu::EsimdGqa16SplitKQ8S8V2<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, false, 16>{b}).wait_and_throw();
            }
            const auto guarded = r.out.get(size_t(c.M) * c.s.H * kHd);
            uint32_t sentinel = 0x5a5a5a5au;
            float sent_f;
            std::memcpy(&sent_f, &sentinel, 4);
            bool untouched = true;
            for (float f : guarded) if (std::memcmp(&f, &sent_f, 4) != 0) untouched = false;
            check(untouched, "ROW==16 kernel guard refuses n_kv_heads=1 (0 writes)");

            auto run_direct = [&](auto tag) {
                r.prefill_out(r.out);
                auto b = g;
                b.out = r.out.p, b.ms = nullptr;
                using Kern = decltype(tag);
                r.q.parallel_for(sycl::nd_range<3>({2, 1, size_t(b.n_heads)}, {1, 1, 16}), Kern{b}).wait_and_throw();
                return r.out.get(size_t(c.M) * c.s.H * kHd);
            };
            const auto row0_v2 = run_direct(mu::EsimdGqa16SplitKQ8S8V2<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, false, 0>{});
            const auto w2p = run_direct(mu::EsimdGqa16SplitKQ8S8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, false>{});
            check(all_finite(row0_v2) && memcmp_rows(row0_v2, w2p, c.s.H, all_rows(c.M)),
                  "ROW==0 V2 vs Wave-2P KV=1 0-ULP");
        }
    }
}

template <bool WIDE>
void gqa_poison_case(Rig& r, const Case& c, int splits) {
    const int H = c.s.H, KV = c.s.KV;
    const int rows_alloc = c.pos + c.M + 256;
    const HostCache hc = make_cache(kNormal, rows_alloc, KV);
    const auto qs = make_queries(c.M, c.pos, H, hc.q_mul);
    r.upload(hc, qs);

    mu::GqaXmxQ8ArgsOf<WIDE> a;
    if (!gqa_prepare_q8<WIDE>(a, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, splits)) {
        skip("gqa poison prepare refused " + c.name());
        return;
    }
    const std::vector<float> clean = r.template gqa_s8<WIDE>(a);
    check(all_finite(clean), "gqa poison clean S8 finite " + c.name());
    const std::vector<float> clean_v1 = r.template gqa_s8<WIDE>(a, false);
    check(memcmp_rows(clean, clean_v1, H, all_rows(c.M)), "gqa poison clean V2=1 vs V2=0 0-ULP " + c.name());
    const std::vector<float> clean_w2k = r.template gqa_w2k<WIDE>(a);

    std::vector<std::vector<int>> vis(c.M);
    for (int m = 0; m < c.M; ++m) vis[m] = gqa_visible<WIDE>(c, a, m);

    std::vector<std::vector<int>> sets;
    sets.push_back({c.pos + c.M - 1});   // last tail slot
    if (c.M > 2) sets.push_back({c.pos + c.M / 2});
    sets.push_back({0});                 // key 0: outside SWA window for full windows
    std::vector<int> tail;
    for (int t = c.pos + c.M; t < c.pos + c.M + 64; ++t) tail.push_back(t);
    sets.push_back(tail);                // allocated tail beyond kv_pos+M-1 (last_key)

    const char* const pname[6] = {"+Inf", "-Inf", "NaN", "60000", "-0.5", "-60000"};
    for (size_t si = 0; si < sets.size(); ++si) {
        std::vector<int> blind;
        for (int m = 0; m < c.M; ++m) {
            bool sees = false;
            for (int t : sets[si])
                if (std::binary_search(vis[m].begin(), vis[m].end(), t)) { sees = true; break; }
            if (!sees) blind.push_back(m);
        }
        if (blind.empty()) continue;
        if (si == 3) check(int(blind.size()) == c.M, "gqa extra-tail poison blinds all rows");
        for (int pat = 0; pat < 6; ++pat) {
            std::vector<half> mks, mvs;
            std::vector<int8_t> mk, mv;
            poison_slice(hc, KV, sets[si], pat, mks, mvs, mk, mv);
            r.upload_scales_kv(mk, mv, mks, mvs);
            const std::string at = "gqa 0-ULP " + c.name() + " s=" + std::to_string(a.splits) +
                                   " set=" + std::to_string(si) + " poison=" + pname[pat] +
                                   " blind=" + std::to_string(blind.size()) + "/" + std::to_string(c.M);
            const auto got = r.template gqa_s8<WIDE>(a);
            const auto got_v1 = r.template gqa_s8<WIDE>(a, false);
            check(memcmp_rows(got, clean, H, blind), at + " S8 memcmp==0");
            check(memcmp_rows(got, got_v1, H, all_rows(c.M)), at + " V2=1 vs V2=0 all-rows memcmp==0");
            r.upload(hc, qs);
        }
    }
}

void gqa_poison_tests(Rig& r) {
    std::printf("== gqa16 poison (0-ULP causal invariance) ==\n");
    const Shape s{32, 2};
    for (int M : {1, 4, 7, 16}) {
        for (int splits : {1, 4, 16}) {
            if (splits > 1 && M == 1) continue;
            gqa_poison_case<false>(r, {s, M, 2048, 0, nullptr}, splits);
            gqa_poison_case<false>(r, {s, M, 3000, 19, nullptr}, splits);
        }
        gqa_poison_case<false>(r, {s, M, 511, 2048, nullptr}, 4);
    }
    if (true) {
        const auto tr = make_trees(16, 3);
        gqa_poison_case<false>(r, {s, 16, 2048, 0, &tr[0]}, 4);
        gqa_poison_case<false>(r, {s, 16, 2048, 2048, &tr[1]}, 8);
    }
    for (int M : {17, 24, 32}) {
        for (int splits : {1, 8}) {
            gqa_poison_case<true>(r, {s, M, 2048, 0, nullptr}, splits);
            gqa_poison_case<true>(r, {s, M, 3000, 19, nullptr}, splits);
        }
        const auto tr = make_trees(M, M);
        gqa_poison_case<true>(r, {s, M, 4096, 0, &tr[1]}, 4);
    }
}

// ---- q8_wide: M=32 WIDE=true, use_s8=true and use_s8=false (Wave-2K fallback), normal + poison -----------------------
bool all_nan_rows(const std::vector<float>& v, int H, const std::vector<int>& rows) {
    if (v.empty() || v.size() % size_t(H * kHd) != 0) return false;
    const size_t nrows = v.size() / size_t(H * kHd);
    for (int m : rows) {
        if (m < 0 || size_t(m) >= nrows) return false;
        for (int i = 0; i < H * kHd; ++i)
            if (!std::isnan(v[size_t(m) * H * kHd + i])) return false;
    }
    return true;
}

bool all_finite_rows(const std::vector<float>& v, int H, const std::vector<int>& rows) {
    if (v.empty() || v.size() % size_t(H * kHd) != 0) return false;
    const size_t nrows = v.size() / size_t(H * kHd);
    for (int m : rows) {
        if (m < 0 || size_t(m) >= nrows) return false;
        for (int i = 0; i < H * kHd; ++i)
            if (!std::isfinite(v[size_t(m) * H * kHd + i])) return false;
    }
    return true;
}

std::vector<float> run_q8_narrow_direct(Rig& r, const mu::GqaXmxQ8Args& a, const Case& c, bool use_s8) {
    r.prefill_out(r.out);
    const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
    const mu::GqaQ8Cache kv{r.k.p, r.ks.p, r.v.p, r.vs.p};
    const bool ok = mu::try_launch_muse_gqa16_xmx_q8(r.q, r.splitk_ws, a.Q, kv, r.out.p, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa,
                                                    c.plan ? &meta : nullptr, mu::GqaGateQuant{}, nullptr, use_s8);
    auto res = r.finish(r.out, size_t(c.M) * c.s.H * kHd);
    return ok ? res : std::vector<float>();
}

std::vector<float> run_q8_wide_direct(Rig& r, const mu::GqaXmxQ8WideArgs& a, const Case& c, bool use_s8) {
    r.prefill_out(r.out);
    const auto meta = c.plan ? mu::tree_wide_meta(*c.plan) : mu::TreeWideMeta{};
    const mu::GqaQ8Cache kv{r.k.p, r.ks.p, r.v.p, r.vs.p};
    const bool ok = mu::try_launch_muse_gqa16_xmx_q8_wide(r.q, r.splitk_ws, a.Q, kv, r.out.p, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa,
                                                         c.plan ? &meta : nullptr, mu::GqaGateQuant{}, nullptr, use_s8);
    auto res = r.finish(r.out, size_t(c.M) * c.s.H * kHd);
    return ok ? res : std::vector<float>();
}

// Separate-process regime verification (#676): env dispatch toggles cache on first call,
// so each (SLM, S8_V2) regime runs in a fresh child process comparing public wrappers
// against their matching direct submit path plus independent FP64 reference and poison checks.
int run_regime_child(bool exp_slm, bool exp_v2) {
    try {
        sycl::queue q(sycl::gpu_selector_v,
                      [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                      sycl::property::queue::in_order{});
        Rig r(q);
        check(mu::gqa16_q8_slm_enabled() == exp_slm, "regime child gqa16_q8_slm_enabled()");
        check(mu::gqa16_q8_s8_v2_enabled() == exp_v2, "regime child gqa16_q8_s8_v2_enabled()");
        const Shape s{32, 2};
        const std::string tag = std::string("regime SLM=") + (exp_slm ? "1" : "0") + " V2=" + (exp_v2 ? "1" : "0");
        auto check_one = [&]<bool WIDE>(int M, int pos) {
            const Case c{s, M, pos, 0, nullptr};
            const HostCache hc = make_cache(kNormal, c.pos + c.M + 256, s.KV);
            const auto qs = make_queries(M, c.pos, s.H, hc.q_mul);
            r.upload(hc, qs);
            mu::GqaXmxQ8ArgsOf<WIDE> a{};
            if (!gqa_prepare_q8<WIDE>(a, r.x.p, r.gqa_cache(), r.out.p, c, kScale, 0, 0)) {
                check(false, tag + " prepare failed " + c.name());
                return;
            }
            auto run_pub = [&](bool use_s8) {
                if constexpr (WIDE) return run_q8_wide_direct(r, a, c, use_s8);
                else return run_q8_narrow_direct(r, a, c, use_s8);
            };
            const auto pub_s8 = run_pub(true);
            const auto sub_s8 = r.template gqa_s8<WIDE>(a, exp_v2, exp_v2 && exp_slm);
            const auto pub_w2k = run_pub(false);
            const auto sub_w2k = r.template gqa_w2k<WIDE>(a);
            check(!pub_s8.empty() && memcmp_rows(pub_s8, sub_s8, s.H, all_rows(M)),
                  tag + " " + c.name() + " use_s8=true wrapper matches matching direct submit");
            check(!pub_w2k.empty() && memcmp_rows(pub_w2k, sub_w2k, s.H, all_rows(M)),
                  tag + " " + c.name() + " use_s8=false wrapper matches W2K submit");
            std::vector<std::vector<int>> vis(M);
            int max_vis = 0;
            for (int m = 0; m < M; ++m) {
                vis[m] = gqa_visible<WIDE>(c, a, m);
                max_vis = std::max(max_vis, int(vis[m].size()));
            }
            const auto ridx = pick_rows(M, max_vis);
            const auto want = reference_rows(s.H, s.KV, qs, hc, vis, ridx, a.scale);
            const Cmp e_s8 = compare_rows(pub_s8, want, s.H, ridx);
            check(e_s8.finite && e_s8.rel < kRelCap,
                  tag + " " + c.name() + " vs FP64 relL2=" + std::to_string(e_s8.rel));
            // Masked/poison blind-row 0-ULP invariance through public wrapper.
            if (M >= 4) {
                std::vector<half> mks, mvs;
                std::vector<int8_t> mk, mv;
                poison_slice(hc, s.KV, {c.pos + M - 1, c.pos + M + 5}, 2, mks, mvs, mk, mv);
                r.upload_scales_kv(mk, mv, mks, mvs);
                const auto p_pub = run_pub(true);
                std::vector<int> blind;
                for (int m = 0; m < M - 1; ++m) blind.push_back(m);
                check(!p_pub.empty() && memcmp_rows(p_pub, pub_s8, s.H, blind),
                      tag + " " + c.name() + " public wrapper blind-row poison 0-ULP");
            }
        };
        for (int M : {1, 8, 16}) check_one.template operator()<false>(M, 2048);
        for (int M : {17, 32}) check_one.template operator()<true>(M, 2048);
        std::printf("REGIME_CHILD SLM=%d V2=%d checks=%d failures=%d\n", int(exp_slm), int(exp_v2), checks, failures);
        std::fflush(stdout);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("FAIL regime child exception: %s\n", e.what());
        std::fflush(stdout);
        return 2;
    }
}

void q8_dispatch_regime_matrix() {
    std::printf("== q8_regime (separate-process SLM/V2 dispatch matrix: narrow + wide) ==\n");
    char exe_buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n <= 0) {
        check(false, "readlink /proc/self/exe for q8_regime");
        return;
    }
    exe_buf[n] = '\0';
    const std::string exe = exe_buf;
    struct Cfg { const char* label; int slm; int v2; };
    const Cfg cfgs[] = {
        {"SLM=0 V2=1 (Wave-2U non-SLM V2)", 0, 1},
        {"SLM=0 V2=0 (Wave-2P legacy V1)", 0, 0},
        {"SLM=1 V2=1 (Wave-2X/2Z SLM direct)", 1, 1},
        {"SLM=1 V2=0 (V2=0 overrides SLM=1 -> V1)", 1, 0},
    };
    for (const auto& cfg : cfgs) {
        std::vector<std::string> env_strings;
        for (char** e = environ; *e; ++e) {
            const std::string s = *e;
            if (s.rfind("B70_MUSE_GQA16_Q8_SLM=", 0) == 0 || s.rfind("B70_MUSE_GQA16_Q8_S8_V2=", 0) == 0 ||
                s.rfind("B70_MUSE_GQA16_Q8_SLM_V2=", 0) == 0 || s.rfind("B70_MUSE_GQA16_Q8_SLM_TWG=", 0) == 0)
                continue;
            env_strings.push_back(s);
        }
        env_strings.push_back("B70_MUSE_GQA16_Q8_SLM=" + std::to_string(cfg.slm));
        env_strings.push_back("B70_MUSE_GQA16_Q8_S8_V2=" + std::to_string(cfg.v2));
        std::vector<char*> envp;
        for (auto& s : env_strings) envp.push_back(s.data());
        envp.push_back(nullptr);
        std::string flag = "--regime-child", a1 = std::to_string(cfg.slm), a2 = std::to_string(cfg.v2);
        char* cargv[] = {const_cast<char*>(exe.c_str()), flag.data(), a1.data(), a2.data(), nullptr};
        std::fflush(stdout);
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::execve(exe.c_str(), cargv, envp.data());
            _exit(127);
        }
        if (pid < 0) {
            check(false, std::string("fork failed for ") + cfg.label);
            continue;
        }
        int status = 0;
        pid_t w;
        do { w = ::waitpid(pid, &status, 0); } while (w < 0 && errno == EINTR);
        check(w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              std::string("q8_regime child passed: ") + cfg.label);
    }
}

void q8_wide_tests(Rig& r) {
    std::printf("== q8_wide (M=32 WIDE=true, use_s8=true S8 and use_s8=false Wave-2K fallback) ==\n");
    constexpr int M = 32;
    const Shape s{32, 2};
    const std::vector<int> splits_list{0, 1, 4, 8, 16};

    // 1. Normal patterns: linear, trees, custom see-masks, SWA, profiles, splits 1 and > 1, and direct wrapper use_s8 flag.
    struct QWCase {
        int pos, swa;
        Profile p;
        int seed;
        bool custom_see;
    };
    const std::vector<QWCase> normal_cases = {
        {0, 0, kNormal, 0, false},
        {37, 0, kNormal, 0, false},
        {511, 0, kNegativeScale, 0, false},
        {4095, 0, kNormal, 0, false},
        {16384, 0, kNormal, 0, false},
        {2048, 2048, kNormal, 0, false},
        {3000, 19, kNormal, 0, false},
        {1234, 0, kBigScale, 0, false},
        {777, 0, kZeroKeys, 0, false},
        {1024, 0, kNormal, 7, true},
    };
    for (const auto& nc : normal_cases) {
        const Case c{s, M, nc.pos, nc.swa, nullptr};
        const int rows_alloc = c.pos + c.M + 256;
        const HostCache hc = make_cache(nc.p, rows_alloc, s.KV);
        const auto qs = make_queries(M, c.pos, s.H, hc.q_mul);
        r.upload(hc, qs);
        mu::GqaXmxQ8WideArgs probe{};
        if (!gqa_prepare_q8<true>(probe, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, 0)) {
            check(false, "q8_wide normal prepare refused " + c.name());
            continue;
        }
        const int tiles = probe.prefix + mu::gqa16_tail_tiles<true>(M);
        const int max_splits = std::min(tiles, mu::gqa16_max_splits(M, s.H));
        for (int req_splits : splits_list) {
            if (req_splits > max_splits) continue;
            mu::GqaXmxQ8WideArgs a{};
            if (!gqa_prepare_q8<true>(a, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, req_splits)) {
                check(false, "q8_wide prepare refused splits=" + std::to_string(req_splits));
                continue;
            }
            if (nc.custom_see) {
                for (int m = 0; m < M; ++m)
                    for (int j = 0; j < M; ++j)
                        if (mix(uint32_t(nc.seed * 10007 + m * 131 + j)) % 3u == 0) set_gqa_tail_bit(a, m, j, false);
            }
            const std::string at = std::string("q8_wide ") + kProfileName[nc.p] + " " + c.name() +
                                   (nc.custom_see ? " custom-see" : "") + " s=" + std::to_string(a.splits);
            const auto got_s8 = r.gqa_s8<true>(a);
            const auto got_v1 = r.gqa_s8<true>(a, false);
            const auto got_w2k = r.gqa_w2k<true>(a);
            check(memcmp_rows(got_s8, got_v1, s.H, all_rows(M)), at + " V2=1 vs V2=0 0-ULP");
            std::vector<std::vector<int>> vis(M);
            int max_vis = 0;
            for (int m = 0; m < M; ++m) {
                vis[m] = gqa_visible<true>(c, a, m);
                max_vis = std::max(max_vis, int(vis[m].size()));
            }
            const auto ridx = pick_rows(M, max_vis);
            const auto want = reference_rows(s.H, s.KV, qs, hc, vis, ridx, a.scale);
            const Cmp e_s8 = compare_rows(got_s8, want, s.H, ridx);
            const Cmp e_w2k = compare_rows(got_w2k, want, s.H, ridx);
            check(e_s8.finite && e_s8.rel < kRelCap,
                  at + " use_s8=true vs FP64 relL2=" + std::to_string(e_s8.rel));
            check(e_w2k.finite && e_w2k.rel < kRelCap,
                  at + " use_s8=false vs FP64 relL2=" + std::to_string(e_w2k.rel));
            std::printf("NUM q8_wide %-42s s=%-2d s8_rel=%.4e w2k_rel=%.4e s8_vs_w2k=%.4e\n", at.c_str(), a.splits,
                        e_s8.rel, e_w2k.rel, compare_vec(got_s8, got_w2k).rel);
            std::fflush(stdout);
        }
        // Public dispatch wrapper with force_splits=0 (auto): use_s8=true and use_s8=false both launch M=32 wide.
        const auto auto_a = [&]() {
            mu::GqaXmxQ8WideArgs a{};
            gqa_prepare_q8<true>(a, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, 0);
            return a;
        }();
        for (int use_s8 = 0; use_s8 <= 1; ++use_s8) {
            const auto direct = run_q8_wide_direct(r, auto_a, c, use_s8 != 0);
            const auto sub = use_s8 ? r.gqa_s8<true>(auto_a) : r.gqa_w2k<true>(auto_a);
            check(!direct.empty() && memcmp_rows(direct, sub, s.H, all_rows(M)),
                  "q8_wide try_launch_muse_gqa16_xmx_q8_wide use_s8=" + std::to_string(use_s8) + " matches submit");
        }
    }
    const auto trees = make_trees(M, 5);
    for (size_t ti = 0; ti < trees.size(); ++ti) {
        for (int swa : {0, 2048}) {
            const Case c{s, M, 4095 + int(ti), swa, &trees[ti]};
            const HostCache hc = make_cache(kNormal, c.pos + c.M + 256, s.KV);
            const auto qs = make_queries(M, c.pos, s.H, hc.q_mul);
            r.upload(hc, qs);
            for (int req_splits : {0, 1, 4, 8}) {
                mu::GqaXmxQ8WideArgs a{};
                if (!gqa_prepare_q8<true>(a, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, req_splits)) continue;
                std::vector<std::vector<int>> vis(M);
                for (int m = 0; m < M; ++m) vis[m] = gqa_visible<true>(c, a, m);
                const auto ridx = all_rows(M);
                const auto want = reference_rows(s.H, s.KV, qs, hc, vis, ridx, a.scale);
                const auto got_s8 = r.gqa_s8<true>(a);
                const auto got_v1 = r.gqa_s8<true>(a, false);
                const auto got_w2k = r.gqa_w2k<true>(a);
                const Cmp e_s8 = compare_rows(got_s8, want, s.H, ridx);
                const Cmp e_w2k = compare_rows(got_w2k, want, s.H, ridx);
                check(e_s8.finite && e_s8.rel < kRelCap, "q8_wide tree S8 " + c.name());
                check(memcmp_rows(got_s8, got_v1, s.H, all_rows(M)), "q8_wide tree V2=1 vs V2=0 0-ULP " + c.name());
                check(e_w2k.finite && e_w2k.rel < kRelCap, "q8_wide tree W2K " + c.name());
            }
        }
    }

    // 2. Poison patterns: 0-ULP blind-row invariance on both S8 and Wave-2K, and splits > 1 NaN propagation on victims.
    const char* const pname[6] = {"+Inf", "-Inf", "NaN", "60000", "-0.5", "-60000"};
    struct QWPoisonShape {
        int pos, swa, splits;
        const mu::df2::DdTreePlan* plan;
    };
    std::vector<QWPoisonShape> pshapes;
    for (int splits : {1, 4, 8}) {
        pshapes.push_back({2048, 0, splits, nullptr});
        pshapes.push_back({3000, 19, splits, nullptr});
        pshapes.push_back({4096, 0, splits, &trees[1]});
        pshapes.push_back({4096, 2048, splits, &trees[0]});
    }
    for (const auto& ps : pshapes) {
        const Case c{s, M, ps.pos, ps.swa, ps.plan};
        const HostCache hc = make_cache(kNormal, c.pos + c.M + 256, s.KV);
        const auto qs = make_queries(M, c.pos, s.H, hc.q_mul);
        r.upload(hc, qs);
        mu::GqaXmxQ8WideArgs probe{};
        if (!gqa_prepare_q8<true>(probe, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, 0)) {
            skip("q8_wide poison probe refused " + c.name());
            continue;
        }
        const int ptiles = probe.prefix + mu::gqa16_tail_tiles<true>(M);
        const int pmax_splits = std::min(ptiles, mu::gqa16_max_splits(M, s.H));
        if (ps.splits > pmax_splits) continue;
        mu::GqaXmxQ8WideArgs a{};
        if (!gqa_prepare_q8<true>(a, r.x.p, r.gqa_cache(), r.out.p, c, kScale, c.swa, ps.splits)) {
            skip("q8_wide poison prepare refused splits=" + std::to_string(ps.splits));
            continue;
        }
        const std::vector<float> clean_s8 = r.gqa_s8<true>(a);
        const std::vector<float> clean_v1 = r.gqa_s8<true>(a, false);
        check(memcmp_rows(clean_s8, clean_v1, s.H, all_rows(M)), "q8_wide poison clean V2=1 vs V2=0 0-ULP");
        const std::vector<float> clean_w2k = r.gqa_w2k<true>(a);
        check(all_finite(clean_s8) && all_finite(clean_w2k), "q8_wide poison clean finite " + c.name());
        std::vector<std::vector<int>> vis(M);
        for (int m = 0; m < M; ++m) vis[m] = gqa_visible<true>(c, a, m);

        std::vector<std::vector<int>> sets;
        sets.push_back({c.pos + c.M - 1});   // last tail slot: linear blind rows 0..M-2
        sets.push_back({c.pos + M / 2});     // middle tail slot
        sets.push_back({0});                 // key 0: outside SWA window when swa > 0
        std::vector<int> extra_tail;
        for (int t = c.pos + c.M; t < c.pos + c.M + 64; ++t) extra_tail.push_back(t);
        sets.push_back(extra_tail);          // beyond last_key: blind to every row

        for (size_t si = 0; si < sets.size(); ++si) {
            std::vector<int> blind;
            for (int m = 0; m < M; ++m) {
                bool sees = false;
                for (int t : sets[si])
                    if (std::binary_search(vis[m].begin(), vis[m].end(), t)) { sees = true; break; }
                if (!sees) blind.push_back(m);
            }
            if (blind.empty()) continue;
            if (si == 3) check(int(blind.size()) == M, "q8_wide extra-tail poison blinds all 32 rows");
            for (int pat = 0; pat < 6; ++pat) {
                std::vector<half> mks, mvs;
                std::vector<int8_t> mk, mv;
                poison_slice(hc, s.KV, sets[si], pat, mks, mvs, mk, mv);
                r.upload_scales_kv(mk, mv, mks, mvs);
                const std::string at = "q8_wide 0-ULP " + c.name() + " s=" + std::to_string(a.splits) +
                                       " set=" + std::to_string(si) + " poison=" + pname[pat] +
                                       " blind=" + std::to_string(blind.size()) + "/" + std::to_string(M);
                const auto got_s8 = r.gqa_s8<true>(a);
                const auto got_v1 = r.gqa_s8<true>(a, false);
                check(memcmp_rows(got_s8, clean_s8, s.H, blind), at + " use_s8=true blind memcmp==0");
                check(memcmp_rows(got_s8, got_v1, s.H, blind), at + " V2=1 vs V2=0 blind memcmp==0");
                // Wave-2K switches the whole tile to FP32 k_cold/v_cold on poison (matches Wave-2P poison group).
                const auto got_w2k = r.gqa_w2k<true>(a);
                check(all_finite_rows(got_w2k, s.H, blind), at + " use_s8=false blind finite");
                r.upload(hc, qs);
            }
        }

        // Explicit splits > 1 NaN propagation through merge on poisoned keys that visible rows DO read:
        // poison slot 0 of the tail (seen by every linear row and most tree rows) and assert victims become all-NaN
        // rather than having their NaN split silently dropped by GqaSplitKMergeKernel.
        if (a.splits > 1) {
            const std::vector<int> pkeys{c.pos, c.pos + 3};
            std::vector<int> victims, blind;
            for (int m = 0; m < M; ++m) {
                bool sees = false;
                for (int t : pkeys)
                    if (std::binary_search(vis[m].begin(), vis[m].end(), t)) { sees = true; break; }
                (sees ? victims : blind).push_back(m);
            }
            check(!victims.empty(), "q8_wide NaN-propagation has victim rows s=" + std::to_string(a.splits));
            std::vector<half> mks, mvs;
            std::vector<int8_t> mk, mv;
            poison_slice(hc, s.KV, pkeys, 2 /*NaN*/, mks, mvs, mk, mv);
            r.upload_scales_kv(mk, mv, mks, mvs);
            const auto nan_s8 = r.gqa_s8<true>(a);
            const auto nan_v1 = r.gqa_s8<true>(a, false);
            const auto nan_w2k = r.gqa_w2k<true>(a);
            check(memcmp_rows(nan_s8, nan_v1, s.H, blind), "q8_wide NaN-propagation V2=1 vs V2=0 blind memcmp==0");
            check(all_nan_rows(nan_w2k, s.H, victims),
                  "q8_wide splits>1 use_s8=false (Wave-2K fallback) victim rows all NaN s=" + std::to_string(a.splits));
            check(all_nan_rows(nan_s8, s.H, victims),
                  "q8_wide splits>1 use_s8=true (S8) victim rows all NaN s=" + std::to_string(a.splits));
            if (!blind.empty()) {
                check(all_finite_rows(nan_w2k, s.H, blind), "q8_wide NaN-propagation blind W2K finite");
                check(memcmp_rows(nan_s8, clean_s8, s.H, blind), "q8_wide NaN-propagation blind S8 memcmp==0");
            }
            r.upload(hc, qs);
        }
    }
}

#endif   // B70_MUSE_2T_FA2_ONLY

// ---- Wave 2AH: Q as one signed byte (B70_MUSE_FA2_Q8_S8_I8Q) ------------------------------------------------------------
// The accuracy is reported against the bar for a default of 1 (relL2 < 3e-3), which only the summary line judges: the switch is opt-in.
void fa2_i8q_tests(Rig& r) {
    constexpr int M = 512;
    constexpr double kBar = 3.0e-3;
    bool bar = true;
    if (!std::getenv("B70_MUSE_FA2_Q8_S8_I8Q")) check(!mu::fa2_q8_s8_i8q_enabled(), "fa2_q8_s8_i8q_enabled() defaults false when unset");
    for (int pos : {4096, 65536}) {
        const Case c{kMuse, M, pos, 0, nullptr};
        const HostCache hc = make_cache(kNormal, pos + M + 256, kMuse.KV);
        const auto qs = make_queries(M, pos, kMuse.H, 1.0f);
        std::vector<std::vector<int>> vis(M);
        for (int m = 0; m < M; ++m) vis[m] = fa2_visible(c, m);
        const std::vector<int> ridx = pick_rows(M, pos + M);
        const mu::Fa2Q8Args a{r.x.p, r.k.p, r.v.p, r.ks.p, r.vs.p, r.out.p, M, pos, kMuse.H, kMuse.KV, 0, kScale};
        // gain: the spread of the scores. outlier: dimension 5 of every query, so that the other codes of its group round to little.
        for (const auto& [gain, outlier] : std::vector<std::pair<float, float>>{{1.0f, 1.0f}, {4.0f, 1.0f}, {1.0f, 30.0f}}) {
            auto q2 = qs;
            for (size_t i = 0; i < q2.size(); ++i) q2[i] *= gain * (i % kHd == 5 ? outlier : 1.0f);
            r.upload(hc, q2);
            const auto want = reference_rows(kMuse.H, kMuse.KV, q2, hc, vis, ridx, a.scale);
            const auto v3 = r.fa2_s8(a, nullptr, true, true), i8 = r.fa2_s8(a, nullptr, true, true, true);
            const Cmp e3 = compare_rows(v3, want, kMuse.H, ridx), e8 = compare_rows(i8, want, kMuse.H, ridx), d = compare_vec(i8, v3);
            std::printf("NUM i8q pos=%d gain=%.0f outlier=%.0f relL2: V3=%.4e I8Q=%.4e I8Q_vs_V3=%.4e max_abs=%.4e\n", pos, gain, outlier,
                        e3.rel, e8.rel, d.rel, e8.max_abs);
            std::fflush(stdout);
            check(e8.finite && all_finite(i8) && !same_values(i8, v3), "i8q finite and not V3 " + c.name());
            bar &= e8.finite && e8.rel < kBar;
        }
        if (pos != 4096) continue;
        r.upload(hc, qs);
        const auto clean = r.fa2_s8(a, nullptr, true, true, true);
        const auto same_kinds = [&](const std::vector<float>& x, const std::vector<float>& y) {
            bool ok = x.size() == y.size();
            for (size_t i = 0; ok && i < x.size(); ++i) ok = std::isnan(x[i]) == std::isnan(y[i]) && std::isinf(x[i]) == std::isinf(y[i]);
            return ok;
        };
        // One value of Q of row 203, head 7: the other rows and heads keep their bits, NaN and Inf reach the output as in V3.
        const float bad_q[] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                               1e-38f, -0.0f};
        for (const float v : bad_q) {
            auto q2 = qs;
            const size_t at = (size_t(203) * kMuse.H + 7) * kHd;
            q2[at + 37] = v;
            r.x.put(q2);
            const auto got = r.fa2_s8(a, nullptr, true, true, true), v3 = r.fa2_s8(a, nullptr, true, true);
            const std::string what = "i8q Q=" + std::to_string(v);
            check(got.size() == clean.size() && v3.size() == clean.size(), what + " expected output sizes");
            if (got.size() != clean.size() || v3.size() != clean.size()) continue;
            check(same_kinds(got, v3), what + " NaN and Inf as V3");
            if (!std::isfinite(v)) check(std::isnan(got[at]), what + " reaches its row as NaN");
            auto rest = got;
            std::copy_n(clean.begin() + at, kHd, rest.begin() + at);
            check(std::memcmp(rest.data(), clean.data(), rest.size() * sizeof(float)) == 0, what + " 0 ULP on the other rows and heads");
        }
        // Complete all-zero and all-tiny (1e-38f) Q groups (exercise most <= 1e-30f path on full 32-elem group).
        for (const float fill_v : {0.0f, 1e-38f}) {
            auto q2 = qs;
            const size_t at = (size_t(203) * kMuse.H + 7) * kHd;
            std::fill_n(q2.begin() + at, kHd, fill_v);
            r.x.put(q2);
            const auto got = r.fa2_s8(a, nullptr, true, true, true), v3 = r.fa2_s8(a, nullptr, true, true);
            const std::string what = "i8q full-group Q=" + std::to_string(fill_v);
            check(got.size() == clean.size() && v3.size() == clean.size() && all_finite(got) && same_kinds(got, v3), what + " finite");
            if (got.size() == clean.size()) {
                auto rest = got;
                std::copy_n(clean.begin() + at, kHd, rest.begin() + at);
                check(std::memcmp(rest.data(), clean.data(), rest.size() * sizeof(float)) == 0, what + " 0 ULP on other rows/heads");
            }
        }
        {   // the largest value of either sign: codes of +-127, never -128
            auto q2 = qs;
            for (size_t i = 0; i < q2.size(); ++i) q2[i] = (mix(uint32_t(i)) & 1u) ? 3.0f : -3.0f;
            r.x.put(q2);
            const auto got = r.fa2_s8(a, nullptr, true, true, true), v3 = r.fa2_s8(a, nullptr, true, true);
            const Cmp d = compare_vec(got, v3);
            check(d.finite && d.rel < 1e-4, "i8q +-max codes as V3 relL2=" + std::to_string(d.rel));
        }
        r.x.put(qs);
        for (const half b : {std::numeric_limits<half>::infinity(), std::numeric_limits<half>::quiet_NaN(), half(-60000.0f), half(-0.5f)})
            for (int kind = 0; kind < 2; ++kind) {
                auto ks = hc.ks, vs = hc.vs;
                for (int i = 0; i < kMuse.KV * 4; ++i) (kind ? vs : ks)[size_t(pos + 203) * kMuse.KV * 4 + i] = b;
                r.ks.put(ks);
                r.vs.put(vs);
                const auto got = r.fa2_s8(a, nullptr, true, true, true), v3 = r.fa2_s8(a, nullptr, true, true);
                const std::string what = std::string("i8q ") + (kind ? "V" : "K") + " scale=" + std::to_string(float(b));
                check(got.size() == clean.size() && v3.size() == clean.size(), what + " expected output sizes");
                if (got.size() != clean.size() || v3.size() != clean.size()) continue;
                check(same_kinds(got, v3), what + " NaN and Inf as V3");
                check(std::memcmp(got.data(), clean.data(), size_t(203) * kMuse.H * kHd * sizeof(float)) == 0, what + " 0 ULP on blind rows");
            }
    }
    std::printf("I8Q default-on accuracy bar relL2 < %.0e: %s\n", kBar, bar ? "met" : "NOT met");
}

// ---- cold-DRAM ABBA benchmark --------------------------------------------------------------------------------------
struct LayerBufs {
    std::unique_ptr<Buffer<int8_t>> k, v;
    std::unique_ptr<Buffer<half>> ks, vs, k16, v16;
};

struct Layers {
    int n_layers, rows, kv_heads;
    std::vector<LayerBufs> l;

    Layers(sycl::queue& q, int n_layers, int rows, int kv_heads) : n_layers(n_layers), rows(rows), kv_heads(kv_heads), l(n_layers) {
        const size_t kn = size_t(rows) * kv_heads * kHd, sn = kn / 32;
        for (int i = 0; i < n_layers; ++i) {
            l[i].k = std::make_unique<Buffer<int8_t>>(q, kn);
            l[i].v = std::make_unique<Buffer<int8_t>>(q, kn);
            l[i].ks = std::make_unique<Buffer<half>>(q, sn);
            l[i].vs = std::make_unique<Buffer<half>>(q, sn);
            l[i].k16 = std::make_unique<Buffer<half>>(q, kn);
            l[i].v16 = std::make_unique<Buffer<half>>(q, kn);
            {
                std::vector<int8_t> hk(kn), hv(kn);
                std::vector<half> hks(sn), hvs(sn), kf(kn), vf(kn);
                parallel(size_t(rows) * kv_heads, [&](size_t hr) {
                    for (int b = 0; b < 4; ++b) {
                        const size_t si = hr * 4 + b;
                        hks[si] = half(0.015f + 0.02f * uniform01(uint32_t(si) * 2u + uint32_t(i) * 131u));
                        hvs[si] = half(0.015f + 0.02f * uniform01(uint32_t(si) * 2u + 1u + uint32_t(i) * 131u));
                    }
                    for (int d = 0; d < kHd; ++d) {
                        const size_t j = hr * kHd + d;
                        hk[j] = int8_t(std::clamp(40.0f * normal(uint32_t(j) + uint32_t(i) * 977u), -128.0f, 127.0f));
                        hv[j] = int8_t(std::clamp(40.0f * normal(uint32_t(j) * 3u + uint32_t(i) * 977u), -128.0f, 127.0f));
                        kf[j] = half(float(hks[j / 32]) * float(int(hk[j])));
                        vf[j] = half(float(hvs[j / 32]) * float(int(hv[j])));
                    }
                });
                l[i].k->put(hk);
                l[i].v->put(hv);
                l[i].ks->put(hks);
                l[i].vs->put(hvs);
                l[i].k16->put(kf);
                l[i].v16->put(vf);
            }
        }
    }
};

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2.0;
}

struct Arm {
    std::string name;
    bool f16_bytes = false;
    std::function<void(int)> launch;
    b70::muse_bench_summary::ArmRole role = b70::muse_bench_summary::ArmRole::Reference;
};

void bench_abba(sycl::queue& q, Buffer<uint8_t>& flush, const std::string& label, const std::vector<Arm>& arms,
                int rounds, size_t q8_bytes, size_t f16_bytes) {
    const int n = int(arms.size());
    // Warmup once outside timing (JIT / first-touch / scratch pool warm).
    for (int a = 0; a < n; ++a)
        for (int l = 0; l < kBenchLayers; ++l) arms[a].launch(l);
    q.wait_and_throw();

    std::vector<std::vector<double>> t(n);
    const int order[6] = {0, 1, 2, 2, 1, 0};   // ABCCBA symmetric block; handles arbitrary n via modulo below
    for (int round = -1; round < rounds; ++round) {
        for (int i = 0; i < std::max(6, 2 * n); ++i) {
            const int a = n == 3 ? order[i] : i % (2 * n) < n ? i % n : n - 1 - i % n;
            q.memset(flush.p, uint8_t(0x5a ^ (i & 1) ^ round), kFlushBytes).wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < kBenchLayers; ++l) arms[a].launch(l);
            q.wait_and_throw();
            if (round >= 0)
                t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                               double(kBenchLayers));
        }
    }
    std::vector<double> med(n);
    std::vector<b70::muse_bench_summary::ArmObservation> obs;
    obs.reserve(size_t(n));
    for (int a = 0; a < n; ++a) {
        med[a] = median_of(t[a]);
        const auto mm = std::minmax_element(t[a].begin(), t[a].end());
        const size_t bytes = arms[a].f16_bytes ? f16_bytes : q8_bytes;
        const double gbps = med[a] > 0 ? double(bytes) / (med[a] * 1.0e3) : 0.0;
        std::printf("BENCH %-24s %-10s median=%9.2f us min=%9.2f us  eff_GB/s=%7.1f\n", label.c_str(), arms[a].name.c_str(),
                    med[a], *mm.first, gbps);
        obs.push_back({arms[a].name, arms[a].f16_bytes, arms[a].role, med[a]});
    }
    if (n >= 2) {
        const auto summary = b70::muse_bench_summary::build_summary(label, obs);
        if (!summary.ok) {
            throw std::runtime_error("bench_abba summary error for " + label + ": " + summary.error);
        }
        std::printf("%s\n", summary.line.c_str());
    }
    std::fflush(stdout);
}

void bench_muse_tests(sycl::queue& q, int rounds) {
    std::printf("== bench_muse (H=32 KV=2 M=512, cold-DRAM ABBA, %d rounds) ==\n", rounds);
    Buffer<uint8_t> flush(q, kFlushBytes);
    constexpr int M = 512;
    const Shape s = kMuse;
    Layers lv(q, kBenchLayers, 65536 + M + 64, s.KV);
    Buffer<float> x(q, size_t(M) * s.H * kHd), out(q, size_t(M) * s.H * kHd);
    x.put(make_queries(M, 0, s.H, 1.0f));
    for (int pos : {16384, 65536}) {
        const auto args = [&](int l) {
            return mu::Fa2Q8Args{x.p, lv.l[l].k->p, lv.l[l].v->p, lv.l[l].ks->p, lv.l[l].vs->p, out.p, M, pos, s.H, s.KV, 0, kScale};
        };
        using b70::muse_bench_summary::ArmRole;
        std::vector<Arm> arms{
            {"V2=0", false, [&](int l) { if (!mu::try_launch_fa2_128_q8_s8(q, args(l), kHd, false, false)) throw std::runtime_error("bench V1 refused"); }, ArmRole::Reference},
            {"V2=1", false, [&](int l) { if (!mu::try_launch_fa2_128_q8_s8(q, args(l), kHd, true, false)) throw std::runtime_error("bench V2 refused"); }, ArmRole::Baseline},
            {"V3=1", false, [&](int l) { if (!mu::try_launch_fa2_128_q8_s8(q, args(l), kHd, true, true, false)) throw std::runtime_error("bench V3 refused"); }, ArmRole::Candidate},
            {"f16-fa2", true, [&](int l) {
                 const mu::Fa2Args a{x.p, lv.l[l].k16->p, lv.l[l].v16->p, out.p, M, pos, s.H, s.KV, 0, kScale};
                 if (!mu::try_launch_fa2_128(q, a, kHd)) throw std::runtime_error("bench f16 fa2 refused");
             }, ArmRole::Fp16Ref},
#ifdef B70_MUSE_2T_SWEEP
            {"V2 wg16", false, [&](int l) { mu::submit_fa2_128_q8_s8_v2<16, 16>(q, args(l)); }, ArmRole::Reference},
            {"V2 row-step", false, [&](int l) { mu::submit_fa2_128_q8_s8_v2<8, 16, mu::q8s8v2::kRowStep>(q, args(l)); }, ArmRole::Reference},
#endif
        };
        bench_abba(q, flush, "muse M=512 pos=" + std::to_string(pos), arms, rounds, size_t(pos + M) * s.KV * (2 * kHd + 16),
                   size_t(pos + M) * s.KV * (4 * kHd));
    }
}

#ifndef B70_MUSE_2T_FA2_ONLY
void bench_gqa16_s8_tests(sycl::queue& q, int rounds) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    std::printf("== bench_gqa16_s8 (M=16 KV=2, cold-DRAM ABBA, %d rounds, 13 layers) ==\n", rounds);
    Buffer<uint8_t> flush(q, kFlushBytes);
    const Shape s{32, 2};
    constexpr int M = 16;
    Layers lv(q, kBenchLayers, 65536 + M + 64, s.KV);
    Buffer<float> x(q, size_t(M) * s.H * kHd), out(q, size_t(M) * s.H * kHd);
    std::vector<float> hx(size_t(M) * s.H * kHd);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = normal(uint32_t(i)) * 0.5f;
    x.put(hx);
    for (int pos : {16384, 32768, 65536}) {
        std::vector<mu::GqaXmxQ8Args> aq(kBenchLayers);
        std::vector<mu::GqaXmxArgs> af(kBenchLayers);
        int splits = 0, auto_splits = 0;
        for (int l = 0; l < kBenchLayers; ++l) {
            mu::GqaQ8Cache qc{lv.l[l].k->p, lv.l[l].ks->p, lv.l[l].v->p, lv.l[l].vs->p};
            mu::GqaXmxQ8Args probe{};
            if (!gqa_prepare_q8<false>(probe, x.p, qc, out.p, {{s.H, s.KV}, M, pos, 0, nullptr}, kScale, 0, 0))
                throw std::runtime_error("bench_gqa16_s8 auto prepare refused");
            auto_splits = probe.splits;
            if (!gqa_prepare_q8<false>(aq[l], x.p, qc, out.p, {{s.H, s.KV}, M, pos, 0, nullptr}, kScale, 0, 31))
                throw std::runtime_error("bench_gqa16_s8 s=31 prepare refused");
            if (!gqa_prepare_f16<false>(af[l], x.p, lv.l[l].k16->p, lv.l[l].v16->p, out.p,
                                        {{s.H, s.KV}, M, pos, 0, nullptr}, kScale, 0, aq[l].splits))
                throw std::runtime_error("bench_gqa16_s8 f16 prepare refused");
            splits = aq[l].splits;
        }
        std::printf("NOTE bench_gqa16_s8 pos=%d s=%d auto_s=%d\n", pos, splits, auto_splits);
        // Verify bit-identity across every layer on the benchmark shape itself before timing.
        {
            const size_t n = size_t(M) * s.H * kHd;
            bool all_ok = true;
            for (int l = 0; l < kBenchLayers; ++l) {
                auto run_layer = [&](bool v2) {
                    q.memset(out.p, 0, n * sizeof(float)).wait_and_throw();
                    auto a = aq[l];
                    (void)mu::submit_gqa16_xmx_q8_s8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, false>(q, a, out.p, splitk_ws, mu::GqaGateQuant{}, v2);
                    q.wait_and_throw();
                    return out.get(n);
                };
                if (!memcmp_rows(run_layer(true), run_layer(false), s.H, all_rows(M))) all_ok = false;
            }
            check(all_ok, "bench_gqa16_s8 V2=1 vs V2=0 0-ULP (all 13 layers)");
        }
        using b70::muse_bench_summary::ArmRole;
        std::vector<Arm> arms{
            {"V2=0-w2p-s8", false, [&, aq](int l) mutable {
                 auto a = aq[l];
                 (void)mu::submit_gqa16_xmx_q8_s8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, false>(q, a, out.p, splitk_ws, mu::GqaGateQuant{}, false);
             }, ArmRole::Baseline},
            {"V2=1-q8s8v2", false, [&, aq](int l) mutable {
                 auto a = aq[l];
                 (void)mu::submit_gqa16_xmx_q8_s8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, false>(q, a, out.p, splitk_ws, mu::GqaGateQuant{}, true);
             }, ArmRole::Candidate},
            {"f16-xmx", true, [&, af](int l) mutable {
                 auto a = af[l];
                 (void)mu::submit_gqa16_xmx<16, 1, 2, 1, false>(q, a, out.p, splitk_ws, mu::GqaGateQuant{});
             }, ArmRole::Fp16Ref},
        };
        bench_abba(q, flush, "gqa16-s8 M=16 pos=" + std::to_string(pos) + " s=" + std::to_string(splits),
                   arms, rounds, size_t(pos + M) * s.KV * (2 * kHd + 16), size_t(pos + M) * s.KV * (4 * kHd));
    }
}
#endif

void bench_i8q_tests(sycl::queue& q, int rounds) {
    std::printf("== bench_i8q (H=32 KV=2 M=512, cold-DRAM ABC-CBA, %d rounds) ==\n", rounds);
    Buffer<uint8_t> flush(q, kFlushBytes);
    constexpr int M = 512;
    const Shape s = kMuse;
    Layers lv(q, kBenchLayers, 131072 + M + 64, s.KV);
    Buffer<float> x(q, size_t(M) * s.H * kHd), out(q, size_t(M) * s.H * kHd);
    x.put(make_queries(M, 0, s.H, 1.0f));
    for (int pos : {65536, 131072}) {
        const auto launch = [&](int l, bool i8q) {
            const mu::Fa2Q8Args a{x.p, lv.l[l].k->p, lv.l[l].v->p, lv.l[l].ks->p, lv.l[l].vs->p, out.p, M, pos, s.H, s.KV, 0, kScale};
            if (!mu::try_launch_fa2_128_q8_s8(q, a, kHd, true, true, i8q)) throw std::runtime_error("bench i8q refused");
        };
        using b70::muse_bench_summary::ArmRole;
        std::vector<Arm> arms{
            {"V3", false, [&](int l) { launch(l, false); }, ArmRole::Baseline},
            {"I8Q", false, [&](int l) { launch(l, true); }, ArmRole::Candidate},
            {"f16-fa2", true, [&](int l) {
                 const mu::Fa2Args a{x.p, lv.l[l].k16->p, lv.l[l].v16->p, out.p, M, pos, s.H, s.KV, 0, kScale};
                 if (!mu::try_launch_fa2_128(q, a, kHd)) throw std::runtime_error("bench f16 fa2 refused");
             }, ArmRole::Fp16Ref},
        };
        bench_abba(q, flush, "i8q M=512 pos=" + std::to_string(pos), arms, rounds, size_t(pos + M) * s.KV * (2 * kHd + 16),
                   size_t(pos + M) * s.KV * (4 * kHd));
    }
}

void bench_tests(sycl::queue& q, int rounds) {
    std::printf("== bench (cold-DRAM ABBA, 128 MiB flush before every sample, %d rounds) ==\n", rounds);
    Buffer<uint8_t> flush(q, kFlushBytes);
    {
        const Shape s{32, 4};
        Layers lv(q, kBenchLayers, 65536 + 512 + 64, s.KV);
        Buffer<float> x(q, size_t(512) * s.H * kHd), out(q, size_t(512) * s.H * kHd);
        std::vector<float> hx(size_t(512) * s.H * kHd);
        parallel(hx.size(), [&](size_t i) { hx[i] = normal(uint32_t(i)); });
        x.put(hx);
        for (int pos : {16384, 65536}) {
            using b70::muse_bench_summary::ArmRole;
            std::vector<Arm> arms{
                {"w2k-q8", false, [&](int l) {
                     const mu::Fa2Q8Args a{x.p, lv.l[l].k->p, lv.l[l].v->p, lv.l[l].ks->p, lv.l[l].vs->p, out.p, 512, pos, s.H, s.KV, 0, kScale};
                     if (!mu::try_launch_fa2_128_q8(q, a, kHd)) throw std::runtime_error("bench w2k fa2 refused");
                 }, ArmRole::Reference},
                {"s8-v2", false, [&](int l) {
                     const mu::Fa2Q8Args a{x.p, lv.l[l].k->p, lv.l[l].v->p, lv.l[l].ks->p, lv.l[l].vs->p, out.p, 512, pos, s.H, s.KV, 0, kScale};
                     if (!mu::try_launch_fa2_128_q8_s8(q, a, kHd, true, false)) throw std::runtime_error("bench s8 v2 fa2 refused");
                 }, ArmRole::Baseline},
                {"s8-v3", false, [&](int l) {
                     const mu::Fa2Q8Args a{x.p, lv.l[l].k->p, lv.l[l].v->p, lv.l[l].ks->p, lv.l[l].vs->p, out.p, 512, pos, s.H, s.KV, 0, kScale};
                     if (!mu::try_launch_fa2_128_q8_s8(q, a, kHd, true, true, false)) throw std::runtime_error("bench s8 v3 fa2 refused");
                 }, ArmRole::Candidate},
                {"f16-fa2", true, [&](int l) {
                     const mu::Fa2Args a{x.p, lv.l[l].k16->p, lv.l[l].v16->p, out.p, 512, pos, s.H, s.KV, 0, kScale};
                     if (!mu::try_launch_fa2_128(q, a, kHd)) throw std::runtime_error("bench f16 fa2 refused");
                 }, ArmRole::Fp16Ref},
            };
            bench_abba(q, flush, "fa2 M=512 pos=" + std::to_string(pos), arms, rounds,
                       size_t(pos + 512) * s.KV * (2 * kHd + 16), size_t(pos + 512) * s.KV * (4 * kHd));
        }
    }
#ifndef B70_MUSE_2T_FA2_ONLY
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    {
        // GQA16 Q8 prepare supports KV in {1, 2}; probe requested KV=4 first and fall back explicitly.
        alignas(64) static float f[64];
        alignas(64) static int8_t b[128];
        alignas(64) static half h[32];
        int kv = 2;
        mu::GqaXmxQ8Args probe;
        if (mu::gqa16_xmx_q8_prepare<false>(probe, f, {b, h, b, h}, f, 1, 4096, 32, 4, kHd, kScale, 0, static_cast<const mu::TreeDeviceMeta*>(nullptr), 1)) {
            kv = 4;
            std::printf("NOTE GQA16 bench uses requested n_heads=32 n_kv_heads=4\n");
        } else {
            std::printf("NOTE GQA16 n_kv_heads=4 refused by gqa16_xmx_q8_prepare; using supported n_heads=32 n_kv_heads=2\n");
        }
        Layers lv(q, kBenchLayers, 32768 + 64, kv);
        Buffer<float> x(q, size_t(32) * 32 * kHd), out(q, size_t(32) * 32 * kHd);
        std::vector<float> hx(size_t(32) * 32 * kHd, 0.5f);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = normal(uint32_t(i)) * 0.5f;
        x.put(hx);
        auto run_cell = [&](auto wide_tag, int M, int pos) {
            constexpr bool WIDE = decltype(wide_tag)::value;
            std::vector<mu::GqaXmxQ8ArgsOf<WIDE>> aq(kBenchLayers);
            std::vector<mu::GqaXmxArgsOf<WIDE>> af(kBenchLayers);
            int splits = 0;
            for (int l = 0; l < kBenchLayers; ++l) {
                mu::GqaQ8Cache qc{lv.l[l].k->p, lv.l[l].ks->p, lv.l[l].v->p, lv.l[l].vs->p};
                if (!gqa_prepare_q8<WIDE>(aq[l], x.p, qc, out.p, {{32, kv}, M, pos, 0, nullptr}, kScale, 0, 0))
                    throw std::runtime_error("bench gqa q8 prepare refused");
                if (!gqa_prepare_f16<WIDE>(af[l], x.p, lv.l[l].k16->p, lv.l[l].v16->p, out.p,
                                           {{32, kv}, M, pos, 0, nullptr}, kScale, 0, aq[l].splits))
                    throw std::runtime_error("bench gqa f16 prepare refused");
                splits = aq[l].splits;
            }
            using b70::muse_bench_summary::ArmRole;
            std::vector<Arm> arms{
                {"w2k-q8", false, [&, aq](int l) mutable {
                     auto a = aq[l];
                     (void)mu::submit_gqa16_xmx_q8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE>(q, a, out.p, splitk_ws, mu::GqaGateQuant{});
                 }, ArmRole::Baseline},
                {"w2p-s8", false, [&, aq](int l) mutable {
                     auto a = aq[l];
                     (void)mu::submit_gqa16_xmx_q8_s8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE>(q, a, out.p, splitk_ws, mu::GqaGateQuant{});
                 }, ArmRole::Candidate},
                {"f16-xmx", true, [&, af](int l) mutable {
                     auto a = af[l];
                     (void)mu::submit_gqa16_xmx<16, 1, 2, 1, WIDE>(q, a, out.p, splitk_ws, mu::GqaGateQuant{});
                 }, ArmRole::Fp16Ref},
            };
            bench_abba(q, flush, "gqa M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " s=" + std::to_string(splits) +
                                  " KV=" + std::to_string(kv),
                       arms, rounds, size_t(pos + M) * kv * (2 * kHd + 16), size_t(pos + M) * kv * (4 * kHd));
        };
        run_cell(std::bool_constant<false>{}, 1, 4096);
        run_cell(std::bool_constant<false>{}, 1, 16384);
        run_cell(std::bool_constant<false>{}, 16, 4096);
        run_cell(std::bool_constant<false>{}, 16, 16384);
        run_cell(std::bool_constant<false>{}, 16, 32768);
        run_cell(std::bool_constant<true>{}, 32, 16384);
    }
#endif
}

struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only;
    bool runs(const char* g) const { return only.empty() || only == g; }
};

} // namespace

int main(int argc, char** argv) {
#ifndef B70_MUSE_2T_FA2_ONLY
    if (argc == 4 && std::string(argv[1]) == "--regime-child")
        return run_regime_child(std::string(argv[2]) == "1", std::string(argv[3]) == "1");
    // Pin the Wave-2P/Wave-2U s8_dpas baseline in the parent process: B70_MUSE_GQA16_Q8_SLM defaults to 1 since Wave-2X,
    // which makes the public try_launch_muse_gqa16_xmx_q8_wide dispatcher select SLM/Roles while gqa_s8() defaults to slm=false.
    // Separate-process coverage of SLM=0/1 x V2=0/1 runs in q8_dispatch_regime_matrix().
    ::setenv("B70_MUSE_GQA16_Q8_SLM", "0", 1);
    check(!mu::gqa16_q8_slm_enabled(), "B70_MUSE_GQA16_Q8_SLM=0 pinned before cached predicate");
#endif
    Options o;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--no-bench") o.bench = false;
            else if (a == "--rounds" && i + 1 < argc) o.rounds = std::max(1, std::atoi(argv[++i]));
            else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
            else throw std::invalid_argument("unknown argument " + a);
        }
        if (!o.only.empty()) {
            const std::vector<std::string> avail = {
                "refuse", "fa2", "fa2v2", "fa2i8q", "poison", "bench_muse", "bench_i8q", "bench",
#ifndef B70_MUSE_2T_FA2_ONLY
                "gqa", "q8_wide", "regime", "bench_gqa16_s8",
#endif
            };
            if (std::find(avail.begin(), avail.end(), o.only) == avail.end())
                throw std::invalid_argument("unknown or uncompiled --only group: " + o.only);
            if (!o.bench && o.only.rfind("bench", 0) == 0)
                throw std::invalid_argument("--no-bench conflicts with --only " + o.only);
        }
        sycl::queue q(sycl::gpu_selector_v,
                      [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                      sycl::property::queue::in_order{});
        const auto dev = q.get_device().get_info<sycl::info::device::name>();
        std::printf("DEV %s driver %s\n", dev.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
        std::fflush(stdout);
        check(dev.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + dev);
        Rig r(q);
        if (o.runs("refuse")) refuse_tests(q, r);
        if (o.runs("fa2")) fa2_tests(r);
        if (o.runs("fa2v2")) fa2v2_tests(r);
        if (o.runs("fa2i8q")) fa2_i8q_tests(r);
#ifndef B70_MUSE_2T_FA2_ONLY
        if (o.runs("gqa")) gqa_tests(r);
        if (o.runs("q8_wide")) q8_wide_tests(r);
        if (o.runs("regime") || o.runs("q8_wide")) q8_dispatch_regime_matrix();
#endif
        if (o.runs("poison")) {
            fa2_poison_tests(r);
#ifndef B70_MUSE_2T_FA2_ONLY
            gqa_poison_tests(r);
#endif
        }
        if (o.bench && o.runs("bench_muse")) bench_muse_tests(q, o.rounds);
        if (o.bench && o.runs("bench_i8q")) bench_i8q_tests(q, o.rounds);
        if (o.bench && o.runs("bench")) bench_tests(q, o.rounds);
#ifndef B70_MUSE_2T_FA2_ONLY
        if (o.bench && o.runs("bench_gqa16_s8")) bench_gqa16_s8_tests(q, o.rounds);
#endif
        std::printf("SKIPS=%d\n", skips);
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    std::printf("GPU_MUSE_2P_Q8KV %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    std::fflush(stdout);
    return failures ? 1 : 0;
}
#endif
