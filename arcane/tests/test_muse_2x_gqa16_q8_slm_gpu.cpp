// Wave-2Y Track A: T_WG-cooperative H_WG=16 Q8_0 -> FP16 SLM GQA16 decode, decoupled from the Muse graph.
// Only muse_glimmer_gqa16_decode.hpp is included. The orchestrator supplies the AOT/device build and Card-0 run.
//   --verify          Wave-2X/2Y FP32-reference accuracy, masks, poison, split merge, and public dispatch (default)
//   --bench           cold-DRAM ABC-CBA: Wave-2U V2, Wave-2X SLM, Wave-2Y T_WG SLM, 128 MiB flush
//   --rounds N        measured ABC-CBA rounds per position (default 3)
// Last line: GPU_MUSE_2X_GQA_SLM PASS checks=N failures=0, or FAIL with a nonzero exit.
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_gqa16_decode.hpp"

#include <cstdio>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::printf("GPU_MUSE_2X_GQA_SLM SKIPPED (B70_XE_LPG or B70_SHARED_HOST_ONLY)\n");
    return 0;
}
#else

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mu = b70::muse;
using half = sycl::half;

namespace {
constexpr int kHd = 128, kHeads = 32, kKvHeads = 2;
constexpr float kScale = 0.08838834764831845f;
constexpr double kRelCap = 2.0e-3;
constexpr size_t kFlushBytes = size_t(128) << 20;
constexpr int kBenchLayers = 13;
uint64_t checks = 0, failures = 0;

enum KernelMode { kV2 = 0, kS8, kSlmW2X, kSlmT1, kSlmT2, kSlmT4 };
const char* mode_name(int mode) {
    switch (mode) {
    case kV2: return "V2";
    case kS8: return "S8";
    case kSlmW2X: return "W2X";
    case kSlmT1: return "T1";
    case kSlmT2: return "T2";
    case kSlmT4: return "T4";
    default: return "unknown";
    }
}
int public_mode(int M) {
    if (!mu::gqa16_q8_s8_v2_enabled()) return kS8;
    if (!mu::gqa16_q8_slm_enabled()) return kV2;
    if (!mu::gqa16_q8_slm_twg_enabled()) return kSlmW2X;
    return M <= 8 ? kSlmT1 : kSlmT2;
}

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 80) std::printf("FAIL %s\n", what.c_str());
}

template <class F>
void parallel(size_t n, F f) {
    if (!n) return;
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) pool.emplace_back([=] { for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) f(i); });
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

mu::df2::DdTreePlan make_tree(int m) {
    mu::df2::DdTreePlan p;
    p.n = m;
    for (int i = 0; i < m; ++i) {
        int parent = -1;
        if (i) parent = i == 1 ? 0 : (i & 1 ? i - 2 : i - 1); // DFS comb: parent is visible from the previous node
        if (m > 28 && i >= 28) parent = 0;
        p.parent[i] = int8_t(parent);
    }
    mu::df2::finalize_tree_plan(p);
    return p;
}

struct Case {
    int M, pos, swa;
    const mu::df2::DdTreePlan* plan = nullptr;
    int depth(int m) const { return plan ? plan->depth[m] : m; }
    std::string name() const {
        return "M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " swa=" + std::to_string(swa) +
               (plan ? " tree" : " causal");
    }
};

struct HostCache {
    std::vector<int8_t> k, v;
    std::vector<half> ks, vs;
};

HostCache make_cache(int rows, uint32_t seed) {
    HostCache h;
    const size_t n = size_t(rows) * kKvHeads * kHd;
    h.k.resize(n);
    h.v.resize(n);
    h.ks.resize(n / 32);
    h.vs.resize(n / 32);
    parallel(size_t(rows) * kKvHeads, [&](size_t row) {
        for (int d = 0; d < kHd; ++d) {
            const size_t i = row * kHd + d;
            h.k[i] = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 3u + seed), -128.0f, 127.0f));
            h.v[i] = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 3u + seed + 1u), -128.0f, 127.0f));
        }
        for (int b = 0; b < 4; ++b) {
            const size_t i = row * 4 + b;
            h.ks[i] = half(0.015f + 0.02f * uniform01(uint32_t(i) * 2u + seed));
            h.vs[i] = half(0.015f + 0.02f * uniform01(uint32_t(i) * 2u + seed + 1u));
        }
    });
    return h;
}

std::vector<float> make_queries(int M, int pos, uint32_t seed) {
    std::vector<float> q(size_t(M) * kHeads * kHd);
    parallel(q.size(), [&](size_t i) { q[i] = 0.5f * normal(uint32_t(i) + uint32_t(pos) * 977u + seed); });
    return q;
}

uint32_t tail_bits(const mu::GqaXmxQ8Args& a, int m) {
    const uint64_t w[4] = {a.see0, a.see1, a.see2, a.see3};
    return uint32_t((w[m >> 2] >> ((m & 3) * 16)) & 0xffffu);
}
uint32_t tail_bits(const mu::GqaXmxQ8WideArgs& a, int m) {
    if (m < 16) {
        const uint64_t w[4] = {a.see0, a.see1, a.see2, a.see3};
        return uint32_t((w[m >> 2] >> ((m & 3) * 16)) & 0xffffu);
    }
    const uint64_t w[8] = {a.wsee0, a.wsee1, a.wsee2, a.wsee3, a.wsee4, a.wsee5, a.wsee6, a.wsee7};
    const int k = m - 16;
    return uint32_t((w[k >> 1] >> ((k & 1) * 32)) & 0xffffffffu);
}

template <bool WIDE>
std::vector<int> visible(const Case& c, const mu::GqaXmxQ8ArgsOf<WIDE>& a, int m) {
    std::vector<int> v;
    for (int t = std::max(0, c.depth(m) + a.window); t < c.pos; ++t) v.push_back(t);
    const uint32_t bits = tail_bits(a, m);
    for (int j = 0; j < c.M; ++j)
        if ((bits >> j) & 1u) v.push_back(c.pos + j);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

float dequant_ref(int8_t x, half scale) {
    const float s = float(scale);
    const uint16_t bits = sycl::bit_cast<uint16_t>(scale);
    if ((bits & 0x7fffu) >= 0x6000u) return s * float(int(x));
    return float(half(half(float(int(x))) * scale));
}

std::vector<float> reference_rows(const Case& c, const std::vector<float>& q, const HostCache& h,
                                  const std::vector<std::vector<int>>& vis, const std::vector<int>& rows) {
    std::vector<float> out(c.M * kHeads * kHd, 0.0f);
    parallel(rows.size() * kHeads, [&](size_t job) {
        const int m = rows[job / kHeads], head = int(job % kHeads), kvh = head / 16;
        const auto& keys = vis[m];
        const float* x = q.data() + (size_t(m) * kHeads + head) * kHd;
        float* o = out.data() + (size_t(m) * kHeads + head) * kHd;
        std::vector<float> scores(keys.size());
        float top = -std::numeric_limits<float>::infinity();
        for (size_t t = 0; t < keys.size(); ++t) {
            const size_t row = size_t(keys[t]) * kKvHeads + kvh;
            float dot = 0.0f;
            for (int d = 0; d < kHd; ++d) dot += x[d] * dequant_ref(h.k[row * kHd + d], h.ks[row * 4 + d / 32]);
            top = std::max(top, scores[t] = dot * kScale);
        }
        if (keys.empty() || !std::isfinite(top)) {
            std::fill(o, o + kHd, std::numeric_limits<float>::quiet_NaN());
            return;
        }
        float sum = 0.0f;
        for (size_t t = 0; t < keys.size(); ++t) {
            const float w = std::exp(scores[t] - top);
            const size_t row = size_t(keys[t]) * kKvHeads + kvh;
            sum += w;
            for (int d = 0; d < kHd; ++d) o[d] += w * dequant_ref(h.v[row * kHd + d], h.vs[row * 4 + d / 32]);
        }
        for (int d = 0; d < kHd; ++d) o[d] = sum > 0.0f ? o[d] / sum : std::numeric_limits<float>::quiet_NaN();
    });
    return out;
}

struct Cmp {
    double rel = std::numeric_limits<double>::infinity(), max_abs = std::numeric_limits<double>::infinity();
    bool finite = false;
};
Cmp compare_rows(const std::vector<float>& got, const std::vector<float>& want, const std::vector<int>& rows) {
    if (got.size() != want.size() || got.empty()) return {};
    double num = 0.0, den = 0.0, top = 0.0;
    for (int m : rows)
        for (int i = 0; i < kHeads * kHd; ++i) {
            const size_t at = size_t(m) * kHeads * kHd + i;
            if (!std::isfinite(got[at]) || !std::isfinite(want[at])) return {};
            const double e = std::abs(double(got[at]) - double(want[at]));
            num += e * e;
            den += double(want[at]) * double(want[at]);
            top = std::max(top, e);
        }
    return {den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? std::numeric_limits<double>::infinity() : 0.0), top, true};
}

std::vector<int> reference_row_subset(int M, int longest) {
    std::vector<int> rows;
    if (M <= 8 || longest <= 512) {
        rows.resize(M);
        std::iota(rows.begin(), rows.end(), 0);
        return rows;
    }
    for (int m : {0, 1, M / 3, M / 2, (2 * M) / 3, M - 2, M - 1})
        if (m >= 0 && m < M) rows.push_back(m);
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

bool same_rows(const std::vector<float>& a, const std::vector<float>& b, const std::vector<int>& rows) {
    if (a.size() != b.size() || a.empty()) return false;
    for (int m : rows)
        if (std::memcmp(a.data() + size_t(m) * kHeads * kHd, b.data() + size_t(m) * kHeads * kHd,
                        size_t(kHeads) * kHd * sizeof(float)) != 0)
            return false;
    return true;
}
bool all_finite(const std::vector<float>& v) {
    return !v.empty() && std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}
bool all_nan_rows(const std::vector<float>& v, const std::vector<int>& rows) {
    if (v.empty()) return false;
    for (int m : rows)
        for (int i = 0; i < kHeads * kHd; ++i)
            if (!std::isnan(v[size_t(m) * kHeads * kHd + i])) return false;
    return true;
}

template <bool WIDE, int T_WG>
void launch_twg(sycl::queue& q, const mu::GqaXmxQ8ArgsOf<WIDE>& a) {
    const size_t tiles = (size_t(a.M) + mu::kXmxRows - 1) / mu::kXmxRows;
    const sycl::nd_range<3> range({((tiles + T_WG - 1) / T_WG) * T_WG, size_t(a.splits), size_t(a.n_heads)},
                                  {size_t(T_WG), 1, 16});
    q.parallel_for(range, mu::EsimdGqa16SplitKQ8Slm<16, 128, 2, WIDE, T_WG>{a});
}

template <bool WIDE>
void launch_direct(sycl::queue& q, const mu::GqaXmxQ8ArgsOf<WIDE>& a, float* out, int mode) {
    auto b = a;
    b.out = out;
    b.ms = nullptr;
    if (a.splits > 1) {
        const size_t parts = size_t(a.M) * a.n_heads * size_t(a.splits);
        b.out = b70::detail::gqa_splitk_scratch_pool().acquire(q, parts * mu::kGqa16RowSplitFloats);
        b.ms = b.out + parts * 128;
    }
    const sycl::nd_range<3> range({(size_t(a.M) + mu::kXmxRows - 1) / mu::kXmxRows, size_t(a.splits), size_t(a.n_heads)},
                                  {1, 1, 16});
    switch (mode) {
    case kS8:
        q.parallel_for(range, mu::EsimdGqa16SplitKQ8S8<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE>{b});
        break;
    case kV2:
        q.parallel_for(range, mu::EsimdGqa16SplitKQ8S8V2<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE, 16>{b});
        break;
    case kSlmW2X:
        q.parallel_for(range, mu::EsimdGqa16SplitKQ8Slm<16, mu::kGqa16Q8Grf, mu::kGqa16Q8Ahead, WIDE>{b});
        break;
    case kSlmT1: launch_twg<WIDE, 1>(q, b); break;
    case kSlmT2: launch_twg<WIDE, 2>(q, b); break;
    case kSlmT4: launch_twg<WIDE, 4>(q, b); break;
    default: throw std::invalid_argument("unknown kernel mode");
    }
    if (a.splits > 1)
        q.parallel_for(sycl::nd_range<1>(size_t(a.M) * a.n_heads * 16, b70::detail::kGqaSplitkNsg * 16),
                       b70::detail::GqaSplitKMergeKernel<128>{b.out, b.ms, out, a.n_heads, a.splits});
}

struct Rig {
    static constexpr int kRowsCap = 131072 + 32;
    static constexpr size_t kOutFloats = size_t(32) * kHeads * kHd;
    static constexpr size_t kGuardFloats = 1024;
    sycl::queue& q;
    Buffer<int8_t> k, v;
    Buffer<half> ks, vs;
    Buffer<float> x, out;
    explicit Rig(sycl::queue& q)
        : q(q), k(q, size_t(kRowsCap) * kKvHeads * kHd), v(q, k.n), ks(q, k.n / 32), vs(q, k.n / 32),
          x(q, kOutFloats), out(q, kOutFloats + kGuardFloats) {}
    mu::GqaQ8Cache cache() const { return {k.p, ks.p, v.p, vs.p}; }
    void upload(const HostCache& h, const std::vector<float>& qv) {
        k.put(h.k);
        v.put(h.v);
        ks.put(h.ks);
        vs.put(h.vs);
        x.put(qv);
    }
    std::vector<float> finish(size_t nfloats) {
        q.wait_and_throw();
        auto all = out.get(out.n);
        const auto* guard = reinterpret_cast<const uint8_t*>(all.data() + nfloats);
        for (size_t i = 0; i < (out.n - nfloats) * sizeof(float); ++i)
            if (guard[i] != 0x5a) {
                check(false, "kernel wrote past output");
                return {};
            }
        all.resize(nfloats);
        return all;
    }
    template <bool WIDE>
    std::vector<float> run(const mu::GqaXmxQ8ArgsOf<WIDE>& a, int mode) {
        q.memset(out.p, 0x5a, out.n * sizeof(float)).wait_and_throw();
        launch_direct<WIDE>(q, a, out.p, mode);
        return finish(size_t(a.M) * a.n_heads * kHd);
    }
};

template <bool WIDE>
bool prepare(Rig& r, mu::GqaXmxQ8ArgsOf<WIDE>& a, const Case& c, int splits) {
    if constexpr (!WIDE) {
        const auto meta = c.plan ? mu::tree_device_meta(*c.plan) : mu::TreeDeviceMeta{};
        return mu::gqa16_xmx_q8_prepare<false>(a, r.x.p, r.cache(), r.out.p, c.M, c.pos, kHeads, kKvHeads, kHd,
                                               kScale, c.swa, c.plan ? &meta : nullptr, splits);
    } else {
        const auto meta = c.plan ? mu::tree_wide_meta(*c.plan) : mu::TreeWideMeta{};
        return mu::gqa16_xmx_q8_prepare<true>(a, r.x.p, r.cache(), r.out.p, c.M, c.pos, kHeads, kKvHeads, kHd,
                                              kScale, c.swa, c.plan ? &meta : nullptr, splits);
    }
}

template <bool WIDE>
void accuracy_case(Rig& r, const Case& c, uint32_t seed) {
    const HostCache h = make_cache(c.pos + c.M + 64, seed);
    const auto q = make_queries(c.M, c.pos, seed + 11u);
    r.upload(h, q);
    for (int splits : {1, 4}) {
        mu::GqaXmxQ8ArgsOf<WIDE> a{};
        if (!prepare<WIDE>(r, a, c, splits)) {
            if (splits == 1) check(false, "accuracy prepare refused " + c.name());
            else std::printf("SKIPPED %-34s s=%d (insufficient tiles)\n", c.name().c_str(), splits);
            continue;
        }
        std::vector<std::vector<int>> vis(c.M);
        int longest = 0;
        for (int m = 0; m < c.M; ++m) {
            vis[m] = visible<WIDE>(c, a, m);
            longest = std::max(longest, int(vis[m].size()));
        }
        const auto rows = reference_row_subset(c.M, longest);
        const auto want = reference_rows(c, q, h, vis, rows);
        const auto old = r.run<WIDE>(a, kV2);
        const Cmp oe = compare_rows(old, want, rows);
        const std::string at = c.name() + " splits=" + std::to_string(a.splits);
        check(oe.finite && oe.rel <= 5e-3, "V2 control accuracy " + at + " relL2=" + std::to_string(oe.rel));
        std::vector<int> all_rows(c.M);
        std::iota(all_rows.begin(), all_rows.end(), 0);
        std::vector<float> w2x_out;
        for (int mode : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4}) {
            const auto got = r.run<WIDE>(a, mode);
            const Cmp e = compare_rows(got, want, rows);
            const std::string label = std::string(mode_name(mode)) + " accuracy " + at;
            check(e.finite && e.rel <= kRelCap, label + " relL2=" + std::to_string(e.rel));
            if (mode == kSlmW2X) w2x_out = got;
            else check(same_rows(got, w2x_out, all_rows), std::string(mode_name(mode)) + " 0-ULP vs W2X " + at);
            std::printf("VERIFY %-34s s=%d mode=%s rel=%.4e V2_rel=%.4e max_abs=%.4e rows=%zu/%d\n",
                        c.name().c_str(), a.splits, mode_name(mode), e.rel, oe.rel, e.max_abs, rows.size(), c.M);
        }
    }
}

template <bool WIDE>
void poison_case(Rig& r, const Case& c, int splits) {
    const HostCache clean_h = make_cache(c.pos + c.M + 64, 991u + c.M + splits);
    const auto qv = make_queries(c.M, c.pos, 1211u + c.M);
    mu::GqaXmxQ8ArgsOf<WIDE> a{};
    r.upload(clean_h, qv);
    if (!prepare<WIDE>(r, a, c, splits)) {
        check(false, "poison prepare " + c.name());
        return;
    }
    std::vector<std::vector<int>> vis(c.M);
    for (int m = 0; m < c.M; ++m) vis[m] = visible<WIDE>(c, a, m);
    const std::vector<std::vector<int>> sets{{c.pos}, {c.pos + c.M - 1}, {c.pos + c.M + 7}};
    const half patterns[] = {std::numeric_limits<half>::quiet_NaN(), std::numeric_limits<half>::infinity(),
                             -std::numeric_limits<half>::infinity(), half(60000.0f), half(-0.5f)};
    const char* names[] = {"NaN", "+Inf", "-Inf", "60000", "negative"};
    for (int mode : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4}) {
        r.upload(clean_h, qv);
        const auto clean = r.run<WIDE>(a, mode);
        check(all_finite(clean), std::string("poison clean finite ") + mode_name(mode) + " " + c.name());
        for (size_t si = 0; si < sets.size(); ++si) {
            std::vector<int> victims, blind;
            for (int m = 0; m < c.M; ++m) {
                const bool sees = std::binary_search(vis[m].begin(), vis[m].end(), sets[si][0]);
                (sees ? victims : blind).push_back(m);
            }
            for (int pi = 0; pi < 5; ++pi) {
                HostCache h = clean_h;
                for (int kh = 0; kh < kKvHeads; ++kh) {
                    const size_t row = size_t(sets[si][0]) * kKvHeads + kh;
                    for (int b = 0; b < 4; ++b) h.ks[row * 4 + b] = h.vs[row * 4 + b] = patterns[pi];
                    for (int d = 0; d < kHd; ++d) {
                        h.k[row * kHd + d] = int8_t(d & 1 ? -128 : 127);
                        h.v[row * kHd + d] = int8_t(d & 1 ? 127 : -128);
                    }
                }
                r.upload(h, qv);
                const auto got = r.run<WIDE>(a, mode);
                const std::string at = std::string(mode_name(mode)) + " " + c.name() + " s=" + std::to_string(a.splits) +
                                       " set=" + std::to_string(si) + " poison=" + names[pi];
                if (!blind.empty()) check(same_rows(got, clean, blind), at + " blind rows 0-ULP");
                if (pi <= 2 && !victims.empty()) check(all_nan_rows(got, victims), at + " visible rows all NaN");
                if (pi >= 3 && !victims.empty()) {
                    const auto want = reference_rows(c, qv, h, vis, victims);
                    const Cmp e = compare_rows(got, want, victims);
                    check(e.finite && e.rel <= kRelCap, at + " finite-scale relL2=" + std::to_string(e.rel));
                }
            }
        }
    }
}

void public_dispatch_and_edge_poison(Rig& r) {
    // Public dispatch check: every rollback combination must select exactly the same direct kernel.
    for (int M : {1, 4, 8, 9, 16, 17, 24, 32}) {
        const int expect_mode = public_mode(M);
        const Case c{M, 512, 0, nullptr};
        const HostCache h = make_cache(c.pos + c.M + 64, 4242u + M);
        const auto qv = make_queries(c.M, c.pos, 4343u + M);
        r.upload(h, qv);
        bool ok = false;
        std::vector<float> direct, pub;
        if (M <= 16) {
            mu::GqaXmxQ8Args a{};
            ok = prepare<false>(r, a, c, 0);
            check(ok, "public dispatch prepare M=16");
            if (!ok) continue;
            direct = r.run<false>(a, expect_mode);
            r.q.memset(r.out.p, 0x5a, r.out.n * sizeof(float)).wait_and_throw();
            ok = mu::try_launch_muse_gqa16_xmx_q8(r.q, r.x.p, r.cache(), r.out.p, c.M, c.pos, kHeads, kKvHeads, kHd,
                                                  kScale, c.swa, nullptr, {}, nullptr, true);
        } else {
            mu::GqaXmxQ8WideArgs a{};
            ok = prepare<true>(r, a, c, 0);
            check(ok, "public dispatch prepare M=32");
            if (!ok) continue;
            direct = r.run<true>(a, expect_mode);
            r.q.memset(r.out.p, 0x5a, r.out.n * sizeof(float)).wait_and_throw();
            ok = mu::try_launch_muse_gqa16_xmx_q8_wide(r.q, r.x.p, r.cache(), r.out.p, c.M, c.pos, kHeads, kKvHeads, kHd,
                                                       kScale, c.swa, nullptr, {}, nullptr, true);
        }
        check(ok, "public dispatch launched M=" + std::to_string(M));
        pub = r.finish(size_t(c.M) * kHeads * kHd);
        std::vector<int> all_rows(c.M);
        std::iota(all_rows.begin(), all_rows.end(), 0);
        check(same_rows(pub, direct, all_rows), std::string("public dispatch matches direct M=") + std::to_string(M) +
                                               " mode=" + mode_name(expect_mode));
    }

    // Independent K-only and V-only exceptional scale checks (including +/-512, 511.75, single block, and zero-mass -Inf K + NaN V).
    const Case c{16, 512, 0, nullptr};
    const HostCache clean_h = make_cache(c.pos + c.M + 64, 5151u);
    const auto qv = make_queries(c.M, c.pos, 5252u);
    mu::GqaXmxQ8Args a{};
    r.upload(clean_h, qv);
    if (!prepare<false>(r, a, c, 4)) {
        check(false, "edge poison prepare");
        return;
    }
    std::vector<std::vector<int>> vis(c.M);
    for (int m = 0; m < c.M; ++m) vis[m] = visible<false>(c, a, m);
    std::vector<int> blind_idx(c.M - 1);
    std::iota(blind_idx.begin(), blind_idx.end(), 0);
    const std::vector<int> victim{c.M - 1};
    const int tail_key = c.pos + c.M - 1;
    const size_t krow = size_t(tail_key) * kKvHeads;
    for (int kernel : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4}) {
    r.upload(clean_h, qv);
    const auto clean = r.run<false>(a, kernel);
    check(all_finite(clean), std::string("edge poison clean finite ") + mode_name(kernel));

    // 1) K-only NaN and V-only NaN (single block 2 of 4) on tail_key: blind rows stay 0-ULP, victim becomes NaN.
    for (int poison_kind = 0; poison_kind < 2; ++poison_kind) {
        HostCache h = clean_h;
        for (int kh = 0; kh < kKvHeads; ++kh) {
            const size_t row = krow + kh;
            if (poison_kind == 0) h.ks[row * 4 + 2] = std::numeric_limits<half>::quiet_NaN();
            else h.vs[row * 4 + 2] = std::numeric_limits<half>::quiet_NaN();
        }
        r.upload(h, qv);
        const auto got = r.run<false>(a, kernel);
        const std::string tag = std::string(mode_name(kernel)) + (poison_kind == 0 ? " K-only NaN blk2" : " V-only NaN blk2");
        check(same_rows(got, clean, blind_idx), tag + " blind 0-ULP");
        if (poison_kind == 0) {
            check(all_nan_rows(got, victim), tag + " victim NaN");
        } else {
            bool blk_ok = true;
            for (int m : victim)
                for (int hd = 0; hd < kHeads; ++hd)
                    for (int d = 0; d < kHd; ++d) {
                        const float v = got[(size_t(m) * kHeads + hd) * kHd + d];
                        const bool is_blk2 = (d >= 64 && d < 96);
                        if (is_blk2 ? !std::isnan(v) : !std::isfinite(v)) blk_ok = false;
                    }
            check(blk_ok, tag + " victim blk2=NaN others=finite");
        }
    }

    // 2) Exact threshold scales 512.0f, -512.0f, and 511.75f (single block 1 of 4) on V only.
    for (float s : {512.0f, -512.0f, 511.75f}) {
        HostCache h = clean_h;
        for (int kh = 0; kh < kKvHeads; ++kh) h.vs[(krow + kh) * 4 + 1] = half(s);
        r.upload(h, qv);
        const auto got = r.run<false>(a, kernel);
        const auto want = reference_rows(c, qv, h, vis, victim);
        const Cmp e = compare_rows(got, want, victim);
        const std::string tag = std::string(mode_name(kernel)) + " V-only scale=" + std::to_string(s);
        check(same_rows(got, clean, blind_idx), tag + " blind 0-ULP");
        check(e.finite && e.rel <= kRelCap, tag + " victim relL2=" + std::to_string(e.rel));
    }

    // 3) K-only -Inf with V-only NaN on tail_key (splits=4): zero-mass NaN accumulator must survive merge!
    {
        HostCache h = clean_h;
        for (int kh = 0; kh < kKvHeads; ++kh) {
            const size_t row = krow + kh;
            for (int b = 0; b < 4; ++b) {
                h.ks[row * 4 + b] = -std::numeric_limits<half>::infinity();
                h.vs[row * 4 + b] = std::numeric_limits<half>::quiet_NaN();
            }
        }
        r.upload(h, qv);
        const auto got = r.run<false>(a, kernel);
        const std::string tag = std::string(mode_name(kernel)) + " K=-Inf V=NaN";
        check(same_rows(got, clean, blind_idx), tag + " blind 0-ULP");
        check(all_nan_rows(got, victim), tag + " victim NaN");
    }
    }
    // 4) True isolated zero-mass partition (Astra P2 #6): M=1, kv_pos=16, splits=2, positive nonzero Q & K,
    //    isolated tail key 16 has Ksc=-Inf and Vsc=NaN so split 1 has sum==0 and acc==NaN while split 0 is finite.
    {
        const Case zc{1, 16, 0, nullptr};
        HostCache zh = make_cache(zc.pos + zc.M + 16, 7777u);
        std::vector<float> zq(size_t(kHeads) * kHd, 0.25f);
        for (int kh = 0; kh < kKvHeads; ++kh) {
            const size_t row = size_t(zc.pos) * kKvHeads + kh;
            for (int b = 0; b < 4; ++b) {
                zh.ks[row * 4 + b] = -std::numeric_limits<half>::infinity();
                zh.vs[row * 4 + b] = std::numeric_limits<half>::quiet_NaN();
            }
            for (int d = 0; d < kHd; ++d) zh.k[row * kHd + d] = int8_t(64);
        }
        mu::GqaXmxQ8Args za{};
        r.upload(zh, zq);
        if (prepare<false>(r, za, zc, 2)) {
            for (int kernel : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4}) {
                const auto got = r.run<false>(za, kernel);
                check(all_nan_rows(got, {0}), std::string(mode_name(kernel)) + " isolated zero-mass K=-Inf V=NaN s=2");
            }
        } else {
            check(false, "isolated zero-mass prepare");
        }
    }
}

void verify_tests(sycl::queue& q) {
    Rig r(q);
    std::printf("== verify: SLM/V2 vs FP32 dequantized-KV reference, relL2 <= 2e-3 ==\n");
    for (int M : {1, 4, 8, 9, 16, 17, 24, 32}) {
        auto tree = make_tree(M);
        for (int pos : {0, 32, 512, 2048}) {
            const int swa = pos ? std::max(1, pos / 3) : 0;
            const Case cases[] = {{M, pos, 0, nullptr}, {M, pos, swa, nullptr}, {M, pos, 0, &tree}, {M, pos, swa, &tree}};
            for (const auto& c : cases) {
                if (pos == 0 && c.swa != 0) continue;
                if (M <= 16) accuracy_case<false>(r, c, uint32_t(M * 10007 + pos * 13 + c.swa + (c.plan ? 7 : 0)));
                else accuracy_case<true>(r, c, uint32_t(M * 10007 + pos * 13 + c.swa + (c.plan ? 7 : 0)));
            }
        }
    }
    for (int splits : {1, 4}) {
        poison_case<false>(r, {16, 512, 0, nullptr}, splits);
        poison_case<true>(r, {32, 512, 0, nullptr}, splits);
    }
    auto tree = make_tree(16);
    poison_case<false>(r, {16, 512, 127, &tree}, 4);
    auto wide_tree = make_tree(24);
    poison_case<true>(r, {24, 512, 127, &wide_tree}, 4);
    public_dispatch_and_edge_poison(r);
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2.0;
}

struct Layer {
    std::unique_ptr<Buffer<int8_t>> k, v;
    std::unique_ptr<Buffer<half>> ks, vs;
};

template <int M, bool WIDE>
void bench_config(sycl::queue& q, const std::vector<Layer>& layers, Buffer<float>& x, Buffer<float>& out,
                  Buffer<uint8_t>& flush, int rounds) {
    constexpr int splits = M == 16 ? 31 : 15;
    const std::vector<int> modes = M <= 16 ? std::vector<int>{kV2, kSlmW2X, kSlmT2}
                                           : std::vector<int>{kV2, kSlmW2X, kSlmT2, kSlmT4};
    const int n_modes = int(modes.size());
    for (int pos : {16384, 32768, 65536, 131072}) {
        std::vector<mu::GqaXmxQ8ArgsOf<WIDE>> args(kBenchLayers);
        for (int l = 0; l < kBenchLayers; ++l) {
            const mu::GqaQ8Cache cache{layers[l].k->p, layers[l].ks->p, layers[l].v->p, layers[l].vs->p};
            const bool ok = [&] {
                if constexpr (WIDE)
                    return mu::gqa16_xmx_q8_prepare<true>(args[l], x.p, cache, out.p, M, pos, kHeads, kKvHeads, kHd,
                                                          kScale, 0, static_cast<const mu::TreeWideMeta*>(nullptr), splits);
                else
                    return mu::gqa16_xmx_q8_prepare<false>(args[l], x.p, cache, out.p, M, pos, kHeads, kKvHeads, kHd,
                                                           kScale, 0, static_cast<const mu::TreeDeviceMeta*>(nullptr), splits);
            }();
            if (!ok) throw std::runtime_error("benchmark prepare refused");
        }
        for (int mode : modes)
            for (int l = 0; l < kBenchLayers; ++l) launch_direct<WIDE>(q, args[l], out.p, mode);
        q.wait_and_throw();
        std::vector<double> times[4];
        std::vector<int> order;
        for (int i = 0; i < n_modes; ++i) order.push_back(i);
        for (int i = n_modes - 1; i >= 0; --i) order.push_back(i);
        for (int round = -1; round < rounds; ++round) {
            for (int arm : order) {
                q.memset(flush.p, uint8_t(0x5a ^ arm ^ round), kFlushBytes).wait_and_throw();
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < kBenchLayers; ++l) launch_direct<WIDE>(q, args[l], out.p, modes[arm]);
                q.wait_and_throw();
                if (round >= 0)
                    times[arm].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                                         double(kBenchLayers));
            }
        }
        const double v2_us = median_of(times[0]), w2x_us = median_of(times[1]), t2_us = median_of(times[2]);
        const size_t bytes = size_t(pos + M) * kKvHeads * (2 * kHd + 16);
        if (n_modes == 3) {
            std::printf("BENCH M=%d pos=%d V2=%.2f us W2X=%.2f us T_WG=2=%.2f us T2/W2X=%.3fx T2/V2=%.3fx GB/s=%.1f min=%.2f/%.2f/%.2f\n",
                        M, pos, v2_us, w2x_us, t2_us, w2x_us / t2_us, v2_us / t2_us, double(bytes) / (t2_us * 1.0e3),
                        *std::min_element(times[0].begin(), times[0].end()), *std::min_element(times[1].begin(), times[1].end()),
                        *std::min_element(times[2].begin(), times[2].end()));
        } else {
            const double t4_us = median_of(times[3]);
            std::printf("BENCH M=%d pos=%d V2=%.2f us W2X=%.2f us T2=%.2f us (%.3fx) T4=%.2f us (%.3fx) T2/V2=%.3fx T4/V2=%.3fx GB/s(T2/T4)=%.1f/%.1f\n",
                        M, pos, v2_us, w2x_us, t2_us, w2x_us / t2_us, t4_us, w2x_us / t4_us, v2_us / t2_us, v2_us / t4_us,
                        double(bytes) / (t2_us * 1.0e3), double(bytes) / (t4_us * 1.0e3));
        }
        check(v2_us > 0.0 && w2x_us > 0.0 && t2_us > 0.0, "benchmark produced finite timings M=" + std::to_string(M) +
                                                              " pos=" + std::to_string(pos));
        std::fflush(stdout);
    }
}

void bench_tests(sycl::queue& q, int rounds) {
    std::printf("== bench: cold-DRAM ABC-CBA, 128 MiB flush, H=32 KV=2 layers=13 rows=131104 ==\n");
    Buffer<uint8_t> flush(q, kFlushBytes);
    constexpr int rows = Rig::kRowsCap;
    std::vector<Layer> layers(kBenchLayers);
    for (int l = 0; l < kBenchLayers; ++l) {
        const size_t n = size_t(rows) * kKvHeads * kHd;
        layers[l].k = std::make_unique<Buffer<int8_t>>(q, n);
        layers[l].v = std::make_unique<Buffer<int8_t>>(q, n);
        layers[l].ks = std::make_unique<Buffer<half>>(q, n / 32);
        layers[l].vs = std::make_unique<Buffer<half>>(q, n / 32);
        HostCache h = make_cache(rows, 1709u + uint32_t(l) * 977u);
        layers[l].k->put(h.k);
        layers[l].v->put(h.v);
        layers[l].ks->put(h.ks);
        layers[l].vs->put(h.vs);
    }
    Buffer<float> x(q, Rig::kOutFloats), out(q, x.n);
    x.put(make_queries(32, 0, 1901u));
    bench_config<16, false>(q, layers, x, out, flush, rounds);
    bench_config<32, true>(q, layers, x, out, flush, rounds);
}
} // namespace

int main(int argc, char** argv) {
    bool verify = false, bench = false;
    int rounds = 3;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--verify") verify = true;
            else if (arg == "--bench") bench = true;
            else if (arg == "--rounds" && i + 1 < argc) rounds = std::stoi(argv[++i]);
            else throw std::runtime_error("usage: [--verify] [--bench] [--rounds N]");
        }
        if (!verify && !bench) verify = true;
        if (rounds < 1 || rounds > 20) throw std::runtime_error("--rounds must be in [1,20]");
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("DEVICE %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        if (verify) verify_tests(q);
        if (bench) bench_tests(q, rounds);
    } catch (const std::exception& e) {
        ++failures;
        std::printf("FAIL exception: %s\n", e.what());
    }
    std::printf("GPU_MUSE_2X_GQA_SLM %s checks=%llu failures=%llu\n", failures ? "FAIL" : "PASS",
                (unsigned long long)checks, (unsigned long long)failures);
    return failures ? 1 : 0;
}
#endif
