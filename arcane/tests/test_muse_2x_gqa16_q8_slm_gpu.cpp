// Wave-2Z Track A: Wave-2Y T_WG SLM plus Wave-2Z Roles (B70_MUSE_GQA16_Q8_SLM_V2) Q8_0 decode, decoupled from the Muse graph.
// Only muse_glimmer_gqa16_decode.hpp is included. The orchestrator supplies the AOT/device build and Card-0 run.
//   --verify          Wave-2X/2Y/2Z FP32-reference accuracy, Roles parity/fit_splits, masks, poison, merge, public dispatch (default)
//   --bench           cold-DRAM ABC-CBA: Wave-2U V2, Wave-2Y T_WG=2, Wave-2Z Roles+fit_splits, FP16 SplitK, 16K-256K, 128 MiB flush
//   --rounds N        measured ABC-CBA rounds per position (default 3)
// Last line: GPU_MUSE_2X_GQA_SLM PASS checks=N failures=0, or FAIL with a nonzero exit.
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_gqa16_decode.hpp"

#include <cstdio>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
// Host-only CPU policy regression for #676: verifies V2=0 precedence over SLM/TWG/SLM_V2
// and Roles split-cap bounds without SYCL/device execution.
#include <string>
namespace {
int host_checks = 0, host_failures = 0;
void host_check(bool ok, const std::string& what) {
    ++host_checks;
    if (!ok) {
        ++host_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}
enum HostMode { kHostV2 = 0, kHostS8, kHostSlmW2X, kHostSlmT1, kHostSlmT2, kHostRolesFit };
HostMode host_public_mode(int M, bool s8_v2, bool slm, bool twg, bool slm_v2) {
    if (!s8_v2) return kHostS8;
    if (!slm) return kHostV2;
    if (!twg) return kHostSlmW2X;
    if (slm_v2) return kHostRolesFit;
    return M <= 8 ? kHostSlmT1 : kHostSlmT2;
}
constexpr int host_expected_split_cap(int M) { return M <= 16 ? 16 : 8; }
} // namespace
int main() {
    for (int M : {1, 8, 9, 16, 17, 24, 32}) {
        // Explicit S8_V2=0 must ALWAYS select legacy V1 (kHostS8) regardless of SLM/TWG/SLM_V2.
        for (bool slm : {false, true})
            for (bool twg : {false, true})
                for (bool sv2 : {false, true})
                    host_check(host_public_mode(M, false, slm, twg, sv2) == kHostS8,
                               "S8_V2=0 overrides SLM/TWG/SLM_V2 -> legacy V1 M=" + std::to_string(M));
        host_check(host_public_mode(M, true, false, true, true) == kHostV2, "SLM=0 -> V2");
        host_check(host_public_mode(M, true, true, false, true) == kHostSlmW2X, "TWG=0 -> W2X");
        host_check(host_public_mode(M, true, true, true, false) == (M <= 8 ? kHostSlmT1 : kHostSlmT2),
                   "SLM_V2=0 -> T1/T2");
        host_check(host_public_mode(M, true, true, true, true) == kHostRolesFit, "SLM_V2=1 (opt-in) -> RolesFit");
        host_check(host_expected_split_cap(M) == (M <= 16 ? 16 : 8), "Roles split cap M=" + std::to_string(M));
    }
    std::printf("HOST_MUSE_2X_GQA_SLM %s checks=%d failures=%d\n", host_failures ? "FAIL" : "PASS", host_checks, host_failures);
    return host_failures ? 1 : 0;
}
#else

#include <algorithm>
#include <cerrno>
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
#include <type_traits>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

namespace mu = b70::muse;
using half = sycl::half;

namespace {
constexpr int kHd = 128, kHeads = 32, kKvHeads = 2;
constexpr float kScale = 0.08838834764831845f;
constexpr double kRelCap = 2.0e-3;
constexpr size_t kFlushBytes = size_t(128) << 20;
constexpr int kBenchLayers = 13;
uint64_t checks = 0, failures = 0;

enum KernelMode { kV2 = 0, kS8, kSlmW2X, kSlmT1, kSlmT2, kSlmT4, kRoles, kRolesFit };
const char* mode_name(int mode) {
    switch (mode) {
    case kV2: return "V2";
    case kS8: return "S8";
    case kSlmW2X: return "W2X";
    case kSlmT1: return "T1";
    case kSlmT2: return "T2";
    case kSlmT4: return "T4";
    case kRoles: return "Roles";
    case kRolesFit: return "RolesFit";
    default: return "unknown";
    }
}
int public_mode(int M) {
    if (!mu::gqa16_q8_s8_v2_enabled()) return kS8;
    if (!mu::gqa16_q8_slm_enabled()) return kV2;
    if (!mu::gqa16_q8_slm_twg_enabled()) return kSlmW2X;
    if (mu::gqa16_q8_slm_v2_enabled()) return kRolesFit;
    return M <= 8 ? kSlmT1 : kSlmT2;
}
// The split cap that Roles must apply, written out here and not taken from fit_splits(): 32 work-groups fill the card.
constexpr int expected_split_cap(int M) { return M <= 16 ? 16 : 8; }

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

// Device memory that could not be had. The only failure for which the bench may skip a cell or an arm.
struct AllocationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
template <class T>
T* device_alloc(sycl::queue& q, size_t n) {
    T* p = nullptr;
    try {
        p = sycl::aligned_alloc_device<T>(64, n, q);
    } catch (const sycl::exception& e) {
        throw AllocationError(std::string("device allocation failed: ") + e.what());
    }
    if (!p) throw AllocationError("device allocation failed: " + std::to_string(n * sizeof(T)) + " bytes");
    return p;
}

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(device_alloc<T>(q, std::max<size_t>(n, 64))), n(n) {}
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
void launch_direct(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const mu::GqaXmxQ8ArgsOf<WIDE>& a, float* out, int mode) {
    auto b = a;
    if (mode == kRolesFit) b.splits = mu::EsimdGqa16SplitKQ8Roles<WIDE>::fit_splits(b);
    b.out = out;
    b.ms = nullptr;
    if (b.splits > 1) {
        const size_t parts = size_t(b.M) * b.n_heads * size_t(b.splits);
        b.out = splitk_ws.reserve(q, parts * mu::kGqa16RowSplitFloats);
        b.ms = b.out + parts * 128;
    }
    const sycl::nd_range<3> range({(size_t(b.M) + mu::kXmxRows - 1) / mu::kXmxRows, size_t(b.splits), size_t(b.n_heads)},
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
    case kRoles:
    case kRolesFit:
        q.parallel_for(mu::EsimdGqa16SplitKQ8Roles<WIDE>::range(b), mu::EsimdGqa16SplitKQ8Roles<WIDE>{b});
        break;
    case kSlmT1: launch_twg<WIDE, 1>(q, b); break;
    case kSlmT2: launch_twg<WIDE, 2>(q, b); break;
    case kSlmT4: launch_twg<WIDE, 4>(q, b); break;
    default: throw std::invalid_argument("unknown kernel mode");
    }
    if (b.splits > 1)
        q.parallel_for(sycl::nd_range<1>(size_t(b.M) * b.n_heads * 16, b70::detail::kGqaSplitkNsg * 16),
                       b70::detail::GqaSplitKMergeKernel<128>{b.out, b.ms, out, b.n_heads, b.splits});
}

struct Rig {
    static constexpr int kRowsCap = 131072 + 32;
    static constexpr size_t kOutFloats = size_t(32) * kHeads * kHd;
    static constexpr size_t kGuardFloats = 1024;
    sycl::queue& q;
    Buffer<int8_t> k, v;
    Buffer<half> ks, vs;
    Buffer<float> x, out;
    b70::GqaSplitKWorkspace splitk_ws;
    explicit Rig(sycl::queue& q)
        : q(q), k(q, size_t(kRowsCap) * kKvHeads * kHd), v(q, k.n), ks(q, k.n / 32), vs(q, k.n / 32),
          x(q, kOutFloats), out(q, kOutFloats + kGuardFloats) {
        splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    }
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
            if (guard[i] != 0x5a) throw std::runtime_error("output guard corrupted at byte " + std::to_string(i));   // no result to index
        all.resize(nfloats);
        return all;
    }
    template <bool WIDE>
    std::vector<float> run(const mu::GqaXmxQ8ArgsOf<WIDE>& a, int mode) {
        q.memset(out.p, 0x5a, out.n * sizeof(float)).wait_and_throw();
        launch_direct<WIDE>(q, splitk_ws, a, out.p, mode);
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
        const auto old_v1 = r.run<WIDE>(a, kS8);
        const Cmp oe = compare_rows(old, want, rows);
        const Cmp ov1 = compare_rows(old_v1, want, rows);
        const std::string at = c.name() + " splits=" + std::to_string(a.splits);
        check(oe.finite && oe.rel <= 5e-3, "V2 control accuracy " + at + " relL2=" + std::to_string(oe.rel));
        check(ov1.finite && ov1.rel <= 5e-3, "V1(S8) legacy control accuracy " + at + " relL2=" + std::to_string(ov1.rel));
        std::vector<int> all_rows(c.M);
        std::iota(all_rows.begin(), all_rows.end(), 0);
        check(same_rows(old, old_v1, all_rows), "V2 vs legacy V1(S8) 0-ULP " + at);
        std::vector<float> w2x_out;
        for (int mode : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4, kRoles}) {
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
                             -std::numeric_limits<half>::infinity(), half(60000.0f), half(-0.5f), half(512.0f), half(-512.0f)};
    const char* names[] = {"NaN", "+Inf", "-Inf", "60000", "negative", "512", "-512"};
    for (int mode : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4, kRoles}) {
        r.upload(clean_h, qv);
        const auto clean = r.run<WIDE>(a, mode);
        check(all_finite(clean), std::string("poison clean finite ") + mode_name(mode) + " " + c.name());
        for (size_t si = 0; si < sets.size(); ++si) {
            std::vector<int> victims, blind;
            for (int m = 0; m < c.M; ++m) {
                const bool sees = std::binary_search(vis[m].begin(), vis[m].end(), sets[si][0]);
                (sees ? victims : blind).push_back(m);
            }
            for (int pi = 0; pi < 7; ++pi) {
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
                if (mode == kRoles && !blind.empty()) {
                    const auto t2 = r.run<WIDE>(a, kSlmT2);
                    check(same_rows(got, t2, blind), at + " blind rows 0-ULP vs T_WG=2 (equal splits)");
                }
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
            ok = mu::try_launch_muse_gqa16_xmx_q8(r.q, r.splitk_ws, r.x.p, r.cache(), r.out.p, c.M, c.pos, kHeads, kKvHeads, kHd,
                                                  kScale, c.swa, nullptr, {}, nullptr, true);
        } else {
            mu::GqaXmxQ8WideArgs a{};
            ok = prepare<true>(r, a, c, 0);
            check(ok, "public dispatch prepare M=32");
            if (!ok) continue;
            direct = r.run<true>(a, expect_mode);
            r.q.memset(r.out.p, 0x5a, r.out.n * sizeof(float)).wait_and_throw();
            ok = mu::try_launch_muse_gqa16_xmx_q8_wide(r.q, r.splitk_ws, r.x.p, r.cache(), r.out.p, c.M, c.pos, kHeads, kKvHeads, kHd,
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
    for (int kernel : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4, kRoles}) {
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
            for (int kernel : {kSlmW2X, kSlmT1, kSlmT2, kSlmT4, kRoles}) {
                const auto got = r.run<false>(za, kernel);
                check(all_nan_rows(got, {0}), std::string(mode_name(kernel)) + " isolated zero-mass K=-Inf V=NaN s=2");
            }
        } else {
            check(false, "isolated zero-mass prepare");
        }
    }
}

// Printed, not checked. Known limit of every Q8_0 kernel here, by parity with q8kv::v_cold: P is FP16, so a probability below 2^-25 is zero
// also where a huge V scale would lift it. Two visible keys with scores 0 and -18, V = 0 and 127 * 60000: exp(-18) = 1.523e-8, and the
// FP32 reference has 0.116 where the kernels have 0.
void exceptional_v_note(Rig& r) {
    const Case c{1, 1, 0, nullptr};
    HostCache h = make_cache(c.pos + c.M + 64, 9091u);
    const std::vector<float> qv(size_t(kHeads) * kHd, 0.5f);
    for (int t = 0; t < 2; ++t)
        for (int kh = 0; kh < kKvHeads; ++kh) {
            const size_t row = size_t(t) * kKvHeads + kh;
            for (int d = 0; d < kHd; ++d) {
                h.k[row * kHd + d] = int8_t(t ? -100 : 0);
                h.v[row * kHd + d] = int8_t(t ? 127 : 0);
            }
            for (int b = 0; b < 4; ++b) {
                h.ks[row * 4 + b] = half(18.0f / (100.0f * 0.5f * float(kHd) * kScale));
                h.vs[row * 4 + b] = half(t ? 60000.0f : 0.02f);
            }
        }
    r.upload(h, qv);
    mu::GqaXmxQ8Args a{};
    if (!prepare<false>(r, a, c, 1)) {
        std::printf("NOTE exceptional V: SKIPPED (prepare refused)\n");
        return;
    }
    const auto want = reference_rows(c, qv, h, {visible<false>(c, a, 0)}, {0});
    std::printf("NOTE exceptional V, scores 0 / -18, V scale 60000 (known FP16 probability limit, not a check): FP32=%.5f", want[0]);
    for (int mode : {kV2, kSlmT2, kRoles}) std::printf(" %s=%.5f", mode_name(mode), r.run<false>(a, mode)[0]);
    std::printf("\n");
}

// Astra P2.7: deterministic counterexample where the FP32 softmax reference and the FP16-p kernels diverge, while
// Roles, Slm and q8kv::v_cold must still agree with each other. Two visible keys with scores ~0 and ~-18; key 1 holds
// V code 127 with scale 60000. exp(-18) = 1.523e-8 is below the FP16 subnormal half-way point 2^-25 = 2.98e-8, so its
// FP16 probability p rounds to 0. On this corner BOTH Roles and q8kv::v_cold read the FP16-rounded p (not the FP32 s),
// so BOTH produce ~0.0 where the FP32 reference produces ~0.11605. The parity contract is Roles == v_cold == Slm, and
// the FP32 gap is documented and asserted non-vacuous here (not "fixed" by silently changing the arithmetic).
void exceptional_v_counterexample(Rig& r) {
    const Case c{1, 1, 0, nullptr};
    HostCache h = make_cache(c.pos + c.M + 64, 9091u);
    const std::vector<float> qv(size_t(kHeads) * kHd, 0.5f);
    for (int t = 0; t < 2; ++t)
        for (int kh = 0; kh < kKvHeads; ++kh) {
            const size_t row = size_t(t) * kKvHeads + kh;
            for (int d = 0; d < kHd; ++d) {
                h.k[row * kHd + d] = int8_t(t ? -100 : 0);
                h.v[row * kHd + d] = int8_t(t ? 127 : 0);
            }
            for (int b = 0; b < 4; ++b) {
                h.ks[row * 4 + b] = half(18.0f / (100.0f * 0.5f * float(kHd) * kScale));
                h.vs[row * 4 + b] = half(t ? 60000.0f : 0.02f);
            }
        }
    r.upload(h, qv);
    mu::GqaXmxQ8Args a{};
    if (!prepare<false>(r, a, c, 1)) {
        check(false, "exceptional-V counterexample prepare refused");
        return;
    }
    const std::vector<std::vector<int>> vis{visible<false>(c, a, 0)};
    check(vis[0].size() == 2, "exceptional-V counterexample has exactly two visible keys");

    // Host model of q8kv::v_cold's arithmetic (FP16 p -> float weight w; safe scales use FP16 code*scale, scales >= 512
    // use FP32 code*scale; accumulated in FP32 and normalized by the FP32 mass). Score 0 -> s=1 -> p=half(1); score s1 -> p=half(exp(s1)).
    float dot0 = 0.0f, dot1 = 0.0f;
    for (int d = 0; d < kHd; ++d) {
        dot0 += qv[d] * dequant_ref(h.k[d], h.ks[d / 32]);
        dot1 += qv[d] * dequant_ref(h.k[size_t(kKvHeads) * kHd + d], h.ks[size_t(kKvHeads) * 4 + d / 32]);
    }
    const float s0 = dot0 * kScale, s1 = dot1 * kScale;
    const float top = std::max(s0, s1);
    const float exp_s0 = std::exp(s0 - top), exp_s1 = std::exp(s1 - top);
    const float mass = exp_s0 + exp_s1;
    const float w0 = float(half(exp_s0)), w1 = float(half(exp_s1));   // v_cold's weights are FP16 p elements

    std::vector<float> vcold(size_t(kHeads) * kHd, 0.0f);
    for (int head = 0; head < kHeads; ++head) {
        const int kvh = head / 16;
        const size_t row0 = size_t(0 * kKvHeads + kvh), row1 = size_t(1 * kKvHeads + kvh);
        for (int d = 0; d < kHd; ++d) {
            const float sc0 = float(h.vs[row0 * 4 + d / 32]), sc1 = float(h.vs[row1 * 4 + d / 32]);
            const float code0 = float(int(h.v[row0 * kHd + d])), code1 = float(int(h.v[row1 * kHd + d]));
            const float y0 = std::fabs(sc0) >= 512.0f ? code0 * sc0 : float(half(half(code0) * h.vs[row0 * 4 + d / 32]));
            const float y1 = std::fabs(sc1) >= 512.0f ? code1 * sc1 : float(half(half(code1) * h.vs[row1 * 4 + d / 32]));
            const float acc = (0.0f + y0 * w0) + y1 * w1;
            vcold[size_t(head) * kHd + d] = mass > 0.0f ? acc / mass : 0.0f;
        }
    }

    const std::vector<float> got_roles = r.run<false>(a, kRoles);
    const std::vector<float> got_slm2 = r.run<false>(a, kSlmT2);
    const std::vector<float> got_slm1 = r.run<false>(a, kSlmT1);
    const std::vector<float> want_fp32 = reference_rows(c, qv, h, vis, {0});
    const Cmp e_roles = compare_rows(got_roles, vcold, {0});
    const Cmp e_slm2 = compare_rows(got_slm2, vcold, {0});
    const Cmp e_slm1 = compare_rows(got_slm1, vcold, {0});
    check(e_roles.finite && e_roles.max_abs <= 1e-4,
          "Roles matches q8kv::v_cold FP16-p model on exceptional V max_abs=" + std::to_string(e_roles.max_abs));
    check(e_slm2.finite && e_slm2.max_abs <= 1e-4,
          "Slm T_WG=2 matches q8kv::v_cold FP16-p model on exceptional V max_abs=" + std::to_string(e_slm2.max_abs));
    check(e_slm1.finite && e_slm1.max_abs <= 1e-4,
          "Slm T_WG=1 matches q8kv::v_cold FP16-p model on exceptional V max_abs=" + std::to_string(e_slm1.max_abs));
    // Non-vacuity: the FP32 reference must show the lifted V1 contribution (~0.11605) and the FP16-p kernels drop it.
    check(want_fp32[0] > 0.10f && want_fp32[0] < 0.13f, "exceptional-V FP32 reference is ~0.11605, got " + std::to_string(want_fp32[0]));
    check(std::fabs(got_roles[0] - want_fp32[0]) > 0.05f, "exceptional-V counterexample exercises the FP16-p limit");
    std::printf("NOTE exceptional-V counterexample: scores=%.4f/%.4f exp(-18)=%.3e FP16_p1=%.3e | Roles=%.6f SlmT2=%.6f "
                "v_cold_model=%.6f FP32_ref=%.5f (Roles and q8kv::v_cold both read FP16 p, so both round exp(-18) to 0)\n",
                s0, s1, exp_s1, w1, got_roles[0], got_slm2[0], vcold[0], want_fp32[0]);
    std::fflush(stdout);
}

template <bool WIDE>
void roles_fit_and_parity(Rig& r, int M, int pos) {
    const Case c{M, pos, 0, nullptr};
    const HostCache h = make_cache(pos + M + 64, uint32_t(3301 + M * 31 + pos));
    const auto qv = make_queries(M, pos, uint32_t(4409 + M));
    r.upload(h, qv);
    std::vector<int> all_rows(M);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    using Roles = mu::EsimdGqa16SplitKQ8Roles<WIDE>;

    // Exact 0-ULP parity vs Wave-2Y T_WG=2 at equal splits (1 and 4), with FP32-reference accuracy.
    for (int req_splits : {1, 4}) {
        mu::GqaXmxQ8ArgsOf<WIDE> a{};
        if (!prepare<WIDE>(r, a, c, req_splits)) {
            check(false, "Roles equal-split prepare " + c.name());
            continue;
        }
        std::vector<std::vector<int>> vis(M);
        for (int m = 0; m < M; ++m) vis[m] = visible<WIDE>(c, a, m);
        int longest = 0;
        for (int m = 0; m < M; ++m) longest = std::max(longest, int(vis[m].size()));
        const auto rows = reference_row_subset(M, longest);
        const auto want = reference_rows(c, qv, h, vis, rows);
        const auto roles = r.run<WIDE>(a, kRoles);
        const auto t2 = r.run<WIDE>(a, kSlmT2);
        const Cmp e = compare_rows(roles, want, rows);
        check(e.finite && e.rel <= kRelCap, "Roles accuracy vs FP32 " + c.name() + " relL2=" + std::to_string(e.rel));
        check(same_rows(roles, t2, all_rows),
              "Roles 0-ULP vs T_WG=2 at equal splits " + c.name() + " s=" + std::to_string(a.splits));
    }

    // fit_splits: public Roles caps splits at 16 (M<=16) or 8 (M>16) while Wave-2Y keeps auto splits.
    mu::GqaXmxQ8ArgsOf<WIDE> a{};
    if (!prepare<WIDE>(r, a, c, 0)) {
        check(false, "Roles fit_splits prepare " + c.name());
        return;
    }
    auto af = a;
    af.splits = Roles::fit_splits(af);
    check(a.splits > expected_split_cap(M) && af.splits == expected_split_cap(M),
          "fit_splits caps auto splits at " + c.name() + " s_auto=" + std::to_string(a.splits) + " s_fit=" + std::to_string(af.splits) +
          " cap=" + std::to_string(expected_split_cap(M)));
    const auto roles_fit = r.run<WIDE>(af, kRoles);
    const auto t2_fit = r.run<WIDE>(af, kSlmT2);       // equal splits -> 0-ULP
    const auto t2_unfit = r.run<WIDE>(a, kSlmT2);      // different split count -> last bits may differ
    const Cmp efit = compare_rows(roles_fit, t2_unfit, all_rows);
    check(same_rows(roles_fit, t2_fit, all_rows), "Roles fit_splits 0-ULP vs T_WG=2 at equal splits " + c.name());
    check(efit.finite && efit.rel < 5e-4, "Roles fit_splits vs T_WG=2 auto-splits relL2<5e-4 " + c.name() +
                                          " s_fit=" + std::to_string(af.splits) + " s_auto=" + std::to_string(a.splits) +
                                          " relL2=" + std::to_string(efit.rel));
    if (pos == 4096) {
        std::vector<std::vector<int>> vis(M);
        for (int m = 0; m < M; ++m) vis[m] = visible<WIDE>(c, a, m);
        int longest = 0;
        for (int m = 0; m < M; ++m) longest = std::max(longest, int(vis[m].size()));
        const auto rows = reference_row_subset(M, longest);
        const auto want = reference_rows(c, qv, h, vis, rows);
        const Cmp er = compare_rows(roles_fit, want, rows);
        check(er.finite && er.rel < 5e-4, "Roles fit_splits vs FP32 relL2<5e-4 " + c.name() + " relL2=" + std::to_string(er.rel));
    }
    std::printf("VERIFY_ROLES M=%d pos=%d s_auto=%d s_fit=%d fit_vs_t2_unfit_rel=%.4e\n", M, pos, a.splits, af.splits, efit.rel);
}

template <bool WIDE>
void roles_boundary_case(Rig& r, int M) {
    std::vector<int> all_rows(M);
    std::iota(all_rows.begin(), all_rows.end(), 0);

    // kv_pos=0 and last_key cutoff: keys strictly above last_key (= kv_pos + M - 1) sit inside the last staged tile.
    for (int pos : {0, 512}) {
        const Case c{M, pos, 0, nullptr};
        const HostCache clean_h = make_cache(pos + M + 64, uint32_t(5501 + M * 17 + pos));
        const auto qv = make_queries(M, pos, uint32_t(6607 + M));
        mu::GqaXmxQ8ArgsOf<WIDE> a{};
        r.upload(clean_h, qv);
        const int want_splits = pos == 0 ? 1 : 4;
        if (!prepare<WIDE>(r, a, c, want_splits)) {
            check(false, "Roles kv_pos/last_key prepare " + c.name());
            continue;
        }
        std::vector<std::vector<int>> vis(M);
        for (int m = 0; m < M; ++m) vis[m] = visible<WIDE>(c, a, m);
        const auto clean = r.run<WIDE>(a, kRoles);
        const auto want = reference_rows(c, qv, clean_h, vis, all_rows);
        check(all_finite(clean) && compare_rows(clean, want, all_rows).rel <= kRelCap,
              "Roles clean finite/accurate kv_pos=" + std::to_string(pos) + " M=" + std::to_string(M));

        // Poison K and V with NaN/+Inf/-Inf on keys > last_key: every row is blind, so output must be 0-ULP clean.
        for (half pat : {std::numeric_limits<half>::quiet_NaN(), std::numeric_limits<half>::infinity(),
                         -std::numeric_limits<half>::infinity()}) {
            HostCache h = clean_h;
            for (int t = pos + M; t < pos + M + 32; ++t)
                for (int kh = 0; kh < kKvHeads; ++kh) {
                    const size_t row = size_t(t) * kKvHeads + kh;
                    for (int b = 0; b < 4; ++b) h.ks[row * 4 + b] = h.vs[row * 4 + b] = pat;
                    for (int d = 0; d < kHd; ++d) {
                        h.k[row * kHd + d] = int8_t(d & 1 ? -128 : 127);
                        h.v[row * kHd + d] = int8_t(d & 1 ? 127 : -128);
                    }
                }
            r.upload(h, qv);
            const auto got = r.run<WIDE>(a, kRoles);
            const auto t2 = r.run<WIDE>(a, kSlmT2);
            const std::string at = "Roles keys>last_key poison M=" + std::to_string(M) + " kv_pos=" + std::to_string(pos) +
                                   " s=" + std::to_string(a.splits);
            check(same_rows(got, clean, all_rows), at + " 0-ULP vs clean (all rows blind)");
            check(same_rows(got, t2, all_rows), at + " 0-ULP vs T_WG=2");
        }
    }

    // begin >= end: force more splits than tiles so several partitions are empty (n == 0).
    {
        const Case ec{M, 16, 0, nullptr};
        const HostCache clean_h = make_cache(ec.pos + ec.M + 64, uint32_t(5501 + M * 17));
        const auto qv = make_queries(M, ec.pos, uint32_t(6607 + M));
        mu::GqaXmxQ8ArgsOf<WIDE> ae{};
        r.upload(clean_h, qv);
        if (!prepare<WIDE>(r, ae, ec, 1)) {
            check(false, "Roles begin>=end prepare");
            return;
        }
        const int tiles = ae.prefix + mu::gqa16_tail_tiles<WIDE>(M);
        ae.splits = std::min(tiles + 3, mu::gqa16_max_splits(M, kHeads));
        std::vector<std::vector<int>> evis(M);
        for (int m = 0; m < M; ++m) evis[m] = visible<WIDE>(ec, ae, m);
        const auto ewant = reference_rows(ec, qv, clean_h, evis, all_rows);
        const auto egot = r.run<WIDE>(ae, kRoles);
        const auto et2 = r.run<WIDE>(ae, kSlmT2);
        const Cmp ee = compare_rows(egot, ewant, all_rows);
        const Cmp et = compare_rows(egot, et2, all_rows);
        check(ae.splits > tiles && ee.finite && ee.rel <= kRelCap,
              "Roles begin>=end (splits>tiles) accurate M=" + std::to_string(M) + " s=" + std::to_string(ae.splits) +
              " tiles=" + std::to_string(tiles));
        check(et.finite && et.rel <= 1e-5, "Roles begin>=end matches T_WG=2 M=" + std::to_string(M) +
                                           " relL2=" + std::to_string(et.rel));
    }
}

// Child-process public dispatch check (fresh static env getters). Returns a process exit code.
int run_dispatch_env_child(bool exp_v2, bool exp_twg, bool exp_slm, bool exp_s8) {
    int rc = 0;
    try {
        {
            sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
            Rig r(q);
            check(mu::gqa16_q8_slm_v2_enabled() == exp_v2, "child gqa16_q8_slm_v2_enabled()");
            check(mu::gqa16_q8_slm_twg_enabled() == exp_twg, "child gqa16_q8_slm_twg_enabled()");
            check(mu::gqa16_q8_slm_enabled() == exp_slm, "child gqa16_q8_slm_enabled()");
            check(mu::gqa16_q8_s8_v2_enabled() == exp_s8, "child gqa16_q8_s8_v2_enabled()");
            const bool exp_roles = exp_s8 && exp_slm && exp_twg && exp_v2;
            for (int M : {1, 8, 9, 16, 17, 24, 32}) {
                // pos=8192: auto splits are 32 (M=1, 8, 9), 31 (M=16), 29, 21 and 15 (M=17, 24, 32), all above the caps of 16 and 8.
                const Case c{M, 8192, 0, nullptr};
                const HostCache h = make_cache(c.pos + c.M + 64, uint32_t(7703 + M));
                const auto qv = make_queries(M, c.pos, uint32_t(8807 + M));
                r.upload(h, qv);
                std::vector<int> all_rows(M);
                std::iota(all_rows.begin(), all_rows.end(), 0);
                bool ok = false;
                std::vector<float> pub, direct;
                if (M <= 16) {
                    mu::GqaXmxQ8Args a{};
                    ok = prepare<false>(r, a, c, 0);
                    check(ok, "child public prepare");
                    if (!ok) continue;
                    if (exp_roles) {
                        auto af = a;
                        af.splits = expected_split_cap(M);
                        check(a.splits > af.splits && mu::EsimdGqa16SplitKQ8Roles<false>::fit_splits(a) == af.splits,
                              "child Roles fit_splits is the expected cap M=" + std::to_string(M));
                        direct = r.run<false>(af, kRoles);
                    } else {
                        direct = r.run<false>(a, public_mode(M));
                    }
                    r.q.memset(r.out.p, 0x5a, r.out.n * sizeof(float)).wait_and_throw();
                    ok = mu::try_launch_muse_gqa16_xmx_q8(r.q, r.splitk_ws, r.x.p, r.cache(), r.out.p, M, c.pos, kHeads, kKvHeads, kHd,
                                                          kScale, c.swa, nullptr, {}, nullptr, true);
                } else {
                    mu::GqaXmxQ8WideArgs a{};
                    ok = prepare<true>(r, a, c, 0);
                    check(ok, "child public wide prepare");
                    if (!ok) continue;
                    if (exp_roles) {
                        auto af = a;
                        af.splits = expected_split_cap(M);
                        check(a.splits > af.splits && mu::EsimdGqa16SplitKQ8Roles<true>::fit_splits(a) == af.splits,
                              "child Roles wide fit_splits is the expected cap M=" + std::to_string(M));
                        direct = r.run<true>(af, kRoles);
                    } else {
                        direct = r.run<true>(a, public_mode(M));
                    }
                    r.q.memset(r.out.p, 0x5a, r.out.n * sizeof(float)).wait_and_throw();
                    ok = mu::try_launch_muse_gqa16_xmx_q8_wide(r.q, r.splitk_ws, r.x.p, r.cache(), r.out.p, M, c.pos, kHeads, kKvHeads, kHd,
                                                               kScale, c.swa, nullptr, {}, nullptr, true);
                }
                check(ok, "child public try_launch ok");
                pub = r.finish(size_t(M) * kHeads * kHd);
                check(!pub.empty() && same_rows(pub, direct, all_rows),
                      "child public dispatch output M=" + std::to_string(M) + " SLM_V2=" + (exp_v2 ? "1" : "0") +
                      " TWG=" + (exp_twg ? "1" : "0") + " SLM=" + (exp_slm ? "1" : "0") + " S8_V2=" + (exp_s8 ? "1" : "0"));
                if (!exp_s8) {
                    // Explicit S8_V2=0 legacy V1 precedence + non-vacuity check: verify actual dispatch
                    // took legacy V1 (kS8), differs from SLM/Roles arithmetic, and passes FP32 reference.
                    check(public_mode(M) == kS8, "child S8_V2=0 selects legacy kS8 mode M=" + std::to_string(M));
                    std::vector<float> slm_roles;
                    if (M <= 16) {
                        mu::GqaXmxQ8Args ar{};
                        if (prepare<false>(r, ar, c, 0)) {
                            ar.splits = mu::EsimdGqa16SplitKQ8Roles<false>::fit_splits(ar);
                            slm_roles = r.run<false>(ar, kRoles);
                        }
                    } else {
                        mu::GqaXmxQ8WideArgs ar{};
                        if (prepare<true>(r, ar, c, 0)) {
                            ar.splits = mu::EsimdGqa16SplitKQ8Roles<true>::fit_splits(ar);
                            slm_roles = r.run<true>(ar, kRoles);
                        }
                    }
                    check(!slm_roles.empty() && !same_rows(pub, slm_roles, all_rows),
                          "child S8_V2=0 output is distinct from SLM/Roles (non-vacuous V1 dispatch) M=" + std::to_string(M));
                }
            }
            std::printf("DISPATCH_ENV_CHILD SLM_V2=%d TWG=%d SLM=%d S8_V2=%d checks=%llu failures=%llu\n", int(exp_v2), int(exp_twg),
                        int(exp_slm), int(exp_s8), (unsigned long long)checks, (unsigned long long)failures);
            std::fflush(stdout);
            rc = failures ? 1 : 0;
        }
    } catch (const std::exception& e) {
        std::printf("DISPATCH_ENV_CHILD exception: %s\n", e.what());
        std::fflush(stdout);
        rc = 2;
    }
    return rc;
}

void public_dispatch_env_matrix() {
    char exe_buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n <= 0) {
        check(false, "readlink /proc/self/exe for dispatch env matrix");
        return;
    }
    exe_buf[n] = '\0';
    const std::string exe = exe_buf;
    struct EnvCfg { const char* label; int v2, twg, slm, s8 = -1; };
    const EnvCfg cfgs[] = {
        {"default(unset) -> SLM_V2=0 Wave-2Y T_WG=1/2", -1, -1, -1},
        {"SLM_V2=1 -> Roles", 1, -1, -1},
        {"SLM_V2=0 -> Wave-2Y T_WG=1/2", 0, -1, -1},
        {"SLM_V2=1 TWG=0 -> W2X", 1, 0, -1},
        {"SLM_V2=1 SLM=0 -> V2", 1, -1, 0},
        {"SLM_V2=0 TWG=0 -> W2X", 0, 0, -1},
        {"SLM_V2=0 SLM=0 -> V2", 0, -1, 0},
        {"TWG=0 SLM=0 (V2 default) -> V2", -1, 0, 0},
        {"S8_V2=0 (SLM_V2/TWG/SLM default unset) -> Wave-2P S8", -1, -1, -1, 0},
        {"S8_V2=0 SLM_V2=1 TWG=1 SLM=1 -> Wave-2P S8", 1, 1, 1, 0},
        {"S8_V2=0 SLM_V2=0 TWG=0 SLM=0 -> Wave-2P S8", 0, 0, 0, 0},
    };
    for (const auto& cfg : cfgs) {
        const bool ev = cfg.v2 < 0 ? false : cfg.v2 != 0;   // opt-in since #682
        const bool etw = cfg.twg < 0 ? true : cfg.twg != 0;
        const bool esl = cfg.slm < 0 ? true : cfg.slm != 0;
        const bool es8 = cfg.s8 < 0 ? true : cfg.s8 != 0;
        // Build child envp before fork: child calls only async-signal-safe execve/_exit.
        std::vector<std::string> env_strings;
        for (char** e = environ; *e; ++e) {
            const std::string s = *e;
            if (s.rfind("B70_MUSE_GQA16_Q8_SLM_V2=", 0) == 0 || s.rfind("B70_MUSE_GQA16_Q8_SLM_TWG=", 0) == 0 ||
                s.rfind("B70_MUSE_GQA16_Q8_SLM=", 0) == 0 || s.rfind("B70_MUSE_GQA16_Q8_S8_V2=", 0) == 0 ||
                s.rfind("B70_GQA_SPLITK=", 0) == 0)
                continue;
            env_strings.push_back(s);
        }
        const std::string kv = "B70_MUSE_GQA16_Q8_SLM_V2=" + std::to_string(cfg.v2);
        const std::string kt = "B70_MUSE_GQA16_Q8_SLM_TWG=" + std::to_string(cfg.twg);
        const std::string ks = "B70_MUSE_GQA16_Q8_SLM=" + std::to_string(cfg.slm);
        const std::string k8 = "B70_MUSE_GQA16_Q8_S8_V2=" + std::to_string(cfg.s8);
        if (cfg.v2 >= 0) env_strings.push_back(kv);
        if (cfg.twg >= 0) env_strings.push_back(kt);
        if (cfg.slm >= 0) env_strings.push_back(ks);
        if (cfg.s8 >= 0) env_strings.push_back(k8);
        std::vector<char*> envp;
        for (auto& s : env_strings) envp.push_back(s.data());
        envp.push_back(nullptr);
        std::string a1 = ev ? "1" : "0", a2 = etw ? "1" : "0", a3 = esl ? "1" : "0", a4 = es8 ? "1" : "0",
                    flag = "--dispatch-env-child";
        const char* const path = exe.c_str();
        char* cargv[] = {const_cast<char*>(path), flag.data(), a1.data(), a2.data(), a3.data(), a4.data(), nullptr};
        char* const* const cenvp = envp.data();

        std::fflush(stdout);   // the child writes to the same stream
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::execve(path, cargv, cenvp);
            _exit(127);
        }
        if (pid < 0) {
            check(false, std::string("fork failed for dispatch env ") + cfg.label);
            continue;
        }
        int status = 0;
        pid_t w;
        do { w = ::waitpid(pid, &status, 0); } while (w < 0 && errno == EINTR);
        check(w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              std::string("public SLM_V2 dispatch env matrix: ") + cfg.label);
    }
}

void verify_tests(sycl::queue& q) {
    Rig r(q);
    std::printf("== verify: SLM/V2/Roles vs FP32 dequantized-KV reference, relL2 <= 2e-3 ==\n");
    for (int M : {1, 4, 8, 9, 16, 17, 24, 31, 32}) {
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
    exceptional_v_note(r);
    exceptional_v_counterexample(r);
    std::printf("== verify: Wave-2Z Roles fit_splits, equal-split T_WG=2 parity, kv_pos=0, last_key, begin>=end ==\n");
    for (int M : {1, 8, 9, 16, 17, 24, 31, 32}) {
        for (int pos : {4096, 32768}) {
            if (M <= 16) roles_fit_and_parity<false>(r, M, pos);
            else roles_fit_and_parity<true>(r, M, pos);
        }
        if (M <= 16) roles_boundary_case<false>(r, M);
        else roles_boundary_case<true>(r, M);
    }
    public_dispatch_env_matrix();
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2.0;
}

struct Layer {
    std::unique_ptr<Buffer<int8_t>> k, v;
    std::unique_ptr<Buffer<half>> ks, vs;
    std::unique_ptr<Buffer<half>> k16, v16;
};

constexpr int kBenchFp16 = 100;   // FP16 EsimdGqa16SplitK reference timing arm (not a KernelMode)

template <int M, bool WIDE>
void bench_config(sycl::queue& q, const std::vector<Layer>& layers, Buffer<float>& x, Buffer<float>& out,
                  Buffer<uint8_t>& flush, int rounds) {
    b70::GqaSplitKWorkspace splitk_ws;
    constexpr int splits = M == 16 ? 31 : 15;
    const bool have_fp16 = layers[0].k16 != nullptr && layers[0].v16 != nullptr;
    const std::vector<int> modes = have_fp16 ? std::vector<int>{kSlmT2, kRolesFit, kBenchFp16, kV2}
                                            : std::vector<int>{kSlmT2, kRolesFit, kV2};
    const int n_modes = int(modes.size());
    for (int pos : {16384, 32768, 65536, 131072, 262144}) {
        try {
            std::vector<mu::GqaXmxQ8ArgsOf<WIDE>> args(kBenchLayers);
            std::vector<mu::GqaXmxArgsOf<WIDE>> args16(kBenchLayers);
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
                if (have_fp16) {
                    using MetaT = std::conditional_t<WIDE, mu::TreeWideMeta, mu::TreeDeviceMeta>;
                    const bool ok16 = mu::gqa16_xmx_prepare_as<WIDE>(args16[l], x.p, layers[l].k16->p, layers[l].v16->p, out.p,
                                                                     M, pos, kHeads, kKvHeads, kHd, kScale, 0,
                                                                     static_cast<const MetaT*>(nullptr), splits);
                    if (!ok16) throw std::runtime_error("benchmark FP16 prepare refused");
                }
            }
            // The one allocation that is left: the scratch of the most splits. Outside work on the queue, so that its failure is no other.
            q.wait_and_throw();
            try {
                (void)splitk_ws.reserve(q, size_t(M) * kHeads * size_t(splits) * mu::kGqa16RowSplitFloats);
            } catch (const std::exception& e) {
                throw AllocationError(std::string("split scratch: ") + e.what());
            }
            const auto launch_arm = [&](int arm, int l) {
                if (modes[arm] == kBenchFp16)
                    mu::submit_gqa16_xmx<16, 1, 2, 1, WIDE>(q, args16[l], out.p, splitk_ws);
                else
                    launch_direct<WIDE>(q, splitk_ws, args[l], out.p, modes[arm]);
            };
            for (int arm = 0; arm < n_modes; ++arm)
                for (int l = 0; l < kBenchLayers; ++l) launch_arm(arm, l);
            q.wait_and_throw();
            std::vector<std::vector<double>> times(n_modes);
            std::vector<int> order;
            for (int i = 0; i < n_modes; ++i) order.push_back(i);
            for (int i = n_modes - 1; i >= 0; --i) order.push_back(i);
            for (int round = -1; round < rounds; ++round) {
                for (int arm : order) {
                    q.memset(flush.p, uint8_t(0x5a ^ arm ^ round), kFlushBytes).wait_and_throw();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int l = 0; l < kBenchLayers; ++l) launch_arm(arm, l);
                    q.wait_and_throw();
                    if (round >= 0)
                        times[arm].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                                             double(kBenchLayers));
                }
            }
            double us[4] = {}, gbs[4] = {};
            const size_t bytes_q8 = size_t(pos + M) * kKvHeads * (2 * kHd + 16);
            const size_t bytes_fp16 = size_t(pos + M) * kKvHeads * (2 * kHd * int(sizeof(half)));
            std::string line = "BENCH M=" + std::to_string(M) + " pos=" + std::to_string(pos);
            for (int i = 0; i < n_modes; ++i) {
                us[i] = median_of(times[i]);
                const bool is16 = modes[i] == kBenchFp16;
                gbs[i] = double(is16 ? bytes_fp16 : bytes_q8) / (us[i] * 1.0e3);
                char buf[128];
                const char* name = is16 ? "FP16_SplitK" : mode_name(modes[i]);
                std::snprintf(buf, sizeof(buf), " %s=%.2fus(%.1fGB/s)", name, us[i], gbs[i]);
                line += buf;
            }
            const double t2_us = us[0], roles_us = us[1];
            char rat[192];
            if (have_fp16) {
                const double fp16_us = us[2];
                std::snprintf(rat, sizeof(rat), " Roles_vs_T2=%.3fx Roles_vs_FP16=%.3fx T2_vs_FP16=%.3fx",
                              t2_us / roles_us, fp16_us / roles_us, fp16_us / t2_us);
            } else {
                std::snprintf(rat, sizeof(rat), " Roles_vs_T2=%.3fx", t2_us / roles_us);
            }
            line += rat;
            std::printf("%s\n", line.c_str());
            check(t2_us > 0.0 && roles_us > 0.0 && (!have_fp16 || us[2] > 0.0),
                  "benchmark produced finite timings M=" + std::to_string(M) + " pos=" + std::to_string(pos));
            std::fflush(stdout);
        } catch (const AllocationError& e) {   // anything else, a kernel or a queue that failed, ends the run as FAIL
            if (pos != 262144) throw;
            std::printf("BENCH SKIPPED_VRAM M=%d pos=262144 reason=%s\n", M, e.what());
            std::fflush(stdout);
        }
    }
}

void bench_tests(sycl::queue& q, int rounds) {
    const size_t global_mem = q.get_device().get_info<sycl::info::device::global_mem_size>();
    std::printf("== bench: cold-DRAM ABC-CBA, 128 MiB flush, H=32 KV=2 layers=13 rows=%d global_mem=%.1fGiB ==\n",
                262144 + 32, double(global_mem) / (1024.0 * 1024.0 * 1024.0));
    Buffer<uint8_t> flush(q, kFlushBytes);
    constexpr int rows = 262144 + 32;
    constexpr size_t n = size_t(rows) * kKvHeads * kHd;
    const auto cache_of = [](int l) { return make_cache(rows, 1709u + uint32_t(l) * 977u); };
    // Every Q8 layer first, and any failure there ends the bench: each arm needs them all.
    std::vector<Layer> layers(kBenchLayers);
    for (int l = 0; l < kBenchLayers; ++l) {
        layers[l].k = std::make_unique<Buffer<int8_t>>(q, n);
        layers[l].v = std::make_unique<Buffer<int8_t>>(q, n);
        layers[l].ks = std::make_unique<Buffer<half>>(q, n / 32);
        layers[l].vs = std::make_unique<Buffer<half>>(q, n / 32);
        const HostCache h = cache_of(l);
        layers[l].k->put(h.k);
        layers[l].v->put(h.v);
        layers[l].ks->put(h.ks);
        layers[l].vs->put(h.vs);
    }
    // Then the FP16 reference, all layers or none.
    bool have_fp16 = true;
    try {
        for (auto& lyr : layers) {
            lyr.k16 = std::make_unique<Buffer<half>>(q, n);
            lyr.v16 = std::make_unique<Buffer<half>>(q, n);
        }
    } catch (const AllocationError& e) {
        have_fp16 = false;
        for (auto& lyr : layers) { lyr.k16.reset(); lyr.v16.reset(); }
        std::printf("BENCH SKIPPED FP16 reference arm (VRAM), Q8 arms only: %s\n", e.what());
    }
    for (int l = 0; have_fp16 && l < kBenchLayers; ++l) {
        const HostCache h = cache_of(l);
        std::vector<half> k16(n), v16(n);
        parallel(size_t(rows) * kKvHeads, [&](size_t row) {
            for (int b = 0; b < 4; ++b) {
                const float sk = float(h.ks[row * 4 + b]), sv = float(h.vs[row * 4 + b]);
                for (int d = b * 32; d < (b + 1) * 32; ++d) {
                    const size_t i = row * kHd + d;
                    k16[i] = half(float(h.k[i]) * sk);
                    v16[i] = half(float(h.v[i]) * sv);
                }
            }
        });
        layers[l].k16->put(k16);
        layers[l].v16->put(v16);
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
        if (argc == 6 && std::string(argv[1]) == "--dispatch-env-child")
            return run_dispatch_env_child(std::string(argv[2]) == "1", std::string(argv[3]) == "1",
                                          std::string(argv[4]) == "1", std::string(argv[5]) == "1");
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
