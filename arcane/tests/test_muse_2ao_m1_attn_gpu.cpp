// Wave-2AO Track B: decoupled M=1 Q8_0 GQA16 attention gate for Lever #1 (EsimdGqa16M1S8Kernel) vs
// EsimdGqa16SplitKQ8Roles and an FP64 CPU two-pass softmax reference. Decoupled from muse_glimmer_graph.hpp.
// Budget: <45s AOT compile, <30 kernels instantiated by this TU (Roles<false>, M1S8, GqaSplitKMergeKernel<128>; zero custom kernels).
//
// Canonical build (after Track A's EsimdGqa16M1S8Kernel is present in muse_glimmer_gqa16_decode.hpp):
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Wno-unknown-pragmas -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31 -Iarcane/include -Iarcane/include/kernels/attention -Iarcane/include/kernels/quant arcane/tests/test_muse_2ao_m1_attn_gpu.cpp -o /tmp/test_muse_2ao_m1_attn_gpu
// Before Track A lands, build Roles-only with -DB70_W2AO_M1S8_READY=0 --baseline-only.
// Optional 512K matrix point: -DB70_W2AO_TEST_512K=1 (default positions are 0,127,2048,65535,131072,262144).
// Optional heavy sweep: -DB70_W2AO_SWEEP=1 plus runtime --sweep.
//
// Modes:
//   (default)   Correctness matrix: pos x {global window=0, SWA window=2048} x splits={64,128,256}, plus non-finite /
//               Inf / NaN / poisoned-scale edge cases. M=1, H=32, KV=2, HD=128.
//   --bench     Cold-DRAM ABBA (0->1->1->0) of Roles (splits<=16) vs M1S8 (splits=64/128/256) at 131K and 262K
//               (13 global-layer burst, L2 flush outside timed window, high-entropy PRNG KV against FlatCCS),
//               reporting effective GB/s, relL2 and max_abs against FP64.
//   --baseline-only  Allow running without M1S8 (prints explicit SKIPPED lines).

#ifndef B70_MUSE_KQ_NO_EXACT
#define B70_MUSE_KQ_NO_EXACT 1
#endif
#include "../src/models/muse_glimmer_gqa16_decode.hpp"

#ifndef B70_W2AO_M1S8_READY
#define B70_W2AO_M1S8_READY 1
#endif

#include <cstdio>

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() {
    std::printf("GPU_MUSE_2AO_M1_ATTN SKIPPED (B70_SHARED_HOST_ONLY or B70_XE_LPG)\n");
    return 0;
}
#else

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mu = b70::muse;
using half = sycl::half;

namespace {

constexpr int kHd = 128, kHeads = 32, kKvHeads = 2;
constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr double kRelGateM1S8 = 2.5e-2;          // M1S8 quantizes Q for s8 DPAS (~5e-3 typical; 2.5e-2 catches indexing bugs)
constexpr double kRelGateRoles = 4.0e-3;         // Roles Q8 KV dequant relL2 vs exact dequant oracle is ~3.5e-4
constexpr double kRelGateEdgeScale = 8.0e-2;     // extreme finite scales (>512 / subnormal) sharpen softmax trees
constexpr size_t kGuardFloats = 64;
constexpr uint32_t kGuardBits = 0x5a5a5a5au;

uint64_t checks = 0, failures = 0, skipped = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 100) std::printf("FAIL %s\n", what.c_str());
}

template <class F>
void parallel(size_t n, F f) {
    if (!n) return;
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) pool.emplace_back([=] { for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) f(i); });
    for (auto& t : pool) t.join();
}

uint32_t mix32(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
uint64_t mix64(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
float uniform01(uint32_t v) { return (float(mix32(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}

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
    if (!p) throw AllocationError("device allocation failed");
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
    void put(const T* src, size_t count) {
        if (count > n) throw std::logic_error("Buffer::put overflow");
        if (count) q.memcpy(p, src, count * sizeof(T)).wait_and_throw();
    }
    void put(const std::vector<T>& v) { put(v.data(), v.size()); }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        if (count) q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
    void fill_pattern(uint32_t bits, size_t count) {
        std::vector<T> tmp(count);
        static_assert(sizeof(T) == 4, "fill_pattern is for float guard buffers");
        for (size_t i = 0; i < count; ++i) std::memcpy(tmp.data() + i, &bits, 4);
        put(tmp.data(), count);
    }
};

// Host Q8_0 KV cache in the exact plane layout consumed by Roles / M1S8:
// K, V: [rows, 2 KV heads, 128] int8; Ksc, Vsc: [rows, 2 KV heads, 4 groups of 32] FP16.
struct HostQ8Cache {
    std::vector<int8_t> k, v;
    std::vector<half> ks, vs;
    size_t rows = 0;
};

HostQ8Cache make_cache(int rows, uint32_t seed, bool bench_entropy = false) {
    HostQ8Cache h;
    h.rows = size_t(rows);
    const size_t n = size_t(rows) * kKvHeads * kHd;
    h.k.resize(n);
    h.v.resize(n);
    h.ks.resize(n / 32);
    h.vs.resize(n / 32);
    parallel(size_t(rows) * kKvHeads, [&](size_t row) {
        for (int d = 0; d < kHd; ++d) {
            const size_t i = row * kHd + d;
            if (bench_entropy) {
                h.k[i] = int8_t(int32_t(mix32(uint32_t(i) ^ seed) & 255u) - 128);
                h.v[i] = int8_t(int32_t(mix32(uint32_t(i) ^ (seed + 0x9e3779b9u)) & 255u) - 128);
            } else {
                h.k[i] = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 3u + seed), -127.0f, 127.0f));
                h.v[i] = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 3u + seed + 7u), -127.0f, 127.0f));
            }
        }
        for (int b = 0; b < 4; ++b) {
            const size_t i = row * 4 + b;
            h.ks[i] = half(0.012f + 0.022f * uniform01(uint32_t(i) * 2u + seed));
            h.vs[i] = half(0.012f + 0.022f * uniform01(uint32_t(i) * 2u + seed + 0x1234u));
        }
    });
    return h;
}

std::vector<float> make_queries(int M, uint32_t seed) {
    std::vector<float> q(size_t(M) * kHeads * kHd);
    parallel(q.size(), [&](size_t i) { q[i] = 0.5f * normal(uint32_t(i) * 3u + seed); });
    return q;
}

// Exact M=1 linear visibility (meta == nullptr): keys [start, end) with end = kv_pos + 1.
void visible_range(int kv_pos, int swa_window, int& start, int& end) {
    end = kv_pos + 1;
    start = swa_window > 0 ? std::max(0, end - swa_window) : 0;
}

double dequant_code_f64(int8_t code, half sc) {
    return double(code) * double(float(sc));
}

// Two-pass FP64 softmax reference over the exact Q8_0 codes and their FP16 scale values.
// Parallel over the 32 query heads; per-thread score scratch reused across heads.
std::vector<float> reference_m1_f64(const HostQ8Cache& h, const std::vector<float>& q, int kv_pos, int swa_window) {
    int start = 0, end = 0;
    visible_range(kv_pos, swa_window, start, end);
    const size_t nkeys = size_t(end - start);
    std::vector<float> out(size_t(kHeads) * kHd, 0.0f);
    parallel(kHeads, [&](size_t head_idx) {
        const int head = int(head_idx);
        const int kvh = head / (kHeads / kKvHeads);  // 16 query heads per KV head
        const float* qh = q.data() + size_t(head) * kHd;
        std::vector<double> scores(nkeys);
        double top = -std::numeric_limits<double>::infinity();
        bool any_nan = false;
        for (size_t t = 0; t < nkeys; ++t) {
            const size_t row = size_t(start) + t;
            const size_t base = (row * kKvHeads + size_t(kvh)) * kHd;
            double dot = 0.0;
            for (int d = 0; d < kHd; ++d)
                dot += double(qh[d]) * dequant_code_f64(h.k[base + d], h.ks[(row * kKvHeads + size_t(kvh)) * 4 + size_t(d / 32)]);
            const double s = dot * double(kScale);
            scores[t] = s;
            if (std::isnan(s)) any_nan = true;
            else if (s > top) top = s;
        }
        float* oh = out.data() + size_t(head) * kHd;
        if (any_nan || nkeys == 0) {
            std::fill(oh, oh + kHd, std::numeric_limits<float>::quiet_NaN());
            return;
        }
        double sum = 0.0;
        std::vector<double> acc(kHd, 0.0);
        for (size_t t = 0; t < nkeys; ++t) {
            const size_t row = size_t(start) + t;
            const double w = std::exp(scores[t] - top);
            sum += w;
            for (int d = 0; d < kHd; ++d)
                acc[d] += w * dequant_code_f64(h.v[(row * kKvHeads + size_t(kvh)) * kHd + d],
                                               h.vs[(row * kKvHeads + size_t(kvh)) * 4 + size_t(d / 32)]);
        }
        for (int d = 0; d < kHd; ++d) oh[d] = float(sum != 0.0 ? acc[d] / sum : std::numeric_limits<double>::quiet_NaN());
    });
    return out;
}

struct Cmp {
    double rel_l2 = std::numeric_limits<double>::infinity();
    double max_abs = std::numeric_limits<double>::infinity();
    size_t ref_nonfinite = 0, got_nonfinite = 0, nonfinite_mismatch = 0;
};

Cmp compare_f64_ref(const std::vector<float>& got, const std::vector<float>& ref) {
    Cmp c{};
    if (got.size() != ref.size() || got.empty()) return c;
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const bool rf = std::isfinite(ref[i]), gf = std::isfinite(got[i]);
        c.ref_nonfinite += rf ? 0 : 1;
        c.got_nonfinite += gf ? 0 : 1;
        if (rf != gf) ++c.nonfinite_mismatch;
        if (!rf || !gf) continue;
        const double e = std::abs(double(got[i]) - double(ref[i]));
        num += e * e;
        den += double(ref[i]) * double(ref[i]);
        mx = std::max(mx, e);
    }
    if (c.nonfinite_mismatch == 0 && (c.ref_nonfinite > 0)) {
        // Both non-finite at the same slots: compare the jointly finite slots.
        c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        c.max_abs = mx;
    } else if (c.nonfinite_mismatch == 0 && c.ref_nonfinite == 0) {
        c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        c.max_abs = mx;
    }
    return c;
}

Cmp compare_floats(const std::vector<float>& got, const std::vector<float>& other) {
    return compare_f64_ref(got, other);
}

struct DeviceCase {
    sycl::queue& q;
    Buffer<float> q_buf, out_buf, parts_buf;
    size_t parts_cap_floats = 0;

    explicit DeviceCase(sycl::queue& q)
        : q(q), q_buf(q, size_t(kHeads) * kHd), out_buf(q, size_t(kHeads) * kHd + kGuardFloats),
          parts_buf(q, size_t(kHeads) * 256 * mu::kGqa16RowSplitFloats + kGuardFloats),
          parts_cap_floats(size_t(kHeads) * 256 * mu::kGqa16RowSplitFloats) {}

    mu::GqaXmxQ8Args make_args(const mu::GqaQ8Cache& c, int kv_pos, int swa_window, int splits, float* po, float* ms) const {
        mu::GqaXmxArgs g{};
        g.M = 1;
        g.kv_pos = kv_pos;
        if (!mu::gqa16_xmx_geometry(g, swa_window, static_cast<const mu::TreeDeviceMeta*>(nullptr)))
            throw std::runtime_error("gqa16_xmx_geometry refused M=1 call");
        mu::GqaXmxQ8Args a{};
        a.Q = q_buf.p;
        a.K = c.k; a.V = c.v; a.Ksc = c.k_sc; a.Vsc = c.v_sc;
        a.out = po; a.ms = ms;
        a.M = 1; a.kv_pos = kv_pos; a.splits = splits;
        a.lo = g.lo; a.prefix = g.prefix; a.window = g.window;
        a.n_heads = kHeads; a.n_kv_heads = kKvHeads;
        a.scale = kScale;
        a.depth = g.depth;
        a.see0 = g.see0; a.see1 = g.see1; a.see2 = g.see2; a.see3 = g.see3;
        return a;
    }

    void check_guards(const std::string& tag) {
        const auto out_all = out_buf.get(kHeads * kHd + kGuardFloats);
        bool ok = true;
        for (size_t i = 0; i < kGuardFloats; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &out_all[size_t(kHeads) * kHd + i], 4);
            if (bits != kGuardBits) ok = false;
        }
        check(ok, tag + ": output guard canary intact");

        const size_t used_parts = parts_buf.n - kGuardFloats;
        const auto p_all = parts_buf.get(used_parts + kGuardFloats);
        bool pok = true;
        for (size_t i = 0; i < kGuardFloats; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &p_all[used_parts + i], 4);
            if (bits != kGuardBits) pok = false;
        }
        check(pok, tag + ": partial scratch guard canary intact");
    }

    void reset_guards() {
        const float sent = [] { uint32_t b = kGuardBits; float f = 0; std::memcpy(&f, &b, 4); return f; }();
        std::vector<float> tail(kGuardFloats, sent);
        q.memcpy(out_buf.p + size_t(kHeads) * kHd, tail.data(), tail.size() * sizeof(float)).wait_and_throw();
        q.memcpy(parts_buf.p + parts_cap_floats, tail.data(), tail.size() * sizeof(float)).wait_and_throw();
    }

    // Roles baseline with splits <= 16 (fit_splits cap), partials + GqaSplitKMergeKernel<128>.
    void run_roles(const mu::GqaXmxQ8Args& a, int req_splits, std::vector<float>& out_vals, int& used_splits) {
        using Roles = mu::EsimdGqa16SplitKQ8Roles<false>;
        auto b = a;
        b.splits = req_splits;
        used_splits = Roles::fit_splits(b);
        b.splits = used_splits;
        float* po = parts_buf.p;
        float* ms = po + size_t(kHeads) * size_t(used_splits) * kHd;
        b.out = b.splits > 1 ? po : out_buf.p;
        b.ms = b.splits > 1 ? ms : nullptr;
        reset_guards();
        const sycl::nd_range<3> range = Roles::range(b);
        q.parallel_for(range, Roles{b});
        if (b.splits > 1) {
            q.parallel_for(sycl::nd_range<1>(size_t(b.M) * b.n_heads * 16, size_t(b70::detail::kGqaSplitkNsg) * 16),
                           b70::detail::GqaSplitKMergeKernel<128>{b.out, b.ms, out_buf.p, b.n_heads, b.splits});
        }
        out_vals = out_buf.get(size_t(kHeads) * kHd);
    }

#if B70_W2AO_M1S8_READY
    // TODO(w2ao-wire): Align with Track A's final EsimdGqa16M1S8Kernel submission in muse_glimmer_gqa16_decode.hpp.
    // Assumed contract (mirrors Roles partial layout so GqaSplitKMergeKernel<128> runs unchanged):
    //   - struct b70::muse::EsimdGqa16M1S8Kernel (default template args or <...>) taking GqaXmxQ8Args a;
    //   - static range(a) returning sycl::nd_range<3> (or parallel_for shape compatible with a.splits);
    //   - partials written to a.out as [head * a.splits + sp][128] FP32 and a.ms as [head * a.splits + sp][2]
    //     with NATURAL-LOG max (ms[s*2]) and mass (ms[s*2+1]) like Roles (`top *= kLn2`) so Merge's exp() matches;
    //   - a.splits = splits_req (64/128/256); empty splits write mass 0 (merge skips ms[s*2+1] <= 0).
    // If Opus ships a launcher instead of a public range(a), replace ONLY this helper's body (e.g. one call to
    // launch_gqa16_m1_s8(q, a, po, ms, out_buf.p)). Keep merge here for apples-to-apples partial+merge timing.
    void run_m1s8(const mu::GqaXmxQ8Args& a_in, int splits_req, std::vector<float>& out_vals) {
        if (splits_req < 1 || splits_req > mu::kGqa16M1MaxSplits)
            throw std::invalid_argument("run_m1s8: splits_req out of 1..kGqa16M1MaxSplits");
        const size_t need = size_t(kHeads) * size_t(splits_req) * mu::kGqa16RowSplitFloats;
        if (need > parts_cap_floats)
            throw std::overflow_error("run_m1s8: split-K scratch capacity exceeded");
        auto a = a_in;
        a.splits = splits_req;
        float* po = parts_buf.p;
        float* ms = po + size_t(kHeads) * size_t(splits_req) * kHd;
        a.out = splits_req > 1 ? po : out_buf.p;
        a.ms = splits_req > 1 ? ms : nullptr;
        reset_guards();
        using M1S8 = b70::muse::EsimdGqa16M1S8Kernel<>;
        q.parallel_for(M1S8::range(a), M1S8{a});
        if (splits_req > 1) {
            q.parallel_for(sycl::nd_range<1>(size_t(a.M) * a.n_heads * 16, size_t(b70::detail::kGqaSplitkNsg) * 16),
                           b70::detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out_buf.p, a.n_heads, a.splits});
        }
        q.wait_and_throw();
        out_vals = out_buf.get(size_t(kHeads) * kHd);
    }
#else
    void run_m1s8(const mu::GqaXmxQ8Args&, int, std::vector<float>&) {
        ++skipped;
        std::printf("SKIPPED M1S8 (compiled with B70_W2AO_M1S8_READY=0)\n");
    }
#endif
};

void run_matrix(sycl::queue& q, bool quick, bool run_m1s8_enabled, bool do_sweep) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
#if !B70_W2AO_M1S8_READY
    (void)run_m1s8_enabled;
#endif
    std::vector<int> positions = quick ? std::vector<int>{0, 127, 2048}
                                       : std::vector<int>{0, 127, 2048, 65535, 131072, 262144};
#ifdef B70_W2AO_TEST_512K
    positions.push_back(524288);
#endif
    const int max_pos = *std::max_element(positions.begin(), positions.end());
    const int rows = max_pos + 2;

    HostQ8Cache host_kv = make_cache(rows, 0x2a0u);
    Buffer<int8_t> dk(q, host_kv.k.size()), dv(q, host_kv.v.size());
    Buffer<half> dks(q, host_kv.ks.size()), dvs(q, host_kv.vs.size());
    dk.put(host_kv.k); dv.put(host_kv.v); dks.put(host_kv.ks); dvs.put(host_kv.vs);
    mu::GqaQ8Cache cache{dk.p, dks.p, dv.p, dvs.p};

    DeviceCase dc(q);

    size_t all_pass_cells = 0, total_cells = 0;

    for (int swa : {0, 2048}) {
        for (int pos : positions) {
            const auto qv = make_queries(1, 0x9000u + uint32_t(pos));
            dc.q_buf.put(qv);
            const auto ref = reference_m1_f64(host_kv, qv, pos, swa);
            const auto roles_splits_vec = std::vector<int>{64, 128, 256};
            std::vector<float> roles_out;
            int roles_splits_used = 0;
            dc.run_roles(dc.make_args(cache, pos, swa, 16, nullptr, nullptr), 16, roles_out, roles_splits_used);
            q.wait_and_throw();
            dc.check_guards("Roles pos=" + std::to_string(pos) + " swa=" + std::to_string(swa));
            const Cmp c_roles = compare_f64_ref(roles_out, ref);
            check(c_roles.nonfinite_mismatch == 0 && c_roles.rel_l2 <= kRelGateRoles,
                  "Roles vs FP64 pos=" + std::to_string(pos) + " swa=" + std::to_string(swa) +
                      " relL2=" + std::to_string(c_roles.rel_l2));

            for (int splits : roles_splits_vec) {
                ++total_cells;
                std::vector<float> m1_out;
                dc.run_m1s8(dc.make_args(cache, pos, swa, splits, nullptr, nullptr), splits, m1_out);
                dc.check_guards("M1S8 pos=" + std::to_string(pos) + " splits=" + std::to_string(splits));
                const Cmp c_m1 = compare_f64_ref(m1_out, ref);
                const Cmp c_mr = compare_floats(m1_out, roles_out);
#if B70_W2AO_M1S8_READY
                const bool ok = run_m1s8_enabled && c_m1.nonfinite_mismatch == 0 && c_m1.rel_l2 <= kRelGateM1S8;
#else
                const bool ok = true;
                ++skipped;
                std::printf("SKIPPED M1S8 cell pos=%d swa=%d splits=%d (baseline-only build)\n", pos, swa, splits);
#endif
                if (ok) ++all_pass_cells;
                check(ok, "M1S8 cell pos=" + std::to_string(pos) + " swa=" + std::to_string(swa) +
                              " splits=" + std::to_string(splits) + " relL2=" + std::to_string(c_m1.rel_l2));
                std::printf("M1_ROW pos=%d swa=%d splits=%d roles_splits=%d "
                            "m1s8_vs_fp64(relL2=%.6e,max_abs=%.6e) roles_vs_fp64(relL2=%.6e,max_abs=%.6e) "
                            "m1s8_vs_roles(relL2=%.6e,max_abs=%.6e) ok=%d\n",
                            pos, swa, splits, roles_splits_used,
                            c_m1.rel_l2, c_m1.max_abs, c_roles.rel_l2, c_roles.max_abs, c_mr.rel_l2, c_mr.max_abs, ok ? 1 : 0);
            }
        }
    }

#ifdef B70_W2AO_SWEEP
    if (do_sweep) {
    // Heavy sweep cells (compile-gated by B70_W2AO_SWEEP): extra positions and split counts.
    const std::vector<int> sweep_pos = {32768, 98304, 196608, 393216};
    const std::vector<int> sweep_splits = {32, 48, 96, 192, 256};
    const int sweep_max = *std::max_element(sweep_pos.begin(), sweep_pos.end());
    HostQ8Cache sweep_kv = make_cache(sweep_max + 2, 0x55a0u);
    Buffer<int8_t> sk(q, sweep_kv.k.size()), sv(q, sweep_kv.v.size());
    Buffer<half> sks(q, sweep_kv.ks.size()), svs(q, sweep_kv.vs.size());
    sk.put(sweep_kv.k); sv.put(sweep_kv.v); sks.put(sweep_kv.ks); svs.put(sweep_kv.vs);
    mu::GqaQ8Cache scache{sk.p, sks.p, sv.p, svs.p};
    for (int swa : {0, 2048}) {
        for (int pos : sweep_pos) {
            const auto qv = make_queries(1, 0x7777u + uint32_t(pos));
            dc.q_buf.put(qv);
            const auto ref = reference_m1_f64(sweep_kv, qv, pos, swa);
            for (int splits : sweep_splits) {
                std::vector<float> m1_out;
                dc.run_m1s8(dc.make_args(scache, pos, swa, splits, nullptr, nullptr), splits, m1_out);
#if B70_W2AO_M1S8_READY
                const Cmp c_m1 = compare_f64_ref(m1_out, ref);
                check(c_m1.nonfinite_mismatch == 0 && c_m1.rel_l2 <= kRelGateM1S8,
                      "sweep M1S8 relL2 pos=" + std::to_string(pos) + " splits=" + std::to_string(splits));
                std::printf("M1_SWEEP pos=%d swa=%d splits=%d relL2=%.6e max_abs=%.6e\n", pos, swa, splits, c_m1.rel_l2, c_m1.max_abs);
#else
                std::printf("SKIPPED M1_SWEEP pos=%d splits=%d (baseline-only build)\n", pos, splits);
#endif
            }
        }
    }
    }
#else
    (void)do_sweep;
#endif

    // ---- Non-finite / NaN / Inf / poisoned-scale edge cases at compact positions ----
    const int epos = 1024;  // 1025 tokens per KV head; enough blocks/splits to cross non-trivial boundaries
    const int erows = epos + 2;
    const auto q_base = make_queries(1, 0xed9eu);

    struct EdgeKind { const char* name; int kind; };
    // kind 1: large finite scales (512, 1024, 4096, just-below 511.5), negative scales, subnormal & +-0 scales (all finite ref)
    // kind 2: explicit Inf/NaN in K/V scales, and NaN/Inf in Q (non-finite classification + canary gate, ref-finite => gpu-finite)
    const std::vector<EdgeKind> kinds = {
        {"finite_poison_scales", 1}, {"nonfinite_inf_nan_scales", 2}, {"nonfinite_q", 3},
    };
    for (const auto& ek : kinds) {
        HostQ8Cache eh = make_cache(erows, 0x12345u);
        auto eq = q_base;
        if (ek.kind == 1) {
            for (size_t r = 0; r < eh.rows; ++r) {
                for (int kvh = 0; kvh < kKvHeads; ++kvh) {
                    for (int b = 0; b < 4; ++b) {
                        const size_t idx = (r * kKvHeads + size_t(kvh)) * 4 + size_t(b);
                        if ((r % 7) == 0 && b == 0) eh.ks[idx] = half(512.0f);
                        if ((r % 11) == 0 && b == 1) eh.ks[idx] = half(1024.0f);
                        if ((r % 13) == 0 && b == 2) eh.vs[idx] = half(4096.0f);
                        if ((r % 17) == 0 && b == 3) eh.vs[idx] = half(-32.0f);  // negative scale
                        if ((r % 19) == 0 && b == 0) eh.vs[idx] = half(0.0f);
                        if ((r % 23) == 0 && b == 1) eh.ks[idx] = half(-0.0f);
                        if ((r % 29) == 0 && b == 2) {
                            uint16_t sub = 0x0001u;
                            std::memcpy(&eh.ks[idx], &sub, 2);  // smallest positive FP16 subnormal
                        }
                    }
                }
            }
        } else if (ek.kind == 2) {
            for (size_t r = 0; r < eh.rows; r += 37) {
                eh.ks[(r * kKvHeads) * 4] = half(std::numeric_limits<float>::infinity());
                eh.vs[(r * kKvHeads + 1) * 4 + 2] = half(-std::numeric_limits<float>::infinity());
            }
            for (size_t r = 18; r < eh.rows; r += 53) {
                uint16_t qnan = 0x7e00u;
                std::memcpy(&eh.ks[(r * kKvHeads + 1) * 4 + 1], &qnan, 2);
                std::memcpy(&eh.vs[(r * kKvHeads) * 4], &qnan, 2);
            }
        } else {
            eq[0 * kHd + 5] = std::numeric_limits<float>::quiet_NaN();
            eq[1 * kHd + 33] = std::numeric_limits<float>::infinity();
            eq[31 * kHd + 127] = -std::numeric_limits<float>::infinity();
        }

        Buffer<int8_t> ek_buf(q, eh.k.size()), ev_buf(q, eh.v.size());
        Buffer<half> eks_buf(q, eh.ks.size()), evs_buf(q, eh.vs.size());
        ek_buf.put(eh.k); ev_buf.put(eh.v); eks_buf.put(eh.ks); evs_buf.put(eh.vs);
        mu::GqaQ8Cache ec{ek_buf.p, eks_buf.p, ev_buf.p, evs_buf.p};
        dc.q_buf.put(eq);
        const auto eref = reference_m1_f64(eh, eq, epos, 0);
        std::vector<float> roles_out, m1_out;
        int r_used = 0;
        dc.run_roles(dc.make_args(ec, epos, 0, 16, nullptr, nullptr), 16, roles_out, r_used);
        q.wait_and_throw();
        dc.check_guards(std::string(ek.name) + " Roles");
        const Cmp cr = compare_f64_ref(roles_out, eref);

        for (int splits : {64, 128, 256}) {
            dc.run_m1s8(dc.make_args(ec, epos, 0, splits, nullptr, nullptr), splits, m1_out);
            dc.check_guards(std::string(ek.name) + " M1S8");
            const Cmp cm = compare_f64_ref(m1_out, eref);
            const Cmp cmr = compare_floats(m1_out, roles_out);
#if B70_W2AO_M1S8_READY
            // Gate: every element where FP64 ref is finite must be finite on GPU (nonfinite_mismatch check includes the reverse,
            // so count ref-finite -> gpu-nonfinite separately for strictness on poisoned V scales where kernels may differ).
            size_t ref_finite_gpu_bad = 0;
            for (size_t i = 0; i < eref.size(); ++i)
                if (std::isfinite(eref[i]) && !std::isfinite(m1_out[i])) ++ref_finite_gpu_bad;
            bool ok = (ref_finite_gpu_bad == 0) && (cm.nonfinite_mismatch == 0);
            if (ek.kind == 1) ok = ok && (cm.rel_l2 <= kRelGateEdgeScale);
            check(ok, std::string("edge ") + ek.name + " splits=" + std::to_string(splits));
            std::printf("M1_EDGE name=%s splits=%d m1s8_vs_fp64(relL2=%.6e,max_abs=%.6e,nan_ref=%zu,nan_got=%zu,mm=%zu,ref_fin_gpu_bad=%zu) "
                        "roles_vs_fp64(relL2=%.6e,nan_got=%zu,mm=%zu) m1s8_vs_roles(relL2=%.6e,max_abs=%.6e) ok=%d\n",
                        ek.name, splits, cm.rel_l2, cm.max_abs, cm.ref_nonfinite, cm.got_nonfinite, cm.nonfinite_mismatch,
                        ref_finite_gpu_bad, cr.rel_l2, cr.got_nonfinite, cr.nonfinite_mismatch, cmr.rel_l2, cmr.max_abs, ok ? 1 : 0);
#else
            std::printf("SKIPPED M1_EDGE name=%s splits=%d (baseline-only build; Roles relL2=%.6e nan_got=%zu)\n",
                        ek.name, splits, cr.rel_l2, cr.got_nonfinite);
            ++skipped;
#endif
        }
    }
    check(all_pass_cells == total_cells, "M1_MATRIX_SUMMARY full cell pass coverage");
    // Direct production launcher smoke (exercises try_launch_gqa16_m1_s8 + gqa16_m1_auto_splits + workspace).
    {
        HostQ8Cache lk = make_cache(65536 + 2, 0x99aau);
        Buffer<int8_t> lk_k(q, lk.k.size()), lk_v(q, lk.v.size());
        Buffer<half> lk_ks(q, lk.ks.size()), lk_vs(q, lk.vs.size());
        lk_k.put(lk.k); lk_v.put(lk.v); lk_ks.put(lk.ks); lk_vs.put(lk.vs);
        const auto lq = make_queries(1, 0x99bbu);
        dc.q_buf.put(lq);
        dc.reset_guards();
        const mu::GqaQ8Cache lc{lk_k.p, lk_ks.p, lk_v.p, lk_vs.p};
        const bool launched = mu::try_launch_gqa16_m1_s8(q, splitk_ws, dc.q_buf.p, lc, dc.out_buf.p, 65536, kHeads, kKvHeads, kHd,
                                                         kScale, 0, 0);
        q.wait_and_throw();
        check(launched, "try_launch_gqa16_m1_s8 auto splits=0 launched");
        const auto lout = dc.out_buf.get(size_t(kHeads) * kHd);
        const auto lref = reference_m1_f64(lk, lq, 65536, 0);
        const Cmp cl = compare_f64_ref(lout, lref);
        check(cl.nonfinite_mismatch == 0 && cl.rel_l2 <= kRelGateM1S8,
              "try_launch_gqa16_m1_s8 auto splits relL2=" + std::to_string(cl.rel_l2));
    }
    std::printf("M1_MATRIX_SUMMARY cells=%zu pass_cells=%zu skipped=%llu\n", total_cells, all_pass_cells,
                (unsigned long long)skipped);
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void run_bench(sycl::queue& q, int rounds) {
#if !B70_W2AO_M1S8_READY
    std::printf("SKIPPED --bench M1S8 arms (B70_W2AO_M1S8_READY=0); Roles baseline only\n");
#endif
    constexpr int kBenchLayers = 13;
    constexpr size_t kFlushBytes = size_t(128) << 20;
    Buffer<uint8_t> flush(q, kFlushBytes);
    q.memset(flush.p, 0x5a, kFlushBytes).wait_and_throw();

    for (int pos : {131072, 262144}) {
        const int rows = pos + 1;
        const size_t layer_codes = size_t(rows) * kKvHeads * kHd;
        const size_t layer_scales = layer_codes / 32;

        std::vector<std::unique_ptr<Buffer<int8_t>>> dk(kBenchLayers), dv(kBenchLayers);
        std::vector<std::unique_ptr<Buffer<half>>> dks(kBenchLayers), dvs(kBenchLayers);
        std::vector<HostQ8Cache> host_layers;
        host_layers.reserve(kBenchLayers);
        for (int l = 0; l < kBenchLayers; ++l) {
            HostQ8Cache h = make_cache(rows, 0xb000u + uint32_t(l) * 977u, true);  // incompressible codes for FlatCCS
            dk[l] = std::make_unique<Buffer<int8_t>>(q, layer_codes);
            dv[l] = std::make_unique<Buffer<int8_t>>(q, layer_codes);
            dks[l] = std::make_unique<Buffer<half>>(q, layer_scales);
            dvs[l] = std::make_unique<Buffer<half>>(q, layer_scales);
            dk[l]->put(h.k); dv[l]->put(h.v); dks[l]->put(h.ks); dvs[l]->put(h.vs);
            host_layers.push_back(std::move(h));
        }
        DeviceCase dc(q);
        const auto qv = make_queries(1, 0xbeefu + uint32_t(pos));
        dc.q_buf.put(qv);

        // Arms: 0 = Roles(splits<=16), 1 = M1S8(64), 2 = M1S8(128), 3 = M1S8(256).
        const std::vector<int> m1_splits = {64, 128, 256};
        const size_t kv_bytes_per_layer = size_t(rows) * kKvHeads * (2 * kHd + 16);

        // Pre-check accuracy on layer 0 (outside timing).
        const auto ref0 = reference_m1_f64(host_layers[0], qv, pos, 0);
        std::vector<float> roles0, tmp;
        int roles_used = 0;
        dc.run_roles(dc.make_args({dk[0]->p, dks[0]->p, dv[0]->p, dvs[0]->p}, pos, 0, 16, nullptr, nullptr), 16, roles0, roles_used);
        q.wait_and_throw();
        const Cmp cr0 = compare_f64_ref(roles0, ref0);
        check(cr0.nonfinite_mismatch == 0 && cr0.rel_l2 <= kRelGateRoles, "bench Roles layer0 relL2");
        for (int splits : m1_splits) {
            dc.run_m1s8(dc.make_args({dk[0]->p, dks[0]->p, dv[0]->p, dvs[0]->p}, pos, 0, splits, nullptr, nullptr), splits, tmp);
#if B70_W2AO_M1S8_READY
            const Cmp cm = compare_f64_ref(tmp, ref0);
            check(cm.nonfinite_mismatch == 0 && cm.rel_l2 <= kRelGateM1S8, "bench M1S8 layer0 relL2");
            std::printf("M1_BENCH_ACC pos=%d arm=M1S8_%d relL2=%.6e max_abs=%.6e roles_relL2=%.6e roles_max_abs=%.6e\n",
                        pos, splits, cm.rel_l2, cm.max_abs, cr0.rel_l2, cr0.max_abs);
#else
            std::printf("SKIPPED M1_BENCH_ACC pos=%d splits=%d\n", pos, splits);
#endif
        }

        const auto launch_pair = [&](int arm, int m1_splits_sel) {
            for (int l = 0; l < kBenchLayers; ++l) {
                const mu::GqaQ8Cache c{dk[l]->p, dks[l]->p, dv[l]->p, dvs[l]->p};
                if (arm == 0) {
                    auto a = dc.make_args(c, pos, 0, 16, nullptr, nullptr);
                    a.splits = roles_used;
                    a.out = dc.parts_buf.p;
                    a.ms = a.out + size_t(kHeads) * size_t(a.splits) * kHd;
                    const sycl::nd_range<3> range = mu::EsimdGqa16SplitKQ8Roles<false>::range(a);
                    q.parallel_for(range, mu::EsimdGqa16SplitKQ8Roles<false>{a});
                    q.parallel_for(sycl::nd_range<1>(size_t(a.M) * a.n_heads * 16, size_t(b70::detail::kGqaSplitkNsg) * 16),
                                   b70::detail::GqaSplitKMergeKernel<128>{a.out, a.ms, dc.out_buf.p, a.n_heads, a.splits});
                } else {
#if B70_W2AO_M1S8_READY
                    auto a = dc.make_args(c, pos, 0, m1_splits_sel, nullptr, nullptr);
                    a.out = dc.parts_buf.p;
                    a.ms = a.out + size_t(kHeads) * size_t(m1_splits_sel) * kHd;
                    using M1S8 = b70::muse::EsimdGqa16M1S8Kernel<>;
                    q.parallel_for(M1S8::range(a), M1S8{a});  // TODO(w2ao-wire): keep aligned with run_m1s8 above
                    q.parallel_for(sycl::nd_range<1>(size_t(a.M) * a.n_heads * 16, size_t(b70::detail::kGqaSplitkNsg) * 16),
                                   b70::detail::GqaSplitKMergeKernel<128>{a.out, a.ms, dc.out_buf.p, a.n_heads, a.splits});
#endif
                }
            }
        };

        for (int si = 0; si < int(m1_splits.size()); ++si) {
#if !B70_W2AO_M1S8_READY
            (void)launch_pair; (void)si;
            continue;
#else
            const int ms_sel = m1_splits[si];
            std::vector<double> t_roles, t_m1;
            // Warmup round outside measurement.
            launch_pair(0, ms_sel); launch_pair(1, ms_sel); q.wait_and_throw();
            for (int r = 0; r < rounds; ++r) {
                // Preregistered ABBA: 0 -> 1 -> 1 -> 0 per round.
                const int order[4] = {0, 1, 1, 0};
                for (int step = 0; step < 4; ++step) {
                    const int arm = order[step];
                    // Flush L2 before the 13-layer burst so every rep starts from cold cache lines.
                    q.memset(flush.p, uint8_t(0x5a ^ (r * 4 + step)), kFlushBytes).wait_and_throw();
                    const auto t0 = std::chrono::steady_clock::now();
                    launch_pair(arm, ms_sel);
                    q.wait_and_throw();
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / double(kBenchLayers);
                    if (arm == 0) t_roles.push_back(us); else t_m1.push_back(us);
                }
            }
            const double u_roles = median_of(t_roles), u_m1 = median_of(t_m1);
            const double gbs_roles = double(kv_bytes_per_layer) / (u_roles * 1e3);
            const double gbs_m1 = double(kv_bytes_per_layer) / (u_m1 * 1e3);
            std::printf("M1_BENCH pos=%d roles_splits<=%d m1s8_splits=%d roles_us=%.2f m1s8_us=%.2f speedup=%.3fx "
                        "roles_gbs=%.2f m1s8_gbs=%.2f ceil_gbs=596.90 m1s8_pct_ceil=%.1f rounds=%d\n",
                        pos, 16, ms_sel, u_roles, u_m1, u_roles / u_m1, gbs_roles, gbs_m1, gbs_m1 / 596.90 * 100.0, rounds);
#endif
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false, sweep = false, baseline_only = false, quick = false;
    int rounds = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") bench = true;
        else if (a == "--sweep") sweep = true;
        else if (a == "--baseline-only") baseline_only = true;
        else if (a == "--quick") quick = true;
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
#if !defined(B70_W2AO_SWEEP)
    if (sweep) {
        std::printf("SKIPPED --sweep: binary was not compiled with -DB70_W2AO_SWEEP\n");
        sweep = false;
    }
#endif
    if (!baseline_only) {
#if !B70_W2AO_M1S8_READY
        std::fprintf(stderr, "B70_W2AO_M1S8_READY=0 compiled without M1S8; pass --baseline-only to run Roles-only explicitly.\n");
        return 2;
#endif
    }

    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("M1S8_READY=%d SWEEP=%d quick=%d bench=%d rounds=%d device=%s\n",
                    B70_W2AO_M1S8_READY, sweep ? 1 : 0, quick ? 1 : 0, bench ? 1 : 0, rounds,
                    q.get_device().get_info<sycl::info::device::name>().c_str());
        if (bench) run_bench(q, rounds);
        else {
            run_matrix(q, quick, B70_W2AO_M1S8_READY != 0, sweep);
            if (!quick) run_bench(q, 1);  // Always run a single-round ABBA spot check unless --quick.
        }
        q.wait_and_throw();
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2AO_M1_ATTN EXCEPTION %s\n", e.what());
        return 1;
    }

    const bool ok = failures == 0;
    std::printf("GPU_MUSE_2AO_M1_ATTN %s checks=%llu failures=%llu skipped=%llu\n",
                ok ? "PASS" : "FAIL", (unsigned long long)checks, (unsigned long long)failures, (unsigned long long)skipped);
    return ok ? 0 : 1;
}
#endif
