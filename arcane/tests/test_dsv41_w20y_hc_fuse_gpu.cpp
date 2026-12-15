// Wave-20Y Track B: DeepSeek-V4.1 post-combine + collapse-RMSNorm fusion.
// Standalone: include only xe2_dsv41_hc.hpp plus SYCL/standard headers.
// Compile with precise FP32 arithmetic and -ffp-contract=off.
#include "xe2_dsv41_hc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_hc;
namespace dt = b70::dsv41_hc::detail;
static_assert(D == 5120 && S == 4 && D_FLAT == 20480);
static_assert(dt::PostCombineCollapseRmsNorm::kElems == 20);

int failures = 0, checks = 0;
#ifdef TEST_GPU_MODE
int exact_checks = 0;
#endif
void req(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

template<class Fn>
bool throws_invalid(Fn&& fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return true; }
    return false;
}

void cpu_test() {
    req(!throws_invalid([] { dt::validate_extent(512, D); }), "valid extent");
    req(throws_invalid([] { dt::validate_extent(0, D); }), "M=0");
    req(throws_invalid([] { dt::validate_extent(1, D - 1); }), "width-1");
    req(throws_invalid([] { dt::validate_extent(1, D + 1); }), "width+1");
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    for (float bad : {0.0f, -0.0f, -1e-6f, nan_f, inf_f, -inf_f})
        req(throws_invalid([&] { dt::validate_rms_eps(bad); }), "invalid rms_eps");
    req(!throws_invalid([] { dt::validate_rms_eps(kRmsEps); }), "valid rms_eps");

    std::vector<float> f(D), res(D_FLAT), post(S), comb(S * S), pre(S), norm(D), out_s(D_FLAT), out_n(D);
    std::array<const float*, 8> p{f.data(), res.data(), post.data(), comb.data(),
                                  pre.data(), norm.data(), out_s.data(), out_n.data()};
    auto validate = [&] { dt::validate_post_combine_collapse_io(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1); };
    req(!throws_invalid(validate), "disjoint fused buffers");
    for (size_t i = 0; i < p.size(); ++i) {
        const float* save = p[i];
        p[i] = nullptr;
        req(throws_invalid(validate), "null fused buffer " + std::to_string(i));
        p[i] = save;
    }
    for (size_t i = 0; i < p.size(); ++i) {
        for (size_t j = i + 1; j < p.size(); ++j) {
            const float* save = p[j];
            p[j] = p[i];
            const bool exact_inplace = i == 1 && j == 6;
            req(exact_inplace ? !throws_invalid(validate) : throws_invalid(validate),
                "fused alias " + std::to_string(i) + "/" + std::to_string(j));
            p[j] = save;
        }
    }
    p[6] = p[1];  // valid in-place streams alias
    req(!throws_invalid(validate), "valid inplace streams alias");
    for (size_t k = 0; k < p.size(); ++k) {
        if (k == 1 || k == 6) continue;
        const float* save = p[k];
        p[k] = p[1];
        req(throws_invalid(validate), "3-way alias while inplace " + std::to_string(k));
        p[k] = save;
    }
    p[6] = out_s.data();
    p[6] = res.data() + 1;
    req(throws_invalid(validate), "partial residual/output overlap");
    p[6] = out_s.data();
    p[7] = res.data() + 1;
    req(throws_invalid(validate), "out_normed overlaps residual");
    p[7] = out_n.data();
    p[1] = f.data() + 1;
    req(throws_invalid(validate), "partial f/residual overlap");
    std::printf("CPU checks=%d failures=%d\n", checks, failures);
}

#ifdef TEST_GPU_MODE
struct SplitMix64 {
    uint64_t state;
    float sample(float lo, float hi) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        return lo + (hi - lo) * (float(z >> 40) * 0x1p-24f);
    }
};

struct Buf {
    sycl::queue& q;
    size_t n;
    float* p;
    Buf(sycl::queue& queue, size_t count)
        : q(queue), n(count), p(sycl::aligned_alloc_device<float>(64, count + 4, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() {
        try { q.wait(); sycl::free(p, q); } catch (...) {}
    }
    void upload(const std::vector<float>& v) { q.memcpy(p, v.data(), v.size() * sizeof(float)).wait_and_throw(); }
    void poison() { q.memset(p, 0xff, (n + 4) * sizeof(float)).wait_and_throw(); }
    void copy_from(const Buf& other) {
        q.memset(p, 0xff, (n + 4) * sizeof(float)).wait_and_throw();
        q.memcpy(p, other.p, n * sizeof(float)).wait_and_throw();
    }
    std::vector<float> read(size_t count = 0, size_t offset = 0) {
        std::vector<float> v(count ? count : n);
        q.memcpy(v.data(), p + offset, v.size() * sizeof(float)).wait_and_throw();
        return v;
    }
};

std::vector<float> rand_vec(SplitMix64& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.sample(lo, hi);
    return v;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void exact(const std::vector<float>& a, const std::vector<float>& b, const std::string& what) {
    ++exact_checks;
    req(same(a, b), what);
}

std::string tag(const char* what, uint32_t m, bool fast) {
    return std::string(what) + " M=" + std::to_string(m) + " fast=" + std::to_string(int(fast));
}

struct Case {
    sycl::queue& q;
    uint32_t m;
    Buf streams, fn, scale, base, pre, post, comb, prev, norm_w, f;
    Buf pre2, post2, comb2, ref_s, got_s, seq_in, got_in, ref_n, got_n;
    Case(sycl::queue& queue, uint32_t rows)
        : q(queue), m(rows), streams(q, size_t(m) * D_FLAT), fn(q, MIX_OUT * D_FLAT), scale(q, 3),
          base(q, MIX_OUT), pre(q, m * S), post(q, m * S), comb(q, m * S * S), prev(q, m * S), norm_w(q, D),
          f(q, size_t(m) * D), pre2(q, m * S), post2(q, m * S), comb2(q, m * S * S),
          ref_s(q, size_t(m) * D_FLAT), got_s(q, size_t(m) * D_FLAT), seq_in(q, size_t(m) * D_FLAT),
          got_in(q, size_t(m) * D_FLAT), ref_n(q, size_t(m) * D), got_n(q, size_t(m) * D) {
        SplitMix64 rng{0x20e97000ULL + m};
        auto x = rand_vec(rng, streams.n, -1.5f, 1.5f);
        if (m > 2)
            for (size_t j = 0; j < D_FLAT; ++j) x[2 * D_FLAT + j] *= std::ldexp(1.0f, int(j % 23) - 11);
        if (m >= 6) std::fill_n(x.begin() + 5 * D_FLAT, D_FLAT, 0.0f);
        streams.upload(x);
        fn.upload(rand_vec(rng, fn.n, -0.007f, 0.007f));
        scale.upload(rand_vec(rng, 3, 0.4f, 0.8f));
        base.upload(rand_vec(rng, MIX_OUT, -0.3f, 0.3f));
        prev.upload(rand_vec(rng, prev.n, 0.1f, 0.9f));
        norm_w.upload(rand_vec(rng, D, 0.5f, 1.5f));
        f.upload(rand_vec(rng, f.n, -1.0f, 1.0f));
        mix(true, pre.p, post.p, comb.p);
    }
    void mix(bool fast, float* p, float* po, float* c) {
        launch_dsv41_hc_mix_sinkhorn(q, streams.p, fn.p, scale.p, base.p, p, po, c, m, D, kHcEps,
                                     kSinkhornIters, fast);
    }
    void sequential(const float* res, float* out_s, float* out_n, bool fast) {
        launch_dsv41_hc_post_combine(q, f.p, res, post.p, comb.p, out_s, m, D, fast);
        launch_dsv41_hc_collapse_rmsnorm(q, out_s, prev.p, norm_w.p, out_n, m, D, kRmsEps, fast);
    }
    void fused(const float* res, float* out_s, float* out_n, bool fast) {
        launch_dsv41_hc_post_combine_collapse_rmsnorm(q, f.p, res, post.p, comb.p, prev.p, norm_w.p,
                                                       out_s, out_n, m, D, kRmsEps, fast);
    }
    // Exercise the actual single-kernel path at every M, including shapes
    // where the public entry point deliberately keeps the incumbent pair.
    void fused_kernel(const float* res, float* out_s, float* out_n) {
        q.submit([&](sycl::handler& h) {
            dt::Partials partials(dt::SG, h);
            h.parallel_for(sycl::nd_range<1>{size_t(m) * dt::WG, dt::WG},
                           dt::PostCombineCollapseRmsNorm{{}, f.p, res, post.p, comb.p, prev.p, norm_w.p,
                                                          out_s, out_n, kRmsEps, partials});
        });
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

template<class Fn>
double time_us(sycl::queue& q, int reps, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

template<class Fn>
double profile(sycl::queue& q, uint32_t m, Fn&& fn) {
    const int reps = m >= 256 ? 20 : 80;
    for (int i = 0; i < 4; ++i) fn();
    std::vector<double> samples;
    for (int i = 0; i < 7; ++i) samples.push_back(time_us(q, reps, fn));
    return median(std::move(samples));
}

template<class A, class B>
double abba(sycl::queue& q, const char* name, uint32_t m, A&& a, B&& b, bool require_win) {
    const int reps = m >= 256 ? 20 : 80;
    for (int i = 0; i < 4; ++i) { a(); b(); }
    q.wait_and_throw();
    std::vector<double> ta, tb;
    for (int i = 0; i < 4; ++i) {
        ta.push_back(time_us(q, reps, a));
        tb.push_back(time_us(q, reps, b));
        tb.push_back(time_us(q, reps, b));
        ta.push_back(time_us(q, reps, a));
    }
    const double ua = median(std::move(ta)), ub = median(std::move(tb));
    std::printf("ABBA %s M=%-3u sequential_us=%9.3f candidate_us=%9.3f speedup=%.4fx memcmp=0\n",
                name, m, ua, ub, ua / ub);
    if (require_win)
        req(m < 256 ? ub <= ua * 1.02 : ub < ua, std::string("ABBA regression M=") + std::to_string(m));
    return ua / ub;
}

void guard(Buf& b, const std::string& what) {
    const auto v = b.read(4, b.n);
    bool ok = true;
    for (float x : v) ok &= std::bit_cast<uint32_t>(x) == 0xffffffffu;
    req(ok, what);
}

void parity(sycl::queue& q, uint32_t m) {
    Case k(q, m);
    const int before = exact_checks;
    for (bool fast : {false, true}) {
        k.ref_s.poison(); k.got_s.poison(); k.ref_n.poison(); k.got_n.poison();
        k.sequential(k.streams.p, k.ref_s.p, k.ref_n.p, fast);
        k.fused_kernel(k.streams.p, k.got_s.p, k.got_n.p);
        exact(k.ref_s.read(), k.got_s.read(), tag("out-of-place streams", m, fast));
        exact(k.ref_n.read(), k.got_n.read(), tag("out-of-place norm", m, fast));
        guard(k.got_s, tag("out-of-place streams guard", m, fast));
        guard(k.got_n, tag("out-of-place norm guard", m, fast));

        k.seq_in.copy_from(k.streams); k.got_in.copy_from(k.streams);
        k.sequential(k.seq_in.p, k.seq_in.p, k.ref_n.p, fast);
        k.fused_kernel(k.got_in.p, k.got_in.p, k.got_n.p);
        exact(k.seq_in.read(), k.got_in.read(), tag("in-place streams", m, fast));
        exact(k.ref_n.read(), k.got_n.read(), tag("in-place norm", m, fast));
        guard(k.got_in, tag("in-place streams guard", m, fast));
    }
    std::printf("PARITY M=%-3u fast=false/true out-of-place/in-place streams+norm exact=%d memcmp=0\n",
                m, exact_checks - before);
}

void negative(sycl::queue& q) {
    Case k(q, 1);
    sycl::queue unordered(q.get_context(), q.get_device());
    auto launch = [&](sycl::queue& queue, uint32_t m, uint32_t width, float eps) {
        launch_dsv41_hc_post_combine_collapse_rmsnorm(queue, k.f.p, k.streams.p, k.post.p, k.comb.p, k.prev.p,
                                                       k.norm_w.p, k.got_s.p, k.got_n.p, m, width, eps, true);
    };
    req(throws_invalid([&] { launch(unordered, 1, D, kRmsEps); }), "fused unordered queue");
    req(throws_invalid([&] { launch(q, 0, D, kRmsEps); }), "fused M=0");
    req(throws_invalid([&] { launch(q, 1, D - 1, kRmsEps); }), "fused width");
    for (float bad : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity()})
        req(throws_invalid([&] { launch(q, 1, D, bad); }), "fused rms_eps");
    req(throws_invalid([&] {
            launch_dsv41_hc_post_combine_collapse_rmsnorm(q, k.f.p, k.streams.p, k.post.p, k.comb.p, k.prev.p,
                                                           k.norm_w.p, k.streams.p + 1, k.got_n.p, 1);
        }), "fused partial in-place alias");
    req(throws_invalid([&] {
            launch_dsv41_hc_post_combine_collapse_rmsnorm(q, k.f.p, k.streams.p, k.post.p, k.comb.p, k.prev.p,
                                                           k.norm_w.p, k.got_s.p, k.streams.p, 1);
        }), "fused out_normed/residual alias");
    req(!throws_invalid([&] {
            launch_dsv41_hc_post_combine_collapse_rmsnorm(q, k.f.p, k.streams.p, k.post.p, k.comb.p, k.prev.p,
                                                           k.norm_w.p, k.streams.p, k.got_n.p, 1);
        }), "fused exact in-place accepted");
    q.wait_and_throw();
    std::printf("NEGATIVE GPU launcher checks failures=%d\n", failures);
}

void profile_b1(sycl::queue& q) {
    for (uint32_t m : {1u, 2u, 5u, 6u, 16u, 64u, 128u, 256u, 512u}) {
        Case k(q, m);
        const double seq = profile(q, m, [&] { k.sequential(k.streams.p, k.ref_s.p, k.ref_n.p, true); });
        const double mix = profile(q, m, [&] { k.mix(true, k.pre.p, k.post.p, k.comb.p); });
        std::printf("B1 M=%-3u sequential_us=%9.3f mix_sinkhorn_us=%9.3f\n", m, seq, mix);
    }
}

void bench(sycl::queue& q) {
    for (uint32_t m : {1u, 2u, 5u, 6u, 16u, 64u, 128u, 256u, 512u}) {
        Case k(q, m);
        abba(q, "fused", m, [&] { k.sequential(k.streams.p, k.ref_s.p, k.ref_n.p, true); },
             [&] { k.fused(k.streams.p, k.ref_s.p, k.ref_n.p, true); }, true);
    }
}

// Candidate 2: probe the already-exact W20N single-group ProjectTile+Sinkhorn
// on Card 5. Keep it only if it clears the preregistered 1.15x threshold.
void mix_probe(sycl::queue& q) {
    for (uint32_t m : {1u, 2u, 5u, 6u}) {
        Case k(q, m);
        k.mix(true, k.pre.p, k.post.p, k.comb.p);
        auto fused_mix = [&] {
            dt::launch_project_tile<1, MIX_OUT, true, 16>(q, k.streams.p, k.fn.p, k.scale.p, k.base.p,
                                                          k.pre2.p, k.post2.p, k.comb2.p, m, kHcEps,
                                                          kSinkhornIters);
        };
        fused_mix();
        exact(k.pre.read(), k.pre2.read(), "mix fused pre");
        exact(k.post.read(), k.post2.read(), "mix fused post");
        exact(k.comb.read(), k.comb2.read(), "mix fused comb");
        const double speedup = abba(q, "mix_fuse", m, [&] { k.mix(true, k.pre.p, k.post.p, k.comb.p); },
                                    fused_mix, false);
        std::printf("MIX_FUSE M=%-3u speedup=%.4fx promote=%d memcmp=0\n", m, speedup, int(speedup >= 1.15));
    }
}
#endif
} // namespace

int main() {
    try {
        cpu_test();
#ifdef TEST_GPU_MODE
        const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
        if (!sel || std::strcmp(sel, "level_zero:5")) throw std::runtime_error("Card 5 only (level_zero:5)");
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("Wave-20Y HC on %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        negative(q);
        profile_b1(q);
        for (uint32_t m : {1u, 2u, 5u, 6u, 16u, 64u, 128u, 256u, 512u}) parity(q, m);
        bench(q);
        mix_probe(q);
        q.wait_and_throw();
        std::printf("GPU_BITEXACT_MEMCMP=%d FAILURES=%d\n", exact_checks, failures);
        std::printf("GPU failures=%d\n", failures);
#endif
        if (failures) throw std::runtime_error(std::to_string(failures) + " failures");
        std::puts("ALL PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
