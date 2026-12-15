// Wave-20N Track A gate: DeepSeek-V4.1 hyper-connection fast paths.
// Compile: icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//          -foffload-fp32-prec-div -foffload-fp32-prec-sqrt [-DTEST_GPU_MODE]
// CPU mode checks the queue-free validators. GPU mode (Card 4 only) checks
// memcmp == 0 of every fast path against the Wave-20M reference kernels
// (fast = false) and runs a Card-4 ABBA. B70_W20N_SWEEP=1 adds the
// ProjectTile design sweep that picked detail::launch_mix_fast.
#include "xe2_dsv41_hc.hpp"

#include <algorithm>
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
static_assert(D == 5120 && S == 4 && D_FLAT == 20480 && MIX_OUT == 24);
static_assert(dt::CollapseNormCached<false>::kElems == 20);

int failures = 0, checks = 0;
void req(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

template<class Fn>
bool throws_invalid(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void cpu_test() {
    req(!throws_invalid([] { dt::validate_extent(1, D); }), "extent M=1");
    req(!throws_invalid([] { dt::validate_extent(512, D); }), "extent M=512");
    req(throws_invalid([] { dt::validate_extent(0, D); }), "extent M=0");
    req(throws_invalid([] { dt::validate_extent(1, D - 1); }), "extent width");
    req(throws_invalid([] { dt::validate_extent(1, D + 1); }), "extent width+1");
    if constexpr (SIZE_MAX / sizeof(float) / D_FLAT < UINT32_MAX)
        req(throws_invalid([] { dt::validate_extent(UINT32_MAX, D); }), "extent overflow");
    const float nan_f = std::numeric_limits<float>::quiet_NaN(), inf_f = std::numeric_limits<float>::infinity();
    for (float bad : {0.0f, -0.0f, -1e-6f, nan_f, inf_f, -inf_f}) {
        req(throws_invalid([&] { dt::validate_sinkhorn_params(bad, kSinkhornIters); }), "bad hc_eps");
        req(throws_invalid([&] { dt::validate_rms_eps(bad); }), "bad rms_eps");
    }
    for (int bad : {0, -1, std::numeric_limits<int>::min()})
        req(throws_invalid([&] { dt::validate_sinkhorn_params(kHcEps, bad); }), "bad sinkhorn_iters");
    req(!throws_invalid([] { dt::validate_sinkhorn_params(kHcEps, kSinkhornIters); }), "good sinkhorn");
    req(!throws_invalid([] { dt::validate_sinkhorn_params(std::numeric_limits<float>::denorm_min(), 1); }),
        "denormal hc_eps");
    req(!throws_invalid([] { dt::validate_rms_eps(kRmsEps); }), "good rms_eps");

    std::vector<float> a(64), b(64);
    req(!throws_invalid([&] { dt::validate_disjoint({{a.data(), 64}, {b.data(), 64}}); }), "disjoint");
    req(!throws_invalid([&] { dt::validate_disjoint({{a.data(), 32}, {a.data() + 32, 32}}); }), "adjacent");
    req(throws_invalid([&] { dt::validate_disjoint({{a.data(), 33}, {a.data() + 32, 32}}); }), "partial overlap");
    req(throws_invalid([&] { dt::validate_disjoint({{a.data() + 8, 4}, {a.data(), 64}}); }), "contained");
    req(throws_invalid([&] { dt::validate_disjoint({{b.data(), 4}, {a.data(), 4}, {a.data() + 3, 1}}); }),
        "third overlaps first");
    req(throws_invalid([&] { dt::validate_disjoint({{nullptr, 4}, {a.data(), 4}}); }), "null");
    req(throws_invalid([&] { dt::validate_disjoint({{a.data(), SIZE_MAX / sizeof(float)}}); }), "byte overflow");

    req(dt::aligned16(a.data()) == ((reinterpret_cast<uintptr_t>(a.data()) & 15u) == 0), "aligned16");
    req(!dt::aligned16(reinterpret_cast<const char*>(a.data()) + 4) || !dt::aligned16(a.data()), "aligned16 offset");
    req(!dt::post_combine_fast_ok(1) && !dt::post_combine_fast_ok(15) && dt::post_combine_fast_ok(16) &&
            dt::post_combine_fast_ok(128) && !dt::post_combine_fast_ok(129) && !dt::post_combine_fast_ok(512),
        "post_combine band");
    using F = dt::ProjectTile<2, 24, true, 2>;
    using P = dt::ProjectTile<4, 12, false, 2>;
    static_assert(F::kGroups == 1 && F::kPartials == 2 * 24 * 16 && F::kLogits == 32);
    static_assert(P::kGroups == 2 && P::kPartials == 4 * 12 * 16 && P::kLogits == 1);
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
    Buf(sycl::queue& queue, size_t count) : q(queue), n(count), p(sycl::aligned_alloc_device<float>(64, count + 4, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() {
        try { q.wait(); sycl::free(p, q); } catch (...) {}
    }
    void upload(const std::vector<float>& v) { q.memcpy(p, v.data(), v.size() * sizeof(float)).wait_and_throw(); }
    std::vector<float> read(size_t count = 0, size_t offset = 0) {
        std::vector<float> v(count ? count : n);
        q.memcpy(v.data(), p + offset, v.size() * sizeof(float)).wait_and_throw();
        return v;
    }
    void poison() { q.memset(p, 0xff, (n + 4) * sizeof(float)); }
    void copy_from(const Buf& o) { q.memcpy(p, o.p, n * sizeof(float)); }
};

std::vector<float> rand_vec(SplitMix64& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = rng.sample(lo, hi);
    return v;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Average microseconds per launch over `reps` back-to-back launches.
template<class Fn>
double time_us(sycl::queue& q, int reps, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

template<class A, class B>
void abba(sycl::queue& q, const char* name, uint32_t m, A&& a, B&& b) {
    const int reps = m >= 256 ? 10 : 40;
    for (int i = 0; i < 4; ++i) { a(); b(); }
    q.wait_and_throw();
    std::vector<double> ta, tb;
    for (int i = 0; i < 8; ++i) {
        ta.push_back(time_us(q, reps, a));
        tb.push_back(time_us(q, reps, b));
        tb.push_back(time_us(q, reps, b));
        ta.push_back(time_us(q, reps, a));
    }
    const double ua = median_of(ta), ub = median_of(tb);
    std::printf("ABBA %-22s M=%-3u %9.2f -> %9.2f us %.3fx\n", name, m, ua, ub, ua / ub);
    req(ub < ua, std::string("ABBA regression ") + name + " M=" + std::to_string(m));
}

struct Case {
    sycl::queue& q;
    uint32_t m;
    Buf streams, fn, scale, base, prev, norm_w, f;
    Buf pre_a, post_a, c_a, pre_b, post_b, c_b, n_a, n_b, u_a, u_b, out_a, out_b, inplace;

    Case(sycl::queue& queue, uint32_t rows)
        : q(queue), m(rows), streams(q, size_t(m) * D_FLAT), fn(q, MIX_OUT * D_FLAT), scale(q, 3), base(q, MIX_OUT),
          prev(q, size_t(m) * S), norm_w(q, D), f(q, size_t(m) * D), pre_a(q, m * S), post_a(q, m * S),
          c_a(q, m * 16), pre_b(q, m * S), post_b(q, m * S), c_b(q, m * 16), n_a(q, size_t(m) * D),
          n_b(q, size_t(m) * D), u_a(q, size_t(m) * D), u_b(q, size_t(m) * D), out_a(q, size_t(m) * D_FLAT),
          out_b(q, size_t(m) * D_FLAT), inplace(q, size_t(m) * D_FLAT) {
        SplitMix64 rng{0x20b20e00ULL + m};
        auto x = rand_vec(rng, streams.n, -1.5f, 1.5f);
        // Row 2 spans many binades so any change of fold order shows in the bits.
        if (m > 2)
            for (size_t j = 0; j < D_FLAT; ++j) x[2 * D_FLAT + j] *= std::ldexp(1.0f, int(j % 23) - 11);
        if (m >= 6) std::fill_n(x.begin() + 5 * D_FLAT, D_FLAT, 0.0f); // r = rsqrt(1e-20)
        streams.upload(x);
        fn.upload(rand_vec(rng, fn.n, -0.007f, 0.007f));
        scale.upload(rand_vec(rng, 3, 0.4f, 0.8f));
        base.upload(rand_vec(rng, MIX_OUT, -0.3f, 0.3f));
        prev.upload(rand_vec(rng, prev.n, 0.1f, 0.9f));
        norm_w.upload(rand_vec(rng, D, 0.5f, 1.5f));
        f.upload(rand_vec(rng, f.n, -1, 1));
    }

    void mix(bool fast, float* pre, float* post, float* c) {
        launch_dsv41_hc_mix_sinkhorn(q, streams.p, fn.p, scale.p, base.p, pre, post, c, m, D, kHcEps,
                                     kSinkhornIters, fast);
    }
    void collapse(bool fast, float* out) {
        launch_dsv41_hc_collapse_rmsnorm(q, streams.p, prev.p, norm_w.p, out, m, D, kRmsEps, fast);
    }
    void collapse2(bool fast, float* raw, float* out) {
        launch_dsv41_hc_collapse_and_rmsnorm(q, streams.p, prev.p, norm_w.p, raw, out, m, D, kRmsEps, fast);
    }
    void combine(bool fast, const float* res, float* out) {
        launch_dsv41_hc_post_combine(q, f.p, res, post_a.p, c_a.p, out, m, D, fast);
    }
};

std::string tag(const char* what, uint32_t m) { return std::string(what) + " M=" + std::to_string(m); }

void parity(sycl::queue& q, uint32_t m) {
    Case k(q, m);
    for (auto* b : {&k.pre_a, &k.post_a, &k.c_a, &k.pre_b, &k.post_b, &k.c_b}) b->poison();
    k.mix(false, k.pre_a.p, k.post_a.p, k.c_a.p);
    k.mix(true, k.pre_b.p, k.post_b.p, k.c_b.p);
    const auto pa = k.pre_a.read(), pb = k.pre_b.read(), qa = k.post_a.read(), qb = k.post_b.read();
    const auto ca = k.c_a.read(), cb = k.c_b.read();
    bool finite = true;
    for (float v : ca) finite &= std::isfinite(v);
    req(finite, tag("mix reference finite", m));
    req(same(pa, pb), tag("mix pre memcmp", m));
    req(same(qa, qb), tag("mix post memcmp", m));
    req(same(ca, cb), tag("mix Sinkhorn C memcmp", m));
    // Fast mix must not write past M rows (clamped tail rows are compute-only).
    const auto guard = k.c_b.read(4, size_t(m) * 16);
    bool untouched = true;
    for (float v : guard) untouched &= std::bit_cast<uint32_t>(v) == 0xffffffffu;
    req(untouched, tag("mix tail guard", m));

    for (auto* b : {&k.n_a, &k.n_b, &k.u_a, &k.u_b}) b->poison();
    k.collapse(false, k.n_a.p);
    k.collapse(true, k.n_b.p);
    req(same(k.n_a.read(), k.n_b.read()), tag("collapse_rmsnorm memcmp", m));
    for (auto* b : {&k.n_a, &k.n_b}) b->poison();
    k.collapse2(false, k.u_a.p, k.n_a.p);
    k.collapse2(true, k.u_b.p, k.n_b.p);
    req(same(k.n_a.read(), k.n_b.read()), tag("collapse_and_rmsnorm normed memcmp", m));
    req(same(k.u_a.read(), k.u_b.read()), tag("collapse_and_rmsnorm raw memcmp", m));

    for (auto* b : {&k.out_a, &k.out_b}) b->poison();
    k.combine(false, k.streams.p, k.out_a.p);
    k.combine(true, k.streams.p, k.out_b.p);
    const auto ref = k.out_a.read();
    req(same(ref, k.out_b.read()), tag("post_combine memcmp", m));
    for (bool fast : {false, true}) {
        k.inplace.copy_from(k.streams);
        k.combine(fast, k.inplace.p, k.inplace.p);
        req(same(ref, k.inplace.read()), tag(fast ? "post_combine in-place fast" : "post_combine in-place ref", m));
    }
    std::printf("PARITY M=%-3u mix pre/post/C, collapse_rmsnorm, collapse_and_rmsnorm raw/normed, "
                "post_combine out/in-place memcmp=%s\n", m, failures ? "FAIL" : "0");
}

void unaligned_fallback(sycl::queue& q) {
    // A misaligned residual takes the scalar path and must still match.
    constexpr uint32_t m = 16;
    static_assert(m >= 16 && m <= 128, "must sit inside the PostCombineVec band");
    Case k(q, m);
    Buf shifted(q, size_t(m) * D_FLAT + 1), out(q, size_t(m) * D_FLAT + 1);
    q.memcpy(shifted.p + 1, k.streams.p, size_t(m) * D_FLAT * sizeof(float));
    k.combine(false, k.streams.p, k.out_a.p);
    k.combine(true, shifted.p + 1, out.p + 1);
    req(same(k.out_a.read(), out.read(size_t(m) * D_FLAT, 1)), "post_combine unaligned fallback memcmp");
    std::puts("PARITY unaligned post_combine fallback memcmp=0");
}

void negative(sycl::queue& q) {
    Case k(q, 1);
    sycl::queue unordered(q.get_context(), q.get_device());
    for (bool fast : {false, true}) {
        req(throws_invalid([&] {
                launch_dsv41_hc_mix_sinkhorn(unordered, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_a.p,
                                             k.post_a.p, k.c_a.p, 1, D, kHcEps, kSinkhornIters, fast);
            }), "unordered mix");
        req(throws_invalid([&] {
                launch_dsv41_hc_mix_sinkhorn(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_a.p, k.post_a.p,
                                             k.c_a.p, 0, D, kHcEps, kSinkhornIters, fast);
            }), "mix M=0");
        for (float bad : {0.0f, -1e-6f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
            req(throws_invalid([&] {
                    launch_dsv41_hc_mix_sinkhorn(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_a.p,
                                                 k.post_a.p, k.c_a.p, 1, D, bad, kSinkhornIters, fast);
                }), "mix hc_eps");
            req(throws_invalid([&] {
                    launch_dsv41_hc_collapse_rmsnorm(q, k.streams.p, k.prev.p, k.norm_w.p, k.n_a.p, 1, D, bad, fast);
                }), "collapse rms_eps");
            req(throws_invalid([&] {
                    launch_dsv41_hc_collapse_and_rmsnorm(q, k.streams.p, k.prev.p, k.norm_w.p, k.u_a.p, k.n_a.p, 1,
                                                         D, bad, fast);
                }), "collapse2 rms_eps");
        }
        req(throws_invalid([&] {
                launch_dsv41_hc_mix_sinkhorn(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_a.p, k.post_a.p,
                                             k.c_a.p, 1, D, kHcEps, 0, fast);
            }), "mix sinkhorn_iters");
        req(throws_invalid([&] {
                launch_dsv41_hc_mix_sinkhorn(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.streams.p, k.post_a.p,
                                             k.c_a.p, 1, D, kHcEps, kSinkhornIters, fast);
            }), "mix alias");
        req(throws_invalid([&] {
                launch_dsv41_hc_collapse_rmsnorm(q, k.streams.p, k.prev.p, k.norm_w.p, k.n_a.p, 1, D - 1, kRmsEps,
                                                 fast);
            }), "collapse width");
        req(throws_invalid([&] {
                launch_dsv41_hc_collapse_and_rmsnorm(q, k.streams.p, k.prev.p, k.norm_w.p, k.n_a.p, k.n_a.p, 1, D,
                                                     kRmsEps, fast);
            }), "collapse2 alias");
        req(throws_invalid([&] { launch_dsv41_hc_post_combine(q, k.f.p, k.streams.p, k.post_a.p, k.c_a.p, k.c_a.p,
                                                              1, D, fast); }), "post alias");
        req(throws_invalid([&] { launch_dsv41_hc_post_combine(unordered, k.f.p, k.streams.p, k.post_a.p, k.c_a.p,
                                                              k.out_a.p, 1, D, fast); }), "post unordered");
    }
    q.wait_and_throw();
    std::printf("NEGATIVE GPU launcher checks failures=%d\n", failures);
}

template<uint32_t MT, uint32_t NOUT, bool Fuse, uint32_t U>
void sweep_one(sycl::queue& q, Case& k, const std::vector<float>& ref_c, const std::vector<float>& ref_pre) {
    auto run = [&] {
        dt::launch_project_tile<MT, NOUT, Fuse, U>(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_b.p,
                                                   k.post_b.p, k.c_b.p, k.m, kHcEps, kSinkhornIters);
    };
    k.c_b.poison();
    run();
    const bool exact = same(k.c_b.read(size_t(k.m) * 16), ref_c) && same(k.pre_b.read(size_t(k.m) * S), ref_pre);
    std::vector<double> t;
    for (int i = 0; i < 6; ++i) t.push_back(time_us(q, k.m >= 256 ? 10 : 40, run));
    std::printf("SWEEP M=%-3u MT=%-2u NOUT=%-2u fuse=%d unroll=%-2u %9.2f us exact=%d\n", k.m, MT, NOUT, int(Fuse),
                U, median_of(t), int(exact));
    req(exact, "sweep exact");
}

void sweep(sycl::queue& q) {
    for (uint32_t m : {1u, 2u, 4u, 6u, 8u, 12u, 16u, 24u, 32u, 64u, 256u, 512u}) {
        Case k(q, m);
        k.mix(false, k.pre_a.p, k.post_a.p, k.c_a.p);
        const auto ref_c = k.c_a.read(), ref_pre = k.pre_a.read();
        std::vector<double> t;
        for (int i = 0; i < 6; ++i)
            t.push_back(time_us(q, m >= 256 ? 10 : 40, [&] { k.mix(false, k.pre_a.p, k.post_a.p, k.c_a.p); }));
        std::printf("SWEEP M=%-3u reference                        %9.2f us\n", m, median_of(t));
        sweep_one<1, 1, false, 16>(q, k, ref_c, ref_pre);
        sweep_one<1, 2, false, 16>(q, k, ref_c, ref_pre);
        sweep_one<1, 3, false, 16>(q, k, ref_c, ref_pre);
        sweep_one<2, 3, false, 8>(q, k, ref_c, ref_pre);
        sweep_one<4, 3, false, 8>(q, k, ref_c, ref_pre);
        sweep_one<4, 6, false, 4>(q, k, ref_c, ref_pre);
    }
}

template<uint32_t Vec>
void sweep_post(sycl::queue& q, Case& k, const std::vector<float>& ref) {
    auto run = [&] {
        constexpr size_t local = (D / Vec) % dt::WG ? dt::WG / 2 : dt::WG;
        static_assert((D / Vec) % local == 0);
        q.parallel_for(sycl::nd_range<1>{size_t(k.m) * D / Vec, local},
                       dt::PostCombineVec<Vec>{{}, k.f.p, k.streams.p, k.post_a.p, k.c_a.p, k.out_b.p});
    };
    k.out_b.poison();
    run();
    const bool exact = same(k.out_b.read(), ref);
    std::vector<double> t;
    for (int i = 0; i < 6; ++i) t.push_back(time_us(q, k.m >= 256 ? 10 : 40, run));
    std::printf("SWEEP M=%-3u post_combine vec=%u %9.2f us exact=%d\n", k.m, Vec, median_of(t), int(exact));
    req(exact, "post sweep exact");
}

void sweep_streaming(sycl::queue& q) {
    for (uint32_t m : {1u, 2u, 6u, 16u, 64u, 256u, 512u}) {
        Case k(q, m);
        const int reps = m >= 256 ? 10 : 40;
        auto med = [&](auto fn) {
            std::vector<double> t;
            for (int i = 0; i < 6; ++i) t.push_back(time_us(q, reps, fn));
            return median_of(t);
        };
        std::printf("SWEEP M=%-3u collapse ref %.2f fast %.2f | collapse2 ref %.2f fast %.2f us\n", m,
                    med([&] { k.collapse(false, k.n_a.p); }), med([&] { k.collapse(true, k.n_b.p); }),
                    med([&] { k.collapse2(false, k.u_a.p, k.n_a.p); }),
                    med([&] { k.collapse2(true, k.u_b.p, k.n_b.p); }));
        k.mix(false, k.pre_a.p, k.post_a.p, k.c_a.p);
        k.combine(false, k.streams.p, k.out_a.p);
        const auto ref = k.out_a.read();
        std::printf("SWEEP M=%-3u post_combine ref   %9.2f us\n", m, med([&] { k.combine(false, k.streams.p, k.out_a.p); }));
        sweep_post<2>(q, k, ref);
        sweep_post<4>(q, k, ref);
        sweep_post<8>(q, k, ref);
    }
}

void bench(sycl::queue& q) {
    for (uint32_t m : {1u, 6u, 64u, 256u, 512u}) {
        Case k(q, m);
        abba(q, "mix_sinkhorn", m, [&] { k.mix(false, k.pre_a.p, k.post_a.p, k.c_a.p); },
             [&] { k.mix(true, k.pre_b.p, k.post_b.p, k.c_b.p); });
        abba(q, "collapse_rmsnorm", m, [&] { k.collapse(false, k.n_a.p); }, [&] { k.collapse(true, k.n_b.p); });
        abba(q, "collapse_and_rmsnorm", m, [&] { k.collapse2(false, k.u_a.p, k.n_a.p); },
             [&] { k.collapse2(true, k.u_b.p, k.n_b.p); });
        k.mix(false, k.pre_a.p, k.post_a.p, k.c_a.p);
        if (dt::post_combine_fast_ok(m))
            abba(q, "post_combine", m, [&] { k.combine(false, k.streams.p, k.out_a.p); },
                 [&] { k.combine(true, k.streams.p, k.out_b.p); });
        else
            std::printf("ABBA %-22s M=%-3u SKIPPED (fast path disabled for this M; fast == reference kernel)\n",
                        "post_combine", m);
    }
}
#endif
} // namespace

int main() {
    try {
        cpu_test();
#ifdef TEST_GPU_MODE
        const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
        if (!sel || std::strcmp(sel, "level_zero:4")) throw std::runtime_error("Card 4 only (level_zero:4)");
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("Wave-20N HC on %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        negative(q);
        if (!std::getenv("B70_W20N_COLLAPSE_PROBE"))
            for (uint32_t m : {1u, 2u, 4u, 5u, 6u, 8u, 15u, 16u, 17u, 25u, 27u, 64u, 256u, 512u}) parity(q, m);
        unaligned_fallback(q);
        if (std::getenv("B70_W20N_SWEEP")) {
            sweep(q);
            sweep_streaming(q);
        }
        if (std::getenv("B70_W20N_COLLAPSE_PROBE"))
            for (uint32_t m : {128u, 192u, 256u, 384u, 512u}) {
                Case k(q, m);
                abba(q, "probe collapse_rmsnorm", m, [&] { k.collapse(false, k.n_a.p); },
                     [&] { k.collapse(true, k.n_b.p); });
                abba(q, "probe collapse_and_rms", m, [&] { k.collapse2(false, k.u_a.p, k.n_a.p); },
                     [&] { k.collapse2(true, k.u_b.p, k.n_b.p); });
            }
        if (!std::getenv("B70_W20N_NO_BENCH")) bench(q);
        q.wait_and_throw();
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
