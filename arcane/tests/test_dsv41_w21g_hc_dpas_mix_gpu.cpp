// Wave-21G Track A gate: single-pass Balanced DeepSeek-V4.1 HC mix.
// Compile: icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//          -foffload-fp32-prec-div -foffload-fp32-prec-sqrt [-DTEST_GPU_MODE]
// launch_dsv41_hc_mix_sinkhorn(..., single_pass_fast = true) uses
// r * dot(w, x) for dot(w, x * r) and reads x_streams once (detail::
// MixSinglePass). It is NOT bit-exact, so GPU mode (Card 4 only) gates it on
// cos >= 0.99999 and max_abs <= 1e-3 for pre, post and comb against the
// Wave-20M reference kernels (fast = false) and an FP64 host reference, checks
// that the default single_pass_fast = false and every fallback stay bit-exact,
// and runs a Card-4 ABBA against the incumbent fast path. B70_W21G_SWEEP=1
// adds the subgroup-count sweep that picked kMixSinglePassSubgroups.
#include "xe2_dsv41_hc.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_hc;
namespace dt = b70::dsv41_hc::detail;
static_assert(D == 5120 && S == 4 && D_FLAT == 20480 && MIX_OUT == 24);

int failures = 0, checks = 0;
void req(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

void cpu_test() {
    using K64 = dt::MixSinglePass<64>;
    using K32 = dt::MixSinglePass<32>;
    using K16 = dt::MixSinglePass<16>;
    static_assert(K64::kRows == 16 && K64::kAcc == 25 && K64::kCols == 320 && K64::kRed == 32 * 25 * 16);
    static_assert(K32::kCols == 640 && K16::kCols == 1280 && K16::kRed == 8 * 25 * 16);
    static_assert(K64::kRed * sizeof(float) <= 64 * 1024, "SLM tree must fit in 64 KiB");
    req(dt::kMixSinglePassMinM >= 1 && dt::kMixSinglePassSubgroups * dt::SG <= 1024, "single-pass plan");
    req(D_FLAT % (dt::kMixSinglePassSubgroups * dt::SG) == 0, "column split");
    std::printf("CPU checks=%d failures=%d\n", checks, failures);
}

#ifdef TEST_GPU_MODE
struct SplitMix64 {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float sample(float lo, float hi) { return lo + (hi - lo) * (float(next() >> 40) * 0x1p-24f); }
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
    void upload(const std::vector<float>& v, size_t offset = 0) {
        q.memcpy(p + offset, v.data(), v.size() * sizeof(float)).wait_and_throw();
    }
    std::vector<float> read(size_t count = 0, size_t offset = 0) {
        std::vector<float> v(count ? count : n);
        q.memcpy(v.data(), p + offset, v.size() * sizeof(float)).wait_and_throw();
        return v;
    }
    void poison() { q.memset(p, 0xff, (n + 4) * sizeof(float)).wait_and_throw(); }
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template<class Fn>
double time_us(sycl::queue& q, int reps, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// Dataset 0: the Wave-20N stress rows (uniform +-1.5, row 2 spans 23 binades,
// row 5 all zero). Dataset 1: realistic residual streams: per-row RMS spread
// log-uniformly over 0.05..8, eight massive-activation channels per stream at
// 50..400x, and larger mixing weights.
struct Case {
    sycl::queue& q;
    uint32_t m;
    int dataset;
    std::vector<float> hx, hfn, hscale, hbase;
    Buf streams, fn, scale, base, pre_a, post_a, c_a, pre_b, post_b, c_b;

    Case(sycl::queue& queue, uint32_t rows, int ds)
        : q(queue), m(rows), dataset(ds), hx(size_t(rows) * D_FLAT), hfn(size_t(MIX_OUT) * D_FLAT), hscale(3),
          hbase(MIX_OUT), streams(q, hx.size()), fn(q, hfn.size()), scale(q, 3), base(q, MIX_OUT),
          pre_a(q, rows * S), post_a(q, rows * S), c_a(q, rows * 16), pre_b(q, rows * S), post_b(q, rows * S),
          c_b(q, rows * 16) {
        SplitMix64 rng{0x21a6e000ULL + rows * 7 + uint64_t(ds)};
        if (ds == 0) {
            for (auto& v : hx) v = rng.sample(-1.5f, 1.5f);
            if (m > 2)
                for (size_t j = 0; j < D_FLAT; ++j) hx[2 * D_FLAT + j] *= std::ldexp(1.0f, int(j % 23) - 11);
            if (m >= 6) std::fill_n(hx.begin() + 5 * D_FLAT, D_FLAT, 0.0f);
            for (auto& v : hfn) v = rng.sample(-0.007f, 0.007f);
        } else {
            uint32_t outlier[S][8];
            for (auto& s : outlier)
                for (auto& c : s) c = uint32_t(rng.next() % D);
            for (uint32_t r = 0; r < m; ++r) {
                const float rms = 0.05f * std::pow(160.0f, rng.sample(0.0f, 1.0f));
                float* x = hx.data() + size_t(r) * D_FLAT;
                for (size_t j = 0; j < D_FLAT; ++j) x[j] = rng.sample(-1.7f, 1.7f) * rms;
                for (uint32_t s = 0; s < S; ++s)
                    for (uint32_t c : outlier[s]) x[s * D + c] *= rng.sample(50.0f, 400.0f);
            }
            for (auto& v : hfn) v = rng.sample(-0.03f, 0.03f);
        }
        for (auto& v : hscale) v = rng.sample(0.4f, 0.8f);
        for (auto& v : hbase) v = rng.sample(-0.3f, 0.3f);
        streams.upload(hx);
        fn.upload(hfn);
        scale.upload(hscale);
        base.upload(hbase);
    }

    void mix(bool fast, bool single, float* pre, float* post, float* c) {
        launch_dsv41_hc_mix_sinkhorn(q, streams.p, fn.p, scale.p, base.p, pre, post, c, m, D, kHcEps,
                                     kSinkhornIters, fast, single);
    }

    void single(float* pre, float* post, float* c) {
        dt::launch_mix_single_pass<dt::kMixSinglePassSubgroups>(q, streams.p, fn.p, scale.p, base.p, pre, post, c,
                                                                m, kHcEps, kSinkhornIters);
    }

    // FP64 host model of Project + Sinkhorn.
    void reference64(std::vector<double>& pre, std::vector<double>& post, std::vector<double>& comb) const {
        pre.assign(size_t(m) * S, 0);
        post.assign(size_t(m) * S, 0);
        comb.assign(size_t(m) * 16, 0);
        for (uint32_t r = 0; r < m; ++r) {
            const float* x = hx.data() + size_t(r) * D_FLAT;
            double ss = 0, dot[MIX_OUT] = {};
            for (size_t j = 0; j < D_FLAT; ++j) ss += double(x[j]) * x[j];
            const double rr = 1.0 / std::sqrt(ss / D_FLAT + double(kMixRmsEps));
            for (uint32_t i = 0; i < MIX_OUT; ++i) {
                const float* w = hfn.data() + size_t(i) * D_FLAT;
                double a = 0;
                for (size_t j = 0; j < D_FLAT; ++j) a += double(w[j]) * (double(x[j]) * rr);
                dot[i] = a;
            }
            double c[16];
            for (uint32_t i = 0; i < MIX_OUT; ++i) {
                const double mix = dot[i] * hscale[i < S ? 0 : i < 2 * S ? 1 : 2] + hbase[i];
                const double sg = 1.0 / (1.0 + std::exp(-mix));
                if (i < S) pre[r * S + i] = sg + kHcEps;
                else if (i < 2 * S) post[r * S + i - S] = 2.0 * sg;
                else c[i - 2 * S] = mix;
            }
            const double eps = kHcEps;
            for (uint32_t a = 0; a < S; ++a) {
                double mx = c[a * S];
                for (uint32_t b = 1; b < S; ++b) mx = std::max(mx, c[a * S + b]);
                for (uint32_t b = 0; b < S; ++b) c[a * S + b] = std::exp(c[a * S + b] - mx);
            }
            for (int it = 0; it < kSinkhornIters; ++it) {
                for (uint32_t a = 0; a < S; ++a) {
                    double s = 0;
                    for (uint32_t b = 0; b < S; ++b) s += c[a * S + b];
                    for (uint32_t b = 0; b < S; ++b) c[a * S + b] = it == 0 ? c[a * S + b] / s + eps
                                                                            : c[a * S + b] / (s + eps);
                }
                for (uint32_t b = 0; b < S; ++b) {
                    double s = 0;
                    for (uint32_t a = 0; a < S; ++a) s += c[a * S + b];
                    for (uint32_t a = 0; a < S; ++a) c[a * S + b] /= s + eps;
                }
            }
            for (uint32_t i = 0; i < 16; ++i) comb[r * 16 + i] = c[i];
        }
    }
};

struct Err {
    double max_abs = 0, min_cos = 1, min_row_cos = 1;
};

template<class A, class B>
Err compare(const A& a, const B& b, uint32_t width) {
    Err e;
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        e.max_abs = std::max(e.max_abs, std::isfinite(x) && std::isfinite(y) ? std::fabs(x - y) : INFINITY);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    e.min_cos = dot / std::sqrt(na * nb);
    for (size_t r = 0; r * width < a.size(); ++r) {
        double d = 0, p = 0, s = 0;
        for (uint32_t i = 0; i < width; ++i) {
            const double x = a[r * width + i], y = b[r * width + i];
            d += x * y;
            p += x * x;
            s += y * y;
        }
        e.min_row_cos = std::min(e.min_row_cos, d / std::sqrt(p * s));
    }
    return e;
}

Err worst[3], worst64[3], worst_inc64[3];
const char* kNames[3] = {"pre", "post", "comb"};

void fold(Err& into, const Err& e) {
    into.max_abs = std::max(into.max_abs, e.max_abs);
    into.min_cos = std::min(into.min_cos, e.min_cos);
    into.min_row_cos = std::min(into.min_row_cos, e.min_row_cos);
}

void accuracy(sycl::queue& q, uint32_t m, int ds) {
    Case k(q, m, ds);
    for (auto* b : {&k.pre_a, &k.post_a, &k.c_a, &k.pre_b, &k.post_b, &k.c_b}) b->poison();
    k.mix(false, false, k.pre_a.p, k.post_a.p, k.c_a.p);
    // Call the kernel directly so every M exercises it, even below the
    // public dispatch threshold.
    k.single(k.pre_b.p, k.post_b.p, k.c_b.p);
    const std::vector<float> ref[3] = {k.pre_a.read(m * S), k.post_a.read(m * S), k.c_a.read(m * 16)};
    const std::vector<float> out[3] = {k.pre_b.read(m * S), k.post_b.read(m * S), k.c_b.read(m * 16)};
    std::vector<double> r64[3];
    k.reference64(r64[0], r64[1], r64[2]);
    const uint32_t width[3] = {S, S, 16};
    for (int o = 0; o < 3; ++o) {
        const Err e = compare(out[o], ref[o], width[o]), e64 = compare(out[o], r64[o], width[o]),
                  i64 = compare(ref[o], r64[o], width[o]);
        fold(worst[o], e);
        fold(worst64[o], e64);
        fold(worst_inc64[o], i64);
        std::printf("ACC M=%-3u ds=%d %-4s vs_ref max_abs=%.3e cos=%.9f row_cos=%.9f | vs_f64 max_abs=%.3e "
                    "cos=%.9f | ref_vs_f64 max_abs=%.3e\n", m, ds, kNames[o], e.max_abs, e.min_cos, e.min_row_cos,
                    e64.max_abs, e64.min_cos, i64.max_abs);
        req(e.max_abs <= 1e-3 && e.min_cos >= 0.99999 && e.min_row_cos >= 0.99999,
            std::string("accuracy vs reference ") + kNames[o] + " M=" + std::to_string(m));
        req(e64.max_abs <= 1e-3 && e64.min_cos >= 0.99999,
            std::string("accuracy vs f64 ") + kNames[o] + " M=" + std::to_string(m));
    }
    // Tail rows are compute-only; nothing may be written past M.
    for (auto* b : {&k.pre_b, &k.post_b, &k.c_b}) {
        bool untouched = true;
        for (float v : b->read(4, b->n)) untouched &= std::bit_cast<uint32_t>(v) == 0xffffffffu;
        req(untouched, "tail guard M=" + std::to_string(m));
    }
    // Fixed SLM fold order: the Balanced path is still deterministic run to run.
    if (m >= dt::kMixSinglePassMinM) k.mix(true, true, k.pre_a.p, k.post_a.p, k.c_a.p);
    else k.single(k.pre_a.p, k.post_a.p, k.c_a.p);
    req(same(k.c_a.read(m * 16), out[2]) && same(k.pre_a.read(m * S), out[0]) &&
            same(k.post_a.read(m * S), out[1]),
        "single-pass determinism M=" + std::to_string(m));
}

// single_pass_fast = false (default) and every ineligible shape must be the
// incumbent bit for bit.
void fallbacks(sycl::queue& q) {
    for (uint32_t m : {1u, 6u, 31u, 64u}) {
        Case k(q, m, 1);
        for (bool fast : {false, true}) {
            for (auto* b : {&k.pre_a, &k.post_a, &k.c_a, &k.pre_b, &k.post_b, &k.c_b}) b->poison();
            launch_dsv41_hc_mix_sinkhorn(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_a.p, k.post_a.p,
                                         k.c_a.p, m, D, kHcEps, kSinkhornIters, fast);
            k.mix(fast, false, k.pre_b.p, k.post_b.p, k.c_b.p);
            req(same(k.c_a.read(), k.c_b.read()) && same(k.pre_a.read(), k.pre_b.read()) &&
                    same(k.post_a.read(), k.post_b.read()),
                "default single_pass_fast=false memcmp M=" + std::to_string(m));
            if (m < dt::kMixSinglePassMinM) {
                k.mix(fast, true, k.pre_b.p, k.post_b.p, k.c_b.p);
                req(same(k.c_a.read(), k.c_b.read()) && same(k.pre_a.read(), k.pre_b.read()),
                    "small-M fallback memcmp M=" + std::to_string(m));
            }
        }
        std::printf("FALLBACK M=%-3u default/ineligible memcmp=%s\n", m, failures ? "FAIL" : "0");
    }
    // A misaligned x_streams pointer falls back to the incumbent fast path.
    constexpr uint32_t m = 256;
    static_assert(m >= dt::kMixSinglePassMinM);
    Case k(q, m, 1);
    Buf shifted(q, size_t(m) * D_FLAT + 1);
    shifted.upload(k.hx, 1);
    launch_dsv41_hc_mix_sinkhorn(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_a.p, k.post_a.p, k.c_a.p, m);
    launch_dsv41_hc_mix_sinkhorn(q, shifted.p + 1, k.fn.p, k.scale.p, k.base.p, k.pre_b.p, k.post_b.p, k.c_b.p, m,
                                 D, kHcEps, kSinkhornIters, true, true);
    req(same(k.c_a.read(), k.c_b.read()) && same(k.pre_a.read(), k.pre_b.read()), "unaligned fallback memcmp");
    std::printf("FALLBACK unaligned x_streams memcmp=%s\n", failures ? "FAIL" : "0");
}

template<uint32_t NSG>
void sweep_one(sycl::queue& q, Case& k) {
    auto run = [&] {
        dt::launch_mix_single_pass<NSG>(q, k.streams.p, k.fn.p, k.scale.p, k.base.p, k.pre_b.p, k.post_b.p,
                                        k.c_b.p, k.m, kHcEps, kSinkhornIters);
    };
    run();
    std::vector<double> t;
    for (int i = 0; i < 6; ++i) t.push_back(time_us(q, k.m >= 256 ? 10 : 40, run));
    std::printf("SWEEP M=%-3u single-pass NSG=%-2u %9.2f us\n", k.m, NSG, median_of(t));
}

void sweep(sycl::queue& q) {
    for (uint32_t m : {32u, 64u, 128u, 160u, 192u, 224u, 256u, 512u}) {
        Case k(q, m, 1);
        std::vector<double> t;
        for (int i = 0; i < 6; ++i)
            t.push_back(time_us(q, m >= 256 ? 10 : 40, [&] { k.mix(true, false, k.pre_a.p, k.post_a.p, k.c_a.p); }));
        std::printf("SWEEP M=%-3u incumbent fast           %9.2f us\n", m, median_of(t));
        if (m == 512) sweep_one<16>(q, k);
        sweep_one<32>(q, k);
        sweep_one<64>(q, k);
    }
}

double abba(sycl::queue& q, uint32_t m, bool engaged) {
    Case k(q, m, 1);
    auto a = [&] { k.mix(true, false, k.pre_a.p, k.post_a.p, k.c_a.p); };
    auto b = [&] { k.mix(true, true, k.pre_b.p, k.post_b.p, k.c_b.p); };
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
    std::printf("ABBA mix_sinkhorn M=%-3u %9.2f -> %9.2f us %.3fx %s\n", m, ua, ub, ua / ub,
                engaged ? "single-pass" : "fallback(incumbent)");
    if (engaged) req(ub < ua, "ABBA regression M=" + std::to_string(m));
    return ua / ub;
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
        std::printf("Wave-21G HC single-pass mix on %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        if (std::getenv("B70_W21G_SWEEP")) sweep(q);
        fallbacks(q);
        for (int ds : {0, 1})
            for (uint32_t m : {32u, 64u, 255u, 256u, 257u, 512u}) accuracy(q, m, ds);
        for (int o = 0; o < 3; ++o)
            std::printf("ACCURACY %-4s vs_ref max_abs=%.3e min_cos=%.9f min_row_cos=%.9f | vs_f64 max_abs=%.3e "
                        "min_cos=%.9f | incumbent_vs_f64 max_abs=%.3e min_cos=%.9f\n",
                        kNames[o], worst[o].max_abs, worst[o].min_cos, worst[o].min_row_cos, worst64[o].max_abs,
                        worst64[o].min_cos, worst_inc64[o].max_abs, worst_inc64[o].min_cos);
        if (!std::getenv("B70_W21G_NO_BENCH")) {
            for (uint32_t m : {6u, 32u, 64u, 256u, 512u}) {
                const double x = abba(q, m, m >= dt::kMixSinglePassMinM);
                if (m == 512) {
                    std::printf("GATE M=512 speedup %.3fx (need >= 1.60x)\n", x);
                    req(x >= 1.60, "M=512 speedup gate");
                }
            }
        }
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
