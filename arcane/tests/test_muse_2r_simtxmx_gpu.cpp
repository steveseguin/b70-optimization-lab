// Wave-2R: SimtXmxKernel with fewer lanes per thread, PastL2 and X2D against the Wave-2Q configuration, bit for bit and in time.
//
// Decoupled: includes only muse_glimmer_kq_int8.hpp, without the headers of its other exact kernels. Use the FP flags of build.sh.
//   (default)                   submit_exact_rows() with fast on and off, M = 1 .. 8, 16, and exact_chunks(),
//                               the dispatcher of try_exact(), at M = 6, 9 .. 15, 17, 31: 0-ULP, then cold-DRAM ABBA
//   -DMUSE_2R_SWEEP             cold-DRAM ABBA of the configurations at M = 1, 4, 8, 16 with one bit check per cell
//   -DMUSE_2R_ONLY=<GGML type>  one format only
// CLI: --rounds N (default 8)
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_kq_int8.hpp"

#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
template <class T>
struct Buf {
    sycl::queue& q;
    T* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buf(const Buf&) = delete;
    ~Buf() { q.wait(); sycl::free(p, q); }
};

// ggml blocks. edge 0: normal scales; 1: zero and negative; 2: subnormal; 3: largest FP16; 4: Inf and NaN.
uint16_t scale_bits(uint32_t s, int edge) {
    const uint16_t sign = (s & 4u) ? 0x8000u : 0u;
    if (edge == 1) return (s & 8u) ? sign : uint16_t(0x8e00u + (s >> 8 & 0x3ffu));
    if (edge == 2) return uint16_t(sign + 1u + (s >> 8 & 3u));
    if (edge == 3) return uint16_t(sign + 0x7bffu - (s >> 8 & 3u));
    if (edge == 4 && s % 89u == 0) return uint16_t(sign + 0x7c00u);
    if (edge == 4 && s % 97u == 0) return 0x7e00u;
    return uint16_t(sign + 0x0e00u + (s >> 8) % 0x0c00u);
}
std::vector<uint8_t> blocks(uint32_t type, int N, int K, uint32_t seed, int edge) {
    const size_t bb = b70::dense_kquant_iq4xs_dpas::block_bytes(type), n = size_t(N) * (K / 256);
    std::vector<uint8_t> v(n * bb);
    std::vector<std::thread> pool;
    for (size_t th = 0; th < 8; ++th) pool.emplace_back([&, th] {
        for (size_t b = th; b < n; b += 8) {
            uint8_t* const at = v.data() + b * bb;
            const uint32_t s = mix(seed * 0x9e3779b9u + uint32_t(b));
            for (size_t i = 0; i < bb; i += 2) {
                const uint16_t h = uint16_t(mix(s + uint32_t(i)) >> 7);
                std::memcpy(at + i, &h, 2);
            }
            const uint16_t d = scale_bits(mix(s ^ 0x11u), edge), m = scale_bits(mix(s ^ 0x22u), edge);
            if (type == GGML_Q5_K) std::memcpy(at, &d, 2), std::memcpy(at + 2, &m, 2);
            else std::memcpy(at + 208, &d, 2);
        }
    });
    for (auto& t : pool) t.join();
    return v;
}
std::vector<float> activations(size_t n, uint32_t seed, int edge) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        float x = d(g);
        const uint32_t h = g() % 64u;
        if (h == 0) x = -0.0f;
        else if (edge && h == 1) x = 0.0f;
        else if (edge && h == 2) x = 1e-40f;
        else if (edge && h == 3) x = -1e-42f;
        else if (edge && h == 4) x *= 1e30f;
        else if (edge && h == 5) x *= 1e-30f;
        else if (edge == 4 && i % 1009 == 7) x = std::numeric_limits<float>::infinity();
        else if (edge == 4 && i % 2017 == 9) x = std::numeric_limits<float>::quiet_NaN();
        v[i] = x;
    }
    return v;
}

using Launch = std::function<void(const kq::Args&, int)>;
struct Arm {
    std::string name;
    Launch go;
};
template <class Q, int MR, int R, bool P, bool X>
Arm arm(sycl::queue& q) {
    return {"R" + std::to_string(R) + (P ? "+P" : "") + (X ? "+X" : ""),
            [&q](const kq::Args& a, int width) { kq::submit_exact<kq::SimtXmxKernel<Q, MR, R, P, X>>(q, a, width); }};
}

struct Weights {
    std::vector<std::unique_ptr<Buf<uint8_t>>> w;
    std::vector<int> ns;
    Weights(sycl::queue& q, uint32_t type, std::vector<int> n, int K, int edge) : ns(std::move(n)) {
        for (size_t i = 0; i < ns.size(); ++i) {
            const auto raw = blocks(type, ns[i], K, 77u + uint32_t(i), edge);
            w.push_back(std::make_unique<Buf<uint8_t>>(q, raw.size()));
            q.memcpy(w.back()->p, raw.data(), raw.size()).wait();
            Buf<uint8_t> tmp(q, raw.size());
            check(kq::repack(q, type, w.back()->p, ns[i], K, tmp.p, raw.size()), "repack");
            q.wait_and_throw();
        }
    }
    int width() const { int s = 0; for (int n : ns) s += n; return s; }
    kq::Args args(uint32_t type, const float* x, float* y, int K, int M) const {
        kq::Mats m{.type = type};
        size_t at = 0;
        for (size_t i = 0; i < ns.size(); ++i) m.add(w[i]->p, y + at, ns[i]), at += size_t(M) * ns[i];
        kq::Args a = kq::args(m, K, M);
        a.X = x;
        return a;
    }
};

std::vector<float> run(sycl::queue& q, const Launch& go, const Weights& w, uint32_t type, const float* x, int K, int M) {
    const size_t n = size_t(M) * w.width(), guard = 256;
    Buf<float> y(q, n + guard);
    q.memset(y.p, 0x7e, (n + guard) * 4).wait();
    go(w.args(type, x, y.p, K, M), w.width());
    q.wait_and_throw();
    std::vector<float> v(n + guard);
    q.memcpy(v.data(), y.p, v.size() * 4).wait();
    return v;
}

// submit_exact_rows() as exact_rows() calls it with B70_MUSE_SIMTXMX_FAST=0 and 1.
template <class Q, int MR>
Launch routed(sycl::queue& q, bool fast) {
    return [&q, fast](const kq::Args& a, int width) { kq::submit_exact_rows<Q, MR>(q, a, width, 0, fast); };
}
constexpr int kRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 16};
template <class Q, class F>
void each_rows(F&& f) {
    [&]<size_t... I>(std::index_sequence<I...>) { (f.template operator()<kRows[I]>(), ...); }(std::make_index_sequence<std::size(kRows)>{});
}
template <class Q>
void verify(sycl::queue& q) {
    struct Case { std::vector<int> ns; int K; };
    const Case cases[] = {{{1024}, 1024}, {{4096}, 1024}, {{6656}, 4096}, {{4096, 256}, 6656}, {{6656}, 19968}, {{19968}, 1024}, {{19968, 19968}, 6656}, {{39936}, 1024}};
    for (const Case& c : cases) {
        const bool big = size_t(c.ns[0]) * c.K > size_t(6656) * 4096;
        for (int edge = 0; edge < 5; ++edge) {
            if (big && edge != 0 && edge != 4) continue;
            const Weights w(q, Q::TYPE, c.ns, c.K, edge);
            const auto hx = activations(size_t(16) * c.K, 11u + uint32_t(edge), edge);
            Buf<float> x(q, hx.size());
            q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
            each_rows<Q>([&]<int MR>() {
                const auto want = run(q, routed<Q, MR>(q, false), w, Q::TYPE, x.p, c.K, MR);
                const auto got = run(q, routed<Q, MR>(q, true), w, Q::TYPE, x.p, c.K, MR);
                check(std::memcmp(got.data(), want.data(), want.size() * 4) == 0,
                      std::string(Q::TYPE == GGML_Q5_K ? "Q5_K" : "Q6_K") + " N=" + std::to_string(w.width()) + " K=" + std::to_string(c.K) + " M=" + std::to_string(MR) + " edge=" + std::to_string(edge));
            });
            for (int M : {6, 9, 10, 11, 12, 13, 14, 15, 17, 31}) {   // rows from 16 on repeat x from its start, all in one buffer
                Buf<float> xm(q, size_t(M) * c.K);
                for (int m = 0; m < M; m += 16) q.memcpy(xm.p + size_t(m) * c.K, x.p, size_t(std::min(16, M - m)) * c.K * 4).wait();
                const auto chunks = [&](bool fast) -> Launch {
                    return [&, fast](const kq::Args& a, int) {
                        kq::Mats m{.type = Q::TYPE};
                        m.add(a.w0, a.y0, a.n0);
                        if (a.n1) m.add(a.w1, a.y1, a.n1);
                        kq::exact_chunks(q, m, a.X, a.K, a.M, 0, fast);
                    };
                };
                const auto want = run(q, chunks(false), w, Q::TYPE, xm.p, c.K, M), got = run(q, chunks(true), w, Q::TYPE, xm.p, c.K, M);
                check(std::memcmp(got.data(), want.data(), want.size() * 4) == 0,
                      std::string("dispatcher ") + (Q::TYPE == GGML_Q5_K ? "Q5_K" : "Q6_K") + " N=" + std::to_string(w.width()) + " K=" + std::to_string(c.K) + " M=" + std::to_string(M) + " edge=" + std::to_string(edge));
            }
        }
    }
}
template <class Q>
void bench(sycl::queue& q, uint8_t* flush, int rounds) {
    struct Shape { const char* name; std::vector<int> ns; int K; };
    const std::vector<Shape> shapes = Q::TYPE == GGML_Q5_K
        ? std::vector<Shape>{{"gate_up", {19968, 19968}, 6656}, {"gate", {19968}, 6656}, {"down_q5k", {6656}, 19968}, {"qkv_gate", {4096, 256}, 6656}}
        : std::vector<Shape>{{"down_q6k", {6656}, 19968}, {"wo_q6k", {6656}, 4096}, {"gu_q6k", {19968, 19968}, 6656}};
    for (const Shape& s : shapes) {
        const Weights w(q, Q::TYPE, s.ns, s.K, 0);
        const auto hx = activations(size_t(16) * s.K, 5, 0);
        Buf<float> x(q, hx.size()), y(q, size_t(16) * w.width());
        q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
        each_rows<Q>([&]<int MR>() {
            const Launch go[2] = {routed<Q, MR>(q, false), routed<Q, MR>(q, true)};
            const kq::Args a = w.args(Q::TYPE, x.p, y.p, s.K, MR);
            std::vector<double> t[2];
            for (int r = 0; r < rounds; ++r)
                for (int i : {0, 1, 1, 0}) {
                    q.memset(flush, i + 1, size_t(128) << 20).wait();
                    const auto t0 = std::chrono::steady_clock::now();
                    go[i](a, w.width());
                    q.wait();
                    t[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
            for (auto& v : t) std::sort(v.begin(), v.end());
            const double b = t[0][t[0].size() / 2], n = t[1][t[1].size() / 2];
            const auto p = kq::exact_pick(Q::TYPE, w.width(), MR);
            std::printf("ABBA %-9s M=%2d  R%d %8.1f us -> R%d%s%s %8.1f us  x%.3f\n", s.name, MR, kq::exact_lanes(w.width(), MR), b, p.R, p.past_l2 ? "+P" : "", p.x2d ? "+X" : "", n, b / n);
        });
        std::fflush(stdout);
    }
}

#ifdef MUSE_2R_SWEEP
struct Shape { const char* name; uint32_t type; std::vector<int> ns; int K; };

// The first arm is Wave-2Q on wide inputs (width >= 16384), and the second one below that at M <= 4.
template <class Q, int MR>
std::vector<Arm> arms(sycl::queue& q) {
#ifdef MUSE_2R_FINE   // second pass: the finalists, on more row counts
    constexpr bool P = Q::TYPE == GGML_Q5_K;   // past L2, Q6_K takes twice the time
    if constexpr (MR == 16) return {arm<Q, 16, 2, false, false>(q), arm<Q, 16, 1, false, true>(q), arm<Q, 16, 1, P, true>(q)};
    else if constexpr (MR > 4 && P) return {arm<Q, MR, 4, false, false>(q), arm<Q, MR, 2, false, true>(q), arm<Q, MR, 2, true, true>(q)};
    else if constexpr (MR > 4) return {arm<Q, MR, 4, false, false>(q), arm<Q, MR, 4, false, true>(q)};
    else if constexpr (P) return {arm<Q, MR, 8, false, false>(q), arm<Q, MR, 4, false, false>(q), arm<Q, MR, 4, true, false>(q), arm<Q, MR, 8, true, false>(q)};
    else return {arm<Q, MR, 8, false, false>(q), arm<Q, MR, 4, false, false>(q)};
#else
    if constexpr (MR == 16)
        return {arm<Q, 16, 2, false, false>(q), arm<Q, 16, 1, false, false>(q), arm<Q, 16, 1, true, false>(q), arm<Q, 16, 1, false, true>(q),
                arm<Q, 16, 2, true, false>(q), arm<Q, 16, 2, false, true>(q), arm<Q, 16, 2, true, true>(q)};
    else if constexpr (MR == 8)
        return {arm<Q, 8, 4, false, false>(q), arm<Q, 8, 2, false, false>(q), arm<Q, 8, 2, true, false>(q), arm<Q, 8, 2, false, true>(q),
                arm<Q, 8, 4, true, false>(q), arm<Q, 8, 4, false, true>(q), arm<Q, 8, 4, true, true>(q)};
    else
        return {arm<Q, MR, 8, false, false>(q), arm<Q, MR, 4, false, false>(q), arm<Q, MR, 4, true, false>(q), arm<Q, MR, 4, false, true>(q),
                arm<Q, MR, 8, true, false>(q), arm<Q, MR, 2, false, true>(q), arm<Q, MR, 4, true, true>(q)};
#endif
}

template <class Q, int MR>
void sweep_cell(sycl::queue& q, const Shape& s, const Weights& w, const float* x, uint8_t* flush, int rounds) {
    const size_t kFlush = size_t(128) << 20;
    auto as = arms<Q, MR>(q);
    const size_t base = size_t(MR <= 4 && w.width() < 16384 ? 1 : 0);   // what Wave-2Q runs
    const auto want = run(q, as[base].go, w, Q::TYPE, x, s.K, MR);
    for (size_t i = 0; i < as.size(); ++i) {
        const auto got = run(q, as[i].go, w, Q::TYPE, x, s.K, MR);
        check(std::memcmp(got.data(), want.data(), want.size() * 4) == 0, std::string(s.name) + " M=" + std::to_string(MR) + " " + as[i].name);
    }
    Buf<float> y(q, size_t(MR) * w.width());
    const kq::Args a = w.args(Q::TYPE, x, y.p, s.K, MR);
    std::vector<std::vector<double>> t(as.size());
    const auto timed = [&](size_t i) {
        q.memset(flush, int(i) + 1, kFlush).wait();   // zeros flush faster and favour their arm
        const auto t0 = std::chrono::steady_clock::now();
        as[i].go(a, w.width());
        q.wait();
        t[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    };
    for (int r = 0; r < rounds; ++r) {   // A B C .. C B A
        for (size_t i = 0; i < as.size(); ++i) timed(i);
        for (size_t i = as.size(); i-- > 0;) timed(i);
    }
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2; };
    const double b = med(t[base]);
    std::printf("SWEEP %-9s M=%2d base %s %8.1f us |", s.name, MR, as[base].name.c_str(), b);
    for (size_t i = 0; i < as.size(); ++i)
        if (i != base) std::printf(" %s x%.3f", as[i].name.c_str(), b / med(t[i]));
    std::printf("\n");
    std::fflush(stdout);
}

template <class Q>
void sweep(sycl::queue& q, uint8_t* flush, int rounds) {
#ifdef MUSE_2R_ONLY
    if constexpr (Q::TYPE == MUSE_2R_ONLY)
#endif
    {
        const std::vector<Shape> shapes = Q::TYPE == GGML_Q5_K
            ? std::vector<Shape>{{"gate_up", GGML_Q5_K, {19968, 19968}, 6656}, {"down_q5k", GGML_Q5_K, {6656}, 19968}, {"qkv_gate", GGML_Q5_K, {4096, 256}, 6656}}
            : std::vector<Shape>{{"down_q6k", GGML_Q6_K, {6656}, 19968}, {"wo_q6k", GGML_Q6_K, {6656}, 4096}, {"qkv_q6k", GGML_Q6_K, {4096, 256}, 6656}};
        for (const Shape& s : shapes) {
            const Weights w(q, Q::TYPE, s.ns, s.K, 0);
            const auto hx = activations(size_t(16) * s.K, 5, 0);
            Buf<float> x(q, hx.size());
            q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
#ifdef MUSE_2R_FINE
            sweep_cell<Q, 2>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 3>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 5>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 7>(q, s, w, x.p, flush, rounds);
#endif
            sweep_cell<Q, 1>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 4>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 8>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 16>(q, s, w, x.p, flush, rounds);
        }
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
    int rounds = 8;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--rounds") rounds = std::max(1, std::atoi(argv[i + 1]));
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#ifdef MUSE_2R_SWEEP
    Buf<uint8_t> flush(q, size_t(128) << 20);
    sweep<kq::Q5>(q, flush.p, rounds);
    sweep<kq::Q6>(q, flush.p, rounds);
#else
    verify<kq::Q5>(q);
    verify<kq::Q6>(q);
    std::printf("0-ULP phase: checks=%d failures=%d\n", checks, failures);
    std::fflush(stdout);
    Buf<uint8_t> flush(q, size_t(128) << 20);
    bench<kq::Q5>(q, flush.p, rounds);
    bench<kq::Q6>(q, flush.p, rounds);
#endif
    std::printf("GPU_MUSE_2R %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures != 0;
}
