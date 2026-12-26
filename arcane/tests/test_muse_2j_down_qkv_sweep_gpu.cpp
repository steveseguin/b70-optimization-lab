// Muse Glimmer 1.5 on one B70, wave 2J: why `down` became slower behind a gate / up that reads past L2, and the splits of K, cache hints
// and prefetches of `down`, Q / K / V, the attention gate and `wo`.
//   flags    B70_MUSE_KQ_STREAM_L2 and its _HEAD and _GU
//   prod     the launchers of the graph against the kernels they should pick, bit for bit
//   pair     gate / up, then `down` on its rows with nothing in between, as in the graph. Each launch has its own time (SYCL events). The
//            first pair behind the flush is left out: it meets the dirty lines of the flush
//   dirty    the same with some MiB written, or clean MiB read, in front of every pair: who pays for the write-backs
//   layer    Q, K, V of Q8_0_P, some MiB written, gate / up and `down`, layer after layer: the time of a whole layer. What a kernel that
//            reads past L2 leaves to its successors is in there, so this one decides
//   chain    the same question for Q, K, V, the attention gate and `wo`
//   down / narrow / q8p   one launch at a time: splits of K (WK), neighbours per work-group (WN), hints, prefetch
// Every arm walks through at least 96 MiB of weights that differ, behind a flushed L2; a rate of 580 GB/s or more fails. Arms of one WK
// must agree in every bit; another WK adds up in another order and must stay within relL2 1e-6 of the split that the graph uses.
//   (no flag)    everything. The last line is GPU_MUSE_2J PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
// -DW2J_PARTS=<sum> builds some of it: 1 flags and prod, 2 pair and dirty, 4 down, 8 narrow, 16 q8p, 32 chain. -DB70_MUSE_2J_SWEEP adds the arms
// that the graph does not use. All data is synthetic.
#ifndef W2J_PARTS
#define W2J_PARTS 63
#endif
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_q8p_int8.hpp"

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
namespace q8p = b70::muse::q8p;
using namespace b70;

namespace {
int checks = 0, failures = 0, stages = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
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
std::vector<float> normals(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    float* const p = v.data();
    parallel(256, [=](size_t t) { for (size_t i = t * n / 256; i < (t + 1) * n / 256; ++i) p[i] = normal(mix(seed) + uint32_t(i)); });
    return v;
}

[[maybe_unused]] constexpr int kE = 6656, kWo = 4096, kGate = 4096, kQkv = 4608, kFf = 19968, kHead = 202048;
[[maybe_unused]] constexpr size_t kFlush = size_t(128) << 20;
struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only;
};
template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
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
template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)); }
const char* type_name(uint32_t type) { return type == GGML_Q5_K ? "Q5_K" : type == GGML_Q6_K ? "Q6_K" : "Q8_0_P"; }
size_t weight_bytes(uint32_t type, int N, int K) { return type == GGML_Q8_0_P ? q8p::weight_bytes(N, K) : kq::weight_bytes(type, N, K); }
kq::Args int8_args(const kq::Mats& m, const void* scratch, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = static_cast<const int8_t*>(scratch), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}
[[maybe_unused]] kq::Mats one(uint32_t type, const uint8_t* w, float* y, int N) {
    kq::Mats m{.type = type};
    m.add(w, y, N);
    return m;
}

// ---- weights --------------------------------------------------------------------------------------------------------------
// Random bits with finite scales, in the layout that the kernels read: no two tiles alike, and nothing that the memory could compress.
// Written on the host, so a matrix is what these bytes mean at its place. A 16-row band is K / 256 tiles.
void fill(uint32_t type, uint8_t* p, size_t bytes, uint32_t seed) {
    parallel(bytes / 4096 + 1, [=](size_t c) {
        for (size_t i = c * 4096; i + 4 <= std::min(bytes, (c + 1) * 4096); i += 4) {
            uint32_t v = mix(seed * 0x9e3779b9u + uint32_t(i / 4)) ^ uint32_t(i >> 34);
            if (type == GGML_Q8_0_P) v &= 0xbfffbfffu;   // the scales lie anywhere, by the shape: FP16 without the top exponent bit
            std::memcpy(p + i, &v, 4);
        }
    });
    if (type == GGML_Q8_0_P) return;
    const size_t words = type == GGML_Q5_K ? kq::Q5::WORDS : kq::Q6::WORDS, tiles = bytes / (words * 4);
    parallel(tiles, [=](size_t t) {
        uint8_t* const tile = p + t * words * 4;
        for (int r = 0; r < 16; ++r) {
            const uint32_t s = mix(seed + uint32_t(t * 16) + uint32_t(r));
            const auto half = [&](uint32_t salt, bool sign) {   // 3.8e-4 .. 4e-3
                return uint16_t(0x0e00u + (mix(s ^ salt) & 0x0bffu) + (sign && (mix(s ^ salt) & 0x4000u) ? 0x8000u : 0u));
            };
            const uint16_t d[2] = {half(0x5555u, true), half(0x7777u, false)};
            if (type == GGML_Q5_K) std::memcpy(tile + r * 4, d, 4);           // dword 0 of the blocks: scale and minimum
            else std::memcpy(tile + 832 * 4 + r * 2, d, 2);                   // behind the 52 whole dwords
        }
    });
}
struct Pool {   // any run of bands is a matrix with this K
    uint32_t type;
    Buffer<uint8_t> w;
    Pool(sycl::queue& q, uint32_t type, size_t bytes, uint32_t seed) : type(type), w(q, (bytes + 63) / 64 * 64) {
        std::vector<uint8_t> h(w.n);
        fill(type, h.data(), h.size(), seed);
        w.put(h);
    }
};

// ---- timing ---------------------------------------------------------------------------------------------------------------
constexpr double kMostRate = 580.0;   // GB/s. The memory has 608
constexpr size_t kColdSet = size_t(96) << 20;
[[maybe_unused]] int copies_for(size_t bytes) { return int(std::max<size_t>(3, (kColdSet + bytes - 1) / bytes)); }
double us_of(const sycl::event& e) {
    using namespace sycl::info;
    return double(e.get_profiling_info<event_profiling::command_end>() - e.get_profiling_info<event_profiling::command_start>()) * 1e-3;
}
double span_us(const sycl::event& a, const sycl::event& b) {
    using namespace sycl::info;
    return double(b.get_profiling_info<event_profiling::command_end>() - a.get_profiling_info<event_profiling::command_start>()) * 1e-3;
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]), n += double(b[i]) * b[i];
    return n > 0 ? std::sqrt(d / n) : std::numeric_limits<double>::infinity();
}
// kq::submit, but with the event
template <class Kr>
sycl::event go(sycl::queue& q, const kq::Args& a, int width) {
    const size_t gm = size_t(a.M + Kr::ROWS - 1) / Kr::ROWS;
    return q.parallel_for(sycl::nd_range<2>({gm, size_t(width / Kr::COLS) * Kr::kLocal}, {1, size_t(Kr::kLocal)}), Kr{{}, a});
}
using Launch = std::function<sycl::event(const kq::Args&, int width)>;
template <class Kr>
Launch launch(sycl::queue& q) { return [&q](const kq::Args& a, int width) { return go<Kr>(q, a, width); }; }

// ---- gate / up -> down ------------------------------------------------------------------------------------------------------
#if W2J_PARTS & 2
struct Split { std::string name; Launch run; int wk = 1; };
struct PairArm { int gu, dn; };
struct Pairs {
    static constexpr int kCopies = 4, M = 16;
    sycl::queue& q;
    uint8_t* flush;
    uint32_t down;
    size_t gu_bytes, dn_bytes;
    Pool gw, dw;
    Buffer<float> x, rows, y;
    Buffer<uint8_t> act, extra;
    std::vector<Split> gu, dn;
    std::unique_ptr<Pool> qkv;
    std::unique_ptr<Buffer<float>> qkv_y;
    Pairs(sycl::queue& q, uint8_t* flush, uint32_t down)
        : q(q), flush(flush), down(down), gu_bytes(2 * kq::weight_bytes(GGML_Q5_K, kFf, kE)), dn_bytes(weight_bytes(down, kE, kFf)),
          gw(q, GGML_Q5_K, gu_bytes * kCopies, 81), dw(q, down, dn_bytes * kCopies, 82), x(q, size_t(M) * kE), rows(q, size_t(M) * kFf), y(q, size_t(M) * kE),
          act(q, kq::scratch_bytes(M, kE)), extra(q, size_t(64) << 20) {
        x.put(normals(x.n, 83));
        kq::launch_quant(q, x.p, act.p, M, kE);
        q.memset(extra.p, 0, extra.n);
    }
    sycl::event run_gu(int i, int c) {
        kq::Mats m = one(GGML_Q5_K, gw.w.p + size_t(c) * gu_bytes, rows.p, kFf);
        m.add(m.w[0] + gu_bytes / 2, rows.p, kFf);
        return gu[size_t(i)].run(int8_args(m, act.p, kE, M), kFf);
    }
    sycl::event run_dn(int i, int c) { return dn[size_t(i)].run(int8_args(one(down, dw.w.p + size_t(c) * dn_bytes, y.p, kE), rows.p, kFf, M), kE); }
    void parity() {
        std::vector<float> r0;
        for (size_t i = 0; i < gu.size(); ++i) {
            q.memset(rows.p, 0x77, rows.n * 4);
            run_gu(int(i), 1);
            auto r = rows.get(rows.n);
            if (!i) r0 = std::move(r);
            else check(same_bytes(r, r0), "gate_up " + gu[i].name + ": other bits");
        }
        std::vector<std::pair<int, std::vector<float>>> seen;
        for (auto& d : dn) {
            q.memset(y.p, 0xff, y.n * 4);
            run_dn(int(&d - dn.data()), 1);
            auto v = y.get(y.n);
            const auto old = std::find_if(seen.begin(), seen.end(), [&](auto& s) { return s.first == d.wk; });
            if (old != seen.end()) check(same_bytes(v, old->second), std::string("down ") + type_name(down) + " " + d.name + ": other bits");
            else {
                if (!seen.empty()) {
                    const double e = rel_l2(v, seen[0].second);
                    check(e <= 1e-6, std::string("down ") + type_name(down) + " " + d.name + ": relL2 " + std::to_string(e));
                }
                seen.push_back({d.wk, std::move(v)});
            }
        }
    }
    // dirty: MiB written before each pair. clean: MiB read before each pair.
    void time(const std::vector<PairArm>& arms, int rounds, int dirty = 0, int clean = 0) {
        const size_t n = arms.size();
        std::vector<std::vector<double>> tg(n), td(n), ts(n), tw(n);
        for (int round = -1; round < rounds; ++round)
            for (size_t i = 0; i < 2 * n; ++i) {
                const size_t a = i < n ? i : 2 * n - 1 - i;
                q.memset(flush, 0x5a ^ int(i & 63), kFlush).wait_and_throw();
                sycl::event g[kCopies], d[kCopies];
                for (int c = 0; c < kCopies; ++c) {
                    uint64_t* const e = reinterpret_cast<uint64_t*>(extra.p);
                    if (dirty) q.parallel_for(sycl::range<1>(size_t(dirty) << 17), [=](sycl::id<1> j) { e[j] = j[0] * 0x9e3779b97f4a7c15ull; });
                    if (clean) q.parallel_for(sycl::range<1>(size_t(clean) << 17), [=](sycl::id<1> j) { if (e[j] == 0x123456789abcdefull) e[j] = 1; });
                    g[c] = run_gu(arms[a].gu, c), d[c] = run_dn(arms[a].dn, c);
                }
                q.wait_and_throw();
                if (round < 0) continue;
                for (int c = 1; c < kCopies; ++c) {
                    tg[a].push_back(us_of(g[c])), td[a].push_back(us_of(d[c])), tw[a].push_back(span_us(g[c], d[c]));
                    ts[a].push_back(tg[a].back() + td[a].back());
                }
            }
        const std::string cell = std::string("Q5_K->") + type_name(down) + (dirty ? " dirty " + std::to_string(dirty) + "M" : "") + (clean ? " clean " + std::to_string(clean) + "M" : "");
        double s0 = 0;
        for (size_t a = 0; a < n; ++a) {
            const double gm = median(tg[a]), dm = median(td[a]), sm = median(ts[a]);
            if (!a) s0 = sm;
            std::printf("PAIR %-20s gu %-12s dn %-13s gu %7.2f  dn %7.2f  sum %7.2f us  %6.1f / %6.1f GB/s  x%.4f  span %7.2f\n", cell.c_str(), gu[size_t(arms[a].gu)].name.c_str(),
                        dn[size_t(arms[a].dn)].name.c_str(), gm, dm, sm, double(gu_bytes) / gm * 1e-3, double(dn_bytes) / dm * 1e-3, s0 / sm, median(tw[a]));
            check(double(gu_bytes) / gm * 1e-3 < kMostRate && double(dn_bytes) / dm * 1e-3 < kMostRate, cell + " reads faster than the memory");
        }
        std::fflush(stdout);
    }
    void time_layer(const std::vector<PairArm>& arms, int rounds, int dirty) {
        const size_t n = arms.size(), qb = q8p::weight_bytes(kQkv, kE);
        if (!qkv) qkv = std::make_unique<Pool>(q, GGML_Q8_0_P, qb * kCopies, 84), qkv_y = std::make_unique<Buffer<float>>(q, size_t(M) * kQkv);
        std::vector<std::vector<double>> tl(n), tq(n), tw(n), tg(n), td(n);
        for (int round = -1; round < rounds; ++round)
            for (size_t i = 0; i < 2 * n; ++i) {
                const size_t a = i < n ? i : 2 * n - 1 - i;
                q.memset(flush, 0x5a ^ int(i & 63), kFlush).wait_and_throw();
                sycl::event k[kCopies], e[kCopies], g[kCopies], d[kCopies];
                for (int c = 0; c < kCopies; ++c) {
                    k[c] = go<q8p::Q8SplitKernel<4, 1>>(q, int8_args(one(GGML_Q8_0_P, qkv->w.p + size_t(c) * qb, qkv_y->p, kQkv), act.p, kE, M), kQkv);
                    uint64_t* const x = reinterpret_cast<uint64_t*>(extra.p);
                    e[c] = q.parallel_for(sycl::range<1>(size_t(dirty) << 17), [=](sycl::id<1> j) { x[j] = j[0] * 0x9e3779b97f4a7c15ull; });
                    g[c] = run_gu(arms[a].gu, c), d[c] = run_dn(arms[a].dn, c);
                }
                q.wait_and_throw();
                if (round < 0) continue;
                using namespace sycl::info;
                tl[a].push_back(double(d[kCopies - 1].get_profiling_info<event_profiling::command_end>() - d[0].get_profiling_info<event_profiling::command_end>()) * 1e-3 / (kCopies - 1));
                for (int c = 1; c < kCopies; ++c) tq[a].push_back(us_of(k[c])), tw[a].push_back(us_of(e[c])), tg[a].push_back(us_of(g[c])), td[a].push_back(us_of(d[c]));
            }
        for (size_t a = 0; a < n; ++a)
            std::printf("LAYER Q5_K->%-6s dirty %2dM  gu %-4s dn %-10s  layer %7.2f us  x%.4f   qkv %6.2f  write %6.2f  gu %6.2f  dn %6.2f\n", type_name(down), dirty, gu[size_t(arms[a].gu)].name.c_str(),
                        dn[size_t(arms[a].dn)].name.c_str(), median(tl[a]), median(tl[0]) / median(tl[a]), median(tq[a]), median(tw[a]), median(tg[a]), median(td[a]));
        std::fflush(stdout);
    }
};
template <int L>
Split gu_split(sycl::queue& q, const char* name) { return {name, launch<kq::SplitKernel<kq::Q5, 1, 1, 2, true, L, false, true>>(q)}; }
template <class Q, int WK, int L>
Split dn_split(sycl::queue& q, const std::string& name) { return {"WK=" + std::to_string(WK) + " " + name, launch<kq::SplitKernel<Q, WK, 1, 1, false, L, true>>(q), WK}; }

void pair_tests(sycl::queue& q, const Options& o, uint8_t* flush, bool dirty) {
    for (const uint32_t type : {GGML_Q6_K, GGML_Q5_K, GGML_Q8_0_P}) {
        if (dirty && type != GGML_Q6_K) continue;
        Pairs p(q, flush, type);
        p.gu = {gu_split<0>(q, "S/C"), gu_split<2>(q, "S/U")};
#ifdef B70_MUSE_2J_SWEEP
        for (auto& s : {gu_split<3>(q, "C/U"), gu_split<4>(q, "U/U"), gu_split<12>(q, "S/U st U/WB"), gu_split<22>(q, "S/U st WT/WB"), gu_split<32>(q, "S/U st S/WB"),
                        gu_split<42>(q, "S/U st U/U"), gu_split<40>(q, "S/C st U/U"), gu_split<1>(q, "C/C")}) p.gu.push_back(s);
#endif
        std::vector<PairArm> arms = {{0, 0}, {1, 0}};
        if (type == GGML_Q6_K) {
            p.dn = {dn_split<kq::Q6, 3, 0>(q, "S/C")};
#ifdef B70_MUSE_2J_SWEEP
            p.dn.push_back(dn_split<kq::Q6, 3, 1>(q, "C/C")), p.dn.push_back(dn_split<kq::Q6, 3, 2>(q, "S/U"));
#endif
        } else if (type == GGML_Q5_K) {
            p.dn = {dn_split<kq::Q5, 4, 0>(q, "S/C")};
#ifdef B70_MUSE_2J_SWEEP
            p.dn.push_back(dn_split<kq::Q5, 4, 1>(q, "C/C")), p.dn.push_back(dn_split<kq::Q5, 4, 2>(q, "S/U"));
            p.dn.push_back(dn_split<kq::Q5, 3, 0>(q, "S/C")), p.dn.push_back(dn_split<kq::Q5, 3, 1>(q, "C/C")), p.dn.push_back(dn_split<kq::Q5, 3, 2>(q, "S/U"));
#endif
        } else {
            using q8p::Hint;
            p.dn = {{"WK=4 none", launch<q8p::Q8SplitKernel<4, 1, Hint::none, true>>(q), 4}};
#ifdef B70_MUSE_2J_SWEEP
            p.dn.push_back({"WK=4 C/C", launch<q8p::Q8SplitKernel<4, 1, Hint::cached, true>>(q), 4});
            p.dn.push_back({"WK=4 S/C", launch<q8p::Q8SplitKernel<4, 1, Hint::stream, true>>(q), 4});
#endif
        }
        p.parity();
        if (!o.bench) continue;
        if (dirty) {
            for (int mib : {0, 4, 8, 16, 32}) p.time(arms, o.rounds, mib, 0);
            for (int mib : {16, 32}) p.time(arms, o.rounds, 0, mib);
            continue;
        }
        for (int i = 2; i < int(p.gu.size()); ++i) arms.push_back({i, 0});
        for (int i = 1; i < int(p.dn.size()); ++i) arms.push_back({0, i}), arms.push_back({1, i});
        p.time(arms, o.rounds);
    }
}
void layer_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    for (const uint32_t type : {GGML_Q5_K, GGML_Q6_K, GGML_Q8_0_P}) {
        Pairs p(q, flush, type);
        p.gu = {gu_split<0>(q, "S/C"), gu_split<2>(q, "S/U")};
        std::vector<PairArm> arms = {{0, 0}, {1, 0}};
        if (type == GGML_Q5_K) {
            p.dn = {dn_split<kq::Q5, 4, 0>(q, "S/C"), dn_split<kq::Q5, 3, 2>(q, "S/U")};
            arms.push_back({0, 1}), arms.push_back({1, 1});
#ifdef B70_MUSE_2J_SWEEP
            p.dn.push_back(dn_split<kq::Q5, 4, 2>(q, "S/U")), arms.push_back({1, 2});
#endif
        } else if (type == GGML_Q6_K) p.dn = {dn_split<kq::Q6, 3, 0>(q, "S/C")};
        else p.dn = {{"WK=4 none", launch<q8p::Q8SplitKernel<4, 1, q8p::Hint::none, true>>(q), 4}};
        p.parity();
        for (int mib : {1, 2, 4}) p.time_layer(arms, o.rounds * 3, mib);
    }
}
#endif

// ---- one launch at a time -----------------------------------------------------------------------------------------------------
// The first arm is the split that the graph uses.
struct Arm {
    std::string name;
    Launch run;
};
struct Cell {
    sycl::queue& q;
    std::string name;
    uint32_t type;
    int N, K, M = 16;
    bool p32;
    size_t bytes;
    int copies;
    Pool w;
    Buffer<float> x, y;
    Buffer<uint8_t> act;
    std::vector<Arm> arms;
    std::vector<std::pair<int, std::vector<float>>> bits;
    Cell(sycl::queue& q, std::string name, uint32_t type, int N, int K, bool p32)
        : q(q), name(std::string(type_name(type)) + " " + name), type(type), N(N), K(K), p32(p32), bytes(weight_bytes(type, N, K)), copies(copies_for(bytes)),
          w(q, type, size_t(copies) * bytes + 65536, 71), x(q, size_t(16) * K), y(q, size_t(16) * N), act(q, p32 ? kq::p32_scratch_bytes(16, K) : kq::scratch_bytes(16, K)) {
        x.put(normals(x.n, 72));
    }
    void rows(int m) {
        M = m;
        if (p32) kq::launch_quant_p32(q, x.p, act.p, M, K);
        else kq::launch_quant(q, x.p, act.p, M, K);
    }
    kq::Args at(int c) { return int8_args(one(type, w.w.p + size_t(c) * bytes, y.p, N), act.p, K, M); }
    template <class Kr>
    void add(const std::string& arm, int wk) {
        const Launch run = launch<Kr>(q);
        for (int m : {16, 9}) {   // also a ragged number of rows
            rows(m);
            q.memset(y.p, 0xff, y.n * 4);
            run(at(0), N);
            auto got = y.get(y.n);
            const int key = wk * 100 + m;
            const auto same = [&](int k) { return std::find_if(bits.begin(), bits.end(), [&](auto& b) { return b.first == k; }); };
            if (const auto old = same(key); old != bits.end()) check(same_bytes(got, old->second), name + " " + arm + " M=" + std::to_string(m) + ": other bits");
            else {
                if (bits.size() > 1) {
                    const auto n = long(size_t(m) * size_t(N));
                    const auto& r = bits[m == 16 ? 0 : 1].second;
                    const double e = rel_l2({got.begin(), got.begin() + n}, {r.begin(), r.begin() + n});
                    check(e <= 1e-6, name + " " + arm + " M=" + std::to_string(m) + ": relL2 " + std::to_string(e));
                }
                bits.push_back({key, std::move(got)});
            }
        }
        arms.push_back({arm, run});
    }
    void time(const Options& o, uint8_t* flush) {
        if (!o.bench) return;
        check(size_t(copies) * bytes >= kColdSet, name + ": the working set is too small");
        rows(16);
        const int n = int(arms.size());
        std::vector<std::vector<double>> t(static_cast<size_t>(n));
        for (int round = -1; round < o.rounds; ++round)
            for (int i = 0; i < 2 * n; ++i) {
                const int a = i < n ? i : 2 * n - 1 - i;
                q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
                std::vector<sycl::event> e;
                for (int c = 0; c < copies; ++c) e.push_back(arms[size_t(a)].run(at(c), N));
                q.wait_and_throw();
                if (round < 0) continue;
                double sum = 0;   // the first launch meets the dirty lines of the flush
                for (size_t c = 1; c < e.size(); ++c) sum += us_of(e[c]);
                t[size_t(a)].push_back(sum / double(e.size() - 1));
            }
        double first = 0;
        for (int a = 0; a < n; ++a) {
            const auto& v = t[size_t(a)];
            const double us = median(v), rate = double(bytes) / us * 1e-3;
            if (!a) first = us;
            std::printf("BENCH %-22s %-22s %8.2f us %6.1f GB/s  x%.3f  (min %.2f)\n", name.c_str(), arms[size_t(a)].name.c_str(), us, rate, first / us, *std::min_element(v.begin(), v.end()));
            check(rate < kMostRate, name + " " + arms[size_t(a)].name + " reads faster than the memory: " + std::to_string(rate) + " GB/s");
        }
        std::fflush(stdout);
    }
};
template <class Q, int WK, int WN, int L, bool P32>
void kq_arm(Cell& c) {
    c.add<kq::SplitKernel<Q, WK, 1, WN, false, L, P32>>("WK=" + std::to_string(WK) + (WN > 1 ? " WN=" + std::to_string(WN) : "") + (L % 10 == 2 ? " past L2" : "") + (L >= 100 ? " prefetch" : ""), WK);
}

#if W2J_PARTS & 4
void down_sweep(sycl::queue& q, const Options& o, uint8_t* flush) {
    using kq::Q5, kq::Q6;
    {
        Cell c(q, "down p32", GGML_Q5_K, kE, kFf, true);
        kq_arm<Q5, 4, 1, 0, true>(c), kq_arm<Q5, 3, 1, 2, true>(c);
#ifdef B70_MUSE_2J_SWEEP
        kq_arm<Q5, 4, 1, 2, true>(c), kq_arm<Q5, 3, 1, 0, true>(c), kq_arm<Q5, 2, 1, 0, true>(c), kq_arm<Q5, 2, 1, 2, true>(c);
        kq_arm<Q5, 1, 2, 0, true>(c), kq_arm<Q5, 1, 2, 2, true>(c), kq_arm<Q5, 3, 2, 0, true>(c), kq_arm<Q5, 3, 2, 2, true>(c);
#endif
        c.time(o, flush);
    }
    {
        Cell c(q, "down p32", GGML_Q6_K, kE, kFf, true);
        kq_arm<Q6, 3, 1, 0, true>(c);
#ifdef B70_MUSE_2J_SWEEP
        kq_arm<Q6, 4, 1, 0, true>(c), kq_arm<Q6, 2, 1, 0, true>(c), kq_arm<Q6, 1, 2, 0, true>(c);
        kq_arm<Q6, 4, 2, 0, true>(c), kq_arm<Q6, 3, 2, 0, true>(c), kq_arm<Q6, 2, 2, 0, true>(c);
#endif
        c.time(o, flush);
    }
    {
        using q8p::Hint;
        Cell c(q, "down p32", GGML_Q8_0_P, kE, kFf, true);
        c.add<q8p::Q8SplitKernel<4, 1, Hint::none, true>>("WK=4", 4);
#ifdef B70_MUSE_2J_SWEEP
        c.add<q8p::Q8SplitKernel<3, 1, Hint::none, true>>("WK=3", 3), c.add<q8p::Q8SplitKernel<2, 1, Hint::none, true>>("WK=2", 2);
        c.add<q8p::Q8SplitKernel<1, 1, Hint::none, true>>("WK=1", 1);
#endif
        c.time(o, flush);
    }
}
#endif

#if W2J_PARTS & 8
template <class Q>
void narrow_cell(sycl::queue& q, const Options& o, uint8_t* flush, const char* what, int N, int K) {
    Cell c(q, what, Q::TYPE, N, K, false);
    constexpr bool k6 = Q::TYPE == GGML_Q6_K;
    kq_arm<Q, 4, 1, 0, false>(c);
    if constexpr (k6) kq_arm<Q, 3, 1, 0, false>(c);
    else kq_arm<Q, 4, 1, 2, false>(c);
#ifdef B70_MUSE_2J_SWEEP
    if constexpr (!k6) kq_arm<Q, 3, 1, 0, false>(c);
    kq_arm<Q, 2, 1, 0, false>(c), kq_arm<Q, 1, 1, 0, false>(c);
    if constexpr (k6) {
        kq_arm<Q, 4, 2, 0, false>(c), kq_arm<Q, 3, 2, 0, false>(c), kq_arm<Q, 2, 2, 0, false>(c), kq_arm<Q, 1, 2, 0, false>(c);
        kq_arm<Q, 4, 1, 100, false>(c), kq_arm<Q, 3, 1, 100, false>(c), kq_arm<Q, 2, 1, 100, false>(c), kq_arm<Q, 1, 1, 100, false>(c);
        kq_arm<Q, 4, 2, 100, false>(c), kq_arm<Q, 3, 2, 100, false>(c), kq_arm<Q, 2, 2, 100, false>(c), kq_arm<Q, 1, 2, 100, false>(c);
    } else {
        kq_arm<Q, 3, 1, 2, false>(c), kq_arm<Q, 2, 1, 2, false>(c), kq_arm<Q, 1, 1, 2, false>(c);
    }
#endif
    c.time(o, flush);
}
void narrow_sweep(sycl::queue& q, const Options& o, uint8_t* flush) {
    narrow_cell<kq::Q5>(q, o, flush, "gate", kGate, kE);
    narrow_cell<kq::Q5>(q, o, flush, "qkv", kQkv, kE);
    narrow_cell<kq::Q5>(q, o, flush, "wo", kE, kWo);
    narrow_cell<kq::Q6>(q, o, flush, "wo", kE, kWo);
}
#endif

#if W2J_PARTS & 16
void q8p_sweep(sycl::queue& q, const Options& o, uint8_t* flush) {
    using q8p::Hint;
    {
        Cell c(q, "qkv", GGML_Q8_0_P, kQkv, kE, false);
        c.add<q8p::Q8SplitKernel<4, 1>>("WK=4", 4), c.add<q8p::Q8SplitKernel<1, 1>>("WK=1", 1);
#ifdef B70_MUSE_2J_SWEEP
        const auto more = [&]<int WK>() {
            const std::string n = "WK=" + std::to_string(WK);
            if constexpr (WK != 4 && WK != 1) c.add<q8p::Q8SplitKernel<WK, 1>>(n, WK);
            c.add<q8p::Q8SplitKernel<WK, 1, Hint::stream>>(n + " stream", WK);
            c.add<q8p::Q8SplitKernel<WK, 1, Hint::none, false, 2, 1, true>>(n + " prefetch", WK);
            c.add<q8p::Q8SplitKernel<WK, 1, Hint::stream, false, 2, 1, true>>(n + " stream prefetch", WK);
        };
        more.template operator()<4>(), more.template operator()<3>(), more.template operator()<2>(), more.template operator()<1>();
        c.add<q8p::Q8SplitKernel<6, 1>>("WK=6", 6), c.add<q8p::Q8SplitKernel<1, 1, Hint::none, false, 2, 2>>("WK=1 WN=2", 1);
#endif
        c.time(o, flush);
    }
    {
        Cell c(q, "wo", GGML_Q8_0_P, kE, kWo, false);
        c.add<q8p::Q8SplitKernel<1, 1>>("WK=1", 1), c.add<q8p::Q8SplitKernel<1, 1, Hint::none, false, 2, 2, true>>("WK=1 WN=2 prefetch", 1);
#ifdef B70_MUSE_2J_SWEEP
        const auto more = [&]<int WK>() {
            const std::string n = "WK=" + std::to_string(WK);
            if constexpr (WK != 1) c.add<q8p::Q8SplitKernel<WK, 1>>(n, WK);
            c.add<q8p::Q8SplitKernel<WK, 1, Hint::none, false, 2, 2>>(n + " WN=2", WK);
            c.add<q8p::Q8SplitKernel<WK, 1, Hint::none, false, 2, 1, true>>(n + " prefetch", WK);
            if constexpr (WK != 1) c.add<q8p::Q8SplitKernel<WK, 1, Hint::none, false, 2, 2, true>>(n + " WN=2 prefetch", WK);
        };
        more.template operator()<1>(), more.template operator()<2>(), more.template operator()<3>(), more.template operator()<4>();
#endif
        c.time(o, flush);
    }
}
#endif

#if W2J_PARTS & 32
// The attention half of a layer again and again, 1 MiB written in between: arms differ in one or two launches, and the cached launches behind
// them pay for the write-backs that they avoid.
struct Link {
    uint32_t type;
    int N, K;
    std::vector<Launch> alts;
};
void chain(sycl::queue& q, const Options& o, uint8_t* flush, const char* name, std::vector<Link> links, const std::vector<std::pair<std::string, std::vector<int>>>& arms) {
    constexpr int kTimes = 8, M = 16;
    struct Room { Pool w; Buffer<float> y; Buffer<uint8_t> act; };
    std::vector<std::unique_ptr<Room>> rooms;
    Buffer<float> x(q, size_t(M) * kE);
    Buffer<uint64_t> extra(q, size_t(1) << 17);
    x.put(normals(x.n, 101));
    for (const Link& l : links) {
        rooms.push_back(std::unique_ptr<Room>(new Room{{q, l.type, weight_bytes(l.type, l.N, l.K) * kTimes, uint32_t(102 + rooms.size())}, {q, size_t(M) * size_t(l.N)}, {q, kq::scratch_bytes(M, l.K)}}));
        kq::launch_quant(q, x.p, rooms.back()->act.p, M, l.K);
    }
    q.wait_and_throw();
    const size_t n = arms.size(), k = links.size();
    std::vector<std::vector<double>> total(n);
    std::vector<std::vector<std::vector<double>>> part(n, std::vector<std::vector<double>>(k));
    for (int round = -1; round < o.rounds * 6; ++round)
        for (size_t i = 0; i < 2 * n; ++i) {
            const size_t a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ int(i & 63), kFlush).wait_and_throw();
            std::vector<sycl::event> e;
            for (int c = 0; c < kTimes; ++c)
                for (size_t j = 0; j < k; ++j) {
                    const Link& l = links[j];
                    Room& r = *rooms[j];
                    if (j + 1 == k) {
                        uint64_t* const to = extra.p;
                        q.parallel_for(sycl::range<1>(extra.n), [=](sycl::id<1> t) { to[t] = t[0] * 0x9e3779b97f4a7c15ull; });
                    }
                    e.push_back(l.alts[size_t(arms[a].second[j])](int8_args(one(l.type, r.w.w.p + weight_bytes(l.type, l.N, l.K) * size_t(c), r.y.p, l.N), r.act.p, l.K, M), l.N));
                }
            q.wait_and_throw();
            if (round < 0) continue;
            using namespace sycl::info;
            total[a].push_back(double(e.back().get_profiling_info<event_profiling::command_end>() - e[k - 1].get_profiling_info<event_profiling::command_end>()) * 1e-3 / (kTimes - 1));
            for (size_t c = 1; c < size_t(kTimes); ++c)
                for (size_t j = 0; j < k; ++j) part[a][j].push_back(us_of(e[c * k + j]));
        }
    for (size_t a = 0; a < n; ++a) {
        std::printf("CHAIN %-26s %-22s total %7.2f us  x%.4f  ", name, arms[a].first.c_str(), median(total[a]), median(total[0]) / median(total[a]));
        for (size_t j = 0; j < k; ++j) std::printf(" %7.2f", median(part[a][j]));
        std::printf("\n");
    }
    std::fflush(stdout);
}
void chain_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    using kq::Q5, kq::Q6;
    const Launch q8_4 = launch<q8p::Q8SplitKernel<4, 1>>(q), q8_1 = launch<q8p::Q8SplitKernel<1, 1>>(q), q8_a = launch<q8p::Q8SplitKernel<1, 1, q8p::Hint::none, false, 2, 2, true>>(q);
    const Launch q5 = launch<kq::SplitKernel<Q5, 4, 1, 1, false>>(q), q5_p = launch<kq::SplitKernel<Q5, 4, 1, 1, false, kq::kPastL2>>(q), q6 = launch<kq::SplitKernel<Q6, 4, 1, 1, false>>(q);
    const Link q8_qkv{GGML_Q8_0_P, kQkv, kE, {q8_4, q8_1}}, q5_gate{GGML_Q5_K, kGate, kE, {q5, q5_p}}, q6_wo{GGML_Q6_K, kE, kWo, {q6}};
    chain(q, o, flush, "Q8 qkv, Q5 gate, Q6 wo", {q8_qkv, q5_gate, q6_wo}, {{"before", {0, 0, 0}}, {"qkv WK=1", {1, 0, 0}}, {"gate past L2", {0, 1, 0}}, {"both", {1, 1, 0}}});
    chain(q, o, flush, "Q8 qkv, Q6 wo", {q8_qkv, q6_wo}, {{"before", {0, 0}}, {"qkv WK=1", {1, 0}}});
    chain(q, o, flush, "Q5 qkv+gate, Q6 wo", {{GGML_Q5_K, kQkv + kGate, kE, {q5, q5_p}}, q6_wo}, {{"before", {0, 0}}, {"past L2", {1, 0}}});
    chain(q, o, flush, "Q5 wo, Q8 qkv", {{GGML_Q5_K, kE, kWo, {q5, q5_p}}, q8_qkv}, {{"before", {0, 0}}, {"past L2", {1, 0}}});
    chain(q, o, flush, "Q8 wo, Q8 qkv", {{GGML_Q8_0_P, kE, kWo, {q8_1, q8_a}}, q8_qkv}, {{"before", {0, 0}}, {"prefetch", {1, 0}}, {"prefetch, qkv WK=1", {1, 1}}});
}
#endif

#if W2J_PARTS & 1
void flag_tests() {
    static const char* const names[7] = {"B70_MUSE_KQ_STREAM_L2", "B70_MUSE_KQ_STREAM_L2_HEAD", "B70_MUSE_KQ_STREAM_L2_GU", "B70_MUSE_KQ_STREAM_L2_DOWN", "B70_MUSE_KQ_STREAM_L2_SPLIT",
                                         "B70_MUSE_Q8P_QKV_KS1", "B70_MUSE_Q8P_WO_AHEAD"};
    std::vector<std::pair<bool, std::string>> before;
    for (const char* n : names) {
        const char* const v = std::getenv(n);
        before.push_back({v != nullptr, v ? v : ""});
    }
    int combos = 0;
    for (int code = 0; code < 2187; ++code, ++combos) {   // each unset, 0 or 1
        int s[7];
        for (int i = 0, c = code; i < 7; ++i, c /= 3) {
            s[i] = c % 3;
            if (s[i]) setenv(names[i], s[i] == 1 ? "0" : "1", 1);
            else unsetenv(names[i]);
        }
        const auto want = [&](int i, bool fallback) { return s[i] ? s[i] == 2 : fallback; };
        const bool any = s[0] != 1;   // on by default
        const kq::StreamL2 l = kq::parse_stream_l2();
        const q8p::FewRows f = q8p::parse_few_rows();
        check(l.head == (any && want(1, kq::kStreamL2.head)) && l.gate_up == (any && want(2, kq::kStreamL2.gate_up)) && l.down == (any && want(3, kq::kStreamL2.down)) &&
                  l.split == (any && want(4, kq::kStreamL2.split)) && f.qkv_ks1 == want(5, q8p::kFewRows.qkv_ks1) && f.wo_ahead == want(6, q8p::kFewRows.wo_ahead), "flags " + std::to_string(code));
    }
    for (int i = 0; i < 7; ++i) {
        if (before[size_t(i)].first) setenv(names[i], before[size_t(i)].second.c_str(), 1);
        else unsetenv(names[i]);
    }
    std::printf("NUM  %d settings of the flags\n", combos);
}
// The launchers of the graph against the kernels they should pick.
void prod_tests(sycl::queue& q) {
    using kq::Q5, kq::Q6;
    const kq::StreamL2 l2 = kq::parse_stream_l2();
    const q8p::FewRows few = q8p::parse_few_rows();
    Buffer<float> x(q, size_t(16) * kFf), y(q, size_t(16) * kFf);
    Buffer<uint8_t> act(q, kq::p32_scratch_bytes(16, kFf));
    x.put(normals(x.n, 91));
    const auto compare = [&](const std::string& what, int N, int M, const std::function<bool()>& live, const Launch& direct, const kq::Mats& m, int K) {
        q.memset(y.p, 0x77, y.n * 4);
        check(live(), what + ": taken");
        const auto got = y.get(y.n);
        q.memset(y.p, 0x77, y.n * 4);
        direct(int8_args(m, act.p, K, M), N);
        check(same_bytes(got, y.get(y.n)), what + " M=" + std::to_string(M) + ": other bits");
    };
    const auto single = [&](const char* what, uint32_t type, int N, int K, const Launch& direct) {
        Pool w(q, type, weight_bytes(type, N, K), 92);
        const kq::Mats m = one(type, w.w.p, y.p, N);
        for (int M : {2, 5, 9, 16})
            compare(std::string(type_name(type)) + " " + what, N, M, [&] {
                return type == GGML_Q8_0_P ? q8p::try_int8(q, m, x.p, act.p, act.n, K, M, false) : kq::try_int8(q, m, x.p, act.p, act.n, K, M, false, false);
            }, direct, m, K);
    };
    const auto down = [&](uint32_t type, const Launch& direct) {
        Pool w(q, type, weight_bytes(type, kE, kFf), 93);
        const kq::Mats m = one(type, w.w.p, y.p, kE);
        for (int M : {2, 5, 9, 16}) {
            kq::launch_quant_p32(q, x.p, act.p, M, kFf);
            compare(std::string(type_name(type)) + " down", kE, M, [&] {
                return type == GGML_Q8_0_P ? q8p::try_int8_p32(q, m, act.p, act.n, kFf, M) : kq::try_int8_p32(q, m, act.p, act.n, kFf, M);
            }, direct, m, kFf);
        }
    };
    {
        Pool w(q, GGML_Q5_K, 2 * kq::weight_bytes(GGML_Q5_K, kFf, kE), 94);
        kq::Mats m = one(GGML_Q5_K, w.w.p, y.p, kFf);
        m.add(w.w.p + w.w.n / 2, y.p, kFf);
        for (int M : {2, 5, 9, 16})
            compare("Q5_K gate_up", kFf, M, [&] { return kq::try_int8(q, m, x.p, act.p, act.n, kE, M, true, false, y.n * 4); },
                    launch<kq::SplitKernel<Q5, 1, 1, 2, true, 0, false, true>>(q), m, kE);
    }
    down(GGML_Q5_K, l2.down ? launch<kq::SplitKernel<Q5, 3, 1, 1, false, kq::kPastL2, true>>(q) : launch<kq::SplitKernel<Q5, 4, 1, 1, false, 0, true>>(q));
    down(GGML_Q6_K, launch<kq::SplitKernel<Q6, 3, 1, 1, false, 0, true>>(q));
    down(GGML_Q8_0_P, launch<q8p::Q8SplitKernel<4, 1, q8p::Hint::none, true>>(q));
    single("gate", GGML_Q5_K, kGate, kE, launch<kq::SplitKernel<Q5, 4, 1, 1, false>>(q));
    single("qkv", GGML_Q5_K, kQkv, kE, launch<kq::SplitKernel<Q5, 4, 1, 1, false>>(q));
    single("wo", GGML_Q5_K, kE, kWo, launch<kq::SplitKernel<Q5, 4, 1, 1, false>>(q));
    single("wo", GGML_Q6_K, kE, kWo, launch<kq::SplitKernel<Q6, 4, 1, 1, false>>(q));
    single("qkv", GGML_Q8_0_P, kQkv, kE, few.qkv_ks1 ? launch<q8p::Q8SplitKernel<1, 1>>(q) : launch<q8p::Q8SplitKernel<4, 1>>(q));
    single("qkv+gate", GGML_Q8_0_P, kQkv + kGate, kE, launch<q8p::Q8SplitKernel<2, 1>>(q));
    single("wo", GGML_Q8_0_P, kE, kWo, launch<q8p::Q8SplitKernel<1, 1>>(q));
    // Regression checks from cumulative W2H-2J audits (Carbon Pro + Codex Astra 6.3 xhigh).
    {
        // Multi-matrix Q8_0_P with total width % 32 == 0 but per-matrix n[i] % 32 == 16 must NOT cross a matrix boundary.
        constexpr int kSplitN = 48;
        Pool w(q, GGML_Q8_0_P, 2 * q8p::weight_bytes(kSplitN, kWo), 95);
        Buffer<float> y2(q, size_t(16) * kSplitN);
        kq::Mats m = one(GGML_Q8_0_P, w.w.p, y.p, kSplitN);
        m.add(w.w.p + w.w.n / 2, y2.p, kSplitN);
        q.memset(y.p, 0x77, size_t(16) * kSplitN * 4);
        q.memset(y2.p, 0x77, y2.n * 4);
        check(q8p::try_int8(q, m, x.p, act.p, act.n, kWo, 16, false), "Q8_0_P [48,48] wo: taken");
        const auto g0 = y.get(size_t(16) * kSplitN), g1 = y2.get(y2.n);
        q.memset(y.p, 0x77, size_t(16) * kSplitN * 4);
        q.memset(y2.p, 0x77, y2.n * 4);
        launch<q8p::Q8SplitKernel<1, 1>>(q)(int8_args(m, act.p, kWo, 16), 2 * kSplitN);
        check(same_bytes(g0, y.get(size_t(16) * kSplitN)) && same_bytes(g1, y2.get(y2.n)), "Q8_0_P [48,48] wo: matches WK=1 WN=1");
    }
    {
        // head_argmax_ok must reject picks overlapping partials (y[0]), scratch, or weights.
        auto* const fw = reinterpret_cast<const uint8_t*>(uintptr_t(0x100000000ull));
        auto* const fx = reinterpret_cast<const float*>(uintptr_t(0x200000000ull));
        auto* const fy = reinterpret_cast<float*>(uintptr_t(0x300000000ull));
        auto* const fsc = reinterpret_cast<const void*>(uintptr_t(0x400000000ull));
        auto* const fp = reinterpret_cast<const int32_t*>(uintptr_t(0x500000000ull));
        const size_t sc_cap = kq::scratch_bytes(2, kE);
        const kq::Mats hm = one(GGML_Q5_K, fw, fy, 202048);
        const bool ok_sep = kq::head_argmax_ok(hm, fx, fsc, sc_cap, kE, 2, false, 20.0f, 0.5f, fp);
        const bool bad_y = kq::head_argmax_ok(hm, fx, fsc, sc_cap, kE, 2, false, 20.0f, 0.5f, reinterpret_cast<const int32_t*>(fy + 1));
        const bool bad_sc = kq::head_argmax_ok(hm, fx, fsc, sc_cap, kE, 2, false, 20.0f, 0.5f, reinterpret_cast<const int32_t*>(fsc));
        const bool bad_w = kq::head_argmax_ok(hm, fx, fsc, sc_cap, kE, 2, false, 20.0f, 0.5f, reinterpret_cast<const int32_t*>(fw));
        check(ok_sep && !bad_y && !bad_sc && !bad_w, "head_argmax_ok accepts disjoint and rejects overlapping picks");
    }
}
#endif

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                  sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    Buffer<uint8_t> flush(q, kFlush);
    const auto stage = [&](const char* what, bool timed, const std::function<void()>& run) {
        if (!o.only.empty() ? o.only != what : timed && !o.bench) return;
        ++stages;
        const auto start = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
#if W2J_PARTS & 1
    stage("flags", false, [&] { flag_tests(); });
    stage("prod", false, [&] { prod_tests(q); });
#endif
#if W2J_PARTS & 2
    stage("pair", false, [&] { pair_tests(q, o, flush.p, false); });
    stage("layer", true, [&] { layer_tests(q, o, flush.p); });
    stage("dirty", true, [&] { pair_tests(q, o, flush.p, true); });
#endif
#if W2J_PARTS & 4
    stage("down", false, [&] { down_sweep(q, o, flush.p); });
#endif
#if W2J_PARTS & 8
    stage("narrow", false, [&] { narrow_sweep(q, o, flush.p); });
#endif
#if W2J_PARTS & 32
    stage("chain", true, [&] { chain_tests(q, o, flush.p); });
#endif
#if W2J_PARTS & 16
    stage("q8p", false, [&] { q8p_sweep(q, o, flush.p); });
#endif
}
} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) o.rounds = std::clamp(std::atoi(argv[++i]), 1, 1000);
        else {
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        device_tests(o);
        check(stages > 0, "at least one stage ran");
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("GPU_MUSE_2J%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench || W2J_PARTS != 63 ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
