// Muse Glimmer 1.5 on one B70, wave 1D: 512-row prompt chunks and 16-column team work-groups (muse_glimmer_int8_fast.hpp),
// the BF16 projections of DFlash-2 (muse_glimmer_bf16_fast.hpp), Q / K / V in one launch, and the top-k without a buffer.
//
//   (no flag)    host checks, numerics on the first GPU, then the ABBA times. The last line is GPU_MUSE_W1D PASS or FAIL.
//   --host       host checks only. Opens no device.
//   --no-bench   numerics only          --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --only NAME  team, bf16, qkv3 or topk
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//
// Times are never a check. A PICK line names the fastest arm of a cell and the one that the graph runs. The weights and
// activations are synthetic, so the errors compare the arms here and are not the errors on model activations.
#define B70_MUSE_DDTREE_STANDALONE   // no xe2_gemv.hpp
#include "muse_glimmer_dflash.hpp"
#include "muse_glimmer_int8_fast.hpp"
#include "muse_glimmer_bf16_fast.hpp"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace i8 = b70::muse::i8fast;
namespace bf = b70::muse::bf16fast;
namespace vn = b70::q4k_muse_vnni;
namespace df = b70::muse::df2;
using i8::Mode;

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
    const int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (int i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}

// ---- host checks ------------------------------------------------------------------------------------------------------
void host_tests() {
    // One 512-row chunk in the scratch that was made for 256 rows of two BF16 planes.
    for (int K : {4096, 6656, 19968, 33280})
        for (Mode mode : {Mode::p32, Mode::p256})
            check(i8::scratch_bytes(512, K, mode) && i8::scratch_bytes(512, K, mode) <= i8::prefill_packed_bytes(K), "512 rows fit prefill_packed");
    check(i8::project3_ks({4096, 1024, 1024}, 6656) == 8 && i8::project3_ks({2048, 1024, 1024}, 6656) == 8 &&
          i8::project3_ks({1024, 1024, 1024}, 6656) == 8, "Q / K / V keep the split of the separate launches on 1, 2 and 4 cards");
    check(i8::project3_ks({8192, 1024, 1024}, 6656) == 0, "no common split");
    check(i8::Config{}.team == i8::Team::whole, "a caller that asks for nothing gets TeamKernel");

    alignas(64) static uint8_t w[3][8 * 2176];
    alignas(64) static float x[8 * 512 + 16], y[3][8 * 32 + 16];
    alignas(64) static uint8_t s[8192];
    const size_t cap = i8::scratch_bytes(8, 512);
    const auto p3 = [&](const uint8_t* w1, float* y1, int n1, int K = 512, int M = 8, size_t c = 0, int ks = 0) {
        return i8::project3_ok({w[0], w1, w[2]}, x, s, c ? c : cap, {y[0], y1, y[2]}, {32, n1, 16}, K, M, Mode::p32, false, ks);
    };
    check(p3(w[1], y[1], 32), "a valid project3 is accepted");
    check(!p3(nullptr, y[1], 32) && !p3(w[1] + 4, y[1], 32) && !p3(w[1], nullptr, 32) && !p3(w[1], y[0], 32) &&
          !p3(w[1], reinterpret_cast<float*>(w[0]), 32) && !p3(w[1], x, 32), "project3 pointers");
    check(!p3(w[1], y[1], 24) && !p3(w[1], y[1], 0) && !p3(w[1], y[1], i8::kMaxDim) && !p3(w[1], y[1], 32, 500) &&
          !p3(w[1], y[1], 32, 512, 1) && !p3(w[1], y[1], 32, 512, 513) && !p3(w[1], y[1], 32, 512, 8, cap - 1) &&
          !p3(w[1], y[1], 32, 512, 8, cap, 5), "project3 shapes, scratch and split");

    const auto b = [&](const uint8_t* w_, const float* x_, const float* y_, int N = 16, int K = 256, int M = 8, int ks = 0, int parts = 2) {
        return bf::project_ok(w_, x_, y_, N, K, M, ks, parts);
    };
    check(b(w[0], x, y[0]) && b(w[0], x, y[0], 16, 256, 1) && b(w[0], x, y[0], 16, 256, 16, 8, 1), "a valid BF16 projection is accepted");
    check(!b(nullptr, x, y[0]) && !b(w[0], nullptr, y[0]) && !b(w[0], x, nullptr) && !b(w[0] + 2, x, y[0]) && !b(w[0], x + 1, y[0]) &&
          !b(w[0], x, y[0] + 1) && !b(w[0], x, x) && !b(w[0], x, reinterpret_cast<float*>(w[0])), "BF16 pointers");
    for (int N : {0, -16, 8, 24, std::numeric_limits<int>::max() - 15}) check(!b(w[0], x, y[0], N), "BF16 N");
    for (int K : {0, 128, 300, std::numeric_limits<int>::max() - 255}) check(!b(w[0], x, y[0], 16, K), "BF16 K");
    for (int M : {-1, 0, 17}) check(!b(w[0], x, y[0], 16, 256, M), "BF16 M");
    check(!b(w[0], x, y[0], 16, 256, 8, 3) && !b(w[0], x, y[0], 16, 256, 8, 13) && !b(w[0], x, y[0], 16, 256, 8, 0, 3), "BF16 split and parts");
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    check(df::topk_workspace(df::vocab) == 24000, "the workspace is the last term of extra_bytes(): 192000 bytes");
#endif
    std::printf("HOST_MUSE_W1D %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace sm = b70::sampler;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr size_t kFlush = size_t(128) << 20, kGuard = 4096;

struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only;
};

uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
// A spread of column scales, a few massive columns, and products of two normals for the SwiGLU rows of ffn_down.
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

struct Buffer {
    sycl::queue& q;
    void* p;
    Buffer(sycl::queue& q, size_t bytes) : q(q), p(sycl::aligned_alloc_device(64, bytes, q)) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    template <class T> T* as() { return static_cast<T*>(p); }
};
template <class T>
std::vector<T> read(sycl::queue& q, const T* p, size_t n) {
    std::vector<T> v(n);
    q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
    return v;
}
template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
void fill_guard(sycl::queue& q, void* p) { q.memset(p, 0x5a, kGuard); }
bool guard_ok(sycl::queue& q, const void* p) {
    const auto v = read(q, static_cast<const uint8_t*>(p), kGuard);
    return std::all_of(v.begin(), v.end(), [](uint8_t b) { return b == 0x5a; });
}

struct Err {
    double num = 0, den = 0, max = 0;
    bool finite = true;
    void add(double got, double want) {
        finite &= bool(std::isfinite(got));
        const double e = std::abs(got - want);
        num += e * e;
        den += want * want;
        max = std::max(max, e);
    }
    double rel() const { return finite ? std::sqrt(num / std::max(den, 1e-300)) : INFINITY; }
};

// Median times of the arms, each behind a flush of L2, in the order 1 2 .. n n .. 2 1.
struct Arm {
    std::string name;
    std::function<void()> run;
};
std::vector<double> abba(sycl::queue& q, uint8_t* flush, int rounds, const std::vector<Arm>& arms) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)   // the first one warms up
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            arms[a].run();
            q.wait_and_throw();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (round >= 0) t[a].push_back(us);
        }
    std::vector<double> med;
    for (auto& v : t) {
        std::sort(v.begin(), v.end());
        med.push_back((v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2);
    }
    return med;
}
// Prints every arm as a factor of the first one. gb and gop: weight bytes and int8 operations of one arm, times 1e-9.
void report(const std::string& cell, const std::vector<Arm>& arms, const std::vector<double>& us, double gb, double gop, const std::string& graph) {
    size_t best = 0;
    for (size_t a = 0; a < arms.size(); ++a) {
        if (us[a] < us[best]) best = a;
        std::printf("ABBA %-24s %-18s %9.1f us  x%.3f  %6.1f GB/s", cell.c_str(), arms[a].name.c_str(), us[a], us[0] / us[a], gb / us[a] * 1e6);
        if (gop > 0) std::printf("  %6.1f TOPS", gop / us[a] * 1e3);
        std::printf("\n");
    }
    std::printf("PICK %-24s fastest %s, the graph runs %s\n", cell.c_str(), arms[best].name.c_str(), graph.c_str());
    std::fflush(stdout);
}

// ---- Q4_K weights ---------------------------------------------------------------------------------------------------------
// As in the wave 1B test: rows repeat every 64 up to a factor of +-{1/2, 1, 2}, so FP64 has to do 64 rows and swapped columns
// still show.
constexpr int kPeriod = 64;
int row_exp(int row) { return row / kPeriod % 3 - 1; }
bool row_neg(int row) { return row / kPeriod / 3 % 2; }
double row_factor(int row) { return std::ldexp(row_neg(row) ? -1.0 : 1.0, row_exp(row)); }
uint16_t half_bits(float v) {   // truncates; normal range only
    const uint32_t u = std::bit_cast<uint32_t>(v);
    return uint16_t(((u >> 16) & 0x8000u) | ((((u >> 23) & 255u) - 112u) << 10) | ((u >> 13) & 1023u));
}
struct Weights {
    int n, k;
    std::vector<uint8_t> raw;
    std::vector<vn::PackedUniformQ4KTile16x256> tiles;
    Weights(int n, int k, uint32_t seed) : n(n), k(k), raw(size_t(n) * (k / 256) * 144), tiles(vn::packed_bytes(n, k) / vn::kTileBytes) {
        parallel(n, [this, seed](int row) {
            for (int b = 0; b < this->k / 256; ++b) {
                uint8_t* p = raw.data() + (size_t(row) * (this->k / 256) + b) * 144;
                const uint32_t id = mix(seed * 7919u + uint32_t(row % kPeriod) * 1024u + uint32_t(b));
                const uint32_t m = 24u + (id >> 10) % 16u;
                const uint16_t d = uint16_t(0x1400u | (id & 1023u));
                const uint16_t dm = half_bits(7.5f * b70::f16_bits_to_f32(d) / float(m));   // codes centred on zero
                const int shift = row_exp(row) * 1024 + (row_neg(row) ? 0x8000 : 0);
                const uint16_t dr = uint16_t(d + shift), dmr = uint16_t(dm + shift);
                std::memcpy(p, &dr, 2);
                std::memcpy(p + 2, &dmr, 2);
                const uint32_t h[3] = {0x01010101u, (m | ((m & 48u) << 2)) * 0x01010101u, (1u | ((m & 15u) << 4)) * 0x01010101u};
                std::memcpy(p + 4, h, 12);
                for (uint32_t i = 0; i < 128; ++i) {
                    const uint32_t r = mix(id + i * 0x9e3779b9u);
                    const uint32_t lo = (r & 7u) + ((r >> 3) & 7u) + ((r >> 6) & 1u), hi = ((r >> 7) & 7u) + ((r >> 10) & 7u) + ((r >> 13) & 1u);
                    p[16 + i] = uint8_t(lo | (hi << 4));
                }
            }
        });
        if (!vn::uniform_rows(raw.data(), n, k) || !vn::pack_uniform_q4k_rows_to_vnni(raw.data(), n, k, reinterpret_cast<uint8_t*>(tiles.data())))
            throw std::runtime_error("the production packer refused the weights");
    }
    size_t bytes() const { return tiles.size() * sizeof(tiles[0]); }
};
struct Ref {   // [M, 64] in FP64
    std::vector<double> v;
    double at(int m, int row) const { return v[size_t(m) * kPeriod + row % kPeriod] * row_factor(row) / row_factor(row % kPeriod); }
};
Ref reference(const Weights& w, const std::vector<float>& x, int M) {
    Ref ref;
    ref.v.resize(size_t(M) * kPeriod);
    parallel(std::min(w.n, kPeriod), [&](int row) {
        std::vector<double> c(w.k);
        for (int b = 0; b < w.k / 256; ++b) {
            const uint8_t* p = w.raw.data() + (size_t(row) * (w.k / 256) + b) * 144;
            uint32_t h[4];
            std::memcpy(h, p, 16);
            const double d = b70::f16_bits_to_f32(uint16_t(h[0])), lo = b70::f16_bits_to_f32(uint16_t(h[0] >> 16));
            for (int k = 0; k < 256; ++k) c[size_t(b) * 256 + k] = d * vn::raw_nibble(p, k) - lo * double(h[2] & 63u);
        }
        for (int m = 0; m < M; ++m) {
            const float* xm = x.data() + size_t(m) * w.k;
            double s[8] = {};
            for (int k = 0; k < w.k; k += 8)
                for (int i = 0; i < 8; ++i) s[i] += c[k + i] * double(xm[k + i]);
            ref.v[size_t(m) * kPeriod + row] = s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
        }
    });
    return ref;
}
double swiglu(double g, double u) { return g / (1.0 + std::exp(-g)) * u; }

struct Matrices {
    std::vector<Weights> host;
    std::vector<std::unique_ptr<Buffer>> dev;
    size_t bytes = 0;
    void add(sycl::queue& q, int n, int k) {
        host.emplace_back(n, k, 11u + 13u * uint32_t(host.size()));
        dev.push_back(std::make_unique<Buffer>(q, host.back().bytes()));
        q.memcpy(dev.back()->p, host.back().tiles.data(), host.back().bytes()).wait_and_throw();
        bytes += host.back().bytes();
    }
    const uint8_t* at(size_t j) { return dev[j]->as<uint8_t>(); }
};

// ---- 1. team kernels at 256 and 512 rows ---------------------------------------------------------------------------------
// False: this work-group does not fit, and nothing was submitted.
template <int ROWS, int NC, int KP, bool PAIR>
bool tile(sycl::queue& q, Mode mode, const i8::Args& a) {
    const auto go = [&]<Mode MO>() {
        using Kernel = i8::TeamTileKernel<MO, ROWS, NC, KP, PAIR>;
        if constexpr (Kernel::kFits) {
            i8::submit_tile<Kernel>(q, a);
            return true;
        } else {
            return false;
        }
    };
    return mode == Mode::p32 ? go.template operator()<Mode::p32>() : go.template operator()<Mode::p256>();
}
struct Variant {
    const char* name;
    int rows;         // of a work-group; more rows take several
    bool same_bits;   // as TeamKernel: K is added up in one part
    bool (*run)(sycl::queue&, Mode, const i8::Args&);
};
constexpr Variant kVariants[] = {
    {"nc16", 256, true, tile<256, 16, 1, false>},        {"nc16", 512, true, tile<512, 16, 1, false>},
    {"nc32", 256, true, tile<256, 32, 1, false>},        {"nc16-k2", 256, false, tile<256, 16, 2, false>},
    {"nc16-k2", 512, false, tile<512, 16, 2, false>},    {"nc32-k2", 256, false, tile<256, 32, 2, false>},
    {"nc32-k2", 512, false, tile<512, 32, 2, false>},    {"pair32", 256, true, tile<256, 32, 1, true>},
    {"pair32", 512, true, tile<512, 32, 1, true>},       {"pair32-k2", 256, false, tile<256, 32, 2, true>},
    {"pair32-k2", 512, false, tile<512, 32, 2, true>},
};

struct TeamCase {
    const char* name;
    std::vector<int> n;   // one width, four, or gate = up
    int K;
    bool gate_up, heavy;
};
struct TeamRunner {
    static constexpr int kMax = 512;
    sycl::queue& q;
    const TeamCase& c;
    Matrices w;
    int width = 0;
    std::vector<float> xh;
    size_t cap;
    Buffer x, scratch, y;

    static size_t out_floats(const TeamCase& c) {
        size_t s = 0;
        for (int n : c.n) s += size_t(n);
        return s * kMax;
    }
    TeamRunner(sycl::queue& q, const TeamCase& c)
        : q(q), c(c), xh(activations(kMax, c.K, c.heavy, 21)), cap(i8::prefill_packed_bytes(c.K)), x(q, xh.size() * 4),
          scratch(q, cap + kGuard), y(q, out_floats(c) * 4 + kGuard) {
        for (int n : c.n) {
            width += n;
            w.add(q, n, c.K);
        }
        if (c.gate_up) w.add(q, c.n[0], c.K);
        q.memcpy(x.p, xh.data(), xh.size() * 4).wait_and_throw();
    }
    float* out(size_t j, int M) {   // the outputs lie behind each other: [M, n0], [M, n1] ...
        float* p = y.as<float>();
        for (size_t i = 0; i < j; ++i) p += size_t(M) * c.n[i];
        return p;
    }
    // Rows m0 .. m0 + m of a chunk of M.
    void run(Mode mode, int M, int m0, int m, i8::Team team) {
        const float* in = x.as<float>() + size_t(m0) * c.K;
        const auto to = [&](size_t j) { return out(j, M) + size_t(m0) * c.n[j]; };
        bool ok;
        if (c.gate_up) ok = i8::try_gate_up_swiglu(q, w.at(0), w.at(1), in, scratch.p, cap, to(0), c.n[0], c.K, m, mode);
        else if (c.n.size() == 4)
            ok = i8::try_project4(q, {w.at(0), w.at(1), w.at(2), w.at(3)}, in, scratch.p, cap, {to(0), to(1), to(2), to(3)},
                                  {c.n[0], c.n[1], c.n[2], c.n[3]}, c.K, m, mode, false, 0, team);
        else ok = i8::try_project(q, w.at(0), in, scratch.p, cap, to(0), c.n[0], c.K, m, mode, false, 0, team);
        if (!ok) throw std::runtime_error(std::string(c.name) + ": a valid call was refused");
    }
    bool run(const Variant& v, Mode mode, int M) {
        i8::Args a{};
        a.w0 = w.at(0), a.y0 = out(0, M), a.n0 = c.n[0];
        if (c.n.size() == 4) {
            a.w1 = w.at(1), a.w2 = w.at(2), a.w3 = w.at(3);
            a.y1 = out(1, M), a.y2 = out(2, M), a.y3 = out(3, M);
            a.n1 = c.n[1], a.n2 = c.n[2], a.n3 = c.n[3];
        }
        a.rec = scratch.as<uint8_t>(), a.K = c.K, a.M = M, a.mtiles = i8::pad_rows(M) / 8;
        if (!i8::try_quant_act(q, x.as<float>(), scratch.p, cap, M, c.K, mode)) throw std::runtime_error("quant_act refused");
        return v.run(q, mode, a);
    }
    std::vector<float> result(int M) { return read(q, y.as<float>(), size_t(M) * width); }
    void clear(int M) { q.memset(y.p, 0x5a, size_t(M) * width * 4 + kGuard); }

    void numerics() {
        std::vector<Ref> ref;
        for (const auto& h : w.host) ref.push_back(reference(h, xh, kMax));
        const auto error = [&](const std::vector<float>& got, int M) {
            Err e;
            const float* p = got.data();
            for (size_t j = 0; j < c.n.size(); p += size_t(M) * c.n[j], ++j)
                for (int m = 0; m < M; ++m)
                    for (int row = 0; row < c.n[j]; ++row)
                        e.add(p[size_t(m) * c.n[j] + row], c.gate_up ? swiglu(ref[0].at(m, row), ref[1].at(m, row)) : ref[j].at(m, row));
            return e;
        };
        for (Mode mode : {Mode::p32, Mode::p256})
            for (int M : {256, 512, 129, 200, 257, 300, 511}) {
                const std::string at = std::string(c.name) + " " + i8::mode_name(mode) + " M=" + std::to_string(M);
                clear(M);
                fill_guard(q, scratch.as<uint8_t>() + i8::scratch_bytes(M, c.K, mode));
                run(mode, M, 0, M, i8::Team::whole);
                const auto want = result(M);
                const Err e = error(want, M);
                check(e.rel() < 0.05, at + " TeamKernel error " + std::to_string(e.rel()));
                check(guard_ok(q, y.as<float>() + size_t(M) * width) &&
                      guard_ok(q, scratch.as<uint8_t>() + i8::scratch_bytes(M, c.K, mode)), at + " writes past its output or scratch");
                if (M <= 256 || M == 512) std::printf("NUM  %-28s TeamKernel relL2 %.2e max_abs %.2e\n", at.c_str(), e.rel(), e.max);
                clear(M);
                run(mode, M, 0, M, i8::Team::balanced);
                const auto bal = result(M);
                const bool pair_ok = !c.gate_up && (c.n[0] % 32 == 0) && (c.n[1] % 32 == 0) && (c.n[2] % 32 == 0) && (c.n[3] % 32 == 0);
                const bool uses_k2 = pair_ok && (mode == Mode::p256 ? c.K >= 6656 : c.K >= 16384);
                check(guard_ok(q, y.as<float>() + size_t(M) * width), at + " Team::balanced writes past its output");
                if (uses_k2) {
                    const Err eb = error(bal, M);
                    Err d;
                    for (size_t i = 0; i < bal.size(); ++i) d.add(bal[i], want[i]);
                    check(eb.rel() < 0.05 && d.rel() < 5e-4, at + " Team::balanced error " + std::to_string(eb.rel()) + ", against TeamKernel " + std::to_string(d.rel()));
                } else {
                    check(same_bits(bal, want), at + " Team::balanced has the bits of TeamKernel");
                }
                if (M == 512) {
                    clear(M);
                    run(mode, M, 0, 256, i8::Team::whole);
                    run(mode, M, 256, 256, i8::Team::whole);
                    check(same_bits(result(M), want), at + " has the bits of two chunks of 256");
                }
                if (c.gate_up || (M != 256 && M != 512 && M != 300)) continue;
                for (const Variant& v : kVariants) {
                    if (M <= 256 && v.rows != 256) continue;
                    clear(M);
                    if (!run(v, mode, M)) continue;
                    const auto got = result(M);
                    const std::string name = at + " " + v.name + "x" + std::to_string(v.rows);
                    check(guard_ok(q, y.as<float>() + size_t(M) * width), name + " writes past its output");
                    if (v.same_bits) {
                        check(same_bits(got, want), name + " has the bits of TeamKernel");
                    } else {
                        const Err ev = error(got, M);
                        Err d;
                        for (size_t i = 0; i < got.size(); ++i) d.add(got[i], want[i]);
                        check(ev.rel() < 0.05 && d.rel() < 5e-4, name + " error " + std::to_string(ev.rel()) + ", against TeamKernel " + std::to_string(d.rel()));
                    }
                }
            }
    }
    void bench(uint8_t* flush, int rounds) {
        for (Mode mode : {Mode::p32, Mode::p256})
            for (int M : {256, 512}) {
                std::vector<Arm> arms;
                if (M == 512) arms.push_back({"team 2 x 256", [=, this] {
                    run(mode, M, 0, 256, i8::Team::whole);
                    run(mode, M, 256, 256, i8::Team::whole);
                }});
                arms.push_back({"team " + std::to_string(M), [=, this] { run(mode, M, 0, M, i8::Team::whole); }});
                if (!c.gate_up)
                    for (const Variant& v : kVariants) {
                        if (M == 256 && v.rows != 256) continue;
                        if (run(v, mode, M)) arms.push_back({std::string(v.name) + " x " + std::to_string(v.rows), [=, this, &v] { run(v, mode, M); }});
                    }
                q.wait_and_throw();
                const auto us = abba(q, flush, rounds, arms);
                const bool pair_ok = (c.n[0] % 32 == 0) && (c.n[1] % 32 == 0) && (c.n[2] % 32 == 0) && (c.n[3] % 32 == 0);
                const std::string gname = c.gate_up ? "team " + std::to_string(M)
                    : mode == Mode::p256 ? (pair_ok ? (c.K >= 6656 ? "pair32-k2 x 256" : "pair32 x 256") : "nc16 x 256")
                    : (pair_ok && c.K >= 16384 ? "pair32-k2 x 256" : "nc16 x 256");
                report(std::string(c.name) + " " + i8::mode_name(mode) + " M=" + std::to_string(M), arms, us, double(w.bytes) * 1e-9,
                       2e-9 * M * c.K * width * (c.gate_up ? 2 : 1), gname);
            }
    }
};
void team_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    const TeamCase cases[] = {
        {"down", {6656}, 19968, false, true},
        {"qkv_gate", {4096, 256, 256, 4096}, 6656, false, false},
        {"wo", {6656}, 4096, false, false},
        {"gate_up", {19968}, 6656, true, false},
        {"odd", {48, 16, 80, 32}, 1280, false, false},   // odd numbers of column tiles and of 256-K blocks
    };
    for (const TeamCase& c : cases) {
        TeamRunner r(q, c);
        r.numerics();
        if (o.bench && c.K > 1280) r.bench(flush, o.rounds);
    }
}

// ---- 2. BF16 projections ---------------------------------------------------------------------------------------------------
// The three launches behind launch_gemm(BF16) for these shapes at 16 rows, rewritten here to keep xe2_gemv.hpp out: split x
// into two planes, EsimdXmxBf16Kernel<2, 2, true>, then the sum of the K parts. Below 16 rows launch_gemm takes one-tile
// kernels of the same arithmetic.
uint16_t round_scalar(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
struct ThreeLaunch : vn::EsimdProps {
    const uint32_t* w;
    const bf16* p;
    float* part;
    int N, K, M, ks;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        const int g = int(it.get_group(0)), s = g % ks, col = (g / ks * 2 + int(it.get_local_id(0))) * 16, span = K / ks;
        const unsigned pitch = unsigned(K) * 2u - 1u;
        es::simd<float, 128> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        for (int k = s * span; k < (s + 1) * span; k += 16) {
            es::simd<uint32_t, 128> b = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(w, pitch, unsigned(N) - 1u, pitch, k / 2, col);
            const es::simd<bf16, 256> wb = b.template bit_cast_view<bf16>();
            #pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    es::simd<bf16, 128> a = esx::lsc_load_2d<bf16, 16, 8>(p + size_t(plane) * 16 * K, pitch, 15u, pitch, k, i * 8);
                    acc[i] = xmx::dpas<8, 8, float>(acc[i], wb, a);
                }
            }
        }
        float* const out = part + size_t(s) * M * N;
        #pragma unroll
        for (int r = 0; r < 16; ++r)
            if (r < M) es::block_store<float, 16>(out + size_t(r) * N + col, es::simd<float, 16>(acc[r / 8].template select<16, 1>(r % 8 * 16)));
    }
};
void three_launches(sycl::queue& q, const uint8_t* w, const float* x, bf16* planes, float* part, float* y, int N, int K, int M, int ks) {
    q.parallel_for(sycl::nd_range<1>(size_t(16) * K, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        const float v = i / K < size_t(M) ? x[i] : 0.0f;
        const uint16_t hi = round_scalar(v), lo = round_scalar(v - sycl::bit_cast<float>(uint32_t(hi) << 16));
        planes[i] = sycl::bit_cast<bf16>(hi);
        planes[size_t(16) * K + i] = sycl::bit_cast<bf16>(lo);
    });
    q.parallel_for(sycl::nd_range<2>({size_t(N / 32) * ks * 2, 1}, {2, 1}),
                   ThreeLaunch{{}, reinterpret_cast<const uint32_t*>(w), planes, part, N, K, M, ks});
    const size_t total = size_t(M) * N;
    q.parallel_for(sycl::nd_range<1>((total + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        float v = part[i];
        for (int s = 1; s < ks; ++s) v += part[size_t(s) * total + i];
        y[i] = v;
    });
}

struct Bf16Variant {
    int ks, parts;
    bool (*run)(sycl::queue&, const uint8_t*, const float*, float*, int, int, int);
};
template <int KS, int PARTS> constexpr Bf16Variant kBf{KS, PARTS, bf::try_project_with<KS, PARTS>};
constexpr Bf16Variant kBfVariants[] = {kBf<4, 2>,  kBf<8, 2>,  kBf<13, 2>, kBf<16, 2>, kBf<26, 2>, kBf<52, 2>,
                                       kBf<4, 1>,  kBf<8, 1>,  kBf<13, 1>, kBf<16, 1>, kBf<26, 1>, kBf<52, 1>};
void bf16_case(sycl::queue& q, const Options& o, uint8_t* flush, const char* name, int N, int base_ks, int copies) {
    constexpr int K = 6656, kRows = 16;
    // As in the model: rows of BF16 with a spread of scales. Every copy is another matrix in memory, so a step of ten
    // conv_proj reads ten matrices from DRAM.
    std::vector<uint16_t> wh(size_t(N) * K);
    parallel(N, [&](int n) {
        const float scale = 0.02f * std::exp(0.4f * normal(uint32_t(n) + 991u));
        for (int k = 0; k < K; ++k) wh[size_t(n) * K + k] = round_scalar(scale * normal(mix(uint32_t(n) * 40503u) + uint32_t(k)));
    });
    std::vector<std::unique_ptr<Buffer>> w;
    for (int i = 0; i < copies; ++i) {
        w.push_back(std::make_unique<Buffer>(q, wh.size() * 2));
        q.memcpy(w.back()->p, wh.data(), wh.size() * 2).wait_and_throw();
    }
    const auto xh = activations(kRows, K, false, 77);
    Buffer x(q, xh.size() * 4), y(q, size_t(kRows) * N * 4 + kGuard), planes(q, size_t(2) * kRows * K * 2), part(q, size_t(base_ks) * kRows * N * 4);
    q.memcpy(x.p, xh.data(), xh.size() * 4).wait_and_throw();
    std::vector<double> ref(size_t(kRows) * N);
    parallel(N, [&](int n) {
        for (int m = 0; m < kRows; ++m) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += double(std::bit_cast<float>(uint32_t(wh[size_t(n) * K + k]) << 16)) * double(xh[size_t(m) * K + k]);
            ref[size_t(m) * N + n] = s;
        }
    });
    float* const out = y.as<float>();
    const auto base = [&](int copy, int M) {
        three_launches(q, w[copy]->as<uint8_t>(), x.as<float>(), planes.as<bf16>(), part.as<float>(), out, N, K, M, base_ks);
    };
    const auto error = [&](const std::vector<float>& got) {
        Err e;
        for (size_t i = 0; i < got.size(); ++i) e.add(got[i], ref[i]);
        return e;
    };
    for (int M : {1, 2, 3, 4, 8, 9, 15, 16}) {
        const size_t count = size_t(M) * N;
        const std::string at = std::string(name) + " M=" + std::to_string(M);
        base(0, M);
        const auto three = read(q, out, count);
        const Err e3 = error(three);
        check(e3.rel() < 1e-4, at + " three launches");
        std::printf("NUM  %-28s three launches relL2 %.2e max_abs %.2e", at.c_str(), e3.rel(), e3.max);
        std::vector<float> graph;
        for (const Bf16Variant& v : kBfVariants) {
            const std::string arm = at + " ks=" + std::to_string(v.ks) + " parts=" + std::to_string(v.parts);
            q.memset(out, 0x5a, count * 4 + kGuard);
            check(v.run(q, w[0]->as<uint8_t>(), x.as<float>(), out, N, K, M), arm + " accepted");
            const auto got = read(q, out, count);
            const Err e = error(got);
            check(guard_ok(q, out + count), arm + " writes past its output");
            check(e.rel() < (v.parts == 2 ? 1e-4 : 5e-3), arm + " error " + std::to_string(e.rel()));
            if (v.ks == base_ks && v.parts == 2) check(same_bits(got, three), arm + " has the bits of the three launches");
            if (v.ks == bf::select_ks(N, K, M)) {
                std::printf(" | ks=%d parts=%d %.2e %.2e", v.ks, v.parts, e.rel(), e.max);
                if (v.parts == 2) graph = got;
            }
        }
        std::printf("\n");
        q.memset(out, 0x5a, count * 4);
        check(bf::try_project(q, w[0]->as<uint8_t>(), x.as<float>(), out, N, K, M), at + " production call accepted");
        check(same_bits(read(q, out, count), graph), at + " the production call repeats its bits");
    }
    if (!o.bench) return;
    for (int M : {4, 15, 16}) {
        const auto graph_name = "ks=" + std::to_string(bf::select_ks(N, K, M)) + " parts=2";
        std::vector<Arm> arms{{"synthetic-3lnch", [&, M] { for (int i = 0; i < copies; ++i) base(i, M); }}};
        for (const Bf16Variant& v : kBfVariants)
            arms.push_back({"ks=" + std::to_string(v.ks) + " parts=" + std::to_string(v.parts), [&, v, M] {
                for (int i = 0; i < copies; ++i)
                    if (!v.run(q, w[i]->as<uint8_t>(), x.as<float>(), out, N, K, M)) throw std::runtime_error("BF16 call refused");
            }});
        report(std::to_string(copies) + " x " + name + " M=" + std::to_string(M), arms, abba(q, flush, o.rounds, arms),
               double(copies) * double(wh.size()) * 2e-9, 0, graph_name);
    }
}

// ---- 3. Q / K / V in one launch ------------------------------------------------------------------------------------------------
void qkv3_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    constexpr int K = 6656, kLayers = 5, kRows = 16;
    constexpr int n[3] = {4096, 1024, 1024};
    Matrices w;
    for (int l = 0; l < kLayers; ++l)
        for (int v : n) w.add(q, v, K);
    const auto xh = activations(kRows, K, false, 5);
    const size_t cap = i8::prefill_packed_bytes(K), total = size_t(kRows) * 6144;
    Buffer x(q, xh.size() * 4), scratch(q, cap), y(q, total * 4 + kGuard);
    q.memcpy(x.p, xh.data(), xh.size() * 4).wait_and_throw();
    float* const out = y.as<float>();
    const auto separate = [&](int l, Mode mode, int M, int ks) {
        float* const to[3] = {out, out + size_t(M) * n[0], out + size_t(M) * (n[0] + n[1])};
        for (int j = 0; j < 3; ++j)
            if (!i8::try_project(q, w.at(size_t(l * 3 + j)), x.as<float>(), scratch.p, cap, to[j], n[j], K, M, mode, j > 0, ks))
                throw std::runtime_error("project refused");
    };
    const auto fused = [&](int l, Mode mode, int M, int ks) {
        const size_t j = size_t(l) * 3;
        if (!i8::try_project3(q, {w.at(j), w.at(j + 1), w.at(j + 2)}, x.as<float>(), scratch.p, cap,
                              {out, out + size_t(M) * n[0], out + size_t(M) * (n[0] + n[1])}, n, K, M, mode, false, ks))
            throw std::runtime_error("project3 refused");
    };
    std::vector<Ref> ref;
    for (int j = 0; j < 3; ++j) ref.push_back(reference(w.host[size_t(j)], xh, kRows));
    for (Mode mode : {Mode::p32, Mode::p256})
        for (int M : {2, 3, 4, 8, 9, 15, 16})
            for (int ks : {0, 4, 3}) {   // 0: as the graph
                const std::string at = std::string("qkv3 ") + i8::mode_name(mode) + " M=" + std::to_string(M) + " ks=" + std::to_string(ks);
                const size_t count = size_t(M) * 6144;
                separate(0, mode, M, ks);
                const auto want = read(q, out, count);
                q.memset(out, 0x5a, total * 4 + kGuard);
                fused(0, mode, M, ks);
                check(same_bits(read(q, out, count), want), at + " has the bits of three launches");
                check(guard_ok(q, out + count), at + " writes past its output");
                Err e;
                const float* p = want.data();
                for (int j = 0; j < 3; p += size_t(M) * n[j], ++j)
                    for (int m = 0; m < M; ++m)
                        for (int row = 0; row < n[j]; ++row) e.add(p[size_t(m) * n[j] + row], ref[size_t(j)].at(m, row));
                check(e.rel() < 0.05, at + " error " + std::to_string(e.rel()));
                if (!ks) std::printf("NUM  %-28s relL2 %.2e max_abs %.2e\n", at.c_str(), e.rel(), e.max);
            }
    if (!o.bench) return;
    for (Mode mode : {Mode::p32, Mode::p256})
        for (int M : {4, 16}) {
            const auto all = [&, mode, M](const auto& f, int ks) { return [&, f, mode, M, ks] { for (int l = 0; l < kLayers; ++l) f(l, mode, M, ks); }; };
            const std::vector<Arm> arms{{"3 launches", all(separate, 0)}, {"fused ks=8", all(fused, 0)}, {"fused ks=4", all(fused, 4)}, {"fused ks=3", all(fused, 3)}};
            report(std::string("5 x qkv3 ") + i8::mode_name(mode) + " M=" + std::to_string(M), arms, abba(q, flush, o.rounds, arms),
                   double(w.bytes) * 1e-9, 2e-9 * M * K * 6144 * kLayers, "fused ks=8");
        }
}

// ---- 4. top-k ---------------------------------------------------------------------------------------------------------------
void topk_tests(sycl::queue& q, const Options& o) {
    constexpr int kRows = df::proposals, V = df::vocab;
    constexpr float inf = std::numeric_limits<float>::infinity();
    const size_t keys = df::topk_workspace(V);
    Buffer logits(q, size_t(kRows) * V * 4), work(q, keys * 8 + kGuard);
    Buffer cand_a(q, kRows * df::topk * sizeof(sm::Cand)), cand_b(q, kRows * df::topk * sizeof(sm::Cand)), n_a(q, kRows * 4), n_b(q, kRows * 4);
    const auto random = [](int m, int i) { return 6.0f * normal(uint32_t(m) * 1000003u + uint32_t(i)); };
    struct Pattern {
        const char* name;
        std::function<float(int, int)> at;
    };
    const Pattern patterns[] = {
        {"normal", random},
        {"negative", [=](int m, int i) { return -100.0f - std::abs(random(m, i)); }},
        {"ties", [=](int m, int i) { return std::round(random(m, i)); }},
        {"two values", [](int m, int i) { return mix(uint32_t(m * 7 + i)) % 5 ? -1.0f : 1.0f; }},
        {"all equal", [](int, int) { return 0.25f; }},
        {"signed zeros", [](int, int i) { return i & 1 ? 0.0f : -0.0f; }},
        // One huge value puts all others in one bin of the linear histogram: the exact radix passes.
        {"skewed", [=](int m, int i) { return i == 777 * (m + 1) ? 1e30f : random(m, i); }},
        {"skewed ties", [](int, int i) { return i % 4096 == 5 ? 1e30f : float(i % 3); }},
        {"float range", [=](int m, int i) { return i % 1001 == 3 ? FLT_MAX : i % 1001 == 4 ? -FLT_MAX : random(m, i); }},
        {"inf and nan", [=](int m, int i) {
            const uint32_t r = mix(uint32_t(i) ^ uint32_t(m) << 20) % 8;
            return r == 0 ? -inf : r == 1 ? inf : r == 2 ? std::numeric_limits<float>::quiet_NaN() : random(m, i);
        }},
        {"seven live", [=](int m, int i) { return i % 30011 == 9 ? random(m, i) : -inf; }},
        {"none live", [=](int, int) { return -inf; }},
        {"subnormal", [](int, int i) { return float(i % 97) * 1e-42f; }},
    };
    struct Shape { int width, first; };
    // One card, the shares of two and four, and the edges of one tile of 4096.
    const Shape shapes[] = {{V, 0}, {V / 2, V / 2}, {V / 4, 3 * (V / 4)}, {4097, 0}, {4096, 64}, {17, 0}, {5, 0}};
    for (const Pattern& p : patterns) {
        std::vector<float> h(size_t(kRows) * V);
        parallel(kRows, [&](int m) { for (int i = 0; i < V; ++i) h[size_t(m) * V + i] = p.at(m, i); });
        q.memcpy(logits.p, h.data(), h.size() * 4).wait_and_throw();
        for (const Shape& s : shapes)
            for (int rows : {1, 3, 8, 15}) {
                const std::string at = std::string("topk ") + p.name + " width=" + std::to_string(s.width) + " n=" + std::to_string(rows);
                for (Buffer* b : {&cand_a, &cand_b}) q.memset(b->p, 0x5a, kRows * df::topk * sizeof(sm::Cand));
                for (Buffer* b : {&n_a, &n_b}) q.memset(b->p, 0x5a, kRows * 4);
                uint64_t* const end = work.as<uint64_t>() + df::topk_workspace(s.width);
                fill_guard(q, end);
                sm::launch_local_topk(q, logits.as<float>(), uint32_t(rows), uint32_t(s.width), uint32_t(s.first), df::topk, cand_a.as<sm::Cand>(), n_a.as<uint32_t>());
                df::launch_df2_local_topk(q, logits.as<float>(), rows, s.width, s.first, cand_b.as<sm::Cand>(), n_b.as<uint32_t>(), work.as<uint64_t>());
                const auto ca = read(q, cand_a.as<uint32_t>(), kRows * df::topk * 2), cb = read(q, cand_b.as<uint32_t>(), kRows * df::topk * 2);
                const auto na = read(q, n_a.as<uint32_t>(), kRows), nb = read(q, n_b.as<uint32_t>(), kRows);
                check(same_bits(ca, cb) && same_bits(na, nb), at + " has the candidates of launch_local_topk");
                check(guard_ok(q, end), at + " writes past its workspace");
                if (std::string(p.name) == "subnormal") continue;   // the device may flush them, both launchers alike
                // Both against the definition, for the last row.
                const int m = rows - 1;
                std::vector<uint64_t> want;
                for (int i = 0; i < s.width; ++i) {
                    const float v = sm::canon_logit(h[size_t(m) * s.width + i]);
                    if (sm::live_logit(v)) want.push_back(sm::order_key(v, uint32_t(s.first + i)));
                }
                const size_t take = std::min<size_t>(want.size(), df::topk);
                std::partial_sort(want.begin(), want.begin() + long(take), want.end());
                bool ok = nb[size_t(m)] == take;
                for (size_t j = 0; ok && j < take; ++j) {
                    const float v = sm::key_logit(want[j]);
                    const size_t c = (size_t(m) * df::topk + j) * 2;
                    ok = cb[c] == std::bit_cast<uint32_t>(v) && cb[c + 1] == uint32_t(want[j]);
                }
                check(ok, at + " agrees with a sort");
                if (std::string(p.name) == "normal" && s.width == V)
                    std::printf("NUM  %-40s first id %u of %u\n", at.c_str(), cb[size_t(m) * df::topk * 2 + 1], nb[size_t(m)]);
            }
    }
    const auto expect_throw = [&](const char* what, int rows, int nv, int off, uint64_t* ws) {
        bool threw = false;
        try { df::launch_df2_local_topk(q, logits.as<float>(), rows, nv, off, cand_b.as<sm::Cand>(), n_b.as<uint32_t>(), ws); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, std::string("topk refuses ") + what);
    };
    expect_throw("null workspace", 1, V, 0, nullptr);
    expect_throw("rows=0", 0, V, 0, work.as<uint64_t>());
    expect_throw("rows=-1", -1, V, 0, work.as<uint64_t>());
    expect_throw("rows>proposals", df::proposals + 1, V, 0, work.as<uint64_t>());
    expect_throw("n_vocab=0", 1, 0, 0, work.as<uint64_t>());
    expect_throw("vocab_offset=-1", 1, V, -1, work.as<uint64_t>());
    if (!o.bench) return;
    // Upload representative normal logits right before timing (not the last subnormal test pattern).
    {
        std::vector<float> norm_logits(size_t(df::proposals) * V);
        uint64_t rng = 0x123456789abcdef1ull;
        for (float& v : norm_logits) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            v = (float(int64_t(rng >> 40) - (1 << 23)) / float(1 << 20));
        }
        q.memcpy(logits.p, norm_logits.data(), norm_logits.size() * 4).wait_and_throw();
    }
    // Submission and completion of one call, as the drafter makes it.
    for (int rows : {3, 15}) {
        std::vector<double> submit[2], done[2];
        for (int i = -20; i < 40 * o.rounds; ++i) {
            const int arm = (i & 3) == 1 || (i & 3) == 2;
            const auto t0 = std::chrono::steady_clock::now();
            if (arm) df::launch_df2_local_topk(q, logits.as<float>(), rows, V, 0, cand_b.as<sm::Cand>(), n_b.as<uint32_t>(), work.as<uint64_t>());
            else sm::launch_local_topk(q, logits.as<float>(), uint32_t(rows), V, 0, df::topk, cand_a.as<sm::Cand>(), n_a.as<uint32_t>());
            const auto t1 = std::chrono::steady_clock::now();
            q.wait_and_throw();
            const auto t2 = std::chrono::steady_clock::now();
            if (i < 0) continue;
            submit[arm].push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            done[arm].push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
        }
        const auto median = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const double sb = median(submit[0]), su = median(submit[1]), db = median(done[0]), du = median(done[1]);
        std::printf("ABBA topk n=%-2d submit us: buffer %.1f, USM %.1f (x%.2f) | until done: buffer %.1f, USM %.1f (x%.2f)\n", rows, sb, su, sb / su, db, du, db / du);
    }
}

void gpu_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                  sycl::property::queue::in_order{});
    const std::string dev_name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", dev_name.c_str(),
                q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(dev_name.find("Intel") != std::string::npos && dev_name.find("B70") != std::string::npos,
          "expected Intel Arc Pro B70 GPU, got " + dev_name);
    Buffer flush(q, kFlush);
    uint8_t* const f = flush.as<uint8_t>();
    bool matched = false;
    const auto stage = [&](const char* name, const auto& run) {
        if (!o.only.empty() && o.only != name) return;
        matched = true;
        const auto start = std::chrono::steady_clock::now();
        run();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", name,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
    stage("team", [&] { team_tests(q, o, f); });
    stage("bf16", [&] {
        bf16_case(q, o, f, "conv_proj", 1664, 4, 10);
        bf16_case(q, o, f, "selector", 256, 8, 16);
    });
    stage("qkv3", [&] { qkv3_tests(q, o, f); });
    stage("topk", [&] { topk_tests(q, o); });
    if (!matched) throw std::invalid_argument("--only names no stage");
}
#endif
} // namespace

int main(int argc, char** argv) {
    bool gpu = true;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    Options o;
#else
    gpu = false;
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--host") { gpu = false; continue; }
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        if (a == "--no-bench") { o.bench = false; continue; }
        if (a == "--only" && i + 1 < argc) { o.only = argv[++i]; continue; }
        if (a == "--rounds" && i + 1 < argc) {
            const std::string s = argv[++i];
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), o.rounds);
            if (ec == std::errc{} && end == s.data() + s.size() && o.rounds >= 1 && o.rounds <= 1000) continue;
        }
#endif
        std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
        return 2;
    }
    try {
        host_tests();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        if (gpu) gpu_tests(o);
#endif
    } catch (const std::exception& e) {
        std::printf("ERROR %s\n", e.what());
        ++failures;
    }
    const bool partial = !o.only.empty() || !o.bench;
    if (gpu) std::printf("GPU_MUSE_W1D%s %s checks=%d failures=%d\n", partial ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
