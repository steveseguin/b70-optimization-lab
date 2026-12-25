// Muse Glimmer 1.5 on one B70, wave 1E: the ESIMD post-norm kernels (muse_glimmer_norm_fast.hpp), the attention gate that
// writes int8 records and the KP = 1 work-groups of p32 (muse_glimmer_int8_fast.hpp).
//
//   (no flag)    host checks, numerics on the first GPU, then the ABBA times. The last line is GPU_MUSE_W1E PASS or FAIL.
//   --host       host checks only. Opens no device.
//   --no-bench   numerics only          --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --only NAME  math, norm, gate or team
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//
// Times are never a check.
#include "muse_glimmer_fused.hpp"
#include "muse_glimmer_norm_fast.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace i8 = b70::muse::i8fast;
namespace nf = b70::muse::normfast;
namespace vn = b70::q4k_muse_vnni;
namespace es = sycl::ext::intel::esimd;
using i8::Mode;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}
constexpr int kE = nf::kE, kWoK = 4096, kMax = 512;
constexpr int kRows[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 56, 57, 127, 128, 129, 188, 256, 257, 511, 512};
constexpr size_t kFlush = size_t(128) << 20, kGuard = 4096;
constexpr float kPostEps = 1e-8f, kEps = 1e-5f;

struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only;
};

// ---- host checks: the guards take addresses only -------------------------------------------------------------------------
void host_tests() {
    const auto p = [](size_t mib, size_t off = 0) { return reinterpret_cast<float*>((mib << 20) + off); };
    const size_t cap = i8::prefill_packed_bytes(33280);
    const nf::PostNorm good{p(1024), p(1100), p(1200), kPostEps, p(1201), 512, kE, kEps};
    const auto with = [&](auto f) { nf::PostNorm a = good; f(a); return a; };
    const auto both = [&](const nf::PostNorm& a) {   // refused by both kernels
        return !nf::post_norm_ok(a, p(1300)) && !nf::post_norm_quant_ok(a, p(1300), cap, Mode::p32) &&
               !nf::post_norm_quant_ok(a, p(1300), cap, Mode::p256);
    };
    check(nf::post_norm_ok(good, p(1300)) && nf::post_norm_ok(good, p(1100)), "a valid norm is accepted, also in place");
    check(nf::post_norm_quant_ok(good, p(1300), cap, Mode::p32) && nf::post_norm_quant_ok(good, p(1300), cap, Mode::p256), "valid records are accepted");
    for (int E : {0, 256, 6400, 6655, 6912, 13312}) check(both(with([&](auto& a) { a.E = E; })), "E != 6656");
    for (int M : {0, -1, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) check(both(with([&](auto& a) { a.M = M; })), "M");
    for (size_t off : {4, 32, 60}) {
        check(both(with([&](auto& a) { a.x = p(1024, off); })), "misaligned x");
        check(both(with([&](auto& a) { a.pm = p(1100, off); })), "misaligned pm");
        check(both(with([&](auto& a) { a.post_norm = p(1200, off); })), "misaligned post_norm");
        check(both(with([&](auto& a) { a.weight = p(1201, off); })), "misaligned weight");
        check(!nf::post_norm_ok(good, p(1300, off)) && !nf::post_norm_quant_ok(good, p(1300, off), cap, Mode::p32), "misaligned output");
    }
    check(both(with([](auto& a) { a.x = nullptr; })) && both(with([](auto& a) { a.pm = nullptr; })) &&
          both(with([](auto& a) { a.post_norm = nullptr; })) && both(with([](auto& a) { a.weight = nullptr; })), "null");
    check(both(with([](auto& a) { a.x = reinterpret_cast<float*>(~uintptr_t(0) & ~uintptr_t(63)); })), "x wraps");
    check(both(with([&](auto& a) { a.x = p(1100, 4096); })) && both(with([&](auto& a) { a.x = p(1200); })), "x overlaps an input");
    check(!nf::post_norm_ok(good, p(1100, 64)) && !nf::post_norm_ok(good, p(1024)) && !nf::post_norm_ok(good, p(1201)), "the norm overlaps");
    check(!nf::post_norm_quant_ok(good, p(1100), cap, Mode::p32) && !nf::post_norm_quant_ok(good, p(1024), cap, Mode::p32) &&
          !nf::post_norm_quant_ok(good, p(1200), cap, Mode::p32), "the records overlap");
    const auto one = with([](auto& a) { a.M = 1; }), wide = with([](auto& a) { a.M = 513; });
    check(nf::post_norm_ok(one, p(1300)) && !nf::post_norm_quant_ok(one, p(1300), cap, Mode::p32), "one row has a norm but no records");
    check(!nf::post_norm_quant_ok(wide, p(1300), cap, Mode::p32), "513 rows have no records");
    for (Mode mode : {Mode::p32, Mode::p256}) {
        const size_t need = i8::scratch_bytes(512, kE, mode), wo = i8::scratch_bytes(512, kWoK, mode);
        check(nf::post_norm_quant_ok(good, p(1300), need, mode) && !nf::post_norm_quant_ok(good, p(1300), need - 1, mode), "the capacity of the norm records");
        const auto gate = [&](const float* x, const float* g, const void* s, size_t c, int M = 512, int K = kWoK) { return i8::attn_gate_quant_ok(x, g, s, c, M, K, mode); };
        check(gate(p(1024), p(1100), p(1300), wo) && !gate(p(1024), p(1100), p(1300), wo - 1), "the capacity of the gate records");
        check(!gate(p(1024, 4), p(1100), p(1300), cap) && !gate(p(1024), p(1100, 4), p(1300), cap) && !gate(p(1024), p(1100), p(1300, 4), cap) &&
              !gate(nullptr, p(1100), p(1300), cap) && !gate(p(1024), nullptr, p(1300), cap) && !gate(p(1024), p(1100), nullptr, cap) &&
              !gate(p(1300), p(1100), p(1300), cap) && !gate(p(1024), p(1300), p(1300), cap), "gate pointers");
        for (int M : {-1, 0, 1, 513}) check(!gate(p(1024), p(1100), p(1300), cap, M), "gate M");
        for (int K : {0, 128, 4000, i8::kMaxDim + 256}) check(!gate(p(1024), p(1100), p(1300), cap, 8, K), "gate K");
        // What the graph asks before it leaves a norm or the gated values out: the reader's own check, same_input = true.
        const uintptr_t base = uintptr_t(2048) << 20;
        const uint8_t* w = reinterpret_cast<const uint8_t*>(base);
        const uint8_t* y_ptr = reinterpret_cast<const uint8_t*>(base + (size_t(512) << 20));
        const uint8_t* w_mis = reinterpret_cast<const uint8_t*>(base + 1);
        const auto reader = [&](const uint8_t* g, size_t c, int M, int K) { return i8::gate_up_ok(g, y_ptr, p(1100), p(1300), c, p(1400), 19968, K, M, mode, true, 0); };
        check(reader(w, cap, 512, kE) && !reader(nullptr, cap, 512, kE) && !reader(w_mis, cap, 512, kE) && !reader(w, need - 1, 512, kE) &&
              !reader(w, cap, 1, kE) && !reader(w, cap, 513, kE) && !reader(w, cap, 512, 6655), "the reader refuses, so nothing is left out");
    }
    for (int M : {2, 3, 8, 9, 16, 25, 32, 57, 64, 188, 256, 512}) check(i8::full_tiles(M) && i8::gate_quant_pays(M), "one launch at " + std::to_string(M));
    for (int M : {17, 23, 24, 33, 56}) check(!i8::full_tiles(M) && !i8::gate_quant_pays(M), "separate launches at " + std::to_string(M));
    check(!i8::full_tiles(129) && i8::gate_quant_pays(129) && !i8::gate_by_row(129), "129 rows: separate norm, gate by tile");
    // The bookkeeping between the two launches.
    i8::ScratchUse use;
    float a, b;
    const auto same = [&](const i8::ScratchUse::Input& in) { bool s = false; (void)use.run_int8(in, true, [&](bool v) { s = v; return false; }); return s; };
    use.int8 = {&a, 17, kE, Mode::p32};
    check(same({&a, 17, kE, Mode::p32}) && !same({&b, 17, kE, Mode::p32}) && !same({&a, 16, kE, Mode::p32}) &&
          !same({&a, 17, kWoK, Mode::p32}) && !same({&a, 17, kE, Mode::p256}), "records serve one x, M, K and mode");
    check(!use.reuse_bf16(true) && !same({&a, 17, kE, Mode::p32}), "a BF16 launch ends them");
    std::printf("HOST_MUSE_W1E %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
}

// ---- device helpers ------------------------------------------------------------------------------------------------------
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
std::vector<float> values(size_t n, uint32_t seed, float scale, float massive) {
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = normal(mix(seed) + uint32_t(i)) * scale * (i % 2411 == 77 ? massive : 1.0f);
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
    template <class T = float> T* as() { return static_cast<T*>(p); }
};
template <class T = uint8_t>
std::vector<T> read(sycl::queue& q, const void* p, size_t bytes) {
    std::vector<T> v(bytes / sizeof(T));
    q.memcpy(v.data(), p, bytes).wait_and_throw();
    return v;
}
// Equal bytes, or the size of the difference as FP32.
bool same_bits(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
    const bool same = std::memcmp(got.data(), want.data(), want.size() * 4) == 0;
    check(same, what);
    if (same) return true;
    int64_t ulp = 0;
    double num = 0, den = 0, top = 0;
    size_t n = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const auto ord = [](float f) { const int32_t u = sycl::bit_cast<int32_t>(f); return int64_t(u < 0 ? int32_t(0x80000000u) - u : u); };
        const double d = double(got[i]) - want[i];
        n += std::memcmp(&got[i], &want[i], 4) != 0;
        ulp = std::max(ulp, std::abs(ord(got[i]) - ord(want[i])));
        top = std::max(top, std::abs(d));
        num += d * d, den += double(want[i]) * want[i];
    }
    std::printf("DIFF %s: %zu of %zu, max_ulp %lld max_abs %.3e relL2 %.3e\n", what.c_str(), n, want.size(), (long long)ulp, top, std::sqrt(num / den));
    return false;
}
struct Arm {
    std::string name;
    std::function<void()> run;
};
// Median times, each run behind a flush of L2, in the order 1 2 .. n n .. 2 1. Factors are of the first arm.
void abba(sycl::queue& q, uint8_t* flush, int rounds, const std::string& cell, const std::vector<Arm>& arms,
          const std::function<void()>& reset = {}) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            if (reset) reset();
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            arms[a].run();
            q.wait_and_throw();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (round >= 0) t[a].push_back(us);
        }
    double first = 0, best = 1e300;
    std::string pick;
    for (int a = 0; a < n; ++a) {
        std::sort(t[a].begin(), t[a].end());
        const double us = (t[a][(t[a].size() - 1) / 2] + t[a][t[a].size() / 2]) / 2;
        if (!a) first = us;
        if (us < best) best = us, pick = arms[a].name;
        std::printf("ABBA %-26s %-26s %8.1f us  x%.3f\n", cell.c_str(), arms[a].name.c_str(), us, first / us);
    }
    std::printf("PICK %-26s %s\n", cell.c_str(), pick.c_str());
    std::fflush(stdout);
}
const char* name(Mode m) { return i8::mode_name(m); }

// ---- 1. rsqrt, the sigmoid and the division by E on every FP32 value -----------------------------------------------------
template <class Simt, class Simd>
void sweep(sycl::queue& q, const char* what, Simt simt, Simd simd) {
    constexpr size_t B = size_t(1) << 26;
    Buffer ba(q, B * 4), bb(q, B * 4), bn(q, 4);
    float *a = ba.as(), *b = bb.as();
    uint32_t* n = bn.as<uint32_t>();
    q.memset(n, 0, 4);
    for (uint32_t c = 0; c < 64; ++c) {
        const uint32_t base = c << 26;
        q.parallel_for(sycl::nd_range<1>(B, 256), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            a[i] = simt(sycl::bit_cast<float>(base + uint32_t(i)));
        });
        q.parallel_for(sycl::range<1>(B / 64), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
            es::simd<uint32_t, 64> u(base + uint32_t(i[0]) * 64u, 1u);
            const es::simd<float, 64> v = u.template bit_cast_view<float>();
            es::block_store<float, 64>(b + i[0] * 64, simd(v));
        });
        q.parallel_for(sycl::nd_range<1>(B, 256), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            const uint32_t x = sycl::bit_cast<uint32_t>(a[i]), y = sycl::bit_cast<uint32_t>(b[i]);
            const bool nan = (x & 0x7fffffffu) > 0x7f800000u && (y & 0x7fffffffu) > 0x7f800000u;
            if (x != y && !nan) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*n) += 1u;
        });
        q.wait_and_throw();
    }
    const uint32_t bad = read<uint32_t>(q, n, 4)[0];
    std::printf("MATH %-10s %u of 2^32 inputs differ\n", what, bad);
    check(!bad, std::string(what) + " differs from the SIMT kernel");
}
void math_tests(sycl::queue& q) {
    sweep(q, "rsqrt", [](float v) { return sycl::rsqrt(v); },
          [](es::simd<float, 64> v) SYCL_ESIMD_FUNCTION { return es::simd<float, 64>(es::rsqrt(v)); });
    sweep(q, "sigmoid", [](float g) { return 1.0f / (1.0f + sycl::exp(-g)); }, [](es::simd<float, 64> g) SYCL_ESIMD_FUNCTION {
        const es::simd<float, 64> den = 1.0f + i8::exp_simt<64>(es::simd<float, 64>(-g));
        return es::simd<float, 64>(es::div_ieee(es::simd<float, 64>(1.0f), den));
    });
    int E = kE;   // read at run time, as in the SIMT kernel
    sweep(q, "x / E", [E](float v) { return v / static_cast<float>(E); }, [](es::simd<float, 64> v) SYCL_ESIMD_FUNCTION {
        return es::simd<float, 64>(es::div_ieee(v, es::simd<float, 64>(float(kE))));
    });
}

// The records of the old and the new launches: every byte up to scratch_bytes, over two different fills, and the guard behind.
void same_records(sycl::queue& q, uint8_t* rec, int M, int K, Mode mode, const std::string& at, const std::function<void()>& old_way, const std::function<void()>& new_way) {
    const size_t n = i8::scratch_bytes(M, K, mode);
    q.memset(rec, 0x11, n + kGuard);
    old_way();
    const auto want = read(q, rec, n + kGuard);
    q.memset(rec, 0xa5, n + kGuard);
    new_way();
    const auto got = read(q, rec, n + kGuard);
    check(std::memcmp(got.data(), want.data(), n) == 0, at + " records");
    check(std::all_of(got.begin() + n, got.end(), [](uint8_t b) { return b == 0xa5; }), at + " writes past its records");
    // The tiles behind the last row are zero, not merely equal.
    const size_t rec_bytes = n / (size_t(K / 256) * (i8::pad_rows(M) / 8)), tiles = i8::pad_rows(M) / 8;
    bool zero = true;
    for (size_t t = (M + 7) / 8; t < tiles; ++t)
        for (size_t b = 0; b < size_t(K / 256); ++b)
            zero &= std::all_of(got.begin() + (b * tiles + t) * rec_bytes, got.begin() + (b * tiles + t + 1) * rec_bytes, [](uint8_t v) { return v == 0; });
    check(zero, at + " clears the empty tiles");
}

// ---- 2. post-norm --------------------------------------------------------------------------------------------------------
void norm_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    const size_t n = size_t(kMax) * kE;
    auto pmh = values(n, 5, 0.7f, 40.0f);
    const auto xh = values(n, 6, 3.0f, 200.0f);
    const auto normal_pm = pmh;
    auto pnh = values(kE, 7, 0.02f, 3.0f), wh = values(kE, 8, 0.05f, 2.0f);
    for (float& v : pnh) v = std::abs(v) + 0.01f;
    for (float& v : wh) v = std::abs(v) + 0.2f;
    // Rows of zeros, tiny and huge values, and one with an Inf and a NaN.
    for (int k = 0; k < kE; ++k) {
        pmh[size_t(40) * kE + k] = 0.0f;
        pmh[size_t(41) * kE + k] *= 1e-22f;
        pmh[size_t(42) * kE + k] *= 1e17f;
        pmh[size_t(43) * kE + k] *= 1e-6f;
    }
    pmh[size_t(44) * kE + 700] = INFINITY;
    pmh[size_t(45) * kE + 6655] = NAN;
    const size_t cap = i8::prefill_packed_bytes(33280);
    Buffer x(q, n * 4 + kGuard), pm(q, n * 4), pn(q, kE * 4), w(q, kE * 4), y(q, n * 4 + kGuard), rec(q, cap + kGuard);
    q.memcpy(pn.p, pnh.data(), kE * 4), q.memcpy(w.p, wh.data(), kE * 4), q.memcpy(pm.p, pmh.data(), n * 4).wait();
    const auto arg = [&](int M) { return nf::PostNorm{x.as(), pm.as(), pn.as(), kPostEps, w.as(), M, kE, kEps}; };
    const auto old_norm = [&](int M, float* in, float* out) { b70::muse::launch_post_add_rmsnorm(q, x.as(), in, pn.as(), kPostEps, w.as(), out, M, kE, kEps); };
    const auto must = [](bool ok) { if (!ok) throw std::runtime_error("a valid post-norm launch was refused"); };
    const auto reset = [&](int M) { q.memset(x.p, 0x5a, n * 4 + kGuard); q.memset(y.p, 0x5a, n * 4 + kGuard); q.memcpy(x.p, xh.data(), size_t(M) * kE * 4); };
    for (int M : kRows) {
        const std::string at = "post_norm M=" + std::to_string(M);
        const size_t bytes = size_t(M) * kE * 4;
        reset(M);
        old_norm(M, pm.as(), y.as());
        const auto wx = read<float>(q, x.p, bytes), wy = read<float>(q, y.p, bytes);
        const auto guard = [&](void* p) { const auto g = read(q, static_cast<char*>(p) + bytes, kGuard); return std::all_of(g.begin(), g.end(), [](uint8_t b) { return b == 0x5a; }); };
        reset(M);
        must(nf::try_post_norm(q, arg(M), y.as()));
        same_bits(read<float>(q, x.p, bytes), wx, at + " residual");
        same_bits(read<float>(q, y.p, bytes), wy, at + " norm");
        check(guard(x.p) && guard(y.p), at + " writes past its rows");
        // In place, as the graph runs it.
        reset(M);
        q.memcpy(y.p, pmh.data(), bytes);
        auto in_place = arg(M);
        in_place.pm = y.as();
        must(nf::try_post_norm(q, in_place, y.as()));
        same_bits(read<float>(q, y.p, bytes), wy, at + " norm in place");
        for (Mode mode : {Mode::p32, Mode::p256}) {
            if (M < 2) {
                check(!nf::try_post_norm_quant(q, arg(M), rec.p, cap, mode), "one row has no records");
                continue;
            }
            same_records(q, rec.as<uint8_t>(), M, kE, mode, at + " " + name(mode),
                [&] { reset(M); old_norm(M, pm.as(), y.as()); must(i8::try_quant_act(q, y.as(), rec.p, cap, M, kE, mode)); },
                [&] { reset(M); must(nf::try_post_norm_quant(q, arg(M), rec.p, cap, mode)); });
            same_bits(read<float>(q, x.p, bytes), wx, at + " " + name(mode) + " residual");
            check(guard(x.p), at + " " + name(mode) + " writes past the residual");
        }
    }
    if (!o.bench) return;
    q.memcpy(pm.p, normal_pm.data(), n * 4), q.memcpy(x.p, xh.data(), n * 4).wait();
    for (int M : {3, 16, 17, 33, 188, 512}) {   // 17 and 33 rows leave empty tiles to clear
        const auto rst = [&, M] { q.memcpy(x.p, xh.data(), size_t(M) * kE * 4); };
        abba(q, flush, o.rounds, "post_norm M=" + std::to_string(M),
             {{"simt", [&] { old_norm(M, pm.as(), y.as()); }}, {"esimd", [&] { must(nf::try_post_norm(q, arg(M), y.as())); }}}, rst);
        for (Mode mode : {Mode::p32, Mode::p256})
            abba(q, flush, o.rounds, std::string("post_norm+quant ") + name(mode) + " M=" + std::to_string(M),
                 {{"simt + quant", [&] { old_norm(M, pm.as(), y.as()); must(i8::try_quant_act(q, y.as(), rec.p, cap, M, kE, mode)); }},
                  {"esimd + quant", [&] { must(nf::try_post_norm(q, arg(M), y.as())); must(i8::try_quant_act(q, y.as(), rec.p, cap, M, kE, mode)); }},
                  {"one launch", [&] { must(nf::try_post_norm_quant(q, arg(M), rec.p, cap, mode)); }}}, rst);
    }
}

// ---- 3. attention gate ---------------------------------------------------------------------------------------------------
void gate_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    const size_t n = size_t(kMax) * kWoK;
    const auto xh = values(n, 15, 0.4f, 30.0f);
    auto gh = values(n, 16, 4.0f, 8.0f);
    const float special[] = {0.0f, -0.0f, 104.9f, 105.1f, -104.9f, -105.1f, 88.0f, -88.0f, 1e30f, -1e30f, 1e-40f, INFINITY, -INFINITY};
    for (size_t i = 0; i < std::size(special); ++i) gh[i * 300 + 5] = special[i];
    const size_t cap = i8::prefill_packed_bytes(33280);
    Buffer x(q, n * 4), g(q, n * 4), rec(q, cap + kGuard);
    q.memcpy(g.p, gh.data(), n * 4).wait();
    const auto must = [](bool ok) { if (!ok) throw std::runtime_error("a valid gate launch was refused"); };
    const auto old_gate = [&](int M, Mode mode) { b70::launch_mul_sigmoid_gate(q, x.as(), g.as(), size_t(M) * kWoK); must(i8::try_quant_act(q, x.as(), rec.p, cap, M, kWoK, mode)); };
    const auto new_gate = [&](int M, Mode mode) { must(i8::try_attn_gate_quant(q, x.as(), g.as(), rec.p, cap, M, kWoK, mode)); };
    for (int M : kRows)
        for (Mode mode : {Mode::p32, Mode::p256}) {
            const std::string at = std::string("attn_gate ") + name(mode) + " M=" + std::to_string(M);
            q.memcpy(x.p, xh.data(), n * 4).wait();
            if (M < 2) {
                check(!i8::try_attn_gate_quant(q, x.as(), g.as(), rec.p, cap, M, kWoK, mode), at + " is refused");
                continue;
            }
            same_records(q, rec.as<uint8_t>(), M, kWoK, mode, at, [&] { old_gate(M, mode); },
                         [&] { q.memcpy(x.p, xh.data(), n * 4); new_gate(M, mode); });
            check(std::memcmp(read(q, x.p, n * 4).data(), xh.data(), n * 4) == 0, at + " leaves x alone");
        }
    // Both ways to share the work, at every width.
    const auto way = [&](int M, Mode mode, bool by_row) {
        if (mode == Mode::p32) i8::launch_attn_gate_quant<Mode::p32>(q, x.as(), g.as(), rec.p, M, kWoK, by_row);
        else i8::launch_attn_gate_quant<Mode::p256>(q, x.as(), g.as(), rec.p, M, kWoK, by_row);
    };
    q.memcpy(x.p, xh.data(), n * 4).wait();
    for (int M : kRows)
        for (Mode mode : {Mode::p32, Mode::p256})
            if (M >= 2)
                same_records(q, rec.as<uint8_t>(), M, kWoK, mode, std::string("attn_gate by row = by tile ") + name(mode) + " M=" + std::to_string(M),
                             [&] { way(M, mode, false); }, [&] { way(M, mode, true); });
    if (!o.bench) return;
    for (int M : {3, 8, 16, 33, 64, 128, 188, 512}) {
        const auto rst = [&, M] { q.memcpy(x.p, xh.data(), size_t(M) * kWoK * 4); };
        for (Mode mode : {Mode::p32, Mode::p256})
            abba(q, flush, o.rounds, std::string("attn_gate ") + name(mode) + " M=" + std::to_string(M),
                 {{"gate + quant", [&, M, mode] { old_gate(M, mode); }},
                  {"one launch, by tile", [&, M, mode] { way(M, mode, false); }},
                  {"one launch, by row", [&, M, mode] { way(M, mode, true); }},
                  {"the graph", [&, M, mode] { if (i8::gate_quant_pays(M)) new_gate(M, mode); else old_gate(M, mode); }}}, rst);
    }
}

// ---- 4. ffn_down p32 on more than 128 rows -------------------------------------------------------------------------------
void team_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    constexpr int N = 6656, K = 19968;
    const size_t wb = vn::packed_bytes(N, K), cap = i8::prefill_packed_bytes(33280);
    std::vector<uint8_t> tiles(wb);
    for (size_t t = 0; t < wb / vn::kTileBytes; ++t) {   // d, neg_min, then codes
        float h[32];
        for (int i = 0; i < 16; ++i) h[i] = 1e-3f * (1.0f + uniform01(uint32_t(t * 32 + i))), h[16 + i] = -7.5f * h[i];
        std::memcpy(tiles.data() + t * vn::kTileBytes, h, sizeof h);
        for (size_t i = 128; i < size_t(vn::kTileBytes); i += 4) {
            const uint32_t v = mix(uint32_t(t * 4096 + i));
            std::memcpy(tiles.data() + t * vn::kTileBytes + i, &v, 4);
        }
    }
    const auto xh = values(size_t(kMax) * K, 25, 0.3f, 20.0f);
    Buffer w(q, wb), x(q, xh.size() * 4), y(q, size_t(kMax) * N * 4), rec(q, cap);
    q.memcpy(w.p, tiles.data(), wb), q.memcpy(x.p, xh.data(), xh.size() * 4).wait();
    const auto launch = [&](int M, Mode mode, auto run) {
        if (!i8::try_quant_act(q, x.as(), rec.p, cap, M, K, mode)) throw std::runtime_error("quant_act refused");
        run(i8::Args{w.as<uint8_t>(), nullptr, nullptr, nullptr, y.as(), nullptr, nullptr, nullptr, N, 0, 0, 0, 0, 0, 0,
                     rec.as<uint8_t>(), K, M, i8::pad_rows(M) / 8});
    };
    const auto whole = [&](int M, Mode mode) { launch(M, mode, [&](const i8::Args& a) { i8::launch<false>(q, a, mode, 0, i8::Team::whole); }); };
    const auto graph = [&](int M, Mode mode) { launch(M, mode, [&](const i8::Args& a) { i8::launch<false>(q, a, mode, 0, i8::Team::balanced); }); };
    const auto pair = [&](int M) { launch(M, Mode::p32, [&](const i8::Args& a) { i8::submit_tile<i8::TeamTileKernel<Mode::p32, 256, 32, 1, true>>(q, a); }); };
    const auto nc16 = [&](int M) { launch(M, Mode::p32, [&](const i8::Args& a) { i8::submit_tile<i8::TeamTileKernel<Mode::p32, 256, 16>>(q, a); }); };
    for (int M : {129, 188, 256, 257, 300, 511, 512}) {
        const size_t bytes = size_t(M) * N * 4;
        const std::string at = "down p32 M=" + std::to_string(M);
        const auto run = [&](auto f) { q.memset(y.p, 0x5a, bytes); f(); return read<float>(q, y.p, bytes); };
        const auto want = run([&] { whole(M, Mode::p32); });
        same_bits(run([&] { pair(M); }), want, at + " pair32 has the bits of TeamKernel");
        same_bits(run([&] { nc16(M); }), want, at + " nc16 has the bits of TeamKernel");
        same_bits(run([&] { graph(M, Mode::p32); }), want, at + " the graph's kernel has the bits of TeamKernel");
    }
    if (!o.bench) return;
    for (int M : {256, 512})
        abba(q, flush, o.rounds * 2, "down p32 M=" + std::to_string(M),
             {{"team", [&, M] { whole(M, Mode::p32); }}, {"pair32 x 256", [&, M] { pair(M); }}, {"nc16 x 256", [&, M] { nc16(M); }},
              {"the graph", [&, M] { graph(M, Mode::p32); }}});
}

void gpu_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    const std::string dev_name = dev.get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s, %zu KiB SLM\n", dev_name.c_str(), dev.get_info<sycl::info::device::driver_version>().c_str(),
                size_t(dev.get_info<sycl::info::device::local_mem_size>() >> 10));
    check(dev_name.find("Intel") != std::string::npos && dev_name.find("B70") != std::string::npos, "expected Intel Arc Pro B70 GPU, got " + dev_name);
    check(dev.get_info<sycl::info::device::local_mem_size>() >= 2 * nf::kSlm, "SLM");
    Buffer flush(q, kFlush);
    bool matched = false;
    const auto stage = [&](const char* s, const auto& run) {
        if (!o.only.empty() && o.only != s) return;
        matched = true;
        const auto start = std::chrono::steady_clock::now();
        run();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", s, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
    stage("math", [&] { math_tests(q); });
    stage("norm", [&] { norm_tests(q, o, flush.as<uint8_t>()); });
    stage("gate", [&] { gate_tests(q, o, flush.as<uint8_t>()); });
    stage("team", [&] { team_tests(q, o, flush.as<uint8_t>()); });
    if (!matched) throw std::invalid_argument("--only names no stage");
}
} // namespace

int main(int argc, char** argv) {
    bool gpu = true;
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--host") { gpu = false; continue; }
        if (a == "--no-bench") { o.bench = false; continue; }
        if (a == "--only" && i + 1 < argc) { o.only = argv[++i]; continue; }
        if (a == "--rounds" && i + 1 < argc) {
            const std::string s = argv[++i];
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), o.rounds);
            if (ec == std::errc{} && end == s.data() + s.size() && o.rounds >= 1 && o.rounds <= 1000) continue;
        }
        std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
        return 2;
    }
    try {
        host_tests();
        if (gpu) gpu_tests(o);
    } catch (const std::exception& e) {
        std::printf("ERROR %s\n", e.what());
        ++failures;
    }
    const bool partial = !o.only.empty() || !o.bench;
    if (gpu) std::printf("GPU_MUSE_W1E%s %s checks=%d failures=%d\n", partial ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
