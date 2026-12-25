// Muse Glimmer 1.5 on one B70, wave 1G: fused DFlash-2 launches (muse_glimmer_df2_fast.hpp) and gate / up that writes the rounded
// rows of `down` itself (muse_glimmer_int8_fast.hpp). Every new kernel must leave the bytes of the launches it replaces.
//
//   (no flag)    host checks, numerics on the first GPU, then the ABBA times. The last line is GPU_MUSE_W1G PASS or FAIL.
//   --host       host checks only. Opens no device.
//   --no-bench   numerics only          --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --only NAME  commit, conv, qk, ff or drafter
//   --model F --draft F   with -DW1G_DRAFTER: the two GGUF files of the `drafter` stage
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
// -DW1G_DRAFTER adds the real drafter: its weights, its scratch and the wiring of muse_glimmer_dflash.hpp, with every wave-1G
// switch on against all of them off.
//
// Times are never a check.
#ifdef W1G_DRAFTER
#define ARCANE_MUSE_TEST_PROBE
#include "loaders/gguf.hpp"
#include "muse_glimmer_dflash.hpp"
#endif
#include "muse_glimmer_df2_fast.hpp"

#include <algorithm>
#include <charconv>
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
#include <vector>

namespace i8 = b70::muse::i8fast;
namespace nf = b70::muse::normfast;
namespace df = b70::muse::df2;
namespace vn = b70::q4k_muse_vnni;
using i8::Mode;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}
constexpr int kE = df::embd, kFF = df::ff, kKv = df::kv_dim, kMax = 512;
constexpr size_t kFlush = size_t(128) << 20, kGuard = 4096, kCap = i8::prefill_packed_bytes(33280);

struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only, model, draft;
};
void must(bool ok) {
    if (!ok) throw std::runtime_error("a valid launch was refused");
}

// ---- host checks: the guards take addresses only -------------------------------------------------------------------------
template <class T = float> T* at(size_t mib, size_t off = 0) { return reinterpret_cast<T*>((mib << 20) + off); }
void host_tests() {
    const int E = kE;
    for (Mode mode : {Mode::p32, Mode::p256}) {
        const auto nq = [&](const float* x, const float* w, const void* s, size_t cap, int M, int K = kE) { return df::rmsnorm_quant_ok(x, w, s, cap, M, K, mode); };
        for (int M : {2, 3, 8, 9, 16, 25, 32, 64, 512}) check(nq(at(1024), at(1100), at(1200), kCap, M), "norm + quant is accepted");
        for (int M : {-1, 0, 1, 17, 24, 33, 56, 129, 513}) check(!nq(at(1024), at(1100), at(1200), kCap, M), "norm + quant refuses " + std::to_string(M) + " rows");
        for (int K : {0, 256, 6400, 6655, 13312}) check(!nq(at(1024), at(1100), at(1200), kCap, 16, K), "norm + quant K");
        check(!nq(at(1024, 4), at(1100), at(1200), kCap, 16) && !nq(at(1024), at(1100, 32), at(1200), kCap, 16) && !nq(at(1024), at(1100), at(1200, 4), kCap, 16), "norm + quant misaligned");
        check(!nq(nullptr, at(1100), at(1200), kCap, 16) && !nq(at(1024), nullptr, at(1200), kCap, 16) && !nq(at(1024), at(1100), nullptr, kCap, 16), "norm + quant null");
        check(!nq(at(1200), at(1100), at(1200), kCap, 16) && !nq(at(1024), at(1200), at(1200), kCap, 16), "norm + quant overlap");
        const size_t need = i8::scratch_bytes(16, E, mode);
        check(nq(at(1024), at(1100), at(1200), need, 16) && !nq(at(1024), at(1100), at(1200), need - 1, 16), "norm + quant capacity");

        const auto cq = [&](const float* s, const float* b, const float* d, const void* r, size_t cap, int n) { return df::conv_quant_ok(s, b, d, r, cap, n, mode); };
        for (int n = 2; n <= 16; ++n) check(cq(at(1024), at(1100), at(1101), at(1200), kCap, n), "conv + quant is accepted");
        for (int n : {-1, 0, 1, 17, 32}) check(!cq(at(1024), at(1100), at(1101), at(1200), kCap, n), "conv + quant rows");
        check(!cq(at(1024, 4), at(1100), at(1101), at(1200), kCap, 3) && !cq(at(1024), at(1100, 4), at(1101), at(1200), kCap, 3) &&
              !cq(at(1024), at(1100), at(1101, 4), at(1200), kCap, 3) && !cq(at(1024), at(1100), at(1101), at(1200, 4), kCap, 3), "conv + quant misaligned");
        check(!cq(nullptr, at(1100), at(1101), at(1200), kCap, 3) && !cq(at(1024), nullptr, at(1101), at(1200), kCap, 3) &&
              !cq(at(1024), at(1100), nullptr, at(1200), kCap, 3) && !cq(at(1024), at(1100), at(1101), nullptr, kCap, 3), "conv + quant null");
        check(!cq(at(1200), at(1100), at(1101), at(1200), kCap, 3) && cq(at(1024), at(1100), at(1101), at(1200), need, 16) && !cq(at(1024), at(1100), at(1101), at(1200), need - 1, 16), "conv + quant overlap, capacity");

        const uint8_t* const w2[2] = {at<uint8_t>(3000), at<uint8_t>(3010)};
        float* const y2[2] = {at(2000), at(2010)};
        const auto p2 = [&](const uint8_t* const (&w)[2], float* const (&y)[2], const int (&n)[2], int K, int M, bool same = true) {
            return i8::project2_ok(w, at(1024), at(1200), kCap, y, n, K, M, mode, same); };
        const int kv[2] = {kKv, kKv};
        for (int M : {2, 16, 32, 33, 512}) check(p2(w2, y2, kv, E, M) && p2(w2, y2, kv, E, M, false), "project2 is accepted");
        for (int M : {1, 0, 513}) check(!p2(w2, y2, kv, E, M), "project2 rows");
        check(!p2(w2, y2, kv, 6655, 16) && !p2(w2, y2, {kKv, 1000}, E, 16) && !p2(w2, y2, {0, kKv}, E, 16), "project2 shape");
        check(!p2(w2, y2, {kE, kFF}, E, 16) && p2(w2, {at(2000), at(2200)}, {kE, kE}, E, 64), "project2 needs one split of K up to 32 rows only");
        check(!p2({nullptr, w2[1]}, y2, kv, E, 16) && !p2({w2[0], at<uint8_t>(3010, 1)}, y2, kv, E, 16) && !p2(w2, {y2[0], y2[0]}, kv, E, 16) &&
              !p2(w2, {y2[0], at(2010, 4)}, kv, E, 16) && !p2(w2, {y2[0], at(1200)}, kv, E, 16) && !p2(w2, {nullptr, y2[1]}, kv, E, 16), "project2 pointers");
        if (mode == Mode::p256) {
            const int mix2[2] = {kKv, 16};
            check(!i8::project2_ok(w2, at(1024), at(1200), kCap, y2, mix2, E, 256, mode, true, i8::Team::balanced) &&
                  i8::project2_ok(w2, at(1024), at(1200), kCap, y2, mix2, E, 256, mode, true, i8::Team::whole),
                  "project2 refuses mixed 32-alignment under balanced p256 M>=129");
        }
    }
    check(i8::select_ks(kKv, E) == 8 && i8::select_ks(2 * kKv, E) == 8 && i8::select_ks(4 * kKv, E) == 8 && kKv % 32 == 0, "ks of the batched K / V projections");
    check(i8::fused_ks_ok({kKv, kKv, kKv, kKv}, E) && !i8::fused_ks_ok({kFF, kE}, E), "fused_ks_ok");

    // The slots. A split drafter keeps to the draft widths, and a scratch that is too small refuses, whatever tp says.
    const size_t whole = size_t(512) * 4096;
    check(df::commit_slots_ok(1, 512, whole) && !df::commit_slots_ok(1, 513, whole) && !df::commit_slots_ok(1, 0, whole), "slots on one card");
    for (int tp : {2, 4}) check(df::commit_slots_ok(tp, 16, whole / tp) && !df::commit_slots_ok(tp, 17, whole / tp) && !df::commit_slots_ok(tp, 512, whole / tp), "slots of a split drafter");
    check(!df::commit_slots_ok(1, 512, whole / 2) && !df::commit_slots_ok(1, 512, whole / 4) && df::commit_slots_ok(1, 128, whole / 4), "one drafter beside a split target has smaller buffers");
    float q_arr[1]{}, g_arr[1]{}, a_arr[1]{};
    float *q = q_arr, *g = g_arr, *a = a_arr;
    for (int n : {1, 3, 512})
        for (int l = 0; l < df::layers; ++l) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(l < 2 ? q : l < 4 ? g : a);
            const uintptr_t got = reinterpret_cast<uintptr_t>(df::commit_slot(q, g, a, l, n));
            check(got == base + size_t(l % 2) * 2 * size_t(n) * kKv * sizeof(float), "slot of block " + std::to_string(l));
        }

    const df::ConvNorm good{at(1024), at(1100), at(1101), at(1200), at(1300), at(1400), 16, false};
    const auto conv = [&](auto f) { auto c = good; f(c); return df::conv_norm_ok(c); };
    for (bool skip : {false, true})
        for (int n = 2; n <= 16; ++n) check(conv([&](auto& c) { c.rows = n, c.skip_row0 = skip; }), "conv + norm is accepted");
    for (int n : {-1, 0, 1, 17}) check(!conv([&](auto& c) { c.rows = n; }), "conv + norm rows");
    check(!conv([](auto& c) { c.out = at(1024); }) && !conv([](auto& c) { c.out = at(1024, 64); }), "conv + norm in place would race with the next row");
    check(!conv([](auto& c) { c.x = at(1024); }) && !conv([](auto& c) { c.out = at(1200); }) && !conv([](auto& c) { c.out = at(1300); }) && !conv([](auto& c) { c.x = at(1100); }), "conv + norm overlap");
    check(!conv([](auto& c) { c.src = nullptr; }) && !conv([](auto& c) { c.base = nullptr; }) && !conv([](auto& c) { c.dyn = nullptr; }) &&
          !conv([](auto& c) { c.x = nullptr; }) && !conv([](auto& c) { c.weight = nullptr; }) && !conv([](auto& c) { c.out = nullptr; }), "conv + norm null");
    check(!conv([](auto& c) { c.src = at(1024, 4); }) && !conv([](auto& c) { c.base = at(1100, 4); }) && !conv([](auto& c) { c.dyn = at(1101, 4); }) &&
          !conv([](auto& c) { c.x = at(1200, 4); }) && !conv([](auto& c) { c.weight = at(1300, 4); }) && !conv([](auto& c) { c.out = at(1400, 4); }), "conv + norm misaligned");

    const auto qk = [](const float* q, const float* k, const float* qw, const float* kw, int n = 16, int hq = 32, int pos = 100) { return df::qk_norm_rope_ok(q, k, qw, kw, n, hq, pos); };
    check(qk(at(1024), at(1100), at(1200), at(1201)) && qk(at(1024), at(1100), at(1200), at(1201), 1, 8), "qk is accepted");
    check(!qk(nullptr, at(1100), at(1200), at(1201)) && !qk(at(1024), nullptr, at(1200), at(1201)) && !qk(at(1024), at(1100), nullptr, at(1201)) && !qk(at(1024), at(1100), at(1200), nullptr), "qk null");
    check(!qk(at(1024, 4), at(1100), at(1200), at(1201)) && !qk(at(1024), at(1024), at(1200), at(1201)) && !qk(at(1024), at(1100), at(1200), at(1201), 0) &&
          !qk(at(1024), at(1100), at(1200), at(1201), 16, 33) && !qk(at(1024), at(1100), at(1200), at(1201), 16, 0) && !qk(at(1024), at(1100), at(1200), at(1201), 16, 32, -1) &&
          !qk(at(1024), at(1100), at(1200), at(1201), 16, 32, std::numeric_limits<int>::max()), "qk pointers, rows, heads, position");
    const auto* t = at<df::Df2KvLayerDesc>(1500);
    check(df::commit_kv_ok(at(1024), at(1100), at(1200), t, 512, 0) && !df::commit_kv_ok(nullptr, at(1100), at(1200), t, 3, 0) && !df::commit_kv_ok(at(1024), at(1100), at(1200), nullptr, 3, 0) &&
          !df::commit_kv_ok(at(1024, 4), at(1100), at(1200), t, 3, 0) && !df::commit_kv_ok(at(1024), at(1024), at(1200), t, 3, 0) && !df::commit_kv_ok(at(1024), at(1100), at(1200), t, 0, 0) &&
          !df::commit_kv_ok(at(1024), at(1100), at(1200), t, 4097, 0) && !df::commit_kv_ok(at(1024), at(1100), at(1200), t, 3, -1), "history guards");

    const i8::DirectFf ff{at<uint8_t>(5000), at<uint8_t>(5100), at<uint8_t>(5200), at(1200), kCap, at(6000), size_t(512) * kFF * 4, at(7000), kFF, kE, kE, 512};
    const auto dir = [&](auto f) { auto d = ff; f(d); return i8::direct_ff_ok(d); };
    for (int M : {160, 192, 256, 320, 512}) check(dir([&](auto& d) { d.M = M; }), "direct records are accepted");
    for (int M : {-32, 0, 16, 32, 96, 128, 129, 159, 188, 257, 500, 511, 513, 544}) check(!dir([&](auto& d) { d.M = M; }), "direct records refuse " + std::to_string(M) + " rows");
    check(!dir([](auto& d) { d.ff = 19969; }) && !dir([](auto& d) { d.ff = 128; }) && !dir([](auto& d) { d.K = 6655; }) && !dir([](auto& d) { d.N = 6655; }) && !dir([](auto& d) { d.N = 6640; }), "direct records shape");
    check(i8::direct_bytes(512, kFF) == 12779520 && dir([](auto& d) { d.cap = 12779520; }) && !dir([](auto& d) { d.cap = 12779519; }) &&
          !dir([](auto& d) { d.rec_cap = i8::scratch_bytes(512, kE, Mode::p32) - 1; }), "direct records capacity");
    check(!dir([](auto& d) { d.g = nullptr; }) && !dir([](auto& d) { d.u = nullptr; }) && !dir([](auto& d) { d.d = nullptr; }) && !dir([](auto& d) { d.rec = nullptr; }) &&
          !dir([](auto& d) { d.part = nullptr; }) && !dir([](auto& d) { d.y = nullptr; }) && !dir([](auto& d) { d.part = at(6000, 32); }) && !dir([](auto& d) { d.y = at(7000, 4); }) &&
          !dir([](auto& d) { d.g = at<uint8_t>(5000, 1); }), "direct records pointers");
    check(!dir([](auto& d) { d.part = at(1200); }) && !dir([](auto& d) { d.y = at(6000); }) && !dir([](auto& d) { d.y = at(1200); }) && !dir([](auto& d) { d.part = at(5200); }), "direct records overlap");
    std::printf("HOST_MUSE_W1G %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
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
    size_t bytes;
    Buffer(sycl::queue& q, size_t bytes) : q(q), p(sycl::aligned_alloc_device(64, bytes, q)), bytes(bytes) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    template <class T = float> T* as() const { return static_cast<T*>(p); }
    template <class T> void put(const std::vector<T>& v) {
        if (v.size() * sizeof(T) > bytes) throw std::logic_error("Buffer::put: too many values");
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    void fill(int byte) { q.memset(p, byte, bytes).wait_and_throw(); }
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
            if (reset) reset(), q.wait_and_throw();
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

std::vector<uint8_t> random_tiles(int N, int K, uint32_t seed) {
    std::vector<uint8_t> tiles(vn::packed_bytes(N, K));
    for (size_t t = 0; t < tiles.size() / vn::kTileBytes; ++t) {   // d, neg_min, then codes
        float h[32];
        const uint32_t s = mix(seed * 0x9e3779b9u + uint32_t(t));
        for (uint32_t i = 0; i < 16; ++i) h[i] = 1e-3f * (1.0f + uniform01(s + i)), h[16 + i] = -7.5f * h[i];
        std::memcpy(tiles.data() + t * vn::kTileBytes, h, sizeof h);
        for (size_t i = 128; i < size_t(vn::kTileBytes); i += 4) {
            const uint32_t v = mix(s + uint32_t(i));
            std::memcpy(tiles.data() + t * vn::kTileBytes + i, &v, 4);
        }
    }
    return tiles;
}
std::vector<float> weights(size_t n, uint32_t seed) {
    auto w = values(n, seed, 0.05f, 2.0f);
    for (float& v : w) v = std::abs(v) + 0.2f;
    return w;
}
bool untouched(sycl::queue& q, const Buffer& b, size_t from) {
    const auto g = read(q, b.as<char>() + from, std::min(kGuard, b.bytes - from));
    return !g.empty() && std::all_of(g.begin(), g.end(), [](uint8_t v) { return v == 0x5a; });
}
// Equal bytes prove nothing about launches that never ran: no word of `v` may still be the fill, and most must not be zero.
bool written(const std::vector<float>& v) {
    size_t zero = 0;
    for (float f : v) {
        if (sycl::bit_cast<uint32_t>(f) == 0x5a5a5a5au) return false;
        zero += f == 0.0f;
    }
    return !v.empty() && zero < v.size() / 2 + 1;
}
bool differ(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) != 0; }
constexpr Mode kModes[] = {Mode::p32, Mode::p256};

// ---- 1. the history of a commit ------------------------------------------------------------------------------------------
void commit_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    auto xh = values(size_t(kMax) * kE, 5, 3.0f, 200.0f);
    for (int k = 0; k < kE; ++k) xh[size_t(9) * kE + k] = 0.0f, xh[size_t(10) * kE + k] *= 1e-22f, xh[size_t(11) * kE + k] *= 1e16f;
    const size_t slots = size_t(kMax) * df::q_dim * 4;
    Buffer x(q, xh.size() * 4), w(q, kE * 4), y(q, xh.size() * 4), rec(q, kCap + kGuard);
    Buffer bq(q, slots + kGuard), bg(q, slots + kGuard), ba(q, slots + kGuard);
    x.put(xh), w.put(weights(kE, 6));
    const auto old_norm = [&](int M) { b70::launch_rmsnorm(q, x.as(), w.as(), y.as(), M, kE, df::eps); };
    for (Mode mode : kModes)
        for (int M : {2, 3, 7, 8, 16, 32, 64, 188, 512}) {
            const std::string at = std::string("norm + quant ") + name(mode) + " M=" + std::to_string(M);
            if (!i8::full_tiles(M)) { check(!df::try_rmsnorm_quant(q, x.as(), w.as(), rec.p, kCap, M, kE, mode), at + " is refused"); continue; }
            same_records(q, rec.as<uint8_t>(), M, kE, mode, at, [&] { old_norm(M); must(i8::try_quant_act(q, y.as(), rec.p, kCap, M, kE, mode)); },
                         [&] { must(df::try_rmsnorm_quant(q, x.as(), w.as(), rec.p, kCap, M, kE, mode)); });
        }
    check(!df::try_rmsnorm_quant(q, x.as(), w.as(), rec.p, kCap, 17, kE, Mode::p32), "17 rows leave an empty tile");

    // Ten matrices: K and V of five blocks.
    std::vector<std::unique_ptr<Buffer>> mats;
    std::vector<const uint8_t*> m;
    for (uint32_t i = 0; i < 2 * df::layers; ++i) {
        mats.push_back(std::make_unique<Buffer>(q, vn::packed_bytes(kKv, kE)));
        mats.back()->put(random_tiles(kKv, kE, 100 + i));
        m.push_back(mats.back()->as<uint8_t>());
    }
    const auto slot = [&](int i, int n) { return df::commit_slot(bq.as(), bg.as(), ba.as(), i / 2, n) + size_t(i & 1) * n * kKv; };
    const int four[4] = {kKv, kKv, kKv, kKv}, two[2] = {kKv, kKv};
    const auto batched = [&](int M, Mode mode, bool have) {
        must(i8::try_project4(q, {m[0], m[1], m[2], m[3]}, y.as(), rec.p, kCap, {slot(0, M), slot(1, M), slot(2, M), slot(3, M)}, four, kE, M, mode, have, 0, i8::Team::balanced));
        must(i8::try_project4(q, {m[4], m[5], m[6], m[7]}, y.as(), rec.p, kCap, {slot(4, M), slot(5, M), slot(6, M), slot(7, M)}, four, kE, M, mode, true, 0, i8::Team::balanced));
        must(i8::try_project2(q, {m[8], m[9]}, y.as(), rec.p, kCap, {slot(8, M), slot(9, M)}, two, kE, M, mode, true, i8::Team::balanced));
    };
    for (Mode mode : kModes)
        for (int M : {2, 3, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 188, 256, 300, 512}) {
            const size_t n = size_t(M) * kKv * 4;
            bq.fill(0x5a), bg.fill(0x5a), ba.fill(0x5a);
            old_norm(M);
            batched(M, mode, false);
            const std::string at = std::string("project 4 / 4 / 2 ") + name(mode) + " M=" + std::to_string(M);
            check(untouched(q, bq, 4 * n) && untouched(q, bg, 4 * n) && untouched(q, ba, 2 * n), at + " writes past its slots");
            std::vector<std::vector<float>> got;
            for (int i = 0; i < 10; ++i) {
                got.push_back(read<float>(q, slot(i, M), n));
                check(written(got[i]) && (!i || differ(got[i], got[i - 1])), at + " is written, matrix " + std::to_string(i));
            }
            for (int i = 0; i < 10; ++i) {
                must(i8::try_project(q, m[i], y.as(), rec.p, kCap, bq.as(), kKv, kE, M, mode, i > 0, 0, i8::Team::balanced));
                same_bits(got[i], read<float>(q, bq.p, n), at + " matrix " + std::to_string(i));
            }
        }

    // Norms, RoPE and rings.
    const size_t cells = size_t(df::ring) * kKv, ring_bytes = cells * 2;
    std::vector<std::unique_ptr<Buffer>> norms, rings;
    Buffer table(q, sizeof(df::Df2KvLayerDesc) * df::layers);
    std::vector<df::Df2KvLayerDesc> desc;
    for (uint32_t i = 0; i < df::layers; ++i) {
        norms.push_back(std::make_unique<Buffer>(q, df::head_dim * 4));
        norms.back()->put(weights(df::head_dim, 200 + i));
        for (int j = 0; j < 2; ++j) rings.push_back(std::make_unique<Buffer>(q, ring_bytes));
        desc.push_back({norms[i]->as(), rings[2 * i]->as<sycl::half>(), rings[2 * i + 1]->as<sycl::half>()});
    }
    table.put(desc);
    const auto old_kv = [&](int layer, float* K, float* V, int n, int pos) {   // normalize() and the ring writes of commit_part
        const auto& d = desc[layer];
        b70::launch_head_rmsnorm(q, K, d.k_norm, n, df::kv_heads, df::head_dim, df::eps);
        b70::launch_rope(q, K, n, df::kv_heads, df::head_dim, df::head_dim, pos, df::theta, true);
        const int s = pos & (df::ring - 1), first = std::min(n, df::ring - s);
        b70::launch_kv_write_f16(q, K, V, d.keys, d.values, first, s, df::kv_heads, df::head_dim);
        if (first < n) b70::launch_kv_write_f16(q, K + size_t(first) * kKv, V + size_t(first) * kKv, d.keys, d.values, n - first, 0, df::kv_heads, df::head_dim);
    };
    auto fh = values(slots / 4, 31, 2.0f, 60.0f), gh = values(slots / 4, 32, 2.0f, 60.0f), ah = values(slots / 4, 33, 2.0f, 60.0f);
    for (auto* h : {&fh, &gh, &ah}) {   // a zero head, a subnormal one, one beyond the range of FP16, an Inf
        std::fill_n(h->begin(), 128, 0.0f);
        for (int i = 128; i < 256; ++i) (*h)[i] *= 1e-39f;
        for (int i = 256; i < 384; ++i) (*h)[i] *= 1e6f;
    }
    const auto refill = [&] { bq.put(fh), bg.put(gh), ba.put(ah); };
    const auto dump = [&](int fillb, const std::function<void()>& run) {
        for (auto& r : rings) q.memset(r->p, fillb, ring_bytes);
        refill();
        run();
        std::vector<std::vector<uint8_t>> v;
        for (auto& r : rings) v.push_back(read(q, r->p, ring_bytes));
        return v;
    };
    for (auto [n, pos] : std::initializer_list<std::pair<int, int>>{{1, 0}, {1, 4095}, {2, 4095}, {3, 7}, {3, 4094}, {8, 1000}, {15, 100000}, {16, 4090}, {17, 8191}, {188, 4000}, {256, 262000}, {512, 0}, {512, 3840}, {512, 12000}}) {
        const std::string at = "history n=" + std::to_string(n) + " pos=" + std::to_string(pos);
        const auto want = dump(0x5a, [&] { for (int l = 0; l < df::layers; ++l) { float* K = slot(2 * l, n); old_kv(l, K, K + size_t(n) * kKv, n, pos); } });
        const auto got = dump(0x5a, [&] { must(df::try_commit_kv(q, bq.as(), bg.as(), ba.as(), table.as<df::Df2KvLayerDesc>(), n, pos)); });
        const auto shifted = dump(0x5a, [&] { must(df::try_commit_kv(q, bq.as(), bg.as(), ba.as(), table.as<df::Df2KvLayerDesc>(), n, pos + 1)); });
        for (size_t i = 0; i < want.size(); ++i) check(std::memcmp(shifted[i].data(), want[i].data(), ring_bytes) != 0, at + " another position is seen");
        for (size_t i = 0; i < want.size(); ++i) {   // exactly n rows of a ring change
            size_t rows = 0;
            for (size_t r = 0; r < size_t(df::ring); ++r) rows += std::any_of(got[i].begin() + r * kKv * 2, got[i].begin() + (r + 1) * kKv * 2, [](uint8_t b) { return b != 0x5a; });
            check(rows == size_t(n), at + " writes " + std::to_string(rows) + " rows");
        }
        for (size_t i = 0; i < want.size(); ++i) check(std::memcmp(got[i].data(), want[i].data(), ring_bytes) == 0, at + (i % 2 ? " values " : " keys ") + std::to_string(i / 2));
        check(std::memcmp(read(q, bq.p, slots).data(), fh.data(), slots) == 0, at + " leaves the projections alone");
    }
    if (!o.bench) return;
    // Everything of commit_part behind p.fc. Only the norm buffer, the slots and the rings change, and nothing reads them back.
    for (Mode mode : kModes)
        for (int M : {3, 16, 512}) {
            const auto old_way = [&, M, mode] {
                old_norm(M);
                for (int l = 0; l < df::layers; ++l) {
                    must(i8::try_project(q, m[2 * l], y.as(), rec.p, kCap, bq.as(), kKv, kE, M, mode, l > 0, 0, i8::Team::balanced));
                    must(i8::try_project(q, m[2 * l + 1], y.as(), rec.p, kCap, bg.as(), kKv, kE, M, mode, true, 0, i8::Team::balanced));
                    old_kv(l, bq.as(), bg.as(), M, 1000);
                }
            };
            const auto new_way = [&, M, mode] {
                must(df::try_rmsnorm_quant(q, x.as(), w.as(), rec.p, kCap, M, kE, mode));
                batched(M, mode, true);
                must(df::try_commit_kv(q, bq.as(), bg.as(), ba.as(), table.as<df::Df2KvLayerDesc>(), M, 1000));
            };
            abba(q, flush, o.rounds, std::string("commit ") + name(mode) + " M=" + std::to_string(M), {{"separate", old_way}, {"fused", new_way}},
                 [&] { x.put(xh); });
        }
}

// ---- 2. the mixing layers ------------------------------------------------------------------------------------------------
void conv_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    constexpr int R = df::max_rows;
    const size_t n = size_t(R) * kE;
    auto sh = values(n, 41, 0.8f, 30.0f), xh = values(n, 42, 3.0f, 200.0f);
    std::fill_n(xh.begin() + 5 * kE, kE, 0.0f), std::fill_n(sh.begin() + 4 * kE, 2 * kE, 0.0f);   // row 5 stays zero
    for (int k = 0; k < kE; ++k) sh[size_t(8) * kE + k] *= 1e-24f, sh[size_t(9) * kE + k] *= 1e-24f, xh[size_t(9) * kE + k] *= 1e-24f;
    Buffer src(q, n * 4), base(q, size_t(4) * kE * 4), dyn(q, size_t(R) * df::dynamic * 4), w(q, kE * 4);
    Buffer x(q, n * 4 + kGuard), y(q, n * 4 + kGuard), mix_(q, n * 4), rec(q, kCap + kGuard);
    src.put(sh), base.put(values(size_t(4) * kE, 43, 0.5f, 4.0f)), dyn.put(values(size_t(R) * df::dynamic, 44, 0.3f, 4.0f)), w.put(weights(kE, 45));
    const auto old_after = [&](int rows, bool skip) {
        q.parallel_for(sycl::nd_range<1>(size_t(rows) * kE, 256), df::Conv<true>{src.as(), base.as(), dyn.as(), x.as()});
        b70::launch_rmsnorm(q, x.as() + (skip ? kE : 0), w.as(), y.as(), rows - int(skip), kE, df::eps);
    };
    const auto new_after = [&](int rows, bool skip) { must(df::try_conv_norm(q, {src.as(), base.as(), dyn.as(), x.as(), w.as(), y.as(), rows, skip})); };
    const auto old_before = [&](int rows, Mode mode) {
        q.parallel_for(sycl::nd_range<1>(size_t(rows) * kE, 256), df::Conv<false>{src.as(), base.as(), dyn.as(), mix_.as()});
        must(i8::try_quant_act(q, mix_.as(), rec.p, kCap, rows, kE, mode));
    };
    const auto new_before = [&](int rows, Mode mode) { must(df::try_conv_quant(q, src.as(), base.as(), dyn.as(), rec.p, kCap, rows, mode)); };
    const auto reset = [&] { x.fill(0x5a), y.fill(0x5a), x.put(xh); };
    for (int rows = 2; rows <= R; ++rows) {
        const size_t bytes = size_t(rows) * kE * 4;
        for (bool skip : {false, true}) {
            const size_t out = bytes - (skip ? size_t(kE) * 4 : 0);
            const std::string at = "conv + norm rows=" + std::to_string(rows) + (skip ? " without row 0" : "");
            reset(), old_after(rows, skip);
            const auto wx = read<float>(q, x.p, n * 4), wy = read<float>(q, y.p, out);
            reset(), new_after(rows, skip);
            same_bits(read<float>(q, x.p, n * 4), wx, at + " residual");
            same_bits(read<float>(q, y.p, out), wy, at + " norm");
            check(untouched(q, y, out) && untouched(q, x, n * 4), at + " writes past its rows");
            check(written(wy) && differ(wx, xh), at + " is written");
            reset(), new_after(rows, !skip);
            check(differ(read<float>(q, y.p, out), wy), at + " the other form is seen");
        }
        for (Mode mode : kModes)
            same_records(q, rec.as<uint8_t>(), rows, kE, mode, std::string("conv + quant ") + name(mode) + " rows=" + std::to_string(rows),
                         [&] { old_before(rows, mode); }, [&] { new_before(rows, mode); });
    }
    if (!o.bench) return;
    for (int rows : {3, 16}) {
        const std::string M = " M=" + std::to_string(rows);
        abba(q, flush, 2 * o.rounds, "conv + norm" + M, {{"separate", [&] { old_after(rows, false); }}, {"fused", [&] { new_after(rows, false); }}}, reset);
        for (Mode mode : kModes)
            abba(q, flush, 2 * o.rounds, std::string("conv + quant ") + name(mode) + M, {{"separate", [&] { old_before(rows, mode); }}, {"fused", [&] { new_before(rows, mode); }}}, reset);
    }
}

// ---- 3. Q and K ----------------------------------------------------------------------------------------------------------
void qk_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    constexpr int R = df::max_rows;
    auto qh = values(size_t(R) * df::q_dim, 51, 2.0f, 40.0f), kh = values(size_t(R) * kKv, 52, 2.0f, 40.0f);
    std::fill_n(qh.begin() + 256, 128, 0.0f), std::fill_n(kh.begin() + 128, 128, 0.0f);
    for (int i = 512; i < 640; ++i) qh[i] *= 1e-39f, kh[i] *= 1e12f;
    Buffer bq(q, qh.size() * 4 + kGuard), bk(q, kh.size() * 4 + kGuard), qn(q, 512), kn(q, 512);
    qn.put(weights(128, 53)), kn.put(weights(128, 54));
    const auto reset = [&] { bq.fill(0x5a), bk.fill(0x5a), bq.put(qh), bk.put(kh); };
    const auto old_way = [&](int n, int hq, int pos) {
        for (bool k : {false, true}) {
            float* const p = (k ? bk : bq).as();
            const int h = k ? df::kv_heads : hq;
            b70::launch_head_rmsnorm(q, p, (k ? kn : qn).as(), n, h, df::head_dim, df::eps);
            b70::launch_rope(q, p, n, h, df::head_dim, df::head_dim, pos, df::theta, true);
        }
    };
    const auto new_way = [&](int n, int hq, int pos) { must(df::try_qk_norm_rope(q, bq.as(), bk.as(), qn.as(), kn.as(), n, hq, pos)); };
    for (int hq : {32, 16, 8})   // one, two and four cards
        for (int n = 1; n <= R; ++n)
            for (int pos : {0, 1, 2047, 131071 - n}) {
                const std::string at = "qk heads=" + std::to_string(hq) + " n=" + std::to_string(n) + " pos=" + std::to_string(pos);
                reset(), old_way(n, hq, pos);
                const auto wq = read<float>(q, bq.p, bq.bytes), wk = read<float>(q, bk.p, bk.bytes);
                reset(), new_way(n, hq, pos);
                same_bits(read<float>(q, bq.p, bq.bytes), wq, at + " Q");
                same_bits(read<float>(q, bk.p, bk.bytes), wk, at + " K");
                reset(), new_way(n, hq, pos + 1);
                check(differ(read<float>(q, bq.p, bq.bytes), wq) && differ(read<float>(q, bk.p, bk.bytes), wk), at + " another position is seen");
            }
    if (!o.bench) return;
    for (int n : {3, 16})
        abba(q, flush, 2 * o.rounds, "qk norm + rope M=" + std::to_string(n), {{"separate", [&] { old_way(n, 32, 1000); }}, {"fused", [&] { new_way(n, 32, 1000); }}}, reset);
}

// ---- 4. gate / up to down ------------------------------------------------------------------------------------------------
void ff_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    auto xh = values(size_t(kMax) * kE, 61, 1.0f, 30.0f);
    for (int k = 0; k < kE; ++k) xh[size_t(40) * kE + k] = 0.0f, xh[size_t(41) * kE + k] *= 1e-20f, xh[size_t(42) * kE + k] *= 1e3f,
        xh[size_t(43) * kE + k] = ((k / 32) & 1) ? -1.0f : 1.0f;
    Buffer g(q, vn::packed_bytes(kFF, kE)), u(q, vn::packed_bytes(kFF, kE)), d(q, vn::packed_bytes(kE, kFF));
    g.put(random_tiles(kFF, kE, 71)), u.put(random_tiles(kFF, kE, 72)), d.put(random_tiles(kE, kFF, 73));
    const size_t ff_bytes = size_t(kMax) * kFF * 4;
    Buffer x(q, xh.size() * 4), rec(q, kCap), ff(q, ff_bytes + kGuard), y(q, xh.size() * 4 + kGuard);
    x.put(xh);
    const auto quant = [&](int M) { must(i8::try_quant_act(q, x.as(), rec.p, kCap, M, kE, Mode::p32)); };
    // As the graph runs them: gate / up on the records of the post-norm, then `down` with its quantizer.
    const auto old_way = [&](int M) {
        must(i8::try_gate_up_swiglu(q, g.as<uint8_t>(), u.as<uint8_t>(), x.as(), rec.p, kCap, ff.as(), kFF, kE, M, Mode::p32, true, 0, i8::Team::whole));
        must(i8::try_project(q, d.as<uint8_t>(), ff.as(), rec.p, kCap, y.as(), kE, kFF, M, Mode::p32, false, 0, i8::Team::balanced));
    };
    const auto new_way = [&](int M) {
        must(i8::try_direct_ff(q, {g.as<uint8_t>(), u.as<uint8_t>(), d.as<uint8_t>(), rec.p, kCap, ff.p, ff_bytes, y.as(), kFF, kE, kE, M}));
    };
    for (int M : {160, 256, 320, 512}) {
        const std::string at = "direct ff M=" + std::to_string(M);
        const size_t bytes = size_t(M) * kE * 4, part = i8::direct_bytes(M, kFF), rows = size_t(M) / 8;
        quant(M), y.fill(0x5a), old_way(M);
        const auto want = read<float>(q, y.p, bytes);
        const auto old_rec = read(q, rec.p, i8::scratch_bytes(M, kFF, Mode::p32));
        quant(M), y.fill(0x5a), ff.fill(0x5a);
        new_way(M);
        same_bits(read<float>(q, y.p, bytes), want, at + " down");
        check(written(want), at + " down is written");
        const auto got = read(q, ff.p, ff.bytes);
        check(std::all_of(got.begin() + part, got.end(), [](uint8_t b) { return b == 0x5a; }), at + " writes past its records");
        check(untouched(q, y, bytes), at + " writes past the rows of down");
        size_t bad = 0;   // the bytes and scales that QuantKernel makes of the FP32 values
        for (size_t t = 0; t < size_t(kFF / 256) * rows; ++t) bad += std::memcmp(got.data() + t * i8::kRecPartP32, old_rec.data() + t * i8::kRec<Mode::p32>, i8::kRecX + 256) != 0;
        check(!bad, at + ": " + std::to_string(bad) + " records differ from QuantKernel's");
    }
    if (!o.bench) return;
    for (int M : {256, 512}) {
        const auto reset = [&, M] { quant(M); };   // `down` of the separate launches overwrites the records of x
        abba(q, flush, 2 * o.rounds, "p32 gate_up + down M=" + std::to_string(M), {{"separate", [&] { old_way(M); }}, {"direct", [&] { new_way(M); }}}, reset);
        // The halves. `down` reads whatever the ff buffer holds; its time does not depend on the values.
        const i8::Args up{g.as<uint8_t>(), u.as<uint8_t>(), nullptr, nullptr, ff.as(), nullptr, nullptr, nullptr, kFF, 0, 0, 0, 0, 0, 0, rec.as<uint8_t>(), kE, M, M / 8};
        const i8::Args down{d.as<uint8_t>(), nullptr, nullptr, nullptr, y.as(), nullptr, nullptr, nullptr, kE, 0, 0, 0, 0, 0, 0, ff.as<uint8_t>(), kFF, M, M / 8};
        abba(q, flush, 2 * o.rounds, "p32 gate_up alone M=" + std::to_string(M),
             {{"separate", [&] { i8::launch<true>(q, up, Mode::p32, 0, i8::Team::whole); }},
              {"direct", [&] { i8::submit_tile<i8::TeamTileKernel<Mode::p32, 256, 32, 1, false, true, i8::Wire::write>>(q, up); }}}, reset);
        abba(q, flush, 2 * o.rounds, "p32 down alone M=" + std::to_string(M),
             {{"quant + down", [&] { must(i8::try_project(q, d.as<uint8_t>(), ff.as(), rec.p, kCap, y.as(), kE, kFF, M, Mode::p32, false, 0, i8::Team::balanced)); }},
              {"direct", [&] { i8::submit_tile<i8::TeamTileKernel<Mode::p32, 256, 32, 1, true, false, i8::Wire::read>>(q, down); }}}, reset);
    }
}
} // namespace

#ifdef W1G_DRAFTER
// ---- 5. the drafter itself -----------------------------------------------------------------------------------------------
namespace b70::muse::df2 {
struct Probe {
    struct State {
        std::vector<uint8_t> rings, x, norm, logits, gate, cand;
        std::vector<int32_t> picks;
        bool operator==(const State&) const = default;
    };
    static void put_taps(Assistant& a, const std::vector<float>& h) { a.queue_.memcpy(a.tapped_, h.data(), h.size() * 4).wait_and_throw(); }
    static void clear(Assistant& a) {
        for (Layer& w : a.parts_[0].blocks)
            for (sycl::half* p : {w.keys, w.values}) a.queue_.memset(p, 0, size_t(ring) * kv_dim * 2).wait_and_throw();
        a.reset();
    }
    using Layer = Assistant::Layer;
    static State state(Assistant& a, int rows, std::vector<int32_t> picks) {
        State s;
        for (const Layer& w : a.parts_[0].blocks)
            for (const sycl::half* p : {w.keys, w.values}) {
                const auto v = read(a.queue_, p, size_t(ring) * kv_dim * 2);
                s.rings.insert(s.rings.end(), v.begin(), v.end());
            }
        if (rows) {
            s.x = read(a.queue_, a.s_.x, size_t(rows) * embd * 4);
            s.norm = read(a.queue_, a.s_.norm, size_t(rows - 1) * embd * 4);
            s.logits = read(a.queue_, a.s_.logits, size_t(rows - 1) * vocab * 4);
            s.gate = read(a.queue_, a.s_.gate, size_t(rows - 1) * rank * 4);
            s.cand = read(a.queue_, a.cand_, size_t(rows - 1) * topk * sizeof(sampler::Cand));
        }
        s.picks = std::move(picks);
        return s;
    }
};
} // namespace b70::muse::df2

namespace {
void drafter_tests(const Options& o) {
    if (o.model.empty() || o.draft.empty()) {
        if (o.only == "drafter") throw std::invalid_argument("--only drafter requires --model and --draft");
        std::printf("SKIPPED drafter: --model and --draft name no files\n");
        return;
    }
    using namespace b70;
    using b70::QualityMode;
    GGUFFile model(o.model), draft(o.draft, GGUFFile::SingleFileOnly{});
    DeviceContext dev(enumerate_intel_gpus().at(0), 0);
    std::vector<uint8_t> stage(16u << 20);
    const auto& et = model.require("token_embd.weight");
    const auto& ht = model.require("output.weight");
    if (et.n_dims != 2 || et.ne[0] != uint64_t(kE) || et.ne[1] != uint64_t(df::vocab))
        throw std::runtime_error("unexpected token_embd.weight shape");
    if (ht.type != GGML_Q4_K || ht.n_dims != 2 || ht.ne[0] != uint64_t(kE) || ht.ne[1] != uint64_t(df::vocab) ||
        !ht.host_ptr || ht.nbytes < size_t(df::vocab) * size_t(kE / 256) * 144)
        throw std::runtime_error("unexpected output.weight type, shape, or extent");
    const DevWeight embed = dev.upload_weight(et, stage, et.file_ptr ? et.file_ptr : &model.file);
    DevWeight head;
    {
        std::vector<uint8_t> raw(vn::packed_bytes(df::vocab, kE) + 64);
        auto* const packed = reinterpret_cast<uint8_t*>((uintptr_t(raw.data()) + 63) & ~uintptr_t(63));
        if (!vn::pack_uniform_q4k_rows_to_vnni(ht.host_ptr, df::vocab, kE, packed)) throw std::runtime_error("the head is not uniform");
        head.type = GGML_Q4_K, head.N = df::vocab, head.K = kE;
        head.nbytes = head.expert_bytes = vn::packed_bytes(df::vocab, kE), head.row_bytes = head.nbytes / df::vocab;
        head.ptr = dev.alloc_dev<uint8_t>(head.nbytes);
        dev.q.memcpy(head.ptr, packed, head.nbytes).wait_and_throw();
    }
    const auto rows = [&](int width) { return dev.alloc_dev<float>(size_t(kMax) * width); };
    const df::Scratch s{rows(kE), rows(kE), rows(df::q_dim), rows(kKv), rows(kKv), rows(df::q_dim), rows(df::q_dim), rows(kFF), rows(kFF),
                        dev.alloc_dev<float>(size_t(df::max_rows) * df::vocab), size_t(kMax) * df::q_dim};
    constexpr int kMaxK = df::features;
    df::Bf16x2Scratch bf{dev.alloc_dev<q4k_muse_bf16x2::bf16>(2 * size_t(df::max_rows) * kMaxK), dev.alloc_dev<q4k_muse_bf16x2::bf16>(size_t(2) * 256 * kMaxK),
                                 dev.alloc_dev<float>(size_t(256) * (kMaxK / 256)), dev.alloc_dev<float>(vn::kMaxPartialsFloats2M), {}};
    const auto make = [&](const char* on) {
        for (const char* k : {"B70_MUSE_DF2_COMMIT_FUSE", "B70_MUSE_DF2_CONV_FUSE", "B70_MUSE_DF2_QK_FUSE"}) setenv(k, on, 1);
        auto a = std::make_unique<df::Assistant>(dev, draft, stage, s, embed, head, true, true, kMax, true);
        a->set_bf16x2_provider(kMaxK, [&](int, int) -> df::Bf16x2Scratch& { return bf; });
        return a;
    };
    const auto off = make("0"), on = make("auto");
    auto cfg = i8::env_config();
    cfg.team = i8::Team::balanced;
    const auto taps = values(size_t(kMax) * df::features, 81, 1.5f, 60.0f);
    df::Probe::put_taps(*off, taps), df::Probe::put_taps(*on, taps);
    Buffer flush(dev.q, kFlush);
    constexpr int kAnchor = 1234;
    for (QualityMode mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) {
        const std::string m = mode == QualityMode::Lossless ? "lossless" : mode == QualityMode::Balanced ? "balanced" : "speed";
        for (auto* a : {off.get(), on.get()}) a->set_quality(mode, true, true, true, cfg);
        // A prompt that wraps the ring, then drafts of every width behind short commits.
        const auto run = [&](df::Assistant& a, int chunks, int last, int k) {
            df::Probe::clear(a);
            a.skip_to(df::ring - 700);
            for (int i = 0; i < chunks; ++i) a.commit(a.committed(), kMax);
            if (last) a.commit(a.committed(), last);
            std::vector<int32_t> picks(k, -1);
            if (k) a.propose(a.committed(), kAnchor, k, picks.data());
            dev.q.wait_and_throw();
            return df::Probe::state(a, k ? k + 1 : 0, picks);
        };
        for (int k = 1; k <= 15; ++k) {
            const int last = k == 15 ? 16 : k;
            const auto want = run(*off, 2, last, k), got = run(*on, 2, last, k);
            const std::string at = "drafter " + m + " commit " + std::to_string(last) + " draft " + std::to_string(k);
            check(got.rings == want.rings, at + " history");
            check(got.x == want.x && got.norm == want.norm, at + " rows");
            check(got.logits == want.logits && got.gate == want.gate && got.cand == want.cand && got.picks == want.picks, at + " logits and picks");
        }
        for (int last : {17, 33, 129, 188, 256, 257, 500}) {   // rows with and without empty tiles
            const auto want = run(*off, 0, last, 7), got = run(*on, 0, last, 7);
            check(got == want, "drafter " + m + " commit " + std::to_string(last));
        }
        if (!o.bench) continue;
        std::vector<int32_t> picks(15);
        const auto draft_step = [&](df::Assistant& a, int k) { a.propose(a.committed(), kAnchor, k, picks.data()); };
        for (int M : {3, 16, 512}) {
            const auto step = [&, M](df::Assistant& a) { a.reset(), a.commit(0, M); };
            abba(dev.q, flush.as<uint8_t>(), 2 * o.rounds, "drafter " + m + " commit M=" + std::to_string(M), {{"off", [&] { step(*off); }}, {"on", [&] { step(*on); }}});
        }
        for (auto* a : {off.get(), on.get()}) a->reset(), a->commit(0, kMax);
        for (int k : {2, 15})
            abba(dev.q, flush.as<uint8_t>(), 2 * o.rounds, "drafter " + m + " propose M=" + std::to_string(k + 1), {{"off", [&] { draft_step(*off, k); }}, {"on", [&] { draft_step(*on, k); }}});
    }
    dev.q.wait_and_throw();
}
} // namespace
#endif

namespace {
int faults(sycl::exception_list l) {
    for (auto& e : l) std::rethrow_exception(e);
    return 0;
}
void gpu_tests(const Options& o) {
    bool matched = false;
    const auto stage = [&](const char* s, const auto& run) {
        if (!o.only.empty() && o.only != s) return;
        matched = true;
        const auto start = std::chrono::steady_clock::now();
        run();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", s, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
    {
        sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { faults(l); }, sycl::property::queue::in_order{});
        const auto dev = q.get_device();
        const std::string dev_name = dev.get_info<sycl::info::device::name>();
        std::printf("DEV %s driver %s, pci %s, %u units, %zu KiB SLM\n", dev_name.c_str(), dev.get_info<sycl::info::device::driver_version>().c_str(),
                    dev.get_info<sycl::ext::intel::info::device::pci_address>().c_str(), dev.get_info<sycl::info::device::max_compute_units>(),
                    size_t(dev.get_info<sycl::info::device::local_mem_size>() >> 10));
        check(dev_name.find("B70") != std::string::npos, "expected an Intel Arc Pro B70, got " + dev_name);
        Buffer flush(q, kFlush);
        sycl::queue loose(q.get_context(), dev);
        check(!i8::try_direct_ff(loose, {}) && !df::try_conv_norm(loose, {}) && !df::try_qk_norm_rope(loose, nullptr, nullptr, nullptr, nullptr, 0, 0, 0), "an out-of-order queue is refused");
        stage("commit", [&] { commit_tests(q, o, flush.as<uint8_t>()); });
        stage("conv", [&] { conv_tests(q, o, flush.as<uint8_t>()); });
        stage("qk", [&] { qk_tests(q, o, flush.as<uint8_t>()); });
        stage("ff", [&] { ff_tests(q, o, flush.as<uint8_t>()); });
    }
#ifdef W1G_DRAFTER
    stage("drafter", [&] { drafter_tests(o); });
#endif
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
        if (a == "--model" && i + 1 < argc) { o.model = argv[++i]; continue; }
        if (a == "--draft" && i + 1 < argc) { o.draft = argv[++i]; continue; }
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
    if (gpu) std::printf("GPU_MUSE_W1G%s %s checks=%d failures=%d\n", partial ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
