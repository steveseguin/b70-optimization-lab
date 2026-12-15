// Wave-20P Track A. DeepSeek-V4.1-Flash-1214 Q5_K prefill v2 (null FP32 cat, single-bw
// reuse, RP = 2/4) and fused sh_gate + sh_up + clamped SwiGLU small-M decode.
// Gates: 0-ULP prefill parity vs the Wave-20M kernel, 0-ULP M-invariance (M = 1..8) for
// the dual decode, dual vs Wave-20O (2 x decode + launch_dsv41_swiglu_clamp) max_abs/cos,
// Card 4 ABBA tables.
#include "deepseek41_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

const void* A(uintptr_t v) { return reinterpret_cast<const void*>(v); }

void cpu_tests() {
    // valid_q5k_io: y == nullptr only with both y_hf and y_sx.
    const int M = 64, XP = pf::kWoaXPitch, YP = pf::kWoaYPitch;
    const size_t wb = size_t(pf::kWoaGroups) * (pf::kWoaN / 16) * (pf::kWoaK / 256) * pf::kQ5KTileBytes;
    const uintptr_t w = 0x10000000, xh = 0x40000000, xs = 0x48000000, y = 0x50000000, yh = 0x58000000,
                    ys = 0x5c000000;
    auto io = [&](uintptr_t Y, uintptr_t YH, uintptr_t YS, int m = 64) {
        return pf::valid_q5k_io(A(w), wb, A(xh), A(xs), A(Y), m, XP, YP, A(YH), A(YS));
    };
    check(io(y, yh, ys), "all outputs");
    check(io(0, yh, ys), "null Y with half+sum");
    check(io(y, 0, 0), "Y only");
    check(!io(0, 0, 0), "null Y without half+sum");
    check(!io(0, yh, 0), "null Y with half only");
    check(!io(0, 0, ys), "null Y with sum only");
    check(!io(y, yh, 0) && !io(y, 0, ys), "half/sum pairing");
    // Null-Y still validates the live outputs: alignment, overlap, wrap.
    check(!io(0, yh + 32, ys) && !io(0, yh, ys + 16), "null Y alignment");
    check(!io(0, xh, ys) && !io(0, yh, xs) && !io(0, yh, w) && !io(0, w, ys), "null Y overlap inputs");
    const size_t hb = size_t(M) * YP * 2u;
    check(!io(0, yh, yh + hb - 64), "null Y half/sum overlap");
    check(io(0, yh, yh + hb), "null Y half/sum adjacent");
    check(!io(0, UINTPTR_MAX - 4095, ys) && !io(0, yh, UINTPTR_MAX - 63), "null Y wrap");
    check(!pf::valid_q5k_io(nullptr, wb, A(xh), A(xs), nullptr, M, XP, YP, A(yh), A(ys)) &&
          !pf::valid_q5k_io(A(w), wb, nullptr, A(xs), nullptr, M, XP, YP, A(yh), A(ys)) &&
          !pf::valid_q5k_io(A(w), wb, A(xh), nullptr, nullptr, M, XP, YP, A(yh), A(ys)), "null inputs");
    check(!io(0, yh, ys, 0), "M = 0");
    // Dense: y required (no half outputs).
    check(!pf::valid_q5k_io(A(w), wb, A(xh), A(xs), nullptr, M, 5120, 2304), "dense null Y");
    // Gates unchanged.
    check(pf::q5k_wins(1024, 4096, 16, true) && !pf::q5k_wins(1024, 4096, 15, true), "woa gate");
    check(pf::q5k_wins(5120, 8192, 64) && !pf::q5k_wins(5120, 8192, 63) && !pf::q5k_wins(512, 5120, 256) &&
          pf::q5k_wins(512, 5120, 512), "dense gate");
    check(pf::q5k_rows_per_thread(512, 256) == 1 && pf::q5k_rows_per_thread(5120, 512) == 2, "rows per thread");
    for (int m : {16, 64, 256, 512}) {
        const int rp = pf::q5k_v2_woa_rp(m);
        check(rp == 1 || rp == 2 || rp == 4, "woa v2 rp");
    }
    for (int n : {5120, 32768, 2304, 1280, 512})
        for (int m : {64, 256, 512}) {
            const int rp = pf::q5k_v2_dense_rp(n, m);
            check(rp == 0 || rp == 2 || rp == 4, "dense v2 rp");
        }
    // valid_q5k_decode_io.
    const size_t dwb = size_t(2304 / 16) * (5120 / 256) * pf::kQ5KTileBytes;
    check(pf::valid_q5k_decode_io(A(w), dwb, A(xh), A(y), 8, 2304, 5120, 5120, 2304), "decode io");
    check(!pf::valid_q5k_decode_io(A(w), dwb, A(xh), A(y), 9, 2304, 5120, 5120, 2304), "decode M=9");
    check(!pf::valid_q5k_decode_io(A(w), dwb, A(xh), A(w + 64), 1, 2304, 5120, 5120, 2304), "decode overlap");
    // Dual shexp validation.
    const uintptr_t wg = 0x10000000, wu = wg + dwb, x = 0x40000000, act = 0x50000000;
    auto dual = [&](uintptr_t G, uintptr_t U, uintptr_t X, uintptr_t Ac, float c, int m, int ff = 2304,
                    int e = 5120) { return pf::valid_q5k_dual_shexp_io(A(G), A(U), A(X), A(Ac), c, m, ff, e); };
    for (int m = 1; m <= 8; ++m) check(dual(wg, wu, x, act, 10.0f, m), "dual ok");
    check(!dual(wg, wu, x, act, 10.0f, 0) && !dual(wg, wu, x, act, 10.0f, 9), "dual M range");
    check(!dual(0, wu, x, act, 10.0f, 1) && !dual(wg, 0, x, act, 10.0f, 1) && !dual(wg, wu, 0, act, 10.0f, 1) &&
          !dual(wg, wu, x, 0, 10.0f, 1), "dual null");
    check(!dual(wg, wu, x, act, 0.0f, 1) && !dual(wg, wu, x, act, -1.0f, 1) &&
          !dual(wg, wu, x, act, std::numeric_limits<float>::infinity(), 1) &&
          !dual(wg, wu, x, act, std::numeric_limits<float>::quiet_NaN(), 1), "dual clamp");
    check(!dual(wg, wu, x, act, 10.0f, 1, 2312) && !dual(wg, wu, x, act, 10.0f, 1, 2304, 5000) &&
          !dual(wg, wu, x, act, 10.0f, 1, 0) && !dual(wg, wu, x, act, 10.0f, 1, 2304, 0), "dual shape");
    check(dual(wg, wu, x, act, 10.0f, 1, 16, 256), "dual small general shape");
    check(!dual(wg + 8, wu, x, act, 10.0f, 1) && !dual(wg, wu + 8, x, act, 10.0f, 1) &&
          !dual(wg, wu, x + 32, act, 10.0f, 1) && !dual(wg, wu, x, act + 16, 10.0f, 1), "dual alignment");
    check(!dual(wg, wu, x, wg + 64, 10.0f, 1) && !dual(wg, wu, x, wu + dwb - 64, 10.0f, 1) &&
          !dual(wg, wu, x, x + 5120 * 4 - 64, 10.0f, 2) && !dual(wg, wu, x, x, 10.0f, 1), "dual overlap");
    check(dual(wg, wu, x, x + 5120 * 4, 10.0f, 1), "dual adjacent");
    check(dual(wg, wg, x, act, 10.0f, 1), "dual gate == up allowed (read-only)");
    check(!dual(UINTPTR_MAX - 4095, wu, x, act, 10.0f, 1) && !dual(wg, wu, UINTPTR_MAX - 4095, act, 10.0f, 1) &&
          !dual(wg, wu, x, UINTPTR_MAX - 4095, 10.0f, 1), "dual wrap");
    for (bool e : {true, false}) {
        const auto c = pf::q5k_dual_shexp_cfg(2304, 5120, e);
        check(c.wg_n >= 1 && c.wg_k >= 1 && c.wg_k <= 16, "dual cfg");
    }
    check(pf::q5k_dual_shexp_cfg(2304, 5120, true).wg_k == pf::q5k_decode_cfg(2304, 5120, true).wg_k,
          "dual exact WG_K matches Wave-20O exact decode");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)), n(count) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    std::vector<T> read(size_t count) const {
        std::vector<T> v(count);
        q.wait_and_throw();
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

Bytes weights(int N, int K, std::mt19937& rng) {
    const size_t block = ggml_block_bytes(GGML_Q5_K);
    Bytes w(size_t(N) * ggml_row_bytes(GGML_Q5_K, K));
    for (auto& v : w) v = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = (4u << 10) | (rng() & 1023u), dm = (8u << 10) | (rng() & 1023u);
        std::memcpy(w.data() + i, &d, 2);
        std::memcpy(w.data() + i + 2, &dm, 2);
    }
    return w;
}

template<class Launch>
double bench(sycl::queue& q, Launch launch, int iters) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 5> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < iters; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / iters;
    }
    std::sort(us.begin(), us.end());
    return us[2];
}

// A B B A; each arm a median of five means.
template<class Fa, class Fb>
std::pair<double, double> abba(sycl::queue& q, Fa a, Fb b, int iters = 10) {
    const double a1 = bench(q, a, iters), b1 = bench(q, b, iters), b2 = bench(q, b, iters), a2 = bench(q, a, iters);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

struct Row {
    std::string label, cand;
    int M;
    double base, us;
    bool exact;
};
std::vector<Row> ptable;

// ---- Dense prefill: Wave-20M kernel vs V2 candidates ----
void dense_prefill(sycl::queue& q, std::mt19937& rng) {
    struct Shape {
        const char* label;
        int N, K;
    };
    const Shape shapes[] = {{"wo_b", 5120, 8192}, {"wq_b", 32768, 1280}, {"sh_gate/up", 2304, 5120},
                            {"sh_down", 5120, 2304}, {"wq_a", 1280, 5120}, {"wkv", 512, 5120}};
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr int MM = 512;
    for (const auto& s : shapes) {
        Buffer<uint8_t> w(q, weights(s.N, s.K, rng));
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p, s.N, s.K), "repack");
        Floats x(size_t(MM) * s.K);
        for (auto& v : x) v = dist(rng);
        Buffer<float> dx(q, x), xs(q, size_t(MM) * s.K / 32), yb(q, size_t(MM) * s.N), yc(q, size_t(MM) * s.N);
        Buffer<hf> xh(q, size_t(MM) * s.K);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, s.K);
        for (int M : {64, 256, 512}) {
            auto base = [&] {
                if (pf::q5k_rows_per_thread(s.N, M) == 2)
                    pf::launch_dsv41_q5k_wg1<4, 4, 2>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr, M, s.N, s.K, 1,
                                                      s.K, s.N);
                else
                    pf::launch_dsv41_q5k_wg1<4, 4, 1>(q, w.p, xh.p, xs.p, yb.p, nullptr, nullptr, M, s.N, s.K, 1,
                                                      s.K, s.N);
            };
            base();
            const Floats ref = yb.read(size_t(M) * s.N);
            auto cand = [&](const char* name, auto launch) {
                q.fill(yc.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
                launch();
                const bool ok = same(yc.read(size_t(M) * s.N), ref);
                if (!ok) std::fprintf(stderr, "%s %s M=%d not 0-ULP vs Wave-20M\n", s.label, name, M);
                check(ok, "dense v2 0-ULP");
                const auto [tb, tc] = abba(q, base, launch);
                ptable.push_back({s.label, name, M, tb, tc, ok});
            };
            cand("v2 RP=1 MT4 WN4", [&] {
                pf::launch_dsv41_q5k_wg1<4, 4, 1, false, false, true>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr, M,
                                                                       s.N, s.K, 1, s.K, s.N);
            });
            cand("v2 RP=2 MT4 WN4", [&] {
                pf::launch_dsv41_q5k_wg1<4, 4, 2, false, false, true>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr, M,
                                                                       s.N, s.K, 1, s.K, s.N);
            });
            cand("v2 RP=4 MT2 WN4", [&] {
                pf::launch_dsv41_q5k_wg1<2, 4, 4, false, false, true>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr, M,
                                                                       s.N, s.K, 1, s.K, s.N);
            });
            cand("v2 RP=4 MT4 WN2", [&] {
                pf::launch_dsv41_q5k_wg1<4, 2, 4, false, false, true>(q, w.p, xh.p, xs.p, yc.p, nullptr, nullptr, M,
                                                                       s.N, s.K, 1, s.K, s.N);
            });
            // Shipped entry: v2 on/off both 0-ULP to Wave-20M.
            for (bool v2 : {true, false}) {
                q.fill(yc.p, -777.0f, size_t(MM) * s.N).wait_and_throw();
                if (pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, xs.p, yc.p, M, s.N, s.K, v2))
                    check(same(yc.read(size_t(M) * s.N), ref), "dense entry 0-ULP");
            }
            check(!pf::try_launch_dsv41_q5k_prefill_fp16(q, w.p, xh.p, xs.p, nullptr, M, s.N, s.K), "dense null Y");
        }
    }
}

// ---- Grouped wo_a: Wave-20O (FP32 cat + half + sum, RP=1) vs null-cat RP=1/2 ----
void woa_prefill(sycl::queue& q, std::mt19937& rng) {
    constexpr int G = pf::kWoaGroups, N = pf::kWoaN, K = pf::kWoaK, XP = pf::kWoaXPitch, YP = pf::kWoaYPitch;
    constexpr int MM = 512;
    const size_t gbytes = size_t(N) * ggml_row_bytes(GGML_Q5_K, K);
    Bytes raw;
    for (int g = 0; g < G; ++g) {
        const Bytes part = weights(N, K, rng);
        raw.insert(raw.end(), part.begin(), part.end());
    }
    Buffer<uint8_t> w(q, raw);
    for (int g = 0; g < G; ++g) check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p + g * gbytes, N, K), "repack");
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    Floats x(size_t(MM) * XP);
    for (auto& v : x) v = dist(rng);
    Buffer<float> dx(q, x), xs(q, size_t(MM) * XP / 32), yb(q, size_t(MM) * YP), ysb(q, size_t(MM) * YP / 32),
        yc(q, size_t(MM) * YP), ysc(q, size_t(MM) * YP / 32);
    Buffer<hf> xh(q, size_t(MM) * XP), yhb(q, size_t(MM) * YP), yhc(q, size_t(MM) * YP);
    pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, xs.p, MM, XP);
    for (int M : {16, 64, 256, 512}) {
        auto base = [&] {
            pf::launch_dsv41_q5k_wg1<4, 4, 1, true, true>(q, w.p, xh.p, xs.p, yb.p, yhb.p, ysb.p, M, N, K, G, XP, YP);
        };
        base();
        const Floats rf = yb.read(size_t(M) * YP), rs = ysb.read(size_t(M) * YP / 32);
        const auto rh = yhb.read(size_t(M) * YP);
        auto run = [&](const char* name, float* Y, auto launch) {
            q.fill(yc.p, -777.0f, size_t(MM) * YP);
            q.fill(ysc.p, -777.0f, size_t(MM) * YP / 32);
            q.fill(yhc.p, hf(-777.0f), size_t(MM) * YP).wait_and_throw();
            launch();
            bool ok = same(yhc.read(size_t(M) * YP), rh) && same(ysc.read(size_t(M) * YP / 32), rs);
            if (Y) ok = ok && same(yc.read(size_t(M) * YP), rf);
            else {
                const Floats untouched = yc.read(size_t(M) * YP);
                ok = ok && std::all_of(untouched.begin(), untouched.end(), [](float v) { return v == -777.0f; });
            }
            if (!ok) std::fprintf(stderr, "wo_a %s M=%d mismatch\n", name, M);
            check(ok, "wo_a v2 0-ULP");
            const auto [tb, tc] = abba(q, base, launch);
            ptable.push_back({"wo_a(grp)", name, M, tb, tc, ok});
        };
        run("RP=1 Y=null", nullptr, [&] {
            pf::launch_dsv41_q5k_wg1<4, 4, 1, true, true>(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, M, N, K, G, XP, YP);
        });
        run("RP=2 Y=cat", yc.p, [&] {
            pf::launch_dsv41_q5k_wg1<4, 4, 2, true, true>(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, M, N, K, G, XP, YP);
        });
        run("RP=2 Y=null", nullptr, [&] {
            pf::launch_dsv41_q5k_wg1<4, 4, 2, true, true>(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, M, N, K, G, XP, YP);
        });
        // Entry points: allow_v2 on with null cat; allow_v2 off with cat (OFF mode) and with null cat.
        run("entry v2 Y=null", nullptr, [&] {
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, M, true), "e1");
        });
        run("entry off Y=cat", yc.p, [&] {
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, yc.p, yhc.p, ysc.p, M, false), "e2");
        });
        run("entry off Y=null", nullptr, [&] {
            check(pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, yhc.p, ysc.p, M, false), "e3");
        });
        check(!pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, nullptr, nullptr, M),
              "wo_a null cat without half rejected");
        check(!pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w.p, xh.p, xs.p, nullptr, yhc.p, nullptr, M),
              "wo_a half without sum rejected");
    }
}

// ---- Dual shexp decode ----
struct DRow {
    bool exact_base;
    int wn, wk, M;
    double base, us;
    bool sums_matched_wgk;
    double max_abs, cos;
    int max_ulp;
};
std::vector<DRow> dtable;
int inv_rows = 0, inv_ok = 0;

template<int WN, int WK>
struct Cand {
    static constexpr int wn = WN, wk = WK;
};
using DualCands = std::tuple<Cand<1, 4>, Cand<2, 4>, Cand<1, 5>, Cand<1, 8>, Cand<1, 10>, Cand<1, 16>>;

int ulp_diff(float a, float b) {
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = int32_t(0x80000000u) - ia;
    if (ib < 0) ib = int32_t(0x80000000u) - ib;
    const int64_t d = std::abs(int64_t(ia) - int64_t(ib));
    return d > INT32_MAX ? INT32_MAX : int(d);
}

void dual_tests(sycl::queue& q, std::mt19937& rng) {
    constexpr int FF = 2304, E = 5120;
    const float clamp = 10.0f;
    Buffer<uint8_t> wg(q, weights(FF, E, rng)), wu(q, weights(FF, E, rng));
    check(dp::convert_dense_gpu_inplace<false>(q, GGML_Q5_K, wg.p, FF, E), "convert g");
    check(dp::convert_dense_gpu_inplace<false>(q, GGML_Q5_K, wu.p, FF, E), "convert u");
    q.wait_and_throw();
    // Small inputs so many gate/up sums fall inside the clamp (both SwiGLU branches exercised).
    std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
    Floats x(size_t(8) * E);
    for (auto& v : x) v = dist(rng);
    Buffer<float> dx(q, x), g(q, size_t(8) * FF), u(q, size_t(8) * FF), ab(q, size_t(8) * FF),
        ac(q, size_t(8) * FF);
    int inside = 0, total = 0;
    for (bool exact : {true, false}) {
        auto base = [&](int M) {
            check(pf::try_launch_dsv41_q5k_decode(q, wg.p, dx.p, g.p, M, FF, E, exact), "base g");
            check(pf::try_launch_dsv41_q5k_decode(q, wu.p, dx.p, u.p, M, FF, E, exact), "base u");
            dsv41::launch_dsv41_swiglu_clamp(q, g.p, u.p, ab.p, size_t(M) * FF, clamp);
        };
        base(8);
        const Floats ref = ab.read(size_t(8) * FF);
        if (exact) {
            for (float v : g.read(size_t(8) * FF)) inside += std::abs(v) < clamp, ++total;
        }
        const int base_wk = pf::q5k_decode_cfg(FF, E, exact).wg_k;
        std::apply([&](auto... c) {
            auto one = [&](auto cand) {
                constexpr int WN = decltype(cand)::wn, WK = decltype(cand)::wk;
                auto run = [&](int M, int row) {
                    pf::launch_dsv41_q5k_dual_shexp_cfg<WN, WK>(q, wg.p, wu.p, dx.p + size_t(row) * E, ac.p, clamp,
                                                                M, FF, E);
                };
                if (exact) {  // M-invariance once per candidate (independent of the baseline order).
                    std::vector<Floats> one_row(8);
                    for (int r = 0; r < 8; ++r) {
                        run(1, r);
                        one_row[r] = ac.read(FF);
                    }
                    for (int M = 1; M <= 8; ++M) {
                        q.fill(ac.p, -777.0f, size_t(8) * FF).wait_and_throw();
                        run(M, 0);
                        const Floats v = ac.read(size_t(8) * FF);
                        for (int m = 0; m < 8; ++m) {
                            if (m < M) {
                                ++inv_rows;
                                const bool ok = std::memcmp(v.data() + size_t(m) * FF, one_row[m].data(), FF * 4) == 0;
                                inv_ok += ok;
                                check(ok, "dual M-invariance");
                            } else {
                                check(std::all_of(v.begin() + size_t(m) * FF, v.begin() + size_t(m + 1) * FF,
                                                  [](float t) { return t == -777.0f; }), "dual no write past M");
                            }
                        }
                    }
                }
                run(8, 0);
                const Floats got = ac.read(size_t(8) * FF);
                double mx = 0, dotp = 0, aa = 0, bb = 0;
                int mu = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    mx = std::max(mx, double(std::abs(got[i] - ref[i])));
                    mu = std::max(mu, ulp_diff(got[i], ref[i]));
                    dotp += double(got[i]) * ref[i];
                    aa += double(got[i]) * got[i];
                    bb += double(ref[i]) * ref[i];
                }
                const double cs = dotp / std::sqrt(aa * bb);
                check(cs >= 0.999999, "dual cosine");
                if (WK == base_wk) check(mx <= 1e-6 * std::max(1.0, double(clamp)) * 10, "dual matched-WG_K max_abs");
                for (int M : {1, 6}) {
                    const auto [tb, tc] = abba(q, [&] { base(M); }, [&] { run(M, 0); }, 20);
                    dtable.push_back({exact, WN, WK, M, tb, tc, WK == base_wk, mx, cs, mu});
                }
            };
            (one(c), ...);
        }, DualCands{});
        // Shipped entry.
        for (int M = 1; M <= 8; ++M) {
            q.fill(ac.p, -777.0f, size_t(8) * FF).wait_and_throw();
            check(pf::try_launch_dsv41_q5k_dual_shexp_decode(q, wg.p, wu.p, dx.p, ac.p, clamp, M, FF, E, exact),
                  "dual entry ran");
        }
        check(!pf::try_launch_dsv41_q5k_dual_shexp_decode(q, wg.p, wu.p, dx.p, ac.p, clamp, 9, FF, E, exact) &&
              !pf::try_launch_dsv41_q5k_dual_shexp_decode(q, wg.p, wu.p, dx.p, dx.p, clamp, 1, FF, E, exact) &&
              !pf::try_launch_dsv41_q5k_dual_shexp_decode(q, wg.p, wu.p, dx.p, ac.p, 0.0f, 1, FF, E, exact),
              "dual entry rejects");
    }
    std::printf("dual: gate sums inside clamp %d/%d\n", inside, total);
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device=%s ZE_AFFINITY_MASK=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "(unset)");
    std::mt19937 rng(0x20a);
    dual_tests(q, rng);
    woa_prefill(q, rng);
    dense_prefill(q, rng);
    std::printf("\n%-11s %-18s %3s %10s %10s %8s %5s\n", "shape", "candidate", "M", "base_us", "cand_us", "speedup",
                "0ULP");
    for (const auto& r : ptable)
        std::printf("%-11s %-18s %3d %10.2f %10.2f %8.3fx %5s\n", r.label.c_str(), r.cand.c_str(), r.M, r.base, r.us,
                    r.base / r.us, r.exact ? "yes" : "no");
    std::printf("\n%-6s %4s %4s %2s %10s %10s %8s %6s %10s %12s %7s\n", "order", "WG_N", "WG_K", "M", "w20o_us",
                "dual_us", "speedup", "sameWK", "max_abs", "cosine", "maxULP");
    for (const auto& r : dtable)
        std::printf("%-6s %4d %4d %2d %10.2f %10.2f %8.3fx %6s %10.3g %12.9f %7d\n", r.exact_base ? "exact" : "fast",
                    r.wn, r.wk, r.M, r.base, r.us, r.base / r.us, r.sums_matched_wgk ? "yes" : "no", r.max_abs, r.cos,
                    r.max_ulp);
    std::printf("M-invariance rows memcmp==0: %d/%d\n", inv_ok, inv_rows);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        cpu_tests();
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
#ifdef TEST_GPU_MODE
            gpu_tests();
#else
            throw std::runtime_error("GPU support required");
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-20P FAIL: %s\n", e.what());
        return 1;
    }
}
