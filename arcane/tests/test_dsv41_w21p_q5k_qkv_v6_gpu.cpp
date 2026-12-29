// Wave-21P Track A: Balanced Q5_K V6 attention-QKV prefill gate (deepseek41_q5k_qkv_v6.hpp).
// CPU: dual WN / C2 rules, wq_b C1 width, cfg tables, RoPE argument and I/O validation (host-only: the
// no-launch stubs).
// GPU (--gpu, physical Card 4 only: ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0):
//   dual QKV: qa / kv_raw cosine vs an FP32 reference (raw GGUF Q5_K dequant x FP32 X, double accumulation)
//     over five input patterns at M = 512, 256 and the 257 tail; bit identity with launch_dsv41_q5k_v6 on
//     each weight alone and across every WN x C1 / C2; determinism; 0 NaN/Inf; no write past row M - 1.
//   wq_b + RoPE: memcmp == 0 vs launch_dsv41_q5k_v6_c2(wq_b) + rope_last64_inplace_f32(fast) for
//     M = 256 / 512, ratio 0 / 1 / 2, pos0 0 / 127 / 4096 / 32000 / INT32_MAX - M, two input patterns,
//     plus the M = 257 tail; rotated columns really change and unrotated ones match plain V6.
//   Negative I/O (try_launch false / explicit launch throws, outputs untouched).
//   Cold 40-slot rotational A B B A: pack + dual vs the shipped graph route (pack+sum + wq_a + wkv), and
//     table + fused wq_b vs V6(wq_b) + RoPE.
// The full deepseek41_prefill_fast.hpp does not AOT-build in a standalone TU (ocloc segfault after 242 s on
// 2026-12-16), so the gate uses the light header and carries a verbatim copy of dsv41_fast::PackF32ToFp16Kernel
// (test_dsv41_w21p_q5k_qkv_v6_gpu.py fails closed if the two texts differ).
#define B70_DSV41_Q5K_PREFILL_LIGHT 1
#ifndef B70_SHARED_HOST_ONLY
#include "deepseek41_prefill_fast.hpp"
#endif
#include "deepseek41_q5k_qkv_v6.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace qk = b70::dsv41_qkv_v6;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

void cpu_tests() {
    check(qk::kNqkv == 1792 && qk::kQkvPanels == 56 && qk::kQaPanels == 40 && qk::kKvPanels == 16, "panels");
    check(qk::dual_threads(256) == 448 && qk::dual_threads(512) == 896 && qk::dual_threads(257) == 504,
          "dual thread count");
    check(qk::dual_wn_ok(1) && qk::dual_wn_ok(2) && qk::dual_wn_ok(4), "dual WN 1 / 2 / 4");
    check(!qk::dual_wn_ok(0) && !qk::dual_wn_ok(3) && !qk::dual_wn_ok(8) && !qk::dual_wn_ok(16) &&
          !qk::dual_wn_ok(-4), "dual WN reject (8 does not divide 56)");
    check(qk::dual_c2_rows_per_launch(256) == 0 && qk::dual_c2_rows_per_launch(512) == 0 &&
          qk::dual_c2_rows_per_launch(1152) == 0, "dual C2: Balanced buckets are one launch");
    check(qk::dual_c2_rows_per_launch(1153) == 640 && qk::dual_c2_rows_per_launch(1728) == 896 &&
          qk::dual_c2_rows_per_launch(1729) == 0, "dual C2 split window");
    bool wqb_rule = true;
    for (int m = 1; m <= 4096; ++m) wqb_rule &= qk::wqb_wn(m) == 8 && qk::wqb_c2_rows_per_launch(m) == 0;
    check(wqb_rule, "wq_b: V6 C1 WN = 8, C2 never splits (C2 == C1)");
    for (int m : {256, 512}) {
        const int cd = qk::cfg_dual_qkv(m), cw = qk::cfg_wqb_rope(m);
        std::printf("CFG_DUAL M=%d cfg=%d wn=%d c2=%d threads=%ld\n", m, cd, qk::cfg_wn(cd), int(qk::cfg_c2(cd)),
                    qk::dual_threads(m));
        std::printf("CFG_WQB M=%d cfg=%d wn=%d c2=%d\n", m, cw, qk::cfg_wn(cw), int(qk::cfg_c2(cw)));
        check(cd == 0 || (qk::dual_wn_ok(qk::cfg_wn(cd)) && (cd % 10 == 1 || cd % 10 == 2)), "dual cfg encoding");
        check(cw == 0 || cw == 81, "wq_b cfg encoding (WN 8, C1)");
    }
    for (int m : {0, 1, 8, 64, 128, 255, 257, 384, 511, 513, 1024})
        check(qk::cfg_dual_qkv(m) == 0 && qk::cfg_wqb_rope(m) == 0, "cfg exact M buckets");

    const int imax = std::numeric_limits<int32_t>::max();
    check(qk::valid_rope_args(0, 512, 0) && qk::valid_rope_args(4096, 256, 1) && qk::valid_rope_args(32000, 512, 2) &&
          qk::valid_rope_args(imax - 512, 512, 1), "RoPE args valid");
    check(!qk::valid_rope_args(-1, 512, 0) && !qk::valid_rope_args(imax - 511, 512, 0) &&
          !qk::valid_rope_args(0, 512, -1) && !qk::valid_rope_args(0, 512, 3) && !qk::valid_rope_args(0, 0, 0),
          "RoPE args reject");
    check(qk::rope_cs_floats(512) == 512u * 64u && qk::rope_cs_floats(0) == 0, "rope_cs size");

    auto P = [](uintptr_t a) { return reinterpret_cast<void*>(a); };
    auto F = [](uintptr_t a) { return reinterpret_cast<float*>(a); };
    const uintptr_t wa = 0x10000000, wk = 0x20000000, x = 0x30000000, ya = 0x40000000, yk = 0x50000000;
    auto dual = [&](uintptr_t A, uintptr_t B, uintptr_t X, uintptr_t QA, uintptr_t KV, int M = 512) {
        return qk::valid_dual_qkv_io(P(A), P(B), P(X), P(QA), P(KV), M);
    };
    check(dual(wa, wk, x, ya, yk) && dual(wa, wk, x, ya, yk, 1) && dual(wa, wk, x, ya, yk, 257), "dual I/O valid");
    check(dual(wa, wa, x, ya, yk), "W_qa and W_kv may alias (read-only)");
    check(!dual(0, wk, x, ya, yk) && !dual(wa, 0, x, ya, yk) && !dual(wa, wk, 0, ya, yk) && !dual(wa, wk, x, 0, yk) &&
          !dual(wa, wk, x, ya, 0), "dual null reject");
    check(!dual(wa + 32, wk, x, ya, yk) && !dual(wa, wk + 16, x, ya, yk) && !dual(wa, wk, x + 2, ya, yk) &&
          !dual(wa, wk, x, ya + 4, yk) && !dual(wa, wk, x, ya, yk + 32), "dual alignment reject");
    check(!dual(wa, wk, x, ya, yk, 0) && !dual(wa, wk, x, ya, yk, -1) && !dual(wa, wk, x, ya, yk, (1 << 24) + 1),
          "dual M reject");
    const size_t qab = size_t(512) * 1280 * 4;
    check(!dual(wa, wk, x, x, yk) && !dual(wa, wk, x, x + 64, yk) && !dual(wa, wk, x, wa + 64, yk) &&
          !dual(wa, wk, x, wk, yk) && !dual(wa, wk, x, ya, ya + qab - 64) && !dual(wa, wk, x, ya, wa) &&
          !dual(wa, wk, x, ya, x + 128), "dual overlap reject");
    check(dual(wa, wk, x, ya, ya + qab), "adjacent kv_raw accepted");
    check(!dual(UINTPTR_MAX - 63, wk, x, ya, yk), "dual pointer range overflow reject");

    const uintptr_t w = 0x10000000, xb = 0x30000000, y = 0x40000000, cs = 0x60000000;
    auto wqb = [&](uintptr_t W, uintptr_t X, uintptr_t Y, uintptr_t C, int M = 512) {
        return qk::valid_wqb_rope_io(P(W), P(X), P(Y), P(C), M);
    };
    check(wqb(w, xb, y, cs) && wqb(w, xb, y, cs, 1) && wqb(w, xb, y, cs, 257), "wq_b I/O valid");
    check(!wqb(0, xb, y, cs) && !wqb(w, 0, y, cs) && !wqb(w, xb, 0, cs) && !wqb(w, xb, y, 0), "wq_b null reject");
    check(!wqb(w + 32, xb, y, cs) && !wqb(w, xb + 2, y, cs) && !wqb(w, xb, y + 16, cs) && !wqb(w, xb, y, cs + 4),
          "wq_b alignment reject");
    const size_t yb = size_t(512) * 32768 * 4;
    check(!wqb(w, xb, y, y + yb - 64) && !wqb(w, xb, y, xb) && !wqb(w, xb, y, w + 64) && !wqb(w, xb, xb, cs) &&
          !wqb(w, xb, w, cs), "wq_b overlap reject");
    check(wqb(w, xb, y, y + yb), "adjacent rope_cs accepted");
    check(!wqb(w, xb, y, cs, 0) && !wqb(w, xb, y, cs, (1 << 24) + 1), "wq_b M reject");
#ifdef B70_SHARED_HOST_ONLY
    struct NoQueue {} nq;
    check(!qk::try_launch_dsv41_q5k_dual_qkv_prefill_v6(nq, P(wa), P(wk), P(x), F(ya), F(yk), 512, 1280, 512, 5120),
          "host-only dual stub returns false");
    check(!qk::try_launch_dsv41_q5k_wqb_rope_prefill_v6(nq, P(w), P(xb), F(y), F(cs), 0, 512, 1, 32768, 1280),
          "host-only wq_b stub returns false");
#else
    (void)F;
#endif
    std::printf("CPU checks=%d failures=0\n", checks);
}

#if defined(TEST_GPU_MODE) && !defined(B70_XE_LPG)
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
namespace dp = b70::dense_kquant_iq4xs_dpas;
namespace v6 = b70::dsv41_q5k_v6;
using hf = sycl::half;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Clock = std::chrono::steady_clock;
constexpr int kE = qk::kEmbd, kNa = qk::kNqa, kNk = qk::kNkv, kQb = qk::kQDim, kL = qk::kQLora, kMM = 512;
constexpr int kSlots = 40;  // one weight copy per layer: every timed launch reads cold weights
constexpr int kRounds = 7;
constexpr double kDualGate = 1.10, kWqbGate = 1.08;
const char* kCardPci = "0000:a3:00.0";

// Verbatim copy of deepseek41_prefill_fast.hpp dsv41_fast::PackF32ToFp16Kernel (BEGIN/END markers are read by
// the Python gate) and of the launch_dsv41_pack_f32_to_fp16 grid.
// BEGIN PackF32ToFp16Kernel
struct PackF32ToFp16Kernel {
    const float* src;
    sycl::half* dst;
    size_t count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        // Eight coalesced float4 loads per item. vec::load/store accept
        // scalar alignment, including a short final vector.
        const size_t first = it.get_group(0) * 128 * 32 + it.get_local_id(0) * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t i = first + j * 128 * 4;
            if (i + 4 <= count) {
                sycl::float4 x;
                x.load(0, src + i);
                sycl::clamp(x, -65504.0f, 65504.0f).convert<sycl::half, sycl::rounding_mode::rte>().store(0, dst + i);
            } else {
                for (size_t k = i; k < count; ++k) {
                    const sycl::vec<float, 1> sv(sycl::clamp(src[k], -65504.0f, 65504.0f));
                    dst[k] = sv.convert<sycl::half, sycl::rounding_mode::rte>()[0];
                }
            }
        }
    }
};
// END PackF32ToFp16Kernel

void pack_f32_to_fp16(sycl::queue& q, const float* src, sycl::half* dst, size_t n) {
    check(q.is_in_order() && src && dst && n && !dsv41_ep::ranges_overlap_bytes(src, n * 4, dst, n * 2),
          "FP16 pack arguments");
    prof_emit(q.parallel_for(sycl::nd_range<1>(((n + 4095) / 4096) * 128, 128), PackF32ToFp16Kernel{src, dst, n}));
}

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
    std::vector<T> read() const {
        std::vector<T> v(n);
        q.wait_and_throw();
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
    void poison() { q.memset(p, 0xff, n * sizeof(T)).wait_and_throw(); }
};

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

Bytes weights(int rows, int K, std::mt19937& rng, unsigned d_exp, unsigned dm_exp) {
    constexpr size_t block = 176;
    Bytes w(size_t(rows) * size_t(K / 256) * block);
    for (auto& v : w) v = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = uint16_t((d_exp << 10) | (rng() & 1023u)), dm = uint16_t((dm_exp << 10) | (rng() & 1023u));
        std::memcpy(w.data() + i, &d, 2);
        std::memcpy(w.data() + i + 2, &dm, 2);
    }
    return w;
}

Floats dequant(const Bytes& raw, int rows, int K) {
    const size_t rb = size_t(K / 256) * 176u;
    Floats f(size_t(rows) * K);
    for (int r = 0; r < rows; ++r) dequant_row(GGML_Q5_K, raw.data() + size_t(r) * rb, f.data() + size_t(r) * K, K);
    return f;
}

enum Pattern { Random, PosBias, Wide, Outlier, Cancel, kPatterns };
constexpr const char* kPatternName[] = {"random", "posbias", "wide", "outlier", "cancel"};

Floats inputs(Pattern p, size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    Floats x(n);
    for (size_t i = 0; i < n; ++i) {
        switch (p) {
            case Random: x[i] = 2.0f * u(rng); break;
            case PosBias: x[i] = 0.5f + 0.5f * u(rng); break;
            case Wide: x[i] = std::copysign(std::exp2(8.0f * u(rng)), u(rng)); break;
            case Outlier: x[i] = (rng() & 127u) ? 0.5f * u(rng) : std::copysign(550.0f + 450.0f * u(rng), u(rng)); break;
            case Cancel: x[i] = (i & 1) ? -x[i - 1] * (1.0f + 0x1p-8f * u(rng)) : 1.0f + 0.5f * u(rng); break;
            default: break;
        }
    }
    return x;
}

// Sampled rows: M = 256 / 257 boundaries and 128-row work-group edges.
const std::vector<int> kRows{0, 1, 2, 3, 4, 5, 6, 7, 31, 32, 100, 127, 128, 200, 255, 256, 300, 383, 384, 450, 505, 511};

// FP32 weights x FP32 X in double for the sampled rows: out[ri * N + n].
std::vector<double> reference(const Floats& w, int N, const Floats& x) {
    std::vector<double> out(kRows.size() * size_t(N), 0.0);
    const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t)
        pool.emplace_back([&, t] {
            for (int c = int(t); c < N; c += int(nt)) {
                const float* a = w.data() + size_t(c) * kE;
                for (size_t ri = 0; ri < kRows.size(); ++ri) {
                    const float* xr = x.data() + size_t(kRows[ri]) * kE;
                    double s = 0.0;
                    for (int k = 0; k < kE; ++k) s += double(a[k]) * double(xr[k]);
                    out[ri * size_t(N) + size_t(c)] = s;
                }
            }
        });
    for (auto& th : pool) th.join();
    return out;
}

double cosine(const Floats& y, const std::vector<double>& ref, int N, int M) {
    double dot = 0, na = 0, nb = 0;
    for (size_t ri = 0; ri < kRows.size(); ++ri) {
        if (kRows[ri] >= M) continue;
        for (int c = 0; c < N; ++c) {
            const double a = y[size_t(kRows[ri]) * N + c], b = ref[ri * size_t(N) + c];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
    }
    const double r = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : (na == nb ? 1.0 : 0.0);
    return std::isfinite(r) ? r : 0.0;
}

// Rows < M all finite; rows >= M (of a kMM-row poisoned buffer) untouched.
bool finite_rows(const Floats& y, int N, int M) {
    for (size_t i = 0; i < size_t(M) * N; ++i)
        if (!std::isfinite(y[i])) return false;
    return true;
}
bool tail_clean(const Floats& y, int N, int M) {
    const auto* t = reinterpret_cast<const uint32_t*>(y.data() + size_t(M) * N);
    for (size_t i = 0; i < size_t(kMM - M) * N; ++i)
        if (t[i] != 0xffffffffu) return false;
    return true;
}

double min_cos_qa = 1.0, min_cos_kv = 1.0, min_cos_base_qa = 1.0, min_cos_base_kv = 1.0;
int id_ok = 0, id_total = 0, wqb_ok = 0, wqb_total = 0, tail_ok = 0, tail_total = 0, det_ok = 0, det_total = 0;
int neg_ok = 0, neg_total = 0, fin_ok = 0, fin_total = 0, nt_ok = 0, nt_total = 0;

void count(bool ok, int& good, int& total, const char* what) {
    ++total;
    good += ok;
    check(ok, what);
}

double block_us(sycl::queue& q, int slots, const std::function<void(int)>& launch) {
    q.wait_and_throw();
    const auto t0 = Clock::now();
    for (int i = 0; i < slots; ++i) launch(i);
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / slots;
}

double screen(sycl::queue& q, const std::function<void(int)>& f) {
    block_us(q, kSlots, f);
    std::array<double, 5> t{};
    for (auto& v : t) v = block_us(q, kSlots, f);
    std::sort(t.begin(), t.end());
    return t[2];
}

// Cold rotational A B B A: median over kRounds of (A1 + A2) / 2 and (B1 + B2) / 2. Returns A / B.
double abba(sycl::queue& q, const char* label, int M, const std::function<void(int)>& a,
            const std::function<void(int)>& b) {
    block_us(q, kSlots, a);
    block_us(q, kSlots, b);
    std::array<double, kRounds> ta{}, tb{};
    for (int r = 0; r < kRounds; ++r) {
        const double a1 = block_us(q, kSlots, a), b1 = block_us(q, kSlots, b);
        const double b2 = block_us(q, kSlots, b), a2 = block_us(q, kSlots, a);
        ta[size_t(r)] = (a1 + a2) / 2;
        tb[size_t(r)] = (b1 + b2) / 2;
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    const double au = ta[kRounds / 2], bu = tb[kRounds / 2];
    std::printf("ABBA M=%3d %-34s base_us=%9.3f new_us=%9.3f speedup=%7.4fx spread_base=%.3f spread_new=%.3f\n", M,
                label, au, bu, au / bu, ta[kRounds - 1] / ta[0], tb[kRounds - 1] / tb[0]);
    return au / bu;
}

// The deepseek41_graph.hpp attention() route for one Balanced Q5_K projection on the packed tiles
// (all prefill flags at their defaults): V6 where q5k_v6_cfg enables it, else the V2-V5 FP16 dispatch,
// else project_dense (the M8 DPAS GEMM on FP32 X). Returns the route id.
enum Route { kV6 = 1, kV2V5, kM8 };
constexpr const char* kRouteName[] = {"?", "V6", "V2-V5", "dense_dpas_m8"};
int graph_project(sycl::queue& q, const uint8_t* W, const hf* xh, const float* sx, const float* xf, float* y, int M,
                  int N, int K) {
    if (pf::can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, M, N, K)) {
        if (v6::q5k_v6_cfg(N, K, 1, M) != 0 && v6::valid_v6_io(W, xh, y, nullptr, nullptr, M, N, K, 1, K, N)) {
            v6::launch_dsv41_q5k_v6_c2(q, W, xh, y, nullptr, nullptr, M, N, K, 1, K, N);
            return kV6;
        }
        if (pf::try_launch_dsv41_q5k_prefill_fp16(q, W, xh, sx, y, M, N, K, true, true, true, true)) return kV2V5;
    }
    // project_dense: dsv41_fast::kquant::mt_wins(Q5_K) needs N >= 4096 and K in [2048, 4096] (never wq_a / wkv).
    check(!(N >= 4096 && K >= 2048 && K <= 4096 && M >= 16), "K-quant MT route is not expected for wq_a / wkv");
    check(dp::launch_dense_dpas_m8(q, GGML_Q5_K, W, xf, y, N, K, M, nullptr, false, nullptr, N,
                                   ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit), "M8 DPAS route");
    return kM8;
}

void dual_launch(sycl::queue& q, const uint8_t* wa, const uint8_t* wk, const hf* xh, float* ya, float* yk, int M,
                 int wn) {
    if (qk::cfg_dual_qkv(M))
        check(qk::try_launch_dsv41_q5k_dual_qkv_prefill_v6(q, wa, wk, xh, ya, yk, M, kNa, kNk, kE), "dual try_launch");
    else
        qk::launch_dsv41_q5k_dual_qkv_v6(q, wa, wk, xh, ya, yk, M, wn, false);
}

void wqb_launch(sycl::queue& q, const uint8_t* w, const hf* xh, float* y, float* cs, int pos0, int M, int ratio) {
    if (qk::cfg_wqb_rope(M)) {
        check(qk::try_launch_dsv41_q5k_wqb_rope_prefill_v6(q, w, xh, y, cs, pos0, M, ratio, kQb, kL),
              "wq_b RoPE try_launch");
    } else {
        qk::launch_dsv41_rope_cs_table(q, cs, pos0, M, ratio);
        qk::launch_dsv41_q5k_wqb_rope_v6(q, w, xh, y, cs, M);
    }
}

void wqb_baseline(sycl::queue& q, const uint8_t* w, const hf* xh, float* y, int pos0, int M, int ratio) {
    v6::launch_dsv41_q5k_v6_c2(q, w, xh, y, nullptr, nullptr, M, kQb, kL, 1, kL, kQb);
    dsv41_attn::rope_last64_inplace_f32(q, y, pos0, nullptr, M, qk::kHeads, qk::kHeadDim, ratio, true, true);
}

template<class Fn>
void expect_throw(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) std::printf("NEGATIVE_LAUNCHED %s\n", what);
    count(threw, neg_ok, neg_total, what);
}

void negative_tests(sycl::queue& q, const uint8_t* wa, const uint8_t* wk, const uint8_t* wb, hf* xh, hf* xl) {
    Buffer<float> qa(q, size_t(kMM) * kNa), kv(q, size_t(kMM) * kNk), y(q, size_t(kMM) * kQb),
        cs(q, qk::rope_cs_floats(kMM));
    qa.poison();
    kv.poison();
    y.poison();
    cs.poison();
    const auto a0 = qa.read(), k0 = kv.read(), y0 = y.read(), c0 = cs.read();
    auto dno = [&](const void* A, const void* B, const hf* X, float* QA, float* KV, int M, int na, int nk, int k,
                   const char* what) {
        const bool r = qk::try_launch_dsv41_q5k_dual_qkv_prefill_v6(q, A, B, X, QA, KV, M, na, nk, k);
        if (r) std::printf("NEGATIVE_LAUNCHED %s\n", what);
        count(!r, neg_ok, neg_total, what);
    };
    auto wno = [&](const void* W, const hf* X, float* Y, float* C, int pos0, int M, int ratio, int n, int k,
                   const char* what) {
        const bool r = qk::try_launch_dsv41_q5k_wqb_rope_prefill_v6(q, W, X, Y, C, pos0, M, ratio, n, k);
        if (r) std::printf("NEGATIVE_LAUNCHED %s\n", what);
        count(!r, neg_ok, neg_total, what);
    };
    const int imax = std::numeric_limits<int32_t>::max();
    for (int M : {256, 512}) {
        dno(nullptr, wk, xh, qa.p, kv.p, M, kNa, kNk, kE, "dual null W_qa");
        dno(wa, nullptr, xh, qa.p, kv.p, M, kNa, kNk, kE, "dual null W_kv");
        dno(wa, wk, nullptr, qa.p, kv.p, M, kNa, kNk, kE, "dual null X");
        dno(wa, wk, xh, nullptr, kv.p, M, kNa, kNk, kE, "dual null qa");
        dno(wa, wk, xh, qa.p, nullptr, M, kNa, kNk, kE, "dual null kv");
        dno(wa + 32, wk, xh, qa.p, kv.p, M, kNa, kNk, kE, "dual misaligned W_qa");
        dno(wa, wk, xh + 16, qa.p, kv.p, M, kNa, kNk, kE, "dual misaligned X");
        dno(wa, wk, xh, qa.p + 4, kv.p, M, kNa, kNk, kE, "dual misaligned qa");
        dno(wa, wk, xh, qa.p, kv.p, M, 1536, kNk, kE, "dual N_qa != 1280");
        dno(wa, wk, xh, qa.p, kv.p, M, kNa, 576, kE, "dual N_kv != 512");
        dno(wa, wk, xh, qa.p, kv.p, M, kNa, kNk, 4096, "dual K != 5120");
        dno(wa, wk, xh, reinterpret_cast<float*>(xh), kv.p, M, kNa, kNk, kE, "dual qa overlaps X");
        dno(wa, wk, xh, qa.p, qa.p + 64, M, kNa, kNk, kE, "dual kv overlaps qa");
        dno(wa, wk, xh, qa.p, reinterpret_cast<float*>(const_cast<uint8_t*>(wa)), M, kNa, kNk, kE,
            "dual kv overlaps W_qa");
        wno(nullptr, xl, y.p, cs.p, 0, M, 1, kQb, kL, "wq_b null W");
        wno(wb, nullptr, y.p, cs.p, 0, M, 1, kQb, kL, "wq_b null X");
        wno(wb, xl, nullptr, cs.p, 0, M, 1, kQb, kL, "wq_b null Y");
        wno(wb, xl, y.p, nullptr, 0, M, 1, kQb, kL, "wq_b null rope_cs");
        wno(wb + 32, xl, y.p, cs.p, 0, M, 1, kQb, kL, "wq_b misaligned W");
        wno(wb, xl, y.p + 4, cs.p, 0, M, 1, kQb, kL, "wq_b misaligned Y");
        wno(wb, xl, y.p, cs.p + 1, 0, M, 1, kQb, kL, "wq_b misaligned rope_cs");
        wno(wb, xl, y.p, cs.p, 0, M, -1, kQb, kL, "wq_b ratio -1");
        wno(wb, xl, y.p, cs.p, 0, M, 3, kQb, kL, "wq_b ratio 3");
        wno(wb, xl, y.p, cs.p, -1, M, 1, kQb, kL, "wq_b pos0 < 0");
        wno(wb, xl, y.p, cs.p, imax - M + 1, M, 1, kQb, kL, "wq_b pos0 > INT32_MAX - M");
        wno(wb, xl, y.p, cs.p, 0, M, 1, 16384, kL, "wq_b N != 32768");
        wno(wb, xl, y.p, cs.p, 0, M, 1, kQb, 1536, "wq_b K != 1280");
        wno(wb, xl, y.p, y.p + size_t(M) * kQb - 64, 0, M, 1, kQb, kL, "wq_b rope_cs overlaps Y");
        wno(wb, xl, y.p, reinterpret_cast<float*>(xl), 0, M, 1, kQb, kL, "wq_b rope_cs overlaps X");
        wno(wb, xl, reinterpret_cast<float*>(const_cast<uint8_t*>(wb)), cs.p, 0, M, 1, kQb, kL, "wq_b Y overlaps W");
    }
    for (int M : {0, -1, 1, 128, 255, 257, 384, 511, 513}) {
        dno(wa, wk, xh, qa.p, kv.p, M, kNa, kNk, kE, "dual M outside the buckets");
        wno(wb, xl, y.p, cs.p, 0, M, 1, kQb, kL, "wq_b M outside the buckets");
    }
    sycl::queue ooo{q.get_context(), q.get_device()};
    for (int M : {256, 512}) {
        const bool r1 = qk::try_launch_dsv41_q5k_dual_qkv_prefill_v6(ooo, wa, wk, xh, qa.p, kv.p, M, kNa, kNk, kE);
        count(!r1, neg_ok, neg_total, "dual out-of-order queue");
        const bool r2 = qk::try_launch_dsv41_q5k_wqb_rope_prefill_v6(ooo, wb, xl, y.p, cs.p, 0, M, 1, kQb, kL);
        count(!r2, neg_ok, neg_total, "wq_b out-of-order queue");
    }
    // Explicit launchers throw (independent of the cfg tables).
    expect_throw([&] { qk::launch_dsv41_q5k_dual_qkv_v6(q, wa, wk, xh, qa.p, kv.p, 512, 3, false); }, "dual WN 3");
    expect_throw([&] { qk::launch_dsv41_q5k_dual_qkv_v6(q, wa, wk, xh, qa.p, kv.p, 512, 8, false); }, "dual WN 8");
    expect_throw([&] { qk::launch_dsv41_q5k_dual_qkv_v6(q, wa, wk, nullptr, qa.p, kv.p, 512, 2, false); },
                 "dual explicit null X");
    expect_throw([&] { qk::launch_dsv41_q5k_dual_qkv_v6(q, wa, wk, xh, qa.p, qa.p, 512, 2, false); },
                 "dual explicit kv == qa");
    expect_throw([&] { qk::launch_dsv41_q5k_dual_qkv_v6(ooo, wa, wk, xh, qa.p, kv.p, 512, 2, false); },
                 "dual explicit out-of-order queue");
    expect_throw([&] { qk::launch_dsv41_rope_cs_table(q, cs.p, -1, 512, 1); }, "table pos0 < 0");
    expect_throw([&] { qk::launch_dsv41_rope_cs_table(q, cs.p, imax - 511, 512, 1); }, "table pos0 overflow");
    expect_throw([&] { qk::launch_dsv41_rope_cs_table(q, cs.p, 0, 512, 3); }, "table ratio 3");
    expect_throw([&] { qk::launch_dsv41_rope_cs_table(q, cs.p + 4, 0, 512, 1); }, "table misaligned");
    expect_throw([&] { qk::launch_dsv41_rope_cs_table(q, nullptr, 0, 512, 1); }, "table null");
    expect_throw([&] { qk::launch_dsv41_rope_cs_table(ooo, cs.p, 0, 512, 1); }, "table out-of-order queue");
    expect_throw([&] { qk::launch_dsv41_q5k_wqb_rope_v6(q, wb, xl, y.p, y.p, 512); }, "wq_b explicit cs == Y");
    expect_throw([&] { qk::launch_dsv41_q5k_wqb_rope_v6(q, wb, xl, y.p, cs.p, 0); }, "wq_b explicit M = 0");
    expect_throw([&] { qk::launch_dsv41_q5k_wqb_rope_v6(ooo, wb, xl, y.p, cs.p, 512); },
                 "wq_b explicit out-of-order queue");
    q.wait_and_throw();
    check(same(qa.read(), a0) && same(kv.read(), k0) && same(y.read(), y0) && same(cs.read(), c0),
          "rejected launches wrote nothing");
    std::printf("NEGATIVE_IO %d/%d rejected, outputs untouched\n", neg_ok, neg_total);
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const auto dev = q.get_device();
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("device=%s pci=%s ZE_AFFINITY_MASK=%s l2=%zu slm=%zu cus=%u free=%zu\n",
                dev.get_info<sycl::info::device::name>().c_str(), pci.c_str(), mask ? mask : "(unset)",
                size_t(dev.get_info<sycl::info::device::global_mem_cache_size>()),
                size_t(dev.get_info<sycl::info::device::local_mem_size>()),
                unsigned(dev.get_info<sycl::info::device::max_compute_units>()),
                size_t(dev.get_info<sycl::ext::intel::info::device::free_memory>()));
    check(mask && std::string(mask) == "4" && pci == kCardPci, "physical Card 4 (ZE_AFFINITY_MASK=4) required");
    check(dev.get_info<sycl::ext::intel::info::device::free_memory>() >= (4ull << 30), "low free VRAM on Card 4");
    std::printf("Card 4 PCI %s W21P_A=1\n", kCardPci);

    std::mt19937 rng(0x21b7);
    const Bytes raw_a = weights(kNa, kE, rng, 4, 8), raw_k = weights(kNk, kE, rng, 4, 8);
    const Bytes raw_b = weights(kQb, kL, rng, 4, 8);
    const Floats wfa = dequant(raw_a, kNa, kE), wfk = dequant(raw_k, kNk, kE);
    Buffer<uint8_t> wa(q, raw_a), wk(q, raw_k), wb(q, raw_b);
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wa.p, kNa, kE) &&
          dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wk.p, kNk, kE) &&
          dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, wb.p, kQb, kL), "repack");
    const size_t xn = size_t(kMM) * kE, an = size_t(kMM) * kNa, kn = size_t(kMM) * kNk, ln = size_t(kMM) * kL;
    const size_t yn = size_t(kMM) * kQb;
    Buffer<float> xf(q, xn), sx(q, xn / 32), xlf(q, ln), sxl(q, ln / 32);
    Buffer<hf> xh(q, xn), xhp(q, xn), xl(q, ln);
    Buffer<float> qa_b(q, an), kv_b(q, kn), qa_n(q, an), kv_n(q, kn), qa_d(q, an), kv_d(q, kn);
    Buffer<float> yb(q, yn), yf(q, yn), cs(q, qk::rope_cs_floats(kMM));

    negative_tests(q, wa.p, wk.p, wb.p, xh.p, xl.p);

    // ---- Dual QKV accuracy and identity ----
    for (int p = 0; p < kPatterns; ++p) {
        const Floats x = inputs(Pattern(p), xn, rng);
        q.memcpy(xf.p, x.data(), xn * sizeof(float)).wait_and_throw();
        pf::launch_pack_f32_to_fp16_sum(q, xf.p, xh.p, sx.p, kMM, kE);
        pack_f32_to_fp16(q, xf.p, xhp.p, xn);
        const bool pack_same = same(xh.read(), xhp.read());
        const std::vector<double> ra = reference(wfa, kNa, x), rk = reference(wfk, kNk, x);
        for (int M : {512, 256, 257}) {
            qa_b.poison();
            kv_b.poison();
            const int route_a = graph_project(q, wa.p, xh.p, sx.p, xf.p, qa_b.p, M, kNa, kE);
            const int route_k = graph_project(q, wk.p, xh.p, sx.p, xf.p, kv_b.p, M, kNk, kE);
            qa_n.poison();
            kv_n.poison();
            dual_launch(q, wa.p, wk.p, xhp.p, qa_n.p, kv_n.p, M, 2);
            const Floats ya = qa_n.read(), yk = kv_n.read(), ba = qa_b.read(), bk = kv_b.read();
            const double ca = cosine(ya, ra, kNa, M), ck = cosine(yk, rk, kNk, M);
            const double cba = cosine(ba, ra, kNa, M), cbk = cosine(bk, rk, kNk, M);
            min_cos_qa = std::min(min_cos_qa, ca);
            min_cos_kv = std::min(min_cos_kv, ck);
            min_cos_base_qa = std::min(min_cos_base_qa, cba);
            min_cos_base_kv = std::min(min_cos_base_kv, cbk);
            std::printf("ACC_DUAL M=%3d pattern=%-7s cos_qa=%.9f cos_kv=%.9f base_cos_qa=%.9f base_cos_kv=%.9f "
                        "base_route=%s/%s pack_same=%d\n", M, kPatternName[p], ca, ck, cba, cbk, kRouteName[route_a],
                        kRouteName[route_k], int(pack_same));
            check(ca >= 0.99995 && ck >= 0.99995, "dual QKV cosine vs FP32 reference");
            count(finite_rows(ya, kNa, M) && finite_rows(yk, kNk, M), fin_ok, fin_total, "dual NaN/Inf");
            if (M < kMM)
                count(tail_clean(ya, kNa, M) && tail_clean(yk, kNk, M), tail_ok, tail_total, "dual wrote past row M - 1");
            if (p != Random && p != Wide && p != Outlier) continue;
            // Same arithmetic as V6 on each weight alone.
            qa_d.poison();
            kv_d.poison();
            v6::launch_dsv41_q5k_v6(q, wa.p, xhp.p, qa_d.p, nullptr, nullptr, M, kNa, kE, 1, kE, kNa);
            v6::launch_dsv41_q5k_v6(q, wk.p, xhp.p, kv_d.p, nullptr, nullptr, M, kNk, kE, 1, kE, kNk);
            const bool v6_same = same(qa_d.read(), ya) && same(kv_d.read(), yk);
            if (!v6_same) std::printf("IDENTITY_FAIL M=%d vs single V6\n", M);
            count(v6_same, id_ok, id_total, "dual == V6 on each weight alone");
            for (int wn : {1, 2, 4})
                for (bool c2 : {false, true}) {
                    qa_d.poison();
                    kv_d.poison();
                    qk::launch_dsv41_q5k_dual_qkv_v6(q, wa.p, wk.p, xhp.p, qa_d.p, kv_d.p, M, wn, c2);
                    const bool ok = same(qa_d.read(), ya) && same(kv_d.read(), yk);
                    if (!ok) std::printf("IDENTITY_FAIL M=%d WN=%d C%d\n", M, wn, c2 ? 2 : 1);
                    count(ok, id_ok, id_total, "dual WN / C1 / C2 bit identity");
                }
            bool det = true;
            for (int rep = 0; rep < 2; ++rep) {
                qa_d.poison();
                kv_d.poison();
                dual_launch(q, wa.p, wk.p, xhp.p, qa_d.p, kv_d.p, M, 4);
                det &= same(qa_d.read(), ya) && same(kv_d.read(), yk);
            }
            count(det, det_ok, det_total, "dual run-to-run determinism");
        }
    }

    // ---- wq_b + RoPE: memcmp == 0 vs V6 + rope_last64_inplace_f32 ----
    const int imax = std::numeric_limits<int32_t>::max();
    long wqb_bad_total = 0;
    for (Pattern p : {Random, Wide}) {
        const Floats x = inputs(p, ln, rng);
        q.memcpy(xlf.p, x.data(), ln * sizeof(float)).wait_and_throw();
        pf::launch_pack_f32_to_fp16_sum(q, xlf.p, xl.p, sxl.p, kMM, kL);
        for (int M : {256, 512, 257})
            for (int ratio : {0, 1, 2})
                for (int pos0 : {0, 127, 4096, 32000, imax - M}) {
                    if (M == 257 && pos0 != 127 && pos0 != imax - M) continue;
                    yb.poison();
                    yf.poison();
                    wqb_baseline(q, wb.p, xl.p, yb.p, pos0, M, ratio);
                    wqb_launch(q, wb.p, xl.p, yf.p, cs.p, pos0, M, ratio);
                    const Floats b = yb.read(), f = yf.read();
                    const bool ok = same(b, f);
                    if (!ok) {
                        long bad = 0;
                        int shown = 0;
                        for (size_t i = 0; i < b.size(); ++i)
                            if (std::memcmp(&b[i], &f[i], 4)) {
                                ++bad;
                                if (shown++ < 4)
                                    std::printf("WQB_MISMATCH M=%d ratio=%d pos0=%d row=%zu col=%zu base=%.9g fused=%.9g\n",
                                                M, ratio, pos0, i / kQb, i % kQb, b[i], f[i]);
                            }
                        wqb_bad_total += bad;
                        std::printf("WQB_0ULP_FAIL M=%d ratio=%d pos0=%d mismatches=%ld\n", M, ratio, pos0, bad);
                    }
                    count(ok, wqb_ok, wqb_total, "wq_b RoPE memcmp == 0 vs V6 + rope_last64_inplace_f32");
                    count(finite_rows(f, kQb, M), fin_ok, fin_total, "wq_b NaN/Inf");
                    if (M < kMM) count(tail_clean(f, kQb, M), tail_ok, tail_total, "wq_b wrote past row M - 1");
                    if (pos0 != 4096 || M == 257) continue;
                    // Non-trivial: rotated columns differ from plain V6, every other column equals it.
                    yb.poison();
                    v6::launch_dsv41_q5k_v6_c2(q, wb.p, xl.p, yb.p, nullptr, nullptr, M, kQb, kL, 1, kL, kQb);
                    const Floats plain = yb.read();
                    size_t rot = 0, rot_diff = 0, other_diff = 0;
                    for (size_t r = 0; r < size_t(M); ++r)
                        for (size_t c = 0; c < size_t(kQb); ++c) {
                            const size_t i = r * kQb + c;
                            const bool differ = std::memcmp(&plain[i], &f[i], 4) != 0;
                            if (c % qk::kHeadDim >= size_t(qk::kHeadDim - qk::kRopeDim)) {
                                ++rot;
                                rot_diff += differ;
                            } else {
                                other_diff += differ;
                            }
                        }
                    const double frac = double(rot_diff) / double(rot);
                    std::printf("WQB_NONTRIVIAL M=%d ratio=%d pos0=%d rotated_changed=%.4f unrotated_changed=%zu\n", M,
                                ratio, pos0, frac, other_diff);
                    count(frac > 0.9 && other_diff == 0, nt_ok, nt_total, "wq_b RoPE non-trivial and confined");
                }
    }
    {  // Determinism of the fused launch.
        bool det = true;
        yb.poison();
        wqb_launch(q, wb.p, xl.p, yb.p, cs.p, 4096, 512, 1);
        const Floats ref = yb.read();
        for (int rep = 0; rep < 2; ++rep) {
            yf.poison();
            wqb_launch(q, wb.p, xl.p, yf.p, cs.p, 4096, 512, 1);
            det &= same(yf.read(), ref);
        }
        count(det, det_ok, det_total, "wq_b RoPE run-to-run determinism");
    }
    std::printf("WQB_ROPE_0ULP %d/%d memcmp==0 mismatched_floats=%ld\n", wqb_ok, wqb_total, wqb_bad_total);

    // ---- Cold rotational benchmarks ----
    q.memcpy(xf.p, inputs(Random, xn, rng).data(), xn * sizeof(float)).wait_and_throw();
    q.memcpy(xlf.p, inputs(Random, ln, rng).data(), ln * sizeof(float)).wait_and_throw();
    pf::launch_pack_f32_to_fp16_sum(q, xlf.p, xl.p, sxl.p, kMM, kL);
    const size_t ab = raw_a.size(), kb = raw_k.size(), bb = raw_b.size();
    Buffer<uint8_t> sa(q, ab * kSlots), sk(q, kb * kSlots), sb(q, bb * kSlots);
    for (int i = 0; i < kSlots; ++i) {
        q.memcpy(sa.p + size_t(i) * ab, wa.p, ab);
        q.memcpy(sk.p + size_t(i) * kb, wk.p, kb);
        q.memcpy(sb.p + size_t(i) * bb, wb.p, bb);
    }
    q.wait_and_throw();
    auto A = [&](int i) { return sa.p + size_t(i) * ab; };
    auto Kv = [&](int i) { return sk.p + size_t(i) * kb; };
    auto B = [&](int i) { return sb.p + size_t(i) * bb; };
    constexpr int kPos = 4096, kRatio = 1;
    for (int M : {512, 256}) {
        // Sub-stage 1: pack + dual vs pack+sum + wq_a + wkv on the graph route.
        const int cfg = qk::cfg_dual_qkv(M);
        int ra = 0, rk = 0;
        auto base = [&](int i) {
            pf::launch_pack_f32_to_fp16_sum(q, xf.p, xh.p, sx.p, M, kE);
            ra = graph_project(q, A(i), xh.p, sx.p, xf.p, qa_b.p, M, kNa, kE);
            rk = graph_project(q, Kv(i), xh.p, sx.p, xf.p, kv_b.p, M, kNk, kE);
        };
        auto fused = [&](int wn) {
            return [&, wn](int i) {
                pack_f32_to_fp16(q, xf.p, xhp.p, size_t(M) * kE);
                dual_launch(q, A(i), Kv(i), xhp.p, qa_n.p, kv_n.p, M, wn);
            };
        };
        auto base_k = [&](int i) {
            graph_project(q, A(i), xh.p, sx.p, xf.p, qa_b.p, M, kNa, kE);
            graph_project(q, Kv(i), xh.p, sx.p, xf.p, kv_b.p, M, kNk, kE);
        };
        const double s0 = screen(q, base);
        std::printf("SCREEN_DUAL M=%3d base(pack+sum + wq_a %s + wkv %s) us=%9.3f\n", M, kRouteName[ra], kRouteName[rk],
                    s0);
        int best = 2;
        double best_us = 1e30;
        for (int wn : {1, 2, 4}) {
            const double t = screen(q, [&](int i) {
                pack_f32_to_fp16(q, xf.p, xhp.p, size_t(M) * kE);
                qk::launch_dsv41_q5k_dual_qkv_v6(q, A(i), Kv(i), xhp.p, qa_n.p, kv_n.p, M, wn, false);
            });
            std::printf("SCREEN_DUAL M=%3d WN=%d us=%9.3f vs_base=%7.4fx\n", M, wn, t, s0 / t);
            if (t < best_us) best_us = t, best = wn;
        }
        const int wn = cfg ? qk::cfg_wn(cfg) : best;
        std::printf("SCREEN_PICK_DUAL M=%3d WN=%d cfg=%d measured_WN=%d (C2 == C1: %d threads, one wave)\n", M, best,
                    cfg, wn, int(qk::dual_threads(M)));
        char label[64];
        std::snprintf(label, sizeof(label), "dual stage WN=%d%s", wn, cfg ? " (cfg)" : "");
        const double sp = abba(q, label, M, base, fused(wn));
        std::snprintf(label, sizeof(label), "dual kernel-only WN=%d", wn);
        const double spk = abba(q, label, M, base_k, [&](int i) {
            qk::launch_dsv41_q5k_dual_qkv_v6(q, A(i), Kv(i), xhp.p, qa_n.p, kv_n.p, M, wn, false);
        });
        std::printf("DUAL_QKV_SPEEDUP_M%d=%.4f KERNEL_ONLY=%.4f cfg=%d wn=%d base=pack+sum+%s+%s gate=%.2f %s\n", M,
                    sp, spk, cfg, wn, kRouteName[ra], kRouteName[rk], kDualGate,
                    sp >= kDualGate ? "HIT" : "MISS");

        // Sub-stage 2: table + fused wq_b vs V6(wq_b) + rope_last64_inplace_f32.
        const int cw = qk::cfg_wqb_rope(M);
        auto wbase = [&](int i) { wqb_baseline(q, B(i), xl.p, yb.p, kPos, M, kRatio); };
        auto wnew = [&](int i) { wqb_launch(q, B(i), xl.p, yf.p, cs.p, kPos, M, kRatio); };
        qk::launch_dsv41_rope_cs_table(q, cs.p, kPos, M, kRatio);
        auto wreuse = [&](int i) { qk::launch_dsv41_q5k_wqb_rope_v6(q, B(i), xl.p, yf.p, cs.p, M); };
        const double t_rope = screen(q, [&](int) {
            dsv41_attn::rope_last64_inplace_f32(q, yb.p, kPos, nullptr, M, qk::kHeads, qk::kHeadDim, kRatio, true, true);
        });
        Buffer<float> cs2(q, qk::rope_cs_floats(M));
        const double t_table = screen(q, [&](int) { qk::launch_dsv41_rope_cs_table(q, cs2.p, kPos, M, kRatio); });
        std::printf("SCREEN_WQB M=%3d rope_last64_us=%8.3f cs_table_us=%8.3f\n", M, t_rope, t_table);
        std::snprintf(label, sizeof(label), "wq_b table+fused%s", cw ? " (cfg)" : "");
        const double spw = abba(q, label, M, wbase, wnew);
        const double spr = abba(q, "wq_b fused, table reused", M, wbase, wreuse);
        std::printf("WQB_ROPE_SPEEDUP_M%d=%.4f CS_REUSE=%.4f cfg=%d gate=%.2f %s\n", M, spw, spr, cw, kWqbGate,
                    spw >= kWqbGate ? "HIT" : "MISS");
    }
    std::printf("MIN_COS_DUAL=%.9f MIN_COS_QA=%.9f MIN_COS_KV=%.9f BASE_MIN_COS_QA=%.9f BASE_MIN_COS_KV=%.9f "
                "(gate >= 0.99995)\n", std::min(min_cos_qa, min_cos_kv), min_cos_qa, min_cos_kv, min_cos_base_qa,
                min_cos_base_kv);
    std::printf("DUAL_IDENTITY %d/%d WQB_0ULP %d/%d TAIL %d/%d DETERMINISM %d/%d NEGATIVE %d/%d FINITE %d/%d "
                "NONTRIVIAL %d/%d\n", id_ok, id_total, wqb_ok, wqb_total, tail_ok, tail_total, det_ok, det_total, neg_ok,
                neg_total, fin_ok, fin_total, nt_ok, nt_total);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        cpu_tests();
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
#if defined(TEST_GPU_MODE) && !defined(B70_XE_LPG)
            gpu_tests();
#else
            throw std::runtime_error("GPU support required");
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-21P Track A FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
