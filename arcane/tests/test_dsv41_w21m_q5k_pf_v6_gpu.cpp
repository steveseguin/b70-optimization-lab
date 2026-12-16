// Wave-21M Track A (Z161): Balanced Q5_K V6 prefill gate, physical Card 4 only.
// CPU: C1 work-group rule and V6 I/O validation.
// GPU (--gpu, ONEAPI_DEVICE_SELECTOR=level_zero:4): cosine vs an FP32 reference (raw GGUF Q5_K
// dequant x FP32 X, double accumulation) over input patterns, for the shipped V2-V5 dispatch (all
// flags on, as deepseek41_graph.hpp) and for V6; V6 run-to-run memcmp determinism; wo_a FP16/sum
// consistency; M-tail no-overrun; cold 40-slot rotational 4-arm ABBA (A B B A) per shape at M=512/256.
#define B70_DSV41_Q5K_PREFILL_LIGHT 1
#include "deepseek41_prefill_fast.hpp"
#include "xe2_dsv41_q5k_prefill_v6.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace v6 = b70::dsv41_q5k_v6;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

void cpu_tests() {
    check(v6::c1_wn(32768, 512, 1) == 8 && v6::c1_wn(32768, 256, 1) == 8, "wq_b WN");
    check(v6::c1_wn(5120, 512, 1) == 8 && v6::c1_wn(5120, 256, 1) == 4, "wo_b / sh_down WN");
    check(v6::c1_wn(1024, 512, 8) == 8 && v6::c1_wn(1024, 256, 8) == 8, "wo_a WN");
    check(v6::c1_wn(1280, 512, 1) == 2 && v6::c1_wn(1280, 256, 1) == 1, "wq_a WN");
    check(v6::c1_wn(512, 512, 1) == 1 && v6::c1_wn(512, 256, 1) == 1, "wkv WN");
    check(v6::c1_wn(640, 512, 1) == 1, "wkv 640 WN");
    check(v6::c1_wn(48, 512, 1) == 0 && v6::c1_wn(0, 512, 1) == 0 && v6::c1_wn(512, 0, 1) == 0, "WN reject");
    check(v6::c2_rows_per_launch(5120, 512, 1) == 256 && v6::c2_rows_per_launch(5120, 448, 1) == 256, "C2 N=5120 split");
    check(v6::c2_rows_per_launch(5120, 256, 1) == 0 && v6::c2_rows_per_launch(5120, 257, 1) == 0, "C2 one wave");
    check(v6::c2_rows_per_launch(32768, 512, 1) == 0 && v6::c2_rows_per_launch(1024, 512, 8) == 0 &&
          v6::c2_rows_per_launch(1280, 512, 1) == 0 && v6::c2_rows_per_launch(512, 512, 1) == 0, "C2 no split");
    for (int m : {256, 512}) {
        check(v6::q5k_v6_cfg(1024, 4096, 8, m) == 2 && v6::q5k_v6_cfg(5120, 8192, 1, m) == 2 &&
              v6::q5k_v6_cfg(32768, 1280, 1, m) == 2 && v6::q5k_v6_cfg(5120, 2304, 1, m) == 2, "V6 table big shapes");
        check(v6::q5k_v6_cfg(1024, 4096, 1, m) == 0 && v6::q5k_v6_cfg(5120, 4096, 1, m) == 0 &&
              v6::q5k_v6_cfg(640, 5120, 1, m) == 0 && v6::q5k_v6_cfg(5120, 1536, 1, m) == 0, "V6 table rejects");
    }
    check(v6::q5k_v6_cfg(512, 5120, 1, 512) == 2 && v6::q5k_v6_cfg(512, 5120, 1, 256) == 0, "V6 table wkv");
    check(v6::q5k_v6_cfg(1280, 5120, 1, 256) == 2 && v6::q5k_v6_cfg(1280, 5120, 1, 512) == 0, "V6 table wq_a");
    for (int m : {1, 8, 128, 255, 257, 384, 511})
        check(v6::q5k_v6_cfg(5120, 8192, 1, m) == 0 && v6::q5k_v6_cfg(1024, 4096, 8, m) == 0, "V6 table exact M");
    auto P = [](uintptr_t a) { return reinterpret_cast<void*>(a); };
    const uintptr_t w = 0x10000000, x = 0x40000000, y = 0x50000000, s = 0x60000000;
    check(v6::valid_v6_io(P(w), P(x), P(y), nullptr, nullptr, 512, 5120, 8192, 1, 8192, 5120), "valid dense");
    check(v6::valid_v6_io(P(w), P(x), nullptr, P(y), P(s), 512, 1024, 4096, 8, 32768, 8192), "valid grouped");
    check(!v6::valid_v6_io(P(w + 16), P(x), P(y), nullptr, nullptr, 512, 5120, 8192, 1, 8192, 5120), "W align");
    check(!v6::valid_v6_io(P(w), P(x), P(y), nullptr, nullptr, 0, 5120, 8192, 1, 8192, 5120), "M = 0");
    check(!v6::valid_v6_io(P(w), P(x), P(y), nullptr, nullptr, 512, 5136, 8192, 1, 8192, 5136), "N % 32");
    check(!v6::valid_v6_io(P(w), P(x), P(y), nullptr, nullptr, 512, 5120, 8064, 1, 8064, 5120), "K % 256");
    check(!v6::valid_v6_io(P(w), P(x), P(y), nullptr, nullptr, 512, 5120, 8192, 2, 16384, 10240), "G");
    check(!v6::valid_v6_io(P(w), P(x), P(y), nullptr, nullptr, 512, 5120, 8192, 1, 4096, 5120), "x pitch");
    check(!v6::valid_v6_io(P(w), P(x), nullptr, nullptr, nullptr, 512, 5120, 8192, 1, 8192, 5120), "no output");
    check(!v6::valid_v6_io(P(w), P(x), nullptr, P(y), nullptr, 512, 1024, 4096, 8, 32768, 8192), "YH w/o YS");
    check(!v6::valid_v6_io(P(w), P(x), P(x), nullptr, nullptr, 512, 5120, 8192, 1, 8192, 5120), "Y overlaps X");
    check(!v6::valid_v6_io(P(w), P(x), nullptr, P(y), P(y + 64), 512, 1024, 4096, 8, 32768, 8192), "YS overlaps YH");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#if defined(TEST_GPU_MODE) && !defined(B70_XE_LPG)
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Clock = std::chrono::steady_clock;
constexpr int kMM = 512;
constexpr int kSlots = 40;  // one weight copy per layer: every timed launch reads cold weights
constexpr int kRounds = 7;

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

// Sampled output rows (covers M = 256 / 257 boundaries and the 128-row work-group edges).
const std::vector<int> kRows{0, 1, 2, 3, 4, 5, 6, 7, 100, 127, 128, 200, 255, 256, 300, 383, 384, 450, 505, 511};

// out[ri * G*N + g*N + n] = sum_k W_g[n][k] * x[row][g*K + k] in double.
void reference(const Floats& wf, const Floats& x, int N, int K, int G, int x_pitch, std::vector<double>& out) {
    const int cols = G * N;
    out.assign(kRows.size() * size_t(cols), 0.0);
    const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t)
        pool.emplace_back([&, t] {
            for (int c = int(t); c < cols; c += int(nt)) {
                const int g = c / N;
                const float* w = wf.data() + size_t(c) * K;
                for (size_t ri = 0; ri < kRows.size(); ++ri) {
                    const float* xr = x.data() + size_t(kRows[ri]) * x_pitch + size_t(g) * K;
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += double(w[k]) * double(xr[k]);
                    out[ri * size_t(cols) + size_t(c)] = s;
                }
            }
        });
    for (auto& th : pool) th.join();
}

struct Cos {
    double cos = 1.0, rel_max = 0.0;
};
// Cosine and max |a - ref| / max |ref| over the sampled rows below M.
Cos compare(const Floats& y, const std::vector<double>& ref, int M, int cols, int y_pitch) {
    double dot = 0, na = 0, nb = 0, emax = 0, rmax = 0;
    for (size_t ri = 0; ri < kRows.size(); ++ri) {
        if (kRows[ri] >= M) continue;
        for (int c = 0; c < cols; ++c) {
            const double a = y[size_t(kRows[ri]) * y_pitch + c], b = ref[ri * size_t(cols) + c];
            dot += a * b;
            na += a * a;
            nb += b * b;
            emax = std::max(emax, std::abs(a - b));
            rmax = std::max(rmax, std::abs(b));
        }
    }
    Cos r;
    r.cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : (na == nb ? 1.0 : 0.0);
    r.rel_max = rmax > 0 ? emax / rmax : emax;
    if (!std::isfinite(r.cos)) r.cos = 0.0;
    return r;
}

// Same-run cosine between two GPU outputs over all rows below M.
double cos_full(const Floats& a, const Floats& b, int M, int cols, int y_pitch) {
    double dot = 0, na = 0, nb = 0;
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < cols; ++c) {
            const double x = a[size_t(m) * y_pitch + c], y = b[size_t(m) * y_pitch + c];
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
    const double r = dot / std::sqrt(na * nb);
    return std::isfinite(r) ? r : 0.0;
}

struct Shape {
    const char* label;
    int N, K, G;
    bool gate;  // a 1214 graph shape (false: brief-listed shape not present in deepseek41_graph.hpp)
};
constexpr Shape kShapes[] = {
    {"wo_a", 1024, 4096, 8, true},     {"wo_b", 5120, 8192, 1, true},   {"wq_b", 32768, 1280, 1, true},
    {"sh_down", 5120, 2304, 1, true},  {"wkv", 512, 5120, 1, true},     {"wq_a", 1280, 5120, 1, true},
    {"wkv640", 640, 5120, 1, false},   {"sh_down1536", 5120, 1536, 1, false},
};
constexpr int kNumShapes = int(sizeof(kShapes) / sizeof(kShapes[0]));

struct Timing {
    double base = 0, c1 = 0, sp1 = 0, sp2 = 0;  // sp2 = C2 speedup (== sp1 where C2 launches exactly as C1)
    bool ok = false;
};
std::array<std::array<Timing, 2>, kNumShapes> timings{};  // [shape][M == 512 ? 0 : 1]
double min_cos_v6 = 1.0, min_cos_base = 1.0;
int det_ok = 0, det_total = 0, tail_ok = 0, tail_total = 0, cat_ok = 0, cat_total = 0, c2_ok = 0, c2_total = 0;
int table_ok = 0, table_total = 0;

struct Runner {
    sycl::queue& q;
    const Shape& s;
    int x_pitch, y_pitch;
    size_t wbytes;

    // Shipped dispatch exactly as deepseek41_graph.hpp calls it (v2..v5 on). Grouped wo_a writes
    // cat FP16 + sums (FP32 too when y != null). Returns false when the fast path rejects the shape.
    bool base(const uint8_t* w, const hf* xh, const float* sx, float* y, hf* yh, float* ys, int M) const {
        if (s.G == 8)
            return pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, w, xh, sx, y, yh, ys, M, true, true, true, true);
        return pf::try_launch_dsv41_q5k_prefill_fp16(q, w, xh, sx, y, M, s.N, s.K, true, true, true, true);
    }
    void cand(const uint8_t* w, const hf* xh, float* y, hf* yh, float* ys, int M) const {
        v6::launch_dsv41_q5k_v6(q, w, xh, y, s.G == 8 ? yh : nullptr, s.G == 8 ? ys : nullptr, M, s.N, s.K, s.G,
                                x_pitch, y_pitch);
    }
    void cand2(const uint8_t* w, const hf* xh, float* y, hf* yh, float* ys, int M) const {
        v6::launch_dsv41_q5k_v6_c2(q, w, xh, y, s.G == 8 ? yh : nullptr, s.G == 8 ? ys : nullptr, M, s.N, s.K,
                                   s.G, x_pitch, y_pitch);
    }
};

void run_shape(sycl::queue& q, int si, std::mt19937& rng) {
    const Shape& s = kShapes[si];
    const int x_pitch = s.G * s.K, y_pitch = s.G * s.N, cols = s.G * s.N;
    const size_t row_bytes = size_t(s.K / 256) * 176u;
    const size_t wbytes = size_t(s.G) * size_t(s.N) * row_bytes;
    std::printf("SHAPE_BEGIN %s N=%d K=%d G=%d gate=%d WN512=%d WN256=%d\n", s.label, s.N, s.K, s.G, int(s.gate),
                v6::c1_wn(s.N, 512, s.G), v6::c1_wn(s.N, 256, s.G));
    const Bytes raw = weights(s.G * s.N, s.K, rng, 4, 8);
    Floats wf(size_t(s.G) * s.N * s.K);
    for (int r = 0; r < s.G * s.N; ++r)
        dequant_row(GGML_Q5_K, raw.data() + size_t(r) * row_bytes, wf.data() + size_t(r) * s.K, s.K);
    Buffer<uint8_t> w(q, raw);
    for (int g = 0; g < s.G; ++g)
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p + size_t(g) * s.N * row_bytes, s.N, s.K),
              "repack");
    Runner run{q, s, x_pitch, y_pitch, wbytes};
    const size_t xn = size_t(kMM) * x_pitch, yn = size_t(kMM) * y_pitch, sn = size_t(kMM) * (y_pitch / 32);
    Buffer<float> xf(q, xn), sx(q, xn / 32), yb(q, yn), yc(q, yn), yd(q, yn), ysb(q, sn), ysc(q, sn), ysd(q, sn);
    Buffer<hf> xh(q, xn), yhb(q, yn), yhc(q, yn), yhd(q, yn);
    std::vector<double> ref;

    for (int p = 0; p < kPatterns; ++p) {
        const Floats x = inputs(Pattern(p), xn, rng);
        q.memcpy(xf.p, x.data(), xn * sizeof(float)).wait_and_throw();
        pf::launch_pack_f32_to_fp16_sum(q, xf.p, xh.p, sx.p, kMM, x_pitch);
        reference(wf, x, s.N, s.K, s.G, x_pitch, ref);
        for (int M : {512, 256, 257}) {
            yb.poison();
            const bool base_ok = run.base(w.p, xh.p, sx.p, yb.p, yhb.p, ysb.p, M);
            yc.poison();
            yhc.poison();
            ysc.poison();
            run.cand(w.p, xh.p, yc.p, yhc.p, ysc.p, M);
            const Floats fc = yc.read(yn);
            const Cos cv = compare(fc, ref, M, cols, y_pitch);
            Cos cb;
            double cvb = 0.0;
            if (base_ok) {
                const Floats fb = yb.read(yn);
                cb = compare(fb, ref, M, cols, y_pitch);
                cvb = cos_full(fc, fb, M, cols, y_pitch);
                min_cos_base = std::min(min_cos_base, cb.cos);
            }
            min_cos_v6 = std::min(min_cos_v6, cv.cos);
            char cbs[32] = "n/a";
            if (base_ok) std::snprintf(cbs, sizeof(cbs), "%.9f", cb.cos);
            std::printf("ACC %-11s M=%3d pattern=%-7s cos_v6=%.9f rel_v6=%.3e cos_base=%s rel_base=%.3e "
                        "cos_v6_vs_base=%.9f\n",
                        s.label, M, kPatternName[p], cv.cos, cv.rel_max, cbs, cb.rel_max, cvb);
            check(cv.cos >= 0.99999, "V6 cosine vs FP32 reference");
            // No write past row M - 1 (rows were poisoned with 0xff).
            if (M < kMM) {
                bool ok = true;
                const auto* tail = reinterpret_cast<const uint32_t*>(fc.data() + size_t(M) * y_pitch);
                for (size_t i = 0; i < size_t(kMM - M) * y_pitch; ++i) ok &= tail[i] == 0xffffffffu;
                if (s.G == 8) {
                    const auto h = yhc.read(yn);
                    const auto sv = ysc.read(sn);
                    const auto* ht = reinterpret_cast<const uint16_t*>(h.data() + size_t(M) * y_pitch);
                    for (size_t i = 0; i < size_t(kMM - M) * y_pitch; ++i) ok &= ht[i] == 0xffffu;
                    const auto* st = reinterpret_cast<const uint32_t*>(sv.data() + size_t(M) * (y_pitch / 32));
                    for (size_t i = 0; i < size_t(kMM - M) * (y_pitch / 32); ++i) ok &= st[i] == 0xffffffffu;
                }
                ++tail_total;
                tail_ok += ok;
                check(ok, "V6 wrote past row M - 1");
            }
            // wo_a: FP16 cat == hf(clamp(Y)) and per-32 sums == V5 NT2 tree of Y, bit for bit.
            if (s.G == 8) {
                const auto h = yhc.read(yn);
                const auto sv = ysc.read(sn);
                bool ok = true;
                int bad_s = 0, bad_h = 0;
                for (int m = 0; m < M; ++m)
                    for (int j = 0; j < y_pitch / 32; ++j) {
                        const float* r = fc.data() + size_t(m) * y_pitch + size_t(j) * 32;
                        float v[16];
                        for (int i = 0; i < 16; ++i) v[i] = r[i] + r[i + 16];
                        for (int n = 8; n >= 1; n /= 2)
                            for (int i = 0; i < n; ++i) v[i] = v[2 * i] + v[2 * i + 1];
                        const float got = sv[size_t(m) * (y_pitch / 32) + j];
                        if (std::memcmp(&v[0], &got, 4) != 0) {
                            if (bad_s++ < 4)
                                std::printf("CAT_SUM_MISMATCH m=%d blk=%d host=%.9g dev=%.9g\n", m, j, v[0], got);
                            ok = false;
                        }
                        for (int i = 0; i < 32; ++i) {
                            // Correctly rounded RTE (host sycl::half truncates some FP16 subnormals).
                            const _Float16 e = _Float16(std::min(std::max(r[i], -65504.0f), 65504.0f));
                            const hf d = h[size_t(m) * y_pitch + j * 32 + i];
                            if (std::memcmp(&e, &d, 2) != 0) {
                                if (bad_h++ < 4)
                                    std::printf("CAT_HF_MISMATCH m=%d col=%d y=%.9g host=%.9g dev=%.9g\n", m,
                                                j * 32 + i, r[i], float(e), float(d));
                                ok = false;
                            }
                        }
                    }
                if (!ok) std::printf("CAT_MISMATCH_COUNTS sums=%d hf=%d\n", bad_s, bad_h);
                ++cat_total;
                cat_ok += ok;
                check(ok, "V6 wo_a FP16 cat / per-32 sums consistency");
            }
            if (p == Random) {
                bool ok = true;
                for (int rep = 0; rep < 2; ++rep) {
                    yd.poison();
                    yhd.poison();
                    ysd.poison();
                    run.cand(w.p, xh.p, yd.p, yhd.p, ysd.p, M);
                    ok &= same(yd.read(yn), fc);
                    if (s.G == 8) ok &= same(yhd.read(yn), yhc.read(yn)) && same(ysd.read(sn), ysc.read(sn));
                }
                ++det_total;
                det_ok += ok;
                std::printf("DETERMINISM %-11s M=%3d repeats=3 memcmp==0 %s\n", s.label, M, ok ? "yes" : "NO");
                check(ok, "V6 run-to-run determinism");
                yd.poison();
                yhd.poison();
                ysd.poison();
                run.cand2(w.p, xh.p, yd.p, yhd.p, ysd.p, M);
                bool c2 = same(yd.read(yn), fc);
                if (s.G == 8) c2 = c2 && same(yhd.read(yn), yhc.read(yn)) && same(ysd.read(sn), ysc.read(sn));
                ++c2_total;
                c2_ok += c2;
                std::printf("C2_IDENTITY %-11s M=%3d rows_per_launch=%d memcmp(C2, C1)==0 %s\n", s.label, M,
                            v6::c2_rows_per_launch(s.N, M, s.G), c2 ? "yes" : "NO");
                check(c2, "C2 bit-identical to C1");
            }
        }
    }

    // Cold rotational ABBA: kSlots weight copies (one per layer), shared warm X, graph-shaped outputs
    // (dense FP32 Y; wo_a FP16 cat + sums with a null FP32 cat, as when wo_b is Q5_K).
    q.memcpy(xf.p, inputs(Random, xn, rng).data(), xn * sizeof(float)).wait_and_throw();
    pf::launch_pack_f32_to_fp16_sum(q, xf.p, xh.p, sx.p, kMM, x_pitch);
    Buffer<uint8_t> slots(q, wbytes * kSlots);
    for (int i = 0; i < kSlots; ++i) q.memcpy(slots.p + size_t(i) * wbytes, w.p, wbytes);
    q.wait_and_throw();
    float* yout = s.G == 8 ? nullptr : yb.p;
    for (int mi = 0; mi < 2; ++mi) {
        const int M = mi == 0 ? 512 : 256;
        if (!run.base(slots.p, xh.p, sx.p, yout, yhb.p, ysb.p, M)) {
            std::printf("ABBA %-11s M=%3d SKIPPED baseline fast path rejects this shape (graph uses the generic "
                        "dense path)\n", s.label, M);
            continue;
        }
        auto block = [&](int arm) {
            q.wait_and_throw();
            const auto t0 = Clock::now();
            for (int i = 0; i < kSlots; ++i) {
                const uint8_t* wp = slots.p + size_t(i) * wbytes;
                if (arm == 0) run.base(wp, xh.p, sx.p, yout, yhb.p, ysb.p, M);
                else if (arm == 1) run.cand(wp, xh.p, yout, yhb.p, ysb.p, M);
                else run.cand2(wp, xh.p, yout, yhb.p, ysb.p, M);
            }
            q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kSlots;
        };
        auto abba = [&](int arm, double& au, double& bu) {
            block(0);
            block(arm);
            std::array<double, kRounds> ta{}, tb{};
            for (int r = 0; r < kRounds; ++r) {
                const double a1 = block(0), b1 = block(arm), b2 = block(arm), a2 = block(0);
                ta[size_t(r)] = (a1 + a2) / 2;
                tb[size_t(r)] = (b1 + b2) / 2;
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            au = ta[kRounds / 2];
            bu = tb[kRounds / 2];
            const double tf = 2.0 * M * double(s.N) * s.K * s.G * 1e-6;
            std::printf("ABBA %-11s M=%3d C%d WN=%d rows_per_launch=%d base_us=%10.3f v6_us=%10.3f speedup=%7.4fx "
                        "TFLOPS base=%6.1f v6=%6.1f spread_base=%.3f spread_v6=%.3f\n",
                        s.label, M, arm, v6::c1_wn(s.N, arm == 2 ? v6::c2_rows_per_launch(s.N, M, s.G) : M, s.G),
                        arm == 2 ? v6::c2_rows_per_launch(s.N, M, s.G) : M, au, bu, au / bu, tf / au, tf / bu,
                        ta[kRounds - 1] / ta[0], tb[kRounds - 1] / tb[0]);
        };
        Timing& t = timings[size_t(si)][size_t(mi)];
        double b1 = 0, c1 = 0;
        abba(1, b1, c1);
        t = {b1, c1, b1 / c1, b1 / c1, true};
        if (v6::c2_rows_per_launch(s.N, M, s.G)) {
            double b2 = 0, c2 = 0;
            abba(2, b2, c2);
            t.sp2 = b2 / c2;
        } else {
            std::printf("ABBA %-11s M=%3d C2 launches exactly as C1 (single launch): speedup=%7.4fx\n", s.label, M,
                        t.sp1);
        }
    }
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    const auto dev = q.get_device();
    std::printf("device=%s ONEAPI_DEVICE_SELECTOR=%s l2=%zu slm=%zu cus=%u max_wg=%zu\n",
                dev.get_info<sycl::info::device::name>().c_str(), selector ? selector : "(unset)",
                size_t(dev.get_info<sycl::info::device::global_mem_cache_size>()),
                size_t(dev.get_info<sycl::info::device::local_mem_size>()),
                unsigned(dev.get_info<sycl::info::device::max_compute_units>()),
                size_t(dev.get_info<sycl::info::device::max_work_group_size>()));
    check(selector && std::string(selector) == "level_zero:4", "physical Card 4 required");
    std::mt19937 rng(0x21a6);
    const char* only = std::getenv("V6_ONLY_SHAPE");
    for (int si = 0; si < kNumShapes; ++si)
        if (!only || std::string(only) == kShapes[si].label) run_shape(q, si, rng);

    for (int mi = 0; mi < 2; ++mi) {
        const int M = mi == 0 ? 512 : 256;
        double base = 0, all1 = 0, all2 = 0, disp = 0, lbase = 0, l1 = 0, l2 = 0;
        int enabled = 0, losses = 0, measured = 0;
        for (int si = 0; si < kNumShapes; ++si) {
            const Timing& t = timings[size_t(si)][size_t(mi)];
            if (!t.ok) continue;
            const int pick = t.sp2 > t.sp1 ? 2 : 1;
            const double sp = pick == 2 ? t.sp2 : t.sp1;
            const bool en = sp >= 1.08;
            std::printf("DISPATCH %-11s M=%3d C1=%7.4fx C2=%7.4fx pick=C%d enable=%d gate_shape=%d\n",
                        kShapes[si].label, M, t.sp1, t.sp2, en ? pick : 0, int(en), int(kShapes[si].gate));
            // The shipped table must enable only buckets that clear 1.08x for C2 in this run.
            const int cfg = v6::q5k_v6_cfg(kShapes[si].N, kShapes[si].K, kShapes[si].G, M);
            if (cfg) {
                const bool ok = t.sp2 >= 1.08;
                ++table_total;
                table_ok += ok;
                std::printf("TABLE_CHECK %-11s M=%3d cfg=%d measured_C2=%7.4fx %s\n", kShapes[si].label, M, cfg,
                            t.sp2, ok ? "PASS" : "FAIL");
            }
            if (kShapes[si].gate) {
                ++measured;
                base += t.base;
                all1 += t.base / t.sp1;
                all2 += t.base / t.sp2;
                disp += en ? t.base / sp : t.base;
                enabled += en;
                losses += t.sp2 < 1.0;
            } else {
                lbase += t.base;
                l1 += t.base / t.sp1;
                l2 += t.base / t.sp2;
            }
        }
        if (!measured) continue;
        std::printf("AGGREGATE M=%3d graph_shapes=%d base_us=%10.3f all_C1=%7.4fx all_C2=%7.4fx "
                    "dispatch=%7.4fx enabled=%d all_C2_losses=%d\n",
                    M, measured, base, base / all1, base / all2, base / disp, enabled, losses);
        if (l1 > 0) std::printf("AGGREGATE_LISTED M=%3d all_C1=%7.4fx all_C2=%7.4fx\n", M, lbase / l1, lbase / l2);
    }
    std::printf("MIN_COS_V6=%.9f MIN_COS_BASE=%.9f (gate >= 0.99999)\n", min_cos_v6, min_cos_base);
    std::printf("DETERMINISM %d/%d TAIL %d/%d CAT_CONSISTENT %d/%d C2_IDENTITY %d/%d\n", det_ok, det_total, tail_ok,
                tail_total, cat_ok, cat_total, c2_ok, c2_total);
    std::printf("TABLE_CHECK %d/%d buckets of q5k_v6_cfg >= 1.08x\n", table_ok, table_total);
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
        std::fprintf(stderr, "Wave-21M Track A FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
