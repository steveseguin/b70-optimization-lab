// Wave-20M Track B. Q5_K WG_K=1 prefill on a shared (FP16 X, FP32 sx) prepack.
// The FP32 oracle reads raw GGUF rows, independent of XMX repacking.
#include "deepseek41_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {
using namespace b70;
using namespace b70::dsv41_fast;
namespace pf = b70::dsv41_prefill_fast;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

[[maybe_unused]] Bytes weights(int N, int K, std::mt19937& rng) {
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

void cpu_tests() {
    // Host sum mirror: the explicit pairwise tree.
    std::mt19937 rng(0x20d);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (int t = 0; t < 1000; ++t) {
        float x[32];
        for (float& v : x) v = dist(rng) * std::ldexp(1.0f, int(rng() % 40) - 20);
        float s16[16], s8[8], s4[4], s2[2];
        for (int i = 0; i < 16; ++i) s16[i] = x[i] + x[i + 16];
        for (int i = 0; i < 8; ++i) s8[i] = s16[2 * i] + s16[2 * i + 1];
        for (int i = 0; i < 4; ++i) s4[i] = s8[2 * i] + s8[2 * i + 1];
        for (int i = 0; i < 2; ++i) s2[i] = s4[2 * i] + s4[2 * i + 1];
        const float ref = s2[0] + s2[1], got = pf::host_block_sum32(x);
        check(std::memcmp(&ref, &got, 4) == 0, "host sum tree");
    }
    {
        float big[32];
        std::fill(big, big + 32, 3.0e38f);
        check(std::isinf(pf::host_block_sum32(big)), "FP32 overflow propagates (unclamped sums)");
    }
    // Pack guards (synthetic addresses, never dereferenced).
    const auto A = [](uintptr_t v) { return reinterpret_cast<const void*>(v); };
    const int M = 17, K = 2304;
    const size_t fb = size_t(M) * K * 4, hb = size_t(M) * K * 2, sb = size_t(M) * K / 32 * 4;
    const uintptr_t s0 = 0x10000000, h0 = s0 + fb, x0 = h0 + hb, u0 = (x0 + sb + 63) & ~uintptr_t(63);
    auto pack = [&](uintptr_t s, uintptr_t h, uintptr_t x, int m = 17, int k = 2304, uintptr_t u = 0) {
        return pf::valid_pack_f16_sum(A(s), A(u), A(h), A(x), m, k);
    };
    check(pack(s0, h0, x0), "adjacent pack buffers");
    check(pack(s0, h0, x0, M, K, u0), "adjacent SwiGLU buffers");
    check(!pack(0, h0, x0) && !pack(s0, 0, x0) && !pack(s0, h0, 0), "null pack buffer");
    check(!pack(s0 + 4, h0 + 64, x0 + 64) && !pack(s0, h0 + 2, x0) && !pack(s0, h0, x0 + 4), "pack alignment");
    check(!pack(s0, h0 - 64, x0) && !pack(s0, h0, x0 - 64) && !pack(s0, s0, x0), "pack overlap");
    check(!pack(s0, h0, x0, M, K, h0) && !pack(s0, h0, x0, M, K, x0 - 64), "SwiGLU up overlap");
    check(!pack(s0, h0, x0, 0) && !pack(s0, h0, x0, -1) && !pack(s0, h0, x0, M, 16) &&
          !pack(s0, h0, x0, M, 48) && !pack(s0, h0, x0, M, 0), "pack shape");
    check(!pack(s0, h0, x0, 1 << 30, 1 << 30), "pack size overflow");
    check(!pack(UINTPTR_MAX - 63, h0, x0), "pack wrap");
    // Prefill gate.
    const auto W = A(0x40000000);
    using pf::can_dsv41_q5k_prefill_fp16;
    for (auto [n, k] : {std::pair{1280, 5120}, {32768, 1280}, {512, 5120}, {1024, 4096}, {5120, 8192},
                        {2304, 5120}, {5120, 2304}})
        check(can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, 512, n, k) == pf::q5k_wins(n, k, 512), "1214 shape gate");
    // Measured gate (Card 5): M >= 64 and (N >= 2048 or N*M >= 1280*128); grouped wo_a from M = 16.
    check(!pf::q5k_wins(32768, 1280, 63) && pf::q5k_wins(32768, 1280, 64), "wq_b from M=64");
    check(pf::q5k_wins(2304, 5120, 64) && pf::q5k_wins(5120, 2304, 64) && pf::q5k_wins(5120, 8192, 64),
          "N >= 2048 from M=64");
    check(!pf::q5k_wins(1280, 5120, 64) && pf::q5k_wins(1280, 5120, 128), "wq_a from M=128");
    check(!pf::q5k_wins(512, 5120, 256) && pf::q5k_wins(512, 5120, 512), "wkv only at M=512");
    check(!pf::q5k_wins(1024, 4096, 15, true) && pf::q5k_wins(1024, 4096, 16, true), "grouped wo_a from M=16");
    check(pf::q5k_rows_per_thread(1280, 128) == 1 && pf::q5k_rows_per_thread(2304, 64) == 1 &&
          pf::q5k_rows_per_thread(1280, 256) == 2 && pf::q5k_rows_per_thread(32768, 64) == 2 &&
          pf::q5k_rows_per_thread(5120, 64) == 2, "rows per thread");
    check(pf::q5k_shape_ok(GGML_Q5_K, W, 16, 1280, 5120) && !can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, 16, 1280, 5120),
          "structural vs speed gate");
    check(!can_dsv41_q5k_prefill_fp16(GGML_Q6_K, W, 256, 5120, 2304) &&
          !can_dsv41_q5k_prefill_fp16(GGML_Q4_K, W, 256, 5120, 2304) &&
          !can_dsv41_q5k_prefill_fp16(GGML_Q8_0, W, 256, 5120, 2304), "Q5_K only");
    check(!can_dsv41_q5k_prefill_fp16(GGML_Q5_K, nullptr, 256, 5120, 2304) &&
          !can_dsv41_q5k_prefill_fp16(GGML_Q5_K, A(0x40000010), 256, 5120, 2304), "weight pointer");
    check(!can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, 15, 5120, 2304) &&
          !can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, 0, 5120, 2304) &&
          !can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, -16, 5120, 2304), "short M");
    for (int n : {-16, 0, 8, 24, 5128})
        check(!can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, 256, n, 2304), "bad N");
    for (int k : {-256, 0, 256, 288, 2320, (1 << 23) + 256})
        check(!can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, 256, 5120, k), "bad K");
    check(!can_dsv41_q5k_prefill_fp16(GGML_Q5_K, A(UINTPTR_MAX - 4095), 256, 5120, 2304), "weight wrap");
    {
        VerifyScope verify;
        check(!can_dsv41_q5k_prefill_fp16(GGML_Q5_K, W, 256, 5120, 2304), "verify rejects");
    }
    // Projection I/O guards.
    const int N = 5120, Kp = 2304, Mp = 33;
    const size_t wb = size_t(N / 16) * (Kp / 256) * pf::kQ5KTileBytes;
    const uintptr_t w0 = 0x50000000, xh = w0 + wb, xs = xh + size_t(Mp) * Kp * 2,
                    yy = (xs + size_t(Mp) * Kp / 32 * 4 + 63) & ~uintptr_t(63);
    auto io = [&](uintptr_t w, uintptr_t x, uintptr_t s, uintptr_t y) {
        return pf::valid_q5k_io(A(w), wb, A(x), A(s), A(y), Mp, Kp, N);
    };
    check(io(w0, xh, xs, yy), "adjacent projection buffers");
    check(!io(w0, xh + 2, xs, yy) && !io(w0, xh, xs + 4, yy + 64) && !io(w0, xh, xs, yy + 16), "projection alignment");
    check(!io(w0, xh, xs, yy - 64) && !io(w0, xh, xs, xh) && !io(w0, xh, xs, w0), "projection overlap");
    check(!io(0, xh, xs, yy) && !io(w0, 0, xs, yy) && !io(w0, xh, 0, yy) && !io(w0, xh, xs, 0), "projection null");
    check(!pf::valid_q5k_io(A(w0), wb, A(xh), A(xs), A(yy), Mp, Kp, N, A(yy + 0x10000000), nullptr), "half cat pair");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;
constexpr int max_m = 512;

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

template<class Launch>
double bench(sycl::queue& q, Launch launch) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 5> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < 8; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 8;
    }
    std::sort(us.begin(), us.end());
    return us[2];
}

// A B B A; each arm is a median of five 8-launch means.
template<class A, class B>
std::pair<double, double> abba(sycl::queue& q, A a, B b) {
    const double a1 = bench(q, a), b1 = bench(q, b), b2 = bench(q, b), a2 = bench(q, a);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}

// FP32 reference for every row; threads over N, K-order FP32 addition per row.
Floats reference(int N, int K, int G, const Bytes& w, const Floats& x) {
    const size_t row_bytes = ggml_row_bytes(GGML_Q5_K, K);
    Floats ref(size_t(max_m) * G * N);
    for (int g = 0; g < G; ++g) {
        Floats xt(size_t(K) * max_m);
        for (int k = 0; k < K; ++k)
            for (int m = 0; m < max_m; ++m) xt[size_t(k) * max_m + m] = x[(size_t(m) * G + g) * K + k];
        const int T = 8;
        std::vector<std::thread> pool;
        for (int t = 0; t < T; ++t) {
            pool.emplace_back([&, t] {
                Floats weight(K);
                std::array<float, max_m> sum;
                for (int n = t; n < N; n += T) {
                    dequant_row(GGML_Q5_K, w.data() + (size_t(g) * N + n) * row_bytes, weight.data(), K);
                    sum.fill(0.0f);
                    for (int k = 0; k < K; ++k) {
                        const float wk = weight[k];
                        const float* xr = xt.data() + size_t(k) * max_m;
                        for (int m = 0; m < max_m; ++m) sum[m] += xr[m] * wk;
                    }
                    for (int m = 0; m < max_m; ++m) ref[(size_t(m) * G + g) * N + n] = sum[m];
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    return ref;
}

struct Error {
    double max_abs = 0, rel_rmse = 0;
};

// Worst per-row relative RMSE and global max |a-b| over the first rows*cols values.
Error compare(const Floats& y, const Floats& ref, int cols, int rows, double bound, const char* what) {
    Error e;
    for (int r = 0; r < rows; ++r) {
        double err = 0, rr = 0;
        for (int n = 0; n < cols; ++n) {
            const double a = y[size_t(r) * cols + n], b = ref[size_t(r) * cols + n];
            err += (a - b) * (a - b);
            rr += b * b;
            e.max_abs = std::max(e.max_abs, std::abs(a - b));
        }
        const double rel = std::sqrt(err / rr);
        if (!(rel <= bound)) {
            std::fprintf(stderr, "%s row=%d rel_rmse=%.9g\n", what, r, rel);
            throw std::runtime_error("projection parity");
        }
        e.rel_rmse = std::max(e.rel_rmse, rel);
    }
    ++checks;
    return e;
}

uint16_t half_bits(float v) {
    const _Float16 h = static_cast<_Float16>(std::min(std::max(v, -65504.0f), 65504.0f));  // IEEE RTE
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

void pack_tests(sycl::queue& q, std::mt19937& rng) {
    for (auto [M, K] : {std::pair{1, 32}, {3, 96}, {17, 5120}, {33, 2304}, {64, 32768}}) {
        Floats x(size_t(M) * K), u(x.size());
        std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = dist(rng) * std::ldexp(1.0f, int(rng() % 24) - 8);
            u[i] = dist(rng);
        }
        // Edges: beyond FP16 range, FP32 overflow in the sum, signed zero, subnormal halves.
        x[0] = 1.0e6f; x[1] = -7.0e4f; x[2] = 65504.0f; x[3] = 65520.0f; x[4] = -0.0f; x[5] = 3.0e-8f;
        if (K >= 64) for (int i = 32; i < 64; ++i) x[i] = 3.0e38f;
        const size_t n = x.size(), nb = n / 32;
        Buffer<float> dx(q, x), du(q, u), sx(q, nb + 16), ref_sx(q, 16);
        Buffer<hf> xh(q, n + 32), ref_h(q, n);
        q.fill(xh.p, hf(-777.0f), n + 32);
        q.fill(sx.p, -777.0f, nb + 16);
        pf::launch_pack_f32_to_fp16_sum(q, dx.p, xh.p, sx.p, M, K);
        launch_dsv41_pack_f32_to_fp16(q, dx.p, ref_h.p, n);
        const auto gh = xh.read(n + 32), rh = ref_h.read(n);
        const auto gs = sx.read(nb + 16);
        check(std::memcmp(gh.data(), rh.data(), n * 2) == 0, "pack half bits vs Wave-20J pack");
        for (size_t i = 0; i < n; ++i) {
            uint16_t b;
            std::memcpy(&b, &gh[i], 2);
            if (b != half_bits(x[i])) throw std::runtime_error("pack half vs host RTE");
        }
        for (size_t b = 0; b < nb; ++b) {
            const float h = pf::host_block_sum32(x.data() + b * 32);
            if (std::memcmp(&h, &gs[b], 4) != 0) throw std::runtime_error("pack sx bits vs host tree");
        }
        check(std::all_of(gh.begin() + n, gh.end(), [](hf v) { return float(v) == -777.0f; }) &&
              std::all_of(gs.begin() + nb, gs.end(), [](float v) { return v == -777.0f; }), "pack canaries");
        if (K >= 64) check(std::isinf(gs[1]), "unclamped FP32 block sum");
        // SwiGLU+sum: half bits equal Wave-20J SwiGluClampF16Kernel; sums near the host FP32 tree.
        const float limit = 10.0f;
        pf::launch_swiglu_clamp_f16_sum(q, dx.p, du.p, limit, xh.p, sx.p, M, K);
        launch_dsv41_swiglu_clamp_f16(q, dx.p, du.p, ref_h.p, n, limit);
        const auto sh = xh.read(n), srh = ref_h.read(n);
        const auto ss = sx.read(nb);
        check(std::memcmp(sh.data(), srh.data(), n * 2) == 0, "SwiGLU half bits vs Wave-20J SwiGLU");
        double worst = 0;
        for (size_t b = 0; b < nb; ++b) {
            float y[32];
            double mag = 0;
            for (int i = 0; i < 32; ++i) {
                const float g = std::fmin(x[b * 32 + i], limit);
                const float uu = std::fmax(-limit, std::fmin(u[b * 32 + i], limit));
                y[i] = (g / (1.0f + std::exp(-g))) * uu;
                mag += std::abs(y[i]);
            }
            worst = std::max(worst, std::abs(double(ss[b]) - pf::host_block_sum32(y)) / std::max(mag, 1e-30));
        }
        check(worst <= 1e-6, "SwiGLU sx vs host tree");
        std::printf("pack M=%d K=%d half/sx 0-ULP, swiglu half 0-ULP sx_rel=%.3g\n", M, K, worst);
    }
    // Runtime guards.
    Buffer<float> a(q, 1024), b(q, 1024);
    Buffer<hf> h(q, 1024);
    sycl::queue ooo(q.get_context(), q.get_device());
    auto throws = [](auto f) {
        try { f(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(throws([&] { pf::launch_pack_f32_to_fp16_sum(ooo, a.p, h.p, b.p, 1, 64); }), "pack in-order");
    check(throws([&] { pf::launch_pack_f32_to_fp16_sum(q, a.p, h.p, b.p, 1, 48); }), "pack K % 32");
    check(throws([&] { pf::launch_pack_f32_to_fp16_sum(q, a.p, h.p, a.p + 32, 1, 64); }), "pack overlap");
    check(throws([&] { pf::launch_swiglu_clamp_f16_sum(q, a.p, b.p, 0.0f, h.p, b.p + 512, 1, 64); }), "SwiGLU limit");
    check(throws([&] { pf::launch_swiglu_clamp_f16_sum(q, a.p, nullptr, 7.0f, h.p, b.p, 1, 64); }), "SwiGLU null up");
}

struct Proj {
    int N, K, G;
    const char* label;
    Bytes raw;
    Floats input, ref;
    std::unique_ptr<Buffer<uint8_t>> w;
    std::unique_ptr<Buffer<float>> x, y, gx, gy;
    std::unique_ptr<Buffer<hf>> xh;
    std::unique_ptr<Buffer<float>> xs;
    int cols() const { return G * N; }
    int xk() const { return G * K; }
};

// Wave-20K production dispatch for a Q5_K dense projection.
bool w20k(sycl::queue& q, Proj& p, const float* x, float* y, int M) {
    if (p.G == 8) return launch_dsv41_kquant_grouped_wo_a(q, GGML_Q5_K, p.w->p, x, y, M);
    if (kquant::mt_wins(GGML_Q5_K, p.N, p.K, M))
        return launch_dsv41_kquant_prefill_mt(q, GGML_Q5_K, p.w->p, x, y, p.N, p.K, M);
    return dp::launch_dense_dpas_m8(q, GGML_Q5_K, p.w->p, x, y, p.N, p.K, M, nullptr, false, nullptr, p.N,
                                    ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit);
}

void m8(sycl::queue& q, Proj& p, int M) {
    const size_t group_bytes = size_t(p.N) * ggml_row_bytes(GGML_Q5_K, p.K);
    if (p.G == 8) launch_dsv41_deinterleave_wo_a_in(q, p.x->p, p.gx->p, M);
    for (int g = 0; g < p.G; ++g) {
        const float* xg = p.G == 8 ? p.gx->p + size_t(g) * M * p.K : p.x->p;
        float* yg = p.G == 8 ? p.gy->p + size_t(g) * M * p.N : p.y->p;
        if (!dp::launch_dense_dpas_m8(q, GGML_Q5_K, p.w->p + g * group_bytes, xg, yg, p.N, p.K, M,
                                      nullptr, false, nullptr, p.N, ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit))
            throw std::runtime_error("M8 rejected");
    }
    if (p.G == 8) launch_dsv41_interleave_wo_a_out(q, p.gy->p, p.y->p, M);
}

bool w20m(sycl::queue& q, Proj& p, float* y, int M, hf* yh = nullptr, float* ys = nullptr) {
    if (p.G == 8) return pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, p.w->p, p.xh->p, p.xs->p, y, yh, ys, M);
    return pf::try_launch_dsv41_q5k_prefill_fp16(q, p.w->p, p.xh->p, p.xs->p, y, M, p.N, p.K);
}

void gpu_tests() {
    checks = 0;
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    check(selector && std::string(selector) == "level_zero:5", "Wave-20M requires level_zero:5");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("GPU %s BDF %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                dsv41_ep::ep_device_pci_bdf(q.get_device()).c_str());
    std::mt19937 rng(0x20e);
    pack_tests(q, rng);

    std::vector<Proj> ps;
    for (auto [N, K, G, label] : {std::tuple{1280, 5120, 1, "wq_a"}, {32768, 1280, 1, "wq_b"}, {512, 5120, 1, "wkv"},
                                  {1024, 4096, 8, "wo_a"}, {5120, 8192, 1, "wo_b"}, {2304, 5120, 1, "sh_gate"},
                                  {2304, 5120, 1, "sh_up"}, {5120, 2304, 1, "sh_down"}}) {
        Proj p{N, K, G, label, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
        p.raw = weights(G * N, K, rng);
        p.input.resize(size_t(max_m) * G * K);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (float& v : p.input) v = dist(rng);
        p.ref = reference(N, K, G, p.raw, p.input);
        p.w = std::make_unique<Buffer<uint8_t>>(q, p.raw);
        const size_t group_bytes = size_t(N) * ggml_row_bytes(GGML_Q5_K, K);
        for (int g = 0; g < G; ++g)
            check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, p.w->p + g * group_bytes, N, K), "repack");
        p.x = std::make_unique<Buffer<float>>(q, p.input);
        p.y = std::make_unique<Buffer<float>>(q, size_t(max_m + 32) * G * N);
        p.gx = std::make_unique<Buffer<float>>(q, G == 8 ? p.input.size() : 1);
        p.gy = std::make_unique<Buffer<float>>(q, G == 8 ? size_t(max_m) * G * N : 1);
        p.xh = std::make_unique<Buffer<hf>>(q, p.input.size());
        p.xs = std::make_unique<Buffer<float>>(q, p.input.size() / 32);
        pf::launch_pack_f32_to_fp16_sum(q, p.x->p, p.xh->p, p.xs->p, max_m, G * K);
        q.wait_and_throw();
        ps.push_back(std::move(p));
    }
    // Runtime guards on real buffers.
    {
        Proj& p = ps[7];
        sycl::queue ooo(q.get_context(), q.get_device());
        auto t = [&](sycl::queue& qq, const void* w, const hf* x, const float* s, float* y, int M, int N, int K) {
            return pf::try_launch_dsv41_q5k_prefill_fp16(qq, w, x, s, y, M, N, K);
        };
        check(!t(ooo, p.w->p, p.xh->p, p.xs->p, p.y->p, 64, 5120, 2304), "out-of-order");
        check(!t(q, p.w->p, p.xh->p, p.xs->p, p.y->p, 15, 5120, 2304), "M < 16");
        check(!t(q, p.w->p + 16, p.xh->p, p.xs->p, p.y->p, 64, 5120, 2304), "W alignment");
        check(!t(q, p.w->p, p.xh->p + 8, p.xs->p, p.y->p, 64, 5120, 2304), "x_hf alignment");
        check(!t(q, p.w->p, p.xh->p, p.xs->p + 4, p.y->p, 64, 5120, 2304), "sx alignment");
        check(!t(q, p.w->p, p.xh->p, p.xs->p, p.y->p + 4, 64, 5120, 2304), "Y alignment");
        check(!t(q, p.w->p, p.xh->p, p.xs->p, reinterpret_cast<float*>(p.xh->p), 64, 5120, 2304), "x/Y overlap");
        check(!t(q, p.w->p, p.xh->p, p.xs->p, reinterpret_cast<float*>(p.w->p), 64, 5120, 2304), "W/Y overlap");
        Proj& o = ps[3];
        check(!pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, o.w->p, o.xh->p, o.xs->p, o.y->p,
                                                         reinterpret_cast<hf*>(o.gy->p), nullptr, 64), "cat pair");
        VerifyScope verify;
        check(!t(q, p.w->p, p.xh->p, p.xs->p, p.y->p, 64, 5120, 2304), "verify gate");
    }

    // Parity.
    for (Proj& p : ps) {
        for (int M : {16, 17, 32, 33, 64, 128, 256, 512}) {
            const int cols = p.cols();
            const size_t count = size_t(M) * cols, guard = size_t(32) * cols;
            auto run = [&](auto launch) {
                q.fill(p.y->p, -777.0f, count + guard);
                launch();
                auto out = p.y->read(count + guard);
                check(std::all_of(out.begin() + count, out.end(), [](float v) { return v == -777.0f; }),
                      "output tail canary");
                out.resize(count);
                return out;
            };
            const auto base = run([&] { m8(q, p, M); });
            const auto fast = run([&] {
                if (p.G == 8) check(w20m(q, p, p.y->p, M), "Wave-20M rejected");
                else pf::launch_dsv41_q5k_wg1<4, 4, 1>(q, p.w->p, p.xh->p, p.xs->p, p.y->p, nullptr, nullptr,
                                                       M, p.N, p.K, 1, p.K, p.N);
            });
            const auto rp2 = run([&] {
                if (p.G == 8) return;
                pf::launch_dsv41_q5k_wg1<4, 4, 2>(q, p.w->p, p.xh->p, p.xs->p, p.y->p, nullptr, nullptr,
                                                  M, p.N, p.K, 1, p.K, p.N);
            });
            if (p.G == 1) check(std::memcmp(fast.data(), rp2.data(), count * 4) == 0, "RP=2 vs RP=1 bits");
            if (w20m(q, p, p.y->p, M)) {  // gated public entrypoint, whichever RP it picks
                const auto gated = p.y->read(count);
                check(std::memcmp(fast.data(), gated.data(), count * 4) == 0, "gated entrypoint bits");
            }
            const Error m8f = compare(base, p.ref, cols, M, 1e-3, "M8 vs FP32");
            const Error nf = compare(fast, p.ref, cols, M, 1e-3, "W20M vs FP32");
            const Error nm = compare(fast, base, cols, M, 3e-6, "W20M vs M8");
            std::printf("parity %-7s N=%d K=%d G=%d M=%3d | w20m_vs_fp32 max_abs=%.3g rel_rmse=%.3g | "
                        "w20m_vs_m8 max_abs=%.3g rel_rmse=%.3g | m8_vs_fp32 rel_rmse=%.3g\n",
                        p.label, p.N, p.K, p.G, M, nf.max_abs, nf.rel_rmse, nm.max_abs, nm.rel_rmse, m8f.rel_rmse);
            if (p.G == 8) {
                // Fused (cat_hf, cat_sx) must equal a separate pack of cat_f32 bit for bit.
                Buffer<hf> ch(q, count + 64), rh(q, count);
                Buffer<float> cs(q, count / 32 + 16), rs(q, count / 32);
                q.fill(ch.p, hf(-777.0f), count + 64);
                q.fill(cs.p, -777.0f, count / 32 + 16);
                q.fill(p.y->p, -777.0f, count + guard);
                check(w20m(q, p, p.y->p, M, ch.p, cs.p), "fused cat rejected");
                const auto fused = p.y->read(count);
                check(std::memcmp(fused.data(), fast.data(), count * 4) == 0, "fused cat_f32 bits");
                pf::launch_pack_f32_to_fp16_sum(q, p.y->p, rh.p, rs.p, M, cols);
                const auto a = ch.read(count + 64), b = rh.read(count);
                const auto sa = cs.read(count / 32 + 16), sb = rs.read(count / 32);
                check(std::memcmp(a.data(), b.data(), count * 2) == 0, "fused cat_hf bits");
                check(std::memcmp(sa.data(), sb.data(), count / 32 * 4) == 0, "fused cat_sx bits");
                check(std::all_of(a.begin() + count, a.end(), [](hf v) { return float(v) == -777.0f; }) &&
                      std::all_of(sa.begin() + count / 32, sa.end(), [](float v) { return v == -777.0f; }),
                      "fused cat canaries");
            }
        }
    }

    // Card-5 ABBA timing. A = Wave-20K on FP32 input. B = pack + gated Wave-20M, falling back to
    // Wave-20K where the gate rejects (production behaviour). C = B without the pack (prepacked).
    for (int M : {16, 64, 128, 256, 512}) {
        auto proj = [&](Proj& p, const float* x, const hf* xh, const float* xs, float* y, hf* yh = nullptr,
                        float* ys = nullptr) {
            const bool ok = p.G == 8 ? pf::try_launch_dsv41_q5k_grouped_woa_fp16(q, p.w->p, xh, xs, y, yh, ys, M)
                                     : pf::try_launch_dsv41_q5k_prefill_fp16(q, p.w->p, xh, xs, y, M, p.N, p.K);
            if (!ok) check(w20k(q, p, x, y, M), "Wave-20K fallback rejected");
            return ok;
        };
        for (Proj& p : ps) {
            auto a = [&] { check(w20k(q, p, p.x->p, p.y->p, M), "Wave-20K rejected"); };
            const bool gated = p.G == 8 ? pf::q5k_wins(p.N, p.K, M, true) : pf::q5k_wins(p.N, p.K, M);
            auto b = [&] {
                if (gated) pf::launch_pack_f32_to_fp16_sum(q, p.x->p, p.xh->p, p.xs->p, M, p.xk());
                proj(p, p.x->p, p.xh->p, p.xs->p, p.y->p);
            };
            auto c = [&] { proj(p, p.x->p, p.xh->p, p.xs->p, p.y->p); };
            const auto [ta, tb] = abba(q, a, b);
            const auto [ta2, tc] = abba(q, a, c);
            std::printf("abba %-7s M=%3d gate=%d rp=%d w20k=%9.2f us pack+w20m=%9.2f us (x%.3f) "
                        "w20m_prepacked=%9.2f us (x%.3f)\n", p.label, M, int(gated),
                        p.G == 8 ? 1 : pf::q5k_rows_per_thread(p.N, M), ta, tb, ta / tb, tc, ta2 / tc);
        }
        // Shared-input groups: one pack per input, amortized across consumers.
        Proj &wqa = ps[0], &wkv = ps[2], &woa = ps[3], &wob = ps[4], &sg = ps[5], &su = ps[6], &sd = ps[7];
        Buffer<hf> cat_h(q, size_t(M) * 8192);
        Buffer<float> cat_s(q, size_t(M) * 256);
        Buffer<hf> act_h(q, size_t(M) * 2304);
        auto grp = [&](const char* name, auto base, auto fast) {
            const auto [ta, tb] = abba(q, base, fast);
            std::printf("group %-14s M=%3d w20k=%9.2f us w20m=%9.2f us (x%.3f)\n", name, M, ta, tb, ta / tb);
        };
        grp("wq_a+wkv", [&] { w20k(q, wqa, wqa.x->p, wqa.y->p, M); w20k(q, wkv, wqa.x->p, wkv.y->p, M); },
            [&] {
                if (pf::q5k_wins(1280, 5120, M) || pf::q5k_wins(512, 5120, M))
                    pf::launch_pack_f32_to_fp16_sum(q, wqa.x->p, wqa.xh->p, wqa.xs->p, M, 5120);
                proj(wqa, wqa.x->p, wqa.xh->p, wqa.xs->p, wqa.y->p);
                proj(wkv, wqa.x->p, wqa.xh->p, wqa.xs->p, wkv.y->p);
            });
        grp("wo_a+wo_b", [&] { w20k(q, woa, woa.x->p, woa.y->p, M); w20k(q, wob, woa.y->p, wob.y->p, M); },
            [&] {
                pf::launch_pack_f32_to_fp16_sum(q, woa.x->p, woa.xh->p, woa.xs->p, M, 32768);
                const bool fused = pf::q5k_wins(5120, 8192, M);
                proj(woa, woa.x->p, woa.xh->p, woa.xs->p, woa.y->p, fused ? cat_h.p : nullptr,
                     fused ? cat_s.p : nullptr);
                proj(wob, woa.y->p, cat_h.p, cat_s.p, wob.y->p);
            });
        // Base includes the Wave-20J FP16 SwiGLU as a stand-in for the baseline activation kernel.
        grp("sh_gate+up+dn", [&] {
                w20k(q, sg, sg.x->p, sg.y->p, M);
                w20k(q, su, sg.x->p, su.y->p, M);
                launch_dsv41_swiglu_clamp_f16(q, sg.y->p, su.y->p, act_h.p, size_t(M) * 2304, 10.0f);
                w20k(q, sd, sd.x->p, sd.y->p, M);
            },
            [&] {
                if (pf::q5k_wins(2304, 5120, M))
                    pf::launch_pack_f32_to_fp16_sum(q, sg.x->p, sg.xh->p, sg.xs->p, M, 5120);
                proj(sg, sg.x->p, sg.xh->p, sg.xs->p, sg.y->p);
                proj(su, sg.x->p, sg.xh->p, sg.xs->p, su.y->p);
                if (pf::q5k_wins(5120, 2304, M)) {
                    pf::launch_swiglu_clamp_f16_sum(q, sg.y->p, su.y->p, 10.0f, sd.xh->p, sd.xs->p, M, 2304);
                } else {
                    launch_dsv41_swiglu_clamp_f16(q, sg.y->p, su.y->p, act_h.p, size_t(M) * 2304, 10.0f);
                }
                proj(sd, sd.x->p, sd.xh->p, sd.xs->p, sd.y->p);
            });
    }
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
        std::fprintf(stderr, "Wave-20M FAIL: %s\n", e.what());
        return 1;
    }
}
