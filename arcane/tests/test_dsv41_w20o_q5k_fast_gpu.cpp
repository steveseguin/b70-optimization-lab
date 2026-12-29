// Wave-20O Track A. Small-M (M = 1..8) Q5_K decode/verify for DeepSeek-V4.1-Flash-1214:
// single-launch grouped wo_a and per-shape (WG_N, WG_K) dense decode on the Wave-15M
// in-place packed weights. Gates: 0-ULP M-invariance (row m of M vs M = 1), parity vs
// launch_dense_dpas_m8 (0-ULP when WG_K matches select_cfg, else cosine >= 0.999999),
// Card 4 ABBA at M = 1 and M = 6.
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

const void* A(uintptr_t v) { return reinterpret_cast<const void*>(v); }

void cpu_tests() {
    const void* W = A(0x10000000);
    const void* X = A(0x40000000);
    void* Y = const_cast<void*>(A(0x80000000));
    const size_t wb = size_t(5120 / 16) * (8192 / 256) * pf::kQ5KTileBytes;
    // Accepts the DSV41 shapes at M = 1..8 only.
    for (int M = 1; M <= 8; ++M) check(pf::valid_q5k_decode_io(W, wb, X, Y, M, 5120, 8192, 8192, 5120), "ok io");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 0, 5120, 8192, 8192, 5120), "M=0");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 9, 5120, 8192, 8192, 5120), "M=9");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, -1, 5120, 8192, 8192, 5120), "M<0");
    check(!pf::valid_q5k_decode_io(nullptr, wb, X, Y, 1, 5120, 8192, 8192, 5120), "null W");
    check(!pf::valid_q5k_decode_io(W, wb, nullptr, Y, 1, 5120, 8192, 8192, 5120), "null X");
    check(!pf::valid_q5k_decode_io(W, wb, X, nullptr, 1, 5120, 8192, 8192, 5120), "null Y");
    // Alignment: W 16 B, X and Y 64 B.
    check(!pf::valid_q5k_decode_io(A(0x10000008), wb, X, Y, 1, 5120, 8192, 8192, 5120), "W align");
    check(!pf::valid_q5k_decode_io(W, wb, A(0x40000020), Y, 1, 5120, 8192, 8192, 5120), "X align");
    check(!pf::valid_q5k_decode_io(W, wb, X, const_cast<void*>(A(0x80000010)), 1, 5120, 8192, 8192, 5120),
          "Y align");
    // Shape: N % 16, K % 256, pitches.
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5112, 8192, 8192, 5120), "N%16");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5120, 8000, 8192, 5120), "K%256");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5120, 8192, 8191, 5120), "x pitch < K");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5120, 8192, 8192, 5119), "y pitch < N");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5120, 8192, (1 << 22) + 16, 5120), "x pitch > 2^24 bytes");
    check(pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5120, 8192, (1 << 22), 5120), "x pitch == 2^24 bytes");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5120, 8192, 8196, 5120), "x pitch % 16");
    check(!pf::valid_q5k_decode_io(W, wb, X, Y, 1, 5120, 8192, 8192, 5122), "y pitch % 4");
    check(!pf::valid_q5k_decode_io(W, wb - 16, X, Y, 1, 5120, 8192, 8192, 5120), "w_bytes too small");
    // Overlap: Y against W or X.
    check(!pf::valid_q5k_decode_io(W, wb, X, const_cast<void*>(A(0x10000000 + wb - 64)), 1, 5120, 8192, 8192, 5120),
          "Y overlaps W");
    check(!pf::valid_q5k_decode_io(W, wb, X, const_cast<void*>(A(0x40000000 + 8192 * 4 - 64)), 2, 5120, 8192, 8192,
                                   5120),
          "Y overlaps X row 1");
    check(pf::valid_q5k_decode_io(W, wb, X, const_cast<void*>(A(0x40000000 + 8192 * 4)), 1, 5120, 8192, 8192, 5120),
          "Y adjacent to X");
    // Wrap.
    check(!pf::valid_q5k_decode_io(A(UINTPTR_MAX - 4095), wb, X, Y, 1, 5120, 8192, 8192, 5120), "W wrap");
    check(!pf::valid_q5k_decode_io(W, wb, A(UINTPTR_MAX - 4095), Y, 1, 5120, 8192, 8192, 5120), "X wrap");
    check(!pf::valid_q5k_decode_io(W, wb, X, const_cast<void*>(A(UINTPTR_MAX - 4095)), 1, 5120, 8192, 8192, 5120),
          "Y wrap");
    // Grouped wo_a geometry: attn [M, 32768] -> cat [M, 8192].
    const size_t gwb = size_t(pf::kWoaGroups) * (pf::kWoaN / 16) * (pf::kWoaK / 256) * pf::kQ5KTileBytes;
    check(pf::valid_q5k_decode_io(W, gwb, X, Y, 8, pf::kWoaN, pf::kWoaK, pf::kWoaXPitch, pf::kWoaYPitch,
                                  pf::kWoaGroups), "woa io");
    check(!pf::valid_q5k_decode_io(W, gwb / 2, X, Y, 8, pf::kWoaN, pf::kWoaK, pf::kWoaXPitch, pf::kWoaYPitch,
                                   pf::kWoaGroups), "woa w_bytes");
    check(pf::kWoaXPitch == 32768 && pf::kWoaYPitch == 8192 && size_t(pf::kWoaXPitch) * 4 < pf::kMax2dBytes,
          "woa pitch");
    check((pf::kWoaK / 256) % pf::kWoaDecodeWgK == 0, "woa exact WG_K divisor");
    // Gate: Q5_K, M = 1..8, shapes from the table only.
    for (auto [N, K] : {std::pair{5120, 8192}, {32768, 1280}, {2304, 5120}, {5120, 2304}, {1280, 5120}, {512, 5120}}) {
        const auto c = pf::q5k_decode_cfg(N, K);
        check(c.wg_n >= 0 && c.wg_k >= 0 && c.wg_k <= 16 && (c.wg_n > 0) == (c.wg_k > 0), "cfg range");
        check(!pf::can_dsv41_q5k_decode(GGML_Q6_K, W, 1, N, K) && !pf::can_dsv41_q5k_decode(GGML_Q5_K, W, 9, N, K) &&
              !pf::can_dsv41_q5k_decode(GGML_Q5_K, W, 0, N, K) &&
              !pf::can_dsv41_q5k_decode(GGML_Q5_K, nullptr, 1, N, K),
              "decode gate rejects");
        check(c.wg_n > 0 && pf::q5k_decode_cfg(N, K, false).wg_n > 0, "table covers DSV41 shape");
        check(pf::can_dsv41_q5k_decode(GGML_Q5_K, W, 6, N, K) && pf::can_dsv41_q5k_decode(GGML_Q5_K, W, 6, N, K, false),
              "decode gate table");
    }
    check(!pf::can_dsv41_q5k_decode(GGML_Q5_K, W, 1, 4096, 4096), "unlisted shape falls back");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;
namespace df = b70::dsv41_fast;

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
    std::vector<T> read(size_t count, size_t off = 0) const {
        std::vector<T> v(count);
        q.wait_and_throw();
        q.memcpy(v.data(), p + off, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

template<class Launch>
double bench(sycl::queue& q, Launch launch) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 7> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < 20; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 20;
    }
    std::sort(us.begin(), us.end());
    return us[3];
}

// A B B A; each arm is a median of seven 20-launch means.
template<class Fa, class Fb>
std::pair<double, double> abba(sycl::queue& q, Fa a, Fb b) {
    const double a1 = bench(q, a), b1 = bench(q, b), b2 = bench(q, b), a2 = bench(q, a);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}

struct Acc {
    double cos = 1, max_abs = 0;
    bool exact = true;
};

Acc compare(const Floats& a, const Floats& b) {
    Acc r;
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
        r.max_abs = std::max(r.max_abs, double(std::abs(a[i] - b[i])));
    }
    r.cos = ab / std::sqrt(aa * bb);
    r.exact = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    return r;
}

template<int WN, int WK>
struct Cand {
    static constexpr int wn = WN, wk = WK;
};
using DenseCands = std::tuple<Cand<1, 4>, Cand<1, 5>, Cand<1, 8>, Cand<1, 10>, Cand<2, 4>, Cand<4, 2>, Cand<8, 2>>;
using WoaCands = std::tuple<Cand<1, 16>, Cand<1, 8>, Cand<2, 8>>;

const int ms[] = {2, 3, 4, 5, 6, 7, 8};
int parity_rows = 0, parity_ok = 0;

// Row m of every M must equal the M = 1 run on that row (memcmp).
template<class Run>
void m_invariance(sycl::queue& q, Run run, float* y, int rows_out, int y_pitch, const char* what) {
    std::vector<Floats> one(8);
    for (int r = 0; r < 8; ++r) {
        q.fill(y, -777.0f, size_t(8) * y_pitch).wait_and_throw();
        run(1, r);
        Floats v(static_cast<size_t>(y_pitch));
        q.memcpy(v.data(), y, v.size() * 4).wait_and_throw();
        one[r].assign(v.begin(), v.begin() + rows_out);
    }
    for (int M : ms) {
        q.fill(y, -777.0f, size_t(8) * y_pitch).wait_and_throw();
        run(M, 0);
        Floats v(size_t(8) * y_pitch);
        q.memcpy(v.data(), y, v.size() * 4).wait_and_throw();
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                ++parity_rows;
                const bool ok = std::memcmp(v.data() + size_t(m) * y_pitch, one[m].data(), size_t(rows_out) * 4) == 0;
                parity_ok += ok;
                if (!ok) std::fprintf(stderr, "%s M=%d row=%d not 0-ULP vs M=1\n", what, M, m);
                check(ok, "M-invariance");
            } else {
                // Rows past M untouched across all output columns.
                for (int c = 0; c < rows_out; ++c)
                    check(v[size_t(m) * y_pitch + size_t(c)] == -777.0f, "no write past M");
            }
        }
    }
}

struct Row {
    std::string label;
    int wn, wk, M;
    double base, cand;
    bool exact;
    double cos, max_abs;
};
std::vector<Row> table;

void dense_tests(sycl::queue& q, std::mt19937& rng) {
    struct Shape {
        const char* label;
        int N, K;
    };
    const Shape shapes[] = {{"wo_b", 5120, 8192}, {"wq_b", 32768, 1280}, {"sh_gate", 2304, 5120},
                            {"sh_down", 5120, 2304}, {"wq_a", 1280, 5120}, {"wkv", 512, 5120}};
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (const auto& s : shapes) {
        const Bytes raw = weights(s.N, s.K, rng);
        Buffer<uint8_t> w(q, raw);
        check(dp::convert_dense_gpu_inplace<false>(q, GGML_Q5_K, w.p, s.N, s.K), "convert");
        q.wait_and_throw();
        Floats x(size_t(8) * s.K);
        for (auto& v : x) v = dist(rng);
        Buffer<float> dx(q, x), yb(q, size_t(8) * s.N), yc(q, size_t(8) * s.N);
        auto base = [&](int M) { check(dp::launch_dense_dpas_m8(q, GGML_Q5_K, w.p, dx.p, yb.p, s.N, s.K, M, nullptr, false, nullptr, 0,
                                                                       ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit), "base"); };
        base(8);
        const Floats ref8 = yb.read(size_t(8) * s.N);
        const int nb = s.K / 256;
        std::apply([&](auto... c) {
            auto one = [&](auto cand) {
                constexpr int WN = decltype(cand)::wn, WK = decltype(cand)::wk;
                if (WK > nb) return;
                auto run = [&](int M, int row) {
                    pf::launch_dsv41_q5k_decode_cfg<WN, WK>(q, w.p, dx.p + size_t(row) * s.K, yc.p, M, s.N, s.K, 1,
                                                            s.K, s.N);
                };
                m_invariance(q, run, yc.p, s.N, s.N, s.label);
                run(8, 0);
                const Acc a = compare(yc.read(size_t(8) * s.N), ref8);
                check(a.cos >= 0.999999, "cosine vs launch_dense_dpas_m8");
                for (int M : {1, 6}) {
                    const auto [tb, tc] = abba(q, [&] { base(M); }, [&] { run(M, 0); });
                    table.push_back({s.label, WN, WK, M, tb, tc, a.exact, a.cos, a.max_abs});
                }
            };
            (one(c), ...);
        }, DenseCands{});
        // Shipped dispatcher: exact_order table is 0-ULP to Wave-20N for every M; the reordered
        // table stays within cosine 0.999999. Both refuse M = 9 and aliasing.
        for (bool exact : {true, false}) {
            check(pf::q5k_decode_cfg(s.N, s.K, exact).wg_n > 0, "table covers DSV41 shape");
            for (int M = 1; M <= 8; ++M) {
                base(M);
                q.fill(yc.p, -777.0f, size_t(8) * s.N).wait_and_throw();
                check(pf::try_launch_dsv41_q5k_decode(q, w.p, dx.p, yc.p, M, s.N, s.K, exact), "dispatcher ran");
                const Acc a = compare(yc.read(size_t(M) * s.N), yb.read(size_t(M) * s.N));
                check(exact ? a.exact : a.cos >= 0.999999, "dispatcher parity");
            }
            check(!pf::try_launch_dsv41_q5k_decode(q, w.p, dx.p, yc.p, 9, s.N, s.K, exact), "dispatcher M=9");
            check(!pf::try_launch_dsv41_q5k_decode(q, w.p, dx.p, dx.p, 1, s.N, s.K, exact), "dispatcher alias");
        }
    }
}

void woa_tests(sycl::queue& q, std::mt19937& rng) {
    constexpr int G = pf::kWoaGroups, N = pf::kWoaN, K = pf::kWoaK;
    const size_t gbytes = size_t(N / 16) * (K / 256) * pf::kQ5KTileBytes;
    Bytes raw;
    for (int g = 0; g < G; ++g) {
        const Bytes part = weights(N, K, rng);
        check(part.size() == gbytes, "group bytes");
        raw.insert(raw.end(), part.begin(), part.end());
    }
    Buffer<uint8_t> w(q, raw);
    for (int g = 0; g < G; ++g) check(dp::convert_dense_gpu_inplace<false>(q, GGML_Q5_K, w.p + g * gbytes, N, K), "convert g");
    q.wait_and_throw();
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    Floats x(size_t(8) * pf::kWoaXPitch);
    for (auto& v : x) v = dist(rng);
    Buffer<float> dx(q, x), tin(q, size_t(8) * pf::kWoaXPitch), tout(q, size_t(8) * pf::kWoaYPitch),
        yb(q, size_t(8) * pf::kWoaYPitch), yc(q, size_t(8) * pf::kWoaYPitch);
    // Wave-20N decode path: deinterleave + 8 x launch_dense_dpas_m8 + interleave (24 launches/layer at M=8 verify
    // counts 8+8+8 = 24; the helpers here do one deinterleave/interleave launch each).
    auto base = [&](int M) {
        df::launch_dsv41_deinterleave_wo_a_in(q, dx.p, tin.p, M);
        for (int g = 0; g < G; ++g)
            check(dp::launch_dense_dpas_m8(q, GGML_Q5_K, w.p + g * gbytes, tin.p + size_t(g) * M * K,
                                           tout.p + size_t(g) * M * N, N, K, M, nullptr, false, nullptr, 0,
                                           ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit),
                  "base g");
        df::launch_dsv41_interleave_wo_a_out(q, tout.p, yb.p, M);
    };
    base(8);
    const Floats ref8 = yb.read(size_t(8) * pf::kWoaYPitch);
    std::apply([&](auto... c) {
        auto one = [&](auto cand) {
            constexpr int WN = decltype(cand)::wn, WK = decltype(cand)::wk;
            auto run = [&](int M, int row) {
                pf::launch_dsv41_q5k_decode_cfg<WN, WK, true>(q, w.p, dx.p + size_t(row) * pf::kWoaXPitch, yc.p, M,
                                                              N, K, G, pf::kWoaXPitch, pf::kWoaYPitch);
            };
            m_invariance(q, run, yc.p, pf::kWoaYPitch, pf::kWoaYPitch, "wo_a");
            run(8, 0);
            const Acc a = compare(yc.read(size_t(8) * pf::kWoaYPitch), ref8);
            check(a.cos >= 0.999999, "wo_a cosine");
            if (WK == 16) check(a.exact, "wo_a WG_K=16 is 0-ULP vs Wave-20N");
            for (int M : {1, 6}) {
                const auto [tb, tc] = abba(q, [&] { base(M); }, [&] { run(M, 0); });
                table.push_back({"wo_a(grp)", WN, WK, M, tb, tc, a.exact, a.cos, a.max_abs});
            }
        };
        (one(c), ...);
    }, WoaCands{});
    // Shipped entry point: exact_order is 0-ULP to the Wave-20N path for every M.
    for (bool exact : {true, false})
        for (int M = 1; M <= 8; ++M) {
            base(M);
            q.fill(yc.p, -777.0f, size_t(8) * pf::kWoaYPitch).wait_and_throw();
            check(pf::try_launch_dsv41_q5k_grouped_woa_decode(q, w.p, dx.p, yc.p, M, exact), "woa entry");
            const Acc a = compare(yc.read(size_t(M) * pf::kWoaYPitch), yb.read(size_t(M) * pf::kWoaYPitch));
            check(exact ? a.exact : a.cos >= 0.999999, "woa entry parity vs Wave-20N");
        }
    check(!pf::try_launch_dsv41_q5k_grouped_woa_decode(q, w.p, dx.p, yc.p, 9), "woa M=9");
    check(!pf::try_launch_dsv41_q5k_grouped_woa_decode(q, w.p, dx.p, dx.p, 1), "woa aliasing");
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(0x20f);
    woa_tests(q, rng);
    dense_tests(q, rng);
    std::printf("\n%-10s %4s %4s %2s %10s %10s %8s %5s %12s %10s\n", "shape", "WG_N", "WG_K", "M", "w20n_us",
                "w20o_us", "speedup", "exact", "cosine", "max_abs");
    for (const auto& r : table)
        std::printf("%-10s %4d %4d %2d %10.2f %10.2f %8.3fx %5s %12.9f %10.3g\n", r.label.c_str(), r.wn, r.wk, r.M,
                    r.base, r.cand, r.base / r.cand, r.exact ? "yes" : "no", r.cos, r.max_abs);
    std::printf("M-invariance rows memcmp==0: %d/%d\n", parity_ok, parity_rows);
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
        std::fprintf(stderr, "Wave-20O FAIL: %s\n", e.what());
        return 1;
    }
}
