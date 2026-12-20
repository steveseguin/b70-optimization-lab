// Wave-24G Track B: native BF16 dense Lossless and Balanced verification.
#include "gguf.hpp"
#include "deepseek41_bf16_dense.hpp"
#include "deepseek41_graph.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace b70;
constexpr int XP = 32768, YP = 8192, GN = 1024, GK = 4096, EMBD = 5120;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

#ifdef B70_SHARED_HOST_ONLY
void cpu_tests() {
    namespace d = dsv41_bf16_dense;
    static_assert(d::groups == 8 && d::group_n == 1024 && d::group_k == 4096);
    static_assert(d::x_pitch == 32768 && d::y_pitch == 8192);
    static_assert(d::weight_bytes == size_t(64) << 20);
    require(ggml_row_bytes(GGML_BF16, 4096) == 8192, "BF16 row bytes");
    for (int m = 1; m <= 8; ++m) {
        for (int g = 0; g < 8; ++g) {
            const size_t x = size_t(m - 1) * d::x_pitch + g * d::group_k;
            const size_t y = size_t(m - 1) * d::y_pitch + g * d::group_n;
            require(x + d::group_k <= size_t(m) * d::x_pitch, "host input offset");
            require(y + d::group_n <= size_t(m) * d::y_pitch, "host output offset");
        }
    }
    std::puts("CPU_W24G_BF16_GUARD_PASS offsets=64");
}
#else

template<class T>
struct DeviceBuffer {
    sycl::queue q;
    T* p = nullptr;
    size_t count = 0;
    DeviceBuffer(sycl::queue queue, size_t n) : q(std::move(queue)), count(n) {
        p = sycl::malloc_device<T>(count, q);
        if (!p) throw std::runtime_error("device allocation failed");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { q.wait_and_throw(); sycl::free(p, q); }
    std::vector<T> read() {
        std::vector<T> host(count);
        q.memcpy(host.data(), p, count * sizeof(T)).wait_and_throw();
        return host;
    }
};

DevWeight weight(uint8_t* p, int n, int k) {
    return {p, GGML_BF16, n, k, 1, ggml_row_bytes(GGML_BF16, k), 0, size_t(n) * ggml_row_bytes(GGML_BF16, k)};
}

std::vector<uint16_t> make_weights(size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    std::vector<uint16_t> w(n);
    for (auto& v : w) v = uint16_t(std::bit_cast<uint32_t>(dist(rng)) >> 16);
    return w;
}

std::vector<float> make_input(size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    std::vector<float> x(n);
    for (auto& v : x) v = dist(rng);
    return x;
}

void baseline_dense(sycl::queue& q, const DevWeight& w, const float* x, float* y, int m) {
    dsv41_graph_detail::project_dense_bf16(q, GGML_BF16, w.ptr, w.N, w.K, x, y, m, false);
}

struct RefGemmKernel {
    const uint16_t* W;
    const float* X;
    float* Y;
    int M, N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_id(0));
        if (i >= M * N) return;
        const int m = i / N, n = i - m * N;
        const uint16_t* w = W + size_t(n) * K;
        const float* x = X + size_t(m) * K;
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum = mac(sum, bf16_bits_to_f32(w[k]), x[k]);
        Y[i] = sum;
    }
};

struct RefWoaKernel {
    const uint16_t* W;
    const float* X;
    float* Y;
    int M;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_id(0));
        if (i >= M * YP) return;
        const int m = i / YP, n = i - m * YP;
        const int g = n / GN, local = n - g * GN;
        const uint16_t* w = W + size_t(n) * GK;
        const float* x = X + size_t(m) * XP + g * GK;
        float sum = 0.0f;
        for (int k = 0; k < GK; ++k) sum = mac(sum, bf16_bits_to_f32(w[k]), x[k]);
        Y[size_t(m) * YP + g * GN + local] = sum;
    }
};

void reference_gemm(sycl::queue& q, const DevWeight& w, const float* x, float* y, int m) {
    const size_t total = size_t(m) * w.N;
    q.parallel_for(sycl::nd_range<1>((total + 15) / 16 * 16, 16),
                   RefGemmKernel{reinterpret_cast<const uint16_t*>(w.ptr), x, y, m, w.N, w.K});
}

void reference_woa(sycl::queue& q, const DevWeight& w, const float* x, float* y, int m) {
    const size_t total = size_t(m) * YP;
    q.parallel_for(sycl::nd_range<1>((total + 15) / 16 * 16, 16),
                   RefWoaKernel{reinterpret_cast<const uint16_t*>(w.ptr), x, y, m});
}

template<class A, class B>
std::array<double, 3> abba(sycl::queue& q, A a, B b) {
    auto sample = [&](auto launch) {
        launch();
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int iterations = 8;
        for (int i = 0; i < iterations; ++i) launch();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iterations;
    };
    const double a1 = sample(a), b1 = sample(b), b2 = sample(b), a2 = sample(a);
    const double base = (a1 + a2) * 0.5, candidate = (b1 + b2) * 0.5;
    return {base, candidate, base / candidate};
}

void print_abba(const char* op, int m, const std::array<double, 3>& t) {
    std::printf("ABBA op=%s M=%d base_us=%.3f candidate_us=%.3f speedup=%.4fx\n",
                op, m, t[0], t[1], t[2]);
}

double max_abs(const std::vector<float>& a, const std::vector<float>& b, int m, int n) {
    double v = 0.0;
    for (int i = 0; i < m * n; ++i) v = std::max(v, std::abs(double(a[i]) - double(b[i])));
    return v;
}

struct LosslessTest {
    sycl::queue q;
    DeviceBuffer<uint8_t> wa, wb;
    DeviceBuffer<float> attn, cat, out, grp_in, grp_out, one_cat, one_out;
    DevWeight woa, wob;
    size_t parity_values = 0, row_values = 0;

    LosslessTest(sycl::queue queue, std::mt19937& rng) : q(std::move(queue)),
        wa(q, size_t(YP) * GK * 2), wb(q, size_t(EMBD) * YP * 2),
        attn(q, size_t(256) * XP), cat(q, size_t(256) * YP), out(q, size_t(256) * EMBD),
        grp_in(q, size_t(256) * GK), grp_out(q, size_t(256) * GN), one_cat(q, YP), one_out(q, EMBD) {
        const auto a = make_weights(wa.count / 2, rng);
        const auto b = make_weights(wb.count / 2, rng);
        const auto x = make_input(attn.count, rng);
        q.memcpy(wa.p, a.data(), a.size() * 2).wait_and_throw();
        q.memcpy(wb.p, b.data(), b.size() * 2).wait_and_throw();
        q.memcpy(attn.p, x.data(), x.size() * sizeof(float)).wait_and_throw();
        woa = weight(wa.p, YP, GK);
        wob = weight(wb.p, EMBD, YP);
    }

    void original(int m) {
        VerifyScope scope(true);
        dsv41_graph_detail::project_attn_out_dense(q, woa, wob, attn.p, grp_in.p, grp_out.p,
                                                   cat.p, out.p, m, false);
    }
    void candidate(int m) {
        VerifyScope scope(true);
        require(launch_dsv41_lossless_strided_woa_1launch_bf16(q, woa.ptr, attn.p, cat.p, m),
                "Lossless one-launch declined");
        baseline_dense(q, wob, cat.p, out.p, m);
    }
    void sliced(int m) {
        VerifyScope scope(true);
        require(dsv41_lossless_pf_slice::try_launch_sliced_strided_woa_lossless(
                    q, GGML_BF16, woa.ptr, woa.row_bytes, woa.K, woa.N, attn.p, cat.p, m, false, true),
                "Lossless sliced launcher declined");
        baseline_dense(q, wob, cat.p, out.p, m);
    }
    std::pair<std::vector<float>, std::vector<float>> capture(int m) {
        q.memset(cat.p, 0xff, cat.count * sizeof(float));
        q.memset(out.p, 0xff, out.count * sizeof(float));
        if (m <= 8) candidate(m); else sliced(m);
        return {cat.read(), out.read()};
    }
    std::pair<std::vector<float>, std::vector<float>> capture_original(int m) {
        q.memset(cat.p, 0xff, cat.count * sizeof(float));
        q.memset(out.p, 0xff, out.count * sizeof(float));
        original(m);
        return {cat.read(), out.read()};
    }
    void compare(int m, const std::pair<std::vector<float>, std::vector<float>>& ref,
                 const std::pair<std::vector<float>, std::vector<float>>& got, const char* label) {
        const size_t cb = size_t(m) * YP * sizeof(float), ob = size_t(m) * EMBD * sizeof(float);
        if (std::memcmp(ref.first.data(), got.first.data(), cb) ||
            std::memcmp(ref.second.data(), got.second.data(), ob)) {
            for (int i = 0; i < m * YP; ++i) if (ref.first[i] != got.first[i]) {
                std::fprintf(stderr, "%s M=%d cat[%d] ref=%08x got=%08x\n", label, m, i,
                             std::bit_cast<uint32_t>(ref.first[i]), std::bit_cast<uint32_t>(got.first[i]));
                break;
            }
            throw std::runtime_error(std::string(label) + " 0-ULP mismatch");
        }
        parity_values += size_t(m) * (YP + EMBD);
    }
    void run() {
        for (int m = 1; m <= 8; ++m) {
            const auto ref = capture_original(m);
            const auto got = capture(m);
            compare(m, ref, got, "project_attn_out_dense");
            for (int row = 0; row < m; ++row) {
                {
                    VerifyScope scope(true);
                    require(launch_dsv41_lossless_strided_woa_1launch_bf16(
                                q, woa.ptr, attn.p + size_t(row) * XP, one_cat.p, 1), "row M=1 declined");
                    baseline_dense(q, wob, one_cat.p, one_out.p, 1);
                }
                const auto rc = one_cat.read();
                const auto ro = one_out.read();
                require(!std::memcmp(rc.data(), got.first.data() + size_t(row) * YP, YP * sizeof(float)) &&
                        !std::memcmp(ro.data(), got.second.data() + size_t(row) * EMBD, EMBD * sizeof(float)),
                        "row invariance");
                row_values += YP + EMBD;
            }
            std::printf("LOSSLESS_PARITY M=%d memcmp=0 row_invariant=1\n", m);
            print_abba("lossless_project", m, abba(q, [&] { original(m); }, [&] { candidate(m); }));
        }
        for (int m : {9, 16, 33, 256}) {
            const auto ref = capture_original(m);
            const auto got = capture(m);
            compare(m, ref, got, "sliced project_attn_out_dense");
            std::printf("LOSSLESS_SLICE M=%d memcmp=0\n", m);
        }
        std::printf("LOSSLESS_PASS widths=12 parity_values=%zu row_values=%zu memcmp=0\n", parity_values, row_values);
    }
};

struct BalancedTest {
    sycl::queue q;
    std::mt19937& rng;
    std::map<std::string, double> enabled;
    BalancedTest(sycl::queue queue, std::mt19937& r) : q(std::move(queue)), rng(r) {}

    void record_policy(const std::string& op, int m, const std::array<double, 3>& t) {
        if (m >= 2) enabled[op + ":" + std::to_string(m)] = t[2];
    }

    void gemm_case(const char* name, int n, int k) {
        DeviceBuffer<uint8_t> w(q, size_t(n) * k * 2);
        DeviceBuffer<float> x(q, size_t(8) * k), scratch(q, size_t(2) * 8 * k / 2), y(q, size_t(8) * n), ref(q, size_t(8) * n);
        const auto wh = make_weights(w.count / 2, rng);
        const auto xh = make_input(x.count, rng);
        q.memcpy(w.p, wh.data(), wh.size() * 2).wait_and_throw();
        q.memcpy(x.p, xh.data(), xh.size() * sizeof(float)).wait_and_throw();
        const auto dw = weight(w.p, n, k);
        reference_gemm(q, dw, x.p, ref.p, 8);
        const auto rh = ref.read();
        for (int m = 2; m <= 8; ++m) {
            q.memset(y.p, 0xff, y.count * sizeof(float));
            require(try_launch_bf16_xmx_gemm_m8(q, w.p, x.p, scratch.p, y.p, m, n, k), "BF16 GEMM declined");
            const auto yh = y.read();
            const double error = max_abs(rh, yh, m, n);
            std::printf("ACCURACY op=%s M=%d max_abs=%.9g\n", name, m, error);
            require(error < 5e-4, "BF16 GEMM accuracy");
            const auto t = abba(q, [&] { baseline_dense(q, dw, x.p, y.p, m); },
                                [&] { require(try_launch_bf16_xmx_gemm_m8(q, w.p, x.p, scratch.p, y.p, m, n, k), "bench GEMM"); });
            print_abba(name, m, t);
            record_policy(name, m, t);
        }
    }

    void dual_case(int nq) {
        constexpr int nkv = 512, k = 5120;
        const std::string name = "dual_qkv_" + std::to_string(nq);
        DeviceBuffer<uint8_t> wq(q, size_t(nq) * k * 2), wk(q, size_t(nkv) * k * 2);
        DeviceBuffer<float> x(q, size_t(8) * k), scratch(q, size_t(8) * k),
            qa(q, size_t(8) * nq), kv(q, size_t(8) * nkv), qr(q, size_t(8) * nq), kr(q, size_t(8) * nkv);
        const auto qh = make_weights(wq.count / 2, rng), kh = make_weights(wk.count / 2, rng);
        const auto xh = make_input(x.count, rng);
        q.memcpy(wq.p, qh.data(), qh.size() * 2).wait_and_throw();
        q.memcpy(wk.p, kh.data(), kh.size() * 2).wait_and_throw();
        q.memcpy(x.p, xh.data(), xh.size() * sizeof(float)).wait_and_throw();
        const auto dq = weight(wq.p, nq, k), dk = weight(wk.p, nkv, k);
        reference_gemm(q, dq, x.p, qr.p, 8);
        reference_gemm(q, dk, x.p, kr.p, 8);
        const auto qref = qr.read(), kref = kr.read();
        auto baseline = [&](int m) { baseline_dense(q, dq, x.p, qa.p, m); baseline_dense(q, dk, x.p, kv.p, m); };
        auto candidate = [&](int m) {
            require(try_launch_bf16_xmx_dual_qkv(q, wq.p, wk.p, x.p, scratch.p, qa.p, kv.p, m, nq, nkv, k),
                    "BF16 dual QKV declined");
        };
        for (int m = 2; m <= 8; ++m) {
            q.memset(qa.p, 0xff, qa.count * sizeof(float));
            q.memset(kv.p, 0xff, kv.count * sizeof(float));
            candidate(m);
            const auto qgot = qa.read(), kg = kv.read();
            const double error = std::max(max_abs(qref, qgot, m, nq), max_abs(kref, kg, m, nkv));
            std::printf("ACCURACY op=%s M=%d max_abs=%.9g\n", name.c_str(), m, error);
            require(error < 5e-4, "BF16 dual accuracy");
            const auto t = abba(q, [&] { baseline(m); }, [&] { candidate(m); });
            print_abba(name.c_str(), m, t);
            record_policy(name, m, t);
        }
    }

    void woa_case() {
        DeviceBuffer<uint8_t> w(q, size_t(YP) * GK * 2);
        DeviceBuffer<float> x(q, size_t(8) * XP), scratch(q, size_t(8) * XP), y(q, size_t(8) * YP), ref(q, size_t(8) * YP),
            gi(q, size_t(8) * GK), go(q, size_t(8) * GN);
        const auto wh = make_weights(w.count / 2, rng);
        const auto xh = make_input(x.count, rng);
        q.memcpy(w.p, wh.data(), wh.size() * 2).wait_and_throw();
        q.memcpy(x.p, xh.data(), xh.size() * sizeof(float)).wait_and_throw();
        const auto dw = weight(w.p, YP, GK);
        reference_woa(q, dw, x.p, ref.p, 8);
        const auto rh = ref.read();
        auto legacy = [&](int m) {
            VerifyScope scope(true);
            for (int g = 0; g < 8; ++g) {
                auto wg = dw;
                wg.ptr = w.p + size_t(g) * GN * GK * 2;
                wg.N = GN;
                if (m == 1) baseline_dense(q, wg, x.p + g * GK, y.p + g * GN, 1);
                else {
                    dsv41_attn::extract_wo_a_group_in(q, x.p, gi.p, m, g);
                    baseline_dense(q, wg, gi.p, go.p, m);
                    dsv41_attn::insert_wo_a_group_out(q, go.p, y.p, m, g);
                }
            }
        };
        auto exact = [&](int m) {
            VerifyScope scope(true);
            require(launch_dsv41_lossless_strided_woa_1launch_bf16(q, w.p, x.p, y.p, m), "exact wo_a declined");
        };
        auto dpas = [&](int m) {
            require(try_launch_bf16_xmx_strided_wo_a(q, w.p, x.p, scratch.p, y.p, m), "DPAS wo_a declined");
        };
        for (int m = 1; m <= 8; ++m) {
            q.memset(y.p, 0xff, y.count * sizeof(float));
            dpas(m);
            const auto yh = y.read();
            const double error = max_abs(rh, yh, m, YP);
            std::printf("ACCURACY op=woa_dpas M=%d max_abs=%.9g\n", m, error);
            require(error < 5e-4, "BF16 wo_a accuracy");
            print_abba("woa_legacy", m, abba(q, [&] { legacy(m); }, [&] { dpas(m); }));
            const auto t = abba(q, [&] { exact(m); }, [&] { dpas(m); });
            print_abba("woa_lossless", m, t);
            record_policy("woa", m, t);
        }
    }

    void run() {
        dual_case(1280);
        dual_case(1536);
        gemm_case("wq_b_k1280", 32768, 1280);
        gemm_case("wq_b_k1536", 32768, 1536);
        gemm_case("wo_b", 5120, 8192);
        woa_case();
        int failures = 0, selected_cells = 0;
        for (const auto& [cell, ratio] : enabled) {
            const int m = std::stoi(cell.substr(cell.rfind(':') + 1));
            const std::string op = cell.substr(0, cell.rfind(':'));
            bool selected = false;
            if (op == "woa") selected = dsv41_bf16_dense::use_strided_woa(m);
            else if (op.starts_with("dual_qkv_")) {
                const int nq = std::stoi(op.substr(9));
                selected = dsv41_bf16_dense::use_dual_qkv(m, nq, 512, 5120);
            } else if (op == "wo_b") selected = dsv41_bf16_dense::use_gemm(m, 5120, 8192);
            else if (op == "wq_b_k1280") selected = dsv41_bf16_dense::use_gemm(m, 32768, 1280);
            else if (op == "wq_b_k1536") selected = dsv41_bf16_dense::use_gemm(m, 32768, 1536);
            if (selected) ++selected_cells;
            if (selected && ratio < 1.10) {
                std::fprintf(stderr, "POLICY_FAIL cell=%s speedup=%.4fx\n", cell.c_str(), ratio);
                ++failures;
            }
        }
        require(failures == 0, "enabled DPAS cells below 1.10x");
        std::printf("DPAS_POLICY_PASS enabled_cells=%d min_speedup=1.10x\n", selected_cells);
    }
};

void gpu_tests() {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
            device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (2ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0");
    sycl::queue q(device, sycl::property::queue::in_order{});
    std::mt19937 rng(0x24b16);
    LosslessTest(q, rng).run();
    BalancedTest(q, rng).run();
    q.wait_and_throw();
    std::puts("GPU_W24G_BF16_PASS");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "CPU build takes no arguments");
    cpu_tests();
#else
    require(argc == 2 && std::strcmp(argv[1], "--gpu") == 0, "device execution requires --gpu");
    gpu_tests();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
