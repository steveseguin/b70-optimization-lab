// Wave-24H Track A: Muse bf16x2 K-split parity, policy, and Card-5 ABBA gate.
#include "../src/models/xe2_q4k_muse_bf16x2_dpas.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace bf = b70::q4k_muse_bf16x2;
int checks = 0;

void require(bool ok, const std::string& what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

[[maybe_unused]] void host_tests() {
    struct Win { int op, m, n, k, ks; }; // op: 0=project, 1=gate_up, 2=project4
    static constexpr Win wins[] = {
        {0,8,202048,6656,1},
        {0,6,6656,19968,2},{0,7,6656,19968,2},{0,8,6656,19968,2},
        {0,6,3328,19968,4},{0,7,3328,19968,4},{0,8,3328,19968,4},
        {0,4,1664,19968,8},{0,5,1664,19968,8},{0,6,1664,19968,8},{0,7,1664,19968,8},{0,8,1664,19968,8},
        {0,6,6656,4096,4},{0,7,6656,4096,4},{0,8,6656,4096,4},
        {0,7,3328,4096,8},{0,8,3328,4096,8},{0,7,1664,4096,8},{0,8,1664,4096,8},
        {0,6,4096,6656,8},{0,7,4096,6656,8},{0,8,4096,6656,8},
        {0,6,2048,6656,8},{0,7,2048,6656,8},{0,8,2048,6656,8},{0,8,1024,6656,8},
        {2,5,8704,6656,2},{2,6,8704,6656,2},{2,7,8704,6656,2},{2,8,8704,6656,2},
        {2,5,4352,6656,4},{2,6,4352,6656,4},{2,7,4352,6656,4},{2,8,4352,6656,4},
        {2,7,2304,6656,8},{2,8,2304,6656,8},
        {1,6,19968,6656,1},{1,7,19968,6656,1},{1,8,19968,6656,1},
        {1,7,9984,6656,2},{1,8,9984,6656,2},
        {1,5,5120,6656,4},{1,6,5120,6656,4},{1,7,5120,6656,4},{1,8,5120,6656,4},
        {1,5,4992,6656,4},{1,6,4992,6656,4},{1,7,4992,6656,4},{1,8,4992,6656,4},
        {1,5,4864,6656,4},{1,6,4864,6656,4},{1,7,4864,6656,4},{1,8,4864,6656,4},
    };
    static_assert(std::size(wins) == 53);
    auto expected = [](int op, int m, int n, int k) {
        for (const auto& w : wins) if (w.op == op && w.m == m && w.n == n && w.k == k) return w.ks;
        return 0;
    };
    static_assert(bf::kMaxPartialsFloats == 327680);
    for (int m = -1; m <= 9; ++m) {
        for (int n : {1, 1664, 4992, 9984, 19968, 202048}) {
            for (int k : {0, 255, 256, 4096, 6656, 19968}) {
                const bool project = bf::valid_k(k) && m <= 8 &&
                    ((m >= 6 && n >= 19968) || (m == 8 && n >= 9984));
                const bool gate = bf::valid_k(k) && m >= 6 && m <= 8 && n >= 19968;
                const bool project4 = bf::valid_k(k) && m == 8 && n >= 8704;
                require(bf::choose_project_ks(m, n, k, false) == (project ? 1 : 0), "project fallback");
                require(bf::choose_gate_up_ks(m, n, k, false) == (gate ? 1 : 0), "gate fallback");
                require(bf::choose_project4_ks(m, n, k, false) == (project4 ? 1 : 0), "project4 fallback");
                for (bool on : {false, true}) {
                    const int p = bf::choose_project_ks(m, n, k, on);
                    const int g = bf::choose_gate_up_ks(m, n, k, on);
                    const int p4 = bf::choose_project4_ks(m, n, k, on);
                    require((p == 0 || p == 1 || p == 2 || p == 4 || p == 8), "project KS domain");
                    require((g == 0 || g == 1 || g == 2 || g == 4 || g == 8), "gate KS domain");
                    require((p4 == 0 || p4 == 1 || p4 == 2 || p4 == 4 || p4 == 8), "project4 KS domain");
                    if (m >= 4 && m <= 8 && k > 0) {
                        if (p > 1) require(size_t(p) * m * size_t(n) <= bf::kMaxPartialsFloats, "project capacity");
                        if (g > 1) require(size_t(2) * g * m * size_t(n) <= bf::kMaxPartialsFloats, "gate capacity");
                        if (p4 > 1) require(size_t(p4) * m * size_t(n) <= bf::kMaxPartialsFloats, "project4 capacity");
                    }
                }
            }
        }
    }
    const std::array<int, 3> head_n{202048, 101024, 50512};
    const std::array<int, 3> down_n{6656, 3328, 1664};
    const std::array<int, 3> wq_n{4096, 2048, 1024};
    const std::array<int, 3> p4_total{8704, 4352, 2304};
    const std::array<int, 5> gate_n{19968, 9984, 5120, 4992, 4864};
    for (int m = 4; m <= 8; ++m) {
        for (int n : head_n) {
            const int ks = bf::choose_project_ks(m, n, 6656);
            require(ks == expected(0, m, n, 6656), "head measured policy");
            if (ks > 1) require(size_t(ks) * m * n <= bf::kMaxPartialsFloats, "head capacity");
        }
        for (int n : down_n) {
            for (int k : {19968, 4096}) {
                const int ks = bf::choose_project_ks(m, n, k);
                require(ks == expected(0, m, n, k), "down/wo measured policy");
                if (ks > 1) require(size_t(ks) * m * n <= bf::kMaxPartialsFloats, "down/wo capacity");
            }
        }
        for (int n : wq_n) {
            const int ks = bf::choose_project_ks(m, n, 6656);
            require(ks == expected(0, m, n, 6656), "wq measured policy");
            if (ks > 1) require(size_t(ks) * m * n <= bf::kMaxPartialsFloats, "wq capacity");
        }
        for (int n : p4_total) {
            const int ks = bf::choose_project4_ks(m, n, 6656);
            require(ks == expected(2, m, n, 6656), "project4 measured policy");
            if (ks > 1) require(size_t(ks) * m * n <= bf::kMaxPartialsFloats, "project4 real capacity");
        }
        for (int n : gate_n) {
            const int ks = bf::choose_gate_up_ks(m, n, 6656);
            require(ks == expected(1, m, n, 6656), "gate measured policy");
            if (ks > 1) require(size_t(2) * ks * m * n <= bf::kMaxPartialsFloats, "gate real capacity");
        }
    }
    std::printf("HOST_W24H_KSPLIT_PASS checks=%d kMaxPartialsFloats=%zu\n", checks, bf::kMaxPartialsFloats);
}
} // namespace

#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "xe2_q4k_uniform.hpp"
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>

namespace {
using b70::DevWeight;
using b70::GGML_Q4_K;
using bf::bf16;

template<class T>
struct DeviceBuffer {
    sycl::queue& q;
    T* p = nullptr;
    size_t count;
    DeviceBuffer(sycl::queue& queue, size_t n) : q(queue), count(n) {
        p = sycl::malloc_device<T>(count, q);
        if (!p) throw std::runtime_error("device allocation failed");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        q.wait();
        sycl::free(p, q);
    }
    std::vector<T> read() {
        std::vector<T> host(count);
        q.memcpy(host.data(), p, count * sizeof(T)).wait_and_throw();
        return host;
    }
};

std::vector<uint8_t> make_weights(int n, int k, uint32_t seed) {
    const size_t blocks = size_t(k / 256);
    std::vector<uint8_t> bytes(size_t(n) * blocks * 144);
    for (int row = 0; row < n; ++row) {
        for (size_t b = 0; b < blocks; ++b) {
            uint32_t* block = reinterpret_cast<uint32_t*>(bytes.data() + (size_t(row) * blocks + b) * 144);
            block[0] = 0x00003800u; // d=2^-8, dmin=0
            block[1] = 0x01010101u;
            block[2] = 0;
            block[3] = 0x01010101u;
            for (int j = 0; j < 32; ++j) {
                const uint32_t mix = seed + uint32_t(row) * 0x9e3779b9u + uint32_t(b) * 0x85ebca6bu + uint32_t(j);
                block[4 + j] = 0x76543210u ^ (mix * 0x27d4eb2fu);
            }
        }
    }
    return bytes;
}

std::vector<float> make_input(int m, int k) {
    std::vector<float> x(size_t(m) * k);
    uint32_t state = 0x12345678u + uint32_t(k);
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = (int(state >> 16) - 32768) * (0.01f / 32768.0f);
    }
    return x;
}

DevWeight weight(DeviceBuffer<uint8_t>& buffer, int n, int k) {
    return {buffer.p, GGML_Q4_K, n, k, 1, b70::ggml_row_bytes(GGML_Q4_K, k), 0,
            size_t(n) * b70::ggml_row_bytes(GGML_Q4_K, k)};
}

void upload_weights(sycl::queue& q, DeviceBuffer<uint8_t>& dst, int n, int k, uint32_t seed) {
    const auto host = make_weights(n, k, seed);
    require(host.size() == dst.count, "weight allocation");
    q.memcpy(dst.p, host.data(), host.size()).wait_and_throw();
}

void launch_project(sycl::queue& q, const uint8_t* w, const float* x, bf16* packed, float* sums,
                    float* partials, float* y, int n, int k, int m, int ks) {
    bf::split(q, x, packed, sums, m, k);
    auto run = [&]<int M>() {
        switch (ks) {
            case 1: return bf::detail::project_impl<M, 8, 1>(q, w, packed, sums, y, n, k);
            case 2: return bf::detail::project_impl<M, 8, 2>(q, w, packed, sums, y, n, k, partials);
            case 4: return bf::detail::project_impl<M, 8, 4>(q, w, packed, sums, y, n, k, partials);
            case 8: return bf::detail::project_impl<M, 8, 8>(q, w, packed, sums, y, n, k, partials);
            default: throw std::invalid_argument("test project KS");
        }
    };
    switch (m) {
        case 4: return run.template operator()<4>();
        case 5: return run.template operator()<5>();
        case 6: return run.template operator()<6>();
        case 7: return run.template operator()<7>();
        case 8: return run.template operator()<8>();
        default: throw std::invalid_argument("test project M");
    }
}

void launch_project4(sycl::queue& q, const uint8_t* const (&w)[4], const float* x, bf16* packed, float* sums,
                     float* partials, float* const (&y)[4], const int* n, int k, int m, int ks) {
    const int widths[4] = {n[0], n[1], n[2], n[3]};
    bf::split(q, x, packed, sums, m, k);
    auto run = [&]<int M>() {
        switch (ks) {
            case 1: return bf::detail::project4_impl<M, 8, 1>(q, w, packed, sums, y, widths, k);
            case 2: return bf::detail::project4_impl<M, 8, 2>(q, w, packed, sums, y, widths, k, partials);
            case 4: return bf::detail::project4_impl<M, 8, 4>(q, w, packed, sums, y, widths, k, partials);
            case 8: return bf::detail::project4_impl<M, 8, 8>(q, w, packed, sums, y, widths, k, partials);
            default: throw std::invalid_argument("test project4 KS");
        }
    };
    switch (m) {
        case 4: return run.template operator()<4>();
        case 5: return run.template operator()<5>();
        case 6: return run.template operator()<6>();
        case 7: return run.template operator()<7>();
        case 8: return run.template operator()<8>();
        default: throw std::invalid_argument("test project4 M");
    }
}

void launch_gate(sycl::queue& q, const uint8_t* g, const uint8_t* u, const float* x, bf16* packed, float* sums,
                 float* partials, float* y, int n, int k, int m, int ks) {
    bf::split(q, x, packed, sums, m, k);
    auto run = [&]<int M>() {
        switch (ks) {
            case 1: return bf::detail::gate_up_impl<M, 8, 1>(q, g, u, packed, sums, y, n, k);
            case 2: return bf::detail::gate_up_impl<M, 8, 2>(q, g, u, packed, sums, y, n, k, partials);
            case 4: return bf::detail::gate_up_impl<M, 8, 4>(q, g, u, packed, sums, y, n, k, partials);
            case 8: return bf::detail::gate_up_impl<M, 8, 8>(q, g, u, packed, sums, y, n, k, partials);
            default: throw std::invalid_argument("test gate KS");
        }
    };
    switch (m) {
        case 4: return run.template operator()<4>();
        case 5: return run.template operator()<5>();
        case 6: return run.template operator()<6>();
        case 7: return run.template operator()<7>();
        case 8: return run.template operator()<8>();
        default: throw std::invalid_argument("test gate M");
    }
}

double max_difference(const std::vector<float>& a, const std::vector<float>& b, size_t count) {
    double result = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        result = std::max(result, std::abs(double(a[i]) - double(b[i])));
    }
    return result;
}

struct Accuracy {
    sycl::queue& q;
    double max_abs = 0.0;
    int failures = 0;
    void compare(const char* op, int m, int n, int k, int ks, double value) {
        max_abs = std::max(max_abs, value);
        if (!(value < 5e-4)) ++failures;
        std::printf("PARITY op=%s M=%d N=%d K=%d KS=%d max_abs=%.9g %s\n",
                    op, m, n, k, ks, value, value < 5e-4 ? "OK" : "FAIL");
    }
};

void accuracy_tests(sycl::queue& q) {
    constexpr int N = 130;
    const int widths[4] = {130, 34, 66, 98};
    Accuracy acc{q};
    for (int k : {4096, 6656, 19968}) {
        DeviceBuffer<uint8_t> w(q, size_t(N) * (k / 256) * 144), g(q, w.count), u(q, w.count);
        std::array<DeviceBuffer<uint8_t>*, 4> wb;
        std::array<std::unique_ptr<DeviceBuffer<uint8_t>>, 4> owned;
        for (int j = 0; j < 4; ++j) {
            owned[j] = std::make_unique<DeviceBuffer<uint8_t>>(q, size_t(widths[j]) * (k / 256) * 144);
            wb[j] = owned[j].get();
            upload_weights(q, *wb[j], widths[j], k, 20 + j);
        }
        upload_weights(q, w, N, k, 1);
        upload_weights(q, g, N, k, 2);
        upload_weights(q, u, N, k, 3);
        DeviceBuffer<float> x(q, size_t(8) * k), packed_sums(q, 8 * (k / 256));
        DeviceBuffer<bf16> packed(q, size_t(16) * k);
        DeviceBuffer<float> partials(q, bf::kMaxPartialsFloats);
        const auto hx = make_input(8, k);
        q.memcpy(x.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        auto wg = weight(w, N, k), gg = weight(g, N, k), ug = weight(u, N, k);
        DeviceBuffer<float> y(q, size_t(8) * N), ref(q, y.count);
        std::array<DeviceBuffer<float>*, 4> y4, r4;
        std::array<std::unique_ptr<DeviceBuffer<float>>, 4> yowned, rowned;
        for (int j = 0; j < 4; ++j) {
            yowned[j] = std::make_unique<DeviceBuffer<float>>(q, size_t(8) * widths[j]);
            rowned[j] = std::make_unique<DeviceBuffer<float>>(q, size_t(8) * widths[j]);
            y4[j] = yowned[j].get(); r4[j] = rowned[j].get();
        }
        for (int m = 4; m <= 8; ++m) {
            b70::q4k_uniform::project(q, wg, x.p, ref.p, m, ::b70::prof_emit);
            const auto reference = ref.read();
            b70::q4k_uniform::gate_up_swiglu(q, gg, ug, x.p, ref.p, m, ::b70::prof_emit);
            const auto gate_reference = ref.read();
            const DevWeight* w4[4] = {nullptr, nullptr, nullptr, nullptr};
            DevWeight descriptors[4] = {weight(*wb[0], widths[0], k), weight(*wb[1], widths[1], k),
                                       weight(*wb[2], widths[2], k), weight(*wb[3], widths[3], k)};
            for (int j = 0; j < 4; ++j) w4[j] = &descriptors[j];
            float* yp[4] = {y4[0]->p, y4[1]->p, y4[2]->p, y4[3]->p};
            float* rp[4] = {r4[0]->p, r4[1]->p, r4[2]->p, r4[3]->p};
            b70::q4k_uniform::project4(q, w4, x.p, rp, m, ::b70::prof_emit);
            std::array<std::vector<float>, 4> reference4;
            for (int j = 0; j < 4; ++j) reference4[j] = r4[j]->read();
            for (int ks : {1, 2, 4, 8}) {
                launch_project(q, w.p, x.p, packed.p, packed_sums.p, partials.p, y.p, N, k, m, ks);
                const auto got = y.read();
                acc.compare("project", m, N, k, ks, max_difference(reference, got, size_t(m) * N));
                launch_gate(q, g.p, u.p, x.p, packed.p, packed_sums.p, partials.p, y.p, N, k, m, ks);
                const auto gate_got = y.read();
                acc.compare("gate_up", m, N, k, ks, max_difference(gate_reference, gate_got, size_t(m) * N));
                const uint8_t* raw4[4] = {wb[0]->p, wb[1]->p, wb[2]->p, wb[3]->p};
                launch_project4(q, raw4, x.p, packed.p, packed_sums.p, partials.p, yp, widths, k, m, ks);
                double difference = 0.0;
                for (int j = 0; j < 4; ++j) {
                    const auto got4 = y4[j]->read();
                    difference = std::max(difference, max_difference(reference4[j], got4, size_t(m) * widths[j]));
                }
                acc.compare("project4", m, 328, k, ks, difference);
            }
        }
        if (k == 4096) {
            auto rejects = [&](auto launch) {
                bool caught = false;
                try { launch(); } catch (const std::invalid_argument&) { caught = true; }
                require(caught, "K-split runtime guard");
            };
            const uint8_t* raw4[4] = {wb[0]->p, wb[1]->p, wb[2]->p, wb[3]->p};
            float* yp[4] = {y4[0]->p, y4[1]->p, y4[2]->p, y4[3]->p};
            rejects([&] { bf::detail::project_impl<8, 8, 2>(q, w.p, packed.p, packed_sums.p, y.p, N, k); });
            rejects([&] { bf::detail::project_impl<8, 8, 8>(q, w.p, packed.p, packed_sums.p, y.p,
                                                             6656, k, partials.p); });
            const int large4[4] = {4096, 256, 256, 4096};
            rejects([&] { bf::detail::project4_impl<8, 8, 8>(q, raw4, packed.p, packed_sums.p, yp,
                                                              large4, k, partials.p); });
            rejects([&] { bf::detail::gate_up_impl<8, 8, 4>(q, g.p, u.p, packed.p, packed_sums.p, y.p,
                                                             19968, k, partials.p); });
            std::puts("KSPLIT_GUARDS_PASS");
        }
    }
    std::printf("MAX_ABS %.9g\nFAIL count=%d\n", acc.max_abs, acc.failures);
    if (acc.failures) throw std::runtime_error("accuracy failures");
    std::puts("GPU_W24H_KSPLIT_NUMERICS_PASS");
}

void toggle_test() {
    for (const char* value : {"0", "1"}) {
        setenv("B70_MUSE_BF16X2_KSPLIT", value, 1);
        const bool on = value[0] == '1';
        require(bf::ksplit_enabled() == on, "kill switch state");
        for (int m = 4; m <= 8; ++m) {
            require(bf::use_project(m, 6656, 19968) == (bf::choose_project_ks(m, 6656, 19968, on) > 0), "project toggle");
            require(bf::use_gate_up(m, 5120, 6656) == (bf::choose_gate_up_ks(m, 5120, 6656, on) > 0), "gate toggle");
            require(bf::use_project4(m, 4352, 6656) == (bf::choose_project4_ks(m, 4352, 6656, on) > 0), "project4 toggle");
        }
    }
    unsetenv("B70_MUSE_BF16X2_KSPLIT");
    std::puts("KSPLIT_TOGGLE_PASS");
}

template<class A, class B>
std::array<double, 3> abba(sycl::queue& q, A a, B b) {
    auto sample = [&](auto launch) {
        launch();
        q.wait_and_throw();
        const auto start = std::chrono::steady_clock::now();
        constexpr int iterations = 8;
        for (int i = 0; i < iterations; ++i) launch();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / iterations;
    };
    const double a1 = sample(a), b1 = sample(b), b2 = sample(b), a2 = sample(a);
    const double base = (a1 + a2) * 0.5, candidate = (b1 + b2) * 0.5;
    return {base, candidate, base / candidate};
}

void print_abba(const char* op, int m, int n, int k, int ks, const std::array<double, 3>& t, int& cells) {
    ++cells;
    std::printf("ABBA op=%s M=%d N=%d K=%d KS=%d uniform_us=%.3f ksplit_us=%.3f speedup=%.6f\n",
                op, m, n, k, ks, t[0], t[1], t[2]);
}

void bench_project(const char* op, int n, int k, const std::vector<int>& splits, int& cells) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
    DeviceBuffer<uint8_t> w(q, size_t(n) * (k / 256) * 144);
    DeviceBuffer<float> x(q, size_t(8) * k), sums(q, 8 * (k / 256)), y(q, size_t(8) * n);
    DeviceBuffer<bf16> packed(q, size_t(16) * k);
    DeviceBuffer<float> partials(q, bf::kMaxPartialsFloats);
    upload_weights(q, w, n, k, 100 + n + k);
    const auto hx = make_input(8, k);
    q.memcpy(x.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    auto descriptor = weight(w, n, k);
    for (int m = 4; m <= 8; ++m) {
        for (int ks : splits) {
            if (ks > 1 && size_t(ks) * m * n > bf::kMaxPartialsFloats) {
                std::printf("CAP_SKIP op=%s M=%d N=%d K=%d KS=%d\n", op, m, n, k, ks);
                continue;
            }
            auto uniform = [&] { b70::q4k_uniform::project(q, descriptor, x.p, y.p, m, ::b70::prof_emit); };
            auto candidate = [&] { launch_project(q, w.p, x.p, packed.p, sums.p, partials.p, y.p, n, k, m, ks); };
            print_abba(op, m, n, k, ks, abba(q, uniform, candidate), cells);
        }
    }
}

void bench_project4(const std::array<int, 4>& widths, int k, const std::vector<int>& splits, int& cells) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
    const int total = widths[0] + widths[1] + widths[2] + widths[3];
    std::array<std::unique_ptr<DeviceBuffer<uint8_t>>, 4> wb;
    std::array<std::unique_ptr<DeviceBuffer<float>>, 4> yb;
    const uint8_t* wp[4];
    float* yp[4];
    const DevWeight* descriptors[4];
    DevWeight dw[4] = {{}, {}, {}, {}};
    for (int j = 0; j < 4; ++j) {
        wb[j] = std::make_unique<DeviceBuffer<uint8_t>>(q, size_t(widths[j]) * (k / 256) * 144);
        yb[j] = std::make_unique<DeviceBuffer<float>>(q, size_t(8) * widths[j]);
        upload_weights(q, *wb[j], widths[j], k, 200 + j);
        wp[j] = wb[j]->p; yp[j] = yb[j]->p;
        dw[j] = weight(*wb[j], widths[j], k); descriptors[j] = &dw[j];
    }
    DeviceBuffer<float> x(q, size_t(8) * k), sums(q, 8 * (k / 256));
    DeviceBuffer<bf16> packed(q, size_t(16) * k);
    DeviceBuffer<float> partials(q, bf::kMaxPartialsFloats);
    const auto hx = make_input(8, k);
    q.memcpy(x.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    for (int m = 4; m <= 8; ++m) {
        for (int ks : splits) {
            if (ks > 1 && size_t(ks) * m * total > bf::kMaxPartialsFloats) {
                std::printf("CAP_SKIP op=project4 M=%d N=%d K=%d KS=%d\n", m, total, k, ks);
                continue;
            }
            auto uniform = [&] { b70::q4k_uniform::project4(q, descriptors, x.p, yp, m, ::b70::prof_emit); };
            auto candidate = [&] { launch_project4(q, wp, x.p, packed.p, sums.p, partials.p, yp, widths.data(), k, m, ks); };
            print_abba("project4", m, total, k, ks, abba(q, uniform, candidate), cells);
        }
    }
}

void bench_gate(int n, int k, const std::vector<int>& splits, int& cells) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
    DeviceBuffer<uint8_t> g(q, size_t(n) * (k / 256) * 144), u(q, g.count);
    DeviceBuffer<float> x(q, size_t(8) * k), sums(q, 8 * (k / 256)), y(q, size_t(8) * n);
    DeviceBuffer<bf16> packed(q, size_t(16) * k);
    DeviceBuffer<float> partials(q, bf::kMaxPartialsFloats);
    upload_weights(q, g, n, k, 301); upload_weights(q, u, n, k, 302);
    const auto hx = make_input(8, k);
    q.memcpy(x.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    auto gd = weight(g, n, k), ud = weight(u, n, k);
    for (int m = 4; m <= 8; ++m) {
        for (int ks : splits) {
            if (ks > 1 && size_t(2) * ks * m * n > bf::kMaxPartialsFloats) {
                std::printf("CAP_SKIP op=gate_up M=%d N=%d K=%d KS=%d\n", m, n, k, ks);
                continue;
            }
            auto uniform = [&] { b70::q4k_uniform::gate_up_swiglu(q, gd, ud, x.p, y.p, m, ::b70::prof_emit); };
            auto candidate = [&] { launch_gate(q, g.p, u.p, x.p, packed.p, sums.p, partials.p, y.p, n, k, m, ks); };
            print_abba("gate_up", m, n, k, ks, abba(q, uniform, candidate), cells);
        }
    }
}

void benchmark() {
    int cells = 0;
    for (int n : {202048, 101024, 50512}) bench_project("head", n, 6656, {1}, cells);
    for (int n : {6656, 3328, 1664}) bench_project("down", n, 19968, {1, 2, 4, 8}, cells);
    for (int n : {6656, 3328, 1664}) bench_project("wo", n, 4096, {1, 2, 4, 8}, cells);
    for (int n : {4096, 2048, 1024}) bench_project("wq", n, 6656, {1, 2, 4, 8}, cells);
    bench_project4({4096, 256, 256, 4096}, 6656, {1, 2, 4, 8}, cells);
    bench_project4({2048, 128, 128, 2048}, 6656, {1, 2, 4, 8}, cells);
    bench_project4({1024, 128, 128, 1024}, 6656, {1, 2, 4, 8}, cells);
    for (int n : {19968, 9984, 5120, 4992, 4864}) bench_gate(n, 6656, {1, 2, 4}, cells);
    std::printf("BENCH_W24H_KSPLIT_PASS cells=%d\n", cells);
}
} // namespace
#endif

int main(int argc, char** argv) {
#ifdef B70_SHARED_HOST_ONLY
    (void)argc; (void)argv;
    host_tests();
    return 0;
#else
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
        const bool gpu = argc > 1 && std::string(argv[1]) == "--gpu";
        const bool bench = gpu && argc > 2 && std::string(argv[2]) == "--bench";
        if (!gpu || argc > 3) throw std::invalid_argument("usage: test_muse_w24h_bf16x2_ksplit_gpu --gpu [--bench]");
        if (bench) benchmark();
        else {
            toggle_test();
            accuracy_tests(q);
        }
        std::puts("PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
#endif
}
