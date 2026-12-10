#!/usr/bin/env python3
"""No-model Wave-15K Gemma4 drafter tail parity gate.

Run with oneAPI on PATH (uses OpenCL CPU by default); set
B70_TEST_SYCL_DEVICE=level_zero:gpu for a B70 device. No GGUF or network.
The source contract runs without oneAPI; arithmetic is skipped in that case.
"""
import unittest

from test_wave15i_ple_fuse_mrope_mtp import MODELS, compile_and_run_sycl, marked

NAME = "Wave-15K Gemma4 MTP tail kernel"
MAIN = r"""
#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace b70;
constexpr float EPS = 1.0e-6f;
size_t checked = 0;

struct Device {
    sycl::queue& q;
    std::vector<float*> allocations;
    explicit Device(sycl::queue& queue) : q(queue) {}
    float* up(const std::vector<float>& data) {
        float* ptr = sycl::malloc_device<float>(data.size(), q);
        if (!ptr) throw std::runtime_error("USM allocation failed");
        allocations.push_back(ptr);
        q.memcpy(ptr, data.data(), data.size() * sizeof(float)).wait_and_throw();
        return ptr;
    }
    std::vector<float> down(const float* ptr, size_t n) {
        std::vector<float> result(n);
        q.memcpy(result.data(), ptr, n * sizeof(float)).wait_and_throw();
        return result;
    }
    ~Device() {
        q.wait();
        for (float* ptr : allocations) sycl::free(ptr, q);
    }
};

std::vector<float> random_values(std::mt19937& rng, size_t n) {
    std::uniform_real_distribution<float> dist(-3.f, 3.f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

bool bit_equal(float x, float y) {
    return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
}

void same(Device& d, const float* a, const float* b, size_t n) {
    const auto av = d.down(a, n), bv = d.down(b, n);
    for (size_t i = 0; i < n; ++i) {
        if (!bit_equal(av[i], bv[i])) {
            std::cerr << "FP32 mismatch at " << i << ": " << av[i] << " vs " << bv[i] << "\n";
            throw std::runtime_error("fused tail parity");
        }
        ++checked;
    }
}

void reference(sycl::queue& q, float* x, const float* y, const float* post, const float* scale,
               const float* next, float* norm, float* scratch, int m, int e) {
    const size_t n = size_t(m) * e;
    launch_rmsnorm(q, y, post, scratch, m, e, EPS);
    launch_add_inplace(q, x, scratch, n);
    if (scale) launch_scale_by_dev_scalar(q, x, scale, n);
    launch_rmsnorm(q, x, next, norm, m, e, EPS);
}

// Check both the updated residual and the normalized output. A wrong next_norm must affect the latter.
void run(sycl::queue& q, int m, int e, int layers, bool test_wrong_norm) {
    Device d(q);
    std::mt19937 rng(1510 + e + m);
    const size_t n = size_t(m) * e;
    auto x = random_values(rng, n);
    x[0] = -0.f;
    x[n - 1] = 0.f;
    auto* x_ref = d.up(x);
    auto* x_fused = d.up(x);
    auto* scratch = d.up(std::vector<float>(n));
    auto* norm_ref = d.up(std::vector<float>(n));
    auto* norm_fused = d.up(std::vector<float>(n));
    const auto* scale_pos = d.up({0.77f});
    const auto* scale_neg = d.up({-0.31f});
    const auto* scale_zero = d.up({0.f});
    for (int l = 0; l < layers; ++l) {
        for (int tail = 0; tail < 2; ++tail) {
            const auto* input = d.up(random_values(rng, n));
            const auto* post = d.up(random_values(rng, e));
            const auto* next = d.up(random_values(rng, e));
            const auto* scale = tail == 0 ? nullptr : l % 3 == 0 ? scale_pos : l % 3 == 1 ? scale_neg : scale_zero;
            reference(q, x_ref, input, post, scale, next, norm_ref, scratch, m, e);
            launch_gemma4_mtp_tail_norm(q, x_fused, input, post, scale, next, norm_fused, m, e, EPS);
            same(d, x_ref, x_fused, n);
            same(d, norm_ref, norm_fused, n);
        }
    }
    if (test_wrong_norm) {
        const auto end = d.down(x_ref, n);
        auto* control = d.up(end);
        auto* wrong = d.up(end);
        const auto* y = d.up(random_values(rng, n));
        const auto* post = d.up(random_values(rng, e));
        const auto* next = d.up(std::vector<float>(e, 1.f));
        const auto* wrong_next = d.up(std::vector<float>(e, -1.f));
        reference(q, control, y, post, nullptr, next, norm_ref, scratch, m, e);
        launch_gemma4_mtp_tail_norm(q, wrong, y, post, nullptr, wrong_next, norm_fused, m, e, EPS);
        same(d, control, wrong, n);
        const auto a = d.down(norm_ref, n), b = d.down(norm_fused, n);
        bool seen = false;
        for (size_t i = 0; i < n; ++i) seen |= !bit_equal(a[i], b[i]);
        if (!seen) throw std::runtime_error("wrong next norm did not trip the control");
    }
}
}  // namespace

int main() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    std::cout << "device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";
    for (const int e : {256, 300, 1024, 1536, 2048, 2560})
        for (const int m : {1, 3}) run(q, m, e, 4, m == 1);
    std::cout << checked << " FP32 words matched; wrong-next-norm controls detected\n";
}
"""


class Gemma4MtpTailFuse(unittest.TestCase):
    def test_source_wiring(self):
        src = (MODELS / "gemma4_mtp.hpp").read_text(encoding="utf-8")
        kernel = marked(src, NAME)
        self.assertIn("struct Gemma4MtpTailNormKernel", kernel)
        self.assertIn('std::getenv("B70_GEMMA4_POST_FUSE")', src)
        self.assertIn("const bool fused = post_fuse && q.is_in_order();", src)
        self.assertIn("const float* next_norm = l + 1 < N_LAYERS ? layers[l + 1].attn_norm : output_norm;", src)
        self.assertIn("lw.post_attn_norm, nullptr, lw.ffn_norm, d_norm", src)
        self.assertIn("lw.post_ffn_norm, lw.out_scale, next_norm, d_norm", src)
        self.assertIn("if (!fused) launch_rmsnorm(q, d_x, output_norm, d_norm", src)

    def test_exact_device_tail(self):
        src = (MODELS / "gemma4_mtp.hpp").read_text(encoding="utf-8")
        self.assertEqual(compile_and_run_sycl(self, [marked(src, NAME)], MAIN, "mtp_tail_fuse"), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
