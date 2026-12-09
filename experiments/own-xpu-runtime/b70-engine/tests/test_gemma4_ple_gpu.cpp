#include "../src/models/gemma4_ple_ops.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {
constexpr int E = 2560;
constexpr float EPS = 1.0e-6f;

void ref_rmsnorm(sycl::queue& q, const float* x, const float* weight, float* out,
                 int M, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(256, h);
        h.parallel_for(sycl::nd_range<1>(M * 256, 256), [=](sycl::nd_item<1> it) {
            const int m = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* xm = x + static_cast<size_t>(m) * E;
            float* om = out + static_cast<size_t>(m) * E;
            float s = 0.0f;
            for (int i = tid; i < E; i += 256) {
                const float v = xm[i];
                s += v * v;
            }
            ssum[tid] = s;
            it.barrier(sycl::access::fence_space::local_space);
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) ssum[tid] += ssum[tid + st];
                it.barrier(sycl::access::fence_space::local_space);
            }
            const float inv = sycl::rsqrt(ssum[0] / static_cast<float>(E) + eps);
            for (int i = tid; i < E; i += 256) {
                const float w = weight ? weight[i] : 1.0f;
                om[i] = xm[i] * inv * w;
            }
        });
    });
}

void ref_add(sycl::queue& q, float* x, const float* norm, size_t n) {
    q.parallel_for(sycl::nd_range<1>(((n + 255) / 256) * 256, 256),
                   [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < n) x[i] += norm[i];
    });
}

void ref_scale(sycl::queue& q, float* x, const float* scale, size_t n) {
    q.parallel_for(sycl::nd_range<1>(((n + 255) / 256) * 256, 256),
                   [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < n) x[i] *= scale[0];
    });
}

bool bits_exact(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

uint64_t ulp_distance(float a, float b) {
    const uint32_t ua = std::bit_cast<uint32_t>(a);
    const uint32_t ub = std::bit_cast<uint32_t>(b);
    if (ua == ub) return 0;
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<uint64_t>::max();
    const auto ordered = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? -static_cast<int64_t>(u & 0x7fffffffu)
                                 : static_cast<int64_t>(u);
    };
    const int64_t oa = ordered(ua), ob = ordered(ub);
    return static_cast<uint64_t>(oa >= ob ? oa - ob : ob - oa);
}

struct DeviceBuffers {
    float *x_ref, *x_fused, *ple, *norm, *weight, *scale;
};

DeviceBuffers alloc(sycl::queue& q, size_t n) {
    return {sycl::malloc_device<float>(n, q), sycl::malloc_device<float>(n, q),
            sycl::malloc_device<float>(n, q), sycl::malloc_device<float>(n, q),
            sycl::malloc_device<float>(E, q), sycl::malloc_device<float>(1, q)};
}

void free(sycl::queue& q, const DeviceBuffers& d) {
    sycl::free(d.x_ref, q); sycl::free(d.x_fused, q); sycl::free(d.ple, q);
    sycl::free(d.norm, q); sycl::free(d.weight, q); sycl::free(d.scale, q);
}

void separate(sycl::queue& q, const DeviceBuffers& d, int M, bool with_scale) {
    const size_t n = static_cast<size_t>(M) * E;
    ref_rmsnorm(q, d.ple, d.weight, d.norm, M, EPS);
    ref_add(q, d.x_ref, d.norm, n);
    if (with_scale) ref_scale(q, d.x_ref, d.scale, n);
}
}

int main() {
    try {
        sycl::queue q(sycl::property::queue::in_order{});
        std::cout << "device: " << q.get_device().get_info<sycl::info::device::name>() << '\n';
        const int max_m = 64;
        const size_t max_n = static_cast<size_t>(max_m) * E;
        auto d = alloc(q, max_n);
        std::vector<float> h_x(max_n), h_ple(max_n), h_ref(max_n), h_fused(max_n), h_weight(E);
        std::mt19937 rng(0x9c2026u);
        std::uniform_real_distribution<float> value(-2.0f, 2.0f);
        for (float& v : h_weight) v = 0.75f + 0.5f * value(rng);
        q.memcpy(d.weight, h_weight.data(), sizeof(float) * E);
        const float scale_value = -0.75f;
        q.memcpy(d.scale, &scale_value, sizeof(float));
        uint64_t worst_ulp = 0;
        size_t compared = 0;
        for (int M = 1; M <= max_m; ++M) {
            for (int with_scale = 0; with_scale <= 1; ++with_scale) {
                const size_t n = static_cast<size_t>(M) * E;
                for (size_t i = 0; i < n; ++i) {
                    h_x[i] = value(rng);
                    h_ple[i] = value(rng);
                }
                // Keep finite edge cases (signed zero, subnormals), Inf, and NaN on distinct rows so NaN does not mask finite checks.
                if (M >= 3) {
                    h_x[0] = 0.0f; h_x[1] = -0.0f;
                    h_x[2] = std::numeric_limits<float>::denorm_min();
                    h_x[3] = -std::numeric_limits<float>::denorm_min();
                    h_ple[0] = -0.0f; h_ple[1] = 0.0f;
                    h_ple[static_cast<size_t>(E) + 5] = std::numeric_limits<float>::infinity();
                    h_ple[static_cast<size_t>(2) * E + 7] = std::numeric_limits<float>::quiet_NaN();
                } else if (M == 1) {
                    h_x[0] = 0.0f; h_x[1] = -0.0f;
                    h_x[2] = std::numeric_limits<float>::denorm_min();
                    h_ple[0] = -0.0f; h_ple[1] = 0.0f;
                }
                q.memcpy(d.x_ref, h_x.data(), sizeof(float) * n);
                q.memcpy(d.x_fused, h_x.data(), sizeof(float) * n);
                q.memcpy(d.ple, h_ple.data(), sizeof(float) * n);
                separate(q, d, M, with_scale != 0);
                b70::launch_gemma4_ple_post_norm_add_scale(
                    q, d.x_fused, d.ple, d.weight, with_scale ? d.scale : nullptr, M, E, EPS);
                q.wait_and_throw();
                q.memcpy(h_ref.data(), d.x_ref, sizeof(float) * n).wait();
                q.memcpy(h_fused.data(), d.x_fused, sizeof(float) * n).wait();
                for (size_t i = 0; i < n; ++i) {
                    if (!bits_exact(h_ref[i], h_fused[i])) {
                        const uint64_t ulp = ulp_distance(h_ref[i], h_fused[i]);
                        worst_ulp = std::max(worst_ulp, ulp);
                        std::cerr << "MISMATCH M=" << M << " scale=" << with_scale << " i=" << i
                                  << " ref=" << h_ref[i] << " fused=" << h_fused[i]
                                  << " ulp=" << ulp << '\n';
                        return 1;
                    }
                }
                compared += n;
            }
        }
        q.memcpy(d.scale, &scale_value, sizeof(float)).wait();
        free(q, d);
        std::cout << "exactness: PASS M=1..64, scale off/on, NaN/Inf/subnormal/zero; compared="
                  << compared << " max_ulp=" << worst_ulp << '\n';

        std::cout << "cold-DRAM benchmark (unique buffers, one pass per arm):\n";
        for (int M : {1, 4, 32}) {
            const int sets = 2048 / M;
            const size_t set_elems = static_cast<size_t>(M) * E;
            const size_t total = static_cast<size_t>(sets) * set_elems;
            auto b = alloc(q, total);
            std::vector<float> bx(total), bp(total);
            for (size_t i = 0; i < total; ++i) {
                bx[i] = value(rng);
                bp[i] = value(rng);
            }
            q.memcpy(b.x_ref, bx.data(), sizeof(float) * total);
            q.memcpy(b.x_fused, bx.data(), sizeof(float) * total);
            q.memcpy(b.ple, bp.data(), sizeof(float) * total);
            q.memcpy(b.weight, h_weight.data(), sizeof(float) * E);
            q.memcpy(b.scale, &scale_value, sizeof(float));
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < sets; ++s) {
                const size_t off = static_cast<size_t>(s) * set_elems;
                ref_rmsnorm(q, b.ple + off, b.weight, b.norm + off, M, EPS);
                ref_add(q, b.x_ref + off, b.norm + off, set_elems);
                ref_scale(q, b.x_ref + off, b.scale, set_elems);
            }
            q.wait_and_throw();
            const auto t1 = std::chrono::steady_clock::now();
            for (int s = 0; s < sets; ++s) {
                const size_t off = static_cast<size_t>(s) * set_elems;
                b70::launch_gemma4_ple_post_norm_add_scale(
                    q, b.x_fused + off, b.ple + off, b.weight, b.scale, M, E, EPS);
            }
            q.wait_and_throw();
            const auto t2 = std::chrono::steady_clock::now();
            const double sep_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / sets;
            const double fused_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / sets;
            std::cout << "M=" << M << " separate=" << std::fixed << std::setprecision(3) << sep_us
                      << " us/layer fused=" << fused_us << " us/layer speedup="
                      << sep_us / fused_us << "x launches=" << 3 * sets << "->" << sets << '\n';
            free(q, b);
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 2;
    }
}
