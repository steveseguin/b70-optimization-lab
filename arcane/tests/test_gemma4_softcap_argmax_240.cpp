// Issue #240 CPU + ASan/UBSan + Card-5 GPU 0-ULP parity and timing gate for gemma4_softcap_argmax.hpp.
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
namespace b70 {
template <typename Ev>
inline void prof_emit(Ev&&) {}
}
#endif

#include "../src/models/gemma4_softcap_argmax.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
namespace {

inline void ref_softcap(sycl::queue& q, float* logits, int count, float cap) {
    if (cap <= 0.0f) return;
    const int wg = 256;
    const int glob = ((count + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int i = static_cast<int>(it.get_global_id(0));
        if (i < count) logits[i] = cap * sycl::tanh(logits[i] / cap);
    });
}

inline void ref_argmax_batched(sycl::queue& q, const float* logits, int B, int V, int32_t* out_ids, float* out_vals) {
    constexpr int WG = 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(WG, h);
        sycl::local_accessor<int32_t, 1> sidx(WG, h);
        h.parallel_for(sycl::nd_range<1>(B * WG, WG), [=](sycl::nd_item<1> it) {
            int b = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            const float* lb = logits + static_cast<size_t>(b) * V;
            float best_v = -1e38f;
            int32_t best_i = 0;
            for (int i = tid; i < V; i += WG) {
                float v = lb[i];
                if (v > best_v) { best_v = v; best_i = i; }
            }
            smax[tid] = best_v;
            sidx[tid] = best_i;
            it.barrier(sycl::access::fence_space::local_space);
            for (int stride = WG / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float ov = smax[tid + stride];
                    int32_t oi = sidx[tid + stride];
                    if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) {
                        smax[tid] = ov;
                        sidx[tid] = oi;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (tid == 0) {
                const int32_t win = sidx[0];
                out_ids[b] = win;
                if (out_vals) out_vals[b] = lb[win];
            }
        });
    });
}

uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

bool bits_match(float a, float b) {
    return fbits(a) == fbits(b);
}

int run_gpu_tests() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    constexpr int max_B = 64;
    constexpr int max_V = 262145;

    float* d_logits = sycl::malloc_device<float>(static_cast<size_t>(max_B) * max_V, q);
    float* d_logits_ref = sycl::malloc_device<float>(static_cast<size_t>(max_B) * max_V, q);
    float* d_part_vals = sycl::malloc_device<float>(max_B * b70::kGemma4ArgmaxParts, q);
    int32_t* d_part_ids = sycl::malloc_device<int32_t>(max_B * b70::kGemma4ArgmaxParts, q);
    int32_t* d_ids_fused = sycl::malloc_device<int32_t>(max_B, q);
    float* d_vals_fused = sycl::malloc_device<float>(max_B, q);
    int32_t* d_ids_ref = sycl::malloc_device<int32_t>(max_B, q);
    float* d_vals_ref = sycl::malloc_device<float>(max_B, q);

    std::mt19937 rng(24020);
    const std::vector<int> Vs = {1, 17, 257, 16384, 131072, 262144, 262145};
    const std::vector<int> Bs = {1, 2, 5, 8, 64};
    const std::vector<float> caps = {30.0f, 0.0f, -30.0f};

    long long checks = 0;
    long long failures = 0;

    std::vector<float> h_logits;
    std::vector<int32_t> h_id_f, h_id_r;
    std::vector<float> h_val_f, h_val_r;

    for (float cap : caps) {
        for (int V : Vs) {
            for (int B : Bs) {
                if (B == 64 && V != 262144 && V != 17) continue;
                h_logits.resize(static_cast<size_t>(B) * V);
                for (int b = 0; b < B; ++b) {
                    float* row = h_logits.data() + static_cast<size_t>(b) * V;
                    const int kind = (b + V) % 8;
                    if (kind == 0) {
                        for (int i = 0; i < V; ++i) row[i] = std::uniform_real_distribution<float>(-40.0f, 40.0f)(rng);
                    } else if (kind == 1) {
                        // Saturation & lower-ID tie: 300 vs 1000 both saturate to cap=30.0f.
                        for (int i = 0; i < V; ++i) row[i] = -5.0f;
                        if (V > 3) row[V - 1] = 1000.0f;
                        if (V > 1) row[1] = 300.0f;
                        if (V > 2) row[2] = 1000.0f;
                    } else if (kind == 2) {
                        // Divide vs reciprocal discriminator pair (#240).
                        for (int i = 0; i < V; ++i) row[i] = -10.0f;
                        if (V > 1) row[0] = 5.000001907348633f;
                        if (V > 1) row[1] = 5.000002384185791f;
                        if (V > 16500) row[16500] = 5.000002384185791f;
                    } else if (kind == 3) {
                        // Signed zeros (-0.0f vs +0.0f across partitions).
                        for (int i = 0; i < V; ++i) row[i] = -100.0f;
                        if (V > 1) row[V - 1] = +0.0f;
                        if (V > 5) row[5] = -0.0f;
                        if (V > 20000) row[20000] = +0.0f;
                    } else if (kind == 4) {
                        // All-NaN shard/row.
                        for (int i = 0; i < V; ++i) row[i] = std::numeric_limits<float>::quiet_NaN();
                    } else if (kind == 5) {
                        // Partial NaN + -inf + valid maximum.
                        for (int i = 0; i < V; ++i) {
                            row[i] = (i % 7 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                                  : -std::numeric_limits<float>::infinity();
                        }
                        if (V > 2) row[V - 2] = -3.25f;
                    } else if (kind == 6) {
                        // Below -1e38f unsoftcapped sentinel test (catches wrong -inf init + preserves row[0] -inf val).
                        for (int i = 0; i < V; ++i) row[i] = -1e38f;
                        if (V > 1) row[1] = -2e38f;
                        row[0] = -std::numeric_limits<float>::infinity();
                    } else {
                        // Exact cross-partition tie + V-1 tail winner on odd V.
                        for (int i = 0; i < V; ++i) row[i] = -1e38f;
                        if ((b & 1) && V > 1) {
                            row[V - 1] = 25.0f;
                        } else if (V > 17000) {
                            row[16999] = 12.5f;
                            row[3] = 12.5f;
                        }
                    }
                }
                const size_t bytes = h_logits.size() * sizeof(float);
                q.memcpy(d_logits, h_logits.data(), bytes);
                q.memcpy(d_logits_ref, h_logits.data(), bytes);
                b70::launch_gemma4_softcap_argmax(q, d_logits, B, V, cap, d_part_vals, d_part_ids, d_ids_fused, d_vals_fused);
                ref_softcap(q, d_logits_ref, B * V, cap);
                ref_argmax_batched(q, d_logits_ref, B, V, d_ids_ref, d_vals_ref);
                h_id_f.resize(B);
                h_id_r.resize(B);
                h_val_f.resize(B);
                h_val_r.resize(B);
                q.memcpy(h_id_f.data(), d_ids_fused, sizeof(int32_t) * B);
                q.memcpy(h_id_r.data(), d_ids_ref, sizeof(int32_t) * B);
                q.memcpy(h_val_f.data(), d_vals_fused, sizeof(float) * B);
                q.memcpy(h_val_r.data(), d_vals_ref, sizeof(float) * B);
                q.wait_and_throw();

                for (int b = 0; b < B; ++b) {
                    ++checks;
                    if (h_id_f[b] != h_id_r[b] || !bits_match(h_val_f[b], h_val_r[b])) {
                        ++failures;
                        if (failures <= 10) {
                            std::cerr << "FAIL cap=" << cap << " V=" << V << " B=" << B << " b=" << b
                                      << " id=" << h_id_f[b] << "/" << h_id_r[b]
                                      << " val=" << h_val_f[b] << "/" << h_val_r[b] << "\n";
                        }
                    }
                }
            }
        }
    }

    // Kernel microbenchmark across Gemma-4 vocab shapes.
    std::vector<float> zero_row(static_cast<size_t>(64) * 262144, 0.125f);
    q.memcpy(d_logits, zero_row.data(), zero_row.size() * sizeof(float)).wait();
    for (auto [B, V] : std::vector<std::pair<int, int>>{{1, 262144}, {5, 262144}, {5, 131072}, {64, 262144}}) {
        for (int w = 0; w < 5; ++w) {
            b70::launch_gemma4_softcap_argmax(q, d_logits, B, V, 30.0f, d_part_vals, d_part_ids, d_ids_fused, nullptr);
            ref_softcap(q, d_logits, B * V, 30.0f);
            ref_argmax_batched(q, d_logits, B, V, d_ids_ref, nullptr);
        }
        q.wait();
        const int iters = (B == 64) ? 20 : 100;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            ref_softcap(q, d_logits, B * V, 30.0f);
            ref_argmax_batched(q, d_logits, B, V, d_ids_ref, nullptr);
        }
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            b70::launch_gemma4_softcap_argmax(q, d_logits, B, V, 30.0f, d_part_vals, d_part_ids, d_ids_fused, nullptr);
        }
        q.wait();
        auto t2 = std::chrono::steady_clock::now();
        double old_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        double new_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
        std::cout << "BENCH B=" << B << " V=" << V
                  << " old_us=" << std::fixed << std::setprecision(2) << old_us
                  << " fused_us=" << new_us
                  << " speedup=" << (old_us / new_us) << "x\n";
    }

    sycl::free(d_logits, q);
    sycl::free(d_logits_ref, q);
    sycl::free(d_part_vals, q);
    sycl::free(d_part_ids, q);
    sycl::free(d_ids_fused, q);
    sycl::free(d_vals_fused, q);
    sycl::free(d_ids_ref, q);
    sycl::free(d_vals_ref, q);

    std::cout << "GPU checks=" << checks << " failures=" << failures << "\n";
    return failures == 0 ? 0 : 1;
}
} // namespace
#endif

int run_cpu_tests() {
    long long checks = 0, failures = 0;
    {
        std::vector<float> v = {5.000001907348633f, 5.000002384185791f, -3.0f};
        auto p = b70::gemma4_softcap_argmax_ref(v.data(), static_cast<int>(v.size()), 30.0f);
        ++checks;
        if (p.id != 1) ++failures;
    }
    {
        std::vector<float> v = {-5.0f, 300.0f, 1000.0f};
        auto p = b70::gemma4_softcap_argmax_ref(v.data(), static_cast<int>(v.size()), 30.0f);
        ++checks;
        if (p.id != 1) ++failures;
    }
    {
        std::vector<float> v = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
        auto p = b70::gemma4_softcap_argmax_ref(v.data(), static_cast<int>(v.size()), 30.0f);
        ++checks;
        if (p.id != 0 || !std::isnan(p.val)) ++failures;
    }
    {
        std::vector<float> v = {-std::numeric_limits<float>::infinity(), -2e38f, -1e38f};
        auto p = b70::gemma4_softcap_argmax_ref(v.data(), static_cast<int>(v.size()), -30.0f);
        ++checks;
        if (p.id != 0 || !std::isinf(p.val) || p.val > 0.0f) ++failures;
    }
    std::cout << "CPU checks=" << checks << " failures=" << failures << "\n";
    return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    bool gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") gpu = true;
    }
    int rc = run_cpu_tests();
#ifndef B70_SHARED_HOST_ONLY
    if (gpu) rc |= run_gpu_tests();
#else
    (void)gpu;
#endif
    return rc;
}
