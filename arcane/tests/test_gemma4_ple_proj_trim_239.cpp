// Issue #239: Gemma-4 E2B/E4B PLE projection width trimming gate (CPU + ASan/UBSan + Card-5 GPU 0-ULP parity).
#include "gemma4_admission.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef TEST_GPU_MODE
#include "xe2_gemv.hpp"
#include "gemma4_ple_ops.hpp"
#endif

namespace {

void ple_prepare_cpu_ref(
    const float* ple_proj, const float* ple_tok, const float* proj_norm_w,
    float* out_per_layer, int M, int L, int E_ple,
    float proj_eps, float inv_sqrt2, float sqrt_e_ple,
    int proj_layers, int tok_layers
) {
    for (int m = 0; m < M; ++m) {
        for (int l = 0; l < L; ++l) {
            const float* p_row = ple_proj + (static_cast<size_t>(m) * proj_layers + l) * E_ple;
            const float* t_row = ple_tok + (static_cast<size_t>(m) * tok_layers + l) * E_ple;
            float* o_row = out_per_layer + (static_cast<size_t>(l) * M + m) * E_ple;
            float s = 0.0f;
            for (int i = 0; i < E_ple; ++i) s += p_row[i] * p_row[i];
            const float inv_rms = 1.0f / std::sqrt(s / static_cast<float>(E_ple) + proj_eps);
            for (int i = 0; i < E_ple; ++i) {
                const float proj_normed = p_row[i] * inv_rms * proj_norm_w[i];
                o_row[i] = (proj_normed + t_row[i] * sqrt_e_ple) * inv_sqrt2;
            }
        }
    }
}

void check_admission_matrix(size_t& checks, size_t& failures) {
    auto eval = [](uint32_t t, int M, int K, int full_dim, int prefix_dim, int exp, bool vmode,
                   bool xmx_on = true, bool xe_lpg = false, size_t rb_override = 0) {
        const uint8_t dummy = 1;
        size_t rb = rb_override;
        if (!rb) {
            const size_t bl = b70::ggml_block_elems(t);
            rb = (bl > 0 && (static_cast<uint64_t>(K) % bl) == 0u)
                ? b70::ggml_row_bytes(t, static_cast<uint64_t>(K))
                : 144u;
        }
        const size_t nb = rb * static_cast<size_t>(full_dim);
        return b70::gemma4_ple_can_trim_model_proj(
            t, &dummy, exp, K, full_dim, rb, nb, full_dim, prefix_dim, K, M, vmode, xmx_on, xe_lpg
        );
    };
    auto req = [&](bool cond, const char* msg) {
        ++checks;
        if (!cond) {
            ++failures;
            std::cerr << "FAIL admission: " << msg << "\n";
        }
    };

    // Allowed row-major formats at M>=33 (E4B: 10752->6144 K=2560, E2B: 8960->3840 K=1536)
    req(eval(b70::GGML_BF16, 256, 2560, 10752, 6144, 1, false), "E4B BF16 M=256");
    req(eval(b70::GGML_BF16, 33,  1536,  8960, 3840, 1, false), "E2B BF16 M=33");
    req(eval(b70::GGML_F16,  64,  2560, 10752, 6144, 1, false), "F16 M=64");
    req(eval(b70::GGML_F32, 255,  2560, 10752, 6144, 1, false), "F32 M=255");
    req(eval(b70::GGML_Q8_0,128,  2560, 10752, 6144, 1, false), "Q8_0 M=128");
    req(eval(b70::GGML_Q4_K,256,  2560, 10752, 6144, 1, false), "Q4_K M=256");
    req(eval(b70::GGML_Q5_K,256,  2560, 10752, 6144, 1, false), "Q5_K M=256");
    req(eval(b70::GGML_Q6_K,256,  2560, 10752, 6144, 1, false), "Q6_K M=256");
    req(eval(b70::GGML_Q4_K,256,  2560, 10752, 6144, 1, false, false, true), "Xe-LPG allows !xmx");

    // Negative controls: M<=32, verify_mode, !xmx on Xe2, K<=512, planar *_P, unaligned prefix/K, experts!=1, wrong pitch
    req(!eval(b70::GGML_BF16, 32,  2560, 10752, 6144, 1, false), "reject M=32");
    req(!eval(b70::GGML_BF16,  8,  2560, 10752, 6144, 1, false), "reject M=8");
    req(!eval(b70::GGML_BF16,  1,  2560, 10752, 6144, 1, false), "reject M=1");
    req(!eval(b70::GGML_BF16, 64,  2560, 10752, 6144, 1, true),  "reject verify_mode");
    req(!eval(b70::GGML_BF16, 256, 2560, 10752, 6144, 1, false, false, false), "reject !xmx on Xe2");
    req(!eval(b70::GGML_BF16, 256,  512, 10752, 6144, 1, false), "reject K<=512");
    req(!eval(b70::GGML_Q8_0_P, 256, 2560, 10752, 6144, 1, false), "reject Q8_0_P");
    req(!eval(b70::GGML_Q4_K_P, 256, 2560, 10752, 6144, 1, false), "reject Q4_K_P");
    req(!eval(b70::GGML_Q5_K_P, 256, 2560, 10752, 6144, 1, false), "reject Q5_K_P");
    req(!eval(b70::GGML_Q6_K_P, 256, 2560, 10752, 6144, 1, false), "reject Q6_K_P");
    req(!eval(b70::GGML_BF16, 256, 2560, 10752,  512, 1, false), "reject prefix<=512");
    req(!eval(b70::GGML_BF16, 256, 2560, 10752, 10752, 1, false), "reject prefix==full");
    req(!eval(b70::GGML_BF16, 256, 2560, 10752, 6144+16, 1, false), "reject unaligned prefix");
    req(!eval(b70::GGML_Q4_K, 256, 1536+128, 8960, 3840, 1, false), "reject Q4_K K%256!=0");
    req(!eval(b70::GGML_BF16, 256, 2560, 10752, 6144, 2, false), "reject n_experts!=1");
    req(!eval(b70::GGML_BF16, 256, 2560, 10752, 6144, 1, false, true, false, 123), "reject pitch mismatch");
}

void check_cpu_indexing(size_t& checks, size_t& failures) {
    struct Geom { int L_full; int L_keep; int E_ple; int M; };
    const Geom geoms[] = {
        {35, 15, 256, 33},
        {42, 24, 256, 256},
    };
    std::mt19937 rng(23901);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (const auto& g : geoms) {
        const size_t full_elems = static_cast<size_t>(g.M) * g.L_full * g.E_ple;
        const size_t keep_elems = static_cast<size_t>(g.M) * g.L_keep * g.E_ple;
        std::vector<float> proj_full(full_elems), tok_full(full_elems);
        std::vector<float> proj_keep(keep_elems), tok_keep(keep_elems);
        std::vector<float> pnw(g.E_ple);
        for (float& x : proj_full) x = dist(rng);
        for (float& x : tok_full) x = dist(rng);
        for (float& x : pnw) x = 0.5f + dist(rng) * 0.25f;
        for (int m = 0; m < g.M; ++m) {
            std::memcpy(proj_keep.data() + static_cast<size_t>(m) * g.L_keep * g.E_ple,
                        proj_full.data() + static_cast<size_t>(m) * g.L_full * g.E_ple,
                        static_cast<size_t>(g.L_keep) * g.E_ple * sizeof(float));
            std::memcpy(tok_keep.data() + static_cast<size_t>(m) * g.L_keep * g.E_ple,
                        tok_full.data() + static_cast<size_t>(m) * g.L_full * g.E_ple,
                        static_cast<size_t>(g.L_keep) * g.E_ple * sizeof(float));
        }
        std::vector<float> out_ref(full_elems), out_stage_only(keep_elems), out_trim(keep_elems);
        const float eps = 1e-6f * 2560.0f, inv_sqrt2 = 1.0f / std::sqrt(2.0f), sqrt_e = std::sqrt(256.0f);
        ple_prepare_cpu_ref(proj_full.data(), tok_full.data(), pnw.data(), out_ref.data(),
                            g.M, g.L_full, g.E_ple, eps, inv_sqrt2, sqrt_e, g.L_full, g.L_full);
        ple_prepare_cpu_ref(proj_full.data(), tok_keep.data(), pnw.data(), out_stage_only.data(),
                            g.M, g.L_keep, g.E_ple, eps, inv_sqrt2, sqrt_e, g.L_full, g.L_keep);
        ple_prepare_cpu_ref(proj_keep.data(), tok_keep.data(), pnw.data(), out_trim.data(),
                            g.M, g.L_keep, g.E_ple, eps, inv_sqrt2, sqrt_e, g.L_keep, g.L_keep);
        ++checks;
        if (std::memcmp(out_ref.data(), out_stage_only.data(), keep_elems * sizeof(float)) != 0 ||
            std::memcmp(out_ref.data(), out_trim.data(), keep_elems * sizeof(float)) != 0) {
            ++failures;
            std::cerr << "FAIL cpu_indexing L_full=" << g.L_full << " M=" << g.M << "\n";
        }
    }
}

#ifdef TEST_GPU_MODE
uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void fill_bf16_matrix(std::vector<uint8_t>& out, int N, int K, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    out.resize(static_cast<size_t>(N) * K * 2u);
    auto* dst = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) dst[i] = f32_to_bf16_bits(dist(rng));
}

void fill_q4k_matrix(std::vector<uint8_t>& out, int N, int K, std::mt19937& rng) {
    const size_t rb = b70::ggml_row_bytes(b70::GGML_Q4_K, static_cast<uint64_t>(K));
    out.resize(static_cast<size_t>(N) * rb);
    std::uniform_int_distribution<uint32_t> bdist(0, 255);
    const uint16_t d_f16 = 0x2C00u;   // 0.0625
    const uint16_t dmin_f16 = 0x2800u; // 0.03125
    for (int n = 0; n < N; ++n) {
        uint8_t* row = out.data() + static_cast<size_t>(n) * rb;
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * 144u;
            std::memcpy(blk, &d_f16, 2);
            std::memcpy(blk + 2, &dmin_f16, 2);
            for (size_t i = 4; i < 144u; ++i) blk[i] = static_cast<uint8_t>(bdist(rng));
        }
    }
}

void run_gpu_tests(size_t& checks, size_t& failures) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::mt19937 rng(2392026);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);

    struct BenchCase { const char* name; uint32_t wtype; int K; int L_full; int L_keep; int E_ple; };
    const BenchCase cases[] = {
        {"E4B_BF16", b70::GGML_BF16, 2560, 42, 24, 256},
        {"E4B_Q4K",  b70::GGML_Q4_K, 2560, 42, 24, 256},
        {"E2B_BF16", b70::GGML_BF16, 1536, 35, 15, 256},
    };
    const int Ms[] = {33, 64, 128, 255, 256};

    for (const auto& c : cases) {
        const int full_dim = c.L_full * c.E_ple;
        const int keep_dim = c.L_keep * c.E_ple;
        std::vector<uint8_t> h_w;
        if (c.wtype == b70::GGML_BF16) fill_bf16_matrix(h_w, full_dim, c.K, rng);
        else                           fill_q4k_matrix(h_w, full_dim, c.K, rng);

        uint8_t* d_w = sycl::malloc_device<uint8_t>(h_w.size(), q);
        float* d_pnw = sycl::malloc_device<float>(c.E_ple, q);
        float* d_x = sycl::malloc_device<float>(static_cast<size_t>(256) * c.K, q);
        float* d_tok_full = sycl::malloc_device<float>(static_cast<size_t>(256) * full_dim, q);
        float* d_tok_keep = sycl::malloc_device<float>(static_cast<size_t>(256) * keep_dim, q);
        float* d_proj_ref = sycl::malloc_device<float>(static_cast<size_t>(256) * full_dim, q);
        float* d_proj_trim = sycl::malloc_device<float>(static_cast<size_t>(256) * full_dim, q);
        float* d_out_ref = sycl::malloc_device<float>(static_cast<size_t>(256) * full_dim, q);
        float* d_out_stage = sycl::malloc_device<float>(static_cast<size_t>(256) * keep_dim, q);
        float* d_out_trim = sycl::malloc_device<float>(static_cast<size_t>(256) * keep_dim, q);

        std::vector<float> h_pnw(c.E_ple);
        std::vector<float> h_x(static_cast<size_t>(256) * c.K);
        std::vector<float> h_tok_full(static_cast<size_t>(256) * full_dim);
        for (float& v : h_pnw) v = 0.7f + xdist(rng) * 0.2f;
        for (float& v : h_x) v = xdist(rng);
        for (float& v : h_tok_full) v = xdist(rng);

        q.memcpy(d_w, h_w.data(), h_w.size());
        q.memcpy(d_pnw, h_pnw.data(), h_pnw.size() * sizeof(float));
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float));
        q.wait_and_throw();

        const float proj_eps = 1e-6f * static_cast<float>(c.K);
        const float inv_sqrt2 = 1.0f / std::sqrt(2.0f);
        const float sqrt_e_ple = std::sqrt(static_cast<float>(c.E_ple));
        const uint32_t poison_bits = 0x7FC0DEADu;
        const float poison_val = std::bit_cast<float>(poison_bits);

        for (int M : Ms) {
            std::vector<float> h_tok_keep(static_cast<size_t>(M) * keep_dim);
            for (int m = 0; m < M; ++m) {
                std::memcpy(h_tok_keep.data() + static_cast<size_t>(m) * keep_dim,
                            h_tok_full.data() + static_cast<size_t>(m) * full_dim,
                            static_cast<size_t>(keep_dim) * sizeof(float));
            }
            q.memcpy(d_tok_full, h_tok_full.data(), static_cast<size_t>(M) * full_dim * sizeof(float));
            q.memcpy(d_tok_keep, h_tok_keep.data(), static_cast<size_t>(M) * keep_dim * sizeof(float));
            q.fill(d_proj_ref, poison_val, static_cast<size_t>(M) * full_dim);
            q.fill(d_proj_trim, poison_val, static_cast<size_t>(M) * full_dim);
            q.fill(d_out_ref, poison_val, static_cast<size_t>(M) * full_dim);
            q.fill(d_out_stage, poison_val, static_cast<size_t>(M) * keep_dim);
            q.fill(d_out_trim, poison_val, static_cast<size_t>(M) * keep_dim);
            q.wait_and_throw();

            b70::launch_gemm(q, c.wtype, d_w, d_x, d_proj_ref, full_dim, c.K, M);
            b70::launch_gemma4_ple_prepare_local<false>(q, d_proj_ref, d_tok_full, d_pnw, d_out_ref,
                                                        M, c.L_full, c.E_ple, proj_eps, inv_sqrt2, sqrt_e_ple);
            b70::launch_gemma4_ple_prepare_local<true>(q, d_proj_ref, d_tok_keep, d_pnw, d_out_stage,
                                                       M, c.L_keep, c.E_ple, proj_eps, inv_sqrt2, sqrt_e_ple, c.L_full);
            b70::launch_gemm(q, c.wtype, d_w, d_x, d_proj_trim, keep_dim, c.K, M);
            b70::launch_gemma4_ple_prepare_local<false>(q, d_proj_trim, d_tok_keep, d_pnw, d_out_trim,
                                                        M, c.L_keep, c.E_ple, proj_eps, inv_sqrt2, sqrt_e_ple);
            q.wait_and_throw();

            const size_t keep_total = static_cast<size_t>(M) * keep_dim;
            std::vector<float> out_r(keep_total), out_s(keep_total), out_t(keep_total);
            std::vector<float> proj_r(static_cast<size_t>(M) * full_dim), proj_t(static_cast<size_t>(M) * full_dim);
            q.memcpy(out_r.data(), d_out_ref, keep_total * sizeof(float));
            q.memcpy(out_s.data(), d_out_stage, keep_total * sizeof(float));
            q.memcpy(out_t.data(), d_out_trim, keep_total * sizeof(float));
            q.memcpy(proj_r.data(), d_proj_ref, proj_r.size() * sizeof(float));
            q.memcpy(proj_t.data(), d_proj_trim, proj_t.size() * sizeof(float));
            q.wait_and_throw();

            ++checks;
            if (std::memcmp(out_r.data(), out_s.data(), keep_total * sizeof(float)) != 0 ||
                std::memcmp(out_r.data(), out_t.data(), keep_total * sizeof(float)) != 0) {
                ++failures;
                std::cerr << "FAIL GPU out parity " << c.name << " M=" << M << "\n";
            }
            for (int m = 0; m < M; ++m) {
                ++checks;
                if (std::memcmp(proj_r.data() + static_cast<size_t>(m) * full_dim,
                                proj_t.data() + static_cast<size_t>(m) * keep_dim,
                                static_cast<size_t>(keep_dim) * sizeof(float)) != 0) {
                    ++failures;
                    std::cerr << "FAIL GPU proj parity " << c.name << " M=" << M << " row=" << m << "\n";
                    break;
                }
            }
            for (size_t i = keep_total; i < static_cast<size_t>(M) * full_dim; ++i) {
                ++checks;
                if (std::bit_cast<uint32_t>(proj_t[i]) != poison_bits) {
                    ++failures;
                    std::cerr << "FAIL GPU guard clobbered " << c.name << " M=" << M << " idx=" << i << "\n";
                    break;
                }
            }

            if (M == 256) {
                // Compare staging-only baseline (<true> with L_keep, L_full) vs trimmed projection + <false>.
                auto time_arm = [&](bool trimmed) {
                    for (int i = 0; i < 3; ++i) {
                        if (trimmed) {
                            b70::launch_gemm(q, c.wtype, d_w, d_x, d_proj_trim, keep_dim, c.K, M);
                            b70::launch_gemma4_ple_prepare_local<false>(q, d_proj_trim, d_tok_keep, d_pnw, d_out_trim,
                                                                        M, c.L_keep, c.E_ple, proj_eps, inv_sqrt2, sqrt_e_ple);
                        } else {
                            b70::launch_gemm(q, c.wtype, d_w, d_x, d_proj_ref, full_dim, c.K, M);
                            b70::launch_gemma4_ple_prepare_local<true>(q, d_proj_ref, d_tok_keep, d_pnw, d_out_stage,
                                                                       M, c.L_keep, c.E_ple, proj_eps, inv_sqrt2, sqrt_e_ple, c.L_full);
                        }
                    }
                    q.wait_and_throw();
                    auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 15; ++i) {
                        if (trimmed) {
                            b70::launch_gemm(q, c.wtype, d_w, d_x, d_proj_trim, keep_dim, c.K, M);
                            b70::launch_gemma4_ple_prepare_local<false>(q, d_proj_trim, d_tok_keep, d_pnw, d_out_trim,
                                                                        M, c.L_keep, c.E_ple, proj_eps, inv_sqrt2, sqrt_e_ple);
                        } else {
                            b70::launch_gemm(q, c.wtype, d_w, d_x, d_proj_ref, full_dim, c.K, M);
                            b70::launch_gemma4_ple_prepare_local<true>(q, d_proj_ref, d_tok_keep, d_pnw, d_out_stage,
                                                                       M, c.L_keep, c.E_ple, proj_eps, inv_sqrt2, sqrt_e_ple, c.L_full);
                        }
                    }
                    q.wait_and_throw();
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 15.0;
                };
                const double stage_only_ms = time_arm(false);
                const double trim_ms = time_arm(true);
                std::cout << "BENCH #239 " << c.name << " M=256 stage_only_ms=" << stage_only_ms
                          << " trim_ms=" << trim_ms << " speedup=" << (stage_only_ms / trim_ms) << "x\n";
            }
        }

        sycl::free(d_w, q);
        sycl::free(d_pnw, q);
        sycl::free(d_x, q);
        sycl::free(d_tok_full, q);
        sycl::free(d_tok_keep, q);
        sycl::free(d_proj_ref, q);
        sycl::free(d_proj_trim, q);
        sycl::free(d_out_ref, q);
        sycl::free(d_out_stage, q);
        sycl::free(d_out_trim, q);
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    bool gpu = (argc > 1 && std::string(argv[1]) == "--gpu");
    size_t checks = 0, failures = 0;
    check_admission_matrix(checks, failures);
    check_cpu_indexing(checks, failures);
    if (!gpu) {
        std::cout << "CPU checks=" << checks << " failures=" << failures << "\n";
        return failures ? 1 : 0;
    }
#ifdef TEST_GPU_MODE
    size_t g_checks = 0, g_failures = 0;
    run_gpu_tests(g_checks, g_failures);
    std::cout << "GPU checks=" << g_checks << " failures=" << g_failures << "\n";
    return (failures + g_failures) ? 1 : 0;
#else
    return 1;
#endif
}
