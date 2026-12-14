// Issue #250: Gemma-4 Q4_K/Q4_K_P M=256 Q/K/V exclusive private-scratch split reuse gate (CPU + ASan/UBSan + Card-5 GPU 0-ULP parity).
#include "gemma4_admission.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef TEST_GPU_MODE
#include "xe2_ops.hpp"
#include "xe2_gemv.hpp"
#endif

namespace {

void check_admission_matrix(size_t& checks, size_t& failures) {
    auto req = [&](bool cond, const char* msg) {
        ++checks;
        if (!cond) {
            ++failures;
            std::cerr << "FAIL admission #250: " << msg << "\n";
        }
    };
    auto ok_case = [&](int Q, int KV, uint32_t wt) {
        return b70::gemma4_qkv_can_reuse_q4k_split(
            true, false, 1, false, false, true, true, true,
            256, 2560, Q, KV, true, false, true, 32,
            wt, 1, 2560, Q, wt, 1, 2560, KV, wt, 1, 2560, KV
        );
    };
    req(ok_case(2048, 512, b70::GGML_Q4_K),   "E4B SWA Q4_K M=256");
    req(ok_case(4096, 1024, b70::GGML_Q4_K),  "E4B Full Q4_K M=256");
    req(ok_case(2048, 512, b70::GGML_Q4_K_P), "E4B Q4_K_P M=256");

    // Negative controls
    req(!b70::gemma4_qkv_can_reuse_q4k_split(false, false, 1, false, false, true, true, true, 256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "flag off");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true,  true,  1, false, false, true, true, true, 256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "is_image");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true,  false, 2, false, false, true, true, true, 256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "tp=2");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true,  false, 1, true,  false, true, true, true, 256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "wide");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true,  false, 1, false, true,  true, true, true, 256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "last_write_only");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true,  false, 1, false, false, false,true, true, 256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "no write_kv");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true,  false, 1, false, false, true, false,true, 256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "no has_wv");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true,  false, 1, false, false, true, true, false,256, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "no scratch");
    for (int badM : {1, 8, 32, 33, 64, 255, 257}) {
        req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, badM, 2560, 2048, 512, true, false, true, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "bad M");
    }
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, 256, 512,  2048, 512, true,  false, true,  32, b70::GGML_Q4_K, 1, 512,  2048, b70::GGML_Q4_K, 1, 512,  512, b70::GGML_Q4_K, 1, 512,  512), "K<=512");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, 256, 1536, 2048, 256, true,  false, true, 256, b70::GGML_Q4_K, 1, 1536, 2048, b70::GGML_Q4_K, 1, 1536, 256, b70::GGML_Q4_K, 1, 1536, 256), "simd_wide_max=256 KV<=256");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, 256, 2560, 2048, 512, false, false, true,  32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "out of order");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, 256, 2560, 2048, 512, true,  true,  true,  32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "verify mode");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, 256, 2560, 2048, 512, true,  false, false, 32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "xmx off");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, 256, 2560, 2048, 512, true,  false, true,  32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K, 1, 2560, 512, b70::GGML_Q6_K, 1, 2560, 512), "mixed v Q6_K");
    req(!b70::gemma4_qkv_can_reuse_q4k_split(true, false, 1, false, false, true, true, true, 256, 2560, 2048, 512, true,  false, true,  32, b70::GGML_Q4_K, 1, 2560, 2048, b70::GGML_Q4_K_P, 1, 2560, 512, b70::GGML_Q4_K, 1, 2560, 512), "mixed k Q4_K_P");
}

#ifdef TEST_GPU_MODE
void fill_q4k(std::vector<uint8_t>& out, int N, int K, std::mt19937& rng) {
    const size_t rb = b70::ggml_row_bytes(b70::GGML_Q4_K, static_cast<uint64_t>(K));
    out.resize(static_cast<size_t>(N) * rb);
    std::uniform_int_distribution<uint32_t> bdist(0, 255);
    const uint16_t d_f16 = 0x2C00u;
    const uint16_t dmin_f16 = 0x2800u;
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

void repack_q4k_gpu(sycl::queue& q, uint8_t* d_w, int N, int K) {
    const size_t nb = static_cast<size_t>(K) / 256u;
    const size_t b_per_exp = static_cast<size_t>(N) * nb;
    const size_t bytes = b_per_exp * 144u;
    uint8_t* tmp = sycl::malloc_device<uint8_t>(bytes, q);
    if (!tmp) throw std::bad_alloc();
    constexpr size_t WG_SG = 8;
    const size_t num_wgs = (b_per_exp + WG_SG - 1) / WG_SG;
    q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * b70::B70_SG, WG_SG * b70::B70_SG),
        b70::RepackQ4KToPlanarKernel{d_w, tmp, b_per_exp, bytes, b_per_exp}
    );
    q.memcpy(d_w, tmp, bytes);
    q.wait_and_throw();
    sycl::free(tmp, q);
}

void run_gpu_tests(size_t& checks, size_t& failures) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::mt19937 rng(2502026);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);

    struct Geom { const char* name; uint32_t wtype; int K; int Q; int KV; int n_heads; int hd; };
    const Geom geoms[] = {
        {"E4B_SWA_Q4K",    b70::GGML_Q4_K,   2560, 2048,  512, 8, 256},
        {"E4B_FULL_Q4K",   b70::GGML_Q4_K,   2560, 4096, 1024, 8, 512},
        {"E4B_SWA_Q4K_P",  b70::GGML_Q4_K_P, 2560, 2048,  512, 8, 256},
    };
    constexpr int M = 256;

    for (const auto& g : geoms) {
        std::vector<uint8_t> h_wq, h_wk, h_wv;
        fill_q4k(h_wq, g.Q,  g.K, rng);
        fill_q4k(h_wk, g.KV, g.K, rng);
        fill_q4k(h_wv, g.KV, g.K, rng);
        std::vector<float> h_x(static_cast<size_t>(M) * g.K);
        std::vector<float> h_clob(static_cast<size_t>(M) * g.K);
        std::vector<float> h_qn(g.hd), h_kn(g.hd);
        for (float& v : h_x) v = xdist(rng);
        for (float& v : h_clob) v = -xdist(rng) * 3.0f;
        for (float& v : h_qn) v = 0.8f + xdist(rng) * 0.2f;
        for (float& v : h_kn) v = 0.8f + xdist(rng) * 0.2f;

        uint8_t* d_wq = sycl::malloc_device<uint8_t>(h_wq.size(), q);
        uint8_t* d_wk = sycl::malloc_device<uint8_t>(h_wk.size(), q);
        uint8_t* d_wv = sycl::malloc_device<uint8_t>(h_wv.size(), q);
        float* d_x       = sycl::malloc_device<float>(h_x.size(), q);
        float* d_x_work  = sycl::malloc_device<float>(h_x.size(), q);
        float* d_x_clob  = sycl::malloc_device<float>(h_clob.size(), q);
        float* d_qn = sycl::malloc_device<float>(g.hd, q);
        float* d_kn = sycl::malloc_device<float>(g.hd, q);
        float* d_q_ref = sycl::malloc_device<float>(static_cast<size_t>(M) * g.Q, q);
        float* d_k_ref = sycl::malloc_device<float>(static_cast<size_t>(M) * g.KV, q);
        float* d_v_ref = sycl::malloc_device<float>(static_cast<size_t>(M) * g.KV, q);
        float* d_q_can = sycl::malloc_device<float>(static_cast<size_t>(M) * g.Q, q);
        float* d_k_can = sycl::malloc_device<float>(static_cast<size_t>(M) * g.KV, q);
        float* d_v_can = sycl::malloc_device<float>(static_cast<size_t>(M) * g.KV, q);
        float* d_clob_out = sycl::malloc_device<float>(static_cast<size_t>(M) * g.KV, q);

        // Exclusive private scratch mirrors Gemma4Graph::d_qkv_p_ and d_qkv_sx_.
        const size_t need_p = 2u * static_cast<size_t>(M) * g.K;
        const size_t need_sx = static_cast<size_t>(M) * (g.K / 32);
        sycl::ext::oneapi::bfloat16* d_priv_p = sycl::malloc_device<sycl::ext::oneapi::bfloat16>(need_p, q);
        float* d_priv_sx = sycl::malloc_device<float>(need_sx, q);

        q.memcpy(d_wq, h_wq.data(), h_wq.size());
        q.memcpy(d_wk, h_wk.data(), h_wk.size());
        q.memcpy(d_wv, h_wv.data(), h_wv.size());
        if (g.wtype == b70::GGML_Q4_K_P) {
            repack_q4k_gpu(q, d_wq, g.Q,  g.K);
            repack_q4k_gpu(q, d_wk, g.KV, g.K);
            repack_q4k_gpu(q, d_wv, g.KV, g.K);
        }
        q.memcpy(d_x,      h_x.data(),    h_x.size() * sizeof(float));
        q.memcpy(d_x_work, h_x.data(),    h_x.size() * sizeof(float));
        q.memcpy(d_x_clob, h_clob.data(), h_clob.size() * sizeof(float));
        q.memcpy(d_qn,     h_qn.data(),   g.hd * sizeof(float));
        q.memcpy(d_kn,     h_kn.data(),   g.hd * sizeof(float));
        q.wait_and_throw();

        const uint16_t nan_bf16 = 0x7FC1u;
        const float nan_f32 = std::bit_cast<float>(0x7FC0DEADu);
        q.fill(reinterpret_cast<uint16_t*>(d_priv_p), nan_bf16, need_p);
        q.fill(d_priv_sx, nan_f32, need_sx);
        q.wait_and_throw();

        // Reference: 3 clean ordinary launch_gemm calls
        b70::launch_gemm(q, g.wtype, d_wq, d_x, d_q_ref, g.Q,  g.K, M);
        b70::launch_head_rmsnorm(q, d_q_ref, d_qn, M, g.n_heads, g.hd, 1e-6f);
        b70::launch_gemm(q, g.wtype, d_wk, d_x, d_k_ref, g.KV, g.K, M);
        b70::launch_gemm(q, g.wtype, d_wv, d_x, d_v_ref, g.KV, g.K, M);
        b70::launch_head_rmsnorm(q, d_k_ref, d_kn, M, g.KV / g.hd, g.hd, 1e-6f);
        b70::launch_head_rmsnorm(q, d_v_ref, nullptr, M, g.KV / g.hd, g.hd, 1e-6f);
        q.wait_and_throw();

        // Candidate: populate private (d_priv_p, d_priv_sx) ONCE from d_x_work, then:
        //   (1) fill d_x_work with NaN so any accidental re-read of source X corrupts output,
        //   (2) run a competing global-pool launch_gemm with d_x_clob AND switch context in xmx_scratch_pool on a
        //       genuinely distinct sycl::context between wq, wk, and wv to prove complete isolation from xmx_scratch_pool.
        b70::launch_xmx_split_x<2>(q, d_x_work, d_priv_p, d_priv_sx, M, M, g.K);
        q.fill(d_x_work, nan_f32, h_x.size());
        b70::launch_gemma4_q4k_m256_xmx_prepared_typed(q, g.wtype, d_wq, d_priv_p, d_priv_sx, d_q_can, g.Q, g.K);
        b70::launch_head_rmsnorm(q, d_q_can, d_qn, M, g.n_heads, g.hd, 1e-6f);

        // Interleave global xmx_scratch_pool clobber + genuinely distinct sycl::context!
        b70::launch_gemm(q, g.wtype, d_wk, d_x_clob, d_clob_out, g.KV, g.K, M);
        {
            sycl::context ctx_other(q.get_device());
            ++checks;
            if (ctx_other == q.get_context()) { ++failures; std::cerr << "FAIL distinct context check\n"; }
            sycl::queue q_other(ctx_other, q.get_device(), sycl::property::queue::in_order{});
            sycl::ext::oneapi::bfloat16* p_other = nullptr;
            float* sx_other = nullptr;
            b70::xmx_scratch_pool().acquire(q_other, need_p, need_sx, p_other, sx_other);
            q_other.wait_and_throw();
        }

        b70::launch_gemma4_q4k_m256_xmx_prepared_typed(q, g.wtype, d_wk, d_priv_p, d_priv_sx, d_k_can, g.KV, g.K);
        b70::launch_gemma4_q4k_m256_xmx_prepared_typed(q, g.wtype, d_wv, d_priv_p, d_priv_sx, d_v_can, g.KV, g.K);
        b70::launch_head_rmsnorm(q, d_k_can, d_kn, M, g.KV / g.hd, g.hd, 1e-6f);
        b70::launch_head_rmsnorm(q, d_v_can, nullptr, M, g.KV / g.hd, g.hd, 1e-6f);
        q.wait_and_throw();

        auto cmp = [&](const float* ref, const float* can, size_t n, const char* tag) {
            std::vector<float> hr(n), hc(n);
            q.memcpy(hr.data(), ref, n * sizeof(float));
            q.memcpy(hc.data(), can, n * sizeof(float));
            q.wait_and_throw();
            ++checks;
            if (std::memcmp(hr.data(), hc.data(), n * sizeof(float)) != 0) {
                ++failures;
                std::cerr << "FAIL GPU 0-ULP mismatch " << g.name << " " << tag << "\n";
            }
        };
        cmp(d_q_ref, d_q_can, static_cast<size_t>(M) * g.Q,  "Q");
        cmp(d_k_ref, d_k_can, static_cast<size_t>(M) * g.KV, "K");
        cmp(d_v_ref, d_v_can, static_cast<size_t>(M) * g.KV, "V");

        auto bench_arm = [&](bool prepared) {
            auto run_once = [&]() {
                if (prepared) {
                    b70::launch_xmx_split_x<2>(q, d_x, d_priv_p, d_priv_sx, M, M, g.K);
                    b70::launch_gemma4_q4k_m256_xmx_prepared_typed(q, g.wtype, d_wq, d_priv_p, d_priv_sx, d_q_can, g.Q, g.K);
                    b70::launch_head_rmsnorm(q, d_q_can, d_qn, M, g.n_heads, g.hd, 1e-6f);
                    b70::launch_gemma4_q4k_m256_xmx_prepared_typed(q, g.wtype, d_wk, d_priv_p, d_priv_sx, d_k_can, g.KV, g.K);
                    b70::launch_gemma4_q4k_m256_xmx_prepared_typed(q, g.wtype, d_wv, d_priv_p, d_priv_sx, d_v_can, g.KV, g.K);
                } else {
                    b70::launch_gemm(q, g.wtype, d_wq, d_x, d_q_can, g.Q,  g.K, M);
                    b70::launch_head_rmsnorm(q, d_q_can, d_qn, M, g.n_heads, g.hd, 1e-6f);
                    b70::launch_gemm(q, g.wtype, d_wk, d_x, d_k_can, g.KV, g.K, M);
                    b70::launch_gemm(q, g.wtype, d_wv, d_x, d_v_can, g.KV, g.K, M);
                }
            };
            for (int i = 0; i < 4; ++i) run_once();
            q.wait_and_throw();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) run_once();
            q.wait_and_throw();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        };
        const double ms_no = bench_arm(false);
        const double ms_re = bench_arm(true);
        std::cout << "BENCH #250 " << g.name << " M=256 split3_ms=" << ms_no
                  << " reuse_ms=" << ms_re << " speedup=" << (ms_no / ms_re) << "x\n";

        sycl::free(d_wq, q); sycl::free(d_wk, q); sycl::free(d_wv, q);
        sycl::free(d_x, q);  sycl::free(d_x_work, q); sycl::free(d_x_clob, q);
        sycl::free(d_qn, q); sycl::free(d_kn, q);
        sycl::free(d_q_ref, q); sycl::free(d_k_ref, q); sycl::free(d_v_ref, q);
        sycl::free(d_q_can, q); sycl::free(d_k_can, q); sycl::free(d_v_can, q);
        sycl::free(d_clob_out, q); sycl::free(d_priv_p, q); sycl::free(d_priv_sx, q);
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    bool gpu = (argc > 1 && std::string(argv[1]) == "--gpu");
    size_t checks = 0, failures = 0;
    check_admission_matrix(checks, failures);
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
