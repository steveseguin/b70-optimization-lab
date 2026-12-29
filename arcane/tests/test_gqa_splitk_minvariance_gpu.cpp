// Standalone Card-5 canary: verify 0-ULP M-invariance across M=1..8 for launch_gqa_attn_impl
// (GqaSplitK per-row M=1 partitions, 8 MiB chunking, 128-key straddle with/without SWA, n_heads%8!=0,
// SWA 127/128 boundaries, F16 + Q8_0 KV, and VerifyScope partial-scratch flash-decode guard).
#include "kernel_plan_config.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace {
template <class T>
struct SharedBuf {
    sycl::queue& q;
    T* ptr;
    SharedBuf(sycl::queue& q_, std::size_t n) : q(q_), ptr(sycl::malloc_shared<T>(n, q_)) {
        if (!ptr) throw std::bad_alloc();
    }
    ~SharedBuf() { sycl::free(ptr, q); }
    SharedBuf(const SharedBuf&) = delete;
    SharedBuf& operator=(const SharedBuf&) = delete;
};

struct Case {
    int hd;
    int n_heads;
    int n_kv_heads;
    int swa_window;
    int pos0;
    bool q8_kv;
    bool use_small_fd_scratch;
};
} // namespace

int main() {
    if (!b70::detail::gqa_splitk_enabled()) {
        std::cerr << "FAIL B70_GQA_SPLITK must be enabled for GqaSplitK invariance test\n";
        return 1;
    }
    if (b70::detail::gqa_splitk_row_splits(127, 16, 256) != 0 ||
        b70::detail::gqa_splitk_row_splits(128, 16, 256) <= 0 ||
        !b70::detail::gqa_splitk_straddles_128(125, 4, 1024) ||
        b70::detail::gqa_splitk_straddles_128(125, 4, 127)) {
        std::cerr << "FAIL gqa_splitk helper boundary check\n";
        return 1;
    }

    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    constexpr int MAX_CTX = 2400;
    constexpr int MAX_M = 8;
    constexpr int MAX_H = 16;
    constexpr int MAX_KVH = 8;
    constexpr int MAX_HD = 512;

    SharedBuf<float> d_Q(q, static_cast<size_t>(MAX_M) * MAX_H * MAX_HD);
    SharedBuf<float> d_out_ref(q, static_cast<size_t>(MAX_M) * MAX_H * MAX_HD);
    SharedBuf<float> d_out_bat(q, static_cast<size_t>(MAX_M) * MAX_H * MAX_HD);
    SharedBuf<sycl::half> d_kf16(q, static_cast<size_t>(MAX_CTX) * MAX_KVH * MAX_HD);
    SharedBuf<sycl::half> d_vf16(q, static_cast<size_t>(MAX_CTX) * MAX_KVH * MAX_HD);
    SharedBuf<int8_t> d_kq8(q, static_cast<size_t>(MAX_CTX) * MAX_KVH * MAX_HD);
    SharedBuf<int8_t> d_vq8(q, static_cast<size_t>(MAX_CTX) * MAX_KVH * MAX_HD);
    SharedBuf<sycl::half> d_ksc(q, static_cast<size_t>(MAX_CTX) * MAX_KVH * (MAX_HD / 32));
    SharedBuf<sycl::half> d_vsc(q, static_cast<size_t>(MAX_CTX) * MAX_KVH * (MAX_HD / 32));
    // Exact M=1 cap scratch for hd=256, n_heads=16, max splits=16 -> tests VerifyScope partial-scratch chunking.
    constexpr size_t SMALL_FD_FLOATS = 16u * 16u * (256u + 2u);
    SharedBuf<float> d_fd_scratch(q, SMALL_FD_FLOATS);

    std::mt19937 rng(20261214);
    std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> qdist(-127, 127);

    for (size_t i = 0; i < static_cast<size_t>(MAX_M) * MAX_H * MAX_HD; ++i)
        d_Q.ptr[i] = fdist(rng);
    for (size_t i = 0; i < static_cast<size_t>(MAX_CTX) * MAX_KVH * MAX_HD; ++i) {
        d_kf16.ptr[i] = sycl::half(fdist(rng));
        d_vf16.ptr[i] = sycl::half(fdist(rng));
        d_kq8.ptr[i] = static_cast<int8_t>(qdist(rng));
        d_vq8.ptr[i] = static_cast<int8_t>(qdist(rng));
    }
    for (size_t i = 0; i < static_cast<size_t>(MAX_CTX) * MAX_KVH * (MAX_HD / 32); ++i) {
        d_ksc.ptr[i] = sycl::half(0.05f + 0.01f * (i % 7));
        d_vsc.ptr[i] = sycl::half(0.05f + 0.01f * (i % 5));
    }

    const std::vector<Case> cases = {
        {128, 16, 4,    0,  125, false, false},
        {128, 16, 4,    0, 2382, true,  false},
        {256,  4, 2,    0,  190, false, false}, // TP=4 n_heads % 8 != 0 + splits step 2->3
        {256, 16, 4,    0,  125, false, false},
        {256, 16, 4, 1024,  125, false, false}, // SWA straddle of 128
        {256, 16, 4,  127,  200, false, false}, // SWA 127 (fallback)
        {256, 16, 4,  128,  200, false, false}, // SWA 128 (split-K)
        {256, 16, 4,    0, 2382, false, false},
        {256, 16, 4,    0, 2382, true,  false},
        {256, 16, 4,    0,  256, false, true},  // VerifyScope M=1-sized non-null fd256 scratch
        {256, 16, 8, 1024, 1022, false, false},
        {256, 16, 8, 1024, 2382, true,  false},
        {512, 16, 8,    0,  125, false, false},
        {512, 16, 8,    0, 2382, false, false}, // > 8 MiB at M=8 -> triggers 8 MiB chunking
        {512, 16, 8,    0, 2382, true,  false},
    };

    b70::GqaSplitKWorkspace splitk_ws;
    size_t checked = 0;
    for (const auto& c : cases) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.hd));
        const size_t row_elems = static_cast<size_t>(c.n_heads) * c.hd;
        splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(MAX_M, c.pos0 + MAX_M, c.n_heads, c.hd, c.swa_window));
        float* sc = c.use_small_fd_scratch ? d_fd_scratch.ptr : nullptr;
        size_t sc_n = c.use_small_fd_scratch ? SMALL_FD_FLOATS : 0;

        for (int m = 0; m < MAX_M; ++m) {
            if (c.q8_kv) {
                b70::launch_gqa_attn_impl<true>(
                    q, d_Q.ptr + static_cast<size_t>(m) * row_elems,
                    nullptr, nullptr, d_kq8.ptr, d_ksc.ptr, d_vq8.ptr, d_vsc.ptr,
                    d_out_ref.ptr + static_cast<size_t>(m) * row_elems,
                    1, c.pos0 + m, c.n_heads, c.n_kv_heads, c.hd, scale, c.swa_window, sc, sc_n, &splitk_ws,
                    b70::kernel_plan::ops_dispatch_plan<true>());
            } else {
                b70::launch_gqa_attn_impl<false>(
                    q, d_Q.ptr + static_cast<size_t>(m) * row_elems,
                    d_kf16.ptr, d_vf16.ptr, nullptr, nullptr, nullptr, nullptr,
                    d_out_ref.ptr + static_cast<size_t>(m) * row_elems,
                    1, c.pos0 + m, c.n_heads, c.n_kv_heads, c.hd, scale, c.swa_window, sc, sc_n, &splitk_ws,
                    b70::kernel_plan::ops_dispatch_plan<false>());
            }
        }
        q.wait_and_throw();

        for (int M = 2; M <= MAX_M; ++M) {
            std::fill_n(d_out_bat.ptr, static_cast<size_t>(M) * row_elems, -777.0f);
            {
                b70::VerifyScope vs(true);
                if (c.q8_kv) {
                    b70::launch_gqa_attn_impl<true>(
                        q, d_Q.ptr, nullptr, nullptr, d_kq8.ptr, d_ksc.ptr, d_vq8.ptr, d_vsc.ptr,
                        d_out_bat.ptr, M, c.pos0, c.n_heads, c.n_kv_heads, c.hd, scale, c.swa_window, sc, sc_n, &splitk_ws,
                        b70::kernel_plan::ops_dispatch_plan<true>());
                } else {
                    b70::launch_gqa_attn_impl<false>(
                        q, d_Q.ptr, d_kf16.ptr, d_vf16.ptr, nullptr, nullptr, nullptr, nullptr,
                        d_out_bat.ptr, M, c.pos0, c.n_heads, c.n_kv_heads, c.hd, scale, c.swa_window, sc, sc_n, &splitk_ws,
                        b70::kernel_plan::ops_dispatch_plan<false>());
                }
            }
            q.wait_and_throw();

            const size_t cmp_bytes = static_cast<size_t>(M) * row_elems * sizeof(float);
            if (std::memcmp(d_out_bat.ptr, d_out_ref.ptr, cmp_bytes) != 0) {
                std::cerr << "FAIL M-invariance mismatch: hd=" << c.hd << " nh=" << c.n_heads << " q8=" << c.q8_kv
                          << " swa=" << c.swa_window << " pos0=" << c.pos0 << " M=" << M << "\n";
                return 1;
            }
            ++checked;
        }
    }
    std::cout << "PASS test_gqa_splitk_minvariance_gpu: " << checked << " batched M-invariance cases (0-ULP bit-exact)\n";
    return 0;
}
