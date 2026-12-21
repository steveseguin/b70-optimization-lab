// Host-only dispatch and allocation checks for Wave-25E.
#include "../include/kernels/attention/xe2_dsv41_wide_attn.hpp"
#include "../src/models/deepseek41_unsloth_bal_m16.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using detail::F32Path;

int check_dispatch() {
    struct Shape { int n, k, first_dpas_m; };
    constexpr Shape shapes[] = {
        {384, 5120, 33},  // router
        {512, 5120, 33},  // comp_kv_gate
        {4096, 1280, 16}, // idx_q_b
        {32, 5120, 64},   // idx_proj
        {128, 512, 64},   // idx_k
        // Width boundaries, a partial K tile and the original prefill guards.
        {383, 64, 64}, {1023, 64, 33}, {1024, 64, 16}, {1024, 96, 16},
        {15, 64, 0}, {16, 64, 64}, {1024, 63, 0},
    };
    std::vector<float> w(4096 * 1280), x(512 * 5120), y(512 * 4096);
    int checks = 0;
    for (auto [n, k, first] : shapes) {
        for (int m : {1, 8, 12, 15, 16, 24, 31, 32, 33, 48, 63, 64, 512}) {
            for (bool slm : {false, true})
            for (bool exact : {false, true})
            for (bool balanced : {false, true})
            for (bool dpas_slm : {false, true}) {
                auto expected = k % 64 ? F32Path::direct : exact ? F32Path::esimd :
                                slm && m >= 5 ? F32Path::slm : F32Path::direct;
#ifndef B70_XE_LPG
                if (balanced && first && m >= first)
                    expected = dpas_slm && m >= 32 && n >= 64 ? F32Path::dpas_slm_balanced
                                                              : F32Path::dpas_balanced;
#endif
                const auto got = detail::validate_matmul_f32(w.data(), x.data(), y.data(), m, n, k,
                                                            nullptr, slm, exact, balanced, dpas_slm);
                if (got != expected) {
                    std::fprintf(stderr, "M=%d N=%d K=%d slm=%d exact=%d balanced=%d dpas_slm=%d "
                                         "got=%d expected=%d\n", m, n, k, slm, exact, balanced,
                                 dpas_slm, int(got), int(expected));
                    throw std::runtime_error("unexpected FP32 dispatch");
                }
                ++checks;
            }
        }
    }
    return checks;
}

void check_sizing() {
    for (int slots = 1; slots <= kMaxWideSlots; ++slots) {
        for (int base : {1, 8}) {
            const int chunk = wide_min_chunk(base, slots);
            if (chunk < base || chunk < slots || (chunk != base && chunk != slots) ||
                select_scratch_floats_needed(chunk) < size_t(slots) * 4608)
                throw std::runtime_error("invalid wide preflight chunk");
            for (int rows : {chunk, 64, 128, 512, 2048}) {
                const size_t actual = wide_window_elements(kSwa, rows, slots, kHeadDim);
                const size_t sequential = size_t(kSwa + rows) * kHeadDim;
                const size_t wide = size_t(slots) * kSwa * kHeadDim;
                if (actual < sequential || actual < wide || (actual != sequential && actual != wide))
                    throw std::runtime_error("invalid wide window allocation");
            }
        }
    }
}
} // namespace

int main() {
#ifdef B70_SHARED_HOST_ONLY
    // A declined wide launch must leave the per-row fallback available.
    struct Queue {} q;
    WideTopkSlots topk{};
    WideAttnSlots attn{};
    if (select_lightning_topk_wide(q, topk) || attend_and_update_window_tiled_wide(q, attn) ||
        attend_and_update_window_dpas_wide(q, attn) ||
        b70::dsv41_unsloth_bal_m16::try_launch_q8p_gemm_m16_nt2(q) ||
        b70::dsv41_unsloth_bal_m16::try_launch_q6k_xmx_gemm_m16_nt1(q))
        throw std::runtime_error("host-only launcher accepted device work");
#endif
    const int checks = check_dispatch();
    check_sizing();
    std::printf("W25E_DSV41_WIDE_OPT_CPU_PASS dispatch=%d\n", checks);
}
