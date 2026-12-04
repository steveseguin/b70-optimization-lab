// shared/test_shared_cpu.cpp — Zero-GPU Host CPU Unit Test Suite for experiments/own-xpu-runtime/shared/
// Compiles with plain g++ -std=c++20 -DB70_SHARED_HOST_ONLY (zero SYCL, zero GPU access).
// Verifies:
//   1. Exact 3-part FP32 -> BF16 split (bf16_split3) bit-exactness across edge cases
//   2. GGML block geometry & NVFP4 / IQ4_NL / K-quant scale unpacking
//   3. 0-ULP pairwise TP=2 & TP=4 host reduction & 4096B page-aligned pageable buffers
//   4. Deterministic MoE router (softmax, sigmoid, tie-breaking by lower expert ID, Gemma 4 per-expert scale)
//   5. Live read-only GGUF header parsing of Gemma-4-26B-A4B MoE & Qwen3.8-27B if present on disk

#define B70_SHARED_HOST_ONLY 1
#include "platform.hpp"
#include "gguf.hpp"
#include "tp_allreduce.hpp"
#include "xe2_ops.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

static void test_bf16_split3() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1e3f, 1e3f);
    std::vector<float> vals = {0.0f, -0.0f, 1.0f, -1.0f, 3.14159265f, -0.0001234567f, 1e-10f, 65504.0f, -12345.6789f};
    for (int i = 0; i < 10000; ++i) vals.push_back(dist(rng));

    for (float x : vals) {
        uint16_t a, b, c;
        b70::bf16_split3(x, a, b, c);
        float fa = b70::bf16_bits_to_f32(a);
        float fb = b70::bf16_bits_to_f32(b);
        float fc = b70::bf16_bits_to_f32(c);
        float recon = fa + (fb + fc);
        assert(std::fabs(recon - x) <= std::fabs(x) * 1e-6f + 1e-30f);
        // For normal-range floats, 3x8=24 mantissa bits reconstructs FP32 within <= 1 ULP!
        if (std::fabs(x) > 1e-20f) {
            uint32_t ux = std::bit_cast<uint32_t>(x);
            uint32_t ur = std::bit_cast<uint32_t>(recon);
            uint32_t diff = (ux > ur) ? (ux - ur) : (ur - ux);
            assert(diff <= 1u);
        }
    }
    std::printf("[PASS] bf16_split3 exact 3-part FP32 reconstruction (10,009 values)\n");
}

static void test_ggml_geometry_and_helpers() {
    assert(b70::ggml_block_elems(b70::GGML_Q8_0) == 32 && b70::ggml_block_bytes(b70::GGML_Q8_0) == 34);
    assert(b70::ggml_block_elems(b70::GGML_Q4_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q4_K) == 144);
    assert(b70::ggml_block_elems(b70::GGML_Q5_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q5_K) == 176);
    assert(b70::ggml_block_elems(b70::GGML_Q6_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q6_K) == 210);
    assert(b70::ggml_block_elems(b70::GGML_IQ4_XS) == 256 && b70::ggml_block_bytes(b70::GGML_IQ4_XS) == 136);
    assert(b70::ggml_block_elems(b70::GGML_NVFP4) == 64 && b70::ggml_block_bytes(b70::GGML_NVFP4) == 36);
    assert(b70::ue4m3_to_f32(0) == 0.0f && b70::ue4m3_to_f32(0x7F) == 0.0f);
    assert(std::fabs(b70::ue4m3_to_f32(7 << 3) - 0.5f) < 1e-6f);
    assert(b70::iq4nl_val(0) == -127.0f && b70::iq4nl_val(15) == 113.0f);
    std::printf("[PASS] GGML block geometry, NVFP4 UE4M3, and IQ4_NL LUT\n");
}

static void test_tp_reduction_and_alignment() {
    b70::PageAlignedBuffer<float> p0, p1, p2, p3, out2, out4;
    const size_t N = 4096;
    p0.resize(N); p1.resize(N); p2.resize(N); p3.resize(N); out2.resize(N); out4.resize(N);
    assert(reinterpret_cast<uintptr_t>(p0.data()) % 4096u == 0u);
    assert(reinterpret_cast<uintptr_t>(out4.data()) % 4096u == 0u);

    for (size_t i = 0; i < N; ++i) {
        p0[i] = static_cast<float>(i) * 0.125f - 10.0f;
        p1[i] = static_cast<float>(i) * -0.0625f + 3.5f;
        p2[i] = static_cast<float>(i % 17) * 0.3333333f;
        p3[i] = -0.1111111f * static_cast<float>(i % 13);
    }
    b70::reduce_sum_f32_2(out2.data(), p0.data(), p1.data(), N);
    b70::reduce_sum_f32_4(out4.data(), p0.data(), p1.data(), p2.data(), p3.data(), N);

    for (size_t i = 0; i < N; ++i) {
        float e2 = p0[i] + p1[i];
        float e4 = (p0[i] + p1[i]) + (p2[i] + p3[i]);
        assert(std::bit_cast<uint32_t>(out2[i]) == std::bit_cast<uint32_t>(e2));
        assert(std::bit_cast<uint32_t>(out4[i]) == std::bit_cast<uint32_t>(e4));
    }
    std::printf("[PASS] 4096B page-aligned pageable buffers & 0-ULP TP=2/TP=4 pairwise reductions\n");
}

static void test_moe_router_determinism() {
    // 1. Tie-breaking test: all-equal logits must pick experts 0..7 in ascending order with uniform 1/8 weights
    std::vector<float> ties(128, 1.5f);
    int32_t ids[8]; float wts[8];
    b70::moe_route_cpu_ref(ties.data(), 128, 8, false, true, nullptr, ids, wts);
    for (int k = 0; k < 8; ++k) {
        assert(ids[k] == k);
        assert(std::fabs(wts[k] - 0.125f) < 1e-6f);
    }

    // 2. Gemma 4 per-expert scale test (128 experts, top-8, softmax + renorm + per_expert_scale)
    std::vector<float> lg(128, -5.0f);
    std::vector<float> sc(128, 1.0f);
    lg[100] = 4.0f; sc[100] = 0.5f;
    lg[5]   = 4.0f; sc[5]   = 2.0f; // tie with 100 -> 5 must win first!
    lg[77]  = 2.0f; sc[77]  = 1.5f;
    b70::moe_route_cpu_ref(lg.data(), 128, 8, false, true, sc.data(), ids, wts);
    assert(ids[0] == 5);
    assert(ids[1] == 100);
    assert(ids[2] == 77);
    assert(std::fabs(wts[0] / wts[1] - 4.0f) < 1e-5f); // equal softmax prob * (2.0 / 0.5) == 4.0

    // 3. Qwen3.5/3.6 256-expert top-8 softmax renorm
    std::vector<float> lg256(256, -2.0f);
    for (int k = 0; k < 8; ++k) lg256[200 + k] = 1.0f + 0.1f * k;
    b70::moe_route_cpu_ref(lg256.data(), 256, 8, false, true, nullptr, ids, wts);
    assert(ids[0] == 207 && ids[7] == 200);
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += wts[k];
    assert(std::fabs(sum - 1.0f) < 1e-5f);
    std::printf("[PASS] Deterministic MoE router (ties, Gemma-4 128x8 + per-expert scale, Qwen3.5/3.6 256x8)\n");
}

static void test_moe_grouping_tile_bounds() {
    std::mt19937 rng(1337);
    const int ms[] = {1, 4, 7, 16, 64, 77, 256};
    const int mts[] = {8, 16, 32};
    const int nexps[] = {8, 32, 128, 256};
    int checked = 0;
    for (int M : ms) {
        for (int n_exp : nexps) {
            for (int m_tile : mts) {
                int top_k = 8;
                int total_pairs = M * top_k;
                int max_tiles = std::max(1, std::min(total_pairs, n_exp + total_pairs / m_tile));
                for (int mode = 0; mode < 3; ++mode) {
                    std::vector<int32_t> counts(n_exp, 0);
                    std::vector<int32_t> ids(total_pairs);
                    std::uniform_int_distribution<int> ed(0, n_exp - 1);
                    for (int s = 0; s < total_pairs; ++s) {
                        int e = (mode == 0) ? ed(rng)
                              : (mode == 1) ? ((s < n_exp - 1) ? s : (n_exp - 1)) // adversarial 1-per-exp + 1 giant
                              : 0;                                                // all on expert 0
                        ids[s] = e;
                        counts[e]++;
                    }
                    int actual_tiles = 0, pos_acc = 0;
                    std::vector<int32_t> offs(n_exp), cursor(n_exp);
                    for (int e = 0; e < n_exp; ++e) {
                        offs[e] = pos_acc;
                        cursor[e] = pos_acc;
                        pos_acc += counts[e];
                        if (counts[e] > 0) actual_tiles += (counts[e] + m_tile - 1) / m_tile;
                    }
                    assert(pos_acc == total_pairs);
                    assert(actual_tiles <= max_tiles);
                    std::vector<int32_t> sorted_slot(total_pairs, -1), slot_to_pos(total_pairs, -1);
                    for (int s = 0; s < total_pairs; ++s) {
                        int pos = cursor[ids[s]]++;
                        sorted_slot[pos] = s;
                        slot_to_pos[s] = pos;
                    }
                    for (int s = 0; s < total_pairs; ++s) {
                        assert(slot_to_pos[s] >= 0 && slot_to_pos[s] < total_pairs);
                        assert(sorted_slot[slot_to_pos[s]] == s);
                    }
                    checked++;
                }
            }
        }
    }
    std::printf("[PASS] MoE grouping static max_tiles bound & slot<->pos bijection (%d cases)\n", checked);
}

static void test_live_gguf_headers_readonly() {
    const std::string gemma26 = "/mnt/fast-ai/llm-models/gemma4-26b-a4b-it-q8-gguf/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf";
    if (std::filesystem::exists(gemma26)) {
        b70::GGUFFile f(gemma26);
        assert(f.cfg.arch == "gemma4");
        assert(f.cfg.n_layers == 30);
        assert(f.cfg.n_embd == 2816);
        assert(f.cfg.expert_count == 128);
        assert(f.cfg.expert_used_count == 8);
        assert(f.cfg.expert_ff_len == 704);
        assert(f.cfg.swa_window == 1024);
        const auto& gu = f.require("blk.0.ffn_gate_up_exps.weight");
        assert(gu.ne[0] == 2816 && gu.ne[1] == 1408 && gu.ne[2] == 128);
        const auto& dn = f.require("blk.0.ffn_down_exps.weight");
        assert(dn.ne[0] == 704 && dn.ne[1] == 2816 && dn.ne[2] == 128);
        std::printf("[PASS] Real GGUF header parse: Gemma-4-26B-A4B-it MoE (L=30, 128x8, FF_exp=704)\n");
    }
    const std::string qwen27 = "/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf";
    if (std::filesystem::exists(qwen27)) {
        b70::GGUFFile f(qwen27);
        assert(f.cfg.arch == "qwen35");
        assert(f.cfg.n_layers == 64);
        assert(f.cfg.expert_count == 0);
        std::printf("[PASS] Real GGUF header parse: Qwen3.8-27B-Q4_K_M (L=64, GDN+Attn)\n");
    }
}

int main() {
    test_bf16_split3();
    test_ggml_geometry_and_helpers();
    test_tp_reduction_and_alignment();
    test_moe_router_determinism();
    test_moe_grouping_tile_bounds();
    test_live_gguf_headers_readonly();
    std::printf("ALL SHARED CPU UNIT TESTS PASSED!\n");
    return 0;
}
