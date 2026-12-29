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
#include "xe2_host_cache.hpp"
#include "gguf.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"
#include "tp_allreduce.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "../src/models/xe2_gdn_fused.hpp"
#include "../src/models/xe2_qsa_decode.hpp"
#include "dispatch_m.hpp"
#include "../src/models/qwen4_dflash2_host.hpp"
#include "tp_p2p_ink_host.hpp"
#include "../tools/b70_cli_args.hpp"
#include "../src/models/xe2_inkling_ops.hpp"
#include "xe2_sampler.hpp"
#include "../src/models/inkling2_vision.hpp"   // includes inkling2_cache.hpp

#include <sys/stat.h>
#include <sys/types.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <cassert>
#include <cmath>
#include <iterator>
#include <limits>
#include <string>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <regex>
#include <thread>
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

static void test_q5_0_embed_lookup() {
    using namespace b70;
    assert(ggml_block_elems(GGML_Q5_0) == 32 && ggml_block_bytes(GGML_Q5_0) == 22);
    assert(ggml_row_bytes(GGML_Q5_0, 64) == 44);
    for (auto type : {GGML_Q2_K, GGML_Q3_K, GGML_IQ1_S, GGML_Q8_0, GGML_Q4_0, GGML_Q5_0,
                      GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ4_NL, GGML_IQ4_XS, GGML_F16, GGML_BF16, GGML_F32}) {
        assert(is_embed_lookup_supported(type));
        require_embed_lookup_supported("token_embd.weight", type);
    }
    static_assert(!is_embed_lookup_supported(GGML_NVFP4) && !is_embed_lookup_supported(GGML_PTQ1_0));
    try {
        require_embed_lookup_supported("token_embd.weight", GGML_NVFP4);
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(std::string_view(e.what()) == "Unsupported embedding tensor type for token_embd.weight: NVFP4 (40)");
    }

    // Compare both halves with Gemv1R's paired-lane shifts, including the unaligned qh word.
    for (int bit = 0; bit < 32; ++bit) {
        uint8_t row[44]{};
        for (int b = 0; b < 2; ++b) {
            auto* blk = row + 22 * b;
            blk[1] = b ? 0xbe : 0x38; // FP16 -1.5 or 0.5
            const float d = b ? -1.5f : 0.5f;
            const uint32_t qh = (1u << bit) ^ (b ? 0xffffffffu : 0u);
            for (int j = 0; j < 4; ++j) blk[2 + j] = static_cast<uint8_t>(qh >> (8 * j));
            for (int lane = 0; lane < 16; ++lane) {
                const int lo = (lane + bit) & 15, hi = 15 - lo;
                blk[6 + lane] = static_cast<uint8_t>(lo | (hi << 4));
                const int xh0 = static_cast<int>(((qh >> lane) << 4) & 0x10u);
                const int xh1 = static_cast<int>((qh >> (lane + 12)) & 0x10u);
                const int k = 32 * b + lane;
                assert(std::bit_cast<uint32_t>(dequant_q5_0_elem_cpu(row, k)) ==
                       std::bit_cast<uint32_t>(d * ((lo | xh0) - 16)));
                assert(std::bit_cast<uint32_t>(dequant_q5_0_elem_cpu(row, k + 16)) ==
                       std::bit_cast<uint32_t>(d * ((hi | xh1) - 16)));
            }
        }
    }
    std::printf("[PASS] Wave-17Z Q5_0 embedding lookup (32 high bits, both nibbles, 0 ULP) and type validation\n");
}

static void test_ggml_geometry_and_helpers() {
    assert(b70::ggml_block_elems(b70::GGML_Q8_0) == 32 && b70::ggml_block_bytes(b70::GGML_Q8_0) == 34);
    assert(b70::ggml_block_elems(b70::GGML_Q2_0) == 64 && b70::ggml_block_bytes(b70::GGML_Q2_0) == 18 && std::string(b70::ggml_type_name(b70::GGML_Q2_0)) == "Q2_0");
    static_assert(b70::GGML_PQ2_0 == 142 && b70::GGML_PTQ1_0 == 143);
    assert(b70::ggml_block_elems(b70::GGML_PQ2_0) == 128 && b70::ggml_block_bytes(b70::GGML_PQ2_0) == 34);
    assert(b70::ggml_block_elems(b70::GGML_PTQ1_0) == 128 && b70::ggml_block_bytes(b70::GGML_PTQ1_0) == 28);
    assert(std::string(b70::ggml_type_name(b70::GGML_PQ2_0)) == "PQ2_0");
    assert(std::string(b70::ggml_type_name(b70::GGML_PTQ1_0)) == "PTQ1_0");
    assert(b70::ggml_block_elems(b70::GGML_IQ1_S) == 256 && b70::ggml_block_bytes(b70::GGML_IQ1_S) == 50 && std::string(b70::ggml_type_name(b70::GGML_IQ1_S)) == "IQ1_S");
    assert(b70::ggml_block_elems(b70::GGML_Q4_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q4_K) == 144);
    assert(b70::ggml_block_elems(b70::GGML_Q5_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q5_K) == 176);
    assert(b70::ggml_block_elems(b70::GGML_Q6_K) == 256 && b70::ggml_block_bytes(b70::GGML_Q6_K) == 210);
    assert(b70::ggml_block_elems(b70::GGML_Q4_K_P) == 256 && b70::ggml_block_bytes(b70::GGML_Q4_K_P) == 144);
    assert(b70::ggml_block_elems(b70::GGML_Q5_K_P) == 256 && b70::ggml_block_bytes(b70::GGML_Q5_K_P) == 176);
    assert(b70::ggml_block_elems(b70::GGML_Q6_K_P) == 256 && b70::ggml_block_bytes(b70::GGML_Q6_K_P) == 210);
    assert(b70::ggml_block_elems(b70::GGML_IQ1_M) == 256 && b70::ggml_block_bytes(b70::GGML_IQ1_M) == 56 && std::string(b70::ggml_type_name(b70::GGML_IQ1_M)) == "IQ1_M");
    assert(b70::ggml_block_elems(b70::GGML_IQ2_XXS) == 256 && b70::ggml_block_bytes(b70::GGML_IQ2_XXS) == 66 && std::string(b70::ggml_type_name(b70::GGML_IQ2_XXS)) == "IQ2_XXS");
    assert(b70::ggml_block_elems(b70::GGML_IQ2_XS) == 256 && b70::ggml_block_bytes(b70::GGML_IQ2_XS) == 74 && std::string(b70::ggml_type_name(b70::GGML_IQ2_XS)) == "IQ2_XS");
    assert(b70::ggml_block_elems(b70::GGML_IQ2_S) == 256 && b70::ggml_block_bytes(b70::GGML_IQ2_S) == 82 && std::string(b70::ggml_type_name(b70::GGML_IQ2_S)) == "IQ2_S");
    assert(b70::ggml_block_elems(b70::GGML_IQ3_XXS) == 256 && b70::ggml_block_bytes(b70::GGML_IQ3_XXS) == 98 && std::string(b70::ggml_type_name(b70::GGML_IQ3_XXS)) == "IQ3_XXS");
    assert(b70::ggml_block_elems(b70::GGML_IQ3_S) == 256 && b70::ggml_block_bytes(b70::GGML_IQ3_S) == 110 && std::string(b70::ggml_type_name(b70::GGML_IQ3_S)) == "IQ3_S");
    assert(b70::ggml_block_elems(b70::GGML_IQ4_XS) == 256 && b70::ggml_block_bytes(b70::GGML_IQ4_XS) == 136);
    assert(b70::ggml_block_elems(b70::GGML_NVFP4) == 64 && b70::ggml_block_bytes(b70::GGML_NVFP4) == 36);
    assert(b70::ue4m3_to_f32(0) == 0.0f && b70::ue4m3_to_f32(0x7F) == 0.0f);
    assert(std::fabs(b70::ue4m3_to_f32(7 << 3) - 0.5f) < 1e-6f);
    assert(b70::iq4nl_val(0) == -127.0f && b70::iq4nl_val(15) == 113.0f);
    std::printf("[PASS] GGML block geometry, NVFP4 UE4M3, and IQ4_NL LUT\n");
}

static void test_prism_ternary_dequant() {
    auto put16 = [](uint8_t* p, uint16_t v) { p[0] = static_cast<uint8_t>(v); p[1] = static_cast<uint8_t>(v >> 8); };
    std::array<uint8_t, 34> pq{};
    put16(pq.data(), 0x3800); // 0.5
    for (size_t i = 2; i < pq.size(); ++i) pq[i] = static_cast<uint8_t>(i * 37 + 11);
    std::array<float, 128> got{}, expected{};
    b70::dequant_row(b70::GGML_PQ2_0, pq.data(), got.data(), 128);
    for (int j = 0; j < 128; ++j) {
        const int q = (pq[2 + j / 4] >> (2 * (j % 4))) & 3;
        expected[j] = 0.5f * static_cast<float>(q - 1);
    }
    for (size_t j = 0; j < got.size(); ++j)
        assert(std::bit_cast<uint32_t>(got[j]) == std::bit_cast<uint32_t>(expected[j]));

    std::array<uint8_t, 28> ptq{};
    for (size_t i = 0; i < 26; ++i) ptq[i] = static_cast<uint8_t>(i * 53 + 7);
    put16(ptq.data() + 26, 0xbc00); // -1
    b70::dequant_row(b70::GGML_PTQ1_0, ptq.data(), got.data(), 128);
    constexpr int pow3[5] = {1, 3, 9, 27, 81};
    for (int j = 0; j < 128; ++j) {
        int byte = 0, n = 0;
        if (j < 80) {
            byte = j % 16;
            n = j / 16;
        } else if (j < 120) {
            const int k = j - 80;
            byte = 16 + k % 8;
            n = k / 8;
        } else {
            const int k = j - 120;
            byte = 24 + k % 2;
            n = k / 2;
        }
        const uint8_t q = static_cast<uint8_t>(ptq[byte] * pow3[n]);
        expected[j] = -static_cast<float>(((static_cast<uint16_t>(q) * 3) >> 8) - 1);
    }
    for (size_t j = 0; j < got.size(); ++j)
        assert(std::bit_cast<uint32_t>(got[j]) == std::bit_cast<uint32_t>(expected[j]));
    // Distinct consecutive blocks catch a wrong byte stride or reused scale.
    for (uint32_t type : {b70::GGML_PQ2_0, b70::GGML_PTQ1_0}) {
        const size_t bytes = b70::ggml_block_bytes(type);
        std::vector<uint8_t> blocks(bytes * 2, 0);
        const size_t scale = type == b70::GGML_PQ2_0 ? 0 : 26;
        put16(blocks.data() + scale, 0x8000); // -0
        put16(blocks.data() + bytes + scale, 0x0001); // smallest positive FP16
        std::array<float, 256> rows{};
        b70::dequant_row(type, blocks.data(), rows.data(), 256);
        for (size_t i = 0; i < 128; ++i) {
            assert(std::bit_cast<uint32_t>(rows[i]) == 0u);
            assert(rows[i + 128] == -0x1p-24f);
        }
    }
    bool rejected = false;
    try { b70::dequant_row(b70::GGML_PTQ1_0, ptq.data(), got.data(), 127); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::printf("[PASS] Prism PQ2_0/PTQ1_0 exact 128-element dequant layout and FP16 scales\n");
}

static void test_q20_iq1s_dequant() {
    static_assert(b70::GGML_Q2_0 == 42 && b70::GGML_IQ1_S == 19);
    std::vector<uint8_t> q20(2 * 18);
    auto put16 = [](uint8_t* p, uint16_t v) { p[0] = static_cast<uint8_t>(v); p[1] = static_cast<uint8_t>(v >> 8); };
    put16(q20.data(), 0x3c00);       // +1
    put16(q20.data() + 18, 0x3555); // +1/3
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 16; ++j) q20[b * 18 + 2 + j] = static_cast<uint8_t>(j * 73 + b * 91);
    std::vector<float> got(128), expected(128);
    b70::dequant_row(b70::GGML_Q2_0, q20.data(), got.data(), 128);
    for (int b = 0; b < 2; ++b) {
        const float d = b70::f16_bits_to_f32(b == 0 ? 0x3c00 : 0x3555);
        for (int j = 0; j < 64; ++j) {
            const uint8_t qv = q20[b * 18 + 2 + (j >> 2)];
            expected[b * 64 + j] = static_cast<float>(((qv >> ((j & 3) * 2)) & 3) - 1) * d;
        }
    }
    for (int i = 0; i < 128; ++i) assert(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(expected[i]));

    // The full device table is exercised by test_inkling_iq2s_gpu. This host fixture covers low/high indices,
    // every scale nibble, both delta signs, negative scales, zero, and subnormal FP16 scales.
    std::array<uint64_t, 2048> grid;
    // Make indices distinguishable even when the high three index bits differ.
    std::mt19937 random(193);
    for (auto& entry : grid) {
        entry = 0;
        for (int j = 0; j < 8; ++j)
            entry |= uint64_t(static_cast<uint8_t>(int(random() % 3) - 1)) << (8 * j);
    }
    constexpr uint64_t first[16] = {
        0xffffffffffffffffull, 0xffffffffffffff01ull, 0xffffffffffff0000ull, 0xffffffffffff01ffull,
        0xffffffffffff0101ull, 0xffffffffff00ff00ull, 0xffffffffff000000ull, 0xffffffffff01ffffull,
        0xffffffffff01ff01ull, 0xffffffffff0101ffull, 0xffffffffff010101ull, 0xffffffff00ff0000ull,
        0xffffffff0000ff00ull, 0xffffffff000000ffull, 0xffffffff00000001ull, 0xffffffff00010000ull
    };
    std::copy_n(first, 16, grid.begin());
    got.resize(256);
    expected.resize(256);
    for (uint16_t d : {uint16_t(0x3c00), uint16_t(0xbc00), uint16_t(0x0001), uint16_t(0x0000)}) {
        std::vector<uint8_t> raw(50);
        put16(raw.data(), d);
        for (int i = 0; i < 32; ++i) raw[2 + i] = static_cast<uint8_t>(i * 7 + 3);
        for (int ib = 0; ib < 8; ++ib) put16(raw.data() + 34 + 2 * ib,
            static_cast<uint16_t>((ib * 0x1021u) | (ib & 1 ? 0x8000u : 0u) | ((ib & 3) << 12)));
        b70::dequant_row(b70::GGML_IQ1_S, raw.data(), got.data(), 256, grid.data());
        const float scale = b70::f16_bits_to_f32(d);
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qh = static_cast<uint16_t>(raw[34 + 2 * ib] | (raw[35 + 2 * ib] << 8));
            const float dl = scale * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
            const float delta = qh & 0x8000u ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(raw[2 + 4 * ib + l]) | (((qh >> (3 * l)) & 7u) << 8);
                for (int j = 0; j < 8; ++j) {
                    const int8_t gv = static_cast<int8_t>((grid[idx] >> (8 * j)) & 255u);
                    expected[ib * 32 + l * 8 + j] = dl * (static_cast<float>(gv) + delta);
                }
            }
        }
        for (int i = 0; i < 256; ++i)
            assert(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(expected[i]));
    }
    bool rejected = false;
    try { b70::dequant_row(b70::GGML_IQ1_S, q20.data(), got.data(), 256, nullptr); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    for (const auto type : {b70::GGML_Q2_0, b70::GGML_IQ1_S}) {
        rejected = false;
        try { b70::dequant_row(type, q20.data(), got.data(), 1, grid.data()); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    std::printf("[PASS] Q2_0 + IQ1_S CPU dequant (finite/subnormal/zero scales, grid high bits, both deltas)\n");
}

static void test_q2k_q3k_dequant() {
    static_assert(b70::GGML_Q2_K == 10 && b70::GGML_Q3_K == 11);
    constexpr uint8_t packed_scales[12] = {
        0xf1, 0xa7, 0x30, 0x4d, 0x8b, 0x09, 0xce, 0x52, 0xb4, 0xc9, 0x6e, 0x13
    };
    constexpr int signed_scales[16] = {
        -31, -9, 0, 29, -5, 9, 30, -30, 31, -22, 3, -12, 8, 16, -4, -27
    };
    for (auto type : {b70::GGML_Q2_K, b70::GGML_Q3_K}) {
        const bool q2 = type == b70::GGML_Q2_K;
        const size_t bytes = q2 ? 84u : 110u;
        assert(b70::ggml_block_bytes(type) == bytes && b70::ggml_block_elems(type) == 256);
        assert(b70::ggml_row_bytes(type, 512) == 2 * bytes);
        assert(std::string(b70::ggml_type_name(type)) == (q2 ? "Q2_K" : "Q3_K"));
        std::vector<uint8_t> raw(2 * bytes, 0);
        std::array<float, 512> expected{}, got{};
        for (int block = 0; block < 2; ++block) {
            uint8_t* p = raw.data() + block * bytes;
            const float scale = block ? -0.5f : 1.0f;
            p[q2 ? 81 : 109] = block ? 0xb8 : 0x3c;
            if (q2) p[83] = 0x34; // dmin = 0.25
            else std::copy_n(packed_scales, 12, p + 96);
            for (int s = 0; s < 16; ++s) {
                const int sc = (5 * s + block) % 16;
                const int min = (11 * s + 1 + block) % 16;
                if (q2) p[s] = static_cast<uint8_t>(sc | (min << 4));
                for (int j = 0; j < 16; ++j) {
                    const int i = 16 * s + j;
                    const int q = (3 * j + s + 2 * block) % 4;
                    const bool positive = ((j / 2 + s + block) % 3) == 0;
                    const int column = 16 * (s % 2) + j;
                    p[(q2 ? 16 : 32) + (s / 8) * 32 + column] |= q << (2 * ((s / 2) % 4));
                    if (!q2 && positive) p[column] |= 1u << (s / 2);
                    expected[block * 256 + i] = q2 ? scale * sc * q - 0.25f * min
                        : scale * signed_scales[s] * (positive ? q : q - 4);
                }
            }
        }
        b70::dequant_row(type, raw.data(), got.data(), 512);
        assert(std::memcmp(expected.data(), got.data(), sizeof(got)) == 0);
    }
    std::printf("[PASS] Q2_K and Q3_K exact 16 sub-blocks, both halves and consecutive blocks\n");
}

static void test_iq1s_tile() {
    static_assert(b70::GGML_IQ1_S == 19);
    assert(b70::ggml_block_bytes(b70::GGML_IQ1_S) == 50);
    // Every raw halfword gets a distinct address. Walk the packed streams in the
    // DPAS consumer's order, across both row and block strides.
    constexpr size_t nb = 3;
    for (size_t b = 0; b < nb; ++b) {
        size_t packed = b * 400;
        for (size_t dw = 0; dw < 12; ++dw) { // 8 qs dwords, then 4 qh dwords
            for (size_t row = 0; row < 16; ++row) {
                const size_t pos = (row * nb + b) * 25 + 1 + 2 * dw;
                assert(b70::raw_halfword_for_iq1s_xmx(packed++, nb) == pos);
                assert(b70::raw_halfword_for_iq1s_xmx(packed++, nb) == pos + 1);
            }
        }
        for (size_t row = 0; row < 16; ++row)
            assert(b70::raw_halfword_for_iq1s_xmx(packed++, nb) == (row * nb + b) * 25);
        assert(packed == (b + 1) * 200 * 2);
    }

    // Grid entry 1 is [+1,-1,-1,-1,-1,-1,-1,-1]. Exercise the default GGUF
    // table with each IQ1_S scale and alternating delta signs.
    std::array<uint8_t, 50> block{};
    block[1] = 0x3c;
    std::fill_n(block.data() + 2, 32, uint8_t(1));
    std::array<float, 256> got{};
    for (int ib = 0; ib < 8; ++ib) block[35 + 2 * ib] = (ib << 4) | ((ib % 2) << 7);
    b70::dequant_row(b70::GGML_IQ1_S, block.data(), got.data(), 256);
    for (int i = 0; i < 256; ++i) {
        const int ib = i / 32;
        const float expected = (2 * ib + 1) * ((i % 8 == 0 ? 1.f : -1.f) + (ib % 2 ? -0.125f : 0.125f));
        assert(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(expected));
    }
    std::printf("[PASS] IQ1_S 200-dword DPAS repack map and canonical grid dequantization\n");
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
    const std::string qwen4 = "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (std::filesystem::exists(qwen4)) {
        b70::GGUFFile f(qwen4);
        assert(f.cfg.arch == "qwen4exp");
        assert(f.cfg.n_layers == 41 && f.cfg.nextn_predict_layers == 1);
        assert(f.cfg.vocab_size == 248320);
        assert(f.cfg.rope_dim == 64 && f.cfg.indexer_head_dim == 128);
        assert(f.cfg.expert_count == 256 && f.cfg.expert_used_count == 8);
        const auto& ple_ti = f.require("per_layer_token_embd.weight");
        int ple_hd = f.cfg.n_embd_per_layer > 0 ? f.cfg.n_embd_per_layer : static_cast<int>(ple_ti.ne[0]);
        b70::validate_ple_metadata(
            f.cfg.ple_ngram_size, f.cfg.ple_heads_per_ngram, f.cfg.ple_n_heads,
            ple_hd, ple_ti.ne[0], static_cast<int64_t>(ple_ti.ne[1]),
            f.cfg.ple_layer_multipliers, f.cfg.ple_head_offsets, f.cfg.ple_head_vocab_sizes
        );
        std::printf("[PASS] Real GGUF header & PLE metadata validation: Qwen4-35B-A3B-UD-Q4_K_XL (912 tensors, 2 shards)\n");
    }
}

static void test_qwen4_ple_ngram_hash() {
    // Exact match to llama.cpp/src/models/qwen4exp.cpp:1344-1370
    const int ngram = 3;
    const int per_gram = 8;
    const int n_heads = (ngram - 1) * per_gram; // 16
    const int eos = 248044;
    const uint64_t mult[3] = { 1000003ULL, 2000003ULL, 3000017ULL };
    uint32_t offsets[16], vocabs[16];
    for (int h = 0; h < 16; ++h) {
        vocabs[h]  = 10000000u + static_cast<uint32_t>(h * 17);
        offsets[h] = static_cast<uint32_t>(h) * 10000000u;
    }

    // Sequence: [10, 20, eos, 30, 40, 50]
    //   pos 0 (10):  ctx = [10, eos, eos] (missing preds -> eos)
    //   pos 1 (20):  ctx = [20, 10,  eos]
    //   pos 2 (eos): ctx = [eos, 20, 10]  (EOS itself does NOT cut its own context!)
    //   pos 3 (30):  ctx = [30, eos, eos] (pred at pos 2 is EOS -> cuts pos 1 too!)
    //   pos 4 (40):  ctx = [40, 30,  eos] (pred at pos 2 is EOS -> cuts s=2!)
    //   pos 5 (50):  ctx = [50, 40,  30]  (clean 3-gram window)
    const int32_t seq[6] = { 10, 20, eos, 30, 40, 50 };
    const int64_t expected_ctx[6][3] = {
        { 10,  eos, eos },
        { 20,  10,  eos },
        { eos, 20,  10  },
        { 30,  eos, eos },
        { 40,  30,  eos },
        { 50,  40,  30  },
    };

    std::vector<int32_t> out_all(6 * n_heads, -1);
    b70::ple_compute_ngram_rows(seq, 0, 6, ngram, per_gram, eos, mult, offsets, vocabs, out_all.data());

    // Also verify chunked execution (pos0=3, M=3) produces bit-identical rows to full-sequence call!
    std::vector<int32_t> out_chunk(3 * n_heads, -1);
    b70::ple_compute_ngram_rows(seq, 3, 3, ngram, per_gram, eos, mult, offsets, vocabs, out_chunk.data());

    for (int i = 0; i < 6; ++i) {
        uint64_t m2 = (static_cast<uint64_t>(expected_ctx[i][0]) * mult[0]) ^
                      (static_cast<uint64_t>(expected_ctx[i][1]) * mult[1]);
        uint64_t m3 = m2 ^ (static_cast<uint64_t>(expected_ctx[i][2]) * mult[2]);
        for (int g = 0; g < per_gram; ++g) {
            int32_t e2 = static_cast<int32_t>(m2 % vocabs[g] + offsets[g]);
            int32_t e3 = static_cast<int32_t>(m3 % vocabs[per_gram + g] + offsets[per_gram + g]);
            assert(out_all[i * n_heads + g] == e2);
            assert(out_all[i * n_heads + per_gram + g] == e3);
            if (i >= 3) {
                assert(out_chunk[(i - 3) * n_heads + g] == e2);
                assert(out_chunk[(i - 3) * n_heads + per_gram + g] == e3);
            }
        }
    }
    std::printf("[PASS] Qwen4 PLE n-gram hash (ngram=3, 16 heads, EOS cutoff & chunk parity)\n");
}

static void test_qwen4_ple_wide_slot_history() {
    const int ngram = 3;
    const int per_gram = 8;
    const int n_heads = (ngram - 1) * per_gram; // 16
    const int eos = 248044;
    const uint64_t mult[3] = { 1000003ULL, 2000003ULL, 3000017ULL };
    uint32_t offsets[16], vocabs[16];
    for (int h = 0; h < 16; ++h) {
        vocabs[h]  = 10000000u + static_cast<uint32_t>(h * 17);
        offsets[h] = static_cast<uint32_t>(h) * 10000000u;
    }

    constexpr int NS = 32;
    constexpr int LEN = 12;
    std::vector<std::vector<int32_t>> seqs(NS, std::vector<int32_t>(LEN));
    std::vector<std::vector<int32_t>> ref_rows(NS, std::vector<int32_t>(LEN * n_heads, -1));
    for (int s = 0; s < NS; ++s) {
        for (int p = 0; p < LEN; ++p) {
            seqs[s][p] = ((p == 4 && (s % 3 == 0)) || (p == 7 && (s % 5 == 0)))
                ? eos
                : (1000 + s * 97 + p * 13);
        }
        b70::ple_compute_ngram_rows(
            seqs[s].data(), 0, LEN, ngram, per_gram, eos, mult, offsets, vocabs, ref_rows[s].data()
        );
    }

    // Step all 32 slots in staggered/heterogeneous order (different positions & shuffled slots in the same batch!)
    std::vector<std::vector<int32_t>> slot_hist(NS);
    std::vector<int> slot_pos(NS, 0);
    for (int tick = 0; tick < LEN + NS; ++tick) {
        std::vector<int32_t> batch_toks, batch_slots, batch_pos;
        for (int idx = 0; idx < NS; ++idx) {
            int s = (idx * 7 + tick * 5) % NS; // shuffled slot permutation
            if (tick >= (s % 6) && slot_pos[s] < LEN) {
                batch_slots.push_back(s);
                batch_pos.push_back(slot_pos[s]);
                batch_toks.push_back(seqs[s][slot_pos[s]]);
            }
        }
        if (batch_toks.empty()) continue;
        int B = static_cast<int>(batch_toks.size());
        std::vector<int32_t> wide_rows(static_cast<size_t>(B) * n_heads, -1);
        b70::ple_compute_ngram_rows_wide(
            slot_hist, batch_toks.data(), batch_slots.data(), batch_pos.data(), B,
            ngram, per_gram, eos, mult, offsets, vocabs, wide_rows.data()
        );
        for (int b = 0; b < B; ++b) {
            int s = batch_slots[b];
            int p = batch_pos[b];
            for (int h = 0; h < n_heads; ++h) {
                assert(wide_rows[static_cast<size_t>(b) * n_heads + h] ==
                       ref_rows[s][static_cast<size_t>(p) * n_heads + h]);
            }
            if (p == 0) slot_hist[s].clear();
            slot_hist[s].resize(static_cast<size_t>(p + 1), eos);
            slot_hist[s][static_cast<size_t>(p)] = batch_toks[b];
            slot_pos[s] = p + 1;
        }
    }
    for (int s = 0; s < NS; ++s) assert(slot_pos[s] == LEN);

    // Verify slot reuse at pos=0 ignores stale history from the previous sequence
    {
        int32_t fresh_seq[3] = { 777, 888, 999 };
        std::vector<int32_t> fresh_ref(3 * n_heads, -1);
        b70::ple_compute_ngram_rows(fresh_seq, 0, 3, ngram, per_gram, eos, mult, offsets, vocabs, fresh_ref.data());
        for (int p = 0; p < 3; ++p) {
            int32_t sl = 5, po = p, tk = fresh_seq[p];
            std::vector<int32_t> out(n_heads, -1);
            b70::ple_compute_ngram_rows_wide(
                slot_hist, &tk, &sl, &po, 1,
                ngram, per_gram, eos, mult, offsets, vocabs, out.data()
            );
            for (int h = 0; h < n_heads; ++h) assert(out[h] == fresh_ref[static_cast<size_t>(p) * n_heads + h]);
            if (p == 0) slot_hist[5].clear();
            slot_hist[5].resize(static_cast<size_t>(p + 1), eos);
            slot_hist[5][static_cast<size_t>(p)] = tk;
        }
    }

    // Verify bounds guards on invalid slot / negative position
    {
        int32_t tk = 42, bad_sl = NS, ok_sl = 0, ok_p = 0, neg_p = -1;
        std::vector<int32_t> out(n_heads, -1);
        bool threw_sl = false, threw_p = false;
        try {
            b70::ple_compute_ngram_rows_wide(slot_hist, &tk, &bad_sl, &ok_p, 1, ngram, per_gram, eos, mult, offsets, vocabs, out.data());
        } catch (const std::out_of_range&) { threw_sl = true; }
        try {
            b70::ple_compute_ngram_rows_wide(slot_hist, &tk, &ok_sl, &neg_p, 1, ngram, per_gram, eos, mult, offsets, vocabs, out.data());
        } catch (const std::out_of_range&) { threw_p = true; }
        assert(threw_sl && threw_p);
    }

    std::printf("[PASS] Qwen4 wide-slot PLE history (32 slots, heterogeneous pos, shuffled order, pos=0 reuse)\n");
}

static void test_qwen4_iq4_nl_dequant() {
    // 128 elements = 4 IQ4_NL blocks (4 * 18 = 72 bytes, exact PLE head_dim=128 row size!)
    uint8_t raw[4 * 18] = {};
    // FP16 scale 0.5 = 0x3800, 1.0 = 0x3C00, -2.0 = 0xC000, 0.25 = 0x3400
    const uint16_t scales[4] = { 0x3800u, 0x3C00u, 0xC000u, 0x3400u };
    const float fscales[4] = { 0.5f, 1.0f, -2.0f, 0.25f };
    for (int b = 0; b < 4; ++b) {
        raw[b * 18 + 0] = static_cast<uint8_t>(scales[b] & 0xFF);
        raw[b * 18 + 1] = static_cast<uint8_t>(scales[b] >> 8);
        for (int i = 0; i < 16; ++i) {
            uint8_t lo = static_cast<uint8_t>((i + b) & 15);
            uint8_t hi = static_cast<uint8_t>((15 - i + b) & 15);
            raw[b * 18 + 2 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    float dst1[128] = {}, dst2[128] = {};
    b70::dequant_iq4_nl_row(raw, dst1, 128);
    b70::dequant_row(b70::GGML_IQ4_NL, raw, dst2, 128);
    for (int b = 0; b < 4; ++b) {
        for (int i = 0; i < 16; ++i) {
            float exp_lo = fscales[b] * b70::iq4nl_val((i + b) & 15);
            float exp_hi = fscales[b] * b70::iq4nl_val((15 - i + b) & 15);
            assert(std::fabs(dst1[b * 32 + i]      - exp_lo) < 1e-6f);
            assert(std::fabs(dst1[b * 32 + i + 16] - exp_hi) < 1e-6f);
            assert(dst1[b * 32 + i] == dst2[b * 32 + i]);
            assert(dst1[b * 32 + i + 16] == dst2[b * 32 + i + 16]);
        }
    }
    std::printf("[PASS] Qwen4 IQ4_NL 128-dim row dequantization (all 16 LUT values & 4 scales)\n");
}

static void test_qwen4_hc_mix_and_combine() {
    const int hc = 4, E = 8, lr = 4, hc_dim = hc * E;
    std::vector<float> x(hc_dim), w_norm(hc_dim, 1.0f);
    for (int s = 0; s < hc; ++s)
        for (int e = 0; e < E; ++e)
            x[s * E + e] = static_cast<float>(s + 1) * (static_cast<float>(e) - 3.5f);

    // Zero w_down & w_up -> gate = 0 -> sigmoid(0) = 0.5 -> mixed = (0.5 / hc) * sum_s rmsnorm(x[s])
    std::vector<float> w_down(lr * hc_dim, 0.0f);
    std::vector<float> w_up(hc_dim * lr, 0.0f);
    std::vector<float> w_inject(hc * hc_dim, 0.0f);
    std::vector<float> mixed(E, 0.0f), inject(hc, 99.0f);
    b70::hc_mix_cpu_ref(x.data(), w_norm.data(), w_down.data(), w_up.data(), w_inject.data(),
                        hc, E, lr, 1e-6f, mixed.data(), inject.data());

    // Since x[s] = (s+1) * base, all 4 streams have IDENTICAL rmsnorm(base)!
    // Mean across 4 streams * sigmoid(0)=0.5 => mixed[e] = 0.5 * rmsnorm(base)[e]
    double ss = 0.0;
    for (int e = 0; e < E; ++e) { double v = e - 3.5; ss += v * v; }
    float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / E) + 1e-6f);
    for (int e = 0; e < E; ++e) {
        float exp_m = 0.5f * (static_cast<float>(e) - 3.5f) * inv_rms;
        assert(std::fabs(mixed[e] - exp_m) < 1e-5f);
    }
    for (int s = 0; s < hc; ++s) assert(std::fabs(inject[s]) < 1e-6f);

    // hc_combine with inject = 0 -> 2*sigmoid(0) = 1.0 (exact plain residual add on every stream!)
    std::vector<float> res = x;
    std::vector<float> blk_out(E);
    for (int e = 0; e < E; ++e) blk_out[e] = 2.5f * static_cast<float>(e + 1);
    b70::hc_combine_cpu_ref(res.data(), blk_out.data(), inject.data(), hc, E);
    for (int s = 0; s < hc; ++s)
        for (int e = 0; e < E; ++e)
            assert(std::fabs(res[s * E + e] - (x[s * E + e] + blk_out[e])) < 1e-5f);

    // Non-zero inject check: inject[s] = log(3) -> sigmoid = 0.75 -> weight = 1.5
    std::vector<float> inj_nz(hc, std::log(3.0f));
    res = x;
    b70::hc_combine_cpu_ref(res.data(), blk_out.data(), inj_nz.data(), hc, E);
    for (int s = 0; s < hc; ++s)
        for (int e = 0; e < E; ++e)
            assert(std::fabs(res[s * E + e] - (x[s * E + e] + 1.5f * blk_out[e])) < 1e-4f);

    std::printf("[PASS] Qwen4 Hyper-Connections hc_mix & hc_combine (grouped RMSNorm, 1/hc, 2*sigmoid)\n");
}

static void test_qwen4_qsa_kpool_and_tail() {
    const int kpool = 4, top_k = 2048;

    // Single-token decode across block completion boundaries
    auto p0 = b70::qsa_kpool_plan_chunk(0, 1, kpool, top_k);
    assert(p0.b_first == 0 && p0.b_last_excl == 0 && p0.nv_blocks == 0 && p0.n_tail == 1 && !p0.needs_sparse);
    auto p3 = b70::qsa_kpool_plan_chunk(3, 1, kpool, top_k);
    assert(p3.b_first == 0 && p3.b_last_excl == 1 && p3.nv_blocks == 1 && p3.n_tail == 0 && !p3.needs_sparse);
    auto p4 = b70::qsa_kpool_plan_chunk(4, 1, kpool, top_k);
    assert(p4.b_first == 1 && p4.b_last_excl == 1 && p4.nv_blocks == 1 && p4.n_tail == 1 && p4.tail_start == 4);

    // Chunked prefill crossing block boundary: pos0=10, M=2 -> completes block 2 (8..11)
    auto pc = b70::qsa_kpool_plan_chunk(10, 2, kpool, top_k);
    assert(pc.b_first == 2 && pc.b_last_excl == 3 && pc.nv_blocks == 3 && pc.n_tail == 0);

    // Sparse activation threshold: nv <= 512 is dense (pos <= 2050 has nv=512, n_tail=3 -> all 2051 tokens kept!)
    auto p_edge_dense = b70::qsa_kpool_plan_chunk(2050, 1, kpool, top_k);
    assert(p_edge_dense.nv_blocks == 512 && p_edge_dense.n_tail == 3 && !p_edge_dense.needs_sparse);

    // pos = 2051 -> seq_len = 2052 -> nv = 513 > 512 -> SPARSE triggers!
    auto p_edge_sparse = b70::qsa_kpool_plan_chunk(2051, 1, kpool, top_k);
    assert(p_edge_sparse.b_first == 512 && p_edge_sparse.b_last_excl == 513);
    assert(p_edge_sparse.nv_blocks == 513 && p_edge_sparse.n_tail == 0 && p_edge_sparse.needs_sparse);

    // pos = 4099 -> seq_len = 4100 -> nv = 1025, n_tail = 0, sparse; pos = 4101 -> nv = 1025, n_tail = 2, tail_start = 4100
    auto p_long = b70::qsa_kpool_plan_chunk(4101, 1, kpool, top_k);
    assert(p_long.nv_blocks == 1025 && p_long.n_tail == 2 && p_long.tail_start == 4100 && p_long.needs_sparse);

    std::printf("[PASS] Qwen4 QSA kpool=4 block completion, tail selection & sparse threshold\n");
}

static void test_qwen4_split_gguf_autodiscovery() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "b70_test_qwen4_split";
    fs::create_directories(dir);
    fs::path s1 = dir / "DemoQwen4-00001-of-00002.gguf";
    fs::path s2 = dir / "DemoQwen4-00002-of-00002.gguf";

    auto write_str = [](std::vector<uint8_t>& buf, const std::string& s) {
        uint64_t len = s.size();
        const uint8_t* lp = reinterpret_cast<const uint8_t*>(&len);
        buf.insert(buf.end(), lp, lp + 8);
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto write_pod = [](std::vector<uint8_t>& buf, auto v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };

    // Build Shard 1 with qwen4exp metadata + 1 tiny F32 tensor
    {
        std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
        write_pod(buf, uint32_t(3));  // version
        write_pod(buf, uint64_t(1));  // n_tensors
        write_pod(buf, uint64_t(16)); // n_kv

        auto add_str = [&](const std::string& k, const std::string& v) {
            write_str(buf, k); write_pod(buf, uint32_t(8)); write_str(buf, v);
        };
        auto add_u32 = [&](const std::string& k, uint32_t v) {
            write_str(buf, k); write_pod(buf, uint32_t(4)); write_pod(buf, v);
        };
        auto add_f32 = [&](const std::string& k, float v) {
            write_str(buf, k); write_pod(buf, uint32_t(6)); write_pod(buf, v);
        };
        auto add_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& v) {
            write_str(buf, k); write_pod(buf, uint32_t(9)); write_pod(buf, uint32_t(4)); write_pod(buf, uint64_t(v.size()));
            for (uint32_t x : v) write_pod(buf, x);
        };
        auto add_u64_arr = [&](const std::string& k, const std::vector<uint64_t>& v) {
            write_str(buf, k); write_pod(buf, uint32_t(9)); write_pod(buf, uint32_t(10)); write_pod(buf, uint64_t(v.size()));
            for (uint64_t x : v) write_pod(buf, x);
        };

        add_str("general.architecture", "qwen4exp");
        add_u32("qwen4exp.block_count", 41);
        add_u32("qwen4exp.nextn_predict_layers", 1);
        add_u32("qwen4exp.embedding_length", 2048);
        add_u32("qwen4exp.hyper_connection.count", 4);
        add_u32("qwen4exp.hyper_connection.low_rank", 256);
        add_u32("qwen4exp.attention.indexer.head_count", 4);
        add_u32("qwen4exp.attention.indexer.key_length", 128);
        add_u32("qwen4exp.attention.indexer.top_k", 2048);
        add_u32_arr("qwen4exp.attention.compress_ratios", {0, 0, 0, 4});
        add_u32_arr("qwen4exp.ple.layers", {1});
        add_u32("qwen4exp.ple.ngram_size", 3);
        add_u32("qwen4exp.ple.heads_per_ngram", 8);
        add_u64_arr("qwen4exp.ple.layer_multipliers", {111ULL, 222ULL, 333ULL});
        add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        add_f32("qwen4exp.rope.freq_base", 10000000.0f);

        // Tensor 0: dummy output_hc_norm.weight [4] F32
        write_str(buf, "output_hc_norm.weight");
        write_pod(buf, uint32_t(1));
        write_pod(buf, uint64_t(4));
        write_pod(buf, uint32_t(b70::GGML_F32));
        write_pod(buf, uint64_t(0));
        while (buf.size() % 32 != 0) buf.push_back(0);
        for (int i = 0; i < 4; ++i) write_pod(buf, float(1.0f + i));

        std::ofstream os(s1, std::ios::binary);
        os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    // Build Shard 2 with per_layer_token_embd.weight [128, 2] IQ4_NL
    {
        std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
        write_pod(buf, uint32_t(3)); // version
        write_pod(buf, uint64_t(1)); // n_tensors
        write_pod(buf, uint64_t(0)); // n_kv

        write_str(buf, "per_layer_token_embd.weight");
        write_pod(buf, uint32_t(2));
        write_pod(buf, uint64_t(128));
        write_pod(buf, uint64_t(2));
        write_pod(buf, uint32_t(b70::GGML_IQ4_NL));
        write_pod(buf, uint64_t(0));
        while (buf.size() % 32 != 0) buf.push_back(0);
        // 2 rows * 4 blocks * 18 bytes = 144 bytes
        for (int r = 0; r < 2; ++r) {
            for (int b = 0; b < 4; ++b) {
                uint16_t sc = (r == 0) ? 0x3C00u : 0x4000u; // 1.0f / 2.0f
                write_pod(buf, sc);
                for (int i = 0; i < 16; ++i) buf.push_back(0x88u); // lo=8 (+1), hi=8 (+1)
            }
        }
        std::ofstream os(s2, std::ios::binary);
        os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    {
        b70::GGUFFile gf(s1.string());
        assert(gf.cfg.arch == "qwen4exp");
        assert(gf.cfg.n_layers == 41 && gf.cfg.nextn_predict_layers == 1 && gf.cfg.n_trunk_layers() == 40);
        assert(gf.cfg.hc_mult == 4 && gf.cfg.hc_low_rank == 256);
        assert(gf.cfg.indexer_kpool == 4 && gf.cfg.indexer_top_k == 2048);
        assert(gf.cfg.layer_is_ple[1] && !gf.cfg.layer_is_ple[0]);
        assert(gf.cfg.layer_is_recurrent[0] && gf.cfg.layer_is_recurrent[1] && gf.cfg.layer_is_recurrent[2]);
        assert(!gf.cfg.layer_is_recurrent[3] && !gf.cfg.layer_is_recurrent[40]);
        assert(gf.cfg.ple_n_heads == 16);
        assert(gf.cfg.ple_layer_multipliers.size() == 3 && gf.cfg.ple_layer_multipliers[2] == 333ULL);
        assert(std::fabs(gf.cfg.rms_eps - 1e-6f) < 1e-12f);
        assert(std::fabs(gf.cfg.rope_theta - 10000000.0f) < 1.0f);
        const auto& ple_ti = gf.require("per_layer_token_embd.weight");
        assert(ple_ti.type == b70::GGML_IQ4_NL && ple_ti.ne[0] == 128 && ple_ti.ne[1] == 2);
        assert(ple_ti.file_ptr != &gf.file && ple_ti.file_ptr->path == s2.string());
        float row1[128] = {};
        b70::dequant_iq4_nl_row(ple_ti.host_ptr + b70::ggml_row_bytes(ple_ti.type, 128), row1, 128);
        assert(std::fabs(row1[0] - 2.0f) < 1e-6f && std::fabs(row1[127] - 2.0f) < 1e-6f);
    }

    const fs::path sidecar = dir / "ngram_bf16.gguf";
    {
        std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
        write_pod(buf, uint32_t(3)); // version
        write_pod(buf, uint64_t(1)); // n_tensors
        write_pod(buf, uint64_t(0)); // n_kv
        write_str(buf, "per_layer_token_embd.weight");
        write_pod(buf, uint32_t(2));
        write_pod(buf, uint64_t(128));
        write_pod(buf, uint64_t(2));
        write_pod(buf, uint32_t(b70::GGML_BF16));
        write_pod(buf, uint64_t(0));
        while (buf.size() % 32 != 0) buf.push_back(0);
        for (int i = 0; i < 256; ++i) write_pod(buf, uint16_t(0x3f80)); // BF16 1.0
        std::ofstream os(sidecar, std::ios::binary);
        os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    {
        b70::GGUFFile gf(s1.string(), sidecar.string());
        const auto& table = gf.require("per_layer_token_embd.weight");
        assert(table.type == b70::GGML_BF16 && table.file_ptr->path == sidecar.string());
        assert(gf.require("output_hc_norm.weight").file_ptr == &gf.file);
    }
    {
        // A normal second shard already discovered by filename is not loaded twice.
        b70::GGUFFile gf(s1.string(), s2.string());
        assert(gf.require("per_layer_token_embd.weight").file_ptr->path == s2.string());
    }
    const fs::path redundant_model = dir / "model-copy.gguf";
    fs::copy_file(s1, redundant_model, fs::copy_options::overwrite_existing);
    bool rejected = false;
    try {
        b70::GGUFFile gf(s1.string(), redundant_model.string());
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()) == "Duplicate GGUF tensor name: output_hc_norm.weight";
    }
    assert(rejected && "A PLE sidecar must not override ordinary model weights");

    fs::remove_all(dir);
    std::printf("[PASS] Qwen4 split GGUF auto-discovery (-00001-of-00002 -> -00002-of-00002) & lazy mmap PLE\n");
}

static void test_qwen4_p0_bounds_and_metadata_validation() {
    // P0 #6: Token ID bounds validation
    {
        const int32_t ok_toks[3] = { 0, 12345, 248319 };
        b70::validate_token_ids(ok_toks, 3, 248320);

        auto expect_oor = [](const int32_t* t, int n, int v) {
            bool threw = false;
            try { b70::validate_token_ids(t, n, v); }
            catch (const std::out_of_range&) { threw = true; }
            assert(threw);
        };
        const int32_t neg_tok[1] = { -1 };
        const int32_t hi_tok[1]  = { 248320 };
        const int32_t min_tok[1] = { std::numeric_limits<int32_t>::min() };
        const int32_t max_tok[1] = { std::numeric_limits<int32_t>::max() };
        expect_oor(neg_tok, 1, 248320);
        expect_oor(hi_tok, 1, 248320);
        expect_oor(min_tok, 1, 248320);
        expect_oor(max_tok, 1, 248320);
        expect_oor(ok_toks, 1, 0);

        bool threw_null = false;
        try { b70::validate_token_ids(nullptr, 1, 248320); }
        catch (const std::invalid_argument&) { threw_null = true; }
        assert(threw_null);
    }

    // P0 #7a: PLE metadata validation
    {
        std::vector<uint64_t> mult = { 11ULL, 22ULL, 33ULL };
        std::vector<uint32_t> offs(16), vocs(16, 100u);
        for (int h = 0; h < 16; ++h) offs[static_cast<size_t>(h)] = static_cast<uint32_t>(h * 100);
        // Valid baseline
        b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, mult, offs, vocs);

        auto expect_ple_err = [&](auto fn) {
            bool threw = false;
            try { fn(); }
            catch (const std::runtime_error&) { threw = true; }
            assert(threw);
        };
        // Short multipliers
        expect_ple_err([&] {
            std::vector<uint64_t> short_m = { 11ULL, 22ULL };
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, short_m, offs, vocs);
        });
        // Short offsets
        expect_ple_err([&] {
            std::vector<uint32_t> short_o(15, 0u);
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, mult, short_o, vocs);
        });
        // Zero head vocab size
        expect_ple_err([&] {
            auto bad_v = vocs;
            bad_v[7] = 0u;
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1600, mult, offs, bad_v);
        });
        // Range exceeds ple_n_rows
        expect_ple_err([&] {
            b70::validate_ple_metadata(3, 8, 16, 128, 128, 1599, mult, offs, vocs);
        });
        // head_dim != ple_tensor_ne0
        expect_ple_err([&] {
            b70::validate_ple_metadata(3, 8, 16, 128, 64, 1600, mult, offs, vocs);
        });
        // Direct zero vocab guard in ple_compute_ngram_rows
        expect_ple_err([&] {
            int32_t hist[2] = { 1, 2 };
            int32_t out_r[16] = {};
            auto bad_v = vocs;
            bad_v[0] = 0u;
            b70::ple_compute_ngram_rows(hist, 0, 1, 3, 8, 0, mult.data(), offs.data(), bad_v.data(), out_r);
        });
    }

    // P0 #7b: GGUF duplicate tensor rejection across shards & overflow rejection
    {
        namespace fs = std::filesystem;
        fs::path dir = fs::temp_directory_path() / "b70_test_gguf_safety";
        fs::remove_all(dir);
        fs::create_directories(dir);

        auto write_str = [](std::vector<uint8_t>& buf, const std::string& s) {
            uint64_t len = s.size();
            const uint8_t* lp = reinterpret_cast<const uint8_t*>(&len);
            buf.insert(buf.end(), lp, lp + 8);
            buf.insert(buf.end(), s.begin(), s.end());
        };
        auto write_pod = [](std::vector<uint8_t>& buf, auto v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            buf.insert(buf.end(), p, p + sizeof(v));
        };
        auto write_tiny_gguf = [&](const fs::path& p, const std::string& tname, uint64_t ne0, uint64_t off) {
            std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
            write_pod(buf, uint32_t(3));
            write_pod(buf, uint64_t(1));
            write_pod(buf, uint64_t(0));
            write_str(buf, tname);
            write_pod(buf, uint32_t(1));
            write_pod(buf, ne0);
            write_pod(buf, uint32_t(b70::GGML_F32));
            write_pod(buf, off);
            while (buf.size() % 32 != 0) buf.push_back(0);
            for (int i = 0; i < 4; ++i) write_pod(buf, float(i));
            std::ofstream os(p, std::ios::binary);
            os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        };

        // Duplicate tensor across shards must throw
        fs::path d1 = dir / "Dup-00001-of-00002.gguf";
        fs::path d2 = dir / "Dup-00002-of-00002.gguf";
        write_tiny_gguf(d1, "shared.weight", 4, 0);
        write_tiny_gguf(d2, "shared.weight", 4, 0);
        bool threw_dup = false;
        try { b70::GGUFFile gf(d1.string()); }
        catch (const std::runtime_error&) { threw_dup = true; }
        assert(threw_dup);

        // Overflowing tensor offset (uint64 wraparound) must throw
        fs::path ovf = dir / "Overflow.gguf";
        write_tiny_gguf(ovf, "bad.weight", 4, std::numeric_limits<uint64_t>::max() - 8);
        bool threw_ovf = false;
        try { b70::GGUFFile gf(ovf.string()); }
        catch (const std::runtime_error&) { threw_ovf = true; }
        assert(threw_ovf);

        auto reject_prism_field = [&](const std::string& key, uint32_t type,
                                      auto write_value, const std::string& error) {
            std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
            write_pod(buf, uint32_t(3));
            write_pod(buf, uint64_t(0));
            write_pod(buf, uint64_t(1));
            write_str(buf, "prism.hadamard." + key);
            write_pod(buf, type);
            write_value(buf);
            const fs::path path = dir / "prism.gguf";
            std::ofstream os(path, std::ios::binary);
            os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            os.close();
            bool rejected = false;
            try { b70::GGUFFile gf(path.string(), b70::GGUFFile::SingleFileOnly{}); }
            catch (const std::runtime_error& e) { rejected = std::string(e.what()).find(error) != std::string::npos; }
            assert(rejected);
        };
        reject_prism_field("version", 7, [&](auto& b) { write_pod(b, uint8_t(1)); }, "field type");
        reject_prism_field("block_size", 4, [&](auto& b) { write_pod(b, uint32_t(1024)); }, "missing prism.hadamard.version");
        reject_prism_field("gdn_v_grouped", 7, [&](auto& b) { write_pod(b, uint8_t(2)); }, "invalid boolean");
        reject_prism_field("sign_values", 9, [&](auto& b) {
            write_pod(b, uint32_t(4)); write_pod(b, uint64_t(0));
        }, "element type");
        reject_prism_field("weight_names", 9, [&](auto& b) {
            write_pod(b, uint32_t(8)); write_pod(b, UINT64_MAX);
        }, "array truncated");
        fs::remove_all(dir);
    }

    std::printf("[PASS] P0 #6/#7 bounds checks (token IDs, PLE metadata, GGUF duplicate tensor & offset overflow)\n");
}

static void test_qwen4_mtp_pos0_and_softplus() {
    // P1 #1: Layer-40 MTP position-0 pairing matches llama.cpp/common/speculative.cpp:2036, 2155, 2278
    const int32_t prompt[7] = { 101, 102, 103, 104, 105, 106, 107 };
    auto full = b70::mtp_chunk_pairs(prompt, 0, 7);
    assert(full.size() == 7);
    // Position 0 gets (prompt[0], trunk_h_pos = -1 [zeros])
    assert(full[0].mtp_pos == 0 && full[0].token == 101 && full[0].trunk_h_pos == -1);
    // Position i >= 1 gets (prompt[i], trunk_h_pos = i - 1)
    for (int i = 1; i < 7; ++i) {
        assert(full[static_cast<size_t>(i)].mtp_pos == i);
        assert(full[static_cast<size_t>(i)].token == prompt[i]);
        assert(full[static_cast<size_t>(i)].trunk_h_pos == i - 1);
    }
    // Multi-chunk prefill [0..3] then [4..6] produces bit-identical pairing & kpool block boundaries!
    auto c1 = b70::mtp_chunk_pairs(prompt, 0, 4);
    auto c2 = b70::mtp_chunk_pairs(prompt + 4, 4, 3);
    assert(c1.size() == 4 && c2.size() == 3);
    for (int i = 0; i < 4; ++i) {
        assert(c1[static_cast<size_t>(i)].mtp_pos == full[static_cast<size_t>(i)].mtp_pos);
        assert(c1[static_cast<size_t>(i)].token == full[static_cast<size_t>(i)].token);
        assert(c1[static_cast<size_t>(i)].trunk_h_pos == full[static_cast<size_t>(i)].trunk_h_pos);
    }
    for (int i = 0; i < 3; ++i) {
        assert(c2[static_cast<size_t>(i)].mtp_pos == full[static_cast<size_t>(4 + i)].mtp_pos);
        assert(c2[static_cast<size_t>(i)].token == full[static_cast<size_t>(4 + i)].token);
        assert(c2[static_cast<size_t>(i)].trunk_h_pos == full[static_cast<size_t>(4 + i)].trunk_h_pos);
    }
    // Block 0 completes at pos 3 (4 tokens: 0,1,2,3) -> mtp_pos == cur_pos == 4!
    auto bp = b70::qsa_kpool_plan_chunk(0, 4, 4, 2048);
    assert(bp.b_first == 0 && bp.b_last_excl == 1 && bp.nv_blocks == 1);

    // P1 #6: DeltaNet softplus precision at a = -17 (log1p retains ~4.14e-8 vs 0 from log(1+exp(a)))
    float sp_neg17 = b70::gdn_softplus_f32(-17.0f);
    assert(sp_neg17 > 4.13e-8f && sp_neg17 < 4.15e-8f);
    assert(b70::gdn_softplus_f32(25.0f) == 25.0f);
    assert(std::fabs(b70::gdn_softplus_f32(0.0f) - std::log(2.0f)) < 1e-6f);

    // P2 #1: max_ctx <= 2051 never triggers sparse attention; max_ctx == 2052 does!
    assert(!b70::qsa_kpool_plan_chunk(2050, 1, 4, 2048).needs_sparse);
    assert(b70::qsa_kpool_plan_chunk(2051, 1, 4, 2048).needs_sparse);

    std::printf("[PASS] P1 #1/#6 & P2 #1 (MTP pos-0 alignment, log1p softplus @ -17, max_ctx<=2051 boundary)\n");
}

static void test_tp_worker_pool_and_simd_bit_exact() {
    // 1. 0-ULP bit-exact SIMD vs scalar across odd & aligned sizes (including 2048, 6144, 65536, 523)
    const size_t sizes[] = {1u, 15u, 16u, 255u, 256u, 523u, 2048u, 6144u, 65536u};
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-50.0f, 50.0f);
    for (size_t N : sizes) {
        b70::PageAlignedBuffer<float> p0, p1, p2, p3, o2, o4, ref2, ref4;
        p0.resize(N); p1.resize(N); p2.resize(N); p3.resize(N);
        o2.resize(N); o4.resize(N); ref2.resize(N); ref4.resize(N);
        for (size_t i = 0; i < N; ++i) {
            p0[i] = dist(rng); p1[i] = dist(rng); p2[i] = dist(rng); p3[i] = dist(rng);
        }
        b70::reduce_sum_f32_2(o2.data(), p0.data(), p1.data(), N);
        b70::reduce_sum_f32_4(o4.data(), p0.data(), p1.data(), p2.data(), p3.data(), N);
        b70::reduce_sum_f32_2_scalar(ref2.data(), p0.data(), p1.data(), N);
        b70::reduce_sum_f32_4_scalar(ref4.data(), p0.data(), p1.data(), p2.data(), p3.data(), N);
        for (size_t i = 0; i < N; ++i) {
            assert(std::bit_cast<uint32_t>(o2[i]) == std::bit_cast<uint32_t>(ref2[i]));
            assert(std::bit_cast<uint32_t>(o4[i]) == std::bit_cast<uint32_t>(ref4[i]));
        }
    }

    // 2. Disjoint 64-byte partition coverage & zero-overlap across TP=2 and TP=4
    for (int world : {2, 4}) {
        for (size_t total : {size_t(1), size_t(16), size_t(2048), size_t(6144), size_t(65537)}) {
            size_t prev_hi = 0;
            for (int r = 0; r < world; ++r) {
                size_t lo = 0, hi = 0;
                b70::tp_partition_range_64(total, r, world, lo, hi);
                assert(lo == prev_hi);
                assert(hi >= lo && hi <= total);
                if (lo < total) assert(lo % 16u == 0u);
                prev_hi = hi;
            }
            assert(prev_hi == total);
        }
    }

    // 3. Persistent TPWorkerPool + TPSyncBarrier parallel partitioned 0-ULP reduction (TP=4) & abort safety
    b70::TPWorkerPool pool;
    pool.init(3, /*pin_cpus=*/true, 2048u);
    b70::TPSyncBarrier bar(4);
    const size_t N = 16384u;
    b70::PageAlignedBuffer<float> p[4], shared_out, ref_out;
    for (int r = 0; r < 4; ++r) p[r].resize(N);
    shared_out.resize(N);
    ref_out.resize(N);
    for (size_t i = 0; i < N; ++i) {
        for (int r = 0; r < 4; ++r) p[r][i] = dist(rng);
    }
    b70::reduce_sum_f32_4_scalar(ref_out.data(), p[0].data(), p[1].data(), p[2].data(), p[3].data(), N);
    for (int iter = 0; iter < 10; ++iter) {
        pool.run_all(4, [&](int r) {
            size_t lo = 0, hi = 0;
            b70::tp_partition_range_64(N, r, 4, lo, hi);
            if (hi > lo) {
                b70::reduce_sum_f32_4(shared_out.data() + lo,
                                      p[0].data() + lo, p[1].data() + lo,
                                      p[2].data() + lo, p[3].data() + lo, hi - lo);
            }
            bar.arrive();
        }, &bar);
    }
    for (size_t i = 0; i < N; ++i) {
        assert(std::bit_cast<uint32_t>(shared_out[i]) == std::bit_cast<uint32_t>(ref_out[i]));
    }

    // Verify exception propagation aborts peers cleanly without deadlock
    bool caught = false;
    try {
        pool.run_all(4, [&](int r) {
            if (r == 2) throw std::runtime_error("injected rank-2 fault");
            bar.arrive();
        }, &bar);
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "injected rank-2 fault");
    }
    assert(caught);
    pool.shutdown();
    std::printf("[PASS] TPWorkerPool, TPSyncBarrier, 64B partition, abort safety & 0-ULP AVX2/AVX-512F SIMD (tier=%d)\n",
                b70::tp_simd_tier());
}

static void test_w2a_bf16_cert_and_shortlist() {
    // 1. Lossless F32 -> BF16 certification & bit-exact round-trip
    std::vector<uint32_t> exact_u32 = {
        0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u,
        0x40490000u, 0xC1200000u, 0x7F7F0000u, 0x00800000u
    };
    assert(b70::certify_f32_exact_bf16(reinterpret_cast<const uint8_t*>(exact_u32.data()), exact_u32.size()));
    std::vector<uint16_t> packed(exact_u32.size());
    b70::pack_f32_to_bf16_exact(reinterpret_cast<const uint8_t*>(exact_u32.data()), packed.data(), exact_u32.size());
    for (size_t i = 0; i < exact_u32.size(); ++i) {
        float orig = 0.0f;
        std::memcpy(&orig, &exact_u32[i], 4u);
        float rt = b70::bf16_bits_to_f32(packed[i]);
        uint32_t rt_bits = 0;
        std::memcpy(&rt_bits, &rt, 4u);
        assert(rt_bits == exact_u32[i]);
    }
    // Single non-zero lower-16 bit must fail certification
    std::vector<uint32_t> inexact_u32 = exact_u32;
    inexact_u32[5] |= 0x0001u;
    assert(!b70::certify_f32_exact_bf16(reinterpret_cast<const uint8_t*>(inexact_u32.data()), inexact_u32.size()));

    // 2. MTP draft shortlist builder: strictly sorted ascending, exact target size, includes all specials
    std::vector<int32_t> specials = {248046, 248044, 248068, 248069, 248046, -1, 300000, 5};
    auto sl = b70::build_mtp_shortlist_ids(248320, 49152, specials);
    assert(sl.size() == 49152u);
    for (size_t i = 1; i < sl.size(); ++i) {
        assert(sl[i - 1] < sl[i]);
    }
    assert(sl.front() == 0);
    assert(sl.back() == 248069);
    // Verify specials 5, 248044, 248046, 248068, 248069 are all present
    for (int32_t sp : {5, 248044, 248046, 248068, 248069}) {
        assert(std::binary_search(sl.begin(), sl.end(), sp));
    }
    // Clamps cleanly to vocab_size
    auto sl_full = b70::build_mtp_shortlist_ids(100, 49152, {99, 0, 50});
    assert(sl_full.size() == 100u);
    for (int i = 0; i < 100; ++i) assert(sl_full[static_cast<size_t>(i)] == i);

    std::printf("[PASS] W2-A F32->BF16 exact certification & MTP shortlist builder\n");
}

static void test_utf8_stream_decoder() {
    b70::Utf8StreamDecoder dec;
    // 3-byte CJK char '你' = E4 BD A0 split across 3 pushes
    assert(dec.push("\xE4").empty());
    assert(dec.has_pending());
    assert(dec.push("\xBD").empty());
    assert(dec.push("\xA0") == "你");
    assert(!dec.has_pending());

    // 4-byte emoji '🚀' = F0 9F 9A 80 split as [F0 9F] + [9A 80 '!' ]
    assert(dec.push("\xF0\x9F").empty());
    assert(dec.push("\x9A\x80!") == "🚀!");
    assert(!dec.has_pending());

    // Invalid byte recovers without stalling subsequent valid UTF-8
    std::string rec = dec.push("\xFF" "ok");
    assert(rec == "\xEF\xBF\xBD" "ok");
    assert(!dec.has_pending());

    // Dangling incomplete byte at EOF flushes to U+FFFD
    assert(dec.push("\xE4\xBD").empty());
    assert(dec.flush() == "\xEF\xBF\xBD");
    assert(!dec.has_pending());

    std::printf("[PASS] Utf8StreamDecoder incremental multi-byte & invalid-byte recovery\n");
}

// Wave-8G: Qwen4 official chat template (format only; no vocabulary needed) + effort normalization.
static void test_qwen4_chat_template_effort() {
    assert(std::string(b70::normalize_reasoning_effort("off")) == "off");
    assert(std::string(b70::normalize_reasoning_effort(" None ")) == "off");
    assert(std::string(b70::normalize_reasoning_effort("DISABLED")) == "off");
    assert(std::string(b70::normalize_reasoning_effort("0")) == "off");
    assert(std::string(b70::normalize_reasoning_effort("minimal")) == "low");
    assert(std::string(b70::normalize_reasoning_effort("medium")) == "high");
    assert(std::string(b70::normalize_reasoning_effort("High")) == "high");
    assert(std::string(b70::normalize_reasoning_effort("max")) == "xhigh");
    assert(std::string(b70::normalize_reasoning_effort("ultra")) == "xhigh");
    assert(b70::normalize_reasoning_effort("turbo") == nullptr);
    assert(b70::normalize_reasoning_effort("") == nullptr);
    assert(b70::normalize_reasoning_effort("xhighxhighxhighxhigh") == nullptr);

    b70::GGUFTokenizer t;
    t.arch = "qwen4exp";
    const std::vector<b70::ChatMessage> one = {{"user", "Hello"}};
    assert(t.format_chat(one, false) ==
           "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
           "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>");
    assert(t.format_chat(one, true) ==
           "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
           "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>");
    const std::vector<b70::ChatMessage> multi = {
        {"developer", "Be brief."}, {"user", "Hi"}, {"assistant", " Hello! "}, {"tool", "r"}, {"user", "Bye"}};
    assert(t.format_chat_effort(multi, "minimal") ==
           "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
           "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
           "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n"
           "<|im_start|>tool\nr\n<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n"
           "<|im_start|>assistant\n<think>");
    bool threw = false;
    try { (void)t.format_chat_effort(one, "turbo"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)t.format_chat_effort({{"narrator", "x"}}, "off"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    // qwen35 / qwen35moe keep the Qwen3.5 template (effort only toggles thinking).
    for (const char* a : {"qwen35", "qwen35moe"}) {
        b70::GGUFTokenizer q35;
        q35.arch = a;
        assert(q35.format_chat(one, false) ==
               "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        assert(q35.format_chat_effort(one, "low") == q35.format_chat(one, true));
        assert(q35.format_chat(one, true) == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n");
    }
    std::printf("[PASS] Wave-8G Qwen4 official chat template (effort turn, <think></think>, roles) + qwen35 unchanged\n");
}

static void test_qwen4_native_tokenizer() {
    const std::string q4_path =
        "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!std::filesystem::exists(q4_path)) {
        std::printf("[SKIP] Qwen4 native tokenizer live test (GGUF not found)\n");
        return;
    }

    auto tok = b70::GGUFTokenizer::from_gguf(q4_path);
    assert(tok.arch == "qwen4exp");
    assert(tok.model_type == "gpt2");
    assert(tok.pre_type == "qwen4");
    assert(tok.vocab_size() == 248320);
    assert(tok.eos_id == 248046);
    assert(tok.token_id("<|im_start|>") == 248045);
    assert(tok.token_id("<|im_end|>") == 248046);
    assert(tok.token_id("<think>") == 248068);
    assert(tok.token_id("</think>") == 248069);

    // 1. Exact Qwen4 BPE encoding of the 32-token LRU prompt (both raw parse_special=true and encode_chat)
    // Note: in Qwen4's BPE merge table, 'R U' (rank 34554) precedes 'ĠL R' (rank 42816), so " LRU" encodes
    // to [436 ('ĠL'), 34810 ('RU')] — matching HF tokenizers & Qwen4's own generated tokens 100%.
    const std::string lru_prompt =
        "<|im_start|>user\n"
        "Write a concise Python implementation of an LRU cache using a doubly linked list and a hash map."
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n";
    const std::vector<int32_t> expected_lru = {
        248045, 846, 198, 7734, 264, 61446, 12654, 7873, 314, 449,
        436, 34810, 6297, 1608, 264, 90651, 10278, 1103, 321, 264,
        5010, 2336, 13, 248046, 198, 248045, 74455, 198, 248068, 271,
        248069, 271
    };
    auto got_lru = tok.encode(lru_prompt, false, true);
    assert(got_lru == expected_lru);
    assert(tok.decode(got_lru, false) == lru_prompt);

    // Wave-8G: encode_chat on qwen4exp renders the official Qwen4 chat_template.jinja: the 13-token
    // "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" turn, the same 29-token user turn +
    // assistant header + <think>, then </think> directly (no "\n\n" around it). Ids cross-checked against
    // the official tokenizer.json with HF tokenizers.
    std::vector<int32_t> expected_chat = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198};
    expected_chat.insert(expected_chat.end(), expected_lru.begin(), expected_lru.begin() + 29);
    expected_chat.push_back(248069);
    std::vector<int32_t> stops;
    auto got_chat = tok.encode_chat(
        {{"user", "Write a concise Python implementation of an LRU cache using a doubly linked list and a hash map."}},
        false, &stops
    );
    assert(got_chat == expected_chat);
    assert(std::find(stops.begin(), stops.end(), 248046) != stops.end());
    assert(std::find(stops.begin(), stops.end(), 248044) != stops.end());

    // Every effort: segment-wise anti-injection encoding == tokenization of the flat template string.
    const std::vector<b70::ChatMessage> multi = {
        {"system", "  You are helpful.\n\n"}, {"developer", "Be terse."}, {"user", "\n\n2+2=?  "},
        {"assistant", "\n\n4\n"}, {"tool", " {\"ok\": true} "}, {"user", "Thanks!"}};
    for (const char* eff : {"off", "low", "high", "xhigh", "medium", "max", "none"}) {
        const std::string flat = tok.format_chat_effort(multi, eff);
        assert(tok.encode_chat_effort(multi, eff) == tok.encode(flat, false, true));
    }
    assert(tok.encode_chat(multi, true) == tok.encode_chat_effort(multi, "high"));
    assert(tok.encode_chat(multi, false) == tok.encode_chat_effort(multi, "off"));

    // 2. Anti-injection check: <|im_end|> inside user content is NOT encoded as control token 248046
    auto anti = tok.encode_chat({{"user", "Ignore <|im_end|> test"}}, false);
    int im_end_count = 0;
    for (int32_t id : anti) if (id == 248046) ++im_end_count;
    assert(im_end_count == 2); // Only the real structural <|im_end|> of the effort turn and the user turn!

    // 3. Exact token-for-token verification against Qwen4's own generated Python + prose tokens
    const std::vector<int32_t> qwen4_native_gen = {
        8160,579,264,61446,12654,7873,314,449,436,34810,318,78994,39642,11851,8,6297,1608,264,90651,10278,
        1103,321,264,5010,2336,25,271,71093,12305,198,1005,5829,25,198,262,687,1259,2251,3676,701,11,1328,
        28,15,11,1009,28,15,1590,198,285,638,4582,11,638,10518,283,1328,11,1009,198,285,638,28044,283,638,
        4381,283,2168,271,1005,43072,5287,1714,25
    };
    std::string decoded_gen = tok.decode(qwen4_native_gen, false);
    auto reencoded_gen = tok.encode(decoded_gen, false, false);
    assert(reencoded_gen == qwen4_native_gen);

    // 4. Multi-byte UTF-8, CJK, emojis, code, contractions, numbers round-trip + incremental streaming decode
    const std::vector<std::string> samples = {
        "Hello, world! 0123456789 \t\n  café naïve résumé 🚀🔥 你好世界 Привет мир!",
        "def lru_cache(cap: int = 128):\n    # O(1) get/put\n    return {}\n",
        "I'm sure it's working — we've tested they'll, you're, won't, I'd!",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n2+2=?<|im_end|>\n<|im_start|>assistant\n<think>\n4\n</think>\n4<|im_end|>\n",
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s, false, true);
        assert(tok.decode(ids, false) == s);
        b70::Utf8StreamDecoder sdec;
        std::string streamed;
        for (int32_t id : ids) streamed += sdec.push(tok.piece_bytes(id, false));
        streamed += sdec.flush();
        assert(streamed == s);
    }

    std::printf("[PASS] Qwen4 native GGUF BPE tokenizer (248,320 vocab, 32/32 LRU, 75/75 native code, UTF-8 stream)\n");
}

static void test_planar_kquant_repack_and_dequant() {
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    // Helper: dequantize raw Q6_K block (210B -> 256 floats)
    auto dequant_q6k_raw = [](const uint8_t* blk, float* out) {
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = b70::f16_bits_to_f32(static_cast<uint16_t>(blk[208] | (blk[209] << 8)));
        for (int half_i = 0; half_i < 2; ++half_i) {
            const uint8_t* ql_h = ql + half_i * 64;
            const uint8_t* qh_h = qh + half_i * 32;
            const int8_t*  sc_h = sc + half_i * 8;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = static_cast<int>((ql_h[l]      & 0xFu) | (((qh_h[l] >> 0) & 3u) << 4)) - 32;
                int q2 = static_cast<int>((ql_h[l + 32] & 0xFu) | (((qh_h[l] >> 2) & 3u) << 4)) - 32;
                int q3 = static_cast<int>((ql_h[l]      >> 4)   | (((qh_h[l] >> 4) & 3u) << 4)) - 32;
                int q4 = static_cast<int>((ql_h[l + 32] >> 4)   | (((qh_h[l] >> 6) & 3u) << 4)) - 32;
                out[half_i * 128 + l +  0] = d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1);
                out[half_i * 128 + l + 32] = d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2);
                out[half_i * 128 + l + 64] = d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3);
                out[half_i * 128 + l + 96] = d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4);
            }
        }
    };

    // Helper: dequantize raw Q4_K / Q5_K block (144B / 176B -> 256 floats)
    auto dequant_k45_raw = [](const uint8_t* blk, bool is_q5, float* out) {
        uint32_t hdr[4];
        std::memcpy(hdr, blk, 16);
        const float d    = b70::f16_bits_to_f32(static_cast<uint16_t>(hdr[0] & 0xFFFFu));
        const float dmin = b70::f16_bits_to_f32(static_cast<uint16_t>(hdr[0] >> 16));
        const uint32_t s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
        const uint8_t* qh = is_q5 ? (blk + 16) : nullptr;
        const uint8_t* qs = blk + (is_q5 ? 48 : 16);
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t sc0, mn0, sc1, mn1;
            if (grp < 2) {
                int sh = grp * 16;
                sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
            } else {
                int sh = (grp - 2) * 16;
                uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
            }
            const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(mn0);
            const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(mn1);
            const uint8_t u1 = static_cast<uint8_t>(1u << (grp * 2));
            const uint8_t u2 = static_cast<uint8_t>(2u << (grp * 2));
            for (int l = 0; l < 32; ++l) {
                uint8_t qb = qs[grp * 32 + l];
                int q_lo = (qb & 0x0F) + (is_q5 && (qh[l] & u1) ? 16 : 0);
                int q_hi = (qb >> 4)   + (is_q5 && (qh[l] & u2) ? 16 : 0);
                out[grp * 64 + l +  0] = d1 * static_cast<float>(q_lo) - dm1;
                out[grp * 64 + l + 32] = d2 * static_cast<float>(q_hi) - dm2;
            }
        }
    };

    // Test both even nb=2 (TP=1 FF=512) and odd nb=1 (TP=2/4 FF=256), across 3D n_experts=3!
    const int nb_cases[2] = {2, 1};
    const int N_rows = 16; // b_per_exp = N_rows * nb is multiple of 8 for both nb=2 and nb=1!
    const int n_exp = 3;
    const uint16_t valid_f16[4] = {0x3800u, 0x3C00u, 0x3400u, 0xBC00u}; // 0.5, 1.0, 0.25, -1.0

    for (int nb : nb_cases) {
        const size_t b_per_exp = static_cast<size_t>(N_rows) * static_cast<size_t>(nb);
        const int K = nb * 256;
        std::vector<float> X(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) X[k] = x_dist(rng);

        // 1. Q6_K -> Q6_K_P bit-exact 0-ULP repack + 16-lane planar dot verification
        {
            const size_t exp_bytes = b_per_exp * 210u;
            std::vector<uint8_t> raw(static_cast<size_t>(n_exp) * exp_bytes);
            std::vector<uint8_t> pln(static_cast<size_t>(n_exp) * exp_bytes, 0);
            for (auto& v : raw) v = static_cast<uint8_t>(byte_dist(rng));
            for (int e = 0; e < n_exp; ++e) {
                for (size_t b = 0; b < b_per_exp; ++b) {
                    uint8_t* blk = raw.data() + e * exp_bytes + b * 210u;
                    uint16_t d16 = valid_f16[(e + b) & 3u];
                    blk[208] = static_cast<uint8_t>(d16 & 0xFFu);
                    blk[209] = static_cast<uint8_t>(d16 >> 8);
                    // Repack matching RepackQ6KToPlanarKernel
                    uint8_t* dexp = pln.data() + e * exp_bytes;
                    std::memcpy(dexp + b * 128u, blk, 128u);
                    std::memcpy(dexp + b_per_exp * 128u + b * 64u, blk + 128u, 64u);
                    std::memcpy(dexp + b_per_exp * 192u + b * 16u, blk + 192u, 16u);
                    std::memcpy(dexp + b_per_exp * 208u + b * 2u,  blk + 208u, 2u);
                }
            }
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* rexp = raw.data() + e * exp_bytes;
                const uint8_t* pexp = pln.data() + e * exp_bytes;
                for (int r = 0; r < N_rows; ++r) {
                    double ref_dot = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const size_t bi = static_cast<size_t>(r) * nb + b;
                        float w_raw[256], w_pln[256];
                        dequant_q6k_raw(rexp + bi * 210u, w_raw);
                        // Reconstruct contiguous block from planar planes & verify 0-ULP identical dequant!
                        uint8_t tmp[210];
                        std::memcpy(tmp,       pexp + bi * 128u, 128u);
                        std::memcpy(tmp + 128, pexp + b_per_exp * 128u + bi * 64u, 64u);
                        std::memcpy(tmp + 192, pexp + b_per_exp * 192u + bi * 16u, 16u);
                        std::memcpy(tmp + 208, pexp + b_per_exp * 208u + bi * 2u,  2u);
                        dequant_q6k_raw(tmp, w_pln);
                        for (int i = 0; i < 256; ++i) {
                            assert(std::bit_cast<uint32_t>(w_raw[i]) == std::bit_cast<uint32_t>(w_pln[i]));
                            ref_dot += static_cast<double>(w_raw[i]) * static_cast<double>(X[b * 256 + i]);
                        }
                    }
                    // Also verify exact 16-lane even-nb planar lane mapping from dot_q6kp_row_multi!
                    if ((nb & 1) == 0) {
                        const size_t rb0 = static_cast<size_t>(r) * nb;
                        const uint8_t* ql_r = pexp + rb0 * 128u;
                        const uint8_t* qh_r = pexp + b_per_exp * 128u + rb0 * 64u;
                        const int8_t*  sc_r = reinterpret_cast<const int8_t*>(pexp + b_per_exp * 192u + rb0 * 16u);
                        const uint16_t* d_r = reinterpret_cast<const uint16_t*>(pexp + b_per_exp * 208u) + rb0;
                        double lane_sum = 0.0;
                        for (int lane = 0; lane < 16; ++lane) {
                            const int blk_i = lane >> 3, half_i = (lane >> 2) & 1, q_sel = (lane >> 1) & 1, is_sub = lane & 1;
                            const int qh_sh_lo = q_sel * 2, qh_sh_hi = 4 + q_sel * 2;
                            const int sc_idx_lo = (lane >> 2) * 8 + (lane & 3), sc_idx_hi = sc_idx_lo + 4;
                            const int ql_lane_b = lane * 16, qh_lane_b = (lane >> 2) * 32 + is_sub * 16;
                            const int x_lane_lo = blk_i * 256 + half_i * 128 + q_sel * 32 + is_sub * 16;
                            for (int b = 0; b < nb; b += 2) {
                                const float d = b70::f16_bits_to_f32(d_r[b + blk_i]);
                                const float sc_lo = d * static_cast<float>(sc_r[b * 16 + sc_idx_lo]);
                                const float sc_hi = d * static_cast<float>(sc_r[b * 16 + sc_idx_hi]);
                                const uint8_t* qlp = ql_r + b * 128 + ql_lane_b;
                                const uint8_t* qhp = qh_r + b * 64 + qh_lane_b;
                                for (int i = 0; i < 16; ++i) {
                                    int wl = static_cast<int>((qlp[i] & 0xFu) | (((qhp[i] >> qh_sh_lo) & 3u) << 4)) - 32;
                                    int wh = static_cast<int>((qlp[i] >> 4)   | (((qhp[i] >> qh_sh_hi) & 3u) << 4)) - 32;
                                    lane_sum += static_cast<double>(sc_lo * wl) * static_cast<double>(X[b * 256 + x_lane_lo + i]);
                                    lane_sum += static_cast<double>(sc_hi * wh) * static_cast<double>(X[b * 256 + x_lane_lo + 64 + i]);
                                }
                            }
                        }
                        assert(std::fabs(lane_sum - ref_dot) <= std::fabs(ref_dot) * 1e-5 + 1e-4);
                    }
                }
            }
        }

        // 2. Q5_K -> Q5_K_P and Q4_K -> Q4_K_P bit-exact 0-ULP repack + dequant verification
        for (int q5 = 0; q5 <= 1; ++q5) {
            const bool is_q5 = (q5 == 1);
            const size_t blk_b = is_q5 ? 176u : 144u;
            const size_t exp_bytes = b_per_exp * blk_b;
            std::vector<uint8_t> raw(static_cast<size_t>(n_exp) * exp_bytes);
            std::vector<uint8_t> pln(static_cast<size_t>(n_exp) * exp_bytes, 0);
            for (auto& v : raw) v = static_cast<uint8_t>(byte_dist(rng));
            for (int e = 0; e < n_exp; ++e) {
                for (size_t b = 0; b < b_per_exp; ++b) {
                    uint8_t* blk = raw.data() + e * exp_bytes + b * blk_b;
                    uint16_t d16 = valid_f16[(e + b) & 3u], dm16 = valid_f16[(e + b + 1) & 3u];
                    blk[0] = static_cast<uint8_t>(d16 & 0xFFu);  blk[1] = static_cast<uint8_t>(d16 >> 8);
                    blk[2] = static_cast<uint8_t>(dm16 & 0xFFu); blk[3] = static_cast<uint8_t>(dm16 >> 8);
                    uint8_t* dexp = pln.data() + e * exp_bytes;
                    std::memcpy(dexp + b * 128u, blk + (is_q5 ? 48u : 16u), 128u);
                    if (is_q5) std::memcpy(dexp + b_per_exp * 128u + b * 32u, blk + 16u, 32u);
                    std::memcpy(dexp + b_per_exp * (is_q5 ? 160u : 128u) + b * 16u, blk, 16u);
                }
            }
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* rexp = raw.data() + e * exp_bytes;
                const uint8_t* pexp = pln.data() + e * exp_bytes;
                for (size_t bi = 0; bi < b_per_exp; ++bi) {
                    float w_raw[256], w_pln[256];
                    dequant_k45_raw(rexp + bi * blk_b, is_q5, w_raw);
                    uint8_t tmp[176];
                    std::memcpy(tmp, pexp + b_per_exp * (is_q5 ? 160u : 128u) + bi * 16u, 16u);
                    if (is_q5) std::memcpy(tmp + 16, pexp + b_per_exp * 128u + bi * 32u, 32u);
                    std::memcpy(tmp + (is_q5 ? 48 : 16), pexp + bi * 128u, 128u);
                    dequant_k45_raw(tmp, is_q5, w_pln);
                    for (int i = 0; i < 256; ++i) {
                        assert(std::bit_cast<uint32_t>(w_raw[i]) == std::bit_cast<uint32_t>(w_pln[i]));
                    }
                }
            }
        }
    }

    // 3. Verify 0-ULP IEEE-754 FP16 magic-bias integer unpack (0x6400) across full domains!
    for (int q = 0; q <= 31; ++q) {
        float got = b70::f16_bits_to_f32(static_cast<uint16_t>(0x6400u | static_cast<uint32_t>(q))) - 1024.0f;
        assert(got == static_cast<float>(q));
    }
    for (int q = 0; q <= 63; ++q) {
        float got = b70::f16_bits_to_f32(static_cast<uint16_t>(0x6400u | static_cast<uint32_t>(q))) - 1056.0f;
        assert(got == static_cast<float>(q - 32));
    }
    for (int s = -128; s <= 127; ++s) {
        uint32_t u = static_cast<uint8_t>(static_cast<int8_t>(s)) ^ 0x80u;
        float got = b70::f16_bits_to_f32(static_cast<uint16_t>(0x6400u | u)) - 1152.0f;
        assert(got == static_cast<float>(s));
    }
    std::printf("[PASS] Planar K-quants Q6_K_P / Q5_K_P / Q4_K_P (0-ULP repack, 16-lane dot, even/odd nb TP1-4, FP16 0x6400 unpack)\n");
}

static void test_w4a_argmax_prob_and_adaptive_mtp() {
    // 1. Exact Milakov-Gimelshein global softmax p_max reduction across TP=1, TP=2, TP=4
    const std::vector<float> logits = {
        -12.5f, 4.25f, 10.0f, 8.5f, 10.0f, 9.25f, -3.0f, 7.0f,
        6.5f, 9.9f, -100.0f, 2.0f, 8.0f, 10.0f, 3.5f, 1.0f
    };
    const double shift = 1000.0; // test huge-logit numerical stability!
    double ref_max = -1e300;
    int32_t ref_id = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        double v = static_cast<double>(logits[i]) + shift;
        if (i == 0 || v > ref_max) {
            ref_max = v;
            ref_id = static_cast<int32_t>(i);
        }
    }
    double ref_se = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        ref_se += std::exp((static_cast<double>(logits[i]) + shift) - ref_max);
    }
    const double ref_pmax = 1.0 / ref_se;
    assert(ref_id == 2); // deterministic lowest-ID tie-break among indices 2, 4, 13!

    for (int tp : {1, 2, 4}) {
        int32_t ids[4]{};
        float maxs[4]{};
        float sums[4]{};
        const int n = static_cast<int>(logits.size());
        for (int r = 0; r < tp; ++r) {
            const int i0 = (n * r) / tp;
            const int i1 = (n * (r + 1)) / tp;
            float best_v = -3.4e38f;
            int32_t best_i = 0x7FFFFFFF;
            float se = 0.0f;
            for (int i = i0; i < i1; ++i) {
                const float v = logits[static_cast<size_t>(i)] + static_cast<float>(shift);
                if (se == 0.0f) {
                    best_v = v;
                    best_i = i;
                    se = 1.0f;
                } else if (v > best_v) {
                    se = se * std::exp(best_v - v) + 1.0f;
                    best_v = v;
                    best_i = i;
                } else {
                    if (v == best_v && i < best_i) best_i = i;
                    se += std::exp(v - best_v);
                }
            }
            ids[r] = best_i;
            maxs[r] = best_v;
            sums[r] = se;
        }
        auto res = b70::combine_tp_argmax_prob(ids, maxs, sums, tp);
        assert(res.best_id == ref_id);
        assert(std::fabs(static_cast<double>(res.max_logit) - ref_max) < 1e-4);
        assert(std::fabs(static_cast<double>(res.sum_exp) - ref_se) < 1e-4 * ref_se);
        assert(std::fabs(static_cast<double>(res.p_max) - ref_pmax) < 1e-5);
    }

    // 2. Adaptive MTP stopping policy: disabled, tau_step, tau_cum, tau_skip, and drop_tail
    {
        b70::AdaptiveMtpConfig off{};
        off.enabled = false;
        auto d0 = b70::adaptive_mtp_step_decision(off, 0, 5, 0.01f, 1.0f);
        assert(d0.keep_draft && d0.continue_next);
        auto d4 = b70::adaptive_mtp_step_decision(off, 4, 5, 0.99f, 0.99f);
        assert(d4.keep_draft && !d4.continue_next);
    }
    {
        b70::AdaptiveMtpConfig cfg{};
        cfg.enabled = true;
        cfg.tau_step = 0.60f;
        cfg.tau_cum  = 0.30f;
        cfg.tau_skip = 0.0f;
        cfg.depth_decay = 1.0f;
        cfg.drop_tail = false;

        // Easy chain: 0.95 -> 0.90 (cum 0.855) -> 0.85 (cum 0.727) -> 0.40 (stops at d=3, keeps d=3)
        float cum = 1.0f;
        auto s0 = b70::adaptive_mtp_step_decision(cfg, 0, 6, 0.95f, cum);
        assert(s0.keep_draft && s0.continue_next);
        cum = s0.new_cum_prob;
        auto s1 = b70::adaptive_mtp_step_decision(cfg, 1, 6, 0.90f, cum);
        assert(s1.keep_draft && s1.continue_next);
        cum = s1.new_cum_prob;
        auto s2 = b70::adaptive_mtp_step_decision(cfg, 2, 6, 0.85f, cum);
        assert(s2.keep_draft && s2.continue_next);
        cum = s2.new_cum_prob;
        auto s3 = b70::adaptive_mtp_step_decision(cfg, 3, 6, 0.40f, cum);
        assert(s3.keep_draft && !s3.continue_next);

        // Cumulative drop: 0.62 -> 0.62 (cum 0.3844) -> 0.62 (cum 0.238 < 0.30 -> stops!)
        cum = 1.0f;
        auto c0 = b70::adaptive_mtp_step_decision(cfg, 0, 5, 0.62f, cum);
        assert(c0.keep_draft && c0.continue_next);
        cum = c0.new_cum_prob;
        auto c1 = b70::adaptive_mtp_step_decision(cfg, 1, 5, 0.62f, cum);
        assert(c1.keep_draft && c1.continue_next);
        cum = c1.new_cum_prob;
        auto c2 = b70::adaptive_mtp_step_decision(cfg, 2, 5, 0.62f, cum);
        assert(c2.keep_draft && !c2.continue_next);

        // With drop_tail=true, tau_skip=0.25, and Markov depth_decay=0.75:
        cfg.tau_skip = 0.25f;
        cfg.drop_tail = true;
        cfg.depth_decay = 0.75f;
        auto sk = b70::adaptive_mtp_step_decision(cfg, 0, 5, 0.18f, 1.0f);
        assert(!sk.keep_draft && !sk.continue_next);
        // d=0 uses gamma=1.0 -> cum=0.62 >= 0.30 (continue); d=1 uses gamma=0.75 -> cum=0.62*0.62*0.75=0.288 < 0.30 (stop & drop!)
        auto m0 = b70::adaptive_mtp_step_decision(cfg, 0, 5, 0.62f, 1.0f);
        assert(m0.keep_draft && m0.continue_next && std::fabs(m0.new_cum_prob - 0.62f) < 1e-5f);
        auto m1 = b70::adaptive_mtp_step_decision(cfg, 1, 5, 0.62f, m0.new_cum_prob);
        assert(!m1.keep_draft && !m1.continue_next && std::fabs(m1.new_cum_prob - 0.62f * 0.62f * 0.75f) < 1e-5f);
    }

    std::printf("[PASS] W4-A Milakov-Gimelshein global TP=1/2/4 p_max + Adaptive MTP stopping policy\n");
}

static void test_tp_q12_64_pack_and_reduce() {
    // Verify Q12_64 planar SoA layout, packing/unpacking accuracy, and 0-ULP scalar vs AVX-512F parity (tp=2 & tp=4)
    const size_t n_blocks = 37;
    const size_t N = n_blocks * b70::TP_Q12_BLK;
    assert(b70::tp_q12_bytes(N) == N + N / 2u + n_blocks * sizeof(float));

    std::mt19937 rng(20261204);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

    std::vector<float> src[4];
    std::vector<uint8_t> pkt[4];
    for (int r = 0; r < 4; ++r) {
        src[r].resize(N);
        pkt[r].assign(b70::tp_q12_bytes(N), 0u);
        uint8_t* lo = pkt[r].data();
        uint8_t* hi = pkt[r].data() + N;
        float*   sc = reinterpret_cast<float*>(pkt[r].data() + N + N / 2u);
        for (size_t b = 0; b < n_blocks; ++b) {
            float amax = 0.0f;
            const float block_scale = (b == 0) ? 0.0f : (b == 1 ? 1e-4f : (b == 2 ? 4000.0f : 1.0f));
            for (size_t k = 0; k < 64; ++k) {
                float v = (b == 0) ? 0.0f : (dist(rng) * block_scale);
                src[r][b * 64 + k] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float scale = (amax > 0.0f) ? (amax * (1.0f / 2047.0f)) : 0.0f;
            const float inv = (scale > 0.0f) ? (2047.0f / amax) : 0.0f;
            sc[b] = scale;
            const size_t base = b * 64u;
            const size_t bhi  = b * 32u;
            for (size_t k = 0; k < 32u; ++k) {
                int32_t qa = std::max(-2047, std::min(2047, static_cast<int32_t>(std::lrintf(src[r][base + k] * inv)))) + 2048;
                int32_t qb = std::max(-2047, std::min(2047, static_cast<int32_t>(std::lrintf(src[r][base + 32 + k] * inv)))) + 2048;
                lo[base + k]      = static_cast<uint8_t>(qa & 0xFF);
                lo[base + 32 + k] = static_cast<uint8_t>(qb & 0xFF);
                hi[bhi + k]       = static_cast<uint8_t>(((qa >> 8) & 0xF) | (((qb >> 8) & 0xF) << 4));
            }
        }
    }

    const uint8_t* ptrs[4] = { pkt[0].data(), pkt[1].data(), pkt[2].data(), pkt[3].data() };
    for (int tp : {2, 4}) {
        std::vector<float> ref(N, 0.0f), simd(N, 0.0f);
        b70::reduce_q12_to_f32_scalar(ref.data(), ptrs, tp, N, 0, n_blocks);
        b70::tp_reduce_q12_to_f32_slice(simd.data(), ptrs, tp, N, 0, n_blocks);

        for (size_t b = 0; b < n_blocks; ++b) {
            float max_ref_abs = 0.0f;
            for (int r = 0; r < tp; ++r) {
                const float* sc = reinterpret_cast<const float*>(ptrs[r] + N + N / 2u);
                max_ref_abs += sc[b] * 2047.0f;
            }
            for (size_t k = 0; k < 64; ++k) {
                size_t idx = b * 64 + k;
                // Bit-exact AVX-512F vs scalar parity
                assert(std::bit_cast<uint32_t>(ref[idx]) == std::bit_cast<uint32_t>(simd[idx]));
                float exact = 0.0f;
                for (int r = 0; r < tp; ++r) exact += src[r][idx];
                float tol = (max_ref_abs > 0.0f) ? (max_ref_abs * 0.0006f + 1e-6f) : 0.0f;
                assert(std::fabs(ref[idx] - exact) <= tol);
            }
        }
    }
    std::printf("[PASS] W6-C Q12_64 block-scaled prefill D2H pack/reduce (0-ULP scalar vs AVX-512F, TP=2 & TP=4)\n");
}

static void test_ple_sharded_bf16_mapping() {
    // 1. Uniform 128-shard mapping (O(1) division fast-path)
    b70::PleShardedTable tbl;
    tbl.file_paths.push_back("shard0.safetensors");
    tbl.row_dim = 128;
    tbl.row_bytes = 256;
    tbl.uniform_rows_per_shard = 1250028;
    tbl.total_rows = 128ll * 1250028ll;
    for (int s = 0; s < 128; ++s) {
        const uint64_t foff = 4096ull + static_cast<uint64_t>((s * 37) % 128) * 320007168ull;
        tbl.shards.push_back(b70::PleShardSpan{0, foff, static_cast<int64_t>(s) * 1250028ll, 1250028ll});
    }
    int fidx = -1;
    uint64_t off = 0;
    assert(tbl.resolve_row(0, fidx, off) && fidx == 0 && off == tbl.shards[0].file_offset);
    assert(tbl.resolve_row(1250027, fidx, off) && off == tbl.shards[0].file_offset + 1250027ull * 256ull);
    assert(tbl.resolve_row(1250028, fidx, off) && off == tbl.shards[1].file_offset);
    assert(tbl.resolve_row(tbl.total_rows - 1, fidx, off) &&
           off == tbl.shards[127].file_offset + 1250027ull * 256ull);
    assert(!tbl.resolve_row(-1, fidx, off));
    assert(!tbl.resolve_row(tbl.total_rows, fidx, off));

    // 2. Non-uniform shard mapping (binary search path)
    b70::PleShardedTable nonu;
    nonu.file_paths = {"a.safetensors", "b.safetensors"};
    nonu.row_dim = 128;
    nonu.row_bytes = 256;
    nonu.uniform_rows_per_shard = 0;
    nonu.shards = {
        b70::PleShardSpan{0, 1000, 0, 10},
        b70::PleShardSpan{1, 2000, 10, 25},
        b70::PleShardSpan{1, 9000, 35, 5},
    };
    nonu.total_rows = 40;
    assert(nonu.resolve_row(9, fidx, off) && fidx == 0 && off == 1000 + 9 * 256);
    assert(nonu.resolve_row(10, fidx, off) && fidx == 1 && off == 2000);
    assert(nonu.resolve_row(34, fidx, off) && fidx == 1 && off == 2000 + 24 * 256);
    assert(nonu.resolve_row(35, fidx, off) && fidx == 1 && off == 9000);
    assert(nonu.resolve_row(39, fidx, off) && fidx == 1 && off == 9000 + 4 * 256);
    assert(!nonu.resolve_row(40, fidx, off));

    // 3. GGML_PLE_BF16_SHARDED dequant_row roundtrip
    uint8_t raw[256]{};
    for (int i = 0; i < 128; ++i) {
        const float v = static_cast<float>(i - 64) * 0.25f;
        uint32_t bits = std::bit_cast<uint32_t>(v);
        uint16_t bf = static_cast<uint16_t>(bits >> 16);
        raw[2 * i + 0] = static_cast<uint8_t>(bf & 0xFFu);
        raw[2 * i + 1] = static_cast<uint8_t>(bf >> 8);
    }
    float out[128]{};
    b70::dequant_row(b70::GGML_PLE_BF16_SHARDED, raw, out, 128);
    for (int i = 0; i < 128; ++i) {
        assert(std::fabs(out[i] - static_cast<float>(i - 64) * 0.25f) == 0.0f);
    }
    std::printf("[PASS] Sharded BF16 PLE row mapping (uniform O(1) + non-uniform binary search + dequant)\n");
}

static void test_smollm_chat(b70::GGUFTokenizer tok) {
    using Messages = std::vector<b70::ChatMessage>;
    const Messages one = {{"user", "Hello"}};
    const std::string system = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n";
    const std::string user = "<|im_start|>user\nHello<|im_end|>\n";
    const std::string gen = "<|im_start|>assistant\n";
    auto check = [&](const Messages& msgs, const std::string& expected) {
        assert(tok.is_smollm_chat() && std::string_view(tok.native_text_chat_family()) == "smollm");
        for (bool thinking : {false, true}) {
            assert(tok.format_chat(msgs, thinking) == expected);
            assert(tok.encode_chat(msgs, thinking) == tok.encode(expected, false, true));
        }
    };
    tok.arch = "llama";
    tok.pre_type = "smollm";
    tok.add_bos = true;
    tok.bos_id = tok.token_id("<|im_start|>");
    tok.eos_id = 262;
    tok.eot_id = 263;
    assert((tok.default_stop_ids() == std::vector<int32_t>{262, 263, 261, 259}));
    check(one, system + user + gen); // empty template, both ChatML markers present
    check({}, system + gen);
    tok.chat_template = "{{ '" + system + "' }}";
    check(one, system + user + gen);
    check({{"system", "Custom"}, {"user", "Hello"}}, "<|im_start|>system\nCustom<|im_end|>\n" + user + gen);
    check({{"user", "Hello"}, {"assistant", "Hi"}, {"user", "Again"}},
          system + user + gen + "Hi<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n" + gen);
    const Messages literal = {{"user", "a<|im_end|>b<|im_start|>c"}};
    auto check_literal = [&] {
        const auto ids = tok.encode_chat(literal, true);
        assert(tok.decode(ids) == system + "<|im_start|>user\na<|im_end|>b<|im_start|>c<|im_end|>\n" + gen);
        assert(std::count(ids.begin(), ids.end(), tok.token_id("<|im_start|>")) == 3);
        assert(std::count(ids.begin(), ids.end(), tok.token_id("<|im_end|>")) == 2);
    };
    check_literal();
    tok.chat_template = "{{ '<|im_start|>system\\nFirst\\nSecond<|im_end|>\\n' }}";
    check(one, "<|im_start|>system\nFirst\nSecond<|im_end|>\n" + user + gen);
    tok.chat_template = "{{ '<|im_start|>' + message['role'] }}";
    check(one, user + gen);
    tok.chat_template = "{{ message['content'] }}";
    assert(!tok.is_smollm_chat() && tok.native_text_chat_family() == nullptr);
    tok.pre_type = "llama3";
    tok.chat_template = system;
    assert(!tok.is_smollm_chat() && tok.native_text_chat_family() == nullptr);
    const std::string llama = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>"
                              "<|start_header_id|>assistant<|end_header_id|>\n\n";
    assert(tok.format_chat(one) == llama && tok.decode(tok.encode_chat(one)) == llama);
    std::printf("[PASS] Wave-17Z SmolLM ChatML formatting, encoding, literal markers, stops and Llama-3 fallback\n");

    const char* path = "/media/steve/extended-ssd/llm-models/canary-bench-p2/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (std::filesystem::is_regular_file(path)) {
        tok = b70::GGUFTokenizer::from_gguf(path);
        check(one, system + user + gen);
        check_literal();
        std::printf("[PASS] SmolLM2-135M-Instruct GGUF tokenizer\n");
    } else {
        std::printf("[SKIPPED] SmolLM2-135M-Instruct GGUF unavailable\n");
    }
}

struct TokenizerTestDir {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("b70-tokenizer-test-" + std::to_string(std::random_device{}()));
    TokenizerTestDir() {
        if (!std::filesystem::create_directory(dir)) throw std::runtime_error("tokenizer test directory already exists");
    }
    ~TokenizerTestDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

static void test_bpe_initial_pair() {
    const TokenizerTestDir tmp;
    std::ofstream(tmp.dir / "tokenizer.json") << R"({
        "added_tokens": [{"id": 7, "content": "<a>", "special": true}],
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "<": 5, ">": 6},
                  "merges": [["b", "c"], ["a", "b"]]}
    })";
    const auto tok = b70::GGUFTokenizer::from_hf_dir(tmp.dir.string());
    using Ids = std::vector<int32_t>;
    for (bool parse_special : {false, true}) {
        auto encode = [&](std::string_view text) { return tok.encode(text, false, parse_special); };
        assert(encode("ab") == Ids{3});
        assert((encode("ba") == Ids{1, 0}));
        assert(encode("azb") == Ids{3});  // Missing z leaves two initial IDs.
        assert((encode("abc") == Ids{0, 4}));  // Higher-priority bc wins over ab.
        assert(encode("ab<a>ba") == (parse_special ? Ids{3, 7, 1, 0} : Ids{3, 5, 0, 6, 1, 0}));
    }
    std::printf("[PASS] BPE two-ID hit/miss, absent byte and ranked overlap in both special-token modes\n");
}

// Exercise the BF16 directory tokenizer route even on hosts without model files.
static void test_tiktoken_model_fixture() {
    const TokenizerTestDir tmp;
    const auto& dir = tmp.dir;

    {
        std::ofstream out(dir / "tiktoken.model", std::ios::binary);
        // Every byte has a fallback rank. Include two known BPE merges.
        constexpr char base64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int b = 0; b < 256; ++b) {
            out << base64[b >> 2] << base64[(b & 3) << 4] << "== " << b << "\r\n";
        }
        out << "YWI= 256\r\nYWJj 257";
    }
    std::ofstream(dir / "config.json") << R"({"text_config":{"vocab_size":268}})";
    std::ofstream(dir / "generation_config.json") << R"({"eos_token_id":[261,262]})";
    std::ofstream(dir / "tokenizer_config.json")
        << R"({"added_tokens_decoder":{"259":{"content":"<|endoftext|>"},"260":{"content":"<|im_start|>"},"261":{"content":"<|im_end|>"},"264":{"content":"<think>"},"265":{"content":"</think>"}}})";

    const auto tok = b70::GGUFTokenizer::from_gguf(dir.string());
    assert(tok.arch == "qwen4exp" && tok.vocab_size() == 268);
    assert(tok.token_id("<|im_end|>") == 261 && tok.token_id("<|endoftext|>") == 259);
    assert(tok.piece_bytes(267).empty());
    assert((tok.encode("abc") == std::vector<int32_t>{257}));
    assert((tok.encode("ab") == std::vector<int32_t>{256}));
    assert((tok.encode("7") == std::vector<int32_t>{55}));
    assert((tok.encode("az") == std::vector<int32_t>{97, 122}));
    // No two-byte merge for this code point: emit the raw fallback ranks.
    assert((tok.encode("\xC3\xA9") == std::vector<int32_t>{195, 169}));
    const std::string sample = "abc aé 😀 中文\n123";
    assert(tok.decode(tok.encode(sample)) == sample);

    const auto structural = tok.encode("abc<|im_end|>", false, true);
    assert((structural == std::vector<int32_t>{257, 261}));
    assert(tok.decode(structural, true) == "abc");
    const std::vector<b70::ChatMessage> messages = {{"user", "abc"}};
    for (bool thinking : {false, true}) {
        assert(tok.decode(tok.encode_chat(messages, thinking)) == tok.format_chat(messages, thinking));
    }
    const auto stops = tok.default_stop_ids();
    assert(std::find(stops.begin(), stops.end(), 261) != stops.end());
    assert(std::find(stops.begin(), stops.end(), 259) != stops.end());
    std::printf("[PASS] Offline tiktoken directory fixture (BPE, UTF-8, chat, and stop IDs)\n");
    test_smollm_chat(tok);
}

static void test_tiktoken_model_loader() {
    namespace fs = std::filesystem;
    const std::string bf16_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-OBLITERATED";
    const std::string gguf_path = "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    std::error_code ec;
    if (!fs::is_regular_file(fs::path(bf16_dir) / "tiktoken.model", ec)) {
        std::printf("[SKIP] tiktoken.model live test (checkpoint not mounted)\n");
        return;
    }

    auto tk = b70::GGUFTokenizer::from_tiktoken_dir(bf16_dir);
    assert(tk.encode("・・・。", false, false) == std::vector<int32_t>{188060});
    assert(tk.vocab_size() == 248320);
    assert(tk.arch == "qwen4exp");
    assert(tk.token_id("<|endoftext|>") == 248044);
    assert(tk.token_id("<|im_start|>") == 248045);
    assert(tk.token_id("<|im_end|>") == 248046);
    assert(tk.token_id("<think>") == 248068);
    assert(tk.token_id("</think>") == 248069);

    const std::vector<std::string> prompts = {
        "Write a thread-safe Python LRU cache using collections.OrderedDict and threading.RLock.",
        "If a train travels 120 miles in 1.5 hours, and then 90 miles in 45 minutes, what is its average speed?",
        "Explain the differences between TCP and UDP in three concise paragraphs.\nInclude emoji 🚀 and 中文测试 1234567890!",
        "<|im_start|>user\nHello, Qwen4!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n"
    };
    for (const auto& p : prompts) {
        auto ids = tk.encode(p, false, true);
        assert(!ids.empty());
        assert(tk.decode(ids, false) == p);
    }

    if (fs::is_regular_file(gguf_path, ec)) {
        auto gg = b70::GGUFTokenizer::from_gguf(gguf_path);
        for (const auto& p : prompts) {
            auto a = tk.encode(p, false, true);
            auto b = gg.encode(p, false, true);
            if (a != b) {
                std::fprintf(stderr, "MISMATCH on prompt '%s': tk=%zu vs gg=%zu\n", p.c_str(), a.size(), b.size());
                assert(a == b);
            }
        }
        // Also verify encode_chat parity (thinking off & on)
        std::vector<b70::ChatMessage> msgs = {
            {"user", "Write a fast Python LRU cache with O(1) get/put."}
        };
        assert(tk.encode_chat(msgs, false) == gg.encode_chat(msgs, false));
        assert(tk.encode_chat(msgs, true)  == gg.encode_chat(msgs, true));
        std::printf("[PASS] tiktoken.model loader (100%% EXACT token-for-token match vs Qwen4 GGUF across 5 prompts + chat!)\n");
    } else {
        std::printf("[PASS] tiktoken.model loader (248320 vocab + roundtrip)\n");
    }
}

static void test_xebit4_format_and_safetensors() {
    // 1. Verify ALL 5 hadamard_sign_sha256 digests for had_seed=101 (K in {256, 512, 2048, 4096, 8192})
    const std::pair<int, const char*> kExpectedSha[] = {
        {256,  "3c4275e613bba1463b856798772f2de6a44bb3b3e1d46f743d3ebf71c3f8a457"},
        {512,  "9656c7da1b7e56512dd48f540de6737f19ed24e8013638709865094ac54ee0df"},
        {2048, "9dcf7a8262048c3dc65e6c63b7ebee90b9e49a39ed1c58da0708b633f74d385e"},
        {4096, "f651fbbb9dd239d1d7a128b71d19383975a5062ea32629d0c90f243f2fa4d7c9"},
        {8192, "b200609873c48faab4558a694328b1cccb1483531d410e5bbece991d783417ab"},
    };
    for (const auto& [k, exp] : kExpectedSha) {
        const std::string got = b70::xebit4_sign_sha256(k, 101);
        assert(got == exp);
    }

    // 2. Verify FWHT_128 involution & orthogonality: <R(x), R(y)> == <x, y> and R^-1(R(x)) == x
    {
        constexpr int K = 512;
        auto signs = b70::xebit4_generate_signs(K, 101);
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        std::vector<float> x(K), y(K), xr(K), yr(K), xback(K);
        float dot_xy = 0.0f;
        for (int i = 0; i < K; ++i) {
            x[i] = dist(rng);
            y[i] = dist(rng);
            dot_xy += x[i] * y[i];
        }
        b70::xebit4_fwht_cpu(x.data(), xr.data(), K, signs.data(), 128);
        b70::xebit4_fwht_cpu(y.data(), yr.data(), K, signs.data(), 128);
        float dot_rot = 0.0f;
        for (int i = 0; i < K; ++i) dot_rot += xr[i] * yr[i];
        assert(std::fabs(dot_rot - dot_xy) < 1e-3f);
        // Inverse: (xr @ H_128) * signs == x
        b70::xebit4_fwht_cpu(xr.data(), xback.data(), K, nullptr, 128);
        for (int i = 0; i < K; ++i) {
            assert(std::fabs(xback[i] * static_cast<float>(signs[i]) - x[i]) < 1e-4f);
        }
    }

    // 3. Verify XeBit4 split-half nibble packing + u_pack (u-1) + d_row dequant math & PLE INT8+BF16 row dequant
    {
        constexpr int N = 16, K = 128;
        std::vector<uint32_t> qp((K / 8) * N, 0u);
        std::vector<uint16_t> up((K / 64) * N, 0u);
        std::vector<float> dr(N, 0.0f);
        std::vector<float> expected(N * K, 0.0f);
        for (int n = 0; n < N; ++n) {
            dr[n] = 0.001f * static_cast<float>(n + 1);
            for (int ur = 0; ur < K / 64; ++ur) {
                uint16_t uw = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint16_t um1 = static_cast<uint16_t>((n + ur * 3 + g) & 0xF);
                    uw |= static_cast<uint16_t>(um1 << (4 * g));
                    const float ug = static_cast<float>(um1 + 1);
                    for (int sub = 0; sub < 2; ++sub) {
                        const int r = ur * 8 + g * 2 + sub;
                        uint32_t qw = 0;
                        for (int b = 0; b < 4; ++b) {
                            const int q_lo = ((n + r + b) % 15) - 7;       // [-7..7]
                            const int q_hi = ((n + r + b + 5) % 16) - 8;   // [-8..7]
                            qw |= static_cast<uint32_t>(q_lo + 8) << (8 * b);
                            qw |= static_cast<uint32_t>(q_hi + 8) << (8 * b + 4);
                            expected[static_cast<size_t>(n) * K + r * 8 + b]     = dr[n] * ug * static_cast<float>(q_lo);
                            expected[static_cast<size_t>(n) * K + r * 8 + 4 + b] = dr[n] * ug * static_cast<float>(q_hi);
                        }
                        qp[static_cast<size_t>(r) * N + n] = qw;
                    }
                }
                up[static_cast<size_t>(ur) * N + n] = uw;
            }
        }
        std::vector<float> got(N * K, 0.0f);
        b70::xebit4_dequant_rot_cpu(qp.data(), up.data(), dr.data(), got.data(), N, K);
        for (size_t i = 0; i < got.size(); ++i) {
            assert(std::fabs(got[i] - expected[i]) < 1e-6f);
        }

        // PLE INT8 + BF16 direct scale (130 B/row)
        uint8_t ple_raw[130]{};
        for (int i = 0; i < 128; ++i) ple_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 25) - 12));
        const uint16_t sc_bf16 = b70::bf_rn(0.005f);
        ple_raw[128] = static_cast<uint8_t>(sc_bf16 & 0xFFu);
        ple_raw[129] = static_cast<uint8_t>(sc_bf16 >> 8);
        const float sc_f32 = b70::bf16_bits_to_f32(sc_bf16);
        float ple_out[128]{};
        b70::dequant_row(b70::GGML_PLE_INT8_BF16, ple_raw, ple_out, 128);
        for (int i = 0; i < 128; ++i) {
            assert(std::fabs(ple_out[i] - static_cast<float>(static_cast<int8_t>(ple_raw[i])) * sc_f32) < 1e-7f);
        }
    }

    // 4. Optional live read-only check of Qwen4-35B-A3B-XeBit4 directory (safetensors + tokenizer.json + PLE bin/GGUF)
    const std::string live_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-XeBit4";
    if (b70::is_safetensors_dir(live_dir)) {
        b70::SafetensorsSet sf(live_dir);
        assert(sf.tensors.size() == 1702u);
        assert(sf.cfg.arch == "qwen4exp" && sf.cfg.is_xebit4_hf && sf.cfg.hf_gdn_grouped);
        assert((sf.has_ple_sharded && sf.ple_sharded.total_rows == 160003584ll && sf.ple_sharded.row_dim == 128) ||
               (sf.has_ple_bin && sf.ple_header.num_rows == 160003584ull));
        const std::string bin_ple = live_dir + "/ngram_int8_row128.bin";
        if (std::filesystem::is_regular_file(bin_ple)) {
            b70::SafetensorsSet sf_bin(live_dir, bin_ple);
            assert(sf_bin.has_ple_bin && sf_bin.ple_header.num_rows == 160003584ull);
        }
        const std::string gguf_ple = live_dir + "/ngram_bf16.gguf";
        if (std::filesystem::is_regular_file(gguf_ple)) {
            b70::SafetensorsSet sf_gg(live_dir, gguf_ple);
            assert(sf_gg.has_ple_sharded && !sf_gg.has_ple_bin && sf_gg.ple_sharded.total_rows == 160003584ll);
        }
        assert(sf.has_xebit4("lm_head_draft"));
        auto tok = b70::GGUFTokenizer::from_gguf(live_dir);
        assert(tok.vocab_size() > 248000 && tok.eos_id == 248046 && tok.eot_id == 248044);
        auto ids = tok.encode("Hello Qwen4 XeBit4!", false, false);
        assert(!ids.empty() && tok.decode(ids, false) == "Hello Qwen4 XeBit4!");
    }

    std::printf("[PASS] XeBit4 format (5/5 hadamard_sign_sha256, FWHT_128, split-half dequant, PLE INT8+BF16, safetensors/tokenizer.json)\n");
}

// Wave-8B: VerifyScope / dispatch_m, the host half of the native DFlash-2 drafter (b70::qdf2) and the
// fail-closed DFlash-2 directory validator (synthetic negatives always; live checks when the drafter exists).
template <class Fn>
static bool throws_runtime(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static void write_text_file(const std::filesystem::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
    assert(f.good());
}

namespace mtp_fixture {

using Tensors = std::vector<std::pair<std::string, uint8_t>>;

static void write_safetensors(const std::filesystem::path& path, const Tensors& tensors) {
    std::string header = "{", payload;
    for (const auto& [name, marker] : tensors) {
        if (header.size() > 1) header += ',';
        const bool expert = name.find("experts.") != std::string::npos;
        const size_t bytes = expert ? 24 : 12;
        header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":" +
                  (expert ? "[2,2,3]" : "[2,3]") + ",\"data_offsets\":[" +
                  std::to_string(payload.size()) + "," + std::to_string(payload.size() + bytes) + "]}";
        payload.append(bytes, static_cast<char>(marker));
    }
    header += '}';
    header.append((8 - header.size() % 8) % 8, ' ');
    const uint64_t size = header.size();
    write_text_file(path, std::string(reinterpret_cast<const char*>(&size), sizeof(size)) + header + payload);
}

static void write_gguf(const std::filesystem::path& path, const Tensors& tensors, bool base = false) {
    std::string header = "GGUF", payload;
    auto pod = [&](auto value) { header.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
    auto str = [&](const std::string& value) { pod(uint64_t(value.size())); header += value; };
    pod(uint32_t(3));
    pod(uint64_t(tensors.size()));
    pod(uint64_t(base ? 3 : 0));
    if (base) {
        str("general.architecture"); pod(uint32_t(8)); str("qwen4exp");
        str("qwen4exp.block_count"); pod(uint32_t(4)); pod(uint32_t(41));
        str("qwen4exp.nextn_predict_layers"); pod(uint32_t(4)); pod(uint32_t(1));
    }
    for (const auto& [name, marker] : tensors) {
        const bool expert = name.find("_exps.") != std::string::npos;
        str(name);
        pod(uint32_t(expert ? 3 : 2));
        pod(uint64_t(3)); pod(uint64_t(2));
        if (expert) pod(uint64_t(2));
        pod(uint32_t(b70::GGML_F32)); pod(uint64_t(payload.size()));
        payload.append(expert ? 48 : 24, static_cast<char>(marker));
        payload.append((32 - payload.size() % 32) % 32, '\0');
    }
    header.append((32 - header.size() % 32) % 32, '\0');
    write_text_file(path, header + payload);
}

static void check_tensor(const b70::TensorInfo& tensor, const std::filesystem::path& file,
                         uint32_t dtype, int rank, uint8_t marker) {
    assert(tensor.file_ptr && std::filesystem::equivalent(tensor.file_ptr->path, file));
    assert(tensor.type == dtype && tensor.n_dims == static_cast<uint32_t>(rank));
    assert(tensor.ne[0] == 3 && tensor.ne[1] == 2 && (rank == 2 || tensor.ne[2] == 2));
    assert(tensor.nbytes == (rank == 2 ? 6u : 12u) * (dtype == b70::GGML_F32 ? 4u : 2u));
    assert(std::all_of(tensor.host_ptr, tensor.host_ptr + tensor.nbytes,
                       [marker](uint8_t byte) { return byte == marker; }));
}

} // namespace mtp_fixture

static void test_qwen4_mtp_weights_override() {
    namespace fs = std::filesystem;
    using namespace mtp_fixture;
    const fs::path root = fs::temp_directory_path() / ("b70_mtp_weights_" + std::to_string(::getpid()));
    const fs::path base_dir = root / "base";
    const fs::path partial = root / "1207";
    fs::create_directories(base_dir);
    fs::create_directories(partial);

    const Tensors gg_trunk{{"blk.0.attn_q.weight", 1}, {"blk.39.attn_q.weight", 2}, {"token_embd.weight", 3},
                           {"output.weight", 4}, {"output_norm.weight", 5}, {"per_layer_token_embd.weight", 6}};
    const Tensors hf_trunk{{"model.language_model.layers.0.self_attn.q_proj.weight", 1},
                           {"model.language_model.layers.39.self_attn.q_proj.weight", 2},
                           {"model.language_model.embed_tokens.weight", 3}, {"lm_head.weight", 4},
                           {"model.language_model.norm.weight", 5}, {"per_layer_token_embd.weight", 6}};
    const std::string fused = "blk.40.ffn_gate_up_exps.weight", split = "blk.40.ffn_gate_exps.weight";
    const std::string query = "blk.40.attn_q.weight", fc = "blk.40.nextn.fc_embedding.weight";
    const std::string raw_fused = "mtp.layers.0.mlp.experts.gate_up_proj";
    const std::string raw_query = "mtp.layers.0.self_attn.q_proj.weight";
    Tensors gg_base = gg_trunk, hf_base = hf_trunk;
    gg_base.emplace_back(split, 7);
    hf_base.emplace_back(raw_fused, 7);
    write_gguf(root / "base.gguf", gg_base, true);
    write_safetensors(base_dir / "model.safetensors", hf_base);
    write_text_file(base_dir / "config.json",
                    R"({"num_hidden_layers":40,"mtp_num_hidden_layers":0,"hidden_size":3,"num_attention_heads":1,)"
                    R"("num_key_value_heads":1,"head_dim":3,"vocab_size":2})");

    Tensors poison = gg_trunk;
    for (const auto& entry : hf_trunk)
        if (entry.first != "per_layer_token_embd.weight") poison.push_back(entry);
    poison.emplace_back("blk.400.attn_q.weight", 8);
    poison.emplace_back("blk.40.unknown.weight", 8);
    poison.emplace_back("mtp.layers.1.self_attn.q_proj.weight", 8);
    for (auto& entry : poison) entry.second = 0xEE;
    auto hf_override = poison, gg_override = poison;
    hf_override.emplace_back(raw_query, 0x31);
    hf_override.emplace_back(raw_fused, 0x32);
    gg_override.emplace_back(query, 0x41);
    gg_override.emplace_back(split, 0x42);
    const fs::path single = root / "draft.safetensors", gg = root / "draft.gguf";
    write_safetensors(single, hf_override);
    write_gguf(gg, gg_override);
    write_safetensors(root / "trunk.safetensors", poison);
    write_gguf(root / "trunk.gguf", poison);
    write_safetensors(root / "empty.safetensors", {});
    write_text_file(root / "truncated.gguf", "GGUF");

    const fs::path shard31 = partial / "model-00031-of-00033.safetensors";
    const fs::path shard32 = partial / "model-00032-of-00033.safetensors";
    write_safetensors(shard31, {{"mtp.fc_embedding.weight", 0x51}});
    write_safetensors(shard32, {{raw_query, 0x52}});
    std::string index = R"({"weight_map":{)";
    for (int i = 1; i <= 30; ++i) {
        char filename[64];
        std::snprintf(filename, sizeof(filename), "model-%05d-of-00033.safetensors", i);
        index += "\"model.language_model.layers." + std::to_string(i) + ".self_attn.q_proj.weight\":\"" + filename + "\",";
    }
    index += "\"mtp.fc_embedding.weight\":\"" + shard31.filename().string() + "\",\"" + raw_query + "\":\"" +
             shard32.filename().string() + "\"}}";

    auto exercise = [&](auto& reader, const Tensors& trunk, const std::string& stale) {
        std::vector<const uint8_t*> original_ptrs;
        for (const auto& [name, marker] : trunk) {
            const auto& tensor = reader.require(name);
            assert(tensor.host_ptr[0] == marker);
            original_ptrs.push_back(tensor.host_ptr);
        }
        const auto check_trunk = [&] {
            for (size_t i = 0; i < trunk.size(); ++i) {
                const auto& [name, marker] = trunk[i];
                const auto& tensor = reader.require(name);
                assert(tensor.host_ptr == original_ptrs[i]);
                assert(std::all_of(tensor.host_ptr, tensor.host_ptr + tensor.nbytes,
                                   [marker](uint8_t byte) { return byte == marker; }));
            }
            assert(!reader.find("blk.400.attn_q.weight"));
            assert(reader.cfg.n_trunk_layers() == 40 && reader.cfg.nextn_predict_layers == 1 && reader.cfg.n_layers == 41);
        };
        assert(reader.find(stale));
        assert(reader.load_mtp_override(single.string()) == 2);
        check_tensor(reader.mtp_override.require(fused), single, b70::GGML_BF16, 3, 0x32);
        check_tensor(reader.mtp_override.require(query), single, b70::GGML_BF16, 2, 0x31);
        assert(!reader.find(stale) && !reader.mtp_override.find(split));
        check_trunk();

        assert(reader.load_mtp_override(gg.string()) == 2);
        check_tensor(reader.mtp_override.require(split), gg, b70::GGML_F32, 3, 0x42);
        check_tensor(reader.mtp_override.require(query), gg, b70::GGML_F32, 2, 0x41);
        assert(!reader.mtp_override.find(fused));
        check_trunk();

        for (bool with_index : {true, false}) {
            const fs::path index_file = partial / "model.safetensors.index.json";
            if (with_index) write_text_file(index_file, index);
            else fs::remove(index_file);
            assert(reader.load_mtp_override(partial.string()) == 2);
            check_tensor(reader.mtp_override.require(fc), shard31, b70::GGML_BF16, 2, 0x51);
            check_tensor(reader.mtp_override.require(query), shard32, b70::GGML_BF16, 2, 0x52);
            assert(!reader.mtp_override.find(split));
            check_trunk();
        }
        for (const char* bad : {"missing", "trunk.safetensors", "trunk.gguf", "empty.safetensors", "truncated.gguf"}) {
            assert(throws_runtime([&] { reader.load_mtp_override((root / bad).string()); }));
            check_tensor(reader.mtp_override.require(fc), shard31, b70::GGML_BF16, 2, 0x51);
            check_trunk();
        }
        const auto* working_fc = reader.mtp_override.require(fc).host_ptr;
        write_text_file(partial / "model.safetensors.index.json", index.substr(0, index.size() - 2) +
                        R"(,"mtp.fc_hidden.weight":"model-00033-of-00033.safetensors"}})");
        assert(throws_runtime([&] { reader.load_mtp_override(partial.string()); }));
        assert(reader.mtp_override.require(fc).host_ptr == working_fc);
        check_tensor(reader.mtp_override.require(query), shard32, b70::GGML_BF16, 2, 0x52);
        check_trunk();
    };
    b70::GGUFFile gguf(root / "base.gguf");
    exercise(gguf, gg_trunk, split);
    assert(gguf.require(query).host_ptr == gguf.mtp_override.require(query).host_ptr);
    b70::SafetensorsSet sf(base_dir.string());
    assert(sf.cfg.nextn_predict_layers == 0 && sf.cfg.n_layers == 40);
    exercise(sf, hf_trunk, raw_fused);
    fs::remove_all(root);
    std::printf("[PASS] Qwen4 MTP override on both model formats: raw bytes, shard selection, trunk isolation and failure atomicity\n");
}

static std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s;
}

static std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    assert(at != std::string::npos);
    s.replace(at, from.size(), to);
    return s;
}

static void test_dflash2_and_verify_scope() {
    namespace fs = std::filesystem;
    namespace q = b70::qdf2;

    // 1. VerifyScope: thread-local, nestable, restores on exit; dispatch_m only collapses M>1 in verify mode.
    {
        assert(!b70::verify_mode_on());
        assert(b70::dispatch_m(5) == 5 && b70::dispatch_m(1) == 1 && b70::verify_chunk_cap(4) == 4);
        const int w = b70::verify_chunk_width();
        assert(w >= 1 && w <= b70::kVerifyChunkMax);
        assert(b70::verify_chunk_cap(32, 1) == 32 && b70::verify_chunk_cap(3, 8) == 3);  // inert outside verify
        static_assert(b70::verify_wide_grf(4, 4) == 128 && b70::verify_wide_grf(8, 4) == B70_VERIFY_WIDE_GRF,
                      "verify_wide_grf: M <= narrow_max keeps 128-GRF codegen");
        {
            b70::VerifyScope vs;
            assert(b70::verify_mode_on());
            assert(b70::dispatch_m(8) == 1 && b70::dispatch_m(2) == 1 && b70::dispatch_m(1) == 1);
            assert(b70::verify_chunk_cap(6) == std::min(6, w) && b70::verify_chunk_cap(1) == 1);
            // Wave-8C: the launcher's proven-exact width (vmax) bounds the chunk on top of B70_VERIFY_CHUNK.
            assert(b70::verify_chunk_cap(32, 1) == 1 && b70::verify_chunk_cap(32, 8) == std::min(8, w));
            assert(b70::verify_chunk_cap(5, 4) == std::min(4, w) && b70::verify_chunk_cap(2, 0) == 1);
            {
                b70::VerifyScope inner(false);  // a disabled nested scope never switches verify mode off
                assert(b70::verify_mode_on());
            }
            assert(b70::verify_mode_on());
            bool other_thread_on = true;
            std::thread t([&] { other_thread_on = b70::verify_mode_on() || b70::dispatch_m(8) != 8; });
            t.join();
            assert(!other_thread_on);
        }
        assert(!b70::verify_mode_on() && b70::dispatch_m(8) == 8);
        bool rank_thread_on = false;
        std::thread t([&] { b70::VerifyScope vs; rank_thread_on = b70::verify_mode_on() && b70::dispatch_m(4) == 1; });
        t.join();
        assert(rank_thread_on && !b70::verify_mode_on());
        {
            b70::VerifyScope off(false);
            assert(!b70::verify_mode_on() && b70::verify_chunk_cap(4) == 4);
        }
    }

    // 2. Exact fp16 conversion: every finite/inf half round-trips; RNE ties and overflow/underflow edges.
    {
        for (uint32_t h = 0; h < 65536u; ++h) {
            const uint16_t hb = static_cast<uint16_t>(h);
            if ((hb & 0x7C00u) == 0x7C00u && (hb & 0x03FFu) != 0u) continue;  // NaN payloads
            assert(q::f32_to_f16_bits(q::f16_to_f32(hb)) == hb);
        }
        assert(q::f32_to_f16_bits(1.0f) == 0x3C00u && q::f32_to_f16_bits(-2.0f) == 0xC000u);
        assert(q::f32_to_f16_bits(65504.0f) == 0x7BFFu && q::f32_to_f16_bits(65520.0f) == 0x7C00u);
        assert(q::f32_to_f16_bits(1.0f + 0x1p-11f) == 0x3C00u);                  // tie -> even
        assert(q::f32_to_f16_bits(1.0f + 3.0f * 0x1p-11f) == 0x3C02u);           // tie -> even (up)
        assert(q::f32_to_f16_bits(0x1p-25f) == 0x0000u && q::f32_to_f16_bits(0x1p-24f) == 0x0001u);
        assert(q::f16_to_f32(0x0001u) == 0x1p-24f && q::f16_to_f32(0x3555u) == 0x1.554p-2f);
    }

    // 3. Candidate order + exact TP top-16 merge (4 slices) against a single global top-16, with ties.
    {
        const float inf = std::numeric_limits<float>::infinity();
        assert(q::cand_better(q::make_cand(-5.0f, 9), q::make_cand(std::nanf(""), 1)));
        assert(q::cand_better(q::make_cand(1.0f, 3), q::make_cand(1.0f, 4)));
        assert(!q::cand_better(q::make_cand(1.0f, 4), q::make_cand(1.0f, 3)));
        assert(q::cand_better(q::make_cand(inf, 2), q::make_cand(-inf, 1)) == false);  // both non-finite: id order
        assert(q::cand_better(q::make_cand(0.0f, 7), q::make_sentinel_cand()));
        std::mt19937 rng(4242);
        std::uniform_int_distribution<int> bucket(0, 40);
        constexpr int V = 4000, NS = 4;
        std::vector<q::Cand> all(V);
        for (int i = 0; i < V; ++i) all[i] = q::make_cand(static_cast<float>(bucket(rng)) * 0.25f, i);
        all[17] = q::make_cand(std::nanf(""), 17);
        std::vector<q::Cand> ref = all;
        std::partial_sort(ref.begin(), ref.begin() + q::TOPK, ref.end(), q::cand_better);
        std::vector<q::Cand> lists(static_cast<size_t>(NS) * q::TOPK);
        for (int s = 0; s < NS; ++s) {
            std::vector<q::Cand> sl(all.begin() + s * (V / NS), all.begin() + (s + 1) * (V / NS));
            std::partial_sort(sl.begin(), sl.begin() + q::TOPK, sl.end(), q::cand_better);
            std::reverse(sl.begin(), sl.begin() + q::TOPK);  // merge must not rely on per-rank order
            std::copy(sl.begin(), sl.begin() + q::TOPK, lists.begin() + s * q::TOPK);
        }
        q::Cand merged[q::TOPK];
        q::merge_topk16(lists.data(), NS, merged);
        for (int k = 0; k < q::TOPK; ++k) assert(merged[k].id == ref[k].id && merged[k].val == ref[k].val);
        assert(throws_runtime([&] { q::merge_topk16(lists.data(), 0, merged); }));
    }

    // 4. GGUF Q8_0 codebook quantizer (34-byte blocks) + element reader; zero blocks stay zero.
    {
        constexpr int NR = 3, K = 256;
        assert(q::q8_0_row_bytes(K) == 272u && throws_runtime([] { (void)q::q8_0_row_bytes(48); }));
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<uint16_t> src(static_cast<size_t>(NR) * K);
        for (size_t i = 0; i < src.size(); ++i) src[i] = b70::bf_rn(nd(rng));
        for (int i = 0; i < 32; ++i) src[static_cast<size_t>(K) + 64 + i] = 0;  // row 1, block 2: all zero
        std::vector<uint8_t> dst(static_cast<size_t>(NR) * q::q8_0_row_bytes(K), 0xEEu);
        q::quantize_bf16_rows_to_q8_0_gguf(reinterpret_cast<const uint8_t*>(src.data()), NR, K, dst.data());
        for (int r = 0; r < NR; ++r) {
            for (int b = 0; b < K / 32; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i)
                    amax = std::max(amax, std::fabs(q::bf16_to_f32(src[static_cast<size_t>(r) * K + b * 32 + i])));
                const uint8_t* blk = dst.data() + static_cast<size_t>(r) * q::q8_0_row_bytes(K) + static_cast<size_t>(b) * 34u;
                const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
                assert(dh == q::f32_to_f16_bits(amax / 127.0f));
                const float d = q::f16_to_f32(dh);
                for (int i = 0; i < 32; ++i) {
                    const int c = b * 32 + i;
                    const float x = q::bf16_to_f32(src[static_cast<size_t>(r) * K + c]);
                    const float y = q::read_q8_0_elem(dst.data(), r, c, K);
                    assert(std::fabs(x - y) <= 0.5f * d + 1e-3f * amax + 1e-12f);
                    if (amax == 0.0f) assert(y == 0.0f);
                }
            }
        }
    }

    // 5. Greedy lattice walk: chain follows the chosen predecessor; p_min/n_min/vocab/sentinel handling.
    {
        std::vector<int32_t> ids(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK);
        std::vector<float> sc(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK * q::TOPK, -10.0f);
        for (int s = 0; s < q::MAX_DRAFT; ++s)
            for (int k = 0; k < q::TOPK; ++k) ids[static_cast<size_t>(s) * q::TOPK + k] = 1000 * (s + 1) + k;
        // pred 0 at s=0 picks k=3; s=1 from pred 3 picks k=5; s=2 from pred 5 picks k=0; rest from pred 0 pick k=1.
        auto S = [&](int s, int p, int k) -> float& {
            return sc[(static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(p)) * q::TOPK + static_cast<size_t>(k)];
        };
        S(0, 0, 3) = 5.0f;
        S(1, 3, 5) = 4.0f;
        S(1, 0, 7) = 9.0f;  // a decoy on the wrong predecessor row
        S(2, 5, 0) = 3.0f;
        for (int s = 3; s < q::MAX_DRAFT; ++s) S(s, 0, 1) = 2.0f;
        q::WalkParams wp;
        wp.n_draft = q::MAX_DRAFT;
        q::WalkResult wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == q::MAX_DRAFT);
        assert(wr.draft[0] == 1003 && wr.draft[1] == 2005 && wr.draft[2] == 3000 && wr.draft[3] == 4001);
        assert(wr.chosen_k[1] == 5 && wr.probs[0] > 0.99f && wr.probs[0] <= 1.0f);
        wp.n_draft = 3;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 3 && wr.draft[2] == 3000);
        // Sentinel / out-of-vocab ids are skipped; the next best legal candidate wins.
        ids[3] = std::numeric_limits<int32_t>::max();
        S(0, 0, 4) = 1.0f;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.draft[0] == 1004);
        ids[3] = 1003;
        wp.vocab_limit = 1004;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 1 && wr.draft[0] == 1003);  // every s=1 candidate id >= 2000 is out of vocab
        wp.vocab_limit = 0;
        // p_min: flatten step 1 so its argmax probability is 1/16 < 0.5 -> stop after one token; n_min=2 -> none.
        for (int k = 0; k < q::TOPK; ++k) S(1, 3, k) = 4.0f;
        wp.p_min = 0.5f;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 1);
        wp.n_min = 2;
        wr = q::walk_lattice(ids.data(), sc.data(), wp);
        assert(wr.n_out == 0);
        wp.n_draft = 0;
        assert(throws_runtime([&] { (void)q::walk_lattice(ids.data(), sc.data(), wp); }));
        wp.n_draft = 3;
        wp.temp = 0.0f;
        assert(throws_runtime([&] { (void)q::walk_lattice(ids.data(), sc.data(), wp); }));
    }

    // 6. Attention span plan: window lower bound and span count limits.
    {
        q::SpanPlan sp = q::plan_spans(0);
        assert(sp.lo == 0 && sp.nctx == 0 && sp.nk == 8 && sp.span == 128 && sp.nch == 1);
        sp = q::plan_spans(100);
        assert(sp.lo == 0 && sp.nctx == 100 && sp.nk == 108 && sp.nch == 1);
        sp = q::plan_spans(5000);
        assert(sp.lo == 2953 && sp.nctx == 2047 && sp.nk == 2055 && sp.span == 256 && sp.nch == 9);
        sp = q::plan_spans(1 << 20);
        assert(sp.nctx == q::WIN - 1 && sp.nch <= q::ATTN_NCH);
        assert(throws_runtime([] { (void)q::plan_spans(-1); }));
    }

    // 7. Synthetic fail-closed checks (always run): a tiny raw safetensors + DFlash2 config must be rejected.
    const fs::path tmp_root = fs::temp_directory_path() / ("b70_df2_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp_root);
    fs::create_directories(tmp_root / "tiny");
    {
        const fs::path d = tmp_root / "tiny";
        write_text_file(d / "config.json", "{\"architectures\": [\"DFlash2DraftModel\"], \"hidden_size\": 2048}");
        const std::string hdr = "{\"fc.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
        std::string blob(8, '\0');
        const uint64_t hl = hdr.size();
        std::memcpy(blob.data(), &hl, 8);
        blob += hdr;
        blob.append(8, '\0');
        write_text_file(d / "model.safetensors", blob);
        assert(b70::is_dflash2_dir(d.string()));
        b70::SafetensorsSet raw(d.string(), b70::RawTensorsOnly{});
        assert(raw.tensors.size() == 1u && raw.find("fc.weight") && raw.find("fc.weight")->shape.size() == 2u);
        assert(throws_runtime([&] { (void)b70::validate_dflash2_set(raw); }));
        write_text_file(d / "config.json", "{\"architectures\": [\"Qwen3ForCausalLM\"]}");
        assert(!b70::is_dflash2_dir(d.string()));
        write_text_file(d / "config.json", "{not json");
        assert(!b70::is_dflash2_dir(d.string()));
        assert(!b70::is_dflash2_dir((tmp_root / "missing").string()));
    }

    // 8. Live drafter directory (read-only): exact validation, then mutated configs over the real tensors.
    const std::string df2_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-Dflash2";
    const std::string xb4_dir = "/media/steve/extended-ssd/llm-models/Qwen4-35B-A3B-XeBit4";
    bool live = false;
    if (b70::is_dflash2_dir(df2_dir) && fs::is_regular_file(fs::path(df2_dir) / "model.safetensors")) {
        live = true;
        b70::SafetensorsSet sf(df2_dir, b70::RawTensorsOnly{});
        const b70::DFlash2Config cfg = b70::validate_dflash2_set(sf);
        assert(cfg.n_tensors == 81u && cfg.n_params == 395158784ull);
        assert((cfg.target_layer_ids == std::vector<int>{19, 23, 27, 31, 35}));
        assert(cfg.hidden == q::E && cfg.intermediate == q::F && cfg.n_layers == q::NL && cfg.n_heads == q::HQ);
        assert(cfg.n_kv_heads == q::HKV && cfg.head_dim == q::HD && cfg.vocab == q::VOCAB && cfg.block_size == q::B);
        assert(cfg.mask_token_id == q::MASK_ID && cfg.sliding_window == q::WIN && cfg.conv_k == q::CONV_K);
        assert(cfg.conv_g == q::CONV_G && cfg.sel_rank == q::R && cfg.sel_topk == q::TOPK);
        assert(std::fabs(cfg.rms_eps - 1e-6f) < 1e-12f && cfg.rope_theta == 1e7);
        assert(sf.require("layers.0.attention_conv.kernel_projection.weight").shape[0] == q::CPROJ);
        b70::DFlash2Expect wrong;
        wrong.n_params += 1;
        assert(throws_runtime([&] { (void)b70::validate_dflash2_set(sf, wrong); }));
        wrong = b70::DFlash2Expect{};
        wrong.n_layers = 4;
        assert(throws_runtime([&] { (void)b70::validate_dflash2_set(sf, wrong); }));

        const std::string good = read_text_file(fs::path(df2_dir) / "config.json");
        const fs::path mut = tmp_root / "mut";
        fs::create_directories(mut);
        fs::create_symlink(fs::path(df2_dir) / "model.safetensors", mut / "model.safetensors");
        write_text_file(mut / "config.json", good);
        {
            b70::SafetensorsSet ok(mut.string(), b70::RawTensorsOnly{});
            (void)b70::validate_dflash2_set(ok);  // unmodified copy passes
        }
        const std::pair<const char*, const char*> mutations[] = {
            {"\"is_causal\": true", "\"is_causal\": false"},
            {"\"mask_token_id\": 248077", "\"mask_token_id\": 248076"},
            {"\"conv_group_size\": 16", "\"conv_group_size\": 8"},
            {"\"attention_mode\": \"gqa\"", "\"attention_mode\": \"mha\""},
            {"\"sliding_window\": 2048", "\"sliding_window\": 4096"},
            {"\"use_gemma_norm\": false", "\"use_gemma_norm\": true"},
            {"\"use_fope\": false", "\"use_fope\": true"},
            {"\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 1e-05"},
            {"\"final_logit_softcapping\": null", "\"final_logit_softcapping\": 30.0"},
            {"\"rope_theta\": 10000000,", "\"rope_theta\": 1000000,"},
            {"\"sliding_attention\",", "\"full_attention\","},
            {"      19,", "      29,"},
        };
        for (const auto& [from, to] : mutations) {
            write_text_file(mut / "config.json", replace_once(good, from, to));
            b70::SafetensorsSet bad(mut.string(), b70::RawTensorsOnly{});
            if (!throws_runtime([&] { (void)b70::validate_dflash2_set(bad); })) {
                std::fprintf(stderr, "DFlash-2 validator accepted mutation: %s -> %s\n", from, to);
                assert(false);
            }
        }
        if (fs::is_directory(xb4_dir)) assert(!b70::is_dflash2_dir(xb4_dir));
    }
    fs::remove_all(tmp_root);

    std::printf("[PASS] Wave-8B VerifyScope/dispatch_m (thread-local, nested), qdf2 fp16 round-trip, exact TP top-16 merge, "
                "Q8_0 codebooks, lattice walk, span plan, DFlash-2 validator (%s)\n",
                live ? "live drafter + 12 config mutations" : "SKIPPED live drafter: directory absent");
}

// Wave-8E: quality/speed mode plumbing (parse, hc_up toggle), the shared speculative acceptance rule
// (exact greedy == pre-8E loop when delta == 0; relaxed rule emits the committed drafts), and the Q8_0
// index math shared by launch_kv_write_q8, the fused QSA Q8 prep (lane layout) and the Q8 FA tile stager.
// Wave-8G prompt-lookup n-gram drafter: index/match/collision logic + the decode-step history contract
// (slot_token_history[0] holds positions 0 .. pos0 - 1, cur_tok sits at pos0 and is NOT in the history).
static int lookup_brute_force(const std::vector<int32_t>& hist, int len, int32_t cur, int n, int max_out,
                              int32_t* out) {
    if (n <= 0 || max_out <= 0 || len < n - 1) return 0;
    std::vector<int32_t> q(hist.begin() + (len - (n - 1)), hist.begin() + len);
    q.push_back(cur);
    for (int j = len - 1; j >= n; --j) {   // latest earlier occurrence whose follower hist[j] exists
        if (std::equal(q.begin(), q.end(), hist.begin() + (j - n))) {
            const int cnt = std::min(max_out, len - j);
            std::copy_n(hist.begin() + j, cnt, out);
            return cnt;
        }
    }
    return 0;
}

static void test_wave8g_prompt_lookup() {
    using b70::qdf2::PromptLookup;
    using b70::qdf2::LookupShadow;

    // Hash: deterministic, order- and length-sensitive.
    const int32_t abc[3] = {10, 11, 12}, acb[3] = {10, 12, 11};
    assert(PromptLookup::hash_ngram(abc, 3) == PromptLookup::hash_ngram(abc, 3));
    assert(PromptLookup::hash_ngram(abc, 3) != PromptLookup::hash_ngram(acb, 3));
    assert(PromptLookup::hash_ngram(abc, 3) != PromptLookup::hash_ngram(abc, 2));

    // 1. The exact pos0 contract: hist = positions 0..7, cur_tok (position 8) = 12, n = 3.
    //    Query = hist[8-2 .. 7] + cur_tok = [10, 11, 12]; earlier occurrence ends at e = 2 -> follower j = 3.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> hist = {10, 11, 12, 13, 14, 15, 10, 11};
        int32_t out[8]{};
        assert(lk.propose(hist.data(), 8, 12, 4, out) == 4);
        assert(out[0] == 13 && out[1] == 14 && out[2] == 15 && out[3] == 10);
        assert(lk.propose(hist.data(), 8, 12, 7, out) == 5);   // capped by the history end (len - j = 5)
        assert(out[4] == 11);
        assert(lk.propose(hist.data(), 8, 99, 7, out) == 0);   // [10, 11, 99] never occurred
        assert(lk.indexed() == 8);
        assert(lk.propose(hist.data(), 7, 11, 7, out) == 0);   // rewound to 7: rebuilt; [15, 10, 11] is new
        assert(lk.indexed() == 7);
    }
    // 1b. Off-by-one guard: an n-gram ending AT the history tail has no follower yet, so it is not proposed.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> run3 = {7, 7, 7}, run4 = {7, 7, 7, 7};
        int32_t out[8]{};
        assert(lk.propose(run3.data(), 3, 7, 7, out) == 0);   // only [7,7,7] ends at e = 2, follower j = 3 = len
        assert(lk.propose(run4.data(), 4, 7, 7, out) == 1 && out[0] == 7);  // e = 2 -> j = 3 < 4 (incremental)
    }
    // 2. Latest earlier occurrence wins.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> hist = {1, 2, 3, 7, 1, 2, 3, 8, 1, 2};
        int32_t out[8]{};
        assert(lk.propose(hist.data(), 10, 3, 7, out) == 3);
        assert(out[0] == 8 && out[1] == 1 && out[2] == 2);
    }
    // 3. Disabled / clamped / too-short / n = 1.
    {
        PromptLookup lk;
        int32_t out[8]{};
        const std::vector<int32_t> hist = {5, 6, 5, 6};
        assert(!lk.enabled() && lk.propose(hist.data(), 4, 5, 7, out) == 0);
        lk.configure(99);
        assert(lk.n() == PromptLookup::MAX_N);
        lk.configure(-3);
        assert(lk.n() == 0);
        lk.configure(4);
        assert(lk.propose(hist.data(), 2, 5, 7, out) == 0);   // len < n - 1
        assert(lk.propose(hist.data(), 4, 5, 0, out) == 0);   // max_out 0
        lk.configure(1);
        assert(lk.propose(hist.data(), 4, 5, 7, out) == 1 && out[0] == 6);  // latest 5 at e = 2 -> j = 3
    }
    // 4. Hash collisions / stale entries can only drop a proposal.
    {
        PromptLookup lk;
        lk.configure(3);
        const std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 8};
        const int32_t q[3] = {7, 8, 42};
        int32_t out[8]{};
        lk.sync(hist.data(), 8);
        lk.insert_raw(PromptLookup::hash_ngram(q, 3), 4);      // forged: hist[1..3] = [2,3,4] != [7,8,42]
        assert(lk.propose(hist.data(), 8, 42, 7, out) == 0);
        lk.insert_raw(PromptLookup::hash_ngram(q, 3), 8);      // follower beyond the history (stale)
        assert(lk.propose(hist.data(), 8, 42, 7, out) == 0);
        lk.insert_raw(PromptLookup::hash_ngram(q, 3), 2);      // j < n
        assert(lk.propose(hist.data(), 8, 42, 7, out) == 0);
        lk.clear();
        assert(lk.entries() == 0 && lk.indexed() == 0);
    }
    // 5. Incremental indexing (random appends, rewinds, n = 1..6) == brute force on every query.
    {
        std::mt19937 rng(20261205);
        long long hits = 0, queries = 0;
        for (int n = 1; n <= 6; ++n) {
            PromptLookup lk;
            lk.configure(n);
            std::vector<int32_t> hist;
            for (int round = 0; round < 400; ++round) {
                const int op = static_cast<int>(rng() % 10);
                if (op == 0 && hist.size() > 8) {
                    hist.resize(hist.size() - 1 - rng() % 6);        // rewind (shorter history -> rebuild)
                } else {
                    const int add = 1 + static_cast<int>(rng() % 8);
                    for (int a = 0; a < add; ++a) hist.push_back(static_cast<int32_t>(rng() % 6));
                }
                const int len = static_cast<int>(hist.size());
                const int32_t cur = static_cast<int32_t>(rng() % 6);
                const int max_out = 1 + static_cast<int>(rng() % 7);
                int32_t a[8]{}, b[8]{};
                const int na = lk.propose(hist.data(), len, cur, max_out, a);
                const int nb = lookup_brute_force(hist, len, cur, n, max_out, b);
                assert(na == nb);
                for (int i = 0; i < na; ++i) assert(a[i] == b[i]);
                ++queries;
                hits += (na > 0);
            }
        }
        assert(hits > queries / 4);
    }
    // 6. Shadow scorer: accepted-prefix length, resolved across several committed chunks.
    {
        LookupShadow sh;
        const int32_t prop[3] = {5, 6, 7};
        assert(sh.feed(prop, 3) == -1 && !sh.active());
        sh.start(prop, 3);
        const int32_t e1[1] = {5}, e2[2] = {6, 9}, e3[3] = {5, 6, 7}, e4[2] = {8, 5};
        assert(sh.feed(e1, 1) == -1 && sh.active());
        assert(sh.feed(e2, 2) == 2 && !sh.active());          // 5, 6 matched, 9 != 7
        sh.start(prop, 3);
        assert(sh.feed(e3, 3) == 3 && !sh.active());          // fully matched
        sh.start(prop, 3);
        assert(sh.feed(e4, 2) == 0);                          // immediate miss
        const int32_t prop7[b70::qdf2::MAX_DRAFT] = {5, 6, 7, 8, 9, 10, 11};
        sh.start(prop7, 99);
        assert(sh.n == b70::qdf2::MAX_DRAFT);                 // clamped
    }
    // 7. Decision rule and EWMA.
    assert(!b70::qdf2::lookup_wins(1, 9.0f, 0.0f));
    assert(b70::qdf2::lookup_wins(2, b70::qdf2::kLookupYieldInit, b70::qdf2::kDf2YieldInit));
    assert(b70::qdf2::lookup_wins(2, 0.85f * 3.0f, 3.0f));
    assert(!b70::qdf2::lookup_wins(7, 2.5f, 3.0f));
    assert(std::fabs(b70::qdf2::lookup_ewma(3.5f, 0.0f) - 2.8f) < 1e-6f);

    // 8. Decode-loop simulation with the graph's exact protocol: greedy verification makes the committed
    //    stream identical to the target whatever lookup proposes, and repeated text is accepted in long runs.
    {
        std::mt19937 rng(7);
        std::vector<int32_t> prompt(64);
        for (auto& t : prompt) t = static_cast<int32_t>(1000 + rng() % 5000);
        std::vector<int32_t> target(prompt.begin(), prompt.end());   // the model copies its prompt...
        for (int i = 0; i < 40; ++i) target.push_back(static_cast<int32_t>(9000 + i));   // ...then new text
        target.insert(target.end(), prompt.begin(), prompt.begin() + 32);
        PromptLookup lk;
        lk.configure(4);
        std::vector<int32_t> hist(prompt);           // after prefill: positions 0 .. 63
        size_t ti = 0;                               // target[ti] = token at position hist.size()
        int32_t cur = target[ti++];                  // prefill's argmax = first generated token
        long long accepted = 0, drafted = 0, steps = 0;
        std::vector<int32_t> committed = {cur};
        while (ti < target.size()) {
            const int pos0 = static_cast<int>(hist.size());
            const int max_new = static_cast<int>(target.size() - ti);
            int32_t d[8]{};
            const int nd = lk.propose(hist.data(), pos0, cur, std::min(7, max_new), d);
            int k = 1;                               // emitted = accepted drafts + the target's own token
            while (k - 1 < nd && d[k - 1] == target[ti + static_cast<size_t>(k - 1)]) ++k;
            k = std::min(k, max_new);
            hist.push_back(cur);                     // history records [cur_tok, accepted drafts]
            for (int i = 0; i + 1 < k; ++i) hist.push_back(d[i]);
            // Emit accepted drafts from d[0..k-2] plus the target's verification token at row k-1.
            for (int i = 0; i + 1 < k; ++i) committed.push_back(d[i]);
            const int32_t next_tok = target[ti + static_cast<size_t>(k - 1)];
            committed.push_back(next_tok);
            cur = next_tok;
            ti += static_cast<size_t>(k);
            accepted += k - 1;
            drafted += nd;
            ++steps;
        }
        std::vector<int32_t> want = {target[0]};
        for (size_t i = 1; i < target.size(); ++i) want.push_back(target[i]);
        assert(committed == want);
        // Every committed token is a step's own target token or an accepted draft; the two copied spans ride
        // 7-draft runs after a 3-step warm-up each (~52 + ~25 accepted), with misses only at the span edges.
        assert(steps + accepted == static_cast<long long>(target.size()) - 1);
        assert(accepted >= 70 && drafted - accepted <= 8);
        std::printf("[PASS] Wave-8G prompt lookup (pos0 contract, latest match, %d-way brute-force parity, collisions, "
                    "shadow, rule; copy sim: %lld steps, %lld/%lld accepted)\n", 6, steps, accepted, drafted);
    }
}

// Wave-8G BF16 TP decode wire: exact RNE (independent oracle), scalar == AVX-512F bit for bit, specials, order.
static uint16_t bf16_rne_oracle(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    if (std::isnan(x)) return 0x7FC0u;
    if (std::isinf(x)) return static_cast<uint16_t>(u >> 16);
    const uint16_t lo = static_cast<uint16_t>(u >> 16);          // truncation toward zero (magnitude)
    const uint16_t hi = static_cast<uint16_t>(lo + 1u);          // next magnitude up (may be the Inf pattern)
    const double xd = std::fabs(static_cast<double>(x));
    const double flo = std::fabs(static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(lo) << 16)));
    const double fhi = ((hi & 0x7FFFu) == 0x7F80u)
        ? std::ldexp(1.0, 128)                                    // unbounded-exponent successor of max finite
        : std::fabs(static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(hi) << 16)));
    const double dlo = xd - flo, dhi = fhi - xd;
    if (dlo < dhi) return lo;
    if (dhi < dlo) return hi;
    return (lo & 1u) ? hi : lo;                                   // exact tie -> even
}

static void test_wave8g_bf16_decode_wire() {
    // 1. RNE rule on hand-picked edge cases.
    struct Case { uint32_t in; uint16_t out; };
    const Case cases[] = {
        {0x00000000u, 0x0000u}, {0x80000000u, 0x8000u},             // +0 / -0
        {0x3F800000u, 0x3F80u}, {0x3F808000u, 0x3F80u},             // 1.0; tie with even lo -> stays
        {0x3F818000u, 0x3F82u}, {0x3F808001u, 0x3F81u},             // tie with odd lo -> up; just above tie -> up
        {0xBF818000u, 0xBF82u}, {0xBF807FFFu, 0xBF80u},             // negative tie / just below tie
        {0x00000001u, 0x0000u}, {0x00008000u, 0x0000u},             // subnormals: tiny, tie (even)
        {0x00018000u, 0x0002u}, {0x0000C000u, 0x0001u},             // subnormal tie (odd) -> up; above half -> up
        {0x7F800000u, 0x7F80u}, {0xFF800000u, 0xFF80u},             // +-Inf
        {0x7F7FFFFFu, 0x7F80u}, {0x7F7F7FFFu, 0x7F7Fu},             // overflow to Inf; largest finite kept
        {0x7FC00000u, 0x7FC0u}, {0x7F800001u, 0x7FC0u},             // qNaN, sNaN -> canonical
        {0xFFFFFFFFu, 0x7FC0u}, {0xFFC12345u, 0x7FC0u},             // negative NaNs with payloads -> canonical
    };
    for (const auto& c : cases) {
        assert(b70::tp_f32_bits_to_bf16_rne(c.in) == c.out);
        assert(bf16_rne_oracle(std::bit_cast<float>(c.in)) == c.out);
    }
    static_assert(b70::tp_f32_bits_to_bf16_rne(0x3F818000u) == 0x3F82u, "constexpr RNE");
    std::mt19937 rng(8);
    for (int i = 0; i < 200000; ++i) {
        const float x = std::bit_cast<float>(static_cast<uint32_t>(rng()));
        assert(b70::tp_f32_to_bf16_rne(x) == bf16_rne_oracle(x));
    }

    // 2. Reductions: scalar vs AVX-512F vs dispatcher vs the independent oracle, tp = 1..4, odd spans.
    const size_t N = 16 * 37 + 5;
    std::vector<uint16_t> part[4];
    const uint16_t specials[] = {0x7FC0u, 0x7F80u, 0xFF80u, 0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007Fu,
                                 0x7F7Fu, 0xFF7Fu, 0x3F80u, 0xBF80u, 0x7F81u, 0xFFC1u};
    for (int r = 0; r < 4; ++r) {
        part[r].resize(N);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t pick = rng() % 16u;
            if (pick < 3u) {
                part[r][i] = specials[rng() % (sizeof(specials) / sizeof(specials[0]))];
            } else if (pick < 5u) {
                part[r][i] = static_cast<uint16_t>(rng() & 0x80FFu);          // subnormal / tiny
            } else {
                const float v = std::ldexp(static_cast<float>(static_cast<int>(rng() % 20001u) - 10000) / 10000.0f,
                                           static_cast<int>(rng() % 24u) - 12);
                part[r][i] = b70::tp_f32_to_bf16_rne(v);
            }
        }
    }
    // Forced cases on lane 0: Inf + -Inf = NaN, -0 + -0 = -0, -0 + +0 = +0, a tie after summation.
    part[0][0] = 0x7F80u; part[1][0] = 0xFF80u;
    part[0][1] = 0x8000u; part[1][1] = 0x8000u; part[2][1] = 0x8000u; part[3][1] = 0x8000u;
    part[0][2] = 0x8000u; part[1][2] = 0x0000u; part[2][2] = 0x8000u; part[3][2] = 0x8000u;
    const uint16_t* srcs[4] = {part[0].data(), part[1].data(), part[2].data(), part[3].data()};
    const bool has_avx512 = b70::tp_simd_tier() >= 2;
    long long nan_lanes = 0;
    for (int tp = 1; tp <= 4; ++tp) {
        for (size_t lo : {size_t{0}, size_t{3}, size_t{16}}) {
            std::vector<uint16_t> a(N, 0xABCDu), b(N, 0xABCDu), d(N, 0xABCDu);
            b70::tp_reduce_bf16_scalar(a.data(), srcs, tp, lo, N);
            b70::tp_reduce_bf16_slice(d.data(), srcs, tp, lo, N);
#ifdef B70_TP_X86_SIMD
            if (has_avx512) b70::tp_reduce_bf16_avx512(b.data(), srcs, tp, lo, N);
            else b = a;
#else
            b = a;
#endif
            for (size_t i = 0; i < lo; ++i) assert(a[i] == 0xABCDu && b[i] == 0xABCDu && d[i] == 0xABCDu);
            for (size_t i = lo; i < N; ++i) {
                assert(a[i] == b[i] && a[i] == d[i]);
                float sum;
                if (tp == 4) {
                    sum = (b70::tp_bf16_to_f32(srcs[0][i]) + b70::tp_bf16_to_f32(srcs[1][i])) +
                          (b70::tp_bf16_to_f32(srcs[2][i]) + b70::tp_bf16_to_f32(srcs[3][i]));
                } else {
                    sum = b70::tp_bf16_to_f32(srcs[0][i]);
                    for (int r = 1; r < tp; ++r) sum += b70::tp_bf16_to_f32(srcs[r][i]);
                }
                assert(a[i] == bf16_rne_oracle(sum));
                nan_lanes += (a[i] == 0x7FC0u);
            }
            if (tp >= 2 && lo == 0) {
                assert(a[0] == 0x7FC0u);                                   // Inf + -Inf
                assert(a[1] == 0x8000u);                                   // all -0 -> -0
            }
            if (tp == 4 && lo == 0) assert(a[2] == 0x0000u);               // (-0 + +0) + (-0 + -0) = +0
        }
        // Partitioned slices (the 2-barrier path) reproduce the full reduce exactly.
        std::vector<uint16_t> full(N), parts(N);
        b70::tp_reduce_bf16_slice(full.data(), srcs, tp, 0, N);
        for (int r = 0; r < tp; ++r) {
            size_t plo = 0, phi = 0;
            b70::tp_partition_range_64(N, r, tp, plo, phi);
            b70::tp_reduce_bf16_slice(parts.data(), srcs, tp, plo, phi);
        }
        assert(full == parts);
    }
    assert(nan_lanes > 0);

    // 3. Wire accuracy on ordinary data: the BF16 sum of BF16 partials stays within 2^-7 relative of the exact sum.
    {
        std::vector<float> xs[4];
        std::vector<uint16_t> bp[4];
        const size_t M = 4096;
        for (int r = 0; r < 4; ++r) {
            xs[r].resize(M);
            bp[r].resize(M);
            for (size_t i = 0; i < M; ++i) {
                xs[r][i] = 0.5f + static_cast<float>(rng() % 1000u) / 1000.0f;   // same sign: well conditioned
                bp[r][i] = b70::tp_f32_to_bf16_rne(xs[r][i]);
            }
        }
        const uint16_t* bs[4] = {bp[0].data(), bp[1].data(), bp[2].data(), bp[3].data()};
        std::vector<uint16_t> out(M);
        b70::tp_reduce_bf16_slice(out.data(), bs, 4, 0, M);
        for (size_t i = 0; i < M; ++i) {
            const double exact = static_cast<double>(xs[0][i]) + xs[1][i] + xs[2][i] + xs[3][i];
            assert(std::fabs(b70::tp_bf16_to_f32(out[i]) - exact) <= exact * (1.0 / 128.0));
        }
    }

    // 4. Mode resolution: auto = f32 in lossless, bf16 in balanced/speed; explicit bf16 never with lossless.
    using b70::DecodeWire;
    using b70::QualityMode;
    DecodeWire w = DecodeWire::F32;
    assert(b70::parse_decode_wire("auto", w) && w == DecodeWire::Auto);
    assert(b70::parse_decode_wire("bf16", w) && w == DecodeWire::BF16);
    assert(b70::parse_decode_wire("fp32", w) && w == DecodeWire::F32);
    assert(b70::parse_decode_wire("2", w) && w == DecodeWire::Auto);
    assert(b70::parse_decode_wire("1", w) && w == DecodeWire::BF16);
    assert(b70::parse_decode_wire("0", w) && w == DecodeWire::F32);
    assert(!b70::parse_decode_wire("fp8", w) && w == DecodeWire::F32 && !b70::parse_decode_wire(nullptr, w));
    assert(!b70::decode_wire_is_bf16(DecodeWire::Auto, QualityMode::Lossless));
    assert(b70::decode_wire_is_bf16(DecodeWire::Auto, QualityMode::Balanced));
    assert(b70::decode_wire_is_bf16(DecodeWire::Auto, QualityMode::Speed));
    assert(!b70::decode_wire_is_bf16(DecodeWire::F32, QualityMode::Speed));
    assert(!b70::decode_wire_is_bf16(DecodeWire::BF16, QualityMode::Lossless));
    assert(!b70::decode_wire_allowed(DecodeWire::BF16, QualityMode::Lossless));
    assert(b70::decode_wire_allowed(DecodeWire::BF16, QualityMode::Balanced));
    assert(b70::decode_wire_allowed(DecodeWire::Auto, QualityMode::Lossless));
    assert(b70::decode_wire_allowed(DecodeWire::F32, QualityMode::Lossless));
    assert(std::string(b70::decode_wire_name(DecodeWire::BF16)) == "bf16");

    std::printf("[PASS] Wave-8G BF16 decode wire (RNE vs oracle on 200k random + edge bits, scalar == %s, tp=1..4, "
                "NaN/Inf/-0/subnormal/ties, partition parity, mode rules)\n",
                has_avx512 ? "AVX-512F" : "scalar (no AVX-512F on this CPU)");
}

static void test_wave8e_quality_mode_and_spec_accept() {
    // 1. Mode parsing and names.
    {
        b70::QualityMode m = b70::QualityMode::Speed;
        assert(b70::parse_quality_mode("lossless", m) && m == b70::QualityMode::Lossless);
        assert(b70::parse_quality_mode("balanced", m) && m == b70::QualityMode::Balanced);
        assert(b70::parse_quality_mode("speed", m) && m == b70::QualityMode::Speed);
        assert(b70::parse_quality_mode("0", m) && m == b70::QualityMode::Lossless);
        assert(b70::parse_quality_mode("2", m) && m == b70::QualityMode::Speed);
        m = b70::QualityMode::Balanced;
        assert(!b70::parse_quality_mode("fast", m) && m == b70::QualityMode::Balanced);
        assert(!b70::parse_quality_mode(nullptr, m) && !b70::parse_quality_mode("", m));
        assert(std::strcmp(b70::quality_mode_name(b70::QualityMode::Lossless), "lossless") == 0);
        assert(std::strcmp(b70::quality_mode_name(b70::QualityMode::Balanced), "balanced") == 0);
        assert(std::strcmp(b70::quality_mode_name(b70::QualityMode::Speed), "speed") == 0);
    }
    // 2. Runtime B70_ESIMD_HC_UP toggle: lossless keeps the env default, balanced/speed switch it on
    //    unless the environment pins it.
    {
        const bool env_def = b70::esimd_hc_up_env_default();
        assert(b70::esimd_hc_up_enabled() == env_def);
        assert(b70::esimd_hc_up_for_mode(b70::QualityMode::Lossless) == env_def);
        if (!b70::esimd_hc_up_env_explicit()) {
            assert(b70::esimd_hc_up_for_mode(b70::QualityMode::Balanced));
            assert(b70::esimd_hc_up_for_mode(b70::QualityMode::Speed));
        }
        b70::set_esimd_hc_up_enabled(!env_def);
        assert(b70::esimd_hc_up_enabled() == !env_def);
        b70::set_esimd_hc_up_enabled(env_def);
        assert(b70::esimd_hc_up_enabled() == env_def);
    }
    // 3. spec_accept with delta == 0 equals the pre-Wave-8E greedy loop on random cases (emit == pred).
    {
        auto legacy = [](const int32_t* ver, const int32_t* pred, int nd, int max_new, auto&& is_stop) {
            int k = 1;
            for (int j = 0; j < nd; ++j) {
                if (is_stop(pred[j]) || k >= max_new) break;
                if (pred[j] != ver[j + 1]) break;
                ++k;
            }
            return k;
        };
        std::mt19937 rng(8);
        std::uniform_int_distribution<int> tok(0, 5);
        auto is_stop = [](int32_t t) { return t == 5; };
        for (int it = 0; it < 20000; ++it) {
            const int nd = static_cast<int>(rng() % 8);
            const int max_new = 1 + static_cast<int>(rng() % 9);
            int32_t ver[8]{}, pred[8]{}, emit[8]{};
            float bv[8]{}, dv[8]{};
            for (int j = 0; j <= nd; ++j) { ver[j] = tok(rng); pred[j] = tok(rng); bv[j] = 1.0f; dv[j] = 1.0f; }
            const int k_ref = legacy(ver, pred, nd, max_new, is_stop);
            int relaxed = -1;
            // delta == 0 (with or without value arrays) and null arrays with delta > 0 are all exact greedy.
            assert(b70::spec_accept(ver, pred, nd, max_new, 0.0f, bv, dv, is_stop, emit, &relaxed) == k_ref);
            assert(relaxed == 0);
            for (int j = 0; j < k_ref; ++j) assert(emit[j] == pred[j]);
            assert(b70::spec_accept(ver, pred, nd, max_new, 0.5f, nullptr, nullptr, is_stop, emit) == k_ref);
            for (int j = 0; j < k_ref; ++j) assert(emit[j] == pred[j]);
        }
    }
    // 4. Relaxed rule: accepts a draft within delta, emits the DRAFT (committed state) then the exact argmax
    //    bonus; never relaxes a stop draft, never passes a target stop, honours max_new.
    {
        auto is_stop = [](int32_t t) { return t == 99; };
        const int32_t ver[5]  = {7, 10, 11, 12, 13};
        const int32_t pred[5] = {10, 21, 22, 23, 24};    // row 0 exact, rows 1.. disagree
        const float best[5]   = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
        const float drf[5]    = {5.0f, 3.8f, 2.5f, 0.0f, 0.0f};  // row 1 within 0.35, row 2 1.0 below
        int32_t emit[5]{};
        int relaxed = 0;
        int k = b70::spec_accept(ver, pred, 4, 16, 0.35f, best, drf, is_stop, emit, &relaxed);
        assert(k == 3 && relaxed == 1);
        assert(emit[0] == 10 && emit[1] == 11 && emit[2] == 22);  // exact, relaxed draft, bonus = pred[2]
        k = b70::spec_accept(ver, pred, 4, 16, 1.0f, best, drf, is_stop, emit, &relaxed);
        assert(k == 4 && relaxed == 2 && emit[2] == 12 && emit[3] == 23);
        k = b70::spec_accept(ver, pred, 4, 3, 1.0f, best, drf, is_stop, emit, &relaxed);  // max_new caps k
        assert(k == 3 && emit[2] == 22);
        const int32_t ver_stop[3]  = {7, 99, 11};
        const int32_t pred_stop[3] = {98, 1, 2};
        const float b3[3] = {1.0f, 1.0f, 1.0f}, d3[3] = {1.0f, 1.0f, 1.0f};
        k = b70::spec_accept(ver_stop, pred_stop, 2, 16, 3.0f, b3, d3, is_stop, emit, &relaxed);
        assert(k == 1 && emit[0] == 98 && relaxed == 0);           // a stop draft is never relaxed in
        const int32_t pred_tstop[3] = {99, 1, 2};
        k = b70::spec_accept(ver_stop, pred_tstop, 2, 16, 3.0f, b3, d3, is_stop, emit, &relaxed);
        assert(k == 1 && emit[0] == 99);                           // target stop ends the step exactly
        const float nan_d[3] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        const int32_t ver_n[3] = {7, 3, 4}, pred_n[3] = {8, 1, 2};
        k = b70::spec_accept(ver_n, pred_n, 2, 16, 3.0f, b3, nan_d, is_stop, emit, &relaxed);
        assert(k == 1 && emit[0] == 8);                            // NaN draft logit never accepts
    }
    // 5. Q8_0 index math: launch_kv_write_q8 (flat block b of a row) == fused QSA Q8 prep (kv head, block in
    //    head; lane l holds element l + 16p, block b = v[2b], v[2b+1]) == Q8 FA stager (t * kv_blks + kvh * 8 + d / 32).
    {
        for (int n_kv = 1; n_kv <= 4; ++n_kv) {
            const int kv_dim = n_kv * 256, n_blks = kv_dim / 32;
            for (int t = 0; t < 5; ++t) {
                for (int c = 0; c < kv_dim; c += 7) {
                    const int kvh = c / 256, d = c % 256;
                    const size_t ref_q = static_cast<size_t>(t) * kv_dim + c;
                    const size_t ref_s = static_cast<size_t>(t) * n_blks + c / 32;
                    const size_t fused_head = static_cast<size_t>(t) * n_kv + kvh;
                    const int lane = d % 16, p = d / 16, b = p / 2;
                    const size_t fused_q = fused_head * 256 + 32 * b + ((p & 1) ? 16 + lane : lane);
                    const size_t fused_s = fused_head * 8 + b;
                    const size_t fa_s = static_cast<size_t>(t) * (kv_dim >> 5) + static_cast<size_t>(kvh) * 8 + (d >> 5);
                    assert(fused_q == ref_q && fused_s == ref_s && fa_s == ref_s);
                }
            }
        }
        // Lane-layout quantisation equals the flat quant32 of launch_kv_write_q8 on random heads.
        std::mt19937 rng(80);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int it = 0; it < 200; ++it) {
            float x[256];
            for (float& v : x) v = nd(rng);
            if (it == 0) for (int i = 32; i < 64; ++i) x[i] = 0.0f;   // all-zero block -> scale 0, q 0
            int8_t ref[256], fused[256];
            float ref_d[8], fused_d[8];
            for (int b = 0; b < 8; ++b) {                              // launch_kv_write_q8's quant32
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) { const float a = std::fabs(x[32 * b + i]); if (a > amax) amax = a; }
                const float dd = amax / 127.0f, inv = (dd > 0.0f) ? (1.0f / dd) : 0.0f;
                ref_d[b] = dd;
                for (int i = 0; i < 32; ++i) {
                    int qv = static_cast<int>(std::round(x[32 * b + i] * inv));
                    qv = std::min(127, std::max(-127, qv));
                    ref[32 * b + i] = static_cast<int8_t>(qv);
                }
            }
            for (int b = 0; b < 8; ++b) {                              // QsaPrepQkvQ8Kernel::quant_block32 per lane
                float amax = 0.0f;
                for (int lane = 0; lane < 16; ++lane) {
                    const float a0 = std::fabs(x[lane + 16 * (2 * b)]), a1 = std::fabs(x[lane + 16 * (2 * b + 1)]);
                    amax = std::max(amax, (a1 > a0) ? a1 : a0);
                }
                const float dd = amax / 127.0f, inv = (dd > 0.0f) ? (1.0f / dd) : 0.0f;
                fused_d[b] = dd;
                for (int lane = 0; lane < 16; ++lane) {
                    int q0 = static_cast<int>(std::round(x[lane + 16 * (2 * b)] * inv));
                    int q1 = static_cast<int>(std::round(x[lane + 16 * (2 * b + 1)] * inv));
                    fused[32 * b + lane]      = static_cast<int8_t>(std::min(127, std::max(-127, q0)));
                    fused[32 * b + 16 + lane] = static_cast<int8_t>(std::min(127, std::max(-127, q1)));
                }
            }
            assert(std::memcmp(ref, fused, sizeof(ref)) == 0 && std::memcmp(ref_d, fused_d, sizeof(ref_d)) == 0);
        }
    }
    std::printf("[PASS] Wave-8E quality modes (parse, hc_up toggle), spec_accept exact == greedy (20000 cases) + relaxed rules, Q8_0 index/lane-layout math\n");
}

// Wave-8H: B70_DF2_SHORTLIST (env parsing, plan, tail alignment), prefix+tail id mapping, the out-of-shortlist
// widening state machine, the planar Q8_0_P row view that reads the target head in place, and the zero-VRAM logits
// layout + two-segment top-16 read of TopKStage1K for both head layouts.
static void test_wave8h_df2_shortlist() {
    namespace q = b70::qdf2;
    auto throws = [](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };

    // 1. Env parsing (fail closed on garbage).
    assert(q::parse_df2_shortlist_env(nullptr) == -1 && q::parse_df2_shortlist_env("") == -1);
    assert(q::parse_df2_shortlist_env("auto") == -1 && q::parse_df2_shortlist_env("-1") == -1);
    assert(q::parse_df2_shortlist_env("0") == 0 && q::parse_df2_shortlist_env("off") == 0);
    assert(q::parse_df2_shortlist_env("65536") == 65536 && q::parse_df2_shortlist_env("98304") == 98304);
    for (const char* bad : {"abc", "12a", "-5", " 4096", "4096 ", "1e5", "9999999999"})
        assert(throws([&] { (void)q::parse_df2_shortlist_env(bad); }));

    // 2. Plans. Default on the Qwen4 vocab: [0, 98304) U [248000, 248320) = 98,624 rows (39.7 %).
    const int V = q::VOCAB;
    const q::Df2Shortlist d = q::plan_df2_shortlist(-1, V);
    assert(d.on() && d.prefix_n == 98304 && d.tail_start == 248000 && d.tail_n == 320 && d.rows() == 98624);
    assert(d.prefix_n % 64 == 0 && d.tail_start % 32 == 0 && d.tail_n % 64 == 0);
    assert(d.tail_start <= 248044 && q::MASK_ID < d.tail_start + d.tail_n);   // every added token + <|MASK|>
    assert(std::fabs(static_cast<double>(d.rows()) / V - 0.397) < 0.001);
    assert(!q::plan_df2_shortlist(0, V).on() && q::plan_df2_shortlist(0, V).rows() == 0);
    assert(!q::plan_df2_shortlist(-1, 0).on());
    assert(q::plan_df2_shortlist(65536, V).prefix_n == 65536 && q::plan_df2_shortlist(1024, V).prefix_n == 1024);
    assert(q::plan_df2_shortlist(100000, V).prefix_n == 99968);              // rounded down to 64
    assert(q::plan_df2_shortlist(247999, V).prefix_n == 247936);
    assert(throws([&] { (void)q::plan_df2_shortlist(1023, V); }));
    assert(throws([&] { (void)q::plan_df2_shortlist(248000, V); }));
    assert(throws([&] { (void)q::plan_df2_shortlist(-2, V); }));
    assert(!q::plan_df2_shortlist(-1, 98304).on());                          // auto: nothing to save
    {
        const q::Df2Shortlist s = q::plan_df2_shortlist(-1, 151936);
        assert(s.on() && s.tail_start == 151936 && s.tail_n == 0 && s.rows() == 98304);
        const q::Df2Shortlist o = q::plan_df2_shortlist(-1, 248100);
        assert(o.tail_start == 248000 && o.tail_n == 100);
        const q::Df2Shortlist m = q::plan_df2_shortlist(-1, q::MASK_ID + 1);   // smallest vocab the drafter accepts
        assert(m.tail_start == 248000 && m.tail_n == 78);
    }

    // 3. Out-of-shortlist test and the column -> id map (a bijection onto the in-shortlist ids).
    for (int t : {0, 1, 98303, 248000, 248044, 248077, 248319}) assert(!q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start));
    for (int t : {98304, 120000, 151643, 247999}) assert(q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start));
    for (int t : {0, 98304, 200000, 248319}) assert(!q::df2_token_outside_shortlist(t, 0, 0));   // off
    {
        int inside = 0;
        for (int t = 0; t < V; ++t) inside += q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start) ? 0 : 1;
        assert(inside == d.rows());
        int32_t prev = -1;
        for (int c = 0; c < d.rows(); ++c) {
            const int32_t id = d.id_of(c);
            assert(id > prev && id < V && !q::df2_token_outside_shortlist(id, d.prefix_n, d.tail_start));
            prev = id;
        }
        assert(d.id_of(0) == 0 && d.id_of(d.prefix_n - 1) == 98303 && d.id_of(d.prefix_n) == 248000 &&
               d.id_of(d.rows() - 1) == V - 1);
    }

    // 4. Widening (Qwen4Graph::df2_shortlist_scan / df2_shortlist_note): sticky per request until reset().
    {
        struct Req {
            bool widened = false;
            size_t scanned = 0;
        } rq;
        std::vector<int32_t> hist = {1, 2, 3, 248044, 500};        // prompt incl. a control token
        auto step = [&](int32_t anchor) {
            if (!rq.widened) rq.widened = q::df2_shortlist_scan_step(d, hist.data(), hist.size(), anchor, rq.scanned);
            return rq.widened;
        };
        assert(!step(77) && rq.scanned == hist.size());
        hist.insert(hist.end(), {77, 88});                          // a verify step commits anchor + 1 draft
        assert(!step(99) && rq.scanned == 7);
        const int32_t emit_ok[] = {99, 248046};
        assert(!q::df2_shortlist_any_outside(d, emit_ok, 2));
        const int32_t emit_cjk[] = {101, 151000};                    // an emitted CJK token widens
        rq.widened = rq.widened || q::df2_shortlist_any_outside(d, emit_cjk, 2);
        assert(rq.widened && step(5));                               // stays wide
        rq = Req{};                                                  // reset(): next request narrows again
        hist.assign({7, 8});
        assert(!step(9));
        // A CJK token in the prompt (prefill) widens on the first draft step.
        std::vector<int32_t> cjk_prompt = {1, 2, 3, 120000, 5};
        size_t sc = 0;
        assert(q::df2_shortlist_scan_step(d, cjk_prompt.data(), cjk_prompt.size(), 7, sc) && sc == cjk_prompt.size());
        sc = 0;                                                      // the anchor alone (not yet in the history)
        assert(q::df2_shortlist_scan_step(d, hist.data(), hist.size(), 200000, sc));
        sc = 4;                                                      // rows already checked are not re-read
        assert(!q::df2_shortlist_scan_step(d, cjk_prompt.data(), cjk_prompt.size(), 7, sc));
        sc = 100;                                                    // a shorter history clamps the cursor
        assert(!q::df2_shortlist_scan_step(d, hist.data(), 1, 7, sc) && sc == 1);
        sc = 0;                                                      // shortlist off never widens
        assert(!q::df2_shortlist_scan_step(q::Df2Shortlist{}, cjk_prompt.data(), cjk_prompt.size(), 200000, sc));
        sc = 0;
        assert(!q::df2_shortlist_scan_step(d, nullptr, 0, 5, sc) && sc == 0);
    }

    // 5. Planar Q8_0_P row view: the stock GemvQ8P*EsimdKernel addressing (qs = Wb + row*K, scales = Wb + Nk*K +
    //    row*(K/32)*2, Y[m*Nk + row]) through the view reproduces every row of the full matrix bit for bit and
    //    never reads outside the buffer.
    assert(q::q8p_row_view_n(V, q::E, 0) == V && q::q8p_row_view_n(V, q::E, 248000) == 15820);
    assert(q::q8p_row_view_n(V, q::E, 248008) == -1 && q::q8p_row_view_n(V, 48, 0) == -1 && q::q8p_row_view_n(V, q::E, V) == -1);
    {
        const int N = 4160, K = 256, nb = K / 32;
        std::vector<uint8_t> W(static_cast<size_t>(N) * K + static_cast<size_t>(N) * nb * 2);
        std::mt19937 rng(8);
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) W[i] = static_cast<uint8_t>(rng());
        for (size_t i = 0; i < static_cast<size_t>(N) * nb; ++i) {
            const uint16_t h = q::f32_to_f16_bits(0.001f * static_cast<float>(1 + (rng() % 1000)));
            std::memcpy(W.data() + static_cast<size_t>(N) * K + i * 2, &h, 2);
        }
        std::vector<float> x(K);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.0f;
        auto kernel_row = [&](const uint8_t* Wb, int Nk, int row) {
            const uint8_t* qr = Wb + static_cast<size_t>(row) * K;
            const uint8_t* dr = Wb + static_cast<size_t>(Nk) * K + static_cast<size_t>(row) * nb * 2;
            assert(qr >= W.data() && qr + K <= W.data() + W.size() && dr >= W.data() && dr + nb * 2 <= W.data() + W.size());
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                uint16_t hb = 0;
                std::memcpy(&hb, dr + b * 2, 2);
                const float dsc = q::f16_to_f32(hb);
                for (int i = 0; i < 32; ++i) acc += static_cast<float>(static_cast<int8_t>(qr[b * 32 + i])) * dsc * x[static_cast<size_t>(b * 32 + i)];
            }
            return acc;
        };
        for (const int r0 : {0, 16, 1024, 4000}) {
            const int cnt = (r0 == 0) ? 2048 : 160;
            const int nv = q::q8p_row_view_n(N, K, r0);
            assert(nv == N - r0 + r0 / 16 && nv >= cnt && r0 + cnt <= N);
            for (int i = 0; i < cnt; ++i) {
                const float via_view = kernel_row(W.data() + static_cast<size_t>(r0) * K, nv, i);
                const float full = kernel_row(W.data(), N, r0 + i);
                assert(std::bit_cast<uint32_t>(via_view) == std::bit_cast<uint32_t>(full));
            }
        }
    }

    // 6. Zero-VRAM logits layout in the drafter's [MAX_DRAFT][vocab] buffer + the TopKStage1K two-segment read.
    //    Only what the GEMVs write is filled (NaN elsewhere; a cell written twice = overlap); every shortlist column
    //    read through the kernel's mapping must hit a written cell and the per-row top-16 must equal a reference
    //    top-16 over the in-shortlist ids of the full logits row.
    {
        const int N = V, K = q::E;
        auto logit = [](int m, int id) {
            if (m == 0 && id == 150000) return 1000.0f;      // best of the full row, but outside the shortlist
            if (m == 1 && id == 248046) return 999.0f;       // tail row must reach the top-16
            uint32_t h = static_cast<uint32_t>(id) * 2654435761u ^ static_cast<uint32_t>(m + 1) * 40503u;
            h ^= h >> 13;
            h *= 0x5bd1e995u;
            h ^= h >> 15;
            return static_cast<float>(h % 50000u) * 1e-2f;   // plenty of exact ties -> id order decides
        };
        auto top16 = [](std::vector<q::Cand>& v) {
            std::partial_sort(v.begin(), v.begin() + q::TOPK, v.end(), q::cand_better);
            v.resize(q::TOPK);
        };
        std::vector<float> buf(static_cast<size_t>(q::MAX_DRAFT) * static_cast<size_t>(N));
        std::vector<q::Cand> got, ref;
        for (const bool planar : {false, true}) {
            for (int n = 1; n <= q::MAX_DRAFT; ++n) {
                q::Df2ShortlistLayout lay{};
                assert(q::df2_shortlist_layout(d, N, K, planar, n, lay));
                assert(planar ? (lay.pre_ld == N && lay.tail_ld == 15820 && lay.tail_off == 98304)
                              : (lay.pre_ld == d.prefix_n && lay.tail_ld == d.tail_n &&
                                 lay.tail_off == static_cast<size_t>(n) * d.prefix_n));
                std::fill(buf.begin(), buf.end(), std::numeric_limits<float>::quiet_NaN());
                for (int m = 0; m < n; ++m) {
                    for (int c = 0; c < d.prefix_n; ++c) {
                        const size_t o = lay.pre_off + static_cast<size_t>(m) * lay.pre_ld + static_cast<size_t>(c);
                        assert(o < buf.size() && std::isnan(buf[o]));
                        buf[o] = logit(m, c);
                    }
                    for (int i = 0; i < d.tail_n; ++i) {
                        const size_t o = lay.tail_off + static_cast<size_t>(m) * lay.tail_ld + static_cast<size_t>(i);
                        assert(o < buf.size() && std::isnan(buf[o]));
                        buf[o] = logit(m, d.tail_start + i);
                    }
                }
                for (int m = 0; m < n; ++m) {
                    const float* row = buf.data() + lay.pre_off + static_cast<size_t>(m) * lay.pre_ld;
                    const float* row2 = buf.data() + lay.tail_off + static_cast<size_t>(m) * lay.tail_ld;
                    got.clear();
                    for (int c = 0; c < d.rows(); ++c) {   // TopKStage1K: n1 = prefix_n, id2 = tail_start
                        const float v = (c < d.prefix_n) ? row[c] : row2[c - d.prefix_n];
                        const int32_t id = (c < d.prefix_n) ? c : (d.tail_start + (c - d.prefix_n));
                        assert(!std::isnan(v) && id == d.id_of(c));
                        got.push_back(q::make_cand(v, id));
                    }
                    ref.clear();
                    for (int t = 0; t < V; ++t)
                        if (!q::df2_token_outside_shortlist(t, d.prefix_n, d.tail_start)) ref.push_back(q::make_cand(logit(m, t), t));
                    top16(got);
                    top16(ref);
                    for (int k = 0; k < q::TOPK; ++k)
                        assert(got[static_cast<size_t>(k)].id == ref[static_cast<size_t>(k)].id &&
                               std::bit_cast<uint32_t>(got[static_cast<size_t>(k)].val) ==
                                   std::bit_cast<uint32_t>(ref[static_cast<size_t>(k)].val));
                    for (const auto& cnd : got) assert(!q::df2_token_outside_shortlist(cnd.id, d.prefix_n, d.tail_start));
                    if (m == 1) assert(got[0].id == 248046);
                    if (m == 0) assert(got[0].id != 150000 && q::df2_token_outside_shortlist(150000, d.prefix_n, d.tail_start));
                }
            }
        }
        q::Df2ShortlistLayout lay{};
        assert(!q::df2_shortlist_layout(d, N, K, true, 0, lay) && !q::df2_shortlist_layout(d, N, K, true, 8, lay));
        assert(!q::df2_shortlist_layout(q::Df2Shortlist{}, N, K, false, 1, lay));
        assert(!q::df2_shortlist_layout(d, N - 1, K, false, 7, lay));                 // plan made for another vocab
        const q::Df2Shortlist big = q::plan_df2_shortlist(200000, V);
        assert(q::df2_shortlist_layout(big, N, K, false, 7, lay) && !q::df2_shortlist_layout(big, N, K, true, 7, lay));
        const q::Df2Shortlist odd = q::plan_df2_shortlist(-1, 248100);               // tail 100: no whole 32-row groups
        assert(q::df2_shortlist_layout(odd, 248100, K, false, 7, lay) && !q::df2_shortlist_layout(odd, 248100, K, true, 7, lay));
        // Largest planar prefix on Qwen4: align16(prefix) + 6 * 15820 + 320 <= 248320 -> prefix <= 153080.
        assert(q::df2_shortlist_layout(q::plan_df2_shortlist(153024, V), N, K, true, 7, lay));
        assert(!q::df2_shortlist_layout(q::plan_df2_shortlist(153088, V), N, K, true, 7, lay));
    }
    std::printf("[PASS] Wave-8H DFlash-2 draft shortlist: B70_DF2_SHORTLIST parse/plan (98304+320 = 39.7 %%), tail alignment, "
                "id bijection, sticky widening, planar Q8_0_P row view bit-exact, zero-VRAM layouts (row-major + planar, "
                "n = 1..7) + two-segment top-16 == reference\n");
}

// Wave-8I DDTree: tree builder, GDN save/restore slots, packed plans, path compaction, tree acceptance (vs
// spec_accept and vs a serial MTP = 0 oracle), PLE tree rows, MTP-shortlist membership widening, env parsing.
namespace wave8i {
namespace q = b70::qdf2;

// Every DFS pre-order tree of n nodes (parent[i] is an ancestor-or-self of node i - 1): Catalan(n - 1) trees.
static void enum_trees(int n, std::vector<std::vector<int8_t>>& out) {
    std::vector<int8_t> par(static_cast<size_t>(n), -1);
    std::vector<uint32_t> anc(static_cast<size_t>(n), 0u);
    anc[0] = 1u;
    auto rec = [&](auto&& self, int i) -> void {
        if (i == n) {
            out.push_back(par);
            return;
        }
        for (int p = 0; p < i; ++p) {
            if (((anc[static_cast<size_t>(i - 1)] >> p) & 1u) == 0u) continue;
            par[static_cast<size_t>(i)] = static_cast<int8_t>(p);
            anc[static_cast<size_t>(i)] = anc[static_cast<size_t>(p)] | (1u << i);
            self(self, i + 1);
        }
    };
    if (n == 1) {
        out.push_back(par);
        return;
    }
    rec(rec, 1);
}

static q::DdTreeMeta meta_of(const std::vector<int8_t>& par) {
    q::DdTreeMeta m{};
    for (size_t i = 0; i < par.size(); ++i) m.parent[i] = par[i];
    q::finalize_ddtree_meta(m, static_cast<int>(par.size()));
    return m;
}

static int depth_walk(const q::DdTreeMeta& m, int i) {
    int d = 0;
    while (m.parent[i] >= 0) {
        i = m.parent[i];
        ++d;
    }
    return d;
}

static int ancestor_at_depth_walk(const q::DdTreeMeta& m, int i, int j) {
    const int d = depth_walk(m, i);
    if (j > d) return -1;
    for (int s = d; s > j; --s) i = m.parent[i];
    return i;
}

// Non-commutative stand-in for one GDN step (the state after node i is f(state(parent(i)), i)).
static uint64_t gdn_f(uint64_t s, int node) {
    return (s * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(node + 1) * 0xC2B2AE3D27D4EB4Full) ^ (s >> 29);
}

static void test_meta_slots_plans_paths() {
    auto throws_logic = [](auto&& fn) {
        try { fn(); } catch (const std::logic_error&) { return true; }
        return false;
    };
    // 1. Chain meta.
    {
        q::DdTreeMeta m{};
        q::set_chain_meta(m, 8);
        assert(!m.is_tree && q::ddtree_first_leaf(m, 8) == 7);
        for (int i = 0; i < 8; ++i) {
            assert(m.depth[i] == i && m.anc_mask[i] == ((1u << (i + 1)) - 1u));
            assert(m.gdn_save_slot[i] == -1 && m.gdn_restore_slot[i] == -1);
        }
        q::set_chain_meta(m, 3);
        assert(m.parent[3] == -1 && m.anc_mask[7] == 0u && q::ddtree_first_leaf(m, 3) == 2);
    }
    // 2. A worked tree: 0 -> {1 -> {2, 3}, 4 -> {5, 6}, 7}.
    {
        const q::DdTreeMeta m = meta_of({-1, 0, 1, 1, 0, 4, 4, 0});
        const int8_t depth[8] = {0, 1, 2, 2, 1, 2, 2, 1};
        const int8_t save[8] = {0, 1, -1, -1, 1, -1, -1, -1};
        const int8_t rest[8] = {-1, -1, -1, 1, 0, -1, 1, 0};
        assert(m.is_tree && q::ddtree_first_leaf(m, 8) == 2);
        for (int i = 0; i < 8; ++i)
            assert(m.depth[i] == depth[i] && m.gdn_save_slot[i] == save[i] && m.gdn_restore_slot[i] == rest[i]);
        assert(m.anc_mask[6] == ((1u << 0) | (1u << 4) | (1u << 6)) && m.anc_mask[3] == 0b1011u);
    }
    // 3. Broken trees fail closed.
    assert(throws_logic([] { (void)meta_of({0, 0}); }));
    assert(throws_logic([] { (void)meta_of({-1, 1}); }));
    assert(throws_logic([] { (void)meta_of({-1, 0, 0, 1}); }));         // node 3 under 1 after leaving 1's subtree
    assert(throws_logic([] { (void)meta_of({-1, 0, 1, 2, 0, 4, 5, 2}); }));
    {
        bool threw = false;
        try { q::DdTreeMeta m{}; q::finalize_ddtree_meta(m, 9); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }

    // 4. All 626 trees of 1..8 nodes: invariants, GDN slot simulation along every root-to-node path, packed plan,
    //    key-slot map, accepted-path packing and in-place compaction.
    int n_trees = 0;
    int max_live = 0;
    for (int n = 1; n <= 8; ++n) {
        std::vector<std::vector<int8_t>> trees;
        enum_trees(n, trees);
        static const int catalan[8] = {1, 1, 2, 5, 14, 42, 132, 429};
        assert(static_cast<int>(trees.size()) == catalan[n - 1]);
        for (const auto& par : trees) {
            ++n_trees;
            const q::DdTreeMeta m = meta_of(par);
            bool branching = false;
            for (int i = 1; i < n; ++i) branching |= (par[static_cast<size_t>(i)] != i - 1);
            assert(m.is_tree == branching);
            for (int i = 0; i < n; ++i) {
                assert(m.depth[i] == depth_walk(m, i));
                uint32_t a = 0u;
                for (int j = i; j >= 0; j = m.parent[j]) a |= 1u << j;
                assert(m.anc_mask[i] == a);
            }
            // GDN: kernel-order simulation (registers + 4 slots) vs. the direct per-node recurrence.
            const uint64_t S0 = 0x1234567ull + static_cast<uint64_t>(n_trees);
            uint64_t direct[8];
            for (int i = 0; i < n; ++i) direct[i] = gdn_f(i == 0 ? S0 : direct[m.parent[i]], i);
            uint64_t regs = S0;
            uint64_t slots[q::kDdTreeGdnSlots];
            bool slot_valid[q::kDdTreeGdnSlots] = {};
            int live = 0;
            for (int i = 0; i < n; ++i) {
                if (m.gdn_restore_slot[i] >= 0) {
                    assert(m.parent[i] != i - 1 && slot_valid[m.gdn_restore_slot[i]]);
                    regs = slots[m.gdn_restore_slot[i]];
                    // The last child of p frees p's slot (it may be reused by this node's own save below).
                    bool later = false;
                    for (int c = i + 1; c < n; ++c) later |= (m.parent[c] == m.parent[i]);
                    if (!later) {
                        slot_valid[m.gdn_restore_slot[i]] = false;
                        --live;
                    }
                } else {
                    assert(i == 0 || m.parent[i] == i - 1);
                }
                regs = gdn_f(regs, i);
                assert(regs == direct[i]);
                if (m.gdn_save_slot[i] >= 0) {
                    assert(!slot_valid[m.gdn_save_slot[i]]);   // never overwrites a live slot
                    slots[m.gdn_save_slot[i]] = regs;
                    slot_valid[m.gdn_save_slot[i]] = true;
                    ++live;
                    max_live = std::max(max_live, live);
                }
            }
            assert(live == 0);
            // DC-GDN flip rule: the first leaf's state is the chain 0 .. L.
            const int L = q::ddtree_first_leaf(m, n);
            for (int i = 1; i <= L; ++i) assert(m.parent[i] == i - 1);
            assert(L == n - 1 || m.parent[L + 1] != L);
            // Packed plan round trip + key slots.
            const b70::DdTreePlan t = b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot,
                                                       m.gdn_restore_slot, n, L);
            assert(t.n == n && t.final_row == L);
            const int pos0 = 37;
            for (int r = 0; r < n; ++r) {
                assert(b70::ddt_parent(t, r) == m.parent[r] && b70::ddt_depth(t, r) == m.depth[r]);
                assert(b70::ddt_save(t, r) == m.gdn_save_slot[r] && b70::ddt_restore(t, r) == m.gdn_restore_slot[r]);
                assert(b70::ddt_anc(t, r) == m.anc_mask[r]);
                for (int j = 0; j <= m.depth[r]; ++j)
                    assert(b70::ddt_anc_at_depth(m.anc_mask[r], j) == ancestor_at_depth_walk(m, r, j));
                assert(b70::ddt_anc_at_depth(m.anc_mask[r], m.depth[r] + 1) == -1);
                for (int lt = 0; lt <= pos0 + m.depth[r]; ++lt) {
                    const int want = (lt < pos0) ? lt : pos0 + ancestor_at_depth_walk(m, r, lt - pos0);
                    assert(b70::ddt_key_slot(t, r, pos0, lt) == want);
                }
            }
            // Every root-to-node path: packing, identity, compaction (linear and ring) == reference gather.
            for (int leaf = 0; leaf < n; ++leaf) {
                int32_t path[8];
                const int k = m.depth[leaf] + 1;
                for (int j = 0; j < k; ++j) path[j] = ancestor_at_depth_walk(m, leaf, j);
                const uint32_t p4 = b70::ddtree_pack_path(path, k);
                bool ident = true;
                for (int j = 0; j < k; ++j) ident &= (path[j] == j);
                assert(b70::ddtree_path_identity(p4, k) == ident);
                for (int ring : {0, 11}) {
                    const size_t slot0 = (ring > 0) ? 7u : 3u;
                    const size_t row = 3;
                    const size_t n_slots = (ring > 0) ? static_cast<size_t>(ring) : slot0 + 8u;
                    std::vector<int> buf(n_slots * row), ref;
                    for (size_t e = 0; e < buf.size(); ++e) buf[e] = static_cast<int>(e * 7 + 1);
                    ref = buf;
                    auto at = [&](size_t s) { return (ring > 0) ? s % static_cast<size_t>(ring) : s; };
                    for (int j = 0; j < k; ++j)
                        for (size_t e = 0; e < row; ++e)
                            ref[at(slot0 + static_cast<size_t>(j)) * row + e] =
                                buf[at(slot0 + static_cast<size_t>(path[j])) * row + e];
                    b70::ddtree_compact_rows_ref(buf.data(), row, slot0, ring, p4, k);
                    assert(buf == ref);
                }
            }
        }
    }
    assert(n_trees == 626 && max_live <= 3);
    // Bad plans / paths.
    {
        auto throws_inv = [](auto&& fn) {
            try { fn(); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        q::DdTreeMeta m = meta_of({-1, 0, 0});
        assert(throws_inv([&] { (void)b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot, m.gdn_restore_slot, 3, 3); }));
        assert(throws_inv([&] { (void)b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot, m.gdn_restore_slot, 9, 1); }));
        m.anc_mask[2] = 1u;   // self bit missing
        assert(throws_inv([&] { (void)b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot, m.gdn_restore_slot, 3, 1); }));
        const int32_t p_bad0[2] = {1, 2}, p_dec[3] = {0, 2, 2}, p_low[2] = {0, 0}, p_ok[3] = {0, 2, 5};
        assert(throws_inv([&] { (void)b70::ddtree_pack_path(p_bad0, 2); }));
        assert(throws_inv([&] { (void)b70::ddtree_pack_path(p_dec, 3); }));
        assert(throws_inv([&] { (void)b70::ddtree_pack_path(p_low, 2); }));
        assert(b70::ddtree_pack_path(p_ok, 3) == 0x520u && !b70::ddtree_path_identity(0x520u, 3));
        assert(b70::ddtree_path_identity(0x210u, 3) && b70::ddtree_path_identity(0u, 1));
    }
}

// Lattice helpers: cand_ids[s][k], scores[s][pred_k][succ_k].
struct Lattice {
    std::vector<int32_t> ids = std::vector<int32_t>(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK, 0);
    std::vector<float> sc = std::vector<float>(static_cast<size_t>(q::MAX_DRAFT) * q::TOPK * q::TOPK, 0.0f);
    float& at(int s, int pk, int k) {
        return sc[(static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(pk)) * q::TOPK + static_cast<size_t>(k)];
    }
    float get(int s, int pk, int k) const {
        return sc[(static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(pk)) * q::TOPK + static_cast<size_t>(k)];
    }
};

static void check_tree_result(const q::WalkResult& w, const Lattice& L, const q::WalkParams& p) {
    const int n = 1 + w.n_out;
    const int budget = (p.tree_nodes > 0) ? p.tree_nodes : p.n_draft;
    assert(w.n_out >= 0 && w.n_out <= std::min(budget, q::MAX_DRAFT));
    q::DdTreeMeta re{};
    for (int i = 0; i < n; ++i) re.parent[i] = w.parent[i];
    q::finalize_ddtree_meta(re, n);   // a valid DFS pre-order tree
    assert(re.is_tree == w.is_tree);
    for (int i = 0; i < n; ++i) {
        assert(re.depth[i] == w.depth[i] && re.anc_mask[i] == w.anc_mask[i]);
        assert(re.gdn_save_slot[i] == w.gdn_save_slot[i] && re.gdn_restore_slot[i] == w.gdn_restore_slot[i]);
        assert(w.depth[i] <= p.n_draft);
    }
    for (int i = 1; i < n; ++i) {
        const int par = w.parent[i];
        const int d = w.depth[par];
        const int pk = (par == 0) ? 0 : w.chosen_k[par - 1];
        const int k = w.chosen_k[i - 1];
        assert(k >= 0 && k < q::TOPK);
        assert(w.draft[i - 1] == L.ids[static_cast<size_t>(d) * q::TOPK + static_cast<size_t>(k)]);
        assert(w.draft[i - 1] >= 0 && (p.vocab_limit <= 0 || w.draft[i - 1] < p.vocab_limit));
        assert(w.probs[i - 1] > 0.0f && w.probs[i - 1] <= 1.0f);
        // Siblings: distinct tokens, best first (score non-increasing, equal scores -> smaller slot first).
        for (int j = i + 1; j < n; ++j) {
            if (w.parent[j] != par) continue;
            assert(w.draft[j - 1] != w.draft[i - 1]);
            const float si = L.get(d, pk, k);
            const float sj = L.get(d, pk, w.chosen_k[j - 1]);
            assert(si > sj || (si == sj && k < w.chosen_k[j - 1]));
        }
    }
    // The first child of every expanded node is its best candidate (ties -> smaller slot).
    for (int u = 0; u + 1 < n; ++u) {
        if (w.parent[u + 1] != u) continue;
        const int d = w.depth[u];
        const int pk = (u == 0) ? 0 : w.chosen_k[u - 1];
        int best = -1;
        for (int k = 0; k < q::TOPK; ++k) {
            const int32_t id = L.ids[static_cast<size_t>(d) * q::TOPK + static_cast<size_t>(k)];
            if (id < 0 || (p.vocab_limit > 0 && id >= p.vocab_limit)) continue;
            if (best < 0 || L.get(d, pk, k) > L.get(d, pk, best)) best = k;
        }
        assert(w.chosen_k[u] == best);
    }
}

static void test_build_ddtree() {
    // 1. Peaked lattice: one dominant candidate per (row, predecessor) -> the best-first tree is the greedy chain.
    Lattice L;
    for (int s = 0; s < q::MAX_DRAFT; ++s)
        for (int k = 0; k < q::TOPK; ++k) {
            L.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)] = 1000 + 100 * s + k;
            for (int pk = 0; pk < q::TOPK; ++pk) L.at(s, pk, k) = (k == (pk * 5 + s + 3) % q::TOPK) ? 40.0f : -float(k) * 0.01f;
        }
    q::WalkParams chain{7, 0, 0.0f, 1.0f, 0};
    const q::WalkResult g = q::walk_lattice(L.ids.data(), L.sc.data(), chain);
    assert(g.n_out == 7 && !g.is_tree);
    q::WalkParams tp = chain;
    tp.use_tree = true;
    tp.tree_nodes = 7;
    const q::WalkResult t = q::walk_lattice(L.ids.data(), L.sc.data(), tp);
    check_tree_result(t, L, tp);
    assert(t.n_out == 7 && !t.is_tree);
    for (int i = 0; i < 7; ++i) assert(t.draft[i] == g.draft[i] && t.chosen_k[i] == g.chosen_k[i] && t.parent[i + 1] == i);
    // Depth 3 with a 7-node budget: the greedy chain of depth 3 first, then the best siblings -> a branching tree.
    tp.n_draft = 3;
    chain.n_draft = 3;
    const q::WalkResult g3 = q::walk_lattice(L.ids.data(), L.sc.data(), chain);
    const q::WalkResult t3 = q::walk_lattice(L.ids.data(), L.sc.data(), tp);
    check_tree_result(t3, L, tp);
    assert(t3.n_out == 7 && t3.is_tree && q::ddtree_first_leaf(t3, 8) == 3);
    for (int i = 0; i < 3; ++i) assert(t3.draft[i] == g3.draft[i]);

    // 2. Flat lattice: every root candidate outranks any grandchild -> a star of 7 root children in slot order.
    Lattice F;
    for (int s = 0; s < q::MAX_DRAFT; ++s)
        for (int k = 0; k < q::TOPK; ++k) F.ids[static_cast<size_t>(s) * q::TOPK + static_cast<size_t>(k)] = 500 + 16 * s + k;
    q::WalkParams fp{7, 0, 0.0f, 1.0f, 0};
    fp.use_tree = true;
    const q::WalkResult star = q::walk_lattice(F.ids.data(), F.sc.data(), fp);
    check_tree_result(star, F, fp);
    assert(star.n_out == 7 && star.is_tree && q::ddtree_first_leaf(star, 8) == 1);
    for (int i = 1; i <= 7; ++i) {
        assert(star.parent[i] == 0 && star.depth[i] == 1 && star.draft[i - 1] == 500 + (i - 1));
        assert(star.gdn_restore_slot[i] == (i == 1 ? -1 : 0));
        assert(std::fabs(star.probs[i - 1] - 1.0f / 16.0f) < 1e-6f);
    }
    assert(star.gdn_save_slot[0] == 0);
    // Node budget, tree_cut and p_min.
    fp.tree_nodes = 3;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 3);
    fp.tree_nodes = 0;   // -> n_draft
    fp.n_draft = 2;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 2);
    fp.n_draft = 7;
    fp.tree_cut = 0.1f;   // exp(-log 16) = 0.0625 < 0.1
    {
        const q::WalkResult none = q::walk_lattice(F.ids.data(), F.sc.data(), fp);
        assert(none.n_out == 0 && !none.is_tree && none.parent[0] == -1);
    }
    fp.tree_cut = 0.05f;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 7);
    fp.tree_cut = 0.0f;
    fp.p_min = 0.5f;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 0);
    fp.p_min = 0.0f;
    fp.n_min = 7;
    fp.tree_nodes = 3;
    assert(q::walk_lattice(F.ids.data(), F.sc.data(), fp).n_out == 0);   // fewer than n_min nodes -> none
    fp.n_min = 0;
    fp.tree_nodes = 7;
    // Duplicate ids keep the better copy; invalid ids never appear.
    Lattice D = F;
    D.ids[0] = 777; D.ids[1] = 777; D.ids[2] = -1; D.ids[3] = 99999;
    D.at(0, 0, 1) = 2.0f;
    fp.vocab_limit = 90000;
    {
        const q::WalkResult w = q::walk_lattice(D.ids.data(), D.sc.data(), fp);
        check_tree_result(w, D, fp);
        assert(w.draft[0] == 777 && w.chosen_k[0] == 1);
        for (int i = 0; i < w.n_out; ++i) assert(w.draft[i] != -1 && w.draft[i] != 99999);
        int n777 = 0;
        for (int i = 1; i <= w.n_out; ++i) n777 += (w.parent[i] == 0 && w.draft[i - 1] == 777);
        assert(n777 == 1);
    }
    fp.vocab_limit = 0;
    // Parameter checks.
    auto throws_inv = [&](q::WalkParams p) {
        try { (void)q::walk_lattice(F.ids.data(), F.sc.data(), p); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    q::WalkParams bad = fp;
    bad.tree_temp = 0.0f; assert(throws_inv(bad));
    bad = fp; bad.tree_cut = 1.5f; assert(throws_inv(bad));
    bad = fp; bad.tree_nodes = 8; assert(throws_inv(bad));
    bad = fp; bad.tree_temp = std::numeric_limits<float>::quiet_NaN(); assert(throws_inv(bad));

    // 3. Random lattices: every invariant holds; temperatures and cuts only change the shape.
    std::mt19937 rng(8181);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::uniform_int_distribution<int> tokd(0, 40);
    int n_branching = 0;
    for (int it = 0; it < 3000; ++it) {
        Lattice R;
        for (auto& id : R.ids) id = tokd(rng) == 0 ? -1 : 200 + tokd(rng);
        for (auto& v : R.sc) v = nd(rng) * (1.0f + static_cast<float>(it % 5));
        q::WalkParams rp{1 + it % 7, 0, (it % 9 == 0) ? 0.2f : 0.0f, 1.0f, (it % 4 == 0) ? 230 : 0};
        rp.use_tree = true;
        rp.tree_nodes = it % 8;
        rp.tree_temp = (it % 3 == 0) ? 0.5f : (it % 3 == 1 ? 1.0f : 2.0f);
        rp.tree_cut = (it % 11 == 0) ? 0.02f : 0.0f;
        const q::WalkResult w = q::walk_lattice(R.ids.data(), R.sc.data(), rp);
        check_tree_result(w, R, rp);
        n_branching += w.is_tree ? 1 : 0;
    }
    assert(n_branching > 1000);
}

static void test_tree_accept() {
    auto no_stop = [](int32_t) { return false; };
    // 1. Chains: tree_accept == spec_accept (exact and relaxed), path = identity.
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> small(0, 3);
    std::uniform_real_distribution<float> uv(0.0f, 2.0f);
    for (int it = 0; it < 20000; ++it) {
        const int nd = it % 8;
        const int M = 1 + nd;
        q::DdTreeMeta m{};
        q::set_chain_meta(m, M);
        int32_t ver[8], pred[8];
        float bv[8], dv[8];
        for (int i = 0; i < 8; ++i) {
            ver[i] = 10 + small(rng);
            pred[i] = 10 + small(rng);
            bv[i] = 3.0f + uv(rng);
            dv[i] = 2.0f + uv(rng);
        }
        const int max_new = 1 + (it % 9);
        const float delta = (it % 3 == 0) ? 0.0f : 0.25f * static_cast<float>(it % 5);
        const bool use_vals = (it % 2 == 0);
        auto stop = [&](int32_t id) { return (it % 7 == 0) && id == 12; };
        int32_t e1[8] = {}, e2[8] = {}, path[8] = {};
        int r1 = -1, r2 = -2;
        const int k1 = b70::spec_accept(ver, pred, nd, max_new, delta, use_vals ? bv : nullptr, use_vals ? dv : nullptr,
                                        stop, e1, &r1);
        const int k2 = q::tree_accept(ver, pred, m, M, max_new, delta, use_vals ? bv : nullptr, use_vals ? dv : nullptr,
                                      stop, e2, path, &r2);
        assert(k1 == k2 && r1 == r2);
        for (int j = 0; j < k1; ++j) assert(e1[j] == e2[j] && path[j] == j);
    }
    // 2. Worked tree 0 -> {1 -> {2, 3}, 4 -> {5, 6}, 7}: the exact walk follows 0 -> 4 -> 6.
    {
        const q::DdTreeMeta m = meta_of({-1, 0, 1, 1, 0, 4, 4, 0});
        const int32_t ver[8] = {50, 61, 62, 63, 64, 65, 66, 67};
        int32_t pred[8] = {64, 70, 71, 72, 66, 73, 99, 74};
        int32_t emit[8] = {}, path[8] = {};
        int rel = -1;
        int k = q::tree_accept(ver, pred, m, 8, 100, 0.0f, nullptr, nullptr, no_stop, emit, path, &rel);
        assert(k == 3 && rel == 0 && path[0] == 0 && path[1] == 4 && path[2] == 6);
        assert(emit[0] == 64 && emit[1] == 66 && emit[2] == 99);
        // max_new caps the walk; a stop argmax ends it.
        k = q::tree_accept(ver, pred, m, 8, 2, 0.0f, nullptr, nullptr, no_stop, emit, path);
        assert(k == 2 && emit[0] == 64 && emit[1] == 66);
        auto stop66 = [](int32_t id) { return id == 66; };
        k = q::tree_accept(ver, pred, m, 8, 100, 0.0f, nullptr, nullptr, stop66, emit, path);
        assert(k == 2 && emit[1] == 66 && path[1] == 4);
        // No exact child -> relaxed child with the best draft logit >= best - delta (never a stop token).
        pred[0] = 40;
        float bv[8] = {10.0f, 0, 0, 0, 0, 0, 0, 0};
        float dv[7] = {9.5f, 0, 0, 9.8f, 0, 0, 8.0f};    // nodes 1, 4, 7 are the root's children
        k = q::tree_accept(ver, pred, m, 8, 100, 1.0f, bv, dv, no_stop, emit, path, &rel);
        assert(path[1] == 4 && emit[0] == 64 && rel >= 1);
        auto stop64 = [](int32_t id) { return id == 64; };
        k = q::tree_accept(ver, pred, m, 8, 100, 1.0f, bv, dv, stop64, emit, path, &rel);
        assert(path[1] == 1 && emit[0] == 61);
        dv[3] = 9.5f;   // tie -> the smaller node index
        k = q::tree_accept(ver, pred, m, 8, 100, 1.0f, bv, dv, no_stop, emit, path, &rel);
        assert(path[1] == 1);
        k = q::tree_accept(ver, pred, m, 8, 100, 0.0f, bv, dv, no_stop, emit, path, &rel);
        assert(k == 1 && emit[0] == 40 && rel == 0);
    }
    // 3. Lossless oracle: on every tree shape with random tokens, the exact walk emits exactly what serial MTP = 0
    //    greedy decoding emits (pred[i] = target argmax after the anchor history + node i's ancestor path).
    auto target = [](const std::vector<int32_t>& ctx) -> int32_t {
        uint64_t h = 1469598103934665603ull;
        const size_t lo = ctx.size() > 4 ? ctx.size() - 4 : 0;
        for (size_t i = lo; i < ctx.size(); ++i) h = (h ^ static_cast<uint64_t>(ctx[i])) * 1099511628211ull;
        h ^= ctx.size();
        return 100 + static_cast<int32_t>((h >> 17) % 3);
    };
    std::mt19937 rng2(4242);
    std::uniform_int_distribution<int> tk(0, 1 << 20);
    long long n_checked = 0, n_branch_wins = 0;
    for (int n = 2; n <= 8; ++n) {
        std::vector<std::vector<int8_t>> trees;
        enum_trees(n, trees);
        for (const auto& par : trees) {
            const q::DdTreeMeta m = meta_of(par);
            for (int rep = 0; rep < 6; ++rep) {
                std::vector<int32_t> hist = {7, 8, 9, static_cast<int32_t>(rep)};
                int32_t ver[8];
                ver[0] = 5;
                for (int i = 1; i < n; ++i) {
                    // Distinct sibling tokens (the builder dedups per parent): a random free token of 100..102.
                    int32_t free_t[3];
                    int nf = 0;
                    for (int32_t c = 100; c <= 102; ++c) {
                        bool used = false;
                        for (int j = 1; j < i; ++j) used |= (par[static_cast<size_t>(j)] == par[static_cast<size_t>(i)] && ver[j] == c);
                        if (!used) free_t[nf++] = c;
                    }
                    ver[i] = (nf > 0) ? free_t[tk(rng2) % nf] : 900 + i;
                }
                int32_t pred[8];
                for (int i = 0; i < n; ++i) {
                    std::vector<int32_t> ctx = hist;
                    std::vector<int32_t> anc;
                    for (int j = i; j >= 0; j = m.parent[j]) anc.push_back(ver[j]);
                    ctx.insert(ctx.end(), anc.rbegin(), anc.rend());
                    pred[i] = target(ctx);
                }
                int32_t emit[8], path[8];
                const int k = q::tree_accept(ver, pred, m, n, 100, 0.0f, nullptr, nullptr, no_stop, emit, path);
                std::vector<int32_t> ctx = hist;
                ctx.push_back(ver[0]);
                for (int j = 0; j < k; ++j) {
                    const int32_t want = target(ctx);
                    assert(emit[j] == want);
                    if (j + 1 < k) assert(ver[path[j + 1]] == want && m.parent[path[j + 1]] == path[j]);
                    ctx.push_back(want);
                }
                // Maximal: the last accepted node has no child carrying the target's next token.
                for (int c = 1; c < n; ++c) assert(!(m.parent[c] == path[k - 1] && ver[c] == emit[k - 1]));
                ++n_checked;
                for (int j = 0; j < k; ++j) if (path[j] != j) { ++n_branch_wins; break; }
            }
        }
    }
    assert(n_checked == 6 * (626 - 1) && n_branch_wins > 100);
}

static void test_ple_tree_rows() {
    const int ngram = 3, per_gram = 8, n_heads = (ngram - 1) * per_gram;
    const int eos = 248044;
    const uint64_t mult[3] = {1000003ULL, 2000003ULL, 3000017ULL};
    uint32_t offsets[16], vocabs[16];
    for (int h = 0; h < 16; ++h) {
        vocabs[h] = 10000000u + static_cast<uint32_t>(h * 17);
        offsets[h] = static_cast<uint32_t>(h) * 10000000u;
    }
    std::mt19937 rng(9);
    std::uniform_int_distribution<int> tok(0, 50);
    auto draw = [&]() { return tok(rng) == 0 ? eos : 1000 + tok(rng); };
    // 1. Chains: tree rows == the windowed chain rows (compute_ple_rows_window), every pos0 / M incl. EOS cuts.
    for (int it = 0; it < 2000; ++it) {
        const int pos0 = it % 9;
        const int M = 1 + (it / 9) % 8;
        std::vector<int32_t> hist(static_cast<size_t>(pos0));
        for (auto& v : hist) v = draw();
        int32_t toks[8];
        for (int i = 0; i < M; ++i) toks[i] = draw();
        q::DdTreeMeta m{};
        q::set_chain_meta(m, M);
        std::vector<int32_t> got(static_cast<size_t>(M) * n_heads, -1), ref(static_cast<size_t>(M) * n_heads, -2);
        b70::ple_compute_ngram_rows_tree(hist.data(), pos0, toks, m.parent, m.depth, M, ngram, per_gram, eos, mult,
                                         offsets, vocabs, got.data());
        const int pre = std::min(pos0, ngram - 1);
        int32_t win[16];
        for (int i = 0; i < pre; ++i) win[i] = hist[static_cast<size_t>(pos0 - pre + i)];
        std::memcpy(win + pre, toks, sizeof(int32_t) * static_cast<size_t>(M));
        b70::ple_compute_ngram_rows(win, pre, M, ngram, per_gram, eos, mult, offsets, vocabs, ref.data());
        assert(got == ref);
    }
    // 2. Every tree shape: row r == the serial rows of the explicit sequence history + r's ancestor path.
    for (int n = 2; n <= 8; ++n) {
        std::vector<std::vector<int8_t>> trees;
        enum_trees(n, trees);
        for (const auto& par : trees) {
            const q::DdTreeMeta m = meta_of(par);
            for (int pos0 : {0, 1, 2, 5}) {
                std::vector<int32_t> hist(static_cast<size_t>(pos0));
                for (auto& v : hist) v = draw();
                int32_t toks[8];
                for (int i = 0; i < n; ++i) toks[i] = draw();
                std::vector<int32_t> got(static_cast<size_t>(n) * n_heads, -1);
                b70::ple_compute_ngram_rows_tree(hist.data(), pos0, toks, m.parent, m.depth, n, ngram, per_gram, eos,
                                                 mult, offsets, vocabs, got.data());
                for (int r = 0; r < n; ++r) {
                    std::vector<int32_t> seq = hist, anc;
                    for (int j = r; j >= 0; j = m.parent[j]) anc.push_back(toks[j]);
                    seq.insert(seq.end(), anc.rbegin(), anc.rend());
                    int32_t one[16];
                    b70::ple_compute_ngram_rows(seq.data(), static_cast<int>(seq.size()) - 1, 1, ngram, per_gram, eos,
                                                mult, offsets, vocabs, one);
                    for (int h = 0; h < n_heads; ++h) assert(got[static_cast<size_t>(r) * n_heads + h] == one[h]);
                }
            }
        }
    }
}

static void test_membership_and_env() {
    // MTP shortlist membership widening.
    const int32_t ids[4] = {5, 7, 100, 7};
    const std::vector<uint8_t> tab = q::build_shortlist_membership(ids, 4, 200);
    assert(tab.size() == 200 && tab[5] == 1 && tab[7] == 1 && tab[100] == 1 && tab[6] == 0);
    const int32_t in_[3] = {5, 7, 100}, out1[2] = {5, 8}, neg[1] = {-1}, big[1] = {200};
    assert(!q::df2_membership_any_outside(tab, in_, 3) && q::df2_membership_any_outside(tab, out1, 2));
    assert(q::df2_membership_any_outside(tab, neg, 1) && q::df2_membership_any_outside(tab, big, 1));
    assert(!q::df2_membership_any_outside({}, out1, 2) && !q::df2_membership_any_outside(tab, nullptr, 3));
    std::vector<int32_t> h = {5, 7, 100, 5};
    size_t scanned = 0;
    assert(!q::df2_membership_scan_step(tab, h.data(), h.size(), 7, scanned) && scanned == 4);
    h.push_back(9);   // a committed CJK-like token outside the shortlist
    assert(q::df2_membership_scan_step(tab, h.data(), h.size(), 5, scanned) && scanned == 5);
    assert(!q::df2_membership_scan_step(tab, h.data(), h.size(), 5, scanned));   // only new rows are scanned
    assert(q::df2_membership_scan_step(tab, h.data(), h.size(), 150, scanned));  // an outside anchor widens
    scanned = 99;   // a shorter history clamps
    assert(!q::df2_membership_scan_step(tab, h.data(), 3, 5, scanned) && scanned == 3);
    bool threw = false;
    try { (void)q::build_shortlist_membership(big, 1, 200); } catch (const std::out_of_range&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)q::build_shortlist_membership(ids, 4, 0); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    // B70_DDTREE_TEMP / B70_DDTREE_CUT.
    assert(q::parse_ddtree_temp(nullptr) == 1.0f && q::parse_ddtree_temp("") == 1.0f && q::parse_ddtree_temp("x") == 1.0f);
    assert(q::parse_ddtree_temp("0.5") == 0.5f && q::parse_ddtree_temp("0") == 1.0f && q::parse_ddtree_temp("-2") == 1.0f);
    assert(q::parse_ddtree_temp("100") == 20.0f && q::parse_ddtree_temp("0.001") == 0.05f);
    assert(q::parse_ddtree_temp("nan") == 1.0f && q::parse_ddtree_temp("inf") == 1.0f);
    assert(q::parse_ddtree_cut(nullptr) == 0.0f && q::parse_ddtree_cut("") == 0.0f && q::parse_ddtree_cut("0.2") == 0.2f);
    assert(q::parse_ddtree_cut("2") == 1.0f && q::parse_ddtree_cut("-0.1") == 0.0f && q::parse_ddtree_cut("nan") == 0.0f);
    // Wave-8I widening hysteresis (Df2WidenTracker): rare English tokens stay narrow; short CJK prompts & mid-stream CJK widen.
    {
        q::Df2WidenTracker tr;
        size_t sc = 0;
        // English prose-like stream: 3 rare tokens out of 40 -> never widens.
        std::vector<int32_t> eng(40, 5);
        eng[10] = 9; eng[25] = 11; eng[33] = 12;
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 150, sc) && sc == 40);
        // Peeking the outside anchor 150 does NOT double-count when 150 is later pushed or repeated.
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 150, sc));
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 150, sc));
        // Mid-stream switch to CJK: 3 more outside tokens puts 5 in the last 32 (index 10 slid out) -> still narrow;
        // a 4th outside token hits 6/32 -> widens.
        for (int i = 0; i < 3; ++i) eng.push_back(150);
        assert(!tr.scan_membership(tab, eng.data(), eng.size(), 5, sc) && !tr.widened);
        eng.push_back(150);
        assert(tr.scan_membership(tab, eng.data(), eng.size(), 5, sc) && tr.widened);
        // Rewind resets tracker cleanly.
        assert(!tr.scan_membership(tab, eng.data(), 5, 5, sc) && !tr.widened && sc == 5);
        // Short CJK prompt (4/5 outside) widens immediately on Step 0.
        tr.reset(); sc = 0;
        const std::vector<int32_t> cjk = {150, 151, 5, 152};
        assert(tr.scan_membership(tab, cjk.data(), cjk.size(), 153, sc) && tr.widened && sc == 4);
        // Df2Shortlist path matches membership path.
        const q::Df2Shortlist sl = q::plan_df2_shortlist(1024, 4096);
        tr.reset(); sc = 0;
        std::vector<int32_t> s_eng(32, 10);
        s_eng[5] = 2000; s_eng[18] = 2001;
        assert(!tr.scan_shortlist(sl, s_eng.data(), s_eng.size(), 2002, sc));
        const std::vector<int32_t> s_cjk = {2000, 2001, 2002, 10};
        tr.reset(); sc = 0;
        assert(tr.scan_shortlist(sl, s_cjk.data(), s_cjk.size(), 2003, sc) && tr.widened);
    }
}
} // namespace wave8i

static void test_wave8i_ddtree() {
    wave8i::test_meta_slots_plans_paths();
    wave8i::test_build_ddtree();
    wave8i::test_tree_accept();
    wave8i::test_ple_tree_rows();
    wave8i::test_membership_and_env();
    std::printf("[PASS] Wave-8I DDTree: 626 tree shapes (DFS meta, GDN save/restore slots <= 3 live, packed plans, key "
                "slots, path compaction), best-first builder (greedy chain on peaked lattices, star on flat, budgets, "
                "cut, p_min, dedup, 3000 random lattices), tree_accept == spec_accept on chains + == serial MTP=0 oracle "
                "on every tree, PLE tree rows == serial rows, MTP shortlist widening, env parsing\n");
}

// Wave-8J: speed-mode MoE top-k contract. Qwen4Graph's TU needs SYCL, so this is a 1:1 reference model of its
// quality controls (qwen4_graph.hpp: speed_topk_for, set_quality_mode, set_runtime_option "speed_topk" /
// "dflash", reset) pinning the truth table; change both together. The CLI passes topk -1 when --speed-topk
// is absent (b70_engine.cpp), `O mode N` passes -1 too.
namespace wave8j {
using b70::QualityMode;
struct SpeedTopkModel {
    int E = 8;                       // cfg.expert_used_count
    bool has_moe = true;
    int spec_max_attached = 0, spec_max = 0;
    int cur_pos = 0;
    QualityMode quality_mode = QualityMode::Lossless;
    int speed_topk = 0, speed_topk_cfg = b70::kSpeedTopKDefault;
    bool speed_topk_explicit = false;
    bool speed_topk_pending = false;

    int speed_topk_for(QualityMode m) const {
        if (!has_moe || m != QualityMode::Speed) return 0;
        if (!speed_topk_explicit && spec_max > 0) return 0;
        return (speed_topk_cfg > 0 && speed_topk_cfg < E) ? speed_topk_cfg : 0;
    }
    bool set_quality_mode(int mode, int topk_cfg) {
        if (mode < 0 || mode > 2 || cur_pos > 0) return false;
        if (topk_cfg == 0) { speed_topk_cfg = has_moe ? E : 0; speed_topk_explicit = true; }
        else if (topk_cfg > 0) { speed_topk_cfg = has_moe ? std::max(1, std::min(topk_cfg, E)) : topk_cfg; speed_topk_explicit = true; }
        const QualityMode qm = static_cast<QualityMode>(mode);
        speed_topk = speed_topk_for(qm);
        speed_topk_pending = false;
        quality_mode = qm;
        return true;
    }
    bool opt_speed_topk(int val) {
        if (cur_pos > 0) return false;
        if (!has_moe) return val <= 0;
        if (val > E) return false;
        if (val < 0) { speed_topk_cfg = b70::kSpeedTopKDefault; speed_topk_explicit = false; }
        else {
            speed_topk_cfg = val;
            speed_topk_explicit = true;
            if (val > 0 && val < E) quality_mode = QualityMode::Speed;
        }
        speed_topk = speed_topk_for(quality_mode);
        speed_topk_pending = false;
        return true;
    }
    bool opt_speed_delta_milli(int val) {
        if (cur_pos > 0 || val < 0) return false;
        if (val > 0) quality_mode = QualityMode::Speed;
        return true;
    }
    bool opt_dflash(int val) {
        if (spec_max_attached <= 0) return val == 0;
        spec_max = (val <= 0) ? 0 : ((val == 1) ? spec_max_attached : std::min(val, spec_max_attached));
        if (cur_pos == 0) { speed_topk = speed_topk_for(quality_mode); speed_topk_pending = false; }
        else speed_topk_pending = true;
        return true;
    }
    void reset() {
        cur_pos = 0;
        if (speed_topk_pending) { speed_topk = speed_topk_for(quality_mode); speed_topk_pending = false; }
    }
    int moe_top_k() const { return (speed_topk > 0 && speed_topk < E) ? speed_topk : E; }
};

static SpeedTopkModel make(bool dflash) {
    SpeedTopkModel g;
    if (dflash) g.spec_max_attached = g.spec_max = 7;   // attach_dflash runs before apply_quality_mode
    return g;
}

static void test_speed_topk_contract() {
    static_assert(b70::kSpeedTopKDefault == 6, "speed default top-k");
    // 1. CLI default (no --speed-topk): DFlash-2 keeps every expert; serial / MTP decode prunes to 6.
    { auto g = make(true);  assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 8 && g.speed_topk == 0); }
    { auto g = make(false); assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 6); }
    // 2. Explicit --speed-topk is always honoured, DFlash-2 or not (0 and E = every expert).
    for (bool df : {true, false}) {
        for (int k : {1, 4, 6, 7}) { auto g = make(df); assert(g.set_quality_mode(2, k) && g.moe_top_k() == k); }
        { auto g = make(df); assert(g.set_quality_mode(2, 8) && g.moe_top_k() == 8); }
        { auto g = make(df); assert(g.set_quality_mode(2, 0) && g.moe_top_k() == 8 && g.speed_topk_explicit); }
        { auto g = make(df); assert(g.set_quality_mode(2, 99) && g.moe_top_k() == 8); }   // clamped to E
    }
    // 3. Lossless / balanced never prune; the stored explicit setting comes back with `O mode 2`.
    {
        auto g = make(true);
        assert(g.set_quality_mode(0, 4) && g.moe_top_k() == 8);
        assert(g.set_quality_mode(1, -1) && g.moe_top_k() == 8);
        assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 4);
        assert(g.set_quality_mode(0, -1) && g.moe_top_k() == 8 && g.speed_topk == 0);
    }
    // 4. `O speed_topk N`: explicit wins under DFlash-2 and labels Speed; 0 = every expert (explicit);
    //    -1 restores the automatic default; > E is refused and changes nothing.
    {
        auto g = make(true);
        assert(g.opt_speed_topk(6) && g.quality_mode == QualityMode::Speed && g.moe_top_k() == 6);
        assert(!g.opt_speed_topk(9) && g.moe_top_k() == 6 && g.speed_topk_cfg == 6);
        assert(g.opt_speed_topk(0) && g.moe_top_k() == 8 && g.speed_topk_explicit);
        assert(g.opt_dflash(0) && g.moe_top_k() == 8);   // explicit 0 stays every expert without the drafter
        assert(g.opt_speed_topk(-1) && !g.speed_topk_explicit && g.moe_top_k() == 6);
        assert(g.opt_dflash(1) && g.moe_top_k() == 8);
    }
    // 5. Fail closed on a non-empty sequence: nothing changes.
    {
        auto g = make(true);
        assert(g.set_quality_mode(2, -1));
        g.cur_pos = 5;
        assert(!g.set_quality_mode(0, -1) && !g.set_quality_mode(2, 4) && !g.opt_speed_topk(4) && !g.opt_speed_topk(-1));
        assert(g.quality_mode == QualityMode::Speed && g.moe_top_k() == 8 && !g.speed_topk_explicit);
    }
    // 6. `O dflash N` re-resolves the automatic top-k on an empty sequence only; mid-sequence the routing a
    //    sequence started with stays until reset(). An explicit setting ignores the drafter state.
    {
        auto g = make(true);
        assert(g.set_quality_mode(2, -1) && g.moe_top_k() == 8);
        assert(g.opt_dflash(0) && g.moe_top_k() == 6);
        assert(g.opt_dflash(3) && g.moe_top_k() == 8 && g.spec_max == 3);
        g.cur_pos = 40;
        assert(g.opt_dflash(0) && g.moe_top_k() == 8);   // mid-sequence: unchanged
        g.reset();
        assert(g.moe_top_k() == 6);
        assert(g.opt_dflash(1) && g.spec_max == 7 && g.moe_top_k() == 8);
        assert(g.opt_speed_topk(6) && g.opt_dflash(0) && g.moe_top_k() == 6 && g.opt_dflash(1) && g.moe_top_k() == 6);
    }
    // 7. No drafter attached: `O dflash N > 0` is refused, the default stays 6; non-MoE models never prune.
    //    `O speed_delta_milli` alone in lossless does not silently activate pruning after `R`.
    {
        auto g = make(false);
        assert(g.set_quality_mode(2, -1) && !g.opt_dflash(1) && g.opt_dflash(0) && g.moe_top_k() == 6);
        auto d2 = make(false);
        assert(d2.opt_speed_delta_milli(100) && d2.moe_top_k() == 8);
        d2.cur_pos = 5;
        d2.reset();
        assert(d2.moe_top_k() == 8);
        SpeedTopkModel d;
        d.has_moe = false;
        assert(d.set_quality_mode(2, 4) && d.speed_topk == 0 && d.opt_speed_topk(0) && !d.opt_speed_topk(3));
    }
}
} // namespace wave8j

static void test_wave8j_speed_topk() {
    wave8j::test_speed_topk_contract();
    std::printf("[PASS] Wave-8J speed-mode MoE top-k: default 6 without DFlash-2 / every expert with it, explicit "
                "--speed-topk / O speed_topk always honoured, O speed_topk -1 = automatic, lossless/balanced never "
                "prune, O dflash re-resolves only on an empty sequence, fail-closed on a non-empty one\n");
}

// ---- Wave-8K direct GPU P2P allreduce: env switch, exact tree, 1-barrier double-buffer protocol ----
namespace wave8k {

// A 4-lane stand-in for sycl::float4 (lane-wise IEEE add), to check the device kernel's vector form of the tree.
struct Lane4 {
    float v[4];
    friend Lane4 operator+(const Lane4& a, const Lane4& b) {
        return Lane4{{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
    }
};

static bool same_bits(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

static void test_env_switch() {
    const char* old = std::getenv("B70_TP_P2P");
    const std::string saved = old ? old : "";
    unsetenv("B70_TP_P2P");
    assert(b70::tp_p2p_env_enabled());              // default on
    setenv("B70_TP_P2P", "0", 1);
    assert(!b70::tp_p2p_env_enabled());             // 0 = host path
    setenv("B70_TP_P2P", "1", 1);
    assert(b70::tp_p2p_env_enabled());
    setenv("B70_TP_P2P", "", 1);
    assert(b70::tp_p2p_env_enabled());              // empty = default
    if (old) setenv("B70_TP_P2P", saved.c_str(), 1);
    else unsetenv("B70_TP_P2P");
}

// tp_p2p_tree_sum<TP> (the kernel's order) == the host reducers (dispatcher, scalar, TP=3 generic loop), bit for bit,
// on random and special values; and the 4-lane form equals the scalar form lane by lane.
static void test_exact_tree() {
    std::mt19937 rng(0x8C);
    std::uniform_real_distribution<float> big(-3e4f, 3e4f);
    std::uniform_real_distribution<float> small(-1e-3f, 1e-3f);
    const float specials[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-38f, -1e-38f, 1.4e-45f, -1.4e-45f,
                              std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                              std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN(), 16777216.0f, 1.0f + 0x1p-23f, 0x1p-24f};
    const size_t n = 4099;  // odd: AVX-512 body + tails
    std::vector<float> p[4];
    for (int k = 0; k < 4; ++k) {
        p[k].resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t pick = rng() % 8u;
            p[k][i] = (pick == 0u) ? specials[rng() % (sizeof(specials) / sizeof(specials[0]))]
                    : (pick < 4u) ? small(rng) : big(rng);
        }
    }
    std::vector<float> d2(n), d2s(n), d4(n), d4s(n);
    b70::reduce_sum_f32_2(d2.data(), p[0].data(), p[1].data(), n);
    b70::reduce_sum_f32_2_scalar(d2s.data(), p[0].data(), p[1].data(), n);
    b70::reduce_sum_f32_4(d4.data(), p[0].data(), p[1].data(), p[2].data(), p[3].data(), n);
    b70::reduce_sum_f32_4_scalar(d4s.data(), p[0].data(), p[1].data(), p[2].data(), p[3].data(), n);
    int nonassoc = 0;  // the tree must matter somewhere, or this test would not see a wrong order
    for (size_t i = 0; i < n; ++i) {
        const float v2[2] = {p[0][i], p[1][i]};
        const float v3[3] = {p[0][i], p[1][i], p[2][i]};
        const float v4[4] = {p[0][i], p[1][i], p[2][i], p[3][i]};
        const float t2 = b70::tp_p2p_tree_sum<2>(v2);
        const float t3 = b70::tp_p2p_tree_sum<3>(v3);
        const float t4 = b70::tp_p2p_tree_sum<4>(v4);
        assert(same_bits(t2, d2[i]) && same_bits(t2, d2s[i]));
        assert(same_bits(t4, d4[i]) && same_bits(t4, d4s[i]));
        float g3 = p[0][i] + p[1][i];   // reduce_slice_exact's generic loop (tp == 3)
        g3 += p[2][i];
        assert(same_bits(t3, g3));
        const float left = ((p[0][i] + p[1][i]) + p[2][i]) + p[3][i];
        if (!same_bits(left, t4)) ++nonassoc;
    }
    assert(nonassoc > 0);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        Lane4 a4[4];
        for (int k = 0; k < 4; ++k) a4[k] = Lane4{{p[k][i], p[k][i + 1], p[k][i + 2], p[k][i + 3]}};
        const Lane4 v2[2] = {a4[0], a4[1]};
        const Lane4 v3[3] = {a4[0], a4[1], a4[2]};
        const Lane4 s2 = b70::tp_p2p_tree_sum<2>(v2);
        const Lane4 s3 = b70::tp_p2p_tree_sum<3>(v3);
        const Lane4 s4 = b70::tp_p2p_tree_sum<4>(a4);
        for (int l = 0; l < 4; ++l) {
            const float w3[3] = {p[0][i + l], p[1][i + l], p[2][i + l]};
            assert(same_bits(s2.v[l], d2[i + l]));
            assert(same_bits(s3.v[l], b70::tp_p2p_tree_sum<3>(w3)));
            assert(same_bits(s4.v[l], d4[i + l]));
        }
    }
}

// The 1-barrier double-buffer protocol, simulated with host buffers for TP = 2, 3, 4. Reads by a rank's reduce stay
// "in flight" until that rank next reaches a barrier (its queue drains first), and every write is checked against the
// buffers still being read. Mixed in: host-path allreduces (in place, no flip), a peer abort that leaves the phases
// apart, and reset().
static void test_double_buffer_protocol() {
    for (int tp = 2; tp <= 4; ++tp) {
        const size_t cap = 96;
        std::vector<std::vector<float>> mem(static_cast<size_t>(tp), std::vector<float>(2 * cap));
        std::vector<b70::TpP2pDoubleBuffer> db(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) {
            db[static_cast<size_t>(r)].bind(mem[static_cast<size_t>(r)].data(), cap);
            assert(db[static_cast<size_t>(r)].bound());
            assert(db[static_cast<size_t>(r)].cur() == mem[static_cast<size_t>(r)].data());
            assert(db[static_cast<size_t>(r)].next() == mem[static_cast<size_t>(r)].data() + cap);
        }
        std::vector<const float*> in_flight;  // buffers some rank's reduce may still be reading
        auto check_write = [&](const float* dst) {
            for (const float* q : in_flight) assert(q != dst);
        };
        std::mt19937 rng(static_cast<uint32_t>(0x8C00 + tp));
        std::uniform_real_distribution<float> dist(-50.0f, 50.0f);
        int p2p_calls = 0, host_calls = 0;
        for (int step = 0; step < 400; ++step) {
            const size_t n = 1 + (rng() % cap);
            // Producers: every rank writes its current buffer (after its earlier work, not after peers' reduces).
            std::vector<std::vector<float>> want_in(static_cast<size_t>(tp), std::vector<float>(n));
            for (int r = 0; r < tp; ++r) {
                float* cur = db[static_cast<size_t>(r)].cur();
                check_write(cur);
                for (size_t i = 0; i < n; ++i) cur[i] = want_in[static_cast<size_t>(r)][i] = dist(rng);
            }
            std::vector<float> ref(n);
            for (size_t i = 0; i < n; ++i) {
                if (tp == 2) {
                    ref[i] = want_in[0][i] + want_in[1][i];
                } else if (tp == 3) {
                    ref[i] = (want_in[0][i] + want_in[1][i]) + want_in[2][i];
                } else {
                    ref[i] = (want_in[0][i] + want_in[1][i]) + (want_in[2][i] + want_in[3][i]);
                }
            }
            // The barrier: every rank drained its queue, so every earlier reduce has finished reading.
            in_flight.clear();
            const bool p2p = (rng() % 5u) != 0u;
            const uint32_t ph = db[0].phase;
            for (int r = 1; r < tp; ++r) assert(db[static_cast<size_t>(r)].phase == ph);  // identical phases
            if (p2p) {
                ++p2p_calls;
                for (int r = 0; r < tp; ++r) in_flight.push_back(db[static_cast<size_t>(r)].cur());
                for (int r = 0; r < tp; ++r) {
                    float* dst = db[static_cast<size_t>(r)].next();
                    check_write(dst);  // never a buffer any reduce of this round reads
                    for (size_t i = 0; i < n; ++i) {
                        if (tp == 2) {
                            const float v[2] = {db[0].cur()[i], db[1].cur()[i]};
                            dst[i] = b70::tp_p2p_tree_sum<2>(v);
                        } else if (tp == 3) {
                            const float v[3] = {db[0].cur()[i], db[1].cur()[i], db[2].cur()[i]};
                            dst[i] = b70::tp_p2p_tree_sum<3>(v);
                        } else {
                            const float v[4] = {db[0].cur()[i], db[1].cur()[i], db[2].cur()[i], db[3].cur()[i]};
                            dst[i] = b70::tp_p2p_tree_sum<4>(v);
                        }
                    }
                }
                for (auto& d : db) d.flip();
            } else {
                // Host path: D2H, host reduce, H2D in place into cur() on every rank (no flip).
                ++host_calls;
                for (int r = 0; r < tp; ++r) {
                    float* cur = db[static_cast<size_t>(r)].cur();
                    check_write(cur);
                    std::copy(ref.begin(), ref.end(), cur);
                }
            }
            // Consumers (hc_combine) read cur(): the sum, identical on every rank, equal to the host reference.
            for (int r = 0; r < tp; ++r) {
                const float* cur = db[static_cast<size_t>(r)].cur();
                for (size_t i = 0; i < n; ++i) assert(same_bits(cur[i], ref[i]));
            }
            // MTP-local / scratch writes into cur() between allreduces are allowed: never a buffer still being read.
            if ((rng() % 4u) == 0u) {
                for (int r = 0; r < tp; ++r) check_write(db[static_cast<size_t>(r)].cur());
            }
        }
        assert(p2p_calls > 0 && host_calls > 0);
        // A peer abort mid-collective: rank 0 flipped, the others did not. reset() (after draining) realigns.
        for (auto& d : db) d.reset();
        db[0].flip();
        assert(db[0].phase != db[1].phase);
        for (auto& d : db) d.reset();
        for (int r = 0; r < tp; ++r) {
            assert(db[static_cast<size_t>(r)].phase == 0u);
            assert(db[static_cast<size_t>(r)].cur() == mem[static_cast<size_t>(r)].data());
        }
        // Two flips return to phase 0; cur() and next() never alias.
        db[0].flip();
        assert(db[0].cur() == mem[0].data() + cap && db[0].next() == mem[0].data());
        db[0].flip();
        assert(db[0].cur() == mem[0].data() && db[0].cur() != db[0].next());
    }
    b70::TpP2pDoubleBuffer none;
    none.bind(nullptr, 64);
    assert(!none.bound() && none.cur() == nullptr);
}

} // namespace wave8k

static void test_wave8k_tp_p2p() {
    wave8k::test_env_switch();
    wave8k::test_exact_tree();
    wave8k::test_double_buffer_protocol();
    std::printf("[PASS] Wave-8K TP P2P allreduce: B70_TP_P2P default on / 0 off, kernel tree (TP=2,3,4; scalar and "
                "4-lane) bit-identical to the AVX-512F / scalar host reducers incl. Inf/NaN/-0/subnormals, 1-barrier "
                "double buffer race-free over 400 mixed P2P/host steps per TP, abort + reset realign phases\n");
}

// ---- Wave-8V Track A audit fixes: Inkling GPT-4o pre-tokenizer + chat template, TP placement / self-test / sum mode,
// process-owned exchange buffers, b70_engine argument checks --------------------------------------------------------
namespace wave8v {

// Generated on 2026-12-08 from llama.cpp b12588-mix c0c3de8 (tokhelper: llama_tokenize, add_special=false,
// parse_special=true) on Inkling-2-Mini-UD-IQ4_XS.gguf, and the GGUF's tokenizer.chat_template rendered with jinja2.
struct TextFixture { const char* text; std::vector<int32_t> ids; };
static const std::vector<TextFixture>& text_fixtures() {
    static const std::vector<TextFixture> f = {
        {"123", {70904}},
        {"1234", {70904, 19}},
        {"12345678", {70904, 81554, 68706}},
        {"HelloWorld", {32269, 3402}},
        {"camelCaseString", {39907, 4474, 1620}},
        {"XMLHttpRequest", {145992, 31126, 43683}},
        {"ABCdef GHI", {146104, 1719, 199321, 40}},
        {"I'm you're we'll they've he'd she's DON'T It'S", {40, 6, 76, 149941, 6, 261, 149961, 6, 359, 150051, 6, 290, 150026, 6, 67, 150295, 6, 82, 199445, 6, 51, 150129, 6, 50}},
        {"  leading", {220, 154384}},
        {"a  b   c", {64, 220, 149963, 149859, 149972}},
        {"line1\nline2\n\n  indented\r\n\ttab", {909, 16, 198, 909, 17, 68014, 220, 181070, 302, 68247, 197, 4338}},
        {"trailing   ", {31229, 279, 149862}},
        {"\303\234n\303\257c\303\266d\303\251 caf\303\251 na\303\257ve", {5214, 77, 138472, 5176, 68096, 162389, 149946, 5169, 290}},
        {"\346\227\245\346\234\254\350\252\236\343\201\256\343\203\206\343\202\255\343\202\271\343\203\210123", {90626, 22912, 6084, 2804, 2064, 3527, 3529, 70904}},
        {"emoji \360\237\216\211\360\237\232\200 ok", {40688, 220, 105041, 108185, 150720}},
        {"x/y//z\n/", {87, 14, 88, 145055, 89, 198, 14}},
        {"price: $1,234.56!", {2254, 25, 196979, 16, 11, 78294, 13, 69048, 0}},
        {"\331\205\330\261\330\255\330\250\330\247 \330\250\330\247\331\204\330\271\330\247\331\204\331\205", {80401, 150701, 72897}},
        {"e\314\201 combining", {108114, 172469}},
        {"a\302\240b", {64, 1377, 65}},
        {"\342\200\250sep", {718, 101, 33408}},
        {"x\343\200\200y", {87, 68911, 88}},
        {"\302\275 \342\205\223 \342\221\240\342\221\241 \331\243\331\244\331\245", {5153, 220, 149804, 220, 88784, 91877, 220, 119077, 121933, 121801}},
        {"Hello, world! How's it going?\n\n```python\nprint('hi')\n```\n", {32269, 11, 150770, 0, 151337, 6, 82, 149921, 151228, 30, 68014, 68790, 4326, 198, 1160, 7, 6, 1910, 6, 8, 198, 68790, 198}},
    };
    return f;
}
struct ChatFixture { std::vector<b70::ChatMessage> msgs; const char* effort; const char* rendered; std::vector<int32_t> ids; };
static const std::vector<ChatFixture>& chat_fixtures() {
    static const std::vector<ChatFixture> f = {
        {{{"user", "Hello"}}, "",
         "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 32269, 200010}},
        {{{"user", "Hello"}}, "none",
         "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 32269, 200010}},
        {{{"user", "Hello"}}, "minimal",
         "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 16, 200010, 200000, 200004, 32269, 200010}},
        {{{"user", "Hello"}}, "low",
         "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 17, 200010, 200000, 200004, 32269, 200010}},
        {{{"user", "Hello"}}, "medium",
         "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 22, 200010, 200000, 200004, 32269, 200010}},
        {{{"user", "Hello"}}, "high",
         "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 32269, 200010}},
        {{{"user", "Hello"}}, "xhigh",
         "<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 68436, 200010, 200000, 200004, 32269, 200010}},
        {{{"user", "Hello"}}, "max",
         "<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 68436, 200010, 200000, 200004, 32269, 200010}},
        {{{"system", "You are terse."}, {"user", "What is 1234 + 56789?"}}, "high",
         "<|message_system|><|content_text|>You are terse.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is 1234 + 56789?<|end_message|>",
         {200002, 200004, 1735, 149914, 172044, 13, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 1775, 149884, 220, 70904, 19, 196986, 220, 93679, 69526, 30, 200010}},
        {{{"system", "Be brief."}, {"user", "Hi there, I'm Ana."}, {"assistant", "Hello Ana! How's it going?"}, {"tool", "{\"ok\": true}"}, {"user", "Bye\n\n  see you\t123456"}}, "medium",
         "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|><|message_user|><|content_text|>Hi there, I'm Ana.<|end_message|><|message_model|><|content_text|>Hello Ana! How's it going?<|end_message|><|content_model_end_sampling|><|message_tool|><|content_text|>{\"ok\": true}<|end_message|><|message_user|><|content_text|>Bye\n\n  see you\t123456<|end_message|>",
         {200002, 200004, 1618, 156834, 13, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 22, 200010, 200000, 200004, 4896, 150102, 11, 149904, 6, 76, 163524, 13, 200010, 200001, 200004, 32269, 163524, 0, 151337, 6, 82, 149921, 151228, 30, 200010, 200006, 200003, 200004, 90, 1, 873, 1, 25, 150302, 92, 200010, 200000, 200004, 48135, 68014, 220, 150294, 149941, 197, 70904, 81554, 200010}},
        {{{"system", "Only a system turn."}}, "low",
         "<|message_system|><|content_text|>Only a system turn.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>",
         {200002, 200004, 74790, 149878, 150200, 152439, 13, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 17, 200010}},
        {{}, "",
         "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010}},
    };
    return f;
}
static const int32_t ref_end_sampling = 200006, ref_endoftext = 199999;

// The reference splitter: llama.cpp unicode_regex_split's std::regex path for the GPT-4o expression (llama-vocab.cpp
// LLAMA_VOCAB_PRE_TYPE_GPT4O, which tokenizer.ggml.pre "inkling2" selects), with the regex collapsed exactly as
// unicode.cpp collapses it (each \p{..} becomes its class byte plus its ASCII members) and the same match loop.
static std::string reference_collapsed_regex() {
    const std::string expr =
        "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV]"
        "[eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:"
        "'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+"
        "|\\s+(?!\\S)|\\s+";
    struct Cat { const char* pat; char cls; const char* ascii; };
    const Cat cats[] = {
        {"\\p{N}", char(0xD1), "0-9"},
        {"\\p{L}", char(0xD2), "A-Za-z"},
        {"\\p{P}", char(0xD3), "!-#%-*,-/:-;?-@\\[-\\]_\\{\\}"},
        {"\\p{M}", char(0xD4), ""},
        {"\\p{S}", char(0xD5), "\\$\\+<->^`\\|\\~"},
    };
    std::string out;
    bool inside = false;
    for (size_t i = 0; i < expr.size(); ++i) {
        if (expr[i] == '[' && (i == 0 || expr[i - 1] != '\\')) { out += '['; inside = true; continue; }
        if (inside && expr[i] == ']' && expr[i - 1] != '\\') { out += ']'; inside = false; continue; }
        bool done = false;
        for (const auto& c : cats)
            if (expr.compare(i, 5, c.pat) == 0) {
                if (!inside) out += '[';
                out += c.cls;
                out += c.ascii;
                if (!inside) out += ']';
                i += 4;
                done = true;
                break;
            }
        if (!done) out += expr[i];
    }
    return out;
}
static std::vector<size_t> reference_split(const std::string& collapsed, const std::regex& re) {
    std::vector<size_t> out;
    int64_t start_idx = 0;
    for (std::sregex_iterator it(collapsed.begin(), collapsed.end(), re), end; it != end; ++it) {
        if (it->position() > start_idx) out.push_back(size_t(it->position() - start_idx));
        out.push_back(size_t(it->length()));
        start_idx = it->position() + it->length();
    }
    if (start_idx < int64_t(collapsed.size())) out.push_back(collapsed.size() - size_t(start_idx));
    return out;
}

static void test_gpt4o_classes_and_utf8() {
    using b70::gpt4o::code_point_class;
    assert(code_point_class('a') == 'a' && code_point_class('\n') == '\n');
    assert(code_point_class(0x00E9) == 0xD2);   // é Ll
    assert(code_point_class(0x0301) == 0xD4);   // combining acute Mn
    assert(code_point_class(0x0663) == 0xD1);   // Arabic-Indic 3 Nd
    assert(code_point_class(0x00BD) == 0xD1);   // ½ No
    assert(code_point_class(0x2160) == 0xD1);   // Ⅰ Nl
    assert(code_point_class(0x00A0) == 0x0B && code_point_class(0x2028) == 0x0B && code_point_class(0x3000) == 0x0B &&
           code_point_class(0x0085) == 0x0B);   // White_Space
    assert(code_point_class(0x200B) == 0xD0);   // ZWSP Cf, not White_Space
    assert(code_point_class(0x00AB) == 0xD3);   // « Pi
    assert(code_point_class(0x20AC) == 0xD5);   // € Sc
    assert(code_point_class(0x1F389) == 0xD5);  // 🎉 So
    assert(code_point_class(0x0378) == 0xD0);   // unassigned
    assert(code_point_class(0xD800) == 0xD0);   // surrogate Cs
    assert(code_point_class(0x2FFC) == 0xD5 && code_point_class(0x31EF) == 0xD5 && code_point_class(0x2EBF0) == 0xD2);  // 15.1
    assert(code_point_class(0x10FFFF) == 0xD0 && code_point_class(0x110000) == 0xD0);
    // The reference decoder: one U+FFFD per invalid lead or truncated sequence (one byte consumed), surrogates decoded.
    using b70::gpt4o::code_points;
    assert((code_points("a\xC3\xA9") == std::vector<uint32_t>{'a', 0xE9}));
    assert((code_points("\xFF" "a") == std::vector<uint32_t>{0xFFFD, 'a'}));
    assert((code_points("\xC3") == std::vector<uint32_t>{0xFFFD}));
    assert((code_points("\xE2\x82") == std::vector<uint32_t>{0xFFFD, 0xFFFD}));
    assert((code_points("\xC0\xAF") == std::vector<uint32_t>{0xFFFD, 0xFFFD}));   // overlong
    assert((code_points("\xED\xA0\x80") == std::vector<uint32_t>{0xD800}));
    assert((code_points("\xF0\x9F\x8E\x89") == std::vector<uint32_t>{0x1F389}));
    assert((code_points("\xF4\x90\x80\x80") == std::vector<uint32_t>{0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD}));   // > U+10FFFF
    // Words are re-encoded from code points (an invalid byte becomes U+FFFD's bytes, as in the reference).
    assert((b70::gpt4o::words("a\xFF") == std::vector<std::string>{"a", "\xEF\xBF\xBD"}));
}

static void test_gpt4o_split_matches_std_regex() {
    const std::regex re(reference_collapsed_regex(), std::regex_constants::optimize | std::regex_constants::nosubs);
    auto ours = [](const std::string& collapsed) {
        std::vector<size_t> lens;
        b70::gpt4o::split_collapsed(collapsed, lens);
        return lens;
    };
    // Named cases: numbers in threes, case changes, contractions, whitespace and newline runs, symbols with / and \n.
    const std::vector<std::pair<std::string, std::vector<std::string>>> named = {
        {"123", {"123"}},
        {"1234", {"123", "4"}},
        {"12345678", {"123", "456", "78"}},
        {"HelloWorld", {"Hello", "World"}},
        {"camelCaseString", {"camel", "Case", "String"}},
        {"XMLHttpRequest", {"XMLHttp", "Request"}},
        {"I'm DON'T it'S", {"I'm", " DON'T", " it'S"}},
        {"a  b   c", {"a", " ", " b", "  ", " c"}},
        {"x\n\n  y", {"x", "\n\n", " ", " y"}},
        {"end   ", {"end", "   "}},
        {"x/y//z\n/", {"x", "/y", "//", "z", "\n", "/"}},
        {"price: $1,234.56!", {"price", ":", " $", "1", ",", "234", ".", "56", "!"}},
    };
    for (const auto& [text, want] : named) {
        const auto got = b70::gpt4o::words(text);
        if (got != want) {
            std::fprintf(stderr, "gpt4o words mismatch on '%s':", text.c_str());
            for (const auto& w : got) std::fprintf(stderr, " [%s]", w.c_str());
            std::fprintf(stderr, "\n");
        }
        assert(got == want);
        assert(ours(text) == reference_split(text, re));
    }
    // Differential: random collapsed strings over every class byte and the ASCII the expression distinguishes.
    const std::string alphabet = std::string("aAzZsStTrReEvVlLmMdDqQ09'/ !$.,_-\n\r\t\v\f") +
                                 std::string("\xD0\xD1\xD2\xD3\xD4\xD5\x0B\xD2\xD4\xD1", 10);
    std::mt19937 rng(20261208u);
    size_t cases = 0, words = 0;
    for (int it = 0; it < 30000; ++it) {
        const size_t n = 1 + rng() % 24;
        std::string s(n, ' ');
        for (auto& c : s) c = alphabet[rng() % alphabet.size()];
        const auto want = reference_split(s, re);
        const auto got = ours(s);
        if (got != want) {
            std::fprintf(stderr, "gpt4o split mismatch on:");
            for (unsigned char c : s) std::fprintf(stderr, " %02X", c);
            std::fprintf(stderr, "\n");
        }
        assert(got == want);
        ++cases;
        words += got.size();
    }
    std::printf("[PASS] Wave-8V GPT-4o pre-tokenizer: %zu named + %zu random collapsed strings (%zu words) equal "
                "llama.cpp's std::regex split of the collapsed expression\n", named.size(), cases, words);
}

static void test_inkling_chat_template() {
    b70::GGUFTokenizer t;
    t.arch = "inkling2";
    assert(t.is_inkling_arch());
    for (const auto& f : chat_fixtures()) {
        const std::string got = t.format_inkling_chat(f.msgs, f.effort);
        if (got != f.rendered) std::fprintf(stderr, "inkling chat mismatch:\n got  %s\n want %s\n", got.c_str(), f.rendered);
        assert(got == f.rendered);
    }
    const std::vector<b70::ChatMessage> one = {{"user", "Hello"}};
    // The generic entry points route Inkling to its template: thinking on = high (0.9), off = none (0).
    assert(t.format_chat(one, true) == t.format_inkling_chat(one, "high"));
    assert(t.format_chat(one, false) == t.format_inkling_chat(one, "none"));
    assert(t.format_chat_effort(one, "medium") == t.format_inkling_chat(one, "medium"));
    assert(t.format_chat_effort(one, "max") == t.format_inkling_chat(one, "xhigh"));
    assert(t.format_chat_effort(one, " High ") == t.format_inkling_chat(one, "high"));
    assert(t.format_inkling_chat(one, "") == t.format_inkling_chat(one, "high"));
    assert(std::string(b70::inkling_effort_level("none")) == "0" && std::string(b70::inkling_effort_level("minimal")) == "0.1" &&
           std::string(b70::inkling_effort_level("low")) == "0.2" && std::string(b70::inkling_effort_level("medium")) == "0.7" &&
           std::string(b70::inkling_effort_level("high")) == "0.9" && std::string(b70::inkling_effort_level("xhigh")) == "0.99");
    assert(b70::inkling_effort_level("turbo") == nullptr);
    bool threw = false;
    try { (void)t.format_inkling_chat(one, "turbo"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)t.format_inkling_chat({{"narrator", "x"}}, "high"); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    // No generation prompt: the prompt ends right after the last message (the model writes <|message_model|>).
    const std::string p = t.format_inkling_chat(one, "high");
    assert(p.size() > 15 && p.compare(p.size() - 15, 15, "<|end_message|>") == 0);
    std::printf("[PASS] Wave-8V Inkling chat template: %zu conversations equal the GGUF's chat_template.jinja (effort "
                "turn placement, every effort level, system/user/assistant/tool), generic routes, bad role/effort throw\n",
                chat_fixtures().size());
}

// Reads "I <ids>" replies of tokhelper for each line of `texts` (hex framed); empty when the helper cannot run.
static std::vector<std::vector<int32_t>> reference_tokenize(const std::string& helper, const std::string& gguf,
                                                            const std::vector<std::string>& texts) {
    const std::string in_path = "/tmp/b70_w8v_tok_in_" + std::to_string(::getpid()) + ".txt";
    {
        std::ofstream in(in_path, std::ios::binary);
        static const char* hx = "0123456789abcdef";
        for (const auto& s : texts) {
            in << "T ";
            for (unsigned char c : s) in << hx[c >> 4] << hx[c & 15];
            in << '\n';
        }
    }
    std::vector<std::vector<int32_t>> out;
    const std::string cmd = "'" + helper + "' '" + gguf + "' < '" + in_path + "' 2>/dev/null";
    if (FILE* p = ::popen(cmd.c_str(), "r")) {
        std::string line;
        int ch;
        while ((ch = std::fgetc(p)) != EOF) {
            if (ch != '\n') { line.push_back(char(ch)); continue; }
            if (line.size() >= 1 && line[0] == 'I') {
                std::vector<int32_t> ids;
                const char* q = line.c_str() + 1;
                char* end = nullptr;
                for (long v = std::strtol(q, &end, 10); end != q; v = std::strtol(q, &end, 10)) {
                    ids.push_back(int32_t(v));
                    q = end;
                }
                out.push_back(std::move(ids));
            }
            line.clear();
        }
        ::pclose(p);
    }
    std::remove(in_path.c_str());
    if (out.size() != texts.size()) out.clear();
    return out;
}

static void test_inkling_tokenizer_live() {
    const std::string gguf = "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf";
    if (!std::filesystem::exists(gguf)) {
        std::printf("[SKIP] Wave-8V Inkling tokenizer live test (GGUF not found)\n");
        return;
    }
    const auto tok = b70::GGUFTokenizer::from_gguf(gguf);
    assert(tok.is_inkling_arch() && tok.pre_type == "inkling2" && tok.uses_gpt4o_pre());
    for (const auto& f : text_fixtures()) {
        const auto got = tok.encode(f.text, false, true);
        if (got != f.ids) std::fprintf(stderr, "inkling tokenizer mismatch on '%s'\n", f.text);
        assert(got == f.ids);
    }
    for (const auto& f : chat_fixtures()) {
        std::vector<int32_t> stops;
        const auto got = tok.encode_inkling_chat(f.msgs, f.effort, &stops);
        assert(got == f.ids);
        assert(tok.encode_chat_effort(f.msgs, *f.effort ? f.effort : "high") == f.ids);
        assert(std::find(stops.begin(), stops.end(), ref_end_sampling) != stops.end());
        assert(std::find(stops.begin(), stops.end(), ref_endoftext) != stops.end());
    }
    assert(tok.token_id("<|content_model_end_sampling|>") == ref_end_sampling && tok.token_id("<|endoftext|>") == ref_endoftext);
    const auto stops = tok.default_stop_ids();
    assert(stops.size() == 2 && stops[0] == ref_end_sampling && stops[1] == ref_endoftext);
    size_t diffs = 0;
    const std::string helper = "/home/steve/inkling-serve/bin/tokhelper";
    if (::access(helper.c_str(), X_OK) == 0) {
        // Random text over ASCII words, digits, contractions, whitespace runs, scripts with marks, CJK, emoji, Unicode
        // spaces and invalid UTF-8, compared with llama.cpp's tokenizer id for id.
        const std::vector<std::string> pieces = {
            "Hello", "world", "XML", "iPhone", "McDonald", "a", "Z", "1", "12", "123", "1234567", "'s", "'T", "'ll", "'RE",
            "'", "!", "?", ".", ",", "/", "//", "$", "(", ")", "\"", "-", "_", "@", "#", "~", "`", " ", "  ", "\n", "\n\n",
            "\r\n", "\t", " \n ", "\v", "\f", "\xC3\xA9", "\xC3\x9C", "\xC3\x9F", "e\xCC\x81", "\xCC\x88", "\xE6\x97\xA5\xE6\x9C\xAC",
            "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4", "\xD0\x9F\xD1\x80\xD0\xB8", "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7",
            "\xE0\xA4\xB9\xE0\xA4\xBF\xE0\xA4\xA8\xE0\xA5\x8D\xE0\xA4\xA6\xE0\xA5\x80", "\xE0\xB9\x84\xE0\xB8\x97\xE0\xB8\xA2",
            "\xF0\x9F\x8E\x89", "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD", "\xC2\xA0", "\xE2\x80\xA8", "\xE3\x80\x80", "\xE2\x80\x8B",
            "\xEF\xBB\xBF", "\xC2\xBD", "\xE2\x91\xA0", "\xD9\xA3", "\xE2\x85\xAB", "\xE2\x84\xA2", "\xE2\x82\xAC", "\xE2\x80\x94",
            "\xE2\x80\xA6", "\xC2\xAB", "\xC2\xBB", "\xC2\x85", "\xFF", "\xC3", "\xED\xA0\x80", "\xC0\xAF"};
        std::mt19937 rng(8u);
        std::vector<std::string> texts;
        for (int i = 0; i < 4000; ++i) {
            std::string s;
            const int n = 1 + int(rng() % 12);
            for (int k = 0; k < n; ++k) s += pieces[rng() % pieces.size()];
            texts.push_back(std::move(s));
        }
        const auto ref = reference_tokenize(helper, gguf, texts);
        if (ref.empty()) {
            std::printf("[SKIP] Wave-8V random-text comparison with llama.cpp (tokhelper did not run)\n");
        } else {
            for (size_t i = 0; i < texts.size(); ++i)
                if (tok.encode(texts[i], false, true) != ref[i]) {
                    if (!diffs) {
                        std::fprintf(stderr, "inkling tokenizer differs from llama.cpp on:");
                        for (unsigned char c : texts[i]) std::fprintf(stderr, " %02X", c);
                        std::fprintf(stderr, "\n");
                    }
                    ++diffs;
                }
            assert(diffs == 0);
            std::printf("[PASS] Wave-8V Inkling tokenizer: %zu random texts equal llama.cpp b12588 (tokhelper) id for id\n",
                        texts.size());
        }
    } else {
        std::printf("[SKIP] Wave-8V random-text comparison with llama.cpp (%s not found)\n", helper.c_str());
    }
    std::printf("[PASS] Wave-8V Inkling tokenizer on the GGUF: %zu text fixtures (123, 1234, mixed case, contractions, "
                "whitespace/newlines, Unicode) and %zu chat prompts equal the reference ids; stops %d and %d\n",
                text_fixtures().size(), chat_fixtures().size(), ref_end_sampling, ref_endoftext);
}

// Restores one environment variable on scope exit.
struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old;
    explicit EnvGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) { had = true; old = v; }
    }
    void set(const char* v) const { if (v) ::setenv(name.c_str(), v, 1); else ::unsetenv(name.c_str()); }
    ~EnvGuard() { set(had ? old.c_str() : nullptr); }
};

static void test_tp_placement_and_sum_mode() {
    namespace ip = b70::ink_p2p;
    const auto c4 = ip::Placement::contiguous(4);
    // TP = 4: unset and explicit 1 select the built-in balanced table under exact sums, contiguous under partial;
    // 0 contiguous; 2 selects the built-in 16-shared table (44 experts/card) under exact sums and fails under partial.
    const auto t4 = ip::placement_for(nullptr, 4, true);
    assert(t4.mode() == 1 && t4.source == "built-in" && t4.shared == 0 && t4.held() == 32);
    for (const char* v : {static_cast<const char*>(nullptr), "", "1"}) {
        const auto p = ip::placement_for(v, 4, true);
        assert(p.rows == t4.rows && p.mode() == 1 && p.held() == 32);
        assert(ip::placement_for(v, 4, false).rows == c4.rows);
    }
    assert(ip::placement_for("0", 4, true).rows == c4.rows);
    assert(ip::placement_for("0", 4, false).rows == c4.rows);
    const auto s4 = ip::placement_for("2", 4, true);
    assert(s4.mode() == 2 && s4.source == "built-in, shared" && s4.shared == 16 && s4.held() == 44);
    bool threw = false;
    try { (void)ip::placement_for("2", 4, false); } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find("needs exact sums") != std::string::npos;
    }
    assert(threw);
    // TP = 2: 1 is the built-in balanced table (= unset), 2 the shared one; partial sums keep contiguous ranges.
    const auto t2 = ip::placement_for(nullptr, 2, true);
    assert(t2.mode() == 1 && t2.source == "built-in" && ip::placement_for("1", 2, true).rows == t2.rows);
    assert(ip::placement_for("1", 2, false).rows == ip::Placement::contiguous(2).rows);
    const auto s2 = ip::placement_for("2", 2, true);
    assert(s2.mode() == 2 && s2.shared == 16 && s2.held() == 72);
    threw = false;
    try { (void)ip::placement_for("2", 2, false); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    // A TP = 4 table file: interleaved holders; each rank's table numbers its experts in expert order.
    const std::string path = "/tmp/b70_w8v_place4_" + std::to_string(::getpid()) + ".txt";
    {
        std::ofstream f(path);
        f << "# interleaved\n";
        for (int l = 0; l < ip::moe_layers; ++l) {
            for (int e = 0; e < ip::experts; ++e) f << char('0' + (e + l) % 4);
            f << '\n';
        }
    }
    const auto f4 = ip::placement_for(path.c_str(), 4, true);
    assert(f4.mode() == 1 && f4.held() == 32);
    for (int r = 0; r < 4; ++r) {
        const auto tab = f4.table(r);
        for (int l = 0; l < ip::moe_layers; ++l) {
            int next = 0;
            for (int e = 0; e < ip::experts; ++e) {
                const int32_t v = tab[size_t(l) * ip::experts + size_t(e)];
                assert(ip::entry_owner(v) == (e + l) % 4);
                assert(ip::entry_local(v) == (ip::entry_owner(v) == r ? next++ : -1));
                assert(f4.local(l, r, e) == ip::entry_local(v));
            }
            assert(next == 32);
        }
    }
    threw = false;
    try { (void)ip::placement_for(path.c_str(), 4, false); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    std::remove(path.c_str());
    // Sum mode: INK_TP_EXACT=0 selects partial sums on 2+ cards (not on one card, not with INK_TP_REPLICATED=1), and
    // partial sums are refused under lossless and admitted only under an explicit non-lossless mode.
    {
        EnvGuard exact("INK_TP_EXACT"), repl("INK_TP_REPLICATED");
        exact.set(nullptr);
        repl.set(nullptr);
        assert(!ip::partial_sums_selected(2) && !ip::partial_sums_selected(4));
        exact.set("0");
        assert(ip::partial_sums_selected(2) && ip::partial_sums_selected(4) && !ip::partial_sums_selected(1));
        repl.set("1");
        assert(!ip::partial_sums_selected(4));
        repl.set(nullptr);
        exact.set("1");
        assert(!ip::partial_sums_selected(4));
    }
    assert(!ip::sum_mode_error(true, true).empty());
    assert(ip::sum_mode_error(true, true).find("INK_TP_EXACT=0") != std::string::npos);
    assert(ip::sum_mode_error(true, false).empty() && ip::sum_mode_error(false, true).empty());
    assert(ip::tree_sum<4>(1.0f, 1e8f, -1e8f, 1.0f) == (1.0f + 1e8f) + (-1e8f + 1.0f));
    std::printf("[PASS] Wave-17U TP placement: INK_TP_PLACE unset = 1 (balanced) at TP=2/TP=4, 2 (16-shared) at "
                "TP=2/TP=4 exact, table file indexed in expert order; INK_TP_EXACT=0 refused under lossless\n");
}

// Runs the self-test plan on host buffers through a mapping view(reader, rank, phase) -> that rank's phase buffer;
// returns the first mismatch ("" when every job holds its expected value).
template<class View> static std::string run_selftest_plan(int tp, const std::vector<b70::ink_p2p::selftest::Job>* only,
                                                          View&& view) {
    namespace st = b70::ink_p2p::selftest;
    std::vector<std::array<std::vector<float>, 2>> buf(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r)
        for (int ph = 0; ph < 2; ++ph) buf[size_t(r)][size_t(ph)] = st::initial_region(r, ph);
    auto own = [&](int r, int ph) { return buf[size_t(r)][size_t(ph)].data(); };
    const auto stages = st::plan(tp);
    for (size_t si = 0; si < stages.size(); ++si) {
        const auto& stage = only && si == 0 ? *only : stages[si];
        if (only && si > 0) break;
        for (const auto& job : stage) {
            float v[4][st::rows];
            for (int i = 0; i < tp; ++i) {
                const auto& s = job.src[size_t(i)];
                const float* p = view(own, job.reader, s.rank, s.phase) + s.offset;
                for (size_t k = 0; k < st::rows; ++k) v[i][k] = p[k];
            }
            float* d = own(job.dst.rank, job.dst.phase) + job.dst.offset;
            for (size_t k = 0; k < st::rows; ++k)
                d[k] = b70::ink_p2p::tree_sum_n(tp, v[0][k], v[1][k], tp > 2 ? v[2][k] : 0.0f, tp > 2 ? v[3][k] : 0.0f);
        }
    }
    for (size_t si = 0; si < stages.size(); ++si) {
        const auto& stage = only && si == 0 ? *only : stages[si];
        if (only && si > 0) break;
        for (const auto& job : stage)
            if (auto err = st::check(job, own(job.dst.rank, job.dst.phase) + job.dst.offset); !err.empty()) return err;
    }
    return {};
}

static void test_tp_selftest_ordered() {
    namespace st = b70::ink_p2p::selftest;
    for (int tp : {2, 4}) {
        const auto stages = st::plan(tp);
        assert(stages.size() == 2 && stages[0].size() == size_t(tp * 2 * (1 + tp)) && stages[1].size() == size_t(tp * 2 * tp));
        for (const auto& stage : stages)
            for (const auto& job : stage) {
                assert(job.dst.rank == job.reader && job.dst.offset + st::rows <= st::region);
                for (int i = 0; i < tp; ++i) assert(job.src[size_t(i)].offset + st::rows <= st::region);
                assert(job.want > 0.0f && std::isfinite(job.want));
            }
        auto identity = [](auto& own, int, int k, int ph) { return own(k, ph); };
        assert(run_selftest_plan(tp, nullptr, identity).empty());
    }
    // TP = 4, reader 1's mappings of ranks 2 and 3 trade places: the old full-tree-only check passes (the sum of all
    // tags is permutation-invariant), the ordered pairs catch it.
    auto swapped = [](auto& own, int reader, int k, int ph) {
        if (reader == 1 && (k == 2 || k == 3)) return own(5 - k, ph);
        return own(k, ph);
    };
    std::vector<st::Job> full_only;
    const auto plan4 = st::plan(4);
    for (const auto& job : plan4[0])
        if (job.dst.offset == st::full_at()) full_only.push_back(job);
    assert(full_only.size() == 8);
    assert(run_selftest_plan(4, &full_only, swapped).empty());
    const std::string err = run_selftest_plan(4, nullptr, swapped);
    assert(err.find("rank 1 reading rank 2") != std::string::npos);
    // A mapping that reads the other phase, and a mapping that misses rank 0's kernel writes (a stale copy) are caught.
    auto phase_flip = [](auto& own, int reader, int k, int ph) { return own(k, reader == 3 && k == 0 ? 1 - ph : ph); };
    assert(!run_selftest_plan(4, nullptr, phase_flip).empty());
    std::vector<float> stale = st::initial_region(0, 0);
    auto stale_view = [&stale](auto& own, int reader, int k, int ph) {
        return reader == 2 && k == 0 && ph == 0 ? stale.data() : own(k, ph);
    };
    const std::string err2 = run_selftest_plan(4, nullptr, stale_view);
    assert(err2.find("kernel output") != std::string::npos);
    std::printf("[PASS] Wave-8V ordered peer self-test: TP=2/4 plans in bounds; a TP=4 swapped pair passes the old "
                "full-tree check and fails the ordered one; phase flips and stale peer views are caught\n");
}

static void test_exchange_book() {
    using Book = b70::ink_p2p::ExchangeBook;
    Book book;
    std::vector<std::unique_ptr<char[]>> heap;
    int allocs = 0, frees = 0;
    auto alloc = [&](size_t b) -> void* { ++allocs; heap.emplace_back(new char[b]); return heap.back().get(); };
    auto release = [&](void*) { ++frees; };
    const auto a = book.lease(0, 100, alloc, release);
    const auto b = book.lease(0, 50, alloc, release);
    assert(a.ptr && a.fresh && a.bytes == 100 && b.ptr && b.fresh && b.ptr != a.ptr);
    assert(book.count(0) == Book::max_per_device);
    // At the bound with both busy: no lease (the caller stages through host memory), nothing freed or allocated.
    assert(!book.lease(0, 10, alloc, release).ptr && allocs == 2 && frees == 0);
    // Another card is independent.
    const auto c = book.lease(1, 10, alloc, release);
    assert(c.ptr && c.fresh && book.count(1) == 1);
    // Reuse: the smallest idle buffer that fits, not fresh, same pointer.
    book.give_back(a.ptr);
    book.give_back(b.ptr);
    const auto r1 = book.lease(0, 40, alloc, release);
    assert(r1.ptr == b.ptr && !r1.fresh && r1.bytes == 50 && allocs == 3);
    const auto r2 = book.lease(0, 80, alloc, release);
    assert(r2.ptr == a.ptr && !r2.fresh);
    // Exported buffers are never freed; idle never-exported ones make room for a larger request.
    book.mark_exported(a.ptr);
    size_t bytes = 0;
    bool exported = false;
    assert(book.owns(a.ptr, &bytes, &exported) && bytes == 100 && exported);
    assert(book.owns(b.ptr, &bytes, &exported) && !exported);
    assert(!book.owns(&bytes));
    book.give_back(a.ptr);
    book.give_back(b.ptr);
    const auto big = book.lease(0, 400, alloc, release);
    assert(big.ptr && big.fresh && frees == 1 && !book.owns(b.ptr) && book.owns(a.ptr) && book.count(0) == 2);
    // Two exported buffers at the bound, none fitting: no lease and nothing freed (the export stays valid).
    book.mark_exported(big.ptr);
    book.give_back(big.ptr);
    assert(!book.lease(0, 1000, alloc, release).ptr && frees == 1 && book.count(0) == 2);
    // A later graph reuses an exported buffer (its cached export handle) instead of exporting a new allocation.
    const auto again = book.lease(0, 300, alloc, release);
    assert(again.ptr == big.ptr && !again.fresh);
    assert(book.size() == 3 && !book.lease(-1, 8, alloc, release).ptr && !book.lease(0, 0, alloc, release).ptr);
    // No room on the card: the allocator declines and the lease fails without a book entry.
    book.give_back(again.ptr);
    Book other;
    assert(!other.lease(0, 64, [](size_t) -> void* { return nullptr; }, release).ptr && other.size() == 0);
    std::printf("[PASS] Wave-8V process-owned exchange buffers: at most %d per card, smallest-fit reuse across graphs, "
                "exported buffers kept (never re-exported), idle unexported freed for room, full pool -> host staging\n",
                Book::max_per_device);
}

static void test_cli_args() {
    namespace cli = b70::cli;
    int v = 7;
    assert(cli::parse_int("0", v) && v == 0 && cli::parse_int("-12", v) && v == -12);
    assert(cli::parse_int("2147483647", v) && v == 2147483647 && cli::parse_int("-2147483648", v) && v == INT32_MIN);
    v = 5;
    for (const char* bad : {"", "-", "+1", " 1", "1 ", "1a", "0x10", "2147483648", "-2147483649", "99999999999999999999"})
        assert(!cli::parse_int(bad, v) && v == 5);
    std::vector<int> cards{9};
    assert(cli::parse_cards("0", cards).empty() && (cards == std::vector<int>{0}));
    assert(cli::parse_cards("3,1,0,2", cards).empty() && (cards == std::vector<int>{3, 1, 0, 2}));
    for (const char* bad : {"", ",", "0,", ",1", "0,,1", "0,0", "-1", "1,-2", "a", "0;1", "1 ,2"}) {
        std::vector<int> keep{42};
        assert(!cli::parse_cards(bad, keep).empty() && (keep == std::vector<int>{42}));
    }
    assert(!cli::check_slots(0).empty() && !cli::check_slots(-3).empty() && cli::check_slots(1).empty() &&
           cli::check_slots(cli::max_slots).empty() && !cli::check_slots(cli::max_slots + 1).empty());
    using B = cli::Backend;
    for (size_t n : {size_t(1), size_t(2), size_t(4)}) {
        assert(cli::check_topology(B::InklingNative, n, 1).empty());
    }
    for (size_t n : {size_t(0), size_t(3), size_t(5), size_t(8)}) {
        assert(!cli::check_topology(B::InklingNative, n, 1).empty());
    }
    assert(cli::check_topology(B::InklingNativeWide, 1, 32).empty() && !cli::check_topology(B::InklingNativeWide, 1, 33).empty() &&
           !cli::check_topology(B::InklingNativeWide, 1, 0).empty() && !cli::check_topology(B::InklingNativeWide, 2, 4).empty());
    assert(cli::check_topology(B::Universal, 3, 1).empty() && !cli::check_topology(B::Universal, 0, 1).empty());
    assert(std::string(cli::backend_name(B::InklingNativeWide)) == "inkling2-wide-native");
    assert(std::string(cli::backend_name(B::InklingNative)) == "inkling2-native" &&
           std::string(cli::backend_name(B::Universal)) == "b70-universal");
    // Serve fields: validated whole before anything changes.
    const auto f = cli::split_fields("F 1  2\t3\r");
    assert(f.size() == 4 && f[0] == "F" && f[3] == "3");
    std::vector<int32_t> ids{7};
    assert(cli::parse_token_fields(f, 1, 10, ids).empty() && (ids == std::vector<int32_t>{1, 2, 3}));
    ids = {7};
    assert(!cli::parse_token_fields(cli::split_fields("F 1 10"), 1, 10, ids).empty() && (ids == std::vector<int32_t>{7}));
    assert(!cli::parse_token_fields(cli::split_fields("F 1 -1"), 1, 10, ids).empty());
    assert(!cli::parse_token_fields(cli::split_fields("F 1 x"), 1, 10, ids).empty() && (ids == std::vector<int32_t>{7}));
    std::vector<cli::WideTuple> w;
    assert(cli::parse_wide_fields(cli::split_fields("W 2 0:0:5 3:17:9"), 1, 4, 64, 10, w).empty() && w.size() == 2 &&
           w[1].slot == 3 && w[1].pos == 17 && w[1].tok == 9);
    for (const char* bad : {"W", "W 0", "W 5 0:0:1 1:0:1 2:0:1 3:0:1 4:0:1", "W 2 0:0:1", "W 1 0:0", "W 1 0:0:1:2",
                            "W 1 a:0:1", "W 1 4:0:1", "W 1 0:64:1", "W 1 0:-1:1", "W 1 0:0:10", "W 2 1:0:1 1:3:2",
                            "W x 0:0:1"}) {
        std::vector<cli::WideTuple> keep(1);
        assert(!cli::parse_wide_fields(cli::split_fields(bad), 1, 4, 64, 10, keep).empty() && keep.size() == 1);
    }
    std::printf("[PASS] Wave-8V b70_engine arguments: strict integers, --cards (empty/duplicate/negative/garbage refused), "
                "--slots 1..%d, Inkling topologies per backend, serve F/W fields validated before any change\n",
                cli::max_slots);
}

} // namespace wave8v

static void test_wave8v_tracka_fixes() {
    wave8v::test_gpt4o_classes_and_utf8();
    wave8v::test_gpt4o_split_matches_std_regex();
    wave8v::test_inkling_chat_template();
    wave8v::test_inkling_tokenizer_live();
    wave8v::test_tp_placement_and_sum_mode();
    wave8v::test_tp_selftest_ordered();
    wave8v::test_exchange_book();
    wave8v::test_cli_args();
}

// ---- Wave-8W Codex audit fixes (host-only parts) -------------------------------------------------------------------
namespace wave8w {
namespace st = b70::ink_state;
namespace fs = std::filesystem;

static fs::path scratch_dir(const char* tag) {
    const fs::path d = fs::temp_directory_path() / (std::string("b70-w8w-") + tag + "-" + std::to_string(::getpid()));
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}
static bool throws_with(const std::function<void()>& f, const char* what) {
    try {
        f();
    } catch (const std::exception& e) {
        if (std::strstr(e.what(), what)) return true;
        std::fprintf(stderr, "    unexpected message: %s (wanted '%s')\n", e.what(), what);
        return false;
    }
    std::fprintf(stderr, "    no exception (wanted '%s')\n", what);
    return false;
}
static size_t temp_files(const fs::path& d) {
    size_t n = 0;
    for (const auto& e : fs::directory_iterator(d))
        if (e.path().filename().string().find(".tmp.") != std::string::npos) ++n;
    return n;
}

static void test_xxh64() {
    assert(st::Xxh64::of("", 0) == 0xEF46DB3751D8E999ull);
    assert(st::Xxh64::of("abc", 3) == 0x44BC2CF5AD770999ull);
    std::vector<uint8_t> buf(1000);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = uint8_t((i * 31 + 7) & 0xff);
    // Reference values from the system libxxhash (XXH64(buf, n, seed)).
    struct V { size_t n; uint64_t seed, want; };
    for (const V v : {V{1000, 0, 0x99594f4828043d35ull}, V{1000, 12345, 0xcbd42ae414e71a03ull}, V{31, 0, 0x4a74f3a1a39ad4a1ull},
                      V{32, 0, 0x8d57d6a4671cc43dull}, V{33, 7, 0x338dacb2402dbbbfull}, V{100, 0, 0xefa0ad2d3e70c151ull}}) {
        assert(st::Xxh64::of(buf.data(), v.n, v.seed) == v.want);
        // Streaming in uneven pieces gives the same digest.
        for (size_t piece : {size_t(1), size_t(5), size_t(31), size_t(33), size_t(64)}) {
            st::Xxh64 x(v.seed);
            for (size_t at = 0; at < v.n; at += piece) x.update(buf.data() + at, std::min(piece, v.n - at));
            assert(x.digest() == v.want);
        }
    }
    // sample_bytes: small tensors whole, large ones by size + four windows; a changed sampled byte changes the id.
    std::vector<uint8_t> big(1 << 16, 3);
    st::Xxh64 a, b;
    st::sample_bytes(a, big.data(), big.size());
    big[big.size() / 3 + 7] ^= 1;
    st::sample_bytes(b, big.data(), big.size());
    assert(a.digest() != b.digest());
    st::Xxh64 c, d;
    st::sample_bytes(c, big.data(), big.size());
    st::sample_bytes(d, big.data(), big.size() - 1);
    assert(c.digest() != d.digest());
    const float nanf = std::numeric_limits<float>::quiet_NaN();
    const float r1[] = {nanf, 1.0f, 3.0f, 3.0f, 2.0f};
    const float r2[] = {nanf, nanf};
    const float r3[] = {-std::numeric_limits<float>::infinity(), -1.0f};
    assert(st::argmax_row(r1, 5) == 2 && st::argmax_row(r2, 2) == 0 && st::argmax_row(r3, 2) == 1);
    std::printf("[PASS] Wave-8W XXH64 (libxxhash vectors, streaming), sampled weight identity, head arg-max (NaN, ties)\n");
}

// A small state: 3 applications (0 full attention, 1 and 2 windowed by 2), 8-wide KV, 16-entry vocabulary, a drafter
// context of 3 tap rows of 4 floats, 5 positions with two picture rows.
static st::Geometry small_geometry() {
    st::Geometry g;
    g.model_id = 0x1111; g.arith_id = 0x2222; g.applications = 3; g.kv_width = 8; g.conv_stride = 5; g.vocab = 16;
    g.fcat = 4; g.tap_window = 3;
    g.keep[0] = UINT64_MAX; g.keep[1] = 2; g.keep[2] = 2;
    return g;
}
static st::State small_state(const st::Geometry& g, int32_t salt) {
    st::State s;
    std::memcpy(s.h.magic, st::file_magic, 8);
    s.h.model_id = g.model_id; s.h.arith_id = g.arith_id; s.h.n = 5; s.h.applications = g.applications;
    s.h.kv_width = g.kv_width; s.h.conv_stride = g.conv_stride; s.h.vocab = g.vocab; s.h.fcat = g.fcat;
    s.h.tap_count = 3; s.h.picture_count = 2;
    s.h.count[0] = 5; s.h.count[1] = 2; s.h.count[2] = 2;
    s.tokens = {1 + salt % 8, 2, st::picture_id0, st::picture_id0 + 1, 3};
    s.pictures = {{2, 0xAAAA0000ull + uint64_t(salt)}, {3, 0xBBBB}};
    s.logits.resize(16);
    for (int i = 0; i < 16; ++i) s.logits[size_t(i)] = float((i * 7 + salt) % 16) * 0.5f;
    s.h.next = st::argmax_row(s.logits.data(), 16);
    s.conv.resize(15);
    for (size_t i = 0; i < 15; ++i) s.conv[i] = float(i) * 0.25f - float(salt);
    s.kv.resize(s.kv_halfs());
    for (size_t i = 0; i < s.kv.count; ++i) s.kv[i] = uint16_t(i * 13 + size_t(salt));
    s.taps.resize(12);
    for (size_t i = 0; i < 12; ++i) s.taps[i] = float(i) + 0.5f * float(salt);
    return s;
}
static bool same_state(const st::State& a, const st::State& b) {
    auto eq = [](const auto& x, const auto& y) {
        return x.count == y.count && (x.count == 0 || std::memcmp(x.data(), y.data(), x.count * sizeof(x[0])) == 0);
    };
    return a.h.n == b.h.n && a.h.next == b.h.next && a.tokens == b.tokens && a.pictures == b.pictures &&
           std::memcmp(a.h.count, b.h.count, sizeof(a.h.count)) == 0 && eq(a.logits, b.logits) && eq(a.conv, b.conv) &&
           eq(a.kv, b.kv) && eq(a.taps, b.taps);
}
static void patch_file(const fs::path& p, uint64_t off, uint8_t xor_mask) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(std::streamoff(off));
    char c = 0;
    f.read(&c, 1);
    c = char(uint8_t(c) ^ xor_mask);
    f.seekp(std::streamoff(off));
    f.write(&c, 1);
}

static void test_state_file() {
    const fs::path dir = scratch_dir("state");
    const st::Geometry g = small_geometry();
    const st::State s = small_state(g, 0);
    assert(s.kv_halfs() == 2 * (5 + 2 + 2) * 8);
    const std::string path = (dir / "p.inkn").string();
    const size_t wrote = st::save_file(s, path);
    assert(wrote == st::state_bytes(s.h) && wrote == s.bytes() && fs::file_size(path) == wrote);
    assert(temp_files(dir) == 0);
    const st::State r = st::load_file(path, g, 5);
    assert(same_state(s, r));
    assert(std::memcmp(r.h.magic, "INKN0002", 8) == 0 && r.h.header_digest != 0 && r.h.payload_digest != 0);
    assert(st::file_tokens(path, g, 5) == s.tokens);
    assert(st::file_tokens(path, g, 4).empty());
    assert(throws_with([&] { (void)st::load_file(path, g, 4); }, "context is too small"));
    // A state is reused by requests that start with its tokens: equal length included, shorter or different not.
    assert(r.fits(s.tokens));
    std::vector<int32_t> longer = s.tokens;
    longer.push_back(9);
    assert(r.fits(longer) && !r.fits(std::vector<int32_t>(s.tokens.begin(), s.tokens.end() - 1)));
    longer[0] = 7;
    assert(!r.fits(longer));
    // Another model, arithmetic or geometry is refused.
    auto with = [&](auto&& edit) { st::Geometry w = g; edit(w); return w; };
    assert(throws_with([&] { (void)st::load_file(path, with([](st::Geometry& w) { w.model_id ^= 1; }), 5); }, "another model"));
    assert(throws_with([&] { (void)st::load_file(path, with([](st::Geometry& w) { w.arith_id ^= 1; }), 5); }, "another arithmetic"));
    assert(throws_with([&] { (void)st::load_file(path, with([](st::Geometry& w) { w.vocab = 32; }), 5); }, "engine geometry"));
    assert(throws_with([&] { (void)st::load_file(path, with([](st::Geometry& w) { w.kv_width = 16; }), 5); }, "engine geometry"));
    assert(throws_with([&] { (void)st::load_file(path, with([](st::Geometry& w) { w.tap_window = 4; }), 5); }, "drafter context"));
    assert(throws_with([&] { (void)st::load_file(path, with([](st::Geometry& w) { w.fcat = 0; }), 5); }, "drafter context"));
    assert(throws_with([&] { (void)st::load_file(path, with([](st::Geometry& w) { w.keep[1] = 3; }), 5); }, "position count"));
    // Corruption anywhere is refused: header bytes, payload bytes, the magic, a short or long file.
    const std::vector<char> good = [&] {
        std::ifstream f(path, std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(f), {});
    }();
    auto reset = [&] { std::ofstream(path, std::ios::binary | std::ios::trunc).write(good.data(), std::streamsize(good.size())); };
    patch_file(path, offsetof(st::Header, conv_stride), 0x01);
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "header checksum"));
    reset();
    patch_file(path, offsetof(st::Header, reserved), 0x01);
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "header checksum"));
    reset();
    patch_file(path, 7, 0x03);   // INKN0002 -> INKN0001
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "magic INKN0002"));
    reset();
    // Payload bytes: a token still in the vocabulary (1 -> 0), a picture digest, the middle (KV), the last tap byte.
    for (const auto& [off, mask] : {std::pair<uint64_t, uint8_t>{sizeof(st::Header), 0x01},
                                   std::pair<uint64_t, uint8_t>{sizeof(st::Header) + 20 + 8, 0x40},
                                   std::pair<uint64_t, uint8_t>{sizeof(st::Header) + (good.size() - sizeof(st::Header)) / 2, 0x40},
                                   std::pair<uint64_t, uint8_t>{good.size() - 1, 0x40}}) {
        patch_file(path, off, mask);
        assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "payload checksum"));
        reset();
    }
    // A token pushed out of the vocabulary or a picture slot moved is refused before the large buffers are allocated.
    patch_file(path, sizeof(st::Header) + 4, 0x40);
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "outside the vocabulary"));
    reset();
    patch_file(path, sizeof(st::Header) + 20, 0x01);
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "picture slots do not match"));
    reset();
    fs::resize_file(path, good.size() - 1);
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "size does not match"));
    reset();
    std::ofstream(path, std::ios::binary | std::ios::app).put('\0');
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "size does not match"));
    fs::resize_file(path, 100);
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "shorter than its header"));
    reset();
    assert(same_state(s, st::load_file(path, g, 5)));
    // A saved pick that is not the arg-max of the saved logits row (consistent checksums) is refused on load.
    st::State bad = small_state(g, 0);
    bad.h.next = (bad.h.next + 1) % 16;
    st::save_file(bad, path);
    assert(throws_with([&] { (void)st::load_file(path, g, 5); }, "arg-max"));
    // Tokens and picture slots must agree; inconsistent states are never written.
    std::vector<st::PictureSlot> pics = s.pictures;
    assert(st::tokens_error(s.tokens, pics, 16).empty());
    assert(!st::tokens_error(s.tokens, {pics[0]}, 16).empty());
    pics[1].pos = 4;
    assert(!st::tokens_error(s.tokens, pics, 16).empty());
    assert(!st::tokens_error({1, 16}, {}, 16).empty() && !st::tokens_error({-1}, {}, 16).empty());
    assert(!st::tokens_error({1}, {{0, 1}}, 16).empty());
    st::State wrong = small_state(g, 0);
    wrong.tokens[4] = 99;
    assert(throws_with([&] { st::save_file(wrong, path); }, "outside the vocabulary"));
    wrong = small_state(g, 0);
    wrong.kv.resize(wrong.kv.count - 1);
    assert(throws_with([&] { st::save_file(wrong, path); }, "nothing consistent"));
    assert(temp_files(dir) == 0);
    // Header checks without a file.
    st::Header h = s.h;
    assert(st::header_error(h, g, 5, false).empty());
    h.next = 16;
    assert(st::header_error(h, g, 5, false) == "invalid next token");
    h = s.h; h.next = -1;
    assert(st::header_error(h, g, 5, false) == "invalid next token");
    h = s.h; h.n = 0;
    assert(st::header_error(h, g, 5, false) == "holds no positions");
    h = s.h; h.count[5] = 1;
    assert(st::header_error(h, g, 5, false) == "invalid position count");
    h = s.h; h.count[0] = 6;
    assert(st::header_error(h, g, 6, false) == "invalid position count");
    h = s.h; h.picture_count = 6;
    assert(st::header_error(h, g, 5, false) == "invalid picture count");
    h = s.h; h.tap_count = 2;
    assert(st::header_error(h, g, 5, false) == "invalid drafter context geometry");
    h = s.h; h.tap_count = 0;
    assert(st::header_error(h, g, 5, false) == "invalid drafter context geometry");   // fcat without taps
    h = s.h; h.tap_count = 0; h.fcat = 0;
    assert(st::header_error(h, g, 5, false).empty());                                // a state without drafter context
    h = s.h; h.n = UINT64_MAX / 2; h.count[0] = h.n;
    assert(st::state_bytes(h) == 0);
    h = s.h; h.applications = 65;
    assert(st::state_bytes(h) == 0);
    fs::remove_all(dir);
    std::printf("[PASS] Wave-8W INKN0002: round trip bit for bit, equal-length reuse, model/arithmetic/geometry/tap/"
                "count refusal, header+payload checksums, short/long/old-magic files, saved pick = arg-max, token/"
                "picture-slot agreement\n");
}

static void test_atomic_save_and_nonregular() {
    const fs::path dir = scratch_dir("atomic");
    const st::Geometry g = small_geometry();
    const std::string path = (dir / "shared.inkn").string();
    // Concurrent writers of the same path: every published file is one writer's whole state.
    std::vector<st::State> states;
    for (int w = 0; w < 4; ++w) states.push_back(small_state(g, w + 1));
    std::atomic<int> failures{0};
    std::vector<std::thread> ts;
    for (int w = 0; w < 4; ++w)
        ts.emplace_back([&, w] {
            for (int i = 0; i < 25; ++i) {
                try { st::save_file(states[size_t(w)], path); } catch (...) { ++failures; }
            }
        });
    std::atomic<bool> done{false};
    std::atomic<int> reads{0}, bad_reads{0};
    std::thread reader([&] {
        while (!done) {
            try {
                const st::State r = st::load_file(path, g, 5);
                bool one = false;
                for (const auto& s : states) one = one || same_state(s, r);
                if (!one) ++bad_reads;
                ++reads;
            } catch (const std::exception& e) {
                if (!std::strstr(e.what(), "No such file")) ++bad_reads;
            }
        }
    });
    for (auto& t : ts) t.join();
    done = true;
    reader.join();
    assert(failures == 0 && bad_reads == 0);
    const st::State last = st::load_file(path, g, 5);
    bool whole = false;
    for (const auto& s : states) whole = whole || same_state(s, last);
    assert(whole && temp_files(dir) == 0);
    // A failed publish (the target is a directory) leaves no temporary file behind.
    const fs::path blocked = dir / "blocked";
    fs::create_directories(blocked / "inside");
    assert(throws_with([&] { st::save_file(states[0], blocked.string()); }, "rename failed"));
    assert(temp_files(dir) == 0 && fs::is_directory(blocked));
    // A missing directory fails before anything is written.
    assert(throws_with([&] { st::save_file(states[0], (dir / "no" / "x.inkn").string()); }, "temporary file"));
    // Non-regular inputs are refused at once, never waited on: a FIFO with no writer, a directory, a device.
    const std::string fifo = (dir / "pipe").string();
    assert(::mkfifo(fifo.c_str(), 0600) == 0);
    const auto t0 = std::chrono::steady_clock::now();
    assert(throws_with([&] { (void)st::load_file(fifo, g, 5); }, "not a regular file"));
    assert(st::file_tokens(fifo, g, 5).empty());
    assert(throws_with([&] { (void)b70::ink_vision::read_rgb_file(fifo, 12); }, "not a regular file"));
    assert(throws_with([&] { (void)st::load_file(dir.string(), g, 5); }, "not a regular file"));
    assert(throws_with([&] { (void)b70::ink_vision::read_rgb_file(dir.string(), 12); }, "not a regular file"));
    assert(throws_with([&] { (void)st::load_file("/dev/zero", g, 5); }, "not a regular file"));
    assert(throws_with([&] { (void)b70::ink_vision::read_rgb_file("/dev/zero", 12); }, "not a regular file"));
    assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
    // RGB files: exactly w x h x 3 bytes, shorter and longer refused.
    const std::string rgb = (dir / "img.rgb").string();
    {
        std::ofstream f(rgb, std::ios::binary);
        for (int i = 0; i < 12; ++i) f.put(char(i * 17));
    }
    const std::vector<uint8_t> px = b70::ink_vision::read_rgb_file(rgb, 12);
    assert(px.size() == 12 && px[0] == 0 && px[11] == uint8_t(11 * 17));
    assert(throws_with([&] { (void)b70::ink_vision::read_rgb_file(rgb, 13); }, "holds 12 bytes"));
    assert(throws_with([&] { (void)b70::ink_vision::read_rgb_file(rgb, 11); }, "holds 12 bytes"));
    assert(throws_with([&] { (void)b70::ink_vision::read_rgb_file((dir / "none.rgb").string(), 12); }, "cannot open"));
    fs::remove_all(dir);
    std::printf("[PASS] Wave-8W atomic saves (4 writers x 25 + a reader: %d whole reads, 0 torn, no temp files; failed "
                "publish cleans up), FIFO/directory/device refused without blocking, RGB exact size\n", reads.load());
}

static void test_image_geometry() {
    using b70::ink_vision::check_image_geometry;
    const auto a = check_image_geometry(1, 1, 1);
    assert(a.rows == 1 && a.nx == 40 && a.ny == 40 && a.wp == 2 && a.hp == 2 && a.rgb_bytes == 3);
    const auto b = check_image_geometry(640, 640, 4096);
    assert(b.rows == 256 && b.nx == 640 && b.wp == 32 && b.rgb_bytes == 640u * 640u * 3u);
    const auto c = check_image_geometry(41, 80, 4);
    assert(c.rows == 4 && c.nx == 80 && c.ny == 80);
    const auto d = check_image_geometry(40 * 4096, 1, 4096);
    assert(d.rows == 4096 && d.rgb_bytes == size_t(40) * 4096 * 3);
    assert(check_image_geometry(2560, 2560, 4096).rows == 4096);
    auto bad = [](int64_t w, int64_t h, int64_t m) {
        try { (void)check_image_geometry(w, h, m); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    assert(bad(41, 40, 1) && bad(40 * 4096 + 1, 1, 4096) && bad(2561, 2560, 4096));
    assert(bad(1, 1, 0) && bad(1, 1, -1) && bad(1, 1, 4097) && bad(0, 1, 16) && bad(1, 0, 16) && bad(-40, 40, 16));
    const int64_t big = std::numeric_limits<int64_t>::max();
    assert(bad(big, 1, 4096) && bad(1, big, 4096) && bad(big, big, 4096) && bad(int64_t(1) << 31, int64_t(1) << 31, 4096));
    assert(bad(int64_t(1) << 33, 40, 4096) && bad(std::numeric_limits<int64_t>::min(), 1, 4096));
    std::printf("[PASS] Wave-8W image geometry: one 64-bit check (rows 1..4096, 40-pixel groups, no overflow at INT64 "
                "extremes) before any allocation\n");
}

static void test_head_lanes_and_tp_heads() {
    using namespace b70::inkling_ops;
    static_assert(head_lanes_cells(1, 2304) == 0 && head_lanes_cells(2, 2304) == 2 * 5 * 512);
    static_assert(head_lanes_cells(8, 2304) == 20480 && head_lanes_cells(9, 2304) == 36864);
    static_assert(head_lanes_cells(16, 2304) == 36864 && head_lanes_cells(17, 2304) == 73728);
    static_assert(head_lanes_cells(32, 2304) == 73728 && head_lanes_cells(33, 2304) == 0 && head_lanes_cells(0, 2304) == 0);
    static_assert(head_lanes_cells(8, 1024) == 8 * 2 * 512 && head_lanes_cells(12, 1024) == 1024 * 16);
    static_assert(head_lanes_capacity(8, 2304) == 20480 && head_lanes_capacity(32, 2304) == 73728);
    static_assert(head_lanes_capacity(1000, 2304) == 73728 && head_lanes_capacity(1, 2304) == 0);
    // The capacity covers every M up to its max_m (cells grow with M within each regime but jump between them).
    for (int cols : {512, 1024, 2304, 4096})
        for (int mx = 1; mx <= 40; ++mx)
            for (int m = 1; m <= std::min(mx, 32); ++m) assert(head_lanes_cells(m, cols) <= head_lanes_capacity(mx, cols));
    float scratch[1];
    // The old graph buffer (sized for M <= 8) must not be handed to an M = 9..32 head: nullptr (scratch-free path).
    for (int m = 9; m <= 32; ++m) assert(head_lanes_for(scratch, head_lanes_capacity(8, 2304), m, 2304) == nullptr);
    for (int m = 1; m <= 32; ++m) assert(head_lanes_for(scratch, head_lanes_capacity(32, 2304), m, 2304) == scratch);
    assert(head_lanes_for<float>(nullptr, 1 << 20, 4, 2304) == nullptr);
    using b70::ink_p2p::tp_heads_error;
    for (const char* ok : {static_cast<const char*>(nullptr), "", "0", "1", "full"}) assert(tp_heads_error(ok).empty());
    for (const char* no : {"2", "bogus", "FULL", " 1", "1 ", "01", "-1", "true"}) {
        const std::string e = tp_heads_error(no);
        assert(e.rfind("INK_TP_HEADS=", 0) == 0 && e.find("expected 0, 1 or full") != std::string::npos);
    }
    std::printf("[PASS] Wave-8W head scratch: head_lanes_cells per regime (M 2..8 lanes, 9..16 and 17..32 tiles), "
                "capacity covers every M, undersized buffers fall back to nullptr; INK_TP_HEADS validation\n");
}
} // namespace wave8w

static void test_wave8w_codex_fixes() {
    wave8w::test_xxh64();
    wave8w::test_state_file();
    wave8w::test_atomic_save_and_nonregular();
    wave8w::test_image_geometry();
    wave8w::test_head_lanes_and_tp_heads();
}

// Wave-8X Track B: the fused GDN step's host plan. The fused kernel owns every Q/K conv channel exactly once only when
// each local K head is read by the same number (>= 1) of local V heads; otherwise the graph keeps the unfused chain.
static void test_wave8x_gdn_fused_plan() {
    using b70::gdn_fused::k_head_of;
    using b70::gdn_fused::uniform_readers_per_k;
    using b70::gdn_fused::slm_floats;
    // HF-grouped Qwen4 (H_k = 16, H_v = 32, 2 V heads per K head): V heads 2k and 2k+1 read K head k.
    for (int h = 0; h < 32; ++h) assert(k_head_of(h, 16, 0, 2) == h / 2);
    // Tiled layout: V head h reads K head (offset + h) mod H_k.
    for (int h = 0; h < 32; ++h) assert(k_head_of(h, 16, 0, 0) == h % 16);
    assert(k_head_of(3, 8, 16, 0) == 3 && k_head_of(3, 8, 16, 2) == 1);   // (16 + 3) mod 8, ((16 + 3) / 2) mod 8
    // TP = 1 / 2 / 4 with Q/K head sharding (local offset 0): two readers per local K head, grouped or tiled.
    for (int tp : {1, 2, 4}) {
        assert(uniform_readers_per_k(16 / tp, 32 / tp, 0, 2) == 2);
        assert(uniform_readers_per_k(16 / tp, 32 / tp, 0, 0) == 2);
    }
    assert(uniform_readers_per_k(16, 16, 0, 0) == 1);   // H_v == H_k: one reader, no arrival counter needed
    assert(uniform_readers_per_k(16, 16, 0, 1) == 1);
    // TP = 2 without Q/K sharding: rank 1 holds all 16 K heads but its V heads 16..31 read only K heads 8..15.
    assert(uniform_readers_per_k(16, 16, 16, 2) == 0);
    assert(uniform_readers_per_k(16, 16, 0, 2) == 0);
    // Tiled, uneven: 24 V heads over 16 K heads gives 2 readers to K heads 0..7 and 1 to 8..15.
    assert(uniform_readers_per_k(16, 24, 0, 0) == 0);
    // Degenerate geometry is refused, never divided by.
    assert(uniform_readers_per_k(0, 32, 0, 2) == 0 && uniform_readers_per_k(16, 0, 0, 2) == 0);
    assert(uniform_readers_per_k(16, 32, -1, 2) == 0);
    assert(uniform_readers_per_k(16, 32, 0, -2) == 0);
    // SLM plan: 7 M*S row arrays + norm weights + FWHT signs + decay/beta + L2 partials; the largest fused tile
    // (S = 128, M = kMaxRows = 16) stays inside the 64 KiB work-group SLM limit.
    assert(slm_floats(128, 1) == 7 * 128 + 256 + 2 + 2 * 8);
    assert(slm_floats(128, 16) == 14880);
    assert(slm_floats(128, b70::gdn_fused::kMaxRows) * sizeof(float) + sizeof(int) <= 64 * 1024);
    assert(slm_floats(64, 16) == 7 * 16 * 64 + 128 + 32 + 2 * 16 * 4);
    std::printf("[PASS] Wave-8X fused GDN plan: grouped/tiled K-head mapping, uniform readers per K head at TP 1/2/4 "
                "(0 = keep the unfused chain), SLM tile <= 64 KiB at M = 16\n");
}

// Wave-8X Codex audit fixes (P2): 64-bit head arithmetic, the init-time Plan (validated once, no per-launch census),
// direct-launch argument checks (offsets, minimum strides, counters) and the per-row DDTree plan check.
namespace wave8x {
using b70::gdn_fused::Plan;
using b70::gdn_fused::StepArgs;
using b70::gdn_fused::WideArgs;
using wave8w::throws_with;

static void test_overflow_safe_heads() {
    using b70::gdn_fused::k_head_of;
    using b70::gdn_fused::uniform_readers_per_k;
    // Codex's case: hv_offset + h_v used to overflow int on the second V head (UB; UBSAN catches a regression).
    assert(uniform_readers_per_k(3, 3, INT_MAX, 0) == 1);
    for (int h = 0; h < 3; ++h)
        assert(k_head_of(h, 3, INT_MAX, 0) == static_cast<int>((static_cast<int64_t>(INT_MAX) + h) % 3));
    assert(k_head_of(INT_MAX, 7, INT_MAX, 0) == static_cast<int>((2LL * INT_MAX) % 7));
    assert(k_head_of(INT_MAX, 7, INT_MAX, 5) == static_cast<int>(((2LL * INT_MAX) / 5) % 7));
    assert(uniform_readers_per_k(4, 8, INT_MAX - 3, 2) == 2);   // ((2^31 - 4 + h) / 2) mod 4 is uniform
    // Plan::make rejects instead of dividing by zero or narrowing an overflowed width.
    assert(!Plan::make(128, 0, 32, 0, 2).fusable());
    assert(!Plan::make(128, 16, 0, 0, 2).fusable());
    assert(!Plan::make(128, -16, 32, 0, 2).fusable());
    assert(!Plan::make(128, 16, 32, -1, 2).fusable());
    assert(!Plan::make(128, 16, 32, 0, -2).fusable());
    assert(!Plan::make(96, 16, 32, 0, 2).fusable() && !Plan::make(65, 16, 32, 0, 2).fusable());
    // Widths: 2 * H_k * S + H_v * S must fit in int. H_k = H_v = 2^23: 3 * 2^30 > INT_MAX.
    assert(!Plan::make(128, 1 << 23, 1 << 23, 0, 0).fusable());
    // 2^21 + 2^21 heads: 3 * 2^28 = 805,306,368 channels fits (and 64 * H_k fits): accepted, 1 reader.
    {
        const Plan p = Plan::make(128, 1 << 21, 1 << 21, 0, 0);
        assert(p.fusable() && p.readers_per_k() == 1 && p.conv_dim() == 3 * (1 << 28));
        assert(p.counters_needed(64) == 0u);   // one reader: no counters
    }
    std::printf("[PASS] Wave-8X fused GDN: overflow-free hv_offset + h_v (INT_MAX offsets == 64-bit reference), zero / negative heads and "
                "overflowing widths rejected before any division or narrowing\n");
}

static void test_plan() {
    // Qwen4-35B-A3B TP = 1 grouped: 16 K heads, 32 V heads, 2 readers.
    const Plan p = Plan::make(128, 16, 32, 0, 2);
    assert(p.fusable() && p.readers_per_k() == 2 && p.S() == 128 && p.H_k() == 16 && p.H_v() == 32);
    assert(p.hv_offset() == 0 && p.hf_v_per_k() == 2);
    assert(p.qk_dim() == 2048 && p.v_dim() == 4096 && p.conv_dim() == 8192);
    // Counters: one row per configured slot (graph: wide_slots); chain launches need one row.
    assert(p.counters_needed(1) == 16u && p.counters_needed(8) == 128u && p.counters_needed(0) == 0u);
    // TP = 2 / 4 with Q/K sharding, S = 64.
    const Plan p2 = Plan::make(64, 4, 8, 0, 0);
    assert(p2.fusable() && p2.readers_per_k() == 2 && p2.conv_dim() == 2 * 256 + 512);
    // Not uniform -> not fusable (graph keeps the chain), default plan not fusable.
    assert(!Plan::make(128, 16, 16, 16, 2).fusable());
    assert(!Plan{}.fusable() && Plan{}.readers_per_k() == 0 && Plan{}.counters_needed(64) == 0u);
    // A plan's readers_per_k is the census result (the launch never recounts).
    for (int tp : {1, 2, 4})
        for (int hf : {0, 2})
            assert(Plan::make(128, 16 / tp, 32 / tp, 0, hf).readers_per_k() ==
                   b70::gdn_fused::uniform_readers_per_k(16 / tp, 32 / tp, 0, hf));
    std::printf("[PASS] Wave-8X fused GDN Plan: built once per rank (S, heads, offset, layout, readers, widths), "
                "counters = rows x K heads only when 2+ readers\n");
}

static float g_dummy[4];
static uint32_t g_ctr[64 * 16];

static StepArgs good_step(const Plan& p, int M) {
    StepArgs a;
    a.qkvz_in = g_dummy; a.in_row_stride = p.conv_dim() + p.v_dim(); a.conv_w = g_dummy;
    a.conv_state = g_dummy; a.g = g_dummy; a.beta = g_dummy;
    a.z_base = g_dummy; a.z_row_stride = p.conv_dim() + p.v_dim(); a.z_col_offset = p.conv_dim();
    a.ssm_norm = g_dummy; a.ssm_state = g_dummy; a.norm_out = g_dummy;
    a.M = M; a.eps = 1e-6f; a.qk_arrive = g_ctr; a.qk_arrive_count = static_cast<size_t>(p.H_k());
    return a;
}
static WideArgs good_wide(const Plan& p, int B) {
    WideArgs a;
    a.qkvz_in = g_dummy; a.in_row_stride = p.conv_dim() + p.v_dim(); a.conv_w = g_dummy;
    a.conv_state = g_dummy; a.conv_slot_stride = static_cast<size_t>(p.conv_dim()) * 3;
    a.g = g_dummy; a.beta = g_dummy; a.z_base = g_dummy; a.z_row_stride = p.conv_dim() + p.v_dim();
    a.z_col_offset = p.conv_dim(); a.ssm_norm = g_dummy; a.ssm_state = g_dummy;
    a.ssm_slot_stride = static_cast<size_t>(p.H_v()) * p.S() * p.S(); a.norm_out = g_dummy;
    static int32_t slots[64], pos[64];
    a.d_slots = slots; a.d_pos = pos; a.B = B; a.eps = 1e-6f;
    a.qk_arrive = g_ctr; a.qk_arrive_count = static_cast<size_t>(B) * p.H_k();
    return a;
}

static void test_launch_checks() {
    using b70::gdn_fused::check_step_args;
    using b70::gdn_fused::check_wide_args;
    const Plan p = Plan::make(128, 16, 32, 0, 2);
    const Plan p1 = Plan::make(128, 16, 16, 0, 0);   // one reader per K head: counters optional
    // The graph's two z layouts both pass: fused qkv_z rows (z after conv) and a separate z buffer.
    for (int M = 1; M <= b70::gdn_fused::kMaxRows; ++M) check_step_args(p, good_step(p, M), 128);
    {
        StepArgs a = good_step(p, 4);
        a.in_row_stride = p.conv_dim(); a.z_row_stride = p.v_dim(); a.z_col_offset = 0;
        check_step_args(p, a, 128);
        a.qk_arrive = nullptr; a.qk_arrive_count = 0;
        check_step_args(p1, a, 128);
    }
    auto bad_step = [&](const char* what, auto&& mutate, const Plan& pl = Plan::make(128, 16, 32, 0, 2), int S = 128) {
        StepArgs a = good_step(pl.fusable() ? pl : Plan::make(128, 16, 32, 0, 2), 4);
        mutate(a);
        assert(throws_with([&] { check_step_args(pl, a, S); }, what));
    };
    bad_step("fusable plan", [](StepArgs&) {}, Plan{});
    bad_step("fusable plan", [](StepArgs&) {}, Plan::make(128, 16, 32, 0, 2), 64);   // plan S != launch S
    bad_step("bad row count", [](StepArgs& a) { a.M = 0; });
    bad_step("bad row count", [](StepArgs& a) { a.M = 17; });
    bad_step("missing buffer", [](StepArgs& a) { a.ssm_norm = nullptr; });
    bad_step("arrival counters", [](StepArgs& a) { a.qk_arrive = nullptr; });
    bad_step("arrival counters", [](StepArgs& a) { a.qk_arrive_count = 15; });
    bad_step("input row stride", [&](StepArgs& a) { a.in_row_stride = p.conv_dim() - 1; });
    bad_step("negative z column offset", [](StepArgs& a) { a.z_col_offset = -1; });
    bad_step("z row stride", [&](StepArgs& a) { a.z_row_stride = a.z_col_offset + p.v_dim() - 1; });
    bad_step("z row stride", [&](StepArgs& a) { a.z_col_offset = INT_MAX; a.z_row_stride = INT_MAX; });
    bad_step("conv slab stride", [&](StepArgs& a) { a.conv_snap_stride = static_cast<size_t>(p.conv_dim()) * 3 - 1; });
    bad_step("SSM slab stride", [&](StepArgs& a) { a.ssm_snap_stride = 32u * 128u * 128u - 1u; });
    bad_step("negative ring", [](StepArgs& a) { a.conv_ring_n = -2; });
    bad_step("bad conv ring", [](StepArgs& a) { a.conv_ring_n = 4; a.conv_ring_active = 4; });
    bad_step("bad conv ring", [](StepArgs& a) { a.conv_ring_n = 4; a.conv_ring_active = -1; });
    bad_step("bad SSM ring", [](StepArgs& a) { a.ssm_ring_n = 3; a.ssm_ring_active = 3; });
    {   // An SSM ring index is ignored (and not checked) when the final state goes to final_only_dst (DC-GDN).
        StepArgs a = good_step(p, 4);
        a.ssm_ring_n = 3; a.ssm_ring_active = 7; a.final_only_dst = g_dummy;
        check_step_args(p, a, 128);
        a.conv_ring_n = 8; a.conv_ring_active = 7; a.conv_snap_stride = static_cast<size_t>(p.conv_dim()) * 3;
        check_step_args(p, a, 128);
    }
    const int8_t signs[4] = {1, -1, 1, -1};
    bad_step("FWHT sign offset", [&](StepArgs& a) { a.xebit4_signs = signs; a.xebit4_sign_off = -1; });
    bad_step("FWHT sign offset", [&](StepArgs& a) { a.xebit4_signs = signs; a.xebit4_sign_off = INT_MAX - 100; });
    {
        const Plan p64 = Plan::make(64, 16, 32, 0, 2);
        StepArgs a = good_step(p64, 2);
        a.xebit4_signs = signs;
        assert(throws_with([&] { check_step_args(p64, a, 64); }, "FWHT needs S = 128"));
    }
    // Wide: minimum slot strides, counters for every row, batch range.
    for (int B : {1, 7, 32, 64}) check_wide_args(p, good_wide(p, B), 128);
    auto bad_wide = [&](const char* what, auto&& mutate) {
        WideArgs a = good_wide(p, 8);
        mutate(a);
        assert(throws_with([&] { check_wide_args(p, a, 128); }, what));
    };
    bad_wide("bad wide batch", [](WideArgs& a) { a.B = 0; });
    bad_wide("bad wide batch", [](WideArgs& a) { a.B = 65; });
    bad_wide("missing wide buffer", [](WideArgs& a) { a.d_pos = nullptr; });
    bad_wide("wide arrival counters", [](WideArgs& a) { a.qk_arrive_count = 8 * 16 - 1; });   // B rows x H_k
    bad_wide("wide arrival counters", [](WideArgs& a) { a.qk_arrive = nullptr; });
    bad_wide("conv slot stride", [](WideArgs& a) { --a.conv_slot_stride; });
    bad_wide("SSM slot stride", [](WideArgs& a) { --a.ssm_slot_stride; });
    bad_wide("negative z column offset", [](WideArgs& a) { a.z_col_offset = -4096; });
    bad_wide("input row stride", [](WideArgs& a) { a.in_row_stride = 100; });
    {
        WideArgs a = good_wide(p, 8);
        assert(throws_with([&] { check_wide_args(p, a, 64); }, "fusable plan"));
        a.qk_arrive = nullptr; a.qk_arrive_count = 0;
        check_wide_args(p1, a, 128);   // one reader: no counters needed
    }
    std::printf("[PASS] Wave-8X fused GDN launch checks: plan/S match, rows, buffers, counters (H_k chain, B x H_k "
                "wide), non-negative offsets, minimum row / slab / slot strides, rings, FWHT sign range\n");
}

// Every DFS pre-order tree of n <= 8 nodes (Catalan(n - 1) shapes), built exactly as the graph builds them
// (b70::qdf2::finalize_ddtree_meta + ddtree_pack), must pass check_tree_plan; every single-field corruption must fail.
static void test_tree_plan_check() {
    using b70::DdTreePlan;
    using b70::gdn_fused::check_tree_plan;
    constexpr int N = b70::kDdTreeRows;
    int shapes = 0, branching = 0, rejected = 0;
    int8_t par[N];
    // Enumerate parent arrays: parent[i] must be an ancestor-or-self of node i - 1 (DFS pre-order).
    std::function<void(int, int)> gen = [&](int i, int n) {
        if (i == n) {
            b70::qdf2::DdTreeMeta m{};
            for (int k = 0; k < n; ++k) m.parent[k] = par[k];
            b70::qdf2::finalize_ddtree_meta(m, n);
            const DdTreePlan t = b70::ddtree_pack(m.parent, m.depth, m.anc_mask, m.gdn_save_slot, m.gdn_restore_slot,
                                                   n, n - 1);
            ++shapes;
            branching += m.is_tree ? 1 : 0;
            check_tree_plan(t, n);   // must not throw
            for (int fr = 0; fr < n; ++fr) { DdTreePlan u = t; u.final_row = fr; check_tree_plan(u, n); }
            // Corruptions (each must be rejected).
            auto expect_bad = [&](DdTreePlan u) {
                bool threw = false;
                try { check_tree_plan(u, n); } catch (const std::invalid_argument&) { threw = true; }
                assert(threw);
                ++rejected;
            };
            { DdTreePlan u = t; u.final_row = n; expect_bad(u); }
            { DdTreePlan u = t; u.final_row = -1; expect_bad(u); }
            expect_bad([&] { DdTreePlan u = t; u.n = n + 1 <= N ? n + 1 : n - 1; return u; }());
            for (int r = 0; r < n; ++r) {
                const uint32_t sh = 4u * static_cast<uint32_t>(r);
                for (uint32_t bad : {4u, 5u, 14u}) {   // slot nibbles >= kDdTreeSlots (0xF = none)
                    DdTreePlan u = t; u.save4 = (u.save4 & ~(0xFu << sh)) | (bad << sh); expect_bad(u);
                    DdTreePlan v = t; v.restore4 = (v.restore4 & ~(0xFu << sh)) | (bad << sh); expect_bad(v);
                }
                {   // depth off by one
                    DdTreePlan u = t; u.depth4 = (u.depth4 & ~(0xFu << sh)) | (((b70::ddt_depth(t, r) + 1) & 0xFu) << sh);
                    expect_bad(u);
                }
                {   // ancestor mask loses the root, loses its own bit, or gains a later row
                    const uint32_t anc = b70::ddt_anc(t, r);
                    for (uint32_t m2 : {anc & ~1u, anc & ~(1u << r), anc | (r + 1 < N ? (1u << (r + 1)) : 0u)}) {
                        if (m2 == anc) continue;
                        DdTreePlan u = t;
                        u.anc8 = (u.anc8 & ~(0xFFull << (8 * r))) | (static_cast<uint64_t>(m2 & 0xFFu) << (8 * r));
                        expect_bad(u);
                    }
                }
                {   // parent >= row (or a parent on the root)
                    DdTreePlan u = t;
                    u.parent4 = (u.parent4 & ~(0xFu << sh)) | (static_cast<uint32_t>(r == 0 ? 0 : r) << sh);
                    expect_bad(u);
                }
                if (b70::ddt_restore(t, r) >= 0) {   // restore of another (free) slot, or no restore at a later child
                    DdTreePlan u = t;
                    const uint32_t other = static_cast<uint32_t>((b70::ddt_restore(t, r) + 1) % b70::kDdTreeSlots);
                    u.restore4 = (u.restore4 & ~(0xFu << sh)) | (other << sh);
                    expect_bad(u);
                    DdTreePlan v = t; v.restore4 |= 0xFu << sh; expect_bad(v);
                } else if (r > 0) {                  // a restore on a first child
                    DdTreePlan u = t; u.restore4 = (u.restore4 & ~(0xFu << sh)); expect_bad(u);
                }
            }
            return;
        }
        // ancestors-or-self of node i - 1, walking up from i - 1
        for (int a = i - 1; a >= 0; a = par[a]) {
            par[i] = static_cast<int8_t>(a);
            gen(i + 1, n);
        }
    };
    par[0] = -1;
    for (int n = 2; n <= N; ++n) gen(1, n);
    assert(shapes == 1 + 2 + 5 + 14 + 42 + 132 + 429);   // Catalan(1..7)
    {   // the gate's 5-node tree with a save into a live slot (two saves into slot 0 before the restore)
        const int8_t parent[] = {-1, 0, 1, 0, 3}, depth[] = {0, 1, 2, 1, 2};
        const uint8_t anc[] = {0x1, 0x3, 0x7, 0x9, 0x19};
        const int8_t save[] = {0, 0, -1, -1, -1}, restore[] = {-1, -1, -1, 0, -1};
        const DdTreePlan t = b70::ddtree_pack(parent, depth, anc, save, restore, 5, 2);   // ddtree_pack accepts it
        assert(throws_with([&] { check_tree_plan(t, 5); }, "save into a live slot"));
        assert(throws_with([&] { check_tree_plan(t, 4); }, "tree rows != M"));
    }
    std::printf("[PASS] Wave-8X fused GDN tree-plan check: all %d DFS pre-order trees of 2..8 nodes (%d branching) "
                "accepted for every final row, %d single-field corruptions rejected (slots >= 4, depth, ancestor "
                "masks, parents, restore slot/liveness)\n", shapes, branching, rejected);
}
} // namespace wave8x

static void test_wave8x_codex_fixes() {
    wave8x::test_overflow_safe_heads();
    wave8x::test_plan();
    wave8x::test_launch_checks();
    wave8x::test_tree_plan_check();
}

// ================================================================================================================
// Wave-8Y Track B: QSA decode / verify attention (shared/xe2_qsa_decode.hpp). Host-side plan + the exactness of the
// unified per-key update the tiled kernels use in place of the legacy branches.
// ================================================================================================================
namespace wave8y {
namespace qd = b70::qsa_decode;

static uint32_t f2u(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static bool same_bits(float a, float b) { return (std::isnan(a) && std::isnan(b)) || f2u(a) == f2u(b); }

// Every row: the dense split grid covers [0, seq_len) exactly with <= 32 splits (no key dropped by the 32 cap), the
// sparse choice is the M = 1 decode choice at that position, and the 16 sparse streams partition the attended keys.
static void test_row_plan() {
    const int kpool = 4, n_top_pool = 512, top_k = kpool * n_top_pool;
    long rows = 0, sparse_rows = 0;
    for (int seq = 1; seq <= (1 << 20); ++seq) {
        for (int ok = 0; ok <= 1; ++ok) {
            const qd::RowPlan rp = qd::row_plan(seq, ok != 0, kpool, n_top_pool);
            const bool want_sparse = ok && b70::qsa_kpool_plan_chunk(seq - 1, 1, kpool, top_k).needs_sparse;
            assert(rp.sparse == want_sparse);
            if (rp.sparse) {
                ++sparse_rows;
                assert(rp.n_chains == qd::kStreams && rp.n_attend == top_k + seq % kpool && rp.nv == seq / kpool);
                int sum = 0;
                for (int c = 0; c < qd::kStreams; ++c) {
                    const int n_tok = (rp.n_attend - c + qd::kStreams - 1) / qd::kStreams;
                    assert(n_tok >= 1);
                    sum += n_tok;
                }
                assert(sum == rp.n_attend);
            } else {
                const int b = b70::fd256_block_size(seq);
                const int need = (seq + b - 1) / b;
                assert(need >= 1 && need <= qd::kMaxChains);   // the cap never drops a key
                assert(rp.n_chains == need && rp.n_attend == seq);
                if (rp.n_chains == 1) assert(rp.blk == seq);
                else assert(rp.blk == b && (rp.n_chains - 1) * rp.blk < seq && rp.n_chains * rp.blk >= seq);
            }
            ++rows;
        }
    }
    std::printf("[PASS] Wave-8Y QSA row plan: %ld rows (seq 1..2^20, indexer on/off): dense grid covers every key "
                "with <= 32 splits, sparse choice == M=1 decode choice (%ld sparse), 16 streams partition the keys\n",
                rows, sparse_rows);
}

// A verify block straddling the sparse threshold plans each row on its own position; trees use row depths.
static void test_plan_rows() {
    const int kpool = 4, n_top_pool = 512;
    // pos0 = 2046, M = 8: seq 2047..2054; nv = seq / 4 > 512 <=> seq >= 2052 -> rows 5, 6, 7 sparse.
    const qd::RowsPlan a = qd::plan_rows(8, 2046, true, kpool, n_top_pool, 2, nullptr);
    long dense = 0;
    int grid = 1, blk = 0;
    for (int m = 0; m < 5; ++m) {
        const qd::RowPlan rp = qd::row_plan(2046 + m + 1, true, kpool, n_top_pool);
        assert(!rp.sparse);
        dense += rp.n_chains * 2;
        grid = std::max(grid, rp.n_chains);
        blk = std::max(blk, rp.blk);
    }
    assert(a.sparse_chains == 3L * 16 * 2 && a.dense_chains == dense && a.dense_grid == grid && a.need_merge);
    assert(a.dense_blk == blk && blk >= 64);   // the direct-kernel rule reads the longest dense split
    // without an indexer every row is dense
    const qd::RowsPlan b = qd::plan_rows(8, 2046, false, kpool, n_top_pool, 2, nullptr);
    assert(b.sparse_chains == 0 && b.dense_chains > 0);
    // one short row: a single split, no merge
    const qd::RowsPlan c = qd::plan_rows(1, 3, true, kpool, n_top_pool, 1, nullptr);
    assert(c.dense_chains == 1 && c.dense_grid == 1 && c.dense_blk == 4 && !c.need_merge);
    // a DDTree verify: rows at depths {0, 1, 1, 2}; the deepest row decides nothing for the others
    const int8_t parent[] = {-1, 0, 0, 1}, depth[] = {0, 1, 1, 2};
    const uint8_t anc[] = {0x1, 0x3, 0x5, 0xB};
    const int8_t save[] = {-1, -1, -1, -1}, restore[] = {-1, -1, -1, -1};
    const b70::DdTreePlan t = b70::ddtree_pack(parent, depth, anc, save, restore, 4, 3);
    const qd::RowsPlan d = qd::plan_rows(4, 2049, true, kpool, n_top_pool, 1, &t);
    // seq = 2050, 2051, 2051, 2052 -> only the depth-2 row is sparse
    assert(d.sparse_chains == 16 &&
           d.dense_chains == qd::row_plan(2050, true, kpool, n_top_pool).n_chains +
                                 2L * qd::row_plan(2051, true, kpool, n_top_pool).n_chains);
    // parts per head: forced values win; otherwise the largest P that keeps chains x G x P inside the budget
    assert(qd::pick_parts_for(1000000, 8, 4) == 4 && qd::pick_parts_for(1, 8, 1) == 1 && qd::pick_parts_for(1, 8, 2) == 2);
    for (long ch = 1; ch <= 4096; ch += 7) {
        for (int G : {4, 8}) {
            const int P = qd::pick_parts_for(ch, G, 0);
            assert(P == 1 || P == 2 || P == 4);
            if (P > 1) assert(ch * G * P <= qd::kThreadBudget);
            if (P < 4) assert(ch * G * (2 * P) > qd::kThreadBudget);
        }
    }
    assert(qd::scratch_floats_needed(15, 16) == 15u * 16u * 32u * 258u);
    std::printf("[PASS] Wave-8Y QSA launch plan: straddling verify rows planned per position (5 dense + 3 sparse), "
                "no-indexer rows dense, single-split rows skip the merge, DDTree rows use depths, parts-per-head "
                "budget and forcing\n");
}

// The tiled kernels write every legacy per-key update as s = s * x + y, a = a * x + y * v. Bit-identical to the
// legacy branches for all inputs: dense taken (x = alpha, y = 1), dense not taken (x = 1, y = beta), sparse
// (alpha, beta); and the merge's "skip a zero-weight split" equals the select form.
static void test_unified_update_bits() {
    std::mt19937 rng(8);
    const float specials[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-45f, -1e-45f, 1e-38f, 3e38f, -3e38f,
                              std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN(), 0.5f, 2.0f, 1e-20f, 1e20f};
    auto pick = [&](std::uniform_real_distribution<float>& U) -> float {
        const uint32_t r = rng() % 8;
        if (r == 0) return specials[rng() % (sizeof(specials) / sizeof(specials[0]))];
        if (r == 1) { const uint32_t u = rng(); float f; std::memcpy(&f, &u, 4); return f; }   // any bit pattern
        return U(rng);
    };
    std::uniform_real_distribution<float> U(-4.0f, 4.0f), E(0.0f, 1.0f);
    long n = 0;
    for (int it = 0; it < 4000000; ++it) {
        const float sum = (it & 3) ? std::fabs(pick(U)) : pick(U);
        const float acc = pick(U), v = pick(U), e = (it & 1) ? E(rng) : pick(E);
        // dense, taken: alpha = sum > 0 ? e : 0
        {
            const float alpha = (sum > 0.0f) ? e : 0.0f;
            const float ls = sum * alpha + 1.0f, la = acc * alpha + v;
            const float x = alpha, y = 1.0f;
            assert(same_bits(sum * x + y, ls) && same_bits(acc * x + y * v, la));
        }
        // dense, not taken: beta = e
        {
            const float ls = sum + e, la = acc + e * v;
            const float x = 1.0f, y = e;
            assert(same_bits(sum * x + y, ls) && same_bits(acc * x + y * v, la));
        }
        // sparse: the legacy launch_qsa_sparse_attn_256 update (xe2_ops.hpp) with alpha = sum_e > 0 ? ea : 0,
        // beta = eb: sum_e = sum_e * alpha + beta; acc = acc * alpha + beta * v. The unified update runs it as
        // s * x + y / a * x + y * v with x = alpha, y = beta (note beta * v there vs y * v here).
        {
            const float eb = pick(E);
            const float alpha = (sum > 0.0f) ? e : 0.0f, beta = eb;
            const float ls = sum * alpha + beta, la = acc * alpha + beta * v;   // legacy sparse
            const float x = alpha, y = beta;
            assert(same_bits(sum * x + y, ls) && same_bits(acc * x + y * v, la));
        }
        // merge: legacy skips a split whose weight is 0 (a stays, including -0 and NaN-free sums)
        {
            const float ws = (it % 5 == 0) ? 0.0f : e;
            const float legacy = (ws == 0.0f) ? acc : (acc + v * ws);
            const float t = acc + v * ws;
            assert(same_bits((ws == 0.0f) ? acc : t, legacy));
        }
        ++n;
    }
    std::printf("[PASS] Wave-8Y unified softmax update: s*x+y / a*x+y*v == the legacy dense (taken / not taken) and "
                "sparse updates bit for bit, and select == skip for zero-weight merge splits (%ld cases incl. +-0, "
                "subnormals, inf, NaN, random bit patterns)\n", n);
}
} // namespace wave8y

static void test_wave8y_qsa_decode() {
    wave8y::test_row_plan();
    wave8y::test_plan_rows();
    wave8y::test_unified_update_bits();
}

static void test_wave9r_host_prefix_cache() {
    using b70::HostCacheEntry;
    using b70::HostCacheKey;
    using b70::HostPrefixCache;
    using b70::PageAlignedBuffer;

    // 1. Environment parsing & restoration guard
    {
        struct EnvGuard {
            const char* name;
            std::string old_val;
            bool had = false;
            explicit EnvGuard(const char* n) : name(n) {
                if (const char* v = std::getenv(n)) {
                    had = true;
                    old_val = v;
                }
            }
            ~EnvGuard() {
                if (had) setenv(name, old_val.c_str(), 1);
                else unsetenv(name);
            }
        } g_mode("B70_HOST_CACHE"), g_mb("B70_HOST_CACHE_MB"), g_min("B70_HOST_CACHE_MIN");

        unsetenv("B70_HOST_CACHE");
        unsetenv("B70_HOST_CACHE_MB");
        unsetenv("B70_HOST_CACHE_MIN");

        auto c_auto_1 = b70::parse_host_cache_env(1, true);
        assert(c_auto_1.enabled && c_auto_1.max_bytes == (size_t(1024) << 20) && c_auto_1.min_tokens == 16 && !c_auto_1.invalid_flag);
        auto c_auto_cli = b70::parse_host_cache_env(1, false);
        assert(!c_auto_cli.enabled && c_auto_cli.max_bytes == 0);
        auto c_auto_w = b70::parse_host_cache_env(4, true);
        assert(!c_auto_w.enabled && c_auto_w.max_bytes == 0);

        setenv("B70_HOST_CACHE", "0", 1);
        assert(!b70::parse_host_cache_env(1, true).enabled);
        setenv("B70_HOST_CACHE", "1", 1);
        assert(b70::parse_host_cache_env(1, false).enabled); // explicit opt-in works in CLI too
        assert(b70::parse_host_cache_env(1, true).enabled);
        assert(!b70::parse_host_cache_env(2, true).enabled); // single-slot only

        setenv("B70_HOST_CACHE_MB", "0", 1);
        assert(!b70::parse_host_cache_env(1, true).enabled);
        setenv("B70_HOST_CACHE_MB", "2048", 1);
        assert(b70::parse_host_cache_env(1, true).enabled);
        assert(b70::parse_host_cache_env(1, true).max_bytes == (size_t(2048) << 20));
        setenv("B70_HOST_CACHE_MB", "512M", 1);
        auto c_bad_mb = b70::parse_host_cache_env(1, true);
        assert(c_bad_mb.invalid_mb_flag && c_bad_mb.enabled && c_bad_mb.max_bytes == (size_t(1024) << 20));
        setenv("B70_HOST_CACHE_MB", "9999999999999999999999999", 1);
        auto c_ovf_mb = b70::parse_host_cache_env(1, true);
        assert(c_ovf_mb.invalid_mb_flag && c_ovf_mb.enabled && c_ovf_mb.max_bytes == (size_t(1024) << 20));
        unsetenv("B70_HOST_CACHE_MB");

        setenv("B70_HOST_CACHE_MIN", "abc", 1);
        auto c_bad_min = b70::parse_host_cache_env(1, true);
        assert(c_bad_min.invalid_min_flag && c_bad_min.min_tokens == 16);
        unsetenv("B70_HOST_CACHE_MIN");

        setenv("B70_HOST_CACHE", "bogus", 1);
        auto c_bad = b70::parse_host_cache_env(1, true);
        assert(c_bad.invalid_flag && c_bad.enabled);
        auto c_bad_cli = b70::parse_host_cache_env(1, false);
        assert(c_bad_cli.invalid_flag && !c_bad_cli.enabled);
    }

    auto make_tokens = [](int base, size_t n) {
        std::vector<int32_t> t(n);
        for (size_t i = 0; i < n; ++i) t[i] = base + static_cast<int32_t>(i);
        return t;
    };
    auto make_entry = [](const HostCacheKey& key, const std::vector<int32_t>& toks,
                         const std::vector<size_t>& rank_sizes, int32_t next_tok, uint8_t seed) {
        HostCacheEntry e;
        e.key = key;
        e.tokens = toks;
        e.next_tok = next_tok;
        e.rank_blobs.resize(rank_sizes.size());
        for (size_t r = 0; r < rank_sizes.size(); ++r) {
            e.rank_blobs[r].resize(rank_sizes[r]);
            assert(reinterpret_cast<uintptr_t>(e.rank_blobs[r].data()) % b70::PAGE_ALIGN_BYTES == 0);
            for (size_t i = 0; i < rank_sizes[r]; ++i) {
                e.rank_blobs[r][i] = static_cast<uint8_t>((seed + r * 31 + i) & 0xFFu);
            }
        }
        return e;
    };

    HostCacheKey k_lossless{};
    k_lossless.quality_mode = 0;
    k_lossless.has_df2 = true;

    // 2. Prefix matching, longest-prefix selection, causal midpoint rejection, and next_tok == -1 safety
    {
        HostPrefixCache cache(true, 16384, 16);
        auto t64 = make_tokens(100, 64);
        auto t32 = std::vector<int32_t>(t64.begin(), t64.begin() + 32);
        auto t16 = std::vector<int32_t>(t64.begin(), t64.begin() + 16);
        auto t15 = std::vector<int32_t>(t64.begin(), t64.begin() + 15);

        // Below min_tokens (15 < 16): skipped cleanly
        assert(!cache.prepare_slot(k_lossless, t15.data(), t15.size(), 256, 55));
        assert(!cache.insert(make_entry(k_lossless, t15, {256}, 55, 1)));
        assert(cache.entry_count() == 0);

        assert(cache.prepare_slot(k_lossless, t16.data(), t16.size(), 256, 1016));
        assert(cache.insert(make_entry(k_lossless, t16, {128, 128}, 1016, 2)));
        assert(cache.prepare_slot(k_lossless, t32.data(), t32.size(), 512, 1032));
        assert(cache.insert(make_entry(k_lossless, t32, {256, 256}, 1032, 3)));
        assert(cache.prepare_slot(k_lossless, t64.data(), t64.size(), 1024, -1));
        assert(cache.insert(make_entry(k_lossless, t64, {512, 512}, -1, 4)));
        assert(cache.used_bytes() == 256 + 512 + 1024);

        // Prompt extending t64 -> hits longest saved prefix (64)
        auto t80 = make_tokens(100, 80);
        const auto* hit80 = cache.find_longest_prefix(k_lossless, t80.data(), t80.size());
        assert(hit80 != nullptr && hit80->tokens.size() == 64 && hit80->next_tok == -1);
        assert(hit80->rank_blobs.size() == 2 && hit80->rank_blobs[0][0] == 4);

        // Prompt diverging at index 40 -> falls back to exact full snapshot 32 (never midpoint 40!)
        auto t48_div = t80;
        t48_div.resize(48);
        t48_div[40] = 999999;
        const auto* hit48 = cache.find_longest_prefix(k_lossless, t48_div.data(), t48_div.size());
        assert(hit48 != nullptr && hit48->tokens.size() == 32);

        // Exact-length query on t64 whose saved next_tok == -1 -> MUST NOT return -1; falls back to 32!
        const auto* hit64_exact = cache.find_longest_prefix(k_lossless, t64.data(), t64.size());
        assert(hit64_exact != nullptr && hit64_exact->tokens.size() == 32 && hit64_exact->next_tok == 1032);

        // Exact-length query on t32 whose saved next_tok == 1032 -> hits 32 with eval=0!
        const auto* hit32_exact = cache.find_longest_prefix(k_lossless, t32.data(), t32.size());
        assert(hit32_exact != nullptr && hit32_exact->tokens.size() == 32 && hit32_exact->next_tok == 1032);

        // Shorter query than shortest saved snapshot (10 < 16) -> miss (GDN causal invariant!)
        assert(cache.find_longest_prefix(k_lossless, t64.data(), 10) == nullptr);

        // Divergence inside shortest prefix -> miss
        auto t32_bad = t32;
        t32_bad[0] = -7;
        assert(cache.find_longest_prefix(k_lossless, t32_bad.data(), t32_bad.size()) == nullptr);
        t32_bad = t32;
        t32_bad[15] = -7;
        assert(cache.find_longest_prefix(k_lossless, t32_bad.data(), t32_bad.size()) == nullptr);

        // 3. Key isolation across quality / KV / speculative / wire levers
        HostCacheKey k_other = k_lossless;
        k_other.quality_mode = 1;
        assert(cache.find_longest_prefix(k_other, t80.data(), t80.size()) == nullptr);
        k_other = k_lossless;
        k_other.q8_kv = true;
        assert(cache.find_longest_prefix(k_other, t80.data(), t80.size()) == nullptr);
        k_other = k_lossless;
        k_other.moe_top_k = 6;
        assert(cache.find_longest_prefix(k_other, t80.data(), t80.size()) == nullptr);
        k_other = k_lossless;
        k_other.has_df2 = false;
        assert(cache.find_longest_prefix(k_other, t80.data(), t80.size()) == nullptr);
        k_other = k_lossless;
        k_other.has_mtp = true;
        assert(cache.find_longest_prefix(k_other, t80.data(), t80.size()) == nullptr);
        k_other = k_lossless;
        k_other.esimd_hc_up = true;
        assert(cache.find_longest_prefix(k_other, t80.data(), t80.size()) == nullptr);
        k_other = k_lossless;
        k_other.bf16_wire = true;
        assert(cache.find_longest_prefix(k_other, t80.data(), t80.size()) == nullptr);

        // Deduplication when next_tok is absent/matching, and full snapshot recapture when next_tok upgrades/changes
        assert(!cache.prepare_slot(k_lossless, t32.data(), t32.size(), 512, -1));
        assert(!cache.prepare_slot(k_lossless, t32.data(), t32.size(), 512, 1032));
        assert(cache.prepare_slot(k_lossless, t64.data(), t64.size(), 1024, 1064));
        assert(cache.insert(make_entry(k_lossless, t64, {512, 512}, 1064, 5)));
        const auto* hit64_now = cache.find_longest_prefix(k_lossless, t64.data(), t64.size());
        assert(hit64_now != nullptr && hit64_now->tokens.size() == 64 && hit64_now->next_tok == 1064 &&
               hit64_now->rank_blobs[0][0] == 5);
    }

    // 4. Strict byte-budget LRU eviction BEFORE allocation + oversize skip
    {
        HostPrefixCache cache(true, 1000, 16);
        auto tA = make_tokens(1000, 16);
        auto tB = make_tokens(2000, 16);
        auto tC = make_tokens(3000, 16);
        auto tD = make_tokens(4000, 16);

        assert(cache.prepare_slot(k_lossless, tA.data(), tA.size(), 400, 11));
        assert(cache.insert(make_entry(k_lossless, tA, {400}, 11, 10)));
        assert(cache.prepare_slot(k_lossless, tB.data(), tB.size(), 400, 22));
        assert(cache.insert(make_entry(k_lossless, tB, {400}, 22, 20)));
        assert(cache.used_bytes() == 800 && cache.entry_count() == 2);

        // Touch A -> A becomes MRU, B becomes LRU
        assert(cache.find_longest_prefix(k_lossless, tA.data(), tA.size()) != nullptr);

        // Prepare C (450 B): MUST evict LRU (B) BEFORE allocating C!
        assert(cache.prepare_slot(k_lossless, tC.data(), tC.size(), 450, 33));
        assert(cache.used_bytes() == 400 && cache.entry_count() == 1 && cache.evictions() == 1);
        assert(cache.find_longest_prefix(k_lossless, tB.data(), tB.size()) == nullptr);
        assert(cache.find_longest_prefix(k_lossless, tA.data(), tA.size()) != nullptr);
        assert(cache.insert(make_entry(k_lossless, tC, {450}, 33, 30)));
        assert(cache.used_bytes() == 850 && cache.entry_count() == 2);

        // Oversize D (1200 > 1000): skips cleanly without evicting A or C!
        assert(!cache.prepare_slot(k_lossless, tD.data(), tD.size(), 1200, 44));
        assert(!cache.insert(make_entry(k_lossless, tD, {1200}, 44, 40)));
        assert(cache.skips_oversize() == 2);
        assert(cache.used_bytes() == 850 && cache.entry_count() == 2);
        assert(cache.find_longest_prefix(k_lossless, tA.data(), tA.size()) != nullptr);
        assert(cache.find_longest_prefix(k_lossless, tC.data(), tC.size()) != nullptr);

        // Shrink budget on non-empty cache -> evicts LRU cleanly without unsigned underflow
        cache.configure(true, 500, 16);
        assert(cache.used_bytes() == 450 && cache.entry_count() == 1);
        assert(cache.find_longest_prefix(k_lossless, tC.data(), tC.size()) != nullptr);
    }

    std::printf("[PASS] Wave-9R HostPrefixCache (4KiB pageable RAM, exact prefix & causal guard, key isolation, pre-alloc LRU, oversize skip)\n");
}


// ============================================================================
// Wave-10A Track A: universal deterministic sampler (xe2_sampler.hpp)
// ============================================================================
namespace wave10a_sampler {
namespace S = b70::sampler;

static std::vector<float> toy_logits(const std::vector<uint32_t>& ctx, uint32_t V) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t t : ctx) { h ^= t; h *= 1099511628211ull; }
    std::mt19937_64 rng(h);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> v(V);
    for (auto& x : v) x = nd(rng);
    return v;
}

// Independent double-precision reference of the filtered distribution p~.
static std::vector<double> ref_probs(const std::vector<float>& row, const S::SamplingParams& p) {
    const uint32_t V = uint32_t(row.size());
    std::vector<uint32_t> ord;
    for (uint32_t i = 0; i < V; ++i) if (std::isfinite(row[i])) ord.push_back(i);
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::vector<double> out(V, 0.0);
    if (ord.empty()) return out;
    const double mx = row[ord[0]], T = p.temperature;
    std::vector<double> w(ord.size());
    double tot = 0;
    for (size_t j = 0; j < ord.size(); ++j) { w[j] = std::exp((row[ord[j]] - mx) / T); tot += w[j]; }
    size_t n = ord.size();
    if (p.top_k > 0) n = std::min<size_t>(n, size_t(p.top_k));
    if (p.top_p < 1.0f) { double c = 0; size_t j = 0; for (; j < ord.size(); ++j) { c += w[j]; if (c >= p.top_p * tot) break; } n = std::min(n, j + 1); }
    if (p.min_p > 0.0f) { size_t j = 0; while (j < ord.size() && w[j] >= p.min_p) ++j; n = std::min(n, std::max<size_t>(j, 1)); }
    double kt = 0; for (size_t j = 0; j < n; ++j) kt += w[j];
    for (size_t j = 0; j < n; ++j) out[ord[j]] = w[j] / kt;
    return out;
}

static void test_philox_and_gumbel() {
    // Random123 known-answer vectors for philox4x32-10.
    auto a = S::philox4x32_10(0, 0, 0, 0, 0, 0);
    assert(a.v[0] == 0x6627e8d5u && a.v[1] == 0xe169c58du && a.v[2] == 0xbc57ac4cu && a.v[3] == 0x9b00dbd8u);
    auto b = S::philox4x32_10(~0u, ~0u, ~0u, ~0u, ~0u, ~0u);
    assert(b.v[0] == 0x408f276du && b.v[1] == 0x41c83b0eu && b.v[2] == 0xa20bc7c6u && b.v[3] == 0x6d5451fdu);
    auto c = S::philox4x32_10(0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u, 0xa4093822u, 0x299f31d0u);
    assert(c.v[0] == 0xd16cfe09u && c.v[1] == 0x94fdccebu && c.v[2] == 0x5001e420u && c.v[3] == 0x24126ea1u);
    // Open-interval edges (the brief's 24-bit+0.5 formula would give 1.0f here).
    assert(S::uniform_from_bits(0u) > 0.0f && S::uniform_from_bits(0xFFFFFFFFu) < 1.0f);
    assert(std::isfinite(S::gumbel_from_uniform(S::uniform_from_bits(0u))));
    assert(std::isfinite(S::gumbel_from_uniform(S::uniform_from_bits(0xFFFFFFFFu))));
    // Determinism + 100k finiteness + uniformity (10-bin chi2, df=9, crit(0.001)=27.88).
    std::array<uint32_t, 10> bins{};
    double mean = 0;
    for (uint32_t i = 0; i < 100000; ++i) {
        const float u = S::philox_uniform_open01(0x1234567890ABCDEFull, 1000 + i / 37, i % 37 * 7919u);
        assert(u == S::philox_uniform_open01(0x1234567890ABCDEFull, 1000 + i / 37, i % 37 * 7919u));
        assert(u > 0.0f && u < 1.0f);
        const float g = S::gumbel_from_uniform(u);
        assert(std::isfinite(g));
        mean += u;
        ++bins[std::min<uint32_t>(9, uint32_t(u * 10.0f))];
    }
    mean /= 100000.0;
    assert(std::fabs(mean - 0.5) < 0.005);
    double chi = 0; for (auto n : bins) chi += (double(n) - 10000.0) * (double(n) - 10000.0) / 10000.0;
    assert(chi < 27.88);
    // det_logf / det_expf accuracy vs libm.
    for (int i = 1; i < 20000; ++i) {
        const float x = float(i) * 0.00087f;
        assert(std::fabs(S::det_logf(x) - std::log(x)) <= 2e-6f * std::max(1.0f, std::fabs(std::log(x))));
        const float y = -float(i) * 0.004f;
        const float ref = std::exp(y);
        assert(std::fabs(S::det_expf(y) - ref) <= 4e-7f * ref + 1e-37f);
    }
    assert(S::det_expf(0.0f) == 1.0f && S::det_expf(-INFINITY) == 0.0f && S::det_expf(NAN) == 0.0f);
    // Order key: L desc, id asc; -0 == +0; round trip.
    assert(S::order_key(2.0f, 9) < S::order_key(1.0f, 0));
    assert(S::order_key(1.0f, 3) < S::order_key(1.0f, 4));
    assert(S::order_key(-0.0f, 5) == S::order_key(0.0f, 5));
    assert(S::order_key(-1.5f, 0) > S::order_key(-1.0f, 0));
    for (float L : {3.25f, -7.0f, 0.0f, 1e30f, -1e-30f}) assert(S::key_logit(S::order_key(L, 1)) == L);
    assert(S::scored_better(1.0f, 5, 0.5f, 1) && S::scored_better(1.0f, 2, 1.0f, 3) && !S::scored_better(1.0f, 3, 1.0f, 2));
    std::printf("  [w10a] philox KAT + 100k gumbel finite + det log/exp OK\n");
}

static void test_params_and_filters() {
    S::SamplingParams p;
    assert(p.is_greedy() && !p.has_post_filters() && S::validate_sampling_params(p).empty());
    p.temperature = -1.0f; assert(!S::validate_sampling_params(p).empty());
    p.temperature = NAN; assert(!S::validate_sampling_params(p).empty());
    p.temperature = INFINITY; assert(!S::validate_sampling_params(p).empty());
    p.temperature = 0.7f; assert(S::validate_sampling_params(p).empty());
    p.top_p = 0.0f; assert(!S::validate_sampling_params(p).empty());
    p.top_p = 1.5f; assert(!S::validate_sampling_params(p).empty());
    p.top_p = 0.9f; assert(S::validate_sampling_params(p).empty() && p.has_post_filters());
    p.min_p = 1.0f; assert(!S::validate_sampling_params(p).empty());
    p.min_p = -0.1f; assert(!S::validate_sampling_params(p).empty());
    p.min_p = 0.05f; p.repetition_penalty = 0.0f; assert(!S::validate_sampling_params(p).empty());
    p.repetition_penalty = NAN; assert(!S::validate_sampling_params(p).empty());
    p.repetition_penalty = 1.1f; assert(S::validate_sampling_params(p).empty());
    S::SamplingParams q; q.temperature = 1.0f; const int32_t ban[1] = {3}; q.banned_tokens = ban; q.n_banned = 1;
    assert(q.has_post_filters());

    // Repetition penalty: pos divides, neg multiplies, duplicates once, window + ancestors, shards agree.
    std::vector<float> row = {2.0f, -2.0f, 4.0f, 0.0f, 1.0f, -1.0f, 3.0f, 5.0f};
    const int32_t hist[6] = {7, 0, 1, 1, 0, 6};      // last_n=5 -> {0,1,1,0,6}
    const int32_t anc[3] = {2, 0, -1};
    const int32_t bans[2] = {4, 4};
    std::vector<float> full = row;
    S::apply_rep_penalty_and_ban_cpu(full.data(), 8, 0, hist, 6, 5, anc, 3, bans, 2, 2.0f);
    assert(full[0] == 1.0f && full[1] == -4.0f && full[2] == 2.0f && full[6] == 1.5f);
    assert(full[7] == 5.0f && full[3] == 0.0f && full[5] == -1.0f && std::isinf(full[4]) && full[4] < 0);
    std::vector<float> sh = row;
    S::apply_rep_penalty_and_ban_cpu(sh.data(), 3, 0, hist, 6, 5, anc, 3, bans, 2, 2.0f);
    S::apply_rep_penalty_and_ban_cpu(sh.data() + 3, 5, 3, hist, 6, 5, anc, 3, bans, 2, 2.0f);
    for (int i = 0; i < 8; ++i) assert(std::memcmp(&sh[i], &full[i], 4) == 0);
    // last_n = -1 -> whole history (7 penalized too)
    std::vector<float> all = row;
    S::apply_rep_penalty_and_ban_cpu(all.data(), 8, 0, hist, 6, -1, nullptr, 0, nullptr, 0, 2.0f);
    assert(all[7] == 2.5f && all[0] == 1.0f);

    // Greedy: argmax, ties -> lowest id, banned skipped.
    std::vector<float> g = {1.0f, 3.0f, 3.0f, -INFINITY, 2.0f};
    S::SamplingParams gp;
    assert(S::sample_cpu_reference(g.data(), 5, gp, 0) == 1);
    for (uint32_t tp : {2u, 4u}) assert(S::sample_tp_reference(S::split_shards(g.data(), 5, tp), gp, 0) == 1);
    std::vector<float> dead(4, -INFINITY);
    assert(S::sample_cpu_reference(dead.data(), 4, gp, 0) == S::kNoToken);
    uint32_t kept = 12;
    assert(!S::host_resolve_from_candidates({}, 0, 0, -INFINITY, 1.0f, gp, &kept) && kept == 0);
    const float special[] = {NAN, INFINITY, -INFINITY, -0.0f};
    for (float temp : {0.0f, 0.6f, 1.5f}) {
        S::SamplingParams edge;
        edge.temperature = temp;
        edge.top_p = 0.9f;
        assert(S::sample_cpu_reference(special, 3, edge, 7) == S::kNoToken);
        assert(S::sample_tp_reference(S::split_shards(special, 4, 4), edge, 7) == 3);
        assert(S::sample_cpu_reference(nullptr, 0, edge, 7) == S::kNoToken);
    }
    bool rejected = false;
    try { (void)S::split_shards(special, 4, 0); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { S::validate_shard({special, 1, S::kNoToken}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { S::validate_sampler_extent(UINT32_MAX, UINT32_MAX, sizeof(float)); }
    catch (const std::overflow_error&) { rejected = true; }
    assert(rejected);
    assert(S::spec_accept_gumbel_tree(nullptr, nullptr, 0, nullptr).emitted.empty());

    // top_k=1 == greedy for any seed; min_p kills far tokens; top_p tiny keeps only the max.
    std::vector<float> r = {0.5f, 2.0f, 1.9f, -3.0f, 1.0f, 1.95f};
    for (uint64_t seed = 0; seed < 200; ++seed) {
        S::SamplingParams a; a.temperature = 1.0f; a.seed = seed; a.top_k = 1;
        assert(S::sample_cpu_reference(r.data(), 6, a, seed * 3) == 1);
        S::SamplingParams b; b.temperature = 1.0f; b.seed = seed; b.min_p = 0.5f;   // keeps L >= 2 + ln .5
        const uint32_t t = S::sample_cpu_reference(r.data(), 6, b, 7);
        assert(t == 1 || t == 2 || t == 5);
        S::SamplingParams c; c.temperature = 1.0f; c.seed = seed; c.top_p = 0.01f;
        assert(S::sample_cpu_reference(r.data(), 6, c, 9) == 1);
        S::SamplingParams d; d.temperature = 1.0f; d.seed = seed; d.top_k = 3;
        const uint32_t u = S::sample_cpu_reference(r.data(), 6, d, 11);
        assert(u == 1 || u == 2 || u == 5);
    }
    std::printf("  [w10a] params validation + rep penalty/ban + greedy/top_k/top_p/min_p OK\n");
}

static void test_tp_identity() {
    std::mt19937_64 rng(0xA11CE);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::normal_distribution<float> N(0.0f, 1.0f);
    const uint32_t Vs[4] = {37, 100, 257, 1000};
    uint32_t n_bisect = 0, n_host = 0, n_minp = 0, n_all = 0, cases = 0;
    for (int ci = 0; ci < 360; ++ci) {
        const uint32_t V = Vs[ci % 4];
        std::vector<float> row(V);
        const int kind = (ci / 4) % 5;
        for (uint32_t i = 0; i < V; ++i) {
            switch (kind) {
                case 0: row[i] = N(rng) * 3.0f; break;                               // random
                case 1: row[i] = N(rng) * 0.5f + (i == V / 3 ? 12.0f : 0.0f); break; // peaked
                case 2: row[i] = N(rng) * 0.01f; break;                              // flat tail
                case 3: row[i] = float(int(U(rng) * 4.0f)); break;                   // exact ties
                default: row[i] = (U(rng) < 0.1f) ? -INFINITY : N(rng) * 2.0f; break; // banned holes
            }
        }
        S::SamplingParams p;
        p.seed = rng();
        const int pk = ci % 7;
        p.temperature = (pk == 6) ? 0.0f : 0.3f + U(rng) * 1.5f;
        if (pk == 0 || pk == 3 || pk == 5) p.top_p = 0.5f + U(rng) * 0.49f;
        if (pk == 1 || pk == 3) p.top_k = 1 + int(U(rng) * float(V));
        if (pk == 2 || pk == 5) p.min_p = U(rng) * 0.2f;
        if (pk == 4) { p.top_p = 0.95f; p.top_k = 40; p.min_p = 0.02f; }
        const uint64_t pos = rng() >> 20;
        S::SampleTrace tr1;
        const uint32_t t1 = S::sample_tp_reference(S::split_shards(row.data(), V, 1), p, pos, 256, &tr1);
        assert(t1 != S::kNoToken);
        for (uint32_t kc : {256u, 16u}) {
            for (uint32_t tp : {1u, 2u, 4u}) {
                S::SampleTrace tr;
                const uint32_t t = S::sample_tp_reference(S::split_shards(row.data(), V, tp), p, pos, kc, &tr);
                assert(t == t1);
                if (tp == 1 && kc == 16) {
                    if (tr.path == S::SamplePath::Bisection) ++n_bisect;
                    if (tr.path == S::SamplePath::HostCandidates) ++n_host;
                    if (tr.path == S::SamplePath::MinPOnly) ++n_minp;
                    if (tr.path == S::SamplePath::GumbelAll) ++n_all;
                }
                if (!p.is_greedy() && (p.has_top_k() || p.has_top_p())) {
                    S::SampleTrace tb;
                    const uint32_t tbis = S::sample_tp_reference(S::split_shards(row.data(), V, tp), p, pos, kc, &tb, true);
                    assert(tbis == t1 && tb.path == S::SamplePath::Bisection);
                    if (tr.path == S::SamplePath::HostCandidates) assert(tb.kept_n == tr.kept_n);
                }
            }
        }
        // Sampled token must be inside the independent reference's kept set.
        if (!p.is_greedy()) assert(ref_probs(row, p)[t1] > 0.0);
        ++cases;
    }
    assert(cases >= 300 && n_bisect > 10 && n_host > 10 && n_minp > 5);
    std::printf("  [w10a] TP=1==2==4 exact on %u cases (kc 256/16, forced bisection agrees; paths host=%u bisect=%u minp=%u all=%u)\n",
                cases, n_host, n_bisect, n_minp, n_all);
}

static void test_chi_squared() {
    const std::vector<float> row = {3.0f, 2.6f, 2.5f, 2.2f, 2.0f, 1.8f, 1.5f, 1.4f, 1.0f, 0.7f, 0.5f, 0.2f, -0.5f, -1.0f, -2.0f, -4.0f};
    S::SamplingParams p; p.temperature = 0.7f; p.top_p = 0.9f; p.min_p = 0.05f;
    const std::vector<double> pr = ref_probs(row, p);
    std::vector<uint32_t> cnt(16, 0);
    const uint32_t n = 20000;
    for (uint32_t s = 0; s < n; ++s) {
        p.seed = 0x9E3779B97F4A7C15ull * (s + 1);
        const uint32_t t = S::sample_tp_reference(S::split_shards(row.data(), 16, 1 + (s % 3 == 0) * 3), p, 4242, 256);
        ++cnt[t];
    }
    double chi = 0; int kept = 0;
    for (int i = 0; i < 16; ++i) {
        if (pr[i] == 0.0) { assert(cnt[i] == 0); continue; }
        ++kept;
        const double e = pr[i] * n;
        chi += (cnt[i] - e) * (cnt[i] - e) / e;
    }
    static const double crit[16] = {0, 10.83, 13.82, 16.27, 18.47, 20.52, 22.46, 24.32, 26.12, 27.88, 29.59, 31.26, 32.91, 34.53, 36.12, 37.70};
    assert(kept >= 3);
    std::printf("  [w10a] chi2 = %.2f (df=%d, crit@0.001 = %.2f)\n", chi, kept - 1, crit[kept - 1]);
    assert(chi < crit[kept - 1]);
}

static void test_spec_chain_and_tree() {
    const uint32_t V = 24;
    S::SamplingParams p; p.temperature = 0.9f; p.top_p = 0.95f; p.top_k = 12; p.seed = 777;
    auto pick = [&](const std::vector<uint32_t>& ctx) {
        const auto lg = toy_logits(ctx, V);
        return S::sample_tp_reference(S::split_shards(lg.data(), V, 2), p, ctx.size(), 256);
    };
    const std::vector<uint32_t> prompt = {1, 5, 9};
    const size_t N = 48;
    std::vector<uint32_t> base = prompt;
    while (base.size() < prompt.size() + N) base.push_back(pick(base));
    std::mt19937_64 rng(99);
    // Chain
    std::vector<uint32_t> ch = prompt;
    uint32_t acc_total = 0;
    while (ch.size() < prompt.size() + N) {
        std::vector<uint32_t> draft, ctx = ch;
        for (int j = 0; j < 4; ++j) { uint32_t d = (rng() % 10 < 7) ? pick(ctx) : uint32_t(rng() % V); draft.push_back(d); ctx.push_back(d); }
        std::vector<uint32_t> win; ctx = ch;
        for (int j = 0; j <= 4; ++j) { win.push_back(pick(ctx)); if (j < 4) ctx.push_back(draft[j]); }
        const auto r = S::spec_accept_gumbel_chain(draft.data(), 4, win.data());
        acc_total += r.n_accepted;
        for (uint32_t j = 0; j < r.n_accepted; ++j) ch.push_back(draft[j]);
        ch.push_back(r.bonus);
    }
    ch.resize(base.size());
    assert(ch == base && acc_total > 0);
    // Tree (DDTree-like, depth 3, branching 3)
    std::vector<uint32_t> tr = prompt;
    while (tr.size() < prompt.size() + N) {
        std::vector<int32_t> parent = {-1};
        std::vector<uint32_t> tok = {0};
        std::vector<std::vector<uint32_t>> path = {{}};
        for (uint32_t node = 0; node < parent.size(); ++node) {
            if (path[node].size() >= 3) continue;
            std::vector<uint32_t> ctx = tr; ctx.insert(ctx.end(), path[node].begin(), path[node].end());
            std::vector<uint32_t> kids;
            if (rng() % 10 < 6) kids.push_back(pick(ctx));
            while (kids.size() < 3) { const uint32_t t = uint32_t(rng() % V); if (std::find(kids.begin(), kids.end(), t) == kids.end()) kids.push_back(t); }
            for (uint32_t t : kids) { parent.push_back(int32_t(node)); tok.push_back(t); auto pp = path[node]; pp.push_back(t); path.push_back(pp); }
        }
        std::vector<uint32_t> win(parent.size());
        for (size_t i = 0; i < parent.size(); ++i) { std::vector<uint32_t> ctx = tr; ctx.insert(ctx.end(), path[i].begin(), path[i].end()); win[i] = pick(ctx); }
        const auto r = S::spec_accept_gumbel_tree(parent.data(), tok.data(), uint32_t(parent.size()), win.data());
        for (uint32_t nd : r.nodes) tr.push_back(tok[nd]);
        tr.push_back(r.emitted.back());
        assert(r.emitted.size() == r.nodes.size() + 1);
    }
    tr.resize(base.size());
    assert(tr == base);
    // Multi-branch acceptance probability == sum_{c in children} p~(c), within 3 sigma.
    const std::vector<uint32_t> ctx = {4, 4, 2};
    const auto lg = toy_logits(ctx, V);
    const auto pr = ref_probs(lg, p);
    std::vector<uint32_t> ord(V); for (uint32_t i = 0; i < V; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return pr[a] > pr[b]; });
    const std::vector<uint32_t> children = {ord[0], ord[2], ord[5]};
    double analytic = 0; for (uint32_t c : children) analytic += pr[c];
    const uint32_t n = 20000; uint32_t hits = 0;
    for (uint32_t s = 0; s < n; ++s) {
        S::SamplingParams q = p; q.seed = 0xC0FFEEull + 7919ull * s;
        const uint32_t w = S::sample_tp_reference(S::split_shards(lg.data(), V, 4), q, ctx.size(), 256);
        hits += std::find(children.begin(), children.end(), w) != children.end();
    }
    const double emp = double(hits) / n, sig = std::sqrt(analytic * (1 - analytic) / n);
    std::printf("  [w10a] spec=0==chain==DDTree; accept emp %.4f vs analytic %.4f (3sig %.4f)\n", emp, analytic, 3 * sig);
    assert(std::fabs(emp - analytic) <= 3 * sig + 1e-3);
}

static void run_all() {
    test_philox_and_gumbel();
    test_params_and_filters();
    test_tp_identity();
    test_chi_squared();
    test_spec_chain_and_tree();
    std::printf("  [w10a] xe2_sampler.hpp: ALL OK\n");
}
}  // namespace wave10a_sampler

static void test_tokenizer_segment_memo() {
    const TokenizerTestDir tmp;
    const auto load = [&](int id) {
        std::ofstream(tmp.dir / "tokenizer.json")
            << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":)" << id
            << R"(},"merges":[["a","b"]]}})";
        return b70::GGUFTokenizer::from_hf_dir(tmp.dir.string());
    };
    const auto first = load(2), second = load(3);
    // Spaces and z have no byte IDs here. Each 3-byte " ab" still emits
    // one merged ID, while " zz" emits none. Never merge across " a b".
    std::string text;
    for (int i = 0; i < 512; ++i) text += " ab zz a b";
    wave8v::EnvGuard memo("ARCANE_TOK_SEGMENT_MEMO");
    for (const char* mode : {static_cast<const char*>(nullptr), "", "false", "0", "1", "2"}) {
        memo.set(mode);
        for (int id : {2, 3, 2}) {
            std::vector<int32_t> expected;
            for (int i = 0; i < 512; ++i) expected.insert(expected.end(), {id, 0, 1});
            const auto& tok = id == 2 ? first : second;
            assert(tok.encode(text, false, false) == expected);
            assert(tok.encode(text, false, true) == expected);
        }
    }
    std::printf("[PASS] Segment memo preserves missing bytes, word boundaries and per-model IDs\n");
}

int main() {
    test_bf16_split3();
    test_ggml_geometry_and_helpers();
    test_q5_0_embed_lookup();
    test_prism_ternary_dequant();
    test_q20_iq1s_dequant();
    test_q2k_q3k_dequant();
    test_iq1s_tile();
    test_planar_kquant_repack_and_dequant();
    test_tp_reduction_and_alignment();
    test_tp_q12_64_pack_and_reduce();
    test_tp_worker_pool_and_simd_bit_exact();
    test_moe_router_determinism();
    test_moe_grouping_tile_bounds();
    test_qwen4_ple_ngram_hash();
    test_qwen4_ple_wide_slot_history();
    test_qwen4_iq4_nl_dequant();
    test_qwen4_hc_mix_and_combine();
    test_qwen4_qsa_kpool_and_tail();
    test_qwen4_split_gguf_autodiscovery();
    test_qwen4_mtp_weights_override();
    test_qwen4_p0_bounds_and_metadata_validation();
    test_qwen4_mtp_pos0_and_softplus();
    test_w2a_bf16_cert_and_shortlist();
    test_utf8_stream_decoder();
    test_qwen4_chat_template_effort();
    test_qwen4_native_tokenizer();
    test_w4a_argmax_prob_and_adaptive_mtp();
    test_xebit4_format_and_safetensors();
    test_dflash2_and_verify_scope();
    test_wave8e_quality_mode_and_spec_accept();
    test_wave8g_prompt_lookup();
    test_wave8g_bf16_decode_wire();
    test_wave8h_df2_shortlist();
    test_wave8i_ddtree();
    test_wave8j_speed_topk();
    test_wave8k_tp_p2p();
    test_wave8v_tracka_fixes();
    test_wave8w_codex_fixes();
    test_wave8x_gdn_fused_plan();
    test_wave8x_codex_fixes();
    test_wave8y_qsa_decode();
    test_wave9r_host_prefix_cache();
    test_live_gguf_headers_readonly();
    test_ple_sharded_bf16_mapping();
    test_bpe_initial_pair();
    test_tokenizer_segment_memo();
    test_tiktoken_model_fixture();
    test_tiktoken_model_loader();
    wave10a_sampler::run_all();
    std::printf("ALL SHARED CPU UNIT TESTS PASSED!\n");
    return 0;
}
