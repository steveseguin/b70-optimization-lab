// Host-only CPU conformance & Muse-1.5-30B footprint screen for kernels/quant/q4_f_conformance.hpp (#592).
// Verifies exact 132-byte/256-weight (4.125 bpw) Q4_F layout, bit-level nibble packing/unpacking,
// exact IEEE-754 binary16 round-to-nearest-even (signed zero, subnormals, ties-to-even, 65504, Inf, NaN),
// 0-ULP Meta fractional-offset preservation, FP64 dot-product parity, and Muse-1.5-30B Q4_F vs Q4_K math.
//
// Build: g++ / clang++ -O2 -std=c++20 -fno-fast-math -Wall -Wextra -Werror -fsanitize=address,undefined
//        -Iarcane/include -Iarcane/include/kernels/quant arcane/tests/test_q4_f_conformance_592_cpu.cpp
#include "kernels/quant/q4_f_conformance.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_layout_and_nibble_pack_unpack() {
    using namespace b70::quant::q4f;
    static_assert(offsetof(BlockQ4F, d) == 0u && offsetof(BlockQ4F, o) == 2u &&
                  offsetof(BlockQ4F, qs) == 4u && sizeof(BlockQ4F) == 132u,
                  "Exact upstream llama.cpp #35521 ggml-common.h wire layout");
    check(offsetof(BlockQ4F, d) == 0u && offsetof(BlockQ4F, o) == 2u && offsetof(BlockQ4F, qs) == 4u,
          "#592 wire-layout: exact upstream offsets (d@0, o@2, qs@4)");
    check(sizeof(BlockQ4F) == 132u, "#592 layout: BlockQ4F is strictly 132 bytes");
    check(std::abs(kBitsPerWeight - 4.125) < 1e-12, "#592 layout: exact 4.125 bpw");

    // Exact little-endian upstream static byte fixture (llama.cpp #35521 ggml-common.h):
    //   bytes 0..1 = 00 3c -> d = 0x3C00 = 1.0f
    //   bytes 2..3 = 60 c7 -> o = 0xC760 = -7.375f
    //   byte  4    = 21    -> qs[0] = 0x21 (q0 = 1, q1 = 2), remaining qs[1..127] = 0x00
    //   first decoded value: (1.0f + (-7.375f)) * 1.0f == -6.375f!
    std::array<uint8_t, kBlockBytes> wire_fixture{};
    wire_fixture[0] = 0x00u;
    wire_fixture[1] = 0x3Cu;
    wire_fixture[2] = 0x60u;
    wire_fixture[3] = 0xC7u;
    wire_fixture[4] = 0x21u;
    BlockQ4F wire_blk{};
    std::memcpy(&wire_blk, wire_fixture.data(), kBlockBytes);
    check(wire_blk.d == 0x3C00u && wire_blk.o == 0xC760u && wire_blk.qs[0] == 0x21u,
          "#592 wire-fixture: exact little-endian header & first nibble byte decoded");
    float wire_out[kBlockElems]{};
    dequantize_block_q4f(wire_blk, wire_out);
    check(std::bit_cast<uint32_t>(wire_out[0]) == std::bit_cast<uint32_t>(-6.375f),
          "#592 wire-fixture: first decoded value == exact -6.375f (0 ULP)");
    check(std::bit_cast<uint32_t>(wire_out[1]) == std::bit_cast<uint32_t>(-5.375f) &&
              std::bit_cast<uint32_t>(wire_out[2]) == std::bit_cast<uint32_t>(-7.375f),
          "#592 wire-fixture: high nibble (-5.375f) and zero tail (-7.375f) bit-exact");

    std::array<uint8_t, kBlockElems> codes{};
    for (uint32_t i = 0; i < kBlockElems; ++i) {
        codes[i] = static_cast<uint8_t>((i * 7u + 3u) & 0x0Fu);
    }
    const uint16_t d_h = fp32_to_fp16_rne(0.0625f);
    const uint16_t off_h = fp32_to_fp16_rne(-7.375f); // exact Meta-style fractional offset!
    const BlockQ4F blk = pack_exact_codes(codes.data(), d_h, off_h);

    bool nibbles_exact = true;
    for (uint32_t i = 0; i < kBlockElems; ++i) {
        if (get_nibble(blk, i) != codes[i]) nibbles_exact = false;
    }
    check(nibbles_exact, "#592 nibble: all 256 packed nibbles round-trip bit-exactly");

    // 0-ULP Meta fractional-offset preservation: dequantize_block_q4f must match (q + off) * d bit-identically!
    float out[kBlockElems]{};
    dequantize_block_q4f(blk, out);
    const float d = fp16_to_fp32(d_h);
    const float off = fp16_to_fp32(off_h);
    bool deq_exact = true;
    for (uint32_t i = 0; i < kBlockElems; ++i) {
        const float expected = (static_cast<float>(codes[i]) + off) * d;
        if (std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(expected)) deq_exact = false;
    }
    check(deq_exact, "#592 fractional-offset: 0-ULP bit-exact preservation of Meta group-256 fractional offset (-7.375)");
}

void test_ieee754_binary16_boundaries() {
    using namespace b70::quant::q4f;
    // Signed zeros
    check(fp32_to_fp16_rne(+0.0f) == 0x0000u && std::bit_cast<uint32_t>(fp16_to_fp32(0x0000u)) == 0x00000000u,
          "#592 fp16: +0.0 exact");
    check(fp32_to_fp16_rne(-0.0f) == 0x8000u && std::bit_cast<uint32_t>(fp16_to_fp32(0x8000u)) == 0x80000000u,
          "#592 fp16: -0.0 sign bit preserved");

    // Smallest positive subnormal (2^-24 = 0x0001) & largest subnormal (0x03FF) & smallest normal (2^-14 = 0x0400)
    const float min_sub = std::ldexp(1.0f, -24);
    check(fp32_to_fp16_rne(min_sub) == 0x0001u && fp16_is_subnormal(0x0001u) && fp16_to_fp32(0x0001u) == min_sub,
          "#592 fp16: smallest subnormal 2^-24 exact");
    check(fp16_is_subnormal(0x03FFu) && fp32_to_fp16_rne(fp16_to_fp32(0x03FFu)) == 0x03FFu,
          "#592 fp16: largest subnormal round-trips exact");
    const float min_norm = std::ldexp(1.0f, -14);
    check(fp32_to_fp16_rne(min_norm) == 0x0400u && !fp16_is_subnormal(0x0400u) && fp16_to_fp32(0x0400u) == min_norm,
          "#592 fp16: smallest normal 2^-14 exact");

    // Round-to-nearest-even ties (1.0 + 0.5*2^-10 -> 1.0 even; 1.0 + 1.5*2^-10 -> 1.0 + 2*2^-10 even)
    check(fp32_to_fp16_rne(1.0f + std::ldexp(1.0f, -11)) == 0x3C00u, "#592 fp16: RNE tie-to-even down (0x3C00)");
    check(fp32_to_fp16_rne(1.0f + 3.0f * std::ldexp(1.0f, -11)) == 0x3C02u, "#592 fp16: RNE tie-to-even up (0x3C02)");

    // Max finite 65504, overflow 65520 -> +Inf, -Inf, and qNaN propagation.
    check(fp32_to_fp16_rne(65504.0f) == 0x7BFFu && fp16_is_finite(0x7BFFu) && fp16_to_fp32(0x7BFFu) == 65504.0f,
          "#592 fp16: max finite 65504.0 exact");
    check(fp32_to_fp16_rne(65520.0f) == 0x7C00u && !fp16_is_finite(0x7C00u) && std::isinf(fp16_to_fp32(0x7C00u)),
          "#592 fp16: overflow >= 65520 rounds to +Inf");
    check(fp32_to_fp16_rne(-std::numeric_limits<float>::infinity()) == 0xFC00u &&
              std::isinf(fp16_to_fp32(0xFC00u)) && fp16_to_fp32(0xFC00u) < 0.0f,
          "#592 fp16: -Inf preserved");
    const uint16_t nan_h = fp32_to_fp16_rne(std::numeric_limits<float>::quiet_NaN());
    check(!fp16_is_finite(nan_h) && std::isnan(fp16_to_fp32(nan_h)), "#592 fp16: qNaN preserved");

    // Exhaustive round-trip over ALL 63,488 finite binary16 bit patterns (0x0000..0x7BFF, 0x8000..0xFBFF)!
    bool all_63488_exact = true;
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        if (!fp16_is_finite(static_cast<uint16_t>(h))) continue;
        const float f = fp16_to_fp32(static_cast<uint16_t>(h));
        if (fp32_to_fp16_rne(f) != static_cast<uint16_t>(h)) {
            all_63488_exact = false;
            break;
        }
    }
    check(all_63488_exact, "#592 fp16: exhaustive 63,488/63,488 finite binary16 bit-patterns round-trip bit-exact!");

    // NaN/Inf header boundary check + subnormal dequantization check.
    BlockQ4F bad_d{}; bad_d.d = 0x7C00u; bad_d.o = 0x0000u;
    BlockQ4F bad_off{}; bad_off.d = 0x3C00u; bad_off.o = 0x7E01u;
    BlockQ4F sub_blk{}; sub_blk.d = 0x0001u; sub_blk.o = fp32_to_fp16_rne(-7.5f);
    check(!block_headers_finite(bad_d) && !block_headers_finite(bad_off) && block_headers_finite(sub_blk),
          "#592 headers: Inf/NaN scale or offset rejected fail-closed; subnormal finite accepted");
    float sub_out[kBlockElems]{};
    dequantize_block_q4f(sub_blk, sub_out);
    check(std::isfinite(sub_out[0]) && sub_out[0] == (-7.5f * min_sub),
          "#592 subnormal: exact dequantization with smallest subnormal FP16 scale");
}

void test_quantize_and_dot_product_parity_vs_fp64() {
    using namespace b70::quant::q4f;
    std::mt19937 rng(0x5922026u);
    std::uniform_real_distribution<float> w_dist(-1.2f, 2.4f); // asymmetric distribution (non-zero fractional offset!)
    std::uniform_real_distribution<float> x_dist(-2.0f, 2.0f);

    double direct_err_sq = 0.0, fact_err_sq = 0.0, ref_sq = 0.0;
    double max_abs_direct = 0.0, max_abs_fact = 0.0;
    double quant_mse_sq = 0.0, quant_sig_sq = 0.0;

    constexpr int N_BLOCKS = 512;
    for (int b = 0; b < N_BLOCKS; ++b) {
        float w[kBlockElems], x[kBlockElems], w_rec[kBlockElems];
        for (uint32_t i = 0; i < kBlockElems; ++i) {
            w[i] = w_dist(rng);
            x[i] = x_dist(rng);
        }
        const BlockQ4F blk = quantize_block_q4f(w);
        check(block_headers_finite(blk), "#592 quant: block headers finite");
        dequantize_block_q4f(blk, w_rec);
        for (uint32_t i = 0; i < kBlockElems; ++i) {
            const double diff = static_cast<double>(w_rec[i]) - static_cast<double>(w[i]);
            quant_mse_sq += diff * diff;
            quant_sig_sq += static_cast<double>(w[i]) * static_cast<double>(w[i]);
        }

        const double ref64 = dot_block_q4f_fp64(blk, x);
        const float got_dir = dot_block_q4f_direct_fp32(blk, x);
        const float got_fac = dot_block_q4f_factored_fp32(blk, x);
        const double ed = std::abs(static_cast<double>(got_dir) - ref64);
        const double ef = std::abs(static_cast<double>(got_fac) - ref64);
        if (ed > max_abs_direct) max_abs_direct = ed;
        if (ef > max_abs_fact) max_abs_fact = ef;
        direct_err_sq += ed * ed;
        fact_err_sq += ef * ef;
        ref_sq += ref64 * ref64;
    }

    const double rel_l2_dir = std::sqrt(direct_err_sq / ref_sq);
    const double rel_l2_fac = std::sqrt(fact_err_sq / ref_sq);
    const double sqnr_db = 10.0 * std::log10(quant_sig_sq / quant_mse_sq);
    std::printf("=== #592 Q4_F Dot-Product Parity vs FP64 (%d asymmetric blocks) ===\n", N_BLOCKS);
    std::printf("  direct_fp32   : rel_l2=%.3e  max_abs=%.3e\n", rel_l2_dir, max_abs_direct);
    std::printf("  factored_fp32 : rel_l2=%.3e  max_abs=%.3e\n", rel_l2_fac, max_abs_fact);
    std::printf("  asymmetric INT4 SQNR = %.2f dB\n", sqnr_db);
    check(rel_l2_dir < 1e-6 && rel_l2_fac < 1e-6, "#592 dot-parity: direct & factored FP32 within <1e-6 rel_l2 of FP64");
    check(sqnr_db > 21.0, "#592 quant: asymmetric Q4_F achieves >21 dB SQNR on uniform asymmetric weights");
}

void test_muse_30b_footprint_comparison() {
    using namespace b70::quant::q4f;
    const auto c = compute_muse_30b_q4f_vs_q4k();
    constexpr double kGiB = static_cast<double>(1ull << 30);
    std::printf("=== #592 Muse-1.5-30B Footprint (Q4_F 4.125 bpw vs Q4_K 4.500 bpw) ===\n");
    std::printf("  trunk_params=%llu (%.2fB) | embed+head=%llu (%.2fB)\n",
                static_cast<unsigned long long>(c.trunk_quant_params),
                static_cast<double>(c.trunk_quant_params) / 1e9,
                static_cast<unsigned long long>(c.embed_and_head_params),
                static_cast<double>(c.embed_and_head_params) / 1e9);
    std::printf("  Q4_F trunk=%.3f GiB (all=%.3f GiB) | Q4_K trunk=%.3f GiB (all=%.3f GiB) | savings=%.3f GiB (%.2f%%)\n",
                static_cast<double>(c.q4f_trunk_bytes) / kGiB,
                static_cast<double>(c.q4f_all_quant_bytes) / kGiB,
                static_cast<double>(c.q4k_trunk_bytes) / kGiB,
                static_cast<double>(c.q4k_all_quant_bytes) / kGiB,
                static_cast<double>(c.savings_trunk_bytes) / kGiB,
                c.savings_pct);
    check(c.q4f_trunk_bytes < c.q4k_trunk_bytes, "#592 muse: Q4_F strictly smaller than Q4_K");
    check(std::abs(c.savings_pct - (100.0 / 12.0)) < 1e-6, "#592 muse: exact 8.333% weight-byte savings vs Q4_K");
}

} // namespace

int main() {
    test_layout_and_nibble_pack_unpack();
    test_ieee754_binary16_boundaries();
    test_quantize_and_dot_product_parity_vs_fp64();
    test_muse_30b_footprint_comparison();
    if (g_failures == 0) {
        std::printf("CPU_Q4_F_CONFORMANCE_592 PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_Q4_F_CONFORMANCE_592 FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
