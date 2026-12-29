// From arcane/ (bash):
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Werror -Wno-overriding-option -fp-model=precise -ffp-contract=off -Iinclude/{runtime,loaders,kernels/{dpas,moe,quant}} tests/test_w17z_q5_0_embed_gpu.cpp -o /tmp/w17z_embed
//   ONEAPI_DEVICE_SELECTOR=level_zero:5 /tmp/w17z_embed
#include "device.hpp"
#include "xe2_gemv.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

int main() try {
    constexpr int vocab = 32, max_m = 17;
    b70::DeviceContext dev(b70::enumerate_intel_gpus().at(0), 0);
    auto* d_tokens = dev.alloc_dev<int32_t>(max_m);
    int cases = 0;
    for (int embd : {32, 64, 896, 1536}) {
        const int blocks = embd / 32;
        std::vector<uint8_t> weights(vocab * blocks * 22);
        std::vector<float> reference(vocab * embd), actual(max_m * embd);
        for (int tok = 0; tok < vocab; ++tok) {
            for (int b = 0; b < blocks; ++b) {
                // Pack known values and retain their CPU results independently of the decoder.
                auto* blk = weights.data() + (tok * blocks + b) * 22;
                const int frac = (tok * 37 + b * 13) & 1023;
                const bool neg = (tok + b) & 1;
                const uint16_t fp16 = (neg ? 0xbc00 : 0x3c00) | frac;
                const float d = (neg ? -1.0f : 1.0f) * (1.0f + frac / 1024.0f);
                blk[0] = static_cast<uint8_t>(fp16);
                blk[1] = static_cast<uint8_t>(fp16 >> 8);
                for (int i = 0; i < 32; ++i) {
                    // One-hot qh rotates through all 32 positions, including bit 31.
                    const bool high = i == ((tok + b) & 31);
                    const int nibble = (i + (i / 16) * 7 + tok * 3 + b) & 15;
                    if (high) blk[2 + i / 8] |= 1u << (i % 8);
                    blk[6 + i % 16] |= nibble << (4 * (i / 16));
                    reference[tok * embd + b * 32 + i] = d * (high ? nibble : nibble - 16);
                }
            }
        }
        auto* d_weights = dev.alloc_dev<uint8_t>(weights.size());
        auto* d_out = dev.alloc_dev<float>(actual.size());
        dev.q.memcpy(d_weights, weights.data(), weights.size());
        int next = 0;
        for (int M = 1; M <= max_m; ++M) {
            // The 36 IDs across M=1..8 cover every row on both input paths.
            int32_t ids[max_m];
            b70::InlineTokens8 inline_toks{};
            for (int m = 0; m < M; ++m) {
                ids[m] = (11 * next++ + 5) % vocab;
                if (M <= 8) inline_toks.ids[m] = ids[m];
            }
            dev.q.memcpy(d_tokens, ids, M * sizeof(int32_t));
            const size_t bytes = M * embd * sizeof(float);
            for (float scale : {1.0f, 2.5f}) {
                for (bool use_inline : {false, true}) {
                    if (use_inline && M > 8) continue;
                    dev.q.memset(d_out, 0xff, bytes);
                    b70::launch_embed_lookup(dev.q, b70::GGML_Q5_0, d_weights,
                                             use_inline ? nullptr : d_tokens, d_out, M, embd,
                                             scale, use_inline ? inline_toks : b70::InlineTokens8{});
                    dev.q.memcpy(actual.data(), d_out, bytes).wait_and_throw();
                    for (int j = 0; j < M * embd; ++j) {
                        const int tok = ids[j / embd], k = j % embd;
                        const auto want = std::bit_cast<uint32_t>(reference[tok * embd + k] * scale);
                        const auto got = std::bit_cast<uint32_t>(actual[j]);
                        if (got != want) {
                            std::fprintf(stderr, "FAIL Q5_0 M=%d embd=%d scale=%g inline=%d tok=%d k=%d "
                                         "expected=0x%08x got=0x%08x\n", M, embd, scale, use_inline,
                                         tok, k, want, got);
                            return 1;
                        }
                    }
                    ++cases;
                }
            }
        }
    }
    std::printf("PASS Q5_0 embedding lookup: %d cases, 0 ULP\n", cases);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL Q5_0 embedding lookup: %s\n", e.what());
    return 1;
}
