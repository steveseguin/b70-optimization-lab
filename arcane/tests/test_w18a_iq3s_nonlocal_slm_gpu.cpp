// Card 5: run unmasked or with ONEAPI_DEVICE_SELECTOR=level_zero:5.
// Compare the raw IQ3_S gate/up reader with and without the nonlocal SLM skip.
#include "device.hpp"
#include "iquant_lut_cache.hpp"
#include "kernel_plan_config.hpp"
#include "xe2_iquant_gguf.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

int main() try {
    constexpr int K = 512, experts = 32, max_ff = 512, max_m = 7, max_top_k = 8;
    constexpr size_t block_bytes = b70::iquant_detail::block_bytes(b70::GGML_IQ3_S);
    static_assert(block_bytes == 110);
    if (!b70::kernel_plan::iquant_moe_plan().iq3s_moe_fast)
        throw std::runtime_error("B70_IQ3S_MOE_FAST=0 disables the SLM reader under test");

    std::mt19937 rng(0x18a391u);
    // Two blocks per row. All grid, sign and subscale bits are valid. Bound the FP16 scale.
    std::vector<uint8_t> weights(2 * experts * max_ff * (K / 256) * block_bytes);
    for (size_t i = 0; i < weights.size(); i += block_bytes) {
        const uint16_t d = static_cast<uint16_t>(0x1000u + (rng() & 0x03ffu));
        weights[i] = static_cast<uint8_t>(d);
        weights[i + 1] = static_cast<uint8_t>(d >> 8);
        for (size_t j = 2; j < block_bytes; ++j) weights[i + j] = static_cast<uint8_t>(rng());
    }
    std::vector<float> x(max_m * K);
    for (float& v : x) v = static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
    int32_t ids[max_m * max_top_k];
    // Opposite phases also expose a skipped write common to both paths. Guard the last odd row.
    constexpr size_t capacity = max_m * max_top_k * max_ff + 1;
    std::vector<uint32_t> poison(capacity + 1), ref(capacity), got(capacity);
    for (size_t i = 0; i < poison.size(); ++i) poison[i] = (i & 1) ? 0x80000000u : 0x7fc00000u;

    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    const int card = selector && std::strcmp(selector, "level_zero:5") == 0 ? 0 : 5;
    b70::DeviceContext dev(b70::enumerate_intel_gpus().at(card), card);
    auto& q = dev.q;
    auto* W_gate = dev.alloc_dev<uint8_t>(weights.size());
    auto* X = dev.alloc_dev<float>(x.size());
    auto* exp_ids = dev.alloc_dev<int32_t>(max_m * max_top_k);
    auto* baseline = dev.alloc_dev<float>(capacity);
    auto* candidate = dev.alloc_dev<float>(capacity);
    q.memcpy(W_gate, weights.data(), weights.size());
    q.memcpy(X, x.data(), x.size() * sizeof(float));

    int cases = 0;
    // R=2 makes FF=31 and 32 both aligned. FF=33 and 258 straddle expert boundaries.
    for (int FF : {16, 31, 32, 33, 48, 128, 255, 256, 258, 384, 512})
    for (int M : {1, 4, 7})
    for (int top_k : {1, 3, 8})
    for (int ranks : {1, 2, 4})
    for (int rank = 0; rank < ranks; ++rank)
    for (int pattern = 0; pattern < 3; ++pattern) {
        const int span = experts / ranks;
        const int exp_lo = rank * span, exp_hi = exp_lo + span;
        for (int mk = 0; mk < M * top_k; ++mk) {
            const bool local = pattern == 0 || (pattern == 2 && (mk & 1) == 0);
            // Use the next shard for misses, wrapping on the last rank. With one rank
            // synthetic IDs just above the upper bound exercise the same rejection.
            const int remote = ranks == 1 ? exp_hi : exp_hi % experts;
            ids[mk] = (local ? exp_lo : remote) + mk % span;
        }
        q.memcpy(exp_ids, ids, M * top_k * sizeof(int32_t));
        const size_t n = static_cast<size_t>(M) * top_k * FF;
        const size_t bytes = (n + 1) * sizeof(float);
        for (bool fused : {false, true})
        for (bool geglu : {false, true}) {
            const uint8_t* W_up = fused ? nullptr : W_gate + weights.size() / 2;
            auto run = [&](bool skip, float* out, uint32_t* host) {
                q.memcpy(out, poison.data() + skip, bytes);
                b70::IquantMoePlan plan = b70::kernel_plan::iquant_moe_plan();
                plan.iq3s_skip_nonlocal_slm = skip;
                if (!b70::try_launch_iquant_moe_gate_up_act(
                        q, b70::iquant_detail::device_lut(q), plan, b70::GGML_IQ3_S, geglu, W_gate, W_up, X, exp_ids, out,
                        M, top_k, FF, K, exp_lo, exp_hi))
                    throw std::runtime_error("IQ3_S gate/up launch rejected");
                q.memcpy(host, out, bytes);
            };
            run(false, baseline, ref.data());
            run(true, candidate, got.data());
            q.wait_and_throw();

            auto fail = [&](const char* why, size_t i) {
                std::fprintf(stderr, "%s FF=%d M=%d top_k=%d rank=%d/%d pattern=%d fused=%d "
                             "geglu=%d i=%zu ref=0x%08x got=0x%08x\n", why, FF, M, top_k,
                             rank, ranks, pattern, fused, geglu, i, ref[i], got[i]);
                return 1;
            };
            if (ref[n] != poison[n] || got[n] != poison[n + 1]) return fail("overrun", n);
            if (std::memcmp(ref.data(), got.data(), n * sizeof(float)) != 0) {
                size_t i = 0;
                while (ref[i] == got[i]) ++i;
                return fail("bit mismatch", i);
            }
            for (size_t i = 0; i < n; ++i) {
                const int eid = ids[i / FF];
                if ((eid < exp_lo || eid >= exp_hi) && got[i] != 0x00000000u)
                    return fail("nonlocal output is not +0.0f", i);
            }
            ++cases;
        }
    }
    std::printf("PASS test_w18a_iq3s_nonlocal_slm_gpu: %d cases, 0 ULP\n", cases);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL test_w18a_iq3s_nonlocal_slm_gpu: %s\n", e.what());
    return 1;
}
