// Muse Glimmer Wave-2AL Track B pure-CPU gate: wiring predicates for Q3_K / Q2_K band-permuted weights
// (muse_glimmer_k23_fast.hpp, 0 B LUT VRAM) into muse_glimmer_graph.hpp.
// Pure host C++20, no SYCL. Includes the real muse_glimmer_graph.hpp and muse_glimmer_k23_fast.hpp under
// B70_SHARED_HOST_ONLY: env toggles, type/shape predicates and CPU band permute/unpermute are tested for real.
// Build & run (from repo root):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant -Iarcane/include/kernels/sampling arcane/tests/test_muse_2al_k23_wiring_cpu.cpp -o /tmp/test_muse_2al_k23_wiring_cpu && /tmp/test_muse_2al_k23_wiring_cpu
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/muse_glimmer_graph.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using b70::GGML_IQ4_XS;
using b70::GGML_Q2_K;
using b70::GGML_Q3_K;
using b70::GGML_Q4_K;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;

int checks = 0, failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what);
}

void test_k23_permute_eligible_truth_table() {
    using b70::muse::k23_permute_eligible;
    int true_rows = 0;
    for (int mask = 0; mask < 32; ++mask) {
        const bool k23_fast_on = (mask & 16) != 0;
        const bool is_xe_lpg = (mask & 8) != 0;
        const bool supported_shape = (mask & 4) != 0;
        const bool already_packed = (mask & 2) != 0;
        const bool has_row_alias_or_embed_skip = (mask & 1) != 0;
        const bool expected = k23_fast_on && !is_xe_lpg && supported_shape &&
                              !already_packed && !has_row_alias_or_embed_skip;
        check(k23_permute_eligible(k23_fast_on, is_xe_lpg, supported_shape,
                                   already_packed, has_row_alias_or_embed_skip) == expected,
              "k23_permute_eligible exhaustive 32-row truth table");
        if (expected) ++true_rows;
    }
    check(true_rows == 1, "k23_permute_eligible has a single eligible truth-table row");
    check(k23_permute_eligible(true, false, true, false, false), "all-clear eligible");

    // Single-fault flips from the all-clear row: each guard independently vetoes.
    check(!k23_permute_eligible(false, false, true, false, false), "B70_MUSE_K23_FAST off blocks permute");
    check(!k23_permute_eligible(true, true, true, false, false), "is_xe_lpg=true blocks permute");
    check(!k23_permute_eligible(true, false, false, false, false),
          "supported_shape=false (Q4_K/Q5_K/Q6_K/IQ or unaligned shape) blocks permute");
    check(!k23_permute_eligible(true, false, true, true, false),
          "already_packed=true (vnni_packed / kq_xmx / iq_permuted) blocks permute");
    check(!k23_permute_eligible(true, false, true, false, true),
          "has_row_alias_or_embed_skip=true (token_embd, unaligned output shard, inactive loader) blocks permute");
}

void test_k23_use_dpas_truth_table() {
    using b70::muse::k23_use_dpas;
    int true_rows = 0;
    for (int mask = 0; mask < 4; ++mask) {
        const bool k23_dpas_on = (mask & 2) != 0;
        const bool is_lossless = (mask & 1) != 0;
        const bool expected = k23_dpas_on && !is_lossless;
        check(k23_use_dpas(k23_dpas_on, is_lossless) == expected, "k23_use_dpas exhaustive 4-row truth table");
        if (expected) ++true_rows;
    }
    check(true_rows == 1, "k23_use_dpas has a single true row");
    // Lossless NEVER uses DPAS even when B70_MUSE_K23_DPAS=1.
    check(!k23_use_dpas(false, true), "Lossless + dpas off -> exact FP32");
    check(!k23_use_dpas(true, true), "Lossless + dpas on -> still exact FP32 (K23_DPAS must never affect Lossless)");
    check(k23_use_dpas(true, false), "non-Lossless + dpas on -> fast DPAS");
    check(!k23_use_dpas(false, false), "non-Lossless + dpas off -> exact FP32");
}

void test_assistant_head_hook_needed_truth_tables() {
    using b70::muse::assistant_head_hook_needed;
    // 3-arg callers (including Wave-2AK's test) keep identical results via the default 4th argument.
    struct Row3 { bool kq_xmx, iq_permuted, split, expected; };
    static constexpr Row3 kRows3[8] = {
        {false, false, false, false},
        {false, false, true,  false},
        {false, true,  false, true},
        {false, true,  true,  false},
        {true,  false, false, true},
        {true,  false, true,  false},
        {true,  true,  false, true},
        {true,  true,  true,  false},
    };
    for (const auto& r : kRows3) {
        check(assistant_head_hook_needed(r.kq_xmx, r.iq_permuted, r.split) == r.expected,
              "assistant_head_hook_needed 3-arg explicit truth-table row");
        check(assistant_head_hook_needed(r.kq_xmx, r.iq_permuted, r.split, false) == r.expected,
              "assistant_head_hook_needed 3-arg == 4-arg with k23_permuted=false");
    }
    // Exhaustive 16-row 4-arg truth table.
    for (int mask = 0; mask < 16; ++mask) {
        const bool kq = (mask & 8) != 0, iq = (mask & 4) != 0, split = (mask & 2) != 0, k23 = (mask & 1) != 0;
        const bool expected = (kq || iq || k23) && !split;
        check(assistant_head_hook_needed(kq, iq, split, k23) == expected,
              "assistant_head_hook_needed exhaustive 16-row 4-arg formula");
        if (k23) check(!assistant_head_hook_needed(kq, iq, true, k23),
                       "split head never hooks even when k23_permuted=true");
    }
    check(assistant_head_hook_needed(false, false, false, true), "k23_permuted-only head hooks when not split");
    check(!assistant_head_hook_needed(false, false, true, true), "k23_permuted split head does not hook");
}

void test_real_env_toggles_and_cached_snapshots() {
    using namespace b70::muse::k23fast;

    // Default on when both env vars are unset (Wave-2AL flip; =0 rollback tested below).
    ::unsetenv("B70_MUSE_K23_FAST");
    ::unsetenv("B70_MUSE_K23_DPAS");
    check(env_k23_fast_enabled(), "K23_FAST default on when unset");
    check(env_k23_dpas_enabled(), "K23_DPAS default on when unset");

    // FAST=1 with DPAS=0 enables permute but not DPAS.
    ::setenv("B70_MUSE_K23_FAST", "1", 1);
    ::setenv("B70_MUSE_K23_DPAS", "0", 1);
    check(env_k23_fast_enabled(), "K23_FAST=1 enables master switch");
    check(!env_k23_dpas_enabled(), "K23_DPAS=0 disables DPAS while K23_FAST=1");

    // DPAS=1 gated by FAST=0.
    ::setenv("B70_MUSE_K23_FAST", "0", 1);
    ::setenv("B70_MUSE_K23_DPAS", "1", 1);
    check(!env_k23_fast_enabled(), "K23_FAST=0 disables master switch");
    check(!env_k23_dpas_enabled(), "K23_DPAS=1 cannot enable DPAS when K23_FAST=0");

    // Unset K23_FAST defaults ON so K23_DPAS=1 is also ON.
    ::unsetenv("B70_MUSE_K23_FAST");
    check(env_k23_fast_enabled() && env_k23_dpas_enabled(), "K23_DPAS=1 with default K23_FAST enables both");

    // FAST=1 DPAS=1 enables both; cached snapshot survives later setenv changes.
    ::setenv("B70_MUSE_K23_FAST", "1", 1);
    ::setenv("B70_MUSE_K23_DPAS", "1", 1);
    check(env_k23_fast_enabled() && env_k23_dpas_enabled(), "K23_FAST=1 K23_DPAS=1 enables both");
    const bool cached_fast = env_k23_fast_enabled();
    const bool cached_dpas = env_k23_dpas_enabled();
    ::setenv("B70_MUSE_K23_FAST", "0", 1);
    ::setenv("B70_MUSE_K23_DPAS", "0", 1);
    check(!env_k23_fast_enabled() && !env_k23_dpas_enabled(), "live env=0 observed by fresh calls");
    check(cached_fast && cached_dpas, "cached fast/dpas booleans survive later setenv=0");
    check(b70::muse::k23_use_dpas(cached_dpas, false), "cached dpas snapshot still drives non-Lossless dispatch");
    check(!b70::muse::k23_use_dpas(cached_dpas, true), "cached dpas snapshot still forbidden in Lossless");

    // Opposite-direction snapshot: cached off survives later setenv=1.
    ::unsetenv("B70_MUSE_K23_DPAS");
    ::setenv("B70_MUSE_K23_FAST", "0", 1);
    const bool cached_fast_off = env_k23_fast_enabled();
    const bool cached_dpas_off = env_k23_dpas_enabled();
    ::setenv("B70_MUSE_K23_FAST", "1", 1);
    ::setenv("B70_MUSE_K23_DPAS", "1", 1);
    check(!cached_fast_off && !cached_dpas_off, "cached off booleans survive later setenv=1");
    check(!b70::muse::k23_permute_eligible(cached_fast_off, false, true, false, false),
          "cached K23_FAST=0 snapshot keeps load eligibility off after env flips to 1");

    ::unsetenv("B70_MUSE_K23_FAST");
    ::unsetenv("B70_MUSE_K23_DPAS");
}

void test_k23_type_shape_and_tile_predicates() {
    using namespace b70::muse::k23fast;
    check(supported_type(GGML_Q3_K), "Q3_K supported");
    check(supported_type(GGML_Q2_K), "Q2_K supported");
    check(!supported_type(GGML_Q4_K) && !supported_type(GGML_Q5_K) &&
          !supported_type(GGML_Q6_K) && !supported_type(GGML_IQ4_XS),
          "Q4_K/Q5_K/Q6_K/IQ4_XS not supported by K23");

    check(block_hw(GGML_Q3_K) == 55 && block_hw(GGML_Q2_K) == 42, "block_hw: Q3_K=55, Q2_K=42 halfwords");
    check(block_hw(GGML_Q4_K) == 0, "block_hw=0 for unsupported type");
    check(tile_dw(GGML_Q3_K) == 440 && tile_dw(GGML_Q2_K) == 336, "tile_dw: Q3_K=440, Q2_K=336 dwords");
    check(tile_dw(GGML_Q4_K) == 0, "tile_dw=0 for unsupported type");

    check(valid_shape(GGML_Q3_K, 16, 256) && valid_shape(GGML_Q2_K, 32, 512),
          "valid_shape accepts aligned Q3_K/Q2_K shapes");
    check(valid_shape(GGML_Q3_K, 16, 1 << 20), "valid_shape accepts maximum K = 1M");
    check(!valid_shape(GGML_Q4_K, 32, 512), "valid_shape rejects unsupported type Q4_K");
    check(!valid_shape(GGML_Q3_K, 0, 512) && !valid_shape(GGML_Q3_K, -16, 512), "valid_shape rejects N <= 0");
    check(!valid_shape(GGML_Q2_K, 15, 512) && !valid_shape(GGML_Q2_K, 24, 512),
          "valid_shape rejects N not divisible by 16");
    check(!valid_shape(GGML_Q3_K, 16, 0) && !valid_shape(GGML_Q3_K, 16, -256), "valid_shape rejects K <= 0");
    check(!valid_shape(GGML_Q3_K, 16, 128) && !valid_shape(GGML_Q2_K, 16, 384),
          "valid_shape rejects K not divisible by 256");
    check(!valid_shape(GGML_Q3_K, 16, (1 << 20) + 256), "valid_shape rejects K > 1M");
}

void test_cpu_permute_round_trip_bijection() {
    using namespace b70::muse::k23fast;
    const uint32_t types[2] = {GGML_Q3_K, GGML_Q2_K};
    for (uint32_t t : types) {
        const int N = 48, K = 768;  // 3 bands of 16 rows x 3 blocks per row, non-uniform tail offsets
        const size_t bytes = size_t(N) * size_t(K / 256) * block_hw(t) * 2;
        std::vector<uint8_t> buf(bytes), perm(bytes);
        uint32_t state = 0x12345678u ^ (t * 2654435761u);
        for (size_t i = 0; i < bytes; ++i) {
            state = state * 1664525u + 1013904223u;
            buf[i] = static_cast<uint8_t>((state >> 24) ^ (i * 37 + i / 13));
        }
        perm = buf;
        check(permute_matrix_cpu(t, perm.data(), N, K), "permute_matrix_cpu returns true on valid Q3_K/Q2_K matrix");
        check(perm != buf, "permute_matrix_cpu changes byte order (non-trivial permutation)");
        check(unpermute_matrix_cpu(t, perm.data(), N, K), "unpermute_matrix_cpu returns true on permuted matrix");
        check(perm == buf, "permute -> unpermute round-trip restores exact original bytes (bijection)");

        // Double-permute is NOT identity; second inverse still recovers original.
        perm = buf;
        check(permute_matrix_cpu(t, perm.data(), N, K) && permute_matrix_cpu(t, perm.data(), N, K),
              "two consecutive permutes succeed");
        check(perm != buf, "double permute differs from raw");
        check(unpermute_matrix_cpu(t, perm.data(), N, K) && unpermute_matrix_cpu(t, perm.data(), N, K) &&
              perm == buf, "inverse is exact left/right inverse of permute");

        // Invalid inputs fail cleanly without touching data.
        std::vector<uint8_t> guard = buf;
        check(!permute_matrix_cpu(t, nullptr, N, K), "permute_matrix_cpu rejects null data");
        check(!permute_matrix_cpu(t, guard.data(), 15, K), "permute_matrix_cpu rejects unaligned N");
        check(!permute_matrix_cpu(t, guard.data(), N, K / 2), "permute_matrix_cpu rejects K not multiple of 256");
        check(!permute_matrix_cpu(GGML_Q4_K, guard.data(), N, K), "permute_matrix_cpu rejects Q4_K type");
        check(!unpermute_matrix_cpu(GGML_Q5_K, guard.data(), N, K), "unpermute_matrix_cpu rejects Q5_K type");
        check(guard == buf, "failed permute/unpermute calls leave buffer unchanged");
    }
}

void test_mutual_exclusivity_with_real_env_and_shapes() {
    using namespace b70::muse::k23fast;
    struct MockWeight {
        bool vnni_packed = false, kq_xmx = false, iq_permuted = false, k23_permuted = false;
    };
    // Mirrors the exact load-site guard expression in muse_glimmer_graph.hpp's matrix() lambda,
    // driving env and shape predicates through the real k23fast functions.
    for (int prior = 0; prior < 8; ++prior) {  // vnni_packed, kq_xmx, iq_permuted combinations
        for (int env = 0; env < 8; ++env) {
            MockWeight w;  // fresh MuseWeight: all layout flags start false
            w.vnni_packed = (prior & 4) != 0;
            w.kq_xmx = (prior & 2) != 0;
            w.iq_permuted = (prior & 1) != 0;
            const bool k23_fast_env = (env & 4) != 0;
            const bool k23_dpas_env = (env & 2) != 0;
            const bool supported_shape = (env & 1) != 0;
            if (k23_fast_env) ::setenv("B70_MUSE_K23_FAST", "1", 1);
            else ::setenv("B70_MUSE_K23_FAST", "0", 1);
            if (k23_dpas_env) ::setenv("B70_MUSE_K23_DPAS", "1", 1);
            else ::setenv("B70_MUSE_K23_DPAS", "0", 1);

            // Cached once at graph construction, as the graph caches env_k23_*_enabled().
            const bool k23_fast_on = env_k23_fast_enabled();
            const bool k23_dpas_on = env_k23_dpas_enabled();
            check(k23_fast_on == k23_fast_env, "real env_k23_fast_enabled matches K23_FAST setting");
            check(k23_dpas_on == (k23_fast_env && k23_dpas_env), "real env_k23_dpas_enabled gated by master switch");

            const uint32_t type = supported_shape ? GGML_Q3_K : GGML_Q4_K;
            const bool shape_ok = valid_shape(type, 32, 512) && (block_hw(type) > 0) && (tile_dw(type) > 0);
            const bool already_packed = w.vnni_packed || w.kq_xmx || w.iq_permuted;
            const bool row_alias_or_skip = false;  // non-embed, aligned shard, active loader
            const MockWeight before = w;
            if (b70::muse::k23_permute_eligible(k23_fast_on, false, shape_ok,
                                                already_packed, row_alias_or_skip)) {
                w.k23_permuted = true;
            }
            const int n_flags = int(w.vnni_packed) + int(w.kq_xmx) + int(w.iq_permuted) + int(w.k23_permuted);
            check(!w.k23_permuted || n_flags == 1, "k23_permuted mutually exclusive with vnni_packed, kq_xmx and iq_permuted");
            if (!(w.vnni_packed && w.kq_xmx) && !(w.vnni_packed && w.iq_permuted) && !(w.kq_xmx && w.iq_permuted))
                check(n_flags <= 1, "valid single-flag prior state stays single-flag after load");
            check(!w.k23_permuted || (k23_fast_on && shape_ok && n_flags == 1),
                  "k23_permuted=true implies k23_fast_on, supported_shape and sole layout flag");
            if (before.vnni_packed || before.kq_xmx || before.iq_permuted)
                check(!w.k23_permuted, "already-packed weight is never k23-permuted");
            // Env master switch off always forces exact FP32 (never DPAS) in both Lossless and Balanced.
            check(k23_fast_on || !b70::muse::k23_use_dpas(k23_dpas_on, false),
                  "B70_MUSE_K23_DPAS=1 cannot enable DPAS when master K23_FAST is off");
            // Lossless never dispatches DPAS for this cached snapshot, whatever the env says.
            check(!b70::muse::k23_use_dpas(k23_dpas_on, true), "Lossless never uses DPAS under any env");
            // A k23_permuted head on rank 0 (not split) always triggers the assistant head hook.
            check(!w.k23_permuted || b70::muse::assistant_head_hook_needed(w.kq_xmx, w.iq_permuted, false, w.k23_permuted),
                  "k23_permuted head always needs assistant head hook when not split");
        }
    }
    ::unsetenv("B70_MUSE_K23_FAST");
    ::unsetenv("B70_MUSE_K23_DPAS");
}

} // namespace

int main() {
    test_k23_permute_eligible_truth_table();
    test_k23_use_dpas_truth_table();
    test_assistant_head_hook_needed_truth_tables();
    test_real_env_toggles_and_cached_snapshots();
    test_k23_type_shape_and_tile_predicates();
    test_cpu_permute_round_trip_bijection();
    test_mutual_exclusivity_with_real_env_and_shapes();
    std::printf("test_muse_2al_k23_wiring_cpu: checks=%d failures=%d -> %s\n",
                checks, failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
