// Muse Glimmer Wave-2AM Track B pure-CPU gate:
//   1. q4k_raw wiring predicates in muse_glimmer_graph.hpp (q4k_raw_permute_eligible, q4k_raw_use_dpas,
//      assistant_head_hook_needed 3/4/5-arg default arguments, VNNI/const_sm + KQ mutual-exclusion vetoes).
//   2. q4kraw::valid_shape / block_hw / tile_dw / band_map / CPU permute-unpermute bijection and env toggles
//      (compiled and run for real once muse_glimmer_q4k_raw_fast.hpp is present; otherwise an explicit SKIPPED
//      line is printed so the absence is never silent).
// Build & run (from repo root):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant -Iarcane/include/kernels/sampling arcane/tests/test_muse_2am_wiring_cpu.cpp -o /tmp/test_muse_2am_wiring_cpu && /tmp/test_muse_2am_wiring_cpu
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/muse_glimmer_graph.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#if defined(__has_include)
#if __has_include("../src/models/muse_glimmer_q4k_raw_fast.hpp")
#define W2AM_HAVE_Q4K_RAW_HEADER 1
#include "../src/models/muse_glimmer_q4k_raw_fast.hpp"
#endif
#endif
#ifndef W2AM_HAVE_Q4K_RAW_HEADER
#define W2AM_HAVE_Q4K_RAW_HEADER 0
#endif

namespace {

using b70::GGML_IQ4_XS;
using b70::GGML_Q2_K;
using b70::GGML_Q3_K;
using b70::GGML_Q4_K;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;

int checks = 0, failures = 0, skipped = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what);
}

void test_q4k_raw_permute_eligible_truth_table() {
    using b70::muse::q4k_raw_permute_eligible;
    int true_rows = 0;
    for (int mask = 0; mask < 32; ++mask) {
        const bool fast_on = (mask & 16) != 0;
        const bool is_xe_lpg = (mask & 8) != 0;
        const bool supported_shape = (mask & 4) != 0;
        const bool already_packed = (mask & 2) != 0;
        const bool row_alias_or_skip = (mask & 1) != 0;
        const bool expected = fast_on && !is_xe_lpg && supported_shape && !already_packed && !row_alias_or_skip;
        check(q4k_raw_permute_eligible(fast_on, is_xe_lpg, supported_shape, already_packed, row_alias_or_skip) == expected,
              "q4k_raw_permute_eligible exhaustive 32-row truth table");
        if (expected) ++true_rows;
    }
    check(true_rows == 1, "q4k_raw_permute_eligible has exactly one true row");
    check(!q4k_raw_permute_eligible(false, false, true, false, false), "default-off master switch vetoes permute");
    check(!q4k_raw_permute_eligible(true, true, true, false, false), "is_xe_lpg=true vetoes permute");
    check(!q4k_raw_permute_eligible(true, false, false, false, false), "unsupported type/shape vetoes permute");
    check(!q4k_raw_permute_eligible(true, false, true, true, false),
          "already_packed (vnni_packed || kq_xmx || iq_permuted || k23_permuted) vetoes q4k_raw permute");
    // packable_q4k (target_q4k_pack() != nullptr, uniform or const_sm VNNI Q4_K) and token_embd / unaligned head shard /
    // inactive loader are folded into has_row_alias_or_embed_skip at the call site: all must veto.
    check(!q4k_raw_permute_eligible(true, false, true, false, true),
          "row_alias_or_skip (packable_q4k / token_embd / head shard / inactive loader) vetoes");
}

void test_q4k_raw_use_dpas_truth_table() {
    using b70::muse::q4k_raw_use_dpas;
    for (int mask = 0; mask < 4; ++mask) {
        const bool dpas_on = (mask & 2) != 0, lossless = (mask & 1) != 0;
        check(q4k_raw_use_dpas(dpas_on, lossless) == (dpas_on && !lossless), "q4k_raw_use_dpas truth table");
    }
    check(!q4k_raw_use_dpas(true, true), "Lossless never uses q4k_raw DPAS");
    check(q4k_raw_use_dpas(true, false), "Balanced/Speed with DPAS on uses q4k_raw DPAS");
    check(!q4k_raw_use_dpas(false, false), "Balanced/Speed with DPAS off stays exact FP32");
}

void test_assistant_head_hook_needed_3_4_5_arg() {
    using b70::muse::assistant_head_hook_needed;
    for (int mask = 0; mask < 32; ++mask) {
        const bool kq = (mask & 16) != 0, iq = (mask & 8) != 0, split = (mask & 4) != 0;
        const bool k23 = (mask & 2) != 0, qr = (mask & 1) != 0;
        // 5-arg form.
        check(assistant_head_hook_needed(kq, iq, split, k23, qr) == ((kq || iq || k23 || qr) && !split),
              "assistant_head_hook_needed 5-arg truth table");
        // 4-arg form (k23 only, q4k_raw defaults to false).
        check(assistant_head_hook_needed(kq, iq, split, k23) == ((kq || iq || k23) && !split),
              "assistant_head_hook_needed 4-arg backward compatibility");
        // 3-arg form (k23 and q4k_raw default to false).
        check(assistant_head_hook_needed(kq, iq, split) == ((kq || iq) && !split),
              "assistant_head_hook_needed 3-arg backward compatibility");
    }
    // Positional defaults: passing q4k_raw as the 5th argument (not the 4th) must trigger the hook.
    check(assistant_head_hook_needed(false, false, false, false, true), "5th arg q4k_raw_permuted triggers hook");
    check(!assistant_head_hook_needed(false, false, true, false, true), "split head never uses assistant hook");
}

void test_mutual_exclusion_and_vnni_fallback_policy() {
    // Call-site style decision for a target tensor: VNNI-packed Q4_K or KQ/ IQ / K23 already selected never reaches q4k_raw.
    for (int layout_mask = 0; layout_mask < 16; ++layout_mask) {
        const bool vnni_packed = (layout_mask & 8) != 0, kq_xmx = (layout_mask & 4) != 0;
        const bool iq_permuted = (layout_mask & 2) != 0, k23_permuted = (layout_mask & 1) != 0;
        const bool already_packed = vnni_packed || kq_xmx || iq_permuted || k23_permuted;
        for (int packable = 0; packable < 2; ++packable) {
            const bool row_alias_or_skip = packable != 0;   // call site ORs target_q4k_pack(...) != nullptr in here
            const bool eligible = b70::muse::q4k_raw_permute_eligible(true, false, true, already_packed, row_alias_or_skip);
            check(!eligible || (!already_packed && !row_alias_or_skip),
                  "q4k_raw only fires when neither already_packed nor packable_q4k/row-alias veto is set");
            check(!eligible || (!vnni_packed && !kq_xmx && !iq_permuted && !k23_permuted && packable == 0),
                  "q4k_raw never touches vnni/kq/iq/k23 or target_q4k_pack-packing tensors");
        }
    }
    // P1-2: real Q4_K constant-scale block (sc=5, mn=3 across all 8 sub-blocks) must be vetoed by
    // target_q4k_pack(..., /*const_sm=*/true) even when B70_MUSE_TARGET_CONST_SM=0 or vnni_repack=0.
    constexpr int kN = 16, kK = 256;
    std::vector<uint8_t> const_sm_q4k(size_t(kN) * 144, 0);
    for (int r = 0; r < kN; ++r) {
        uint8_t* blk = const_sm_q4k.data() + size_t(r) * 144;
        blk[0] = 0x00; blk[1] = 0x3c; // d = 1.0 (fp16)
        blk[2] = 0x00; blk[3] = 0x38; // dmin = 0.5 (fp16)
        // Encode sc=5, mn=3 for all 8 sub-blocks per get_scale_min_k4 layout:
        blk[4] = blk[5] = blk[6] = blk[7] = 5;
        blk[8] = blk[9] = blk[10] = blk[11] = 3;
        blk[12] = blk[13] = blk[14] = blk[15] = 0x35; // low4=sc=5, high4=mn=3
    }
    check(b70::muse::target_q4k_pack(const_sm_q4k.data(), kN, kK, false) == nullptr,
          "target_q4k_pack(const_sm=false) rejects constant-scale sc=5 block");
    check(b70::muse::target_q4k_pack(const_sm_q4k.data(), kN, kK, true) != nullptr,
          "target_q4k_pack(const_sm=true) detects constant-scale sc=5 block");
    for (int vnni_repack = 0; vnni_repack < 2; ++vnni_repack) {
        for (int target_const_sm = 0; target_const_sm < 2; ++target_const_sm) {
            const bool first_packed = vnni_repack &&
                b70::muse::target_q4k_pack(const_sm_q4k.data(), kN, kK, target_const_sm != 0) != nullptr;
            const bool checked_null = vnni_repack && !first_packed && (target_const_sm != 0);
            const bool packable_veto = !first_packed && !checked_null &&
                b70::muse::target_q4k_pack(const_sm_q4k.data(), kN, kK, true) != nullptr;
            const bool q4k_raw_elig = b70::muse::q4k_raw_permute_eligible(
                true, false, true, first_packed, packable_veto);
            check(!q4k_raw_elig,
                  "constant-scale Q4_K sc=5 is never eligible for q4k_raw across vnni_repack/target_const_sm");
        }
    }
}

#if W2AM_HAVE_Q4K_RAW_HEADER
void test_q4kraw_env_toggles() {
    using namespace b70::muse::q4kraw;
    ::setenv("B70_MUSE_Q4K_RAW_FAST", "0", 1);
    ::setenv("B70_MUSE_Q4K_RAW_DPAS", "1", 1);
    check(!env_q4k_raw_fast_enabled(), "q4kraw FAST=0 disables master switch");
    check(!env_q4k_raw_dpas_enabled(), "q4kraw DPAS=1 cannot enable DPAS when master FAST=0");
    ::setenv("B70_MUSE_Q4K_RAW_FAST", "1", 1);
    ::setenv("B70_MUSE_Q4K_RAW_DPAS", "0", 1);
    check(env_q4k_raw_fast_enabled(), "q4kraw FAST=1 enables master switch");
    check(!env_q4k_raw_dpas_enabled(), "q4kraw FAST=1 DPAS=0 keeps exact mode");
    ::setenv("B70_MUSE_Q4K_RAW_DPAS", "1", 1);
    check(env_q4k_raw_dpas_enabled(), "q4kraw FAST=1 DPAS=1 enables DPAS");
    ::unsetenv("B70_MUSE_Q4K_RAW_DPAS");
    check(!env_q4k_raw_dpas_enabled(), "q4kraw DPAS defaults to false when unset");
    ::unsetenv("B70_MUSE_Q4K_RAW_FAST");
    check(!env_q4k_raw_fast_enabled(), "q4kraw FAST defaults to false when unset");
}

void test_q4kraw_shapes_and_band_map() {
    using namespace b70::muse::q4kraw;
    const uint32_t candidates[] = {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q3_K, GGML_Q2_K, GGML_IQ4_XS};
    int supported = 0;
    for (uint32_t t : candidates) {
        const bool sup = supported_type(t);
        if (sup) ++supported;
        check(supported_type(t) == sup, "supported_type consistency");
        const bool vs = valid_shape(t, 32, 512);
        check(vs == (sup && valid_shape(t, 32, 512)), "valid_shape consistency for 32x512");
        if (!sup) {
            check(!valid_shape(t, 32, 512), "unsupported type rejected by valid_shape");
            continue;
        }
        check(vs, "supported type passes 32x512 valid_shape");
        const size_t bhw = block_hw(t), tdw = tile_dw(t);
        check(bhw > 0 && bhw % 2 == 0, "block_hw is a positive even halfword count");
        check(tdw > 0, "tile_dw positive for supported type");
        check(!valid_shape(t, 15, 512), "N % 16 != 0 rejected");
        check(!valid_shape(t, 32, 128), "K % 256 != 0 rejected");

        // band_map bijection over the 16-row, nb-superblock band (same contract as upload_banded_permuted / k23).
        for (int K : {256, 512, 1024}) {
            const int N = 16;
            const int nb = K / 256;
            const std::vector<uint32_t> map = band_map(t, K);
            check(map.size() == 16 * bhw, "band_map size == 16 * block_hw");
            const size_t limit = size_t(16) * size_t(nb) * bhw;
            std::vector<uint8_t> seen(limit, 0);
            bool bounds_ok = true, bijective_ok = map.size() == 16 * bhw;
            for (size_t b = 0; b < size_t(nb); ++b) {
                for (uint32_t m : map) {
                    const size_t raw = b * bhw + m;
                    if (m >= limit || raw >= limit) { bounds_ok = false; continue; }
                    if (++seen[raw] != 1) bijective_ok = false;
                }
            }
            check(bounds_ok, "band_map entries and tile offsets stay inside band");
            check(bijective_ok && std::all_of(seen.begin(), seen.end(), [](uint8_t c) { return c == 1; }),
                  "band_map is an exact bijection over every raw halfword of the band");

            // Real CPU permute / unpermute round-trip.
            std::vector<uint8_t> buf(size_t(N) * size_t(nb) * bhw * 2);
            for (size_t i = 0; i < buf.size(); ++i) buf[i] = uint8_t((i * 131u + 17u) & 0xffu);
            const std::vector<uint8_t> orig = buf;
            std::vector<uint8_t> perm = buf;
            check(permute_matrix_cpu(t, perm.data(), N, K), "permute_matrix_cpu returns true on valid shape");
            check(unpermute_matrix_cpu(t, perm.data(), N, K), "unpermute_matrix_cpu returns true on valid shape");
            check(perm == orig, "permute -> unpermute restores exact GGUF bytes");
            std::vector<uint8_t> once = orig;
            check(permute_matrix_cpu(t, once.data(), N, K) && once != orig,
                  "permute_matrix_cpu changes halfword order (non-trivial layout)");
            check(!permute_matrix_cpu(t, once.data(), N, 128), "permute_matrix_cpu refuses K % 256 != 0");
            check(!unpermute_matrix_cpu(t, nullptr, N, K), "unpermute_matrix_cpu refuses null data");
        }
    }
    check(supported >= 1, "q4kraw supports at least one matrix type");
    check(supported_type(GGML_Q4_K) && !supported_type(GGML_Q5_K), "q4kraw supports Q4_K only");
}
#endif

} // namespace

int main() {
    test_q4k_raw_permute_eligible_truth_table();
    test_q4k_raw_use_dpas_truth_table();
    test_assistant_head_hook_needed_3_4_5_arg();
    test_mutual_exclusion_and_vnni_fallback_policy();
#if W2AM_HAVE_Q4K_RAW_HEADER
    test_q4kraw_env_toggles();
    test_q4kraw_shapes_and_band_map();
    std::printf("q4kraw real header tests: INCLUDED (muse_glimmer_q4k_raw_fast.hpp present)\n");
#else
    skipped += 1;
    std::printf("SKIPPED q4kraw header/env/shape/band_map/CPU-permute tests: muse_glimmer_q4k_raw_fast.hpp not present yet (owned by Track A)\n");
#endif
    std::printf("test_muse_2am_wiring_cpu: checks=%d failures=%d skipped_groups=%d -> %s\n",
                checks, failures, skipped, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
