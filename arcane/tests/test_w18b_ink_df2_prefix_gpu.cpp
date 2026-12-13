// Card 5 GPU parity test for #271: compare single-region TopK1K<false>/TopK2K<false>
// against two-region TopK1K<true>/TopK2K<true> and GatherCompactQ6K negative-ID clamping.
//
//   source /opt/intel/oneapi/setvars.sh
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra -Werror \
//        -Wno-overriding-option -fp-model=precise -ffp-contract=off \
//        -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
//        -Iarcane/include/kernels/attention -Iarcane/include/kernels/inkling \
//        arcane/tests/test_w18b_ink_df2_prefix_gpu.cpp -o /tmp/test_w18b_ink_df2_prefix_gpu &&
//   ONEAPI_DEVICE_SELECTOR=level_zero:5 /tmp/test_w18b_ink_df2_prefix_gpu

#include "../src/models/inkling2_dflash2.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace df = b70::ink_df2;

namespace {

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

}  // namespace

int main() try {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    const int card = (selector && std::strcmp(selector, "level_zero:5") == 0) ? 0 : 5;
    b70::DeviceContext dev(b70::enumerate_intel_gpus().at(card), card);
    auto& q = dev.q;

    // Small base + tail sizes that exercise both padding boundaries ([base_vs, base_vh) & [base_vh+extra_vs, Vh)).
    const int base_counts[] = {68, 4096, 47912};
    const int extra_counts[] = {0, 1, 17, 64, 65, 300};
    constexpr int rows = 7;

    std::mt19937 rng(0x18b271u);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float nzero = -0.0f;
    const float pzero = +0.0f;

    // Pre-allocate device buffers large enough for all cases.
    constexpr size_t max_base = 47980;
    constexpr size_t max_vh = ((max_base + 63) / 64) * 64 + 320;
    auto* d_logits_ref = dev.alloc_dev<float>(rows * max_vh);
    auto* d_logits_sp = dev.alloc_dev<float>(rows * max_vh);
    auto* d_hmap_ref = dev.alloc_dev<int32_t>(max_vh);
    auto* d_hmap_sp = dev.alloc_dev<int32_t>(max_vh);
    auto* d_tkv = dev.alloc_dev<float>(rows * df::TOPK_AG * df::TOPK);
    auto* d_tki = dev.alloc_dev<int32_t>(rows * df::TOPK_AG * df::TOPK);
    auto* d_cand_ref = dev.alloc_dev<int32_t>(rows * df::TOPK);
    auto* d_unary_ref = dev.alloc_dev<float>(rows * df::TOPK);
    auto* d_cand_sp = dev.alloc_dev<int32_t>(rows * df::TOPK);
    auto* d_unary_sp = dev.alloc_dev<float>(rows * df::TOPK);

    // 1) Test GatherCompactQ6K negative sentinel (-1) clamping + valid row gather equality.
    {
        constexpr int n_vocab_rows = 128;
        constexpr int n_tiles = 4; // 64 rows: first 16 valid, middle valid+padding(-1), tail all -1
        std::vector<uint32_t> h_head(n_vocab_rows * df::HEAD_WORDS);
        for (size_t i = 0; i < h_head.size(); ++i) h_head[i] = static_cast<uint32_t>(0xA5000000u ^ (i * 2654435761u));
        std::vector<int32_t> h_ids(n_tiles * 16, -1);
        for (int i = 0; i < 16; ++i) h_ids[i] = (i * 7) % n_vocab_rows;
        h_ids[16] = 5; h_ids[17] = 19; h_ids[18] = 127;
        // Rest in tile 1..3 remain -1.

        std::vector<int32_t> h_ids_clamped = h_ids;
        for (auto& id : h_ids_clamped) if (id < 0) id = 0;

        constexpr size_t sub_words = size_t(n_tiles) * (df::E / 256) * 840;
        auto* d_head = dev.alloc_dev<uint32_t>(h_head.size());
        auto* d_gids = dev.alloc_dev<int32_t>(h_ids.size());
        auto* d_cids = dev.alloc_dev<int32_t>(h_ids.size());
        auto* d_sub0 = dev.alloc_dev<uint32_t>(sub_words);
        auto* d_sub1 = dev.alloc_dev<uint32_t>(sub_words);
        q.memcpy(d_head, h_head.data(), h_head.size() * sizeof(uint32_t));
        q.memcpy(d_gids, h_ids.data(), h_ids.size() * sizeof(int32_t));
        q.memcpy(d_cids, h_ids_clamped.data(), h_ids_clamped.size() * sizeof(int32_t));
        q.memset(d_sub0, 0, sub_words * sizeof(uint32_t));
        q.memset(d_sub1, 0, sub_words * sizeof(uint32_t));
        q.parallel_for(sycl::nd_range<1>(size_t(n_tiles) * (df::E / 256) * 64, 64),
                       df::detail::GatherCompactQ6K{d_head, d_gids, d_sub0, 0});
        q.parallel_for(sycl::nd_range<1>(size_t(n_tiles) * (df::E / 256) * 64, 64),
                       df::detail::GatherCompactQ6K{d_head, d_cids, d_sub1, 0});
        std::vector<uint32_t> h_sub0(sub_words), h_sub1(sub_words);
        q.memcpy(h_sub0.data(), d_sub0, sub_words * sizeof(uint32_t));
        q.memcpy(h_sub1.data(), d_sub1, sub_words * sizeof(uint32_t));
        q.wait_and_throw();
        if (h_sub0 != h_sub1) throw std::runtime_error("GatherCompactQ6K -1 clamp mismatch");
    }

    // 2) Bit-exact TopK1K/TopK2K parity across base x extra x logit distributions (ties, signed zero, all-nonfinite + poison).
    int cases = 0;
    for (int n_base : base_counts)
    for (int n_extra : extra_counts) {
        std::vector<uint8_t> in(df::VOCAB, 0);
        for (int v = df::TAIL_IDS; v < df::VOCAB; ++v) in[size_t(v)] = 1;
        int added = 0;
        while (68 + added < n_base) {
            const int v = int(rng() % uint32_t(df::TAIL_IDS));
            if (!in[size_t(v)]) { in[size_t(v)] = 1; ++added; }
        }
        std::vector<int32_t> base_ids;
        for (int v = 0; v < df::VOCAB; ++v) if (in[size_t(v)]) base_ids.push_back(v);

        std::vector<int32_t> prompt;
        for (int i = 0; i < n_extra; ++i) {
            int v = 0;
            do { v = int(rng() % uint32_t(df::TAIL_IDS)); } while (in[size_t(v)]);
            in[size_t(v)] = 1;
            prompt.push_back(v);
        }
        // Reverse prompt order so first-seen differs from ascending order; include a duplicate too.
        std::reverse(prompt.begin(), prompt.end());
        if (!prompt.empty()) prompt.push_back(prompt.front());

        const auto full_sorted = df::shortlist_ids(base_ids, prompt.data(), prompt.size());
        const auto extra_sorted = df::shortlist_extra_ids(base_ids, prompt.data(), prompt.size());
        const int vs_ref = int(full_sorted.size());
        const int vh_ref = (vs_ref + 63) / 64 * 64;
        const int base_vs = int(base_ids.size());
        const int base_vh = (base_vs + 63) / 64 * 64;
        const int extra_vs = int(extra_sorted.size());
        const int extra_vh = (extra_vs + 63) / 64 * 64;
        const int vh_sp = base_vh + extra_vh;
        const int vs_scan = extra_vs > 0 ? (base_vh + extra_vs) : base_vs;

        std::vector<int32_t> h_map_ref = full_sorted;
        h_map_ref.resize(size_t(vh_ref), full_sorted.back());
        std::vector<int32_t> h_map_sp(size_t(vh_sp), -1);
        std::copy(base_ids.begin(), base_ids.end(), h_map_sp.begin());
        if (extra_vs > 0) std::copy(extra_sorted.begin(), extra_sorted.end(), h_map_sp.begin() + base_vh);

        // Map token ID -> column in both layouts.
        std::vector<int> col_ref(df::VOCAB, -1), col_sp(df::VOCAB, -1);
        for (int c = 0; c < vs_ref; ++c) col_ref[size_t(full_sorted[size_t(c)])] = c;
        for (int c = 0; c < base_vs; ++c) col_sp[size_t(base_ids[size_t(c)])] = c;
        for (int c = 0; c < extra_vs; ++c) col_sp[size_t(extra_sorted[size_t(c)])] = base_vh + c;

        // Poison padding with +inf, +1e30f, qNaN so any padding leak triggers an immediate failure!
        std::vector<float> h_log_ref(size_t(rows) * vh_ref, pinf);
        std::vector<float> h_log_sp(size_t(rows) * vh_sp, pinf);

        for (int r = 0; r < rows; ++r) {
            float* lref = h_log_ref.data() + size_t(r) * vh_ref;
            float* lsp = h_log_sp.data() + size_t(r) * vh_sp;
            for (int c = base_vs; c < base_vh; ++c) lsp[c] = (c & 1) ? qnan : ((c & 2) ? pinf : 1.0e30f);
            for (int c = base_vh + extra_vs; c < vh_sp; ++c) lsp[c] = (c & 1) ? qnan : pinf;
            for (int c = vs_ref; c < vh_ref; ++c) lref[c] = qnan;

            for (int32_t tid : full_sorted) {
                float val = 0.0f;
                if (r == 0) {
                    // Pure ties + random normal finite floats spanning base & extra
                    val = ((tid % 7) == 0) ? 3.5f : (float(int(rng() % 100) - 50) * 0.1f);
                } else if (r == 1) {
                    // Heavy tie of 0.0f & -0.0f across base and extra
                    val = (tid & 1) ? nzero : pzero;
                } else if (r == 2) {
                    // Mixed finite and non-finite (only 5 finite tokens)
                    val = (tid % 5003 == 0) ? 1.25f : ((tid & 1) ? qnan : ninf);
                } else if (r == 3) {
                    // All non-finite across all real tokens (padding still poisoned with +inf!)
                    val = (tid & 1) ? qnan : ninf;
                } else {
                    val = float(int(rng() % 2001) - 1000) * 0.03125f;
                }
                lref[col_ref[size_t(tid)]] = val;
                lsp[col_sp[size_t(tid)]] = val;
            }
        }

        q.memcpy(d_hmap_ref, h_map_ref.data(), h_map_ref.size() * sizeof(int32_t));
        q.memcpy(d_hmap_sp, h_map_sp.data(), h_map_sp.size() * sizeof(int32_t));
        q.memcpy(d_logits_ref, h_log_ref.data(), h_log_ref.size() * sizeof(float));
        q.memcpy(d_logits_sp, h_log_sp.data(), h_log_sp.size() * sizeof(float));

        const int span_ref = 1 + (vs_ref - 1) / df::TOPK_AG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(df::detail::TopK1K<false>::NSG * df::TOPK, h);
            sycl::local_accessor<int32_t, 1> si(df::detail::TopK1K<false>::NSG * df::TOPK, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * df::TOPK_AG * df::TOPK_WG, df::TOPK_WG),
                           df::detail::TopK1K<false>{d_logits_ref, d_tkv, d_tki, vs_ref, vh_ref, span_ref, nullptr, sv, si});
        });
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(df::detail::TopK2K<false>::NSG * df::TOPK, h);
            sycl::local_accessor<int32_t, 1> si(df::detail::TopK2K<false>::NSG * df::TOPK, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * df::TOPK_WG, df::TOPK_WG),
                           df::detail::TopK2K<false>{d_tkv, d_tki, d_hmap_ref, d_cand_ref, d_unary_ref, sv, si});
        });

        const int span_sp = 1 + (vs_scan - 1) / df::TOPK_AG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(df::detail::TopK1K<true>::NSG * df::TOPK, h);
            sycl::local_accessor<int32_t, 1> si(df::detail::TopK1K<true>::NSG * df::TOPK, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * df::TOPK_AG * df::TOPK_WG, df::TOPK_WG),
                           df::detail::TopK1K<true>{d_logits_sp, d_tkv, d_tki, vs_scan, vh_sp, span_sp, d_hmap_sp, sv, si});
        });
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(df::detail::TopK2K<true>::NSG * df::TOPK, h);
            sycl::local_accessor<int32_t, 1> si(df::detail::TopK2K<true>::NSG * df::TOPK, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * df::TOPK_WG, df::TOPK_WG),
                           df::detail::TopK2K<true>{d_tkv, d_tki, d_hmap_sp, d_cand_sp, d_unary_sp, sv, si});
        });

        std::vector<int32_t> h_cand_ref(rows * df::TOPK), h_cand_sp(rows * df::TOPK);
        std::vector<float> h_unary_ref(rows * df::TOPK), h_unary_sp(rows * df::TOPK);
        q.memcpy(h_cand_ref.data(), d_cand_ref, h_cand_ref.size() * sizeof(int32_t));
        q.memcpy(h_unary_ref.data(), d_unary_ref, h_unary_ref.size() * sizeof(float));
        q.memcpy(h_cand_sp.data(), d_cand_sp, h_cand_sp.size() * sizeof(int32_t));
        q.memcpy(h_unary_sp.data(), d_unary_sp, h_unary_sp.size() * sizeof(float));
        q.wait_and_throw();

        for (size_t i = 0; i < h_cand_ref.size(); ++i) {
            if (h_cand_ref[i] != h_cand_sp[i] || f32_bits(h_unary_ref[i]) != f32_bits(h_unary_sp[i])) {
                std::fprintf(stderr, "MISMATCH base=%d extra=%d idx=%zu (row=%zu k=%zu): "
                             "ref=(%d, 0x%08x) split=(%d, 0x%08x)\n",
                             n_base, n_extra, i, i / df::TOPK, i % df::TOPK,
                             h_cand_ref[i], f32_bits(h_unary_ref[i]),
                             h_cand_sp[i], f32_bits(h_unary_sp[i]));
                return 1;
            }
            // Also verify no padding or out-of-vocab id leaked into candidates.
            const int32_t id = h_cand_sp[i];
            if (id != df::detail::sentinel().id && (id < 0 || id >= df::VOCAB || !in[size_t(id)])) {
                std::fprintf(stderr, "PADDING/OOV LEAK base=%d extra=%d idx=%zu id=%d\n", n_base, n_extra, i, id);
                return 1;
            }
        }
        ++cases;
    }
    std::printf("PASS test_w18b_ink_df2_prefix_gpu: %d layouts x %d rows, 0-ULP TopK1K/TopK2K + GatherCompactQ6K\n",
                cases, rows);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL test_w18b_ink_df2_prefix_gpu: %s\n", e.what());
    return 1;
}
