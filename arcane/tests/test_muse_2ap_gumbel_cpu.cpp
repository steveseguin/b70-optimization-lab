// Wave-2AP Track B pure-CPU unit tests: shared-seed sampler::philox_gumbel DFlash-2 drafting.
// Covers Df2GumbelParams active predicate, verified abs_pos alignment (base_pos + s == pos_ + s),
// truncation BEFORE Gumbel noise (top_k=0/16/64, top_p=0.95, min_p=0.05), synthetic acceptance recovery
// (greedy ~20-35% vs shared-Gumbel ~80-95% over 200 trials), and inactive bitwise greedy order.
//
// Build & run (from repo root; -I dirs match arcane/scripts/build.sh INCLUDE_FLAGS):
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime
//   -Iarcane/include/loaders -Iarcane/include/kernels/{dpas,moe,attention,ssm,norm_hc,quant,sampling}
//   arcane/tests/test_muse_2ap_gumbel_cpu.cpp -o /tmp/test_muse_2ap_gumbel_cpu && /tmp/test_muse_2ap_gumbel_cpu

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif

#include "../src/models/muse_glimmer_dflash_host.hpp"
#include "xe2_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace df2 = b70::muse::df2;
namespace sm = b70::sampler;

namespace {

int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 60) std::printf("FAIL %s\n", what.c_str());
    }
}

using Cand = sm::Cand;

std::vector<Cand> select_pool(const std::vector<Cand>& pool, const df2::Df2GumbelParams& g, uint64_t abs_pos,
                              int out_cap = 16, std::vector<uint8_t>* kept_flags = nullptr) {
    std::vector<Cand> out(size_t(std::max(0, out_cap)), Cand{0.f, 0u});
    std::vector<uint8_t> flags(size_t(pool.size()), 0);
    const int n = df2::df2_gumbel_select_pool(
        pool.data(), int(pool.size()), g, abs_pos, out.data(), out_cap,
        [](float x) noexcept { return sm::det_expf(x); },
        [](uint64_t seed, uint64_t pos, uint32_t id) noexcept { return sm::philox_gumbel(seed, pos, id); },
        flags.data());
    out.resize(size_t(std::max(0, n)));
    if (kept_flags) *kept_flags = flags;
    return out;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

void test_active_predicate() {
    const df2::Df2GumbelParams on = df2::make_df2_gumbel_params(
        true, 1.0f, 0.95f, 64, 0.0f, 42u, 100u, false, false, 0, 64, 1.0f);
    check(on.active, "active true for enabled temp=1 no rep no bans");
    check(same_bits(on.inv_temp, 1.0f), "inv_temp = 1/temp");
    check(on.top_k == 64 && on.pool_k == 64 && on.seed == 42u && on.base_pos == 100u, "fields propagated");
    check(same_bits(on.top_p, 0.95f) && on.min_p == 0.f && same_bits(on.tree_temp, 1.f), "truncation/tree fields propagated");

    check(!df2::make_df2_gumbel_params(false, 1.0f, 0.95f, 64, 0.f, 42u, 0u, false, false, 0).active,
          "enabled=false deactivates (B70_MUSE_DF2_GUMBEL=0 rollback)");
    check(!df2::make_df2_gumbel_params(true, 0.f, 0.95f, 64, 0.f, 42u, 0u, false, false, 0).active,
          "temp=0 deactivates (greedy / --mode lossless greedy)");
    check(!df2::make_df2_gumbel_params(true, -0.5f, 0.95f, 64, 0.f, 42u, 0u, false, false, 0).active,
          "temp<0 deactivates");
    check(!df2::make_df2_gumbel_params(true, 1.0f, 0.95f, 64, 0.f, 42u, 0u, true, false, 0).active,
          "greedy=true deactivates even with temp>0");
    check(!df2::make_df2_gumbel_params(true, 1.0f, 0.95f, 64, 0.f, 42u, 0u, false, true, 0).active,
          "has_rep_penalty=true deactivates");
    const float rep_penalty = 1.1f;
    check(!df2::make_df2_gumbel_params(true, 1.0f, 0.95f, 64, 0.f, 42u, 0u, false, rep_penalty != 1.0f, 0).active,
          "rep_penalty!=1 deactivates");
    check(!df2::make_df2_gumbel_params(true, 1.0f, 0.95f, 64, 0.f, 42u, 0u, false, false, 3).active,
          "n_banned>0 deactivates");
    check(!df2::make_df2_gumbel_params(true, std::numeric_limits<float>::infinity(), 0.95f, 64, 0.f, 42u, 0u,
                                      false, false, 0).active, "non-finite temp deactivates");
    for (float bad_tp : {0.f, -0.1f, 1.0001f, std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity()}) {
        check(!df2::make_df2_gumbel_params(true, 1.0f, bad_tp, 64, 0.f, 42u, 0u, false, false, 0).active,
              "top_p outside (0, 1] or non-finite deactivates");
    }
    for (float bad_mp : {-0.01f, 1.0f, 1.5f, std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity()}) {
        check(!df2::make_df2_gumbel_params(true, 1.0f, 0.95f, 64, bad_mp, 42u, 0u, false, false, 0).active,
              "min_p outside [0, 1) or non-finite deactivates");
    }
    check(df2::make_df2_gumbel_params(true, 1.0f, 1.0f, 64, 0.0f, 42u, 0u, false, false, 0).active &&
          df2::make_df2_gumbel_params(true, 1.0f, 0.5f, 64, 0.999f, 42u, 0u, false, false, 0).active,
          "boundary valid top_p=1, min_p=0 and min_p=0.999 stay active");

    check(df2::df2_gumbel_pool_width(df2::make_df2_gumbel_params(true, 1.f, 0.95f, 64, 0.f, 1, 0, false, false, 0, 64)) == 64,
          "pool width top_k=64 -> 64");
    check(df2::df2_gumbel_pool_width(df2::make_df2_gumbel_params(true, 1.f, 0.95f, 0, 0.f, 1, 0, false, false, 0, 64)) == 64,
          "pool width top_k=0 pool_k=64 -> 64");
    check(df2::df2_gumbel_pool_width(df2::make_df2_gumbel_params(true, 1.f, 0.95f, 0, 0.f, 1, 0, false, false, 0, 16)) == 16,
          "pool_k=16 with top_k=0 skips widening (16)");
    check(df2::df2_gumbel_pool_width(df2::make_df2_gumbel_params(true, 1.f, 0.95f, 0, 0.f, 1, 0, false, false, 0, 999)) == 64,
          "pool width clamped <= 64");

    // Env value parsers (pure const char* inputs, zero getenv inside host header).
    check(df2::parse_df2_gumbel_enabled(nullptr) && df2::parse_df2_gumbel_enabled("1") && !df2::parse_df2_gumbel_enabled("0"),
          "parse B70_MUSE_DF2_GUMBEL default 1 and =0 rollback");
    check(df2::parse_df2_gumbel_pool(nullptr) == 64 && df2::parse_df2_gumbel_pool("16") == 16 &&
          df2::parse_df2_gumbel_pool("abc") == 64 && df2::parse_df2_gumbel_pool("128") == 64,
          "parse B70_MUSE_DF2_GUMBEL_POOL default/clamp");
    check(same_bits(df2::parse_df2_gumbel_temp(nullptr), 1.0f) && same_bits(df2::parse_df2_gumbel_temp("0"), 1.0f) &&
          same_bits(df2::parse_df2_gumbel_temp("1.5"), 1.5f), "parse B70_MUSE_DF2_GUMBEL_TEMP default 1.0");
}

void test_abs_pos_alignment() {
    // Simulate graph pos_ progression: prompt of P=4097 tokens commits in chunks; pos_ = sequence position of tokens[0].
    int pos_ = 0;
    const int prompt_len = 4097;
    pos_ += prompt_len;   // after forward_chunk prompt prefill commit, next position to write is prompt_len
    // First generated token (pending_tok) was sampled at abs_pos = prompt_len - 1.
    check(uint64_t(pos_ - 1) == 4096u, "prefill last row abs_pos = P - 1");

    // Subsequent verify step: anchor cur (predicted after prompt index P-1) is sequence position pos_ = P.
    // Draft slot s = inputs[s+1] sits at sequence index pos_ + s + 1 and is sampled by target conditioning row:
    //   non-tree: row m = s, positions[m] = pos_ + m; tree: parent row m of node depth s+1 has depth[m] = s,
    //   positions[m] = pos_ + depth (muse_glimmer_graph.hpp:5155) = pos_ + s. Both equal base_pos + s.
    const uint64_t base_pos = uint64_t(pos_);
    const uint64_t seeds[] = {0ull, 1ull, 0xFFFFFFFFull, 0x100000000ull, 0x123456789ABCDEF0ull,
                              std::numeric_limits<uint64_t>::max()};
    const uint32_t ids[] = {0u, 1u, 2u, 1000u, 201817u, 201818u, 202047u};
    for (uint64_t seed : seeds) {
        df2::Df2GumbelParams g = df2::make_df2_gumbel_params(true, 1.0f, 1.0f, 64, 0.f, seed, base_pos, false, false, 0);
        for (int s = 0; s <= 14; ++s) {
            const uint64_t slot_pos = df2::df2_gumbel_slot_abs_pos(g, s);
            const uint64_t target_positions_m = uint64_t(pos_ + s);   // graph: positions[m] = pos_ + m with m = s
            const int tree_parent_depth = s;   // draft slot s is a child at depth s+1; parent row m has depth[m] = s
            const uint64_t target_tree_pos_m = uint64_t(pos_ + tree_parent_depth);   // positions[m] = pos_ + depth
            check(slot_pos == target_positions_m, "slot abs_pos == non-tree positions[m] (m = s)");
            check(slot_pos == target_tree_pos_m, "slot abs_pos == tree positions[m] = pos_ + depth (depth = s)");
            check(slot_pos != uint64_t(pos_ + s + 1), "slot abs_pos is not off-by-one predicted index pos_ + s + 1");
            check(slot_pos == base_pos + uint64_t(s), "slot abs_pos == base_pos + s");
            for (uint32_t id : ids) {
                const float draft_g = sm::philox_gumbel(seed, slot_pos, id);
                const float target_g = sm::philox_gumbel(seed, target_positions_m, id);
                check(same_bits(draft_g, target_g), "draft philox_gumbel == target philox_gumbel at abs_pos");
                check(std::isfinite(draft_g), "philox_gumbel finite for edge seed/abs_pos");
                // Off-by-one guard: pos_ + s + 1 is a different Philox counter (checked on non-wrap positions).
                if (s + 1 <= 14) {
                    const uint32_t probes = 32;
                    int differing = 0;
                    for (uint32_t k = 0; k < probes; ++k) {
                        if (!same_bits(sm::philox_gumbel(seed, slot_pos, id + k),
                                       sm::philox_gumbel(seed, slot_pos + 1, id + k))) ++differing;
                    }
                    check(differing > 30, "abs_pos + 1 shifts noise (not an invariant position)");
                }
            }
        }
    }

    // Independent brute-force target Gumbel argmax vs df2_gumbel_select_pool winner per slot s = 0..14.
    for (int s = 0; s <= 14; ++s) {
        std::vector<Cand> pool(64);
        for (int j = 0; j < 64; ++j)
            pool[size_t(j)] = Cand{8.0f - 0.11f * float(j) + 0.37f * std::sin(float(j * 7 + s)), uint32_t(5000 + j)};
        // Sort pool by (logit desc, id asc) as local_topk produces.
        std::sort(pool.begin(), pool.end(), [](const Cand& a, const Cand& b) {
            return sm::order_key(a.logit, a.id) < sm::order_key(b.logit, b.id);
        });
        df2::Df2GumbelParams g = df2::make_df2_gumbel_params(true, 1.0f, 1.0f, 64, 0.f, 987654321ull,
                                                            base_pos, false, false, 0);
        std::vector<uint8_t> kept;
        std::vector<Cand> out = select_pool(pool, g, df2::df2_gumbel_slot_abs_pos(g, s), 16, &kept);

        // Manual oracle: gmax over kept pool, then max z = (L - gmax)*inv_temp + philox_gumbel(seed, base_pos + s, id).
        float gmax = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < 64; ++j)
            if (kept[size_t(j)]) gmax = std::max(gmax, pool[size_t(j)].logit);
        int best_j = -1;
        float best_z = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < 64; ++j) {
            if (!kept[size_t(j)]) continue;
            const float z = (pool[size_t(j)].logit - gmax) * g.inv_temp +
                            sm::philox_gumbel(g.seed, base_pos + uint64_t(s), pool[size_t(j)].id);
            if (best_j < 0 || z > best_z || (z == best_z && pool[size_t(j)].id < pool[size_t(best_j)].id)) {
                best_j = j;
                best_z = z;
            }
        }
        check(out.size() == 16, "top-16 selected when 64 live candidates");
        check(best_j >= 0 && out[0].id == pool[size_t(best_j)].id, "Gumbel winner matches oracle for slot s");
        check(same_bits(out[0].logit, pool[size_t(best_j)].logit), "selected candidate carries raw L (not z)");
    }
}

void test_truncation_before_gumbel() {
    // Pool of 96 candidates (indices 0..95) sorted by descending logit; rank 65 = index 64, rank 65+ beyond top_k=64.
    std::vector<Cand> pool(96);
    for (int j = 0; j < 96; ++j)
        pool[size_t(j)] = Cand{20.0f - 0.12f * float(j), uint32_t(10000 + j)};

    const uint64_t abs_pos = 12345u;
    // Custom noise function that gives +1e9 to forbidden tokens and normal Philox Gumbel otherwise: if truncation
    // happens BEFORE Gumbel scoring, no forbidden token can EVER win even with +1e9 noise!
    auto bomb_noise = [](uint32_t forbid_above_id, float bomb_val) {
        return [forbid_above_id, bomb_val](uint64_t seed, uint64_t pos, uint32_t id) noexcept -> float {
            (void)seed; (void)pos;
            if (id >= forbid_above_id) return bomb_val;
            return sm::philox_gumbel(seed, pos, id);
        };
    };
    auto run_with_noise = [&](const std::vector<Cand>& src, const df2::Df2GumbelParams& g, uint64_t pos,
                              const auto& noise, std::vector<uint8_t>& flags) {
        std::vector<Cand> out(16, Cand{0.f, 0u});
        std::vector<uint8_t> fl(src.size(), 0);
        const int n = df2::df2_gumbel_select_pool(src.data(), int(src.size()), g, pos, out.data(), 16,
                                                  [](float x) noexcept { return sm::det_expf(x); }, noise, fl.data());
        out.resize(size_t(n));
        flags = fl;
        return out;
    };

    for (int top_k : {0, 16, 64}) {
        // top_p = 1, min_p = 0 isolates top_k. For top_k > 0, bombs sit on every token with rank >= top_k
        // (including rank 65 = index 64 for top_k = 64). top_k = 0 applies NO rank cut.
        const uint32_t first_bombed_id = top_k > 0 ? uint32_t(10000 + top_k) : 10064u;
        df2::Df2GumbelParams g = df2::make_df2_gumbel_params(true, 1.0f, 1.0f, top_k, 0.f, 42u, 0u, false, false, 0);
        std::vector<uint8_t> flags;
        std::vector<Cand> out = run_with_noise(pool, g, abs_pos, bomb_noise(first_bombed_id, 1.0e9f), flags);
        check(!out.empty(), "non-empty output for top_k arm");
        if (top_k > 0) {
            for (const auto& c : out)
                check(c.id < first_bombed_id, "top_k truncates before Gumbel (bombed low-rank token never wins)");
        } else {
            // top_k=0 keeps all 96 pool entries: huge noise on rank >= 65 CAN win because top_k did not filter them.
            check(out[0].id >= 10064u, "top_k=0 applies no rank cut (kept candidates are Gumbel-scored)");
        }
        for (size_t j = 0; j < flags.size(); ++j) {
            const uint8_t want = (top_k > 0 && j >= size_t(top_k)) ? 0 : 1;
            check(flags[j] == want, "kept_flags exact top_k mask");
        }

        // With real philox_gumbel over many seeds, rank >= top_k never appears either.
        for (uint64_t s = 0; s < 25; ++s) {
            auto real_out = select_pool(pool, df2::make_df2_gumbel_params(true, 1.0f, 1.0f, top_k, 0.f,
                                                                           s * 99991u, 0u, false, false, 0),
                                        abs_pos + s);
            for (const auto& c : real_out)
                if (top_k > 0) check(c.id < first_bombed_id, "real philox respects top_k cut");
        }
    }

    // top_k=0, top_p=0.95: normalized mass over the pool keeps a prefix well inside 64, and bombs past prefix never win.
    {
        std::vector<Cand> peaked(64);
        // Steep geometric tail: top_p=0.95 prefix size ~20 (< 64).
        for (int j = 0; j < 64; ++j) peaked[size_t(j)] = Cand{5.0f - 0.42f * float(j), uint32_t(20000 + j)};
        // Compute expected normalized top_p prefix cut independently.
        const float gmax = peaked[0].logit;
        uint64_t total_mq = 0;
        std::vector<uint64_t> mq(64, 0ull);
        for (int j = 0; j < 64; ++j) {
            mq[size_t(j)] = sm::mass_q(sm::rel_weight(peaked[size_t(j)].logit, gmax, 1.0f));
            total_mq += mq[size_t(j)];
        }
        const uint64_t target = sm::top_p_target(total_mq, 0.95f);
        uint64_t before = 0;
        int cut_prefix = 0;
        for (int j = 0; j < 64; ++j) {
            if (before >= target) break;
            ++cut_prefix;
            before += mq[size_t(j)];
        }
        check(cut_prefix >= 1 && cut_prefix < 64, "synthetic top_p prefix strictly inside pool");
        auto noise = [&](uint64_t seed, uint64_t pos, uint32_t id) noexcept -> float {
            if (id >= uint32_t(20000 + cut_prefix)) return 1.0e9f;   // outside top_p prefix -> huge noise
            return sm::philox_gumbel(seed, pos, id);
        };
        df2::Df2GumbelParams g = df2::make_df2_gumbel_params(true, 1.0f, 0.95f, 0, 0.f, 77u, 0u, false, false, 0);
        std::vector<uint8_t> flags;
        std::vector<Cand> out = run_with_noise(peaked, g, abs_pos, noise, flags);
        check(int(out.size()) == std::min(16, cut_prefix), "top_p=0.95 limits candidate count to kept prefix");
        for (const auto& c : out) check(c.id < uint32_t(20000 + cut_prefix), "top_p=0.95 bomb outside prefix never wins");

        // Real philox_gumbel over 100 seeds: never outside top_p prefix.
        for (uint64_t seed = 1; seed <= 100; ++seed) {
            auto real_out = select_pool(peaked, df2::make_df2_gumbel_params(true, 1.0f, 0.95f, 0, 0.f, seed, 0u, false, false, 0),
                                        abs_pos);
            for (const auto& c : real_out)
                check(c.id < uint32_t(20000 + cut_prefix), "real philox top_p=0.95 never leaves prefix");
        }
    }

    // min_p = 0.05: entries whose rel_weight exp((L - gmax)/T) < 0.05 are cut BEFORE noise even with top_k=0, top_p=1.
    {
        std::vector<Cand> mp(80);
        // gmax = 0 -> exp(L) threshold 0.05 at L = ln(0.05) ≈ -2.9957. Put 10 tokens above -2.0 and 70 below -4.0.
        for (int j = 0; j < 10; ++j) mp[size_t(j)] = Cand{0.5f - 0.05f * float(j), uint32_t(30000 + j)};
        for (int j = 10; j < 80; ++j) mp[size_t(j)] = Cand{-4.0f - 0.01f * float(j - 10), uint32_t(30000 + j)};
        auto noise = [](uint64_t seed, uint64_t pos, uint32_t id) noexcept -> float {
            if (id >= 30010u) return 1.0e9f;
            return sm::philox_gumbel(seed, pos, id);
        };
        df2::Df2GumbelParams g = df2::make_df2_gumbel_params(true, 1.0f, 1.0f, 0, 0.05f, 99u, 0u, false, false, 0);
        std::vector<uint8_t> flags;
        std::vector<Cand> out = run_with_noise(mp, g, abs_pos, noise, flags);
        check(out.size() == 10, "min_p=0.05 keeps exactly the 10 qualifying tokens");
        for (const auto& c : out) check(c.id < 30010u, "min_p=0.05 bomb never wins");
        for (size_t j = 0; j < flags.size(); ++j) check(flags[j] == (j < 10 ? 1 : 0), "min_p kept_flags exact");
    }
}

void test_inactive_raw_greedy_order() {
    std::vector<Cand> pool(48);
    for (int j = 0; j < 48; ++j) pool[size_t(j)] = Cand{12.0f - 0.25f * float(j), uint32_t(700 + j)};

    // Default-constructed Df2GumbelParams has active == false.
    const df2::Df2GumbelParams def{};
    check(!def.active, "default Df2GumbelParams inactive");

    for (df2::Df2GumbelParams g : {
             def,
             df2::make_df2_gumbel_params(false, 1.0f, 0.5f, 8, 0.5f, 123u, 456u, false, false, 0),
             df2::make_df2_gumbel_params(true, 0.0f, 0.5f, 8, 0.5f, 123u, 456u, true, false, 0)}) {
        std::vector<Cand> out(32, Cand{-1.f, 0u});
        const int n = df2::df2_gumbel_select_pool(pool.data(), int(pool.size()), g, 999u, out.data(), 16,
                                                  [](float x) noexcept { return sm::det_expf(x); },
                                                  [](uint64_t, uint64_t, uint32_t) noexcept -> float {
                                                      return 1.0e30f;   // would scramble order if ever called
                                                  });
        check(n == 16, "inactive returns out_cap entries");
        bool exact = true;
        for (int i = 0; i < 16; ++i) {
            if (out[size_t(i)].id != pool[size_t(i)].id || !same_bits(out[size_t(i)].logit, pool[size_t(i)].logit))
                exact = false;
        }
        check(exact, "gumbel.active == false returns identical raw greedy order ignoring filters and noise");
    }
}

void test_synthetic_acceptance_recovery() {
    // Synthetic target distribution over a 64-token candidate pool: geometric decay with ratio r = exp(-0.315) ≈ 0.73,
    // giving p_max ≈ 0.27 (greedy proposer acceptance ~20-35%). Drafter logits differ by small perturbation (~0.35).
    constexpr int V = 64, kTrials = 200;
    std::vector<Cand> pool(64);
    for (int j = 0; j < V; ++j) pool[size_t(j)] = Cand{10.0f - 0.315f * float(j), uint32_t(j)};

    const float temp = 1.0f, inv_temp = 1.0f / temp;
    const uint64_t seed = 42u;
    const uint64_t base_pos = 8192u;

    int greedy_hits = 0, gumbel_hits = 0, total_drafts = 0;
    int chain_greedy_keep = 0, chain_gumbel_keep = 0;

    for (int t = 0; t < kTrials; ++t) {
        // Three chained draft slots at position pos_t = base_pos + 3*t: target chain row m = s samples
        // at abs_pos = pos_t + m (= pos_t + s for draft slot s). Varying position t gives 200 independent Gumbel draws.
        int cur_g = 0, cur_d = 0;
        bool alive_g = true, alive_d = true;
        for (int s = 0; s < 3; ++s) {   // drafter proposes all 3 slots; target verifies every slot
            std::vector<Cand> draft_logits(pool);
            for (int j = 0; j < V; ++j) {
                // Small deterministic drafter-vs-target logit difference that varies by trial and slot.
                const float pert = 0.38f * std::sin(float(j * 13 + s * 29 + t * 7) * 0.731f) +
                                   0.22f * std::cos(float(j * 5 + t * 11) * 1.13f);
                draft_logits[size_t(j)].logit = pool[size_t(j)].logit + pert;
            }
            // Drafter pool sorted by its own logit descending (local_topk orders by L_draft).
            std::sort(draft_logits.begin(), draft_logits.end(), [](const Cand& a, const Cand& b) {
                return sm::order_key(a.logit, a.id) < sm::order_key(b.logit, b.id);
            });

            std::vector<Cand> target_row(pool);
            float gmax_t = -std::numeric_limits<float>::infinity();
            for (const auto& c : target_row) gmax_t = std::max(gmax_t, c.logit);

            const Cand greedy_pick = draft_logits[0];
            const uint64_t pos_t = base_pos + uint64_t(3 * t);
            const uint64_t abs_pos = df2::df2_gumbel_slot_abs_pos(
                df2::make_df2_gumbel_params(true, temp, 1.0f, 64, 0.f, seed, pos_t, false, false, 0), s);
            int win_id = -1;
            float best_key_z = -std::numeric_limits<float>::infinity();
            for (const auto& c : target_row) {
                const float z = sm::gumbel_score(c.logit, c.id, gmax_t, inv_temp, seed, abs_pos);
                if (win_id < 0 || z > best_key_z || (z == best_key_z && c.id < uint32_t(win_id))) {
                    win_id = int(c.id);
                    best_key_z = z;
                }
            }

            df2::Df2GumbelParams g = df2::make_df2_gumbel_params(true, temp, 1.0f, 64, 0.f, seed,
                                                                pos_t, false, false, 0);
            auto out = select_pool(draft_logits, g, abs_pos, 16);
            check(!out.empty(), "gumbel proposer produced candidates");
            const int gumbel_pick = int(out[0].id);

            ++total_drafts;
            if (int(greedy_pick.id) == win_id) ++greedy_hits;
            if (gumbel_pick == win_id) ++gumbel_hits;
            if (alive_g) {
                if (int(greedy_pick.id) == win_id) ++cur_g;
                else alive_g = false;
            }
            if (alive_d) {
                if (gumbel_pick == win_id) ++cur_d;
                else alive_d = false;
            }
        }
        chain_greedy_keep += cur_g;
        chain_gumbel_keep += cur_d;
    }

    // First-slot acceptance rates over 200 trials (also compute chain-conditional kept rates for reporting).
    const double greedy_rate = double(greedy_hits) / double(total_drafts);
    const double gumbel_rate = double(gumbel_hits) / double(total_drafts);
    const double chain_g_per_trial = double(chain_greedy_keep) / double(kTrials);
    const double chain_d_per_trial = double(chain_gumbel_keep) / double(kTrials);
    std::printf("SYNTH_ACCEPT trials=%d chain_len=3 greedy_slot_match=%.4f gumbel_slot_match=%.4f "
                "greedy_kept/trial=%.3f gumbel_kept/trial=%.3f\n",
                kTrials, greedy_rate, gumbel_rate, chain_g_per_trial, chain_d_per_trial);

    check(greedy_rate >= 0.20 && greedy_rate <= 0.35, "greedy proposer slot acceptance in [20%, 35%]");
    check(gumbel_rate >= 0.80 && gumbel_rate <= 0.95, "shared-Gumbel proposer slot acceptance in [80%, 95%]");

    // Also cross-check slot-0-only acceptance explicitly over 200 trials (pure spec_accept_gumbel_chain equivalence).
    int g0_hits = 0, d0_hits = 0;
    for (int t = 0; t < kTrials; ++t) {
        std::vector<Cand> dl(pool);
        for (int j = 0; j < V; ++j) {
            const float pert = 0.38f * std::sin(float(j * 13 + t * 7) * 0.731f) +
                               0.22f * std::cos(float(j * 5 + t * 11) * 1.13f);
            dl[size_t(j)].logit = pool[size_t(j)].logit + pert;
        }
        std::sort(dl.begin(), dl.end(), [](const Cand& a, const Cand& b) {
            return sm::order_key(a.logit, a.id) < sm::order_key(b.logit, b.id);
        });
        float gmax_t = pool[0].logit;
        int win_id = -1;
        float best_z = -std::numeric_limits<float>::infinity();
        for (const auto& c : pool) {
            const float z = sm::gumbel_score(c.logit, c.id, gmax_t, inv_temp, seed, base_pos + uint64_t(t));
            if (win_id < 0 || z > best_z || (z == best_z && c.id < uint32_t(win_id))) { win_id = int(c.id); best_z = z; }
        }
        df2::Df2GumbelParams g = df2::make_df2_gumbel_params(true, temp, 1.0f, 64, 0.f, seed, base_pos, false, false, 0);
        auto out = select_pool(dl, g, g.base_pos + uint64_t(t), 16);
        // winners[1] is the bonus token read by spec_accept_gumbel_chain when draft[0] is accepted — allocate 2 slots.
        const uint32_t draft_arr[1] = {out[0].id}, win_arr[2] = {uint32_t(win_id), uint32_t((win_id + 1) % V)};
        const uint32_t g_arr[1] = {dl[0].id};
        const auto res_d = sm::spec_accept_gumbel_chain(draft_arr, 1, win_arr);
        const auto res_g = sm::spec_accept_gumbel_chain(g_arr, 1, win_arr);
        const uint32_t want_ad = draft_arr[0] == win_arr[0] ? 1u : 0u;
        const uint32_t want_ag = g_arr[0] == win_arr[0] ? 1u : 0u;
        check(res_d.n_accepted == want_ad && res_d.bonus == win_arr[res_d.n_accepted],
              "draft chain returns correct n_accepted and bonus token");
        check(res_g.n_accepted == want_ag && res_g.bonus == win_arr[res_g.n_accepted],
              "greedy chain returns correct n_accepted and bonus token");
        d0_hits += int(res_d.n_accepted);
        g0_hits += int(res_g.n_accepted);
    }
    std::printf("SYNTH_ACCEPT_S0 greedy=%.4f shared_gumbel=%.4f\n",
                double(g0_hits) / double(kTrials), double(d0_hits) / double(kTrials));
    check(double(g0_hits) / double(kTrials) >= 0.20 && double(g0_hits) / double(kTrials) <= 0.35,
          "slot-0 greedy acceptance in [20%, 35%]");
    check(double(d0_hits) / double(kTrials) >= 0.80 && double(d0_hits) / double(kTrials) <= 0.95,
          "slot-0 shared-Gumbel acceptance in [80%, 95%]");

    // Explicit bonus-token verification (accept -> winners[1], reject -> winners[0]).
    const uint32_t win_fixed[2] = {42u, 777u};
    const uint32_t d_accept[1] = {42u}, d_reject[1] = {9u};
    const auto ra = sm::spec_accept_gumbel_chain(d_accept, 1, win_fixed);
    const auto rr = sm::spec_accept_gumbel_chain(d_reject, 1, win_fixed);
    check(ra.n_accepted == 1u && ra.bonus == 777u, "accepted draft emits winners[1] bonus token");
    check(rr.n_accepted == 0u && rr.bonus == 42u, "rejected draft emits winners[0] bonus token");
}

void test_mass_q_boundaries_and_ties() {
    // Device fixed-point reference: sampler::canon_logit / mass_q / top_p_target, live_logit(L) for liveness only.
    const auto check_against_device_math = [&](const std::vector<Cand>& pool, const df2::Df2GumbelParams& g,
                                               const std::string& tag) {
        std::vector<uint8_t> flags(pool.size(), 0xEE);
        auto out = select_pool(pool, g, g.base_pos, 16, &flags);
        const float gmax = [&]() {
            float m = -std::numeric_limits<float>::infinity();
            for (const auto& c : pool) {
                const float L = sm::canon_logit(c.logit);
                if (sm::live_logit(L)) m = std::max(m, L);
            }
            return m;
        }();
        uint64_t total_mass = 0;
        std::vector<uint64_t> masses(pool.size(), 0);
        for (size_t j = 0; j < pool.size(); ++j) {
            const float L = sm::canon_logit(pool[j].logit);
            if (sm::live_logit(L)) {
                masses[j] = sm::mass_q(sm::rel_weight(L, gmax, g.inv_temp));
                total_mass += masses[j];
            }
        }
        const uint64_t target = sm::top_p_target(total_mass, g.top_p);
        uint64_t before = 0;
        std::vector<uint8_t> want(pool.size(), 0);
        for (size_t j = 0; j < pool.size(); ++j) {
            const float L = sm::canon_logit(pool[j].logit);
            bool ok = sm::live_logit(L);
            if (ok && g.top_k > 0 && int(j) >= g.top_k) ok = false;
            if (ok && g.min_p > 0.f && !(sm::rel_weight(L, gmax, g.inv_temp) >= g.min_p)) ok = false;
            if (ok && g.top_p < 1.0f && total_mass > 0 && !(before < target)) ok = false;
            want[j] = ok ? 1 : 0;
            before += masses[j];
            check(flags[j] == want[j], tag + ": kept_flags match device mass_q/top_p_target");
        }
        int live_keep_n = 0;
        for (uint8_t v : want) live_keep_n += v;
        check(int(out.size()) == std::min(16, live_keep_n), tag + ": output count = min(16, live_kept)");
    };

    // [0, 0, -29] top_p=0.5: exp(-29)*2^40 quantizes to mass_q = 0 while -29 remains a LIVE logit.
    // total_mass = 2 * 2^40, target = 2^40 -> only index 0 has before < target.
    const std::vector<Cand> trio = {Cand{0.f, 101u}, Cand{0.f, 102u}, Cand{-29.f, 103u}};
    check(sm::mass_q(sm::rel_weight(-29.f, 0.f, 1.0f)) == 0ull, "exp(-29) mass quantizes to 0 in mass_q");
    {
        const auto g = df2::make_df2_gumbel_params(true, 1.0f, 0.5f, 0, 0.f, 7u, 1234u, false, false, 0);
        std::vector<uint8_t> flags;
        auto out = select_pool(trio, g, g.base_pos, 16, &flags);
        check(flags.size() == 3 && flags[0] == 1 && flags[1] == 0 && flags[2] == 0,
              "[0,0,-29] top_p=0.5 keeps only first token (mass_q boundary)");
        check(out.size() == 1 && out[0].id == 101u, "[0,0,-29] top_p=0.5 emits sole survivor id=101");
        check_against_device_math(trio, g, "[0,0,-29] top_p=0.5");
    }
    {
        const auto g = df2::make_df2_gumbel_params(true, 1.0f, 0.75f, 0, 0.f, 7u, 1234u, false, false, 0);
        std::vector<uint8_t> flags;
        auto out = select_pool(trio, g, g.base_pos, 16, &flags);
        check(flags[0] == 1 && flags[1] == 1 && flags[2] == 0 && out.size() == 2,
              "[0,0,-29] top_p=0.75 keeps two full-mass tokens");
        check_against_device_math(trio, g, "[0,0,-29] top_p=0.75");
    }
    {
        // top_p = 1 disables top_p cut: underflowed -29 (and tiny subnormal logits) stay live and Gumbel-eligible.
        const auto g = df2::make_df2_gumbel_params(true, 1.0f, 1.0f, 0, 0.f, 7u, 1234u, false, false, 0);
        std::vector<uint8_t> flags;
        auto out = select_pool(trio, g, g.base_pos, 16, &flags);
        check(flags[0] == 1 && flags[1] == 1 && flags[2] == 1 && out.size() == 3,
              "underflowed -29 stays live when top_p=1");
        std::vector<Cand> bomb_out(4, Cand{0.f, 0u});
        const int n = df2::df2_gumbel_select_pool(
            trio.data(), int(trio.size()), g, g.base_pos, bomb_out.data(), 4,
            [](float x) noexcept { return sm::det_expf(x); },
            [](uint64_t, uint64_t, uint32_t id) noexcept { return id == 103u ? 1.0e9f : 0.0f; });
        check(n == 3 && bomb_out[0].id == 103u, "underflowed live -29 candidate CAN win Gumbel when noise favors it");
        check_against_device_math(trio, g, "underflow top_p=1");

        // Non-finite logits are never live, even with huge noise.
        const std::vector<Cand> mixed_nf = {Cand{0.f, 201u}, Cand{-std::numeric_limits<float>::infinity(), 202u},
                                            Cand{std::numeric_limits<float>::quiet_NaN(), 203u}};
        std::vector<uint8_t> nf_flags(mixed_nf.size(), 0);
        std::vector<Cand> nf_out(4, Cand{0.f, 0u});
        const int nn = df2::df2_gumbel_select_pool(
            mixed_nf.data(), int(mixed_nf.size()), g, g.base_pos, nf_out.data(), 4,
            [](float x) noexcept { return sm::det_expf(x); },
            [](uint64_t, uint64_t, uint32_t id) noexcept { return id != 201u ? 1.0e9f : 0.0f; },
            nf_flags.data());
        check(nn == 1 && nf_out[0].id == 201u && nf_flags[0] == 1 && nf_flags[1] == 0 && nf_flags[2] == 0,
              "non-finite pool entries rejected regardless of noise");
    }
    // Total mass zero (all entries underflow relative to huge gmax? e_max=1 has mass 2^40 unless inv_temp*0 -> NaN):
    // craft tiny positive top_p so tp_target clamps t==0 to 1 -> first entry kept.
    {
        const auto g = df2::make_df2_gumbel_params(true, 1.0f, 0.0001f, 0, 0.f, 7u, 99u, false, false, 0);
        std::vector<uint8_t> flags;
        auto out = select_pool(trio, g, g.base_pos, 16, &flags);
        check(out.size() == 1 && out[0].id == 101u && flags[0] == 1 && flags[1] == 0,
              "tiny top_p clamps target to >=1 keeping at least one live token");
        check_against_device_math(trio, g, "tiny top_p clamp");
    }
    // Equal-score tie-break: lowest token ID wins when z ties, regardless of pool position.
    {
        std::vector<Cand> ties = {Cand{3.f, 50u}, Cand{3.f, 10u}, Cand{3.f, 30u}, Cand{2.f, 5u}};
        const auto g = df2::make_df2_gumbel_params(true, 1.0f, 1.0f, 0, 0.f, 1u, 0u, false, false, 0);
        std::vector<Cand> out(4, Cand{0.f, 0u});
        const int n = df2::df2_gumbel_select_pool(
            ties.data(), int(ties.size()), g, 0u, out.data(), 4,
            [](float x) noexcept { return sm::det_expf(x); },
            [](uint64_t, uint64_t, uint32_t) noexcept { return 0.25f; });
        check(n == 4 && out[0].id == 10u && out[1].id == 30u && out[2].id == 50u && out[3].id == 5u,
              "equal Gumbel z ties break by ascending token ID");
    }
}

} // namespace

int main() {
    test_active_predicate();
    test_abs_pos_alignment();
    test_truncation_before_gumbel();
    test_inactive_raw_greedy_order();
    test_synthetic_acceptance_recovery();
    test_mass_q_boundaries_and_ties();
    if (failures > 0 || checks == 0) {
        std::printf("FAIL checks=%d failures=%d\n", checks, failures);
        return 1;
    }
    std::printf("PASS checks=%d failures=%d\n", checks, failures);
    return 0;
}
