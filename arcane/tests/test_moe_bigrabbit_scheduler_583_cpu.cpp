// Issue #583 (BigRabbit): CPU-only opt-in expert-cache-aware right-sized batching scheduler policy
// & offline trace-replay / adversarial / TSan concurrency gate
// (arcane/include/runtime/moe_bigrabbit_scheduler.hpp).
// Pure C++20 host test — zero SYCL, zero GPU, zero model file, zero disk I/O required.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include
//       arcane/tests/test_moe_bigrabbit_scheduler_583_cpu.cpp -o /tmp/test_moe_bigrabbit_583_cpu
//   /tmp/test_moe_bigrabbit_583_cpu

#include "runtime/moe_bigrabbit_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using namespace b70;

static_assert(std::is_trivially_copyable_v<BigRabbitExpertBitmap>,
              "BigRabbitExpertBitmap must be trivially copyable (zero heap alloc)");
static_assert(std::is_trivially_copyable_v<BigRabbitCandidateEval>,
              "BigRabbitCandidateEval must be trivially copyable (zero heap alloc)");
static_assert(std::is_trivially_copyable_v<BigRabbitDecision>,
              "BigRabbitDecision must be trivially copyable (zero heap alloc on hot path)");

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

#define CHECK(expr)                                                           \
    do {                                                                      \
        g_checks.fetch_add(1, std::memory_order_relaxed);                     \
        if (!(expr)) {                                                        \
            g_failures.fetch_add(1, std::memory_order_relaxed);               \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);      \
        }                                                                     \
    } while (0)

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// Deterministic 64-bit SplitMix64 PRNG for repeatable expert routing traces.
struct SplitMix64 {
    uint64_t state = 0x583B16AA8B170001ull;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
};

// Builds a realistic DeepSeek-V4.1 (384-expert) working-set bitmap:
// `hot_shared` experts from [0..31] + `cluster_experts` from cluster bucket + `cold_random` spread experts.
BigRabbitExpertBitmap make_expert_bitmap(uint32_t cluster_id,
                                         uint32_t hot_shared,
                                         uint32_t cluster_experts,
                                         uint32_t cold_random,
                                         uint64_t seed) {
    BigRabbitExpertBitmap bm{};
    SplitMix64 rng(seed);
    for (uint32_t i = 0; i < hot_shared && i < 32u; ++i) {
        bm.set(i);
    }
    // 8 topic clusters of 32 experts each in [32..287]
    const uint32_t base = 32u + (cluster_id % 8u) * 32u;
    for (uint32_t i = 0; i < cluster_experts && i < 32u; ++i) {
        bm.set(base + i);
    }
    // Additional cold experts spread across [32..383]
    uint32_t added = 0;
    uint32_t guard = 0;
    while (added < cold_random && guard < 2048u) {
        ++guard;
        const uint32_t eid = 32u + static_cast<uint32_t>(rng.next() % 352u);
        if (!bm.test(eid)) {
            bm.set(eid);
            ++added;
        }
    }
    return bm;
}

// Calibrated 4-card offloaded DeepSeek-V4.1-like VRAM & service curve model:
// - 4.0 GiB shared KV + offloaded expert cache pool per layer-equivalent slice (or normalized pool)
// - 10 MiB per expert slot (5 x 2 MiB VMM pages for IQ2_XXS complete gate+up+down expert)
// - 16 KiB effective KV per token in the modeled contention budget:
//     * At 8K x 4 = 32K tokens  -> ~512 MiB KV  -> ~332 resident experts (plenty of room!)
//     * At 32K x 4 = 128K tokens -> ~2.0 GiB KV -> ~184 resident experts (tight!)
//     * At 64K x 4 = 256K tokens -> ~4.0 GiB KV -> hard VRAM limit!
//     * At 128K x 1 = 128K tokens -> ~2.0 GiB KV -> ~184 resident experts (fits w=1/w=2!)
BigRabbitConfig make_dsv41_offload_config() {
    constexpr uint64_t kMiB = uint64_t{1024} * uint64_t{1024};
    constexpr uint64_t kKiB = uint64_t{1024};

    BigRabbitConfig cfg{};
    cfg.enabled = true;
    cfg.any_offload = true;
    cfg.candidate_widths = {1, 2, 4, 8, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    cfg.candidate_count = 5;
    cfg.hard_max_width = 8;
    cfg.max_active_kv_tokens = 524288;
    cfg.max_batch_tokens = 32;
    cfg.age_starvation_threshold = 6;
    cfg.min_fair_width = 1;
    cfg.affinity_pack_non_starving = true;
    cfg.grow_hysteresis_rel = 0.05;
    cfg.shrink_hysteresis_rel = 0.03;
    cfg.tie_epsilon_rel = 1e-6;
    cfg.stability_confirm_steps = 2;
    cfg.min_dwell_steps = 2;

    cfg.model.vram_pool_bytes = 2600ull * kMiB;          // 2.6 GiB normalized contention pool
    cfg.model.reserved_overhead_bytes = 200ull * kMiB;   // 200 MiB fixed overhead -> 2400 MiB for KV+experts
    cfg.model.kv_bytes_per_token = 12ull * kKiB;         // 12 KiB/tok -> 128K tok = 1536 MiB
    cfg.model.bytes_per_expert_slot = 10ull * kMiB;      // 10 MiB/expert -> max 240 slots at 0 KV
    cfg.model.total_experts = 384;
    cfg.model.pinned_hot_experts = 32;                   // 320 MiB permanent hot floor
    cfg.model.fallback_pairwise_overlap = 0.25;

    cfg.model.gpu_fixed_step_ms = 12.0;
    cfg.model.gpu_per_token_ms = 1.2;
    cfg.model.gpu_per_kv_ktok_ms = 0.08;
    cfg.model.expert_miss_transfer_ms = 0.90;            // PCIe miss transfer penalty per missed expert
    cfg.model.overlap_hide_fraction = 0.25;
    return cfg;
}

// Ground-truth step time evaluator matching the physical offloaded MoE service model
// (used by the offline trace simulator to measure fixed-max-width vs BigRabbit!).
double simulate_actual_step_ms(const BigRabbitConfig& cfg,
                               const std::vector<BigRabbitRequest>& subset) {
    if (subset.empty()) return 0.0;
    const auto& m = cfg.model;
    uint64_t active_kv_tokens = 0;
    uint64_t batch_tokens = 0;
    BigRabbitExpertBitmap u{};
    for (const auto& r : subset) {
        active_kv_tokens += r.context_tokens;
        batch_tokens += r.decode_tokens_this_step;
        for (size_t w = 0; w < bigrabbit_detail::kExpertBitmapWords; ++w) {
            u.words[w] |= r.expert_bitmap.words[w];
        }
    }
    const uint64_t kv_bytes = active_kv_tokens * m.kv_bytes_per_token;
    const uint64_t mandatory = m.reserved_overhead_bytes + kv_bytes;
    uint32_t resident_budget = m.pinned_hot_experts;
    if (mandatory < m.vram_pool_bytes) {
        const uint64_t avail = m.vram_pool_bytes - mandatory;
        resident_budget = static_cast<uint32_t>(std::min<uint64_t>(
            m.total_experts, std::max<uint64_t>(m.pinned_hot_experts, avail / m.bytes_per_expert_slot)));
    }
    const uint32_t union_experts = std::min<uint32_t>(m.total_experts, u.count());
    const uint32_t missed = (union_experts > resident_budget) ? (union_experts - resident_budget) : 0u;
    const double compute_ms =
        m.gpu_fixed_step_ms +
        static_cast<double>(batch_tokens) * m.gpu_per_token_ms +
        (static_cast<double>(active_kv_tokens) / 1000.0) * m.gpu_per_kv_ktok_ms;
    const double transfer_ms = static_cast<double>(missed) * m.expert_miss_transfer_ms;
    const double hidden = std::min<double>(transfer_ms, compute_ms * m.overlap_hide_fraction);
    return compute_ms + (transfer_ms - hidden);
}

// 1. Default-OFF, env parsing, and strict NO-OP when any_offload == false (fully resident lane!).
void test_default_off_env_and_resident_noop() {
    set_env_var("B70_BIGRABBIT_SCHED", nullptr);
    set_env_var("B70_BIGRABBIT_MAX_WIDTH", nullptr);

    {
        const auto env = parse_bigrabbit_env();
        CHECK(!env.config.enabled);
        CHECK(!env.config.any_offload);
        CHECK(!env.invalid_flag && !env.invalid_max_width);
    }
    {
        set_env_var("B70_BIGRABBIT_SCHED", "bogus");
        const auto env = parse_bigrabbit_env();
        CHECK(!env.config.enabled && env.invalid_flag);
    }
    {
        set_env_var("B70_BIGRABBIT_SCHED", "1");
        set_env_var("B70_BIGRABBIT_MAX_WIDTH", "0");
        const auto env = parse_bigrabbit_env();
        CHECK(!env.config.enabled && env.invalid_max_width);
    }
    {
        set_env_var("B70_BIGRABBIT_SCHED", "true");
        set_env_var("B70_BIGRABBIT_MAX_WIDTH", "12");
        const auto env = parse_bigrabbit_env();
        CHECK(env.config.enabled && !env.config.any_offload && env.config.hard_max_width == 12);
    }
    set_env_var("B70_BIGRABBIT_SCHED", nullptr);
    set_env_var("B70_BIGRABBIT_MAX_WIDTH", nullptr);

    // Build 8 heavy 128K requests with disjoint expert sets.
    std::vector<BigRabbitRequest> reqs;
    for (uint32_t i = 0; i < 8; ++i) {
        BigRabbitRequest r{};
        r.request_id = 100 + i;
        r.context_tokens = 131072;
        r.arrival_step = i;
        r.expert_bitmap = make_expert_bitmap(i, 16, 32, 32, 1000 + i);
        reqs.push_back(r);
    }

    // Default-constructed scheduler -> DisabledNoOp pass-through!
    {
        MoeBigRabbitScheduler sched;
        CHECK(!sched.enabled());
        CHECK(!sched.active_offload_mode());
        const auto dec = sched.decide(reqs);
        CHECK(dec.status == BigRabbitStatus::DisabledNoOp);
        CHECK(dec.action == BigRabbitResizeAction::DisabledPassThrough);
        CHECK(dec.chosen_width == 8 && dec.selected_count == 8);
        CHECK(sched.stats().noop_disabled_decisions == 1);
    }

    // Enabled with any_offload == false (6-card fully resident control) -> ResidentNoOp pass-through!
    {
        BigRabbitConfig cfg = make_dsv41_offload_config();
        cfg.enabled = true;
        cfg.any_offload = false; // Fully resident!
        cfg.hard_max_width = 8;

        MoeBigRabbitScheduler sched;
        CHECK(sched.configure(cfg));
        CHECK(sched.enabled());
        CHECK(!sched.active_offload_mode());

        const auto dec = sched.decide(reqs);
        CHECK(dec.status == BigRabbitStatus::ResidentNoOp);
        CHECK(dec.action == BigRabbitResizeAction::ResidentPassThrough);
        CHECK(dec.chosen_width == 8 && dec.selected_count == 8);
        for (size_t i = 0; i < 8; ++i) {
            CHECK(dec.selected_ids[i] == reqs[i].request_id);
        }
        const auto st = sched.stats();
        CHECK(st.noop_resident_decisions == 1);
        CHECK(st.resizes_grow == 0 && st.resizes_shrink == 0 && st.resizes_hard_clamp == 0);
    }
}

// 2. Offline Trace Replay #1: Code-swarm arrivals (16 concurrent diverse requests across 8 clusters).
//    Compares Fixed-Max-Width (w=8) vs BigRabbit right-sized scheduler on identical workload!
void test_trace_replay_code_swarm_arrivals_beats_fixed_max_width() {
    BigRabbitConfig cfg = make_dsv41_offload_config();
    // Tight mid-context resident pool (~110 resident experts at w=4, ~60 at w=8) so w=8 thrashes PCIe
    // while right-sized BigRabbit (w=2 or w=4 with affinity packing) keeps misses dramatically lower!
    cfg.model.vram_pool_bytes = 2200ull * 1024ull * 1024ull;
    cfg.model.kv_bytes_per_token = 10ull * 1024ull; // 10 KiB/tok
    cfg.model.expert_miss_transfer_ms = 1.25;
    cfg.age_starvation_threshold = 8;
    cfg.stability_confirm_steps = 2;
    cfg.min_dwell_steps = 2;

    struct TraceResult {
        double total_ms = 0.0;
        uint64_t total_tokens = 0;
        uint32_t max_wait_observed = 0;
        uint32_t completed_requests = 0;
        double avg_chosen_width = 0.0;
        std::vector<uint32_t> width_history;
    };

    auto run_trace = [&](bool use_bigrabbit) -> TraceResult {
        MoeBigRabbitScheduler sched(cfg);
        TraceResult res{};

        struct SimReq {
            BigRabbitRequest req{};
            uint32_t remaining_tokens = 0;
            uint32_t cluster = 0;
        };
        std::vector<SimReq> pool;
        // 16 code-swarm requests arriving in waves, 2 requests per expert cluster (8 clusters), 16K context each.
        for (uint32_t i = 0; i < 16; ++i) {
            SimReq sr{};
            sr.cluster = i % 8u;
            sr.req.request_id = 1000 + i;
            sr.req.context_tokens = 16384 + (i % 4u) * 4096;
            sr.req.arrival_step = (i / 4u) * 3u;
            sr.req.wait_steps = 0;
            sr.req.decode_tokens_this_step = 1;
            sr.req.expert_bitmap = make_expert_bitmap(sr.cluster, 16, 28, 18, 5000 + i);
            sr.remaining_tokens = 24;
            pool.push_back(sr);
        }

        uint32_t step = 0;
        constexpr uint32_t kMaxSteps = 400;
        double width_sum = 0.0;
        uint32_t active_steps = 0;

        while (step < kMaxSteps) {
            std::vector<BigRabbitRequest> active;
            for (const auto& sr : pool) {
                if (sr.req.arrival_step <= step && sr.remaining_tokens > 0) {
                    active.push_back(sr.req);
                }
            }
            if (active.empty()) {
                bool any_future = false;
                for (const auto& sr : pool) {
                    if (sr.remaining_tokens > 0) {
                        any_future = true;
                        break;
                    }
                }
                if (!any_future) break;
                ++step;
                continue;
            }

            std::vector<uint64_t> chosen_ids;
            if (use_bigrabbit) {
                const auto dec = sched.decide(active);
                CHECK(dec.status == BigRabbitStatus::Ok);
                CHECK(dec.chosen_width >= 1 && dec.chosen_width <= cfg.hard_max_width);
                for (size_t i = 0; i < dec.selected_count; ++i) {
                    chosen_ids.push_back(dec.selected_ids[i]);
                }
                res.width_history.push_back(dec.chosen_width);
            } else {
                // Baseline fixed-max-width FIFO admission (w = min(active, hard_max_width)).
                const size_t w = std::min<size_t>(active.size(), cfg.hard_max_width);
                for (size_t i = 0; i < w; ++i) {
                    chosen_ids.push_back(active[i].request_id);
                }
                res.width_history.push_back(static_cast<uint32_t>(w));
            }

            std::vector<BigRabbitRequest> chosen_reqs;
            for (uint64_t id : chosen_ids) {
                for (const auto& sr : pool) {
                    if (sr.req.request_id == id) {
                        chosen_reqs.push_back(sr.req);
                        break;
                    }
                }
            }
            const double step_ms = simulate_actual_step_ms(cfg, chosen_reqs);
            res.total_ms += step_ms;
            res.total_tokens += chosen_reqs.size();
            width_sum += static_cast<double>(chosen_reqs.size());
            ++active_steps;

            // Advance request state: scheduled requests decode 1 token & reset wait_steps; others increment wait_steps.
            for (auto& sr : pool) {
                if (sr.req.arrival_step > step || sr.remaining_tokens == 0) continue;
                const bool picked = std::find(chosen_ids.begin(), chosen_ids.end(), sr.req.request_id) !=
                                    chosen_ids.end();
                if (picked) {
                    --sr.remaining_tokens;
                    ++sr.req.context_tokens;
                    sr.req.wait_steps = 0;
                    if (sr.remaining_tokens == 0) ++res.completed_requests;
                } else {
                    ++sr.req.wait_steps;
                    res.max_wait_observed = std::max(res.max_wait_observed, sr.req.wait_steps);
                }
            }
            ++step;
        }
        res.avg_chosen_width = active_steps > 0 ? (width_sum / static_cast<double>(active_steps)) : 0.0;
        return res;
    };

    const auto baseline = run_trace(/*use_bigrabbit=*/false);
    const auto bigrabbit_a = run_trace(/*use_bigrabbit=*/true);
    const auto bigrabbit_b = run_trace(/*use_bigrabbit=*/true);

    // 100% deterministic replay!
    CHECK(bigrabbit_a.total_tokens == bigrabbit_b.total_tokens);
    CHECK(bigrabbit_a.total_ms == bigrabbit_b.total_ms);
    CHECK(bigrabbit_a.width_history == bigrabbit_b.width_history);

    // All 16 requests complete cleanly with identical total token work!
    CHECK(baseline.completed_requests == 16 && bigrabbit_a.completed_requests == 16);
    CHECK(baseline.total_tokens == 16u * 24u && bigrabbit_a.total_tokens == 16u * 24u);

    const double base_tps = static_cast<double>(baseline.total_tokens) * 1000.0 / baseline.total_ms;
    const double br_tps = static_cast<double>(bigrabbit_a.total_tokens) * 1000.0 / bigrabbit_a.total_ms;
    // BigRabbit MUST right-size below fixed-max-width=8 and deliver meaningfully higher completed-token rate!
    CHECK(bigrabbit_a.avg_chosen_width < baseline.avg_chosen_width);
    CHECK(br_tps > base_tps * 1.25);
    // Bounded starvation wait across all 16 requests!
    CHECK(bigrabbit_a.max_wait_observed <= cfg.age_starvation_threshold + 12u);
}

// 3. Offline Trace Replay #2: 8K -> 32K -> 64K -> 128K context growth.
//    As KV grows and shrinks resident expert budget, BigRabbit smoothly steps down batch width
//    (and hard-clamps on VRAM capacity exhaustion), outperforming fixed-max-width!
void test_trace_replay_context_growth_8k_to_128k() {
    BigRabbitConfig cfg = make_dsv41_offload_config();
    cfg.model.vram_pool_bytes = 2600ull * 1024ull * 1024ull;
    cfg.model.reserved_overhead_bytes = 200ull * 1024ull * 1024ull;
    cfg.model.kv_bytes_per_token = 12ull * 1024ull;
    cfg.model.bytes_per_expert_slot = 10ull * 1024ull * 1024ull;
    cfg.model.pinned_hot_experts = 32;
    cfg.model.expert_miss_transfer_ms = 1.1;
    cfg.stability_confirm_steps = 2;
    cfg.min_dwell_steps = 1;

    MoeBigRabbitScheduler sched(cfg);

    // 8 active requests across 4 expert clusters.
    std::vector<BigRabbitRequest> reqs(8);
    for (uint32_t i = 0; i < 8; ++i) {
        reqs[i].request_id = 2000 + i;
        reqs[i].arrival_step = i;
        reqs[i].decode_tokens_this_step = 1;
        reqs[i].expert_bitmap = make_expert_bitmap(i % 4u, 16, 24, 16, 7000 + i);
    }

    auto settle_at_context = [&](uint64_t ctx_tokens, int steps) {
        for (auto& r : reqs) r.context_tokens = ctx_tokens;
        BigRabbitDecision last{};
        for (int s = 0; s < steps; ++s) {
            last = sched.decide(reqs);
            CHECK(last.status == BigRabbitStatus::Ok);
        }
        return last;
    };

    // Stage A: 8K context -> 8 * 8K * 12 KiB = 768 MiB KV -> ~163 resident experts -> wide batch (w=4 or w=8)!
    const auto d_8k = settle_at_context(8192, 5);
    // Stage B: 32K context -> KV grows 4x -> resident budget shrinks -> BigRabbit steps down!
    const auto d_32k = settle_at_context(32768, 5);
    // Stage C: 64K context -> 4 * 64K * 12 KiB = 3072 MiB > 2400 MiB -> hard cap forces w <= 2!
    const auto d_64k = settle_at_context(65536, 5);
    // Stage D: 128K context -> 2 * 128K * 12 KiB = 3072 MiB > 2400 MiB -> hard cap forces w == 1!
    const auto d_128k = settle_at_context(131072, 5);

    CHECK(d_8k.chosen_width >= 4);
    CHECK(d_32k.chosen_width <= d_8k.chosen_width);
    CHECK(d_64k.chosen_width <= 2);
    CHECK(d_128k.chosen_width == 1);
    CHECK(d_128k.resident_expert_budget >= cfg.model.pinned_hot_experts);
    CHECK(d_8k.resident_expert_budget > d_128k.resident_expert_budget);
    // Verify hard capacity clamp fired when KV jumped across VRAM boundary!
    CHECK(sched.stats().resizes_hard_clamp >= 1);
}

// 4. Starvation & fairness age-floor test:
//    An "oddball" request with completely disjoint cold experts MUST still be admitted once wait_steps
//    reaches age_starvation_threshold, even under continuous arrival of compatible cluster-0 requests!
void test_starvation_and_fairness_age_floor() {
    BigRabbitConfig cfg = make_dsv41_offload_config();
    cfg.age_starvation_threshold = 4;
    cfg.min_fair_width = 2;
    cfg.hard_max_width = 4;
    cfg.stability_confirm_steps = 1;
    cfg.min_dwell_steps = 0;

    MoeBigRabbitScheduler sched(cfg);

    // 17 requests: 16 identical cluster-0 requests (arrival 0..15) + 1 disjoint cold oddball (id=9999, arrival=100).
    // At w=4, affinity packing packs 4 cluster-0 peers per step on steps 0..3 (skipping oddball),
    // driving oddball to wait_steps == age_starvation_threshold (4) where the fairness floor MUST rescue it!
    std::vector<BigRabbitRequest> reqs;
    for (uint32_t i = 0; i < 16; ++i) {
        BigRabbitRequest r{};
        r.request_id = 3000 + i;
        r.context_tokens = 16384;
        r.arrival_step = i;
        r.expert_bitmap = make_expert_bitmap(0, 16, 20, 0, 8000);
        reqs.push_back(r);
    }
    BigRabbitRequest oddball{};
    oddball.request_id = 9999;
    oddball.context_tokens = 16384;
    oddball.arrival_step = 100;
    oddball.expert_bitmap = make_expert_bitmap(7, 0, 32, 48, 8999); // Heavy disjoint expert set!
    reqs.push_back(oddball);

    uint32_t oddball_admissions = 0;
    uint32_t max_oddball_wait = 0;

    for (int step = 0; step < 30; ++step) {
        const auto dec = sched.decide(reqs);
        CHECK(dec.status == BigRabbitStatus::Ok);
        // When starving requests exist and capacity allows, fairness floor min_fair_width=2 is respected!
        if (dec.starving_total > 0) {
            CHECK(dec.chosen_width >= cfg.min_fair_width);
            CHECK(dec.starving_admitted >= 1);
        }
        bool oddball_picked = false;
        for (size_t i = 0; i < dec.selected_count; ++i) {
            if (dec.selected_ids[i] == 9999) {
                oddball_picked = true;
                ++oddball_admissions;
            }
        }
        for (auto& r : reqs) {
            bool picked = false;
            for (size_t i = 0; i < dec.selected_count; ++i) {
                if (dec.selected_ids[i] == r.request_id) {
                    picked = true;
                    break;
                }
            }
            if (picked) {
                r.wait_steps = 0;
            } else {
                ++r.wait_steps;
                if (r.request_id == 9999) {
                    max_oddball_wait = std::max(max_oddball_wait, r.wait_steps);
                }
            }
        }
        (void)oddball_picked;
    }

    CHECK(oddball_admissions >= 5);
    CHECK(max_oddball_wait <= cfg.age_starvation_threshold);
    CHECK(sched.stats().starving_requests_prioritized >= 1);
}

// 5. Hysteresis, dwell cooldown, stability confirm, hard-capacity bypass, and deterministic tie-breaking!
void test_hysteresis_anti_thrash_and_deterministic_tiebreak() {
    // (a) Exact tie-break picks SMALLER width when predicted tok/s is equal (within tie_epsilon_rel).
    {
        BigRabbitConfig cfg = make_dsv41_offload_config();
        // Zero fixed step cost & zero KV cost & zero miss cost -> linear scaling in batch width =>
        // w=1, 2, 4, 8 all have IDENTICAL predicted tok/s (1000 / gpu_per_token_ms)!
        // Must deterministically pick the SMALLEST width (w=1)!
        cfg.model.gpu_fixed_step_ms = 1e-12;
        cfg.model.gpu_per_token_ms = 10.0;
        cfg.model.gpu_per_kv_ktok_ms = 0.0;
        cfg.model.expert_miss_transfer_ms = 0.0;
        cfg.tie_epsilon_rel = 1e-6;

        MoeBigRabbitScheduler sched(cfg);
        std::vector<BigRabbitRequest> reqs(4);
        for (uint32_t i = 0; i < 4; ++i) {
            reqs[i].request_id = 4000 + i;
            reqs[i].context_tokens = 4096;
            reqs[i].expert_bitmap = make_expert_bitmap(0, 8, 8, 0, 9000);
        }
        const auto dec = sched.decide(reqs);
        CHECK(dec.status == BigRabbitStatus::Ok);
        CHECK(dec.chosen_width == 1);
    }

    // (b) Hysteresis & dwell & stability confirm prevent thrashing on transient/small oscillations!
    {
        BigRabbitConfig cfg = make_dsv41_offload_config();
        cfg.grow_hysteresis_rel = 0.10;   // Require >= +10% to grow
        cfg.shrink_hysteresis_rel = 0.10; // Require >= +10% to shrink
        cfg.min_dwell_steps = 3;
        cfg.stability_confirm_steps = 3;
        cfg.model.vram_pool_bytes = 2600ull * 1024ull * 1024ull;
        cfg.model.kv_bytes_per_token = 8ull * 1024ull;
        cfg.model.expert_miss_transfer_ms = 1.5;

        MoeBigRabbitScheduler sched(cfg);

        // Regime 1: identical cluster-0 requests (zero misses at w=4 -> selects w=4 initially).
        std::vector<BigRabbitRequest> friendly(4);
        for (uint32_t i = 0; i < 4; ++i) {
            friendly[i].request_id = 5000 + i;
            friendly[i].context_tokens = 8192;
            friendly[i].expert_bitmap = make_expert_bitmap(0, 16, 16, 0, 9100);
        }
        // Regime 2: highly disjoint requests (huge miss storm at w=4 -> strongly prefers w=1 or w=2).
        std::vector<BigRabbitRequest> hostile(4);
        for (uint32_t i = 0; i < 4; ++i) {
            hostile[i].request_id = 5000 + i;
            hostile[i].context_tokens = 32768;
            hostile[i].expert_bitmap = make_expert_bitmap(i, 8, 32, 48, 9200 + i);
        }

        const auto init = sched.decide(friendly);
        CHECK(init.status == BigRabbitStatus::Ok);
        CHECK(init.action == BigRabbitResizeAction::InitialSelect);
        const uint32_t start_w = init.chosen_width;
        CHECK(start_w == 4);

        // During min_dwell_steps (steps 1, 2, 3), even hostile workload holds at start_w (HoldDwell)!
        for (int s = 0; s < 3; ++s) {
            const auto d = sched.decide(hostile);
            CHECK(d.chosen_width == start_w);
            CHECK(d.action == BigRabbitResizeAction::HoldDwell);
        }
        CHECK(sched.stats().dwell_holds == 3);
        CHECK(sched.stats().resizes_shrink == 0);

        // Transient 2-step hostile spike (less than stability_confirm_steps=3) interrupted by 1 friendly step
        // MUST NOT commit a resize!
        CHECK(sched.decide(hostile).action == BigRabbitResizeAction::PendingConfirm);
        CHECK(sched.decide(hostile).action == BigRabbitResizeAction::PendingConfirm);
        CHECK(sched.decide(friendly).action == BigRabbitResizeAction::None); // resets pending confirm!
        CHECK(sched.stats().resizes_shrink == 0);

        // Sustained hostile regime for 3 consecutive steps -> commits ShrinkCommitted cleanly!
        CHECK(sched.decide(hostile).action == BigRabbitResizeAction::PendingConfirm);
        CHECK(sched.decide(hostile).action == BigRabbitResizeAction::PendingConfirm);
        const auto shrunk = sched.decide(hostile);
        CHECK(shrunk.action == BigRabbitResizeAction::ShrinkCommitted);
        CHECK(shrunk.chosen_width < start_w);
        CHECK(sched.stats().resizes_shrink == 1);

        // Hard capacity violation bypasses dwell & confirm IMMEDIATELY!
        // Jump external_pinned_kv_bytes so only w=1 fits while current_width > 1 (or jump to force clamp).
        if (shrunk.chosen_width > 1) {
            // Make w=2 violate VRAM while w=1 fits!
            const uint64_t hot_bytes = uint64_t(cfg.model.pinned_hot_experts) * cfg.model.bytes_per_expert_slot;
            const uint64_t one_req_kv = hostile[0].context_tokens * cfg.model.kv_bytes_per_token;
            const uint64_t ext_kv = cfg.model.vram_pool_bytes - cfg.model.reserved_overhead_bytes -
                                    hot_bytes - one_req_kv - 1024ull;
            const auto clamped = sched.decide(hostile, ext_kv);
            CHECK(clamped.status == BigRabbitStatus::Ok);
            CHECK(clamped.action == BigRabbitResizeAction::HardCapacityClamp);
            CHECK(clamped.chosen_width == 1);
            CHECK(sched.stats().resizes_hard_clamp == 1);
        }
    }
}

// 6. Malformed configs & inputs fail closed with rollback; fallback overlap model (empty bitmaps).
void test_malformed_inputs_config_rollback_and_fallback_overlap() {
    BigRabbitConfig valid = make_dsv41_offload_config();
    MoeBigRabbitScheduler sched(valid);
    CHECK(sched.active_offload_mode());

    // Prime scheduler state so we can prove failed configure()/decide() does NOT corrupt live state!
    std::vector<BigRabbitRequest> good(2);
    for (uint32_t i = 0; i < 2; ++i) {
        good[i].request_id = 6000 + i;
        good[i].context_tokens = 4096;
        good[i].estimated_unique_experts = 48; // Empty bitmap -> tests fallback sublinear overlap path!
    }
    const auto d0 = sched.decide(good);
    CHECK(d0.status == BigRabbitStatus::Ok);
    CHECK(d0.chosen_width >= 1 && d0.chosen_width <= 2);
    // Fallback overlap check: 48 + 48*(1 - 0.25) = 84 experts at w=2 (or 48 at w=1).
    bool found_w2 = false;
    for (size_t ci = 0; ci < d0.candidate_eval_count; ++ci) {
        if (d0.candidate_evals[ci].width == 2) {
            found_w2 = true;
            CHECK(d0.candidate_evals[ci].union_experts == 84u);
        }
    }
    CHECK(found_w2);
    const uint32_t live_w_before = sched.stats().current_width;

    // Invalid configs must fail configure() and preserve existing valid config & live width!
    auto check_bad_cfg = [&](auto mutator) {
        BigRabbitConfig bad = valid;
        mutator(bad);
        CHECK(!sched.configure(bad));
        CHECK(sched.active_offload_mode());
        CHECK(sched.stats().current_width == live_w_before);
    };
    check_bad_cfg([](BigRabbitConfig& c) { c.hard_max_width = 0; });
    check_bad_cfg([](BigRabbitConfig& c) { c.model.vram_pool_bytes = 0; });
    check_bad_cfg([](BigRabbitConfig& c) { c.model.bytes_per_expert_slot = 0; });
    check_bad_cfg([](BigRabbitConfig& c) { c.model.gpu_fixed_step_ms = std::numeric_limits<double>::quiet_NaN(); });
    check_bad_cfg([](BigRabbitConfig& c) { c.model.expert_miss_transfer_ms = -1.0; });
    check_bad_cfg([](BigRabbitConfig& c) { c.model.overlap_hide_fraction = 1.0; });
    check_bad_cfg([](BigRabbitConfig& c) { c.grow_hysteresis_rel = std::numeric_limits<double>::infinity(); });
    check_bad_cfg([](BigRabbitConfig& c) { c.stability_confirm_steps = 0; });
    check_bad_cfg([](BigRabbitConfig& c) { c.model.pinned_hot_experts = 999; });
    check_bad_cfg([](BigRabbitConfig& c) { c.candidate_count = 0; });

    // Malformed active_requests fail closed with InvalidInput without mutating current_width!
    {
        auto bad_zero_id = good;
        bad_zero_id[0].request_id = 0;
        CHECK(sched.decide(bad_zero_id).status == BigRabbitStatus::InvalidInput);

        auto bad_dup_id = good;
        bad_dup_id[1].request_id = bad_dup_id[0].request_id;
        CHECK(sched.decide(bad_dup_id).status == BigRabbitStatus::InvalidInput);

        auto bad_zero_tok = good;
        bad_zero_tok[0].decode_tokens_this_step = 0;
        CHECK(sched.decide(bad_zero_tok).status == BigRabbitStatus::InvalidInput);

        std::vector<BigRabbitRequest> too_many(bigrabbit_detail::kMaxTrackedRequests + 1u);
        for (size_t i = 0; i < too_many.size(); ++i) too_many[i].request_id = 7000 + i;
        CHECK(sched.decide(too_many).status == BigRabbitStatus::InvalidInput);

        CHECK(sched.stats().current_width == live_w_before);
        CHECK(sched.stats().invalid_input_rejections == 4);
    }

    // Impossible VRAM (even 1 request exceeds pool) -> NoFeasibleCandidate!
    {
        std::vector<BigRabbitRequest> huge(1);
        huge[0].request_id = 8888;
        huge[0].context_tokens = 250000; // 250K * 12 KiB = 3000 MiB > 2600 MiB pool!
        const auto nf = sched.decide(huge);
        CHECK(nf.status == BigRabbitStatus::NoFeasibleCandidate);
        CHECK(sched.stats().no_feasible_rejections == 1);
    }
}

// 7. 6-thread TSan concurrency stress: parallel decide(), stats(), config(), reset_state()!
void test_multithread_tsan_concurrency() {
    BigRabbitConfig cfg = make_dsv41_offload_config();
    MoeBigRabbitScheduler sched(cfg);

    constexpr int kThreads = 6;
    constexpr int kIters = 150;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            std::vector<BigRabbitRequest> reqs(6);
            for (int iter = 0; iter < kIters; ++iter) {
                for (uint32_t i = 0; i < 6; ++i) {
                    reqs[i].request_id = static_cast<uint64_t>(t * 1000 + i + 1);
                    reqs[i].context_tokens = 8192u + static_cast<uint64_t>((iter + i) % 8u) * 8192u;
                    reqs[i].wait_steps = static_cast<uint32_t>((iter + i) % 10u);
                    reqs[i].arrival_step = i;
                    reqs[i].decode_tokens_this_step = 1;
                    reqs[i].expert_bitmap = make_expert_bitmap(
                        static_cast<uint32_t>((t + i + iter) % 8u), 16, 20, 12,
                        static_cast<uint64_t>(t * 10000 + iter * 16 + i));
                }
                const auto dec = sched.decide(reqs);
                CHECK(dec.status == BigRabbitStatus::Ok);
                CHECK(dec.chosen_width >= 1 && dec.chosen_width <= cfg.hard_max_width);
                CHECK(dec.selected_count == dec.chosen_width);
                if (iter % 25 == 0) {
                    const auto st = sched.stats();
                    CHECK(st.decisions_total >= 1);
                    CHECK(sched.enabled());
                }
                if (t == 0 && iter % 50 == 49) {
                    sched.reset_state();
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    const auto final_st = sched.stats();
    CHECK(final_st.decisions_total == static_cast<uint64_t>(kThreads * kIters));
    CHECK(final_st.invalid_input_rejections == 0);
}

// 8. Wave AZ post-audit regressions:
//   (a) Individually blocked aged request (both input orders, recovery when feasible, collective cap packing, all-blocked no-go)
//   (b) Mixed known-bitmap + unknown-estimate coverage (selected & unselected bitmaps + all-empty fallback)
//   (c) Non-power-of-two min_fair_width (e.g. width=3 with candidates={1,2,4}, batch cap=3) & fairness-before-hysteresis mid-dwell!
void test_wave_az_blocked_aged_mixed_bitmap_and_fairness_edges() {
    // ---- (a) Individually blocked aged request + collective cap packing + all-blocked no-go ----
    {
        BigRabbitConfig cfg = make_dsv41_offload_config();
        cfg.max_active_kv_tokens = 100;
        cfg.age_starvation_threshold = 5;
        cfg.min_fair_width = 1;
        cfg.stability_confirm_steps = 1;
        cfg.min_dwell_steps = 0;

        BigRabbitRequest A{};
        A.request_id = 101;
        A.context_tokens = 101; // Individually blocked (> max_active_kv_tokens=100)!
        A.wait_steps = 9;       // Starving!
        A.arrival_step = 0;
        A.expert_bitmap = make_expert_bitmap(0, 8, 8, 0, 1);

        BigRabbitRequest B{};
        B.request_id = 102;
        B.context_tokens = 10; // Individually feasible!
        B.wait_steps = 0;
        B.arrival_step = 1;
        B.expert_bitmap = make_expert_bitmap(0, 8, 8, 0, 2);

        // Both input orders {A, B} and {B, A} MUST schedule feasible B instead of refusing all widths!
        for (int ord = 0; ord < 2; ++ord) {
            MoeBigRabbitScheduler sched(cfg);
            std::vector<BigRabbitRequest> reqs = (ord == 0) ? std::vector<BigRabbitRequest>{A, B}
                                                            : std::vector<BigRabbitRequest>{B, A};
            const auto dec = sched.decide(reqs);
            CHECK(dec.status == BigRabbitStatus::Ok);
            CHECK(dec.chosen_width == 1 && dec.selected_count == 1);
            CHECK(dec.selected_ids[0] == 102u);
            CHECK(dec.individually_blocked_count == 1u);
            CHECK(dec.starving_total == 1u && dec.eligible_starving_total == 0u);

            // Once A becomes individually feasible (ctx=80 <= 100), aged A MUST be prioritized first!
            reqs[ord == 0 ? 0 : 1].context_tokens = 80;
            const auto dec2 = sched.decide(reqs);
            CHECK(dec2.status == BigRabbitStatus::Ok);
            CHECK(dec2.individually_blocked_count == 0u);
            CHECK(dec2.eligible_starving_total == 1u);
            CHECK(dec2.starving_admitted == 1u);
            CHECK(dec2.selected_ids[0] == 101u); // A prioritized immediately!
        }

        // Collective cap packing: A(60, age=9) + B(60, age=8) + C(30, age=0) under cap_kv=100!
        // A+B=120 > 100, yet A+C=90 <= 100 -> w=2 MUST succeed packing {A, C}!
        {
            MoeBigRabbitScheduler sched(cfg);
            BigRabbitRequest rA = A; rA.context_tokens = 60; rA.wait_steps = 9; rA.request_id = 201;
            BigRabbitRequest rB = A; rB.context_tokens = 60; rB.wait_steps = 8; rB.request_id = 202;
            BigRabbitRequest rC = B; rC.context_tokens = 30; rC.wait_steps = 0; rC.request_id = 203;
            const std::vector<BigRabbitRequest> reqs = {rA, rB, rC};
            const auto dec = sched.decide(reqs);
            CHECK(dec.status == BigRabbitStatus::Ok);
            bool saw_w2_feasible = false;
            for (size_t ci = 0; ci < dec.candidate_eval_count; ++ci) {
                if (dec.candidate_evals[ci].width == 2 && dec.candidate_evals[ci].feasible) {
                    saw_w2_feasible = true;
                    CHECK(dec.candidate_evals[ci].active_kv_tokens == 90u);
                }
            }
            CHECK(saw_w2_feasible);
            CHECK(dec.chosen_width == 2);
            CHECK(dec.selected_ids[0] == 201u && dec.selected_ids[1] == 203u);
        }

        // All-blocked no-go -> NoFeasibleCandidate!
        {
            MoeBigRabbitScheduler sched(cfg);
            BigRabbitRequest rD = A; rD.request_id = 103; rD.context_tokens = 150;
            const std::vector<BigRabbitRequest> all_bad = {A, rD};
            const auto dec = sched.decide(all_bad);
            CHECK(dec.status == BigRabbitStatus::NoFeasibleCandidate);
            CHECK(dec.individually_blocked_count == 2u);
        }
    }

    // ---- (b) Mixed known-bitmap + unknown-estimate coverage ----
    {
        BigRabbitConfig cfg = make_dsv41_offload_config();
        cfg.hard_max_width = 2;
        cfg.candidate_widths = {1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        cfg.candidate_count = 2;
        cfg.model.fallback_pairwise_overlap = 0.25;
        cfg.affinity_pack_non_starving = true;

        // R0: 40-bit bitmap [0..39]
        BigRabbitRequest r0{};
        r0.request_id = 301;
        r0.context_tokens = 4096;
        r0.arrival_step = 0;
        for (uint32_t e = 0; e < 40; ++e) r0.expert_bitmap.set(e);

        // R1: EMPTY bitmap, estimated_unique_experts=100 (conservative marginal = 75, NEVER 0!)
        BigRabbitRequest r1{};
        r1.request_id = 302;
        r1.context_tokens = 4096;
        r1.arrival_step = 1;
        r1.estimated_unique_experts = 100;

        // R2: 40-bit bitmap [0..29] U [40..49] -> shares 30 bits with R0, only 10 marginal experts!
        BigRabbitRequest r2{};
        r2.request_id = 303;
        r2.context_tokens = 4096;
        r2.arrival_step = 2;
        for (uint32_t e = 0; e < 30; ++e) r2.expert_bitmap.set(e);
        for (uint32_t e = 40; e < 50; ++e) r2.expert_bitmap.set(e);

        // Affinity packing at w=2 MUST prefer R2 (10 marginal) over R1 (75 conservative marginal)!
        {
            MoeBigRabbitScheduler sched(cfg);
            const std::vector<BigRabbitRequest> reqs = {r0, r1, r2};
            const auto dec = sched.decide(reqs);
            CHECK(dec.status == BigRabbitStatus::Ok && dec.chosen_width == 2);
            CHECK(dec.selected_ids[0] == 301u && dec.selected_ids[1] == 303u);
            CHECK(dec.union_experts == 50u);
            CHECK(!dec.mixed_expert_coverage);
        }

        // Mixed selected {R0 (40 bits), R1 (empty bitmap, est=100)} -> union = 40 + 75 = 115, mixed=true!
        {
            MoeBigRabbitScheduler sched(cfg);
            const std::vector<BigRabbitRequest> mixed = {r0, r1};
            const auto dec = sched.decide(mixed);
            CHECK(dec.status == BigRabbitStatus::Ok);
            bool checked_w2 = false;
            for (size_t ci = 0; ci < dec.candidate_eval_count; ++ci) {
                if (dec.candidate_evals[ci].width == 2) {
                    checked_w2 = true;
                    CHECK(dec.candidate_evals[ci].union_experts == 115u);
                    CHECK(dec.candidate_evals[ci].mixed_expert_coverage);
                }
            }
            CHECK(checked_w2);
        }

        // Unselected bitmap request alongside 2 selected empty-bitmap starving requests -> pure fallback!
        {
            MoeBigRabbitScheduler sched(cfg);
            BigRabbitRequest e1 = r1; e1.request_id = 311; e1.wait_steps = 10; e1.estimated_unique_experts = 60;
            BigRabbitRequest e2 = r1; e2.request_id = 312; e2.wait_steps = 9;  e2.estimated_unique_experts = 40;
            const std::vector<BigRabbitRequest> reqs = {r0, e1, e2};
            const auto dec = sched.decide(reqs);
            CHECK(dec.status == BigRabbitStatus::Ok);
            bool checked_w2 = false;
            for (size_t ci = 0; ci < dec.candidate_eval_count; ++ci) {
                if (dec.candidate_evals[ci].width == 2) {
                    checked_w2 = true;
                    // 60 + 40*(1 - 0.25) = 90 experts!
                    CHECK(dec.candidate_evals[ci].union_experts == 90u);
                    CHECK(!dec.candidate_evals[ci].mixed_expert_coverage);
                }
            }
            CHECK(checked_w2);
        }
    }

    // ---- (c) Non-power-of-two min_fair_width=3 & fairness-before-hysteresis mid-dwell ----
    {
        BigRabbitConfig cfg = make_dsv41_offload_config();
        cfg.candidate_widths = {1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        cfg.candidate_count = 3;
        cfg.hard_max_width = 4;
        cfg.max_batch_tokens = 3; // Clamps width=4 infeasible, making non-power-of-two width=3 max feasible!
        cfg.min_fair_width = 4;   // Fairness floor clamps to largest feasible width=3!
        cfg.age_starvation_threshold = 5;
        cfg.min_dwell_steps = 10;         // Huge dwell window!
        cfg.grow_hysteresis_rel = 0.90;   // Huge hysteresis!
        cfg.stability_confirm_steps = 5;
        // Make width=1 win throughput initially (heavy miss penalty at wider widths with disjoint experts).
        cfg.model.vram_pool_bytes = 900ull * 1024ull * 1024ull;
        cfg.model.reserved_overhead_bytes = 100ull * 1024ull * 1024ull;
        cfg.model.bytes_per_expert_slot = 10ull * 1024ull * 1024ull; // ~75 resident experts
        cfg.model.expert_miss_transfer_ms = 2.0;

        MoeBigRabbitScheduler sched(cfg);

        // 4 disjoint requests, initially NOT starving -> throughput picks width=1!
        std::vector<BigRabbitRequest> reqs(4);
        for (uint32_t i = 0; i < 4; ++i) {
            reqs[i].request_id = 400 + i;
            reqs[i].context_tokens = 2048;
            reqs[i].arrival_step = i;
            reqs[i].wait_steps = 0;
            reqs[i].expert_bitmap = make_expert_bitmap(i, 8, 32, 32, 4000 + i);
        }
        const auto init = sched.decide(reqs);
        CHECK(init.status == BigRabbitStatus::Ok);
        CHECK(init.chosen_width == 1);
        CHECK(init.action == BigRabbitResizeAction::InitialSelect);

        // On the VERY NEXT STEP (mid-dwell: steps_since_last_resize=0 < min_dwell_steps=10!),
        // all 4 requests become aged/starving -> fairness floor MUST override dwell & hysteresis
        // AND synthesize non-power-of-two width=3 (clamped by max_batch_tokens=3)!
        for (auto& r : reqs) r.wait_steps = 8;
        const auto fair = sched.decide(reqs);
        CHECK(fair.status == BigRabbitStatus::Ok);
        CHECK(fair.chosen_width == 3);
        CHECK(fair.selected_count == 3);
        CHECK(fair.starving_admitted == 3);
        CHECK(fair.action == BigRabbitResizeAction::FairnessFloorOverride);
    }
}

} // namespace

int main() {
    test_default_off_env_and_resident_noop();
    test_trace_replay_code_swarm_arrivals_beats_fixed_max_width();
    test_trace_replay_context_growth_8k_to_128k();
    test_starvation_and_fairness_age_floor();
    test_hysteresis_anti_thrash_and_deterministic_tiebreak();
    test_malformed_inputs_config_rollback_and_fallback_overlap();
    test_multithread_tsan_concurrency();
    test_wave_az_blocked_aged_mixed_bitmap_and_fairness_edges();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("MOE_BIGRABBIT_SCHEDULER_583_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
