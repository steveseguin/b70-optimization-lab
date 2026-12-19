// test_dsv41_w23j_offload_probation_530_cpu.cpp — Wave-23J Track A gate for DeepSeek-V4.1-Flash-1214 offload.
//
// 1. Issue #530: plan_dsv41_offload (W22U-TIER region, compiled verbatim from deepseek41_graph.hpp) reserves the
//    pools' Tier-2 bounce buffers only for ranks that still have demand after Tier 0 and probation (exact_needed
//    given). Synthetic 4-rank split, 3 ranks fully resident and 1 rank with 2 GiB post-probation demand
//    (128 x 16 MiB experts, gate / up / down 4 / 4 / 8 MiB), 32 GiB host with 17 GiB available (1 GiB auto cap):
//    64.046875 MiB reserve, 959.953125 MiB Tier 1 (59 experts in RAM, 69 on SSD) against the pre-#530 all-ranks
//    256.1875 MiB (47 / 81), still the behaviour without exact_needed. Plus the zero-reserve all-fit path, explicit
//    --moe-host-gb caps, all ranks spilling (unchanged), and the overflow guards.
// 2. dsv41_probation_per_layer (W22V-OFFLOAD region): warm (.xeh loaded) 1 or 0 slots per block, cold up to 16
//    within half the budget, explicit 0..16 unchanged, swept against a 128-bit reference including overflow edges.
// 3. DecayedLfuTracker: default promote threshold 1 (instant promotion), LRU eviction through the graph's
//    split_dsv41_offload_hits / pick_dsv41_promotion, B70_MOE_DEC_PROMOTE override and the explicit constructor arg.
//
// Host-only (-DB70_SHARED_HOST_ONLY), g++ -O2 and ASan/UBSan, driven by test_dsv41_w23j_offload_probation_530_cpu.py,
// which also passes the graph's kOffloadStageSlots (W23J_OFFLOAD_STAGE_SLOTS) and pins the worst-framed bounce
// formula this file repeats. No model files, no GPU, no device runtime, no pinned host memory.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"
#include "../include/runtime/dsv41_expert_tier.hpp"
#include "../src/models/deepseek41_dspark.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace b70::dsv41_graph_detail {
#include "w22u_tier.inc"
#include "w22v_offload.inc"
}  // namespace b70::dsv41_graph_detail

#ifndef W23J_OFFLOAD_STAGE_SLOTS
#error "test_dsv41_w23j_offload_probation_530_cpu.py passes -DW23J_OFFLOAD_STAGE_SLOTS from deepseek41_graph.hpp"
#endif

namespace {
namespace ep = b70::dsv41_ep;
namespace gd = b70::dsv41_graph_detail;
namespace tier = b70::dsv41_tier;

constexpr uint64_t kMiB = uint64_t{1} << 20, kGiB = uint64_t{1} << 30;
constexpr int kLayers = 40;                         // == deepseek41_graph.hpp
constexpr int kStage = W23J_OFFLOAD_STAGE_SLOTS;    // DeepSeek41Graph::kOffloadStageSlots
static_assert(kStage == 8, "Wave-23J: 8 experts per staging bank");
constexpr size_t kNoSlot = tier::DecayedLfuTracker::no_slot;

int g_fail = 0;
long g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

template <class E = std::exception, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// ---- 1. Issue #530 -------------------------------------------------------------------------------------------------
// The per-worker bounce bound DeepSeek41Graph::plan_offload passes as worker_bounce_bytes: max(sum of the three
// worst-case 4 KiB O_DIRECT frames, 2 x the largest frame). worst_framed is the graph's lambda (the .py pins it).
uint64_t worst_framed(size_t b) {
    if (!b) return 0;
    const uint64_t a = uint64_t(tier::kDirectAlign);
    return ((uint64_t(b) + 2 * a - 2) / a) * a;
}
uint64_t graph_worker_bounce(size_t g, size_t u, size_t d) {
    const uint64_t sum = worst_framed(g) + worst_framed(u) + worst_framed(d);
    const uint64_t mx = std::max({worst_framed(g), worst_framed(u), worst_framed(d)});
    return std::max(sum, 2 * mx);
}

constexpr size_t kGate = 4 * kMiB, kUp = 4 * kMiB, kDown = 8 * kMiB, kExpert = kGate + kUp + kDown;
constexpr size_t kSubOut = size_t(512) * 6 * 5120 * 4;   // max_chunk 512 x top-6 x 5120 FP32 rows (256-aligned)

uint64_t round256(uint64_t v) { return (v + 255) / 256 * 256; }
uint64_t stage_bank(int slots) { return uint64_t(slots) * (round256(kGate) + round256(kUp) + round256(kDown)); }

struct Rank {
    uint64_t free = 0, non_expert = 0, stage = 0;
    std::vector<tier::ExpertDesc> descs;   // metadata only: never opened
    uint64_t full() const {
        uint64_t n = 0;
        for (const auto& e : descs) n += e.bytes();
        return n;
    }
};

// n_local 16 MiB experts per block, 32-byte aligned (not page aligned) offsets, a Zipf-like .xeh score so Tier 0 is
// ordered as a warm run orders it.
Rank make_rank(int n_local, uint64_t vram_expert_budget, uint64_t non_expert, int stage_slots = kStage) {
    Rank r;
    r.non_expert = non_expert;
    const uint64_t bank = stage_bank(stage_slots);
    // Two banks plus the compact-output buffer (dsv41_offload_stage_banks gives 2 whenever they fit).
    r.stage = 2 * bank + kSubOut;
    r.free = non_expert + r.stage + vram_expert_budget;
    uint64_t off = 4096 + 32;
    for (int il = 0; il < kLayers; ++il)
        for (int le = 0; le < n_local; ++le) {
            const uint32_t raw = uint32_t(1'000'000 / (1 + (il * 7 + le * 13) % n_local));
            tier::ExpertDesc e{uint32_t(il), uint32_t(le), {0, off, kGate}, {0, off + kGate + 32, kUp},
                               {0, off + kGate + kUp + 64, kDown}, gd::dsv41_offload_hotness(raw, n_local, le)};
            off += kExpert + 96;
            r.descs.push_back(e);
        }
    return r;
}

struct Sim {
    gd::Dsv41OffloadBudget vram, budget;
    std::array<int, 8> prob_pl{};
    std::array<uint64_t, 8> prob_bytes{}, exact{};
    std::array<tier::TierPlan, 8> plans{};
    size_t tier1_experts = 0, tier2_experts = 0;
    uint64_t tier1_bytes = 0;
};

// Mirrors DeepSeek41Graph::plan_offload (Wave-23J) on metadata only. exact_mode false: the pre-#530 caller shape
// (probation_bytes, no exact_needed), which keeps the all-ranks reserve.
Sim simulate(const std::vector<Rank>& ranks, const tier::MemInfoSnapshot& mem, const char* host_gb, bool has_xeh,
             bool exact_mode, uint64_t wb, int prob_req = -1) {
    const int n = int(ranks.size());
    std::array<uint64_t, 8> fv{}, ne{}, fe{}, st{};
    for (int r = 0; r < n; ++r) {
        fv[size_t(r)] = ranks[size_t(r)].free;
        ne[size_t(r)] = ranks[size_t(r)].non_expert;
        fe[size_t(r)] = ranks[size_t(r)].full();
        st[size_t(r)] = ranks[size_t(r)].stage;
    }
    Sim s;
    s.vram = gd::plan_dsv41_offload(n, fv.data(), ne.data(), fe.data(), st.data(), kExpert, 0, mem, host_gb);
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        if (!s.vram.offloads[i]) continue;
        s.prob_pl[i] = gd::dsv41_probation_per_layer(prob_req, kLayers, kExpert, s.vram.vram_expert[i], has_xeh);
        s.prob_bytes[i] = uint64_t(kLayers) * uint64_t(s.prob_pl[i]) * kExpert;
        const auto dry = tier::plan_tiers(ranks[i].descs, size_t(s.vram.vram_expert[i]), 0,
                                          size_t(kLayers) * size_t(s.prob_pl[i]));
        s.exact[i] = dry.total_expert_bytes - dry.tier0_bytes;
    }
    s.budget = gd::plan_dsv41_offload(n, fv.data(), ne.data(), fe.data(), st.data(), kExpert, 0, mem, host_gb,
                                      s.prob_bytes.data(), exact_mode ? s.exact.data() : nullptr, wb);
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        CHECK(s.budget.offloads[i] == s.vram.offloads[i] && s.budget.vram_expert[i] == s.vram.vram_expert[i]);
        CHECK(s.budget.host[i] <= s.budget.needed[i]);
        if (!s.budget.offloads[i]) {
            CHECK(s.budget.needed[i] == 0 && s.budget.host[i] == 0);
            continue;
        }
        s.plans[i] = tier::plan_tiers(ranks[i].descs, size_t(s.budget.vram_expert[i]), size_t(s.budget.host[i]),
                                      size_t(kLayers) * size_t(s.prob_pl[i]));
        CHECK(s.plans[i].tier1_bytes <= s.budget.host[i]);
        s.tier2_experts += s.plans[i].tier2_experts;
        s.tier1_bytes += s.plans[i].tier1_bytes;
        for (const auto& p : s.plans[i].placement) s.tier1_experts += p.tier == tier::TierKind::Tier1HostRam;
    }
    return s;
}

// The bounce a real pool allocates: 4 workers x bounce_alloc_bytes, only on ranks with Tier-2 experts.
uint64_t pools_bounce(const Sim& s, int n, uint64_t wb) {
    uint64_t b = 0;
    for (int r = 0; r < n; ++r)
        if (s.budget.offloads[size_t(r)] && s.plans[size_t(r)].tier2_experts) b += 4 * wb;
    return b;
}

int test_530() {
    int cases = 0;
    const uint64_t wb = graph_worker_bounce(kGate, kUp, kDown);
    // The graph's worst-framed bound is the true maximum over every 4 KiB head offset.
    ++cases;
    for (const size_t len : {kGate, kDown, size_t(4096), size_t(5000), size_t(1)}) {
        uint64_t worst = 0;
        for (uint64_t head = 0; head < tier::kDirectAlign; ++head)
            worst = std::max<uint64_t>(worst, tier::framed_len(tier::WeightSlice{0, 7 * 4096 + head, len}));
        CHECK(worst == worst_framed(len));
    }
    CHECK(worst_framed(kGate) == 4'198'400 && worst_framed(kDown) == 8'392'704 && wb == 16'789'504);
    CHECK(std::max<uint64_t>(kExpert, wb) == wb);

    // Issue #530 split: 3 fully resident ranks, rank 3 keeps 18 GiB + 640 MiB of Tier-0 budget for 20 GiB of experts.
    const int n_local = 32;   // 40 x 32 x 16 MiB = 20 GiB per rank
    std::vector<Rank> ranks;
    for (int r = 0; r < 3; ++r) ranks.push_back(make_rank(n_local, 24 * kGiB, 6 * kGiB));
    ranks.push_back(make_rank(n_local, 18 * kGiB + 640 * kMiB, 6 * kGiB));
    for (const auto& r : ranks) CHECK(r.full() == 20 * kGiB);
    const tier::MemInfoSnapshot mem{32 * kGiB, 17 * kGiB};
    const uint64_t auto_cap = tier::plan_tier1_host_bytes(UINT64_MAX, mem, "auto");
    CHECK(auto_cap == 1 * kGiB);
    {
        ++cases;
        const Sim fixed = simulate(ranks, mem, "auto", true, true, wb);
        const Sim legacy = simulate(ranks, mem, "auto", true, false, wb);
        for (const Sim* s : {&fixed, &legacy}) {
            CHECK(s->budget.active && !s->budget.offloads[0] && !s->budget.offloads[1] && !s->budget.offloads[2]);
            CHECK(s->budget.offloads[3] && s->prob_pl[3] == 1 && s->prob_bytes[3] == 640 * kMiB);
            CHECK(s->budget.needed[3] == 2 * kGiB && s->exact[3] == 2 * kGiB);
            CHECK(s->plans[3].tier0_bytes == 18 * kGiB && s->budget.host[3] == s->budget.host_total);
        }
        // Wave-23J: one rank with demand -> 4 x 16,789,504 = 67,158,016 B (64.046875 MiB).
        CHECK(fixed.budget.bounce_reserve == 67'158'016 && fixed.budget.bounce_reserve == 4 * wb);
        CHECK(double(fixed.budget.bounce_reserve) / double(kMiB) == 64.046875);
        CHECK(fixed.budget.host_total == 1'006'583'808 && double(fixed.budget.host_total) / double(kMiB) == 959.953125);
        CHECK(fixed.budget.host_total + fixed.budget.bounce_reserve == auto_cap);
        CHECK(fixed.tier1_experts == 59 && fixed.tier2_experts == 69 && fixed.tier1_bytes == 59 * kExpert);
        CHECK(fixed.tier1_bytes + pools_bounce(fixed, 4, wb) <= auto_cap);
        CHECK(pools_bounce(fixed, 4, wb) == fixed.budget.bounce_reserve);
        // Legacy (no exact_needed): every rank reserves -> 268,632,064 B (256.1875 MiB), 47 in RAM, 81 on SSD.
        CHECK(legacy.budget.bounce_reserve == 268'632'064 && legacy.budget.bounce_reserve == 16 * wb);
        CHECK(double(legacy.budget.bounce_reserve) / double(kMiB) == 256.1875);
        CHECK(legacy.budget.host_total == 805'109'760);
        CHECK(legacy.tier1_experts == 47 && legacy.tier2_experts == 81);
        CHECK(fixed.tier1_experts == legacy.tier1_experts + 12);
        std::printf("#530 4 ranks (1 with 2 GiB demand), 1 GiB auto cap: bounce %.6f MiB tier1 %.6f MiB -> %zu RAM / "
                    "%zu SSD | pre-#530 bounce %.4f MiB -> %zu RAM / %zu SSD\n",
                    double(fixed.budget.bounce_reserve) / double(kMiB), double(fixed.budget.host_total) / double(kMiB),
                    fixed.tier1_experts, fixed.tier2_experts, double(legacy.budget.bounce_reserve) / double(kMiB),
                    legacy.tier1_experts, legacy.tier2_experts);
        // The same budget through B70_MOE_HOST_GB (host_gb nullptr): unset -> auto, "auto" -> auto.
        ::unsetenv("B70_MOE_HOST_GB");
        const Sim env_unset = simulate(ranks, mem, nullptr, true, true, wb);
        ::setenv("B70_MOE_HOST_GB", "auto", 1);
        const Sim env_auto = simulate(ranks, mem, nullptr, true, true, wb);
        ::unsetenv("B70_MOE_HOST_GB");
        cases += 2;
        for (const Sim* s : {&env_unset, &env_auto})
            CHECK(s->budget.bounce_reserve == fixed.budget.bounce_reserve &&
                  s->budget.host_total == fixed.budget.host_total && s->tier2_experts == 69);
    }
    {
        // Compact staging (Wave-23J, kStage = 8): the same free VRAM with the pre-23J 16-slot banks leaves 256 MiB
        // (16 experts) less Tier 0 on rank 3.
        ++cases;
        const Rank r8 = ranks[3];
        Rank r16 = make_rank(n_local, 18 * kGiB + 640 * kMiB, 6 * kGiB, 16);
        CHECK(r16.stage - r8.stage == 2 * (stage_bank(16) - stage_bank(8)) && stage_bank(16) == 2 * stage_bank(8));
        r16.free = r8.free;   // same card: the bigger banks eat Tier 0
        const Sim a = simulate({r8}, mem, "auto", true, true, wb);
        const Sim b = simulate({r16}, mem, "auto", true, true, wb);
        CHECK(a.budget.vram_expert[0] - b.budget.vram_expert[0] == 256 * kMiB);
        CHECK(a.plans[0].tier0_bytes - b.plans[0].tier0_bytes == 256 * kMiB);
        CHECK(b.budget.needed[0] == a.budget.needed[0] + 256 * kMiB);
    }
    {
        // Zero-reserve all-fit path: 24 GiB of auto host RAM covers the 2 GiB -> 0 bounce, 0 Tier 2. The legacy
        // caller shape keeps its all-ranks reserve (unchanged).
        ++cases;
        const tier::MemInfoSnapshot big{64 * kGiB, 40 * kGiB};
        const Sim fixed = simulate(ranks, big, "auto", true, true, wb);
        const Sim legacy = simulate(ranks, big, "auto", true, false, wb);
        CHECK(fixed.budget.bounce_reserve == 0 && fixed.budget.host_total == 2 * kGiB);
        CHECK(fixed.tier1_experts == 128 && fixed.tier2_experts == 0 && pools_bounce(fixed, 4, wb) == 0);
        // Zero-reserve all-fit returns early even with huge synthetic worker_bounce.
        std::array<uint64_t, 4> fv_all{64 * kGiB, 64 * kGiB, 64 * kGiB, 10 * kGiB},
            ne_all{2 * kGiB, 2 * kGiB, 2 * kGiB, 2 * kGiB}, fe_all{20 * kGiB, 20 * kGiB, 20 * kGiB, 20 * kGiB},
            st_all{kGiB, kGiB, kGiB, kGiB}, ex_all{0, 0, 0, 2 * kGiB};
        const auto big_wb = gd::plan_dsv41_offload(4, fv_all.data(), ne_all.data(), fe_all.data(), st_all.data(),
                                                   kExpert, 0, big, "auto", nullptr, ex_all.data(), uint64_t{1} << 62);
        CHECK(big_wb.bounce_reserve == 0 && big_wb.host_total == 2 * kGiB);
        CHECK(legacy.budget.bounce_reserve == 16 * wb && legacy.budget.host_total == 2 * kGiB - 16 * wb);
        CHECK(legacy.tier2_experts > 0);
    }
    {
        // Explicit --moe-host-gb: no bounce reserve, the cap is the cap, with or without exact_needed.
        for (const char* gb : {"0", "1", "1.5", "4"}) {
            ++cases;
            const Sim s = simulate(ranks, mem, gb, true, true, wb);
            const Sim l = simulate(ranks, mem, gb, true, false, wb);
            const uint64_t cap = uint64_t(std::strtod(gb, nullptr) * double(kGiB));
            CHECK(s.budget.bounce_reserve == 0 && l.budget.bounce_reserve == 0);
            CHECK(s.budget.host_total == std::min<uint64_t>(cap, 2 * kGiB) && l.budget.host_total == s.budget.host_total);
            CHECK(s.tier1_experts == std::min<uint64_t>(cap, 2 * kGiB) / kExpert && s.tier1_experts + s.tier2_experts == 128);
        }
        ::setenv("B70_MOE_HOST_GB", "1", 1);
        const Sim e = simulate(ranks, mem, nullptr, true, true, wb);
        ::unsetenv("B70_MOE_HOST_GB");
        ++cases;
        CHECK(e.budget.bounce_reserve == 0 && e.budget.host_total == kGiB && e.tier1_experts == 64);
        CHECK(throws<std::invalid_argument>([&] { (void)simulate(ranks, mem, "-1", true, true, wb); }));
        CHECK(throws<std::invalid_argument>([&] { (void)simulate(ranks, mem, "x", true, true, wb); }));
    }
    {
        // All ranks spill: the reserve and the budget are exactly the pre-#530 ones. Two of four: half the reserve.
        ++cases;
        std::vector<Rank> all(4, ranks[3]);
        const Sim fixed = simulate(all, mem, "auto", true, true, wb);
        const Sim legacy = simulate(all, mem, "auto", true, false, wb);
        CHECK(fixed.budget.bounce_reserve == 16 * wb && fixed.budget.bounce_reserve == legacy.budget.bounce_reserve);
        CHECK(fixed.budget.host_total == legacy.budget.host_total && fixed.budget.host_total == kGiB - 16 * wb);
        for (size_t i = 0; i < 4; ++i) CHECK(fixed.budget.host[i] == legacy.budget.host[i]);
        CHECK(fixed.tier1_bytes + pools_bounce(fixed, 4, wb) <= auto_cap);
        ++cases;
        std::vector<Rank> two{ranks[0], ranks[3], ranks[1], ranks[3]};
        const Sim half = simulate(two, mem, "auto", true, true, wb);
        CHECK(half.budget.bounce_reserve == 8 * wb && half.budget.host_total == kGiB - 8 * wb);
        CHECK(half.tier1_bytes + pools_bounce(half, 4, wb) <= auto_cap);
    }
    {
        // An offloading rank whose exact remainder is 0 builds no Tier-2 readers and reserves nothing; one with a
        // remainder reserves 4 x max(max_single, worker_bounce).
        ++cases;
        std::array<uint64_t, 3> fv{10 * kGiB, 10 * kGiB, 10 * kGiB}, ne{2 * kGiB, 2 * kGiB, 2 * kGiB},
            fe{20 * kGiB, 20 * kGiB, 20 * kGiB}, st{kGiB, kGiB, kGiB}, ex{0, 3 * kGiB, 0};
        const auto b = gd::plan_dsv41_offload(3, fv.data(), ne.data(), fe.data(), st.data(), kExpert, 0, mem, "auto",
                                              nullptr, ex.data(), wb);
        CHECK(b.offloads[0] && b.offloads[1] && b.offloads[2] && b.needed[0] == 0 && b.needed[2] == 0);
        CHECK(b.bounce_reserve == 4 * wb && b.host_total == kGiB - 4 * wb && b.host[1] == b.host_total);
        const auto l = gd::plan_dsv41_offload(3, fv.data(), ne.data(), fe.data(), st.data(), kExpert, 0, mem, "auto");
        CHECK(l.bounce_reserve == 3 * 4 * kExpert);   // legacy defaults: all ranks, max_single per worker
        // worker_bounce below max_single: the reserve uses max_single.
        const auto m = gd::plan_dsv41_offload(3, fv.data(), ne.data(), fe.data(), st.data(), kExpert, 0, mem, "auto",
                                              nullptr, ex.data(), 4096);
        CHECK(m.bounce_reserve == 4 * kExpert);
        // Nothing offloads: no plan at all.
        std::array<uint64_t, 3> big{64 * kGiB, 64 * kGiB, 64 * kGiB};
        const auto f = gd::plan_dsv41_offload(3, big.data(), ne.data(), fe.data(), st.data(), kExpert, 0, mem, "auto",
                                              nullptr, ex.data(), wb);
        CHECK(!f.active && f.bounce_reserve == 0 && f.host_total == 0);
    }
    {
        // Overflow guards. One demand rank: 4 x 2^62 overflows, 4 x (2^62 - 1) does not (the reserve then eats the
        // whole cap). Four ranks with one demand: 4 x 2^60 fits where the all-ranks 16 x 2^60 overflows.
        ++cases;
        std::array<uint64_t, 4> fv{}, ne{}, fe{}, st{}, ex{};
        for (size_t r = 0; r < 4; ++r) {
            fv[r] = 64 * kGiB; ne[r] = 2 * kGiB; fe[r] = 20 * kGiB; st[r] = kGiB;
        }
        fv[3] = 10 * kGiB;
        ex[3] = 3 * kGiB;
        const auto plan = [&](uint64_t w, bool exact) {
            return gd::plan_dsv41_offload(4, fv.data(), ne.data(), fe.data(), st.data(), kExpert, 0, mem, "auto",
                                          nullptr, exact ? ex.data() : nullptr, w);
        };
        CHECK(throws<std::overflow_error>([&] { (void)plan(uint64_t{1} << 62, true); }));
        CHECK(!throws([&] { (void)plan((uint64_t{1} << 62) - 1, true); }));
        const auto edge = plan((uint64_t{1} << 62) - 1, true);
        CHECK(edge.bounce_reserve == UINT64_MAX - 3 && edge.host_total == 0);
        CHECK(!throws([&] { (void)plan(uint64_t{1} << 60, true); }));
        CHECK(plan(uint64_t{1} << 60, true).bounce_reserve == uint64_t{1} << 62);
        CHECK(throws<std::overflow_error>([&] { (void)plan(uint64_t{1} << 60, false); }));
        CHECK(throws<std::overflow_error>([&] { (void)plan(UINT64_MAX, true); }));
        // Total demand overflow (2 x (2^63 + 1)).
        std::array<uint64_t, 2> f2{2 * kGiB, 2 * kGiB}, n2{kGiB, kGiB}, e2{(uint64_t{1} << 63) + 1, (uint64_t{1} << 63) + 1},
            s2{0, 0}, x2{(uint64_t{1} << 63) + 1, (uint64_t{1} << 63) + 1};
        CHECK(throws<std::overflow_error>([&] {
            (void)gd::plan_dsv41_offload(2, f2.data(), n2.data(), e2.data(), s2.data(), kExpert, 0, mem, "auto",
                                          nullptr, x2.data(), wb);
        }));
        CHECK(throws<std::invalid_argument>([&] {
            (void)gd::plan_dsv41_offload(0, f2.data(), n2.data(), e2.data(), s2.data(), kExpert, 0, mem, "auto");
        }));
        std::array<uint64_t, 9> f9{}, n9{}, e9{}, s9{};
        CHECK(throws<std::invalid_argument>([&] {
            (void)gd::plan_dsv41_offload(9, f9.data(), n9.data(), e9.data(), s9.data(), kExpert, 0, mem, "auto");
        }));
    }
    return cases;
}

// ---- 2. dsv41_probation_per_layer: warm / cold / explicit against a 128-bit reference ----------------------------
using u128 = unsigned __int128;

int ref_probation(int req, int layers, uint64_t ms, uint64_t budget, bool xeh) {
    if (layers <= 0 || !ms) return 0;
    const auto fits = [&](int n, uint64_t cap) { return u128(uint64_t(layers)) * u128(uint64_t(n)) * u128(ms) <= cap; };
    if (req >= 0) {
        int n = std::min(req, 64);   // Wave-23K: explicit 0..64
        while (n > 0 && !fits(n, budget)) --n;
        return n;
    }
    if (xeh) return fits(1, budget / 12) ? 1 : 0;
    int best = 0;   // Wave-23K: cold takes up to 64 slots within 3/4 of the budget (128-bit closed form)
    const u128 one = u128(uint64_t(layers)) * u128(ms), cap = u128(budget / 4 * 3);
    best = int(std::min<u128>(u128(64), cap / one));
    return best;
}

uint64_t clamp64(u128 v) { return v > u128(UINT64_MAX) ? UINT64_MAX : uint64_t(v); }

int test_probation() {
    int cases = 0;
    const std::vector<int> layer_set{-3, 0, 1, 2, 3, 7, 40, 61, 1000, INT_MAX};
    const std::vector<uint64_t> single_set{0, 1, 2, 3, 4095, 4096, 9'461'760, 16 * kMiB, 26 * kMiB,
                                           (uint64_t{1} << 32) - 1, uint64_t{1} << 32, (uint64_t{1} << 40) + 3,
                                           UINT64_MAX / 41, UINT64_MAX / 40, UINT64_MAX / 16, UINT64_MAX / 2,
                                           UINT64_MAX - 1, UINT64_MAX};
    const std::vector<int> req_set{-7, -1, 0, 1, 2, 3, 4, 5, 8, 15, 16, 17, 40, 63, 64, 65, INT_MAX};
    long mismatches = 0;
    for (const int layers : layer_set)
        for (const uint64_t ms : single_set) {
            // Budgets at, just below and just above every k-slot boundary of the explicit (x1), cold (x4/3) and warm
            // (x12) rules, plus the extremes.
            std::vector<uint64_t> budgets{0, 1, 2, 11, 12, 13, 30 * kGiB, UINT64_MAX - 1, UINT64_MAX};
            const u128 one = u128(uint64_t(std::max(layers, 0))) * u128(ms);
            std::vector<int> ks;
            for (int k = 0; k <= 18; ++k) ks.push_back(k);
            for (int k = 30; k <= 36; ++k) ks.push_back(k);
            for (int k = 60; k <= 66; ++k) ks.push_back(k);
            for (const int k : ks)
                for (const uint64_t mult : {uint64_t{1}, uint64_t{2}, uint64_t{12}}) {
                    const u128 edge = one * u128(uint64_t(k)) * u128(mult);
                    const uint64_t e = clamp64(edge);
                    budgets.push_back(e);
                    if (e) budgets.push_back(e - 1);
                    if (e != UINT64_MAX) budgets.push_back(e + 1);
                    if (mult != 1) continue;
                    const uint64_t c = clamp64(one * u128(uint64_t(k)) * 4 / 3);   // cold: budget / 4 * 3 edge
                    for (const uint64_t d : {uint64_t{0}, uint64_t{1}, uint64_t{2}, uint64_t{3}, uint64_t{4}}) {
                        if (c <= UINT64_MAX - d) budgets.push_back(c + d);
                        if (c >= d) budgets.push_back(c - d);
                    }
                }
            for (const uint64_t budget : budgets)
                for (const bool xeh : {false, true})
                    for (const int req : req_set) {
                        ++cases;
                        const int got = gd::dsv41_probation_per_layer(req, layers, ms, budget, xeh);
                        const int want = ref_probation(req, layers, ms, budget, xeh);
                        if (got != want) {
                            if (++mismatches <= 8)
                                std::fprintf(stderr, "probation mismatch req=%d layers=%d ms=%llu budget=%llu xeh=%d: "
                                             "got %d want %d\n", req, layers, (unsigned long long)ms,
                                             (unsigned long long)budget, int(xeh), got, want);
                        }
                        CHECK(got == want);
                        CHECK(got >= 0 && got <= 64);
                        if (req < 0 && xeh) CHECK(got == 0 || got == 1);
                        if (got > 0)   // whatever the rule, the slots fit the budget (plan_tiers accepts them)
                            CHECK(u128(uint64_t(layers)) * u128(uint64_t(got)) * u128(ms) <= u128(budget));
                        if (req < 0 && !xeh && layers > 0 && ms && got < 64)   // cold: the largest that fits 3/4
                            CHECK(u128(uint64_t(layers)) * u128(uint64_t(got + 1)) * u128(ms) > u128(budget / 4 * 3));
                    }
            // The default argument is the cold rule.
            CHECK(gd::dsv41_probation_per_layer(-1, layers, ms, 30 * kGiB) ==
                  gd::dsv41_probation_per_layer(-1, layers, ms, 30 * kGiB, false));
        }
    // Hand values on the DeepSeek geometry (40 blocks, 16 MiB experts, 640 MiB per slot in every block).
    ++cases;
    const uint64_t per = uint64_t(kLayers) * kExpert;
    CHECK(gd::dsv41_probation_per_layer(-1, kLayers, kExpert, 30 * kGiB, true) == 1);
    CHECK(gd::dsv41_probation_per_layer(-1, kLayers, kExpert, 30 * kGiB, false) == 36);   // 22.5 GiB / 640 MiB
    CHECK(gd::dsv41_probation_per_layer(-1, kLayers, kExpert, 12 * per, true) == 1);
    CHECK(gd::dsv41_probation_per_layer(-1, kLayers, kExpert, 12 * per - 1, true) == 0);
    CHECK(gd::dsv41_probation_per_layer(-1, kLayers, kExpert, 20 * per, false) == 15);
    CHECK(gd::dsv41_probation_per_layer(-1, kLayers, kExpert, 20 * per - 1, false) == 14);
    CHECK(gd::dsv41_probation_per_layer(-1, kLayers, kExpert, 200 * per, false) == 64);
    CHECK(gd::dsv41_probation_per_layer(4, kLayers, kExpert, 30 * kGiB, true) == 4);
    CHECK(gd::dsv41_probation_per_layer(16, kLayers, kExpert, 5 * per, true) == 5);
    CHECK(gd::dsv41_probation_per_layer(48, kLayers, kExpert, 64 * per, false) == 48);
    CHECK(gd::dsv41_probation_per_layer(90, kLayers, kExpert, 100 * per, false) == 64);
    // Former wrap: 40 x 2^62 is 0 mod 2^64, so a 64-bit product said one 2^62-byte slot per block fits anything.
    CHECK(gd::dsv41_probation_per_layer(-1, 40, uint64_t{1} << 62, 12, true) == 0);
    CHECK(gd::dsv41_probation_per_layer(1, 40, uint64_t{1} << 62, 1, false) == 0);
    CHECK(gd::dsv41_probation_per_layer(16, 64, uint64_t{1} << 60, UINT64_MAX, false) == 0);
    CHECK(gd::dsv41_probation_per_layer(16, 1, uint64_t{1} << 59, UINT64_MAX, false) == 16);
    std::printf("probation sweep: %d cases, %ld mismatches vs the 128-bit reference\n", cases, mismatches);
    return cases;
}

// ---- 3. Instant probation promotion (B70_MOE_DEC_PROMOTE default 1) -------------------------------------------------
int test_lfu() {
    int cases = 0;
    using tier::TierKind;
    ::unsetenv("B70_MOE_DEC_PROMOTE");
    ++cases;
    CHECK(tier::dec_promote_threshold() == 1u);
    {
        // Tracker alone: the first hit makes any non-resident expert promotable; slots fill, then LRU evicts.
        tier::DecayedLfuTracker t(1, 16, 3);
        CHECK(!t.should_promote(0, 4, TierKind::Tier1HostRam));   // never seen
        for (uint32_t e : {4u, 5u, 6u}) {
            t.observe_hits(0, e);
            CHECK(t.should_promote(0, e, TierKind::Tier1HostRam) && t.should_promote(0, e, TierKind::Tier2Nvme));
            CHECK(!t.should_promote(0, e, TierKind::Tier0Vram));
            CHECK(t.assign_slot(0, e) == size_t(e - 4));
            CHECK(!t.should_promote(0, e, TierKind::Tier1HostRam));   // resident now
        }
        t.observe_hits(0, 4);   // refresh 4: 5 becomes the LRU
        t.observe_hits(0, 9);
        CHECK(t.should_promote(0, 9, TierKind::Tier2Nvme) && t.victim_slot() == 1);
        CHECK(t.assign_slot(0, 9) == 1 && t.slot_for(0, 5) == kNoSlot && t.slot_for(0, 4) == 0);
        t.decay_half();   // 9: 1 -> 0, 4: 2 -> 1
        CHECK(t.score(0, 9) == 0 && t.score(0, 4) == 1);
        t.observe_hits(0, 11);
        CHECK(t.should_promote(0, 11, TierKind::Tier1HostRam) && t.victim_slot() == 2);   // 6 is the LRU
        // The explicit constructor argument ignores the default: 4 hits are needed.
        tier::DecayedLfuTracker four(1, 16, 2, 4u);
        four.observe_hits(0, 3, 3);
        CHECK(!four.should_promote(0, 3, TierKind::Tier1HostRam));
        four.observe_hits(0, 3);
        CHECK(four.should_promote(0, 3, TierKind::Tier1HostRam));
    }
    {
        // Through the graph's split / promotion helpers, as run_offloaded_experts drives them for decode (M = 1,
        // top-6 hits): 32 local experts, 0..7 in Tier 0, 4 probation slots.
        ++cases;
        const int n_local = 32, n_tier0 = 8;
        std::vector<int16_t> t0(size_t(n_local), int16_t(-1));
        for (int le = 0; le < n_tier0; ++le) t0[size_t(le)] = int16_t(le);
        tier::DecayedLfuTracker lfu(1, uint32_t(n_local), 4);
        const auto call = [&](std::vector<int> experts, gd::Dsv41OffloadSplit& sp) {
            std::vector<ep::EpRankHit> hits;
            for (size_t k = 0; k < experts.size(); ++k) hits.push_back({0, int(k), experts[k], 1.0f / 6.0f});
            gd::split_dsv41_offload_hits(hits.data(), int(hits.size()), n_local, t0.data(), n_tier0, &lfu, sp);
            std::vector<size_t> promoted;
            std::vector<int> batch;
            std::vector<ep::EpRankHit> bh;
            std::vector<uint16_t> brows;
            for (size_t i = 0; i < sp.misses.size();) {
                i = gd::next_dsv41_offload_batch(hits.data(), sp.misses, i, kStage, batch, bh, brows);
                CHECK(int(batch.size()) <= kStage);
                for (const int le : batch) {
                    const size_t ps = gd::pick_dsv41_promotion(lfu, uint32_t(le), TierKind::Tier2Nvme,
                                                               sp.used_prob_mask);
                    if (ps == kNoSlot) continue;
                    CHECK(((sp.used_prob_mask >> ps) & 1u) == 0);
                    sp.used_prob_mask |= uint64_t{1} << ps;
                    promoted.push_back(ps);
                }
            }
            return promoted;
        };
        gd::Dsv41OffloadSplit sp;
        // Six first-time misses: the first staged hit of each promotes until the four slots are taken; the last two
        // would evict a slot filled in this call, so they wait.
        auto pr = call({8, 9, 10, 11, 12, 13}, sp);
        CHECK(pr == std::vector<size_t>({0, 1, 2, 3}) && sp.misses.size() == 6 && sp.prob_hits == 0);
        for (uint32_t e = 8; e < 12; ++e) CHECK(lfu.slot_for(0, e) == size_t(e - 8));
        CHECK(lfu.slot_for(0, 12) == kNoSlot && lfu.slot_for(0, 13) == kNoSlot);
        // Next token: 8 and 9 hit probation (refreshed), 0..2 hit Tier 0, 12 promotes into the LRU slot (10's).
        pr = call({8, 0, 9, 1, 12, 2}, sp);
        CHECK(sp.prob_hits == 2 && sp.t0.size() == 5 && sp.misses.size() == 1);
        CHECK(pr == std::vector<size_t>({2}) && lfu.slot_for(0, 12) == 2 && lfu.slot_for(0, 10) == kNoSlot);
        // Every slot read by this call: the miss 20 is not promoted, nothing is evicted under a reader.
        pr = call({8, 9, 12, 11, 20, 3}, sp);
        CHECK(pr.empty() && sp.prob_hits == 4 && lfu.slot_for(0, 20) == kNoSlot);
        // Tier-0 experts are never promoted.
        pr = call({0, 1, 2, 3, 4, 5}, sp);
        CHECK(pr.empty() && sp.misses.empty() && lfu.slot_for(0, 0) == kNoSlot);
    }
    {
        // B70_MOE_DEC_PROMOTE overrides the default for trackers built without an explicit threshold.
        ++cases;
        ::setenv("B70_MOE_DEC_PROMOTE", "4", 1);
        CHECK(tier::dec_promote_threshold() == 4u);
        tier::DecayedLfuTracker env4(1, 8, 1);
        env4.observe_hits(0, 2, 3);
        CHECK(!env4.should_promote(0, 2, TierKind::Tier1HostRam));
        env4.observe_hits(0, 2);
        CHECK(env4.should_promote(0, 2, TierKind::Tier1HostRam));
        tier::DecayedLfuTracker env4_explicit1(1, 8, 1, 1u);
        env4_explicit1.observe_hits(0, 2);
        CHECK(env4_explicit1.should_promote(0, 2, TierKind::Tier1HostRam));
        ::setenv("B70_MOE_DEC_PROMOTE", "1", 1);
        CHECK(tier::dec_promote_threshold() == 1u);
        ::setenv("B70_MOE_DEC_PROMOTE", "4294967295", 1);
        CHECK(tier::dec_promote_threshold() == UINT32_MAX);
        for (const char* bad : {"-1", "x", "", "4294967296", "1.5", " 1"}) {
            ::setenv("B70_MOE_DEC_PROMOTE", bad, 1);
            CHECK(throws<std::invalid_argument>([] { (void)tier::dec_promote_threshold(); }));
        }
        ::unsetenv("B70_MOE_DEC_PROMOTE");
        CHECK(tier::dec_promote_threshold() == 1u);
    }
    return cases;
}

template <class F>
int guarded(const char* name, F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL %s threw: %s\n", name, e.what());
        return 0;
    }
}

}  // namespace

int main() {
    const int planner = guarded("530", test_530);
    const int probation = guarded("probation", test_probation);
    const int lfu = guarded("lfu", test_lfu);
    std::printf("W23J_OFFLOAD_PROBATION_530_CPU planner_cases=%d probation_cases=%d lfu_cases=%d checks=%ld "
                "failures=%d\n", planner, probation, lfu, g_checks, g_fail);
    return g_fail ? 1 : 0;
}
