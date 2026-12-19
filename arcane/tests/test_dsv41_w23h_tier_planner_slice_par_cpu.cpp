// test_dsv41_w23h_tier_planner_slice_par_cpu.cpp — Wave-23H Track B gate for DeepSeek-V4.1-Flash-1214 offload.
//
// 1. Issue #525 Part 1: the exact post-probation Tier-1 host-RAM planner. plan_dsv41_offload (W22U-TIER region,
//    compiled verbatim from deepseek41_graph.hpp) with probation_bytes / exact_needed, driven through the same
//    sequence plan_offload() runs (budget pass, metadata-only descriptors, dsv41_probation_per_layer from the
//    W22V-OFFLOAD region, dry plan_tiers, final pass, per-rank plan_tiers as Dsv41TieredExpertPool builds it).
// 2. Dsv41TieredExpertPool::fetch_tier2_batch_slices on real O_DIRECT files: 3 slice items per expert taken by all
//    workers, two bounce slots per worker. The test's consume_slice only records the span; the bytes are copied
//    out in wait_slot, so any slot the pool reused (or left) before waiting shows up as a payload mismatch or a
//    protocol violation. Injected EIO in the reader, in consume_slice and in wait_slot.
//
// Host-only (-DB70_SHARED_HOST_ONLY), g++ -O2 and ASan/UBSan. No model files, no GPU, no device runtime.
// argv: directories for the real O_DIRECT test (the harness passes one under /tmp and one under /mnt/fast-ai/tmp).
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"
#include "../include/runtime/dsv41_expert_tier.hpp"
#include "../src/models/deepseek41_dspark.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace b70::dsv41_graph_detail {
#include "w22u_tier.inc"
#include "w22v_offload.inc"
}  // namespace b70::dsv41_graph_detail

namespace {
namespace gd = b70::dsv41_graph_detail;
namespace tier = b70::dsv41_tier;

constexpr uint64_t kGiB = uint64_t{1} << 30, kMiB = uint64_t{1} << 20;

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

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// ---- 1. Exact post-probation Tier-1 planner (#525) --------------------------------------------------------------
constexpr int kLayers = 40;

struct Rank {
    uint64_t free = 0, non_expert = 0, stage = 0;
    std::vector<tier::ExpertDesc> descs;  // metadata only: never opened
    uint64_t full() const {
        uint64_t n = 0;
        for (const auto& e : descs) n += e.bytes();
        return n;
    }
};

// n_local experts per block, sizes from size_of(il, le) MiB, hotness striped like dsv41_offload_hotness.
Rank make_rank(int n_local, const std::function<uint64_t(int, int)>& size_mib, uint64_t free, uint64_t non_expert,
               uint64_t stage) {
    Rank r{free, non_expert, stage, {}};
    uint64_t off = 0;
    for (int il = 0; il < kLayers; ++il)
        for (int le = 0; le < n_local; ++le) {
            const uint64_t b = size_mib(il, le) * kMiB, g = b / 4, u = b / 4, d = b - g - u;
            tier::ExpertDesc e{uint32_t(il), uint32_t(le), {0, off, g}, {0, off + g, u}, {0, off + g + u, d},
                               gd::dsv41_offload_hotness(0, n_local, le)};
            off += b;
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
    uint64_t needed_total = 0;
};

enum class Mode { Legacy, ProbationOnly, Exact };

// Mirrors DeepSeek41Graph::plan_offload (Wave-23H) on metadata only. has_xeh: a .xeh profile was loaded (Wave-23J
// auto probation: 1 slot per block warm, up to 16 within half the budget cold).
Sim simulate(const std::vector<Rank>& ranks, const tier::MemInfoSnapshot& mem, const char* host_gb, int prob_req,
             Mode mode, uint64_t tier0_cap = 0, bool has_xeh = false) {
    const int n = int(ranks.size());
    std::array<uint64_t, 8> fv{}, ne{}, fe{}, st{};
    uint64_t max_single = 0;
    for (int r = 0; r < n; ++r) {
        fv[size_t(r)] = ranks[size_t(r)].free;
        ne[size_t(r)] = ranks[size_t(r)].non_expert;
        fe[size_t(r)] = ranks[size_t(r)].full();
        st[size_t(r)] = ranks[size_t(r)].stage;
        for (const auto& e : ranks[size_t(r)].descs) max_single = std::max<uint64_t>(max_single, e.bytes());
    }
    Sim s;
    s.vram = gd::plan_dsv41_offload(n, fv.data(), ne.data(), fe.data(), st.data(), max_single, tier0_cap, mem, host_gb);
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        if (!s.vram.offloads[i]) continue;
        s.prob_pl[i] = gd::dsv41_probation_per_layer(prob_req, kLayers, max_single, s.vram.vram_expert[i], has_xeh);
    }
    const auto dry = [&](size_t i) {
        const auto d = tier::plan_tiers(ranks[i].descs, size_t(s.vram.vram_expert[i]), 0,
                                        size_t(kLayers) * size_t(s.prob_pl[i]));
        return uint64_t(d.total_expert_bytes - d.tier0_bytes);
    };
    // Wave-23K (#525): auto probation keeps a fully RAM-backed offload off NVMe (as plan_offload does).
    if (prob_req < 0 && mode == Mode::Exact) {
        std::array<bool, 8> offl{};
        std::array<int, 8> want{}, capped{};
        std::array<uint64_t, 8> base{};
        unsigned __int128 base_total = 0;
        for (int r = 0; r < n; ++r) {
            const size_t i = size_t(r);
            offl[i] = s.vram.offloads[i];
            want[i] = s.prob_pl[i];
            if (!offl[i]) continue;
            const auto d0 = tier::plan_tiers(ranks[i].descs, size_t(s.vram.vram_expert[i]), 0, 0);
            base[i] = d0.total_expert_bytes - d0.tier0_bytes;
            base_total += base[i];
        }
        const uint64_t host_cap = gd::dsv41_host_ram_cap_bytes(mem, host_gb ? host_gb : std::getenv("B70_MOE_HOST_GB"));
        gd::cap_dsv41_cold_probation_for_host_ram(n, offl.data(), kLayers, max_single, base.data(), want.data(), host_cap,
                                                  capped.data());
        for (int r = 0; r < n; ++r) s.prob_pl[size_t(r)] = capped[size_t(r)];
        if (static_cast<unsigned __int128>(host_cap) >= base_total) {
            std::array<uint64_t, 8> need{};
            unsigned __int128 sum = 0;
            for (int r = 0; r < n; ++r)
                if (offl[size_t(r)]) sum += need[size_t(r)] = dry(size_t(r));
            while (sum > host_cap) {
                int top = -1;
                for (int r = 0; r < n; ++r)
                    if (offl[size_t(r)] && s.prob_pl[size_t(r)] > 0 &&
                        (top < 0 || s.prob_pl[size_t(r)] > s.prob_pl[size_t(top)]))
                        top = r;
                if (top < 0) break;
                --s.prob_pl[size_t(top)];
                sum -= need[size_t(top)];
                sum += need[size_t(top)] = dry(size_t(top));
            }
        }
    }
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        if (!s.vram.offloads[i]) continue;
        s.prob_bytes[i] = uint64_t(kLayers) * uint64_t(s.prob_pl[i]) * max_single;
        s.exact[i] = dry(i);
    }
    s.budget = gd::plan_dsv41_offload(n, fv.data(), ne.data(), fe.data(), st.data(), max_single, tier0_cap, mem,
                                      host_gb, mode == Mode::Legacy ? nullptr : s.prob_bytes.data(),
                                      mode == Mode::Exact ? s.exact.data() : nullptr);
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        s.needed_total += s.budget.needed[i];
        if (!s.budget.offloads[i]) continue;
        s.plans[i] = tier::plan_tiers(ranks[i].descs, size_t(s.budget.vram_expert[i]), size_t(s.budget.host[i]),
                                      size_t(kLayers) * size_t(s.prob_pl[i]));
        s.tier2_experts += s.plans[i].tier2_experts;
        for (const auto& p : s.plans[i].placement) s.tier1_experts += p.tier == tier::TierKind::Tier1HostRam;
    }
    return s;
}

// Shared invariants of any plan: non-offloading ranks never ask for host RAM, the split never exceeds a need.
void check_common(const std::vector<Rank>& ranks, const Sim& s) {
    uint64_t host = 0;
    for (size_t i = 0; i < ranks.size(); ++i) {
        CHECK(s.budget.offloads[i] == s.vram.offloads[i]);
        CHECK(s.budget.vram_expert[i] == s.vram.vram_expert[i]);
        CHECK(s.budget.host[i] <= s.budget.needed[i]);
        CHECK(s.budget.needed[i] <= ranks[i].full());
        if (!s.budget.offloads[i]) {
            CHECK(s.budget.needed[i] == 0 && s.budget.host[i] == 0 && s.budget.vram_expert[i] == ranks[i].full());
        } else {
            CHECK(s.plans[i].tier0_bytes + s.plans[i].tier1_bytes <= ranks[i].full());
            CHECK(s.plans[i].tier1_bytes <= s.budget.host[i]);
        }
        host += s.budget.host[i];
    }
    CHECK(host == std::min(s.budget.host_total, s.needed_total));
}

int test_planner() {
    int cases = 0;
    const tier::MemInfoSnapshot big{256 * kGiB, 240 * kGiB};
    // #525: 4 ranks x 40 blocks x 64 experts x 16 MiB = 40 GiB of experts per rank, 30 GiB Tier-0 budget each.
    const auto uniform = [](int, int) { return uint64_t{16}; };
    std::vector<Rank> r4;
    for (int r = 0; r < 4; ++r) r4.push_back(make_rank(64, uniform, 33 * kGiB, 2 * kGiB, 1 * kGiB));
    for (const auto& r : r4) CHECK(r.full() == 40 * kGiB);
    {
        // 4 probation slots per block (40 * 4 * 16 MiB = 2.5 GiB = 30 GiB / 12; the pre-Wave-23J auto count, now
        // explicit). Legacy asks 40 GiB, Tier 0 leaves 50. Warm / cold auto sizing: the next block.
        const Sim legacy = simulate(r4, big, "64", 4, Mode::Legacy);
        const Sim exact = simulate(r4, big, "64", 4, Mode::Exact);
        const Sim prob = simulate(r4, big, "64", 4, Mode::ProbationOnly);
        cases += 3;
        for (const Sim* s : {&legacy, &exact, &prob}) check_common(r4, *s);
        for (size_t i = 0; i < 4; ++i) {
            CHECK(exact.prob_pl[i] == 4 && exact.prob_bytes[i] == 2560 * kMiB);
            CHECK(exact.budget.vram_expert[i] == 30 * kGiB);
            CHECK(legacy.budget.needed[i] == 10 * kGiB);
            CHECK(exact.budget.needed[i] == 12 * kGiB + 512 * kMiB);
            CHECK(prob.budget.needed[i] == exact.budget.needed[i]);  // uniform sizes: no packing slack
            CHECK(exact.plans[i].tier2_experts == 0 && exact.plans[i].tier0_bytes == 27 * kGiB + 512 * kMiB);
            CHECK(legacy.plans[i].tier2_experts == 160);
        }
        CHECK(legacy.needed_total == 40 * kGiB && exact.needed_total == 50 * kGiB);
        CHECK(legacy.budget.host_total == 40 * kGiB && exact.budget.host_total == 50 * kGiB);
        CHECK(legacy.tier2_experts == 640 && exact.tier2_experts == 0 && prob.tier2_experts == 0);
        CHECK(exact.tier1_experts == legacy.tier1_experts + 640 && exact.tier1_experts == 3200);
        std::printf("#525 64 GiB: legacy need %llu GiB tier2 %zu | exact need %llu GiB tier1 %zu tier2 %zu\n",
                    (unsigned long long)(legacy.needed_total / kGiB), legacy.tier2_experts,
                    (unsigned long long)(exact.needed_total / kGiB), exact.tier1_experts, exact.tier2_experts);
    }
    {
        // Auto probation on the same 30 GiB Tier-0 budgets. Warm (.xeh loaded): 1 slot per block (640 MiB),
        // 10.625 GiB exact need per rank, all of it in Tier 1. Cold (Wave-23K): up to 36 per block within 3/4 of the
        // budget, but the 64 GiB cap covers the 40 GiB no-probation offload, so #525's guard water-fills only the
        // 24 GiB spare: 38 slots -> 10 / 10 / 9 / 9 per block, 63.75 GiB exact need, 0 Tier 2 (Wave-23J spilled 16 GiB).
        const Sim warm = simulate(r4, big, "64", -1, Mode::Exact, 0, true);
        const Sim cold = simulate(r4, big, "64", -1, Mode::Exact, 0, false);
        const Sim dflt = simulate(r4, big, "64", -1, Mode::Exact);
        cases += 3;
        for (const Sim* s : {&warm, &cold, &dflt}) check_common(r4, *s);
        const int want_cold[4]{10, 10, 9, 9};
        for (size_t i = 0; i < 4; ++i) {
            CHECK(warm.prob_pl[i] == 1 && warm.prob_bytes[i] == 640 * kMiB);
            CHECK(warm.budget.needed[i] == 10 * kGiB + 640 * kMiB && warm.plans[i].tier2_experts == 0);
            CHECK(warm.plans[i].tier0_bytes == 30 * kGiB - 640 * kMiB);
            CHECK(gd::dsv41_probation_per_layer(-1, kLayers, 16 * kMiB, cold.vram.vram_expert[i], false) == 36);
            CHECK(cold.prob_pl[i] == want_cold[i] && cold.prob_bytes[i] == uint64_t(want_cold[i]) * 640 * kMiB);
            CHECK(cold.budget.needed[i] == 10 * kGiB + uint64_t(want_cold[i]) * 640 * kMiB);
            CHECK(cold.plans[i].tier0_bytes == 30 * kGiB - uint64_t(want_cold[i]) * 640 * kMiB);
            CHECK(cold.budget.host[i] == cold.budget.needed[i] && cold.plans[i].tier2_experts == 0);
            CHECK(dflt.prob_pl[i] == cold.prob_pl[i] && dflt.budget.needed[i] == cold.budget.needed[i]);
        }
        CHECK(warm.needed_total == 42 * kGiB + 512 * kMiB && warm.tier2_experts == 0);
        CHECK(cold.needed_total == 63 * kGiB + 768 * kMiB && cold.budget.host_total == cold.needed_total &&
              cold.tier2_experts == 0);
        // Warm vs cold: the warm run keeps 9 x 640 MiB more per rank in permanent Tier 0.
        CHECK(warm.plans[0].tier0_bytes - cold.plans[0].tier0_bytes == 9 * 640 * kMiB);
        std::printf("W23K auto probation 64 GiB: warm 1/block need %llu MiB tier2 %zu | cold %d/block need %llu MiB "
                    "tier2 %zu\n", (unsigned long long)(warm.needed_total / kMiB), warm.tier2_experts, cold.prob_pl[0],
                    (unsigned long long)(cold.needed_total / kMiB), cold.tier2_experts);
    }
    {
        // A 40 GiB cap still spills: 10 GiB per rank, 160 experts per rank stream from Tier 2.
        const Sim s = simulate(r4, big, "40", 4, Mode::Exact);
        ++cases;
        check_common(r4, s);
        CHECK(s.needed_total == 50 * kGiB && s.budget.host_total == 40 * kGiB);
        for (size_t i = 0; i < 4; ++i) CHECK(s.budget.host[i] == 10 * kGiB && s.plans[i].tier2_experts == 160);
        CHECK(s.tier2_experts == 640);
    }
    {
        // prob = 0: exact == legacy (10 GiB per rank), everything fits Tier 1. (warm / cold: same with explicit 0)
        const Sim legacy = simulate(r4, big, "64", 0, Mode::Legacy);
        const Sim exact = simulate(r4, big, "64", 0, Mode::Exact, 0, true);
        cases += 2;
        check_common(r4, exact);
        for (size_t i = 0; i < 4; ++i) {
            CHECK(exact.prob_pl[i] == 0 && exact.prob_bytes[i] == 0);
            CHECK(exact.budget.needed[i] == legacy.budget.needed[i] && exact.budget.needed[i] == 10 * kGiB);
            CHECK(exact.budget.host[i] == legacy.budget.host[i]);
        }
        CHECK(exact.tier2_experts == 0 && legacy.tier2_experts == 0 && exact.budget.host_total == 40 * kGiB);
    }
    {
        // 16 GiB host, auto: Tier 1 + the pools' bounce reserve stay within 2 GiB.
        const tier::MemInfoSnapshot small{16 * kGiB, 12 * kGiB};
        const Sim s = simulate(r4, small, "auto", 4, Mode::Exact);
        ++cases;
        check_common(r4, s);
        CHECK(s.budget.bounce_reserve == 4 * 4 * 16 * kMiB);
        CHECK(s.budget.host_total + s.budget.bounce_reserve <= 2 * kGiB);
        CHECK(s.budget.host_total == 2 * kGiB - s.budget.bounce_reserve);
        CHECK(s.needed_total == 50 * kGiB && s.tier2_experts > 0);
        const Sim n = simulate(r4, small, nullptr, 4, Mode::Exact);  // B70_MOE_HOST_GB scrubbed by the runner
        ++cases;
        CHECK(n.budget.host_total == s.budget.host_total);
    }
    {
        // Heterogeneous sizes (16 / 24 MiB, hot order interleaved) and a budget that is not a size multiple:
        // Tier 0 leaves packing slack, which only the dry run sees.
        const auto mixed = [](int il, int le) { return uint64_t((il * 64 + le) % 3 == 0 ? 24 : 16); };
        std::vector<Rank> rh;
        rh.push_back(make_rank(64, mixed, 33 * kGiB + 7 * kMiB, 2 * kGiB, 1 * kGiB));
        rh.push_back(make_rank(64, mixed, 31 * kGiB + 13 * kMiB, 2 * kGiB, 1 * kGiB));
        const Sim exact = simulate(rh, big, "1000", 2, Mode::Exact);
        const Sim prob = simulate(rh, big, "1000", 2, Mode::ProbationOnly);
        cases += 2;
        check_common(rh, exact);
        check_common(rh, prob);
        for (size_t i = 0; i < 2; ++i) {
            const uint64_t perm = exact.budget.vram_expert[i] - exact.prob_bytes[i];
            CHECK(exact.prob_pl[i] == 2);  // explicit (the pre-23J auto: 40 * 2 * 24 MiB <= budget / 12)
            CHECK(exact.plans[i].tier0_bytes < perm);   // slack
            CHECK(exact.budget.needed[i] == rh[i].full() - exact.plans[i].tier0_bytes);
            CHECK(prob.budget.needed[i] == rh[i].full() - perm);
            CHECK(exact.budget.needed[i] > prob.budget.needed[i]);
            CHECK(exact.plans[i].tier2_experts == 0);
            CHECK(prob.plans[i].tier2_experts >= 1);
        }
        std::printf("heterogeneous: slack %llu / %llu MiB, probation-only tier2 %zu, exact tier2 %zu\n",
                    (unsigned long long)((exact.budget.needed[0] - prob.budget.needed[0]) / kMiB),
                    (unsigned long long)((exact.budget.needed[1] - prob.budget.needed[1]) / kMiB),
                    prob.tier2_experts, exact.tier2_experts);
    }
    {
        // A rank that fits in VRAM never offloads, whatever probation_bytes / exact_needed say for it.
        std::vector<Rank> rf;
        rf.push_back(make_rank(64, uniform, 48 * kGiB, 2 * kGiB, 1 * kGiB));
        rf.push_back(make_rank(64, uniform, 33 * kGiB, 2 * kGiB, 1 * kGiB));
        const Sim s = simulate(rf, big, "64", -1, Mode::Exact);
        const Sim w = simulate(rf, big, "64", -1, Mode::Exact, 0, true);
        cases += 2;
        check_common(rf, s);
        check_common(rf, w);
        CHECK(!w.budget.offloads[0] && w.prob_pl[0] == 0 && w.prob_pl[1] == 1 && s.prob_pl[1] == 36);
        CHECK(!s.budget.offloads[0] && s.budget.offloads[1] && s.budget.active);
        std::array<uint64_t, 2> fv{48 * kGiB, 33 * kGiB}, ne{2 * kGiB, 2 * kGiB}, fe{40 * kGiB, 40 * kGiB},
            st{kGiB, kGiB}, pb{7 * kGiB, 2560 * kMiB}, ex{123 * kGiB, 12 * kGiB + 512 * kMiB};
        const auto b = gd::plan_dsv41_offload(2, fv.data(), ne.data(), fe.data(), st.data(), 16 * kMiB, 0, big, "64",
                                              pb.data(), ex.data());
        ++cases;
        CHECK(!b.offloads[0] && b.needed[0] == 0 && b.host[0] == 0 && b.vram_expert[0] == 40 * kGiB);
        CHECK(b.offloads[1] && b.needed[1] == 12 * kGiB + 512 * kMiB && b.host[1] == b.needed[1]);
        // exact_needed is clamped to the rank's experts; probation_bytes to its Tier-0 budget.
        ex[1] = 999 * kGiB;
        pb[1] = 999 * kGiB;
        const auto c = gd::plan_dsv41_offload(2, fv.data(), ne.data(), fe.data(), st.data(), 16 * kMiB, 0, big, "64",
                                              pb.data(), ex.data());
        const auto d = gd::plan_dsv41_offload(2, fv.data(), ne.data(), fe.data(), st.data(), 16 * kMiB, 0, big, "64",
                                              pb.data(), nullptr);
        cases += 2;
        CHECK(c.needed[1] == 40 * kGiB && d.needed[1] == 40 * kGiB && c.needed[0] == 0 && d.needed[0] == 0);
        // Default arguments: the pre-#525 needed = full - vram_expert, unchanged.
        const auto e = gd::plan_dsv41_offload(2, fv.data(), ne.data(), fe.data(), st.data(), 16 * kMiB, 0, big, "64");
        ++cases;
        CHECK(e.needed[1] == 10 * kGiB && e.vram_expert[1] + e.needed[1] == 40 * kGiB && e.host_total == 10 * kGiB);
        // Nothing offloads: no host budget at all.
        fv[1] = 48 * kGiB;
        const auto f = gd::plan_dsv41_offload(2, fv.data(), ne.data(), fe.data(), st.data(), 16 * kMiB, 0, big, "64",
                                              pb.data(), ex.data());
        ++cases;
        CHECK(!f.active && f.host_total == 0 && f.needed[0] == 0 && f.needed[1] == 0);
    }
    {
        // Tier-0 test cap (B70_DSV41_TIER0_MAX_MIB) on a rank that would fit: it offloads, exact need follows.
        std::vector<Rank> rc;
        rc.push_back(make_rank(64, uniform, 48 * kGiB, 2 * kGiB, 1 * kGiB));
        const Sim s = simulate(rc, big, "64", -1, Mode::Exact, 20 * kGiB);
        ++cases;
        check_common(rc, s);
        CHECK(s.budget.offloads[0] && s.budget.vram_expert[0] == 20 * kGiB);
        CHECK(s.budget.needed[0] == 40 * kGiB - (20 * kGiB - s.prob_bytes[0]) && s.plans[0].tier2_experts == 0);
    }
    {
        // Auto mode with plenty of host RAM covers all exact demand -> 0 bounce reserve, 0 Tier-2 spill.
        const tier::MemInfoSnapshot huge{256 * kGiB, 240 * kGiB};
        const Sim s = simulate(r4, huge, "auto", 4, Mode::Exact);
        ++cases;
        check_common(r4, s);
        CHECK(s.needed_total == 50 * kGiB && s.budget.bounce_reserve == 0);
        CHECK(s.budget.host_total == 50 * kGiB && s.tier2_experts == 0);
    }
    {
        // Small host with explicit worker_bounce_bytes > max_single_expert bounds framed bounce within 2 GiB.
        const tier::MemInfoSnapshot small{16 * kGiB, 12 * kGiB};
        std::array<uint64_t, 6> fv{}, ne{}, fe{}, st{}, pb{}, ex{};
        for (int r = 0; r < 6; ++r) {
            fv[r] = 28 * kGiB; ne[r] = 2 * kGiB; fe[r] = 40 * kGiB;
            st[r] = 1 * kGiB; pb[r] = 2 * kGiB; ex[r] = 17 * kGiB;
        }
        const uint64_t wb = 26 * kMiB;
        const auto b = gd::plan_dsv41_offload(6, fv.data(), ne.data(), fe.data(), st.data(), 16 * kMiB, 0, small,
                                              "auto", pb.data(), ex.data(), wb);
        ++cases;
        CHECK(b.bounce_reserve == 6u * 4u * wb);
        CHECK(b.host_total + b.bounce_reserve <= 2 * kGiB);
    }
    {
        // Extreme 2^63 demand overflow check.
        std::array<uint64_t, 2> fv{2 * kGiB, 2 * kGiB}, ne{1 * kGiB, 1 * kGiB},
            fe{(uint64_t{1} << 63) + 1, (uint64_t{1} << 63) + 1}, st{0, 0},
            ex{(uint64_t{1} << 63) + 1, (uint64_t{1} << 63) + 1};
        CHECK(throws([&] {
            (void)gd::plan_dsv41_offload(2, fv.data(), ne.data(), fe.data(), st.data(), 16 * kMiB, 0, big, "auto",
                                          nullptr, ex.data());
        }));
        ++cases;
    }
    return cases;
}

// ---- 2. Per-slice Tier-2 streaming on real O_DIRECT files ------------------------------------------------------
constexpr size_t kA = tier::kDirectAlign;
constexpr size_t kFileBytes = 160 * 4096 + 777;  // EOF is not a page multiple
constexpr size_t kWorkers = 4;
constexpr std::array<size_t, 5> kLens{4096, 5000, 12256, 40000, 70000};

std::atomic<long> read_fail_after{-1};  // >= 0: the read that brings it to -1 fails with EIO
std::atomic<uint64_t> real_direct{0}, real_buffered{0};

ssize_t real_read(int fd, void* dst, size_t len, off_t pos) {
    if (read_fail_after.load() >= 0 && read_fail_after.fetch_sub(1) == 0) {
        errno = EIO;
        return -1;
    }
    const bool direct = (::fcntl(fd, F_GETFL) & O_DIRECT) != 0;
    const ssize_t n = ::pread(fd, dst, len, pos);
    if (n > 0) ++(direct ? real_direct : real_buffered);
    return n;
}

struct Corpus {
    std::vector<std::string> paths;
    std::vector<std::vector<uint8_t>> files;
    std::vector<tier::ExpertDesc> experts;
    std::span<const uint8_t> bytes(const tier::WeightSlice& s) const {
        return {files.at(s.shard_idx).data() + s.file_offset, s.byte_len};
    }
};

Corpus make_corpus(const std::string& dir, size_t n, uint32_t seed) {
    Corpus c;
    for (size_t f = 0; f < 2; ++f) {
        std::vector<uint8_t> bytes(kFileBytes);
        uint32_t x = (seed + uint32_t(f)) * 2654435761u + 1;
        for (auto& b : bytes) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            b = uint8_t(x >> 24);
        }
        c.paths.push_back(dir + "/w23h-shard" + std::to_string(f) + ".gguf");
        std::ofstream out(c.paths.back(), std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        out.close();
        CHECK(out.good());
        c.files.push_back(std::move(bytes));
    }
    for (size_t i = 0; i < n; ++i) {
        std::array<tier::WeightSlice, 3> s{};
        for (size_t k = 0; k < 3; ++k) {
            const size_t head = 32 * (1 + (i * 7 + k * 13) % 127);  // 32-byte aligned, never page aligned
            const size_t len = kLens[(i + 2 * k) % kLens.size()];
            s[k] = {(i + k) % 2, ((i * 5 + k * 11) % 120) * 4096 + head, len};
        }
        c.experts.push_back({0, uint32_t(i), s[0], s[1], s[2], 0});
    }
    // One slice ends exactly at EOF.
    c.experts[1].down = {c.experts[1].down.shard_idx, kFileBytes - 12256, 12256};
    return c;
}

// The deferred "copy engine": consume_slice queues (records) a copy, wait_slot performs it. A slot the pool
// overwrote before waiting, or a slot left pending at return, is caught.
struct Harness {
    const Corpus* c = nullptr;
    struct Pending {
        bool busy = false;
        const uint8_t* src = nullptr;
        size_t len = 0;
        uint8_t* dst = nullptr;
    };
    std::array<std::array<Pending, 2>, kWorkers> pending{};
    std::vector<std::array<std::vector<uint8_t>, 3>> out;
    std::atomic<int> violations{0}, consumes{0}, waits{0}, frame_misaligned{0};
    std::atomic<long> consume_fail_after{-1}, post_consume_fail_after{-1}, wait_fail_after{-1};
    std::array<std::atomic<int>, kWorkers> worker_items{};
    std::array<std::atomic<int>, 2> slot_uses{};  // deferred copies queued per slot (double buffering in use)
    bool deferred = true;
    bool allow_idle_wait = false;

    struct Dst {
        Harness* h;
        size_t expert;
    };
    std::vector<Dst> dsts;

    void reset(size_t n) {
        out.assign(c->experts.size(), {});
        for (size_t e = 0; e < c->experts.size(); ++e) {
            const auto& x = c->experts[e];
            out[e] = {std::vector<uint8_t>(x.gate.byte_len, 0xAB), std::vector<uint8_t>(x.up.byte_len, 0xAB),
                      std::vector<uint8_t>(x.down.byte_len, 0xAB)};
        }
        dsts.clear();
        for (size_t e = 0; e < n; ++e) dsts.push_back({this, e});
    }

    static bool take(std::atomic<long>& left) {
        if (left.load() < 0) return false;
        return left.fetch_sub(1) == 0;
    }

    static int consume(void* ctx, size_t index, int part, size_t worker, size_t slot,
                       std::span<const uint8_t> data) noexcept {
        auto* d = static_cast<Dst*>(ctx);
        Harness& h = *d->h;
        ++h.consumes;
        if (index != d->expert || part < 0 || part > 2 || worker >= kWorkers || slot > 1) {
            ++h.violations;
            return EBADMSG;
        }
        ++h.worker_items[worker];
        const auto& e = h.c->experts[index];
        const tier::WeightSlice s = part == 0 ? e.gate : part == 1 ? e.up : e.down;
        if (data.size() != s.byte_len) ++h.violations;
        if (reinterpret_cast<uintptr_t>(data.data()) % kA != tier::frame_head(s)) ++h.frame_misaligned;
        if (take(h.consume_fail_after)) return EIO;
        uint8_t* dst = h.out[index][size_t(part)].data();
        if (!h.deferred) {
            std::memcpy(dst, data.data(), data.size());
            return 0;
        }
        auto& p = h.pending[worker][slot];
        if (p.busy) ++h.violations;  // the pool reused a slot it never waited
        // The other slot of this worker must not overlap this one while it is in flight.
        const auto& o = h.pending[worker][slot ^ 1];
        if (o.busy && data.data() < o.src + o.len && o.src < data.data() + data.size()) ++h.violations;
        p = {true, data.data(), data.size(), dst};
        ++h.slot_uses[slot];
        if (take(h.post_consume_fail_after)) return EIO;
        return 0;
    }

    static int wait(void* ctx, size_t worker, size_t slot) noexcept {
        Harness& h = *static_cast<Harness*>(ctx);
        ++h.waits;
        if (worker >= kWorkers || slot > 1) {
            ++h.violations;
            return EBADMSG;
        }
        auto& p = h.pending[worker][slot];
        if (!p.busy) {
            if (!h.allow_idle_wait) ++h.violations;  // waited a slot that holds no queued copy
            return 0;
        }
        std::memcpy(p.dst, p.src, p.len);  // the copy reads the bounce slot only now
        p = {};
        return take(h.wait_fail_after) ? EIO : 0;
    }

    int left_pending() const {
        int n = 0;
        for (const auto& w : pending)
            for (const auto& p : w) n += p.busy;
        return n;
    }

    bool exact(size_t n) const {
        for (size_t e = 0; e < n; ++e) {
            const auto& x = c->experts[e];
            size_t k = 0;
            for (auto s : {x.gate, x.up, x.down}) {
                const auto want = c->bytes(s);
                if (std::memcmp(out[e][k++].data(), want.data(), want.size())) return false;
            }
        }
        return true;
    }
};

std::vector<tier::FetchSliceRequest> requests(Harness& h, size_t n) {
    h.reset(n);
    std::vector<tier::FetchSliceRequest> v;
    for (size_t e = 0; e < n; ++e) v.push_back({e, &h.dsts[e], &Harness::consume});
    return v;
}

int test_slices(const std::string& dir, uint32_t seed) {
    int cases = 0;
    const Corpus c = make_corpus(dir, 20, seed);
    tier::Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, kWorkers, real_read);
    CHECK(pool.plan().tier2_experts == c.experts.size() && pool.buffer_count() == kWorkers);
    size_t sum_frames = 0, max_frame = 0;
    for (const auto& e : c.experts) {
        sum_frames = std::max(sum_frames, tier::framed_len(e.gate) + tier::framed_len(e.up) + tier::framed_len(e.down));
        for (auto s : {e.gate, e.up, e.down}) max_frame = std::max(max_frame, tier::framed_len(s));
    }
    CHECK(pool.max_slice_frame() == max_frame && pool.bounce_bytes() == sum_frames);
    CHECK(pool.bounce_alloc_bytes() == std::max(sum_frames, 2 * max_frame));
    Harness h;
    h.c = &c;
    const uint64_t d0 = real_direct, b0 = real_buffered;
    int rounds = 0;
    for (size_t nb : {size_t{1}, size_t{2}, size_t{5}, size_t{16}}) {
        for (int rep = 0; rep < 4; ++rep) {
            auto reqs = requests(h, nb);
            const int w0 = h.waits;
            CHECK(pool.fetch_tier2_batch_slices(reqs, &h, &Harness::wait) == 0);
            CHECK(h.exact(nb) && h.left_pending() == 0);
            CHECK(h.waits - w0 == int(3 * nb));  // every queued slice copy was waited exactly once
            ++rounds;
        }
        // No wait_slot: synchronous consumer, slot 0 every time.
        h.deferred = false;
        auto reqs = requests(h, nb);
        CHECK(pool.fetch_tier2_batch_slices(reqs) == 0 && h.exact(nb));
        h.deferred = true;
        ++rounds;
        ++cases;
    }
    CHECK(h.violations == 0 && h.frame_misaligned == 0);
    int workers_used = 0;
    for (const auto& w : h.worker_items) workers_used += w.load() > 0;
    CHECK(workers_used >= 2);
    CHECK(h.slot_uses[0] > 0 && h.slot_uses[1] > 0);  // each worker alternates its two slots
    const auto st = pool.tier2_stats();
    CHECK(st.buffered_reads == 0 && st.fallback_events == 0 && st.direct_reads > 0);
    CHECK(real_buffered == b0 && real_direct - d0 == st.direct_reads);

    // Validation.
    CHECK(pool.fetch_tier2_batch_slices({}) == 0);
    auto bad = requests(h, 1);
    bad[0].consume_slice = nullptr;
    CHECK(pool.fetch_tier2_batch_slices(bad, &h, &Harness::wait) == EINVAL);
    bad = requests(h, 1);
    bad[0].expert_index = c.experts.size();
    CHECK(pool.fetch_tier2_batch_slices(bad, &h, &Harness::wait) == EINVAL);
    cases += 2;

    // Injected EIO: reader, consume_slice (pre-queue & post-queue), wait_slot. Every busy slot is still waited
    // before the call returns, and the pool is usable (bit-exact) right after.
    for (long at : {0L, 1L, 7L, 20L}) {
        for (int where = 0; where < 4; ++where) {
            auto reqs = requests(h, 16);
            h.allow_idle_wait = (where == 1);
            (where == 0 ? read_fail_after : where == 1 ? h.consume_fail_after
             : where == 2 ? h.post_consume_fail_after : h.wait_fail_after) = at;
            CHECK(pool.fetch_tier2_batch_slices(reqs, &h, &Harness::wait) == EIO);
            read_fail_after = -1;
            h.consume_fail_after = -1;
            h.post_consume_fail_after = -1;
            h.wait_fail_after = -1;
            h.allow_idle_wait = false;
            CHECK(h.left_pending() == 0);
            reqs = requests(h, 16);
            CHECK(pool.fetch_tier2_batch_slices(reqs, &h, &Harness::wait) == 0 && h.exact(16));
            CHECK(h.left_pending() == 0);
            ++cases;
        }
    }
    CHECK(h.violations == 0);
    // The whole-expert span path still works next to the slice path on the same pool.
    {
        struct Span {
            const Corpus* c;
            static int consume(void* ctx, size_t i, tier::ExpertSpans d) noexcept {
                const auto& e = static_cast<Span*>(ctx)->c->experts[i];
                const auto* cc = static_cast<Span*>(ctx)->c;
                const auto eq = [&](std::span<const uint8_t> got, const tier::WeightSlice& s) {
                    return got.size() == s.byte_len && !std::memcmp(got.data(), cc->bytes(s).data(), s.byte_len);
                };
                return eq(d.gate, e.gate) && eq(d.up, e.up) && eq(d.down, e.down) ? 0 : EBADMSG;
            }
        } span{&c};
        std::vector<tier::FetchRequest3> v;
        for (size_t e = 0; e < 16; ++e) v.push_back({e, &span, &Span::consume});
        CHECK(pool.fetch_tier2_batch_spans(v) == 0);
        ++cases;
    }
    const auto end = pool.tier2_stats();
    CHECK(end.buffered_reads == 0 && end.fallback_events == 0);
    std::printf("REAL O_DIRECT %s: slice rounds=%d direct_reads=%llu direct_bytes=%llu buffered_reads=%llu "
                "fallback_events=%llu workers_used=%d slot_uses=%d/%d bounce=%zu alloc=%zu max_slice_frame=%zu\n",
                dir.c_str(), rounds, (unsigned long long)end.direct_reads, (unsigned long long)end.direct_bytes,
                (unsigned long long)end.buffered_reads, (unsigned long long)end.fallback_events, workers_used,
                h.slot_uses[0].load(), h.slot_uses[1].load(), pool.bounce_bytes(), pool.bounce_alloc_bytes(),
                pool.max_slice_frame());
    for (const auto& p : c.paths) std::filesystem::remove(p);
    return cases;
}

int test_env() {
    int cases = 0;
    ::unsetenv("B70_DSV41_TIER2_SLICE_PAR");
    CHECK(tier::tier2_slice_par_enabled());
    ::setenv("B70_DSV41_TIER2_SLICE_PAR", "0", 1);
    CHECK(!tier::tier2_slice_par_enabled());
    ::setenv("B70_DSV41_TIER2_SLICE_PAR", "1", 1);
    CHECK(tier::tier2_slice_par_enabled());
    cases += 3;
    for (const char* bad : {"", "2", "-1", "yes", " 1", "1 ", "on", "00x"}) {
        ::setenv("B70_DSV41_TIER2_SLICE_PAR", bad, 1);
        CHECK(throws([] { (void)tier::tier2_slice_par_enabled(); }));
        ++cases;
    }
    ::unsetenv("B70_DSV41_TIER2_SLICE_PAR");
    return cases;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        ::unsetenv("B70_DSV41_TIER2_DIRECT");
        ::unsetenv("B70_MOE_HOST_GB");
        const int planner = test_planner();
        const int env = test_env();
        int slices = 0, dirs = 0;
        for (int i = 1; i < argc; ++i, ++dirs) slices += test_slices(argv[i], 0x5EED0000u + uint32_t(i));
        CHECK(dirs >= 1);
        std::printf("W23H_TIER_PLANNER_SLICE_PAR_CPU planner_cases=%d env_cases=%d slice_cases=%d dirs=%d checks=%ld "
                    "failures=%d\n", planner, env, slices, dirs, g_checks, g_fail);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}
