// test_dsv41_w23k_prob64_cpu.cpp — Wave-23K gate for DeepSeek-V4.1-Flash-1214 cold probation (CPU only).
//
// 1. dsv41_host_ram_cap_bytes (W22U-TIER): auto = plan_tier1_host_bytes(auto), explicit GiB parsed exactly as
//    plan_dsv41_offload always did, bad text rejected.
// 2. cap_dsv41_cold_probation_for_host_ram (W22V-OFFLOAD): want kept where Tier 2 is needed anyway; water-filled
//    round-robin within the spare host RAM where RAM covers the no-probation offload (#525); non-offloading ranks
//    untouched; overflow-safe.
// 3. A mirror of DeepSeek41Graph::plan_offload's Wave-23K sequence (budget pass, cold auto probation up to 64, the
//    #525 cap, the exact dry-run trim, the final budget pass, the real plan_tiers placement) on synthetic DeepSeek
//    geometry: every host whose RAM covers the no-probation offload ends with 0 Tier-2 experts, small-RAM hosts keep
//    the full cold probation.
// 4. Wave-23L cold NVMe target and exact per-layer slack, including mixed expert sizes and rounding.
// 5. dsv41_offload_vram_fraction (W22V-OFFLOAD): Tier 0 + probation share, per-rank clamp, empty ranks ignored.
//
// Host-only, g++ -O2 and ASan/UBSan, driven by test_dsv41_w23k_prob64_cpu.py. No model files, no GPU.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"
#include "../include/runtime/dsv41_expert_tier.hpp"
#include "../src/models/deepseek41_dspark.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace b70::dsv41_graph_detail {
#include "w22u_tier.inc"
#include "w22v_offload.inc"
}  // namespace b70::dsv41_graph_detail

namespace {
namespace gd = b70::dsv41_graph_detail;
namespace tier = b70::dsv41_tier;

constexpr uint64_t kMiB = uint64_t{1} << 20, kGiB = uint64_t{1} << 30;
constexpr int kLayers = 40;
constexpr size_t kGate = 3'153'920, kUp = 3'153'920, kDown = 3'153'920;   // ~9 MiB IQ2_XXS-class expert
constexpr uint64_t kExpert = kGate + kUp + kDown;

int g_fail = 0;
long g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

template <class E, class F>
bool throws(F f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// ---- 1 ---------------------------------------------------------------------------------------------------------
int test_host_cap() {
    int cases = 0;
    const tier::MemInfoSnapshot mem{32 * kGiB, 17 * kGiB};
    ++cases;
    CHECK(gd::dsv41_host_ram_cap_bytes(mem, nullptr) == tier::plan_tier1_host_bytes(UINT64_MAX, mem, "auto"));
    CHECK(gd::dsv41_host_ram_cap_bytes(mem, "auto") == 1 * kGiB);
    CHECK(gd::dsv41_host_ram_cap_bytes(mem, "0") == 0);
    CHECK(gd::dsv41_host_ram_cap_bytes(mem, "1.5") == kGiB + kGiB / 2);
    CHECK(gd::dsv41_host_ram_cap_bytes(mem, "4096") == 4096 * kGiB);
    for (const char* bad : {"-1", "x", "", "4097", "1e9", "nan", "1 "}) {
        ++cases;
        CHECK(throws<std::invalid_argument>([&] { (void)gd::dsv41_host_ram_cap_bytes(mem, bad); }));
    }
    const tier::MemInfoSnapshot big{256 * kGiB, 240 * kGiB};
    CHECK(gd::dsv41_host_ram_cap_bytes(big, "auto") == 224 * kGiB);
    return cases;
}

// ---- 2 ---------------------------------------------------------------------------------------------------------
int test_cap() {
    int cases = 0;
    const uint64_t slot = uint64_t(kLayers) * kExpert;
    std::array<int, 8> out{};
    {
        // Tier 2 already needed without probation: want kept.
        ++cases;
        const bool off[4]{true, true, true, true};
        const uint64_t base[4]{10 * kGiB, 10 * kGiB, 10 * kGiB, 10 * kGiB};
        const int want[4]{48, 48, 48, 48};
        gd::cap_dsv41_cold_probation_for_host_ram(4, off, kLayers, kExpert, base, want, 39 * kGiB, out.data());
        for (int r = 0; r < 4; ++r) CHECK(out[size_t(r)] == 48);
    }
    {
        // Exactly the no-probation demand: no spare RAM, no probation.
        ++cases;
        const bool off[4]{true, true, true, true};
        const uint64_t base[4]{10 * kGiB, 10 * kGiB, 10 * kGiB, 10 * kGiB};
        const int want[4]{48, 48, 48, 48};
        gd::cap_dsv41_cold_probation_for_host_ram(4, off, kLayers, kExpert, base, want, 40 * kGiB, out.data());
        for (int r = 0; r < 4; ++r) CHECK(out[size_t(r)] == 0);
        // 10 spare slots: round-robin 3/3/2/2.
        gd::cap_dsv41_cold_probation_for_host_ram(4, off, kLayers, kExpert, base, want, 40 * kGiB + 10 * slot + slot - 1,
                                                  out.data());
        CHECK(out[0] == 3 && out[1] == 3 && out[2] == 2 && out[3] == 2);
        // Plenty of spare RAM: want.
        gd::cap_dsv41_cold_probation_for_host_ram(4, off, kLayers, kExpert, base, want, 400 * kGiB, out.data());
        for (int r = 0; r < 4; ++r) CHECK(out[size_t(r)] == 48);
    }
    {
        // Non-offloading ranks keep want and do not count; unequal want fills the smaller first to its cap.
        ++cases;
        const bool off[3]{false, true, true};
        const uint64_t base[3]{999 * kGiB, 2 * kGiB, 2 * kGiB};
        const int want[3]{7, 2, 30};
        gd::cap_dsv41_cold_probation_for_host_ram(3, off, kLayers, kExpert, base, want, 4 * kGiB + 12 * slot, out.data());
        CHECK(out[0] == 7 && out[1] == 2 && out[2] == 10);
        gd::cap_dsv41_cold_probation_for_host_ram(3, off, 0, kExpert, base, want, UINT64_MAX, out.data());
        CHECK(out[0] == 7 && out[1] == 2 && out[2] == 30);   // degenerate geometry: untouched
    }
    {
        // Overflow: huge base / slot bytes.
        ++cases;
        const bool off[2]{true, true};
        const uint64_t base[2]{UINT64_MAX, UINT64_MAX};
        const int want[2]{64, 64};
        gd::cap_dsv41_cold_probation_for_host_ram(2, off, kLayers, kExpert, base, want, UINT64_MAX, out.data());
        CHECK(out[0] == 64 && out[1] == 64);   // UINT64_MAX < 2 x UINT64_MAX: Tier 2 anyway
        const uint64_t b1[2]{0, 0};
        gd::cap_dsv41_cold_probation_for_host_ram(2, off, INT_MAX, UINT64_MAX, b1, want, UINT64_MAX, out.data());
        CHECK(out[0] == 0 && out[1] == 0);     // one slot is larger than all RAM
    }
    return cases;
}

// ---- 3: plan_offload mirror ------------------------------------------------------------------------------------
struct Rank {
    uint64_t free, non_expert, stage;
    std::vector<tier::ExpertDesc> descs;
    uint64_t full() const {
        uint64_t t = 0;
        for (const auto& e : descs) t += e.bytes();
        return t;
    }
};

// mixed: every third expert has a 1.5x gate slice (heterogeneous sizes leave Tier-0 packing slack).
Rank make_rank(int n_local, uint64_t free, uint64_t non_expert, bool mixed = false) {
    Rank r{free, non_expert, 2 * 8 * 3 * ((kGate * 3 / 2 + 255) / 256 * 256) + 32 * kMiB, {}};
    uint64_t off = 4096;
    for (int il = 0; il < kLayers; ++il)
        for (int le = 0; le < n_local; ++le) {
            const size_t g = (mixed && (il * n_local + le) % 3 == 0) ? kGate * 3 / 2 : kGate;
            r.descs.push_back({uint32_t(il), uint32_t(le), {0, off, g}, {0, off + g, kUp},
                               {0, off + g + kUp, kDown}, gd::dsv41_offload_hotness(0, n_local, le)});
            off += g + kUp + kDown;
        }
    return r;
}

struct Result {
    std::array<int, 8> want{}, prob{};
    size_t tier2 = 0, trims = 0;
    uint64_t tier1 = 0, host_cap = 0, base_total = 0;
};

Result plan(const std::vector<Rank>& ranks, const tier::MemInfoSnapshot& mem, const char* host_gb, bool has_xeh) {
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
    const auto vram = gd::plan_dsv41_offload(n, fv.data(), ne.data(), fe.data(), st.data(), max_single, 0, mem, host_gb);
    Result res;
    std::array<bool, 8> offl{};
    std::array<uint64_t, 8> base{}, prob_bytes{}, exact{};
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        offl[i] = vram.offloads[i];
        if (!offl[i]) continue;
        res.want[i] = gd::dsv41_probation_per_layer(-1, kLayers, max_single, vram.vram_expert[i], has_xeh);
        const auto d0 = tier::plan_tiers(ranks[i].descs, size_t(vram.vram_expert[i]), 0, 0);
        base[i] = d0.total_expert_bytes - d0.tier0_bytes;
        res.base_total += base[i];
    }
    const auto dry = [&](size_t i) {
        const auto d = tier::plan_tiers(ranks[i].descs, size_t(vram.vram_expert[i]), 0,
                                        size_t(kLayers) * size_t(res.prob[i]));
        return uint64_t(d.total_expert_bytes - d.tier0_bytes);
    };
    res.host_cap = gd::dsv41_host_ram_cap_bytes(mem, host_gb);
    gd::cap_dsv41_cold_probation_for_host_ram(n, offl.data(), kLayers, max_single, base.data(), res.want.data(),
                                              res.host_cap, res.prob.data());
    if (res.host_cap >= res.base_total) {
        std::array<uint64_t, 8> need{};
        unsigned __int128 sum = 0;
        for (int r = 0; r < n; ++r)
            if (offl[size_t(r)]) sum += need[size_t(r)] = dry(size_t(r));
        while (sum > res.host_cap) {
            int top = -1;
            for (int r = 0; r < n; ++r)
                if (offl[size_t(r)] && res.prob[size_t(r)] > 0 && (top < 0 || res.prob[size_t(r)] > res.prob[size_t(top)]))
                    top = r;
            if (top < 0) break;
            --res.prob[size_t(top)];
            ++res.trims;
            sum -= need[size_t(top)];
            sum += need[size_t(top)] = dry(size_t(top));
        }
    }
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        if (!offl[i]) continue;
        prob_bytes[i] = uint64_t(kLayers) * uint64_t(res.prob[i]) * max_single;
        exact[i] = dry(i);
    }
    const auto budget = gd::plan_dsv41_offload(n, fv.data(), ne.data(), fe.data(), st.data(), max_single, 0, mem,
                                               host_gb, prob_bytes.data(), exact.data(), 16 * kMiB);
    for (int r = 0; r < n; ++r) {
        const size_t i = size_t(r);
        if (!offl[i]) continue;
        const auto p = tier::plan_tiers(ranks[i].descs, size_t(budget.vram_expert[i]), size_t(budget.host[i]),
                                        size_t(kLayers) * size_t(res.prob[i]));
        CHECK(p.probation_slots == (res.prob[i] ? size_t(kLayers) * size_t(res.prob[i]) : 0));
        res.tier2 += p.tier2_experts;
        res.tier1 += p.tier1_bytes;
    }
    return res;
}

int test_plan_mirror() {
    int cases = 0;
    size_t total_trims = 0;
    const std::vector<tier::MemInfoSnapshot> hosts{
        {uint64_t(15.5 * double(kGiB)), 11 * kGiB},   // lab: 2 GiB auto Tier 1
        {64 * kGiB, 56 * kGiB},
        {192 * kGiB, 180 * kGiB},                     // #525-class
        {256 * kGiB, 240 * kGiB},
    };
    for (const bool mixed : {false, true}) {
        // 4x B70 UD-IQ2_XXS-like: 96 local experts per block per rank; 2x: 192.
        std::vector<Rank> four, two;
        for (int r = 0; r < 4; ++r) four.push_back(make_rank(96, 31 * kGiB, 6 * kGiB, mixed));
        for (int r = 0; r < 2; ++r) two.push_back(make_rank(192, 31 * kGiB, 6 * kGiB, mixed));
        for (const auto* cfg : {&four, &two})
            for (const auto& mem : hosts)
                for (const char* gb : {static_cast<const char*>(nullptr), "auto", "40", "41.3", "150"})
                    for (const bool xeh : {false, true}) {
                        ++cases;
                        const Result r = plan(*cfg, mem, gb, xeh);
                        total_trims += r.trims;
                        for (size_t i = 0; i < cfg->size(); ++i) {
                            CHECK(r.prob[i] >= 0 && r.prob[i] <= r.want[i] && r.want[i] <= 64);
                            if (xeh) CHECK(r.want[i] <= 1);
                            else CHECK(r.want[i] > 16);   // Wave-23K: cold probation is no longer capped at 16
                        }
                        if (r.host_cap >= r.base_total) {
                            CHECK(r.tier2 == 0);   // #525: RAM covered the offload without probation -> still no NVMe
                        } else {
                            for (size_t i = 0; i < cfg->size(); ++i) CHECK(r.prob[i] == r.want[i]);   // Tier 2 anyway
                        }
                        if (!xeh)
                            std::printf("mirror mixed=%d ranks=%zu MemTotal=%.1f GiB host_gb=%s cap=%.1f GiB base=%.1f "
                                        "GiB -> want %d prob %d trims %zu tier1 %.1f GiB tier2 %zu\n", int(mixed),
                                        cfg->size(), double(mem.total_bytes) / double(kGiB), gb ? gb : "(env)",
                                        double(r.host_cap) / double(kGiB), double(r.base_total) / double(kGiB),
                                        r.want[0], r.prob[0], r.trims, double(r.tier1) / double(kGiB), r.tier2);
                    }
    }
    // Fine cap sweep just above the no-probation demand of the heterogeneous 4-rank split: the water-fill estimate
    // (max_single per slot) meets real packing slack; whatever the trim has to do, Tier 2 stays empty.
    {
        std::vector<Rank> four;
        for (int r = 0; r < 4; ++r) four.push_back(make_rank(96, 31 * kGiB, 6 * kGiB, true));
        const Result probe = plan(four, hosts[0], "0", false);
        for (int k = 0; k <= 60; ++k) {
            ++cases;
            char gb[32];
            std::snprintf(gb, sizeof(gb), "%.6f", double(probe.base_total) / double(kGiB) + 0.05 * k + 1e-6);
            const Result r = plan(four, hosts[0], gb, false);
            total_trims += r.trims;
            CHECK(r.host_cap >= r.base_total && r.tier2 == 0);
        }
    }
    std::printf("mirror trims total %zu\n", total_trims);
    return cases;
}

// ---- 4 ---------------------------------------------------------------------------------------------------------
void test_cold_cache() {
    using gd::dsv41_cold_probation_target;
    using gd::dsv41_fill_probation_slack;
    // The 50% boundary is strict and the comparison must work above 2^63.
    CHECK(dsv41_cold_probation_target(3, 4, 5, 80, 161, true) == 4);
    CHECK(dsv41_cold_probation_target(3, 4, 5, 80, 160, true) == 3);
    CHECK(dsv41_cold_probation_target(3, 4, 5, 80, 161, false) == 3);
    CHECK(dsv41_cold_probation_target(3, 4, 5, UINT64_MAX - 1, UINT64_MAX, true) == 3);
    CHECK(dsv41_cold_probation_target(3, 4, 5, UINT64_MAX / 2, UINT64_MAX, true) == 64);
    CHECK(dsv41_fill_probation_slack(0, 8, 80, 20, 80) == 0);
    CHECK(dsv41_fill_probation_slack(3, 8, 81, 20, 80) == 3);
    CHECK(dsv41_fill_probation_slack(3, 8, 80, 20, 79) == 5);
    CHECK(dsv41_fill_probation_slack(3, 8, 80, 20, 80) == 6);
    CHECK(dsv41_fill_probation_slack(3, 8, 80, 20, UINT64_MAX) == 8);
    CHECK(dsv41_fill_probation_slack(3, 96, 960, 20, UINT64_MAX) == 64);
    // Actual layers have different matrix sizes but every expert in a layer has the same size.
    // Check that an extra slot fits across all banks and the next slot would cross the budget.
    for (int n : {94, 96, 192}) {
        Rank rank = make_rank(n, 32 * kGiB, 4 * kGiB);
        for (auto& e : rank.descs)
            if (e.layer % 3 == 0) e.gate.byte_len += kGate / 2;
        const uint64_t largest = kExpert + kGate / 2;
        const uint64_t step = rank.full() / n;
        for (int gb = 1; gb <= 30; ++gb) {
            const uint64_t budget = uint64_t(gb) * kGiB;
            const int want = gd::dsv41_probation_per_layer(-1, kLayers, largest, budget);
            const int old = dsv41_cold_probation_target(want, kLayers, largest, budget, rank.full(), true);
            const auto p = tier::plan_tiers(rank.descs, budget, 0, size_t(kLayers * old));
            const int slots = dsv41_fill_probation_slack(old, n, p.total_expert_bytes, p.tier0_bytes, budget);
            CHECK(slots >= old && slots <= 64);
            CHECK(p.tier0_bytes + step * slots <= budget);
            CHECK(slots == 64 || p.tier0_bytes + step * (slots + 1) > budget);
        }
    }
}

// ---- 5 ---------------------------------------------------------------------------------------------------------
int test_fraction() {
    int cases = 0;
    ++cases;
    {
        const uint64_t t0[2]{50, 0}, pb[2]{20, 21}, tot[2]{100, 0};
        CHECK(gd::dsv41_offload_vram_fraction(2, t0, pb, tot) == 0.70f);   // empty rank ignored
    }
    {
        const uint64_t t0[2]{90, 10}, pb[2]{40, 0}, tot[2]{100, 100};
        CHECK(gd::dsv41_offload_vram_fraction(2, t0, pb, tot) == 0.55f);   // rank 0 clamped to 100
    }
    {
        const uint64_t z[1]{0};
        CHECK(gd::dsv41_offload_vram_fraction(1, z, z, z) == 1.0f);
        const uint64_t t0[1]{UINT64_MAX - 1}, pb[1]{UINT64_MAX}, tot[1]{UINT64_MAX};
        CHECK(gd::dsv41_offload_vram_fraction(1, t0, pb, tot) == 1.0f);   // 128-bit, clamped
    }
    {
        // DeepSeek bands: a cold 4x split with p = 48 of 96 local experts and ~18 permanent per block reads as moderate.
        ++cases;
        const uint64_t per = kExpert * kLayers;
        const uint64_t t0[1]{18 * per}, pb[1]{48 * per}, tot[1]{96 * per};
        const float f = gd::dsv41_offload_vram_fraction(1, t0, pb, tot);
        CHECK(std::fabs(f - 0.6875f) < 1e-6f && f >= 0.65f);
    }
    {
        // Band share: only a cold, LRU-dominated run inside heavy-mid takes the moderate floor.
        ++cases;
        CHECK(gd::dsv41_band_share(0.639f, true, 200, 100) == 0.65f);    // 4x IQ2 cold, 42-44 slots
        CHECK(gd::dsv41_band_share(0.641f, false, 10, 600) == 0.641f);   // 6x Q3 warm .xeh
        CHECK(gd::dsv41_band_share(0.641f, true, 10, 600) == 0.641f);    // cold but Tier-0 dominated
        CHECK(gd::dsv41_band_share(0.387f, true, 300, 100) == 0.387f);   // tight band unchanged
        CHECK(gd::dsv41_band_share(0.50f, true, 2, 1) == 0.65f && gd::dsv41_band_share(0.4999f, true, 2, 1) == 0.4999f);
        CHECK(gd::dsv41_band_share(0.70f, true, 2, 1) == 0.70f && gd::dsv41_band_share(0.60f, true, 1, 1) == 0.60f);
        CHECK(gd::dsv41_band_share(1.0f, true, 0, 0) == 1.0f);
    }
    return cases;
}
}  // namespace

int main() {
    test_cold_cache();
    const int a = test_host_cap(), b = test_cap(), c = test_plan_mirror(), d = test_fraction();
    std::printf("W23K_PROB64_CPU host_cap_cases=%d cap_cases=%d mirror_cases=%d fraction_cases=%d checks=%ld failures=%d\n",
                a, b, c, d, g_checks, g_fail);
    return g_fail ? 1 : 0;
}
