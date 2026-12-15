// g++ -O2 -std=c++20 -ffp-contract=off -DB70_SHARED_HOST_ONLY -Iarcane/include arcane/tests/test_dsv41_w21a_ep_overlap_cpu.cpp -o /tmp/test_dsv41_w21a_ep_overlap_cpu
#include "runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_ep;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

void check_flags() {
    for (const char* name : {"B70_DSV41_EP_PREPACK_META", "B70_DSV41_EP_EARLY_SLOTMAP"}) {
        CHECK(unsetenv(name) == 0);
        CHECK(env_flag_on_default_true(name));
        CHECK(setenv(name, "0", 1) == 0);
        CHECK(!env_flag_on_default_true(name));
        CHECK(setenv(name, "1", 1) == 0);
        CHECK(env_flag_on_default_true(name));
        CHECK(unsetenv(name) == 0);
    }
}

template <int TopK>
void check_map(int M, bool skew) {
    constexpr int experts = TopK == kTopK ? kTotalExperts : kDsparkTotalExperts;
    const int slots = M * TopK;
    std::vector<int32_t> ids(slots);
    std::vector<float> weights(slots, 1.0f);
    for (int s = 0; s < slots; ++s) {
        ids[s] = skew ? experts - 1 : (s * 71 + 13) % experts;
        if (s % TopK == 1) ids[s] = ids[s - 1];  // duplicate experts still occupy distinct slots
    }
    const auto plan = TopK == kTopK ? build_ep6_route_plan(ids.data(), weights.data(), M)
                                   : build_dspark_ep6_route_plan(ids.data(), weights.data(), M);
    constexpr bool peers[kEpRanks] = {true, true, true, true, true, true};
    CHECK(ep6_direct_hits_readable(plan, 0, peers));
    CHECK(plan.n_active_ranks() == (skew ? 1 : kEpRanks));

    b70::PageAlignedBuffer<uint16_t> host_map;
    host_map.resize(slots + 1);
    std::fill_n(host_map.data(), slots + 1, UINT16_MAX);
    pack_ep6_direct_slots<TopK>(plan, [&](int s, uint16_t entry) {
        CHECK(s >= 0 && s < slots && host_map[s] == UINT16_MAX);
        host_map[s] = entry;
    });
    CHECK(host_map[slots] == UINT16_MAX);
    EpDirectSlotMap96 inline_map{};
    if (slots <= kDirectCombineMaxSlots)
        pack_ep6_direct_slots<TopK>(plan, [&](int s, uint16_t entry) { inline_map.set(s, entry); });

    // Walk the original token-major input independently of the rank-major pack.
    std::array<int, kEpRanks> next_hit{};
    for (int s = 0; s < slots; ++s) {
        int rank = 0;
        if constexpr (TopK == kTopK) {
            rank = ids[s] / kExpertsPerRank;
        } else {
            int end = kDsparkRankExperts[0];
            while (ids[s] >= end) end += kDsparkRankExperts.at(++rank);
        }
        CHECK((host_map[s] & 7) == rank);
        CHECK((host_map[s] >> 3) == next_hit[rank]++);
        if (slots <= kDirectCombineMaxSlots) CHECK(inline_map.get(s) == host_map[s]);
    }
}
}  // namespace

int main() try {
    check_flags();
    std::puts("PASS PREPACK_META and EARLY_SLOTMAP: unset=on, 0=off, 1=on");
    for (bool skew : {false, true}) {
        for (int M : {16, 17, 256, 512}) check_map<kTopK>(M, skew);
        for (int M : {32, 33, 512}) check_map<kDsparkTopK>(M, skew);
    }
    std::puts("PASS 14 EP6 slot maps: target and DSpark, 96-slot boundary, duplicates, six ranks and single-rank skew");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
