#pragma once
// nemochonk_ep_policy.hpp — which card owns which expert, and the per-card tables of one MoE step (NemoChonk on 2 or 4 cards).
//
// Host only: C++20 standard library, no SYCL, no environment. nemochonk_graph.hpp uses it as it is; a plain g++ test can too.
//
// Every card r owns experts [begin[r], begin[r] + count[r]) of each of the 28 MoE layers. Its device buffer holds them as
// [28][count[r]] slots, so all 14,336 experts are on some card and nothing is ever looked up, evicted or copied.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace b70::nemochonk::ep {

inline constexpr int kMaxRanks = 4;
inline constexpr int kMoeLayers = 28;
inline constexpr int kExperts = 512;
inline constexpr int kExpertsUsed = 10;
inline constexpr int kMaxChunk = 64;
inline constexpr int kGroupMax = 8;

// The layouts of nemochonk::ExpertJob and nemochonk::ExpertGroup, which need SYCL headers. nemochonk_graph.hpp compares them.
struct EpExpertJob {
    int32_t row = 0, slot = 0, out = 0;
};
struct EpExpertGroup {
    int32_t slot = 0, job_start = 0, count = 0;
};
static_assert(sizeof(EpExpertJob) == 12 && sizeof(EpExpertGroup) == 12);

struct EpPartition {
    int world_size = 1;
    std::array<int, kMaxRanks> begin{}, count{};

    // The rank that owns expert e, or -1.
    int owner_of(int expert) const noexcept {
        for (int r = 0; r < std::min(world_size, kMaxRanks); ++r)
            if (expert >= begin[size_t(r)] && expert - begin[size_t(r)] < count[size_t(r)]) return r;
        return -1;
    }
    // The slot of an expert in the buffer of its owner, or -1.
    int local_slot(int moe_layer, int expert) const noexcept {
        const int r = owner_of(expert);
        if (r < 0 || moe_layer < 0 || moe_layer >= kMoeLayers) return -1;
        return moe_layer * count[size_t(r)] + (expert - begin[size_t(r)]);
    }
};

// cap_per_layer[r]: experts of each layer rank r has room for. An even split where it fits; what a card cannot hold goes to the ranks with
// room left, in rank order. An empty partition (all counts 0) and *err when the cards together are too small or an argument is wrong.
inline EpPartition compute_ep_partition(int world_size, const int* cap_per_layer, std::string* err = nullptr) {
    const auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return EpPartition{};
    };
    if (err) err->clear();
    if (world_size != 2 && world_size != 4)
        return fail("expert-parallel needs 2 or 4 cards (got " + std::to_string(world_size) + ")");
    if (!cap_per_layer) return fail("no per-card expert capacities");
    std::string caps;
    for (int r = 0; r < world_size; ++r) caps += (r ? ", " : "") + std::to_string(cap_per_layer[r]);
    for (int r = 0; r < world_size; ++r)
        if (cap_per_layer[r] < 0) return fail("negative expert capacity (experts per layer by rank: " + caps + ")");

    EpPartition p;
    p.world_size = world_size;
    const int base = kExperts / world_size;
    int left = kExperts;
    for (int r = 0; r < world_size; ++r) {
        p.count[size_t(r)] = std::min(cap_per_layer[r], base);
        left -= p.count[size_t(r)];
    }
    for (int r = 0; r < world_size && left > 0; ++r) {
        const int more = std::min(left, cap_per_layer[r] - p.count[size_t(r)]);
        p.count[size_t(r)] += more;
        left -= more;
    }
    if (left != 0)
        return fail("the cards have room for " + std::to_string(kExperts - left) + " of " + std::to_string(kExperts) +
                    " experts per layer (by rank: " + caps + "; " + std::to_string(kExperts) + " needed in total)");
    for (int r = 1; r < world_size; ++r) p.begin[size_t(r)] = p.begin[size_t(r) - 1] + p.count[size_t(r) - 1];
    return p;
}

// What one rank runs in one MoE step. Its table is [jobs | groups].
struct EpRankPlan {
    int n_experts = 0, n_jobs = 0, n_groups = 0;
    size_t groups_at = 0, table_bytes = 0;
};

// h_ids [M][10]: the routed experts. Writes the table of every rank to host_tables[r], which must hold M * 10 jobs and as many groups.
// Experts ascend within a rank and the jobs of an expert ascend in j, whatever the ids look like: the same ids give the same bytes.
// Throws std::runtime_error, with every plan empty, for a bad argument, an id outside [0, 512) or an id twice in a row of ten.
template <class JobT = EpExpertJob, class GroupT = EpExpertGroup>
inline void plan_ep_layer(const int32_t* h_ids, int M, int moe_layer, const EpPartition& part,
                          const std::array<uint8_t*, kMaxRanks>& host_tables, std::array<EpRankPlan, kMaxRanks>& out_plans) {
    static_assert(sizeof(JobT) == 12 && sizeof(GroupT) == 12);
    static_assert(std::is_trivially_copyable_v<JobT> && std::is_trivially_copyable_v<GroupT>);
    out_plans.fill(EpRankPlan{});
    const auto require = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("NemoChonk: expert plan: ") + what);
    };
    require(h_ids != nullptr, "no routed ids");
    require(M >= 1 && M <= kMaxChunk, "the chunk must hold 1..64 rows");
    require(moe_layer >= 0 && moe_layer < kMoeLayers, "MoE layer out of range");
    require(part.world_size == 2 || part.world_size == 4, "2 or 4 ranks needed");
    int owned = 0;
    for (int r = 0; r < part.world_size; ++r) {
        require(part.count[size_t(r)] >= 0 && part.begin[size_t(r)] == owned, "the ranks do not cover the experts one after another");
        owned += part.count[size_t(r)];
        require(host_tables[size_t(r)] != nullptr, "a rank has no table");
    }
    require(owned == kExperts, "the ranks do not own every expert once");

    constexpr int kMaxJobs = kMaxChunk * kExpertsUsed;
    std::array<int, kExperts> first_job;   // of each expert, then on through next_job. -1 ends a list
    std::array<int, kMaxJobs> next_job;
    first_job.fill(-1);
    for (int j = M * kExpertsUsed - 1; j >= 0; --j) {   // backwards, so that every list ascends
        const int e = h_ids[j];
        // The router marks a row without a finite ranking with ids of -1.
        if (e < 0 || e >= kExperts || (first_job[size_t(e)] >= 0 && first_job[size_t(e)] / kExpertsUsed == j / kExpertsUsed))
            throw std::runtime_error("NemoChonk: invalid routed expert " + std::to_string(e) + " (non-finite router output?)");
        next_job[size_t(j)] = first_job[size_t(e)];
        first_job[size_t(e)] = j;
    }

    // Nothing below can fail, so a caller never sees half a plan.
    std::array<GroupT, kMaxJobs> groups;
    for (int r = 0; r < part.world_size; ++r) {
        uint8_t* const host = host_tables[size_t(r)];
        EpRankPlan p;
        const int end = part.begin[size_t(r)] + part.count[size_t(r)];
        for (int e = part.begin[size_t(r)]; e < end; ++e) {
            if (first_job[size_t(e)] < 0) continue;
            ++p.n_experts;
            const int32_t slot = part.local_slot(moe_layer, e);
            int in_group = kGroupMax;   // full: the first job opens a group
            for (int j = first_job[size_t(e)]; j >= 0; j = next_job[size_t(j)], ++p.n_jobs) {
                const JobT one{j / kExpertsUsed, slot, j};
                std::memcpy(host + size_t(p.n_jobs) * sizeof one, &one, sizeof one);
                if (in_group == kGroupMax) {
                    groups[size_t(p.n_groups++)] = GroupT{slot, p.n_jobs, 0};
                    in_group = 0;
                }
                groups[size_t(p.n_groups - 1)].count = ++in_group;
            }
        }
        p.groups_at = size_t(p.n_jobs) * sizeof(JobT);
        p.table_bytes = p.groups_at + size_t(p.n_groups) * sizeof(GroupT);
        std::memcpy(host + p.groups_at, groups.data(), size_t(p.n_groups) * sizeof(GroupT));
        out_plans[size_t(r)] = p;
    }
}

}  // namespace b70::nemochonk::ep
