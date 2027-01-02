// Standalone pure-C++20 CPU unit tests for nemochonk_ep_policy.hpp.
// Zero SYCL, zero GPU, zero external dependencies (stdlib only).
//
// Build & run (from repository root /home/steve/b70-optimization-lab):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iarcane/src/models arcane/tests/test_nemochonk_ep_cpu.cpp -o /tmp/w_ep/test_nemochonk_ep_cpu && /tmp/w_ep/test_nemochonk_ep_cpu

#include "nemochonk_ep_policy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ep = b70::nemochonk::ep;

// ---------------------------------------------------------------------------
// 1. Compile-time POD layout and constant checks
// ---------------------------------------------------------------------------
static_assert(ep::kMaxRanks == 4);
static_assert(ep::kMoeLayers == 28);
static_assert(ep::kExperts == 512);
static_assert(ep::kExpertsUsed == 10);
static_assert(ep::kMaxChunk == 64);
static_assert(ep::kGroupMax == 8);

static_assert(std::is_standard_layout_v<ep::EpExpertJob>);
static_assert(std::is_trivially_copyable_v<ep::EpExpertJob>);
static_assert(sizeof(ep::EpExpertJob) == 12);
static_assert(alignof(ep::EpExpertJob) == 4);
static_assert(offsetof(ep::EpExpertJob, row) == 0);
static_assert(offsetof(ep::EpExpertJob, slot) == 4);
static_assert(offsetof(ep::EpExpertJob, out) == 8);

static_assert(std::is_standard_layout_v<ep::EpExpertGroup>);
static_assert(std::is_trivially_copyable_v<ep::EpExpertGroup>);
static_assert(sizeof(ep::EpExpertGroup) == 12);
static_assert(alignof(ep::EpExpertGroup) == 4);
static_assert(offsetof(ep::EpExpertGroup, slot) == 0);
static_assert(offsetof(ep::EpExpertGroup, job_start) == 4);
static_assert(offsetof(ep::EpExpertGroup, count) == 8);

static_assert(std::is_standard_layout_v<ep::EpPartition>);
static_assert(std::is_trivially_copyable_v<ep::EpPartition>);
static_assert(std::is_standard_layout_v<ep::EpRankPlan>);
static_assert(std::is_trivially_copyable_v<ep::EpRankPlan>);
static_assert(noexcept(std::declval<const ep::EpPartition&>().owner_of(0)));
static_assert(noexcept(std::declval<const ep::EpPartition&>().local_slot(0, 0)));

namespace {

uint64_t g_checks = 0;
uint64_t g_suites = 0;

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            throw std::runtime_error(std::string("CHECK failed at line ") +                  \
                                     std::to_string(__LINE__) + ": " #cond);                 \
        }                                                                                    \
        ++g_checks;                                                                          \
    } while (0)

bool is_empty_plan(const ep::EpRankPlan& p) {
    return p.n_experts == 0 && p.n_jobs == 0 && p.n_groups == 0 && p.groups_at == 0 && p.table_bytes == 0;
}

bool is_empty_partition(const ep::EpPartition& p) {
    for (int r = 0; r < ep::kMaxRanks; ++r) {
        if (p.count[size_t(r)] != 0 || p.begin[size_t(r)] != 0) return false;
    }
    return true;
}

// Reference owner computation straight from the documented [begin, begin + count) contract.
int expected_owner(const ep::EpPartition& p, int expert) {
    for (int r = 0; r < p.world_size && r < ep::kMaxRanks; ++r) {
        if (expert >= p.begin[size_t(r)] && expert < p.begin[size_t(r)] + p.count[size_t(r)]) return r;
    }
    return -1;
}

void check_partition_exact(const ep::EpPartition& p, int ws,
                           std::initializer_list<int> counts,
                           std::initializer_list<int> begins) {
    CHECK(p.world_size == ws);
    CHECK(counts.size() == static_cast<size_t>(ws));
    CHECK(begins.size() == static_cast<size_t>(ws));
    auto it_c = counts.begin();
    auto it_b = begins.begin();
    int sum = 0;
    for (int r = 0; r < ws; ++r, ++it_c, ++it_b) {
        CHECK(p.count[size_t(r)] == *it_c);
        CHECK(p.begin[size_t(r)] == *it_b);
        sum += p.count[size_t(r)];
    }
    CHECK(sum == ep::kExperts);
    for (int r = ws; r < ep::kMaxRanks; ++r) {
        CHECK(p.count[size_t(r)] == 0);
        CHECK(p.begin[size_t(r)] == 0);
    }
}

// Independent reference model of compute_ep_partition's documented even-split-then-spill rule.
std::array<int, ep::kMaxRanks> reference_partition_counts(int ws, const std::array<int, ep::kMaxRanks>& cap) {
    std::array<int, ep::kMaxRanks> out{};
    const int base = ep::kExperts / ws;
    int left = ep::kExperts;
    for (int r = 0; r < ws; ++r) {
        out[size_t(r)] = std::min(cap[size_t(r)], base);
        left -= out[size_t(r)];
    }
    for (int r = 0; r < ws && left > 0; ++r) {
        const int room = cap[size_t(r)] - out[size_t(r)];
        const int take = std::min(left, std::max(0, room));
        out[size_t(r)] += take;
        left -= take;
    }
    CHECK(left == 0);
    return out;
}

// ---------------------------------------------------------------------------
// 1. Runtime layout, constants, defaults
// ---------------------------------------------------------------------------
void test_layout_and_constants() {
    CHECK(ep::EpExpertJob{}.row == 0 && ep::EpExpertJob{}.slot == 0 && ep::EpExpertJob{}.out == 0);
    CHECK(ep::EpExpertGroup{}.slot == 0 && ep::EpExpertGroup{}.job_start == 0 && ep::EpExpertGroup{}.count == 0);
    const ep::EpPartition def{};
    CHECK(def.world_size == 1 && is_empty_partition(def));
    CHECK(is_empty_plan(ep::EpRankPlan{}));
    CHECK(ep::kMoeLayers * ep::kExperts == 14336);
}

// ---------------------------------------------------------------------------
// 2. compute_ep_partition() and owner_of()/local_slot()
// ---------------------------------------------------------------------------
void check_owner_slot_bijection(const ep::EpPartition& p) {
    for (int e = -10; e < ep::kExperts + 10; ++e) {
        const int own = expected_owner(p, e);
        CHECK(p.owner_of(e) == own);
        if (own < 0) {
            CHECK(p.local_slot(0, e) == -1);
            CHECK(p.local_slot(ep::kMoeLayers - 1, e) == -1);
        } else {
            // Out-of-range layers return -1 even for owned experts.
            CHECK(p.local_slot(-1, e) == -1);
            CHECK(p.local_slot(-100, e) == -1);
            CHECK(p.local_slot(ep::kMoeLayers, e) == -1);
            CHECK(p.local_slot(ep::kMoeLayers + 7, e) == -1);
        }
    }

    // Every owned expert on every valid MoE layer maps bijectively into [0, 28 * count[r])
    // and disjointly across all 14,336 (layer, expert) pairs.
    for (int r = 0; r < p.world_size; ++r) {
        const int cr = p.count[size_t(r)];
        std::vector<int> seen_all_slots(size_t(ep::kMoeLayers * cr), 0);
        for (int L = 0; L < ep::kMoeLayers; ++L) {
            std::vector<int> slots_for_layer;
            for (int e = p.begin[size_t(r)]; e < p.begin[size_t(r)] + cr; ++e) {
                CHECK(p.owner_of(e) == r);
                const int s = p.local_slot(L, e);
                CHECK(s >= 0 && s < ep::kMoeLayers * cr);
                CHECK(s == L * cr + (e - p.begin[size_t(r)]));
                slots_for_layer.push_back(s);
                ++seen_all_slots[size_t(s)];
            }
            std::sort(slots_for_layer.begin(), slots_for_layer.end());
            for (int i = 0; i < cr; ++i) {
                CHECK(slots_for_layer[size_t(i)] == L * cr + i);
            }
        }
        for (int i = 0; i < ep::kMoeLayers * cr; ++i) {
            CHECK(seen_all_slots[size_t(i)] == 1);
        }
    }
    // Non-owned out-of-range experts never map to a slot.
    CHECK(p.local_slot(0, -1) == -1);
    CHECK(p.local_slot(0, ep::kExperts) == -1);
}

void test_compute_ep_partition() {
    // W=2 balanced, including oversized capacities that must still give the even split.
    {
        std::string err = "stale error text";
        const int cap[] = {256, 256};
        check_partition_exact(ep::compute_ep_partition(2, cap, &err), 2, {256, 256}, {0, 256});
        CHECK(err.empty());  // success clears a previously set error string
    }
    {
        const int cap[] = {512, 512};
        check_partition_exact(ep::compute_ep_partition(2, cap), 2, {256, 256}, {0, 256});
    }
    // W=2 asymmetric, reverse asymmetric, exact boundaries.
    {
        const int cap[] = {240, 300};
        check_partition_exact(ep::compute_ep_partition(2, cap), 2, {240, 272}, {0, 240});
    }
    {
        const int cap[] = {300, 240};
        check_partition_exact(ep::compute_ep_partition(2, cap), 2, {272, 240}, {0, 272});
    }
    {
        const int cap[] = {0, 512};
        check_partition_exact(ep::compute_ep_partition(2, cap), 2, {0, 512}, {0, 0});
    }
    {
        const int cap[] = {512, 0};
        check_partition_exact(ep::compute_ep_partition(2, cap), 2, {512, 0}, {0, 512});
    }
    // W=4 balanced and asymmetric.
    {
        const int cap[] = {128, 128, 128, 128};
        check_partition_exact(ep::compute_ep_partition(4, cap), 4, {128, 128, 128, 128}, {0, 128, 256, 384});
    }
    {
        const int cap[] = {256, 256, 256, 256};
        check_partition_exact(ep::compute_ep_partition(4, cap), 4, {128, 128, 128, 128}, {0, 128, 256, 384});
    }
    {
        const int cap[] = {80, 150, 200, 200};
        const auto part = ep::compute_ep_partition(4, cap);
        check_partition_exact(part, 4, {80, 150, 154, 128}, {0, 80, 230, 384});
        int sum = 0;
        for (int r = 0; r < 4; ++r) {
            CHECK(part.count[size_t(r)] <= cap[r]);
            sum += part.count[size_t(r)];
            if (r > 0) CHECK(part.begin[size_t(r)] == part.begin[size_t(r - 1)] + part.count[size_t(r - 1)]);
        }
        CHECK(sum == 512);
    }
    // W=4 spill into rank 0 first when rank 0 has spare room.
    {
        const int cap[] = {200, 128, 128, 80};
        check_partition_exact(ep::compute_ep_partition(4, cap), 4, {176, 128, 128, 80}, {0, 176, 304, 432});
    }

    // Invalid arguments: empty partition, non-empty err, no crash with nullptr err.
    const auto expect_fail = [](int ws, const int* cap) {
        std::string err;
        const ep::EpPartition p = ep::compute_ep_partition(ws, cap, &err);
        CHECK(is_empty_partition(p));
        CHECK(p.world_size == 1);  // default EpPartition{} value
        CHECK(!err.empty());
        // Overwrites pre-existing error text rather than appending to it.
        std::string err2 = "old";
        const ep::EpPartition p2 = ep::compute_ep_partition(ws, cap, &err2);
        CHECK(is_empty_partition(p2));
        CHECK(err2 == err);
        // Default nullptr err argument is safe.
        const ep::EpPartition p3 = ep::compute_ep_partition(ws, cap, nullptr);
        CHECK(is_empty_partition(p3));
        const ep::EpPartition p4 = ep::compute_ep_partition(ws, cap);
        CHECK(is_empty_partition(p4));
    };

    {
        const int cap2[] = {256, 256};
        expect_fail(0, cap2);
        expect_fail(1, cap2);
        expect_fail(3, cap2);
        expect_fail(5, cap2);
        expect_fail(-1, cap2);
        expect_fail(2, nullptr);
        expect_fail(4, nullptr);
        // nullptr cap for invalid world_size still fails cleanly.
        expect_fail(0, nullptr);
        expect_fail(3, nullptr);
    }
    {
        const int neg1[] = {-1, 600};
        const int neg2[] = {256, -1};
        const int neg4a[] = {-5, 200, 200, 200};
        const int neg4b[] = {200, 200, 200, -1};
        expect_fail(2, neg1);
        expect_fail(2, neg2);
        expect_fail(4, neg4a);
        expect_fail(4, neg4b);
    }
    {
        const int s1[] = {255, 256};       // sum 511
        const int s2[] = {0, 511};         // sum 511
        const int s3[] = {0, 0};           // sum 0
        const int s4[] = {128, 128, 128, 127};  // sum 511
        const int s5[] = {100, 100, 100, 100};  // sum 400
        const int s6[] = {0, 0, 0, 0};
        expect_fail(2, s1);
        expect_fail(2, s2);
        expect_fail(2, s3);
        expect_fail(4, s4);
        expect_fail(4, s5);
        expect_fail(4, s6);
    }

    // owner_of / local_slot across all 512 experts x all 28 layers on diverse partitions.
    {
        const int cap_bal2[] = {256, 256};
        check_owner_slot_bijection(ep::compute_ep_partition(2, cap_bal2));
        const int cap_asym2[] = {240, 300};
        check_owner_slot_bijection(ep::compute_ep_partition(2, cap_asym2));
        const int cap_rev2[] = {300, 240};
        check_owner_slot_bijection(ep::compute_ep_partition(2, cap_rev2));
        const int cap_b1[] = {0, 512};
        check_owner_slot_bijection(ep::compute_ep_partition(2, cap_b1));
        const int cap_b2[] = {512, 0};
        check_owner_slot_bijection(ep::compute_ep_partition(2, cap_b2));
        const int cap_bal4[] = {128, 128, 128, 128};
        check_owner_slot_bijection(ep::compute_ep_partition(4, cap_bal4));
        const int cap_asym4[] = {80, 150, 200, 200};
        check_owner_slot_bijection(ep::compute_ep_partition(4, cap_asym4));
        // Partition with a zero-count middle rank: that rank owns nothing, begin stays contiguous.
        // cap {128, 0, 384, 0}: base 128 -> init {128, 0, 128, 0}, left 256 spills all to rank 2 -> {128, 0, 384, 0}.
        const int cap_mid0[] = {128, 0, 384, 0};
        const auto pm = ep::compute_ep_partition(4, cap_mid0);
        check_partition_exact(pm, 4, {128, 0, 384, 0}, {0, 128, 128, 512});
        check_owner_slot_bijection(pm);
    }

    // Cross-check all valid sample partitions against an independent reference model of the spill rule.
    const std::array<std::array<int, ep::kMaxRanks>, 8> sample_caps = {{
        {256, 256, 0, 0}, {240, 300, 0, 0}, {300, 240, 0, 0}, {0, 512, 0, 0},
        {128, 128, 128, 128}, {80, 150, 200, 200}, {200, 128, 128, 80}, {128, 0, 384, 0},
    }};
    for (size_t i = 0; i < sample_caps.size(); ++i) {
        const int ws = (i < 4) ? 2 : 4;
        const auto p = ep::compute_ep_partition(ws, sample_caps[i].data());
        const auto ref = reference_partition_counts(ws, sample_caps[i]);
        for (int r = 0; r < ep::kMaxRanks; ++r) CHECK(p.count[size_t(r)] == ref[size_t(r)]);
    }
}

// ---------------------------------------------------------------------------
// 3. plan_ep_layer() helpers and full invariant verification
// ---------------------------------------------------------------------------
struct TableBuffers {
    int M = 0;
    std::array<std::vector<uint8_t>, ep::kMaxRanks> storage;
    std::array<uint8_t*, ep::kMaxRanks> ptrs{};

    explicit TableBuffers(int m, uint8_t fill_byte = 0xAB) : M(m) {
        // Header contract: each host_tables[r] holds M * 10 jobs and as many groups.
        // Exact-sized allocations let ASan catch any write past the documented capacity.
        const size_t bytes = size_t(M) * size_t(ep::kExpertsUsed) * (sizeof(ep::EpExpertJob) + sizeof(ep::EpExpertGroup));
        for (int r = 0; r < ep::kMaxRanks; ++r) {
            storage[size_t(r)].assign(bytes, fill_byte);
            ptrs[size_t(r)] = storage[size_t(r)].data();
        }
    }
};

template <class JobT, class GroupT>
void verify_rank_tables(const int32_t* h_ids, int M, int moe_layer, const ep::EpPartition& part,
                        const std::array<uint8_t*, ep::kMaxRanks>& tables,
                        const std::array<std::vector<uint8_t>, ep::kMaxRanks>* backing,
                        const std::array<ep::EpRankPlan, ep::kMaxRanks>& plans,
                        std::vector<int>& seen_out) {
    std::vector<uint8_t> expected_union_bytes;

    for (int r = 0; r < ep::kMaxRanks; ++r) {
        const ep::EpRankPlan& p = plans[size_t(r)];
        if (r >= part.world_size) {
            CHECK(is_empty_plan(p));
            if (backing) {
                for (const uint8_t b : backing->at(size_t(r))) CHECK(b == 0xAB);
            }
            continue;
        }

        // Build expected per-expert job lists for this rank independently.
        struct ExpectedGroup { int32_t slot, job_start, count; };
        std::vector<JobT> expected_jobs;
        std::vector<ExpectedGroup> expected_groups;
        int expected_experts = 0;
        const int b0 = part.begin[size_t(r)];
        const int cnt = part.count[size_t(r)];
        for (int e = b0; e < b0 + cnt; ++e) {
            std::vector<int> e_jobs;
            for (int j = 0; j < M * ep::kExpertsUsed; ++j) {
                if (h_ids[j] == e) e_jobs.push_back(j);
            }
            if (e_jobs.empty()) continue;
            ++expected_experts;
            CHECK(std::is_sorted(e_jobs.begin(), e_jobs.end()));
            const int32_t slot = static_cast<int32_t>(part.local_slot(moe_layer, e));
            CHECK(slot >= 0 && slot < moe_layer * cnt + cnt);
            CHECK(slot >= moe_layer * cnt && slot < (moe_layer + 1) * cnt);
            for (size_t k = 0; k < e_jobs.size(); ++k) {
                const int j = e_jobs[k];
                // Jobs of one expert ascend by j (out) and row follows j / 10.
                JobT expected_job{};
                // Aggregate init works for both EpExpertJob and custom layout-equivalent PODs.
                expected_job = JobT{j / ep::kExpertsUsed, slot, j};
                expected_jobs.push_back(expected_job);
            }
            const int job_base = static_cast<int>(expected_jobs.size() - e_jobs.size());
            for (size_t s = 0; s < e_jobs.size(); s += size_t(ep::kGroupMax)) {
                const int rem = static_cast<int>(e_jobs.size() - s);
                expected_groups.push_back(ExpectedGroup{slot, job_base + static_cast<int>(s),
                                                       std::min(ep::kGroupMax, rem)});
            }
        }

        const int expected_n_jobs = static_cast<int>(expected_jobs.size());
        const int expected_n_groups = static_cast<int>(expected_groups.size());
        CHECK(p.n_experts == expected_experts);
        CHECK(p.n_jobs == expected_n_jobs);
        CHECK(p.n_groups == expected_n_groups);
        CHECK(p.groups_at == size_t(p.n_jobs) * sizeof(JobT));
        CHECK(p.table_bytes == p.groups_at + size_t(p.n_groups) * sizeof(GroupT));
        CHECK(p.n_jobs <= M * ep::kExpertsUsed);
        CHECK(p.n_groups <= p.n_jobs);

        if (p.n_jobs == 0) {
            CHECK(is_empty_plan(p));
            if (backing) {
                for (const uint8_t b : backing->at(size_t(r))) CHECK(b == 0xAB);
            }
            continue;
        }

        // Decode [jobs | groups] from serialized bytes via memcpy (no alignment/aliasing UB).
        std::vector<JobT> decoded_jobs(size_t(p.n_jobs));
        std::vector<GroupT> decoded_groups(size_t(p.n_groups));
        std::memcpy(decoded_jobs.data(), tables[size_t(r)], size_t(p.n_jobs) * sizeof(JobT));
        std::memcpy(decoded_groups.data(), tables[size_t(r)] + p.groups_at, size_t(p.n_groups) * sizeof(GroupT));

        for (int i = 0; i < p.n_jobs; ++i) {
            const JobT& dj = decoded_jobs[size_t(i)];
            const JobT& ej = expected_jobs[size_t(i)];
            CHECK(std::memcmp(&dj, &ej, sizeof(JobT)) == 0);
            CHECK(dj.row == dj.out / ep::kExpertsUsed);
            CHECK(dj.out >= 0 && dj.out < M * ep::kExpertsUsed);
            const int expected_r = expected_owner(part, h_ids[dj.out]);
            CHECK(expected_r == r);
        }

        int sum_group_count = 0;
        int next_expected_job = 0;
        for (int g = 0; g < p.n_groups; ++g) {
            const GroupT& dg = decoded_groups[size_t(g)];
            CHECK(dg.count >= 1 && dg.count <= ep::kGroupMax);
            CHECK(dg.job_start == next_expected_job);
            CHECK(dg.slot == decoded_jobs[size_t(dg.job_start)].slot);
            for (int k = 0; k < dg.count; ++k) {
                CHECK(dg.job_start + k < p.n_jobs);
                CHECK(decoded_jobs[size_t(dg.job_start + k)].slot == dg.slot);
            }
            sum_group_count += dg.count;
            next_expected_job += dg.count;
            const ExpectedGroup& eg = expected_groups[size_t(g)];
            CHECK(dg.slot == eg.slot && dg.job_start == eg.job_start && dg.count == eg.count);
        }
        CHECK(sum_group_count == p.n_jobs);
        CHECK(next_expected_job == p.n_jobs);

        // Jobs sorted ascending by out within each expert, experts ascending within rank.
        int cur_expert = -1;
        int prev_out_in_expert = -1;
        for (int i = 0; i < p.n_jobs; ++i) {
            const int out = decoded_jobs[size_t(i)].out;
            const int e = h_ids[out];
            if (e != cur_expert) {
                CHECK(e > cur_expert);  // active experts ascend within a rank
                cur_expert = e;
                prev_out_in_expert = out;
            } else {
                CHECK(out > prev_out_in_expert);  // jobs of an expert ascend by out
                prev_out_in_expert = out;
            }
            ++seen_out[size_t(out)];
        }

        // Bytes past table_bytes up to the documented capacity remain untouched.
        if (backing) {
            const auto& raw = backing->at(size_t(r));
            for (size_t off = p.table_bytes; off < raw.size(); ++off) CHECK(raw[off] == 0xAB);
        }
    }
}

void verify_plan_generic(const int32_t* h_ids, int M, int moe_layer, const ep::EpPartition& part,
                         const TableBuffers& bufs, const std::array<ep::EpRankPlan, ep::kMaxRanks>& plans) {
    std::vector<int> seen_out(size_t(M * ep::kExpertsUsed), 0);
    verify_rank_tables<ep::EpExpertJob, ep::EpExpertGroup>(h_ids, M, moe_layer, part, bufs.ptrs, &bufs.storage, plans, seen_out);
    // Every output slot [0, M*10) covered exactly once across all ranks.
    for (int j = 0; j < M * ep::kExpertsUsed; ++j) {
        CHECK(seen_out[size_t(j)] == 1);
    }
}

void run_valid_case(const std::vector<int32_t>& ids, int M, int moe_layer, const ep::EpPartition& part) {
    CHECK(static_cast<int>(ids.size()) == M * ep::kExpertsUsed);
    TableBuffers bufs(M);
    std::array<ep::EpRankPlan, ep::kMaxRanks> plans;
    // Pre-fill with garbage to verify the function initializes all entries.
    for (auto& p : plans) p = ep::EpRankPlan{99, 99, 99, 99, 99};
    ep::plan_ep_layer(ids.data(), M, moe_layer, part, bufs.ptrs, plans);
    verify_plan_generic(ids.data(), M, moe_layer, part, bufs, plans);

    // Same ids produce byte-identical tables and plans.
    TableBuffers bufs2(M, 0xCD);
    std::array<ep::EpRankPlan, ep::kMaxRanks> plans2{};
    ep::plan_ep_layer(ids.data(), M, moe_layer, part, bufs2.ptrs, plans2);
    for (int r = 0; r < ep::kMaxRanks; ++r) {
        CHECK(plans[size_t(r)].n_experts == plans2[size_t(r)].n_experts);
        CHECK(plans[size_t(r)].n_jobs == plans2[size_t(r)].n_jobs);
        CHECK(plans[size_t(r)].n_groups == plans2[size_t(r)].n_groups);
        CHECK(plans[size_t(r)].groups_at == plans2[size_t(r)].groups_at);
        CHECK(plans[size_t(r)].table_bytes == plans2[size_t(r)].table_bytes);
        const size_t nbytes = plans[size_t(r)].table_bytes;
        CHECK(std::memcmp(bufs.storage[size_t(r)].data(), bufs2.storage[size_t(r)].data(), nbytes) == 0);
    }
}

// Random valid 10-distinct-experts-per-row generator restricted to an optional subset pool.
std::vector<int32_t> random_ids(std::mt19937& rng, int M, const std::vector<int32_t>& pool) {
    CHECK(pool.size() >= size_t(ep::kExpertsUsed));
    std::vector<int32_t> ids(size_t(M * ep::kExpertsUsed));
    for (int row = 0; row < M; ++row) {
        std::vector<int32_t> row_experts = pool;
        std::shuffle(row_experts.begin(), row_experts.end(), rng);
        for (int k = 0; k < ep::kExpertsUsed; ++k) {
            ids[size_t(row * ep::kExpertsUsed + k)] = row_experts[size_t(k)];
        }
    }
    return ids;
}

std::vector<int32_t> full_pool() {
    std::vector<int32_t> pool(size_t(ep::kExperts));
    std::iota(pool.begin(), pool.end(), int32_t{0});
    return pool;
}

void test_plan_ep_layer_shapes() {
    std::mt19937 rng(123456789u);
    const int caps_bal2[] = {256, 256};
    const int caps_asym2[] = {240, 300};
    const int caps_bal4[] = {128, 128, 128, 128};
    const int caps_asym4[] = {80, 150, 200, 200};
    const std::array<ep::EpPartition, 4> parts = {
        ep::compute_ep_partition(2, caps_bal2),
        ep::compute_ep_partition(2, caps_asym2),
        ep::compute_ep_partition(4, caps_bal4),
        ep::compute_ep_partition(4, caps_asym4),
    };
    const std::array<int, 3> Ms = {1, 4, 64};
    const std::array<int, 5> layers = {0, 1, 13, 27, 9};
    const auto pool = full_pool();

    for (const auto& part : parts) {
        for (int M : Ms) {
            for (int L : layers) {
                run_valid_case(random_ids(rng, M, pool), M, L, part);
            }
        }
        // Boundary experts 0 and 511 exercised at extreme MoE layers, descending order within rows.
        {
            std::vector<int32_t> ids(size_t(64 * ep::kExpertsUsed));
            for (int row = 0; row < 64; ++row) {
                for (int k = 0; k < ep::kExpertsUsed; ++k) {
                    ids[size_t(row * ep::kExpertsUsed + k)] = int32_t(511 - k - (row % 2 == 0 ? 0 : 50));
                }
            }
            run_valid_case(ids, 64, 27, part);
            const std::vector<int32_t> ids_one_row(ids.begin(), ids.begin() + ep::kExpertsUsed);
            run_valid_case(ids_one_row, 1, 0, part);
        }
    }

    // Custom template JobT / GroupT types (same 12-byte layout, custom field names; GroupT needs .count).
    {
        struct AltJob { int32_t a, b, c; };
        struct AltGroup { int32_t x, y, count; };
        static_assert(sizeof(AltJob) == 12 && sizeof(AltGroup) == 12);
        const auto ids = random_ids(rng, 7, pool);
        TableBuffers bufs(7);
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
        ep::plan_ep_layer<AltJob, AltGroup>(ids.data(), 7, 5, parts[1], bufs.ptrs, plans);
        for (int r = 0; r < parts[1].world_size; ++r) {
            const auto& p = plans[size_t(r)];
            std::vector<AltJob> ajobs(size_t(p.n_jobs));
            std::vector<AltGroup> agroups(size_t(p.n_groups));
            if (p.n_jobs > 0) {
                std::memcpy(ajobs.data(), bufs.ptrs[size_t(r)], size_t(p.n_jobs) * sizeof(AltJob));
                std::memcpy(agroups.data(), bufs.ptrs[size_t(r)] + p.groups_at, size_t(p.n_groups) * sizeof(AltGroup));
                for (int i = 0; i < p.n_jobs; ++i) {
                    CHECK(ajobs[size_t(i)].a == ajobs[size_t(i)].c / 10);
                    CHECK(ajobs[size_t(i)].a >= 0 && ajobs[size_t(i)].a < 7);
                    CHECK(ids[size_t(ajobs[size_t(i)].c)] >= parts[1].begin[size_t(r)]);
                    CHECK(ids[size_t(ajobs[size_t(i)].c)] < parts[1].begin[size_t(r)] + parts[1].count[size_t(r)]);
                }
                int sum_c = 0;
                for (int g = 0; g < p.n_groups; ++g) {
                    CHECK(agroups[size_t(g)].count >= 1 && agroups[size_t(g)].count <= 8);
                    sum_c += agroups[size_t(g)].count;
                }
                CHECK(sum_c == p.n_jobs);
            } else {
                CHECK(p.table_bytes == 0 && p.groups_at == 0);
            }
        }
        // Default template arguments also work with explicit <>.
        TableBuffers bufs_def(7);
        ep::plan_ep_layer<>(ids.data(), 7, 5, parts[1], bufs_def.ptrs, plans);
    }
}

void test_plan_ep_layer_empty_ranks() {
    const int caps_asym2[] = {240, 300};
    const ep::EpPartition p2 = ep::compute_ep_partition(2, caps_asym2);  // {240, 272}
    const int caps_asym4[] = {80, 150, 200, 200};
    const ep::EpPartition p4 = ep::compute_ep_partition(4, caps_asym4);  // {80, 150, 154, 128}

    // W=2: all 10 experts of every row routed to rank 0 -> rank 1 completely empty.
    for (int M : {1, 4, 64}) {
        std::vector<int32_t> ids(size_t(M * ep::kExpertsUsed));
        for (int row = 0; row < M; ++row)
            for (int k = 0; k < ep::kExpertsUsed; ++k)
                ids[size_t(row * 10 + k)] = int32_t(row + k * 17);  // 0..71 < 240
        TableBuffers bufs(M);
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
        ep::plan_ep_layer(ids.data(), M, 3, p2, bufs.ptrs, plans);
        verify_plan_generic(ids.data(), M, 3, p2, bufs, plans);
        CHECK(is_empty_plan(plans[1]));
        CHECK(plans[0].n_experts > 0 && plans[0].n_jobs == M * 10);
        CHECK(plans[3].n_jobs == 0 && plans[2].n_jobs == 0);
    }
    // W=2: all experts routed to rank 1 -> rank 0 empty.
    {
        std::vector<int32_t> ids(640);
        for (int row = 0; row < 64; ++row)
            for (int k = 0; k < 10; ++k)
                ids[size_t(row * 10 + k)] = int32_t(240 + ((row * 10 + k) % 272));  // consecutive mod 272: unique in row
        TableBuffers bufs(64);
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
        ep::plan_ep_layer(ids.data(), 64, 0, p2, bufs.ptrs, plans);
        verify_plan_generic(ids.data(), 64, 0, p2, bufs, plans);
        CHECK(is_empty_plan(plans[0]));
    }
    // W=4: all 10 experts routed to rank 0 -> ranks 1, 2, 3 all empty.
    {
        std::vector<int32_t> ids(40);
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 10; ++k)
                ids[size_t(row * 10 + k)] = int32_t((row + k) % 10);  // 10 fixed experts {0..9} in rotated order
        TableBuffers bufs(4);
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
        ep::plan_ep_layer(ids.data(), 4, 11, p4, bufs.ptrs, plans);
        verify_plan_generic(ids.data(), 4, 11, p4, bufs, plans);
        CHECK(plans[0].n_experts == 10 && plans[0].n_jobs == 40);
        CHECK(is_empty_plan(plans[1]) && is_empty_plan(plans[2]) && is_empty_plan(plans[3]));
    }
    // W=4: all routed to rank 3 -> ranks 0, 1, 2 empty.
    {
        std::vector<int32_t> ids(640);
        const int start = p4.begin[3];
        for (int row = 0; row < 64; ++row) {
            // 10 distinct consecutive experts within [start, start + 128), rotating by row.
            for (int k = 0; k < 10; ++k) ids[size_t(row * 10 + k)] = int32_t(start + ((row * 10 + k) % 128));
        }
        TableBuffers bufs(64);
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
        ep::plan_ep_layer(ids.data(), 64, 27, p4, bufs.ptrs, plans);
        verify_plan_generic(ids.data(), 64, 27, p4, bufs, plans);
        CHECK(plans[3].n_jobs == 640);
        CHECK(is_empty_plan(plans[0]) && is_empty_plan(plans[1]) && is_empty_plan(plans[2]));
    }
    // W=2 boundary partitions where one rank has count=0.
    {
        const int cap_a[] = {0, 512};
        const auto pa = ep::compute_ep_partition(2, cap_a);
        std::vector<int32_t> ids(10);
        for (int k = 0; k < 10; ++k) ids[size_t(k)] = int32_t(k * 50);
        run_valid_case(ids, 1, 0, pa);
        const int cap_b[] = {512, 0};
        const auto pb = ep::compute_ep_partition(2, cap_b);
        run_valid_case(ids, 1, 27, pb);
    }
}

void test_plan_ep_layer_groups_and_reuse() {
    const int caps_asym2[] = {240, 300};
    const ep::EpPartition p2 = ep::compute_ep_partition(2, caps_asym2);
    const int caps_asym4[] = {80, 150, 200, 200};
    const ep::EpPartition p4 = ep::compute_ep_partition(4, caps_asym4);
    const auto pool = full_pool();

    // One hot expert reused once per row across all 64 rows (plus 9 other distinct experts per row):
    // that single expert produces exactly 64 jobs -> 8 groups of count 8 with exact job_start spacing.
    const std::array<int, 5> hot_experts = {0, 79, 239, 240, 511};
    for (const int hot : hot_experts) {
        std::vector<int32_t> ids(size_t(64 * ep::kExpertsUsed));
        for (int row = 0; row < 64; ++row) {
            ids[size_t(row * 10)] = int32_t(hot);
            int placed = 1;
            for (int e = 0; e < ep::kExperts && placed < 10; ++e) {
                if (e == hot) continue;
                // Vary the companion experts per row so jobs of `hot` get scattered `out` indices.
                if ((e + row) % 7 != 0) continue;
                ids[size_t(row * 10 + placed)] = int32_t(e);
                ++placed;
            }
            // Fill any remaining companion slots deterministically with unused experts.
            for (int e = 0; placed < 10 && e < ep::kExperts; ++e) {
                if (e == hot) continue;
                bool dup = false;
                for (int q = 1; q < placed; ++q) if (ids[size_t(row * 10 + q)] == e) dup = true;
                if (!dup) { ids[size_t(row * 10 + placed)] = int32_t(e); ++placed; }
            }
            CHECK(placed == 10);
        }
        for (const auto* part : {&p2, &p4}) {
            TableBuffers bufs(64);
            std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
            ep::plan_ep_layer(ids.data(), 64, 14, *part, bufs.ptrs, plans);
            verify_plan_generic(ids.data(), 64, 14, *part, bufs, plans);

            const int owner = (*part).owner_of(hot);
            CHECK(owner >= 0);
            // Count groups belonging to `hot` on its owner rank: exactly 8 of count 8, contiguous job_start.
            const size_t slot_of_hot = size_t((*part).local_slot(14, hot));
            std::vector<ep::EpExpertGroup> groups(size_t(plans[size_t(owner)].n_groups));
            std::memcpy(groups.data(), bufs.ptrs[size_t(owner)] + plans[size_t(owner)].groups_at,
                        groups.size() * sizeof(ep::EpExpertGroup));
            int hot_groups = 0;
            for (size_t g = 0; g < groups.size(); ++g) {
                if (static_cast<size_t>(groups[g].slot) != slot_of_hot) continue;
                CHECK(groups[g].count == 8);
                ++hot_groups;
            }
            CHECK(hot_groups == 8);
            // Verify exact job_start arithmetic relative to the first hot group.
            bool first_seen = false;
            int first_start = 0;
            int kth = 0;
            for (const auto& g : groups) {
                if (static_cast<size_t>(g.slot) != slot_of_hot) continue;
                if (!first_seen) { first_seen = true; first_start = g.job_start; }
                CHECK(g.job_start == first_start + 8 * kth);
                ++kth;
            }
        }
    }

    // M=64 all 10 slots per row fixed experts? Not allowed (duplicates within a row), but 10 fixed experts
    // reused across all 64 rows (one each per row) gives 10 experts x 64 jobs = 10*8 = 80 groups of 8.
    {
        std::vector<int32_t> ids(size_t(64 * 10));
        for (int row = 0; row < 64; ++row) {
            for (int k = 0; k < 10; ++k) {
                // Rotate expert order by row to test that sorting by expert then j still gives 8 groups per expert.
                ids[size_t(row * 10 + k)] = int32_t((k + row) % 10 + 100);
            }
        }
        run_valid_case(ids, 64, 27, p2);
        run_valid_case(ids, 64, 0, p4);
        TableBuffers bufs(64);
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
        ep::plan_ep_layer(ids.data(), 64, 27, p2, bufs.ptrs, plans);
        for (int r = 0; r < 2; ++r) {
            // Every active expert has 64 jobs -> every group on every active rank has count exactly 8.
            std::vector<ep::EpExpertGroup> groups(size_t(plans[size_t(r)].n_groups));
            if (!groups.empty()) {
                std::memcpy(groups.data(), bufs.ptrs[size_t(r)] + plans[size_t(r)].groups_at,
                            groups.size() * sizeof(ep::EpExpertGroup));
            }
            for (const auto& g : groups) CHECK(g.count == 8);
            CHECK(plans[size_t(r)].n_groups == plans[size_t(r)].n_jobs / 8);
        }
    }
}

void expect_plan_throws(const int32_t* h_ids, int M, int moe_layer, const ep::EpPartition& part,
                        std::array<uint8_t*, ep::kMaxRanks> tables) {
    std::array<ep::EpRankPlan, ep::kMaxRanks> plans;
    for (auto& p : plans) p = ep::EpRankPlan{7, 7, 7, 7, 7};  // sentinel non-empty values
    bool threw_runtime_error = false;
    try {
        ep::plan_ep_layer(h_ids, M, moe_layer, part, tables, plans);
    } catch (const std::runtime_error& e) {
        threw_runtime_error = true;
        CHECK(e.what() != nullptr && std::strlen(e.what()) > 0);
    }
    CHECK(threw_runtime_error);
    for (int r = 0; r < ep::kMaxRanks; ++r) CHECK(is_empty_plan(plans[size_t(r)]));
}

void expect_plan_throws_M(const int32_t* h_ids, int M, int moe_layer, const ep::EpPartition& part) {
    // Backing storage sized to the maximum M=64 contract (or max(1, M)) so invalid M values never OOB-read.
    TableBuffers bufs(64);
    expect_plan_throws(h_ids, M, moe_layer, part, bufs.ptrs);
}

void test_plan_ep_layer_errors() {
    const int caps2[] = {240, 300};
    const ep::EpPartition p2 = ep::compute_ep_partition(2, caps2);
    const int caps4[] = {128, 128, 128, 128};
    const ep::EpPartition p4 = ep::compute_ep_partition(4, caps4);

    // Valid baseline ids for mutation.
    std::vector<int32_t> ids(size_t(64 * 10));
    for (int row = 0; row < 64; ++row)
        for (int k = 0; k < 10; ++k)
            ids[size_t(row * 10 + k)] = int32_t((row * 13 + k * 37) % 512);

    // nullptr h_ids.
    expect_plan_throws_M(nullptr, 1, 0, p2);
    expect_plan_throws_M(nullptr, 64, 27, p4);

    // M out of range: 0, negative, 65, huge.
    for (int bad_M : {0, -1, 65, 100, 100000}) {
        expect_plan_throws_M(ids.data(), bad_M, 0, p2);
        expect_plan_throws_M(ids.data(), bad_M, 0, p4);
    }

    // moe_layer out of range: -1, 28, negative large, large.
    for (int bad_L : {-1, 28, -100, 100}) {
        expect_plan_throws_M(ids.data(), 1, bad_L, p2);
        expect_plan_throws_M(ids.data(), 64, bad_L, p4);
    }

    // expert out of range: -1 and 512 (and far out-of-range values) at various positions.
    for (int bad_e : {-1, 512, -999, 1000000}) {
        for (int pos : {0, 1, 9, 10, 319, 639}) {
            auto bad = ids;
            bad[size_t(pos)] = int32_t(bad_e);
            const int M = (pos >= 10 && pos < 320) ? 32 : ((pos == 639) ? 64 : 1);
            if (pos >= M * 10) continue;
            expect_plan_throws_M(bad.data(), M, 0, p2);
            expect_plan_throws_M(bad.data(), M, 13, p4);
        }
    }

    // Duplicate expert within the same row of 10 (adjacent, far apart, first/last row).
    for (int M : {1, 4, 64}) {
        {
            auto bad = ids;
            bad[size_t(0)] = bad[size_t(9)];  // k=0 and k=9 in row 0
            expect_plan_throws_M(bad.data(), M, 0, p2);
            expect_plan_throws_M(bad.data(), M, 27, p4);
        }
        {
            auto bad = ids;
            const size_t base = size_t(M - 1) * 10;  // last row
            bad[base + 2] = bad[base + 7];
            expect_plan_throws_M(bad.data(), M, 5, p2);
            expect_plan_throws_M(bad.data(), M, 5, p4);
        }
        {
            auto bad = ids;
            const size_t last_pair = size_t(M * 10 - 2);
            bad[last_pair + 1] = bad[last_pair];
            expect_plan_throws_M(bad.data(), M, 27, p2);
        }
    }

    // nullptr host_tables[r] for active ranks on W=2 and W=4.
    for (int r_null = 0; r_null < 4; ++r_null) {
        {
            TableBuffers bufs(4);
            bufs.ptrs[size_t(r_null)] = nullptr;
            if (r_null < 2) expect_plan_throws(ids.data(), 4, 0, p2, bufs.ptrs);
            expect_plan_throws(ids.data(), 4, 0, p4, bufs.ptrs);
        }
    }
    {
        // Ranks >= world_size are never used by W=2: nullptr there is ignored cleanly.
        TableBuffers bufs(4);
        bufs.ptrs[2] = nullptr;
        bufs.ptrs[3] = nullptr;
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans{};
        ep::plan_ep_layer(ids.data(), 4, 0, p2, bufs.ptrs, plans);
        std::vector<int> seen(40, 0);
        verify_rank_tables<ep::EpExpertJob, ep::EpExpertGroup>(ids.data(), 4, 0, p2, bufs.ptrs, &bufs.storage, plans, seen);
        for (int j = 0; j < 40; ++j) CHECK(seen[size_t(j)] == 1);
    }

    // Additional documented error contract: bad part geometry (throws runtime_error, all plans empty).
    {
        ep::EpPartition bad_ws = p2;
        bad_ws.world_size = 3;
        expect_plan_throws_M(ids.data(), 4, 0, bad_ws);
        bad_ws.world_size = 1;
        expect_plan_throws_M(ids.data(), 4, 0, bad_ws);

        ep::EpPartition gap = p2;
        gap.begin[1] += 1;
        expect_plan_throws_M(ids.data(), 4, 0, gap);

        ep::EpPartition short_sum = p2;
        short_sum.count[0] -= 1;
        short_sum.begin[1] -= 1;
        expect_plan_throws_M(ids.data(), 4, 0, short_sum);

        ep::EpPartition neg_count = p2;
        neg_count.count[0] = -1;
        expect_plan_throws_M(ids.data(), 4, 0, neg_count);
    }
}

void test_plan_ep_layer_stress() {
    std::mt19937 rng(0xC0FFEE42u);
    const auto pool = full_pool();

    for (int iter = 0; iter < 200; ++iter) {
        const int ws = (iter % 2 == 0) ? 2 : 4;
        const int base = ep::kExperts / ws;
        std::array<int, ep::kMaxRanks> cap{};
        // Generate varied capacities summing to >= 512 with realistic and skewed shapes.
        for (int attempt = 0; attempt < 100; ++attempt) {
            int sum = 0;
            for (int r = 0; r < ws; ++r) {
                const int lo = (iter % 5 == 0) ? 0 : std::max(0, base - 80);
                const int hi = base + (iter % 3 == 0 ? 250 : 90);
                cap[size_t(r)] = std::uniform_int_distribution<int>(lo, hi)(rng);
                sum += cap[size_t(r)];
            }
            if (sum >= ep::kExperts) break;
        }
        const ep::EpPartition part = ep::compute_ep_partition(ws, cap.data());
        // Sanity check partition preconditions (skip only if random caps failed to sum >= 512 in 100 tries, which never happens).
        CHECK(!is_empty_partition(part));
        int cap_sum = 0;
        for (int r = 0; r < ws; ++r) cap_sum += cap[size_t(r)];
        CHECK(cap_sum >= ep::kExperts);

        const int M = std::uniform_int_distribution<int>(1, 64)(rng);
        const int L = std::uniform_int_distribution<int>(0, ep::kMoeLayers - 1)(rng);

        std::vector<int32_t> ids;
        const int mode = iter % 5;
        if (mode == 0) {
            ids = random_ids(rng, M, pool);
        } else if (mode == 1) {
            // Hot pool of 12 experts: many repeated experts across rows, heavy group chunking.
            std::vector<int32_t> small_pool;
            std::vector<int32_t> shuffled = pool;
            std::shuffle(shuffled.begin(), shuffled.end(), rng);
            for (int i = 0; i < 12; ++i) small_pool.push_back(shuffled[size_t(i)]);
            ids = random_ids(rng, M, small_pool);
        } else if (mode == 2) {
            // Concentrated on one rank's owned range (if it owns >= 10 experts, else full pool).
            const int r = (iter / 2) % ws;
            std::vector<int32_t> rpool;
            for (int e = part.begin[size_t(r)]; e < part.begin[size_t(r)] + part.count[size_t(r)]; ++e)
                rpool.push_back(int32_t(e));
            if (rpool.size() >= 10) ids = random_ids(rng, M, rpool);
            else ids = random_ids(rng, M, pool);
        } else if (mode == 3) {
            // Single fixed expert reused once per row, 9 random companions.
            ids.resize(size_t(M * 10));
            const int hot = std::uniform_int_distribution<int>(0, 511)(rng);
            for (int row = 0; row < M; ++row) {
                ids[size_t(row * 10)] = int32_t(hot);
                std::vector<int32_t> comp;
                comp.reserve(10);
                std::uniform_int_distribution<int> dist(0, 511);
                while (comp.size() < 9) {
                    const int e = dist(rng);
                    if (e == hot) continue;
                    if (std::find(comp.begin(), comp.end(), e) != comp.end()) continue;
                    comp.push_back(e);
                }
                for (int k = 0; k < 9; ++k) ids[size_t(row * 10 + 1 + k)] = comp[size_t(k)];
            }
        } else {
            // Permuted row order of consecutive expert blocks + boundary experts mixed in.
            ids.resize(size_t(M * 10));
            for (int row = 0; row < M; ++row) {
                const int start = std::uniform_int_distribution<int>(0, 502)(rng);
                std::vector<int32_t> row_e;
                for (int k = 0; k < 10; ++k) row_e.push_back(int32_t(start + k));
                std::shuffle(row_e.begin(), row_e.end(), rng);
                for (int k = 0; k < 10; ++k) ids[size_t(row * 10 + k)] = row_e[size_t(k)];
            }
        }
        run_valid_case(ids, M, L, part);
    }
}

}  // namespace

int main() {
    try {
        const auto run_suite = [](const char* name, void (*fn)()) {
            fn();
            ++g_suites;
            std::cout << "[PASS] " << name << " (cumulative checks: " << g_checks << ")\n";
        };

        run_suite("layout_and_constants", test_layout_and_constants);
        run_suite("compute_ep_partition", test_compute_ep_partition);
        run_suite("plan_ep_layer_shapes", test_plan_ep_layer_shapes);
        run_suite("plan_ep_layer_empty_ranks", test_plan_ep_layer_empty_ranks);
        run_suite("plan_ep_layer_groups_and_reuse", test_plan_ep_layer_groups_and_reuse);
        run_suite("plan_ep_layer_errors", test_plan_ep_layer_errors);
        run_suite("plan_ep_layer_stress_200", test_plan_ep_layer_stress);

        std::cout << "ALL PASSED: " << g_suites << " test suites, " << g_checks << " checks passed (0 failures)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST FAILURE: " << e.what() << " (after " << g_checks << " successful checks)\n";
        return 1;
    }
}
