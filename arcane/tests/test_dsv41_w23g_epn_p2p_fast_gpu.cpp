// Wave-23G Track B (Z207): Dsv41EpComm (EP-N) fast path gate for B70_DSV41_EPN_FAST.
//
// Host part (always, also under -DB70_SHARED_HOST_ONLY): B70_DSV41_EPN_FAST parsing, the shared direct slot-map
// encoding (rank | hit << 3) against every EpNRoutePlan hit, the 96 / 97 slot boundary, missing slots, the
// 13-bit (8192) hit guard, the rank / staged-edge guards, EP6 helper continuity, and a host replica of the direct
// combine (slot-map decode, left-to-right FP32) memcmp == 0 against combine_ep6_slots_cpu /
// combine_dspark_ep6_slots_cpu on the gathered slots.
//
// GPU part (SYCL build; the runner pins Card 4 with ZE_AFFINITY_MASK=4): one device, n = 2, 4, 6 in-order rank
// queues. Every topology builds a B70_DSV41_EPN_FAST=1 and a =0 communicator and runs the same exchanges on
// both: M = 1, 6, 8, 16, 17, 64, TopK 6 (exchange_moe) and 3 (exchange_dspark), shexp on / null, four routing
// patterns, with and without on_owner_after_fanout. Each output is memcmp == 0 against the other communicator
// and against the CPU combine. Topologies: shared context (Auto, all edges P2P), Off (all staged), a mixed
// context set (partial P2P) and sequential ranks; plus the 8190 / 8196 hit boundary (direct map vs gather).
#include "runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ep = b70::dsv41_ep;
using ep::EpNRoutePlan;
using ep::EpRankHit;
using ep::Dsv41PlacementPlan;
constexpr int D = ep::kEmbd;

long g_checks = 0;
int g_fail = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            ++g_fail;                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                           \
    } while (0)

template <class E, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return int(next() % uint64_t(n)); }
    // Wide exponent range so any reordered sum changes bits; occasional signed zeros.
    float wide() {
        const uint64_t r = next();
        if ((r & 63u) == 0) return (r & 64u) ? -0.0f : 0.0f;
        const float mant = 1.0f + float((r >> 8) & 0xFFFFu) / 65536.0f;
        const int ex = int((r >> 24) % 25u) - 12;
        return ((r >> 40) & 1u ? -mant : mant) * std::ldexp(1.0f, ex);
    }
};

// Exactly representable per-expert scale; the expert value is (x * weight) * scale (two IEEE multiplies, no add,
// so no contraction can differ between host and device).
float expert_scale(int global_expert) { return 1.0f + float(global_expert % 64) / 64.0f; }

const std::array<int, ep::kMaxEpRanks + 1>& offsets(const Dsv41PlacementPlan& p, bool dspark) {
    return dspark ? p.dspark_exp_offset : p.target_exp_offset;
}

// Routing patterns: 0 spread over all ranks, 1 one hot peer (owner and others inactive), 2 owner + next rank,
// 3 spread over every rank except the owner.
std::vector<int32_t> make_ids(const Dsv41PlacementPlan& p, bool dspark, int M, int pattern, int owner, SplitMix64& rng) {
    const int n = p.n_ranks, top_k = dspark ? ep::kDsparkTopK : ep::kTopK;
    const auto& off = offsets(p, dspark);
    std::vector<int32_t> ids(size_t(M) * top_k);
    for (size_t i = 0; i < ids.size(); ++i) {
        int r = 0;
        switch (pattern) {
            case 0: r = rng.below(n); break;
            case 1: r = (owner + 1) % n; break;
            case 2: r = (i & 1) ? (owner + 1) % n : owner; break;
            default: r = n == 1 ? 0 : (owner + 1 + rng.below(n - 1)) % n; break;
        }
        const int cnt = off[size_t(r) + 1] - off[size_t(r)];
        ids[i] = off[size_t(r)] + rng.below(cnt);
    }
    return ids;
}

std::vector<float> make_wide(SplitMix64& rng, size_t n) {
    std::vector<float> v(n);
    for (auto& f : v) f = rng.wide();
    return v;
}

// CPU reference: per token, slot rows in (token, slot) order folded by the shipped CPU combine.
template <int TopK>
void cpu_reference(const float* x, const int32_t* ids, const float* w, const float* shexp, float* out, int M) {
    std::vector<float> slots(static_cast<size_t>(TopK) * D);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < TopK; ++k) {
            const float wk = w[size_t(m) * TopK + k], sc = expert_scale(ids[size_t(m) * TopK + k]);
            for (int d = 0; d < D; ++d) slots[size_t(k) * D + d] = (x[size_t(m) * D + d] * wk) * sc;
        }
        const float* sh = shexp ? shexp + size_t(m) * D : nullptr;
        if constexpr (TopK == ep::kTopK) ep::combine_ep6_slots_cpu(slots.data(), sh, out + size_t(m) * D, 1);
        else ep::combine_dspark_ep6_slots_cpu(slots.data(), sh, out + size_t(m) * D, 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host checks
// ---------------------------------------------------------------------------------------------------------------
int g_env_cases = 0, g_map_cases = 0, g_replica_cases = 0, g_guard_cases = 0;

void test_env() {
    const char* name = "B70_DSV41_EPN_FAST";
    const char* saved = std::getenv(name);
    const std::string keep = saved ? saved : "";
    unsetenv(name);
    const bool unset = ep::epn_fast_from_env();
    setenv(name, "0", 1);
    const bool zero = ep::epn_fast_from_env();
    setenv(name, "1", 1);
    const bool one = ep::epn_fast_from_env();
    setenv(name, "yes", 1);
    const bool invalid = ep::epn_fast_from_env();
    setenv(name, "", 1);
    const bool empty = ep::epn_fast_from_env();
    setenv(name, "00", 1);
    const bool zz = ep::epn_fast_from_env();
    // Same contract as B70_DSV41_EPN_PARALLEL_RANKS / env_flag_on_default_true: only the exact string "0" disables.
    CHECK(unset && !zero && one && invalid && empty && zz);
    setenv(name, "0", 1);
    CHECK(!ep::env_flag_on_default_true(name));
    if (saved) setenv(name, keep.c_str(), 1);
    else unsetenv(name);
    g_env_cases = 6;
    std::printf("ENV B70_DSV41_EPN_FAST unset=%d 0=%d 1=%d yes=%d empty=%d 00=%d\n", int(unset), int(zero), int(one),
                int(invalid), int(empty), int(zz));
}

// Decode every slot of the map and check it names exactly the plan hit for that slot.
template <int TopK>
bool map_matches_plan(const EpNRoutePlan& plan, const uint16_t* map, size_t slots) {
    std::vector<int> seen(slots, 0);
    for (size_t s = 0; s < slots; ++s) {
        const uint16_t e = map[s];
        if (e == ep::kEmptyDirectSlot) continue;
        const int r = int(e & 7u);
        const size_t j = size_t(e >> 3);
        if (r >= plan.n_ranks || j >= plan.rank_hits[size_t(r)].size() || j >= 8192) return false;
        const EpRankHit& h = plan.rank_hits[size_t(r)][j];
        if (size_t(h.token_idx) * TopK + size_t(h.slot_idx) != s) return false;
        ++seen[s];
    }
    size_t filled = 0;
    for (int v : seen) filled += size_t(v);
    return filled == plan.total_hits();
}

// Host replica of Dsv41EpDirectCombine*: decode the map, read hit rows, fold left to right, + shexp or + 0.0f.
template <int TopK>
void direct_replica(const uint16_t* map, const std::array<std::vector<float>, ep::kMaxEpRanks>& rank_rows,
                    const float* shexp, float* out, int M) {
    std::vector<float> slots(static_cast<size_t>(TopK) * D);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < TopK; ++k) {
            const uint16_t e = map[size_t(m) * TopK + k];
            for (int d = 0; d < D; ++d)
                slots[size_t(k) * D + d] =
                    e == ep::kEmptyDirectSlot ? 0.0f : rank_rows[e & 7u][size_t(e >> 3) * D + size_t(d)];
        }
        const float* sh = shexp ? shexp + size_t(m) * D : nullptr;
        if constexpr (TopK == ep::kTopK) ep::combine_ep6_slots_cpu(slots.data(), sh, out + size_t(m) * D, 1);
        else ep::combine_dspark_ep6_slots_cpu(slots.data(), sh, out + size_t(m) * D, 1);
    }
}

// Gather path replica: memset 0, copy hit rows to their slots, combine.
template <int TopK>
void gather_replica(const EpNRoutePlan& plan, const std::array<std::vector<float>, ep::kMaxEpRanks>& rank_rows,
                    const float* shexp, float* out, int M) {
    std::vector<float> gather(size_t(M) * TopK * D, 0.0f);
    for (int r = 0; r < plan.n_ranks; ++r) {
        const auto& hits = plan.rank_hits[size_t(r)];
        for (size_t j = 0; j < hits.size(); ++j)
            std::memcpy(gather.data() + (size_t(hits[j].token_idx) * TopK + size_t(hits[j].slot_idx)) * D,
                        rank_rows[size_t(r)].data() + j * D, size_t(D) * sizeof(float));
    }
    if constexpr (TopK == ep::kTopK) ep::combine_ep6_slots_cpu(gather.data(), shexp, out, M);
    else ep::combine_dspark_ep6_slots_cpu(gather.data(), shexp, out, M);
}

template <int TopK>
void check_plan_maps(const Dsv41PlacementPlan& place, int M, int pattern, int owner, SplitMix64& rng, bool drop) {
    constexpr bool dspark = TopK == ep::kDsparkTopK;
    const auto ids = make_ids(place, dspark, M, pattern, owner, rng);
    const auto w = make_wide(rng, ids.size());
    EpNRoutePlan plan = ep::build_epn_route_plan(place, ids.data(), w.data(), M, dspark);
    if (drop) {  // missing slots: remove every third hit of the first active rank (rank-local order kept)
        for (auto& hits : plan.rank_hits) {
            if (hits.empty()) continue;
            std::vector<EpRankHit> kept;
            for (size_t j = 0; j < hits.size(); ++j)
                if (j % 3 != 1) kept.push_back(hits[j]);
            hits = kept;
            break;
        }
    }
    const size_t slots = size_t(M) * TopK;
    std::vector<uint16_t> map(slots, 0x1234u);
    ep::build_direct_slot_map<TopK>(plan, slots, map.data());
    CHECK(map_matches_plan<TopK>(plan, map.data(), slots));
    if (drop) CHECK(size_t(std::count(map.begin(), map.end(), ep::kEmptyDirectSlot)) == slots - plan.total_hits());
    else CHECK(std::count(map.begin(), map.end(), ep::kEmptyDirectSlot) == 0);
    if (ep::epn_direct_inline_map(slots)) {
        const ep::EpDirectSlotMap96 m96 = ep::build_direct_slot_map96<TopK>(plan, slots);
        bool same = true;
        for (size_t s = 0; s < slots; ++s) same &= m96.get(int(s)) == map[s];
        CHECK(same);
    } else {
        CHECK(throws<std::invalid_argument>([&] { (void)ep::build_direct_slot_map96<TopK>(plan, slots); }));
    }
    // EP6 shared packer continuity: pack_ep6_direct_slots over the same EpNRoutePlan writes the same entries.
    std::vector<uint16_t> packed(slots, ep::kEmptyDirectSlot);
    ep::pack_ep6_direct_slots<TopK>(plan, [&](int s, uint16_t e) { packed[size_t(s)] = e; });
    CHECK(packed == map);
    ++g_map_cases;

    // Replica parity: hit rows (x * w) * scale per rank, direct decode vs gather, memcmp == 0.
    const auto x = make_wide(rng, size_t(M) * D);
    const auto sh = make_wide(rng, size_t(M) * D);
    const auto& off = offsets(place, dspark);
    std::array<std::vector<float>, ep::kMaxEpRanks> rows;
    for (int r = 0; r < place.n_ranks; ++r) {
        const auto& hits = plan.rank_hits[size_t(r)];
        rows[size_t(r)].resize(hits.size() * D);
        for (size_t j = 0; j < hits.size(); ++j) {
            const float sc = expert_scale(off[size_t(r)] + hits[j].local_expert);
            for (int d = 0; d < D; ++d)
                rows[size_t(r)][j * D + size_t(d)] = (x[size_t(hits[j].token_idx) * D + size_t(d)] * hits[j].weight) * sc;
        }
    }
    for (bool with_sh : {true, false}) {
        std::vector<float> a(size_t(M) * D), b(size_t(M) * D, 1.0f);
        direct_replica<TopK>(map.data(), rows, with_sh ? sh.data() : nullptr, a.data(), M);
        gather_replica<TopK>(plan, rows, with_sh ? sh.data() : nullptr, b.data(), M);
        CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        if (!drop) {
            std::vector<float> c(size_t(M) * D);
            cpu_reference<TopK>(x.data(), ids.data(), w.data(), with_sh ? sh.data() : nullptr, c.data(), M);
            CHECK(std::memcmp(a.data(), c.data(), a.size() * sizeof(float)) == 0);
        }
        ++g_replica_cases;
    }
}

void test_maps() {
    SplitMix64 rng{0x23A7u};
    for (int n = 1; n <= ep::kEpRanks; ++n) {
        const auto place = Dsv41PlacementPlan::make_uniform(n);
        int idx = 0;
        for (int M : {1, 6, 8, 16, 17, 32, 33, 64}) {
            for (int pattern = 0; pattern < 4; ++pattern) {
                const int owner = idx++ % n;
                check_plan_maps<ep::kTopK>(place, M, pattern, owner, rng, false);
                check_plan_maps<ep::kDsparkTopK>(place, M, pattern, owner, rng, false);
                if (pattern == 0) {
                    check_plan_maps<ep::kTopK>(place, M, pattern, owner, rng, true);
                    check_plan_maps<ep::kDsparkTopK>(place, M, pattern, owner, rng, true);
                }
            }
        }
    }
    // The inline / uploaded boundary: 96 slots stay inline (M = 16 x 6, M = 32 x 3); 97 never builds a 96 map.
    CHECK(ep::epn_direct_inline_map(96) && !ep::epn_direct_inline_map(97) && ep::epn_direct_inline_map(0));
    const auto place2 = Dsv41PlacementPlan::make_uniform(2);
    for (int M : {16, 17}) {
        std::vector<int32_t> ids(size_t(M) * ep::kTopK);
        std::vector<float> w(ids.size(), 1.0f);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = int32_t(i % ep::kTotalExperts);
        const auto plan = ep::build_epn_route_plan(place2, ids.data(), w.data(), M, false);
        const size_t slots = size_t(M) * ep::kTopK;
        CHECK(ep::epn_direct_inline_map(slots) == (M == 16));
        if (M == 16) {
            const auto m96 = ep::build_direct_slot_map96<ep::kTopK>(plan, 96);
            CHECK(m96.get(95) != ep::kEmptyDirectSlot);
            CHECK(throws<std::invalid_argument>([&] { (void)ep::build_direct_slot_map96<ep::kTopK>(plan, 97); }));
        } else {
            CHECK(throws<std::invalid_argument>([&] { (void)ep::build_direct_slot_map96<ep::kTopK>(plan, slots); }));
        }
        // A map shorter than the plan's slots is rejected, never written past its end.
        std::vector<uint16_t> small(slots - 1);
        CHECK(throws<std::invalid_argument>([&] { ep::build_direct_slot_map<ep::kTopK>(plan, slots - 1, small.data()); }));
    }
    {
        std::vector<int32_t> ids(size_t(32) * ep::kDsparkTopK);
        std::vector<float> w(ids.size(), 0.5f);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = int32_t(i % ep::kDsparkTotalExperts);
        const auto plan = ep::build_epn_route_plan(place2, ids.data(), w.data(), 32, true);
        CHECK(ep::epn_direct_inline_map(96));
        const auto m96 = ep::build_direct_slot_map96<ep::kDsparkTopK>(plan, 96);
        CHECK(m96.get(0) != ep::kEmptyDirectSlot && m96.get(95) != ep::kEmptyDirectSlot);
    }
    std::printf("SLOTMAP cases=%d replica_cases=%d boundary=96/97 missing_slots=PASS\n", g_map_cases, g_replica_cases);
}

EpNRoutePlan synthetic_plan(int n, int M, int top_k, const std::array<size_t, ep::kMaxEpRanks>& counts) {
    EpNRoutePlan p;
    p.M = M;
    p.n_ranks = n;
    p.top_k = top_k;
    int slot = 0;
    for (int r = 0; r < ep::kMaxEpRanks; ++r)
        for (size_t j = 0; j < counts[size_t(r)]; ++j, ++slot)
            p.rank_hits[size_t(r)].push_back(EpRankHit{slot / top_k, slot % top_k, 0, 1.0f});
    return p;
}

void test_guards() {
    bool all[ep::kMaxEpRanks];
    std::fill_n(all, ep::kMaxEpRanks, true);
    // 13-bit hit index: 8192 hits (indices 0..8191) pass, 8193 fall back to the gather path, on a peer or the owner.
    {
        const auto ok = synthetic_plan(2, 1366, 6, {4, 8192});
        const auto bad = synthetic_plan(2, 1366, 6, {4, 8193});
        const auto bad_owner = synthetic_plan(2, 1366, 6, {8193, 1});
        CHECK(ep::epn_direct_combine_ok(ok, 2, 0, all));
        CHECK(!ep::epn_direct_combine_ok(bad, 2, 0, all));
        CHECK(!ep::epn_direct_combine_ok(bad_owner, 2, 0, all));
        CHECK(ep::ep6_direct_hits_readable(ok, 0, all) && !ep::ep6_direct_hits_readable(bad, 0, all));
        // The real route plan reaches the bound through one hot rank: 1365 x 6 = 8190 hits vs 1366 x 6 = 8196.
        const auto place = Dsv41PlacementPlan::make_uniform(2);
        for (int M : {513, 1023, 1024, 1365, 1366}) {
            std::vector<int32_t> ids(size_t(M) * ep::kTopK, place.target_exp_offset[1]);
            std::vector<float> w(ids.size(), 1.0f);
            const auto plan = ep::build_epn_route_plan(place, ids.data(), w.data(), M, false);
            CHECK(ep::epn_direct_combine_ok(plan, 2, 0, all) == (M <= 1365));
            if (M <= 1365) {
                std::vector<uint16_t> map(size_t(M) * ep::kTopK);
                ep::build_direct_slot_map<ep::kTopK>(plan, map.size(), map.data());
                CHECK(map.back() == uint16_t(1u | ((map.size() - 1) << 3)));
            }
        }
        g_guard_cases += 10;
    }
    // Staged owner<-peer edges: an active staged peer blocks the direct combine, an inactive one does not.
    {
        bool row[ep::kMaxEpRanks];
        std::fill_n(row, ep::kMaxEpRanks, true);
        row[2] = false;  // owner 0 cannot read rank 2
        CHECK(!ep::epn_direct_combine_ok(synthetic_plan(4, 4, 6, {6, 6, 6, 6}), 4, 0, row));
        CHECK(ep::epn_direct_combine_ok(synthetic_plan(4, 4, 6, {6, 6, 0, 12}), 4, 0, row));
        row[0] = false;  // the owner's own entry is never consulted
        CHECK(ep::epn_direct_combine_ok(synthetic_plan(4, 4, 6, {6, 6, 0, 12}), 4, 0, row));
        g_guard_cases += 3;
    }
    // Rank bounds: seven / eight ranks never go direct (six kernel pointers), neither does a hit on rank >= 6.
    {
        CHECK(!ep::epn_direct_combine_ok(synthetic_plan(7, 2, 6, {2, 2, 2, 2, 2, 1, 1}), 7, 0, all));
        CHECK(!ep::epn_direct_combine_ok(synthetic_plan(8, 2, 6, {6, 6}), 8, 0, all));
        CHECK(!ep::ep6_direct_hits_readable(synthetic_plan(8, 2, 6, {6, 0, 0, 0, 0, 0, 6}), 0, all));
        CHECK(ep::epn_direct_combine_ok(synthetic_plan(6, 2, 6, {2, 2, 2, 2, 2, 2}), 6, 5, all));
        CHECK(!ep::epn_direct_combine_ok(synthetic_plan(2, 2, 6, {6, 6}), 2, 2, all));     // owner outside n
        CHECK(!ep::epn_direct_combine_ok(synthetic_plan(2, 2, 6, {6, 6}), 2, 0, nullptr));  // no peer row
        g_guard_cases += 6;
    }
    // EP6 continuity: the shared helpers still take Ep6RoutePlan and agree with the original contract.
    {
        std::vector<int32_t> ids(size_t(8) * ep::kTopK);
        std::vector<float> w(ids.size(), 0.25f);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = int32_t((i * 71 + 13) % ep::kTotalExperts);
        const ep::Ep6RoutePlan plan6 = ep::build_ep6_route_plan(ids.data(), w.data(), 8, nullptr, false);
        bool peers[ep::kEpRanks];
        std::fill_n(peers, ep::kEpRanks, true);
        CHECK(ep::ep6_direct_hits_readable(plan6, 0, peers));
        std::vector<uint16_t> map(ids.size());
        ep::build_direct_slot_map<ep::kTopK>(plan6, map.size(), map.data());
        std::vector<uint16_t> legacy(ids.size(), ep::kEmptyDirectSlot);
        ep::pack_ep6_direct_slots<ep::kTopK>(plan6, [&](int s, uint16_t e) { legacy[size_t(s)] = e; });
        CHECK(map == legacy);
        peers[3] = false;
        CHECK(ep::ep6_direct_hits_readable(plan6, 0, peers) == plan6.rank_hits[3].empty());
        g_guard_cases += 3;
    }
    std::printf("GUARDS cases=%d hit8192=PASS staged_peer=PASS ranks_le6=PASS ep6_continuity=PASS\n", g_guard_cases);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// GPU: Dsv41EpComm on one card, FAST=1 vs FAST=0 vs CPU
// ---------------------------------------------------------------------------------------------------------------
#ifndef B70_SHARED_HOST_ONLY
namespace {
using ep::Dsv41EpComm;
using ep::EpP2pMode;

struct alignas(16) HitDev {
    int32_t tok;
    float weight;
    float scale;
    int32_t pad;
};

struct W23GExpertKernel {
    const HitDev* hits;
    const float* x;
    float* out;
    size_t n;  // n_hits * D
    int D;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const size_t j = i / size_t(D), d = i - j * size_t(D);
        const HitDev h = hits[j];
        out[i] = (x[size_t(h.tok) * size_t(D) + d] * h.weight) * h.scale;
    }
};

constexpr int kMs[] = {1, 6, 8, 16, 17, 64};
constexpr int kMaxM = 64;
constexpr size_t kMaxHits = size_t(kMaxM) * ep::kTopK;

struct RankDev {
    sycl::queue* q = nullptr;
    float *x = nullptr, *shexp = nullptr, *shexp_src = nullptr, *out = nullptr;
    HitDev* meta = nullptr;
    std::vector<HitDev> host_meta;
};

struct Totals {
    long exchanges = 0, memcmp_fast_slow = 0, memcmp_cpu = 0, cb_calls = 0, cb_order = 0, mismatches = 0;
};
Totals g_tot;

const char* mode_name(EpP2pMode m) { return ep::ep_p2p_mode_name(m); }

// The expert callback: rank-local hits -> HitDev (H2D on q(rank)) -> (x * w) * scale rows on q(rank).
auto make_run_local(const Dsv41PlacementPlan& place, bool dspark, std::vector<RankDev>& rd,
                           std::atomic<int>* seq = nullptr, int* owner_seq = nullptr, int owner = -1) {
    return [&place, dspark, &rd, seq, owner_seq, owner](int rank, const EpRankHit* hits, int n, const float* x,
                                                         float* out) {
        if (seq && rank == owner) *owner_seq = seq->fetch_add(1);
        RankDev& b = rd[size_t(rank)];
        const int base = offsets(place, dspark)[size_t(rank)];
        b.host_meta.resize(size_t(n));
        for (int j = 0; j < n; ++j)
            b.host_meta[size_t(j)] = HitDev{hits[j].token_idx, hits[j].weight,
                                            expert_scale(base + hits[j].local_expert), 0};
        b.q->memcpy(b.meta, b.host_meta.data(), size_t(n) * sizeof(HitDev));
        b.q->wait_and_throw();
        const size_t items = size_t(n) * D;
        constexpr size_t wg = 256;
        b.q->parallel_for(sycl::nd_range<1>{sycl::range<1>{(items + wg - 1) / wg * wg}, sycl::range<1>{wg}},
                          W23GExpertKernel{b.meta, x, out, items, D});
        // host_meta is reused by this rank's next exchange only after the exchange drained q(rank).
    };
}

class GpuGate {
public:
    GpuGate() : dev_(sycl::device(sycl::gpu_selector_v)), ctx_(dev_) {
        for (int r = 0; r < ep::kEpRanks; ++r) {
            shared_q_.push_back(std::make_unique<sycl::queue>(ctx_, dev_, sycl::property::queue::in_order{}));
            own_ctx_.push_back(std::make_unique<sycl::context>(dev_));
            own_q_.push_back(std::make_unique<sycl::queue>(*own_ctx_.back(), dev_, sycl::property::queue::in_order{}));
        }
        std::printf("DEVICE name=%s bdf=%s\n", dev_.get_info<sycl::info::device::name>().c_str(),
                    ep::ep_device_pci_bdf(dev_).c_str());
    }

    // ctx_split: ranks >= ctx_split get their own context (Auto stages those edges: same physical device).
    void topology(int n, EpP2pMode mode, int ctx_split, bool parallel) {
        std::vector<sycl::queue*> qs;
        for (int r = 0; r < n; ++r) qs.push_back(r < ctx_split ? shared_q_[size_t(r)].get() : own_q_[size_t(r)].get());
        const auto place = Dsv41PlacementPlan::make_uniform(n);
        setenv("B70_DSV41_EPN_PARALLEL_RANKS", parallel ? "1" : "0", 1);
        setenv("B70_DSV41_EPN_FAST", "1", 1);
        Dsv41EpComm fast(qs, place, kMaxM, 16, 64, mode, true);
        setenv("B70_DSV41_EPN_FAST", "0", 1);
        Dsv41EpComm slow(qs, place, kMaxM, 16, 64, mode, n == 2);
        unsetenv("B70_DSV41_EPN_FAST");
        unsetenv("B70_DSV41_EPN_PARALLEL_RANKS");
        CHECK(fast.epn_fast_enabled() && !slow.epn_fast_enabled() && !slow.epn_direct_enabled());
        const bool all_p2p = fast.p2p_edge_count() == fast.edge_count();
        CHECK(fast.epn_direct_enabled() == all_p2p);
        CHECK(fast.parallel_ranks_enabled() == parallel);
        std::vector<RankDev> rd(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) {
            RankDev& b = rd[size_t(r)];
            b.q = qs[size_t(r)];
            const size_t f = size_t(kMaxM) * D;
            b.x = sycl::malloc_device<float>(f, *b.q);
            b.shexp = sycl::malloc_device<float>(f, *b.q);
            b.shexp_src = sycl::malloc_device<float>(f, *b.q);
            b.out = sycl::malloc_device<float>(f, *b.q);
            b.meta = sycl::malloc_device<HitDev>(kMaxHits, *b.q);
            b.host_meta.reserve(kMaxHits);
            if (!b.x || !b.shexp || !b.shexp_src || !b.out || !b.meta) throw std::runtime_error("device allocation");
        }
        SplitMix64 rng{0x7E57ull * uint64_t(n) + uint64_t(ctx_split) * 131u + (parallel ? 7u : 0u) +
                       (mode == EpP2pMode::Off ? 1000u : 0u)};
        long local = 0, bad = 0;
        int idx = 0;
        for (int M : kMs) {
            for (bool dspark : {false, true}) {
                for (bool with_sh : {true, false}) {
                    for (int pattern = 0; pattern < 4; ++pattern) {
                        for (bool cb : {true, false}) {
                            const int owner = idx++ % n;
                            bad += dspark ? run_case<ep::kDsparkTopK>(fast, slow, place, rd, M, with_sh, pattern, cb,
                                                                      owner, rng)
                                          : run_case<ep::kTopK>(fast, slow, place, rd, M, with_sh, pattern, cb,
                                                                owner, rng);
                            ++local;
                        }
                    }
                }
            }
        }
        const auto& a = fast.epn_fast_stats();
        const auto& b = slow.epn_fast_stats();
        std::printf("TOPO n=%d mode=%s ctx_split=%d parallel=%d p2p_edges=%d/%d epn_direct=%d exchanges=%ld "
                    "mismatches=%ld fast[fast_x=%llu fanout_x=%llu direct_inline=%llu direct_map=%llu gather=%llu] "
                    "slow[fast_x=%llu fanout_x=%llu direct_inline=%llu direct_map=%llu gather=%llu]\n",
                    n, mode_name(mode), ctx_split, int(parallel), fast.p2p_edge_count(), fast.edge_count(),
                    int(fast.epn_direct_enabled()), local, bad, (unsigned long long)a.fast_x,
                    (unsigned long long)a.fanout_x, (unsigned long long)a.direct_inline,
                    (unsigned long long)a.direct_map, (unsigned long long)a.gather, (unsigned long long)b.fast_x,
                    (unsigned long long)b.fanout_x, (unsigned long long)b.direct_inline,
                    (unsigned long long)b.direct_map, (unsigned long long)b.gather);
        CHECK(b.fast_x == 0 && b.direct_inline == 0 && b.direct_map == 0);
        if (mode == EpP2pMode::Off) CHECK(a.fast_x == 0 && a.direct_inline == 0 && a.direct_map == 0);
        if (mode != EpP2pMode::Off && ctx_split >= n)
            CHECK(a.fanout_x == 0 && a.gather == 0 && a.direct_inline > 0 && a.direct_map > 0);
        if (mode != EpP2pMode::Off && ctx_split < n)
            CHECK(a.fast_x > 0 && a.fanout_x > 0 && a.direct_inline > 0 && a.gather > 0);
        for (auto& b2 : rd) {
            sycl::free(b2.x, *b2.q);
            sycl::free(b2.shexp, *b2.q);
            sycl::free(b2.shexp_src, *b2.q);
            sycl::free(b2.out, *b2.q);
            sycl::free(b2.meta, *b2.q);
        }
    }

    // Hit boundary on one hot peer: 8190 hits (direct, uploaded map) vs 8196 (13-bit guard -> gather).
    // The four-rank run forces host staging. A 1024 x 5120 FP32 input
    // spans 20 MiB, exceeding the 16 MiB host transfer tile.
    void hit_bound(bool staged) {
        const int n = staged ? 4 : 2, maxM = staged ? 1024 : 1366;
        const auto mode = staged ? EpP2pMode::Off : EpP2pMode::Auto;
        std::vector<sycl::queue*> qs;
        for (int r = 0; r < n; ++r)
            qs.push_back(staged ? own_q_[size_t(r)].get() : shared_q_[size_t(r)].get());
        const auto place = Dsv41PlacementPlan::make_uniform(n);
        setenv("B70_DSV41_EPN_FAST", "1", 1);
        Dsv41EpComm fast(qs, place, maxM, 16, 64, mode, false);
        setenv("B70_DSV41_EPN_FAST", "0", 1);
        Dsv41EpComm slow(qs, place, maxM, 16, 64, mode, false);
        unsetenv("B70_DSV41_EPN_FAST");
        std::vector<RankDev> rd(static_cast<size_t>(n));
        const size_t f = size_t(maxM) * D, hits = size_t(maxM) * ep::kTopK;
        for (int r = 0; r < n; ++r) {
            RankDev& b = rd[size_t(r)];
            b.q = qs[size_t(r)];
            b.x = sycl::malloc_device<float>(f, *b.q);
            b.shexp = sycl::malloc_device<float>(f, *b.q);
            b.shexp_src = sycl::malloc_device<float>(f, *b.q);
            b.out = sycl::malloc_device<float>(f, *b.q);
            b.meta = sycl::malloc_device<HitDev>(hits, *b.q);
            b.host_meta.reserve(hits);
            if (!b.x || !b.shexp || !b.shexp_src || !b.out || !b.meta) throw std::runtime_error("device allocation");
        }
        SplitMix64 rng{0x8192u};
        long bad = 0;
        if (staged) {
            CHECK(fast.p2p_edge_count() == 0 && slow.p2p_edge_count() == 0);
            CHECK(!fast.epn_direct_enabled() && !slow.epn_direct_enabled());
            for (int M : {513, 1023, 1024})
                for (int pattern : {0, 1})
                    bad += run_case<ep::kTopK>(fast, slow, place, rd, M, true, pattern, true, 0, rng);
            std::printf("WIDE_STAGED n=4 M=513,1023,1024 patterns=2 mismatches=%ld\n", bad);
            const auto& a = fast.epn_fast_stats();
            CHECK(a.fast_x == 0 && a.direct_inline == 0 && a.direct_map == 0);
        } else {
            for (int M : {513, 1023, 1024, 1365, 1366})
                bad += run_case<ep::kTopK>(fast, slow, place, rd, M, true, 1, true, 0, rng);
            const auto& a = fast.epn_fast_stats();
            std::printf("HIT_BOUND M=513,1023,1024,1365,1366 hits=3078,6138,6144,8190,8196 mismatches=%ld fast[direct_map=%llu gather=%llu fast_x=%llu]\n",
                        bad, (unsigned long long)a.direct_map, (unsigned long long)a.gather,
                        (unsigned long long)a.fast_x);
            CHECK(a.direct_map == 4 && a.gather == 1 && a.fast_x == 5 && a.direct_inline == 0);
        }
        for (auto& b : rd) {
            sycl::free(b.x, *b.q);
            sycl::free(b.shexp, *b.q);
            sycl::free(b.shexp_src, *b.q);
            sycl::free(b.out, *b.q);
            sycl::free(b.meta, *b.q);
        }
    }

    // Single-card multi-queue latency, ABBA order. Diagnostic only: one card has no cross-card P2P, so this is
    // the host-side synchronization saving, never a cross-card speed number.
    void abba() {
        const int n = 6;
        std::vector<sycl::queue*> qs;
        for (int r = 0; r < n; ++r) qs.push_back(shared_q_[size_t(r)].get());
        const auto place = Dsv41PlacementPlan::make_uniform(n);
        setenv("B70_DSV41_EPN_FAST", "1", 1);
        Dsv41EpComm fast(qs, place, kMaxM, 16, 64, EpP2pMode::Auto, false);
        setenv("B70_DSV41_EPN_FAST", "0", 1);
        Dsv41EpComm slow(qs, place, kMaxM, 16, 64, EpP2pMode::Auto, false);
        unsetenv("B70_DSV41_EPN_FAST");
        std::vector<RankDev> rd(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) {
            RankDev& b = rd[size_t(r)];
            b.q = qs[size_t(r)];
            const size_t f = size_t(kMaxM) * D;
            b.x = sycl::malloc_device<float>(f, *b.q);
            b.shexp = sycl::malloc_device<float>(f, *b.q);
            b.shexp_src = sycl::malloc_device<float>(f, *b.q);
            b.out = sycl::malloc_device<float>(f, *b.q);
            b.meta = sycl::malloc_device<HitDev>(kMaxHits, *b.q);
            b.host_meta.reserve(kMaxHits);
            if (!b.x || !b.shexp || !b.shexp_src || !b.out || !b.meta) throw std::runtime_error("device allocation");
        }
        for (int M : {1, 8, 64}) {
            SplitMix64 rng{uint64_t(M) * 977u};
            const int owner = 3;
            const auto ids = make_ids(place, false, M, 0, owner, rng);
            const auto w = make_wide(rng, ids.size());
            const auto x = make_wide(rng, size_t(M) * D);
            rd[size_t(owner)].q->memcpy(rd[size_t(owner)].x, x.data(), x.size() * sizeof(float)).wait_and_throw();
            rd[size_t(owner)].q->memset(rd[size_t(owner)].shexp, 0, x.size() * sizeof(float)).wait_and_throw();
            auto run_local = make_run_local(place, false, rd);
            const auto once = [&](Dsv41EpComm& c) {
                const auto t0 = std::chrono::steady_clock::now();
                c.exchange_moe(owner, M, rd[size_t(owner)].x, ids.data(), w.data(), run_local,
                               rd[size_t(owner)].shexp, rd[size_t(owner)].out);
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            };
            for (int i = 0; i < 20; ++i) (void)once(i & 1 ? slow : fast);  // warm both
            std::vector<double> ta, tb;
            for (int i = 0; i < 100; ++i) {  // A B B A
                ta.push_back(once(fast));
                tb.push_back(once(slow));
                tb.push_back(once(slow));
                ta.push_back(once(fast));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            const double a = ta[ta.size() / 2], b = tb[tb.size() / 2];
            std::printf("ABBA single_card n=6 M=%d fast_us=%.1f slow_us=%.1f ratio=%.3f (diagnostic, not cross-card)\n",
                        M, a, b, b / a);
        }
        for (auto& b : rd) {
            sycl::free(b.x, *b.q);
            sycl::free(b.shexp, *b.q);
            sycl::free(b.shexp_src, *b.q);
            sycl::free(b.out, *b.q);
            sycl::free(b.meta, *b.q);
        }
    }

private:
    sycl::device dev_;
    sycl::context ctx_;
    std::vector<std::unique_ptr<sycl::queue>> shared_q_, own_q_;
    std::vector<std::unique_ptr<sycl::context>> own_ctx_;

    template <int TopK>
    long run_case(Dsv41EpComm& fast, Dsv41EpComm& slow, const Dsv41PlacementPlan& place, std::vector<RankDev>& rd,
                  int M, bool with_sh, int pattern, bool cb, int owner, SplitMix64& rng) {
        constexpr bool dspark = TopK == ep::kDsparkTopK;
        const auto ids = make_ids(place, dspark, M, pattern, owner, rng);
        const auto w = make_wide(rng, ids.size());
        const auto x = make_wide(rng, size_t(M) * D);
        const auto sh = make_wide(rng, size_t(M) * D);
        std::vector<float> ref(size_t(M) * D);
        cpu_reference<TopK>(x.data(), ids.data(), w.data(), with_sh ? sh.data() : nullptr, ref.data(), M);
        RankDev& o = rd[size_t(owner)];
        sycl::queue& qo = *o.q;
        const size_t bytes = size_t(M) * D * sizeof(float);
        qo.memcpy(o.x, x.data(), bytes).wait_and_throw();
        qo.memcpy(o.shexp_src, sh.data(), bytes).wait_and_throw();
        std::vector<float> got[2];
        long bad = 0;
        for (int which = 0; which < 2; ++which) {
            Dsv41EpComm& c = which ? slow : fast;
            // Poison: out always; shexp too when the owner callback must produce it.
            qo.memset(o.out, 0xFF, bytes);
            if (with_sh && cb) qo.memset(o.shexp, 0xFF, bytes);
            else if (with_sh) qo.memcpy(o.shexp, o.shexp_src, bytes);
            qo.wait_and_throw();
            std::atomic<int> seq{0};
            int owner_seq = -1, cb_seq = -1, cb_calls = 0;
            auto run_local = make_run_local(place, dspark, rd, &seq, &owner_seq, owner);
            const auto on_owner = [&] {
                cb_seq = seq.fetch_add(1);
                ++cb_calls;
                if (with_sh) qo.memcpy(o.shexp, o.shexp_src, bytes);  // no wait: the combine must queue behind it
            };
            const float* shp = with_sh ? o.shexp : nullptr;
            EpNRoutePlan plan;
            if constexpr (dspark) {
                plan = cb ? c.exchange_dspark(owner, M, o.x, ids.data(), w.data(), run_local, shp, o.out, on_owner)
                          : c.exchange_dspark(owner, M, o.x, ids.data(), w.data(), run_local, shp, o.out);
            } else {
                plan = cb ? c.exchange_moe(owner, M, o.x, ids.data(), w.data(), run_local, shp, o.out, on_owner)
                          : c.exchange_moe(owner, M, o.x, ids.data(), w.data(), run_local, shp, o.out);
            }
            CHECK(plan.total_hits() == size_t(M) * TopK);
            if (cb) {
                ++g_tot.cb_calls;
                const bool owner_active = !plan.rank_hits[size_t(owner)].empty();
                const bool order_ok = cb_calls == 1 && cb_seq >= 0 && (!owner_active || cb_seq < owner_seq);
                CHECK(order_ok);
                g_tot.cb_order += order_ok ? 1 : 0;
            }
            got[which].resize(size_t(M) * D);
            qo.memcpy(got[which].data(), o.out, bytes).wait_and_throw();
            const bool cpu_ok = std::memcmp(got[which].data(), ref.data(), bytes) == 0;
            CHECK(cpu_ok);
            if (cpu_ok) ++g_tot.memcmp_cpu;
            else {
                ++bad;
                std::fprintf(stderr, "MISMATCH_CPU fast=%d n=%d M=%d topk=%d shexp=%d pattern=%d cb=%d owner=%d\n",
                             1 - which, place.n_ranks, M, TopK, int(with_sh), pattern, int(cb), owner);
            }
            ++g_tot.exchanges;
        }
        const bool same = std::memcmp(got[0].data(), got[1].data(), bytes) == 0;
        CHECK(same);
        if (same) ++g_tot.memcmp_fast_slow;
        else ++bad;
        g_tot.mismatches += bad;
        return bad;
    }
};

void run_gpu() {
    GpuGate gate;
    for (int n : {2, 4, 6})
        for (EpP2pMode mode : {EpP2pMode::Auto, EpP2pMode::Off}) gate.topology(n, mode, n, true);
    gate.topology(4, EpP2pMode::Auto, 2, true);   // mixed: 0<->1 P2P, every edge touching 2 or 3 staged
    gate.topology(6, EpP2pMode::Auto, 6, false);  // sequential ranks (B70_DSV41_EPN_PARALLEL_RANKS=0)
    gate.hit_bound(false);
    gate.hit_bound(true);
    gate.abba();
    std::printf("GPU exchanges=%ld memcmp_cpu=%ld memcmp_fast_slow=%ld cb_calls=%ld cb_order=%ld mismatches=%ld\n",
                g_tot.exchanges, g_tot.memcmp_cpu, g_tot.memcmp_fast_slow, g_tot.cb_calls, g_tot.cb_order,
                g_tot.mismatches);
}

}  // namespace
#endif  // B70_SHARED_HOST_ONLY

int main() {
    try {
        test_env();
        test_maps();
        test_guards();
#ifndef B70_SHARED_HOST_ONLY
        run_gpu();
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION %s\n", e.what());
        ++g_fail;
    }
    std::printf("W23G_EPN checks=%ld failures=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
