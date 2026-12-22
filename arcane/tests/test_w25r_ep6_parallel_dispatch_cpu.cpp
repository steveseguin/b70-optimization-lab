// Host only. Build with g++ -std=c++20 -pthread -DB70_SHARED_HOST_ONLY=1 -ffp-contract=off.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace b70::dsv41_ep;

#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #x); } while (0)

void same_plan(const Ep6RoutePlan& a, const Ep6RoutePlan& b) {
    CHECK(a.M == b.M && a.total_hits() == b.total_hits());
    for (int r = 0; r < kEpRanks; ++r) {
        CHECK(a.rank_hits[r].size() == b.rank_hits[r].size());
        for (size_t j = 0; j < a.rank_hits[r].size(); ++j) {
            const auto& x = a.rank_hits[r][j];
            const auto& y = b.rank_hits[r][j];
            CHECK(x.token_idx == y.token_idx && x.slot_idx == y.slot_idx && x.local_expert == y.local_expert);
            CHECK(std::bit_cast<uint32_t>(x.weight) == std::bit_cast<uint32_t>(y.weight));
        }
    }
}

void check_plans(bool draft) {
    const int k = draft ? kDsparkTopK : kTopK;
    const int n = draft ? kDsparkTotalExperts : kTotalExperts;
    // Independently check the DSpark partition boundaries and a nonidentity target placement.
    constexpr int start[] = {0, 22, 44, 65, 86, 107, 128};
    auto table = make_identity_placement().global_of;
    for (auto& bank : table)
        for (auto& e : bank) e = kTotalExperts - 1 - e;
    Ep6BlockPlacement reversed;
    CHECK(validate_block_placement(table, reversed));
    Ep6RoutePlan scratch;
    std::array<const EpRankHit*, kEpRanks> data{};
    std::array<size_t, kEpRanks> capacity{};
    for (int pass = 0; pass < 2; ++pass) {
        for (int m : {512, 128, 32, 1}) {
            for (int variant = 0; variant < (draft ? 2 : 4); ++variant) {
                const auto* place = !draft && (variant & 1) ? &reversed : nullptr;
                const bool skip = !draft && (variant & 2);
                std::vector<int32_t> ids(m * k);
                std::vector<float> w(m * k);
                Ep6RoutePlan expected;
                expected.M = m;
                for (int i = 0; i < m * k; ++i) {
                    ids[i] = variant == 1 && i < 96 ? n - 1 : i % n;
                    w[i] = i % 7 ? float(i + 1) / 31.f : -0.f;
                    if (skip && !w[i]) continue;
                    int local = place ? n - 1 - ids[i] : ids[i];
                    int rank = local / kExpertsPerRank;
                    if (draft) {
                        rank = 0;
                        while (start[rank + 1] <= local) ++rank;
                        local -= start[rank];
                    } else {
                        local %= kExpertsPerRank;
                    }
                    expected.rank_hits[rank].push_back({i / k, i % k, local, w[i]});
                }
                const auto original = draft ? build_dspark_ep6_route_plan(ids.data(), w.data(), m)
                                            : build_ep6_route_plan(ids.data(), w.data(), m, place, skip);
                if (draft) build_dspark_ep6_route_plan_into(scratch, ids.data(), w.data(), m);
                else build_ep6_route_plan_into(scratch, ids.data(), w.data(), m, place, skip);
                same_plan(scratch, original);
                same_plan(scratch, expected);
                for (int r = 0; r < kEpRanks; ++r) {
                    const auto& hits = scratch.rank_hits[r];
                    if (pass) CHECK(hits.data() == data[r] && hits.capacity() == capacity[r]);
                    else {
                        data[r] = hits.data();
                        capacity[r] = hits.capacity();
                    }
                }
            }
        }
    }
    // A saved small-exchange plan must survive the next scratch refill.
    const Ep6RoutePlanView view(scratch);
    CHECK(&view.rank_hits == &scratch.rank_hits && view.M == scratch.M);
    CHECK(view.total_hits() == scratch.total_hits() && view.n_active_ranks() == scratch.n_active_ranks());
    const Ep6RoutePlan saved = view;
    for (int r = 0; r < kEpRanks; ++r)
        if (!saved.rank_hits[r].empty()) CHECK(saved.rank_hits[r].data() != scratch.rank_hits[r].data());
    const int32_t ids[kTopK]{};
    const float w[kTopK]{};
    if (draft) build_dspark_ep6_route_plan_into(scratch, ids, w, 1);
    else build_ep6_route_plan_into(scratch, ids, w, 1, nullptr, true);
    CHECK(saved.total_hits() != 0 && saved.rank_hits[5].size() == saved.total_hits());
    CHECK(scratch.total_hits() == (draft ? size_t(kDsparkTopK) : 0));
}

constexpr int full = (1 << kEpRanks) - 1;

void stress(EpRankWorkerPool& pool, int owner, int mask, int round) {
    const bool prepack = round & 1;
    const bool half = round & 2;
    const b70::VerifyScope verify(prepack);
    const b70::DrafterScope draft(half);
    constexpr int M = 7, D = 11;
    using Row = std::array<float, D>;
    std::array<int32_t, M * kTopK> ids{};
    std::array<float, M * kTopK> w{};
    for (int i = 0; i < M * kTopK; ++i) {
        const int r = (i * 5 + i / kTopK + round) % kEpRanks;
        ids[i] = r * kExpertsPerRank + (i + round) % kExpertsPerRank;
        if (mask & (1 << r)) w[i] = float(i + 1) / 37.f;
    }
    const auto plan = build_ep6_route_plan(ids.data(), w.data(), M, nullptr, true);
    const int active_peers = mask & ~(1 << owner);
    const auto peers = ep6_dispatch_peers(plan, owner, [](int) { return true; });
    CHECK(peers.count == std::popcount(unsigned(active_peers)) && peers.parallel() == bool(active_peers));
    int seen = 0;
    for (int i = 0; i < peers.count; ++i) {
        const int r = peers.ranks.at(i);
        CHECK(r >= 0 && r < kEpRanks);
        seen |= 1 << r;
    }
    CHECK(seen == active_peers);
    for (int bad = 0; bad < kEpRanks; ++bad) {
        const auto p = ep6_dispatch_peers(plan, owner, [bad](int r) { return r != bad; });
        CHECK(p.parallel() == bool(active_peers && !(active_peers & (1 << bad))));
    }

    // Vary magnitudes and signs to expose reordered sums. Fold the original slots in order on one thread.
    auto down = [](int e, int d, float weight) {
        return float((e * 31 + d) % 127 - 63) * (e % 3 ? .01f : 10000.f) * weight;
    };
    std::array<float, M * D> shared{}, expected{}, got{};
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < D; ++d) {
            float acc = 0;
            for (int k = 0; k < kTopK; ++k) {
                const int i = m * kTopK + k;
                if (w[i]) acc += down(ids[i], d, w[i]);
            }
            expected[m * D + d] = acc + float(m - d) / 7.f;
        }
    }

    std::array<std::array<Row, M>, kEpRanks> outputs{};
    std::array<uint16_t, M * kTopK> map;
    map.fill(kEmptyDirectSlot);
    std::array<std::atomic<int>, kEpRanks> visits{};
    const auto main_thread = std::this_thread::get_id();
    std::barrier rendezvous(kEpRanks);
    // Prepack during the owner's export, or prepare after it. The pool joins
    // before the next wave can read any of these rank-local values.
    std::array<size_t, kEpRanks> prepared{};
    struct Queue {
        int copied = 0, waited = 0;
        void memcpy(void*, const float*, size_t) { ++copied; }
        void wait_and_throw() { ++waited; }
    } q;
    bool exported = false;
    auto export_x = [&] {
        CHECK(std::this_thread::get_id() == main_thread);
        detail::ensure_ep6_export(q, exported, half, nullptr, nullptr, 0);
        CHECK(exported && q.waited == 1 && q.copied == !half);
    };
    auto prepare = [&](int r) {
        CHECK(!prepared[r]);
        CHECK(b70::verify_mode_on() == prepack && b70::drafter_mode_on() == half);
        if (!prepack) CHECK(exported);
        prepared[r] = plan.rank_hits[r].size();
    };
    auto run = [&](int r) {
        if (mask == full) rendezvous.arrive_and_wait();  // all five workers and the owner must overlap
        if (r == owner) prepare(r);
        CHECK(exported && q.waited == 1 && prepared[r] == M);
        CHECK(b70::verify_mode_on() == prepack && b70::drafter_mode_on() == half);
        CHECK((r == owner) == (std::this_thread::get_id() == main_thread));
        CHECK(++visits[r] == 1);
        size_t j = 0;
        for (const auto& h : plan.rank_hits[r]) {
            for (int d = 0; d < D; ++d)
                outputs[r][j][d] = down(r * kExpertsPerRank + h.local_expert, d, h.weight);
            ++j;
        }
    };
    const auto start = detail::ep6_parallel_dispatch(pool, peers, prepack, half, prepare, export_x, run, [&] {
        for (int i = 0; i < M * D; ++i) shared[i] = float(i / D - i % D) / 7.f;
        if (mask & (1 << owner)) run(owner);
        pack_ep6_direct_slots<kTopK>(plan, [&](int i, uint16_t entry) { map[i] = entry; });
    });
    CHECK((start > 0) == half);
    for (int r = 0; r < kEpRanks; ++r) CHECK(visits[r] == ((mask >> r) & 1));
    std::array<float, M * kTopK * D> slots{};
    for (int i = 0; i < M * kTopK; ++i) {
        if (map[i] == kEmptyDirectSlot) continue;
        const auto& row = outputs.at(map[i] & 7).at(map[i] >> 3);
        std::copy(row.begin(), row.end(), slots.begin() + i * D);
    }
    combine_ep6_slots_cpu(slots.data(), shared.data(), got.data(), M, D);
    CHECK(std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) == 0);
}

void failures(EpRankWorkerPool& pool, int owner) {
    Ep6DispatchPeers peers;
    peers.count = kEpRanks - 1;
    auto& ranks = peers.ranks;
    for (int i = 0; i < kEpRanks - 1; ++i) ranks[i] = (owner + i + 1) % kEpRanks;
    struct Failure { int rank; };
    for (int errors : {1, 2, 3, 0, 4, 8, 12, 0}) {
        std::atomic<int> packed{};
        std::atomic<int> done{};
        auto work = [&](int r) {
            std::this_thread::yield();
            ++done;
            if ((errors & 1) && (r == ranks[0] || r == ranks[4])) throw Failure{r};
        };
        int caught = -1;
        try {
            detail::ep6_parallel_dispatch(pool, peers, true, false, [&](int r) {
                ++packed;
                if ((errors & 4) && r == ranks[0]) throw Failure{r};
            }, [&] {
                if (errors & 8) throw Failure{owner};
            }, work, [&] {
                if (errors & 2) throw Failure{owner};
            });
        } catch (const Failure& e) {
            caught = e.rank;
        }
        CHECK(caught == ((errors & (2 | 8)) ? owner : errors ? ranks[0] : -1));
        CHECK(packed == kEpRanks - 1);
        CHECK(done == ((errors & (4 | 8)) ? 0 : kEpRanks - 1));
    }
}
}  // namespace

int main() try {
    check_plans(false);
    check_plans(true);
    EpRankWorkerPool pool;
    pool.start(kEpRanks - 1);
    CHECK(pool.size() == 5);
    int iterations = 0;
    for (int owner = 0; owner < kEpRanks; ++owner) {
        failures(pool, owner);
        for (int round = 0; round < 4; ++round)
            for (int mask = 0; mask <= full; ++mask) {
                stress(pool, owner, mask, round);
                ++iterations;
            }
    }
    pool.stop();
    CHECK(pool.size() == 0);
    std::printf("W25R_EP6_CPU_PASS owners=6 masks=64 iterations=%d max_ulp=0 plan_reallocations_after_warmup=0\n",
                iterations);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W25R_EP6_CPU_FAIL %s\n", e.what());
    return 1;
}
