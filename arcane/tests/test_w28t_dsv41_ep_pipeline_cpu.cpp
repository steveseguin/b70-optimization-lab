// Wave-28T host checks: heaviest-first peer order (B70_DSV41_EP_SORT_DISPATCH).
// g++ -std=c++20 -O1 -g -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY=1 -Iarcane/include/runtime
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_ep;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #x); } while (0)

constexpr auto kTies = ep_dispatch_order<6>(6, 2, true, [](int r) { return size_t(r == 4 ? 0 : r == 5 ? 9 : 3); });
static_assert(kTies.count == 4 && kTies.ranks[0] == 5 && kTies.ranks[1] == 0 && kTies.ranks[2] == 1 &&
              kTies.ranks[3] == 3);

void check_order(int n, int owner, const std::vector<size_t>& hits) {
    std::vector<int> want;
    for (int r = 0; r < n; ++r)
        if (r != owner && hits[size_t(r)]) want.push_back(r);
    const auto of = [&](int r) { return hits[size_t(r)]; };
    const auto plain = ep_dispatch_order<8>(n, owner, false, of);
    CHECK(std::equal(plain.begin(), plain.end(), want.begin(), want.end()));
    std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return hits[size_t(a)] > hits[size_t(b)]; });
    const auto sorted = ep_dispatch_order<8>(n, owner, true, of);
    CHECK(std::equal(sorted.begin(), sorted.end(), want.begin(), want.end()));
}

// Submitting ranks in either order fills disjoint per-rank buffers; the slot-order fold sees the same bits.
void check_combine(std::mt19937& rng) {
    constexpr int M = 32, D = 7;
    std::vector<int32_t> ids(M * kTopK);
    std::vector<float> w(M * kTopK), sh(M * D);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < kTopK; ++k) {
            ids[size_t(m * kTopK + k)] = int32_t((rng() % 3 ? 5 : rng() % 6) * 64 + (m * 6 + k) % 64);
            w[size_t(m * kTopK + k)] = float(rng() % 1000 + 1) / 997.f;
        }
    for (auto& v : sh) v = float(rng() % 1000) / 991.f;
    const auto plan = build_ep6_route_plan(ids.data(), w.data(), M);
    std::vector<float> ref;
    for (bool sort : {false, true}) {
        std::vector<float> slots(size_t(M) * kTopK * D), out(size_t(M) * D);
        const auto run = [&](int r) {
            for (const auto& h : plan.rank_hits[size_t(r)])
                for (int d = 0; d < D; ++d)
                    slots[size_t((h.token_idx * kTopK + h.slot_idx) * D + d)] = h.weight * float(h.local_expert + d + r);
        };
        for (int r : ep_dispatch_order<kEpRanks>(kEpRanks, 1, sort, [&](int q) { return plan.rank_hits[size_t(q)].size(); }))
            run(r);
        run(1);
        combine_ep6_slots_cpu(slots.data(), sh.data(), out.data(), M, D);
        if (ref.empty()) ref = out;
        else CHECK(std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) == 0);
    }
}
}  // namespace

int main() {
    try {
        std::mt19937 rng(0x28A);
        int cases = 0;
        for (int n : {1, 2, 4, 6, 8})
            for (int owner = 0; owner < n; ++owner)
                for (int i = 0; i < 400; ++i, ++cases) {
                    std::vector<size_t> hits(static_cast<size_t>(n));
                    const unsigned span = i % 4 == 0 ? 1 : i % 4 == 1 ? 3 : 3072;  // all empty, many ties, spread
                    for (auto& h : hits) h = rng() % span;
                    check_order(n, owner, hits);
                }
        for (auto [n, o] : {std::pair{0, 0}, {9, 0}, {6, -1}, {6, 6}}) {
            bool threw = false;
            try { (void)ep_dispatch_order<8>(n, o, true, [](int) { return size_t(1); }); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        }
        for (int i = 0; i < 50; ++i) check_combine(rng);
        std::printf("w28t cpu PASS: %d orders, 50 combine pairs\n", cases);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
