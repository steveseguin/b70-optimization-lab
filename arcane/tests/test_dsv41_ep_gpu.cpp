// DeepSeek-V4.1 EP=6 placement, route plan and transport gate.
//
// Host-only (no SYCL / Level Zero includes):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -pthread -DB70_SHARED_HOST_ONLY
//       arcane/tests/test_dsv41_ep_gpu.cpp -o /tmp/test_dsv41_ep_cpu && /tmp/test_dsv41_ep_cpu
// GPU (add -Iarcane/include/runtime -Iarcane/include/loaders to use DeviceContext for --six-cards):
//   icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -Wno-overriding-option -Wall -Wextra -Werror
//       arcane/tests/test_dsv41_ep_gpu.cpp -o /tmp/test_dsv41_ep_gpu
//   ZES_ENABLE_SYSMAN=1 ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/test_dsv41_ep_gpu --single-card [--card N]
//   ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ZES_ENABLE_SYSMAN=1 /tmp/test_dsv41_ep_gpu --six-cards
// --single-card (default): six in-order queues on one GPU; arms B70_DSV41_EP_P2P=0 (staged) vs 1 (direct copies
//   on the shared context). --six-cards: cards 0..5, one context per card, preflight, arms 0 (staged) vs 1 (IPC).
// Repeat each GPU command with B70_DSV41_EP_GATHER_RUNS=0 and =1 to A/B owner gather.
// B70_DSV41_EP_GATHER_REPORT=1 prints per-case exchange time and planned copy counts.
// B70_DSV41_CAND_SHARE=0 and B70_DSV41_EP_OVERLAP=0 select the respective serial controls.
// Both arms must match the CPU oracle with memcmp and each other on every output byte. Host transfers use
// ordinary pageable memory only; every pageable copy is waited.
#include "../include/runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_ep;

int g_fail = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            ++g_fail;                                                                  \
            std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                              \
    } while (0)

template <class Ex, class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

struct SplitMix64 {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * (float(next() >> 40) * 0x1p-24f); }
    int below(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
};

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// ---------------------------------------------------------------------------------------------------
// Host-only tests
// ---------------------------------------------------------------------------------------------------
void test_block_owner() {
    const int first[kEpRanks + 1] = {0, 8, 14, 20, 28, 32, 40};
    std::array<int, kEpRanks> count{};
    for (int il = 0; il < kNumBlocks; ++il) {
        int want = -1;
        for (int r = 0; r < kEpRanks; ++r)
            if (il >= first[r] && il < first[r + 1]) want = r;
        CHECK(block_owner_or_neg(il) == want);
        CHECK(block_owner(il) == want);
        ++count[static_cast<size_t>(block_owner(il))];
    }
    CHECK((count == std::array<int, kEpRanks>{8, 6, 6, 8, 4, 8}));
    for (int bad : {-1, 40, 41, 1000, INT_MIN, INT_MAX}) {
        CHECK(block_owner_or_neg(bad) == -1);
        CHECK(throws<std::out_of_range>([bad] { (void)block_owner(bad); }));
    }
    std::vector<std::pair<int, int>> handoffs;
    for (int il = 1; il < kNumBlocks; ++il) {
        if (block_owner(il - 1) != block_owner(il)) {
            CHECK(block_owner(il) == block_owner(il - 1) + 1);
            handoffs.emplace_back(il - 1, il);
        }
    }
    CHECK((handoffs == std::vector<std::pair<int, int>>{{7, 8}, {13, 14}, {19, 20}, {27, 28}, {31, 32}}));
    CHECK(block_owner(20) == kSource20OwnerRank);
    CHECK(kSource20MirrorRanks[0] == 4 && kSource20MirrorRanks[1] == 5);
    CHECK(kEmbdOwnerRank == 4 && kHeadOwnerRank == block_owner(39));
    CHECK(kCompRowHalfs == 512 + 128 && kStreamFloats == 20480);
}

void verify_plan(const std::vector<int32_t>& ids, const std::vector<float>& w, int M) {
    const Ep6RoutePlan p = build_ep6_route_plan(ids.data(), w.data(), M);
    CHECK(p.M == M);
    CHECK(p.total_hits() == static_cast<size_t>(M) * kTopK);
    std::vector<int> seen(static_cast<size_t>(M) * kTopK, 0);
    for (int r = 0; r < kEpRanks; ++r) {
        long prev = -1;
        for (const EpRankHit& h : p.rank_hits[static_cast<size_t>(r)]) {
            CHECK(h.token_idx >= 0 && h.token_idx < M && h.slot_idx >= 0 && h.slot_idx < kTopK);
            const size_t i = static_cast<size_t>(h.token_idx) * kTopK + static_cast<size_t>(h.slot_idx);
            CHECK(static_cast<long>(i) > prev);  // (m, k) order preserved inside a rank
            prev = static_cast<long>(i);
            ++seen[i];
            CHECK(ids[i] / kExpertsPerRank == r);
            CHECK(h.local_expert == ids[i] % kExpertsPerRank);
            CHECK(bits(h.weight) == bits(w[i]));
        }
    }
    for (int s : seen) CHECK(s == 1);
    int active = 0;
    for (int r = 0; r < kEpRanks; ++r) active += p.rank_hits[static_cast<size_t>(r)].empty() ? 0 : 1;
    CHECK(active == p.n_active_ranks());
}

std::vector<float> make_weights(SplitMix64& rng, int M) {
    std::vector<float> w(static_cast<size_t>(M) * kTopK);
    for (auto& v : w) v = rng.uniform(0.0f, 1.5f);
    return w;
}

void verify_gather_copies(const Ep6RoutePlan& plan, const std::vector<int32_t>& ids) {
    // Compare all destinations against an independent per-slot pattern. Small
    // rows keep this CPU geometry check cheap; the GPU fixture uses kEmbd.
    constexpr size_t width = 16;
    std::vector<uint32_t> expected(ids.size() * width), baseline(expected.size()), coalesced(expected.size());
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = 0x80000000u ^ uint32_t(i);
    size_t singles = 0, runs = 0, expected_runs = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (!i || ids[i] / kExpertsPerRank != ids[i-1] / kExpertsPerRank) ++expected_runs;
    for (const auto& hits : plan.rank_hits) {
        std::vector<uint32_t> source(hits.size() * width);
        for (size_t i = 0; i < hits.size(); ++i) {
            const size_t slot = size_t(hits[i].token_idx) * kTopK + size_t(hits[i].slot_idx);
            std::copy_n(expected.data() + slot * width, width, source.data() + i * width);
        }
        for (bool merge : {false, true}) {
            auto& dest = merge ? coalesced : baseline;
            size_t next = 0;
            visit_ep6_gather_copies(hits, merge, [&](size_t src, size_t slot, size_t count) {
                const bool in_range = count && src < hits.size() && count <= hits.size() - src &&
                                      slot < ids.size() && count <= ids.size() - slot;
                CHECK(in_range);
                if (!in_range) return;
                CHECK(src == next && (merge || count == 1));
                next += count;
                std::memcpy(dest.data() + slot * width, source.data() + src * width,
                            count * width * sizeof(uint32_t));
                ++(merge ? runs : singles);
            });
            CHECK(next == hits.size());
        }
    }
    CHECK(singles == ids.size() && runs == expected_runs);
    CHECK(baseline == expected && coalesced == expected);
}

void test_route_plan() {
    SplitMix64 rng{0x17e6a2};
    for (int M : {1, 2, 5, 6, 32, 128}) {
        const auto w = make_weights(rng, M);
        std::vector<int32_t> ids(w.size());
        for (int pat = 0; pat < 7; ++pat) {
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < kTopK; ++k) {
                    int32_t& id = ids[static_cast<size_t>(m) * kTopK + k];
                    switch (pat) {
                        case 0: id = k; break;                                   // all six on rank 0
                        case 1: id = 320 + (k * 11 + m) % 64; break;             // all six on rank 5
                        case 2: id = 77; break;                                  // duplicate hits
                        case 3: id = k * 64 + (m * 7 + k) % 64; break;           // striped, no merges
                        case 4: id = ((k & 1) ? 4 : 1) * 64 + (m + k) % 64; break;  // ranks 0, 2, 3, 5 empty
                        case 5: id = rng.below(kTotalExperts); break;            // random
                        default: id = (k < 3 || k == 5 ? 2 * 64 : 0) + rng.below(64); break;  // cross-token run
                    }
                }
            }
            verify_plan(ids, w, M);
            const Ep6RoutePlan p = build_ep6_route_plan(ids.data(), w.data(), M);
            verify_gather_copies(p, ids);
            if (pat == 0) CHECK(p.rank_hits[0].size() == static_cast<size_t>(M) * kTopK && p.n_active_ranks() == 1);
            if (pat == 1) CHECK(p.rank_hits[5].size() == static_cast<size_t>(M) * kTopK && p.n_active_ranks() == 1);
            if (pat == 2) CHECK(p.rank_hits[1].size() == static_cast<size_t>(M) * kTopK);
            if (pat == 3) {
                for (const auto& h : p.rank_hits) CHECK(h.size() == static_cast<size_t>(M));
            }
            if (pat == 4) CHECK(p.n_active_ranks() == 2 && p.rank_hits[0].empty() && p.rank_hits[5].empty());
        }
    }
    std::vector<int32_t> ids(kTopK, 0);
    std::vector<float> w(kTopK, 1.0f);
    CHECK(throws<std::invalid_argument>([&] { (void)build_ep6_route_plan(ids.data(), w.data(), 0); }));
    CHECK(throws<std::invalid_argument>([&] { (void)build_ep6_route_plan(ids.data(), w.data(), -1); }));
    CHECK(throws<std::invalid_argument>([&] { (void)build_ep6_route_plan(nullptr, w.data(), 1); }));
    CHECK(throws<std::invalid_argument>([&] { (void)build_ep6_route_plan(ids.data(), nullptr, 1); }));
    for (int32_t bad : {-1, 384, 1000, INT32_MIN}) {
        ids[3] = bad;
        CHECK(throws<std::invalid_argument>([&] { (void)build_ep6_route_plan(ids.data(), w.data(), 1); }));
    }
    ids[3] = 383;
    verify_plan(ids, w, 1);
}

// Delayed-copy fixture from steveseguin, PR #357 (89163f7db0eb, #356).
void test_router_packet() {
    // The mock writes nothing until the wait, so an early host read fails bit comparison.
    struct DelayedCopy {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
        int copies = 0, waits = 0;
        bool ordered = true;
        bool is_in_order() const { return ordered; }
        void memcpy(void* d, const void* s, size_t n) {
            CHECK(dst == nullptr);
            dst = d;
            src = s;
            bytes = n;
            ++copies;
        }
        void wait_and_throw() {
            CHECK(dst != nullptr);
            std::memcpy(dst, src, bytes);
            dst = nullptr;
            ++waits;
        }
    };
    constexpr size_t capacity = 256 * kTopK;
    constexpr auto poison = std::byte{0xa5};
    std::vector<std::byte> device(ep6_router_packet_bytes(capacity)), host(device.size(), poison);
    std::vector<int32_t> ids(capacity), expected(capacity);
    std::vector<float> weights(capacity);
    std::vector<uint32_t> bits(capacity);
    for (const size_t slots : {size_t{256 * kTopK}, size_t{5 * kDsparkTopK}, size_t{kDsparkTopK}, size_t{64 * kTopK}, size_t{2 * kTopK}, size_t{1 * kDsparkTopK}}) {
        const size_t offset = ep6_router_id_bytes(slots);
        std::fill(host.begin(), host.end(), poison);
        std::fill(ids.begin(), ids.end(), -1);
        std::fill(weights.begin(), weights.end(), -987.0f);
        for (size_t i = 0; i < slots; ++i) {
            expected[i] = int32_t((i * 31 + slots * 17) % kTotalExperts);
            // Include signed zero and nonfinite bit patterns: transport is a byte copy.
            bits[i] = i % 4 == 0 ? 0x80000000u : i % 4 == 1 ? 0x7fc12345u :
                      i % 4 == 2 ? 0x7f800000u : 0x3f800000u + uint32_t(i);
        }
        std::memcpy(device.data(), expected.data(), slots * sizeof(int32_t));
        std::memcpy(device.data() + offset, bits.data(), slots * sizeof(float));
        DelayedCopy q;
        read_ep6_router_packet(q, device.data(), host.data(), ids.data(), weights.data(), slots);
        CHECK(q.copies == 1 && q.waits == 1);
        CHECK(q.bytes == slots * (sizeof(int32_t) + sizeof(float)));
        CHECK(!std::memcmp(ids.data(), expected.data(), slots * sizeof(int32_t)));
        CHECK(!std::memcmp(weights.data(), bits.data(), slots * sizeof(float)));
        CHECK(std::all_of(host.begin() + q.bytes, host.end(), [&](auto b) { return b == poison; }));
        CHECK(std::all_of(ids.begin() + slots, ids.end(), [](auto id) { return id == -1; }));
        CHECK(std::all_of(weights.begin() + slots, weights.end(), [](auto w) { return w == -987.0f; }));
#ifdef B70_SHARED_HOST_ONLY
        // Poison all three destinations again so the pageable result cannot mask an early unpack.
        std::fill(host.begin(), host.end(), poison);
        std::fill(ids.begin(), ids.end(), -1);
        std::fill(weights.begin(), weights.end(), -987.0f);
        DelayedCopy pinned;
        read_ep6_router_packet_pinned(pinned, device.data(), host.data(), ids.data(), weights.data(), slots);
        CHECK(pinned.copies == 1 && pinned.waits == 1 && pinned.bytes == ep6_router_packet_bytes(slots));
        CHECK(!std::memcmp(host.data(), device.data(), pinned.bytes));
        CHECK(!std::memcmp(ids.data(), expected.data(), offset));
        CHECK(!std::memcmp(weights.data(), bits.data(), slots * sizeof(float)));
        CHECK(std::all_of(host.begin() + pinned.bytes, host.end(), [&](auto b) { return b == poison; }));
        CHECK(std::all_of(ids.begin() + slots, ids.end(), [](auto id) { return id == -1; }));
        CHECK(std::all_of(weights.begin() + slots, weights.end(), [](auto w) { return w == -987.0f; }));
#endif
    }
    DelayedCopy q;
    for (size_t bad : {size_t{0}, SIZE_MAX}) {
        CHECK(throws<std::invalid_argument>([&] {
            read_ep6_router_packet(q, device.data(), host.data(), ids.data(), weights.data(), bad);
        }));
    }
    for (int i = 0; i < 4; ++i) {
        CHECK(throws<std::invalid_argument>([&] {
            read_ep6_router_packet(q, i == 0 ? nullptr : device.data(), i == 1 ? nullptr : host.data(),
                                   i == 2 ? nullptr : ids.data(), i == 3 ? nullptr : weights.data(), 1);
        }));
    }
    CHECK(q.copies == 0 && q.waits == 0);
    std::printf("EP6 router readback: 6 active chunks, exact bytes and single waited copy\n");
#ifdef B70_SHARED_HOST_ONLY
    auto* d = device.data();
    auto* p = host.data();
    auto* i = ids.data();
    auto* w = weights.data();
    const auto reject = [&](const std::byte* src, std::byte* staging, int32_t* out_ids, float* out_w,
                            size_t slots = 2) {
        CHECK(throws<std::invalid_argument>([&] {
            read_ep6_router_packet_pinned(q, src, staging, out_ids, out_w, slots);
        }));
        CHECK(q.copies == 0 && q.waits == 0);
    };
    reject(nullptr, p, i, w);
    reject(d, nullptr, i, w);
    reject(d, p, nullptr, w);
    reject(d, p, i, nullptr);
    reject(d, p, i, w, 0);
    reject(d, p, i, w, SIZE_MAX / ep6_router_packet_bytes(1) + 1);
    reject(d, p, i, w, SIZE_MAX / ep6_router_packet_bytes(1));  // address range wraps
    reject(d + 1, p, i, w);
    reject(d, p + 1, i, w);
    // All six buffer pairs, including partial overlaps away from the start.
    reject(d, d + 4, i, w);
    reject(d, p, reinterpret_cast<int32_t*>(d + 4), w);
    reject(d, p, i, reinterpret_cast<float*>(d + 12));
    reject(d, p, reinterpret_cast<int32_t*>(p + 4), w);
    reject(d, p, i, reinterpret_cast<float*>(p + 12));
    reject(d, p, i, reinterpret_cast<float*>(i + 1));
    q.ordered = false;
    reject(d, p, i, w);
    std::printf("EP6 pinned router readback: 6 exact packets, 16 invalid calls rejected before submission\n");
#endif
}

constexpr int dspark_begin[] = {0, 22, 44, 65, 86, 107, 128};

void test_dspark_route_plan() {
    constexpr int M = 43, slots = M * kDsparkTopK;
    std::array<int32_t, slots> ids;
    std::array<float, slots> w;
    for (int i = 0; i < slots; ++i) {
        ids[i] = std::min(i, 127);  // every expert once, then a duplicate in the last token
        w[i] = i * 0.01f;
    }
    const auto p = build_dspark_ep6_route_plan(ids.data(), w.data(), M);
    CHECK(p.M == M && p.total_hits() == slots && p.n_active_ranks() == kEpRanks);
    for (int r = 0; r < kEpRanks; ++r) {
        const auto& hits = p.rank_hits[r];
        const size_t first = dspark_begin[r];
        CHECK(hits.size() == dspark_begin[r + 1] - first + (r == 5));
        for (size_t j = 0; j < hits.size(); ++j) {
            const auto& hit = hits[j];
            const size_t i = first + j;
            CHECK(hit.token_idx == int(i / 3) && hit.slot_idx == int(i % 3));
            CHECK(hit.local_expert == ids[i] - dspark_begin[r] && bits(hit.weight) == bits(w[i]));
        }
        for (bool merge : {false, true}) {
            size_t next = 0;
            visit_ep6_gather_copies(hits, merge, [&](size_t src, size_t slot, size_t count) {
                CHECK(src == next && slot == first + src && count == (merge ? hits.size() : 1));
                next += count;
            }, kDsparkTopK);
            CHECK(next == hits.size());
        }
    }
    CHECK(throws<std::invalid_argument>([&] { build_dspark_ep6_route_plan(nullptr, w.data(), M); }));
    CHECK(throws<std::invalid_argument>([&] { build_dspark_ep6_route_plan(ids.data(), nullptr, M); }));
    CHECK(throws<std::invalid_argument>([&] { build_dspark_ep6_route_plan(ids.data(), w.data(), 0); }));
    for (int bad : {-1, 128, INT_MAX}) {
        ids.back() = bad;
        CHECK(throws<std::invalid_argument>([&] { build_dspark_ep6_route_plan(ids.data(), w.data(), M); }));
    }
}

void test_dspark_activation_span_cpu() {
    CHECK(ep6_dspark_activation_span_enabled("1"));
    CHECK(!ep6_dspark_activation_span_enabled(nullptr));
    for (const char* v : {"", "0", "10", "1 "}) CHECK(!ep6_dspark_activation_span_enabled(v));
    CHECK(ep6_dspark_activation_span({}, 5, true).count == 0);
    const std::vector<EpRankHit> wide{{1, 0, 0, 1.0f}};
    CHECK(ep6_dspark_activation_span(wide, 6, true).count == 6);
    constexpr size_t row = size_t(kEmbd) * sizeof(float);
    constexpr uint8_t poison = 0xa5;
    int tested = 0;
    for (int M = 1; M <= kDsparkPullSpanMaxM; ++M) {
        std::vector<uint8_t> source(size_t(M) * row), remote(source.size());
        for (size_t i = 0; i < source.size(); ++i) source[i] = uint8_t((i * 17 + i / row) % 163);
        for (int rank = 0, first_id = 0; rank < kEpRanks; first_id += kDsparkRankExperts[rank++]) {
            const int other_id = rank == 0 ? kDsparkRankExperts[0] : 0;
            for (unsigned mask = 1; mask < (1u << M); ++mask) {
                std::vector<int32_t> ids(size_t(M) * kDsparkTopK, other_id);
                std::vector<float> weights(ids.size(), 1.0f);
                int first = M, last = 0;
                for (int m = 0; m < M; ++m) {
                    if (!(mask & (1u << m))) continue;
                    ids[m * kDsparkTopK] = first_id;
                    ids[m * kDsparkTopK + 2] = first_id + 1;
                    first = std::min(first, m);
                    last = m;
                }
                const auto plan = build_dspark_ep6_route_plan(ids.data(), weights.data(), M);
                for (bool trim : {false, true}) {
                    const auto span = ep6_dspark_activation_span(plan.rank_hits[rank], M, trim);
                    const int start = trim ? first : 0, end = trim ? last + 1 : M;
                    CHECK(span.first == start && span.count == end - start);
                    if (span.first != start || span.count != end - start) continue;
                    std::fill(remote.begin(), remote.end(), poison);
                    const size_t off = size_t(span.first) * row;
                    std::memcpy(remote.data() + off, source.data() + off, size_t(span.count) * row);
                    for (const auto& hit : plan.rank_hits[rank]) {
                        const size_t at = size_t(hit.token_idx) * row;
                        CHECK(!std::memcmp(source.data() + at, remote.data() + at, row));
                    }
                    CHECK(std::all_of(remote.begin(), remote.begin() + off, [](auto v) { return v == poison; }));
                    CHECK(std::all_of(remote.begin() + size_t(end) * row, remote.end(),
                                      [](auto v) { return v == poison; }));
                    ++tested;
                }
            }
        }
    }
    CHECK(tested == 684);
    std::printf("DSpark EP6 activation span: %d full-width copy cases with canaries\n", tested);
    // General target ep6_activation_span across M=1, M=6, and M=64 (including tail/interior spans).
    {
        CHECK(ep6_activation_span({}, 64, true).count == 0);
        const std::vector<EpRankHit> one{{0, 0, 0, 1.0f}};
        CHECK(ep6_activation_span(one, 1, true).first == 0 && ep6_activation_span(one, 1, true).count == 1);
        const std::vector<EpRankHit> span6{{2, 0, 0, 1.0f}, {4, 3, 5, 0.5f}};
        CHECK(ep6_activation_span(span6, 6, true).first == 2 && ep6_activation_span(span6, 6, true).count == 3);
        CHECK(ep6_activation_span(span6, 6, false).first == 0 && ep6_activation_span(span6, 6, false).count == 6);
        const std::vector<EpRankHit> span64{{17, 1, 2, 1.0f}, {51, 4, 9, 0.5f}};
        CHECK(ep6_activation_span(span64, 64, true).first == 17 && ep6_activation_span(span64, 64, true).count == 35);
        CHECK(ep6_activation_span(span64, 64, false).first == 0 && ep6_activation_span(span64, 64, false).count == 64);
    }
}

void test_dspark_combine_cpu() {
    constexpr int M = 2, D = 2;
    float slots[] = {1e8f, -0.f, -1e8f, -0.f, 1.f, -0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    float sh[] = {2.f, -0.f, 3.f, 4.f};
    float out[M * D];
    combine_dspark_ep6_slots_cpu(slots, sh, out, M, D);
    CHECK(out[0] == 3.f && bits(out[1]) == 0x80000000u && out[2] == 12.f && out[3] == 16.f);
    combine_dspark_ep6_slots_cpu(slots, nullptr, out, M, D);
    CHECK(out[0] == 1.f && bits(out[1]) == 0 && out[2] == 9.f && out[3] == 12.f);
    CHECK(throws<std::invalid_argument>([&] { combine_dspark_ep6_slots_cpu(slots, sh, slots + 8, M, D); }));
    CHECK(throws<std::invalid_argument>([&] { combine_dspark_ep6_slots_cpu(slots, sh, sh, M, D); }));
    CHECK(throws<std::invalid_argument>([&] { combine_dspark_ep6_slots_cpu(slots, sh, out, M, 0); }));
    CHECK(throws<std::invalid_argument>([&] { combine_dspark_ep6_slots_cpu(nullptr, sh, out, M, D); }));
    CHECK(throws<std::invalid_argument>([&] { combine_dspark_ep6_slots_cpu(slots, sh, out, INT_MAX, INT_MAX); }));
}

void test_combine_cpu() {
    SplitMix64 rng{0xc0b1e};
    for (int M : {1, 2, 6, 16}) {
        const size_t n = static_cast<size_t>(M) * kEmbd;
        std::vector<float> slots(n * kTopK), sh(n), a(n), b(n), ref(n);
        for (auto& v : slots) v = rng.uniform(-4.0f, 4.0f);
        for (auto& v : sh) v = rng.uniform(-1.0f, 1.0f);
        combine_ep6_slots_cpu(slots.data(), sh.data(), a.data(), M);
        combine_ep6_slots_cpu(slots.data(), sh.data(), b.data(), M);
        CHECK(std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0);
        for (int m = 0; m < M; ++m)
            for (int d = 0; d < kEmbd; ++d) {
                const float* s = slots.data() + static_cast<size_t>(m) * kTopK * kEmbd + d;
                volatile float acc = s[0];
                for (int k = 1; k < kTopK; ++k) acc = acc + s[static_cast<size_t>(k) * kEmbd];
                ref[static_cast<size_t>(m) * kEmbd + d] = acc + sh[static_cast<size_t>(m) * kEmbd + d];
            }
        CHECK(std::memcmp(a.data(), ref.data(), n * sizeof(float)) == 0);
        std::vector<float> zeros(n, 0.0f), c(n), d(n);
        combine_ep6_slots_cpu(slots.data(), nullptr, c.data(), M);
        combine_ep6_slots_cpu(slots.data(), zeros.data(), d.data(), M);
        CHECK(std::memcmp(c.data(), d.data(), n * sizeof(float)) == 0);
    }
    // Fold order is the specified left fold, not pairwise: (((((1e8 + 1) - 1e8) + 1) + 0) + 0) = 1.
    const float s[kTopK] = {1e8f, 1.0f, -1e8f, 1.0f, 0.0f, 0.0f};
    float out = -7.0f;
    combine_ep6_slots_cpu(s, nullptr, &out, 1, 1);
    CHECK(bits(out) == bits(1.0f));
    const float neg0[kTopK] = {-0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f};
    const float shn = -0.0f;
    combine_ep6_slots_cpu(neg0, nullptr, &out, 1, 1);
    CHECK(bits(out) == 0u);  // -0 + (+0 shexp default) = +0
    combine_ep6_slots_cpu(neg0, &shn, &out, 1, 1);
    CHECK(bits(out) == 0x80000000u);
    const float inf_s[kTopK] = {INFINITY, -INFINITY, 0, 0, 0, 0};
    combine_ep6_slots_cpu(inf_s, nullptr, &out, 1, 1);
    CHECK(std::isnan(out));
    // Negative inputs.
    std::vector<float> buf(static_cast<size_t>(kTopK + 2) * kEmbd, 1.0f), dst(kEmbd);
    CHECK(throws<std::invalid_argument>([&] { combine_ep6_slots_cpu(buf.data(), nullptr, dst.data(), 0); }));
    CHECK(throws<std::invalid_argument>([&] { combine_ep6_slots_cpu(buf.data(), nullptr, dst.data(), 1, 0); }));
    CHECK(throws<std::invalid_argument>([&] { combine_ep6_slots_cpu(nullptr, nullptr, dst.data(), 1); }));
    CHECK(throws<std::invalid_argument>([&] { combine_ep6_slots_cpu(buf.data(), nullptr, nullptr, 1); }));
    CHECK(throws<std::invalid_argument>(
        [&] { combine_ep6_slots_cpu(buf.data(), nullptr, buf.data() + 3 * kEmbd, 1); }));
    CHECK(throws<std::invalid_argument>(
        [&] { combine_ep6_slots_cpu(buf.data(), buf.data() + 7 * kEmbd, buf.data() + 7 * kEmbd, 1); }));
}

void test_mode_parse() {
    CHECK(parse_ep_p2p_mode(nullptr) == EpP2pMode::Auto);
    CHECK(parse_ep_p2p_mode("") == EpP2pMode::Auto);
    CHECK(parse_ep_p2p_mode("auto") == EpP2pMode::Auto);
    CHECK(parse_ep_p2p_mode("1") == EpP2pMode::On);
    CHECK(parse_ep_p2p_mode("0") == EpP2pMode::Off);
    CHECK(throws<std::invalid_argument>([] { (void)parse_ep_p2p_mode("yes"); }));
    CHECK(throws<std::invalid_argument>([] { (void)parse_ep_p2p_mode("2"); }));
}

// ---------------------------------------------------------------------------------------------------
// GPU tests
// ---------------------------------------------------------------------------------------------------
#ifndef B70_SHARED_HOST_ONLY

struct DevBuf {
    sycl::queue* q = nullptr;
    void* p = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(sycl::queue& queue, size_t n) : q(&queue), bytes(n) {
        p = sycl::malloc_device(n ? n : 1, queue);
        if (!p) throw std::runtime_error("test malloc_device failed");
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : q(o.q), p(o.p), bytes(o.bytes) { o.p = nullptr; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        std::swap(q, o.q);
        std::swap(p, o.p);
        std::swap(bytes, o.bytes);
        return *this;
    }
    ~DevBuf() {
        if (p) {
            try { q->wait(); sycl::free(p, *q); } catch (...) {}
        }
    }
    template <class T> T* as() const { return static_cast<T*>(p); }
    void upload(const void* h, size_t n) { q->memcpy(p, h, n); q->wait_and_throw(); }
    void download(void* h, size_t n) const { q->memcpy(h, p, n); q->wait_and_throw(); }
    void poison() { q->memset(p, 0xff, bytes).wait_and_throw(); }
};

// Test expert: out[j, d] = (x[token_j, d] + bias_j) * weight_j. Add-then-multiply cannot contract to FMA.
struct TestExpertKernel {
    const float* x;
    const int32_t* tok;
    const float* bias;
    const float* w;
    float* out;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const size_t j = i / kEmbd, d = i - j * kEmbd;
        out[i] = (x[static_cast<size_t>(tok[j]) * kEmbd + d] + bias[j]) * w[j];
    }
};

float expert_bias(int rank, int local) { return float(rank) * 0.5f - float(local) * 0.03125f; }

struct TestExpertGpuPlanKernel {
    const float* x;
    const Dsv41Ep6GpuRankPlan36* plan;
    int rank;
    float* out;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        const int nh = plan->n_hits;
        const size_t total = static_cast<size_t>(nh) * kEmbd;
        if (i >= total) return;
        const size_t j = i / kEmbd, d = i - j * kEmbd;
        const float bias = float(rank) * 0.5f - float(plan->hit_expert[j]) * 0.03125f;
        out[i] = (x[static_cast<size_t>(plan->hit_tok[j]) * kEmbd + d] + bias) * plan->hit_weight[j];
    }
};

struct Fixture {
    static constexpr int kMaxM = 16;
    static constexpr int kRows = 2600;
    static constexpr int kMaxCand = 512;
    std::array<sycl::queue*, kEpRanks> q{};
    std::array<DevBuf, kEpRanks> st_src, st_dst, pre_src, pre_dst, x, sh, out, sc_tok, sc_bias, sc_w, gpu_ids, gpu_w;
    DevBuf embd_src, embd_dst, rows3, rows4, rows5, cand3, cand4, cand5;
    explicit Fixture(const std::array<sycl::queue*, kEpRanks>& qs) : q(qs) {
        const size_t sf = size_t(kMaxM) * kStreamFloats * 4, ef = size_t(kMaxM) * kEmbd * 4, pf = kMaxM * 16;
        for (int r = 0; r < kEpRanks; ++r) {
            sycl::queue& qq = *q[static_cast<size_t>(r)];
            st_src[r] = DevBuf(qq, sf); st_dst[r] = DevBuf(qq, sf);
            pre_src[r] = DevBuf(qq, pf); pre_dst[r] = DevBuf(qq, pf);
            x[r] = DevBuf(qq, ef); sh[r] = DevBuf(qq, ef); out[r] = DevBuf(qq, ef);
            sc_tok[r] = DevBuf(qq, kTopK * kMaxM * 4); sc_bias[r] = DevBuf(qq, kTopK * kMaxM * 4);
            sc_w[r] = DevBuf(qq, kTopK * kMaxM * 4);
            gpu_ids[r] = DevBuf(qq, kGpuRouteMaxSlots * 4);
            gpu_w[r] = DevBuf(qq, kGpuRouteMaxSlots * 4);
        }
        embd_src = DevBuf(*q[kEmbdOwnerRank], ef);
        embd_dst = DevBuf(*q[0], ef);
        const size_t rb = size_t(kRows) * kCompRowHalfs * 2;
        rows3 = DevBuf(*q[3], rb); rows4 = DevBuf(*q[4], rb); rows5 = DevBuf(*q[5], rb);
        const size_t cb = (kMaxCand + 2) * sizeof(int32_t);  // guards even at full capacity
        cand3 = DevBuf(*q[3], cb); cand4 = DevBuf(*q[4], cb); cand5 = DevBuf(*q[5], cb);
    }
};

struct ArmResult {
    std::vector<uint8_t> bytes;  // every output byte, in a fixed order
    int failures = 0;
};

template <class T>
void append(std::vector<uint8_t>& v, const std::vector<T>& h) {
    const auto* p = reinterpret_cast<const uint8_t*>(h.data());
    v.insert(v.end(), p, p + h.size() * sizeof(T));
}

ArmResult run_arm(const std::array<sycl::queue*, kEpRanks>& qs, Fixture& fx, EpP2pMode mode, const char* label,
                  int expected_p2p_edges = -1, int min_p2p_edges = 0) {
    const int fail0 = g_fail;
    ArmResult res;
    Dsv41Ep6Comm comm(qs, Fixture::kMaxM, Fixture::kMaxCand, 1024, mode, true);
    const int edges = comm.p2p_edge_count();
    std::printf("[%s] mode=%s same_device=%d p2p_edges=%d/30\n", label, ep_p2p_mode_name(mode),
                comm.same_device() ? 1 : 0, edges);
    if (expected_p2p_edges >= 0) CHECK(edges == expected_p2p_edges);
    if (min_p2p_edges > 0) CHECK(edges >= min_p2p_edges);
    SplitMix64 rng{0xd5a41e6};
    const int Ms[] = {1, 2, 6, 16};
    const char* report = std::getenv("B70_DSV41_EP_GATHER_REPORT");
    const bool report_gather = report && std::strcmp(report, "1") == 0;
    const bool coalesce_gather = ep6_gather_runs_enabled(std::getenv("B70_DSV41_EP_GATHER_RUNS"));
    struct GatherCase {
        int owner, M, pattern;
        size_t planned_copies;
        double exchange_us;
        bool exact;
    };
    std::vector<GatherCase> gather_cases;
    if (report_gather) gather_cases.reserve(kEpRanks * std::size(Ms) * 6);

    // 1. Embedding handoff 4 -> 0.
    for (int M : Ms) {
        std::vector<float> h(size_t(M) * kEmbd), got(h.size());
        for (auto& v : h) v = rng.uniform(-2.0f, 2.0f);
        fx.embd_src.upload(h.data(), h.size() * 4);
        fx.embd_dst.poison();
        comm.handoff_embedding_4_to_0(fx.embd_src.as<float>(), fx.embd_dst.as<float>(), M);
        fx.embd_dst.download(got.data(), got.size() * 4);
        CHECK(std::memcmp(h.data(), got.data(), h.size() * 4) == 0);
        append(res.bytes, got);
    }
    // 2. Owner-state handoff on all 30 directed edges (the five model handoffs are 0->1 .. 4->5).
    for (int s = 0; s < kEpRanks; ++s)
        for (int d = 0; d < kEpRanks; ++d) {
            if (s == d) continue;
            for (int M : Ms) {
                std::vector<float> hs(size_t(M) * kStreamFloats), hp(size_t(M) * kHcStreams);
                for (auto& v : hs) v = rng.uniform(-3.0f, 3.0f);
                for (auto& v : hp) v = rng.uniform(0.0f, 1.0f);
                fx.st_src[s].upload(hs.data(), hs.size() * 4);
                fx.pre_src[s].upload(hp.data(), hp.size() * 4);
                fx.st_dst[d].poison();
                fx.pre_dst[d].poison();
                const bool with_pre = (M != 2);  // M=2 exercises the nullable pre_prev path
                comm.handoff_owner_state(s, d, fx.st_src[s].as<float>(), with_pre ? fx.pre_src[s].as<float>() : nullptr,
                                         fx.st_dst[d].as<float>(), fx.pre_dst[d].as<float>(), M);
                std::vector<float> gs(hs.size()), gp(hp.size());
                fx.st_dst[d].download(gs.data(), gs.size() * 4);
                fx.pre_dst[d].download(gp.data(), gp.size() * 4);
                CHECK(std::memcmp(hs.data(), gs.data(), hs.size() * 4) == 0);
                if (with_pre) {
                    CHECK(std::memcmp(hp.data(), gp.data(), hp.size() * 4) == 0);
                } else {
                    for (float v : gp) CHECK(bits(v) == 0xffffffffu);
                }
                append(res.bytes, gs);
                append(res.bytes, gp);
            }
        }
    // 3. Source-20 mirrors: incremental rows + candidates, then rollback refill.
    {
        const size_t rh = size_t(Fixture::kRows) * kCompRowHalfs;
        std::vector<uint16_t> src(rh), g4(rh), g5(rh);
        for (auto& v : src) v = static_cast<uint16_t>(rng.next());
        fx.rows3.upload(src.data(), rh * 2);
        fx.rows4.poison();
        fx.rows5.poison();
        auto check_mirror = [&](int offset, int rows, const std::vector<int32_t>& cand) {
            // Unlike the poisoned destinations, all source guards are nonnegative.
            // Overcopying even a single ID in either direction must be visible.
            std::vector<int32_t> padded(Fixture::kMaxCand + 2, INT32_MAX);
            std::copy(cand.begin(), cand.end(), padded.begin() + 1);
            fx.cand3.upload(padded.data(), fx.cand3.bytes);
            fx.cand4.poison();
            fx.cand5.poison();
            const auto before = comm.stats(Dsv41Ep6Comm::kMirror);
            comm.mirror_source20_rows(fx.rows3.as<sycl::half>(), fx.rows4.as<sycl::half>(), fx.rows5.as<sycl::half>(),
                                      offset, rows, fx.cand3.as<int32_t>() + 1, fx.cand4.as<int32_t>() + 1,
                                      fx.cand5.as<int32_t>() + 1, static_cast<int>(cand.size()));
            const auto after = comm.stats(Dsv41Ep6Comm::kMirror);
            const size_t payload = size_t(rows) * kCompRowHalfs * sizeof(sycl::half) + cand.size() * sizeof(int32_t);
            CHECK(after.calls == before.calls + 1 && after.bytes == before.bytes + 2 * payload);
            std::vector<int32_t> expected(padded.size(), -1), c4(padded.size()), c5(padded.size());
            std::copy(cand.begin(), cand.end(), expected.begin() + 1);
            fx.cand4.download(c4.data(), fx.cand4.bytes);
            fx.cand5.download(c5.data(), fx.cand5.bytes);
            CHECK(c4 == expected && c5 == expected);
            append(res.bytes, c4);
            append(res.bytes, c5);
        };
        const int cuts[] = {0, 1, 7, 1100, Fixture::kRows};
        for (int c = 0; c + 1 < 5; ++c) {
            const int n_cand = c == 0 ? 0 : 1 + rng.below(Fixture::kMaxCand);
            // Preserve the Wave-17H random stream for the later exchange cases.
            std::vector<int32_t> cand(static_cast<size_t>(std::max(1, n_cand)));
            for (auto& v : cand) v = rng.below(cuts[c + 1]);
            cand.resize(static_cast<size_t>(n_cand));
            check_mirror(cuts[c], cuts[c + 1] - cuts[c], cand);
            fx.rows4.download(g4.data(), rh * 2);
            fx.rows5.download(g5.data(), rh * 2);
            const size_t done = size_t(cuts[c + 1]) * kCompRowHalfs;
            CHECK(std::memcmp(src.data(), g4.data(), done * 2) == 0);
            CHECK(std::memcmp(src.data(), g5.data(), done * 2) == 0);
            for (size_t i = done; i < rh; ++i) CHECK(g4[i] == 0xffffu && g5[i] == 0xffffu);
        }
        append(res.bytes, g4);
        // Rollback: rank 3 restores a snapshot (rows rewritten); mirrors are poisoned and refilled up to 1500.
        for (size_t i = 0; i < size_t(1500) * kCompRowHalfs; ++i) src[i] = static_cast<uint16_t>(rng.next());
        fx.rows3.upload(src.data(), rh * 2);
        fx.rows4.poison();
        fx.rows5.poison();
        comm.refill_source20_mirrors(reinterpret_cast<const sycl::half*>(fx.rows3.p), fx.rows4.as<sycl::half>(),
                                     fx.rows5.as<sycl::half>(), 1500);
        fx.rows4.download(g4.data(), rh * 2);
        fx.rows5.download(g5.data(), rh * 2);
        const size_t done = size_t(1500) * kCompRowHalfs;
        CHECK(std::memcmp(src.data(), g4.data(), done * 2) == 0);
        CHECK(std::memcmp(src.data(), g5.data(), done * 2) == 0);
        for (size_t i = done; i < rh; ++i) CHECK(g4[i] == 0xffffu && g5[i] == 0xffffu);
        append(res.bytes, g4);
        append(res.bytes, g5);
        // #355. Leave the first row beyond the restored prefix poisoned.
        for (int n_cand : {1, 32, 128, 512}) {
            std::vector<int32_t> cand(static_cast<size_t>(n_cand));
            for (int j = 0; j < n_cand; ++j) cand[j] = (n_cand + 17 * j) % 1500;
            check_mirror(1500, 0, cand);
        }
        for (int bad : {-1, Fixture::kMaxCand + 1}) {
            CHECK(throws<std::invalid_argument>([&] {
                comm.mirror_source20_rows(fx.rows3.as<sycl::half>(), fx.rows4.as<sycl::half>(), fx.rows5.as<sycl::half>(),
                                          1500, 0, fx.cand3.as<int32_t>(), fx.cand4.as<int32_t>(),
                                          fx.cand5.as<int32_t>(), bad);
            }));
        }
        fx.rows4.download(g4.data(), rh * 2);
        fx.rows5.download(g5.data(), rh * 2);
        CHECK(std::memcmp(src.data(), g4.data(), done * 2) == 0 && std::memcmp(src.data(), g5.data(), done * 2) == 0);
        for (size_t i = done; i < rh; ++i) CHECK(g4[i] == 0xffffu && g5[i] == 0xffffu);
    }
    // 4. exchange_moe_ep6 on every owner rank, M = 1/2/6/16, six routing patterns, with and without shexp.
    auto run_local = [&](int r, const EpRankHit* hits, int n, const float* xr, float* outr) {
        std::vector<int32_t> tok(static_cast<size_t>(n));
        std::vector<float> bias(static_cast<size_t>(n)), w(static_cast<size_t>(n));
        for (int j = 0; j < n; ++j) {
            tok[j] = hits[j].token_idx;
            bias[j] = expert_bias(r, hits[j].local_expert);
            w[j] = hits[j].weight;
        }
        fx.sc_tok[r].upload(tok.data(), tok.size() * 4);
        fx.sc_bias[r].upload(bias.data(), bias.size() * 4);
        fx.sc_w[r].upload(w.data(), w.size() * 4);
        const size_t total = size_t(n) * kEmbd;
        comm.queue(r).parallel_for(sycl::nd_range<1>{sycl::range<1>{(total + 255) / 256 * 256}, sycl::range<1>{256}},
                                   TestExpertKernel{xr, fx.sc_tok[r].as<int32_t>(), fx.sc_bias[r].as<float>(),
                                                    fx.sc_w[r].as<float>(), outr, total});
    };
    for (int owner = 0; owner < kEpRanks; ++owner)
        for (int M : Ms)
            for (int pat = 0; pat < 6; ++pat) {
                const size_t n = size_t(M) * kEmbd;
                std::vector<int32_t> ids(size_t(M) * kTopK);
                std::vector<float> w(ids.size()), hx(n), hs(n), slots(n * kTopK), want(n), got(n), gat(n * kTopK);
                for (int m = 0; m < M; ++m)
                    for (int k = 0; k < kTopK; ++k) {
                        int32_t& id = ids[size_t(m) * kTopK + k];
                        switch (pat) {
                            case 0: id = rng.below(kTotalExperts); break;              // random
                            case 1: id = ((owner + 3) % kEpRanks) * 64 + k; break;     // all six on one rank
                            case 2: id = (k < 5 ? 0 : 5) * 64 + rng.below(64); break;  // skewed
                            case 3: id = ((k & 1) ? 4 : 1) * 64 + rng.below(64); break;  // empty ranks
                            case 4: id = k * 64 + (m + k) % 64; break;                 // balanced
                            default: id = 200; break;                                  // duplicates
                        }
                        w[size_t(m) * kTopK + k] = rng.uniform(0.0f, 1.5f);
                    }
                for (auto& v : hx) v = rng.uniform(-2.0f, 2.0f);
                for (auto& v : hs) v = rng.uniform(-1.0f, 1.0f);
                for (int m = 0; m < M; ++m)
                    for (int k = 0; k < kTopK; ++k) {
                        const int id = ids[size_t(m) * kTopK + k];
                        const float b = expert_bias(id / 64, id % 64), wk = w[size_t(m) * kTopK + k];
                        for (int d = 0; d < kEmbd; ++d)
                            slots[(size_t(m) * kTopK + k) * kEmbd + d] = (hx[size_t(m) * kEmbd + d] + b) * wk;
                    }
                const bool with_sh = (pat + M) % 2 == 0;
                combine_ep6_slots_cpu(slots.data(), with_sh ? hs.data() : nullptr, want.data(), M);
                fx.x[owner].upload(hx.data(), n * 4);
                // Simulate shared work with a device copy on the owner queue, including
                // pattern 1 at M=1 where the owner has no local experts to run.
                if (with_sh) {
                    fx.st_src[owner].upload(hs.data(), n * 4);
                    fx.sh[owner].poison();
                }
                int owner_calls = 0;
                auto on_owner_ready = [&] {
                    ++owner_calls;
                    comm.queue(owner).memcpy(fx.sh[owner].p, fx.st_src[owner].p, n * 4);
                };
                fx.out[owner].poison();
                if ((pat & 1) == 0)
                    (void)comm.try_enqueue_preexport_x(owner, fx.x[owner].as<float>(), M);
                const double before = report_gather ? comm.stats(Dsv41Ep6Comm::kExchange).seconds : 0.0;
                const auto plan = with_sh
                    ? comm.exchange_moe_ep6(owner, M, fx.x[owner].as<float>(), ids.data(), w.data(), run_local,
                                            fx.sh[owner].as<float>(), fx.out[owner].as<float>(), on_owner_ready)
                    : comm.exchange_moe_ep6(owner, M, fx.x[owner].as<float>(), ids.data(), w.data(), run_local,
                                            nullptr, fx.out[owner].as<float>());
                CHECK(owner_calls == int(with_sh));
                const double exchange_us = report_gather
                    ? 1e6 * (comm.stats(Dsv41Ep6Comm::kExchange).seconds - before) : 0.0;
                comm.queue(owner).wait_and_throw();
                fx.out[owner].download(got.data(), n * 4);
                comm.queue(owner).memcpy(gat.data(), comm.last_gather_dev(owner), n * kTopK * 4);
                comm.queue(owner).wait_and_throw();
                const bool ok_out = std::memcmp(want.data(), got.data(), n * 4) == 0;
                const bool ok_gather = std::memcmp(slots.data(), gat.data(), n * kTopK * 4) == 0;
                CHECK(ok_out);
                CHECK(ok_gather);
                if (report_gather) {
                    size_t copies = 0;
                    for (const auto& hits : plan.rank_hits)
                        visit_ep6_gather_copies(hits, coalesce_gather, [&](size_t, size_t, size_t) { ++copies; });
                    gather_cases.push_back({owner, M, pat, copies, exchange_us, ok_out && ok_gather});
                }
                if (!ok_out || !ok_gather)
                    std::fprintf(stderr, "[%s] exchange mismatch owner=%d M=%d pattern=%d\n", label, owner, M, pat);
                append(res.bytes, got);
                append(res.bytes, gat);
            }
    // Print after the shape sweep so stdout is outside adjacent measurements.
    for (const auto& c : gather_cases)
        std::printf("[%s] ep6_exchange gather_runs=%d owner=%d M=%d pattern=%d planned_copies=%zu "
                    "exchange_us=%.3f parity=%s\n", label, int(coalesce_gather), c.owner, c.M, c.pattern,
                    c.planned_copies, c.exchange_us, c.exact ? "exact" : "different");
    // Pipeline stress: interleave try_enqueue_preexport_x -> handoff_owner_state / mirror_source20_rows ->
    // back-to-back exchange_moe_ep6 across all 6 distinct owner buffers without draining fx.out in between so
    // N-2 phase combines overlap and trigger wait_phase_combine(ph) inside exchange_impl.
    std::array<std::vector<float>, kEpRanks> pipe_want;
    std::array<int, kEpRanks> pipe_M{};
    for (int step = 0; step < kEpRanks; ++step) {
        const int owner = step;
        const int next_owner = (step + 1) % kEpRanks;
        const int M = (step % 2) ? 6 : 1;
        pipe_M[step] = M;
        const size_t n = size_t(M) * kEmbd;
        std::vector<int32_t> ids(size_t(M) * kTopK);
        std::vector<float> w(ids.size()), hx(n), hs(n), hpre(size_t(M) * kHcStreams), slots(n * kTopK),
            hstreams(size_t(M) * kStreamFloats);
        pipe_want[step].resize(n);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < kTopK; ++k) {
                ids[size_t(m) * kTopK + k] = rng.below(kTotalExperts);
                w[size_t(m) * kTopK + k] = rng.uniform(0.0f, 1.5f);
            }
        for (auto& v : hx) v = rng.uniform(-2.0f, 2.0f);
        for (auto& v : hs) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hpre) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : hstreams) v = rng.uniform(-1.0f, 1.0f);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < kTopK; ++k) {
                const int id = ids[size_t(m) * kTopK + k];
                const float b = expert_bias(id / 64, id % 64), wk = w[size_t(m) * kTopK + k];
                for (int d = 0; d < kEmbd; ++d)
                    slots[(size_t(m) * kTopK + k) * kEmbd + d] = (hx[size_t(m) * kEmbd + d] + b) * wk;
            }
        combine_ep6_slots_cpu(slots.data(), hs.data(), pipe_want[step].data(), M);
        fx.x[owner].upload(hx.data(), n * 4);
        fx.st_src[owner].upload(hstreams.data(), hstreams.size() * 4);
        fx.pre_src[owner].upload(hpre.data(), hpre.size() * 4);
        fx.st_dst[next_owner].poison();
        fx.pre_dst[next_owner].poison();
        fx.sh[owner].upload(hs.data(), n * 4);
        fx.out[owner].poison();
        (void)comm.try_enqueue_preexport_x(owner, fx.x[owner].as<float>(), M);
        comm.handoff_owner_state(owner, next_owner, fx.st_src[owner].as<float>(), fx.pre_src[owner].as<float>(),
                                 fx.st_dst[next_owner].as<float>(), fx.pre_dst[next_owner].as<float>(), M);
        std::vector<float> gst(hstreams.size()), gpre(hpre.size());
        fx.st_dst[next_owner].download(gst.data(), gst.size() * 4);
        fx.pre_dst[next_owner].download(gpre.data(), gpre.size() * 4);
        CHECK(std::memcmp(hstreams.data(), gst.data(), gst.size() * 4) == 0);
        CHECK(std::memcmp(hpre.data(), gpre.data(), gpre.size() * 4) == 0);
        std::vector<sycl::half> mr(64 * kCompRowHalfs, sycl::half(1.25f + 0.125f * float(step))), m4(64 * kCompRowHalfs), m5(64 * kCompRowHalfs);
        fx.rows3.upload(mr.data(), mr.size() * 2);
        fx.rows4.poison();
        fx.rows5.poison();
        comm.mirror_source20_rows(fx.rows3.as<sycl::half>(), fx.rows4.as<sycl::half>(), fx.rows5.as<sycl::half>(), 0,
                                  64, nullptr, nullptr, nullptr, 0);
        fx.rows4.download(m4.data(), m4.size() * 2);
        fx.rows5.download(m5.data(), m5.size() * 2);
        CHECK(std::memcmp(mr.data(), m4.data(), mr.size() * 2) == 0);
        CHECK(std::memcmp(mr.data(), m5.data(), mr.size() * 2) == 0);
        comm.exchange_moe_ep6(owner, M, fx.x[owner].as<float>(), ids.data(), w.data(), run_local,
                              fx.sh[owner].as<float>(), fx.out[owner].as<float>());
    }
    comm.wait_pending_combines();
    for (int step = 0; step < kEpRanks; ++step) {
        const size_t n = size_t(pipe_M[step]) * kEmbd;
        std::vector<float> got(n);
        comm.queue(step).wait_and_throw();
        fx.out[step].download(got.data(), n * 4);
        CHECK(std::memcmp(pipe_want[step].data(), got.data(), n * 4) == 0);
        append(res.bytes, got);
    }
    // Negative: unordered rejects and bad arguments.
    CHECK(throws<std::invalid_argument>([&] {
        comm.handoff_embedding_4_to_0(fx.embd_src.as<float>(), fx.embd_dst.as<float>(), Fixture::kMaxM + 1);
    }));
    CHECK(throws<std::invalid_argument>([&] { comm.handoff_owner_state(0, 6, nullptr, nullptr, nullptr, nullptr, 1); }));
    {
        std::vector<int32_t> ids(kTopK, 0);
        std::vector<float> w(kTopK, 1.0f);
        CHECK(throws<std::invalid_argument>([&] {
            comm.exchange_moe_ep6(0, 1, fx.x[0].as<float>(), ids.data(), w.data(), run_local, nullptr, fx.x[0].as<float>());
        }));
    }
    const char* names[] = {"embd_handoff", "owner_state", "source20_mirror", "exchange_moe_ep6"};
    for (int p = 0; p < 4; ++p) {
        const auto& s = comm.stats(p);
        std::printf("[%s]   %-17s calls=%llu avg_us=%.1f bytes=%llu\n", label, names[p],
                    static_cast<unsigned long long>(s.calls), s.calls ? 1e6 * s.seconds / double(s.calls) : 0.0,
                    static_cast<unsigned long long>(s.bytes));
    }
    // Keep the target timing sweep above independent of the draft cases. Reuse
    // its communicator and allocations, including the most recent gather phases.
    const size_t exchange_bytes = comm.total_exchange_bytes();
    const int owner = kHeadOwnerRank;
    for (bool skewed : {false, true}) {
        const int cur_owner = skewed ? 1 : owner;
        for (int M : {1, 2, 5, Fixture::kMaxM}) {
            const size_t n = size_t(M) * kEmbd, bytes = n * sizeof(float);
            std::vector<float> x(n), sh(n), got(n), want(n), slots(n * kDsparkTopK), gather(slots.size());
            std::vector<int32_t> ids(size_t(M) * kDsparkTopK);
            std::vector<float> weights(ids.size());
            for (float& v : x) v = rng.uniform(-2.0f, 2.0f);
            for (float& v : sh) v = rng.uniform(-1.0f, 1.0f);
            if (!skewed) {
                fx.embd_src.upload(x.data(), bytes);
                fx.x[cur_owner].poison();
                comm.handoff_embedding(4, 5, fx.embd_src.as<float>(), fx.x[cur_owner].as<float>(), M);
                fx.x[cur_owner].download(got.data(), bytes);
                CHECK(!std::memcmp(x.data(), got.data(), bytes));
                append(res.bytes, got);
            } else {
                fx.x[cur_owner].upload(x.data(), bytes);
            }
            for (size_t i = 0; i < ids.size(); ++i) {
                const int r = skewed ? 0 : int(i / 2 % kEpRanks);
                ids[i] = skewed ? int32_t(i % kDsparkRankExperts[0])
                                : ((i & 1) ? dspark_begin[r + 1] - 1 : dspark_begin[r]);
                weights[i] = rng.uniform(0.0f, 1.5f);
                const float bias = expert_bias(r, ids[i] - dspark_begin[r]);
                for (int d = 0; d < kEmbd; ++d)
                    slots[i * kEmbd + d] = (x[(i / kDsparkTopK) * kEmbd + d] + bias) * weights[i];
            }
            fx.st_src[cur_owner].upload(sh.data(), bytes);
            for (bool with_sh : {false, true}) {
                combine_dspark_ep6_slots_cpu(slots.data(), with_sh ? sh.data() : nullptr, want.data(), M);
                fx.sh[cur_owner].poison();
                fx.out[cur_owner].poison();
                int calls = 0;
                auto on_ready = [&] {
                    ++calls;
                    comm.queue(cur_owner).memcpy(fx.sh[cur_owner].p, fx.st_src[cur_owner].p, bytes);
                };
                const auto plan = with_sh
                    ? comm.exchange_dspark_ep6(cur_owner, M, fx.x[cur_owner].as<float>(), ids.data(), weights.data(), run_local,
                                               fx.sh[cur_owner].as<float>(), fx.out[cur_owner].as<float>(), on_ready)
                    : comm.exchange_dspark_ep6(cur_owner, M, fx.x[cur_owner].as<float>(), ids.data(), weights.data(), run_local,
                                               nullptr, fx.out[cur_owner].as<float>());
                CHECK(calls == int(with_sh) && plan.total_hits() == ids.size());
                if (skewed) CHECK(plan.rank_hits[size_t(cur_owner)].empty());
                comm.queue(cur_owner).wait_and_throw();
                fx.out[cur_owner].download(got.data(), bytes);
                comm.queue(cur_owner).memcpy(gather.data(), comm.last_gather_dev(cur_owner), bytes * kDsparkTopK);
                comm.queue(cur_owner).wait_and_throw();
                CHECK(!std::memcmp(want.data(), got.data(), bytes));
                CHECK(!std::memcmp(slots.data(), gather.data(), bytes * kDsparkTopK));
                append(res.bytes, got);
                append(res.bytes, gather);
            }
        }
    }
    // Positive same-rank handoff_embedding check with disjoint buffers.
    {
        std::vector<float> x(kEmbd, 1.25f), got(kEmbd, 0.0f);
        fx.embd_src.upload(x.data(), kEmbd * sizeof(float));
        fx.x[kEmbdOwnerRank].poison();
        comm.handoff_embedding(kEmbdOwnerRank, kEmbdOwnerRank, fx.embd_src.as<float>(), fx.x[kEmbdOwnerRank].as<float>(), 1);
        fx.x[kEmbdOwnerRank].download(got.data(), kEmbd * sizeof(float));
        CHECK(!std::memcmp(x.data(), got.data(), kEmbd * sizeof(float)));
    }
    CHECK(comm.total_exchange_bytes() == exchange_bytes && comm.p2p_edge_count() == edges);
    CHECK(throws<std::invalid_argument>([&] {
        comm.handoff_embedding(4, 4, fx.embd_src.as<float>(), fx.embd_src.as<float>() + 1, 1);
    }));
    CHECK(throws<std::invalid_argument>([&] {
        comm.handoff_embedding(4, 6, fx.embd_src.as<float>(), fx.x[owner].as<float>(), 1);
    }));
    // Direct combine odd-D scalar (Vec4=false), unaligned Vec4=false fallback, !HasShexp -0.0f parity,
    // and both TopK=6 / TopK=3 (DSpark) 0-ULP parity vs CPU oracle.
    if (mode == EpP2pMode::On) {
        auto& q0 = *qs[0];
        auto run_dc_case = [&](int topk, int D_case, bool with_shexp, bool unalign_out) {
            constexpr int M_dc = 3;
            std::vector<float> h_ranks[kEpRanks];
            for (int r = 0; r < kEpRanks; ++r) h_ranks[r].resize(size_t(M_dc * 2) * D_case);
            std::vector<float> h_sh(size_t(M_dc) * D_case), h_slots(size_t(M_dc) * topk * D_case),
                want(size_t(M_dc) * D_case);
            EpDirectSlotMap96 smap{};
            std::array<int, kEpRanks> nxt{};
            for (int m = 0; m < M_dc; ++m) {
                for (int k = 0; k < topk; ++k) {
                    const int r = (m + k * 2) % kEpRanks;
                    const int hidx = nxt[size_t(r)]++;
                    smap.set(m * topk + k, uint16_t((uint16_t(r) & 7u) | (uint16_t(hidx) << 3)));
                    for (int d = 0; d < D_case; ++d) {
                        const float v = (d == 0) ? -0.0f : ((d == 1 && k < 2) ? -0.0f : rng.uniform(-2.0f, 2.0f));
                        h_ranks[r][size_t(hidx) * D_case + d] = v;
                        h_slots[(size_t(m) * topk + k) * D_case + d] = v;
                    }
                }
            }
            for (auto& v : h_sh) v = rng.uniform(-1.0f, 1.0f);
            if (topk == kDsparkTopK)
                combine_dspark_ep6_slots_cpu(h_slots.data(), with_shexp ? h_sh.data() : nullptr, want.data(), M_dc,
                                             D_case);
            else
                combine_ep6_slots_cpu(h_slots.data(), with_shexp ? h_sh.data() : nullptr, want.data(), M_dc, D_case);
            std::array<void*, kEpRanks> dev_p{};
            for (int r = 0; r < kEpRanks; ++r) {
                dev_p[size_t(r)] = sycl::malloc_device<float>(h_ranks[r].size(), q0);
                q0.memcpy(dev_p[size_t(r)], h_ranks[r].data(), h_ranks[r].size() * sizeof(float));
            }
            float* dev_sh = with_shexp ? sycl::malloc_device<float>(h_sh.size(), q0) : nullptr;
            float* dev_out_base = sycl::malloc_device<float>(want.size() + 4, q0);
            float* dev_out = dev_out_base + (unalign_out ? 1 : 0);
            if (with_shexp) q0.memcpy(dev_sh, h_sh.data(), h_sh.size() * sizeof(float));
            q0.wait_and_throw();
            if (topk == kDsparkTopK)
                launch_direct_combine<kDsparkTopK>(q0, static_cast<float*>(dev_p[0]), static_cast<float*>(dev_p[1]),
                                                   static_cast<float*>(dev_p[2]), static_cast<float*>(dev_p[3]),
                                                   static_cast<float*>(dev_p[4]), static_cast<float*>(dev_p[5]),
                                                   dev_sh, dev_out, smap, M_dc, D_case);
            else
                launch_direct_combine<kTopK>(q0, static_cast<float*>(dev_p[0]), static_cast<float*>(dev_p[1]),
                                             static_cast<float*>(dev_p[2]), static_cast<float*>(dev_p[3]),
                                             static_cast<float*>(dev_p[4]), static_cast<float*>(dev_p[5]),
                                             dev_sh, dev_out, smap, M_dc, D_case);
            std::vector<float> got(want.size());
            q0.memcpy(got.data(), dev_out, want.size() * sizeof(float));
            q0.wait_and_throw();
            CHECK(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0);
            for (void* p : dev_p) sycl::free(p, q0);
            if (dev_sh) sycl::free(dev_sh, q0);
            sycl::free(dev_out_base, q0);
        };
        for (int D_case : {127, 256}) {
            run_dc_case(kTopK, D_case, true, false);
            run_dc_case(kTopK, D_case, false, false);
        }
        run_dc_case(kTopK, 256, false, true);
        run_dc_case(kDsparkTopK, 256, true, false);
        run_dc_case(kDsparkTopK, 127, false, false);
    }
    // 5. Device-resident GPU route plan + zero-host-wait mailbox (target M=1,2,6 + DSpark M=1,2,5,8 + 40-block pipeline + mixed GPU/host transitions).
    if (comm.can_gpu_route_moe_ep6(1)) {
        auto run_local_gpu = [&](int r, const Dsv41Ep6GpuRankPlan36* d_rp, const float* xr, float* outr, int max_hits) {
            const size_t total = static_cast<size_t>(max_hits) * kEmbd;
            comm.queue(r).parallel_for(
                sycl::nd_range<1>{sycl::range<1>{(total + 255) / 256 * 256}, sycl::range<1>{256}},
                TestExpertGpuPlanKernel{xr, d_rp, r, outr});
        };
        for (int owner_g : {0, 3, 5}) {
            for (int M : {1, 2, 6}) {
                for (int pat : {0, 1, 2, 3, 4, 5}) {
                    const size_t n = size_t(M) * kEmbd;
                    std::vector<int32_t> ids(size_t(M) * kTopK);
                    std::vector<float> w(ids.size()), hx(n), hs(n), slots(n * kTopK), want(n), got(n), gat(n * kTopK);
                    for (int m = 0; m < M; ++m)
                        for (int k = 0; k < kTopK; ++k) {
                            int32_t& id = ids[size_t(m) * kTopK + k];
                            switch (pat) {
                                case 0: id = rng.below(kTotalExperts); break;
                                case 1: id = ((owner_g + 3) % kEpRanks) * 64 + k; break;
                                case 2: id = (k < 5 ? 0 : 5) * 64 + rng.below(64); break;
                                case 3: id = ((k & 1) ? 4 : 1) * 64 + rng.below(64); break;
                                case 4: id = k * 64 + (m + k) % 64; break;
                                default: id = 200; break;
                            }
                            w[size_t(m) * kTopK + k] = rng.uniform(0.0f, 1.5f);
                        }
                    for (auto& v : hx) v = rng.uniform(-2.0f, 2.0f);
                    for (auto& v : hs) v = rng.uniform(-1.0f, 1.0f);
                    for (int m = 0; m < M; ++m)
                        for (int k = 0; k < kTopK; ++k) {
                            const int id = ids[size_t(m) * kTopK + k];
                            const float b = expert_bias(id / 64, id % 64), wk = w[size_t(m) * kTopK + k];
                            for (int d = 0; d < kEmbd; ++d)
                                slots[(size_t(m) * kTopK + k) * kEmbd + d] = (hx[size_t(m) * kEmbd + d] + b) * wk;
                        }
                    const bool with_sh = (pat + M) % 2 == 0;
                    const bool group_hits = (pat % 2) == 0;
                    combine_ep6_slots_cpu(slots.data(), with_sh ? hs.data() : nullptr, want.data(), M);
                    fx.x[owner_g].upload(hx.data(), n * 4);
                    fx.gpu_ids[owner_g].upload(ids.data(), ids.size() * 4);
                    fx.gpu_w[owner_g].upload(w.data(), w.size() * 4);
                    if (with_sh) {
                        fx.st_src[owner_g].upload(hs.data(), n * 4);
                        fx.sh[owner_g].poison();
                    }
                    fx.out[owner_g].poison();
                    int owner_calls = 0;
                    auto on_ready = [&] {
                        ++owner_calls;
                        comm.queue(owner_g).memcpy(fx.sh[owner_g].p, fx.st_src[owner_g].p, n * 4);
                    };
                    if (with_sh)
                        comm.exchange_moe_ep6_gpu(owner_g, M, fx.x[owner_g].as<float>(),
                                                  fx.gpu_ids[owner_g].as<int32_t>(), fx.gpu_w[owner_g].as<float>(),
                                                  run_local_gpu, fx.sh[owner_g].as<float>(), fx.out[owner_g].as<float>(),
                                                  group_hits, on_ready);
                    else
                        comm.exchange_moe_ep6_gpu(owner_g, M, fx.x[owner_g].as<float>(),
                                                  fx.gpu_ids[owner_g].as<int32_t>(), fx.gpu_w[owner_g].as<float>(),
                                                  run_local_gpu, nullptr, fx.out[owner_g].as<float>(), group_hits);
                    CHECK(owner_calls == int(with_sh));
                    comm.wait_gpu_route_pending();
                    fx.out[owner_g].download(got.data(), n * 4);
                    comm.queue(owner_g).memcpy(gat.data(), comm.last_gather_dev(owner_g), n * kTopK * 4);
                    comm.queue(owner_g).wait_and_throw();
                    CHECK(std::memcmp(want.data(), got.data(), n * 4) == 0);
                    CHECK(std::memcmp(slots.data(), gat.data(), n * kTopK * 4) == 0);
                }
            }
        }
        // DSpark GPU-route sweep (M = 1, 2, 5, 8) including skewed zero-owner hits.
        for (int M : {1, 2, 5, 8}) {
            if (!comm.can_gpu_route_dspark_ep6(M)) continue;
            for (bool skewed : {false, true}) {
                const int cur_owner = skewed ? 1 : kHeadOwnerRank;
                const size_t n = size_t(M) * kEmbd;
                std::vector<int32_t> ids(size_t(M) * kDsparkTopK);
                std::vector<float> w(ids.size()), hx(n), hs(n), slots(n * kDsparkTopK), want(n), got(n), gat(n * kDsparkTopK);
                for (float& v : hx) v = rng.uniform(-2.0f, 2.0f);
                for (float& v : hs) v = rng.uniform(-1.0f, 1.0f);
                for (size_t i = 0; i < ids.size(); ++i) {
                    const int r = skewed ? 0 : int(i / 2 % kEpRanks);
                    ids[i] = skewed ? int32_t(i % kDsparkRankExperts[0])
                                    : ((i & 1) ? dspark_begin[r + 1] - 1 : dspark_begin[r]);
                    w[i] = rng.uniform(0.0f, 1.5f);
                    const float bias = expert_bias(r, ids[i] - dspark_begin[r]);
                    for (int d = 0; d < kEmbd; ++d)
                        slots[i * kEmbd + d] = (hx[(i / kDsparkTopK) * kEmbd + d] + bias) * w[i];
                }
                combine_dspark_ep6_slots_cpu(slots.data(), hs.data(), want.data(), M);
                fx.x[cur_owner].upload(hx.data(), n * 4);
                fx.st_src[cur_owner].upload(hs.data(), n * 4);
                fx.gpu_ids[cur_owner].upload(ids.data(), ids.size() * 4);
                fx.gpu_w[cur_owner].upload(w.data(), w.size() * 4);
                fx.sh[cur_owner].poison();
                fx.out[cur_owner].poison();
                comm.exchange_dspark_ep6_gpu(
                    cur_owner, M, fx.x[cur_owner].as<float>(), fx.gpu_ids[cur_owner].as<int32_t>(),
                    fx.gpu_w[cur_owner].as<float>(), run_local_gpu, fx.sh[cur_owner].as<float>(),
                    fx.out[cur_owner].as<float>(), [&] {
                        comm.queue(cur_owner).memcpy(fx.sh[cur_owner].p, fx.st_src[cur_owner].p, n * 4);
                    });
                comm.wait_gpu_route_pending();
                fx.out[cur_owner].download(got.data(), n * 4);
                comm.queue(cur_owner).memcpy(gat.data(), comm.last_gather_dev(cur_owner), n * kDsparkTopK * 4);
                comm.queue(cur_owner).wait_and_throw();
                CHECK(std::memcmp(want.data(), got.data(), n * 4) == 0);
                CHECK(std::memcmp(slots.data(), gat.data(), n * kDsparkTopK * 4) == 0);
            }
        }
        // 40-block wait-free pipeline across block_owner(0..39) (zero intermediate host waits).
        {
            std::array<int, kNumBlocks> pipe_owner{}, pipe_M{};
            std::array<std::vector<float>, kNumBlocks> pipe_want;
            std::vector<DevBuf> pipe_x(kNumBlocks), pipe_sh(kNumBlocks), pipe_ids(kNumBlocks), pipe_w(kNumBlocks),
                pipe_out(kNumBlocks);
            for (int il = 0; il < kNumBlocks; ++il) {
                const int own_r = block_owner(il);
                const int M = (il % 3 == 0) ? 6 : ((il % 3 == 1) ? 2 : 1);
                const size_t n = size_t(M) * kEmbd;
                pipe_owner[size_t(il)] = own_r;
                pipe_M[size_t(il)] = M;
                pipe_want[size_t(il)].resize(n);
                std::vector<int32_t> ids(size_t(M) * kTopK);
                std::vector<float> w(ids.size()), hx(n), hs(n), slots(n * kTopK);
                for (int m = 0; m < M; ++m)
                    for (int k = 0; k < kTopK; ++k) {
                        ids[size_t(m) * kTopK + k] = rng.below(kTotalExperts);
                        w[size_t(m) * kTopK + k] = rng.uniform(0.0f, 1.5f);
                    }
                for (auto& v : hx) v = rng.uniform(-2.0f, 2.0f);
                for (auto& v : hs) v = rng.uniform(-1.0f, 1.0f);
                for (int m = 0; m < M; ++m)
                    for (int k = 0; k < kTopK; ++k) {
                        const int id = ids[size_t(m) * kTopK + k];
                        const float b = expert_bias(id / 64, id % 64), wk = w[size_t(m) * kTopK + k];
                        for (int d = 0; d < kEmbd; ++d)
                            slots[(size_t(m) * kTopK + k) * kEmbd + d] = (hx[size_t(m) * kEmbd + d] + b) * wk;
                    }
                combine_ep6_slots_cpu(slots.data(), hs.data(), pipe_want[size_t(il)].data(), M);
                auto& qo = *qs[size_t(own_r)];
                pipe_x[size_t(il)] = DevBuf(qo, n * 4);
                pipe_sh[size_t(il)] = DevBuf(qo, n * 4);
                pipe_ids[size_t(il)] = DevBuf(qo, ids.size() * 4);
                pipe_w[size_t(il)] = DevBuf(qo, w.size() * 4);
                pipe_out[size_t(il)] = DevBuf(qo, n * 4);
                pipe_x[size_t(il)].upload(hx.data(), n * 4);
                pipe_sh[size_t(il)].upload(hs.data(), n * 4);
                pipe_ids[size_t(il)].upload(ids.data(), ids.size() * 4);
                pipe_w[size_t(il)].upload(w.data(), w.size() * 4);
                pipe_out[size_t(il)].poison();
            }
            for (int r = 0; r < kEpRanks; ++r) qs[size_t(r)]->wait_and_throw();
            for (int il = 0; il < kNumBlocks; ++il) {
                comm.exchange_moe_ep6_gpu(pipe_owner[size_t(il)], pipe_M[size_t(il)], pipe_x[size_t(il)].as<float>(),
                                          pipe_ids[size_t(il)].as<int32_t>(), pipe_w[size_t(il)].as<float>(),
                                          run_local_gpu, pipe_sh[size_t(il)].as<float>(),
                                          pipe_out[size_t(il)].as<float>(), true);
            }
            comm.wait_gpu_route_pending();
            for (int il = 0; il < kNumBlocks; ++il) {
                const size_t n = size_t(pipe_M[size_t(il)]) * kEmbd;
                std::vector<float> got(n);
                pipe_out[size_t(il)].download(got.data(), n * 4);
                CHECK(std::memcmp(pipe_want[size_t(il)].data(), got.data(), n * 4) == 0);
            }
        }
        // Mixed GPU-route -> host-route transition without explicit intermediate wait.
        {
            const int M = 2;
            const size_t n = size_t(M) * kEmbd;
            std::vector<int32_t> ids = {0, 64, 128, 192, 256, 320, 1, 65, 129, 193, 257, 321};
            std::vector<float> w(ids.size(), 0.25f), hx(n, 1.0f), hs(n, 0.5f), slots(n * kTopK), want(n), got(n);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < kTopK; ++k) {
                    const int id = ids[size_t(m) * kTopK + k];
                    const float b = expert_bias(id / 64, id % 64), wk = w[size_t(m) * kTopK + k];
                    for (int d = 0; d < kEmbd; ++d) slots[(size_t(m) * kTopK + k) * kEmbd + d] = (hx[size_t(m) * kEmbd + d] + b) * wk;
                }
            combine_ep6_slots_cpu(slots.data(), hs.data(), want.data(), M);
            fx.x[2].upload(hx.data(), n * 4);
            fx.sh[2].upload(hs.data(), n * 4);
            fx.gpu_ids[2].upload(ids.data(), ids.size() * 4);
            fx.gpu_w[2].upload(w.data(), w.size() * 4);
            fx.out[2].poison();
            comm.exchange_moe_ep6_gpu(2, M, fx.x[2].as<float>(), fx.gpu_ids[2].as<int32_t>(),
                                      fx.gpu_w[2].as<float>(), run_local_gpu, fx.sh[2].as<float>(),
                                      fx.out[2].as<float>(), true);
            // Immediately invoke host-routed exchange_moe_ep6 on another owner without draining first.
            fx.x[4].upload(hx.data(), n * 4);
            fx.sh[4].upload(hs.data(), n * 4);
            fx.out[4].poison();
            comm.exchange_moe_ep6(4, M, fx.x[4].as<float>(), ids.data(), w.data(), run_local,
                                  fx.sh[4].as<float>(), fx.out[4].as<float>());
            comm.wait_pending_combines();
            fx.out[2].download(got.data(), n * 4);
            CHECK(std::memcmp(want.data(), got.data(), n * 4) == 0);
            fx.out[4].download(got.data(), n * 4);
            CHECK(std::memcmp(want.data(), got.data(), n * 4) == 0);
        }
        // Isolated bad-route rejection test (leaves shared comm healthy).
        if (mode == EpP2pMode::On) {
            Dsv41Ep6Comm neg_comm(qs, 2, 1, 1, EpP2pMode::On, false);
            if (neg_comm.can_gpu_route_moe_ep6(1)) {
                auto run_neg = [&](int r, const Dsv41Ep6GpuRankPlan36* d_rp, const float* xr, float* outr, int mh) {
                    const size_t total = static_cast<size_t>(mh) * kEmbd;
                    neg_comm.queue(r).parallel_for(
                        sycl::nd_range<1>{sycl::range<1>{(total + 255) / 256 * 256}, sycl::range<1>{256}},
                        TestExpertGpuPlanKernel{xr, d_rp, r, outr});
                };
                std::vector<int32_t> bad_ids = {-1, 0, 0, 0, 0, 0};
                std::vector<float> bad_w(6, 1.0f), hx(kEmbd, 1.0f);
                fx.x[0].upload(hx.data(), kEmbd * 4);
                fx.gpu_ids[0].upload(bad_ids.data(), bad_ids.size() * 4);
                fx.gpu_w[0].upload(bad_w.data(), bad_w.size() * 4);
                neg_comm.exchange_moe_ep6_gpu(0, 1, fx.x[0].as<float>(), fx.gpu_ids[0].as<int32_t>(),
                                              fx.gpu_w[0].as<float>(), run_neg, nullptr, fx.out[0].as<float>(), true);
                CHECK(throws<std::runtime_error>([&] { neg_comm.wait_gpu_route_pending(); }));
                // Sticky failed latch blocks subsequent calls until reset_gpu_route_state() clears it.
                std::vector<int32_t> ok_ids = {0, 64, 128, 192, 256, 320};
                std::vector<float> ok_w(6, 0.25f), slots(size_t(kTopK) * kEmbd), want(kEmbd), got(kEmbd);
                for (int k = 0; k < kTopK; ++k) {
                    const float b = expert_bias(k, 0);
                    for (int d = 0; d < kEmbd; ++d) slots[size_t(k) * kEmbd + d] = (hx[d] + b) * 0.25f;
                }
                combine_ep6_slots_cpu(slots.data(), nullptr, want.data(), 1);
                fx.gpu_ids[0].upload(ok_ids.data(), ok_ids.size() * 4);
                fx.gpu_w[0].upload(ok_w.data(), ok_w.size() * 4);
                CHECK(throws<std::runtime_error>([&] {
                    neg_comm.exchange_moe_ep6_gpu(0, 1, fx.x[0].as<float>(), fx.gpu_ids[0].as<int32_t>(),
                                                  fx.gpu_w[0].as<float>(), run_neg, nullptr, fx.out[0].as<float>(),
                                                  true);
                }));
                neg_comm.reset_gpu_route_state();
                fx.out[0].poison();
                neg_comm.exchange_moe_ep6_gpu(0, 1, fx.x[0].as<float>(), fx.gpu_ids[0].as<int32_t>(),
                                              fx.gpu_w[0].as<float>(), run_neg, nullptr, fx.out[0].as<float>(), true);
                neg_comm.wait_gpu_route_pending();
                fx.out[0].download(got.data(), kEmbd * 4);
                CHECK(std::memcmp(want.data(), got.data(), kEmbd * 4) == 0);
            }
        }
        std::printf("[%s] GPU-route EP6 suite PASS\n", label);
    }
    res.failures = g_fail - fail0;
    return res;
}

int compare_arms(const ArmResult& a, const ArmResult& b) {
    const bool same = a.bytes.size() == b.bytes.size() && std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) == 0;
    std::printf("staged vs p2p: %zu vs %zu bytes, memcmp %s\n", a.bytes.size(), b.bytes.size(), same ? "IDENTICAL" : "DIFFERENT");
    CHECK(same);
    return same ? 0 : 1;
}

int run_single_card(int card) {
    std::vector<sycl::device> gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (card < 0 || card >= static_cast<int>(gpus.size())) {
        std::fprintf(stderr, "FAIL: GPU %d not found (%zu visible)\n", card, gpus.size());
        return 1;
    }
    const sycl::device dev = gpus[static_cast<size_t>(card)];
    std::printf("single-card: %s bdf=%s\n", dev.get_info<sycl::info::device::name>().c_str(),
                ep_device_pci_bdf(dev).c_str());
    const sycl::context ctx{dev};
    std::array<sycl::queue, kEpRanks> qs{
        sycl::queue{ctx, dev, sycl::property::queue::in_order{}}, sycl::queue{ctx, dev, sycl::property::queue::in_order{}},
        sycl::queue{ctx, dev, sycl::property::queue::in_order{}}, sycl::queue{ctx, dev, sycl::property::queue::in_order{}},
        sycl::queue{ctx, dev, sycl::property::queue::in_order{}}, sycl::queue{ctx, dev, sycl::property::queue::in_order{}}};
    std::array<sycl::queue*, kEpRanks> qp{};
    for (int r = 0; r < kEpRanks; ++r) qp[r] = &qs[r];
    // Unordered queue is rejected.
    sycl::queue unordered{ctx, dev};
    {
        auto bad = qp;
        bad[2] = &unordered;
        CHECK(throws<std::invalid_argument>([&] { Dsv41Ep6Comm c(bad, 1, 1, 1, EpP2pMode::Off, false); }));
        bad[2] = nullptr;
        CHECK(throws<std::invalid_argument>([&] { Dsv41Ep6Comm c(bad, 1, 1, 1, EpP2pMode::Off, false); }));
    }
    int rc = 0;
    {
        Fixture fx(qp);
        const ArmResult staged = run_arm(qp, fx, EpP2pMode::Off, "single:staged", 0);
        const ArmResult direct_auto = run_arm(qp, fx, EpP2pMode::Auto, "single:auto", 30);
        const ArmResult direct = run_arm(qp, fx, EpP2pMode::On, "single:direct", 30);
        rc |= compare_arms(staged, direct_auto);
        rc |= compare_arms(staged, direct);
    }
    for (auto& q : qs) q.wait_and_throw();
    return rc;
}

#if defined(B70_DSV41_EP_HAS_DEVICE_CONTEXT)
using CardCtx = b70::DeviceContext;
#else
// Same per-card shape as b70::DeviceContext (dedicated context per card, in-order queue).
struct CardCtx {
    int card_idx;
    sycl::device dev;
    std::string pci_bdf;
    sycl::context ctx;
    sycl::queue q;
    CardCtx(const sycl::device& d, int idx)
        : card_idx(idx), dev(d), pci_bdf(ep_device_pci_bdf(d)), ctx(d), q(ctx, d, sycl::property::queue::in_order{}) {}
};
#endif

int run_six_cards(size_t min_free_mib) {
    std::vector<sycl::device> gpus;
    for (const auto& p : sycl::platform::get_platforms())
        if (p.get_backend() == sycl::backend::ext_oneapi_level_zero)
            for (const auto& d : p.get_devices(sycl::info::device_type::gpu)) gpus.push_back(d);
    if (gpus.size() < static_cast<size_t>(kEpRanks)) {
        std::fprintf(stderr, "FAIL: need 6 Level Zero GPUs, found %zu\n", gpus.size());
        return 1;
    }
    std::vector<CardCtx> cards;
    cards.reserve(kEpRanks);
    for (int r = 0; r < kEpRanks; ++r) cards.emplace_back(gpus[static_cast<size_t>(r)], r);
    std::array<CardCtx*, kEpRanks> cp{};
    std::array<sycl::queue*, kEpRanks> qp{};
    for (int r = 0; r < kEpRanks; ++r) {
        cp[r] = &cards[static_cast<size_t>(r)];
        qp[r] = &cards[static_cast<size_t>(r)].q;
    }
    const PreflightReport pf = preflight_vram_6cards(cp, min_free_mib << 20);
    for (int r = 0; r < kEpRanks; ++r)
        std::printf("preflight rank=%d card=%d bdf=%s free=%zu MiB total=%zu MiB\n", r, cp[r]->card_idx,
                    pf.bdf[r].c_str(), pf.free_bytes[r] >> 20, pf.total_bytes[r] >> 20);
    if (!pf.ok) {
        std::fprintf(stderr, "FAIL: preflight: %s\n", pf.why.c_str());
        return 1;
    }
    int rc = 0;
    {
        Fixture fx(qp);
        const ArmResult staged = run_arm(qp, fx, EpP2pMode::Off, "six:staged", 0);
        const ArmResult p2p_auto = run_arm(qp, fx, EpP2pMode::Auto, "six:auto", -1, 1);
        const ArmResult p2p = run_arm(qp, fx, EpP2pMode::On, "six:p2p", -1, 1);
        rc |= compare_arms(staged, p2p_auto);
        rc |= compare_arms(staged, p2p);
    }
    for (auto* q : qp) q->wait_and_throw();
    return rc;
}
#endif  // B70_SHARED_HOST_ONLY

}  // namespace

int main(int argc, char** argv) {
    test_block_owner();
    CHECK(ep6_gather_runs_enabled(nullptr));
    CHECK(ep6_gather_runs_enabled("1"));
    for (const char* v : {"", "0", "10", "1 "})
        CHECK(!ep6_gather_runs_enabled(v));
    test_route_plan();
    std::printf("EP6 gather geometry: 42 route cases, both flag arms\n");
    test_router_packet();
    test_combine_cpu();
    test_dspark_route_plan();
    test_dspark_activation_span_cpu();
    test_dspark_combine_cpu();
    test_mode_parse();
    std::printf("host tests: %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
#ifdef B70_SHARED_HOST_ONLY
    (void)argc;
    (void)argv;
#else
    bool six = false;
    int card = 0;
    size_t min_free_mib = 1024;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--six-cards") six = true;
        else if (a == "--single-card") six = false;
        else if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--min-free-mib" && i + 1 < argc) {
            const long long v = std::atoll(argv[++i]);
            if (v < 0) {
                std::fprintf(stderr, "invalid --min-free-mib %lld\n", v);
                return 2;
            }
            min_free_mib = static_cast<size_t>(v);
        } else {
            std::fprintf(stderr, "usage: %s [--single-card [--card N] | --six-cards [--min-free-mib N]]\n", argv[0]);
            return 2;
        }
    }
    try {
#ifndef _WIN32
        setenv("B70_DSV41_TARGET_EP_GPU_ROUTE", "1", 0);
#endif
        const int rc = six ? run_six_cards(min_free_mib) : run_single_card(card);
        if (rc) ++g_fail;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 1;
    }
    std::printf("gpu tests (%s): %s\n", six ? "six-cards" : "single-card", g_fail ? "FAIL" : "PASS");
#endif
    return g_fail ? 1 : 0;
}
