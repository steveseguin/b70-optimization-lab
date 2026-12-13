// g++ -O2 -std=c++20 -ffp-contract=off -DB70_SHARED_HOST_ONLY -Iarcane/include arcane/tests/test_dsv41_ep_place_cpu.cpp -o /tmp/test_dsv41_ep_place_cpu
#include "runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
using namespace b70::dsv41_ep;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

Ep6BlockPlacement check_placements(std::mt19937& rng) {
    const auto identity = make_identity_placement();
    Ep6BlockPlacement p;
    CHECK(validate_block_placement(identity.global_of, p));
    CHECK(p.is_identity && identity.is_identity);
    std::array<uint16_t, kTotalExperts> ids;
    std::iota(ids.begin(), ids.end(), 0);
    for (int e : ids) {
        CHECK(identity.rank_of[e] == e / kExpertsPerRank && identity.local_of[e] == e % kExpertsPerRank);
        CHECK(p.global_of[e / kExpertsPerRank][e % kExpertsPerRank] == e);
    }
    std::shuffle(ids.begin(), ids.end(), rng);
    Ep6BlockPlacement::Table table;
    for (int r = 0; r < kEpRanks; ++r)
        std::copy_n(ids.begin() + r * kExpertsPerRank, kExpertsPerRank, table[r].begin());
    CHECK(validate_block_placement(table, p));
    CHECK(!p.is_identity && p.global_of == table);
    for (int e : ids) CHECK(table.at(p.rank_of[e]).at(p.local_of[e]) == e);

    std::string err;
    table.back().back() = table.front().front();
    CHECK(!validate_block_placement(table, p, &err) && !err.empty());
    table.back().back() = kTotalExperts;
    CHECK(!validate_block_placement(table, p));
    CHECK(p.global_of.back().back() == ids.back());  // failed validation leaves the last good table intact
    return p;
}

struct TempFile {
    char path[64] = "/tmp/dsv41-ep-place-XXXXXX";
    TempFile() {
        const int fd = ::mkstemp(path);
        CHECK(fd >= 0);
        ::close(fd);
    }
    ~TempFile() { std::remove(path); }
};

void check_file(const Ep6BlockPlacement& shuffled) {
    TempFile file;
    const auto identity = make_identity_placement();
    auto write = [&](int blocks, int cols, const std::string& last) {
        std::ofstream f(file.path);
        f << "  # rank-major expert IDs\n\t \n";
        for (int il = 0; il < blocks; ++il) {
            const auto& table = (il % 2 ? shuffled : identity).global_of;
            for (int i = 0; i < (il == 2 ? cols : kTotalExperts); ++i) {
                if (il == 2 && i == kTotalExperts - 1) f << last;
                else f << table[(i % kTotalExperts) / kExpertsPerRank][i % kExpertsPerRank];
                f << '\t';
            }
            f << "\r\n# next block\n";
        }
        f.close();
        CHECK(f);
    };
    write(kNumBlocks, kTotalExperts, "383");
    const auto blocks = load_ep6_placement_file(file.path);
    for (int il = 0; il < kNumBlocks; ++il) {
        const auto& want = il % 2 ? shuffled : identity;
        const auto& got = blocks[il];
        CHECK(got.is_identity == want.is_identity && got.global_of == want.global_of);
        CHECK(got.rank_of == want.rank_of && got.local_of == want.local_of);
    }
    auto reject = [&](int n, int cols, const char* last = "383") {
        write(n, cols, last);
        try { (void)load_ep6_placement_file(file.path); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted invalid placement file");
    };
    reject(39, 384);
    reject(41, 384);
    reject(40, 383);
    reject(40, 385);
    for (auto bad : {"0", "-1", "384", "65919", "383junk", "383+0", "3.83", "#"})
        reject(40, 384, bad);
}

void check_trace() {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::tmpfile(), &std::fclose);
    CHECK(f);
    const int32_t ids[] = {383, 0, 0, 64, 301, 102, 27, 75, 44, 20, 275, 371};
    write_ep6_route_trace(f.get(), 39, 2, false, ids);
    write_ep6_route_trace(f.get(), 0, 1, true, ids);
    CHECK(std::fflush(f.get()) == 0);
    std::rewind(f.get());
    const int32_t expected[] = {39, 2, 0, 383, 0, 0, 64, 301, 102, 27, 75, 44, 20, 275, 371,
                                0, 1, 1, 383, 0, 0, 64, 301, 102};
    int32_t got[std::size(expected)];
    CHECK(std::fread(got, sizeof(got), 1, f.get()) == 1);
    CHECK(std::memcmp(got, expected, sizeof(got)) == 0 && std::fgetc(f.get()) == EOF);
}

// Simulate each rank reading its local bank, then use the real gather visitor
// and ordered FP32 fold. No slot may be lost, duplicated or reweighted.
std::vector<float> gather(const Ep6RoutePlan& plan, const Ep6BlockPlacement& p,
                          const std::vector<int32_t>& ids, const std::vector<float>& weights, int D) {
    CHECK(plan.total_hits() == ids.size());
    std::vector<float> slots(ids.size() * D);
    std::vector<int> visits(ids.size());
    for (int r = 0; r < kEpRanks; ++r) {
        const auto& hits = plan.rank_hits[r];
        std::vector<float> local(hits.size() * D);
        int previous = -1;
        for (size_t j = 0; j < hits.size(); ++j) {
            const auto& h = hits[j];
            CHECK(h.token_idx >= 0 && h.token_idx < plan.M && h.slot_idx >= 0 && h.slot_idx < kTopK);
            const int i = h.token_idx * kTopK + h.slot_idx;
            CHECK(i > previous);
            previous = i;
            const int e = p.global_of[r].at(h.local_expert);
            CHECK(e == ids[i] && weights[i] == h.weight);
            for (int d = 0; d < D; ++d) {
                const float down = float((e * 197 + h.token_idx * 13 + d * 43) % 997 - 498);
                local[j * D + d] = down * h.weight;
            }
        }
        visit_ep6_gather_copies(hits, true, [&](size_t src, size_t dst, size_t count) {
            CHECK(src + count <= hits.size() && dst + count <= ids.size());
            for (size_t j = 0; j < count; ++j) CHECK(++visits[dst + j] == 1);
            std::copy_n(local.data() + src * D, count * D, slots.data() + dst * D);
        });
    }
    for (int n : visits) CHECK(n == 1);
    return slots;
}

void check_routes(std::mt19937& rng, const Ep6BlockPlacement& shuffled, int M, bool skew) {
    constexpr auto identity = make_identity_placement();
    std::vector<int32_t> ids(M * kTopK);
    std::vector<float> weights(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = skew ? shuffled.global_of[5][rng() % kExpertsPerRank] : rng() % kTotalExperts;
        if (i % kTopK == 1) ids[i] = ids[i - 1];
        weights[i] = std::generate_canonical<float, 24>(rng);
    }
    const auto base = build_ep6_route_plan(ids.data(), weights.data(), M);
    const auto moved = build_ep6_route_plan(ids.data(), weights.data(), M, &shuffled);
    CHECK(base.M == M && moved.M == M);
    if (skew) CHECK(moved.rank_hits[5].size() == ids.size() && moved.n_active_ranks() == 1);
    const int D = M <= 16 ? kEmbd : 32;
    const auto a = gather(base, identity, ids, weights, D);
    const auto b = gather(moved, shuffled, ids, weights, D);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    std::vector<float> shared(M * D, 0.12345f), x(M * D), y(M * D);
    for (bool add_shared : {false, true}) {
        const float* sh = add_shared ? shared.data() : nullptr;
        combine_ep6_slots_cpu(a.data(), sh, x.data(), M, D);
        combine_ep6_slots_cpu(b.data(), sh, y.data(), M, D);
        CHECK(std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0);
    }
}
}  // namespace

int main() try {
    std::mt19937 rng(1806);
    const auto shuffled = check_placements(rng);
    std::puts("PASS identity, shuffled bijection, duplicate and range checks");
    check_file(shuffled);
    std::puts("PASS 40-block placement file and 12 malformed files");
    check_trace();
    std::puts("PASS binary route trace: prefill and verify records, global IDs in slot order");
    for (int M = 1; M <= 16; ++M)
        for (bool skew : {false, true}) check_routes(rng, shuffled, M, skew);
    check_routes(rng, shuffled, 256, true);
    std::puts("PASS EP6 slots and FP32 combine: 0 ULP, M=1..16 and M=256, top-6, duplicates, single-rank skew");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
