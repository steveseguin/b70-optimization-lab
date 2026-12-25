// Wave-28Y (host only): the built-in DeepSeek-V4.1 EP6 expert placement and the flags that select it, through the
// functions DeepSeek41Graph::construct calls.
//   g++ -O2 -std=c++20 -DB70_SHARED_HOST_ONLY -Iinclude/runtime -Iinclude/loaders -Isrc/models <this file>
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "deepseek41_graph.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace b70;
using namespace b70::dsv41_graph_detail;
namespace ep = b70::dsv41_ep;
using Mode = std::optional<QualityMode>;

static int checks = 0, failures = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)
template <class F> static bool throws(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

static void table() {
    const auto p = default_ep6_placements();
    CHECK(p.size() == 40);
    int moved = 0;
    for (int il = 0; il < 40; ++il) {
        ep::Ep6BlockPlacement again;
        std::string err;
        CHECK(ep::validate_block_placement(p[il].global_of, again, &err));
        CHECK(!p[il].is_identity);
        bool ok = true;
        std::array<int, ep::kEpRanks> per_rank{};
        for (int i = 0; i < 384; ++i) {   // row il lists rank 0's 64 experts, then rank 1's, ...
            const int e = ep::kDefaultBalancedPlace[il][i];
            ok &= p[il].rank_of[e] == i / 64 && p[il].local_of[e] == i % 64 && p[il].global_of[i / 64][i % 64] == e;
            ++per_rank[p[il].rank_of[e]];
            moved += e != i;
        }
        for (int n : per_rank) ok &= n == 64;
        CHECK(ok);
    }
    std::printf("table: 40 blocks valid, %d of 15360 experts moved\n", moved);

    // The file loader reads the same rows into the same placement.
    std::string path = "/tmp/dsv41_w28y_place_XXXXXX";
    const int fd = mkstemp(path.data());
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    {
        std::ofstream f(path);
        for (const auto& row : ep::kDefaultBalancedPlace) {
            for (int e : row) f << e << ' ';
            f << '\n';
        }
    }
    const auto q = ep::load_ep6_placement_file(path.c_str());
    bool same = true;
    for (int il = 0; il < 40; ++il)
        same &= q[il].rank_of == p[il].rank_of && q[il].local_of == p[il].local_of && q[il].global_of == p[il].global_of;
    CHECK(same);
    unlink(path.c_str());

    // Every hit reaches the card and local slot that hold its expert.
    std::array<int32_t, 384> ids;
    std::array<float, 384> w;
    for (int i = 0; i < 384; ++i) ids[i] = i, w[i] = 1.0f;
    const auto plan = ep::build_ep6_route_plan(ids.data(), w.data(), 64, &p[7]);
    bool routed = plan.total_hits() == 384;
    for (int r = 0; r < 6; ++r)
        for (const auto& h : plan.rank_hits[r])
            routed &= p[7].global_of[r][h.local_expert] == ids[h.token_idx * 6 + h.slot_idx];
    CHECK(routed);
}

static void precedence() {
    const Mode bal = QualityMode::Balanced, speed = QualityMode::Speed, ll = QualityMode::Lossless, none = std::nullopt;
    const auto run = [](const char* place, const char* file, bool on, Mode m, int layers = 40, int experts = 384,
                        bool ep6 = true) { return resolve_ep_place_mode(place, file, on, m, layers, experts, ep6); };
    const auto I = EpPlaceMode::Identity, F = EpPlaceMode::File, A = EpPlaceMode::Auto;
    for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
        CHECK(run(unset, unset, true, bal) == A);
        CHECK(run(unset, unset, true, speed) == A);
        CHECK(run(unset, unset, true, ll) == I);
        CHECK(run(unset, unset, true, none) == I);
        CHECK(run(unset, unset, false, bal) == I);
        CHECK(run(unset, unset, true, bal, 39) == I);
        CHECK(run(unset, unset, true, bal, 40, 256) == I);
        CHECK(run(unset, unset, true, bal, 40, 384, false) == I);   // EP-N, uneven plan or --embed-host
        CHECK(throws([&] { run("1", unset, true, bal); }));
    }
    for (const Mode& m : {bal, speed, ll, none}) for (bool on : {false, true}) for (bool ep6 : {false, true}) {
        CHECK(run("0", nullptr, on, m, 40, 384, ep6) == I);
        CHECK(run("0", "x.txt", on, m, 40, 384, ep6) == I);
        CHECK(run(nullptr, "x.txt", on, m, 40, 384, ep6) == F);
        CHECK(run("1", "x.txt", on, m, 40, 384, ep6) == F);
    }
    CHECK(ep_place_after_offload(A, true) == A && ep_place_after_offload(A, false) == I);
    CHECK(ep_place_after_offload(I, true) == I && ep_place_after_offload(I, false) == I);
    CHECK(ep_place_after_offload(F, true) == F && throws([&] { ep_place_after_offload(F, false); }));
}

int main() {
    table();
    precedence();
    std::printf("%s test_dsv41_w28y_ep_default_place_cpu: %d checks, %d failures\n", failures ? "FAIL" : "PASS", checks,
                failures);
    return failures != 0;
}
