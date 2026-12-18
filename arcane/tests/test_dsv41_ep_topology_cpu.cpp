// test_dsv41_ep_topology_cpu.cpp — Wave-22T Track A gate for the N-rank (1..8) DeepSeek-V4.1-Flash EP
// placement (Dsv41PlacementPlan) and communicator (Dsv41EpComm) in runtime/dsv41_ep.hpp.
//
// Host-only build (-DB70_SHARED_HOST_ONLY, g++ -O2 and ASan/UBSan): every plan for N = 1..8 uniform plus the
// asymmetric budgets [32,12], [32,24,16], [32,32,16,16] GiB, the exact six-rank continuity with Ep6BlockPlacement
// / build_ep6_route_plan / kDsparkRankExperts, an independent brute-force check of the block search, invalid
// inputs, and a CPU replica of the exchange (route -> per-rank experts -> ordered gather -> combine oracle)
// that must be memcmp-identical to N = 1 for every plan.
// SYCL build, --gpu: Dsv41EpComm on one card (the runner sets ZE_AFFINITY_MASK=4) as 1, 2, 3, 4, 6, 8 uniform
// ranks plus the asymmetric plans, EpP2pMode::Auto (shared context, exported-region pulls) and Off (pageable
// host staging). handoff_embedding, handoff_owner_state, mirror_kv_source, exchange_moe and exchange_dspark
// must be memcmp == 0 against N = 1, and the N = 1 exchange must equal the CPU oracle bit for bit.
#include "dsv41_ep.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace b70::dsv41_ep;

namespace {

int g_fail = 0;
long g_checks = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                             \
    } while (0)

template <class E, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr std::array<int, 8> kIndexerSources = {2, 8, 14, 20, 24, 28, 32, 36};

// The synthetic routed expert shared by the CPU replica and the GPU callback kernel. Separate statements and
// -ffp-contract=off keep it two roundings on both sides.
inline float expert_value(int e, float xv, int d, float w) {
    const float s = 0.5f + static_cast<float>(e % 17) * 0.0625f;
    const float b = static_cast<float>((e * 31 + d * 7) % 23 - 11) * 0.03125f;
    const float y = xv * s;
    const float z = y + b;
    return w * z;
}

struct Inputs {
    int M;
    std::vector<int32_t> ids;     // [M, top_k]
    std::vector<float> weights;   // [M, top_k]
};

// Duplicate experts inside a token and an exact zero weight are always present.
Inputs make_inputs(int M, int top_k, int total, uint32_t seed) {
    std::mt19937 rng(seed);
    Inputs in{M, std::vector<int32_t>(size_t(M) * top_k), std::vector<float>(size_t(M) * top_k)};
    for (size_t i = 0; i < in.ids.size(); ++i) {
        in.ids[i] = static_cast<int32_t>(rng() % uint32_t(total));
        in.weights[i] = static_cast<float>(rng() % 65536u) / 65536.0f;
    }
    in.ids[1] = in.ids[0];
    in.weights[size_t(top_k) - 1] = 0.0f;
    if (M > 1) in.ids[size_t(top_k)] = total - 1;
    return in;
}

std::vector<float> make_activations(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> v(n);
    for (auto& f : v) f = static_cast<float>(int(rng() % 4097u) - 2048) / 1024.0f;
    return v;
}

const char* plan_label(const Dsv41PlacementPlan& p) {
    static thread_local std::string s;
    s = p.describe();
    return s.c_str();
}

// ---------------------------------------------------------------------------------------------------------------
// Plan invariants (any N)
// ---------------------------------------------------------------------------------------------------------------
std::array<long double, kMaxEpRanks> dense_of(const Dsv41PlacementPlan& p, const Dsv41PlanCosts& c) {
    std::array<long double, kMaxEpRanks> d{};
    for (int il = 0; il < kBlocks; ++il) d[size_t(p.block_owner[size_t(il)])] += c.block_bytes;
    d[size_t(p.embd_owner)] += c.embd_bytes;
    d[size_t(p.lm_head_owner)] += c.head_bytes;
    for (int r = 0; r < p.n_ranks; ++r) if (p.is_kv_mirror(r)) d[size_t(r)] += c.kv_mirror_bytes;
    return d;
}

void check_plan_invariants(const Dsv41PlacementPlan& p, int dspark_total) {
    std::string err;
    CHECK(p.validate(&err));
    if (!err.empty()) std::fprintf(stderr, "  validate: %s (%s)\n", err.c_str(), plan_label(p));
    const int n = p.n_ranks;
    CHECK(p.dspark_total_experts == dspark_total);
    CHECK(p.target_exp_offset[0] == 0 && p.target_exp_offset[size_t(n)] == kTotalExperts);
    CHECK(p.dspark_exp_offset[0] == 0 && p.dspark_exp_offset[size_t(n)] == dspark_total);
    int target_sum = 0, dspark_sum = 0;
    for (int r = 0; r < n; ++r) {
        target_sum += p.target_experts(r);
        dspark_sum += p.dspark_experts(r);
        CHECK(p.n_blocks(r) >= 1);
    }
    CHECK(target_sum == kTotalExperts && dspark_sum == dspark_total);
    for (int e = 0; e < kTotalExperts; ++e) {
        const int r = p.target_rank_of(e);
        CHECK(r >= 0 && r < n && e >= p.target_exp_offset[size_t(r)] && e < p.target_exp_offset[size_t(r) + 1]);
    }
    for (int e = 0; e < dspark_total; ++e) {
        const int r = p.dspark_rank_of(e);
        CHECK(r >= 0 && r < n && e >= p.dspark_exp_offset[size_t(r)] && e < p.dspark_exp_offset[size_t(r) + 1]);
    }
    // Contiguous ranges in rank order, legal cuts, and card locality of every source a block reads.
    uint32_t mirrors = 0;
    for (int il = 0; il < kBlocks; ++il) {
        const int o = p.block_owner_of(il);
        CHECK(o >= 0 && o < n);
        if (il > 0 && o != p.block_owner_of(il - 1)) {
            CHECK(o == p.block_owner_of(il - 1) + 1);
            CHECK(std::find(kLegalBlockCuts.begin(), kLegalBlockCuts.end(), il) != kLegalBlockCuts.end());
        }
        int topk_src = -1;
        for (int s : kIndexerSources) topk_src = s <= il ? s : topk_src;
        if (topk_src >= 0) CHECK(p.block_owner_of(topk_src) == o);
        const int kv_src = detail::kv_source_of_block(il);
        if (kv_src >= 0 && p.block_owner_of(kv_src) != o) {
            CHECK(kv_src == kKvMirrorSource);
            mirrors |= 1u << o;
        }
    }
    CHECK(mirrors == p.kv_mirror_mask);
    for (size_t i = 0; i < kCompressedKvSources.size(); ++i)
        CHECK(p.kv_source_owner[i] == p.block_owner_of(kCompressedKvSources[i]));
    CHECK(p.embd_owner >= 0 && p.embd_owner < n && p.lm_head_owner >= 0 && p.lm_head_owner < n);
    // The six-rank layout is the only one that matches Dsv41Ep6Comm.
    CHECK(p.matches_ep6() == (n == kEpRanks && p.embd_owner == kEmbdOwnerRank && p.lm_head_owner == kHeadOwnerRank &&
                              p.block_owner_of(28) == 4 && p.target_experts(0) == kExpertsPerRank));
}

void check_balanced(const Dsv41PlacementPlan& p) {
    for (int r = 0; r + 1 < p.n_ranks; ++r) {
        CHECK(p.target_experts(r) >= p.target_experts(r + 1) && p.target_experts(r) - p.target_experts(r + 1) <= 1);
        CHECK(p.dspark_experts(r) >= p.dspark_experts(r + 1) && p.dspark_experts(r) - p.dspark_experts(r + 1) <= 1);
    }
    CHECK(p.target_experts(0) - p.target_experts(p.n_ranks - 1) <= 1);
}

// Independent brute force over cut lists (recursive, long double) for the minimum worst dense share.
long double brute_min_share(int n, const std::vector<uint64_t>& budget, const Dsv41PlanCosts& c) {
    long double best = 1e300L;
    std::vector<int> cuts;
    const auto eval = [&] {
        Dsv41PlacementPlan p;
        p.n_ranks = n;
        for (int il = 0; il < kBlocks; ++il)
            p.block_owner[size_t(il)] = int(std::count_if(cuts.begin(), cuts.end(), [&](int ct) { return ct <= il; }));
        uint32_t mask = 0;
        for (int il = kKvMirrorSource + 1; il < kBlocks; ++il)
            if (p.block_owner[size_t(il)] != p.block_owner[kKvMirrorSource]) mask |= 1u << p.block_owner[size_t(il)];
        p.kv_mirror_mask = mask;
        for (int e = 0; e < n; ++e)
            for (int h = 0; h < n; ++h) {
                p.embd_owner = e;
                p.lm_head_owner = h;
                const auto d = dense_of(p, c);
                long double worst = 0;
                for (int r = 0; r < n; ++r) worst = std::max(worst, d[size_t(r)] / (long double)budget[size_t(r)]);
                best = std::min(best, worst);
            }
    };
    const auto rec = [&](auto&& self, size_t from) -> void {
        if (int(cuts.size()) == n - 1) { eval(); return; }
        for (size_t i = from; i < kLegalBlockCuts.size(); ++i) {
            cuts.push_back(kLegalBlockCuts[i]);
            self(self, i + 1);
            cuts.pop_back();
        }
    };
    rec(rec, 0);
    return best;
}

long double plan_share(const Dsv41PlacementPlan& p, const std::vector<uint64_t>& budget, const Dsv41PlanCosts& c) {
    const auto d = dense_of(p, c);
    long double worst = 0;
    for (int r = 0; r < p.n_ranks; ++r) worst = std::max(worst, d[size_t(r)] / (long double)budget[size_t(r)]);
    return worst;
}

// ---------------------------------------------------------------------------------------------------------------
// CPU replica of the exchange: route, per-rank pre-weighted rows, ordered gather, combine oracle.
// ---------------------------------------------------------------------------------------------------------------
constexpr int kCpuD = 64;

std::vector<float> cpu_exchange(const Dsv41PlacementPlan& p, const Inputs& in, bool dspark, const float* x,
                                const float* shexp, bool coalesce, int* active_ranks) {
    const int top_k = dspark ? kDsparkTopK : kTopK;
    const EpNRoutePlan plan = build_epn_route_plan(p, in.ids.data(), in.weights.data(), in.M, dspark);
    CHECK(plan.n_ranks == p.n_ranks && plan.top_k == top_k && plan.total_hits() == size_t(in.M) * top_k);
    if (active_ranks) *active_ranks = plan.n_active_ranks();
    const size_t slots = size_t(in.M) * top_k;
    std::vector<float> gather(slots * kCpuD, std::nanf(""));
    std::vector<int> written(slots, 0);
    for (int r = 0; r < p.n_ranks; ++r) {
        const auto& hits = plan.rank_hits[size_t(r)];
        const int base = dspark ? p.dspark_exp_offset[size_t(r)] : p.target_exp_offset[size_t(r)];
        std::vector<float> rows(hits.size() * kCpuD);
        for (size_t j = 0; j < hits.size(); ++j) {
            const auto& h = hits[j];
            CHECK(h.local_expert >= 0 && h.local_expert < (dspark ? p.dspark_experts(r) : p.target_experts(r)));
            const size_t i = size_t(h.token_idx) * top_k + size_t(h.slot_idx);
            CHECK(in.ids[i] == base + h.local_expert && in.weights[i] == h.weight);
            if (j) {
                const auto& g = hits[j - 1];
                CHECK(g.token_idx < h.token_idx || (g.token_idx == h.token_idx && g.slot_idx < h.slot_idx));
            }
            for (int d = 0; d < kCpuD; ++d)
                rows[j * kCpuD + size_t(d)] =
                    expert_value(base + h.local_expert, x[size_t(h.token_idx) * kCpuD + size_t(d)], d, h.weight);
        }
        visit_ep6_gather_copies(hits, coalesce, [&](size_t j, size_t slot, size_t count) {
            for (size_t c = 0; c < count; ++c) ++written[slot + c];
            std::memcpy(&gather[slot * kCpuD], &rows[j * kCpuD], count * kCpuD * sizeof(float));
        }, top_k);
    }
    for (int w : written) CHECK(w == 1);
    std::vector<float> out(size_t(in.M) * kCpuD);
    if (dspark)
        combine_dspark_ep6_slots_cpu(gather.data(), shexp, out.data(), in.M, kCpuD);
    else
        combine_ep6_slots_cpu(gather.data(), shexp, out.data(), in.M, kCpuD);
    return out;
}

std::vector<Dsv41PlacementPlan> all_plans(int dspark_total) {
    std::vector<Dsv41PlacementPlan> v;
    for (int n = 1; n <= kMaxEpRanks; ++n) v.push_back(Dsv41PlacementPlan::make_uniform(n, dspark_total));
    for (const auto& b : {std::vector<uint64_t>{32 * kGiB, 12 * kGiB}, std::vector<uint64_t>{32 * kGiB, 24 * kGiB, 16 * kGiB},
                          std::vector<uint64_t>{32 * kGiB, 32 * kGiB, 16 * kGiB, 16 * kGiB}})
        v.push_back(Dsv41PlacementPlan::make_from_vram(b, dspark_total));
    return v;
}

int g_plans = 0, g_route_cases = 0, g_combine_cases = 0;

void test_ep6_continuity() {
    const auto p = Dsv41PlacementPlan::make_ep6_compat();
    const auto u = Dsv41PlacementPlan::make_uniform(kEpRanks);
    const auto v = Dsv41PlacementPlan::make_from_vram(std::vector<uint64_t>(kEpRanks, 32 * kGiB));
    CHECK(p.matches_ep6() && u.matches_ep6() && v.matches_ep6());
    for (const auto* q : {&u, &v}) {
        CHECK(q->block_owner == p.block_owner && q->target_exp_offset == p.target_exp_offset);
        CHECK(q->dspark_exp_offset == p.dspark_exp_offset && q->embd_owner == p.embd_owner);
        CHECK(q->lm_head_owner == p.lm_head_owner && q->kv_mirror_mask == p.kv_mirror_mask);
    }
    CHECK(v.has_budgets() && !u.has_budgets());
    const Ep6BlockPlacement id = make_identity_placement();
    const Ep6BlockPlacement conv = p.to_ep6_placement();
    CHECK(conv.is_identity && conv.rank_of == id.rank_of && conv.local_of == id.local_of);
    for (int il = 0; il < kNumBlocks; ++il) CHECK(p.block_owner_of(il) == block_owner(il));
    for (int e = 0; e < kTotalExperts; ++e) {
        CHECK(p.target_rank_of(e) == id.rank_of[size_t(e)]);
        CHECK(e - p.target_exp_offset[size_t(p.target_rank_of(e))] == id.local_of[size_t(e)]);
    }
    for (int r = 0; r < kEpRanks; ++r) CHECK(p.dspark_experts(r) == kDsparkRankExperts[size_t(r)]);
    CHECK(p.embd_owner == kEmbdOwnerRank && p.lm_head_owner == kHeadOwnerRank);
    CHECK(p.kv_source20_owner() == kSource20OwnerRank);
    CHECK(p.kv_mirror_ranks() == std::vector<int>(kSource20MirrorRanks.begin(), kSource20MirrorRanks.end()));
    CHECK((p.kv_source_owner == std::array<int, 4>{0, 1, 2, 3}));
    CHECK(p.modeled_bytes[0] == 8 * Dsv41PlanCosts{}.block_bytes + 64 * Dsv41PlanCosts{}.expert_bytes);
    // Route partitions are identical to the six-rank planners, hit for hit.
    for (int M : {1, 5, 16, 130}) {
        const Inputs t = make_inputs(M, kTopK, kTotalExperts, 100u + uint32_t(M));
        const Ep6RoutePlan a = build_ep6_route_plan(t.ids.data(), t.weights.data(), M);
        const EpNRoutePlan b = build_epn_route_plan(p, t.ids.data(), t.weights.data(), M, false);
        const Inputs d = make_inputs(M, kDsparkTopK, kDsparkTotalExperts, 200u + uint32_t(M));
        const Ep6RoutePlan c = build_dspark_ep6_route_plan(d.ids.data(), d.weights.data(), M);
        const EpNRoutePlan e = build_epn_route_plan(p, d.ids.data(), d.weights.data(), M, true);
        for (int r = 0; r < kEpRanks; ++r) {
            for (const auto& [x, y] : {std::pair{&a.rank_hits[size_t(r)], &b.rank_hits[size_t(r)]},
                                       std::pair{&c.rank_hits[size_t(r)], &e.rank_hits[size_t(r)]}}) {
                CHECK(x->size() == y->size());
                for (size_t j = 0; j < std::min(x->size(), y->size()); ++j)
                    CHECK((*x)[j].token_idx == (*y)[j].token_idx && (*x)[j].slot_idx == (*y)[j].slot_idx &&
                          (*x)[j].local_expert == (*y)[j].local_expert && (*x)[j].weight == (*y)[j].weight);
            }
        }
        for (int r = kEpRanks; r < kMaxEpRanks; ++r) CHECK(b.rank_hits[size_t(r)].empty() && e.rank_hits[size_t(r)].empty());
        ++g_route_cases;
    }
    // DSpark with 256 experts keeps the six-rank blocks and splits 43/43/43/43/42/42.
    const auto p256 = Dsv41PlacementPlan::make_uniform(kEpRanks, 256);
    CHECK(p256.matches_ep6() && p256.block_owner == p.block_owner);
    CHECK((std::array<int, 6>{p256.dspark_experts(0), p256.dspark_experts(1), p256.dspark_experts(2),
                              p256.dspark_experts(3), p256.dspark_experts(4), p256.dspark_experts(5)} ==
           std::array<int, 6>{43, 43, 43, 43, 42, 42}));
    std::printf("EP6_CONTINUITY %s identity=1 route=identical\n", plan_label(p));
}

void test_plans() {
    const Dsv41PlanCosts costs{};
    for (int dspark_total : {kDsparkTotalExperts, 256}) {
        for (int n = 1; n <= kMaxEpRanks; ++n) {
            const auto p = Dsv41PlacementPlan::make_uniform(n, dspark_total);
            CHECK(p.n_ranks == n && !p.has_budgets() && p.fits());
            check_plan_invariants(p, dspark_total);
            check_balanced(p);
            if (n != kEpRanks) {  // N = 6 is the measured blueprint split, not the cost-model optimum
                const std::vector<uint64_t> ones(size_t(n), 1);
                const long double best = brute_min_share(n, ones, costs), got = plan_share(p, ones, costs);
                CHECK(got <= best * (1 + 1e-12L));
            }
            if (dspark_total == kDsparkTotalExperts) std::printf("PLAN uniform %s\n", plan_label(p));
            ++g_plans;
        }
        for (const auto& b : {std::vector<uint64_t>{32 * kGiB, 12 * kGiB}, std::vector<uint64_t>{32 * kGiB, 24 * kGiB, 16 * kGiB},
                              std::vector<uint64_t>{32 * kGiB, 32 * kGiB, 16 * kGiB, 16 * kGiB}}) {
            const auto p = Dsv41PlacementPlan::make_from_vram(b, dspark_total);
            check_plan_invariants(p, dspark_total);
            CHECK(p.has_budgets() && !p.fits());  // 154 GiB of backbone weights never fit these budgets
            const long double best = brute_min_share(p.n_ranks, b, costs), got = plan_share(p, b, costs);
            CHECK(got <= best * (1 + 1e-12L));
            // Experts follow each rank's VRAM left after its dense weights (largest remainder, < 1 expert off).
            const auto d = dense_of(p, costs);
            long double left_sum = 0;
            for (int r = 0; r < p.n_ranks; ++r) left_sum += std::max<long double>(0, b[size_t(r)] - d[size_t(r)]);
            for (int r = 0; r < p.n_ranks; ++r) {
                const long double left = std::max<long double>(0, b[size_t(r)] - d[size_t(r)]);
                CHECK(std::fabs(p.target_experts(r) - kTotalExperts * left / left_sum) < 1.0L);
                CHECK(std::fabs(p.dspark_experts(r) - dspark_total * left / left_sum) < 1.0L);
                CHECK(p.modeled_bytes[size_t(r)] ==
                      uint64_t(d[size_t(r)]) + uint64_t(p.target_experts(r)) * costs.expert_bytes);
                CHECK(p.usable_vram_bytes[size_t(r)] == b[size_t(r)]);
            }
            CHECK(p.target_experts(0) > p.target_experts(p.n_ranks - 1));
            if (dspark_total == kDsparkTotalExperts) std::printf("PLAN asym %s\n", plan_label(p));
            ++g_plans;
        }
    }
    // Budgets that hold the 154 GiB backbone: six 32 GiB or eight 24 GiB cards fit, four 32 GiB cards never do.
    CHECK(Dsv41PlacementPlan::make_from_vram(std::vector<uint64_t>(6, 32 * kGiB)).fits());
    CHECK(!Dsv41PlacementPlan::make_from_vram(std::vector<uint64_t>(4, 32 * kGiB)).fits());
    CHECK(Dsv41PlacementPlan::make_from_vram(std::vector<uint64_t>(8, 24 * kGiB)).fits());
}

void test_invalid() {
    using P = Dsv41PlacementPlan;
    CHECK(throws<std::invalid_argument>([] { (void)P::make_uniform(0); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_uniform(-1); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_uniform(9); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_uniform(4, 0); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_uniform(4, kDsparkMaxExperts + 1); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_from_vram({}); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_from_vram(std::vector<uint64_t>(9, kGiB)); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_from_vram({kGiB, 0}); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_from_vram({kGiB, (uint64_t{1} << 50) + 1}); }));
    CHECK(throws<std::invalid_argument>([] { (void)P::make_from_vram({1, 2}); }));  // no VRAM left for experts
    const auto p4 = P::make_uniform(4);
    CHECK(throws<std::invalid_argument>([&] { (void)p4.to_ep6_placement(); }));
    CHECK(!p4.matches_ep6() && !P::make_uniform(5).matches_ep6() && !P::make_uniform(8).matches_ep6());
    CHECK(throws<std::out_of_range>([&] { (void)p4.target_rank_of(-1); }));
    CHECK(throws<std::out_of_range>([&] { (void)p4.target_rank_of(kTotalExperts); }));
    CHECK(throws<std::out_of_range>([&] { (void)p4.dspark_rank_of(kDsparkTotalExperts); }));
    CHECK(throws<std::out_of_range>([&] { (void)p4.block_owner_of(kBlocks); }));
    CHECK(throws<std::out_of_range>([&] { (void)p4.block_owner_of(-1); }));
    const auto bad = [&](auto&& mutate) {
        P q = p4;
        mutate(q);
        std::string err;
        const bool ok = q.validate(&err);
        CHECK(!ok && !err.empty());
    };
    bad([](P& q) { q.n_ranks = 0; });
    bad([](P& q) { q.n_ranks = 9; });
    bad([](P& q) { q.target_exp_offset[2] += 1; q.target_exp_offset[4] = 385; });
    bad([](P& q) { q.target_exp_offset[2] = q.target_exp_offset[1] - 1; });
    bad([](P& q) { q.dspark_exp_offset[4] = 127; });
    bad([](P& q) { q.dspark_total_experts = 0; });
    bad([](P& q) { q.block_owner[10] = q.block_owner[10] + 1; });          // range not contiguous
    bad([](P& q) { for (int il = 10; il < 40; ++il) q.block_owner[size_t(il)] = std::min(3, q.block_owner[size_t(il)] + (il < 20 ? 1 : 0)); });
    bad([](P& q) { q.block_owner[39] = 2; });                                // last rank owns nothing
    bad([](P& q) { q.embd_owner = 4; });
    bad([](P& q) { q.lm_head_owner = -1; });
    bad([](P& q) { q.kv_mirror_mask ^= 1u; });
    bad([](P& q) { q.kv_source_owner[3] = 0; });
    // Route plans reject IDs outside the plan's expert range and bad shapes.
    const Inputs t = make_inputs(3, kTopK, kTotalExperts, 7);
    auto ids = t.ids;
    ids[4] = kTotalExperts;
    CHECK(throws<std::invalid_argument>([&] { (void)build_epn_route_plan(p4, ids.data(), t.weights.data(), 3, false); }));
    ids[4] = -1;
    CHECK(throws<std::invalid_argument>([&] { (void)build_epn_route_plan(p4, ids.data(), t.weights.data(), 3, false); }));
    CHECK(throws<std::invalid_argument>([&] { (void)build_epn_route_plan(p4, t.ids.data(), t.weights.data(), 0, false); }));
    CHECK(throws<std::invalid_argument>([&] { (void)build_epn_route_plan(p4, nullptr, t.weights.data(), 3, false); }));
    const Inputs ds = make_inputs(3, kDsparkTopK, 256, 9);  // 256-expert IDs into a 128-expert plan
    bool any_over = false;
    for (int32_t id : ds.ids) any_over |= id >= kDsparkTotalExperts;
    CHECK(any_over);
    CHECK(throws<std::invalid_argument>([&] { (void)build_epn_route_plan(p4, ds.ids.data(), ds.weights.data(), 3, true); }));
    P broken = p4;
    broken.target_exp_offset[4] = 383;
    CHECK(throws<std::invalid_argument>([&] { (void)build_epn_route_plan(broken, t.ids.data(), t.weights.data(), 3, false); }));
    CHECK(parse_ep_p2p_mode("require") == EpP2pMode::Require && std::strcmp(ep_p2p_mode_name(EpP2pMode::Require), "require") == 0);
    CHECK(parse_ep_p2p_mode("1") == EpP2pMode::On && parse_ep_p2p_mode("0") == EpP2pMode::Off);
    CHECK(throws<std::invalid_argument>([] { (void)parse_ep_p2p_mode("required"); }));
}

void test_cpu_exchange() {
    for (int dspark_total : {kDsparkTotalExperts, 256}) {
        const auto plans = all_plans(dspark_total);
        for (bool dspark : {false, true}) {
            const int top_k = dspark ? kDsparkTopK : kTopK;
            const int total = dspark ? dspark_total : kTotalExperts;
            for (int M : {1, 5, 16, 37}) {
                const Inputs in = make_inputs(M, top_k, total, 1000u * uint32_t(M) + uint32_t(total) + (dspark ? 7u : 0u));
                const auto x = make_activations(size_t(M) * kCpuD, 31u + uint32_t(M));
                const auto sh = make_activations(size_t(M) * kCpuD, 77u + uint32_t(M));
                for (const float* shexp : {sh.data(), static_cast<const float*>(nullptr)}) {
                    const auto ref = cpu_exchange(plans[0], in, dspark, x.data(), shexp, false, nullptr);
                    for (const auto& p : plans) {
                        for (bool coalesce : {false, true}) {
                            int active = 0;
                            const auto got = cpu_exchange(p, in, dspark, x.data(), shexp, coalesce, &active);
                            CHECK(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0);
                            CHECK(active >= 1 && active <= p.n_ranks);
                            ++g_combine_cases;
                        }
                    }
                }
            }
        }
    }
}

void run_cpu() {
    test_ep6_continuity();
    test_plans();
    test_invalid();
    test_cpu_exchange();
    std::printf("CPU_TOPOLOGY plans=%d route_cases=%d combine_cases=%d checks=%ld failures=%d\n", g_plans,
                g_route_cases, g_combine_cases, g_checks, g_fail);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// GPU: Dsv41EpComm on one card
// ---------------------------------------------------------------------------------------------------------------
#ifndef B70_SHARED_HOST_ONLY
namespace {

struct alignas(16) TopoHitDev {
    int32_t tok;
    int32_t expert;
    float weight;
    int32_t pad;
};

struct TopoTestExpertKernel {
    const TopoHitDev* hits;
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
        const size_t j = i / static_cast<size_t>(D);
        const size_t d = i - j * static_cast<size_t>(D);
        const TopoHitDev h = hits[j];
        out[i] = expert_value(h.expert, x[static_cast<size_t>(h.tok) * static_cast<size_t>(D) + d], static_cast<int>(d),
                              h.weight);
    }
};

constexpr int kGpuMaxM = 16;
constexpr int kGpuCand = 300;
constexpr int kGpuRows = 200;
constexpr int kMirrorChunkRows = 64;  // 150 mirrored rows -> 3 P2P / staged chunks
constexpr int kRowOffset = 37, kRowCount = 150;
constexpr size_t kEmbdFloats = size_t(kGpuMaxM) * kEmbd;
constexpr size_t kStreamsFloats = size_t(kGpuMaxM) * kStreamFloats;
constexpr size_t kPreFloats = size_t(kGpuMaxM) * kHcStreams;
constexpr size_t kRowHalfs = size_t(kGpuRows) * kCompRowHalfs;

struct RankBufs {
    float *embd_src, *embd_dst, *streams_src, *streams_dst, *pre_src, *pre_dst, *x, *shexp, *out;
    sycl::half *rows_src, *rows_dst;
    int32_t *cand_src, *cand_dst;
    TopoHitDev* meta;
};

template <class T>
T* dev_alloc(sycl::queue& q, size_t n) {
    T* p = sycl::malloc_device<T>(n, q);
    if (!p) throw std::runtime_error("test: malloc_device failed");
    return p;
}

template <class T>
void upload(sycl::queue& q, T* dst, const T* src, size_t n) {
    q.memcpy(dst, src, n * sizeof(T));
    q.wait_and_throw();
}

template <class T>
std::vector<T> download(sycl::queue& q, const T* src, size_t n) {
    std::vector<T> v(n);
    q.memcpy(v.data(), src, n * sizeof(T));
    q.wait_and_throw();
    return v;
}

void fill_dev(sycl::queue& q, void* p, int byte, size_t bytes) {
    q.memset(p, byte, bytes);
    q.wait_and_throw();
}

template <class T>
std::vector<uint32_t> random_bits(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> v((n * sizeof(T) + 3) / 4);
    for (auto& w : v) w = rng();
    return v;
}

struct GpuTotals {
    int configs = 0, comms = 0, exchanges = 0, embd = 0, owner = 0, mirrors = 0, mismatches = 0;
};

struct GpuRef {
    std::vector<float> embd, streams, pre;
    std::vector<sycl::half> rows;
    std::vector<int32_t> cand;
    // [kind][M index][shexp] -> out
    std::vector<float> out[2][3][2];
};

constexpr int kMs[3] = {1, 5, kGpuMaxM};

class GpuGate {
public:
    GpuGate() : dev_(sycl::gpu_selector_v), ctx_(dev_) {
        for (int r = 0; r < kMaxEpRanks; ++r)
            qs_.push_back(std::make_unique<sycl::queue>(ctx_, dev_, sycl::property::queue::in_order{}));
        std::printf("GPU device=\"%s\" bdf=%s queues=%d shared_context=1\n",
                    dev_.get_info<sycl::info::device::name>().c_str(), ep_device_pci_bdf(dev_).c_str(), kMaxEpRanks);
        // Host inputs (random bit patterns for the byte-moving primitives, finite activations for experts).
        const auto eb = random_bits<float>(kEmbdFloats, 11), sb = random_bits<float>(kStreamsFloats, 12),
                   pb = random_bits<float>(kPreFloats, 13), rb = random_bits<sycl::half>(kRowHalfs, 14),
                   cb = random_bits<int32_t>(kGpuCand, 15);
        h_embd_.resize(kEmbdFloats);
        std::memcpy(h_embd_.data(), eb.data(), kEmbdFloats * 4);
        h_streams_.resize(kStreamsFloats);
        std::memcpy(h_streams_.data(), sb.data(), kStreamsFloats * 4);
        h_pre_.resize(kPreFloats);
        std::memcpy(h_pre_.data(), pb.data(), kPreFloats * 4);
        h_rows_.resize(kRowHalfs);
        std::memcpy(static_cast<void*>(h_rows_.data()), rb.data(), kRowHalfs * 2);
        h_cand_.resize(kGpuCand);
        std::memcpy(h_cand_.data(), cb.data(), kGpuCand * 4);
        h_x_ = make_activations(kEmbdFloats, 21);
        h_sh_ = make_activations(kEmbdFloats, 22);
        for (int mi = 0; mi < 3; ++mi) {
            moe_[mi] = make_inputs(kMs[mi], kTopK, kTotalExperts, 300u + uint32_t(mi));
            dsp_[mi] = make_inputs(kMs[mi], kDsparkTopK, kDsparkTotalExperts, 400u + uint32_t(mi));
        }
        for (int r = 0; r < kMaxEpRanks; ++r) {
            sycl::queue& q = *qs_[size_t(r)];
            RankBufs b{};
            b.embd_src = dev_alloc<float>(q, kEmbdFloats);
            b.embd_dst = dev_alloc<float>(q, kEmbdFloats);
            b.streams_src = dev_alloc<float>(q, kStreamsFloats);
            b.streams_dst = dev_alloc<float>(q, kStreamsFloats);
            b.pre_src = dev_alloc<float>(q, kPreFloats);
            b.pre_dst = dev_alloc<float>(q, kPreFloats);
            b.x = dev_alloc<float>(q, kEmbdFloats);
            b.shexp = dev_alloc<float>(q, kEmbdFloats);
            b.out = dev_alloc<float>(q, kEmbdFloats);
            b.rows_src = dev_alloc<sycl::half>(q, kRowHalfs);
            b.rows_dst = dev_alloc<sycl::half>(q, kRowHalfs);
            b.cand_src = dev_alloc<int32_t>(q, kGpuCand);
            b.cand_dst = dev_alloc<int32_t>(q, kGpuCand);
            b.meta = dev_alloc<TopoHitDev>(q, size_t(kGpuMaxM) * kTopK);
            upload(q, b.embd_src, h_embd_.data(), kEmbdFloats);
            upload(q, b.streams_src, h_streams_.data(), kStreamsFloats);
            upload(q, b.pre_src, h_pre_.data(), kPreFloats);
            upload(q, b.rows_src, h_rows_.data(), kRowHalfs);
            upload(q, b.cand_src, h_cand_.data(), size_t(kGpuCand));
            upload(q, b.x, h_x_.data(), kEmbdFloats);
            upload(q, b.shexp, h_sh_.data(), kEmbdFloats);
            bufs_.push_back(b);
        }
    }

    ~GpuGate() {
        for (int r = 0; r < kMaxEpRanks; ++r) {
            sycl::queue& q = *qs_[size_t(r)];
            try { q.wait_and_throw(); } catch (...) {}
            const RankBufs& b = bufs_[size_t(r)];
            for (void* p : {static_cast<void*>(b.embd_src), static_cast<void*>(b.embd_dst), static_cast<void*>(b.streams_src),
                            static_cast<void*>(b.streams_dst), static_cast<void*>(b.pre_src), static_cast<void*>(b.pre_dst),
                            static_cast<void*>(b.x), static_cast<void*>(b.shexp), static_cast<void*>(b.out),
                            static_cast<void*>(b.rows_src), static_cast<void*>(b.rows_dst), static_cast<void*>(b.cand_src),
                            static_cast<void*>(b.cand_dst), static_cast<void*>(b.meta)})
                sycl::free(p, q);
        }
    }

    std::vector<sycl::queue*> queues(int n) const {
        std::vector<sycl::queue*> v;
        for (int r = 0; r < n; ++r) v.push_back(qs_[size_t(r)].get());
        return v;
    }

    void mismatch(const char* what, const Dsv41PlacementPlan& p, EpP2pMode mode, int a, int b) {
        ++tot_.mismatches;
        ++g_fail;
        std::fprintf(stderr, "MISMATCH %s n=%d mode=%s a=%d b=%d (%s)\n", what, p.n_ranks, ep_p2p_mode_name(mode), a, b,
                     plan_label(p));
    }

    // One configuration. ref == nullptr records the N = 1 reference.
    void run(const Dsv41PlacementPlan& plan, EpP2pMode mode, GpuRef* rec, const GpuRef& ref) {
        const int n = plan.n_ranks;
        Dsv41EpComm comm(queues(n), plan, kGpuMaxM, kGpuCand, kMirrorChunkRows, mode, false);
        ++tot_.comms;
        CHECK(comm.n_ranks() == n && comm.same_device() && comm.edge_count() == n * (n - 1));
        CHECK(comm.p2p_edge_count() == (mode == EpP2pMode::Off ? 0 : n * (n - 1)));
        const auto q0 = [&](int r) -> sycl::queue& { return *qs_[size_t(r)]; };
        int embd = 0, owner = 0, mirror = 0, exch = 0;

        // 1. handoff_embedding / 2. handoff_owner_state: every ordered pair, including self copies and the
        //    same-pointer no-op, at two token counts. Bytes past M rows must stay untouched.
        for (int M : {5, kGpuMaxM}) {
            const size_t eb = size_t(M) * kEmbd, sb = size_t(M) * kStreamFloats, pb = size_t(M) * kHcStreams;
            for (int s = 0; s < n; ++s) {
                for (int d = 0; d < n; ++d) {
                    const RankBufs &S = bufs_[size_t(s)], &D = bufs_[size_t(d)];
                    fill_dev(q0(d), D.embd_dst, 0xA5, kEmbdFloats * 4);
                    comm.handoff_embedding(s, d, S.embd_src, D.embd_dst, M);
                    const auto got = download(q0(d), D.embd_dst, kEmbdFloats);
                    if (rec && s == 0 && d == 0 && M == kGpuMaxM) rec->embd = got;
                    const bool ok = std::memcmp(got.data(), (rec ? h_embd_ : ref.embd).data(), eb * 4) == 0 &&
                                    std::all_of(reinterpret_cast<const uint8_t*>(got.data() + eb),
                                                reinterpret_cast<const uint8_t*>(got.data() + kEmbdFloats),
                                                [](uint8_t v) { return v == 0xA5; });
                    if (!ok) mismatch("handoff_embedding", plan, mode, s, d);
                    ++embd;
                    for (bool with_pre : {true, false}) {
                        fill_dev(q0(d), D.streams_dst, 0x5A, kStreamsFloats * 4);
                        fill_dev(q0(d), D.pre_dst, 0x5A, kPreFloats * 4);
                        comm.handoff_owner_state(s, d, S.streams_src, with_pre ? S.pre_src : nullptr, D.streams_dst,
                                                 with_pre ? D.pre_dst : nullptr, M);
                        const auto gs = download(q0(d), D.streams_dst, kStreamsFloats);
                        const auto gp = download(q0(d), D.pre_dst, kPreFloats);
                        if (rec && s == 0 && d == 0 && M == kGpuMaxM && with_pre) {
                            rec->streams = gs;
                            rec->pre = gp;
                        }
                        bool ok2 = std::memcmp(gs.data(), (rec ? h_streams_ : ref.streams).data(), sb * 4) == 0 &&
                                   std::all_of(reinterpret_cast<const uint8_t*>(gs.data() + sb),
                                               reinterpret_cast<const uint8_t*>(gs.data() + kStreamsFloats),
                                               [](uint8_t v) { return v == 0x5A; });
                        if (with_pre)
                            ok2 &= std::memcmp(gp.data(), (rec ? h_pre_ : ref.pre).data(), pb * 4) == 0;
                        else
                            ok2 &= std::all_of(reinterpret_cast<const uint8_t*>(gp.data()),
                                               reinterpret_cast<const uint8_t*>(gp.data() + kPreFloats),
                                               [](uint8_t v) { return v == 0x5A; });
                        if (!ok2) mismatch(with_pre ? "handoff_owner_state+pre" : "handoff_owner_state", plan, mode, s, d);
                        ++owner;
                    }
                }
                // Same-pointer self handoffs are no-ops.
                comm.handoff_embedding(s, s, bufs_[size_t(s)].embd_src, bufs_[size_t(s)].embd_src, M);
                comm.handoff_owner_state(s, s, bufs_[size_t(s)].streams_src, bufs_[size_t(s)].pre_src,
                                         bufs_[size_t(s)].streams_src, bufs_[size_t(s)].pre_src, M);
                if (std::memcmp(download(q0(s), bufs_[size_t(s)].embd_src, kEmbdFloats).data(), h_embd_.data(),
                                kEmbdFloats * 4) != 0 ||
                    std::memcmp(download(q0(s), bufs_[size_t(s)].streams_src, kStreamsFloats).data(), h_streams_.data(),
                                kStreamsFloats * 4) != 0)
                    mismatch("self no-op", plan, mode, s, s);
            }
        }

        // 3. mirror_kv_source from the source-20 owner: to every rank (distinct buffers, 3 chunks), then the
        //    plan's own mirror set, then a same-pointer self destination (no-op).
        const int src = plan.kv_source20_owner();
        const auto mirror_to = [&](const std::vector<int>& ranks) {
            std::vector<Dsv41KvMirrorDst> dsts;
            for (int r : ranks) {
                fill_dev(q0(r), bufs_[size_t(r)].rows_dst, 0x3C, kRowHalfs * 2);
                fill_dev(q0(r), bufs_[size_t(r)].cand_dst, 0x3C, size_t(kGpuCand) * 4);
                dsts.push_back({r, bufs_[size_t(r)].rows_dst, bufs_[size_t(r)].cand_dst});
            }
            comm.mirror_kv_source(src, bufs_[size_t(src)].rows_src, bufs_[size_t(src)].cand_src, dsts, kRowOffset,
                                  kRowCount, kGpuCand);
            for (int r : ranks) {
                const auto rows = download(q0(r), bufs_[size_t(r)].rows_dst, kRowHalfs);
                const auto cand = download(q0(r), bufs_[size_t(r)].cand_dst, size_t(kGpuCand));
                if (rec && r == 0) {
                    rec->rows = rows;
                    rec->cand = cand;
                }
                const auto& want_rows = rec ? rows : ref.rows;
                const auto& want_cand = rec ? cand : ref.cand;
                const auto* g = reinterpret_cast<const uint8_t*>(rows.data());
                const size_t lo = size_t(kRowOffset) * kCompRowHalfs * 2, hi = lo + size_t(kRowCount) * kCompRowHalfs * 2;
                bool ok = std::memcmp(rows.data(), want_rows.data(), kRowHalfs * 2) == 0 &&
                          std::memcmp(cand.data(), want_cand.data(), size_t(kGpuCand) * 4) == 0 &&
                          std::memcmp(g + lo, reinterpret_cast<const uint8_t*>(h_rows_.data()) + lo, hi - lo) == 0 &&
                          std::memcmp(cand.data(), h_cand_.data(), size_t(kGpuCand) * 4) == 0;
                for (size_t i = 0; i < kRowHalfs * 2; ++i)
                    if (i < lo || i >= hi) ok &= g[i] == 0x3C;
                if (!ok) mismatch("mirror_kv_source", plan, mode, src, r);
                ++mirror;
            }
        };
        std::vector<int> every(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) every[size_t(r)] = r;
        mirror_to(every);
        if (!plan.kv_mirror_ranks().empty()) mirror_to(plan.kv_mirror_ranks());
        comm.mirror_kv_source(src, bufs_[size_t(src)].rows_src, bufs_[size_t(src)].cand_src,
                              {{src, bufs_[size_t(src)].rows_src, bufs_[size_t(src)].cand_src}}, kRowOffset, kRowCount,
                              kGpuCand);
        if (std::memcmp(download(q0(src), bufs_[size_t(src)].rows_src, kRowHalfs).data(), h_rows_.data(), kRowHalfs * 2) != 0)
            mismatch("mirror self no-op", plan, mode, src, src);

        // 4. exchange_moe / exchange_dspark: every owner, three token counts, with and without shexp.
        for (int kind = 0; kind < 2; ++kind) {
            const bool dspark = kind == 1;
            for (int mi = 0; mi < 3; ++mi) {
                const Inputs& in = dspark ? dsp_[mi] : moe_[mi];
                const int M = kMs[mi];
                for (int sh = 0; sh < 2; ++sh) {
                    for (int o = 0; o < n; ++o) {
                        const RankBufs& B = bufs_[size_t(o)];
                        fill_dev(q0(o), B.out, 0xC3, kEmbdFloats * 4);
                        int calls = 0;
                        const auto cb = [&](int r, const EpRankHit* hits, int nh, const float* x, float* out) {
                            ++calls;
                            CHECK(nh >= 1 && nh <= M * (dspark ? kDsparkTopK : kTopK) && x && out);
                            const int base = dspark ? plan.dspark_exp_offset[size_t(r)] : plan.target_exp_offset[size_t(r)];
                            std::vector<TopoHitDev> h(static_cast<size_t>(nh));
                            for (int j = 0; j < nh; ++j)
                                h[size_t(j)] = {hits[j].token_idx, base + hits[j].local_expert, hits[j].weight, 0};
                            sycl::queue& q = comm.queue(r);
                            upload(q, bufs_[size_t(r)].meta, h.data(), h.size());
                            const size_t total = size_t(nh) * kEmbd;
                            constexpr size_t wg = 256;
                            q.parallel_for(sycl::nd_range<1>{(total + wg - 1) / wg * wg, wg},
                                           TopoTestExpertKernel{bufs_[size_t(r)].meta, x, out, total, kEmbd});
                        };
                        const float* shexp = sh ? nullptr : B.shexp;
                        const EpNRoutePlan rp =
                            dspark ? comm.exchange_dspark(o, M, B.x, in.ids.data(), in.weights.data(), cb, shexp, B.out)
                                   : comm.exchange_moe(o, M, B.x, in.ids.data(), in.weights.data(), cb, shexp, B.out);
                        CHECK(rp.total_hits() == size_t(M) * (dspark ? kDsparkTopK : kTopK));
                        CHECK(calls == rp.n_active_ranks());
                        const auto got = download(q0(o), B.out, kEmbdFloats);
                        const size_t nb = size_t(M) * kEmbd;
                        bool ok = std::all_of(reinterpret_cast<const uint8_t*>(got.data() + nb),
                                              reinterpret_cast<const uint8_t*>(got.data() + kEmbdFloats),
                                              [](uint8_t v) { return v == 0xC3; });
                        if (rec) {
                            rec->out[kind][mi][sh].assign(got.begin(), got.begin() + std::ptrdiff_t(nb));
                            ok &= cpu_oracle_equal(in, dspark, shexp != nullptr, got.data());
                        } else {
                            ok &= std::memcmp(got.data(), ref.out[kind][mi][sh].data(), nb * 4) == 0;
                        }
                        if (!ok) mismatch(dspark ? "exchange_dspark" : "exchange_moe", plan, mode, o, M);
                        ++exch;
                    }
                }
            }
        }
        tot_.embd += embd;
        tot_.owner += owner;
        tot_.mirrors += mirror;
        tot_.exchanges += exch;
        ++tot_.configs;
        const auto& st = comm.stats(Dsv41EpComm::kExchange);
        std::printf("EXACT n=%d mode=%s p2p_edges=%d/%d embd=%d owner_state=%d mirror=%d exchanges=%d "
                    "exchange_ms=%.3f memcmp=%s | %s\n",
                    n, ep_p2p_mode_name(mode), comm.p2p_edge_count(), comm.edge_count(), embd, owner, mirror, exch,
                    st.calls ? 1e3 * st.seconds / double(st.calls) : 0.0, tot_.mismatches ? "FAIL" : "0",
                    plan_label(plan));
        std::fflush(stdout);
    }

    // The N = 1 GPU exchange must equal the CPU replica (same expert math, combine oracle) bit for bit.
    bool cpu_oracle_equal(const Inputs& in, bool dspark, bool with_shexp, const float* got) {
        const int top_k = dspark ? kDsparkTopK : kTopK;
        const size_t slots = size_t(in.M) * top_k;
        std::vector<float> slot_rows(slots * kEmbd);
        for (size_t s = 0; s < slots; ++s) {
            const size_t m = s / size_t(top_k);
            for (int d = 0; d < kEmbd; ++d)
                slot_rows[s * kEmbd + size_t(d)] = expert_value(in.ids[s], h_x_[m * kEmbd + size_t(d)], d, in.weights[s]);
        }
        std::vector<float> out(size_t(in.M) * kEmbd);
        const float* sh = with_shexp ? h_sh_.data() : nullptr;
        if (dspark)
            combine_dspark_ep6_slots_cpu(slot_rows.data(), sh, out.data(), in.M);
        else
            combine_ep6_slots_cpu(slot_rows.data(), sh, out.data(), in.M);
        const bool eq = std::memcmp(out.data(), got, out.size() * 4) == 0;
        if (eq) ++oracle_matches_;
        return eq;
    }

    void negative() {
        const auto p3 = Dsv41PlacementPlan::make_uniform(3);
        const auto q3 = queues(3);
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(queues(2), p3, 4, 1, 64, EpP2pMode::Off, false); }));
        auto qn = q3;
        qn[1] = nullptr;
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(qn, p3, 4, 1, 64, EpP2pMode::Off, false); }));
        sycl::queue ooo(ctx_, dev_);
        auto qo = q3;
        qo[2] = &ooo;
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(qo, p3, 4, 1, 64, EpP2pMode::Off, false); }));
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(q3, p3, 0, 1, 64, EpP2pMode::Off, false); }));
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(q3, p3, Dsv41EpComm::kMaxM + 1, 1, 64, EpP2pMode::Off, false); }));
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(q3, p3, 4, -1, 64, EpP2pMode::Off, false); }));
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(q3, p3, 4, 1, 0, EpP2pMode::Off, false); }));
        auto broken = p3;
        broken.embd_owner = 7;
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(q3, broken, 4, 1, 64, EpP2pMode::Off, false); }));
        std::vector<sycl::queue*> nine(9, qs_[0].get());
        auto p9 = p3;
        p9.n_ranks = 9;
        CHECK(throws<std::invalid_argument>([&] { Dsv41EpComm c(nine, p9, 4, 1, 64, EpP2pMode::Off, false); }));
        // Require succeeds on a shared context (every edge is a direct pull) and still moves exact bytes.
        Dsv41EpComm req(q3, p3, 4, 1, 64, EpP2pMode::Require, false);
        CHECK(req.p2p_edge_count() == 6 && req.mode() == EpP2pMode::Require);
        const RankBufs &A = bufs_[0], &C = bufs_[2];
        req.handoff_embedding(0, 2, A.embd_src, C.embd_dst, 4);
        CHECK(std::memcmp(download(*qs_[2], C.embd_dst, size_t(4) * kEmbd).data(), h_embd_.data(), size_t(4) * kEmbd * 4) == 0);
        // Primitive argument checks.
        CHECK(throws<std::invalid_argument>([&] { req.handoff_embedding(0, 3, A.embd_src, C.embd_dst, 1); }));
        CHECK(throws<std::invalid_argument>([&] { req.handoff_embedding(0, 2, A.embd_src, C.embd_dst, 5); }));
        CHECK(throws<std::invalid_argument>([&] { req.handoff_embedding(0, 2, nullptr, C.embd_dst, 1); }));
        CHECK(throws<std::invalid_argument>([&] { req.handoff_embedding(0, 2, A.embd_src, A.embd_src + 10, 1); }));
        CHECK(throws<std::invalid_argument>([&] { req.handoff_embedding(0, 0, A.embd_src, A.embd_src + 10, 1); }));
        CHECK(throws<std::invalid_argument>([&] {
            req.handoff_owner_state(0, 1, A.streams_src, A.pre_src, bufs_[1].streams_dst, nullptr, 1);
        }));
        CHECK(throws<std::invalid_argument>([&] {
            req.mirror_kv_source(0, A.rows_src, A.cand_src, {{1, bufs_[1].rows_dst, bufs_[1].cand_dst},
                                                             {1, bufs_[1].rows_dst, bufs_[1].cand_dst}}, 0, 4, 1);
        }));
        CHECK(throws<std::invalid_argument>([&] {
            req.mirror_kv_source(0, A.rows_src, A.cand_src, {{1, bufs_[1].rows_dst, bufs_[1].cand_dst}}, 0, 4, 2);
        }));
        CHECK(throws<std::invalid_argument>([&] {
            req.mirror_kv_source(0, A.rows_src, A.cand_src, {{3, bufs_[1].rows_dst, bufs_[1].cand_dst}}, 0, 4, 1);
        }));
        const Inputs t = make_inputs(2, kTopK, kTotalExperts, 5);
        auto nop = [](int, const EpRankHit*, int, const float*, float*) {};
        CHECK(throws<std::invalid_argument>([&] {
            (void)req.exchange_moe(0, 2, A.x, t.ids.data(), t.weights.data(), nop, nullptr, A.x);
        }));
        CHECK(throws<std::invalid_argument>([&] {
            (void)req.exchange_moe(3, 2, A.x, t.ids.data(), t.weights.data(), nop, nullptr, A.out);
        }));
        CHECK(throws<std::invalid_argument>([&] {
            (void)req.exchange_moe(0, 5, A.x, t.ids.data(), t.weights.data(), nop, nullptr, A.out);
        }));
        std::printf("NEGATIVE ctor=9 primitive=12 require_shared_context=PASS\n");
    }

    GpuTotals tot_{};
    int oracle_matches_ = 0;

private:
    sycl::device dev_;
    sycl::context ctx_;
    std::vector<std::unique_ptr<sycl::queue>> qs_;
    std::vector<RankBufs> bufs_;
    std::vector<float> h_embd_, h_streams_, h_pre_, h_x_, h_sh_;
    std::vector<sycl::half> h_rows_;
    std::vector<int32_t> h_cand_;
    Inputs moe_[3], dsp_[3];
};

int run_gpu() {
    GpuGate gate;
    GpuRef ref;
    gate.run(Dsv41PlacementPlan::make_uniform(1), EpP2pMode::Auto, &ref, ref);
    const int oracle = gate.oracle_matches_;
    CHECK(oracle == 2 * 3 * 2);
    std::vector<Dsv41PlacementPlan> plans;
    for (int n : {2, 3, 4, 6, 8}) plans.push_back(Dsv41PlacementPlan::make_uniform(n));
    for (const auto& b : {std::vector<uint64_t>{32 * kGiB, 12 * kGiB}, std::vector<uint64_t>{32 * kGiB, 24 * kGiB, 16 * kGiB},
                          std::vector<uint64_t>{32 * kGiB, 32 * kGiB, 16 * kGiB, 16 * kGiB}})
        plans.push_back(Dsv41PlacementPlan::make_from_vram(b));
    for (const auto& p : plans)
        for (EpP2pMode mode : {EpP2pMode::Auto, EpP2pMode::Off}) gate.run(p, mode, nullptr, ref);
    gate.negative();
    const auto& t = gate.tot_;
    std::printf("GPU_DSV41_EP_TOPOLOGY %s configs=%d comms=%d exchanges=%d embd_handoffs=%d owner_handoffs=%d "
                "mirrors=%d cpu_oracle=%d/12 mismatches=%d checks=%ld failures=%d\n",
                (t.mismatches == 0 && g_fail == 0) ? "PASS" : "FAIL", t.configs, t.comms, t.exchanges, t.embd, t.owner,
                t.mirrors, oracle, t.mismatches, g_checks, g_fail);
    return g_fail ? 1 : 0;
}

}  // namespace
#endif  // B70_SHARED_HOST_ONLY

int main(int argc, char** argv) {
    const bool gpu = argc > 1 && std::strcmp(argv[1], "--gpu") == 0;
    run_cpu();
    if (gpu) {
#ifdef B70_SHARED_HOST_ONLY
        std::fprintf(stderr, "FAIL --gpu needs the SYCL build\n");
        return 2;
#else
        try {
            if (run_gpu()) return 1;
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "FAIL sycl::exception: %s\n", e.what());
            return 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL exception: %s\n", e.what());
            return 1;
        }
#endif
    }
    return g_fail ? 1 : 0;
}
