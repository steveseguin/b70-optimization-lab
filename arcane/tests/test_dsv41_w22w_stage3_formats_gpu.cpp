// test_dsv41_w22w_stage3_formats_gpu.cpp — Wave-22W: Issue #505 (one DeepSeek-V4.1 EP P2P policy) and the
// Stage 3 UD-Q3_K_XL formats (raw BF16 dense projections, IQ3_S and MXFP4 routed experts, B70_DSV41_VRAM_CAP_MIB).
// Built and run by test_dsv41_w22w_stage3_formats_gpu.py.
//
// Host (-DB70_SHARED_HOST_ONLY; g++ -O2 and ASan/UBSan, no GPU):
//   P2P    resolve_dsv41_ep_p2p_mode precedence, names and parse errors (runtime/dsv41_ep_p2p_policy.hpp).
//   CAP    parse_dsv41_vram_cap_mib / apply_dsv41_vram_cap, and placement on 32768,24576,16384,12288 MiB budgets.
//   PLAN   build_mxfp4_moe_sorted_plan(_by) on unsorted hits and the packed metadata layout.
//   ROUTE  the route of the six Stage 3 (gate, up, down) combinations in Lossless and Balanced: a model of
//          DeepSeek41Graph::run_local_experts_bank_mode at the default flags. The .py pins the graph lines it
//          models; the GPU build static_asserts the two format predicates it copies.
// GPU (-DTEST_GPU_MODE -DW22W_BF16_REGION="<file>", JIT spir64 on one masked card: physical Card 4 or 5):
//   MOE    every combination at M = 1, 4, 6, 16, 64 with unsorted hits (token-major, 3 routes per token over an
//          8-expert bank; M = 1 has all 6 routes) through the modeled route on synthetic banks. Lossless: each
//          output row 0-ULP equal to the same hit run alone (M = 1 decode), and the MXFP4 parts 0-ULP equal to the
//          scalar GGML-order CPU reference (matmul_mxfp4_cpu). Balanced (XMX layout): the same M = 1 equality
//          (M-invariance) and cosine >= 0.999 against Lossless.
//   BF16   the W22W-BF16-DENSE region of deepseek41_graph.hpp, compiled verbatim: Lossless -> Balanced (exact opt-out)
//          -> Lossless 0-ULP against the M = 1 GPU path on the five projection shapes, a double CPU reference within
//          an FP32 accumulation bound, and the default-on XMX path (cosine only; inside VerifyScope it falls back).
#if !defined(TEST_GPU_MODE) && !defined(W22W_SYNTAX_LIGHT)
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#endif
#include "gguf.hpp"
#include "dsv41_ep_p2p_policy.hpp"
#include "dsv41_ep.hpp"
#include "kernels/moe/xe2_dsv41_mxfp4_moe.hpp"
#ifdef TEST_GPU_MODE
#ifndef W22W_BF16_REGION
#error "build through test_dsv41_w22w_stage3_formats_gpu.py (it extracts the W22W-BF16-DENSE region)"
#endif
#include "xe2_gemv.hpp"
#include "../src/models/deepseek41_moe_hits.hpp"
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifdef TEST_GPU_MODE
namespace b70::w22w_bf16_region {
#include W22W_BF16_REGION
}  // namespace b70::w22w_bf16_region
#endif

namespace {
using namespace b70;
namespace ep = b70::dsv41_ep;
namespace mxm = b70::dsv41_mxfp4_moe;
using Hit = ep::EpRankHit;

int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) throw std::runtime_error("check failed: " + what);
}

template<class F>
bool rejects(F&& f, const char* expect = nullptr) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        if (expect && std::string(e.what()) != expect) {
            std::fprintf(stderr, "unexpected message: %s\n", e.what());
            return false;
        }
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// P2P: Issue #505.
// ---------------------------------------------------------------------------------------------------------------------
void test_p2p() {
    using ep::EpP2pMode;
    struct Case {
        bool expl, base;
        const char* env;
        EpP2pMode want;
    };
    const Case cases[] = {
        {false, true, nullptr, EpP2pMode::Auto},  {false, true, "", EpP2pMode::Auto},
        {false, true, "auto", EpP2pMode::Auto},   {false, true, "1", EpP2pMode::On},
        {false, true, "0", EpP2pMode::Off},       {false, true, "off", EpP2pMode::Off},
        {false, true, "require", EpP2pMode::Require},
        // B70_TP_P2P=0 (not explicit, base false): Off before the EP value is read, so a typo there is not fatal.
        {false, false, nullptr, EpP2pMode::Off},  {false, false, "1", EpP2pMode::Off},
        {false, false, "require", EpP2pMode::Off}, {false, false, "of", EpP2pMode::Off},
        // Explicit --p2p auto / --p2p off / --no-p2p: the CLI decides; neither variable is parsed.
        {true, true, "0", EpP2pMode::Auto},       {true, true, "require", EpP2pMode::Auto},
        {true, true, "of", EpP2pMode::Auto},      {true, false, "1", EpP2pMode::Off},
        {true, false, "require", EpP2pMode::Off}, {true, false, "of", EpP2pMode::Off},
    };
    for (const Case& c : cases)
        check(ep::resolve_dsv41_ep_p2p_mode(c.expl, c.base, c.env) == c.want,
              std::string("p2p explicit=") + (c.expl ? "1" : "0") + " base=" + (c.base ? "1" : "0") +
                  " env=" + (c.env ? c.env : "(unset)"));
    for (const char* bad : {"of", "on", "2", "yes", "required", "AUTO", "Off", " 1", "1 ", "0x0", "-1"}) {
        check(rejects([&] { (void)ep::resolve_dsv41_ep_p2p_mode(false, true, bad); }),
              std::string("p2p rejects '") + bad + "'");
        check(rejects([&] { (void)ep::parse_ep_p2p_mode(bad); }), std::string("parse rejects '") + bad + "'");
    }
    check(rejects([] { (void)ep::parse_ep_p2p_mode("of"); },
                  "B70_DSV41_EP_P2P must be auto, 1, 0, off or require (got 'of')"),
          "p2p error text");
    const std::pair<EpP2pMode, const char*> names[] = {
        {EpP2pMode::Auto, "auto"}, {EpP2pMode::On, "1"}, {EpP2pMode::Off, "0"}, {EpP2pMode::Require, "require"}};
    for (const auto& [m, n] : names) {
        check(std::strcmp(ep::ep_p2p_mode_name(m), n) == 0, std::string("p2p name ") + n);
        check(ep::parse_ep_p2p_mode(ep::ep_p2p_mode_name(m)) == m, std::string("p2p round trip ") + n);
    }
    ::setenv("B70_DSV41_EP_P2P", "require", 1);
    check(ep::ep_p2p_mode_from_env() == EpP2pMode::Require, "p2p from env");
    ::setenv("B70_DSV41_EP_P2P", "of", 1);
    check(rejects([] { (void)ep::ep_p2p_mode_from_env(); }), "p2p env typo");
    ::unsetenv("B70_DSV41_EP_P2P");
    check(ep::ep_p2p_mode_from_env() == EpP2pMode::Auto, "p2p env unset");
    std::printf("P2P_PASS cases=%zu invalid=11\n", std::size(cases));
}

// ---------------------------------------------------------------------------------------------------------------------
// CAP: B70_DSV41_VRAM_CAP_MIB and placement on asymmetric budgets.
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint64_t kMiB = uint64_t{1} << 20;

void test_vram_cap() {
    using V = std::vector<uint32_t>;
    check(ep::parse_dsv41_vram_cap_mib(nullptr, 4).empty() && ep::parse_dsv41_vram_cap_mib("", 4).empty(), "unset");
    check(ep::parse_dsv41_vram_cap_mib(nullptr, 0).empty() && ep::parse_dsv41_vram_cap_mib("", 99).empty(),
          "unset never checks the rank count");
    check(ep::parse_dsv41_vram_cap_mib("12288", 4) == V(4, 12288), "single value expands");
    check(ep::parse_dsv41_vram_cap_mib("32768,24576,16384,12288", 4) == V{32768, 24576, 16384, 12288}, "per rank");
    check(ep::parse_dsv41_vram_cap_mib("16777216", 1) == V{16777216}, "largest cap");
    check(ep::parse_dsv41_vram_cap_mib("1", 8) == V(8, 1), "eight ranks");
    for (const char* bad : {"0", "-1", "+1", " 1", "1 ", "1,,2,3", ",1,2,3", "1,2,3,", "abc", "1.5", "16777217",
                            "4294967296", "99999999999999999999", "12288,12288", "1,2,3,4,5", "0x10", "1;2;3;4"})
        check(rejects([&] { (void)ep::parse_dsv41_vram_cap_mib(bad, 4); }), std::string("cap rejects '") + bad + "'");
    check(rejects([] { (void)ep::parse_dsv41_vram_cap_mib("1", 0); }) &&
              rejects([] { (void)ep::parse_dsv41_vram_cap_mib("1", 9); }),
          "cap rank count");
    check(rejects([] { (void)ep::parse_dsv41_vram_cap_mib("1,2", 4); },
                  "B70_DSV41_VRAM_CAP_MIB: 2 values for 4 ranks (give 1 or 4)"),
          "cap count message");
    check(rejects([] { (void)ep::parse_dsv41_vram_cap_mib("0", 4); },
                  "B70_DSV41_VRAM_CAP_MIB: '0' is not a MiB count in [1, 16777216]"),
          "cap value message");
    const V caps = ep::parse_dsv41_vram_cap_mib("32768,24576,16384,12288", 4);
    const uint64_t free31 = uint64_t{31} << 30;
    check(ep::apply_dsv41_vram_cap(free31, caps, 0) == free31, "cap above actual keeps actual");
    check(ep::apply_dsv41_vram_cap(free31, caps, 3) == 12288 * kMiB, "cap below actual");
    check(ep::apply_dsv41_vram_cap(free31, {}, 7) == free31, "no cap");
    bool oor = false;
    try { (void)ep::apply_dsv41_vram_cap(free31, caps, 4); } catch (const std::out_of_range&) { oor = true; }
    check(oor, "cap rank out of range");
    std::puts("CAP_PARSE_PASS");
}

// DeepSeek41Graph::construct: usable = min(free, cap) - max(reserve, 512 MiB); four B70s with 31 GiB free each.
std::vector<uint64_t> budgets(const std::vector<uint32_t>& caps) {
    std::vector<uint64_t> u;
    for (int r = 0; r < int(caps.size()); ++r)
        u.push_back(ep::apply_dsv41_vram_cap(uint64_t{31} << 30, caps, r) - 512 * kMiB);
    return u;
}

uint64_t dense_bytes(const ep::Dsv41PlacementPlan& p, const ep::Dsv41PlanCosts& c, int r) {
    return p.modeled_bytes[size_t(r)] - uint64_t(p.target_experts(r)) * c.expert_bytes;
}

void test_placement() {
    const ep::Dsv41PlanCosts blueprint{};
    // Illustrative Stage-3-sized costs, not a measurement (measured_plan_costs reads them from the GGUF): BF16 dense
    // projections in blocks 14..26 raise the mean block, and the last card carries a Q8_0 head plus the DSpark
    // owner share.
    ep::Dsv41PlanCosts stage3;
    stage3.block_bytes = 520 * kMiB;
    stage3.embd_bytes = 700 * kMiB;
    stage3.head_bytes = 3300 * kMiB;
    stage3.expert_bytes = 640 * kMiB;
    const auto caps = ep::parse_dsv41_vram_cap_mib("32768,24576,16384,12288", 4);
    const auto u = budgets(caps);
    const auto pb = ep::Dsv41PlacementPlan::make_from_vram(u, ep::kDsparkTotalExperts, blueprint, true);
    const auto ps = ep::Dsv41PlacementPlan::make_from_vram(u, ep::kDsparkTotalExperts, stage3, true);
    for (const auto* p : {&pb, &ps}) {
        std::string err;
        check(p->validate(&err), "asymmetric plan valid: " + err);
        check(p->n_ranks == 4 && p->lm_head_owner == 3 && p->block_owner_of(39) == 3, "head pinned to the last rank");
        check(!p->matches_ep6(), "not the six-rank layout");
    }
    for (int r = 0; r < 4; ++r)
        check(dense_bytes(ps, stage3, r) <= u[size_t(r)], "dense share fits rank " + std::to_string(r));
    check(ps.target_experts(3) < ps.target_experts(0) && ps.dspark_experts(3) < ps.dspark_experts(0),
          "the 12288 MiB head rank holds fewer target / DSpark experts than the 32768 MiB rank");
    check(ps.target_experts(3) <= pb.target_experts(3), "a heavier head leaves the last rank no more experts");
    check(ps.n_blocks(3) <= pb.n_blocks(3), "a heavier head leaves the last rank no more blocks");
    for (int r = 0; r + 1 < 4; ++r)
        check(ps.target_experts(r) >= ps.target_experts(r + 1), "experts follow the budgets");
    // The graph warns (head on a card with > 2 GiB less usable VRAM than the largest) for this order only.
    const uint64_t hi = *std::max_element(u.begin(), u.end());
    check(hi - u.back() > (uint64_t{2} << 30), "warning condition for 32768,...,12288");
    std::printf("PLACE caps=32768,24576,16384,12288 blueprint: %s\n", pb.describe().c_str());
    std::printf("PLACE caps=32768,24576,16384,12288 stage3:    %s\n", ps.describe().c_str());

    // The large card listed last: the 32768 MiB rank holds the head (and DSpark owner share); the 12288 MiB
    // rank 0 takes the fewest experts and no warning applies.
    const auto u2 = budgets(ep::parse_dsv41_vram_cap_mib("12288,16384,24576,32768", 4));
    const auto pr = ep::Dsv41PlacementPlan::make_from_vram(u2, ep::kDsparkTotalExperts, stage3, true);
    check(pr.validate() && pr.lm_head_owner == 3 && u2[3] == *std::max_element(u2.begin(), u2.end()),
          "head on the 32768 MiB rank");
    for (int r = 0; r < 4; ++r) {
        check(dense_bytes(pr, stage3, r) <= u2[size_t(r)], "reversed dense share fits rank " + std::to_string(r));
        check(pr.target_experts(0) <= pr.target_experts(r), "the 12288 MiB rank holds the fewest experts");
    }
    check(*std::max_element(u2.begin(), u2.end()) - u2.back() <= (uint64_t{2} << 30), "no warning, large last");
    std::printf("PLACE caps=12288,16384,24576,32768 stage3:    %s\n", pr.describe().c_str());

    // A single cap value equalizes the budgets: make_from_vram falls back to make_uniform.
    const auto ue = budgets(ep::parse_dsv41_vram_cap_mib("12288", 4));
    const auto pe = ep::Dsv41PlacementPlan::make_from_vram(ue, ep::kDsparkTotalExperts, stage3, true);
    check(pe.validate() && pe.lm_head_owner == 3 && pe.target_experts(0) == 96 && pe.target_experts(3) == 96,
          "equal caps give the uniform split");
    std::puts("CAP_PLACE_PASS");
}

// ---------------------------------------------------------------------------------------------------------------------
// PLAN: unsorted hits -> expert-sorted MXFP4 launch arrays.
// ---------------------------------------------------------------------------------------------------------------------
void check_plan(const mxm::Mxfp4MoeSortedPlan& p, const std::vector<Hit>& hits, const std::string& tag) {
    const int n = int(hits.size());
    check(p.n_hits == n && int(p.perm.size()) == n && int(p.tok.size()) == n && int(p.wt.size()) == n, tag + " size");
    std::vector<char> seen(size_t(n), 0);
    for (int h = 0; h < n; ++h) {
        const int j = p.perm[size_t(h)];
        check(j >= 0 && j < n && !seen[size_t(j)], tag + " permutation");
        seen[size_t(j)] = 1;
        check(p.tok[size_t(h)] == hits[size_t(j)].token_idx && p.expert[size_t(h)] == hits[size_t(j)].local_expert &&
                  std::bit_cast<uint32_t>(p.wt[size_t(h)]) == std::bit_cast<uint32_t>(hits[size_t(j)].weight),
              tag + " fields follow perm");
        if (h)
            check(p.expert[size_t(h) - 1] < p.expert[size_t(h)] ||
                      (p.expert[size_t(h) - 1] == p.expert[size_t(h)] && p.perm[size_t(h) - 1] < p.perm[size_t(h)]),
                  tag + " sorted by (expert, hit index)");
    }
    int start = 0, tiles = 0;
    for (size_t g = 0; g < p.groups.size(); ++g) {
        const auto& gr = p.groups[g];
        check(gr.start == start && gr.count > 0 && gr.tile0 == tiles, tag + " group extents");
        for (int h = gr.start; h < gr.start + gr.count; ++h) check(p.expert[size_t(h)] == gr.expert, tag + " group");
        if (g) check(p.groups[g - 1].expert < gr.expert, tag + " one group per expert");
        start += gr.count;
        tiles += (gr.count + 7) / 8;
    }
    check(start == n && tiles == p.total_tiles, tag + " groups cover the hits");
}

void test_mxfp4_plan() {
    std::mt19937 rng(0x22b70u);
    mxm::Mxfp4MoeSortedPlan p, q;   // reused like the graph's per-rank plan
    size_t cases = 0;
    for (int it = 0; it < 300; ++it) {
        const int M = 1 + int(rng() % 64);
        const int n_local = it % 3 == 0 ? 1 + int(rng() % 8) : 1 + int(rng() % 384);
        const int n = 1 + int(rng() % uint32_t(M * 6));
        std::vector<Hit> hits(static_cast<size_t>(n));
        std::vector<int32_t> tok(static_cast<size_t>(n)), ex(static_cast<size_t>(n));
        std::vector<float> wt(static_cast<size_t>(n));
        for (int j = 0; j < n; ++j) {
            hits[size_t(j)] = {int(rng() % uint32_t(M)), j % 6, int(rng() % uint32_t(n_local)),
                               float(1 + rng() % 1000) / 1024.0f};
            tok[size_t(j)] = hits[size_t(j)].token_idx;
            ex[size_t(j)] = hits[size_t(j)].local_expert;
            wt[size_t(j)] = hits[size_t(j)].weight;
        }
        mxm::build_mxfp4_moe_sorted_plan_by(
            n, n_local, M, p, [&](int j) { return hits[size_t(j)].token_idx; },
            [&](int j) { return hits[size_t(j)].local_expert; }, [&](int j) { return hits[size_t(j)].weight; });
        check_plan(p, hits, "plan " + std::to_string(it));
        mxm::build_mxfp4_moe_sorted_plan(tok.data(), ex.data(), wt.data(), n, n_local, M, q);
        check(q.perm == p.perm && q.tok == p.tok && q.expert == p.expert && q.total_tiles == p.total_tiles,
              "array form equals the accessor form");
        const size_t cap = size_t(64) * 6;
        const auto l = mxm::Mxfp4MoeMetaLayout::for_hits(cap);
        check(l.groups == 0 && l.tok % 64 == 0 && l.expert % 64 == 0 && l.perm % 64 == 0 && l.wt % 64 == 0 &&
                  l.bytes % 64 == 0 && l.tok >= cap * sizeof(mxm::Mxfp4MoeGroup) && l.expert >= l.tok + cap * 4 &&
                  l.perm >= l.expert + cap * 4 && l.wt >= l.perm + cap * 4 && l.bytes >= l.wt + cap * 4,
              "metadata layout");
        std::vector<uint8_t> stage(l.bytes, 0xcd);
        const size_t nb = mxm::pack_mxfp4_moe_meta(p, cap, stage.data(), stage.size());
        check(nb == l.wt + size_t(n) * 4, "packed byte count");
        check(!std::memcmp(stage.data() + l.groups, p.groups.data(), p.groups.size() * sizeof(mxm::Mxfp4MoeGroup)) &&
                  !std::memcmp(stage.data() + l.tok, p.tok.data(), size_t(n) * 4) &&
                  !std::memcmp(stage.data() + l.expert, p.expert.data(), size_t(n) * 4) &&
                  !std::memcmp(stage.data() + l.perm, p.perm.data(), size_t(n) * 4) &&
                  !std::memcmp(stage.data() + l.wt, p.wt.data(), size_t(n) * 4),
              "packed metadata contents");
        check(rejects([&] { (void)mxm::pack_mxfp4_moe_meta(p, cap, stage.data(), l.bytes - 1); }), "stage too small");
        if (n > 1) check(rejects([&] { (void)mxm::pack_mxfp4_moe_meta(p, size_t(n) - 1, stage.data(), stage.size()); }),
                         "plan above capacity");
        ++cases;
    }
    for (int n : {3073, 4097, 6144}) {
        mxm::build_mxfp4_moe_sorted_plan_by(
            n, 64, 1024, p, [](int j) { return j / 6; }, [](int j) { return j % 64; }, [](int) { return 1.f; });
        check(p.n_hits == n && p.tok[p.count[size_t((n - 1) % 64)] - 1] == (n - 1) / 6, "wide last token");
        for (int j = 0; j < n; ++j)
            check(p.tok[j] == p.perm[j] / 6 && p.expert[j] == p.perm[j] % 64, "wide stable grouping");
    }
    // A fixed unsorted example: experts {5, 2, 7, 2, 0} -> perm {4, 1, 3, 0, 2}.
    const std::vector<Hit> fixed = {{0, 0, 5, 0.5f}, {0, 1, 2, 0.25f}, {1, 0, 7, 0.125f}, {1, 1, 2, 1.0f}, {2, 0, 0, 2.0f}};
    mxm::build_mxfp4_moe_sorted_plan_by(
        5, 8, 3, p, [&](int j) { return fixed[size_t(j)].token_idx; },
        [&](int j) { return fixed[size_t(j)].local_expert; }, [&](int j) { return fixed[size_t(j)].weight; });
    check(p.perm == std::vector<int32_t>{4, 1, 3, 0, 2} && p.groups.size() == 4 && p.total_tiles == 4, "fixed perm");
    const auto bad = [&](int n, int n_local, int M, int t, int e, float w) {
        return rejects([&] {
            mxm::build_mxfp4_moe_sorted_plan_by(
                n, n_local, M, p, [&](int) { return t; }, [&](int) { return e; }, [&](int) { return w; });
        });
    };
    check(bad(0, 8, 1, 0, 0, 1.0f) && bad(1, 8, 0, 0, 0, 1.0f) && bad(1, 8, 1025, 0, 0, 1.0f) &&
              bad(32769, 8, 1024, 0, 0, 1.0f) && bad(1, 8, 1024, 1024, 0, 1.0f) &&
              bad(65, 8, 1, 0, 0, 1.0f) && bad(1, 0, 1, 0, 0, 1.0f) && bad(1, 4097, 1, 0, 0, 1.0f) &&
              bad(1, 8, 1, 0, -1, 1.0f) && bad(1, 8, 1, 0, 8, 1.0f) && bad(1, 8, 1, 1, 0, 1.0f) &&
              bad(1, 8, 1, -1, 0, 1.0f) && bad(1, 8, 1, 0, 0, NAN) && bad(1, 8, 1, 0, 0, INFINITY),
          "plan rejects bad hits");
    check(rejects([&] { mxm::build_mxfp4_moe_sorted_plan(nullptr, nullptr, nullptr, 1, 8, 1, p); }), "null arrays");
    std::printf("PLAN_PASS random_cases=%zu\n", cases);
}

// ---------------------------------------------------------------------------------------------------------------------
// ROUTE: model of run_local_experts_bank_mode (independent hits; fused_routed_hits, fuse_k23_hits,
// balanced_fused_hits, B70_DSV41_BALANCED_MOE_DPAS at their defaults).
// ---------------------------------------------------------------------------------------------------------------------
// == dsv41_hits_iquant_supported (deepseek41_moe_hits.hpp)
constexpr bool hits_type(uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S ||
           t == GGML_IQ3_XXS || t == GGML_Q2_K || t == GGML_Q3_K;
}
// == dsv41_moe_dpas::is_dsv41_dpas_type (xe2_dsv41_iquant_moe_dpas.hpp)
constexpr bool dpas_type(uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S ||
           t == GGML_IQ3_XXS || t == GGML_IQ3_S;
}
// == expert_type_ok (deepseek41_graph.hpp)
constexpr bool expert_type(uint32_t t) { return hits_type(t) || t == GGML_IQ3_S || t == GGML_MXFP4; }

enum class Gu { FusedHits, PerHitGemm, Dpas, Mxfp4 };
enum class Dn { FusedHitsScale, PerHitGemm, Dpas, Mxfp4, FallbackFusedScale, FallbackGemm };
struct Route {
    Gu gu;
    Dn dn;
    bool scale;   // one scale pass after the down (needs_scale)
};
const char* name(Gu g) {
    switch (g) {
    case Gu::FusedHits: return "fused-hits";
    case Gu::PerHitGemm: return "per-hit-gemv";
    case Gu::Dpas: return "xmx-dpas";
    default: return "mxfp4-grouped";
    }
}
const char* name(Dn d) {
    switch (d) {
    case Dn::FusedHitsScale: return "fused-hits+scale";
    case Dn::PerHitGemm: return "per-hit-gemv,scale-pass";
    case Dn::Dpas: return "xmx-dpas+scale";
    case Dn::Mxfp4: return "mxfp4-grouped+scale";
    case Dn::FallbackFusedScale: return "fp32-act,fused-hits+scale";
    default: return "fp32-act,per-hit-gemv,scale-pass";
    }
}

Route route_of(uint32_t g, uint32_t u, uint32_t d, bool balanced) {
    if (!expert_type(g) || !expert_type(u) || !expert_type(d)) throw std::invalid_argument("unsupported expert type");
    const bool mx_down = d == GGML_MXFP4, mx_gu = g == GGML_MXFP4;
    if ((mx_gu || u == GGML_MXFP4) && !(mx_gu && u == GGML_MXFP4 && mx_down))
        throw std::invalid_argument("MXFP4 gate/up mixed with another format");
    if (mx_gu) return {Gu::Mxfp4, Dn::Mxfp4, false};
    const bool fuse = g == u && hits_type(g);
    const bool fuse_down = fuse && hits_type(d);
    if (balanced && dpas_type(g)) {
        if (u != g) throw std::invalid_argument("XMX bank with gate != up");
        if (dpas_type(d)) return {Gu::Dpas, Dn::Dpas, false};
        if (mx_down) return {Gu::Dpas, Dn::Mxfp4, false};
        return hits_type(d) ? Route{Gu::Dpas, Dn::FallbackFusedScale, false} : Route{Gu::Dpas, Dn::FallbackGemm, true};
    }
    if (balanced && (dpas_type(u) || dpas_type(d))) throw std::invalid_argument("XMX layout without a DPAS gate");
    if (fuse) return {Gu::FusedHits, mx_down ? Dn::Mxfp4 : fuse_down ? Dn::FusedHitsScale : Dn::PerHitGemm,
                      !mx_down && !fuse_down};
    return {Gu::PerHitGemm, mx_down ? Dn::Mxfp4 : Dn::PerHitGemm, !mx_down};
}

struct Combo {
    uint32_t g, u, d;
    const char* tag;
};
constexpr Combo kCombos[] = {
    {GGML_Q3_K, GGML_Q3_K, GGML_Q3_K, "Q3_K/Q3_K/Q3_K"},
    {GGML_IQ3_XXS, GGML_IQ3_XXS, GGML_IQ3_S, "IQ3_XXS/IQ3_XXS/IQ3_S"},
    {GGML_IQ3_XXS, GGML_IQ3_XXS, GGML_MXFP4, "IQ3_XXS/IQ3_XXS/MXFP4"},
    {GGML_IQ3_S, GGML_IQ3_S, GGML_Q3_K, "IQ3_S/IQ3_S/Q3_K"},
    {GGML_IQ2_S, GGML_IQ2_S, GGML_MXFP4, "IQ2_S/IQ2_S/MXFP4"},
    {GGML_MXFP4, GGML_MXFP4, GGML_MXFP4, "MXFP4/MXFP4/MXFP4"},
};

void test_routes() {
    static_assert(GGML_Q3_K == 11 && GGML_IQ3_XXS == 18 && GGML_IQ3_S == 21 && GGML_IQ2_S == 22 &&
                  GGML_BF16 == 30 && GGML_MXFP4 == 39);
    const Route want[6][2] = {
        {{Gu::FusedHits, Dn::FusedHitsScale, false}, {Gu::FusedHits, Dn::FusedHitsScale, false}},
        {{Gu::FusedHits, Dn::PerHitGemm, true}, {Gu::Dpas, Dn::Dpas, false}},
        {{Gu::FusedHits, Dn::Mxfp4, false}, {Gu::Dpas, Dn::Mxfp4, false}},
        {{Gu::PerHitGemm, Dn::PerHitGemm, true}, {Gu::Dpas, Dn::FallbackFusedScale, false}},
        {{Gu::FusedHits, Dn::Mxfp4, false}, {Gu::Dpas, Dn::Mxfp4, false}},
        {{Gu::Mxfp4, Dn::Mxfp4, false}, {Gu::Mxfp4, Dn::Mxfp4, false}},
    };
    for (int c = 0; c < 6; ++c)
        for (int b = 0; b < 2; ++b) {
            const auto& k = kCombos[c];
            const Route r = route_of(k.g, k.u, k.d, b != 0);
            check(r.gu == want[c][b].gu && r.dn == want[c][b].dn && r.scale == want[c][b].scale,
                  std::string("route ") + k.tag + (b ? " Balanced" : " Lossless"));
            std::printf("ROUTE %-22s %-8s gate/up=%s down=%s\n", k.tag, b ? "Balanced" : "Lossless", name(r.gu),
                        name(r.dn));
        }
    for (bool b : {false, true}) {
        check(rejects([&] { (void)route_of(GGML_MXFP4, GGML_MXFP4, GGML_Q3_K, b); }), "MXFP4 gate/up, Q3_K down");
        check(rejects([&] { (void)route_of(GGML_IQ3_XXS, GGML_MXFP4, GGML_MXFP4, b); }), "mixed gate/up");
        check(rejects([&] { (void)route_of(GGML_MXFP4, GGML_IQ3_XXS, GGML_MXFP4, b); }), "mixed gate/up 2");
        check(rejects([&] { (void)route_of(GGML_BF16, GGML_BF16, GGML_BF16, b); }), "BF16 experts unsupported");
    }
    std::puts("ROUTE_PASS combos=6 modes=2");
}

#if defined(W22W_SYNTAX_LIGHT) && !defined(TEST_GPU_MODE)
// icpx -fsyntax-only probe (--check): instantiates the Wave-22W MXFP4 entry points the graph calls, device code
// included, without the GPU gate's heavy headers.
[[maybe_unused]] void syntax_probe(sycl::queue& q, mxm::Mxfp4MoeSortedPlan& p, uint8_t* meta, uint8_t* stage,
                                   const uint8_t* w, const float* x, float* act, float* out) {
    const auto d = mxm::upload_mxfp4_moe_plan(q, p, 384, meta, size_t{1} << 20, stage, size_t{1} << 20);
    for (bool dpas : {false, true})
        for (bool gu : {false, true})
            mxm::run_mxfp4_moe_bank(q, dpas, gu, w, 1, w, 1, w, 1, x, act, out, d, 8, 2304, 5120, 4, 10.0f);
}
#endif

// =====================================================================================================================
// GPU
// =====================================================================================================================
#ifdef TEST_GPU_MODE
static_assert([] {
    for (uint32_t t = 0; t < 64; ++t)
        if (hits_type(t) != b70::dsv41_hits_iquant_supported(t) || dpas_type(t) != dsv41_moe_dpas::is_dsv41_dpas_type(t))
            return false;
    return true;
}(), "the route model's format predicates drifted from the production ones");

namespace dp = b70::dsv41_moe_dpas;
namespace mx = b70::dsv41_mxfp4;
using b70::dsv41_graph_detail::ScaleWeights32;
using b70::dsv41_graph_detail::launch_dsv41_scale_rows_f32;

#ifdef B70_DSV41_WIDE_TEST
constexpr int MAXM = 1024;
#else
constexpr int MAXM = 64;
#endif
constexpr int E = 5120, FF = 2304, NL = 8, CAP = MAXM * 6;
constexpr float kClamp = 10.0f;   // Block::clamp_exp default
constexpr int kMs[] = {1, 4, 6, 16, 64};

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return uint32_t(g_rng >> 16);
}

template<class T>
struct DevBuf {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    DevBuf(sycl::queue& queue, size_t count) : q(&queue), p(sycl::malloc_device<T>(count, queue)), n(count) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : q(o.q), p(o.p), n(o.n) { o.p = nullptr; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        std::swap(q, o.q);
        std::swap(p, o.p);
        std::swap(n, o.n);
        return *this;
    }
    ~DevBuf() {
        if (p) {
            q->wait();
            sycl::free(p, *q);
        }
    }
};

size_t row_bytes(uint32_t t, int K) {
    return t == GGML_MXFP4 ? mx::row_bytes(K) : dsv41_hits_detail::hits_row_bytes(t, K);
}

// One routed matrix of NL experts. raw: the GGUF layout (Lossless); xmx: a copy repacked in place for the XMX
// DPAS kernels (Balanced), only for DPAS formats.
struct Bank {
    uint32_t t = 0;
    int N = 0, K = 0;
    size_t stride = 0;
    std::vector<uint8_t> host;
    DevBuf<uint8_t> raw, xmx;
    Bank(sycl::queue& q, uint32_t type, int n, int k) : t(type), N(n), K(k), stride(size_t(n) * row_bytes(type, k)) {
        host.resize(size_t(NL) * stride);
        for (auto& b : host) b = uint8_t(rnd());
        if (t == GGML_MXFP4) {
            for (size_t off = 0; off < host.size(); off += 17) host[off] = uint8_t(119 + rnd() % 7);
        } else {
            const size_t block = t == GGML_Q3_K ? 110 : iquant_detail::block_bytes(t);
            const size_t d_off = t == GGML_Q3_K ? 108 : 0;
            if (!block || stride % block) throw std::logic_error("bank block size");
            for (size_t off = 0; off < host.size(); off += block) {
                const uint16_t d = uint16_t(0x1800 + (rnd() & 0x7ff));
                host[off + d_off] = uint8_t(d);
                host[off + d_off + 1] = uint8_t(d >> 8);
            }
        }
        raw = DevBuf<uint8_t>(q, host.size());
        q.memcpy(raw.p, host.data(), host.size()).wait_and_throw();
        if (dpas_type(t)) {
            xmx = DevBuf<uint8_t>(q, host.size());
            q.memcpy(xmx.p, host.data(), host.size()).wait_and_throw();
            check(dp::repack_dsv41_moe_to_xmx_gpu_inplace(q, t, xmx.p, NL, N, K), "XMX repack");
            q.wait_and_throw();
        }
    }
    const uint8_t* ptr(bool balanced) const { return balanced && xmx.p ? xmx.p : raw.p; }
};

struct Gpu {
    DeviceContext& dev;
    sycl::queue& q;
    DevBuf<float> x, act, out, one_out, g1, u1, a1, wdev;
    DevBuf<uint8_t> meta;
    size_t meta_bytes = 0;
    PageAlignedBuffer<uint8_t> mstage, dstage;
    mxm::Mxfp4MoeSortedPlan plan;
    dp::Dsv41MoeDpasWorkspace ws;
    std::vector<float> xh;
    explicit Gpu(DeviceContext& d)
        : dev(d), q(d.q), x(q, size_t(MAXM) * E), act(q, size_t(CAP) * FF), out(q, size_t(CAP) * E),
          one_out(q, size_t(E)), g1(q, FF), u1(q, FF), a1(q, FF), wdev(q, CAP) {
        meta_bytes = mxm::Mxfp4MoeMetaLayout::for_hits(CAP).bytes;
        meta = DevBuf<uint8_t>(q, meta_bytes);
        mstage.resize(meta_bytes);
        ws.allocate(&dev, MAXM, CAP, E, FF);
        xh.resize(size_t(MAXM) * E);
        for (float& v : xh) v = float(int(rnd() % 2001) - 1000) / 1000.0f;
        q.memcpy(x.p, xh.data(), xh.size() * sizeof(float)).wait_and_throw();
    }
};

void launch_gemv1(sycl::queue& q, uint32_t t, const uint8_t* w, const float* xin, float* y, int N, int K) {
    launch_gemm(q, t, w, xin, y, N, K, 1, nullptr, false, false, false, false);
}

// The modeled run_local_experts_bank_mode: hits[j] (token, local expert, weight) -> out row j = weight * expert(x).
void run_bank(Gpu& c, const Bank& g, const Bank& u, const Bank& d, bool balanced, const Hit* hits, int n, int M,
              const float* x, float* out) {
    const Route r = route_of(g.t, u.t, d.t, balanced);
    auto& q = c.q;
    if (n < 1 || n > M * 6 || M > MAXM) throw std::logic_error("hit count");
    ScaleWeights32 small{};
    std::vector<float> w(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        w[size_t(j)] = hits[j].weight;
        if (j < 32) small.w[j] = hits[j].weight;
    }
    const float* wdev = nullptr;
    if (r.scale && n > 32) {
        q.wait_and_throw();
        q.memcpy(c.wdev.p, w.data(), size_t(n) * sizeof(float));
        q.wait_and_throw();
        wdev = c.wdev.p;
    }
    const auto mxfp4 = [&](bool gate_up, bool dpas) {   // == DeepSeek41Graph::run_mxfp4_experts
        mxm::build_mxfp4_moe_sorted_plan_by(
            n, NL, M, c.plan, [&](int j) { return hits[j].token_idx; }, [&](int j) { return hits[j].local_expert; },
            [&](int j) { return hits[j].weight; });
        const auto dplan =
            mxm::upload_mxfp4_moe_plan(q, c.plan, CAP, c.meta.p, c.meta_bytes, c.mstage.data(), c.mstage.count);
        mxm::run_mxfp4_moe_bank(q, dpas, gate_up, g.raw.p, g.stride, u.raw.p, u.stride, d.raw.p, d.stride, x,
                                c.act.p, out, dplan, NL, FF, E, M, kClamp);
    };
    const auto pack_of = [&](int base, int slice) {
        Dsv41HitPack36 p{};
        for (int j = 0; j < slice; ++j) {
            p.token_idx[j] = uint16_t(hits[base + j].token_idx);
            p.local_expert[j] = uint16_t(hits[base + j].local_expert);
            p.weight[j] = hits[base + j].weight;
        }
        return p;
    };
    const auto per_hit_down = [&](const float* act_rows, int base, int slice) {
        for (int j = 0; j < slice; ++j)
            launch_gemv1(q, d.t, d.raw.p + size_t(hits[base + j].local_expert) * d.stride, act_rows + size_t(j) * FF,
                         out + size_t(base + j) * E, E, FF);
    };
    switch (r.gu) {
    case Gu::Mxfp4:
        mxfp4(true, balanced);
        return;
    case Gu::Dpas: {
        const bool use_slm_a = M >= 16;   // moe_dpas_slm_a_ (default on) && M >= 16
        const bool m16_ok = dp::supports_m16(g.t, d.t, use_slm_a, c.ws.m16_all);
        const bool iq1_rc4 = use_slm_a && dp::is_iq1(g.t) && dp::is_iq1(d.t);
        const bool use_rc4 = iq1_rc4 || (c.ws.m16_all && m16_ok);   // moe_m16_rc4_ (on) : moe_dpas_rc4_ (off)
        const bool done = dp::launch_dsv41_routed_moe_dpas(q, g.t, g.ptr(true), u.ptr(true), d.t, d.ptr(true), x, out,
                                                           c.act.p, hits, n, M, NL, FF, E, kClamp, c.ws, c.dstage,
                                                           nullptr, use_slm_a, use_rc4, nullptr);
        check(done == (r.dn == Dn::Dpas), "XMX down contract");
        if (r.dn == Dn::Dpas) return;
        if (r.dn == Dn::Mxfp4) {
            mxfp4(false, true);
            return;
        }
        for (int base = 0; base < n; base += kDsv41HitPackMax) {
            const int slice = std::min(n - base, kDsv41HitPackMax);
            const float* a = c.act.p + size_t(base) * FF;
            if (r.dn == Dn::FallbackFusedScale)
                launch_dsv41_routed_hits_down_scale(q, d.t, d.raw.p, d.stride, a, out + size_t(base) * E,
                                                    pack_of(base, slice), slice, NL, E, FF, true, true);
            else
                per_hit_down(a, base, slice);
        }
        if (r.scale) launch_dsv41_scale_rows_f32(q, out, n, small, wdev);
        return;
    }
    case Gu::FusedHits:
        for (int base = 0; base < n; base += kDsv41HitPackMax) {
            const int slice = std::min(n - base, kDsv41HitPackMax);
            const auto pack = pack_of(base, slice);
            float* a = r.dn == Dn::Mxfp4 ? c.act.p + size_t(base) * FF : c.act.p;
            launch_dsv41_routed_hits_gate_up_clamp(q, g.t, g.raw.p, g.stride, u.raw.p, u.stride, x, a, pack, slice, M,
                                                   NL, FF, E, kClamp, true, true);
            if (r.dn == Dn::Mxfp4) continue;
            if (r.dn == Dn::FusedHitsScale)
                launch_dsv41_routed_hits_down_scale(q, d.t, d.raw.p, d.stride, a, out + size_t(base) * E, pack, slice,
                                                    NL, E, FF, true, true);
            else
                per_hit_down(a, base, slice);
        }
        if (r.dn == Dn::Mxfp4) {
            mxfp4(false, false);
            return;
        }
        if (r.scale) launch_dsv41_scale_rows_f32(q, out, n, small, wdev);
        return;
    case Gu::PerHitGemm:
        for (int j = 0; j < n; ++j) {
            const size_t le = size_t(hits[j].local_expert);
            const float* xt = x + size_t(hits[j].token_idx) * E;
            launch_gemv1(q, g.t, g.raw.p + le * g.stride, xt, c.g1.p, FF, E);
            launch_gemv1(q, u.t, u.raw.p + le * u.stride, xt, c.u1.p, FF, E);
            if (r.dn == Dn::Mxfp4) {
                dsv41::launch_dsv41_swiglu_clamp(q, c.g1.p, c.u1.p, c.act.p + size_t(j) * FF, FF, kClamp);
                continue;
            }
            dsv41::launch_dsv41_swiglu_clamp(q, c.g1.p, c.u1.p, c.a1.p, FF, kClamp);
            launch_gemv1(q, d.t, d.raw.p + le * d.stride, c.a1.p, out + size_t(j) * E, E, FF);
        }
        if (r.dn == Dn::Mxfp4) {
            mxfp4(false, false);
            return;
        }
        launch_dsv41_scale_rows_f32(q, out, n, small, wdev);
        return;
    }
}

// Token-major unsorted hits like the EP route partition: M = 1 -> all six routes of token 0; otherwise three
// routes per token. A token's routes depend on the token only, so a hit recurs across the M values.
std::vector<Hit> make_hits(int M) {
    std::vector<Hit> h;
    const int per = M == 1 ? 6 : 3;
    for (int t = 0; t < M; ++t) {
        const int start = (t * 5 + 3) % NL, step = (t % 2) ? 3 : 5;
        for (int k = 0; k < per; ++k)
            h.push_back({t, k, (start + k * step) % NL, 0.05f + 0.0125f * float((t * 7 + k * 3) % 9)});
    }
    return h;
}

template<class T>
std::vector<T> read(sycl::queue& q, const T* p, size_t n) {
    std::vector<T> v(n);
    q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
    return v;
}

size_t first_diff(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return i;
    return n;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double aa = 0, bb = 0, ab = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
        ab += double(a[i]) * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

template<class F>
void parallel_for_hits(int n, F&& f) {
    const int workers = std::max(1, std::min(8, int(std::thread::hardware_concurrency()) / 2));
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errs(static_cast<size_t>(workers));
    for (int w = 0; w < workers; ++w)
        pool.emplace_back([&, w] {
            try {
                for (int j = w; j < n; j += workers) f(j);
            } catch (...) {
                errs[size_t(w)] = std::current_exception();
            }
        });
    for (auto& t : pool) t.join();
    for (auto& e : errs)
        if (e) std::rethrow_exception(e);
}

int g_exact = 0;

// Lossless MXFP4 parts against the scalar GGML-order CPU reference. Hits checked: all for M <= 16, every 4th at 64.
// Gate / up: the CPU dot products (matmul_mxfp4_cpu) through the graph's own SwiGLU kernel
// (dsv41::launch_dsv41_swiglu_clamp, device sycl::exp; the host exp differs in the last bits) must give the kernel's
// act rows bit for bit. Down: the CPU product of the kernel's act rows, times the hit weight, bit for bit.
void check_mxfp4_cpu(Gpu& c, const Bank& g, const Bank& u, const Bank& d, const std::vector<Hit>& hits, int M,
                     const std::vector<float>& out) {
    const int n = int(hits.size());
    const bool gate_up = g.t == GGML_MXFP4;
    const auto act = read(c.q, c.act.p, size_t(n) * FF);
    std::vector<int> row_of(static_cast<size_t>(n));   // act row of hit j
    for (int h = 0; h < n; ++h) row_of[size_t(gate_up ? c.plan.perm[size_t(h)] : h)] = h;   // sorted rows: perm
    if (gate_up) check(c.plan.n_hits == n, "plan of this run");
    const int stride = M >= 64 ? 4 : 1;
    std::vector<int> js;
    for (int j = 0; j < n; j += stride) js.push_back(j);
    const size_t nc = js.size();
    if (gate_up) {
        std::vector<float> gv(nc * FF), uv(nc * FF);
        parallel_for_hits(int(nc), [&](int i) {
            const Hit& hit = hits[size_t(js[size_t(i)])];
            const float* xt = c.xh.data() + size_t(hit.token_idx) * E;
            mx::matmul_mxfp4_cpu(g.host.data() + size_t(hit.local_expert) * g.stride, xt, gv.data() + size_t(i) * FF,
                                 FF, E, 1);
            mx::matmul_mxfp4_cpu(u.host.data() + size_t(hit.local_expert) * u.stride, xt, uv.data() + size_t(i) * FF,
                                 FF, E, 1);
        });
        DevBuf<float> dg(c.q, nc * FF), du(c.q, nc * FF), da(c.q, nc * FF);
        c.q.memcpy(dg.p, gv.data(), nc * FF * sizeof(float)).wait_and_throw();
        c.q.memcpy(du.p, uv.data(), nc * FF * sizeof(float)).wait_and_throw();
        dsv41::launch_dsv41_swiglu_clamp(c.q, dg.p, du.p, da.p, nc * FF, kClamp);
        const auto ref = read(c.q, da.p, nc * FF);
        for (size_t i = 0; i < nc; ++i) {
            const float* a = act.data() + size_t(row_of[size_t(js[i])]) * FF;
            const size_t k = first_diff(ref.data() + i * FF, a, FF);
            if (k != size_t(FF)) {
                std::fprintf(stderr, "MXFP4 gate/up hit %d col %zu cpu+swiglu=%a gpu=%a\n", js[i], k, ref[i * FF + k],
                             a[k]);
                throw std::runtime_error("MXFP4 gate/up row differs from the CPU dot products + SwiGLU kernel");
            }
        }
    }
    parallel_for_hits(int(nc), [&](int i) {
        const int j = js[size_t(i)];
        const Hit& hit = hits[size_t(j)];
        const float* a = act.data() + size_t(row_of[size_t(j)]) * FF;
        std::vector<float> y(E);
        mx::matmul_mxfp4_cpu(d.host.data() + size_t(hit.local_expert) * d.stride, a, y.data(), E, FF, 1);
        for (float& v : y) v = v * hit.weight;
        const size_t k = first_diff(y.data(), out.data() + size_t(j) * E, E);
        if (k != size_t(E)) {
            std::fprintf(stderr, "MXFP4 down hit %d col %zu cpu=%a gpu=%a\n", j, k, y[k], out[size_t(j) * E + k]);
            throw std::runtime_error("MXFP4 down row differs from the CPU");
        }
    });
    g_exact += int(nc);
}

[[maybe_unused]] void gpu_moe(DeviceContext& dev) {
    Gpu c(dev);
    auto& q = c.q;
    const std::vector<Hit> all_hits[5] = {make_hits(1), make_hits(4), make_hits(6), make_hits(16), make_hits(64)};
    // The unsorted hits must exercise the maps: perm is not the identity.
    for (int mi = 1; mi < 5; ++mi) {
        const auto& h = all_hits[mi];
        mxm::build_mxfp4_moe_sorted_plan_by(
            int(h.size()), NL, kMs[mi], c.plan, [&](int j) { return h[size_t(j)].token_idx; },
            [&](int j) { return h[size_t(j)].local_expert; }, [&](int j) { return h[size_t(j)].weight; });
        bool identity = true;
        for (int k = 0; k < int(h.size()); ++k) identity &= c.plan.perm[size_t(k)] == k;
        check(!identity, "unsorted hits");
    }
    for (const Combo& k : kCombos) {
        const Bank g(q, k.g, FF, E), u(q, k.u, FF, E), d(q, k.d, E, FF);
        std::vector<float> lossless_out[5];
        for (bool balanced : {false, true}) {
            const char* mode = balanced ? "Balanced" : "Lossless";
            std::map<std::tuple<int, int, uint32_t>, std::vector<float>> singles;
            const auto single = [&](const Hit& h) -> const std::vector<float>& {
                const auto key = std::make_tuple(h.token_idx, h.local_expert, std::bit_cast<uint32_t>(h.weight));
                auto it = singles.find(key);
                if (it != singles.end()) return it->second;
                const Hit one{0, 0, h.local_expert, h.weight};
                q.memset(c.one_out.p, 0xff, size_t(E) * sizeof(float));
                run_bank(c, g, u, d, balanced, &one, 1, 1, c.x.p + size_t(h.token_idx) * E, c.one_out.p);
                return singles.emplace(key, read(q, c.one_out.p, E)).first->second;
            };
            for (int mi = 0; mi < 5; ++mi) {
                const int M = kMs[mi];
                const auto& hits = all_hits[mi];
                const int n = int(hits.size());
                q.memset(c.out.p, 0xff, size_t(CAP) * E * sizeof(float));
                q.memset(c.act.p, 0xff, size_t(CAP) * FF * sizeof(float));
                run_bank(c, g, u, d, balanced, hits.data(), n, M, c.x.p, c.out.p);
                const auto out = read(q, c.out.p, size_t(n) * E);
                if (!balanced && k.d == GGML_MXFP4) check_mxfp4_cpu(c, g, u, d, hits, M, out);
                for (int j = 0; j < n; ++j) {
                    const auto& s = single(hits[size_t(j)]);
                    const size_t col = first_diff(s.data(), out.data() + size_t(j) * E, E);
                    if (col != E) {
                        std::fprintf(stderr, "%s %s M=%d hit %d (token %d expert %d) col %zu M=1 %a batch %a\n", k.tag,
                                     mode, M, j, hits[size_t(j)].token_idx, hits[size_t(j)].local_expert, col, s[col],
                                     out[size_t(j) * E + col]);
                        throw std::runtime_error("routed MoE row differs from its M = 1 run");
                    }
                    bool finite = true;
                    for (size_t i = 0; i < size_t(E); i += 61) finite &= std::isfinite(s[i]);
                    check(finite, "finite output");
                }
                g_exact += n;
                if (!balanced) {
                    lossless_out[mi] = out;
                    std::printf("MOE %-22s Lossless M=%-2d hits=%-3d rows_vs_M1 memcmp=0%s\n", k.tag, M, n,
                                k.d == GGML_MXFP4 ? " mxfp4_vs_cpu memcmp=0" : "");
                } else {
                    const double cs = cosine(out, lossless_out[mi]);
                    check(cs >= 0.999, std::string(k.tag) + " Balanced cosine vs Lossless");
                    std::printf("MOE %-22s Balanced M=%-2d hits=%-3d rows_vs_M1 memcmp=0 cosine_vs_lossless=%.8f\n",
                                k.tag, M, n, cs);
                }
            }
        }
        q.wait_and_throw();
    }
    // Launcher guards of the map arguments.
    {
        const Bank g(q, GGML_MXFP4, FF, E), u(q, GGML_MXFP4, FF, E);
        const auto& h = all_hits[1];
        mxm::build_mxfp4_moe_sorted_plan_by(
            int(h.size()), NL, 4, c.plan, [&](int j) { return h[size_t(j)].token_idx; },
            [&](int j) { return h[size_t(j)].local_expert; }, [&](int j) { return h[size_t(j)].weight; });
        const auto dpl = mxm::upload_mxfp4_moe_plan(q, c.plan, CAP, c.meta.p, c.meta_bytes, c.mstage.data(),
                                                    c.mstage.count);
        check(rejects([&] {
                  mxm::launch_mxfp4_moe_gate_up_lossless(q, g.raw.p, g.stride, u.raw.p, u.stride, c.x.p, c.act.p,
                                                         dpl.tok, dpl.expert, dpl.wt, dpl.n_hits, dpl.groups,
                                                         dpl.n_groups, dpl.total_tiles, NL, FF, E, 4, kClamp, dpl.perm,
                                                         nullptr);
              }),
              "gate/up rejects an act_row_map");
        check(rejects([&] {
                  (void)mxm::upload_mxfp4_moe_plan(q, c.plan, CAP, c.meta.p, c.meta_bytes - 1, c.mstage.data(),
                                                   c.mstage.count);
              }),
              "metadata buffer below capacity");
        check(rejects([&] {
                  (void)mxm::upload_mxfp4_moe_plan(q, c.plan, 4, c.meta.p, c.meta_bytes, c.mstage.data(),
                                                   c.mstage.count);
              }),
              "plan above capacity");
        q.wait_and_throw();
    }
    std::printf("MOE_PASS combos=6 modes=2 M=1,4,6,16,64 exact_rows=%d\n", g_exact);
}

// ---------------------------------------------------------------------------------------------------------------------
// BF16: the W22W-BF16-DENSE region.
// ---------------------------------------------------------------------------------------------------------------------
uint16_t f32_to_bf16(float f) {
    const uint32_t b = std::bit_cast<uint32_t>(f);
    return uint16_t((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
float bf16_to_f32(uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); }

[[maybe_unused]] void gpu_bf16(DeviceContext& dev) {
    namespace rg = b70::w22w_bf16_region;
    auto& q = dev.q;
    check(rg::bf16_dense_xmx_enabled(), "B70_DSV41_BF16_DENSE_XMX defaults on");
    check(!verify_mode_on(), "test starts outside VerifyScope");
    struct Shape {
        int N, K;
        const char* tag;
    };
    const Shape shapes[] = {{1280, 5120, "attn_q_a"},
                            {32768, 1280, "attn_q_b"},
                            {512, 5120, "attn_kv"},
                            {1024, 4096, "attn_output_a group"},
                            {5120, 8192, "attn_output_b"}};
    const int Ms[] = {1, 4, 6, 9, 16, 64};
    double worst_ratio = 0, min_xmx_cos = 1;
    for (const Shape& s : shapes) {
        std::vector<uint16_t> wh(size_t(s.N) * s.K);
        for (auto& v : wh) v = f32_to_bf16(float(int(rnd() % 20001) - 10000) / 200000.0f);
        std::vector<float> xh(size_t(MAXM) * s.K);
        for (auto& v : xh) v = float(int(rnd() % 2001) - 1000) / 1000.0f;
        DevBuf<uint16_t> w(q, wh.size());
        DevBuf<float> x(q, xh.size()), y(q, size_t(MAXM) * s.N), y1(q, size_t(MAXM) * s.N);
        q.memcpy(w.p, wh.data(), wh.size() * 2);
        q.memcpy(x.p, xh.data(), xh.size() * 4);
        q.wait_and_throw();
        check((reinterpret_cast<uintptr_t>(w.p) & 63) == 0 && s.K % 16 == 0, "sync_dense_xmx_layout BF16 contract");
        const auto* wb = reinterpret_cast<const uint8_t*>(w.p);
        const auto run = [&](int M, float* dst, bool xmx) { rg::project_dense_bf16(q, GGML_BF16, wb, s.N, s.K, x.p, dst, M, xmx); };
        // The M = 1 path: one row at a time, as sequential decode.
        q.memset(y1.p, 0xff, size_t(MAXM) * s.N * 4);
        for (int r = 0; r < MAXM; ++r)
            rg::project_dense_bf16(q, GGML_BF16, wb, s.N, s.K, x.p + size_t(r) * s.K, y1.p + size_t(r) * s.N, 1, false);
        const auto ref1 = read(q, y1.p, size_t(MAXM) * s.N);
        // Double CPU reference on three rows: |y - ref| <= 2e-5 * sum_k |w_k x_k| (FP32 accumulation bound).
        for (int r : {0, 17, 63}) {
            for (int n = 0; n < s.N; ++n) {
                double acc = 0, mag = 0;
                const uint16_t* wr = wh.data() + size_t(n) * s.K;
                const float* xr = xh.data() + size_t(r) * s.K;
                for (int kk = 0; kk < s.K; ++kk) {
                    const double p = double(bf16_to_f32(wr[kk])) * double(xr[kk]);
                    acc += p;
                    mag += std::fabs(p);
                }
                const double err = std::fabs(double(ref1[size_t(r) * s.N + n]) - acc);
                const double ratio = mag > 0 ? err / mag : err;
                worst_ratio = std::max(worst_ratio, ratio);
                if (!(ratio <= 2e-5)) {
                    std::fprintf(stderr, "%s row %d col %d gpu=%.9g ref=%.9g mag=%.9g\n", s.tag, r, n,
                                 ref1[size_t(r) * s.N + n], acc, mag);
                    throw std::runtime_error("BF16 dense differs from the double reference");
                }
            }
        }
        for (int M : Ms) {
            const size_t elems = size_t(M) * s.N;
            const auto same = [&](const char* what) {
                const auto got = read(q, y.p, elems);
                const size_t k = first_diff(ref1.data(), got.data(), elems);
                if (k != elems) {
                    std::fprintf(stderr, "%s %s M=%d elem %zu M=1 %a got %a\n", s.tag, what, M, k, ref1[k], got[k]);
                    throw std::runtime_error("BF16 dense row differs from the M = 1 path");
                }
                ++g_exact;
            };
            {   // Lossless (verification scope)
                VerifyScope vs(true);
                q.memset(y.p, 0xff, elems * 4);
                run(M, y.p, false);
                check(verify_mode_on(), "the region restores an outer VerifyScope");
                same("Lossless");
            }
            check(!verify_mode_on(), "outer scope closed");
            q.memset(y.p, 0xff, elems * 4);   // Balanced exact opt-out path (B70_DSV41_BF16_DENSE_XMX=0)
            run(M, y.p, false);
            check(!verify_mode_on(), "the region leaves no VerifyScope behind");
            same("Balanced");
            {
                VerifyScope vs(true);
                q.memset(y.p, 0xff, elems * 4);
                run(M, y.p, false);
                same("Lossless again");
                q.memset(y.p, 0xff, elems * 4);   // Default XMX inside verification falls back to the exact path
                run(M, y.p, rg::bf16_dense_xmx_enabled());
                same("XMX default under VerifyScope");
            }
            q.memset(y.p, 0xff, elems * 4);   // Default-on XMX, Balanced pass: close, not exact
            run(M, y.p, rg::bf16_dense_xmx_enabled());
            const auto got = read(q, y.p, elems);
            const double cs = cosine(got, std::vector<float>(ref1.begin(), ref1.begin() + std::ptrdiff_t(elems)));
            min_xmx_cos = std::min(min_xmx_cos, cs);
            check(cs >= 0.999, std::string(s.tag) + " default XMX cosine");
        }
        std::printf("BF16 %-20s N=%-5d K=%-4d M=1,4,6,9,16,64 Lossless->Balanced->Lossless memcmp=0 vs M=1\n", s.tag,
                    s.N, s.K);
    }
    bool threw = false;
    try {
        rg::project_dense_bf16(q, GGML_Q8_0, nullptr, 1, 16, nullptr, nullptr, 1, false);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "region rejects a non-BF16 weight");
    std::printf("BF16_PASS shapes=5 max_err_ratio=%.3g (bound 2e-5) opt_in_xmx_min_cosine=%.6f\n", worst_ratio,
                min_xmx_cos);
}

#ifdef B70_DSV41_WIDE_TEST
void wide_banks(DeviceContext& dev) {
    Gpu c(dev);
    auto& q = c.q;
    for (const Combo& k : kCombos) {
        if (k.d != GGML_MXFP4) continue;
        const Bank g(q, k.g, FF, E), u(q, k.u, FF, E), d(q, k.d, E, FF);
        for (const int m : {513, 1023, 1024}) {
            auto hits = make_hits(m);
            if (m == 1024) {
                hits.clear();
                for (int t = 0; t < m; ++t)
                    for (int route = 0; route < 6; ++route)
                        hits.push_back({t, route, (t * 3 + route * 5) % NL, 0.125f * (1 + route)});
            }
            const int n = int(hits.size());
            q.memset(c.out.p, 0xff, size_t(n) * E * 4);
            run_bank(c, g, u, d, false, hits.data(), n, m, c.x.p, c.out.p);
            const auto got = read(q, c.out.p, size_t(n) * E);
            // Reference two ordinary 512-token banks, splitting even an odd-length batch at row 512.
            const int first = 512 * (n / m);
            for (int j = first; j < n; ++j) hits[size_t(j)].token_idx -= 512;
            q.memset(c.out.p, 0x5a, size_t(n) * E * 4);
            run_bank(c, g, u, d, false, hits.data(), first, 512, c.x.p, c.out.p);
            q.wait_and_throw();
            run_bank(c, g, u, d, false, hits.data() + first, n - first, m - 512,
                     c.x.p + size_t(512) * E, c.out.p + size_t(first) * E);
            const auto ref = read(q, c.out.p, size_t(n) * E);
            check(first_diff(got.data(), ref.data(), got.size()) == got.size(), "wide routed output");
            check(std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }), "finite wide output");
            std::printf("WIDE_MOE %s M=%d hits=%d floats=%zu memcmp=0\n", k.tag, m, n, got.size());
        }
    }
}
#endif

void gpu_main() {
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
    const std::string card = mask ? mask : "";
    check((card == "4" || card == "5") && sel && std::string(sel) == "level_zero:0",
          "requires ZE_AFFINITY_MASK=4 or 5 and ONEAPI_DEVICE_SELECTOR=level_zero:0");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(devices.size() == 1, "exactly one masked GPU");
    const auto& device = devices.front();
    const std::string pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    check(pci == (card == "4" ? "0000:a3:00.0" : "0000:e3:00.0"), "masked card PCI address " + pci);
    std::printf("GPU Card %s PCI %s %s\n", card.c_str(), pci.c_str(),
                device.get_info<sycl::info::device::name>().c_str());
    DeviceContext dev(device, std::stoi(card));
#ifdef B70_DSV41_WIDE_TEST
    wide_banks(dev);
#else
    gpu_moe(dev);
    gpu_bf16(dev);
#endif
    dev.q.wait_and_throw();
    std::printf("GPU_PASS checks=%d exact=%d\n", g_checks, g_exact);
}
#endif
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // keep stdout and stderr in order in the logs
    try {
        test_p2p();
        test_vram_cap();
        test_placement();
        test_mxfp4_plan();
        test_routes();
        std::printf("HOST checks=%d failures=0\n", g_checks);
#ifdef TEST_GPU_MODE
        gpu_main();
#endif
        std::puts("ALL PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
