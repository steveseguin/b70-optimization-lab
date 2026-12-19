// test_dsv41_w22u_graph_plan_cpu.cpp — Wave-22U Track A gate for the N-rank (1..8) DeepSeek-V4.1-Flash graph
// planning: placement plans as the graph consumes them, the process-wide Tier-1 host budget for routed-expert
// offload, the DSpark expert split for any plan, the widened grouped prefill MoE plan and the singles batching.
//
// Host-only (-DB70_SHARED_HOST_ONLY), g++ -O2 and ASan/UBSan. test_dsv41_w22u_graph_plan_cpu.py writes the
// W22U-SINGLES and W22U-TIER regions of deepseek41_graph.hpp verbatim to w22u_singles.inc / w22u_tier.inc in a
// temporary directory on the include path, so this test compiles the production code, not a copy of it.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/deepseek41_dspark_core.hpp"
#include "../include/runtime/dsv41_ep.hpp"
#include "../include/runtime/dsv41_expert_tier.hpp"
#include "../src/models/deepseek41_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

namespace b70::dsv41_graph_detail {
inline constexpr int kExpertBatch = 64;  // == deepseek41_graph.hpp
struct BatchRows {
    uint16_t index[kExpertBatch];
};
#include "w22u_singles.inc"
#include "w22u_tier.inc"
}  // namespace b70::dsv41_graph_detail

namespace {
namespace ds = b70::dsv41_dspark;
namespace ep = b70::dsv41_ep;
namespace gd = b70::dsv41_graph_detail;
namespace tier = b70::dsv41_tier;
namespace fast = b70::dsv41_fast;

constexpr uint64_t kGiB = uint64_t{1} << 30, kMiB = uint64_t{1} << 20;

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

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// ---- 1. Placement plans as DeepSeek41Graph::apply_placement consumes them (the head is pinned to the last rank).
std::vector<ep::Dsv41PlacementPlan> all_plans() {
    std::vector<ep::Dsv41PlacementPlan> v;
    for (int n = 1; n <= 8; ++n) v.push_back(ep::Dsv41PlacementPlan::make_uniform(n));
    for (const auto& b : std::vector<std::vector<uint64_t>>{{32, 12}, {32, 24, 16}, {32, 32, 16, 16},
                                                           {30, 31, 29, 31, 30, 31}, {32, 32, 32, 32, 32, 32, 32, 24},
                                                           {16, 32, 32}}) {
        std::vector<uint64_t> bytes;
        for (uint64_t g : b) bytes.push_back(g * kGiB);
        v.push_back(ep::Dsv41PlacementPlan::make_from_vram(bytes));
    }
    return v;
}

int test_placement() {
    int n_plans = 0;
    for (auto p : all_plans()) {
        ++n_plans;
        const int n = p.n_ranks;
        std::string err;
        CHECK(p.validate(&err));
        // Legal block cuts {8, 14, 20, 24, 28, 32, 36}: blocks 37..39 (the DSpark taps) share the last rank, so
        // pinning the head there needs no per-token tap handoff.
        for (int il = 37; il < 40; ++il) CHECK(p.block_owner_of(il) == n - 1);
        p.lm_head_owner = n - 1;
        CHECK(p.validate(&err));
        CHECK(p.block_owner_of(0) == 0);
        // Ranks own non-empty, contiguous block ranges in rank order.
        for (int il = 1; il < 40; ++il)
            CHECK(p.block_owner_of(il) == p.block_owner_of(il - 1) || p.block_owner_of(il) == p.block_owner_of(il - 1) + 1);
        int experts = 0, dspark = 0;
        for (int r = 0; r < n; ++r) {
            CHECK(p.target_experts(r) >= 0 && p.target_experts(r) <= fast::kMaxGlobalLocalExperts);
            CHECK(p.target_exp_offset[size_t(r)] == experts);
            experts += p.target_experts(r);
            dspark += p.dspark_experts(r);
            CHECK(p.n_blocks(r) > 0);
        }
        CHECK(experts == 384 && dspark == 128);
        // KV source 20 mirrors: never the source owner, every other owner of a later block; that covers each
        // rank whose blocks read source 20 (28..39), which DeepSeek41Graph::apply_placement requires.
        const int kv20 = p.kv_source20_owner();
        CHECK(kv20 == p.block_owner_of(20));
        std::set<int> later, readers;
        for (int il = 21; il < 40; ++il)
            if (p.block_owner_of(il) != kv20) later.insert(p.block_owner_of(il));
        for (int il = 28; il < 40; ++il)
            if (p.block_owner_of(il) != kv20) readers.insert(p.block_owner_of(il));
        const auto mirrors = p.kv_mirror_ranks();
        const std::set<int> mirror_set(mirrors.begin(), mirrors.end());
        CHECK(mirror_set == later && !mirror_set.count(kv20));
        CHECK(std::includes(mirror_set.begin(), mirror_set.end(), readers.begin(), readers.end()));
        CHECK(int(mirrors.size()) <= n - 1);
        CHECK(p.matches_ep6() == (n == 6 && p.target_experts(0) == 64 && p.block_owner_of(8) == 1 &&
                                  p.block_owner_of(32) == 5 && p.embd_owner == 4));
        if (n == 1) CHECK(mirrors.empty() && p.target_experts(0) == 384 && p.embd_owner == 0);
    }
    CHECK(ep::Dsv41PlacementPlan::make_uniform(6).matches_ep6());
    CHECK(throws([] { (void)ep::Dsv41PlacementPlan::make_uniform(9); }));
    CHECK(throws([] { (void)ep::Dsv41PlacementPlan::make_uniform(0); }));
    return n_plans;
}

// ---- 2. Process-wide Tier-1 host budget (plan_dsv41_offload, W22U-TIER).
struct Model {
    int n;
    std::array<uint64_t, 8> free{}, non_expert{}, full{}, stage{};
    uint64_t max_single = 0;
};

// Routed experts of the 384-expert model split like the plan; one expert of every layer is ~40 * 13.3 MiB.
Model model_for(const ep::Dsv41PlacementPlan& p, uint64_t free_vram, uint64_t total_expert) {
    Model m{};
    m.n = p.n_ranks;
    m.max_single = 14 * kMiB;
    for (int r = 0; r < m.n; ++r) {
        m.free[size_t(r)] = free_vram;
        m.non_expert[size_t(r)] = 3 * kGiB + uint64_t(p.n_blocks(r)) * 160 * kMiB;
        m.full[size_t(r)] = total_expert / 384 * uint64_t(p.target_experts(r));
        m.stage[size_t(r)] = 16 * m.max_single;
    }
    return m;
}

gd::Dsv41OffloadBudget plan(const Model& m, const tier::MemInfoSnapshot& mem, const char* host_gb,
                            uint64_t tier0_cap = 0) {
    return gd::plan_dsv41_offload(m.n, m.free.data(), m.non_expert.data(), m.full.data(), m.stage.data(),
                                  m.max_single, tier0_cap, mem, host_gb);
}

void check_budget(const Model& m, const gd::Dsv41OffloadBudget& b, uint64_t expected_host_total) {
    uint64_t needed = 0, host = 0;
    for (int r = 0; r < m.n; ++r) {
        const size_t i = size_t(r);
        CHECK(b.vram_expert[i] + b.needed[i] == m.full[i]);
        CHECK(b.host[i] <= b.needed[i]);
        if (b.offloads[i]) {
            CHECK(m.non_expert[i] + m.stage[i] + b.vram_expert[i] <= m.free[i]);
        } else {
            CHECK(b.needed[i] == 0 && b.host[i] == 0 && b.vram_expert[i] == m.full[i]);
        }
        needed += b.needed[i];
        host += b.host[i];
    }
    CHECK(b.host_total == expected_host_total);
    CHECK(host == std::min(b.host_total, needed));
    // Largest remainder: every rank is within one byte of its exact share.
    if (needed && host == b.host_total)
        for (int r = 0; r < m.n; ++r) {
            const unsigned __int128 exact = static_cast<unsigned __int128>(b.host_total) * b.needed[size_t(r)];
            const unsigned __int128 lo = exact / needed;
            CHECK(b.host[size_t(r)] >= lo && b.host[size_t(r)] <= lo + 1);
        }
}

int test_tier_budget() {
    int cases = 0;
    const tier::MemInfoSnapshot small{uint64_t(15.5 * double(kGiB)), 11 * kGiB};
    const tier::MemInfoSnapshot big{128 * kGiB, 120 * kGiB};
    const uint64_t total_expert = 280 * kGiB;  // does not fit 1..8 cards at 30 GiB each next to the dense weights
    for (int n : {1, 2, 3, 4, 6, 8}) {
        const auto p = ep::Dsv41PlacementPlan::make_uniform(n);
        const Model m = model_for(p, 30 * kGiB, total_expert);
        uint64_t needed = 0;
        {
            const auto b = plan(m, small, "auto");
            ++cases;
            for (int r = 0; r < n; ++r) needed += b.needed[size_t(r)];
            CHECK(b.active && needed > 4 * kGiB);
            // Small host: min(2 GiB, (11 - 4) * 2 / 5 GiB) once for the process, never per rank, minus the
            // pools' bounce buffers (4 per rank) so MemAvailable stays >= 4 GiB.
            const uint64_t once = std::min(2 * kGiB, 7 * kGiB * 2 / 5);
            CHECK(b.bounce_reserve == uint64_t(n) * 4 * m.max_single);
            check_budget(m, b, once - b.bounce_reserve);
            CHECK(b.host_total + b.bounce_reserve <= 2 * kGiB);
            CHECK(small.available_bytes - b.host_total - b.bounce_reserve >= 4 * kGiB);
        }
        {
            const auto b = plan(m, big, nullptr);  // B70_MOE_HOST_GB is unset by the runner
            ++cases;
            CHECK(b.active);
            const uint64_t once = std::min(needed, 120 * kGiB - 16 * kGiB);
            check_budget(m, b, once - uint64_t(n) * 4 * m.max_single);
        }
        {
            const auto b = plan(m, big, "3");  // explicit GiB: no auto caps, no bounce subtraction
            ++cases;
            CHECK(b.bounce_reserve == 0);
            check_budget(m, b, 3 * kGiB);
        }
        {
            const auto b = plan(m, small, "0.5");  // fractional GiB accepted identically to CLI/server
            ++cases;
            CHECK(b.bounce_reserve == 0);
            check_budget(m, b, kGiB / 2);
        }
        {
            const auto b = plan(m, big, "1.25");
            ++cases;
            CHECK(b.bounce_reserve == 0);
            check_budget(m, b, kGiB + kGiB / 4);
        }
        {
            const auto b = plan(m, small, "0");
            ++cases;
            check_budget(m, b, 0);
        }
        {
            // Everything fits: no offload, no host budget, no bounce reserve.
            const Model fit = model_for(p, 160 * kGiB, 40 * kGiB);
            const auto b = plan(fit, small, "auto");
            ++cases;
            CHECK(!b.active && b.host_total == 0 && b.bounce_reserve == 0);
            check_budget(fit, b, 0);
        }
        {
            // Test cap: Tier 0 limited to 1 GiB per rank on a model that would fit.
            const Model fit = model_for(p, 160 * kGiB, 40 * kGiB);
            const auto b = plan(fit, big, "1", 1 * kGiB);
            ++cases;
            CHECK(b.active);
            for (int r = 0; r < n; ++r) CHECK(b.offloads[size_t(r)] && b.vram_expert[size_t(r)] <= 1 * kGiB);
            check_budget(fit, b, std::min<uint64_t>(1 * kGiB, 40 * kGiB - uint64_t(n) * 1 * kGiB));
        }
        {
            // A rank without room for its dense weights, its staging bank and one expert is refused.
            Model tiny = m;
            tiny.free[size_t(n - 1)] = tiny.non_expert[size_t(n - 1)] + tiny.stage[size_t(n - 1)];
            ++cases;
            CHECK(throws([&] { (void)plan(tiny, big, "auto"); }));
        }
    }
    {
        // Proportional split: rank 0 short of 3 GiB, rank 1 short of 1 GiB, 2 GiB host -> 1.5 / 0.5 GiB.
        Model m{};
        m.n = 2;
        m.max_single = 14 * kMiB;
        for (int r = 0; r < 2; ++r) {
            m.free[size_t(r)] = 20 * kGiB;
            m.non_expert[size_t(r)] = 4 * kGiB;
            m.stage[size_t(r)] = 0;
        }
        m.full = {19 * kGiB, 17 * kGiB};
        const auto b = plan(m, big, "2");
        ++cases;
        CHECK(b.needed[0] == 3 * kGiB && b.needed[1] == 1 * kGiB);
        CHECK(b.host[0] == 3 * kGiB / 2 && b.host[1] == kGiB / 2);
        check_budget(m, b, 2 * kGiB);
        // Host budget above the total need is clamped to the need.
        const auto all = plan(m, big, "64");
        CHECK(all.host[0] == 3 * kGiB && all.host[1] == kGiB && all.host_total == 4 * kGiB);
    }
    CHECK(throws([] {
        Model m{};
        m.n = 9;
        (void)plan(m, tier::MemInfoSnapshot{kGiB, kGiB}, "auto");
    }));
    return cases;
}

// ---- 3. DSpark expert split for any plan (build_dspark_plan(h, ep_plan)) on a synthetic MXFP4 checkpoint.
struct DsparkFixture {
    std::vector<uint8_t> header;
    uint64_t payload = 0;

    template <class T>
    void put(T v) {
        const size_t pos = header.size();
        header.resize(pos + sizeof(v));
        std::memcpy(header.data() + pos, &v, sizeof(v));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        header.insert(header.end(), s.begin(), s.end());
    }
    void tensor(const std::string& name, uint32_t type, std::initializer_list<uint64_t> ne) {
        str(name);
        put<uint32_t>(uint32_t(ne.size()));
        uint64_t n = 1;
        for (auto d : ne) {
            n *= d;
            put(d);
        }
        put(type);
        put(payload);
        switch (type) {
            case 0: n *= 4; break;
            case 8: n = n / 32 * 34; break;
            case 30: n *= 2; break;
            case 39: n = n / 32 * 17; break;
            default: throw std::logic_error("bad fixture type");
        }
        payload += (n + 31) / 32 * 32;
    }
    DsparkFixture() {
        put<uint32_t>(0x46554747);
        put<uint32_t>(3);
        put<uint64_t>(78);
        const uint64_t nk = 57;
        put(nk);
        uint64_t count = 0;
        auto key = [&](const std::string& name, uint32_t type) { str(name); put(type); ++count; };
        auto integer = [&](const std::string& name, uint32_t v) { key(name, 4); put(v); };
        key("general.architecture", 8); str("dflash");
        integer("general.file_type", 7);
        integer("dflash.block_count", 3);
        integer("dflash.embedding_length", 5120);
        integer("dflash.feed_forward_length", 2304);
        integer("dflash.expert_count", 128);
        integer("dflash.expert_used_count", 3);
        integer("dflash.expert_feed_forward_length", 2304);
        integer("dflash.expert_shared_count", 1);
        integer("dflash.block_size", 5);
        integer("dflash.attention.sliding_window", 128);
        integer("tokenizer.ggml.mask_token_id", 128799);
        key("dflash.expert_weights_scale", 6); put(1.5f);
        key("dflash.sample_from_anchor", 7); put<uint8_t>(1);
        key("dflash.has_confidence_head", 7); put<uint8_t>(1);
        key("dflash.target_layers", 9); put<uint32_t>(5); put<uint64_t>(3);
        for (int i : {37, 38, 39}) put<int32_t>(i);
        key("tokenizer.ggml.tokens", 9); put<uint32_t>(8); put<uint64_t>(129280);
        header.resize(header.size() + 129280 * 8);  // empty strings
        while (count < nk) integer("padding." + std::to_string(count), 0);
        for (int b = 0; b < 3; ++b) {
            const auto p = "blk." + std::to_string(b) + ".";
            tensor(p + "ffn_gate_exps.weight", 39, {5120, 2304, 128});
            tensor(p + "ffn_up_exps.weight", 39, {5120, 2304, 128});
            tensor(p + "ffn_down_exps.weight", 39, {2304, 5120, 128});
            tensor(p + "attn_q_a.weight", 8, {5120, 1280});
            tensor(p + "attn_q_b.weight", 8, {1280, 32768});
            tensor(p + "attn_kv.weight", 8, {5120, 512});
            tensor(p + "attn_output_a.weight", 8, {4096, 8192});
            tensor(p + "attn_output_b.weight", 8, {8192, 5120});
            tensor(p + "ffn_gate_shexp.weight", 8, {5120, 2304});
            tensor(p + "ffn_up_shexp.weight", 8, {5120, 2304});
            tensor(p + "ffn_down_shexp.weight", 8, {2304, 5120});
            tensor(p + "attn_norm.weight", 0, {5120});
            tensor(p + "attn_sinks.weight", 0, {64});
            tensor(p + "attn_q_a_norm.weight", 0, {1280});
            tensor(p + "attn_kv_a_norm.weight", 0, {512});
            for (auto part : {"hc_ffn_", "hc_attn_"}) {
                tensor(p + part + "fn.weight", 0, {20480, 24});
                tensor(p + part + "base.weight", 0, {24});
                tensor(p + part + "scale.weight", 0, {3});
            }
            tensor(p + "ffn_norm.weight", 0, {5120});
            tensor(p + "ffn_gate_inp.weight", 0, {5120, 128});
            tensor(p + "exp_probs_b.bias", 0, {128});
        }
        tensor("fc.weight", 8, {15360, 5120});
        tensor("conf_proj.weight", 0, {5376, 1});
        tensor("markov_w1.weight", 30, {256, 129280});
        tensor("markov_w2.weight", 30, {256, 129280});
        tensor("enc.output_norm.weight", 0, {5120});
        tensor("output_norm.weight", 0, {5120});
        header.resize((header.size() + 31) / 32 * 32);
    }
    // The parser reads only the header; the payload is reserved address space, never committed.
    ds::DsparkHeader parse() const {
        const size_t n = header.size() + payload;
        void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        struct Mapping {
            void* ptr;
            size_t len;
            ~Mapping() { munmap(ptr, len); }
        } mapping{p, n};
        std::memcpy(p, header.data(), header.size());
        return ds::DsparkHeader::parse_bytes(static_cast<const uint8_t*>(p), n);
    }
};

int test_dspark_plans() {
    const DsparkFixture fx;
    const ds::DsparkHeader h = fx.parse();
    const ds::DsparkPlan legacy = ds::build_dspark_plan(h);
    CHECK(legacy.n_ranks == 6 && legacy.expert_bytes == 6266880u);
    for (int r = 0; r < 6; ++r) CHECK(legacy.slices[size_t(r)].offset == legacy.ranks[size_t(r)].offset);
    int n_plans = 0;
    for (const auto& p : all_plans()) {
        ++n_plans;
        const ds::DsparkPlan plan = ds::build_dspark_plan(h, p);
        CHECK(plan.n_ranks == p.n_ranks && plan.expert_bytes == legacy.expert_bytes);
        uint64_t end = 0;
        for (int r = 0; r < p.n_ranks; ++r) {
            const auto& s = plan.slices[size_t(r)];
            CHECK(s.count == p.dspark_experts(r) && s.offset == end && s.bytes == uint64_t(s.count) * plan.expert_bytes);
            end += s.bytes;
        }
        CHECK(end == 128 * plan.expert_bytes);
        for (int r = p.n_ranks; r < ds::kMaxRanks; ++r) CHECK(plan.slices[size_t(r)].count == 0);
        if (p.matches_ep6())
            for (int r = 0; r < 6; ++r)
                CHECK(plan.slices[size_t(r)].count == legacy.ranks[size_t(r)].count &&
                      plan.slices[size_t(r)].offset == legacy.ranks[size_t(r)].offset);
        if (p.n_ranks == 1) CHECK(plan.slices[0].count == 128 && plan.slices[0].offset == 0);
    }
    // A plan for another drafter size, or an invalid plan, is refused.
    CHECK(throws([&] { (void)ds::build_dspark_plan(h, ep::Dsv41PlacementPlan::make_uniform(3, 256)); }));
    auto bad = ep::Dsv41PlacementPlan::make_uniform(4);
    bad.block_owner[0] = 3;
    CHECK(throws([&] { (void)ds::build_dspark_plan(h, bad); }));
    return n_plans;
}

// ---- 4. Grouped prefill MoE plan widened for up to 384 local experts and 3072 hits.
int test_grouped_plan() {
    int cases = 0;
    std::mt19937 rng(0x22u);
    static fast::Dsv41GlobalGroupedPlan plan;  // ~1 MiB: keep it off the stack
    for (int n_local : {96, 192, 384}) {
        for (int M : {1, 7, 64, 512}) {
            for (int skew = 0; skew < 2; ++skew) {
                const int n_hits = M * 6;
                std::vector<ep::EpRankHit> hits(static_cast<size_t>(n_hits));
                for (int j = 0; j < n_hits; ++j) {
                    // skew 1: half the hits go to 3 hot experts (groups of 4 + tails), the rest uniform.
                    const int e = (skew && (j & 1)) ? int(rng() % 3) : int(rng() % uint32_t(n_local));
                    hits[size_t(j)] = {j / 6, j, e, float(j) * 0.25f};
                }
                ++cases;
                CHECK(fast::build_global_grouped_moe_plan(hits.data(), n_hits, M, n_local, plan));
                CHECK(plan.total_hits == n_hits && plan.n_slices >= 1 && plan.n_slices <= fast::kMaxGlobalSlices);
                std::vector<int> seen(static_cast<size_t>(n_hits), 0);
                for (int s = 0; s < plan.n_slices; ++s) {
                    const auto& sl = plan.slices[size_t(s)];
                    CHECK(sl.n_hits >= 1 && sl.n_hits <= fast::kSliceHitCap);
                    for (int i = 0; i < sl.n_hits; ++i) {
                        const int j = sl.out_slots[i];
                        CHECK(j >= 0 && j < n_hits);
                        if (j < 0 || j >= n_hits) continue;
                        ++seen[size_t(j)];
                        const auto& h = hits[size_t(j)];
                        CHECK(sl.token_idx[i] == h.token_idx && sl.local_expert[i] == h.local_expert &&
                              sl.weight[i] == h.weight);
                    }
                    // Groups are never split: runs of one expert inside a slice have length <= 4 and
                    // hits of one expert appear in original slot order inside each run.
                    for (int i = 1; i < sl.n_hits; ++i)
                        if (sl.local_expert[i] == sl.local_expert[i - 1]) CHECK(sl.out_slots[i] > sl.out_slots[i - 1]);
                }
                for (int j = 0; j < n_hits; ++j) CHECK(seen[size_t(j)] == 1);
            }
        }
    }
    // Limits: 385 local experts, 3073 hits and an expert outside the bank are refused.
    std::vector<ep::EpRankHit> hits(3073);
    for (int j = 0; j < 3073; ++j) hits[size_t(j)] = {j % 512, j, j % 384, 1.0f};
    CHECK(!fast::build_global_grouped_moe_plan(hits.data(), 3072, 512, 385, plan));
    CHECK(!fast::build_global_grouped_moe_plan(hits.data(), 3073, 513, 384, plan));
    CHECK(!fast::build_global_grouped_moe_plan(hits.data(), 3072, 512, 96, plan));  // expert ids up to 383
    CHECK(fast::build_global_grouped_moe_plan(hits.data(), 3072, 512, 384, plan) && plan.total_hits == 3072);
    return cases + 4;
}

// ---- 5. Singles batching (SingleRowBatch, W22U-SINGLES): flush whenever kExpertBatch rows are full.
int test_singles() {
    int cases = 0;
    for (int n_singles : {0, 1, 63, 64, 65, 128, 192, 200, 384}) {
        for (int extra_hits : {0, 5}) {  // extra_hits: hits that went to multi-hit experts
            ++cases;
            gd::SingleRowBatch<gd::BatchRows> singles;
            std::vector<int> flushed_rows;
            int flushes = 0, flush_alls = 0;
            const auto flush = [&](const gd::BatchRows& rows, int n) {
                CHECK(n >= 1 && n <= gd::kExpertBatch);
                ++flushes;
                for (int i = 0; i < n; ++i) flushed_rows.push_back(rows.index[i]);
            };
            for (int j = 0; j < n_singles; ++j) singles.add(j * 3 + 1, flush);
            singles.finish(n_singles + extra_hits, flush, [&] { ++flush_alls; });
            CHECK(singles.n == 0);
            if (n_singles == 0) {
                CHECK(flushes == 0 && flush_alls == (extra_hits == 0 ? 1 : 0));
                continue;
            }
            if (extra_hits == 0 && n_singles <= gd::kExpertBatch) {
                // Every hit is a single and none was flushed early: one whole-output scale pass.
                CHECK(flush_alls == 1 && flushes == 0);
                continue;
            }
            CHECK(flush_alls == 0);
            CHECK(flushes == (n_singles + gd::kExpertBatch - 1) / gd::kExpertBatch);
            CHECK(int(flushed_rows.size()) == n_singles);
            for (int j = 0; j < int(flushed_rows.size()); ++j) CHECK(flushed_rows[size_t(j)] == j * 3 + 1);
        }
    }
    {
        // The brief's case: 192 singles on one rank -> 3 flushes of 64.
        gd::SingleRowBatch<gd::BatchRows> singles;
        std::vector<int> sizes;
        const auto flush = [&](const gd::BatchRows&, int n) { sizes.push_back(n); };
        for (int j = 0; j < 192; ++j) singles.add(j, flush);
        singles.finish(192, flush, [&] { sizes.push_back(-1); });
        ++cases;
        CHECK((sizes == std::vector<int>{64, 64, 64}));
    }
    return cases;
}

void test_auto_bounce_warning() {
    constexpr uint64_t expert = 16 * kMiB;
    constexpr uint64_t worker_bound = expert + 3 * tier::kDirectAlign;
    std::array<std::vector<tier::ExpertDesc>, 2> descs;
    for (auto& rank : descs) {
        for (uint32_t id = 0; id < 129; ++id)
            rank.push_back({0, id, {0, 0, size_t(4 * kMiB)}, {0, 4 * kMiB, size_t(4 * kMiB)},
                            {0, 8 * kMiB, size_t(8 * kMiB)}});
    }
    const uint64_t free[] = {expert, 129 * expert};
    const uint64_t both_offload[] = {expert, expert};
    const uint64_t none[] = {0, 0};
    const uint64_t full[] = {129 * expert, 129 * expert};
    const uint64_t one_need[] = {128 * expert, 0};
    const uint64_t both_need[] = {128 * expert, 128 * expert};
    const int probation[] = {0, 0};
    auto report = [&](uint64_t cap, bool should_warn, const char* mode = "auto",
                      const uint64_t* available = nullptr, const uint64_t* need = nullptr) {
        const tier::MemInfoSnapshot mem{32 * kGiB, 16 * kGiB + cap};
        const auto b = gd::plan_dsv41_offload(2, available ? available : free, none, full, none, expert, 0,
                                             mem, mode, none, need ? need : one_need, worker_bound);
        std::FILE* log = std::tmpfile();
        CHECK(log != nullptr);
        if (!log) return;
        CHECK(gd::warn_dsv41_auto_bounce_budget(b, 2, descs.data(), probation, 1, log) == should_warn);
        std::rewind(log);
        char line[256] = {};
        CHECK((std::fgets(line, sizeof(line), log) != nullptr) == should_warn);
        if (should_warn) {
            CHECK(std::strstr(line, "WARN: SSD expert read buffers") != nullptr);
            CHECK(std::strstr(line, "automatic host RAM allowance") != nullptr);
            CHECK(std::fgets(line, sizeof(line), log) == nullptr);
        }
        std::fclose(log);
        if (should_warn && cap == 32 * kMiB && !available) {
            CHECK(b.host_cap == 32 * kMiB && b.host_total == 0 && b.bounce_reserve == 4 * worker_bound);
            const std::array<std::string, 1> paths{"/dev/null"}; // buffers only, no expert reads
            const tier::Dsv41TieredExpertPool pool(descs[0], paths, size_t(b.vram_expert[0]), size_t(b.host[0]),
                                                  0, gd::kDsv41Tier2Workers);
            CHECK(pool.plan().tier2_experts == 128 && pool.buffer_count() == 4);
            CHECK(pool.bounce_alloc_bytes() == expert);
            CHECK(tier::planned_tier2_worker_bytes(descs[0], pool.plan()) == pool.bounce_alloc_bytes());
        }
    };
    report(0, true);
    report(32 * kMiB, true);
    report(64 * kMiB - 1, true);
    report(64 * kMiB, false); // actual fits although conservative reserve is larger
    report(4 * worker_bound, false);
    report(128 * expert, false); // all nonresident experts fit in Tier 1
    report(0, false, "0"); // explicit host budget
    report(0, false, "auto", full, none); // no offload
    report(96 * kMiB, true, "auto", both_offload, both_need); // aggregate, not per rank
    report(128 * kMiB, false, "auto", both_offload, both_need);
    // Largest slice, not whole expert, dominates with two slots and unaligned offsets.
    const std::vector<tier::ExpertDesc> uneven{{0, 0, {0, 0, 128}, {0, 4096, 128}, {0, 8256, 8192}}};
    const auto plan = tier::plan_tiers(uneven, 0, 0, 0);
    CHECK(tier::planned_tier2_worker_bytes(uneven, plan) == 2 * tier::framed_len(uneven[0].down));
    std::printf("W22U_AUTO_BOUNCE_CPU cases=11\n");
}

}  // namespace

int main() {
    const int plans = test_placement();
    const int tiers = test_tier_budget();
    test_auto_bounce_warning();
    const int dspark = test_dspark_plans();
    const int grouped = test_grouped_plan();
    const int singles = test_singles();
    std::printf("W22U_GRAPH_PLAN_CPU plans=%d tier_cases=%d dspark_plans=%d grouped_cases=%d singles_cases=%d "
                "checks=%ld failures=%d\n", plans, tiers, dspark, grouped, singles, g_checks, g_fail);
    return g_fail ? 1 : 0;
}
