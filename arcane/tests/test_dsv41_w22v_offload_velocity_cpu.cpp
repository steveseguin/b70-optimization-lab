// test_dsv41_w22v_offload_velocity_cpu.cpp — Wave-22V Track A gate for the DeepSeek-V4.1-Flash-1214 Stage-2
// offload velocity: layer-striped cold Tier-0 order and .xeh ranking (1..8-card splits, blocks 0..39), the .xeh
// model hash / path resolution / atomic save-load / blend, the per-block decayed-LFU probation cache (promotion at
// an explicit threshold of 4 and at the Wave-23J default of 1, LRU eviction, the used-slot hazard guard, decay,
// mode-switch invalidation) driven through a CPU replica of run_offloaded_experts, double-buffered staging (the
// graph's kOffloadStageSlots, 8 since Wave-23J) and borrow budgets, the .xeh-aware probation sizing, the offload-aware
// DSpark cutoffs, and Dsv41EpComm's rank worker pool (exceptions, one thread per rank queue, fanout + parallel exchange
// replica bit-identical to the sequential and single-rank exchanges).
//
// Host-only (-DB70_SHARED_HOST_ONLY), g++ -O2 and ASan/UBSan. test_dsv41_w22v_offload_velocity_cpu.py writes the
// W22U-TIER and W22V-OFFLOAD regions of deepseek41_graph.hpp verbatim to w22u_tier.inc / w22v_offload.inc, so this
// test compiles the production code, not a copy of it. EpRankWorkerPool is the class Dsv41EpComm owns.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"
#include "../include/runtime/dsv41_expert_tier.hpp"
#include "../src/models/deepseek41_dspark.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace b70::dsv41_graph_detail {
#include "w22u_tier.inc"
#include "w22v_offload.inc"
}  // namespace b70::dsv41_graph_detail

// DeepSeek41Graph::kOffloadStageSlots lives in the graph class (SYCL), so the .py reads it from the header text.
#ifndef W22V_OFFLOAD_STAGE_SLOTS
#error "test_dsv41_w22v_offload_velocity_cpu.py passes -DW22V_OFFLOAD_STAGE_SLOTS from deepseek41_graph.hpp"
#endif

namespace {
namespace ep = b70::dsv41_ep;
namespace gd = b70::dsv41_graph_detail;
namespace tier = b70::dsv41_tier;
namespace ds = b70::dsv41_dspark;

constexpr int kLayers = 40, kExperts = 384, kEmbd = 5120, kFf = 2304;   // == deepseek41_graph.hpp
constexpr uint64_t kMiB = uint64_t{1} << 20, kGiB = uint64_t{1} << 30;
constexpr size_t kNoSlot = tier::DecayedLfuTracker::no_slot;
constexpr int kStage = W22V_OFFLOAD_STAGE_SLOTS;   // experts per staging bank
static_assert(kStage == 8, "Wave-23J: 8 experts per staging bank");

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

// ---- 1. Cold tie-break and .xeh ranking: Tier 0 striped over blocks 0..39 on 1..8-card splits ----------------------
// One rank's descriptors exactly as plan_offload builds them (il-major, local expert le, global first + le).
std::vector<tier::ExpertDesc> rank_descs(int n_local, int first, const tier::XehProfile* xeh, bool w22v_key,
                                         uint64_t eb) {
    std::vector<tier::ExpertDesc> d;
    d.reserve(size_t(kLayers) * size_t(n_local));
    for (int il = 0; il < kLayers; ++il)
        for (int le = 0; le < n_local; ++le) {
            const uint32_t ge = uint32_t(first + le);
            const auto slice = [&](int part) {
                return tier::WeightSlice{0, (uint64_t(il) * kExperts + ge) * 3 * eb + uint64_t(part) * eb, size_t(eb)};
            };
            const uint32_t raw = gd::dsv41_xeh_raw_score(xeh, il, ge);
            d.push_back({uint32_t(il), ge, slice(0), slice(1), slice(2),
                         w22v_key ? gd::dsv41_offload_hotness(raw, n_local, le) : raw});
        }
    return d;
}

std::array<int, kLayers> tier0_per_layer(const std::vector<tier::ExpertDesc>& d, const tier::TierPlan& p) {
    std::array<int, kLayers> n{};
    for (size_t i = 0; i < d.size(); ++i)
        if (p.placement[i].tier == tier::TierKind::Tier0Vram) ++n[d[i].layer];
    return n;
}

int test_tier0_striping() {
    int cases = 0;
    // Hotness key properties.
    CHECK(gd::dsv41_offload_hotness(0, 384, 0) == 384u && gd::dsv41_offload_hotness(0, 384, 383) == 1u);
    CHECK(gd::dsv41_offload_hotness(0, 64, 0) > gd::dsv41_offload_hotness(0, 64, 1));
    CHECK(gd::dsv41_offload_hotness(1, 384, 383) > gd::dsv41_offload_hotness(0, 384, 0));   // any score beats ties
    CHECK(gd::dsv41_offload_hotness(5, 96, 95) > gd::dsv41_offload_hotness(4, 96, 0));
    CHECK(gd::dsv41_offload_hotness(UINT32_MAX, 384, 0) == gd::dsv41_offload_hotness((UINT32_MAX >> 9) - 1, 384, 0));
    CHECK(gd::dsv41_offload_hotness(UINT32_MAX, 384, 0) > gd::dsv41_offload_hotness((UINT32_MAX >> 9) - 2, 384, 0));
    CHECK(gd::dsv41_offload_hotness(UINT32_MAX, 384, 0) <= UINT32_MAX);
    CHECK((gd::dsv41_offload_hotness(77, 192, 10) & 511u) == 182u && (gd::dsv41_offload_hotness(77, 192, 10) >> 9) == 77u);

    const uint64_t eb = 3'153'920;   // ~3 MiB slice (IQ2-class), 9 MiB per expert
    for (int n = 1; n <= 8; ++n) {
        const auto plan = ep::Dsv41PlacementPlan::make_uniform(n);
        for (int r = 0; r < n; ++r) {
            const int n_local = plan.target_experts(r), first = plan.target_exp_offset[size_t(r)];
            for (const double share : {0.11, 0.37, 0.5, 0.83}) {
                ++cases;
                const uint64_t total = uint64_t(kLayers) * uint64_t(n_local) * 3 * eb;
                const uint64_t budget = uint64_t(double(total) * share);
                // Wave-22U key (cold: all zero) fills blocks in order and starves the last ones.
                const auto old_d = rank_descs(n_local, first, nullptr, false, eb);
                const auto old_p = tier::plan_tiers(old_d, budget, 0, 0);
                const auto old_n = tier0_per_layer(old_d, old_p);
                CHECK(old_n[0] == n_local && old_n[kLayers - 1] == 0);
                // Wave-22V key: striped, every block within one expert of every other one.
                const auto d = rank_descs(n_local, first, nullptr, true, eb);
                const auto p = tier::plan_tiers(d, budget, 0, 0);
                const auto per = tier0_per_layer(d, p);
                const auto [lo, hi] = std::minmax_element(per.begin(), per.end());
                CHECK(*hi - *lo <= 1);
                CHECK(*lo >= int(p.tier0_bytes / (3 * eb)) / kLayers);
                CHECK(per[kLayers - 1] > 0 && per[31] > 0);
                // The lower local experts are the resident ones of every block (le 0, 1, ... first).
                for (size_t i = 0; i < d.size(); ++i) {
                    const int le = int(d[i].global_expert_id) - first;
                    const bool t0 = p.placement[i].tier == tier::TierKind::Tier0Vram;
                    if (le < *lo) CHECK(t0);
                    if (le > *hi) CHECK(!t0);
                }
                // With probation reserved the striping holds and the reservation comes out of Tier 0.
                const size_t prob = size_t(kLayers) * 2;
                const auto pp = tier::plan_tiers(d, budget, 0, prob);
                const auto per_p = tier0_per_layer(d, pp);
                const auto [plo, phi] = std::minmax_element(per_p.begin(), per_p.end());
                CHECK(pp.probation_slots == prob && *phi - *plo <= 1);
                CHECK(pp.tier0_bytes + prob * pp.max_expert_bytes <= budget);
            }
            // .xeh: profiled experts (including block 39's last local expert) take Tier 0 first, in score order.
            ++cases;
            tier::XehProfile xeh(kLayers, kExperts, 0x1234);
            std::mt19937 rng(uint32_t(1000 * n + r));
            std::vector<std::pair<int, uint32_t>> hot;   // (il, ge)
            for (int k = 0; k < 3 * kLayers; ++k) {
                const int il = int(rng() % kLayers);
                const uint32_t ge = uint32_t(first + int(rng() % uint32_t(n_local)));
                xeh.scores[size_t(il) * kExperts + ge] += 1 + rng() % 1000;
            }
            xeh.scores[size_t(kLayers - 1) * kExperts + size_t(first + n_local - 1)] = 5000;
            const auto d = rank_descs(n_local, first, &xeh, true, eb);
            size_t n_hot = 0;
            for (const auto& e : d) n_hot += xeh.score(e.layer, e.global_expert_id) ? 1 : 0;
            const uint64_t budget = (n_hot + size_t(kLayers)) * 3 * eb;   // every hot expert + 40 cold ones
            const auto p = tier::plan_tiers(d, budget, 0, 0);
            size_t t0_hot = 0, t0_cold = 0;
            for (size_t i = 0; i < d.size(); ++i) {
                if (p.placement[i].tier != tier::TierKind::Tier0Vram) continue;
                (xeh.score(d[i].layer, d[i].global_expert_id) ? t0_hot : t0_cold) += 1;
            }
            if (size_t(kLayers) * size_t(n_local) > n_hot + size_t(kLayers)) {
                CHECK(t0_hot == n_hot && t0_cold == size_t(kLayers));
                // The cold remainder keeps the striped order: every cold resident has a lower local index than
                // every cold expert left out (one block's hot expert 0 moves its cold pick to expert 1).
                int max_res = -1, min_out = n_local;
                for (size_t i = 0; i < d.size(); ++i) {
                    if (xeh.score(d[i].layer, d[i].global_expert_id)) continue;
                    const int le = int(d[i].global_expert_id) - first;
                    if (p.placement[i].tier == tier::TierKind::Tier0Vram) max_res = std::max(max_res, le);
                    else min_out = std::min(min_out, le);
                }
                CHECK(max_res <= min_out && max_res >= 0);
            }
            const size_t i39 = size_t(kLayers - 1) * size_t(n_local) + size_t(n_local - 1);
            CHECK(d[i39].layer == uint32_t(kLayers - 1) && p.placement[i39].tier == tier::TierKind::Tier0Vram);
            // A profile from other dimensions (or out-of-range ids) scores zero instead of reading past it.
            tier::XehProfile small(2, 8, 0);
            small.scores[0] = 9;
            CHECK(gd::dsv41_xeh_raw_score(&small, 0, 0) == 9u && gd::dsv41_xeh_raw_score(&small, 39, 0) == 0u &&
                  gd::dsv41_xeh_raw_score(&small, 0, 300) == 0u && gd::dsv41_xeh_raw_score(nullptr, 0, 0) == 0u &&
                  gd::dsv41_xeh_raw_score(&small, -1, 0) == 0u);
        }
    }
    return cases;
}

// ---- 2. .xeh identity, paths, atomic save / load and blend ---------------------------------------------------------
std::vector<std::array<gd::Dsv41XehTensorSig, 3>> sigs() {
    std::vector<std::array<gd::Dsv41XehTensorSig, 3>> s(kLayers);
    for (int il = 0; il < kLayers; ++il)
        s[size_t(il)] = {{{il == 0 ? 10u : 19u, 1'211'105'280}, {19u, 1'211'105'280}, {il == 0 ? 10u : 19u, 1'211'105'280}}};
    return s;
}

uint64_t model_hash(std::string_view arch, const std::vector<std::array<gd::Dsv41XehTensorSig, 3>>& s,
                    std::string_view stem, int layers = kLayers) {
    return gd::dsv41_xeh_model_hash(arch, layers, kExperts, kEmbd, kFf, s.data(), s.size(), stem);
}

std::string tmp_dir(const char* tag) {
    const char* base = std::getenv("TMPDIR");
    std::string t = std::string(base && *base ? base : "/tmp") + "/w22v-xeh-" + tag + "-XXXXXX";
    if (!::mkdtemp(t.data())) throw std::runtime_error("mkdtemp failed");
    return t;
}

int test_xeh() {
    int cases = 0;
    // Canonical stem.
    const std::string base = "DeepSeek-V4.1-Flash-1214-UD-IQ1_M";
    for (const char* p : {"/m/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00006.gguf",
                          "/other/dir/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00006-of-00006.gguf",
                          "DeepSeek-V4.1-Flash-1214-UD-IQ1_M.gguf", "x/DeepSeek-V4.1-Flash-1214-UD-IQ1_M.gguf_file",
                          "DeepSeek-V4.1-Flash-1214-UD-IQ1_M"}) {
        ++cases;
        CHECK(gd::dsv41_xeh_canonical_stem(p) == base);
    }
    CHECK(gd::dsv41_xeh_canonical_stem("a-1-of-2.gguf") == "a");
    CHECK(gd::dsv41_xeh_canonical_stem("model-00001-of-0000a.gguf") == "model-00001-of-0000a");
    CHECK(gd::dsv41_xeh_canonical_stem("-of-00006.gguf") == "-of-00006");
    CHECK(gd::dsv41_xeh_canonical_stem("x--of-2.gguf") == "x--of-2");
    CHECK(gd::dsv41_xeh_canonical_stem(".gguf") == ".gguf");
    CHECK(gd::dsv41_xeh_canonical_stem("") == "");

    // Model hash: deterministic, sensitive to every field.
    const auto s = sigs();
    const uint64_t h = model_hash("deepseek41", s, base);
    CHECK(h == model_hash("deepseek41", s, base));
    CHECK(h != model_hash("deepseek4", s, base));
    CHECK(h != model_hash("deepseek41", s, base + "-Q2"));
    auto s2 = s;
    s2[17][2].type = 18;
    CHECK(h != model_hash("deepseek41", s2, base));
    s2 = s;
    s2[39][1].nbytes += 1;
    CHECK(h != model_hash("deepseek41", s2, base));
    CHECK(h != gd::dsv41_xeh_model_hash("deepseek41", kLayers, kExperts, kEmbd, kFf + 1, s.data(), s.size(), base));
    CHECK(h != gd::dsv41_xeh_model_hash("deepseek41", kLayers, 256, kEmbd, kFf, s.data(), s.size(), base));
    CHECK(h != gd::dsv41_xeh_model_hash("deepseek41", kLayers, kExperts, kEmbd, kFf, s.data(), s.size() - 1, base));
    CHECK(gd::dsv41_xeh_hex(0x00ab'cdef'0123'4567ULL) == "00abcdef01234567");

    // Path resolution.
    const std::string hx = gd::dsv41_xeh_hex(h);
    {
        ++cases;
        const auto p = gd::resolve_dsv41_xeh(nullptr, true, nullptr, nullptr, "/xdg/", "/home/u", h);
        CHECK(p.auto_mode && p.load_lenient && p.save_lenient && !p.load_required);
        CHECK(p.load_path == "/xdg/arcane/dsv41-" + hx + ".xeh" && p.save_path == p.load_path);
        const auto r = gd::resolve_dsv41_xeh("auto", true, nullptr, nullptr, "relative/xdg", "/home/u", h);
        CHECK(r.load_path == "/home/u/.cache/arcane/dsv41-" + hx + ".xeh" && r.save_path == r.load_path);
        const auto e = gd::resolve_dsv41_xeh("", true, nullptr, nullptr, nullptr, "/home/u", h);
        CHECK(e.auto_mode && e.load_path == r.load_path);
    }
    {
        ++cases;
        for (const char* mode : {(const char*)nullptr, "auto"}) {
            const auto p = gd::resolve_dsv41_xeh(mode, false, nullptr, nullptr, "/xdg", "/home/u", h);
            CHECK(p.load_path.empty() && p.save_path.empty() && !p.auto_mode);
        }
        const auto none = gd::resolve_dsv41_xeh(nullptr, true, nullptr, nullptr, nullptr, nullptr, h);
        CHECK(none.load_path.empty() && none.save_path.empty());
        const auto off = gd::resolve_dsv41_xeh("off", true, nullptr, nullptr, "/xdg", "/home/u", h);
        CHECK(off.load_path.empty() && off.save_path.empty());
        const auto off_legacy = gd::resolve_dsv41_xeh("off", true, "/a.xeh", "/b.xeh", "/xdg", "/home/u", h);
        CHECK(off_legacy.load_path == "/a.xeh" && off_legacy.load_required && !off_legacy.load_lenient);
        CHECK(off_legacy.save_path == "/b.xeh" && !off_legacy.save_lenient);
    }
    {
        ++cases;
        const auto p = gd::resolve_dsv41_xeh("/data/prof.xeh", true, nullptr, nullptr, "/xdg", "/home/u", h);
        CHECK(p.load_path == "/data/prof.xeh" && p.save_path == p.load_path && !p.load_lenient && !p.load_required &&
              !p.save_lenient && !p.auto_mode);
        const auto l = gd::resolve_dsv41_xeh(nullptr, true, "/old.xeh", nullptr, "/xdg", "/home/u", h);
        CHECK(l.load_path == "/old.xeh" && l.load_required && !l.load_lenient);
        CHECK(l.save_path == "/xdg/arcane/dsv41-" + hx + ".xeh" && l.save_lenient);
        const auto sv = gd::resolve_dsv41_xeh("/data/prof.xeh", true, "", "/save.xeh", nullptr, nullptr, h);
        CHECK(sv.load_path == "/data/prof.xeh" && sv.save_path == "/save.xeh");
    }

    // Blend: loaded / 2 + observed, saturating; other dimensions ignored.
    {
        ++cases;
        tier::XehProfile loaded(kLayers, kExperts, h), observed(kLayers, kExperts, h);
        loaded.scores[0] = 7;
        observed.scores[0] = 3;
        loaded.scores[1] = UINT32_MAX;
        observed.scores[1] = UINT32_MAX;
        loaded.scores[2] = UINT32_MAX;
        observed.scores[2] = 1;
        observed.scores[3] = 11;
        loaded.scores[4] = 9;
        const auto b = gd::dsv41_xeh_blend(&loaded, observed);
        CHECK(b.n_layers == uint32_t(kLayers) && b.n_experts == uint32_t(kExperts) && b.model_id_hash == h);
        CHECK(b.scores[0] == 6 && b.scores[1] == UINT32_MAX && b.scores[2] == (UINT32_MAX / 2) + 1 &&
              b.scores[3] == 11 && b.scores[4] == 4 && b.scores[5] == 0);
        const auto c = gd::dsv41_xeh_blend(nullptr, observed);
        CHECK(c.scores == observed.scores);
        tier::XehProfile other(2, 8, h);
        other.scores[0] = 100;
        const auto d = gd::dsv41_xeh_blend(&other, observed);
        CHECK(d.scores == observed.scores);
    }

    // Atomic save in a new directory, strict load with the model hash, corrupt / foreign / truncated files rejected.
    {
        ++cases;
        const std::string dir = tmp_dir("save");
        const std::string path = dir + "/arcane/nested/dsv41-" + hx + ".xeh";
        tier::XehProfile observed(kLayers, kExperts, h);
        std::mt19937 rng(7);
        for (auto& v : observed.scores) v = rng() % 64;
        const auto out = gd::dsv41_xeh_blend(nullptr, observed);
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());   // == save_xeh_profile
        out.save(path);
        const auto back = tier::XehProfile::load(path, h);
        CHECK(back.scores == out.scores && back.model_id_hash == h);
        CHECK(throws([&] { (void)tier::XehProfile::load(path, h ^ 1); }));
        // A second save replaces the file through a temporary + rename: no temporary is left behind.
        tier::XehProfile observed2(kLayers, kExperts, h);
        observed2.scores[123] = 99;
        const auto out2 = gd::dsv41_xeh_blend(&back, observed2);
        out2.save(path);
        const auto back2 = tier::XehProfile::load(path, h);
        CHECK(back2.scores[123] == back.scores[123] / 2 + 99 && back2.scores[0] == back.scores[0] / 2);
        int files = 0;
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(path).parent_path())) {
            ++files;
            CHECK(e.path().filename().string().find(".tmp.") == std::string::npos);
        }
        CHECK(files == 1);
        // Corrupt one score byte: checksum mismatch.
        {
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(24 + 4 * 1000);
            const char z = 0x5a;
            f.write(&z, 1);
        }
        CHECK(throws([&] { (void)tier::XehProfile::load(path, h); }));
        std::filesystem::resize_file(path, 100);
        CHECK(throws([&] { (void)tier::XehProfile::load(path, h); }));
        CHECK(throws([&] { (void)tier::XehProfile::load(dir + "/missing.xeh", h); }));
        std::filesystem::remove_all(dir);
    }
    return cases;
}

// ---- 3. Probation cache: a CPU replica of run_offloaded_experts' bookkeeping -----------------------------------------
// The device bank of one block on one rank: slot -> the rank-local expert whose bytes it holds (-1: undefined). Work
// is queued in order like the compute queue and runs at drain(); the copy engine fills staging banks immediately
// (the replica waits each bank's busy flag first, as the graph waits bank_busy_ev).
struct BlockReplica {
    int n_local = 0, n_tier0 = 0, n_prob = 0;
    std::vector<int16_t> tier0_slot;   // [n_local]
    std::vector<int> bank;             // [n_tier0 + n_prob]
    std::optional<tier::DecayedLfuTracker> lfu;
    uint32_t steps = 0;
    std::vector<tier::TierKind> placement;   // [n_local]
    uint64_t promotions = 0, prob_hits = 0, hazard_violations = 0;
};

BlockReplica make_block(int n_local, const std::vector<int>& resident, int n_prob,
                        uint32_t threshold = tier::dec_promote_threshold()) {
    BlockReplica b;
    b.n_local = n_local;
    b.n_tier0 = int(resident.size());
    b.n_prob = n_prob;
    b.tier0_slot.assign(size_t(n_local), int16_t(-1));
    b.placement.assign(size_t(n_local), tier::TierKind::Tier1HostRam);
    for (size_t s = 0; s < resident.size(); ++s) {
        b.tier0_slot[size_t(resident[s])] = int16_t(s);
        b.bank.push_back(resident[s]);
        b.placement[size_t(resident[s])] = tier::TierKind::Tier0Vram;
    }
    for (int le = 0; le < n_local; ++le)
        if (le % 3 == 2 && b.tier0_slot[size_t(le)] < 0) b.placement[size_t(le)] = tier::TierKind::Tier2Nvme;
    b.bank.resize(size_t(b.n_tier0 + n_prob), -1);
    if (n_prob > 0) b.lfu.emplace(1u, uint32_t(n_local), size_t(n_prob), threshold);
    return b;
}

float expert_value(int le, int token, int slot) { return float(le * 1000 + token * 7 + slot); }

// Returns per-hit outputs (row j = value of hits[j]'s true expert); checks every slot read holds the right expert.
std::vector<float> run_block(BlockReplica& b, const std::vector<ep::EpRankHit>& hits, const std::vector<int>& caps) {
    std::vector<float> out(hits.size(), -1.0f);
    std::vector<std::function<void()>> queue;   // in-order compute queue, drained at the end
    const size_t stride = size_t(*std::max_element(caps.begin(), caps.end()));
    std::vector<int> stage(caps.size() * stride, -1);
    std::vector<bool> bank_busy(caps.size(), false);
    if (b.lfu) gd::step_dsv41_lfu(*b.lfu, b.steps);
    gd::Dsv41OffloadSplit split;
    gd::split_dsv41_offload_hits(hits.data(), int(hits.size()), b.n_local, b.tier0_slot.data(), b.n_tier0,
                                 b.lfu ? &*b.lfu : nullptr, split);
    b.prob_hits += uint64_t(split.prob_hits);
    CHECK(split.t0.size() + split.misses.size() == hits.size());
    for (size_t k = 0; k < split.t0.size(); ++k) {
        const auto h = split.t0[k];
        const int row = split.t0_rows[k];
        CHECK(h.token_idx == hits[size_t(row)].token_idx && h.weight == hits[size_t(row)].weight);
        queue.push_back([&, h, row] {
            const int le = b.bank[size_t(h.local_expert)];
            out[size_t(row)] = le >= 0 ? expert_value(le, h.token_idx, hits[size_t(row)].slot_idx) : -2.0f;
        });
    }
    std::vector<int> batch;
    std::vector<ep::EpRankHit> bh;
    std::vector<uint16_t> brows;
    size_t i = 0;
    for (int bi = 0; i < split.misses.size(); ++bi) {
        const int bank_id = bi % int(caps.size());
        i = gd::next_dsv41_offload_batch(hits.data(), split.misses, i, caps[size_t(bank_id)], batch, bh, brows);
        CHECK(!batch.empty() && int(batch.size()) <= caps[size_t(bank_id)]);
        if (bank_busy[size_t(bank_id)]) {   // bank_busy_ev: run the queue up to that bank's last reader
            for (auto& f : queue) f();
            queue.clear();
            std::fill(bank_busy.begin(), bank_busy.end(), false);
        }
        for (size_t k = 0; k < batch.size(); ++k) stage[size_t(bank_id) * stride + k] = batch[k];   // copy engine
        for (size_t k = 0; k < bh.size(); ++k) {
            const auto h = bh[k];
            const int row = brows[k];
            CHECK(batch[size_t(h.local_expert)] == hits[size_t(row)].local_expert);
            queue.push_back([&, h, row, bank_id] {
                const int le = stage[size_t(bank_id) * stride + size_t(h.local_expert)];
                out[size_t(row)] = expert_value(le, h.token_idx, hits[size_t(row)].slot_idx);
            });
        }
        for (size_t k = 0; b.lfu && k < batch.size(); ++k) {
            const uint32_t le = uint32_t(batch[k]);
            const size_t ps = gd::pick_dsv41_promotion(*b.lfu, le, b.placement[le], split.used_prob_mask);
            if (ps == kNoSlot) continue;
            if ((split.used_prob_mask >> ps) & 1u) ++b.hazard_violations;
            split.used_prob_mask |= uint64_t{1} << ps;
            ++b.promotions;
            const size_t dst = size_t(b.n_tier0) + ps, src = size_t(bank_id) * stride + k;
            queue.push_back([&, dst, src] { b.bank[dst] = stage[src]; });   // VRAM -> VRAM on the compute queue
            CHECK(b.lfu->slot_for(0, le) == ps);
        }
        bank_busy[size_t(bank_id)] = true;
    }
    for (auto& f : queue) f();
    return out;
}

int test_probation() {
    int cases = 0;
    CHECK(tier::dec_promote_threshold() == 1u);   // Wave-23J default; the .py unsets B70_MOE_DEC_PROMOTE
    const std::vector<int> two{kStage, kStage}, one{kStage};
    // Wave-23J default threshold 1: the first staged hit promotes into the LRU slot, the next call hits it.
    {
        ++cases;
        BlockReplica b = make_block(8, {0, 1}, 2);
        const auto hit = [](int token, int slot, int le) { return ep::EpRankHit{token, slot, le, 0.25f}; };
        auto& lfu = *b.lfu;
        auto out = run_block(b, {hit(0, 0, 5)}, two);
        CHECK(lfu.score(0, 5) == 1 && lfu.slot_for(0, 5) == 0 && b.promotions == 1 && b.prob_hits == 0);
        CHECK(out[0] == expert_value(5, 0, 0));
        out = run_block(b, {hit(0, 1, 5), hit(1, 0, 6)}, two);   // 5 hits probation, 6 takes the free slot 1
        CHECK(b.prob_hits == 1 && lfu.slot_for(0, 6) == 1 && b.promotions == 2);
        CHECK(out[0] == expert_value(5, 0, 1) && out[1] == expert_value(6, 1, 0));
        out = run_block(b, {hit(0, 0, 7)}, two);   // LRU (5's slot 0) is evicted for 7
        CHECK(lfu.slot_for(0, 7) == 0 && lfu.slot_for(0, 5) == kNoSlot && lfu.slot_for(0, 6) == 1);
        CHECK(out[0] == expert_value(7, 0, 0) && b.promotions == 3);
        // Both slots read by this call: the miss 4 is not promoted (hazard guard), even at threshold 1.
        out = run_block(b, {hit(0, 0, 7), hit(0, 1, 6), hit(1, 0, 4)}, two);
        CHECK(b.promotions == 3 && lfu.slot_for(0, 4) == kNoSlot && b.hazard_violations == 0);
        CHECK(out[0] == expert_value(7, 0, 0) && out[1] == expert_value(6, 0, 1) && out[2] == expert_value(4, 1, 0));
        // Tier-0 experts are never promoted.
        (void)run_block(b, {hit(0, 0, 0)}, two);
        CHECK(lfu.slot_for(0, 0) == kNoSlot && !lfu.should_promote(0, 0, tier::TierKind::Tier0Vram));
    }
    // Scenario: 8 local experts, 0 and 1 resident, 2 probation slots, explicit threshold 4 (multi-hit promotion).
    {
        ++cases;
        BlockReplica b = make_block(8, {0, 1}, 2, 4u);
        const auto hit = [](int token, int slot, int le) { return ep::EpRankHit{token, slot, le, 0.25f}; };
        auto& lfu = *b.lfu;
        (void)run_block(b, {hit(0, 0, 5), hit(1, 0, 5), hit(2, 0, 5)}, two);
        CHECK(lfu.score(0, 5) == 3 && lfu.slot_for(0, 5) == kNoSlot && b.promotions == 0);
        (void)run_block(b, {hit(0, 0, 5)}, two);   // score 4 == threshold: promoted into the empty slot 0
        CHECK(lfu.slot_for(0, 5) == 0 && b.promotions == 1);
        auto out = run_block(b, {hit(0, 1, 5), hit(0, 2, 0)}, two);
        CHECK(out[0] == expert_value(5, 0, 1) && out[1] == expert_value(0, 0, 2) && b.prob_hits == 1);
        for (int k = 0; k < 4; ++k) (void)run_block(b, {hit(k, 0, 6)}, two);
        CHECK(lfu.slot_for(0, 6) == 1 && b.promotions == 2);
        // 7 reaches the threshold while 5 is read: the LRU slot (6's) is evicted, 5's slot is untouched.
        out = run_block(b, {hit(0, 0, 5), hit(0, 1, 7), hit(1, 1, 7), hit(2, 1, 7), hit(3, 1, 7)}, two);
        CHECK(lfu.slot_for(0, 7) == 1 && lfu.slot_for(0, 6) == kNoSlot && lfu.slot_for(0, 5) == 0);
        CHECK(out[0] == expert_value(5, 0, 0) && out[1] == expert_value(7, 0, 1) && out[4] == expert_value(7, 3, 1));
        // Hazard guard: both slots read by this call -> the hot miss 4 is not promoted (no eviction of a read slot).
        const uint64_t before = b.promotions;
        out = run_block(b, {hit(0, 0, 5), hit(0, 1, 7), hit(1, 0, 4), hit(2, 0, 4), hit(3, 0, 4), hit(4, 0, 4)},
                        two);
        CHECK(b.promotions == before && lfu.slot_for(0, 4) == kNoSlot && lfu.slot_for(0, 5) == 0 &&
              lfu.slot_for(0, 7) == 1);
        CHECK(out[0] == expert_value(5, 0, 0) && out[1] == expert_value(7, 0, 1) && out[5] == expert_value(4, 4, 0));
        // Next call without 5 and 7: 4 is promoted into the LRU slot.
        (void)run_block(b, {hit(0, 0, 4)}, two);
        CHECK(lfu.slot_for(0, 4) != kNoSlot && b.promotions == before + 1);
        // Tier-0 experts are never promoted, however hot.
        for (int k = 0; k < 8; ++k) (void)run_block(b, {hit(0, 0, 1)}, two);
        CHECK(lfu.slot_for(0, 1) == kNoSlot && !lfu.should_promote(0, 1, tier::TierKind::Tier0Vram));
        // decay_half: 3 -> 1 keeps a cold expert out; step_dsv41_lfu halves exactly on the 256th call.
        BlockReplica c = make_block(8, {}, 1, 4u);
        (void)run_block(c, {hit(0, 0, 3), hit(1, 0, 3), hit(2, 0, 3)}, one);
        c.lfu->decay_half();
        CHECK(c.lfu->score(0, 3) == 1);
        (void)run_block(c, {hit(0, 0, 3), hit(1, 0, 3)}, one);
        CHECK(c.lfu->score(0, 3) == 3 && c.lfu->slot_for(0, 3) == kNoSlot);
        tier::DecayedLfuTracker t(1, 4, 1);
        uint32_t steps = 0;
        t.observe_hits(0, 2, 64);
        for (int k = 0; k < 255; ++k) gd::step_dsv41_lfu(t, steps);
        CHECK(t.score(0, 2) == 64);
        gd::step_dsv41_lfu(t, steps);
        CHECK(t.score(0, 2) == 32);
        for (int k = 0; k < 256; ++k) gd::step_dsv41_lfu(t, steps);
        CHECK(t.score(0, 2) == 16);
        // Mode switch (sync_moe_xmx_layout): every probation slot is dropped, the experts are misses again and the
        // first free slot is reused.
        for (int s = 0; s < b.n_prob; ++s) lfu.invalidate(size_t(s));
        CHECK(lfu.slot_for(0, 4) == kNoSlot && lfu.slot_for(0, 5) == kNoSlot && lfu.slot_for(0, 7) == kNoSlot);
        gd::Dsv41OffloadSplit sp;
        const std::vector<ep::EpRankHit> hv{hit(0, 0, 5), hit(0, 1, 7), hit(0, 2, 0)};
        gd::split_dsv41_offload_hits(hv.data(), 3, 8, b.tier0_slot.data(), b.n_tier0, &lfu, sp);
        CHECK(sp.misses.size() == 2 && sp.t0.size() == 1 && sp.used_prob_mask == 0 && sp.prob_hits == 0);
        CHECK(lfu.victim_slot() == 0);
        CHECK(b.hazard_violations == 0 && c.hazard_violations == 0);
    }
    // Batching: misses sorted by expert, at most cap distinct experts per batch, rows and slots preserved.
    {
        ++cases;
        std::vector<ep::EpRankHit> hits;
        for (int le = 19; le >= 0; --le) {
            hits.push_back({le % 5, 0, le, 1.0f});
            if (le % 4 == 0) hits.push_back({le % 3, 1, le, 2.0f});
        }
        std::vector<int16_t> no_t0(32, -1);
        gd::Dsv41OffloadSplit sp;
        gd::split_dsv41_offload_hits(hits.data(), int(hits.size()), 32, no_t0.data(), 0, nullptr, sp);
        CHECK(sp.misses.size() == hits.size() && sp.t0.empty());
        for (size_t k = 1; k < sp.misses.size(); ++k)
            CHECK(hits[size_t(sp.misses[k - 1])].local_expert <= hits[size_t(sp.misses[k])].local_expert);
        std::vector<int> batch;
        std::vector<ep::EpRankHit> bh;
        std::vector<uint16_t> brows;
        size_t i = 0;
        std::vector<int> sizes;
        const std::array<int, 3> caps{kStage, kStage, 5};
        size_t rows = 0;
        for (int bi = 0; i < sp.misses.size(); ++bi) {
            i = gd::next_dsv41_offload_batch(hits.data(), sp.misses, i, caps[size_t(bi % 3)], batch, bh, brows);
            sizes.push_back(int(batch.size()));
            rows += brows.size();
            for (size_t k = 0; k < bh.size(); ++k) {
                CHECK(batch[size_t(bh[k].local_expert)] == hits[brows[k]].local_expert);
                CHECK(bh[k].token_idx == hits[brows[k]].token_idx && bh[k].weight == hits[brows[k]].weight);
            }
        }
        CHECK(sizes == std::vector<int>({8, 8, 4}) && rows == hits.size());
        CHECK(throws([&] { (void)gd::next_dsv41_offload_batch(hits.data(), sp.misses, 0, 0, batch, bh, brows); }));
        const std::vector<ep::EpRankHit> bad{{0, 0, 32, 1.0f}};
        CHECK(throws([&] { gd::split_dsv41_offload_hits(bad.data(), 1, 32, no_t0.data(), 0, nullptr, sp); }));
    }
    // Random replica: every hit's output equals the all-resident value through promotions, evictions, decay and
    // 1 / 2 / 3 staging banks (kStage, plus a 5-expert borrow bank), for the shapes of 1..8-card splits, at the
    // default threshold (1) and at 4.
    {
        std::mt19937 rng(22);
        const std::vector<std::vector<int>> bank_sets{{kStage}, {kStage, kStage}, {kStage, kStage, 5}};
        for (const uint32_t threshold : {tier::dec_promote_threshold(), 4u}) {
            for (const int n_local : {384, 192, 128, 96, 77, 64, 55, 48}) {
                for (const auto& caps : bank_sets) {
                    ++cases;
                    std::vector<int> resident;
                    for (int le = 0; le < n_local; ++le)
                        if (rng() % 3 == 0) resident.push_back(le);
                    BlockReplica b = make_block(n_local, resident, 4, threshold);
                    std::vector<double> zipf(static_cast<size_t>(n_local));
                    for (int le = 0; le < n_local; ++le) zipf[size_t(le)] = 1.0 / double(1 + (le * 7919) % n_local);
                    std::discrete_distribution<int> pick(zipf.begin(), zipf.end());
                    for (int step = 0; step < 300; ++step) {
                        const int M = (step % 10 == 0) ? 64 : 1 + int(rng() % 6);
                        std::vector<ep::EpRankHit> hits;
                        for (int m = 0; m < M; ++m)
                            for (int k = 0; k < 6; ++k)
                                if (rng() % 3 == 0) hits.push_back({m, k, pick(rng), 0.5f});
                        if (hits.empty()) continue;
                        const auto out = run_block(b, hits, caps);
                        for (size_t j = 0; j < hits.size(); ++j)
                            CHECK(out[j] == expert_value(hits[j].local_expert, hits[j].token_idx, hits[j].slot_idx));
                        if (step == 150)
                            for (int s = 0; s < b.n_prob; ++s) b.lfu->invalidate(size_t(s));
                    }
                    CHECK(b.promotions > 0 && b.prob_hits > 0 && b.hazard_violations == 0);
                }
            }
        }
    }
    // Wave-23J: 20 distinct misses across 8/8/4 batches with 16 probation slots at default threshold 1 preserves
    // all 16 earlier promotions across the third batch.
    {
        ++cases;
        BlockReplica b = make_block(32, {}, 16, 1u);
        std::vector<ep::EpRankHit> hits;
        for (int m = 0; m < 20; ++m) hits.push_back({m, 0, m, 0.5f});
        const auto out = run_block(b, hits, {kStage, kStage});
        for (size_t j = 0; j < hits.size(); ++j) CHECK(out[j] == expert_value(hits[j].local_expert, int(j), 0));
        CHECK(b.promotions == 16 && b.hazard_violations == 0);
        for (int le = 0; le < 16; ++le)
            CHECK(b.lfu->slot_for(0, uint32_t(le)) != kNoSlot);
    }
    return cases;
}

// ---- 4. Staging, probation and borrow budgets; plan_dsv41_offload with the stage banks -------------------------------
int test_budgets() {
    int cases = 0;
    const uint64_t slice = 3'153'920, max_single = 3 * slice;                       // ~9 MiB IQ2-class expert
    const uint64_t bank = uint64_t(kStage) * 3 * ((slice + 255) / 256 * 256), sub_out = 512ull * 6 * 5120 * 4;
    // Wave-23J: an 8-expert bank is half the pre-23J 16-expert bank.
    CHECK(bank == 8 * 3 * ((slice + 255) / 256 * 256) && 2 * bank == 16 * 3 * ((slice + 255) / 256 * 256));
    const uint64_t ne = 6 * kGiB;
    // Two banks when they fit next to the non-expert bytes, the output buffer and one expert; else one.
    CHECK(gd::dsv41_offload_stage_banks(ne + 2 * bank + sub_out + max_single, ne, bank, sub_out, max_single) == 2);
    CHECK(gd::dsv41_offload_stage_banks(ne + 2 * bank + sub_out + max_single - 1, ne, bank, sub_out, max_single) == 1);
    CHECK(gd::dsv41_offload_stage_banks(64 * kGiB, ne, bank, sub_out, max_single, 1) == 1);
    for (const int banks : {1, 2}) {
        ++cases;
        // A 2-card style plan: two ranks with 31 GiB free, 60 GiB of experts each.
        std::array<uint64_t, 2> free{31 * kGiB, 31 * kGiB}, non{ne, ne}, full{60 * kGiB, 60 * kGiB}, st{};
        for (int r = 0; r < 2; ++r)
            st[size_t(r)] = uint64_t(gd::dsv41_offload_stage_banks(free[size_t(r)], non[size_t(r)], bank, sub_out,
                                                                   max_single, banks)) * bank + sub_out;
        tier::MemInfoSnapshot mem{uint64_t(15.5 * double(kGiB)), 11 * kGiB};
        const auto p = gd::plan_dsv41_offload(2, free.data(), non.data(), full.data(), st.data(), max_single, 0, mem,
                                              "auto");
        CHECK(p.active && p.offloads[0] && p.offloads[1]);
        CHECK(p.vram_expert[0] == free[0] - non[0] - st[0]);
        CHECK(st[0] == uint64_t(banks) * bank + sub_out);
        // A rank that only fits one bank stays plannable with one; a rank that fits none still fails closed.
        std::array<uint64_t, 1> f1{ne + bank + sub_out + max_single}, n1{ne}, e1{60 * kGiB}, s1{};
        s1[0] = uint64_t(gd::dsv41_offload_stage_banks(f1[0], n1[0], bank, sub_out, max_single)) * bank + sub_out;
        CHECK(s1[0] == bank + sub_out);
        CHECK(!throws([&] { (void)gd::plan_dsv41_offload(1, f1.data(), n1.data(), e1.data(), s1.data(), max_single,
                                                         0, mem, "0"); }));
        f1[0] -= 1;
        CHECK(throws([&] { (void)gd::plan_dsv41_offload(1, f1.data(), n1.data(), e1.data(), s1.data(), max_single, 0,
                                                        mem, "0"); }));
    }
    // Probation per block (Wave-23J): auto keeps 1 slot per block when a .xeh profile ordered Tier 0 (if that fits
    // 1/12 of the budget), and takes the largest n <= 16 within half the budget on a cold run; explicit counts are
    // clamped to 16 and to the budget, whatever has_xeh says.
    {
        ++cases;
        const auto pp = [&](int req, uint64_t budget, bool xeh) {
            return gd::dsv41_probation_per_layer(req, kLayers, max_single, budget, xeh);
        };
        const uint64_t per = uint64_t(kLayers) * max_single;   // one slot in every block
        // Wave-23K cold rule: the largest n <= 64 within 3/4 of the budget.
        const auto cold = [&](uint64_t budget) {
            return int(std::min<uint64_t>(64u, (budget / 4 * 3) / max_single / uint64_t(kLayers)));
        };
        for (const uint64_t budget : {19 * kGiB, 23 * kGiB, 25 * kGiB, 30 * kGiB}) {
            CHECK(pp(-1, budget, true) == 1);
            CHECK(pp(-1, budget, false) == cold(budget) && cold(budget) > 16);
            CHECK(gd::dsv41_probation_per_layer(-1, kLayers, max_single, budget) == cold(budget));   // default: cold
        }
        CHECK(pp(-1, 12 * per, true) == 1 && pp(-1, 12 * per - 1, true) == 0 && pp(-1, 0, true) == 0);
        for (int k = 0; k <= 64; ++k) {
            CHECK(pp(-1, 4 * uint64_t(k) * per, false) == std::min(64, 3 * k));
            if (k) CHECK(pp(-1, 4 * uint64_t(k) * per - 1, false) == std::min(64, 3 * k - 1));
        }
        CHECK(pp(-1, 34 * per, false) == cold(34 * per) && pp(-1, UINT64_MAX, false) == 64 &&
              pp(-1, UINT64_MAX, true) == 1);
        for (const bool xeh : {false, true}) {
            CHECK(pp(0, 30 * kGiB, xeh) == 0);
            CHECK(pp(16, 30 * kGiB, xeh) == 16);
            CHECK(pp(40, 30 * kGiB, xeh) == 40);
            CHECK(pp(90, 300 * kGiB, xeh) == 64);
            CHECK(pp(16, 5 * per, xeh) == 5);
            CHECK(gd::dsv41_probation_per_layer(3, kLayers, 0, 30 * kGiB, xeh) == 0);
            CHECK(gd::dsv41_probation_per_layer(-1, 0, max_single, 30 * kGiB, xeh) == 0);
        }
        // plan_tiers accepts every count the helper returns.
        for (const bool xeh : {false, true})
            for (const uint64_t budget : {7 * per, 12 * per, 19 * per})
                for (const int req : {-1, 2, 16}) {
                    const int n = pp(req, budget, xeh);
                    std::vector<tier::ExpertDesc> d;
                    for (int il = 0; il < kLayers; ++il)
                        for (int le = 0; le < 20; ++le) {
                            const uint64_t o = (uint64_t(il) * 20 + uint64_t(le)) * max_single;
                            d.push_back({uint32_t(il), uint32_t(le), {0, o, slice}, {0, o + slice, slice},
                                         {0, o + 2 * slice, slice}, gd::dsv41_offload_hotness(0, 20, le)});
                        }
                    CHECK(!throws([&] { (void)tier::plan_tiers(d, budget, 0, size_t(kLayers) * size_t(n)); }));
                }
    }
    // Borrow bank: as many experts as the two [chunk, 32768] FP32 buffers hold (gate + up in q, down in attn), at
    // least 4, at most max_slots (the graph passes kOffloadStageSlots). A 512-row chunk holds 10 IQ2-class experts; a
    // 64-row chunk none.
    {
        ++cases;
        const auto ref = [](size_t q, size_t a, size_t gb, size_t ub, size_t db, int mx) {
            int best = 0;
            for (int c = 1; c <= mx; ++c)
                if (((size_t(c) * gb + 255) & ~size_t(255)) + size_t(c) * ub <= q && size_t(c) * db <= a) best = c;
            return best >= 4 ? best : 0;
        };
        const size_t buf512 = 512ull * 32768 * 4, buf64 = 64ull * 32768 * 4;
        CHECK(gd::dsv41_borrow_slots(buf512, buf512, slice, slice, slice, 16) == 10);
        CHECK(gd::dsv41_borrow_slots(buf64, buf64, slice, slice, slice, 16) == 0);
        CHECK(gd::dsv41_borrow_slots(buf64, buf64, slice / 8, slice / 8, slice / 8, 16) == 10);
        CHECK(gd::dsv41_borrow_slots(buf512, buf512, slice / 4, slice / 4, slice / 4, 16) == 16);
        for (const size_t q : {buf64, buf512 / 3, buf512})
            for (const size_t sl : {slice / 8, slice / 4, slice / 2, slice, slice + 77})
                CHECK(gd::dsv41_borrow_slots(q, q / 2, sl, sl + 13, sl, 16) == ref(q, q / 2, sl, sl + 13, sl, 16));
        CHECK(gd::dsv41_borrow_slots(4 * slice, 4 * slice, slice, slice, slice, 16) == 0);
        CHECK(gd::dsv41_borrow_slots(buf512, buf512, 0, slice, slice, 16) == 0);
        const size_t exact4 = ((4 * slice + 255) & ~size_t(255)) + 4 * slice;
        CHECK(gd::dsv41_borrow_slots(exact4, 4 * slice, slice, slice, slice, 16) == 4);
        CHECK(gd::dsv41_borrow_slots(exact4 - 1, 4 * slice, slice, slice, slice, 16) == 0);
        // The graph's cap (kStage = 8): a 512-row chunk borrows 8 IQ2-class experts, 4 is still the minimum.
        CHECK(gd::dsv41_borrow_slots(buf512, buf512, slice, slice, slice, kStage) == kStage);
        CHECK(gd::dsv41_borrow_slots(buf64, buf64, slice / 8, slice / 8, slice / 8, kStage) == kStage);
        CHECK(gd::dsv41_borrow_slots(exact4, 4 * slice, slice, slice, slice, kStage) == 4);
        CHECK(gd::dsv41_borrow_slots(exact4 - 1, 4 * slice, slice, slice, slice, kStage) == 0);
        for (const size_t q : {buf64, buf512 / 3, buf512})
            for (const size_t sl : {slice / 8, slice / 4, slice / 2, slice, slice + 77}) {
                const int c = gd::dsv41_borrow_slots(q, q / 2, sl, sl + 13, sl, kStage);
                CHECK(c == ref(q, q / 2, sl, sl + 13, sl, kStage) && c <= kStage && (c == 0 || c >= 4));
            }
    }
    return cases;
}

// ---- 5. Offload-aware DSpark cutoffs -----------------------------------------------------------------------------------
int test_pmin() {
    int cases = 0;
    using ds::resolve_offload_pmin;
    ++cases;
    CHECK(!resolve_offload_pmin(1.0f, true, false).active && !resolve_offload_pmin(0.99f, true, false).active);
    CHECK(!resolve_offload_pmin(std::nanf(""), true, false).active);
    // Wave-23I bands (the full table and override matrix: test_dsv41_w23i_offload_pmin_cpu.cpp).
    auto r = resolve_offload_pmin(0.989f, true, false);
    CHECK(r.active && r.lossless == 0.55f && r.balanced == 0.55f);
    r = resolve_offload_pmin(0.55f, true, false);
    CHECK(r.active && r.lossless == 0.55f && r.balanced == 0.55f);
    r = resolve_offload_pmin(0.549f, true, false);
    CHECK(r.active && r.lossless == 0.55f && r.balanced == 0.55f);
    r = resolve_offload_pmin(0.0f, true, false);
    CHECK(r.active && r.lossless == 0.75f && r.balanced == 0.75f);
    // Wave-23J heavy-mid / moderate edge at 0.65 (was 0.62): 6x UD-Q3_K_XL near 0.625 stays heavy-mid.
    for (const float f : {0.62f, 0.625f, 0.649f, std::nextafter(0.65f, 0.0f)}) {
        r = resolve_offload_pmin(f, true, false);
        CHECK(r.active && r.lossless == 0.55f && r.balanced == 0.55f && r.cum_p_min == 0.55f && r.min_nd == 0);
    }
    for (const float f : {0.65f, std::nextafter(0.65f, 1.0f), 0.667f}) {
        r = resolve_offload_pmin(f, true, false);
        CHECK(r.active && r.lossless == 0.55f && r.balanced == 0.55f && r.cum_p_min == 0.0f && r.min_nd == 1);
    }
    CHECK(!resolve_offload_pmin(0.3f, false, false).active);
    r = resolve_offload_pmin(0.3f, true, true);   // user cutoffs keep lossless / balanced; cum_p_min / min_nd apply
    CHECK(r.active && !r.set_cutoffs && r.set_cum_p_min && r.set_min_nd);
    r = resolve_offload_pmin(0.3f, true, false, "0.7", "");
    CHECK(r.active && r.lossless == 0.7f && r.balanced == 0.75f);
    r = resolve_offload_pmin(0.7f, true, false, nullptr, "0.25");
    CHECK(r.active && r.lossless == 0.55f && r.balanced == 0.25f);
    CHECK(throws([] { (void)resolve_offload_pmin(0.3f, true, false, "1.5", nullptr); }));
    CHECK(throws([] { (void)resolve_offload_pmin(0.3f, true, false, nullptr, "x"); }));
    // ConfidenceStats: user cutoffs are detected; set_base_cutoffs moves lossless / balanced only.
    ++cases;
    ds::ConfidenceStats<5> plain(5, false, nullptr, nullptr, nullptr);
    CHECK(!plain.user_cutoffs() && plain.cutoff(false) == 0.50f && plain.cutoff(true) == 0.30f);
    const float speed = plain.cutoff_for_mode(2);
    plain.set_base_cutoffs(0.62f, 0.50f);
    CHECK(plain.cutoff(false) == 0.62f && plain.cutoff(true) == 0.50f && plain.cutoff_for_mode(2) == speed);
    plain.set_quality_mode(1);
    CHECK(plain.effective_p_min() == 0.50f);
    CHECK(ds::ConfidenceStats<5>(5, false, "0.4", nullptr, nullptr).user_cutoffs());
    CHECK(ds::ConfidenceStats<5>(5, false, nullptr, "0.6", nullptr).user_cutoffs());
    CHECK(!ds::ConfidenceStats<5>(5, false, "", nullptr, nullptr).user_cutoffs());
    CHECK(!ds::ConfidenceStats<5>(5, false, nullptr, nullptr, "0.9").user_cutoffs());
    return cases;
}

// ---- 6. Dsv41EpComm rank workers: exceptions, one thread per rank queue, parallel exchange replica ------------------
thread_local bool tls_verify = false;   // stands in for dispatch_m's VerifyScope flag

struct RankGuard {
    std::array<std::atomic<int>, ep::kMaxEpRanks> busy{};   // threads inside a rank's queue right now
    std::atomic<int> violations{0};
    void enter(int r) {
        if (busy[size_t(r)].fetch_add(1) != 0) ++violations;
    }
    void leave(int r) { busy[size_t(r)].fetch_sub(1); }
};

int test_pool() {
    int cases = 0;
    ep::EpRankWorkerPool pool;
    CHECK(pool.size() == 0);
    CHECK(throws([&] { pool.start(8); }) && throws([&] { pool.start(-1); }));
    pool.start(7);
    CHECK(pool.size() == 7);
    // Every dispatched rank runs exactly once per generation, concurrently with the caller, one thread per rank.
    {
        ++cases;
        RankGuard g;
        std::mt19937 rng(5);
        std::array<std::atomic<int>, ep::kMaxEpRanks> runs{};
        for (int gen = 0; gen < 400; ++gen) {
            const int owner = int(rng() % 8);
            std::vector<int> peers;
            for (int r = 0; r < 8; ++r)
                if (r != owner && rng() % 4) peers.push_back(r);
            std::array<int, ep::kMaxEpRanks> before{};
            for (int r = 0; r < 8; ++r) before[size_t(r)] = runs[size_t(r)].load();
            std::atomic<int> started{0};
            const bool wait_for_peers = gen % 8 == 0 && !peers.empty();
            auto fn = [&](int r) {
                g.enter(r);
                ++started;
                ++runs[size_t(r)];
                std::this_thread::yield();
                g.leave(r);
            };
            bool caller_ran = false;
            pool.run(peers.data(), int(peers.size()), fn, [&] {
                g.enter(owner);
                caller_ran = true;
                if (wait_for_peers) {   // only completes if the peers run while the caller is still inside
                    const auto t0 = std::chrono::steady_clock::now();
                    while (started.load() < int(peers.size()) &&
                           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10))
                        std::this_thread::yield();
                    CHECK(started.load() == int(peers.size()));
                }
                g.leave(owner);
            });
            CHECK(caller_ran);
            for (int r = 0; r < 8; ++r) {
                const bool dispatched = std::find(peers.begin(), peers.end(), r) != peers.end();
                CHECK(runs[size_t(r)].load() == before[size_t(r)] + (dispatched ? 1 : 0));
            }
        }
        CHECK(g.violations.load() == 0);
    }
    // Exceptions: every rank still finishes; the caller's wins, else the lowest dispatch index's.
    {
        ++cases;
        const std::array<int, 7> peers{1, 2, 3, 4, 5, 6, 7};
        std::atomic<int> done{0};
        auto fn = [&](int r) {
            if (r == 3 || r == 6) throw std::runtime_error("rank " + std::to_string(r));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            ++done;
        };
        std::string what;
        try {
            pool.run(peers.data(), 7, fn, [] {});
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        CHECK(what == "rank 3" && done.load() == 5);
        done = 0;
        what.clear();
        try {
            pool.run(peers.data(), 7, fn, [] { throw std::logic_error("owner"); });
        } catch (const std::logic_error& e) {
            what = e.what();
        } catch (...) {
            what = "other";
        }
        CHECK(what == "owner" && done.load() == 5);
        // The pool is reusable after exceptions; count 0 runs only the caller; too many ranks is rejected.
        std::atomic<int> ok{0};
        auto fine = [&](int) { ++ok; };
        pool.run(peers.data(), 7, fine, [] {});
        CHECK(ok.load() == 7);
        bool caller = false;
        pool.run(peers.data(), 0, fine, [&] { caller = true; });
        CHECK(caller && ok.load() == 7);
        const std::array<int, 8> eight{0, 1, 2, 3, 4, 5, 6, 7};
        CHECK(throws([&] { pool.run(eight.data(), 8, fine, [] {}); }));
    }
    // Thread-local dispatch state: a fresh worker sees the default, so Dsv41EpComm mirrors the caller's.
    {
        ++cases;
        tls_verify = true;
        const std::array<int, 3> peers{1, 2, 3};
        std::atomic<int> unmirrored{0}, mirrored{0};
        const bool caller_mode = tls_verify;
        auto fn = [&](int) {
            if (!tls_verify) ++unmirrored;
            const bool prev = tls_verify;
            tls_verify = caller_mode;   // == Dsv41EpComm::ThreadModeScope
            if (tls_verify) ++mirrored;
            tls_verify = prev;
        };
        pool.run(peers.data(), 3, fn, [] {});
        CHECK(unmirrored.load() == 3 && mirrored.load() == 3);
        tls_verify = false;
    }
    pool.stop();
    pool.stop();
    CHECK(pool.size() == 0);
    pool.start(3);
    CHECK(pool.size() == 3);
    return cases;
}

// CPU replica of Dsv41EpComm::exchange_impl's N-rank path: fanout (all readers enqueued, then all waited), peers on
// the pool while the caller runs the shared expert and the owner's experts, drain, gather, ordered combine.
struct SimQueue {
    std::deque<std::function<void()>> ops;
    void submit(std::function<void()> f) { ops.push_back(std::move(f)); }
    void wait() {
        while (!ops.empty()) {
            auto f = std::move(ops.front());
            ops.pop_front();
            f();
        }
    }
};

float expert_row(int ge, const float* x, int col) {
    // A deterministic, rounding-sensitive per-expert function of the token row.
    return std::fma(x[col], 1.0f + float(ge) * 0.001f, float((ge * 131 + col) % 97) * 0.01f);
}

std::vector<float> exchange_replica(const ep::Dsv41PlacementPlan& plan, int owner, int M, int D,
                                    const std::vector<int32_t>& ids, const std::vector<float>& w,
                                    const std::vector<float>& x, ep::EpRankWorkerPool* pool, RankGuard& g) {
    const int n = plan.n_ranks;
    const auto rp = ep::build_epn_route_plan(plan, ids.data(), w.data(), M, false);
    std::vector<SimQueue> q(static_cast<size_t>(n));
    std::vector<std::vector<float>> xr(static_cast<size_t>(n)), hit(static_cast<size_t>(n));
    std::vector<float> shexp(size_t(M) * size_t(D)), gather(size_t(M) * 6 * size_t(D), 0.0f), out(size_t(M) * size_t(D));
    const auto active = [&](int r) { return !rp.rank_hits[size_t(r)].empty(); };
    // fanout: enqueue every reader's copy, then wait every reader
    for (int r = 0; r < n; ++r)
        if (r != owner && active(r)) q[size_t(r)].submit([&, r] { xr[size_t(r)] = x; });
    for (int r = 0; r < n; ++r)
        if (r != owner && active(r)) q[size_t(r)].wait();
    const auto run_rank = [&](int r) {
        g.enter(r);
        const auto& hits = rp.rank_hits[size_t(r)];
        const std::vector<float>& xs = r == owner ? x : xr[size_t(r)];
        hit[size_t(r)].assign(hits.size() * size_t(D), 0.0f);
        q[size_t(r)].submit([&, r] {
            const auto& hs = rp.rank_hits[size_t(r)];
            for (size_t j = 0; j < hs.size(); ++j) {
                const int ge = plan.target_exp_offset[size_t(r)] + hs[j].local_expert;
                for (int c = 0; c < D; ++c)
                    hit[size_t(r)][j * size_t(D) + size_t(c)] =
                        hs[j].weight * expert_row(ge, xs.data() + size_t(hs[j].token_idx) * size_t(D), c);
            }
        });
        g.leave(r);
    };
    const auto owner_work = [&] {
        g.enter(owner);
        q[size_t(owner)].submit([&] {
            for (size_t i = 0; i < shexp.size(); ++i) shexp[i] = x[i] * 0.5f - 0.125f;
        });
        g.leave(owner);
        if (active(owner)) run_rank(owner);
    };
    std::array<int, ep::kMaxEpRanks> peers{};
    int n_peers = 0;
    for (int r = 0; r < n; ++r)
        if (r != owner && active(r)) peers[size_t(n_peers++)] = r;
    if (pool && n_peers > 0 && n_peers <= pool->size()) {
        auto peer_work = [&](int r) { run_rank(r); };
        pool->run(peers.data(), n_peers, peer_work, owner_work);
    } else {
        owner_work();
        for (int i = 0; i < n_peers; ++i) run_rank(peers[size_t(i)]);
    }
    for (auto& qq : q) qq.wait();
    for (int r = 0; r < n; ++r) {
        if (!active(r)) continue;
        ep::visit_ep6_gather_copies(rp.rank_hits[size_t(r)], true, [&](size_t j, size_t slot, size_t count) {
            std::memcpy(gather.data() + slot * size_t(D), hit[size_t(r)].data() + j * size_t(D),
                        count * size_t(D) * sizeof(float));
        });
    }
    ep::combine_ep6_slots_cpu(gather.data(), shexp.data(), out.data(), M, D);
    return out;
}

int test_exchange_replica() {
    int cases = 0;
    ep::EpRankWorkerPool pool;
    pool.start(7);
    RankGuard g;
    std::mt19937 rng(41);
    constexpr int D = 96;
    for (int n = 1; n <= 8; ++n) {
        const auto plan = ep::Dsv41PlacementPlan::make_uniform(n);
        const auto one = ep::Dsv41PlacementPlan::make_uniform(1);
        for (const int M : {1, 6, 33}) {
            ++cases;
            std::vector<int32_t> ids(size_t(M) * 6);
            std::vector<float> w(size_t(M) * 6), x(size_t(M) * size_t(D));
            for (auto& v : x) v = std::uniform_real_distribution<float>(-2.0f, 2.0f)(rng);
            for (int m = 0; m < M; ++m) {
                std::set<int> used;
                for (int k = 0; k < 6; ++k) {
                    int e;
                    do e = int(rng() % kExperts); while (!used.insert(e).second);
                    ids[size_t(m) * 6 + size_t(k)] = e;
                    w[size_t(m) * 6 + size_t(k)] = std::uniform_real_distribution<float>(0.01f, 1.0f)(rng);
                }
            }
            const int owner = int(rng() % uint32_t(n));
            const auto par = exchange_replica(plan, owner, M, D, ids, w, x, &pool, g);
            const auto seq = exchange_replica(plan, owner, M, D, ids, w, x, nullptr, g);
            const auto ref = exchange_replica(one, 0, M, D, ids, w, x, nullptr, g);
            CHECK(std::memcmp(par.data(), seq.data(), par.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(par.data(), ref.data(), par.size() * sizeof(float)) == 0);
        }
    }
    CHECK(g.violations.load() == 0);
    return cases;
}

}  // namespace

int main() {
    const int striping = test_tier0_striping();
    const int xeh = test_xeh();
    const int probation = test_probation();
    const int budgets = test_budgets();
    const int pmin = test_pmin();
    const int pool = test_pool();
    const int exchange = test_exchange_replica();
    std::printf("W22V_OFFLOAD_VELOCITY_CPU striping_cases=%d xeh_cases=%d probation_cases=%d budget_cases=%d "
                "pmin_cases=%d pool_cases=%d exchange_cases=%d checks=%ld failures=%d\n",
                striping, xeh, probation, budgets, pmin, pool, exchange, g_checks, g_fail);
    return g_fail ? 1 : 0;
}
