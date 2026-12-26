// Wave-25D host policies and snapshot protocol. Run from the checkout root or arcane/.
#include "../src/models/deepseek41_graph.hpp"
#include "../src/models/dsv41_wide_cache_api.hpp"
#include "../include/runtime/prefix_lcp_tracker.hpp"
#include "../include/runtime/xe2_host_cache.hpp"

#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace b70::dsv41_graph_detail;
using b70::PrefixLcpTracker;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("failed: " #expr); } while (false)

static_assert(kMaxWideSlots == 128);
static_assert(std::is_same_v<decltype(b70::dsv41_supports_wide_prefix_cache),
                             bool(const b70::ModelGraphBase*) noexcept>);
static_assert(std::is_same_v<decltype(b70::dsv41_restore_wide_slot_prefix),
                             bool(b70::ModelGraphBase*, int, const int32_t*, int, int, int&, int&)>);

void arguments() {
    constexpr int ctx = 256, vocab = 129280;
    std::array<int32_t, kMaxWideSlots> tokens{}, slots{}, pos{};
    std::vector<int> current(kMaxWideSlots);
    std::iota(current.begin(), current.end(), 1);
    for (int m = 0; m < kMaxWideSlots; ++m) {
        slots[m] = kMaxWideSlots - 1 - m;
        pos[m] = current[slots[m]];
        tokens[m] = m % 2 ? vocab - 1 : 0;
    }
    auto valid = [&](int B, int capacity = kMaxWideSlots) {
        return dsv41_wide_args_error(capacity, tokens.data(), slots.data(), pos.data(), B,
                                     current, ctx, vocab).empty();
    };
    for (int B = 1; B <= kMaxWideSlots; ++B) CHECK(valid(B));
    CHECK(!valid(0) && !valid(kMaxWideSlots + 1));
    pos[1] = 0; // Only the second row starts a fresh request.
    CHECK(valid(2));
    slots[1] = slots[0];
    CHECK(!valid(2));
    slots[1] = -1;
    CHECK(!valid(2));
    slots[1] = kMaxWideSlots;
    CHECK(!valid(2));
    slots[1] = 1;
    pos[1] = current[1] + 1;
    CHECK(!valid(2));
    pos[1] = -1;
    CHECK(!valid(2));
    current[1] = pos[1] = ctx;
    CHECK(!valid(2));
    current[1] = pos[1] = ctx - 1;
    CHECK(valid(2));
    tokens[1] = vocab;
    CHECK(!valid(2));
    tokens[1] = -1;
    CHECK(!valid(2));
    slots[0] = pos[0] = 0;
    CHECK(valid(1, 2) && !valid(1, 1));
    CHECK(!dsv41_wide_args_error(16, nullptr, slots.data(), pos.data(), 1, current, ctx, vocab).empty());
    CHECK(!dsv41_wide_args_error(16, tokens.data(), nullptr, pos.data(), 1, current, ctx, vocab).empty());
    CHECK(!dsv41_wide_args_error(16, tokens.data(), slots.data(), nullptr, 1, current, ctx, vocab).empty());
    CHECK(!dsv41_wide_args_error(16, tokens.data(), slots.data(), pos.data(), 1, {}, ctx, vocab).empty());
    for (int n = 2; n <= kMaxWideSlots; ++n) {
        for (int m = 0; m < n; ++m) {
            slots[m] = n - m - 1;
            pos[m] = current[slots[m]];
            tokens[m] = m;
        }
        CHECK(valid(n, n) && !valid(n + 1, n));
    }
}

void repetition() {
    using Tokens = std::vector<int32_t>;
    const Tokens committed{4, 3, 2, 1}, after{4, 3, 2, 1, 0};
    Tokens w, wc;
    for (int n : {-1, 0, 1, 2, 5, 6}) {
        dsv41_repetition_history(w, committed, n, 0);
        dsv41_repetition_history(wc, after, n, -1);
        const size_t keep = n < 0 ? after.size() : std::min(after.size(), size_t(n));
        CHECK(w == wc && w == Tokens(after.end() - keep, after.end()));
    }
    dsv41_repetition_history(w, {}, 2, 91);
    CHECK(w == Tokens{91});
}

void policies() {
    constexpr int saved = 64, hint = saved + PrefixLcpTracker::kMinGainTokens;
    constexpr int len = hint + PrefixLcpTracker::kMinTailTokens;
    CHECK(dsv41_wide_lcp_target(0, saved, len, hint, hint, 256, true) == hint);
    CHECK(dsv41_wide_lcp_target(0, saved, len, hint + 1, hint, 256, true) == 0);
    CHECK(dsv41_wide_lcp_target(0, saved + 1, len, 16, hint, 256, true) == 0);
    CHECK(dsv41_wide_lcp_target(0, saved, len - 1, 16, hint, 256, true) == 0);
    CHECK(dsv41_wide_lcp_target(0, 0, 2, 16, hint, 256, true) == 0);
    CHECK(dsv41_wide_lcp_target(0, saved, len, 16, hint, 256, false) == 0);
    CHECK(dsv41_wide_lcp_target(0, saved, len, 16, hint, hint, true) == 0);
    CHECK(dsv41_wide_lcp_target(96, 0, len, 16, hint, 256, true) == hint);
    CHECK(dsv41_wide_lcp_target(96, 0, len, 16, 80, 256, true) == 96);
    CHECK(dsv41_wide_lcp_target(96, 0, len, 16, 0, 256, true) == 96);

    CHECK(dsv41_should_clear_slot_lcp_on_pos0(false, 0));
    CHECK(dsv41_should_clear_slot_lcp_on_pos0(false, saved));
    CHECK(!dsv41_should_clear_slot_lcp_on_pos0(true, 0));
    CHECK(dsv41_should_clear_slot_lcp_on_pos0(true, saved));

    constexpr size_t per_slot = (size_t{1} << 30) + 317;
    for (int slots : {1, 8, 16})
        CHECK(dsv41_wide_cache_bytes_estimate(per_slot, slots) == per_slot * size_t(slots));
}

void cross_slot_cache() {
    CHECK(setenv("B70_HOST_CACHE_LCP", "1", 1) == 0);
    const bool enabled = b70::host_cache_lcp_enabled();
    CHECK(enabled);
    PrefixLcpTracker tracker;
    using Tokens = std::vector<int32_t>;
    Tokens a(200);
    std::iota(a.begin(), a.end(), 0);
    Tokens b = a;
    ++b[137]; // Exercise an odd-length checkpoint with no greedy next token.
    tracker.record(a.data(), a.size());
    b70::HostCacheKey key{};
    b70::HostPrefixCache cache(true, 4); // Two snapshots with one marker byte per rank.
    const size_t planned = tracker.plan_checkpoint(b.data(), b.size(), 0, cache.min_tokens(), enabled);
    const size_t target = dsv41_wide_lcp_target(planned, 0, b.size(), cache.min_tokens(), 128, 256, enabled);
    CHECK(target == 137);
    tracker.record(b.data(), b.size());

    struct Slot {
        Tokens history;
        std::array<uint8_t, 2> ranks{};
    };
    Slot first{Tokens(b.begin(), b.begin() + target), {1, 2}}, second{a, {3, 4}};
    auto save = [&](const Slot& slot, int next, size_t protect) {
        const auto& ids = slot.history;
        CHECK(cache.prepare_slot(key, ids.data(), ids.size(), slot.ranks.size(), next, protect));
        b70::HostCacheEntry entry;
        entry.key = key;
        entry.tokens = ids;
        entry.next_tok = next;
        for (uint8_t marker : slot.ranks) {
            auto& blob = entry.rank_blobs.emplace_back();
            blob.resize(1);
            blob.data()[0] = marker;
        }
        CHECK(cache.insert(std::move(entry), protect));
        CHECK(cache.used_bytes() <= cache.max_bytes());
    };
    auto restore = [&](Slot& slot, const Tokens& ids) -> size_t {
        const auto* hit = cache.find_longest_prefix(key, ids.data(), ids.size() - 1, true, true);
        if (!hit) return 0;
        slot.history = hit->tokens;
        CHECK(hit->rank_blobs.size() == slot.ranks.size());
        for (size_t i = 0; i < slot.ranks.size(); ++i)
            slot.ranks[i] = hit->rank_blobs[i].data()[0];
        return slot.history.size();
    };
    save(first, -1, 0);
    save(second, 42, 0);
    first = {b, {5, 6}};
    save(first, 43, target); // Promote the LRU checkpoint and evict the full A entry.
    CHECK(cache.evictions() == 1 && cache.entry_count() == 2);
    Tokens longer_a = a;
    longer_a.push_back(42);
    CHECK(restore(second, longer_a) == target);
    CHECK(second.ranks[0] == 1 && second.ranks[1] == 2);
    CHECK(second.history == Tokens(a.begin(), a.begin() + target));
    CHECK(first.history == b && first.ranks[0] == 5);
    CHECK(restore(second, Tokens(a.begin(), a.begin() + target)) == 0);
    CHECK(restore(second, Tokens(a.begin(), a.begin() + target + 1)) == target);
    CHECK(restore(second, b) == target); // WR must leave at least one token for WC.
    b.push_back(43);
    CHECK(restore(second, b) == 200);
    CHECK(second.history == first.history && second.ranks == first.ranks);
    ++key.quality_mode;
    CHECK(restore(second, b) == 0);
}

std::string source(const char* name) {
    namespace fs = std::filesystem;
    for (auto root : {fs::path(__FILE__).parent_path().parent_path(), fs::path("arcane"), fs::path(".")}) {
        std::ifstream in(root / "src/models" / name);
        if (!in) continue;
        std::string text(std::istreambuf_iterator<char>{in}, {});
        std::erase_if(text, [](unsigned char c) { return std::isspace(c); });
        return text;
    }
    throw std::runtime_error(std::string("missing source file ") + name);
}

void contracts() {
    const auto api = source("dsv41_wide_cache_api.hpp");
    const auto tu = source("mla_moe_tu.cpp");
    const auto graph = source("deepseek41_graph.hpp");
    CHECK(api.find("#include<cstdint>") != api.npos);
    CHECK(api.find("#include", api.find("#include") + 1) == api.npos);
    CHECK(tu.find("#include\"dsv41_wide_cache_api.hpp\"") != tu.npos);
    for (auto name : {"dsv41_supports_wide_prefix_cache(", "dsv41_restore_wide_slot_prefix("})
        CHECK(api.find(name) != api.npos && tu.find(name) != tu.npos);
    CHECK(tu.find("dynamic_cast<constDeepSeek41Graph*>") != tu.npos);
    CHECK(tu.find("dynamic_cast<DeepSeek41Graph*>") != tu.npos);
    CHECK(graph.find("head_cap=std::max(size_t(kVerifyMax),size_t(wide_slots_))") != graph.npos);
    CHECK(graph.find("rows=std::min(M,head_cap)") != graph.npos);
    CHECK(graph.find("rk.tree_pos_dev=I(std::max(kVerifyMax,wide_slots_))") != graph.npos);
    CHECK(graph.find("tree_pos=(verify_tree_active_||wide_step_active_)?rk.tree_pos_dev:nullptr") != graph.npos);
    CHECK(graph.find("n_blocks=wide_step_active_?kLayers:cone_blocks(") != graph.npos);
    CHECK(graph.find("run_forward(tokens,B,head_rows,false)") != graph.npos);
    for (auto name : {"wqb_rope_eligible=", "wqb_rope_q6k_eligible=", "wqb_q8p_pf_rope="}) {
        const auto start = graph.find(std::string("constbool") + name);
        CHECK(start != graph.npos);
        const auto hit = graph.find("!wide_step_active_", start);
        const auto semi = graph.find(';', start);
        CHECK(hit != graph.npos && semi != graph.npos && hit < semi);
    }
}
} // namespace

int main() {
    arguments();
    repetition();
    policies();
    cross_slot_cache();
    contracts();
    std::puts("W25D_DSV41_WIDE_CPU_PASS");
}
