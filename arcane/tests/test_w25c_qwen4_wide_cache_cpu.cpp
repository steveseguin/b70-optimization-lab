// Standalone C++20 host test. Run from the checkout root or the arcane directory.
#include "../include/runtime/prefix_lcp_tracker.hpp"
#include "../include/runtime/xe2_host_cache.hpp"
#include "../src/models/qwen4_dflash2_host.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string_view>

namespace {
using b70::PrefixLcpTracker;
using b70::qdf2::WIN;

std::string source(const char* name) {
    namespace fs = std::filesystem;
    for (auto root : {fs::path(__FILE__).parent_path().parent_path(), fs::path("arcane"), fs::path(".")}) {
        std::ifstream in(root / name);
        if (in) return {std::istreambuf_iterator<char>(in), {}};
    }
    throw std::runtime_error(std::string("missing source file ") + name);
}

void contracts() {
    auto api = source("src/models/qwen4_wide_cache_api.hpp");
    auto tu = source("src/models/qwen4_tu.cpp");
    auto engine = source("tools/b70_engine.cpp");
    auto graph = source("src/models/qwen4_graph.hpp");
    auto require = [](std::string_view text, std::string_view needle) {
        auto pos = text.find(needle);
        if (pos == text.npos) throw std::runtime_error("missing " + std::string(needle));
        return pos;
    };
    require(api, "#include <cstdint>");
    assert(api.find("#include", api.find("#include") + 1) == api.npos);
    require(api, "struct WidePrefixRestoreResult");
    for (auto name : {"qwen4_supports_wide_prefix_cache", "qwen4_restore_wide_slot_prefix"}) {
        require(api, name);
        require(tu, name);
        require(engine, name);
    }
    require(tu, "qwen4_wide_cache_api.hpp");
    require(engine, "qwen4_wide_cache_api.hpp");
    require(engine, "wide_cache=%d");
    require(engine, R"(cmd == "WR")");
    require(engine, R"(cmd == "WR" || cmd == "FK" || cmd == "WS") && json_state->active())");
    require(engine, "@@WROK %d %d %.2f");
    require(engine, "@@ERR no_wide_cache");

    require(graph, R"(env_flag("B70_QWEN4_WIDE_HOST_CACHE", true))");
    require(graph, "find_longest_prefix(key, tokens, static_cast<size_t>(n - 1)");
    require(graph, "hint <= len - PrefixLcpTracker::kMinTailTokens");
    require(graph, "saved + PrefixLcpTracker::kMinGainTokens");
    require(graph, "ensure_vmm_kv_rank(r, slot, pos)");
    for (auto field : {"k_f16", "v_f16", "k_q8", "v_q8", "k_sc", "v_sc"})
        require(graph, std::string("lw.") + field + " + kv_slot_off");
    require(graph, "rk.d_wide_mtp_h + static_cast<size_t>(slot) * hc_dim");
    require(graph, "L.ring_k + ring_off");
    require(graph, "L.ring_v + ring_off");
    require(graph, "keep_from = std::min(keep_from, std::max(0, slot_lcp_target[slot] - qdf2::WIN))");
    auto hint = graph.substr(require(graph, "void hint_wide_prefill_end("));
    assert(require(hint, "clamp_df2_checkpoint_window(slot)") < require(hint, "void prepare_wide_df2_slot("));
    auto wc = graph.substr(require(graph, "int32_t slot_chunk_pass_xmx("));
    assert(require(wc, "clamp_df2_checkpoint_window(slot)") < require(wc, "df2_skip = std::clamp"));
    assert(require(wc, "valid_from = pos + df2_skip") < require(wc, "save_slot_host_snapshot(slot, -1, 0)"));
    require(wc, "pos == 0 && !(slot_lcp_armed[slot] && slot_lcp_saved[slot] == 0)");
    require(wc, "new_pos == slot_lcp_target[slot]");
    require(graph, "has_ple && first_ple_layer_ > 0");
    require(graph, "ple_wait_layer = first_ple_layer_ - 1");
    require(graph, "defer_l0_inline_tp = (l == ple_wait_layer)");
    require(graph, "l == ple_wait_layer && tp == 1");
    require(graph, "l == ple_wait_layer && tp > 1");
    const auto pipeline = require(graph, "l == first_ple_layer_ && defer_ple_to_l0");
    require(std::string_view(graph).substr(pipeline + 1), "l == first_ple_layer_ && defer_ple_to_l0");
}

// Model the scheduler's hint independently, using remaining lengths to avoid unsigned underflow.
size_t checkpoint(int hint, size_t n, size_t restored = 0, size_t minimum = 16,
                  bool enabled = true, size_t planned = 0, int ctx = 8192) {
    if (!enabled) return 0;
    if (hint <= 0 || hint >= ctx) return planned;
    const auto h = static_cast<size_t>(hint);
    if (h < minimum || h < restored || h - restored < PrefixLcpTracker::kMinGainTokens ||
        h > n || n - h < PrefixLcpTracker::kMinTailTokens) return planned;
    return std::max(h, planned);
}

void hints_and_hits() {
    assert(checkpoint(0, 96) == 0 && checkpoint(-1, 96) == 0);
    assert(checkpoint(64, 2) == 0 && checkpoint(64, 15) == 0);
    assert(checkpoint(63, 80) == 0 && checkpoint(64, 80) == 64 && checkpoint(65, 80) == 0);
    assert(checkpoint(128, 144, 65) == 0 && checkpoint(128, 144, 64) == 128);
    assert(checkpoint(128, 144, 0, 129) == 0 && checkpoint(128, 144, 0, 128) == 128);
    assert(checkpoint(100, 120, 0, 1, true, 0, 100) == 0);
    assert(checkpoint(100, 120, 0, 1, false) == 0);

    std::vector<int32_t> ids(320);
    std::iota(ids.begin(), ids.end(), 0);
    PrefixLcpTracker tracker;
    tracker.record(ids.data(), ids.size());
    ++ids[137];
    const auto planned = tracker.plan_checkpoint(ids.data(), ids.size(), 0, 16);
    assert(planned == 137);
    assert(checkpoint(128, ids.size(), 0, 16, true, planned) == 137);
    assert(checkpoint(192, ids.size(), 0, 16, true, planned) == 192);

    b70::HostPrefixCache cache(true, 4096);
    b70::HostCacheKey key{};
    for (size_t len : {137, 192}) {
        b70::HostCacheEntry e;
        e.key = key;
        e.tokens.assign(ids.begin(), ids.begin() + len);
        e.next_tok = -1;
        assert(cache.prepare_slot(key, ids.data(), len, 32, -1));
        e.rank_blobs.resize(1);
        e.rank_blobs[0].resize(32);
        assert(cache.insert(std::move(e)));
    }
    auto lookup = [&](size_t n) {
        const auto* hit = cache.find_longest_prefix(key, ids.data(), n - 1, true, true);
        return hit ? hit->tokens.size() : 0;
    };
    assert(lookup(137) == 0 && lookup(138) == 137 && lookup(192) == 137 && lookup(193) == 192);
    for (auto flag : {&b70::HostCacheKey::q8_kv, &b70::HostCacheKey::has_df2,
                      &b70::HostCacheKey::has_mtp, &b70::HostCacheKey::bf16_wire}) {
        key.*flag = true;
        assert(lookup(320) == 0);
        key.*flag = false;
    }
    key.quality_mode = 1;
    assert(lookup(320) == 0);
}

void windows() {
    auto clamp = [](int end, int target) {
        int keep_from = std::max(0, end - WIN);
        return target > 0 ? std::min(keep_from, std::max(0, target - WIN)) : keep_from;
    };
    assert(clamp(5 * WIN, 0) == 4 * WIN);
    assert(clamp(5 * WIN, WIN) == 0 && clamp(5 * WIN, WIN + 1) == 1);
    assert(clamp(2 * WIN, 3 * WIN) == WIN);
    // Start cold or from a full restored window. Every row needed at the
    // checkpoint must be present even when the final prompt ends much later.
    for (int restored : {0, WIN - 1, 2 * WIN + 37}) {
        for (int gain : {64, WIN, WIN + 13, 3 * WIN}) {
            int target = restored + gain;
            int keep = clamp(target + 4 * WIN, target);
            int valid_from = std::max(0, restored - WIN);
            for (int pos = restored; pos < target;) {
                int rows = std::min(target - pos, 137);
                int skip = std::clamp(keep - pos, 0, rows);
                if (skip) valid_from = pos + skip;
                pos += rows;
            }
            assert(valid_from <= std::max(0, target - WIN));
        }
    }
    for (auto [first, wait] : {std::pair{-1, -1}, {0, -1}, {1, 0}, {2, 1}, {5, 4}}) {
        const int layer = first > 0 ? first - 1 : -1;
        assert(layer == wait && (layer < 0 || layer + 1 == first));
    }
}
} // namespace

int main() {
    contracts();
    hints_and_hits();
    windows();
    std::puts("W25C_QWEN4_WIDE_CACHE_CPU_PASS");
}
