// Wave-P1B. Muse Glimmer wide prefix cache + per-slot wide sampling CPU contracts.
// Run from the checkout root or arcane/. Pure host C++20 (B70_SHARED_HOST_ONLY); no SYCL, GPU, or model weights needed.
// Example from checkout root:
//   INCS=$(find arcane/include -type d -printf '-I%p ')
//   g++ -std=c++20 -O2 $INCS -Iarcane/src/models arcane/tests/test_muse_wide_cache_cpu.cpp -o /tmp/tmwc && /tmp/tmwc
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY
#endif

#include "../src/models/muse_glimmer_graph.hpp"      // production b70::muse::wide_cache inline helpers
#include "../src/models/muse_wide_cache_api.hpp"
#include "../src/models/inkling2_wide_cache_api.hpp"  // shared parse_host_cache_env / PrefixLcpTracker contracts

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <type_traits>
#include <vector>

namespace {
using namespace b70;

static_assert(std::is_same_v<decltype(parse_host_cache_env), HostCacheEnvConfig(int, bool)>);
static_assert(PrefixLcpTracker::kMinPrefixTokens == 64);
static_assert(PrefixLcpTracker::kMinGainTokens == 64);
static_assert(PrefixLcpTracker::kMinTailTokens == 16);
static_assert(std::is_same_v<decltype(inkling2_supports_wide_prefix_cache), bool(const ModelGraphBase*) noexcept>);

static_assert(std::is_same_v<decltype(b70::muse_supports_wide_prefix_cache),
                             bool(const ModelGraphBase*) noexcept>);
static_assert(std::is_same_v<decltype(b70::muse_restore_wide_slot_prefix),
                             bool(ModelGraphBase*, int, const int32_t*, int, int, int&, int&)>);
static_assert(std::is_same_v<decltype(b70::muse_supports_wide_sampling),
                             bool(const ModelGraphBase*) noexcept>);
static_assert(std::is_same_v<decltype(b70::muse_set_slot_sampling),
                             void(ModelGraphBase*, int, const b70::sampler::SamplingParams&)>);
static_assert(std::is_same_v<decltype(b70::muse_reset_slot_sampling), void(ModelGraphBase*, int)>);

static_assert(std::is_same_v<decltype(b70::muse::wide_cache::lcp_target),
                             int(size_t, size_t, int, size_t, int, int, bool) noexcept>);
static_assert(std::is_same_v<decltype(b70::muse::wide_cache::clear_lcp_on_pos0),
                             bool(bool, size_t) noexcept>);
static_assert(std::is_same_v<decltype(b70::muse::wide_cache::restore_floor_ok),
                             bool(int, int, int) noexcept>);
static_assert(std::is_same_v<decltype(b70::muse::wide_cache::shared_prefix),
                             size_t(HostPrefixCache&, const HostCacheKey&, const std::vector<int32_t>&)>);
static_assert(std::is_same_v<decltype(b70::muse::wide_cache::reserve_append),
                             void(std::vector<int32_t>&, size_t)>);

int checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) throw std::runtime_error("failed: " #expr); } while (false)

struct EnvVar {
    const char* name;
    std::optional<std::string> saved;
    explicit EnvVar(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) saved = std::string(v);
    }
    ~EnvVar() {
        if (saved) setenv(name, saved->c_str(), 1);
        else unsetenv(name);
    }
    void set(const char* value) const {
        if (value) setenv(name, value, 1);
        else unsetenv(name);
    }
};

std::string source(const char* relative_path) {
    const auto base = std::filesystem::path(__FILE__).parent_path().parent_path();
    const std::filesystem::path candidates[] = {
        base / relative_path,
        std::filesystem::path("arcane") / relative_path,
        std::filesystem::path("..") / relative_path,
        std::filesystem::path(relative_path),
    };
    for (const auto& p : candidates) {
        std::ifstream f(p);
        if (f.good()) return {std::istreambuf_iterator<char>(f), {}};
    }
    CHECK(false && "source file not found");
    return {};
}

// Reports every missing symbol in a contract region at once (useful when a parallel edit is in flight).
void require_all(const std::string& text, const std::string& label,
                 const std::vector<std::string>& needles) {
    std::vector<std::string> missing;
    for (const auto& needle : needles) {
        if (text.find(needle) == std::string::npos) missing.push_back(needle);
    }
    for (const auto& m : missing)
        std::fprintf(stderr, "[missing contract] %s: missing `%s`\n", label.c_str(), m.c_str());
    CHECK(missing.empty());
}

std::string block_between(const std::string& text, const std::string& begin_needle,
                          const std::string& end_needle, size_t from = 0) {
    const size_t begin = text.find(begin_needle, from);
    CHECK(begin != std::string::npos);
    const size_t end = text.find(end_needle, begin + begin_needle.size());
    CHECK(end != std::string::npos && end > begin);
    return text.substr(begin, end - begin);
}

void tracker_basics() {
    PrefixLcpTracker tracker;
    CHECK(tracker.size() == 0);
    std::vector<int32_t> prompt(256);
    std::iota(prompt.begin(), prompt.end(), 1);

    tracker.record(prompt.data(), PrefixLcpTracker::kMinPrefixTokens - 1);
    CHECK(tracker.size() == 0);

    std::vector<int32_t> short_entry(prompt.begin(), prompt.begin() + PrefixLcpTracker::kMinPrefixTokens);
    tracker.record(short_entry.data(), short_entry.size());
    CHECK(tracker.size() == 1);
    tracker.record(short_entry.data(), short_entry.size());
    CHECK(tracker.size() == 1);
    std::vector<int32_t> query(short_entry.begin(), short_entry.end());
    query.insert(query.end(), 16, 999);
    CHECK(tracker.plan_checkpoint(query.data(), query.size(), 0, 16) == 64);
    CHECK(tracker.plan_checkpoint(query.data(), query.size(), 0, 65) == 0);
    CHECK(tracker.plan_checkpoint(query.data(), 79, 0, 16) == 0);

    tracker.clear();
    CHECK(tracker.size() == 0);
    CHECK(tracker.plan_checkpoint(query.data(), query.size(), 0, 16) == 0);

    tracker.record(prompt.data(), prompt.size());
    tracker.record(prompt.data(), prompt.size());
    CHECK(tracker.size() == 1);
    CHECK(tracker.plan_checkpoint(prompt.data(), prompt.size(), 0, 16) == 0);
    CHECK(tracker.plan_checkpoint(nullptr, prompt.size(), 0, 16) == 0);
    CHECK(tracker.plan_checkpoint(prompt.data(), 0, 0, 16) == 0);
    CHECK(tracker.plan_checkpoint(prompt.data(), prompt.size(), 0, 16, false) == 0);
    CHECK(tracker.plan_checkpoint(prompt.data(), prompt.size(), prompt.size(), 16) == 0);

    std::vector<int32_t> longer(240);
    std::iota(longer.begin(), longer.end(), 1);
    ++longer[200];
    CHECK(tracker.plan_checkpoint(longer.data(), longer.size(), 0, 16) == 200);
    CHECK(tracker.plan_checkpoint(longer.data(), longer.size(), 137, 16) == 0);
    CHECK(tracker.plan_checkpoint(longer.data(), longer.size(), 136, 16) == 200);
    CHECK(tracker.plan_checkpoint(longer.data(), 216, 0, 16) == 200);
    CHECK(tracker.plan_checkpoint(longer.data(), 215, 0, 16) == 0);

    PrefixLcpTracker ring;
    std::vector<int32_t> victim(160, 7);
    std::vector<int32_t> q(victim);
    q[100] = 99;
    for (size_t i = 0; i < PrefixLcpTracker::kMaxEntries; ++i) {
        std::vector<int32_t> entry(160, 1000 + int32_t(i));
        if (i == 0) entry = victim;
        ring.record(entry.data(), entry.size());
    }
    CHECK(ring.size() == PrefixLcpTracker::kMaxEntries);
    CHECK(ring.plan_checkpoint(q.data(), q.size(), 0, 64) == 100);
    std::vector<int32_t> overflow(160, 5000);
    ring.record(overflow.data(), overflow.size());
    CHECK(ring.size() == PrefixLcpTracker::kMaxEntries);
    CHECK(ring.plan_checkpoint(q.data(), q.size(), 0, 64) == 0);
}

std::string self_exe_path;

int lcp_env_child() {
    std::printf("%d\n", host_cache_lcp_enabled() ? 1 : 0);
    return 0;
}

int run_lcp_env_probe(const char* value_or_nullptr) {
    int pipefd[2];
    CHECK(pipe(pipefd) == 0);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        if (value_or_nullptr) setenv("B70_HOST_CACHE_LCP", value_or_nullptr, 1);
        else unsetenv("B70_HOST_CACHE_LCP");
        execl(self_exe_path.c_str(), self_exe_path.c_str(), "--lcp-env-probe", static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pipefd[1]);
    char buf[16] = {};
    ssize_t n = 0, r;
    while (n < static_cast<ssize_t>(sizeof(buf)) - 1
           && (r = read(pipefd[0], buf + n, sizeof(buf) - 1 - n)) > 0) n += r;
    close(pipefd[0]);
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(n == 2 && buf[1] == '\n' && (buf[0] == '0' || buf[0] == '1'));
    return buf[0] - '0';
}

void lcp_env_flag() {
    for (const char* off : {"0", "false", "FaLsE", "OFF", "no"}) CHECK(run_lcp_env_probe(off) == 0);
    for (const char* on : {"1", "true", "on", "yes", ""}) CHECK(run_lcp_env_probe(on) == 1);
    CHECK(run_lcp_env_probe(nullptr) == 1);

    EnvVar guard("B70_HOST_CACHE_LCP");
    guard.set("1");
    const bool first = host_cache_lcp_enabled();
    guard.set("0");
    CHECK(host_cache_lcp_enabled() == first);
}

void host_cache_env() {
    EnvVar hc("B70_HOST_CACHE"), mb("B70_HOST_CACHE_MB"), min_tok("B70_HOST_CACHE_MIN");
    mb.set(nullptr);
    min_tok.set(nullptr);
    constexpr size_t mib = size_t(1024) * 1024;

    hc.set(nullptr);
    CHECK(parse_host_cache_env(1, true).enabled);
    CHECK(!parse_host_cache_env(1, false).enabled);
    CHECK(!parse_host_cache_env(1, false).max_bytes);
    for (const char* on : {"1", "ON", "true"}) {
        hc.set(on);
        auto cfg = parse_host_cache_env(1, true);
        CHECK(cfg.enabled && cfg.max_bytes == 1024 * mib && cfg.min_tokens == 16);
        CHECK(parse_host_cache_env(1, false).enabled);
    }
    mb.set("32");
    CHECK(parse_host_cache_env(1, true).max_bytes == 32 * mib);
    mb.set("0");
    CHECK(!parse_host_cache_env(1, true).enabled && parse_host_cache_env(1, true).max_bytes == 0);
    mb.set(nullptr);

    for (const char* flag : {"auto", "1", "true"}) {
        hc.set(flag);
        CHECK(!parse_host_cache_env(4, true).enabled);
        CHECK(parse_host_cache_env(1, true).enabled);
    }

    for (const char* off : {"0", "false", "off", "OFF"}) {
        hc.set(off);
        for (int slots : {1, 4}) {
            for (bool serve : {false, true}) {
                const auto cfg = parse_host_cache_env(slots, serve);
                CHECK(!cfg.enabled && cfg.max_bytes == 0);
            }
        }
    }
}

HostCacheEntry make_entry(const HostCacheKey& key, const std::vector<int32_t>& tokens,
                          int32_t next_tok, size_t bytes) {
    HostCacheEntry e;
    e.key = key;
    e.tokens = tokens;
    e.next_tok = next_tok;
    e.rank_blobs.resize(1);
    e.rank_blobs[0].resize(bytes);
    return e;
}

void muse_wide_cache_invariants() {
    namespace mwc = b70::muse::wide_cache;
    constexpr size_t gain = PrefixLcpTracker::kMinGainTokens;  // 64

    // lcp_target: WR checkpoint target never reaches end-of-prompt, always reserves kMinGainTokens gain.
    CHECK(mwc::lcp_target(0, 64, 256, 16, 0, 256, false) == 0);
    CHECK(mwc::lcp_target(0, 64, 1, 16, 999, 256, true) == 0);      // Muse production n < 2 guard
    CHECK(mwc::lcp_target(0, 64, 0, 16, 999, 256, true) == 0);
    CHECK(mwc::lcp_target(0, 64, 256, 16, 999, 1, true) == 0);      // Muse production ctx < 2 guard
    CHECK(mwc::lcp_target(0, 64, 256, 16, 0, 256, true) == 0);
    CHECK(mwc::lcp_target(0, 64, 256, 16, 1, 256, true) == int(64 + gain));
    CHECK(mwc::lcp_target(0, 64, 256, 16, 180, 256, true) == 180);
    CHECK(mwc::lcp_target(150, 64, 256, 16, 1, 256, true) == 150);  // valid learned target kept over tiny hint
    CHECK(mwc::lcp_target(0, 64, 256, 16, 999, 256, true) == 255);  // capped at min(n, ctx) - 1
    CHECK(mwc::lcp_target(0, 64, 129, 16, 999, 256, true) == 128);  // n - 1
    CHECK(mwc::lcp_target(0, 64, 256, 16, 999, 192, true) == 191);  // ctx - 1
    CHECK(mwc::lcp_target(0, 64, 128, 16, 999, 256, true) == 0);    // lo(128) > hi(127)
    CHECK(mwc::lcp_target(0, 200, 210, 16, 999, 256, true) == 0);   // restored + gain > hi
    CHECK(mwc::lcp_target(128, 64, 256, 16, 0, 256, true) == 128);  // exact lo accepted
    CHECK(mwc::lcp_target(255, 64, 256, 16, 0, 256, true) == 255);  // exact hi accepted
    CHECK(mwc::lcp_target(256, 64, 256, 16, 0, 256, true) == 0);    // full prompt never a checkpoint
    for (int n = 2; n <= 300; n += 37) {
        for (size_t restored : {size_t(0), size_t(63), size_t(128), size_t(260)}) {
            for (int hint : {0, 1, 70, 140, 9999}) {
                const int t = mwc::lcp_target(64, restored, n, 16, hint, 256, true);
                const size_t lo = std::max(size_t(16), restored + gain);
                const size_t hi = size_t(std::min(n, 256) - 1);
                if (t != 0) CHECK(size_t(t) >= lo && size_t(t) <= hi);
            }
        }
    }

    // clear_lcp_on_pos0: pos-0 chunk right after a zero-restore WR keeps its target; restarts clear.
    CHECK(!mwc::clear_lcp_on_pos0(true, 0));
    CHECK(mwc::clear_lcp_on_pos0(false, 0));
    CHECK(mwc::clear_lcp_on_pos0(true, 1));
    CHECK(mwc::clear_lcp_on_pos0(true, 128));

    // restore_floor_ok: SWA rewind never reads ring rows older than the last restored snapshot's window floor.
    CHECK(gemma4_ring::live_lo(2999, 2048) == 952);
    CHECK(mwc::restore_floor_ok(2999, 952, 2048));    // documented example: 2999 is fine
    CHECK(!mwc::restore_floor_ok(2998, 952, 2048));   // 2998 would read row 951 (not loaded by WR)
    CHECK(mwc::restore_floor_ok(0, 952, 2048));       // restart at pos 0 clears/ignores floor
    CHECK(mwc::restore_floor_ok(1000, 0, 2048));      // no floor recorded -> unrestricted
    CHECK(mwc::restore_floor_ok(1000, -5, 2048));
    for (int window : {1, 128, 2048, 4096}) {
        for (int floor : {-1, 0, 1, 952, 3000}) {
            int prev_target = -1;
            bool prev_ok = false;
            for (int target : {0, 1, 2, 50, 951, 952, 2998, 2999, 3000, 5000}) {
                const bool ok = mwc::restore_floor_ok(target, floor, window);
                const bool expected = (floor <= 0 || target <= 0 || gemma4_ring::live_lo(target, window) >= floor);
                CHECK(ok == expected);
                // Above pos 0, eligibility is monotone upward (live_lo is non-decreasing).
                if (target > 0) {
                    if (prev_target > 0 && prev_ok) CHECK(ok);
                    prev_target = target;
                    prev_ok = ok;
                }
            }
        }
    }

    // reserve_append: reserves enough capacity for `add` more tokens without losing contents.
    {
        std::vector<int32_t> hist{10, 11, 12, 13, 14};
        mwc::reserve_append(hist, 10);
        CHECK(hist.size() == 5 && hist.capacity() - hist.size() >= 10);
        CHECK(std::equal(hist.begin(), hist.end(), std::vector<int32_t>{10, 11, 12, 13, 14}.begin()));
        const int32_t* stable = hist.data();
        for (int i = 0; i < 10; ++i) hist.push_back(100 + i);
        CHECK(hist.data() == stable);   // no reallocation after reservation
        mwc::reserve_append(hist, 0);
        CHECK(hist.size() == 15 && hist.data() == stable);
        std::vector<int32_t> empty;
        mwc::reserve_append(empty, 8);
        CHECK(empty.empty() && empty.capacity() >= 8);
    }

    // shared_prefix + snapshot protection: production Muse rules (no stale ink next_tok >= 0 gate).
    const size_t lcp = 64, prefix_bytes = 8192, full_bytes = 12288, budget = 16384;
    HostCacheKey key{};
    std::vector<int32_t> ids(lcp + 16);
    std::iota(ids.begin(), ids.end(), 1);

    HostPrefixCache empty_cache(true, budget);
    CHECK(mwc::shared_prefix(empty_cache, key, std::vector<int32_t>{}) == 0);
    CHECK(mwc::shared_prefix(empty_cache, key, std::vector<int32_t>{7}) == 0);
    CHECK(mwc::shared_prefix(empty_cache, key, ids) == 0);

    // A sampled slot saves with next_tok == -1. Its resident prefix must STILL be found and protected.
    HostPrefixCache cache(true, budget);
    HostCacheEntry sampled_peer = make_entry(key, std::vector<int32_t>(ids.begin(), ids.begin() + lcp), -1, prefix_bytes);
    CHECK(cache.insert(std::move(sampled_peer)));

    // allow_exact_without_next is required to see an exact-length next_tok=-1 prefix entry.
    CHECK(cache.find_longest_prefix(key, ids.data(), lcp, /*touch=*/false, /*allow_exact_without_next=*/false) == nullptr);
    // shared_prefix searches ids[0 .. size-2] (proper prefix of the prompt):
    //   - exact same-length saved entry is the prompt itself, so excluded;
    //   - one extra prompt token makes the saved entry a proper prefix -> found even with next_tok == -1.
    CHECK(mwc::shared_prefix(cache, key, std::vector<int32_t>(ids.begin(), ids.begin() + lcp)) == 0);
    CHECK(mwc::shared_prefix(cache, key, ids) == lcp);

    const size_t protect = mwc::shared_prefix(cache, key, ids);
    CHECK(protect == lcp);
    // Follower snapshot (also sampled -> next_tok == -1, full_bytes=12288) cannot evict the peer prefix to fit.
    CHECK(!cache.prepare_slot(key, ids.data(), ids.size(), full_bytes, /*next_tok=*/-1, protect));
    CHECK(cache.skips_protected() == 1 && cache.evictions() == 0);
    CHECK(cache.entry_count() == 1 && cache.used_bytes() == prefix_bytes);
    CHECK(cache.find_longest_prefix(key, ids.data(), lcp, false, true) != nullptr);
    // Greedy follower with next_tok >= 0 gets the exact same protection (protection never gated on next_tok).
    CHECK(!cache.prepare_slot(key, ids.data(), ids.size(), full_bytes, /*next_tok=*/ids.back(), protect));
    CHECK(cache.skips_protected() == 2 && cache.evictions() == 0);

    // Without the shared_prefix protection length, the same save evicts the old peer entry to make room (control).
    HostPrefixCache control(true, budget);
    CHECK(control.insert(make_entry(key, std::vector<int32_t>(ids.begin(), ids.begin() + lcp), -1, prefix_bytes)));
    CHECK(control.prepare_slot(key, ids.data(), ids.size(), full_bytes, -1, 0));

    // Diverged token 0 shares no prefix with the saved peer.
    std::vector<int32_t> diverged(ids);
    ++diverged[0];
    CHECK(mwc::shared_prefix(cache, key, diverged) == 0);

    // touch=false: shared_prefix lookup does not reorder LRU eviction order.
    HostPrefixCache lru_cache(true, budget);
    std::vector<int32_t> ids_p(64), ids_q(64);
    std::iota(ids_p.begin(), ids_p.end(), 1);
    std::iota(ids_q.begin(), ids_q.end(), 500);
    CHECK(lru_cache.insert(make_entry(key, ids_p, -1, prefix_bytes)));   // P inserted first -> LRU back
    CHECK(lru_cache.insert(make_entry(key, ids_q, 77, prefix_bytes)));   // Q inserted second -> MRU front
    std::vector<int32_t> query_p(ids_p);
    query_p.insert(query_p.end(), 16, 999);
    CHECK(mwc::shared_prefix(lru_cache, key, query_p) == 64);            // touches P's match, touch=false
    std::vector<int32_t> ids_r(64, 3000);
    CHECK(lru_cache.prepare_slot(key, ids_r.data(), ids_r.size(), prefix_bytes, 88, 0));
    CHECK(lru_cache.insert(make_entry(key, ids_r, 88, prefix_bytes)));
    CHECK(lru_cache.find_longest_prefix(key, ids_p.data(), ids_p.size(), false, true) == nullptr);  // untouched P evicted
    CHECK(lru_cache.find_longest_prefix(key, ids_q.data(), ids_q.size(), false, true) != nullptr);  // MRU Q survived
}

void contracts() {
    std::puts("[ok] muse_wide_cache_api.hpp included and static_assert signature checks passed");

    const auto cli = source("tools/b70_engine.cpp");
    const auto graph = source("src/models/muse_glimmer_graph.hpp");
    const auto tu = source("src/models/muse_tu.cpp");

    const auto muse_cap = cli.find("muse_wide_cache_api.hpp");
    CHECK(muse_cap != std::string::npos);

    // @@CAP advertises wide_sampling alongside wide_cache.
    const auto cap_pos = cli.find("\"@@CAP ");
    CHECK(cap_pos != std::string::npos);
    const auto cap_end = cli.find(";\n", cap_pos);
    CHECK(cap_end != std::string::npos);
    require_all(cli.substr(cap_pos, cap_end - cap_pos), "b70_engine.cpp @@CAP", {"wide_sampling=", "wide_cache="});

    // serve_host_cache_active() keeps host_cache cap tied to supports_host_prefill() (single-slot only on Muse).
    require_all(block_between(cli, "static bool serve_host_cache_active(const b70::UniversalEngine& eng)",
                              "// Wave-P0:"),
                "b70_engine.cpp serve_host_cache_active", {"supports_host_prefill()"});

    // wide_cache_ok: Muse wired in non-pack non-LPG branch; dynamic packs fail closed via pack switch default.
    const auto cap_lambda = cli.find("auto wide_cache_ok");
    CHECK(cap_lambda != std::string::npos);
    const auto ws_cap_lambda = cli.find("auto wide_sampling_ok", cap_lambda);
    CHECK(ws_cap_lambda != std::string::npos);
    const auto cap_lambdas_span = cli.substr(cap_lambda, ws_cap_lambda - cap_lambda);
    require_all(cap_lambdas_span, "b70_engine.cpp wide_cache_ok",
                {"#ifdef ARCANE_DYNAMIC_PACKS", "default: return false;", "muse_supports_wide_prefix_cache",
                 "!defined(B70_XE_LPG)", "return false;"});
    CHECK(cap_lambdas_span.find("case arcane::Family::muse") == std::string::npos);  // no pack ABI hook for Muse WR
    require_all(cli.substr(ws_cap_lambda, cli.find("// Wave-36", ws_cap_lambda) - ws_cap_lambda),
                "b70_engine.cpp wide_sampling_ok",
                {"#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)", "muse_supports_wide_sampling"});

    const auto wr_pos = cli.find("else if (cmd == \"WR\")");
    CHECK(wr_pos != std::string::npos);
    const auto wc_pos = cli.find("else if (cmd == \"WC\")", wr_pos);
    CHECK(wc_pos != std::string::npos);
    require_all(cli.substr(wr_pos, wc_pos - wr_pos), "b70_engine.cpp WR",
                {"@@WROK", "muse_restore_wide_slot_prefix", "pack.family"});

    // WS per-slot sampling command: refused WS replies bad_sampling inside try/catch without needs_reset escalation.
    const auto ws_pos = cli.find("} else if (cmd == \"WS\")");
    CHECK(ws_pos != std::string::npos);
    const auto ws_next = cli.find("} else if (cmd ==", ws_pos + 1);
    const auto ws_span = cli.substr(ws_pos, (ws_next == std::string::npos ? cli.size() : ws_next) - ws_pos);
    require_all(ws_span, "b70_engine.cpp WS handler",
                {"reset", "parse_sampling_command", "muse_set_slot_sampling", "muse_reset_slot_sampling",
                 "try {", "catch (const std::exception& e)", "\"@@ERR bad_sampling \"", "needs_reset"});
    CHECK(ws_span.find("parse_sampling_command") > ws_span.find("try {"));
    CHECK(ws_span.find("parse_sampling_command") < ws_span.find("catch (const std::exception& e)"));
    CHECK(ws_span.find("needs_reset = true") == std::string::npos);

    // Structured output (json_state->active()) refuses both WR and WS alongside W/WC.
    require_all(cli, "b70_engine.cpp json_state->active() refusal",
                {"cmd == \"WS\") && json_state->active()",
                 "\"@@ERR bad_sampling structured output requires single-sequence F and G\""});

    // ---- muse_glimmer_graph.hpp contracts ----
    require_all(graph, "muse_glimmer_graph.hpp", {
        "namespace wide_cache",
        "inline int lcp_target(",
        "inline constexpr bool clear_lcp_on_pos0(",
        "inline size_t shared_prefix(",
        "inline constexpr bool restore_floor_ok(",
        "inline void reserve_append(",
        "std::vector<int> slot_restore_floor_;",
        "bool supports_host_prefill() const override { return slots_ == 1 && hc_active(); }",
        "slot_sampling_active(slot) ? -1 : next",
        "muse::wide_cache::shared_prefix(hc_cache_, hc_key(0), slot_hc_hist_[s])",
    });

    // ARCANE_DYNAMIC_PACKS fail-closed at the graph layer: kWideSlotApi false -> hc_env_slots() stays slots_ (>1)
    // so parse_host_cache_env disables multi-slot host cache, and supports_wide_sampling() is false.
    require_all(block_between(graph, "// Whether the CLI can reach the calls of muse_wide_cache_api.hpp",
                              "void init_host_cache()"),
                "muse_glimmer_graph kWideSlotApi / hc_env_slots",
                {"#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)",
                 "static constexpr bool kWideSlotApi = true;", "static constexpr bool kWideSlotApi = false;",
                 "kWideSlotApi && slots_ > 1", "? 1 : slots_"});
    require_all(graph, "muse_glimmer_graph supports_wide_sampling",
                {"bool supports_wide_sampling() const noexcept { return kWideSlotApi && supports_wide_batch(); }"});

    // LCP record OOM tolerance in restore_wide_slot_prefix.
    require_all(block_between(graph, "bool restore_wide_slot_prefix(",
                              "// Wave-P1B, serve `WS`:"),
                "muse_glimmer_graph restore_wide_slot_prefix",
                {"muse::wide_cache::lcp_target(", "out_restored = restored;", "out_lcp_target = target;",
                 "try { prefix_lcp_.record(tokens, size_t(n)); }", "catch (const std::bad_alloc&)"});

    // slot_sampling_active bounds check + strong-exception-safe set_slot_sampling with pos==0 clear fast path.
    require_all(block_between(graph, "bool slot_sampling_active(int slot)",
                              "void reset_slot_sampling(int slot)"),
                "muse_glimmer_graph set_slot_sampling",
                {"slot >= 0 && size_t(slot) < slot_sampling_.size()",
                 "sampler::validate_sampling_params(p)",
                 "Muse: slot history unavailable for mid-slot sampling",
                 "slot_sampling_[s] = own;"});

    // Restore floor guard wired before mutation in both W/WN and WC paths; floor reset on rewind to 0 and R.
    require_all(block_between(graph, "void check_restore_floor(int slot, int pos)",
                              "void clear_slot_lcp(int slot)"),
                "muse_glimmer_graph check_restore_floor / rewind_slot",
                {"muse::wide_cache::restore_floor_ok(pos, slot_restore_floor_[s], ring_.window)",
                 "slot_restore_floor_[s] = 0;"});
    const auto w_masked_pos = graph.find("void forward_wide_batch_masked(");
    CHECK(w_masked_pos != std::string::npos);
    const auto w_body = graph.substr(w_masked_pos, 4500);
    const auto w_guard = w_body.find("check_restore_floor(slots[b], pos_arr[b]);");
    const auto w_fwd = w_body.find("forward(tokens, B,");
    CHECK(w_guard != std::string::npos && w_fwd != std::string::npos && w_guard < w_fwd);
    const auto wc_pos_g = graph.find("int32_t prefill_slot_chunk(int slot,");
    CHECK(wc_pos_g != std::string::npos);
    const auto wc_body = graph.substr(wc_pos_g, 3500);
    const auto wc_guard = wc_body.find("check_restore_floor(slot, pos0);");
    const auto wc_rewind = wc_body.find("rewind_slot(slot, pos0);");
    const auto wc_fwd = wc_body.find("forward(tokens, M,");
    CHECK(wc_guard != std::string::npos && wc_rewind != std::string::npos && wc_guard < wc_rewind);
    CHECK(wc_fwd != std::string::npos && wc_guard < wc_fwd);

    // ---- muse_tu.cpp contracts: C API bridges + Xe-LPG fail-closed stubs + pack ABI boundary ----
    require_all(tu, "muse_tu.cpp API bridges", {
        "bool muse_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept",
        "dynamic_cast<const MuseGlimmerGraph*>(g)",
        "graph->supports_wide_prefix_cache()",
        "graph->restore_wide_slot_prefix(slot, tokens, n, lcp_hint, out_restored, out_lcp_target)",
        "bool muse_supports_wide_sampling(const ModelGraphBase* g) noexcept",
        "graph->supports_wide_sampling()",
        "void muse_set_slot_sampling(ModelGraphBase* g, int slot, const sampler::SamplingParams& p)",
        "graph->set_slot_sampling(slot, p);",
        "void muse_reset_slot_sampling(ModelGraphBase* g, int slot)",
        "graph->reset_slot_sampling(slot);",
        "#else   // one slot",
        "bool muse_supports_wide_prefix_cache(const ModelGraphBase*) noexcept { return false; }",
        "bool muse_supports_wide_sampling(const ModelGraphBase*) noexcept { return false; }",
        "bool muse_restore_wide_slot_prefix(ModelGraphBase*, int, const int32_t*, int, int, int&, int&) { return false; }",
        "Muse: slot sampling is not available on Xe-LPG",
        "#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)",
        ".family = arcane::Family::muse",
    });
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--lcp-env-probe")
        return lcp_env_child();
    char resolved[4096];
    self_exe_path = realpath(argv[0], resolved) ? resolved : argv[0];

    tracker_basics();
    lcp_env_flag();
    host_cache_env();
    muse_wide_cache_invariants();
    const int logic_checks = checks;
    contracts();
    std::printf("MUSE_WIDE_CACHE_CPU_PASS checks=%d (logic=%d)\n", checks, logic_checks);
    return 0;
}
