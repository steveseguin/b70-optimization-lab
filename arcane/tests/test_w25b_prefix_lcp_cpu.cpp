// Standalone host test for the online prompt checkpoint policy.
#include "../include/runtime/prefix_lcp_tracker.hpp"

#include <cassert>
#include <cstdio>
#include <numeric>

using Tokens = std::vector<int32_t>;

int main() {
    b70::PrefixLcpTracker tracker;
    Tokens prompt(320);
    std::iota(prompt.begin(), prompt.end(), 1);
    auto branch = [&](size_t shared) {
        Tokens other = prompt;
        other.at(shared) = -1;
        return other;
    };
    auto plan = [&](const Tokens& t, size_t restored = 0, size_t minimum = 1) {
        return tracker.plan_checkpoint(t.data(), t.size(), restored, minimum);
    };
    auto record = [&](const Tokens& t) { tracker.record(t.data(), t.size()); };

    tracker.record(nullptr, 0);
    tracker.record(prompt.data(), 63);
    assert(tracker.size() == 0 && plan({}) == 0 && plan(prompt) == 0);
    record(prompt);
    record(prompt);
    assert(tracker.size() == 1);
    assert(plan({}) == 0 && plan(branch(0)) == 0 && plan(branch(63)) == 0);
    assert(plan(prompt) == 0 && plan(prompt, prompt.size()) == 0);
    assert(plan(branch(64)) == 64 && plan(branch(64), 0, 65) == 0);
    assert(plan(branch(304)) == 304 && plan(branch(305)) == 0);

    // A non-aligned checkpoint must be hit once even across several chunk boundaries.
    const Tokens sibling = branch(137);
    const size_t target = plan(sibling);
    assert(target == 137);
    assert(plan(sibling, target) == 0 && plan(sibling, 74) == 0 && plan(sibling, 73) == target);
    size_t hits = 0;
    for (size_t off = 0; off < sibling.size();) {
        size_t end = std::min(off + 96, sibling.size());
        if (off < target && target < end) end = target;
        off = end;
        if (off == target) ++hits;
    }
    assert(hits == 1);

    tracker.clear();
    record(branch(64));
    assert(plan(prompt) == 64);
    record(branch(137));
    assert(plan(prompt, 64) == 137);
    record(branch(256));
    record(branch(96));
    assert(plan(prompt) == 256 && plan(prompt, 137) == 256 && plan(prompt, 256) == 0);

    tracker.clear();
    for (int id = 0; id < 130; ++id) {
        Tokens entry = prompt;
        entry.front() = id;
        record(entry);
    }
    assert(tracker.size() == 64);
    Tokens query = branch(137);
    for (int id = 0; id < 130; ++id) {
        query.front() = id;
        assert(plan(query) == (id < 66 ? 0u : 137u));
    }

    // The environment setting is cached on first read.
#ifdef _WIN32
    if (::_putenv_s("B70_HOST_CACHE_LCP", "0") != 0) return 1;
#else
    if (::setenv("B70_HOST_CACHE_LCP", "0", 1) != 0) return 1;
#endif
    assert(!b70::host_cache_lcp_enabled());
    assert(tracker.plan_checkpoint(query.data(), query.size(), 0, 64, b70::host_cache_lcp_enabled()) == 0);
    std::puts("W25B_PREFIX_LCP_CPU_PASS");
}
