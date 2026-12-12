// Host-only regression: no SYCL, model weights, or GPU required.
#include "xe2_host_cache.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <stdexcept>

namespace {
struct SyncSubmissionError {};
struct CompletionError {};
struct CleanupError {};

struct DeferredQueue {
    struct Copy { unsigned char* dst; const unsigned char* src; };
    std::array<Copy, 3> pending{};
    std::size_t count = 0;
    int normal_waits = 0, cleanup_waits = 0;
    bool fail_at_completion = false, fail_at_cleanup = false;

    void copy(unsigned char* dst, const unsigned char* src) {
        assert(count < pending.size());
        pending[count++] = {dst, src};
    }
    void complete() {
        for (std::size_t i = 0; i < count; ++i) *pending[i].dst = *pending[i].src;
        count = 0;
    }
    void wait_and_throw() {
        ++normal_waits;
        complete();
        if (fail_at_completion) throw CompletionError{};
    }
    void wait() {
        ++cleanup_waits;
        complete();
        if (fail_at_cleanup) throw CleanupError{};
    }
};

void exercise(bool save, int fail_before, bool completion_error, bool cleanup_error) {
    b70::PageAlignedBuffer<unsigned char> host;
    host.resize(3);
    std::array<unsigned char, 3> device{};
    auto* source = save ? device.data() : host.data();
    auto* dest = save ? host.data() : device.data();
    for (int i = 0; i < 3; ++i) {
        source[i] = static_cast<unsigned char>(11 + i);
        dest[i] = 0;
    }

    DeferredQueue q;
    q.fail_at_completion = completion_error;
    q.fail_at_cleanup = cleanup_error;
    bool saw_sync = false, saw_completion = false;
    try {
        b70::with_host_cache_copy_batch(q, [&] {
            for (int i = 0; i < 3; ++i) {
                if (i == fail_before) throw SyncSubmissionError{};
                q.copy(dest + i, source + i);
            }
        });
    } catch (const SyncSubmissionError&) {
        saw_sync = true;
    } catch (const CompletionError&) {
        saw_completion = true;
    }
    assert(saw_sync == (fail_before >= 0));
    assert(saw_completion == completion_error);
    assert(q.count == 0);
    assert(q.normal_waits == (fail_before < 0 ? 1 : 0));
    assert(q.cleanup_waits == (saw_sync || saw_completion ? 1 : 0));
    for (int i = 0; i < 3; ++i)
        assert(dest[i] == (fail_before < 0 || i < fail_before ? source[i] : 0));
}

// PR #286 (bba602154c), #285: at 32 KiB the 24/28 KiB snapshots fit separately, not together.
void exercise_retention(bool prompt_only, size_t budget_kib) {
    b70::HostPrefixCache cache(true, budget_kib * 1024, 1);
    const b70::HostCacheKey key{};
    const std::vector<int32_t> prompt{10, 20};
    const std::vector<int32_t> generated{10, 20, 30};
    const std::vector<int32_t> extended{10, 20, 30, 40};
    auto save = [&](const std::vector<int32_t>& ids, size_t kib, int next) {
        if (!cache.prepare_slot(key, ids.data(), ids.size(), kib * 1024, next)) return false;
        b70::HostCacheEntry entry;
        entry.key = key;
        entry.tokens = ids;
        entry.next_tok = next;
        entry.rank_blobs.resize(1);
        entry.rank_blobs[0].resize(kib * 1024);
        return cache.insert(std::move(entry));
    };
    auto find = [&](const std::vector<int32_t>& ids) {
        return cache.find_longest_prefix(key, ids.data(), ids.size(), false);
    };
    assert(save(prompt, 24, 30));
    if (!prompt_only) assert(save(generated, 28, -1) == (budget_kib >= 28));
    const bool final_saved = !prompt_only && budget_kib >= 28;
    const bool prompt_kept = !final_saved || budget_kib >= 52;
    const auto* retry = find(prompt);
    assert((retry != nullptr) == prompt_kept);
    if (retry) assert(retry->next_tok == 30);
    const auto* boundary = find(generated);
    assert((boundary != nullptr) == prompt_kept);
    if (boundary) assert(boundary->tokens == prompt);
    const auto* follow_up = find(extended);
    assert(follow_up && follow_up->tokens == (final_saved ? generated : prompt));
    assert(cache.used_bytes() <= budget_kib * 1024);
    assert(cache.evictions() == size_t(!prompt_kept));
}

void exercise_replacement() {
    b70::HostPrefixCache cache(true, 64, 1);
    const b70::HostCacheKey key{};
    const std::vector<int32_t> ids{10, 20};
    auto snapshot = [&](int next, uint8_t seed, size_t bytes) {
        b70::HostCacheEntry entry;
        entry.tokens = ids;
        entry.next_tok = next;
        entry.df2_valid_from = seed;
        entry.df2_ring_lo = seed + 1;
        entry.df2_ring_hi = seed + 2;
        entry.rank_blobs.resize(2);
        for (size_t r = 0; r < 2; ++r) {
            entry.rank_blobs[r].resize(bytes);
            std::fill_n(entry.rank_blobs[r].data(), bytes, seed + r);
        }
        return entry;
    };
    auto check = [&](int next, uint8_t seed, size_t bytes) {
        const auto* hit = cache.find_longest_prefix(key, ids.data(), ids.size(), false, true);
        assert(hit && hit->next_tok == next && hit->df2_valid_from == seed);
        assert(hit->df2_ring_lo == seed + 1 && hit->df2_ring_hi == seed + 2);
        assert(cache.entry_count() == 1 && cache.used_bytes() == 2 * bytes);
        assert(hit->payload_bytes == cache.used_bytes() && hit->rank_blobs.size() == 2);
        for (size_t r = 0; r < 2; ++r) {
            const auto& blob = hit->rank_blobs[r];
            assert(blob.count == bytes);
            for (size_t i = 0; i < bytes; ++i) assert(blob.data()[i] == seed + r);
        }
    };
    assert(cache.insert(snapshot(-1, 1, 32)));
    assert(!cache.prepare_slot(key, ids.data(), ids.size(), 65, 30));
    check(-1, 1, 32);  // oversized replacement leaves the original intact
    assert(cache.prepare_slot(key, ids.data(), ids.size(), 48, 30));
    // A failed recapture here must leave no stale exact hit and no byte charge.
    assert(!cache.find_longest_prefix(key, ids.data(), ids.size(), false, true));
    assert(cache.used_bytes() == 0 && cache.entry_count() == 0);
    assert(cache.insert(snapshot(30, 5, 24)));
    check(30, 5, 24);
    assert(!cache.prepare_slot(key, ids.data(), ids.size(), 48, -1));
    assert(!cache.prepare_slot(key, ids.data(), ids.size(), 48, 30));
    check(30, 5, 24);
    // Direct replacements also own their next_tok, including an unknown one.
    assert(cache.insert(snapshot(-1, 9, 16)));
    check(-1, 9, 16);
    assert(!cache.find_longest_prefix(key, ids.data(), ids.size()));
    assert(cache.insert(snapshot(42, 13, 32)));
    check(42, 13, 32);
    assert(cache.evictions() == 0);
}
} // namespace

int main() {
    for (bool save : {false, true}) {
        exercise(save, -1, false, false);
        for (bool cleanup_error : {false, true}) {
            for (int i = 0; i < 3; ++i) exercise(save, i, false, cleanup_error);
            exercise(save, -1, true, cleanup_error);
        }
    }
    exercise_replacement();
    constexpr const char* flag = "B70_QWEN4_HOST_CACHE_PROMPT_ONLY";
    unsetenv(flag);
    assert(!b70::parse_host_cache_env(1).prompt_only);
    for (const char* value : {"", "0", "true", "on", "01", "1 ", "10", "1"}) {
        setenv(flag, value, 1);
        assert(b70::parse_host_cache_env(1).prompt_only == (std::string(value) == "1"));
    }
    for (bool enabled : {false, true}) {
        setenv(flag, enabled ? "1" : "0", 1);
        const bool prompt_only = b70::parse_host_cache_env(1).prompt_only;
        for (size_t budget_kib : {24, 27, 28, 32, 51, 52}) {
            exercise_retention(prompt_only, budget_kib);
        }
    }
    std::puts("Qwen4 host snapshots: 18 copy, 12 retention, replacement and flag checks passed");
}
