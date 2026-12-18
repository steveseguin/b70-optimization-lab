#pragma once
// LFM3-only VMM reset policy and diagnostics (#231, #227).
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace b70::lfm3_vmm_keep {

inline bool batch_reset_enabled() noexcept {
    const char* v = std::getenv("B70_LFM3_BATCH_VMM_RESET");
    return !(v && v[0] == '0' && v[1] == '\0');
}

inline bool keep_first_page_enabled() noexcept {
    const char* v = std::getenv("B70_LFM3_KEEP_FIRST_KV_PAGE");
    return v && v[0] == '1' && v[1] == '\0';
}

inline bool stats_enabled() noexcept {
    const char* v = std::getenv("B70_LFM3_VMM_STATS");
    return v && v[0] == '1' && v[1] == '\0';
}

// Prefill can nest forward, growth and even a recovery reset on restore failure.
// Inner success must never certify the outer step or erase an earlier failure.
class HealthGuard {
    bool& healthy_;
    const bool previous_;
    const int exceptions_ = std::uncaught_exceptions();
public:
    explicit HealthGuard(bool& healthy) noexcept : healthy_(healthy), previous_(healthy) {
        healthy_ = false;
    }
    HealthGuard(const HealthGuard&) = delete;
    ~HealthGuard() {
        healthy_ = previous_ && std::uncaught_exceptions() == exceptions_;
    }
};

// A poisoned pool rejects counter reads. Diagnostics must not prevent the
// initial drain in release_all_slots(), or mask the original driver error.
template<class Pool>
size_t mapped_before_reset(const Pool& pool) noexcept {
    try { return pool.total_committed_bytes(); }
    catch (...) { return 0; }
}

template<class Pool>
void trace(const Pool& pool, const char* event, bool healthy, bool keep1, bool batch,
           int committed_pos, size_t mapped_before = 0) noexcept {
    try {
        const size_t mapped = pool.total_committed_bytes();
        std::fprintf(stderr, "[LFM3-VMM] event=%s healthy=%d keep1=%d batch=%d committed_pos=%d "
                     "mapped_bytes=%zu free_pool_bytes=%zu physical_bytes=%zu creates=%zu unmapped_bytes=%zu\n",
                     event, int(healthy), int(keep1), int(batch), committed_pos, mapped,
                     pool.free_pool_bytes(), pool.total_physical_allocated_bytes(), pool.physical_create_count(),
                     mapped_before > mapped ? mapped_before - mapped : size_t{0});
    } catch (...) {}  // Counters are optional, including during recovery.
}

} // namespace b70::lfm3_vmm_keep
