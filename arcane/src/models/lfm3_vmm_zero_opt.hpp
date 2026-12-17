#pragma once
// Issue #225: LFM3-only opt-in skip of redundant clears on newly mapped VMM KV pages.
// The shared VMM pool remains unchanged and zero_new=true remains the default.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

#if defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

namespace b70::lfm3_vmm_zero {

enum class Poison : uint8_t { off, nan, finite };

struct Config {
    bool zero_new = true;
    Poison poison = Poison::off;
};

inline bool ascii_ieq(const char* value, const char* expected) noexcept {
    if (!value) return false;
    while (*value && *expected) {
        if (std::tolower(static_cast<unsigned char>(*value)) !=
            std::tolower(static_cast<unsigned char>(*expected))) return false;
        ++value;
        ++expected;
    }
    return *value == *expected;
}

inline Config config_from_env() noexcept {
    Config cfg;
    const char* skip = std::getenv("B70_LFM3_SKIP_NEW_KV_CLEAR");
    // Only the exact string "1" opts in. Unknown values fail closed to the
    // pool's synchronous clear; in particular "true" and "10" do not opt in.
    cfg.zero_new = !(skip && skip[0] == '1' && skip[1] == '\0');
    if (cfg.zero_new) return cfg;
    const char* poison = std::getenv("B70_LFM3_VMM_POISON_NEW");
    if (ascii_ieq(poison, "nan")) cfg.poison = Poison::nan;
    else if (ascii_ieq(poison, "finite")) cfg.poison = Poison::finite;
    return cfg;
}

// Grow every plane to one common committed prefix. VmmKvPool rolls back the
// throwing plane; this transaction rolls back earlier planes as well. A failed
// rollback invalidates the high-water mark instead of exposing a stale prefix.
template <class Pool, class PoisonNew>
int grow(Pool& pool, int slots, size_t row_bytes, int max_ctx, int end_pos,
         int& committed_pos, const Config& cfg, PoisonNew&& poison_new) {
    if (end_pos <= committed_pos) return committed_pos;
    const int previous_pos = committed_pos;
    const size_t previous_bytes = static_cast<size_t>(previous_pos) * row_bytes;
    const size_t needed = static_cast<size_t>(end_pos) * row_bytes;
    size_t common_end = static_cast<size_t>(max_ctx);
    int mapped_slots = 0;
    try {
        for (int s = 0; s < slots; ++s) {
            const size_t before = pool.committed_bytes(s);
            const size_t mapped = pool.ensure_committed(s, needed, cfg.zero_new);
            ++mapped_slots;  // include this plane if the test-only poison throws
            common_end = std::min(common_end, mapped / row_bytes);
            if (!cfg.zero_new && cfg.poison != Poison::off && mapped > before)
                poison_new(s, before, mapped, cfg.poison);
        }
    } catch (...) {
        committed_pos = 0;
        std::exception_ptr rollback_error;
        for (int s = 0; s < mapped_slots; ++s) {
            try { pool.release_slot(s, previous_bytes); }
            catch (...) { if (!rollback_error) rollback_error = std::current_exception(); }
        }
        if (rollback_error) {
            std::fputs("[LFM3] VMM growth rollback failed; committed prefix invalidated\n", stderr);
            std::rethrow_exception(rollback_error);
        }
        committed_pos = previous_pos;
        throw;
    }
    committed_pos = static_cast<int>(common_end);
    return committed_pos;
}

#if defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
struct PoisonNewKernel {
    uint16_t* dst;
    size_t bytes;
    uint16_t bits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t block = it.get_global_linear_id();
        if (block < bytes / 16) {
            sycl::vec<uint16_t, 8>(bits).store(block, dst);
        } else if (block == bytes / 16) {
            for (size_t i = 0; i < (bytes % 16) / 2; ++i) dst[block * 8 + i] = bits;
        }
    }
};

inline uint16_t poison_bits(Poison mode) noexcept {
    return mode == Poison::nan ? uint16_t{0x7e00} : uint16_t{0x7bff};
}

// Native VMM VA needs a compute kernel, like VmmKvPool's clear. The in-order
// queue orders this fill before every subsequent K/V write and attention read.
inline void poison_new(sycl::queue& q, void* slot, size_t before, size_t mapped, Poison mode) {
    if (mode == Poison::off || mapped <= before) return;
    const size_t bytes = mapped - before;
    auto* dst = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(slot) + before);
    const size_t blocks = bytes / 16 + ((bytes % 16) != 0);
    const size_t global = std::max<size_t>(64, (blocks + 63) / 64 * 64);
    q.parallel_for(sycl::nd_range<1>{global, 64},
                   PoisonNewKernel{dst, bytes, poison_bits(mode)});
    q.wait_and_throw();  // test-only: surface fill errors before exposing the prefix
}
#endif

} // namespace b70::lfm3_vmm_zero
