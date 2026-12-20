#pragma once

// Host-only boot preflight helper for Qwen4 VMM Paged KV (Issue #528).
//
// Level Zero's zeVirtualMemReserve can succeed on older kernels/drivers (e.g.
// Linux 6.18 LTS) while the first physical backing + VM_BIND + GPU write at
// generate time fails. Probing one page at both ends of the reserved VA span
// during init_vmm_kv() catches that at boot before reporting @@READY, and
// guarantees 0 physical bytes remain allocated after the probe.

#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace b70::qwen4_vmm {

inline bool parse_preflight_env(const char* env) noexcept {
    if (!env || !*env) return true;
    const std::string_view sv(env);
    auto eq_ci = [sv](std::string_view lit) noexcept {
        if (sv.size() != lit.size()) return false;
        for (size_t i = 0; i < sv.size(); ++i) {
            unsigned char c = static_cast<unsigned char>(sv[i]);
            if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + ('a' - 'A'));
            if (static_cast<char>(c) != lit[i]) return false;
        }
        return true;
    };
    return !(eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no"));
}

inline bool preflight_enabled() noexcept {
    return parse_preflight_env(std::getenv("B70_QWEN4_VMM_PREFLIGHT"));
}

// Fail fast at boot when static KV fallback cannot possibly fit in VRAM (or
// when the user explicitly forced B70_VMM_KV=1). Smaller configs that fit in
// free VRAM still fall back cleanly to static KV.
inline bool should_fail_fast_on_vmm_error(bool forced,
                                          size_t static_bytes_per_rank,
                                          size_t free_vram_bytes,
                                          size_t reserve_bytes) noexcept {
    if (forced) return true;
    if (free_vram_bytes <= reserve_bytes) return true;
    return static_bytes_per_rank > (free_vram_bytes - reserve_bytes);
}

inline std::string format_boot_error(int card_idx,
                                     size_t reserved_va_bytes,
                                     size_t static_bytes_per_rank,
                                     size_t free_vram_bytes,
                                     size_t reserve_bytes,
                                     const char* reason) {
    constexpr double mib = 1048576.0;
    const size_t avail_bytes = free_vram_bytes > reserve_bytes ? (free_vram_bytes - reserve_bytes) : 0;
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    os << "Qwen4 VMM Paged KV boot preflight failed on card " << card_idx
       << " (reserved_va=" << (reserved_va_bytes / mib) << " MiB"
       << ", static_kv_needed=" << (static_bytes_per_rank / mib) << " MiB"
       << ", usable_vram=" << (avail_bytes / mib) << " MiB"
       << ", reserve=" << (reserve_bytes / mib) << " MiB): "
       << (reason && *reason ? reason : "unknown error")
       << ". Host kernel/Xe driver may not support physical backing/VM_BIND for this VMM span; "
       << "reduce --slots/--ctx or upgrade kernel/driver.";
    return os.str();
}

// Commit and zero one page at slot 0 and at total_slots - 1 (when > 1) to
// verify physical allocation, VM_BIND, access attributes, and GPU touch across
// the full reserved VA span, then immediately unmap and destroy the probe pages.
template <class Pool>
void preflight_vmm_pool(Pool& pool, int total_slots) {
    if (total_slots <= 0)
        throw std::invalid_argument("VMM preflight requires at least one slot");
    const size_t page = pool.page_size();
    if (!page)
        throw std::runtime_error("VMM preflight returned zero page size");
    try {
        (void)pool.ensure_committed(0, page, true);
        if (total_slots > 1) (void)pool.ensure_committed(total_slots - 1, page, true);
    } catch (...) {
        try {
            pool.release_all_slots();
            pool.shrink_free_pool(0);
        } catch (...) {}
        throw;
    }
    pool.release_all_slots();
    pool.shrink_free_pool(0);
}

} // namespace b70::qwen4_vmm
