#include "qwen4_vmm_preflight.hpp"

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct MockPool {
    size_t page = 2ULL << 20;
    size_t physical_bytes = 0;
    size_t free_bytes = 0;
    int fail_slot = -1;
    bool fail_release = false;
    bool released = false;
    bool shrunk = false;
    std::vector<std::pair<int, size_t>> commits;
    std::vector<bool> zero_flags;

    size_t page_size() const { return page; }

    size_t ensure_committed(int slot, size_t bytes, bool zero_new) {
        commits.emplace_back(slot, bytes);
        zero_flags.push_back(zero_new);
        if (slot == fail_slot) throw std::runtime_error("zeVirtualMemMap failed (Level Zero 2013265921)");
        physical_bytes += page;
        return page;
    }

    void release_all_slots() {
        released = true;
        if (fail_release) throw std::runtime_error("zeVirtualMemUnmap failed");
        free_bytes += physical_bytes;
    }

    size_t shrink_free_pool(size_t target_free_pages = 0) {
        shrunk = true;
        const size_t keep = target_free_pages * page;
        const size_t dropped = free_bytes > keep ? (free_bytes - keep) : 0;
        free_bytes -= dropped;
        physical_bytes -= dropped;
        return dropped;
    }
};

int main() {
    using namespace b70::qwen4_vmm;

    // 1. Env parsing
    assert(parse_preflight_env(nullptr) == true);
    assert(parse_preflight_env("") == true);
    assert(parse_preflight_env("1") == true);
    assert(parse_preflight_env("true") == true);
    assert(parse_preflight_env("on") == true);
    assert(parse_preflight_env("0") == false);
    assert(parse_preflight_env("false") == false);
    assert(parse_preflight_env("FALSE") == false);
    assert(parse_preflight_env("off") == false);
    assert(parse_preflight_env("no") == false);

    // 2. Single-slot probe commits + zeroes slot 0 and frees everything back to 0.
    {
        MockPool p;
        preflight_vmm_pool(p, 1);
        assert(p.commits.size() == 1);
        assert(p.commits[0].first == 0 && p.commits[0].second == p.page);
        assert(p.zero_flags[0] == true);
        assert(p.released && p.shrunk);
        assert(p.physical_bytes == 0 && p.free_bytes == 0);
    }

    // 3. Multi-slot (90 GiB 8x20 = 160 slots) probes both ends [0, 159] and leaves 0 B allocated.
    {
        MockPool p;
        preflight_vmm_pool(p, 160);
        assert(p.commits.size() == 2);
        assert(p.commits[0].first == 0 && p.commits[0].second == p.page);
        assert(p.commits[1].first == 159 && p.commits[1].second == p.page);
        assert(p.zero_flags[0] == true && p.zero_flags[1] == true);
        assert(p.released && p.shrunk);
        assert(p.physical_bytes == 0 && p.free_bytes == 0);
    }

    // 4. Slot 0 failure cleans up and rethrows.
    {
        MockPool p;
        p.fail_slot = 0;
        bool threw = false;
        try {
            preflight_vmm_pool(p, 160);
        } catch (const std::runtime_error& e) {
            threw = true;
            assert(std::string(e.what()).find("zeVirtualMemMap") != std::string::npos);
        }
        assert(threw && p.released && p.shrunk && p.physical_bytes == 0);
    }

    // 5. High-slot failure (159) releases slot 0's page back to 0 B before rethrowing.
    {
        MockPool p;
        p.fail_slot = 159;
        bool threw = false;
        try {
            preflight_vmm_pool(p, 160);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw && p.released && p.shrunk && p.physical_bytes == 0 && p.free_bytes == 0);
    }

    // 6. Teardown error during rollback does not mask the original commit error.
    {
        MockPool p;
        p.fail_slot = 159;
        p.fail_release = true;
        std::string msg;
        try {
            preflight_vmm_pool(p, 160);
        } catch (const std::runtime_error& e) {
            msg = e.what();
        }
        assert(msg.find("zeVirtualMemMap") != std::string::npos);
    }

    // 7. Invalid inputs.
    {
        MockPool p;
        bool threw = false;
        try { preflight_vmm_pool(p, 0); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
        threw = false;
        p.page = 0;
        try { preflight_vmm_pool(p, 1); } catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }

    // 8. Fail-fast vs static-KV fallback policy.
    const size_t gib = 1ULL << 30;
    // Issue #528 case: 90 GiB wide KV on 32 GiB B70 (6 GiB free, 0.5 GiB reserve) -> fail fast!
    assert(should_fail_fast_on_vmm_error(false, 90 * gib, 6 * gib, gib / 2) == true);
    // Forced B70_VMM_KV=1 -> always fail fast even if static fits.
    assert(should_fail_fast_on_vmm_error(true, 1 * gib, 10 * gib, gib / 2) == true);
    // Reserve exceeded -> fail fast.
    assert(should_fail_fast_on_vmm_error(false, 1, gib / 4, gib / 2) == true);
    // Small config fitting in free VRAM with !forced -> fall back cleanly to static KV.
    assert(should_fail_fast_on_vmm_error(false, 1 * gib, 10 * gib, gib / 2) == false);
    assert(should_fail_fast_on_vmm_error(false, 9 * gib, 10 * gib, gib) == false);
    assert(should_fail_fast_on_vmm_error(false, 9 * gib + 1, 10 * gib, gib) == true);

    const std::string err = format_boot_error(1, 90 * gib, 90 * gib, 6 * gib, gib / 2, "zeVirtualMemMap failed");
    assert(err.find("card 1") != std::string::npos);
    assert(err.find("92160.00 MiB") != std::string::npos);
    assert(err.find("zeVirtualMemMap failed") != std::string::npos);
    assert(err.find("VM_BIND") != std::string::npos);

    std::puts("QWEN4_W24K_VMM_PREFLIGHT_CPU_OK cases=8");
    return 0;
}
