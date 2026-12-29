// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/xebit4_ptr_meta.hpp — Hadamard metadata of each XeBit4 weight allocation, keyed by device pointer.
// The loader registers it and the kernel launchers look it up. Env-free and SYCL-free.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace b70 {

struct XeBit4PtrMeta {
    int had_seed = 101;
    int had_k_global = 0;
    int had_k_off = 0;
    int had_block = 128;
};

struct XeBit4MetaRegistry {
    std::mutex mu;
    std::unordered_map<const uint8_t*, XeBit4PtrMeta> map;
    std::atomic<bool> has_nondefault{false};
    std::atomic<uint64_t> gen{1u};

    static XeBit4MetaRegistry& instance() {
        static XeBit4MetaRegistry reg;
        return reg;
    }

    void set(const uint8_t* ptr, const XeBit4PtrMeta& m, int local_k) {
        if (!ptr) return;
        const bool nondef = (m.had_seed != 101 || m.had_k_off != 0 || m.had_k_global != local_k ||
                             m.had_block != ((local_k % 128 == 0) ? 128 : 64));
        std::lock_guard<std::mutex> lk(mu);
        map[ptr] = m;
        if (nondef) has_nondefault.store(true, std::memory_order_release);
        gen.fetch_add(1u, std::memory_order_release);
    }

    XeBit4PtrMeta get(const uint8_t* ptr, int default_K) {
        if (!has_nondefault.load(std::memory_order_acquire)) {
            return XeBit4PtrMeta{101, default_K, 0, (default_K % 128 == 0) ? 128 : 64};
        }
        struct CacheSlot {
            const uint8_t* ptr = nullptr;
            int default_K = 0;
            uint64_t seen_gen = 0;
            XeBit4PtrMeta val{};
        };
        static constexpr size_t NUM_SETS = 512u;
        static constexpr size_t WAYS = 4u;
        struct CacheSet {
            CacheSlot ways[WAYS]{};
            uint8_t rr = 0;
        };
        thread_local CacheSet cache[NUM_SETS]{};
        const uint64_t cur_gen = gen.load(std::memory_order_acquire);
        // Level Zero device USM allocations are >=4KiB..64KiB aligned, so shifting by 6 loses all
        // entropy in the low bits! Use Fibonacci/splitmix64 mixing across all address bits.
        uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
        h ^= h >> 16;
        h *= 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
        CacheSet& set = cache[static_cast<size_t>(h) & (NUM_SETS - 1u)];
        for (size_t w = 0; w < WAYS; ++w) {
            const CacheSlot& sl = set.ways[w];
            if (sl.ptr == ptr && sl.seen_gen == cur_gen && sl.default_K == default_K) {
                return sl.val;
            }
        }
        XeBit4PtrMeta res{101, default_K, 0, (default_K % 128 == 0) ? 128 : 64};
        uint64_t snap_gen = cur_gen;
        {
            std::lock_guard<std::mutex> lk(mu);
            snap_gen = gen.load(std::memory_order_relaxed);
            auto it = map.find(ptr);
            if (it != map.end()) res = it->second;
        }
        size_t victim = static_cast<size_t>(set.rr & (WAYS - 1u));
        for (size_t w = 0; w < WAYS; ++w) {
            if (set.ways[w].seen_gen != snap_gen) { victim = w; break; }
        }
        set.ways[victim] = CacheSlot{ptr, default_K, snap_gen, res};
        set.rr = static_cast<uint8_t>((victim + 1u) & (WAYS - 1u));
        return res;
    }

    void erase(const void* ptr) {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(mu);
        if (map.erase(static_cast<const uint8_t*>(ptr)) > 0u) {
            gen.fetch_add(1u, std::memory_order_release);
        }
    }
};

} // namespace b70
