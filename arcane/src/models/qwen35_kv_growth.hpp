#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b70::q35_kv {

// Each bank is one rank's full-attention K/V pairs, or the full-width nextn
// pair on rank zero. All slots in a bank have the same row size and high water.
// One submitting thread, independent in-order queues. No allocation on rollback.
inline size_t product(size_t n, size_t width) {
    if (!width || n > std::numeric_limits<size_t>::max() / width)
        throw std::length_error("Qwen35 KV size overflow");
    return n * width;
}

inline int end_position(int pos, size_t rows, int limit) {
    if (pos < 0 || pos > limit || rows > size_t(limit - pos))
        throw std::length_error("Qwen35 KV context exceeded");
    return pos + int(rows);
}

struct DraftPlan { int k, cooldown; };

inline DraftPlan plan(int pos, int limit, int max_new, int depth, bool ready, bool adaptive,
                      double acceptance, int cooldown) {
    if (!ready || pos <= 0 || pos >= limit || max_new <= 1) return {0, cooldown};
    const int k = std::min({depth, max_new - 1, limit - pos - 1});
    if (k <= 0) return {0, cooldown};
    if (!adaptive || acceptance >= 0.42) return {k, cooldown};
    if (acceptance >= 0.25) return {1, cooldown};
    return cooldown > 0 ? DraftPlan{0, cooldown - 1} : DraftPlan{1, 12};
}

struct Usage {
    size_t reserved, mapped, live, retained; // retained = unmapped physical free list
    size_t physical() const { return mapped + retained; }
};

template<class Pool>
class Growth {
    struct Bank {
        int rank, slots;
        size_t row;
        std::unique_ptr<Pool> pool;
        size_t mapped = 0; // per slot, only published once every rank succeeds
        size_t needed = 0, old_free = 0;
    };
    std::vector<Bank> banks_;
    int limit_ = 0, covered_ = 0;
    bool failed_ = false;

    void check() const {
        if (failed_) throw std::logic_error("Qwen35 KV rollback/reset failed; discard graph");
    }

public:
    bool active() const noexcept { return !banks_.empty(); }
    size_t count() const noexcept { return banks_.size(); }
    int covered() const { check(); return covered_; }
    Pool& pool(size_t i) const { check(); return *banks_.at(i).pool; }

    template<class Device>
    void add(int rank, int slots, size_t row, int limit, Device& device) {
        check();
        if (rank < 0 || slots <= 0 || limit <= 0 || covered_ || (active() && limit != limit_))
            throw std::logic_error("Qwen35 invalid KV bank");
        const size_t bytes = product(size_t(limit), row);
        // The pool compares its reserve with the hardware's free memory: under B70_VRAM_CAP_MIB it must cover the
        // capped-off part too. A Device without caps keeps the plain reserve.
        const size_t reserve = [&] {
            if constexpr (requires { device.vmm_reserve_bytes(); }) return device.vmm_reserve_bytes();
            else return device.total_mem() - device.vram_limit();
        }();
        auto p = std::make_unique<Pool>(device.q, slots, bytes, device.vram_limit(), reserve);
        banks_.push_back({rank, slots, row, std::move(p)});
        limit_ = limit;
    }
    void undo_add() { banks_.pop_back(); } // only for an unpublished drafter
    void discard_empty_banks() { banks_.clear(); } // reservation fallback at load

    Usage usage(size_t i, int live) const {
        const auto& b = banks_.at(i);
        const auto& p = pool(i);
        if (live < 0 || live > covered_) throw std::logic_error("Qwen35 unmapped live KV");
        return {p.slot_va_size() * b.slots, p.total_committed_bytes(),
                size_t(live) * b.row * b.slots, p.free_pool_bytes()};
    }
    size_t physical() const {
        size_t bytes = 0;
        for (const auto& b : banks_) bytes += b.pool->total_physical_allocated_bytes();
        return bytes;
    }
    size_t physical(int rank) const {
        size_t bytes = 0;
        for (const auto& b : banks_)
            if (b.rank == rank) bytes += b.pool->total_physical_allocated_bytes();
        return bytes;
    }
    // Minimum page-rounded physical KV bytes still needed for `tokens` rows across every attached bank on `rank`
    // (including e.g. a rank-0 MTP drafter bank). Returns 0 when inactive.
    size_t min_uncommitted_bytes(int rank, int tokens) const {
        if (!active() || tokens <= 0) return 0;
        const size_t rows = static_cast<size_t>(std::min(limit_, tokens));
        size_t total = 0;
        for (const auto& b : banks_) {
            if (b.rank != rank || !b.pool || b.slots <= 0) continue;
            const size_t page = b.pool->page_size();
            if (b.row > 0 && rows > std::numeric_limits<size_t>::max() / b.row)
                return std::numeric_limits<size_t>::max();
            const size_t raw = rows * b.row;
            const size_t per_slot = page > 0
                ? (raw > std::numeric_limits<size_t>::max() - (page - 1)
                       ? std::numeric_limits<size_t>::max()
                       : ((raw + page - 1) / page) * page)
                : raw;
            const size_t n_slots = static_cast<size_t>(b.slots);
            if (n_slots > 0 && per_slot > std::numeric_limits<size_t>::max() / n_slots)
                return std::numeric_limits<size_t>::max();
            const size_t bank_bytes = per_slot * n_slots;
            if (bank_bytes > std::numeric_limits<size_t>::max() - total)
                return std::numeric_limits<size_t>::max();
            total += bank_bytes;
        }
        return total;
    }

    // budget(rank) is the usable device cap less static allocations. Count
    // page padding and both banks on rank zero before mapping the first slot.
    template<class Budget>
    void ensure(int end, Budget budget) {
        check();
        if (!active()) return;
        if (end < 0 || end > limit_) throw std::length_error("Qwen35 KV end outside context");
        if (end <= covered_) return;
        size_t common = size_t(limit_);
        for (auto& b : banks_) {
            const size_t page = b.pool->page_size();
            const size_t n = size_t(end) * b.row;
            b.needed = product(n / page + (n % page != 0), page);
            b.old_free = b.pool->free_pool_bytes() / page;
            common = std::min(common, b.needed / b.row);
        }
        for (const auto& b : banks_) {
            size_t left = budget(b.rank);
            for (const auto& x : banks_) if (x.rank == b.rank) {
                const size_t bytes = std::max(product(x.needed, size_t(x.slots)),
                                              x.pool->total_physical_allocated_bytes());
                if (bytes > left) throw std::length_error("Qwen35 KV rank budget exceeded");
                left -= bytes;
            }
        }
        try {
            for (auto& b : banks_) if (b.needed > b.mapped)
                for (int s = 0; s < b.slots; ++s)
                    b.pool->ensure_committed(s, b.needed); // synchronous clear on newly mapped pages
        } catch (...) {
            // A failing pool rolls back its own slot. Undo every earlier slot
            // and bank, including cached handles created by this transaction.
            for (auto it = banks_.rbegin(); it != banks_.rend(); ++it) {
                auto& b = *it;
                if (b.needed <= b.mapped) continue;
                try {
                    for (int s = b.slots; s-- > 0;) b.pool->release_slot(s, b.mapped);
                    b.pool->shrink_free_pool(b.old_free);
                } catch (...) { failed_ = true; } // still unwind the other ranks
            }
            check();
            throw;
        }
        for (auto& b : banks_) b.mapped = b.needed;
        covered_ = int(common);
    }

    // Rejection and rewind change only the graph's live cursor. Keep mapped
    // tails out of snapshots/attention and overwrite each row before reading.
    void reset() {
        check();
        covered_ = 0;
        failed_ = true;
        for (auto& b : banks_) {
            b.pool->release_all_slots();
            b.mapped = 0;
            b.pool->shrink_free_pool();
        }
        failed_ = false;
    }
};

} // namespace b70::q35_kv
