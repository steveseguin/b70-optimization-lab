// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/moe_scratch_pool.hpp — per-queue grouped MoE metadata/work scratch pool extracted from xe2_gemv.hpp.
// Env-free. Each distinct queue owns an immutable Entry (preventing cross-queue live-buffer frees and
// context-replacement races), and buffers are freed only after a wait on that queue succeeds.

#ifndef B70_SHARED_HOST_ONLY
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

namespace b70 {

struct MoeGroupPlan {
    int32_t* d_num_tiles   = nullptr; // [2]: [0]=num_tiles, [1]=active_pairs
    int32_t* d_tile_exp    = nullptr; // [max_tiles]: local expert index (eid - exp_lo)
    int32_t* d_tile_start  = nullptr; // [max_tiles]: start row in [0..active_pairs)
    int32_t* d_tile_len    = nullptr; // [max_tiles]: tile token count in [1..m_tile]
    int32_t* d_sorted_tok  = nullptr; // [total_pairs]: token index m in [0..M)
    int32_t* d_sorted_slot = nullptr; // [total_pairs]: slot index m*top_k+k_i
    int32_t* d_slot_to_pos = nullptr; // [total_pairs]: slot -> pos (-1 if outside [exp_lo, exp_hi))
    int max_tiles   = 0;
    int total_pairs = 0;
    int m_tile      = 16;
};

struct MoeScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        int32_t* d_meta = nullptr; // [2 + 3*tile_cap + 3*pair_cap]
        size_t meta_cap = 0;
        float* d_work = nullptr;   // shared grouped output buffer for Gate+Up / Down
        size_t work_cap = 0;

        Entry(const sycl::device& d, const sycl::context& c, const sycl::queue& q_in)
            : dev(d), ctx(c), q(q_in) {}
    };

    std::mutex mu;
    std::vector<std::unique_ptr<Entry>> entries;

    ~MoeScratchPool() {
        for (auto& up : entries) {
            auto& e = *up;
            bool drained = false;
            try { e.q.wait(); drained = true; } catch (...) {}
            if (!drained) continue;
            if (e.d_meta) { try { sycl::free(e.d_meta, e.ctx); } catch (...) {} }
            if (e.d_work) { try { sycl::free(e.d_work, e.ctx); } catch (...) {} }
        }
    }

    template <typename T>
    static void drain_and_free(sycl::queue& q, const sycl::context& ctx, T*& ptr, size_t& cap) {
        if (!ptr) return;
        q.wait();
        sycl::free(ptr, ctx);
        ptr = nullptr;
        cap = 0;
    }

    Entry& get_entry_locked(sycl::queue& q) {
        for (auto& up : entries) {
            if (up->q == q) return *up;
        }
        entries.push_back(std::make_unique<Entry>(q.get_device(), q.get_context(), q));
        return *entries.back();
    }

    void acquire(sycl::queue& q, int max_tiles, int total_pairs, size_t need_work_floats,
                 MoeGroupPlan& plan, float*& out_work) {
        std::lock_guard<std::mutex> lk(mu);
        Entry& e = get_entry_locked(q);
        const size_t t_stride = (static_cast<size_t>(max_tiles) + 15u) & ~size_t(15u);
        const size_t p_stride = (static_cast<size_t>(total_pairs) + 15u) & ~size_t(15u);
        const size_t need_meta = 16u + 3u * t_stride + 3u * p_stride;
        if (need_meta > e.meta_cap) {
            drain_and_free(e.q, e.ctx, e.d_meta, e.meta_cap);
            e.d_meta = sycl::malloc_device<int32_t>(need_meta, e.dev, e.ctx);
            if (!e.d_meta) throw std::runtime_error("MoeScratchPool: failed to allocate meta scratch");
            e.meta_cap = need_meta;
        }
        if (need_work_floats > e.work_cap) {
            drain_and_free(e.q, e.ctx, e.d_work, e.work_cap);
            e.d_work = sycl::malloc_device<float>(need_work_floats, e.dev, e.ctx);
            if (!e.d_work) throw std::runtime_error("MoeScratchPool: failed to allocate work scratch");
            e.work_cap = need_work_floats;
        }
        int32_t* base = e.d_meta;
        plan.d_num_tiles   = base;
        plan.d_tile_exp    = base + 16u;
        plan.d_tile_start  = plan.d_tile_exp    + t_stride;
        plan.d_tile_len    = plan.d_tile_start  + t_stride;
        plan.d_sorted_tok  = plan.d_tile_len    + t_stride;
        plan.d_sorted_slot = plan.d_sorted_tok  + p_stride;
        plan.d_slot_to_pos = plan.d_sorted_slot + p_stride;
        plan.max_tiles     = max_tiles;
        plan.total_pairs   = total_pairs;
        out_work = e.d_work;
    }
};

inline MoeScratchPool& moe_scratch_pool() {
    static MoeScratchPool pool;
    return pool;
}

} // namespace b70
#endif
