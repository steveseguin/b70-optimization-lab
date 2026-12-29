// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/xebit4_scratch_pool.hpp — per-device Hadamard sign vectors and rotation scratch of the XeBit4 launchers.
// Env-free. kernels/quant/xe2_xebit4.hpp includes this file for the type only: its launchers take the pool as an
// argument, and callers pass xebit4_scratch_pool().

#include "xebit4_signs.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <utility>
#include <vector>

namespace b70 {

namespace w8g_xebit4 {
// Wave-8G (Kimi K3.1 Pro, bench_w8g_xebit4.cpp): device-only unique-expert plan for the grouped
// M = 6..8 MoE kernels, built by MoeGroupW8GKernel and read by MoeGUW8GKernel / MoeDownW8GKernel.
struct MoePlanW8G {
    int32_t n_unique;
    int32_t eid[64];
    int32_t count[64];
    int32_t pair_idx[64 * 8];
};
} // namespace w8g_xebit4

// A buffer is freed only after a wait on its queue succeeded. When the wait fails, kernels may still use the memory,
// so the pool leaks it.
struct XeBit4ScratchPool {
    static constexpr int MAX_FAST_SIGNS = 8;
    struct SignEntry {
        int seed = 0;
        int K = 0;
        const int8_t* ptr = nullptr;
    };
    // Wave-8G: a lazily allocated, grow-only device buffer (same fast-path / locked-path protocol as x_rot_f32).
    struct LazyDevBuf {
        void* ptr = nullptr;
        size_t cap = 0; // bytes
        std::atomic<void*> ptr_fast{nullptr};
        std::atomic<size_t> cap_fast{0};
    };
    struct DevEntry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        std::map<std::pair<int, int>, int8_t*> signs; // (had_seed, K_global) -> device int8_t[K_global]
        SignEntry fast_signs[MAX_FAST_SIGNS]{};
        std::atomic<int> fast_sign_count{0};
        float* x_rot_f32 = nullptr;
        size_t x_rot_f32_cap = 0;
        std::atomic<float*> x_rot_f32_fast{nullptr};
        std::atomic<size_t> x_rot_f32_cap_fast{0};
        sycl::half* x_rot_f16 = nullptr;
        size_t x_rot_f16_cap = 0;
        std::atomic<sycl::half*> x_rot_f16_fast{nullptr};
        std::atomic<size_t> x_rot_f16_cap_fast{0};
        // Wave-8K: content generation for the shared FP16 rotation and its derived per-row INT8 form.
        // acquire_rot_f16() is a conservative WRITE acquisition (including external GDN callers);
        // borrow_rot_f16() is the non-invalidating read path for launch_xebit4_gemm(reuse_rot=true).
        std::atomic<uint64_t> rot_f16_gen{1};
        std::atomic<uint64_t> q8_rot_gen{0};
        std::atomic<const sycl::half*> q8_src_ptr{nullptr};
        std::atomic<int> q8_mpad{0};
        std::atomic<int> q8_k{0};
        LazyDevBuf q8_rot;
        LazyDevBuf q8_scale;
        float* ks_buf = nullptr;
        size_t ks_cap = 0;
        std::atomic<float*> ks_buf_fast{nullptr};
        std::atomic<size_t> ks_cap_fast{0};
        // Wave-8G M = 6..8 scratch (one in-order queue per device; reused only after the consumer launch).
        LazyDevBuf w8g_moe_plan;       // MoePlanW8G (2,564 B)
        LazyDevBuf w8g_moe_partial;    // [64 pairs, E] FP32 weighted down partials (512 KiB at E = 2048)
        LazyDevBuf w8g_shexp_act_rot;  // [8, 512] FP32 FWHT-rotated shared-expert activation
        LazyDevBuf w8g_shexp_gate;     // [8] FP32 shared-expert sigmoid gate
        DevEntry(sycl::device d, sycl::context c, sycl::queue qq) : dev(std::move(d)), ctx(std::move(c)), q(std::move(qq)) {}
        template <class Fn>
        void for_each_w8g(Fn&& fn) {
            fn(w8g_moe_plan);
            fn(w8g_moe_partial);
            fn(w8g_shexp_act_rot);
            fn(w8g_shexp_gate);
            fn(q8_rot);
            fn(q8_scale);
        }
    };

    static uint64_t next_pool_id() noexcept {
        static std::atomic<uint64_t> next{1u};
        return next.fetch_add(1u, std::memory_order_relaxed);
    }

    const uint64_t pool_id = next_pool_id();
    std::mutex mu;
    std::vector<std::unique_ptr<DevEntry>> entries;
    std::atomic<uint64_t> pool_gen{1u};

    ~XeBit4ScratchPool() {
        for (auto& up : entries) {
            auto& e = *up;
            bool drained = false;
            try { e.q.wait(); drained = true; } catch (...) {}
            if (!drained) continue;
            for (auto& kv : e.signs) {
                if (kv.second) { try { sycl::free(kv.second, e.ctx); } catch (...) {} }
            }
            if (e.x_rot_f32) { try { sycl::free(e.x_rot_f32, e.ctx); } catch (...) {} }
            if (e.x_rot_f16) { try { sycl::free(e.x_rot_f16, e.ctx); } catch (...) {} }
            if (e.ks_buf)    { try { sycl::free(e.ks_buf,    e.ctx); } catch (...) {} }
            e.for_each_w8g([&](LazyDevBuf& b) {
                if (b.ptr) { try { sycl::free(b.ptr, e.ctx); } catch (...) {} }
            });
        }
    }

    // One DevEntry per distinct queue handle: device and context are immutable for a queue,
    // eliminating cross-queue live-buffer frees and context-replacement races against fast_signs.
    DevEntry& get_entry_locked(sycl::queue& q) {
        for (auto& up : entries) {
            if (up->q == q) return *up;
        }
        entries.push_back(std::make_unique<DevEntry>(q.get_device(), q.get_context(), q));
        return *entries.back();
    }

    // Lock-free thread-local (pool_id, queue) -> DevEntry* lookup.
    DevEntry* fast_entry(sycl::queue& q) {
        struct TlsCache {
            uint64_t pool_id = 0;
            std::optional<sycl::queue> q;
            uint64_t seen_gen = 0;
            DevEntry* e = nullptr;
        };
        thread_local TlsCache tls{};
        const uint64_t g = pool_gen.load(std::memory_order_acquire);
        if (tls.pool_id == pool_id && tls.q && *tls.q == q && tls.seen_gen == g && tls.e != nullptr) {
            return tls.e;
        }
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        tls = TlsCache{pool_id, q, pool_gen.load(std::memory_order_relaxed), &e};
        return &e;
    }

    const int8_t* get_signs(sycl::queue& q, int had_seed, int K_global) {
        DevEntry* fe = fast_entry(q);
        const int cnt = fe->fast_sign_count.load(std::memory_order_acquire);
        for (int i = 0; i < cnt; ++i) {
            if (fe->fast_signs[i].seed == had_seed && fe->fast_signs[i].K == K_global) {
                return fe->fast_signs[i].ptr;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        auto key = std::make_pair(had_seed, K_global);
        auto it = e.signs.find(key);
        if (it != e.signs.end()) return it->second;
        auto h_signs = std::make_unique<std::vector<int8_t>>(xebit4_generate_signs(K_global, had_seed));
        int8_t* d_s = sycl::malloc_device<int8_t>(static_cast<size_t>(K_global), e.dev, e.ctx);
        if (!d_s) throw std::runtime_error("XeBit4ScratchPool: failed to allocate sign vector");
        bool submitted = false;
        bool drained = false;
        try {
            q.memcpy(d_s, h_signs->data(), static_cast<size_t>(K_global));
            submitted = true;
            q.wait();
            drained = true;
        } catch (...) {
            if (!submitted || drained) {
                try { sycl::free(d_s, e.ctx); } catch (...) {}
            } else {
                // Retain both host source and device destination if DMA completion could not be confirmed.
                (void)h_signs.release();
            }
            throw;
        }
        e.signs.emplace(key, d_s);
        const int cur = e.fast_sign_count.load(std::memory_order_relaxed);
        if (cur < MAX_FAST_SIGNS) {
            e.fast_signs[cur] = SignEntry{had_seed, K_global, d_s};
            e.fast_sign_count.store(cur + 1, std::memory_order_release);
        }
        return d_s;
    }

    static bool drain_and_free(sycl::queue& q, void* p, const sycl::context& ctx) noexcept {
        if (!p) return true;
        bool drained = false;
        try { q.wait(); drained = true; } catch (...) {}
        if (!drained) return false;
        try { sycl::free(p, ctx); } catch (...) {}
        return true;
    }

    float* acquire_rot_f32(sycl::queue& q, size_t need_elems) {
        DevEntry* fe = fast_entry(q);
        if (need_elems <= fe->x_rot_f32_cap_fast.load(std::memory_order_acquire)) {
            return fe->x_rot_f32_fast.load(std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        if (need_elems > e.x_rot_f32_cap) {
            e.x_rot_f32_cap_fast.store(0, std::memory_order_release);
            if (e.x_rot_f32) {
                if (!drain_and_free(q, e.x_rot_f32, e.ctx))
                    throw std::runtime_error("XeBit4ScratchPool: queue wait failed before growing x_rot_f32");
                e.x_rot_f32 = nullptr; e.x_rot_f32_cap = 0;
            }
            e.x_rot_f32 = sycl::malloc_device<float>(need_elems, e.dev, e.ctx);
            if (!e.x_rot_f32) throw std::runtime_error("XeBit4ScratchPool: failed to allocate x_rot_f32");
            e.x_rot_f32_cap = need_elems;
            e.x_rot_f32_fast.store(e.x_rot_f32, std::memory_order_relaxed);
            e.x_rot_f32_cap_fast.store(need_elems, std::memory_order_release);
        }
        return e.x_rot_f32;
    }

    sycl::half* acquire_rot_f16(sycl::queue& q, size_t need_elems) {
        return acquire_rot_f16_impl(q, need_elems, true);
    }

    // Read-only borrow for an already-produced P_rot. All other callers conservatively use the
    // write acquisition above, which also covers producers located outside xe2_xebit4.hpp.
    sycl::half* borrow_rot_f16(sycl::queue& q, size_t need_elems) {
        return acquire_rot_f16_impl(q, need_elems, false);
    }

    sycl::half* acquire_rot_f16_impl(sycl::queue& q, size_t need_elems, bool write) {
        DevEntry* fe = fast_entry(q);
        if (write) fe->rot_f16_gen.fetch_add(1u, std::memory_order_acq_rel);
        if (need_elems <= fe->x_rot_f16_cap_fast.load(std::memory_order_acquire)) {
            return fe->x_rot_f16_fast.load(std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        if (need_elems > e.x_rot_f16_cap) {
            e.x_rot_f16_cap_fast.store(0, std::memory_order_release);
            if (e.x_rot_f16) {
                if (!drain_and_free(q, e.x_rot_f16, e.ctx))
                    throw std::runtime_error("XeBit4ScratchPool: queue wait failed before growing x_rot_f16");
                e.x_rot_f16 = nullptr; e.x_rot_f16_cap = 0;
            }
            e.rot_f16_gen.fetch_add(1u, std::memory_order_acq_rel); // allocation replacement discards contents
            e.q8_rot_gen.store(0, std::memory_order_release);
            e.x_rot_f16 = sycl::malloc_device<sycl::half>(need_elems, e.dev, e.ctx);
            if (!e.x_rot_f16) throw std::runtime_error("XeBit4ScratchPool: failed to allocate x_rot_f16");
            e.x_rot_f16_cap = need_elems;
            e.x_rot_f16_fast.store(e.x_rot_f16, std::memory_order_relaxed);
            e.x_rot_f16_cap_fast.store(need_elems, std::memory_order_release);
        }
        return e.x_rot_f16;
    }

    float* acquire_ks(sycl::queue& q, size_t need_elems) {
        DevEntry* fe = fast_entry(q);
        if (need_elems <= fe->ks_cap_fast.load(std::memory_order_acquire)) {
            return fe->ks_buf_fast.load(std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        if (need_elems > e.ks_cap) {
            e.ks_cap_fast.store(0, std::memory_order_release);
            if (e.ks_buf) {
                if (!drain_and_free(q, e.ks_buf, e.ctx))
                    throw std::runtime_error("XeBit4ScratchPool: queue wait failed before growing ks_buf");
                e.ks_buf = nullptr; e.ks_cap = 0;
            }
            e.ks_buf = sycl::malloc_device<float>(need_elems, e.dev, e.ctx);
            if (!e.ks_buf) throw std::runtime_error("XeBit4ScratchPool: failed to allocate ks_buf");
            e.ks_cap = need_elems;
            e.ks_buf_fast.store(e.ks_buf, std::memory_order_relaxed);
            e.ks_cap_fast.store(need_elems, std::memory_order_release);
        }
        return e.ks_buf;
    }

    // Wave-8G scratch: lock-free when the cached capacity suffices; otherwise allocate (or grow, after
    // q.wait()) under the pool mutex, exactly like acquire_rot_f32. need_bytes must be > 0.
    void* acquire_lazy_bytes(sycl::queue& q, LazyDevBuf DevEntry::* which, size_t need_bytes, const char* fail_msg) {
        DevEntry* fe = fast_entry(q);
        LazyDevBuf& fb = fe->*which;
        if (need_bytes <= fb.cap_fast.load(std::memory_order_acquire)) {
            return fb.ptr_fast.load(std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        LazyDevBuf& b = e.*which;
        if (need_bytes > b.cap) {
            b.cap_fast.store(0, std::memory_order_release);
            if (b.ptr) {
                if (!drain_and_free(q, b.ptr, e.ctx))
                    throw std::runtime_error(fail_msg);
                b.ptr = nullptr; b.cap = 0;
            }
            b.ptr = sycl::malloc_device(need_bytes, e.dev, e.ctx);
            if (!b.ptr) throw std::runtime_error(fail_msg);
            b.cap = need_bytes;
            b.ptr_fast.store(b.ptr, std::memory_order_relaxed);
            b.cap_fast.store(need_bytes, std::memory_order_release);
        }
        return b.ptr;
    }

    int8_t* acquire_rot_q8(sycl::queue& q, size_t elems) {
        return static_cast<int8_t*>(acquire_lazy_bytes(
            q, &DevEntry::q8_rot, elems,
            "XeBit4ScratchPool: failed to allocate rotated INT8 activations"));
    }

    float* acquire_rot_q8_scale(sycl::queue& q, size_t elems) {
        return static_cast<float*>(acquire_lazy_bytes(
            q, &DevEntry::q8_scale, elems * sizeof(float),
            "XeBit4ScratchPool: failed to allocate rotated INT8 scales"));
    }

    w8g_xebit4::MoePlanW8G* acquire_w8g_moe_plan(sycl::queue& q) {
        return static_cast<w8g_xebit4::MoePlanW8G*>(acquire_lazy_bytes(
            q, &DevEntry::w8g_moe_plan, sizeof(w8g_xebit4::MoePlanW8G),
            "XeBit4ScratchPool: failed to allocate w8g_moe_plan"));
    }

    float* acquire_w8g_moe_down_partial(sycl::queue& q, size_t floats) {
        return static_cast<float*>(acquire_lazy_bytes(
            q, &DevEntry::w8g_moe_partial, floats * sizeof(float),
            "XeBit4ScratchPool: failed to allocate w8g_moe_down_partial"));
    }

    float* acquire_w8g_shexp_act_rot(sycl::queue& q, size_t floats) {
        return static_cast<float*>(acquire_lazy_bytes(
            q, &DevEntry::w8g_shexp_act_rot, floats * sizeof(float),
            "XeBit4ScratchPool: failed to allocate w8g_shexp_act_rot"));
    }

    float* acquire_w8g_shexp_gate(sycl::queue& q, size_t floats) {
        return static_cast<float*>(acquire_lazy_bytes(
            q, &DevEntry::w8g_shexp_gate, floats * sizeof(float),
            "XeBit4ScratchPool: failed to allocate w8g_shexp_gate"));
    }
};

// The engine's pool: one for the process, freed at exit.
inline XeBit4ScratchPool& xebit4_scratch_pool() {
    static XeBit4ScratchPool pool;
    return pool;
}

} // namespace b70
