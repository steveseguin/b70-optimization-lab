// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/xmx_scratch_pool.hpp — per-queue XMX DPAS split/scale scratch pool extracted from xe2_gemv.hpp.
// Env-free. Each distinct queue owns an immutable Entry (preventing cross-queue live-buffer frees and
// context-replacement races), and buffers are freed only after a wait on that queue succeeds.

#ifndef B70_SHARED_HOST_ONLY
#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

namespace b70 {

struct XmxScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        sycl::ext::oneapi::bfloat16* p_buf = nullptr;
        size_t p_cap = 0;
        float* sx_buf = nullptr;
        size_t sx_cap = 0;
        float* ks_buf = nullptr;
        size_t ks_cap = 0;

        Entry(const sycl::device& d, const sycl::context& c, const sycl::queue& q_in)
            : dev(d), ctx(c), q(q_in) {}
    };

    std::mutex mu;
    std::vector<std::unique_ptr<Entry>> entries;

    ~XmxScratchPool() {
        for (auto& up : entries) {
            auto& e = *up;
            bool drained = false;
            try { e.q.wait(); drained = true; } catch (...) {}
            if (!drained) continue;
            if (e.p_buf)  { try { sycl::free(e.p_buf,  e.ctx); } catch (...) {} }
            if (e.sx_buf) { try { sycl::free(e.sx_buf, e.ctx); } catch (...) {} }
            if (e.ks_buf) { try { sycl::free(e.ks_buf, e.ctx); } catch (...) {} }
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

    void acquire(sycl::queue& q, size_t need_p_elems, size_t need_sx_elems,
                 sycl::ext::oneapi::bfloat16*& out_p, float*& out_sx,
                 size_t need_ks_elems = 0, float** out_ks = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        Entry& e = get_entry_locked(q);
        if (need_p_elems > e.p_cap) {
            drain_and_free(e.q, e.ctx, e.p_buf, e.p_cap);
            e.p_buf = sycl::malloc_device<sycl::ext::oneapi::bfloat16>(need_p_elems, e.dev, e.ctx);
            if (!e.p_buf) throw std::runtime_error("XmxScratchPool: failed to allocate P scratch");
            e.p_cap = need_p_elems;
        }
        if (need_sx_elems > e.sx_cap) {
            drain_and_free(e.q, e.ctx, e.sx_buf, e.sx_cap);
            e.sx_buf = sycl::malloc_device<float>(need_sx_elems, e.dev, e.ctx);
            if (!e.sx_buf) throw std::runtime_error("XmxScratchPool: failed to allocate SX scratch");
            e.sx_cap = need_sx_elems;
        }
        if (need_ks_elems > e.ks_cap) {
            drain_and_free(e.q, e.ctx, e.ks_buf, e.ks_cap);
            e.ks_buf = sycl::malloc_device<float>(need_ks_elems, e.dev, e.ctx);
            if (!e.ks_buf) throw std::runtime_error("XmxScratchPool: failed to allocate KS scratch");
            e.ks_cap = need_ks_elems;
        }
        out_p  = e.p_buf;
        out_sx = e.sx_buf;
        if (out_ks) *out_ks = e.ks_buf;
    }
};

inline XmxScratchPool& xmx_scratch_pool() {
    static XmxScratchPool pool;
    return pool;
}

} // namespace b70
#endif
