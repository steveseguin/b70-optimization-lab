#pragma once
// shared/xe2_xebit4.hpp — 100% Clean-Room Native Intel Xe2 SYCL/ESIMD Kernels for XeBit4 (G16, HadAutoNoPerm)
//
// Strict B70 Engine Contract:
//   - 0 B spill / 0 B private / 0 B scratch on intel_gpu_bmg_g31 (grf_size<128> on all kernels!)
//   - Zero sycl::malloc_host / mlock / P2P (device USM + ordinary pageable host RAM only)
//   - Exact HadAutoNoPerm Block-128/64 Sylvester FWHT with std::mt19937(had_seed * 100003 + K_global)
//   - Column-major [K/8, N] q_pack + [K/64, N] u_pack + [N] d_row -> 100% 64B-coalesced Xe2 LSC loads
//   - Decode M=1..7: ESIMD K-parallel GEMV + fused MoE GateUp SwiGLU + deterministic top-K SLM Down reduce
//   - Prefill M>=8: Xe2 XMX FP16 DPAS (exact integer q*u in [-128,112] -> 0-ULP FP16 MatB!) for Dense & Grouped MoE

#include "device.hpp"
#include "dispatch_m.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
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

// -----------------------------------------------------------------------------
// 1. Per-Device Cached Hadamard Sign Vectors & Reusable Rotation Scratch Pool
// -----------------------------------------------------------------------------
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

    std::mutex mu;
    std::vector<std::unique_ptr<DevEntry>> entries;
    std::atomic<uint64_t> pool_gen{1u};

    ~XeBit4ScratchPool() {
        for (auto& up : entries) {
            auto& e = *up;
            try { e.q.wait(); } catch (...) {}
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

    DevEntry& get_entry_locked(sycl::queue& q) {
        sycl::device dev = q.get_device();
        sycl::context ctx = q.get_context();
        for (auto& up : entries) {
            auto& e = *up;
            if (e.dev == dev) {
                if (e.ctx != ctx) {
                    e.fast_sign_count.store(0, std::memory_order_release);
                    e.x_rot_f32_cap_fast.store(0, std::memory_order_release);
                    e.x_rot_f16_cap_fast.store(0, std::memory_order_release);
                    e.ks_cap_fast.store(0, std::memory_order_release);
                    e.rot_f16_gen.fetch_add(1u, std::memory_order_acq_rel);
                    e.q8_rot_gen.store(0, std::memory_order_release);
                    e.q8_src_ptr.store(nullptr, std::memory_order_relaxed);
                    e.for_each_w8g([](LazyDevBuf& b) { b.cap_fast.store(0, std::memory_order_release); });
                    pool_gen.fetch_add(1u, std::memory_order_release);
                    try { e.q.wait(); } catch (...) {}
                    for (auto& kv : e.signs) if (kv.second) sycl::free(kv.second, e.ctx);
                    e.signs.clear();
                    if (e.x_rot_f32) { sycl::free(e.x_rot_f32, e.ctx); e.x_rot_f32 = nullptr; e.x_rot_f32_cap = 0; }
                    if (e.x_rot_f16) { sycl::free(e.x_rot_f16, e.ctx); e.x_rot_f16 = nullptr; e.x_rot_f16_cap = 0; }
                    if (e.ks_buf)    { sycl::free(e.ks_buf,    e.ctx); e.ks_buf    = nullptr; e.ks_cap        = 0; }
                    e.for_each_w8g([&](LazyDevBuf& b) {
                        if (b.ptr) { sycl::free(b.ptr, e.ctx); b.ptr = nullptr; b.cap = 0; }
                    });
                    e.ctx = ctx;
                    e.q = q;
                }
                return e;
            }
        }
        entries.push_back(std::make_unique<DevEntry>(dev, ctx, q));
        return *entries.back();
    }

    // Lock-free thread-local queue -> DevEntry* lookup (eliminates global mutex + UR q.get_device()/q.get_context() stalls on TP=2/4!)
    DevEntry* fast_entry(sycl::queue& q) {
        struct TlsCache {
            const sycl::queue* qp = nullptr;
            uint64_t seen_gen = 0;
            DevEntry* e = nullptr;
        };
        thread_local TlsCache tls{};
        const uint64_t g = pool_gen.load(std::memory_order_acquire);
        if (tls.qp == &q && tls.seen_gen == g && tls.e != nullptr) {
            return tls.e;
        }
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        tls = TlsCache{&q, pool_gen.load(std::memory_order_relaxed), &e};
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
        std::vector<int8_t> h_signs = xebit4_generate_signs(K_global, had_seed);
        int8_t* d_s = sycl::malloc_device<int8_t>(static_cast<size_t>(K_global), e.dev, e.ctx);
        if (!d_s) throw std::runtime_error("XeBit4ScratchPool: failed to allocate sign vector");
        q.memcpy(d_s, h_signs.data(), static_cast<size_t>(K_global));
        q.wait();
        e.signs.emplace(key, d_s);
        const int cur = e.fast_sign_count.load(std::memory_order_relaxed);
        if (cur < MAX_FAST_SIGNS) {
            e.fast_signs[cur] = SignEntry{had_seed, K_global, d_s};
            e.fast_sign_count.store(cur + 1, std::memory_order_release);
        }
        return d_s;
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
            if (e.x_rot_f32) { q.wait(); sycl::free(e.x_rot_f32, e.ctx); e.x_rot_f32 = nullptr; e.x_rot_f32_cap = 0; }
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
    // write acquisition above, which also covers producers located outside this header.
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
            if (e.x_rot_f16) { q.wait(); sycl::free(e.x_rot_f16, e.ctx); e.x_rot_f16 = nullptr; e.x_rot_f16_cap = 0; }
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
            if (e.ks_buf) { q.wait(); sycl::free(e.ks_buf, e.ctx); e.ks_buf = nullptr; e.ks_cap = 0; }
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
            if (b.ptr) { q.wait(); sycl::free(b.ptr, e.ctx); b.ptr = nullptr; b.cap = 0; }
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

inline XeBit4ScratchPool& xebit4_scratch_pool() {
    static XeBit4ScratchPool pool;
    return pool;
}

// Wave-8K exact-weight INT8 activation prefill is approximate and therefore opt-in. Lossless keeps
// the FP16 V2 path unless the environment explicitly sets "1" (or "true").
inline bool xebit4_int8_prefill_env_explicit() noexcept {
    static const bool v = []() noexcept {
        const char* s = std::getenv("B70_XEBIT4_INT8_PREFILL");
        return s != nullptr && *s != '\0';
    }();
    return v;
}
inline bool xebit4_int8_prefill_env_default() noexcept {
    static const bool v = []() noexcept {
        const char* s = std::getenv("B70_XEBIT4_INT8_PREFILL");
        if (!s || !*s) return false;
        return std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0;
    }();
    return v;
}
namespace detail {
inline std::atomic<bool>& xebit4_int8_prefill_storage() noexcept {
    static std::atomic<bool> v{xebit4_int8_prefill_env_default()};
    return v;
}
} // namespace detail
inline bool xebit4_int8_prefill_enabled() noexcept {
    return detail::xebit4_int8_prefill_storage().load(std::memory_order_relaxed);
}
inline void set_xebit4_int8_prefill_enabled(bool on) noexcept {
    detail::xebit4_int8_prefill_storage().store(on, std::memory_order_relaxed);
}
inline bool xebit4_int8_prefill_for_mode(QualityMode m) noexcept {
    if (m == QualityMode::Lossless || xebit4_int8_prefill_env_explicit()) return xebit4_int8_prefill_env_default();
    return true;
}

// Multi-GPU TP>1 flag: on legacy NEO 26.22 (build 38646), Intel Level Zero's per-thread Indirect
// Object Heap (IOH) takes a driver-global pthread_rwlock_wrlock on ESIMD (simd_size=1) launches
// with WG>=16..64. Keeping ESIMD WG<=8 on TP>1 cuts 4-GPU barrier skew by 8-10x on NEO 26.22.
// On NEO >= 26.44.40734.8 (all selected TP devices passing l0_driver_at_least_neo_26_44), this cap
// is lifted automatically (running the same fast TP=1 kernel families; MTP=0 == MTP == DFlash-2 ==
// P2P == Host remains 100% bit-exact). Set B70_MULTI_GPU_WG_CAP=1 to force legacy 26.22 reduction order.
inline std::atomic<bool>& xebit4_multi_gpu_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}
inline void xebit4_set_multi_gpu(bool multi_gpu, bool driver_wg_cap_fixed = false) noexcept {
    const char* env_cap = std::getenv("B70_MULTI_GPU_WG_CAP");
    if (env_cap && env_cap[0] != '\0') {
        if (!env_flag("B70_MULTI_GPU_WG_CAP", true)) multi_gpu = false;
    } else if (driver_wg_cap_fixed) {
        multi_gpu = false;
    }
    xebit4_multi_gpu_flag().store(multi_gpu, std::memory_order_relaxed);
}
inline bool xebit4_is_multi_gpu() noexcept {
    return xebit4_multi_gpu_flag().load(std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// 2. In-Register ESIMD Block-128/64 Signed FWHT (0 SLM, 0 barriers, grf_size<128>, 0 B spill!)
//    1 thread = 1 Hadamard block of BLOCK (128 or 64) elements.
//    Can output FP32 (for decode ESIMD GEMV) OR FP16 padded to Mpad (for XMX DPAS prefill)!
// -----------------------------------------------------------------------------
namespace detail {

template <int N_ELEMS, int ROWS, int HALF_COLS>
SYCL_ESIMD_FUNCTION inline void fwht_bfly_2d(sycl::ext::intel::esimd::simd<float, N_ELEMS>& v) {
    namespace es = sycl::ext::intel::esimd;
    auto v2 = v.template bit_cast_view<float, ROWS, 2 * HALF_COLS>();
    es::simd<float, N_ELEMS / 2> a = v2.template select<ROWS, 1, HALF_COLS, 1>(0, 0).read();
    es::simd<float, N_ELEMS / 2> b = v2.template select<ROWS, 1, HALF_COLS, 1>(0, HALF_COLS).read();
    es::simd<float, N_ELEMS / 2> s = a + b;
    es::simd<float, N_ELEMS / 2> d = a - b;
    v2.template select<ROWS, 1, HALF_COLS, 1>(0, 0)         = s.template bit_cast_view<float, ROWS, HALF_COLS>();
    v2.template select<ROWS, 1, HALF_COLS, 1>(0, HALF_COLS) = d.template bit_cast_view<float, ROWS, HALF_COLS>();
}

template <int BLOCK>
SYCL_ESIMD_FUNCTION inline void fwht_inplace_esimd(
    sycl::ext::intel::esimd::simd<float, BLOCK>& v,
    const sycl::ext::intel::esimd::simd<int8_t, BLOCK>& s8
) {
    namespace es = sycl::ext::intel::esimd;
    constexpr float inv_sqrt = (BLOCK == 128) ? 0.08838834764831845f : 0.125f; // 1/sqrt(128) or 1/sqrt(64)
    v = v * es::simd<float, BLOCK>(s8);

    // Stage 0: stride 1
    {
        es::simd<float, BLOCK / 2> a = v.template select<BLOCK / 2, 2>(0);
        es::simd<float, BLOCK / 2> b = v.template select<BLOCK / 2, 2>(1);
        v.template select<BLOCK / 2, 2>(0) = a + b;
        v.template select<BLOCK / 2, 2>(1) = a - b;
    }
    if constexpr (BLOCK == 128) {
        fwht_bfly_2d<128, 32, 2>(v);
        fwht_bfly_2d<128, 16, 4>(v);
        fwht_bfly_2d<128,  8, 8>(v);
        fwht_bfly_2d<128,  4, 16>(v);
        fwht_bfly_2d<128,  2, 32>(v);
        es::simd<float, 64> a = v.template select<64, 1>(0);
        es::simd<float, 64> b = v.template select<64, 1>(64);
        v.template select<64, 1>(0)  = (a + b) * inv_sqrt;
        v.template select<64, 1>(64) = (a - b) * inv_sqrt;
    } else {
        fwht_bfly_2d<64, 16, 2>(v);
        fwht_bfly_2d<64,  8, 4>(v);
        fwht_bfly_2d<64,  4, 8>(v);
        fwht_bfly_2d<64,  2, 16>(v);
        es::simd<float, 32> a = v.template select<32, 1>(0);
        es::simd<float, 32> b = v.template select<32, 1>(32);
        v.template select<32, 1>(0)  = (a + b) * inv_sqrt;
        v.template select<32, 1>(32) = (a - b) * inv_sqrt;
    }
}

} // namespace detail

template <int BLOCK, bool OUT_F16>
struct FwhtSignEsimdKernel {
    const float* X;
    const int8_t* signs;
    float* out_f32;
    sycl::half* out_f16;
    int M, Mpad, K, n_blks_k, k_sign_off;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int gid = static_cast<int>(it.get_global_id(0));
        const int total = (OUT_F16 ? Mpad : M) * n_blks_k;
        if (gid >= total) return;

        const int m   = gid / n_blks_k;
        const int blk = gid % n_blks_k;
        const int k0  = blk * BLOCK;
        const size_t elem_off = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k0);

        if constexpr (OUT_F16) {
            if (m >= M) {
                es::simd<sycl::half, BLOCK> z = static_cast<sycl::half>(0.0f);
                es::block_store<sycl::half, BLOCK>(out_f16 + elem_off, z, al);
                return;
            }
        }

        es::simd<float, BLOCK> v = es::block_load<float, BLOCK>(X + elem_off, al);
        es::simd<int8_t, BLOCK> s8 = es::block_load<int8_t, BLOCK>(signs + k_sign_off + k0);
        detail::fwht_inplace_esimd<BLOCK>(v, s8);

        if constexpr (OUT_F16) {
            es::simd<sycl::half, BLOCK> vh = es::min(es::max(v, -65504.0f), 65504.0f);
            es::block_store<sycl::half, BLOCK>(out_f16 + elem_off, vh, al);
        } else {
            es::block_store<float, BLOCK>(out_f32 + elem_off, v, al);
        }
    }
};

inline void launch_xebit4_fwht_f32(
    sycl::queue& q, const float* X, float* out_f32,
    int M, int K, const XeBit4PtrMeta& meta
) {
    const int blk = (meta.had_block == 64 || (K % 128 != 0)) ? 64 : 128;
    const int n_blks_k = K / blk;
    const int total = M * n_blks_k;
    // On TP>1, keep ESIMD (simd_size=1) WG<=8 to avoid Intel NEO IOH rwlock_wrlock cliff; TP=1 uses peak WG=64!
    const int wg = xebit4_is_multi_gpu() ? ((total >= 8) ? 8 : 1) : ((total >= 64) ? 64 : ((total >= 16) ? 16 : 1));
    const int glob = ((total + wg - 1) / wg) * wg;
    const int8_t* d_signs = xebit4_scratch_pool().get_signs(q, meta.had_seed, meta.had_k_global > 0 ? meta.had_k_global : K);
    if (blk == 128) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
            FwhtSignEsimdKernel<128, false>{X, d_signs, out_f32, nullptr, M, M, K, n_blks_k, meta.had_k_off}));
    } else {
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
            FwhtSignEsimdKernel<64, false>{X, d_signs, out_f32, nullptr, M, M, K, n_blks_k, meta.had_k_off}));
    }
}

inline void launch_xebit4_fwht_f16(
    sycl::queue& q, const float* X, sycl::half* out_f16,
    int M, int Mpad, int K, const XeBit4PtrMeta& meta
) {
    const int blk = (meta.had_block == 64 || (K % 128 != 0)) ? 64 : 128;
    const int n_blks_k = K / blk;
    const int total = Mpad * n_blks_k;
    // On TP>1, keep ESIMD (simd_size=1) WG<=8 to avoid Intel NEO IOH rwlock_wrlock cliff; TP=1 uses peak WG=64!
    const int wg = xebit4_is_multi_gpu() ? ((total >= 8) ? 8 : 1) : ((total >= 64) ? 64 : ((total >= 16) ? 16 : 1));
    const int glob = ((total + wg - 1) / wg) * wg;
    const int8_t* d_signs = xebit4_scratch_pool().get_signs(q, meta.had_seed, meta.had_k_global > 0 ? meta.had_k_global : K);
    if (blk == 128) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
            FwhtSignEsimdKernel<128, true>{X, d_signs, nullptr, out_f16, M, Mpad, K, n_blks_k, meta.had_k_off}));
    } else {
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
            FwhtSignEsimdKernel<64, true>{X, d_signs, nullptr, out_f16, M, Mpad, K, n_blks_k, meta.had_k_off}));
    }
}

// -----------------------------------------------------------------------------
// 2b. Wave-8G XeBit4 M = 6..8 paired-row decode kernels (Kimi K3.1 Pro, ported verbatim from
//     /mnt/fast-ai/qwen4-work/ai/bench_w8g_xebit4.cpp; report kimi_w8g_xebit4.md: Card 4, 128-GRF,
//     0 B spill / private / scratch, 0-ULP memcmp against the live M = 1 kernels).
//     Each kernel splits the rows into two independent 128-GRF halves (3+3 at M = 6, 4+(M-4) at 7..8) that keep
//     the M = 1 kernel's ur -> g -> sub -> b -> row arithmetic, (NT, KS) K-split and ascending / two-stage SLM
//     reduction, so every row's bits equal M = 1.
//     Port changes (arithmetic untouched): `namespace w8g` -> `b70::w8g_xebit4`; launchers drop the sycl::event
//     dependency chain (Arcane queues are in-order, often discard_events; every caller checks q.is_in_order());
//     dense keeps only the default-cache loads (CACHE = 0; Kimi's streaming / uncached controls regressed);
//     grouped MoE gate-up takes its K-split as a template parameter: KS = 16 is Kimi's measured kernel (twin of
//     MoeGateUpSwigluXeBit4EsimdKernel<32, 16>), KS = 8 is the twin of the fused M = 1 kernel
//     MoeGateUpSwigluFwhtXeBit4EsimdKernel<32, 8> that TP = 1 decode runs whenever its guard holds.
//     Switches (default on): B70_XEBIT4_W8G (master), B70_XEBIT4_W8G_DENSE, B70_XEBIT4_W8G_SHEXP, B70_XEBIT4_W8G_MOE.
// -----------------------------------------------------------------------------
namespace w8g_xebit4 {
namespace es = sycl::ext::intel::esimd;

inline bool enabled() {
    static const bool v = env_flag("B70_XEBIT4_W8G", true);
    return v;
}
inline bool dense_enabled() {
    static const bool v = enabled() && env_flag("B70_XEBIT4_W8G_DENSE", true);
    return v;
}
inline bool shexp_enabled() {
    static const bool v = enabled() && env_flag("B70_XEBIT4_W8G_SHEXP", true);
    return v;
}
inline bool moe_enabled() {
    static const bool v = enabled() && env_flag("B70_XEBIT4_W8G_MOE", true);
    return v;
}

// ---------------------------------------------------------------------------
// Cliff 2: one exact shared-expert prep plus independent 128-GRF row groups.
// Each physical WG handles at most four rows. Its per-row K loop, unpack,
// accumulation, and ascending KS reduction are source-equivalent to M=1.
// ---------------------------------------------------------------------------

template <int M_CONST, int SFF>
struct ShexpPrepW8GKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8);
    static_assert(SFF == 128 || SFF == 256 || SFF == 512);
    static constexpr int N_BLKS = SFF / 128;
    static constexpr int E = 2048;
    const float* act_in;
    const int8_t* signs;
    const float* x_cur;
    const float* w_gate;
    float* act_rot;
    float* gate;
    int k_sign_off;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        constexpr uint32_t DOT_BYTES = M_CONST * 16 * sizeof(float);
        es::slm_init(DOT_BYTES);
        const int lid = static_cast<int>(it.get_local_id(0)); // 0..7

        if (w_gate != nullptr) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int p_idx = lid * 2 + c;
                const int e_off = p_idx * 128;
                const es::simd<float, 64> w0 = es::block_load<float, 64>(w_gate + e_off + 0, al);
                const es::simd<float, 64> w1 = es::block_load<float, 64>(w_gate + e_off + 64, al);
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float* xm = x_cur + static_cast<size_t>(m) * E + e_off;
                    es::simd<float, 64> p = es::block_load<float, 64>(xm + 0, al) * w0
                                          + es::block_load<float, 64>(xm + 64, al) * w1;
                    const float s = es::reduce<float>(p, std::plus<>{});
                    es::slm_scalar_store<float>(static_cast<uint32_t>((m * 16 + p_idx) * sizeof(float)), s);
                }
            }
        }

        // Exactly the production FWHT function and sign order. No redundant copy in E/NT WGs.
        for (int idx = lid; idx < N_BLKS * M_CONST; idx += 8) {
            const int m = idx / N_BLKS;
            const int blk = idx % N_BLKS;
            const int k0 = blk * 128;
            const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + k_sign_off + k0);
            es::simd<float, 128> v = es::block_load<float, 128>(act_in + static_cast<size_t>(m) * SFF + k0, al);
            b70::detail::fwht_inplace_esimd<128>(v, s8);
            es::block_store<float, 128>(act_rot + static_cast<size_t>(m) * SFF + k0, v, al);
        }
        es::barrier();
        if (lid == 0) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float g = 1.0f;
                if (w_gate != nullptr) {
                    const es::simd<float, 16> dp = es::slm_block_load<float, 16>(m * 16 * sizeof(float));
                    const float tot = es::reduce<float>(dp, std::plus<>{});
                    g = 1.0f / (1.0f + es::exp(-tot));
                }
                gate[m] = g;
            }
        }
    }
};

template <int ROWS, int SFF>
SYCL_ESIMD_FUNCTION inline void shexp_down_rows_w8g(
    const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* act_rot, const float* gate, float* dst,
    int first, int n0, int lt, int ks, int E
) {
    constexpr int NT = 16;
    constexpr int KS = SFF / 64;
    es::simd<float, NT> acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    // KS == n_urows: exactly one ur per thread, as in the M=1 SFF=512 baseline.
    const int ur = ks;
    const size_t E_sz = static_cast<size_t>(E);
    const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(up + static_cast<size_t>(ur) * E_sz + n0);
    const int r_ur = ur * 8;
    es::simd<uint32_t, NT> qw0 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 0) * E_sz + n0);
    es::simd<uint32_t, NT> qw1 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 1) * E_sz + n0);

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const es::simd<float, NT> ug = es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
        const int k_g = ur * 64 + g * 16;
        es::simd<float, 16> xv[ROWS];
        float sx[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            xv[r] = es::block_load<float, 16>(act_rot + static_cast<size_t>(first + r) * SFF + k_g);
            sx[r] = es::reduce<float>(xv[r], std::plus<>{});
        }
        es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
        if (g < 3) {
            const int rn = r_ur + (g + 1) * 2;
            qw0_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn + 0) * E_sz + n0);
            qw1_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn + 1) * E_sz + n0);
        }
        es::simd<float, NT> gacc[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) gacc[r] = 0.0f;
        {
            es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
            es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
            auto lb = lo4.template bit_cast_view<uint8_t>();
            auto hb = hi4.template bit_cast_view<uint8_t>();
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    gacc[r] += q_lo * static_cast<float>(xv[r][b]);
                    gacc[r] += q_hi * static_cast<float>(xv[r][4 + b]);
                }
            }
        }
        {
            es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
            es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
            auto lb = lo4.template bit_cast_view<uint8_t>();
            auto hb = hi4.template bit_cast_view<uint8_t>();
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    gacc[r] += q_lo * static_cast<float>(xv[r][8 + b]);
                    gacc[r] += q_hi * static_cast<float>(xv[r][12 + b]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] += (gacc[r] - 8.0f * sx[r]) * ug;
        if (g < 3) { qw0 = qw0_n; qw1 = qw1_n; }
    }

    const uint32_t base = static_cast<uint32_t>((lt * KS + ks) * ROWS * NT * sizeof(float));
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        es::slm_block_store<float, NT>(base + r * NT * sizeof(float), acc[r]);
    es::barrier();
    if (ks != 0) return;
    for (int t = 1; t < KS; ++t) {
        const uint32_t to = static_cast<uint32_t>((lt * KS + t) * ROWS * NT * sizeof(float));
        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
            acc[r] += es::slm_block_load<float, NT>(to + r * NT * sizeof(float));
    }
    const es::simd<float, NT> dv = es::block_load<float, NT>(dr + n0);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int m = first + r;
        float* outp = dst + static_cast<size_t>(m) * E_sz + n0;
        const es::simd<float, NT> prev = es::block_load<float, NT>(outp);
        es::block_store<float, NT>(outp, prev + (acc[r] * dv) * gate[m]);
    }
}

template <int M_CONST, int SFF>
struct ShexpDownW8GKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8);
    static_assert(SFF == 128 || SFF == 256 || SFF == 512);
    static constexpr int NT = 16;
    static constexpr int KS = SFF / 64;
    static constexpr int TPW = 8 / KS;
    static constexpr int HALVES = M_CONST >= 5 ? 2 : 1;
    const uint32_t* qp;
    const uint16_t* up;
    const float* dr;
    const float* act_rot;
    const float* gate;
    float* dst;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(8 * 4 * NT * sizeof(float));
        const int wg = static_cast<int>(it.get_group(0));
        const int half = wg % HALVES;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lt = lid / KS;
        const int ks = lid % KS;
        const int n0 = (wg / HALVES) * TPW * NT + lt * NT;
        if constexpr (M_CONST < 5) {
            shexp_down_rows_w8g<M_CONST, SFF>(qp, up, dr, act_rot, gate, dst, 0, n0, lt, ks, E);
        } else if constexpr (M_CONST == 5 || M_CONST == 6) {
            if (half == 0)
                shexp_down_rows_w8g<3, SFF>(qp, up, dr, act_rot, gate, dst, 0, n0, lt, ks, E);
            else
                shexp_down_rows_w8g<M_CONST - 3, SFF>(qp, up, dr, act_rot, gate, dst, 3, n0, lt, ks, E);
        } else {
            if (half == 0)
                shexp_down_rows_w8g<4, SFF>(qp, up, dr, act_rot, gate, dst, 0, n0, lt, ks, E);
            else
                shexp_down_rows_w8g<M_CONST - 4, SFF>(qp, up, dr, act_rot, gate, dst, 4, n0, lt, ks, E);
        }
    }
};

template <int ROWS>
SYCL_ESIMD_FUNCTION inline void shexp_gu_rows_w8g(
    const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* X_rot, float* act_out, int first, int n0, int tid,
    int sff, int K, int n_urows
) {
    constexpr int NT = 16;
    constexpr int KS = 16;
    const int N_gu = 2 * sff;
    es::simd<float, NT> acc_g[ROWS], acc_u[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    for (int ur = tid; ur < n_urows; ur += KS) {
        const size_t urow = static_cast<size_t>(ur) * static_cast<size_t>(N_gu) + n0;
        const es::simd<uint16_t, NT> uw_g = es::block_load<uint16_t, NT>(up + urow);
        const es::simd<uint16_t, NT> uw_u = es::block_load<uint16_t, NT>(up + urow + sff);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> ug_g = es::simd<float, NT>((uw_g >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            const es::simd<float, NT> ug_u = es::simd<float, NT>((uw_u >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            const int k_g = ur * 64 + g * 16;
            es::simd<float, 16> xv[ROWS];
            float sx[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                xv[r] = es::block_load<float, 16>(X_rot + static_cast<size_t>(first + r) * K + k_g);
                sx[r] = es::reduce<float>(xv[r], std::plus<>{});
            }
            const int rb = ur * 8 + g * 2;
            const size_t qb0 = static_cast<size_t>(rb + 0) * static_cast<size_t>(N_gu) + n0;
            const size_t qb1 = static_cast<size_t>(rb + 1) * static_cast<size_t>(N_gu) + n0;
            const es::simd<uint32_t, NT> qwg[2] = {
                es::block_load<uint32_t, NT>(qp + qb0), es::block_load<uint32_t, NT>(qp + qb1)};
            const es::simd<uint32_t, NT> qwu[2] = {
                es::block_load<uint32_t, NT>(qp + qb0 + sff), es::block_load<uint32_t, NT>(qp + qb1 + sff)};
            es::simd<float, NT> gg[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) gg[r] = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                es::simd<uint32_t, NT> lo4 = qwg[sub] & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qwg[sub] >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        gg[r] += q_lo * static_cast<float>(xv[r][sub * 8 + b]);
                        gg[r] += q_hi * static_cast<float>(xv[r][sub * 8 + 4 + b]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) acc_g[r] += (gg[r] - 8.0f * sx[r]) * ug_g;

            es::simd<float, NT> gu[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) gu[r] = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                es::simd<uint32_t, NT> lo4 = qwu[sub] & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qwu[sub] >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        gu[r] += q_lo * static_cast<float>(xv[r][sub * 8 + b]);
                        gu[r] += q_hi * static_cast<float>(xv[r][sub * 8 + 4 + b]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) acc_u[r] += (gu[r] - 8.0f * sx[r]) * ug_u;
        }
    }

    const uint32_t off = static_cast<uint32_t>(tid * ROWS * 2 * NT * sizeof(float));
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        es::slm_block_store<float, NT>(off + (2 * r + 0) * NT * sizeof(float), acc_g[r]);
        es::slm_block_store<float, NT>(off + (2 * r + 1) * NT * sizeof(float), acc_u[r]);
    }
    es::barrier();
    if (tid != 0) return;
    for (int t = 1; t < KS; ++t) {
        const uint32_t to = static_cast<uint32_t>(t * ROWS * 2 * NT * sizeof(float));
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            acc_g[r] += es::slm_block_load<float, NT>(to + (2 * r + 0) * NT * sizeof(float));
            acc_u[r] += es::slm_block_load<float, NT>(to + (2 * r + 1) * NT * sizeof(float));
        }
    }
    const es::simd<float, NT> dg = es::block_load<float, NT>(dr + n0);
    const es::simd<float, NT> du = es::block_load<float, NT>(dr + sff + n0);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const es::simd<float, NT> gv = acc_g[r] * dg;
        const es::simd<float, NT> uv = acc_u[r] * du;
        const es::simd<float, NT> sig = 1.0f / (1.0f + es::exp(-gv));
        es::block_store<float, NT>(act_out + static_cast<size_t>(first + r) * sff + n0, gv * sig * uv);
    }
}

template <int M_CONST>
struct ShexpGUW8GKernel {
    static_assert(M_CONST >= 6 && M_CONST <= 8);
    const uint32_t* qp;
    const uint16_t* up;
    const float* dr;
    const float* X_rot;
    float* act_out;
    int sff, K, n_urows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NT = 16, KS = 16;
        es::slm_init(KS * 4 * 2 * NT * sizeof(float));
        const int wg = static_cast<int>(it.get_group(0));
        const int n0 = (wg >> 1) * NT;
        const int half = wg & 1;
        const int tid = static_cast<int>(it.get_local_id(0));
        if constexpr (M_CONST == 6) {
            if (half == 0)
                shexp_gu_rows_w8g<3>(qp, up, dr, X_rot, act_out, 0, n0, tid, sff, K, n_urows);
            else
                shexp_gu_rows_w8g<3>(qp, up, dr, X_rot, act_out, 3, n0, tid, sff, K, n_urows);
        } else {
            if (half == 0)
                shexp_gu_rows_w8g<4>(qp, up, dr, X_rot, act_out, 0, n0, tid, sff, K, n_urows);
            else
                shexp_gu_rows_w8g<M_CONST - 4>(qp, up, dr, X_rot, act_out, 4, n0, tid, sff, K, n_urows);
        }
    }
};

// Twin of ShexpGateUpSwigluXeBit4EsimdKernel<M, 16, 16> (TP = 1, n_urows >= 16); needs sff % 16 == 0.
template <int MC>
inline void launch_shexp_gu_w8g(
    sycl::queue& q, const uint8_t* W, const float* X_rot, float* act_out, int sff, int K
) {
    const int N = 2 * sff;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + b70::xebit4_u_offset(N, K));
    const float* dr = reinterpret_cast<const float*>(W + b70::xebit4_d_offset(N, K));
    const int nw = 2 * (sff / 16);
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nw) * 16, 16),
        ShexpGUW8GKernel<MC>{qp, up, dr, X_rot, act_out, sff, K, K / 64}));
}

// Twin of ShexpDownGateAddXeBit4EsimdKernel<M, SFF> at E = 2048 for SFF = 128/256/512.
// Two launches on an in-order queue: prep writes act_rot / gate, then the down kernel reads them.
template <int MC>
inline void launch_shexp_down_w8g(
    sycl::queue& q, const uint8_t* W, const float* act_in,
    const float* x_cur, const float* w_gate, float* dst,
    const int8_t* signs, float* act_rot, float* gate,
    int E, int k_sign_off, int sff
) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    auto launch_sff = [&](auto tag) {
        constexpr int SFF = decltype(tag)::value;
        constexpr int TPW = 8 / (SFF / 64);
        constexpr int HALVES = MC >= 5 ? 2 : 1;
        const uint16_t* up = reinterpret_cast<const uint16_t*>(W + b70::xebit4_u_offset(E, SFF));
        const float* dr = reinterpret_cast<const float*>(W + b70::xebit4_d_offset(E, SFF));
        prof_emit(q.parallel_for(sycl::nd_range<1>(8, 8),
            ShexpPrepW8GKernel<MC, SFF>{act_in, signs, x_cur, w_gate, act_rot, gate, k_sign_off}));
        const int nw = HALVES * (E / (16 * TPW));
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nw) * 8, 8),
            ShexpDownW8GKernel<MC, SFF>{qp, up, dr, act_rot, gate, dst, E}));
    };
    if (sff == 512) launch_sff(std::integral_constant<int, 512>{});
    else if (sff == 256) launch_sff(std::integral_constant<int, 256>{});
    else launch_sff(std::integral_constant<int, 128>{});
}

// ---------------------------------------------------------------------------
// Cliff 3 / Wave-8H: dense paired row halves plus measured single-pass tiles
// (default caching only). Launchers use exact NT multiples and whole TPW tile groups.
// ---------------------------------------------------------------------------

template <int ROWS, int NT, int KS, int TPW>
SYCL_ESIMD_FUNCTION inline void dense_rows_w8g(
    const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* X_rot, float* Y, const float* bias,
    int first, int n0, int lt, int ks, int N, int K, int n_urows, bool add_to_y
) {
    auto load_columns = [&]<class T>(const T* row) SYCL_ESIMD_FUNCTION {
        return es::block_load<T, NT>(row + n0);
    };

    es::simd<float, NT> acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    const size_t N_sz = static_cast<size_t>(N);
    for (int ur = ks; ur < n_urows; ur += KS) {
        const es::simd<uint16_t, NT> uw = load_columns(up + static_cast<size_t>(ur) * N_sz);
        const int r_ur = ur * 8;
        es::simd<uint32_t, NT> qw0 = load_columns(qp + static_cast<size_t>(r_ur + 0) * N_sz);
        es::simd<uint32_t, NT> qw1 = load_columns(qp + static_cast<size_t>(r_ur + 1) * N_sz);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> ug = es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            const int k_g = ur * 64 + g * 16;
            es::simd<float, 16> xv[ROWS];
            float sx[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                xv[r] = es::block_load<float, 16>(X_rot + static_cast<size_t>(first + r) * K + k_g);
                sx[r] = es::reduce<float>(xv[r], std::plus<>{});
            }
            es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
            if (g < 3) {
                const int rn = r_ur + (g + 1) * 2;
                qw0_n = load_columns(qp + static_cast<size_t>(rn + 0) * N_sz);
                qw1_n = load_columns(qp + static_cast<size_t>(rn + 1) * N_sz);
            }
            es::simd<float, NT> gacc[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) gacc[r] = 0.0f;
            {
                es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        gacc[r] += q_lo * static_cast<float>(xv[r][b]);
                        gacc[r] += q_hi * static_cast<float>(xv[r][4 + b]);
                    }
                }
            }
            {
                es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        gacc[r] += q_lo * static_cast<float>(xv[r][8 + b]);
                        gacc[r] += q_hi * static_cast<float>(xv[r][12 + b]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[r] += (gacc[r] - 8.0f * sx[r]) * ug;
            if (g < 3) { qw0 = qw0_n; qw1 = qw1_n; }
        }
    }

    const uint32_t base = static_cast<uint32_t>((lt * KS + ks) * ROWS * NT * sizeof(float));
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        es::slm_block_store<float, NT>(base + r * NT * sizeof(float), acc[r]);
    es::barrier();
    if constexpr (KS == 16) {
        // Preserve GemvXeBit4EsimdKernel's exact KS=16 tree.
        if (ks < 8) {
            const uint32_t po = static_cast<uint32_t>((lt * KS + ks + 8) * ROWS * NT * sizeof(float));
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r] += es::slm_block_load<float, NT>(po + r * NT * sizeof(float));
                es::slm_block_store<float, NT>(base + r * NT * sizeof(float), acc[r]);
            }
        }
        es::barrier();
        if (ks != 0) return;
        for (int t = 1; t < 8; ++t) {
            const uint32_t to = static_cast<uint32_t>((lt * KS + t) * ROWS * NT * sizeof(float));
            #pragma unroll
            for (int r = 0; r < ROWS; ++r)
                acc[r] += es::slm_block_load<float, NT>(to + r * NT * sizeof(float));
        }
    } else {
        if (ks != 0) return;
        for (int t = 1; t < KS; ++t) {
            const uint32_t to = static_cast<uint32_t>((lt * KS + t) * ROWS * NT * sizeof(float));
            #pragma unroll
            for (int r = 0; r < ROWS; ++r)
                acc[r] += es::slm_block_load<float, NT>(to + r * NT * sizeof(float));
        }
    }

    const es::simd<float, NT> dv = load_columns(dr);
    es::simd<float, NT> bv = 0.0f;
    if (bias) bv = load_columns(bias);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        es::simd<float, NT> outv = acc[r] * dv + bv;
        float* out = Y + static_cast<size_t>(first + r) * N_sz;
        if (add_to_y) outv += load_columns(out);
        es::block_store<float, NT>(out + n0, outv);
    }
}

template <int M_CONST, int NT, int KS, int TPW>
struct DenseW8GKernel {
    static_assert(M_CONST >= 6 && M_CONST <= 8);
    const uint32_t* qp;
    const uint16_t* up;
    const float* dr;
    const float* X_rot;
    float* Y;
    const float* bias;
    int N, K, n_urows;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(TPW * KS * 4 * NT * sizeof(float));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lt = (KS == 1) ? lid : lid / KS;
        const int ks = (KS == 1) ? 0 : lid % KS;
        const int wg = static_cast<int>(it.get_group(0));
        const int n0 = ((wg >> 1) * TPW + lt) * NT;
        const int half = wg & 1;
        if constexpr (M_CONST == 6) {
            if (half == 0)
                dense_rows_w8g<3, NT, KS, TPW>(qp, up, dr, X_rot, Y, bias, 0, n0, lt, ks, N, K, n_urows, add_to_y);
            else
                dense_rows_w8g<3, NT, KS, TPW>(qp, up, dr, X_rot, Y, bias, 3, n0, lt, ks, N, K, n_urows, add_to_y);
        } else {
            if (half == 0)
                dense_rows_w8g<4, NT, KS, TPW>(qp, up, dr, X_rot, Y, bias, 0, n0, lt, ks, N, K, n_urows, add_to_y);
            else
                dense_rows_w8g<M_CONST - 4, NT, KS, TPW>(qp, up, dr, X_rot, Y, bias, 4, n0, lt, ks, N, K, n_urows, add_to_y);
        }
    }
};

// Wave-8H: one WG owns all rows, so each weight tile is loaded once per WG.
// dense_rows_w8g preserves the M=1 K loop and the incumbent KS reduction tree.
template <int M_CONST, int NT, int KS, int TPW>
struct DenseSingleW8HKernel {
    static_assert(M_CONST >= 6 && M_CONST <= 8);
    const uint32_t* qp;
    const uint16_t* up;
    const float* dr;
    const float* X_rot;
    float* Y;
    const float* bias;
    int N, K, n_urows;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(TPW * KS * M_CONST * NT * sizeof(float));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lt = (KS == 1) ? lid : lid / KS;
        const int ks = (KS == 1) ? 0 : lid % KS;
        const int n0 = (static_cast<int>(it.get_group(0)) * TPW + lt) * NT;
        dense_rows_w8g<M_CONST, NT, KS, TPW>(
            qp, up, dr, X_rot, Y, bias, 0, n0, lt, ks, N, K, n_urows, add_to_y);
    }
};

template <int MC, int NT, int KS, int TPW>
inline void dispatch_dense_w8g(
    sycl::queue& q, const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* X_rot, float* Y, const float* bias, int N, int K, int n_urows, bool add_to_y
) {
    const int nw = 2 * ((N / NT + TPW - 1) / TPW);
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nw) * TPW * KS, TPW * KS),
        DenseW8GKernel<MC, NT, KS, TPW>{qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y}));
}

template <int MC, int NT, int KS, int TPW>
inline void dispatch_dense_single_w8h(
    sycl::queue& q, const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* X_rot, float* Y, const float* bias, int N, int K, int n_urows, bool add_to_y
) {
    const int nw = N / NT / TPW;  // callers require exact NT*TPW tiles
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nw) * TPW * KS, TPW * KS),
        DenseSingleW8HKernel<MC, NT, KS, TPW>{qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y}));
}

// Wave-8H Card-4 cold-bank dispatch. KS and TPW always match the M=1 launcher; NT changes only the
// independent output-column tile width. Single-pass NT=32 wins large-N tiles; NT=16 wins the remaining
// measured cases below. Keep paired halves where M=8 single-pass loses (TP=1 N<4096) and where
// low-WG M=6..7 single-pass loses (N<4096). All selected single-pass kernels are 128-GRF, 0-ULP vs M=1,
// and 0 B spill/private/scratch in bench_w8h_singlepass.cpp.
//   M=1 mapping: TP=1: N>=4096 -> KS=4,TPW=4; N>=1024 -> KS=16,TPW=1 (requires n_urows >= 16)
//                TP>1: N>=4096 -> KS=4,TPW=2; N>=1024 -> KS=8,TPW=1 (requires n_urows >= 8)
template <int MC>
inline bool try_launch_dense_w8g(
    sycl::queue& q, const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* X_rot, float* Y, const float* bias, int N, int K, int n_urows, bool add_to_y, bool low_wg
) {
    static_assert(MC >= 6 && MC <= 8, "try_launch_dense_w8g: MC 6..8");
    if (!low_wg) {
        if (N >= 4096 && n_urows >= 4) {
            if (((N / 32) % 4) != 0) return false;
            if (N >= 8192)
                dispatch_dense_single_w8h<MC, 32, 4, 4>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
            else
                dispatch_dense_single_w8h<MC, 16, 4, 4>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
            return true;
        }
        if (N >= 1024 && n_urows >= 16) {
            if constexpr (MC == 6)
                dispatch_dense_single_w8h<MC, 32, 16, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
            else if constexpr (MC == 7)
                dispatch_dense_single_w8h<MC, 16, 16, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
            else
                dispatch_dense_w8g<MC, 32, 16, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
            return true;
        }
        return false;  // M = 1 uses <32, 8, 2> (or a 16-wide tile) here: no paired twin
    }
    if (N >= 4096 && n_urows >= 4) {
        if (((N / 32) % 2) != 0) return false;
        if (N >= 8192 || MC < 8)
            dispatch_dense_single_w8h<MC, 32, 4, 2>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
        else
            dispatch_dense_single_w8h<MC, 16, 4, 2>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
        return true;
    }
    if (N >= 1024 && n_urows >= 8) {
        if constexpr (MC == 8)
            dispatch_dense_single_w8h<MC, 16, 8, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
        else
            dispatch_dense_w8g<MC, 32, 8, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Cliff 1: device-only unique-expert plan and grouped pair arithmetic.
// Up to four original pairs share each weight pass. Experts with >4 pairs run
// a second 1..4-row pass in the same WG. No host readback or host-sized launch.
// The plan layout (MoePlanW8G) is defined above XeBit4ScratchPool. Router
// invariant: no duplicate expert within one token, so at M <= 8 every unique
// expert has count <= 8 and pair_idx[u * 8 + 0..7] suffices.
// ---------------------------------------------------------------------------

struct MoeGroupW8GKernel {
    const int32_t* exp_ids;
    MoePlanW8G* plan;
    int pairs;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if (it.get_global_id(0) != 0) return;
        const es::simd<int32_t, 64> lane(0, 1);
        const es::simd<uint32_t, 64> offsets(0, sizeof(int32_t));
        const es::simd_mask<64> valid = lane < pairs;
        const es::simd<int32_t, 64> ids = es::gather<int32_t, 64>(
            exp_ids, offsets, valid, es::simd<int32_t, 64>(0));
        es::simd<int32_t, 64> owner = -1;
        int nu = 0;
        for (int p = 0; p < pairs; ++p) {
            const es::simd_mask<64> previous = (lane < p) & (ids == ids[p]);
            es::simd<int32_t, 64> o = -1;
            o.merge(owner, previous);
            int u = es::hmax<int32_t>(o);
            int slot = 0;
            if (u >= 0) {
                es::simd<int32_t, 64> d = 0;
                d.merge(1, (lane < p) & (owner == u));
                slot = es::reduce<int32_t>(d, std::plus<>{});
            }
            if (u < 0 || slot >= 8) {
                u = nu++;
                plan->eid[u] = ids[p];
                slot = 0;
            }
            owner.merge(u, lane == p);
            plan->pair_idx[u * 8 + slot] = p;
            plan->count[u] = slot + 1; // last occurrence leaves the total count
        }
        plan->n_unique = nu;
    }
};

template <int ROWS, int KS>
SYCL_ESIMD_FUNCTION inline void moe_gu_rows_w8g(
    const uint8_t* ew, size_t u_off, size_t d_off,
    const float* X_rot, const int32_t* pair_ids, float* act_out,
    int first, int n0, int tid, int top_k, int FF, int K, int n_urows,
    bool valid
) {
    constexpr int NT = 32;
    if (!valid) {
        if (tid == 0) {
            const es::simd<float, NT> z = 0.0f;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r)
                es::block_store<float, NT>(act_out + static_cast<size_t>(pair_ids[first + r]) * FF + n0, z);
        }
        return;
    }
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(ew);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(ew + u_off);
    const float* dr = reinterpret_cast<const float*>(ew + d_off);
    const int N_gu = 2 * FF;
    es::simd<float, NT> acc_g[ROWS], acc_u[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    for (int ur = tid; ur < n_urows; ur += KS) {
        const size_t urow = static_cast<size_t>(ur) * N_gu + n0;
        const es::simd<uint16_t, NT> uw_g = es::block_load<uint16_t, NT>(up + urow);
        const es::simd<uint16_t, NT> uw_u = es::block_load<uint16_t, NT>(up + urow + FF);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> ug_g = es::simd<float, NT>((uw_g >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            const es::simd<float, NT> ug_u = es::simd<float, NT>((uw_u >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            const int k_g = ur * 64 + g * 16;
            es::simd<float, 16> xv[ROWS];
            float sx[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const int pair = pair_ids[first + r];
                const int m = pair / top_k;
                xv[r] = es::block_load<float, 16>(X_rot + static_cast<size_t>(m) * K + k_g);
                sx[r] = es::reduce<float>(xv[r], std::plus<>{});
            }
            const int rb = ur * 8 + g * 2;
            const size_t qb0 = static_cast<size_t>(rb + 0) * N_gu + n0;
            const size_t qb1 = static_cast<size_t>(rb + 1) * N_gu + n0;
            const es::simd<uint32_t, NT> qwg[2] = {
                es::block_load<uint32_t, NT>(qp + qb0), es::block_load<uint32_t, NT>(qp + qb1)};
            const es::simd<uint32_t, NT> qwu[2] = {
                es::block_load<uint32_t, NT>(qp + qb0 + FF), es::block_load<uint32_t, NT>(qp + qb1 + FF)};
            es::simd<float, NT> gg[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) gg[r] = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                es::simd<uint32_t, NT> lo4 = qwg[sub] & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qwg[sub] >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        gg[r] += q_lo * static_cast<float>(xv[r][sub * 8 + b]);
                        gg[r] += q_hi * static_cast<float>(xv[r][sub * 8 + 4 + b]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) acc_g[r] += (gg[r] - 8.0f * sx[r]) * ug_g;
            es::simd<float, NT> gu[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) gu[r] = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                es::simd<uint32_t, NT> lo4 = qwu[sub] & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qwu[sub] >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        gu[r] += q_lo * static_cast<float>(xv[r][sub * 8 + b]);
                        gu[r] += q_hi * static_cast<float>(xv[r][sub * 8 + 4 + b]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) acc_u[r] += (gu[r] - 8.0f * sx[r]) * ug_u;
        }
    }

    const uint32_t off = static_cast<uint32_t>(tid * ROWS * 2 * NT * sizeof(float));
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        es::slm_block_store<float, NT>(off + (2 * r + 0) * NT * sizeof(float), acc_g[r]);
        es::slm_block_store<float, NT>(off + (2 * r + 1) * NT * sizeof(float), acc_u[r]);
    }
    es::barrier();
    if (tid != 0) return;
    for (int t = 1; t < KS; ++t) {
        const uint32_t to = static_cast<uint32_t>(t * ROWS * 2 * NT * sizeof(float));
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            acc_g[r] += es::slm_block_load<float, NT>(to + (2 * r + 0) * NT * sizeof(float));
            acc_u[r] += es::slm_block_load<float, NT>(to + (2 * r + 1) * NT * sizeof(float));
        }
    }
    const es::simd<float, NT> dg = es::block_load<float, NT>(dr + n0);
    const es::simd<float, NT> du = es::block_load<float, NT>(dr + FF + n0);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const es::simd<float, NT> gv = acc_g[r] * dg;
        const es::simd<float, NT> uv = acc_u[r] * du;
        const es::simd<float, NT> sig = 1.0f / (1.0f + es::exp(-gv));
        es::block_store<float, NT>(act_out + static_cast<size_t>(pair_ids[first + r]) * FF + n0, gv * sig * uv);
    }
}

template <int KS>
SYCL_ESIMD_FUNCTION inline void moe_gu_dispatch_w8g(
    int rows, const uint8_t* ew, size_t u_off, size_t d_off,
    const float* X_rot, const int32_t* pair_ids, float* act_out,
    int first, int n0, int tid, int top_k, int FF, int K, int n_urows, bool valid
) {
    switch (rows) {
        case 1: moe_gu_rows_w8g<1, KS>(ew,u_off,d_off,X_rot,pair_ids,act_out,first,n0,tid,top_k,FF,K,n_urows,valid); break;
        case 2: moe_gu_rows_w8g<2, KS>(ew,u_off,d_off,X_rot,pair_ids,act_out,first,n0,tid,top_k,FF,K,n_urows,valid); break;
        case 3: moe_gu_rows_w8g<3, KS>(ew,u_off,d_off,X_rot,pair_ids,act_out,first,n0,tid,top_k,FF,K,n_urows,valid); break;
        default: moe_gu_rows_w8g<4, KS>(ew,u_off,d_off,X_rot,pair_ids,act_out,first,n0,tid,top_k,FF,K,n_urows,valid); break;
    }
}

template <int KS>
struct MoeGUW8GKernel {
    static_assert(KS == 8 || KS == 16, "MoeGUW8GKernel: KS 8 (fused M=1 twin) or 16 (Kimi measured)");
    const uint8_t* W;
    const float* X_rot;
    const MoePlanW8G* plan;
    float* act_out;
    size_t exp_bytes, u_off, d_off;
    int top_k, FF, K, n_urows, exp_lo, exp_hi;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NT = 32;
        es::slm_init(KS * 4 * 2 * NT * sizeof(float));
        const int tiles = FF / NT;
        const int wg = static_cast<int>(it.get_group(0));
        const int ug = wg / tiles;
        if (ug >= plan->n_unique) return;
        const int n0 = (wg % tiles) * NT;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int eid = plan->eid[ug];
        const bool valid = eid >= exp_lo && eid < exp_hi;
        const uint8_t* ew = valid ? W + static_cast<size_t>(eid - exp_lo) * exp_bytes : W;
        const int32_t* pairs = plan->pair_idx + ug * 8;
        const int count = plan->count[ug];
        const int r0 = (count < 4) ? count : 4;
        moe_gu_dispatch_w8g<KS>(r0, ew,u_off,d_off,X_rot,pairs,act_out,0,n0,tid,top_k,FF,K,n_urows,valid);
        if (count > 4) {
            es::barrier(); // tid0 must finish pass 0 before SLM is reused.
            moe_gu_dispatch_w8g<KS>(count - 4, ew,u_off,d_off,X_rot,pairs,act_out,4,n0,tid,top_k,FF,K,n_urows,valid);
        }
    }
};

template <int ROWS>
SYCL_ESIMD_FUNCTION inline void moe_down_rows_w8g(
    const uint8_t* ew, size_t u_off, size_t d_off,
    const float* act_rot, const int32_t* pair_ids, const float* exp_wts,
    float* partial, int first, int n0, int ks, int E, int FF, int n_urows,
    bool valid
) {
    constexpr int NT = 32, KS = 4;
    es::simd<float, NT> acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    if (valid) {
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(ew);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(ew + u_off);
        const size_t E_sz = static_cast<size_t>(E);
        for (int ur = ks; ur < n_urows; ur += KS) {
            const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(up + static_cast<size_t>(ur) * E_sz + n0);
            const int r_ur = ur * 8;
            es::simd<uint32_t, NT> qw0 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 0) * E_sz + n0);
            es::simd<uint32_t, NT> qw1 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 1) * E_sz + n0);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug = es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                es::simd<float, 16> xv[ROWS];
                float sx[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int pair = pair_ids[first + r];
                    xv[r] = es::block_load<float, 16>(act_rot + static_cast<size_t>(pair) * FF + ur * 64 + g * 16);
                    sx[r] = es::reduce<float>(xv[r], std::plus<>{});
                }
                es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
                if (g < 3) {
                    const int rn = r_ur + (g + 1) * 2;
                    qw0_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn + 0) * E_sz + n0);
                    qw1_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn + 1) * E_sz + n0);
                }
                es::simd<float, NT> gacc[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) gacc[r] = 0.0f;
                {
                    es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            gacc[r] += q_lo * static_cast<float>(xv[r][b]);
                            gacc[r] += q_hi * static_cast<float>(xv[r][4 + b]);
                        }
                    }
                }
                {
                    es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            gacc[r] += q_lo * static_cast<float>(xv[r][8 + b]);
                            gacc[r] += q_hi * static_cast<float>(xv[r][12 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) acc[r] += (gacc[r] - 8.0f * sx[r]) * ug;
                if (g < 3) { qw0 = qw0_n; qw1 = qw1_n; }
            }
        }
    }
    const uint32_t off = static_cast<uint32_t>(ks * ROWS * NT * sizeof(float));
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        es::slm_block_store<float, NT>(off + r * NT * sizeof(float), acc[r]);
    es::barrier();
    if (ks != 0) return;
    for (int t = 1; t < KS; ++t) {
        const uint32_t to = static_cast<uint32_t>(t * ROWS * NT * sizeof(float));
        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
            acc[r] += es::slm_block_load<float, NT>(to + r * NT * sizeof(float));
    }
    if (valid) {
        const float* dr = reinterpret_cast<const float*>(ew + d_off);
        const es::simd<float, NT> dv = es::block_load<float, NT>(dr + n0);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int pair = pair_ids[first + r];
            acc[r] = acc[r] * dv * exp_wts[pair];
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int pair = pair_ids[first + r];
        es::block_store<float, NT>(partial + static_cast<size_t>(pair) * E + n0, acc[r]);
    }
}

SYCL_ESIMD_FUNCTION inline void moe_down_dispatch_w8g(
    int rows, const uint8_t* ew, size_t u_off, size_t d_off,
    const float* act_rot, const int32_t* pair_ids, const float* exp_wts,
    float* partial, int first, int n0, int ks, int E, int FF, int n_urows, bool valid
) {
    switch (rows) {
        case 1: moe_down_rows_w8g<1>(ew,u_off,d_off,act_rot,pair_ids,exp_wts,partial,first,n0,ks,E,FF,n_urows,valid); break;
        case 2: moe_down_rows_w8g<2>(ew,u_off,d_off,act_rot,pair_ids,exp_wts,partial,first,n0,ks,E,FF,n_urows,valid); break;
        case 3: moe_down_rows_w8g<3>(ew,u_off,d_off,act_rot,pair_ids,exp_wts,partial,first,n0,ks,E,FF,n_urows,valid); break;
        default: moe_down_rows_w8g<4>(ew,u_off,d_off,act_rot,pair_ids,exp_wts,partial,first,n0,ks,E,FF,n_urows,valid); break;
    }
}

struct MoeDownW8GKernel {
    const uint8_t* W;
    const float* act_rot;
    const MoePlanW8G* plan;
    const float* exp_wts;
    float* partial;
    size_t exp_bytes, u_off, d_off;
    int E, FF, n_urows, exp_lo, exp_hi;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NT = 32, KS = 4;
        es::slm_init(KS * 4 * NT * sizeof(float));
        const int tiles = E / NT;
        const int wg = static_cast<int>(it.get_group(0));
        const int ug = wg / tiles;
        if (ug >= plan->n_unique) return;
        const int n0 = (wg % tiles) * NT;
        const int ks = static_cast<int>(it.get_local_id(0));
        const int eid = plan->eid[ug];
        const bool valid = eid >= exp_lo && eid < exp_hi;
        const uint8_t* ew = valid ? W + static_cast<size_t>(eid - exp_lo) * exp_bytes : W;
        const int32_t* pairs = plan->pair_idx + ug * 8;
        const int count = plan->count[ug];
        const int r0 = (count < 4) ? count : 4;
        moe_down_dispatch_w8g(r0, ew,u_off,d_off,act_rot,pairs,exp_wts,partial,0,n0,ks,E,FF,n_urows,valid);
        if (count > 4) {
            es::barrier();
            moe_down_dispatch_w8g(count - 4, ew,u_off,d_off,act_rot,pairs,exp_wts,partial,4,n0,ks,E,FF,n_urows,valid);
        }
    }
};

struct MoeSlotReduceW8GKernel {
    const float* partial;
    float* out;
    int M, top_k, E;
    bool add_to_out;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NT = 32;
        const int gid = static_cast<int>(it.get_global_id(0));
        const int tiles = E / NT;
        const int m = gid / tiles;
        if (m >= M) return;
        const int n0 = (gid % tiles) * NT;
        es::simd<float, NT> acc = es::block_load<float, NT>(partial + static_cast<size_t>(m * top_k) * E + n0);
        for (int s = 1; s < top_k; ++s)
            acc += es::block_load<float, NT>(partial + static_cast<size_t>(m * top_k + s) * E + n0);
        float* dst = out + static_cast<size_t>(m) * E + n0;
        if (add_to_out) acc += es::block_load<float, NT>(dst);
        es::block_store<float, NT>(dst, acc);
    }
};

inline void launch_moe_group_w8g(sycl::queue& q, const int32_t* ids, MoePlanW8G* plan, int pairs) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(1, 1), MoeGroupW8GKernel{ids, plan, pairs}));
}

// One WG per (unique expert, 32-column tile); n_unique <= pairs, and WGs past n_unique exit at once.
template <int KS>
inline void launch_moe_gu_w8g(
    sycl::queue& q, const uint8_t* W, const float* X_rot, const MoePlanW8G* plan,
    float* act_out, int pairs, int top_k, int FF, int K, int exp_lo, int exp_hi
) {
    const int N = 2 * FF;
    const size_t eb = b70::xebit4_expert_bytes(N, K);
    const size_t uo = b70::xebit4_u_offset(N, K), off = b70::xebit4_d_offset(N, K);
    const int nw = pairs * (FF / 32);
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nw) * KS, KS),
        MoeGUW8GKernel<KS>{W, X_rot, plan, act_out, eb, uo, off, top_k, FF, K, K / 64, exp_lo, exp_hi}));
}

// Grouped down -> weighted FP32 partials [pair][E], then the strict ascending slot reduction into out.
// Two launches on an in-order queue (the caller checks q.is_in_order()).
inline void launch_moe_down_w8g(
    sycl::queue& q, const uint8_t* W, const float* act_rot, const MoePlanW8G* plan,
    const float* exp_wts, float* partial, float* out, int M, bool add_to_out,
    int top_k, int E, int FF, int exp_lo, int exp_hi
) {
    const size_t eb = b70::xebit4_expert_bytes(E, FF);
    const size_t uo = b70::xebit4_u_offset(E, FF), off = b70::xebit4_d_offset(E, FF);
    const int nw = M * top_k * (E / 32);
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nw) * 4, 4),
        MoeDownW8GKernel{W, act_rot, plan, exp_wts, partial, eb, uo, off, E, FF, FF / 64, exp_lo, exp_hi}));
    const int threads = M * (E / 32);
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>((threads + 7) & ~7), 8),
        MoeSlotReduceW8GKernel{partial, out, M, top_k, E, add_to_out}));
}

} // namespace w8g_xebit4

// M = 1 MoE gate-up family selector, shared by launch_xebit4_moe_gate_up_act_fwht_esimd and the Wave-8G grouped
// path: true exactly when decode runs the fused MoeGateUpSwigluFwhtXeBit4EsimdKernel<32, 8> (gate-up K-split 8).
inline bool xebit4_moe_gu_fused_fwht_ok(int FF_exp, int K, const XeBit4PtrMeta& meta_dn) noexcept {
    return !xebit4_is_multi_gpu() && FF_exp >= 256 && (FF_exp % 128) == 0 && meta_dn.had_block == 128 && (K / 64) >= 8;
}

// Wave-8G grouped MoE gate-up for M = 6..8 rows (TP = 1). Rotates X into the pool's X_rot (unless reuse_rot),
// builds the device plan, and writes the UNROTATED SwiGLU activation act_out[M * top_k, FF_exp]; X_rot stays
// intact for launch_xebit4_shexp_gate_up_swiglu(..., reuse_rot = true). Per pair, the arithmetic equals the M = 1
// gate-up kernel this shape runs: the fused <32, 8> kernel (KS = 8 twin; its FWHT epilogue becomes the FWHT that
// launch_xebit4_moe_grouped_down_w8g applies with the same signs) or <32, 16> (KS = 16, Kimi's kernel). The
// down-side checks mirror MoeDownReduceXeBit4EsimdKernel<32, 4>. Returns false (nothing launched) when any guard
// fails; when it returns true the caller MUST finish the layer with launch_xebit4_moe_grouped_down_w8g.
inline bool try_launch_xebit4_moe_grouped_gu_w8g(
    sycl::queue& q, const uint8_t* W_gu, const uint8_t* W_down, const float* X, const int32_t* exp_ids,
    float* act_out, int M, int top_k, int FF_exp, int K, int E, int exp_lo, int exp_hi, bool reuse_rot
) {
    if (!w8g_xebit4::moe_enabled() || xebit4_is_multi_gpu() || !q.is_in_order()) return false;
    if (::b70::verify_mode_on() && ::b70::verify_chunk_cap(M, ::b70::kVerifyChunkMax) < M) return false;
    if (M < 6 || M > 8 || top_k < 1 || top_k > 8 || M * top_k > 64) return false;
    if ((FF_exp % 32) != 0 || (K % 64) != 0 || (K / 64) < 16) return false;
    if ((E % 32) != 0 || (FF_exp % 64) != 0 || (FF_exp / 64) < 4) return false;
    const XeBit4PtrMeta meta_dn = XeBit4MetaRegistry::instance().get(W_down, FF_exp);
    const bool m1_fused = xebit4_moe_gu_fused_fwht_ok(FF_exp, K, meta_dn);
    const XeBit4PtrMeta meta_gu = XeBit4MetaRegistry::instance().get(W_gu, K);
    auto& pool = xebit4_scratch_pool();
    float* X_rot = pool.acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(K));
    if (!reuse_rot) {
        launch_xebit4_fwht_f32(q, X, X_rot, M, K, meta_gu);
    }
    w8g_xebit4::MoePlanW8G* plan = pool.acquire_w8g_moe_plan(q);
    const int pairs = M * top_k;
    w8g_xebit4::launch_moe_group_w8g(q, exp_ids, plan, pairs);
    if (m1_fused) {
        w8g_xebit4::launch_moe_gu_w8g<8>(q, W_gu, X_rot, plan, act_out, pairs, top_k, FF_exp, K, exp_lo, exp_hi);
    } else {
        w8g_xebit4::launch_moe_gu_w8g<16>(q, W_gu, X_rot, plan, act_out, pairs, top_k, FF_exp, K, exp_lo, exp_hi);
    }
    return true;
}

// Wave-8G grouped MoE down for the same layer, right after try_launch_xebit4_moe_grouped_gu_w8g returned true on
// q (it reuses that call's plan) and after every reader of X_rot (the shared-expert gate-up) was queued: the FWHT
// of act_in [M * top_k, FF_exp] goes into the pool's rotation buffer, exactly as
// launch_xebit4_moe_down_reduce_esimd(..., act_already_rot = false) does. Out-of-guard shapes throw (fail closed).
inline void launch_xebit4_moe_grouped_down_w8g(
    sycl::queue& q, const uint8_t* W_down, const float* act_in, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp, bool add_to_out, int exp_lo, int exp_hi
) {
    if (M < 6 || M > 8 || top_k < 1 || top_k > 8 || (E % 32) != 0 || (FF_exp % 64) != 0 || (FF_exp / 64) < 4) {
        throw std::runtime_error("launch_xebit4_moe_grouped_down_w8g: shape outside the grouped gate-up guard");
    }
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W_down, FF_exp);
    const int pairs = M * top_k;
    auto& pool = xebit4_scratch_pool();
    float* act_rot = pool.acquire_rot_f32(q, static_cast<size_t>(pairs) * static_cast<size_t>(FF_exp));
    launch_xebit4_fwht_f32(q, act_in, act_rot, pairs, FF_exp, meta);
    w8g_xebit4::MoePlanW8G* plan = pool.acquire_w8g_moe_plan(q);
    float* partial = pool.acquire_w8g_moe_down_partial(q, static_cast<size_t>(64) * static_cast<size_t>(E));
    w8g_xebit4::launch_moe_down_w8g(q, W_down, act_rot, plan, exp_wts, partial, out, M, add_to_out,
                                    top_k, E, FF_exp, exp_lo, exp_hi);
}

// -----------------------------------------------------------------------------
// 3. High-BW Zero-Spill ESIMD Decode GEMV for XeBit4 (M=1..6, NT=16/32, grf_size<128>)
//    Exploits column-major [K/8, N] q_pack & [K/64, N] u_pack:
//      - NT=32 (128B coalesced LSC bursts) + multi-tile WG packing (wg >= 16) for full Xe2 occupancy!
//      - Single 64B es::block_load<float, 16> per group for X_rot + in-register scalar broadcast FMAs!
//      - Dual-row (qw0, qw1) LSC pipelining + sum_x_g scalar trick!
// -----------------------------------------------------------------------------
template <int M_CONST, int NT, int KS, int TPW>
struct GemvXeBit4EsimdKernel {
    const uint32_t* q_pack; // [K/8, N]
    const uint16_t* u_pack; // [K/64, N]
    const float* d_row;     // [N]
    const float* X_rot;     // [M_CONST, K]
    float* Y;               // [M_CONST, N]
    const float* bias;
    int N, K, n_urows;
    bool add_to_y;

    // Wave-8C: M_CONST = 7..8 is reached from verify mode only; wide GRF there.
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 6)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lt  = (KS == 1) ? lid : (lid / KS);
        const int ks  = (KS == 1) ? 0   : (lid % KS);
        const int n0  = (static_cast<int>(it.get_group(0)) * TPW + lt) * NT;
        // An inactive tile still participates in both K-split SLM barriers.
        const int active_urows = (TPW > 1 && n0 >= N) ? 0 : n_urows;
        auto load_columns = [&]<class T>(const T* row) SYCL_ESIMD_FUNCTION {
            // NT=32 is dispatched only for exact multiples. A ragged NT=16
            // row can also start at a 2-byte offset for uint16_t u_pack.
            if constexpr (NT == 16) {
                if (N % NT != 0) {
                    es::simd<uint32_t, NT> offsets(0, sizeof(T));
                    es::simd_mask<NT> mask = es::simd<int, NT>(n0, 1) < N;
                    return es::gather<T, NT>(row + n0, offsets, mask, es::simd<T, NT>(0));
                }
            }
            return es::block_load<T, NT>(row + n0);
        };

        es::simd<float, NT> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        const size_t N_sz = static_cast<size_t>(N);
        for (int ur = ks; ur < active_urows; ur += KS) {
            const es::simd<uint16_t, NT> uw = load_columns(u_pack + static_cast<size_t>(ur) * N_sz);
            const int r_ur = ur * 8;
            es::simd<uint32_t, NT> qw0 = load_columns(q_pack + static_cast<size_t>(r_ur + 0) * N_sz);
            es::simd<uint32_t, NT> qw1 = load_columns(q_pack + static_cast<size_t>(r_ur + 1) * N_sz);

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug =
                    es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;

                const int k_g = ur * 64 + g * 16;
                es::simd<float, 16> xv[M_CONST];
                float sx[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    xv[m] = es::block_load<float, 16>(X_rot + static_cast<size_t>(m) * K + k_g);
                    sx[m] = es::reduce<float>(xv[m], std::plus<>{});
                }

                // Software-pipeline next group's q_pack loads across current group's unpack + FMA!
                es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
                if (g < 3) {
                    const int rn = r_ur + (g + 1) * 2;
                    qw0_n = load_columns(q_pack + static_cast<size_t>(rn + 0) * N_sz);
                    qw1_n = load_columns(q_pack + static_cast<size_t>(rn + 1) * N_sz);
                }

                es::simd<float, NT> gacc[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) gacc[m] = 0.0f;

                {
                    es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                    auto lo_b = lo4.template bit_cast_view<uint8_t>();
                    auto hi_b = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lo_b.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hi_b.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gacc[m] += q_lo * static_cast<float>(xv[m][b]);
                            gacc[m] += q_hi * static_cast<float>(xv[m][4 + b]);
                        }
                    }
                }
                {
                    es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                    auto lo_b = lo4.template bit_cast_view<uint8_t>();
                    auto hi_b = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lo_b.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hi_b.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gacc[m] += q_lo * static_cast<float>(xv[m][8 + b]);
                            gacc[m] += q_hi * static_cast<float>(xv[m][12 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc[m] += (gacc[m] - 8.0f * sx[m]) * ug;
                }
                if (g < 3) {
                    qw0 = qw0_n;
                    qw1 = qw1_n;
                }
            }
        }

        if constexpr (KS > 1) {
            constexpr uint32_t SLM_BYTES = static_cast<uint32_t>(TPW * KS * M_CONST * NT * sizeof(float));
            es::slm_init(SLM_BYTES);
            const uint32_t base_off = static_cast<uint32_t>((lt * KS + ks) * M_CONST * NT * sizeof(float));
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                es::slm_block_store<float, NT>(base_off + static_cast<uint32_t>(m * NT * sizeof(float)), acc[m]);
            }
            es::barrier();
            if constexpr (KS == 16) {
                if (ks < 8) {
                    const uint32_t p_off = static_cast<uint32_t>((lt * KS + ks + 8) * M_CONST * NT * sizeof(float));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        acc[m] += es::slm_block_load<float, NT>(p_off + static_cast<uint32_t>(m * NT * sizeof(float)));
                        es::slm_block_store<float, NT>(base_off + static_cast<uint32_t>(m * NT * sizeof(float)), acc[m]);
                    }
                }
                es::barrier();
                if (ks != 0) return;
                for (int t = 1; t < 8; ++t) {
                    const uint32_t t_off = static_cast<uint32_t>((lt * KS + t) * M_CONST * NT * sizeof(float));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        acc[m] += es::slm_block_load<float, NT>(t_off + static_cast<uint32_t>(m * NT * sizeof(float)));
                    }
                }
            } else {
                if (ks != 0) return;
                for (int t = 1; t < KS; ++t) {
                    const uint32_t t_off = static_cast<uint32_t>((lt * KS + t) * M_CONST * NT * sizeof(float));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        acc[m] += es::slm_block_load<float, NT>(t_off + static_cast<uint32_t>(m * NT * sizeof(float)));
                    }
                }
            }
        }

        if (TPW > 1 && n0 >= N) return;
        const es::simd<float, NT> dr = load_columns(d_row);
        es::simd<float, NT> bv = 0.0f;
        if (bias) bv = load_columns(bias);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            es::simd<float, NT> outv = acc[m] * dr + bv;
            float* dst = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
            if (add_to_y) outv += load_columns(dst);
            if constexpr (NT == 16) {
                // A full tile on a ragged row can also have an unaligned base.
                if (N % NT != 0) {
                    es::simd<uint32_t, NT> offsets(0, sizeof(float));
                    es::simd_mask<NT> mask = es::simd<int, NT>(n0, 1) < N;
                    es::scatter<float, NT>(dst + n0, offsets, outv, mask);
                    continue;
                }
            }
            es::block_store<float, NT>(dst + n0, outv);
        }
    }
};

template <int M_CONST, int NT, int KS, int TPW>
inline void dispatch_gemv_xebit4_cfg(
    sycl::queue& q, const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* X_rot, float* Y, const float* bias, int N, int K, int n_urows, bool add_to_y
) {
    const int n_tiles = N / NT + (N % NT != 0);
    const int n_wgs   = (n_tiles + TPW - 1) / TPW;
    const size_t wg   = static_cast<size_t>(TPW * KS);
    const size_t glob = static_cast<size_t>(n_wgs) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
        GemvXeBit4EsimdKernel<M_CONST, NT, KS, TPW>{qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y}));
}

template <int M_CONST>
inline void launch_gemv_xebit4_m_prerotated(
    sycl::queue& q, const uint8_t* W, const float* X_rot, float* Y,
    int N, int K, const float* bias, bool add_to_y
) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const float*    dr = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    const int n_urows = K / 64;

    const bool low_wg = xebit4_is_multi_gpu();
    if constexpr (M_CONST >= 6 && M_CONST <= 8) {
        // Wave-8G: paired 128-GRF row halves with this shape's M = 1 (NT, KS, TPW); never the N >= 32768 lm_head.
        if (w8g_xebit4::dense_enabled() && N >= 1024 && N < 32768 && (N % 32) == 0 && q.is_in_order() &&
            w8g_xebit4::try_launch_dense_w8g<M_CONST>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y, low_wg)) {
            return;
        }
    }
    if ((N % 32) == 0) {
        // Per-column bits depend on (NT, KS, TPW) only, never on M_CONST, so a
        // verify block must use the config M=1 uses: Wave-8C extends the M <= 2
        // KS=1 config for N >= 32768 to every verify chunk width.
        if (M_CONST <= 2 || ::b70::verify_mode_on()) {
            if (N >= 32768) {
                // TPW=8, KS=1 -> WG=8 (320 WGs for 80K shortlist = 10 exact 32-core waves, minimal NEO IOH skew!)
                dispatch_gemv_xebit4_cfg<M_CONST, 32, 1, 8>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
                return;
            }
        }
        if (low_wg) {
            // TP>1: keep ESIMD WG = TPW * KS <= 8 to minimize Intel NEO IOH rwlock skew!
            if (N >= 4096 && n_urows >= 4) {
                dispatch_gemv_xebit4_cfg<M_CONST, 32, 4, 2>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
                return;
            }
            if (N >= 1024 && n_urows >= 8) {
                dispatch_gemv_xebit4_cfg<M_CONST, 32, 8, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
                return;
            }
        } else {
            if (N >= 4096 && n_urows >= 4) {
                dispatch_gemv_xebit4_cfg<M_CONST, 32, 4, 4>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
                return;
            }
            if (N >= 1024 && n_urows >= 16) {
                dispatch_gemv_xebit4_cfg<M_CONST, 32, 16, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
                return;
            }
            if (N >= 1024 && n_urows >= 8) {
                dispatch_gemv_xebit4_cfg<M_CONST, 32, 8, 2>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
                return;
            }
        }
    }
    if (!low_wg && n_urows >= 16 && N < 1024) {
        dispatch_gemv_xebit4_cfg<M_CONST, 16, 16, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
    } else if (n_urows >= 8 && N < 1024) {
        dispatch_gemv_xebit4_cfg<M_CONST, 16, 8, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
    } else if (n_urows >= 4) {
        dispatch_gemv_xebit4_cfg<M_CONST, 16, 4, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
    } else {
        dispatch_gemv_xebit4_cfg<M_CONST, 16, 1, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
    }
}

inline void launch_gemv_xebit4_prerotated(
    sycl::queue& q, const uint8_t* W, const float* X_rot, float* Y,
    int N, int K, int M, const float* bias = nullptr, bool add_to_y = false
) {
    // Outside verify mode: chunks of <= 6 rows (unchanged). Wave-8C verify mode:
    // one chunk of up to min(B70_VERIFY_CHUNK, 8) rows; the config follows M=1
    // (see launch_gemv_xebit4_m_prerotated), so per-row bits match M=1.
    const bool vmode = ::b70::verify_mode_on();
    const int max_ch = ::b70::verify_chunk_cap(vmode ? ::b70::kVerifyChunkMax : 6, ::b70::kVerifyChunkMax);
    int off = 0;
    while (off < M) {
        int rem = M - off;
        if (rem > max_ch) rem = max_ch;
        const float* xm = X_rot + static_cast<size_t>(off) * static_cast<size_t>(K);
        float* ym       = Y     + static_cast<size_t>(off) * static_cast<size_t>(N);
        if (rem >= 8)      { launch_gemv_xebit4_m_prerotated<8>(q, W, xm, ym, N, K, bias, add_to_y); off += 8; }
        else if (rem == 7) { launch_gemv_xebit4_m_prerotated<7>(q, W, xm, ym, N, K, bias, add_to_y); off += 7; }
        else if (rem == 6) { launch_gemv_xebit4_m_prerotated<6>(q, W, xm, ym, N, K, bias, add_to_y); off += 6; }
        else if (rem == 5) { launch_gemv_xebit4_m_prerotated<5>(q, W, xm, ym, N, K, bias, add_to_y); off += 5; }
        else if (rem == 4) { launch_gemv_xebit4_m_prerotated<4>(q, W, xm, ym, N, K, bias, add_to_y); off += 4; }
        else if (rem == 3) { launch_gemv_xebit4_m_prerotated<3>(q, W, xm, ym, N, K, bias, add_to_y); off += 3; }
        else if (rem == 2) { launch_gemv_xebit4_m_prerotated<2>(q, W, xm, ym, N, K, bias, add_to_y); off += 2; }
        else               { launch_gemv_xebit4_m_prerotated<1>(q, W, xm, ym, N, K, bias, add_to_y); off += 1; }
    }
}

// -----------------------------------------------------------------------------
// 4. Zero-Spill Xe2 XMX FP16 DPAS Prefill GEMM for XeBit4 (M >= 8, grf_size<128>!)
//    q_signed * u_g is an EXACT integer in [-128, +112] -> 0-ULP FP16 MatB!
//    Single d_row[n0 + lane] multiply at end of K loop -> ZERO inner accumulator flushes!
// -----------------------------------------------------------------------------
namespace detail {
inline void unpack_xebit4_matb_0x6400(
    sycl::sub_group sg,
    sycl::ext::oneapi::experimental::matrix::joint_matrix<
        sycl::sub_group, sycl::half, sycl::ext::oneapi::experimental::matrix::use::b, 16, 16,
        sycl::ext::oneapi::experimental::matrix::layout::ext_intel_packed>& mb,
    uint32_t w0, uint32_t w1, int ug
) {
    const sycl::half2 h_sub(static_cast<sycl::half>(-1032.0f));
    const sycl::half2 h_ug(static_cast<sycl::half>(ug));
    auto dec2 = [&](uint32_t pair_u32) -> sycl::half2 {
        return (sycl::bit_cast<sycl::half2>(pair_u32 | 0x64006400u) + h_sub) * h_ug;
    };
    const uint32_t w0_lo = w0 & 0x0F0F0F0Fu;
    const uint32_t w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
    const uint32_t w1_lo = w1 & 0x0F0F0F0Fu;
    const uint32_t w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;
    const sycl::half2 p0 = dec2((w0_lo & 0x00FFu) | ((w0_lo & 0xFF00u) << 8u));
    const sycl::half2 p1 = dec2(((w0_lo & 0x00FF0000u) >> 16u) | ((w0_lo & 0xFF000000u) >> 8u));
    const sycl::half2 p2 = dec2((w0_hi & 0x00FFu) | ((w0_hi & 0xFF00u) << 8u));
    const sycl::half2 p3 = dec2(((w0_hi & 0x00FF0000u) >> 16u) | ((w0_hi & 0xFF000000u) >> 8u));
    const sycl::half2 p4 = dec2((w1_lo & 0x00FFu) | ((w1_lo & 0xFF00u) << 8u));
    const sycl::half2 p5 = dec2(((w1_lo & 0x00FF0000u) >> 16u) | ((w1_lo & 0xFF000000u) >> 8u));
    const sycl::half2 p6 = dec2((w1_hi & 0x00FFu) | ((w1_hi & 0xFF00u) << 8u));
    const sycl::half2 p7 = dec2(((w1_hi & 0x00FF0000u) >> 16u) | ((w1_hi & 0xFF000000u) >> 8u));
    const sycl::half bv[16] = {
        p0.x(), p0.y(), p1.x(), p1.y(), p2.x(), p2.y(), p3.x(), p3.y(),
        p4.x(), p4.y(), p5.x(), p5.y(), p6.x(), p6.y(), p7.x(), p7.y()
    };
    int ei = 0;
    sycl::ext::oneapi::experimental::matrix::joint_matrix_apply(sg, mb, [&](sycl::half& x) { x = bv[ei++]; });
}
} // namespace detail

template <int MT, int NSG, bool USE_KSPLIT>
struct GemmXeBit4XmxKernel {
    static constexpr int SG = 16;
    static constexpr int M_TILE = MT * 8;
    static constexpr int SLM_PER_SG = 128;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const sycl::half* P_rot; // [Mpad, K] FP16 rotated activations
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;
    sycl::local_accessor<float, 1> c_slm;
    int k_splits = 1;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using MatA = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int g0    = static_cast<int>(it.get_group(0));
        const int gn_i  = USE_KSPLIT ? (g0 / k_splits) : g0;
        const int ks    = USE_KSPLIT ? (g0 % k_splits) : 0;
        const int gm_i  = static_cast<int>(it.get_group(1));
        const int m0    = gm_i * M_TILE;
        const int n0    = (gn_i * NSG + sg_id) * 16;
        if (n0 >= N || m0 >= M) return;

        const int ur_total = K / 64;
        const int ur_chunk = USE_KSPLIT ? (ur_total / k_splits) : ur_total;
        const int ur_begin = USE_KSPLIT ? (ks * ur_chunk) : 0;
        const int ur_end   = USE_KSPLIT ? (ur_begin + ur_chunk) : ur_total;
        float* Y_out = USE_KSPLIT ? (Y + static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N)) : Y;

        const bool col_valid = (n0 + lane < N);
        const int col_n = col_valid ? (n0 + lane) : (N - 1);
        auto gp = [](const sycl::half* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const sycl::half* Pm = P_rot + static_cast<size_t>(m0) * static_cast<size_t>(K);

        MatC tot0, tot1, tot2, tot3, tot4, tot5, tot6, tot7;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else if constexpr (I == 3) return tot3;
            else if constexpr (I == 4) return tot4;
            else if constexpr (I == 5) return tot5;
            else if constexpr (I == 6) return tot6;
            else return tot7;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        MatB mb;
        jm::joint_matrix_fill(sg, mb, static_cast<sycl::half>(0.0f));
        const size_t N_sz = static_cast<size_t>(N);
        const size_t col_sz = static_cast<size_t>(col_n);

        for (int ur = ur_begin; ur < ur_end; ++ur) {
            const uint16_t uw = u_pack[static_cast<size_t>(ur) * N_sz + col_sz];
            const int r_ur = ur * 8;
            uint32_t w0 = q_pack[static_cast<size_t>(r_ur + 0) * N_sz + col_sz];
            uint32_t w1 = q_pack[static_cast<size_t>(r_ur + 1) * N_sz + col_sz];
            for_const<0, 4>([&](auto g_c) {
                constexpr int g = decltype(g_c)::value;
                const int ug = static_cast<int>((uw >> (4 * g)) & 0xFu) + 1;
                const int r0 = r_ur + g * 2;
                // Software-pipeline next group's q_pack loads across current group's DPAS!
                uint32_t w0_next = 0u, w1_next = 0u;
                if constexpr (g < 3) {
                    w0_next = q_pack[static_cast<size_t>(r0 + 2) * N_sz + col_sz];
                    w1_next = q_pack[static_cast<size_t>(r0 + 3) * N_sz + col_sz];
                }

                // Vectorized uchar4 -> half4 nibble unpack (0 B spill even for MT=8 at grf_size<128>!)
                const sycl::half ugh   = static_cast<sycl::half>(ug);
                const sycl::half biash = static_cast<sycl::half>(-8 * ug);
                const sycl::half4 b0 = sycl::bit_cast<sycl::uchar4>(w0 & 0x0F0F0F0Fu).template convert<sycl::half>() * ugh + biash;
                const sycl::half4 b1 = sycl::bit_cast<sycl::uchar4>((w0 >> 4u) & 0x0F0F0F0Fu).template convert<sycl::half>() * ugh + biash;
                const sycl::half4 b2 = sycl::bit_cast<sycl::uchar4>(w1 & 0x0F0F0F0Fu).template convert<sycl::half>() * ugh + biash;
                const sycl::half4 b3 = sycl::bit_cast<sycl::uchar4>((w1 >> 4u) & 0x0F0F0F0Fu).template convert<sycl::half>() * ugh + biash;
                const sycl::half bv[16] = {
                    b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3],
                    b2[0], b2[1], b2[2], b2[3], b3[0], b3[1], b3[2], b3[3]
                };
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](sycl::half& x) { x = bv[ei++]; });

                const int k_off = r0 * 8;
                if constexpr (MT <= 4) {
                    MatA a0, a1, a2, a3;
                    auto get_a = [&](auto idx) -> MatA& {
                        constexpr int I = decltype(idx)::value;
                        if constexpr (I == 0) return a0;
                        else if constexpr (I == 1) return a1;
                        else if constexpr (I == 2) return a2;
                        else return a3;
                    };
                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                    });
                    for_const<0, MT>([&](auto m_c) {
                        MatC& cm = get_tot(m_c);
                        jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                    });
                } else {
                    // Paired streaming MatA (only 8 GRFs live!) -> 0 B spill for MT=8 at grf_size<128>!
                    for_const<0, MT / 2>([&](auto p_c) {
                        constexpr int p = decltype(p_c)::value;
                        MatA a0, a1;
                        jm::joint_matrix_load(sg, a0, gp(Pm + static_cast<size_t>((2 * p + 0) * 8) * K + k_off), K);
                        jm::joint_matrix_load(sg, a1, gp(Pm + static_cast<size_t>((2 * p + 1) * 8) * K + k_off), K);
                        MatC& c0 = get_tot(std::integral_constant<int, 2 * p + 0>{});
                        MatC& c1 = get_tot(std::integral_constant<int, 2 * p + 1>{});
                        jm::joint_matrix_mad(sg, c0, a0, mb, c0);
                        jm::joint_matrix_mad(sg, c1, a1, mb, c1);
                    });
                }
                if constexpr (g < 3) {
                    w0 = w0_next;
                    w1 = w1_next;
                }
            });
        }

        // Single final per-column d_row scale in registers!
        const float dr = d_row[col_n];
        for_const<0, MT>([&](auto mt_c) {
            jm::joint_matrix_apply(sg, get_tot(mt_c), [=](float& v) { v *= dr; });
        });

        const bool eff_add  = USE_KSPLIT ? false : add_to_y;
        const float* eff_b  = USE_KSPLIT ? nullptr : bias;
        const bool fast_store = (!eff_b && !eff_add && (n0 + 16 <= N) && ((N & 3) == 0));
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        const float bv_col = (eff_b && col_valid) ? eff_b[n0 + lane] : 0.0f;

        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            const int m_base = m0 + mt * 8;
            if (fast_store && (m_base + 8 <= M)) {
                jm::joint_matrix_store(
                    sg, get_tot(mt_c),
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        Y_out + static_cast<size_t>(m_base) * N + n0),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                if (col_valid) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (m_base + e < M) {
                            const size_t idx = static_cast<size_t>(m_base + e) * N + (n0 + lane);
                            const float val = c_base[e * 16 + lane] + bv_col;
                            if (eff_add) Y_out[idx] += val;
                            else         Y_out[idx]  = val;
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

inline void launch_xebit4_ksplit_reduce(
    sycl::queue& q, const float* Y_part, float* Y,
    const float* bias, int M, int N, int ks, bool add_to_y
) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const int wg = 256;
    const size_t glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        float s = 0.0f;
        for (int k = 0; k < ks; ++k) s += Y_part[static_cast<size_t>(k) * total + idx];
        if (bias) s += bias[idx % static_cast<size_t>(N)];
        if (add_to_y) Y[idx] += s;
        else          Y[idx]  = s;
    }));
}

template <int MT, int NSG>
inline void launch_gemm_xebit4_xmx_impl(
    sycl::queue& q, const uint8_t* W, const sycl::half* P_rot, float* Y,
    int N, int K, int M, const float* bias, bool add_to_y, int k_splits = 1
) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const float*    dr = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    const int M_TILE = MT * 8;
    const int gn = (N + NSG * 16 - 1) / (NSG * 16);
    const int gm = (M + M_TILE - 1) / M_TILE;

    if (k_splits > 1) {
        float* Y_part = xebit4_scratch_pool().acquire_ks(q, static_cast<size_t>(k_splits) * static_cast<size_t>(M) * static_cast<size_t>(N));
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
            h.parallel_for(
                sycl::nd_range<2>({static_cast<size_t>(gn * k_splits) * NSG, static_cast<size_t>(gm) * 16u}, {NSG, 16}),
                GemmXeBit4XmxKernel<MT, NSG, true>{qp, up, dr, P_rot, Y_part, nullptr, N, K, M, false, c_slm, k_splits});
        }));
        launch_xebit4_ksplit_reduce(q, Y_part, Y, bias, M, N, k_splits, add_to_y);
    } else {
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
            h.parallel_for(
                sycl::nd_range<2>({static_cast<size_t>(gn) * NSG, static_cast<size_t>(gm) * 16u}, {NSG, 16}),
                GemmXeBit4XmxKernel<MT, NSG, false>{qp, up, dr, P_rot, Y, bias, N, K, M, add_to_y, c_slm, 1});
        }));
    }
}

// High-AI 2x-N-tile Xe2 XMX GEMM for XeBit4 (MT=4, NT_SG=2 => BM=32, BN_SG=32 per SG, grf_size<128>, 0 B spill!)
// Cuts MatA (P_rot) loads in half, overlaps col0 DPAS with col1 q_pack loads, uses 0x6400 half2 nibble unpack,
// and keeps runtime g=0..3 loop for compact ~14 KB L1-I-cache-hot ISA!
template <int NSG>
struct GemmXeBit4XmxNt2Kernel {
    static constexpr int SG = 16;
    static constexpr int MT = 4;
    static constexpr int M_TILE = 32;
    static constexpr int BN_SG  = 32;
    static constexpr int SLM_PER_SG = 128;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const sycl::half* P_rot;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;
    sycl::local_accessor<float, 1> c_slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using MatA = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int n0    = (static_cast<int>(it.get_group(0)) * NSG + sg_id) * BN_SG;
        const int m0    = static_cast<int>(it.get_group(1)) * M_TILE;
        if (n0 >= N || m0 >= M) return;

        const size_t N_sz = static_cast<size_t>(N);
        const size_t c0   = static_cast<size_t>(n0 + lane);
        const size_t c1   = static_cast<size_t>(n0 + 16 + lane);
        auto gp = [](const sycl::half* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const sycl::half* Pm = P_rot + static_cast<size_t>(m0) * static_cast<size_t>(K);

        MatC t00, t10, t20, t30, t01, t11, t21, t31;
        jm::joint_matrix_fill(sg, t00, 0.0f); jm::joint_matrix_fill(sg, t10, 0.0f);
        jm::joint_matrix_fill(sg, t20, 0.0f); jm::joint_matrix_fill(sg, t30, 0.0f);
        jm::joint_matrix_fill(sg, t01, 0.0f); jm::joint_matrix_fill(sg, t11, 0.0f);
        jm::joint_matrix_fill(sg, t21, 0.0f); jm::joint_matrix_fill(sg, t31, 0.0f);

        MatB mb;
        jm::joint_matrix_fill(sg, mb, static_cast<sycl::half>(0.0f));
        const int n_urows = K / 64;

        for (int ur = 0; ur < n_urows; ++ur) {
            const uint16_t uw0 = u_pack[static_cast<size_t>(ur) * N_sz + c0];
            const uint16_t uw1 = u_pack[static_cast<size_t>(ur) * N_sz + c1];
            const int r_ur = ur * 8;
            for (int g = 0; g < 4; ++g) {
                const int r0 = r_ur + g * 2;
                const int k_off = r0 * 8;
                const int ug0 = static_cast<int>((uw0 >> (4 * g)) & 0xFu) + 1;
                const int ug1 = static_cast<int>((uw1 >> (4 * g)) & 0xFu) + 1;

                // Issue q_pack for col0 + MatA[0..3] loads together
                const uint32_t w00 = q_pack[static_cast<size_t>(r0 + 0) * N_sz + c0];
                const uint32_t w01 = q_pack[static_cast<size_t>(r0 + 1) * N_sz + c0];
                MatA a0, a1, a2, a3;
                jm::joint_matrix_load(sg, a0, gp(Pm + static_cast<size_t>( 0) * K + k_off), K);
                jm::joint_matrix_load(sg, a1, gp(Pm + static_cast<size_t>( 8) * K + k_off), K);
                jm::joint_matrix_load(sg, a2, gp(Pm + static_cast<size_t>(16) * K + k_off), K);
                jm::joint_matrix_load(sg, a3, gp(Pm + static_cast<size_t>(24) * K + k_off), K);

                // Prefetch q_pack for col1 while unpacking col0 & running col0 DPAS!
                const uint32_t w10 = q_pack[static_cast<size_t>(r0 + 0) * N_sz + c1];
                const uint32_t w11 = q_pack[static_cast<size_t>(r0 + 1) * N_sz + c1];
                detail::unpack_xebit4_matb_0x6400(sg, mb, w00, w01, ug0);
                jm::joint_matrix_mad(sg, t00, a0, mb, t00);
                jm::joint_matrix_mad(sg, t10, a1, mb, t10);
                jm::joint_matrix_mad(sg, t20, a2, mb, t20);
                jm::joint_matrix_mad(sg, t30, a3, mb, t30);

                detail::unpack_xebit4_matb_0x6400(sg, mb, w10, w11, ug1);
                jm::joint_matrix_mad(sg, t01, a0, mb, t01);
                jm::joint_matrix_mad(sg, t11, a1, mb, t11);
                jm::joint_matrix_mad(sg, t21, a2, mb, t21);
                jm::joint_matrix_mad(sg, t31, a3, mb, t31);
            }
        }

        const float dr0 = d_row[c0];
        const float dr1 = d_row[c1];
        jm::joint_matrix_apply(sg, t00, [=](float& v) { v *= dr0; });
        jm::joint_matrix_apply(sg, t10, [=](float& v) { v *= dr0; });
        jm::joint_matrix_apply(sg, t20, [=](float& v) { v *= dr0; });
        jm::joint_matrix_apply(sg, t30, [=](float& v) { v *= dr0; });
        jm::joint_matrix_apply(sg, t01, [=](float& v) { v *= dr1; });
        jm::joint_matrix_apply(sg, t11, [=](float& v) { v *= dr1; });
        jm::joint_matrix_apply(sg, t21, [=](float& v) { v *= dr1; });
        jm::joint_matrix_apply(sg, t31, [=](float& v) { v *= dr1; });

        const bool fast_store = (!bias && !add_to_y && ((N & 3) == 0));
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        const float bv0 = bias ? bias[c0] : 0.0f;
        const float bv1 = bias ? bias[c1] : 0.0f;

        auto store_tile = [&](MatC& tm, int m_base, int n_col, float bvc) {
            if (fast_store && (m_base + 8 <= M)) {
                jm::joint_matrix_store(
                    sg, tm,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        Y + static_cast<size_t>(m_base) * N_sz + n_col),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, tm, c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m_base + e < M) {
                        const size_t idx = static_cast<size_t>(m_base + e) * N_sz + (n_col + lane);
                        const float val = c_base[e * 16 + lane] + bvc;
                        if (add_to_y) Y[idx] += val;
                        else          Y[idx]  = val;
                    }
                }
                sycl::group_barrier(sg);
            }
        };
        store_tile(t00, m0 +  0, n0,      bv0); store_tile(t01, m0 +  0, n0 + 16, bv1);
        store_tile(t10, m0 +  8, n0,      bv0); store_tile(t11, m0 +  8, n0 + 16, bv1);
        store_tile(t20, m0 + 16, n0,      bv0); store_tile(t21, m0 + 16, n0 + 16, bv1);
        store_tile(t30, m0 + 24, n0,      bv0); store_tile(t31, m0 + 24, n0 + 16, bv1);
    }
};

template <int NSG>
inline void launch_gemm_xebit4_xmx_nt2_impl(
    sycl::queue& q, const uint8_t* W, const sycl::half* P_rot, float* Y,
    int N, int K, int M, const float* bias, bool add_to_y
) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const float*    dr = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    const int gn = N / (NSG * 32);
    const int gm = (M + 31) / 32;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
        h.parallel_for(
            sycl::nd_range<2>({static_cast<size_t>(gn) * NSG, static_cast<size_t>(gm) * 16u}, {NSG, 16}),
            GemmXeBit4XmxNt2Kernel<NSG>{qp, up, dr, P_rot, Y, bias, N, K, M, add_to_y, c_slm});
    }));
}

inline int xebit4_xmx_mpad(int M) {
    return (M >= 64) ? (((M + 63) / 64) * 64) : (((M + 31) / 32) * 32);
}

// -----------------------------------------------------------------------------
// 4b. Wave-8D native ESIMD XMX dense XeBit4 prefill GEMM (Kimi; Card-4 proven as
//     EsimdXeBit4XmxKernel<TM=4, WG_N=4, WG_M=2, GRF=128, PREFETCH=true>):
//       0 B spill / 0 B private / 0 B scratch, slm_size 0, ~76 TFLOP/s on gdn_qkv_gate,
//       gdn_out and qsa_qkv (1.34-1.70x vs GemmXeBit4XmxNt2Kernel<8>), max_abs = 0.
//     - One ESIMD thread owns a 32x32 output tile: TM(4) x TN(2) DPAS 8x16 FP32 accumulators.
//     - MatA (P_rot FP16) = one 2D LSC send per 8x16 tile. P_rot is [Mpad, K] with rows
//       [M, Mpad) zero-filled by the FWHT, so every 2D read is inside the allocation.
//     - MatB is unpacked straight into dpas VNNI order [K/2=8][N=16][2] with the 0x6400
//       half2 trick: (q - 8) * ug is an exact integer in [-128, 112] -> the same FP16 MatB
//       as every joint_matrix XeBit4 path.
//     - Per output element: zero init, one DPAS per K=16 step in ascending K, one final
//       d_row multiply -> 0-ULP identical to the NT2 / MT4 / MT8 (k_splits=1) kernels.
//     - WG = 8 threads (TP>1 NEO IOH law: ESIMD WG <= 8), no SLM, no barriers.
// -----------------------------------------------------------------------------
template <int TM, int WG_N, int WG_M, bool PREFETCH_2X>
struct EsimdXeBit4XmxKernel {
    static_assert(TM == 4, "TM=4 keeps the accumulators at 64 of 128 GRFs (0 B spill)");
    static_assert(WG_N * WG_M <= 8, "ESIMD WG must stay <= 8 threads (TP>1 IOH rwlock law)");
    static constexpr int TN     = 2;
    static constexpr int M_TILE = TM * 8;          // 32 rows per thread
    static constexpr int N_TILE = TN * 16;         // 32 columns per thread
    static constexpr int BM_WG  = M_TILE * WG_M;   // rows per work-group
    static constexpr int BN_WG  = N_TILE * WG_N;   // columns per work-group

    const uint32_t* q_pack;   // [K/8, N]
    const uint16_t* u_pack;   // [K/64, N]
    const float* d_row;       // [N]
    const sycl::half* P_rot;  // [Mpad, K] FP16 rotated activations, rows [M, Mpad) zero
    float* Y;                 // [M, N]
    int N, K, M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;

        const int ln = static_cast<int>(it.get_local_id(0));
        const int lm = static_cast<int>(it.get_local_id(1));
        const int n0 = (static_cast<int>(it.get_group(0)) * WG_N + ln) * N_TILE;
        const int m0 = (static_cast<int>(it.get_group(1)) * WG_M + lm) * M_TILE;
        // No SLM and no barriers: a thread whose 32 rows are all padding can leave early.
        if (n0 >= N || m0 >= M) return;

        const size_t N_sz = static_cast<size_t>(N);
        // 2D LSC surface descriptors are "minus one" encoded (bytes for width/pitch, rows for height).
        const unsigned p_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h = static_cast<unsigned>(Mpad) - 1u;
        const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[TM][TN];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = 0.0f;
        }

        // 16 columns x 16 K of XeBit4 -> dpas VNNI MatB [8][16][2] (pair p = K rows 2p, 2p+1).
        auto unpack = [](es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
                         es::simd<uint16_t, 16> uw, int g)
            SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            const es::simd<hf, 16> ug =
                es::simd<hf, 16>((uw >> static_cast<uint16_t>(4 * g)) &
                                 static_cast<uint16_t>(0xFu)) + sycl::half(1.0f);
            es::simd<hf, 32> ug2;
            ug2.template select<16, 2>(0) = ug;
            ug2.template select<16, 2>(1) = ug;

            const es::simd<uint32_t, 16> w0_lo = w0 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w1_lo = w1 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;
            es::simd<hf, 256> b;
            auto emit = [&](int pair, es::simd<uint32_t, 16> bits) SYCL_ESIMD_FUNCTION {
                bits |= 0x64006400u;
                auto h2 = bits.template bit_cast_view<hf>();
                b.template select<32, 1>(pair * 32) = (h2 - sycl::half(1032.0f)) * ug2;
            };
            emit(0, (w0_lo & 0x00FFu) | ((w0_lo & 0xFF00u) << 8u));
            emit(1, ((w0_lo & 0x00FF0000u) >> 16u) | ((w0_lo & 0xFF000000u) >> 8u));
            emit(2, (w0_hi & 0x00FFu) | ((w0_hi & 0xFF00u) << 8u));
            emit(3, ((w0_hi & 0x00FF0000u) >> 16u) | ((w0_hi & 0xFF000000u) >> 8u));
            emit(4, (w1_lo & 0x00FFu) | ((w1_lo & 0xFF00u) << 8u));
            emit(5, ((w1_lo & 0x00FF0000u) >> 16u) | ((w1_lo & 0xFF000000u) >> 8u));
            emit(6, (w1_hi & 0x00FFu) | ((w1_hi & 0xFF00u) << 8u));
            emit(7, ((w1_hi & 0x00FF0000u) >> 16u) | ((w1_hi & 0xFF000000u) >> 8u));
            return b;
        };

        // One K=16 step: TM MatA 2D loads, then TM DPAS for column half 0 and TM for half 1.
        auto step = [&](es::simd<uint32_t, 16> w00, es::simd<uint32_t, 16> w01,
                        es::simd<uint32_t, 16> w10, es::simd<uint32_t, 16> w11,
                        es::simd<uint16_t, 16> uw0, es::simd<uint16_t, 16> uw1,
                        int g, int k_off) SYCL_ESIMD_FUNCTION {
            es::simd<hf, 128> a[TM];
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                a[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                    P_rot, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
            }
            es::simd<hf, 256> b = unpack(w00, w01, uw0, g);
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                acc[mi][0] = xmx::dpas<8, 8, float>(acc[mi][0], b, a[mi]);
            }
            b = unpack(w10, w11, uw1, g);
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                acc[mi][1] = xmx::dpas<8, 8, float>(acc[mi][1], b, a[mi]);
            }
        };

        for (int ur = 0; ur < K / 64; ++ur) {
            const size_t urow = static_cast<size_t>(ur) * N_sz;
            const es::simd<uint16_t, 16> uw0 = es::block_load<uint16_t, 16>(u_pack + urow + n0);
            const es::simd<uint16_t, 16> uw1 = es::block_load<uint16_t, 16>(u_pack + urow + n0 + 16);
            const int r_ur = ur * 8;
            if constexpr (!PREFETCH_2X) {
                #pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const int r0 = r_ur + g * 2;
                    const size_t q0 = static_cast<size_t>(r0) * N_sz + n0;
                    const size_t q1 = static_cast<size_t>(r0 + 1) * N_sz + n0;
                    step(es::block_load<uint32_t, 16>(q_pack + q0),
                         es::block_load<uint32_t, 16>(q_pack + q1),
                         es::block_load<uint32_t, 16>(q_pack + q0 + 16),
                         es::block_load<uint32_t, 16>(q_pack + q1 + 16),
                         uw0, uw1, g, r0 * 8);
                }
            } else {
                // Prefetch two complete K=16 steps of packed W; MatA stays scoped to one
                // step so register pressure stays inside 128 GRFs.
                #pragma unroll 1
                for (int g = 0; g < 4; g += 2) {
                    const int ra = r_ur + g * 2;
                    const int rb = ra + 2;
                    const size_t qa0 = static_cast<size_t>(ra) * N_sz + n0;
                    const size_t qa1 = static_cast<size_t>(ra + 1) * N_sz + n0;
                    const size_t qb0 = static_cast<size_t>(rb) * N_sz + n0;
                    const size_t qb1 = static_cast<size_t>(rb + 1) * N_sz + n0;
                    const auto wa00 = es::block_load<uint32_t, 16>(q_pack + qa0);
                    const auto wa01 = es::block_load<uint32_t, 16>(q_pack + qa1);
                    const auto wa10 = es::block_load<uint32_t, 16>(q_pack + qa0 + 16);
                    const auto wa11 = es::block_load<uint32_t, 16>(q_pack + qa1 + 16);
                    const auto wb00 = es::block_load<uint32_t, 16>(q_pack + qb0);
                    const auto wb01 = es::block_load<uint32_t, 16>(q_pack + qb1);
                    const auto wb10 = es::block_load<uint32_t, 16>(q_pack + qb0 + 16);
                    const auto wb11 = es::block_load<uint32_t, 16>(q_pack + qb1 + 16);
                    step(wa00, wa01, wa10, wa11, uw0, uw1, g, ra * 8);
                    step(wb00, wb01, wb10, wb11, uw0, uw1, g + 1, rb * 8);
                }
            }
        }

        const es::simd<float, 16> dr0 = es::block_load<float, 16>(d_row + n0);
        const es::simd<float, 16> dr1 = es::block_load<float, 16>(d_row + n0 + 16);
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[mi][0].template select<16, 1>(r * 16) *= dr0;
                acc[mi][1].template select<16, 1>(r * 16) *= dr1;
            }
            const int mt = m0 + mi * 8;
            if (mt + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0,      mt, acc[mi][0]);
                esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0 + 16, mt, acc[mi][1]);
            } else {
                // M tail: only rows < M are written; padded rows are dropped.
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int m_row = mt + r;
                    if (m_row < M) {
                        float* yrow = Y + static_cast<size_t>(m_row) * N_sz + n0;
                        const es::simd<float, 16> v0 = acc[mi][0].template select<16, 1>(r * 16);
                        const es::simd<float, 16> v1 = acc[mi][1].template select<16, 1>(r * 16);
                        es::block_store<float, 16>(yrow, v0);
                        es::block_store<float, 16>(yrow + 16, v1);
                    }
                }
            }
        }
    }
};

// Wave-8J cooperative ESIMD XMX: 128x64 per WG, eight threads, and four-times
// less packed-W traffic / unpack work per thread than the incumbent. Each thread
// loads four packed rows for one 16-column tile and produces two adjacent K=16
// tiles. SLM then shares every tile across the four M rows in the WG.
// DOUBLE_BUFFER selects 16 KiB SLM + one barrier per K=64; otherwise 8 KiB +
// two barriers. No thread returns before a barrier, including ragged-M tiles.
template <bool DOUBLE_BUFFER>
struct EsimdXeBit4XmxV2Kernel {
    static constexpr int TM = 4;
    static constexpr int TN = 2;
    static constexpr int WG_N = 2;
    static constexpr int WG_M = 4;
    static constexpr int BM_WG = TM * 8 * WG_M;   // 128
    static constexpr int BN_WG = TN * 16 * WG_N;  // 64
    static constexpr uint32_t BUF_BYTES = 4 * WG_N * TN * 256 * sizeof(sycl::half);
    static constexpr uint32_t SLM_BYTES = DOUBLE_BUFFER ? 2 * BUF_BYTES : BUF_BYTES;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const sycl::half* P_rot;
    float* Y;
    int N, K, M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;

        es::slm_init<SLM_BYTES>();
        const int ln = static_cast<int>(it.get_local_id(0));
        const int lm = static_cast<int>(it.get_local_id(1));
        const int gn = static_cast<int>(it.get_group(0));
        const int n0 = (gn * WG_N + ln) * (TN * 16);
        const int m0 = (static_cast<int>(it.get_group(1)) * WG_M + lm) * (TM * 8);
        const size_t N_sz = static_cast<size_t>(N);
        const unsigned q_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned q_surf_h = static_cast<unsigned>(K / 8) - 1u;
        const unsigned p_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h = static_cast<unsigned>(Mpad) - 1u;
        const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[TM][TN];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = 0.0f;
        }

        // (1024 + q) * ug - 1032 * ug == (q - 8) * ug. The final integer is
        // in [-128,112], so explicit FP16 FMA is bit-identical to the incumbent.
        auto unpack = [](es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
                         es::simd<uint16_t, 16> uw, int g)
            SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            const es::simd<hf, 16> ug =
                es::simd<hf, 16>((uw >> static_cast<uint16_t>(4 * g)) &
                                 static_cast<uint16_t>(0xFu)) + hf(1.0f);
            es::simd<hf, 32> ug2;
            ug2.template select<16, 2>(0) = ug;
            ug2.template select<16, 2>(1) = ug;
            const es::simd<hf, 32> bias = ug2 * hf(-1032.0f);
            const es::simd<uint32_t, 16> w0_lo = w0 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w1_lo = w1 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;
            es::simd<hf, 256> b;
            auto emit = [&](int pair, es::simd<uint32_t, 16> bits) SYCL_ESIMD_FUNCTION {
                bits |= 0x64006400u;
                const es::simd<hf, 32> h2 = bits.template bit_cast_view<hf>();
                b.template select<32, 1>(pair * 32) = esx::fma(h2, ug2, bias);
            };
            emit(0, (w0_lo & 0x00FFu) | ((w0_lo & 0xFF00u) << 8u));
            emit(1, ((w0_lo & 0x00FF0000u) >> 16u) | ((w0_lo & 0xFF000000u) >> 8u));
            emit(2, (w0_hi & 0x00FFu) | ((w0_hi & 0xFF00u) << 8u));
            emit(3, ((w0_hi & 0x00FF0000u) >> 16u) | ((w0_hi & 0xFF000000u) >> 8u));
            emit(4, (w1_lo & 0x00FFu) | ((w1_lo & 0xFF00u) << 8u));
            emit(5, ((w1_lo & 0x00FF0000u) >> 16u) | ((w1_lo & 0xFF000000u) >> 8u));
            emit(6, (w1_hi & 0x00FFu) | ((w1_hi & 0xFF00u) << 8u));
            emit(7, ((w1_hi & 0x00FF0000u) >> 16u) | ((w1_hi & 0xFF000000u) >> 8u));
            return b;
        };
        auto store_b = [](uint32_t off, es::simd<hf, 256> b) SYCL_ESIMD_FUNCTION {
            es::slm_block_store<hf, 128>(off, b.template select<128, 1>(0));
            es::slm_block_store<hf, 128>(off + 256u, b.template select<128, 1>(128));
        };
        auto load_b = [](uint32_t off) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            es::simd<hf, 256> b;
            b.template select<128, 1>(0) = es::slm_block_load<hf, 128>(off);
            b.template select<128, 1>(128) = es::slm_block_load<hf, 128>(off + 256u);
            return b;
        };

        for (int ur = 0; ur < K / 64; ++ur) {
            const uint32_t buf = DOUBLE_BUFFER ? static_cast<uint32_t>(ur & 1) * BUF_BYTES : 0u;
            const int tid = lm * WG_N + ln;
            const int nt = tid & 3;
            const int g0 = (tid >> 2) * 2;
            const int pn = gn * BN_WG + nt * 16;
            const int pr = ur * 8 + (tid >> 2) * 4;
            const auto uw = es::block_load<uint16_t, 16>(
                u_pack + static_cast<size_t>(ur) * N_sz + pn);
            auto w = esx::lsc_load_2d<uint32_t, 16, 4, 1, false, false>(
                q_pack, q_surf_w, q_surf_h, q_surf_w, pn, pr);
            const uint32_t dst = buf + static_cast<uint32_t>(g0 * 4 + nt) * 512u;
            store_b(dst, unpack(w.template select<16, 1>(0),
                                w.template select<16, 1>(16), uw, g0));
            store_b(dst + 4u * 512u, unpack(w.template select<16, 1>(32),
                                            w.template select<16, 1>(48), uw, g0 + 1));
            es::barrier();

            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                // All threads remain in the K loop. A reads stay inside Mpad:
                // m0 is 32-row aligned and every active m0 < M has m0+32 <= Mpad.
                if (m0 < M) {
                    const int k_off = (ur * 8 + g * 2) * 8;
                    es::simd<hf, 128> a[TM];
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        a[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                            P_rot, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                    }
                    const uint32_t src = buf + static_cast<uint32_t>((g * WG_N + ln) * TN) * 512u;
                    es::simd<hf, 256> b = load_b(src);
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        acc[mi][0] = xmx::dpas<8, 8, float>(acc[mi][0], b, a[mi]);
                    }
                    b = load_b(src + 512u);
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        acc[mi][1] = xmx::dpas<8, 8, float>(acc[mi][1], b, a[mi]);
                    }
                }
            }
            if constexpr (!DOUBLE_BUFFER) es::barrier();
        }

        if (m0 < M) {
            const auto dr0 = es::block_load<float, 16>(d_row + n0);
            const auto dr1 = es::block_load<float, 16>(d_row + n0 + 16);
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[mi][0].template select<16, 1>(r * 16) *= dr0;
                    acc[mi][1].template select<16, 1>(r * 16) *= dr1;
                }
                const int mt = m0 + mi * 8;
                if (mt + 8 <= M) {
                    esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0, mt, acc[mi][0]);
                    esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0 + 16, mt, acc[mi][1]);
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int m_row = mt + r;
                        if (m_row < M) {
                            float* yrow = Y + static_cast<size_t>(m_row) * N_sz + n0;
                            es::block_store<float, 16>(yrow, acc[mi][0].template select<16, 1>(r * 16));
                            es::block_store<float, 16>(yrow + 16, acc[mi][1].template select<16, 1>(r * 16));
                        }
                    }
                }
            }
        }
    }
};

// Wave-8K exact-weight s8 x s8 -> s32 XMX. Per-row symmetric activation quantization is the
// only approximation: B = (q - 8) * (u + 1) remains an exact signed byte in [-128,112].
// One K=32 DPAS replaces two FP16 K=16 DPAS instructions, and the K=64 SLM B footprint halves.
struct XeBit4RotInt8QuantKernel {
    static constexpr int BLOCK = 128;
    const sycl::half* P_rot;
    int8_t* A_q8;
    float* a_scale;
    int Mpad, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int m = static_cast<int>(it.get_global_id(0));
        if (m >= Mpad) return;
        const size_t off = static_cast<size_t>(m) * static_cast<size_t>(K);
        float amax = 0.0f;
        for (int k = 0; k < K; k += BLOCK) {
            const auto h = es::block_load<sycl::half, BLOCK>(P_rot + off + k);
            const es::simd<float, BLOCK> x(h);
            amax = std::max(amax, es::hmax<float>(es::abs(x)));
        }
        const float scale = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        a_scale[m] = scale;
        for (int k = 0; k < K; k += BLOCK) {
            const auto h = es::block_load<sycl::half, BLOCK>(P_rot + off + k);
            const es::simd<float, BLOCK> x(h);
            auto qf = es::rnde<float>(x * inv);
            qf = es::min(es::max(qf, -127.0f), 127.0f);
            const es::simd<int8_t, BLOCK> q(qf);
            es::block_store<int8_t, BLOCK>(A_q8 + off + k, q);
        }
    }
};

inline sycl::event launch_xebit4_quantize_rot_int8(
    sycl::queue& q, const sycl::half* P_rot, int8_t* A_q8, float* a_scale, int Mpad, int K
) {
    constexpr int WG = 8;
    const int glob = ((Mpad + WG - 1) / WG) * WG;
    return prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
        XeBit4RotInt8QuantKernel{P_rot, A_q8, a_scale, Mpad, K}));
}

template <bool DOUBLE_BUFFER, bool RAW_INT32 = false>
struct EsimdXeBit4Int8XmxKernel {
    static constexpr int TM = 4;
    static constexpr int TN = 2;
    static constexpr int WG_N = 2;
    static constexpr int WG_M = 4;
    static_assert(WG_N * WG_M <= 8, "ESIMD WG must stay <= 8 threads");
    static constexpr int BM_WG = TM * 8 * WG_M;
    static constexpr int BN_WG = TN * 16 * WG_N;
    static constexpr uint32_t TILE_BYTES = 32 * 16;
    static constexpr uint32_t BUF_BYTES = 2 * WG_N * TN * TILE_BYTES;
    static constexpr uint32_t SLM_BYTES = DOUBLE_BUFFER ? 2 * BUF_BYTES : BUF_BYTES;
    using Out = std::conditional_t<RAW_INT32, int32_t, float>;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const int8_t* A_q8;
    const float* a_scale;
    Out* Y;
    int N, K, M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        es::slm_init<SLM_BYTES>();
        const int ln = static_cast<int>(it.get_local_id(0));
        const int lm = static_cast<int>(it.get_local_id(1));
        const int gn = static_cast<int>(it.get_group(0));
        const int n0 = (gn * WG_N + ln) * (TN * 16);
        const int m0 = (static_cast<int>(it.get_group(1)) * WG_M + lm) * (TM * 8);
        const size_t N_sz = static_cast<size_t>(N);
        const unsigned q_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned q_surf_h = static_cast<unsigned>(K / 8) - 1u;
        const unsigned a_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned a_surf_h = static_cast<unsigned>(Mpad) - 1u;
        const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<int32_t, 128> acc[TM][TN];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = 0;
        }

        // q_pack nibble order is logical K [0,4,1,5,2,6,3,7]. Four packed rows plus
        // two u groups emit [K/4=8][N=16][4] signed-byte VNNI without FP16 math.
        auto unpack = [](es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
                         es::simd<uint32_t, 16> w2, es::simd<uint32_t, 16> w3,
                         es::simd<uint16_t, 16> uw, int g)
            SYCL_ESIMD_FUNCTION -> es::simd<int8_t, 512> {
            es::simd<int8_t, 512> b;
            auto emit = [&](int chunk, es::simd<uint32_t, 16> bits, int ug_idx)
                SYCL_ESIMD_FUNCTION {
                const es::simd<int16_t, 16> ug =
                    es::simd<int16_t, 16>((uw >> static_cast<uint16_t>(4 * ug_idx)) &
                                          static_cast<uint16_t>(0xFu)) + int16_t(1);
                es::simd<int16_t, 64> ug4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) ug4.template select<16, 4>(j) = ug;
                const auto bytes = bits.template bit_cast_view<uint8_t>().read();
                const es::simd<int16_t, 64> qs = es::simd<int16_t, 64>(bytes) - int16_t(8);
                const es::simd<int16_t, 64> prod = qs * ug4;
                const es::simd<int8_t, 64> p8(prod);
                b.template select<64, 1>(chunk * 64) = p8;
            };
            const es::simd<uint32_t, 16> w0_lo = w0 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w1_lo = w1 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w2_lo = w2 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w2_hi = (w2 >> 4u) & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w3_lo = w3 & 0x0F0F0F0Fu;
            const es::simd<uint32_t, 16> w3_hi = (w3 >> 4u) & 0x0F0F0F0Fu;
            emit(0, w0_lo, g);
            emit(1, w0_hi, g);
            emit(2, w1_lo, g);
            emit(3, w1_hi, g);
            emit(4, w2_lo, g + 1);
            emit(5, w2_hi, g + 1);
            emit(6, w3_lo, g + 1);
            emit(7, w3_hi, g + 1);
            return b;
        };
        auto store_b = [](uint32_t off, es::simd<int8_t, 512> b) SYCL_ESIMD_FUNCTION {
            es::slm_block_store<int8_t, 256>(off, b.template select<256, 1>(0));
            es::slm_block_store<int8_t, 256>(off + 256u, b.template select<256, 1>(256));
        };
        auto load_b = [](uint32_t off) SYCL_ESIMD_FUNCTION -> es::simd<int8_t, 512> {
            es::simd<int8_t, 512> b;
            b.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(off);
            b.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(off + 256u);
            return b;
        };

        for (int ur = 0; ur < K / 64; ++ur) {
            const uint32_t buf = DOUBLE_BUFFER ? static_cast<uint32_t>(ur & 1) * BUF_BYTES : 0u;
            const int tid = lm * WG_N + ln;
            const int nt = tid & 3;
            const int g0 = (tid >> 2) * 2;
            const int pn = gn * BN_WG + nt * 16;
            const int pr = ur * 8 + (tid >> 2) * 4;
            const auto uw = es::block_load<uint16_t, 16>(u_pack + static_cast<size_t>(ur) * N_sz + pn);
            auto w = esx::lsc_load_2d<uint32_t, 16, 4, 1, false, false>(
                q_pack, q_surf_w, q_surf_h, q_surf_w, pn, pr);
            const uint32_t dst = buf + static_cast<uint32_t>((g0 / 2) * 4 + nt) * TILE_BYTES;
            store_b(dst, unpack(w.template select<16, 1>(0), w.template select<16, 1>(16),
                                w.template select<16, 1>(32), w.template select<16, 1>(48), uw, g0));
            es::barrier();

            #pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                if (m0 < M) {
                    es::simd<int8_t, 256> a[TM];
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        auto av = esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(
                            reinterpret_cast<const uint32_t*>(A_q8), a_surf_w, a_surf_h,
                            a_surf_w, ur * 16 + g * 8, m0 + mi * 8);
                        a[mi] = av.template bit_cast_view<int8_t>().read();
                    }
                    const uint32_t src = buf + static_cast<uint32_t>((g * WG_N + ln) * TN) * TILE_BYTES;
                    es::simd<int8_t, 512> b = load_b(src);
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi)
                        acc[mi][0] = xmx::dpas<8, 8, int32_t>(acc[mi][0], b, a[mi]);
                    b = load_b(src + TILE_BYTES);
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi)
                        acc[mi][1] = xmx::dpas<8, 8, int32_t>(acc[mi][1], b, a[mi]);
                }
            }
            if constexpr (!DOUBLE_BUFFER) es::barrier();
        }

        if (m0 < M) {
            const auto dr0 = es::block_load<float, 16>(d_row + n0);
            const auto dr1 = es::block_load<float, 16>(d_row + n0 + 16);
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                const int mt = m0 + mi * 8;
                es::simd<float, 128> out0, out1;
                if constexpr (!RAW_INT32) {
                    const auto as = es::block_load<float, 8>(a_scale + mt);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        out0.template select<16, 1>(r * 16) =
                            es::simd<float, 16>(acc[mi][0].template select<16, 1>(r * 16).read()) *
                            (as[r] * dr0);
                        out1.template select<16, 1>(r * 16) =
                            es::simd<float, 16>(acc[mi][1].template select<16, 1>(r * 16).read()) *
                            (as[r] * dr1);
                    }
                }
                if (mt + 8 <= M) {
                    if constexpr (RAW_INT32) {
                        esx::lsc_store_2d<int32_t, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0, mt, acc[mi][0]);
                        esx::lsc_store_2d<int32_t, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0 + 16, mt, acc[mi][1]);
                    } else {
                        esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0, mt, out0);
                        esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0 + 16, mt, out1);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int m_row = mt + r;
                        if (m_row < M) {
                            Out* yrow = Y + static_cast<size_t>(m_row) * N_sz + n0;
                            if constexpr (RAW_INT32) {
                                es::block_store<int32_t, 16>(yrow, acc[mi][0].template select<16, 1>(r * 16));
                                es::block_store<int32_t, 16>(yrow + 16, acc[mi][1].template select<16, 1>(r * 16));
                            } else {
                                es::block_store<float, 16>(yrow, out0.template select<16, 1>(r * 16));
                                es::block_store<float, 16>(yrow + 16, out1.template select<16, 1>(r * 16));
                            }
                        }
                    }
                }
            }
        }
    }
};

template <bool DOUBLE_BUFFER, bool RAW_INT32 = false, typename Out>
inline sycl::event launch_xebit4_int8_xmx_impl(
    sycl::queue& q, const uint32_t* qp, const uint16_t* up, const float* dr,
    const int8_t* A_q8, const float* a_scale, Out* Y, int N, int K, int M, int Mpad
) {
    using Kern = EsimdXeBit4Int8XmxKernel<DOUBLE_BUFFER, RAW_INT32>;
    const int gn = N / Kern::BN_WG;
    const int gm = (M + Kern::BM_WG - 1) / Kern::BM_WG;
    return q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(gn * Kern::WG_N),
                                             static_cast<size_t>(gm * Kern::WG_M)},
                                            {Kern::WG_N, Kern::WG_M}),
                          Kern{qp, up, dr, A_q8, a_scale, Y, N, K, M, Mpad});
}

inline bool try_launch_xebit4_int8_xmx(
    sycl::queue& q, const uint8_t* W, const sycl::half* P_rot, float* Y,
    int N, int K, int M, int Mpad, const float* bias, bool add_to_y
) {
    static const bool use_esimd_xmx = env_flag("B70_XEBIT4_ESIMD_XMX", true);
    if (!use_esimd_xmx || !xebit4_int8_prefill_enabled()) return false;
    if (bias != nullptr || add_to_y) return false;
    using Kern = EsimdXeBit4Int8XmxKernel<false>;
    constexpr long long SURF_MAX = 1LL << 24;
    if (M < 64 || N < Kern::BN_WG || (N % Kern::BN_WG) != 0 || K < 128 || K > 65536 || (K % 128) != 0) return false;
    const int gn = N / Kern::BN_WG;
    const int gm = (M + Kern::BM_WG - 1) / Kern::BM_WG;
    if (Mpad < gm * Kern::BM_WG || static_cast<long long>(gn) * gm < 32) return false;
    if (K > SURF_MAX || 4LL * N > SURF_MAX || static_cast<long long>(Mpad) > SURF_MAX) return false;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const float* dr = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    auto off64 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) != 0u; };
    if (off64(qp) || off64(up) || off64(dr) || off64(P_rot) || off64(Y)) return false;

    auto& pool = xebit4_scratch_pool();
    auto* entry = pool.fast_entry(q);
    const uint64_t gen = entry->rot_f16_gen.load(std::memory_order_acquire);
    const bool cached = entry->q8_rot_gen.load(std::memory_order_acquire) == gen &&
                        entry->q8_src_ptr.load(std::memory_order_relaxed) == P_rot &&
                        entry->q8_mpad.load(std::memory_order_relaxed) == Mpad &&
                        entry->q8_k.load(std::memory_order_relaxed) == K;
    int8_t* A_q8 = pool.acquire_rot_q8(q, static_cast<size_t>(Mpad) * K);
    float* a_scale = pool.acquire_rot_q8_scale(q, Mpad);
    if (off64(A_q8)) return false;
    if (!cached) {
        launch_xebit4_quantize_rot_int8(q, P_rot, A_q8, a_scale, Mpad, K);
        entry->q8_src_ptr.store(P_rot, std::memory_order_relaxed);
        entry->q8_mpad.store(Mpad, std::memory_order_relaxed);
        entry->q8_k.store(K, std::memory_order_relaxed);
        entry->q8_rot_gen.store(gen, std::memory_order_release);
    }
    // Card-4: double buffering wins every requested shape in the final nine-shape sweep.
    prof_emit(launch_xebit4_int8_xmx_impl<true>(q, qp, up, dr, A_q8, a_scale, Y, N, K, M, Mpad));
    return true;
}

// Wave-8J V2 runs when its predecessor's preconditions hold. V2=0 selects the
// unchanged incumbent. A disabled ESIMD master switch or a shape unfit for both
// continues to the existing joint_matrix fallbacks (all bit-identical).
// B70_XEBIT4_ESIMD_XMX=0 and B70_XEBIT4_ESIMD_XMX_V2=0 enable A/B runs.
inline bool try_launch_xebit4_esimd_xmx(
    sycl::queue& q, const uint8_t* W, const sycl::half* P_rot, float* Y,
    int N, int K, int M, int Mpad, const float* bias, bool add_to_y
) {
    static const bool use_esimd_xmx = env_flag("B70_XEBIT4_ESIMD_XMX", true);
    static const bool use_v2 = env_flag("B70_XEBIT4_ESIMD_XMX_V2", true);
    constexpr int WG_N  = 4;
    constexpr int WG_M  = 2;
    using Kern = EsimdXeBit4XmxKernel<4, WG_N, WG_M, true>;
    constexpr int BM_WG = Kern::BM_WG;   // 64
    constexpr int BN_WG = Kern::BN_WG;   // 128
    constexpr long long SURF_MAX = 1LL << 24;  // Xe2 2D LSC limit: width/pitch bytes and height rows

    if (!use_esimd_xmx) return false;
    // Plain-store epilogue only: bias / accumulate go through the joint_matrix kernels.
    if (bias != nullptr || add_to_y) return false;
    if (M < BM_WG || N < BN_WG || (N % BN_WG) != 0 || K < 64 || (K % 64) != 0) return false;

    const int gn = N / BN_WG;
    const int gm = (M + BM_WG - 1) / BM_WG;
    // Every MatA 2D read (rows up to gm * 64 - 1) must be inside the zero-padded P_rot.
    if (Mpad < gm * BM_WG) return false;
    // Too few WGs to fill the 32 Xe-cores (e.g. M=64..128 with N=256..512): keep the old paths.
    if (static_cast<long long>(gn) * static_cast<long long>(gm) < 32) return false;
    // P_rot surface: width = pitch = K*2 bytes (K % 64 == 0 -> 128 B multiple), height = Mpad rows.
    // Y surface: width = pitch = N*4 bytes (N % 128 == 0 -> 512 B multiple), height = M rows.
    if (2LL * K > SURF_MAX || 4LL * N > SURF_MAX || static_cast<long long>(Mpad) > SURF_MAX) return false;

    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const float*    dr = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    // 2D LSC surface bases must be 64 B aligned; keep the W streams 64 B aligned as well.
    auto off64 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) != 0u; };
    if (off64(qp) || off64(up) || off64(dr) || off64(P_rot) || off64(Y)) return false;

    if (use_v2) {
        using V2 = EsimdXeBit4XmxV2Kernel<false>;
        const int v2_gn = N / V2::BN_WG;
        const int v2_gm = (M + V2::BM_WG - 1) / V2::BM_WG;
        const sycl::range<2> global(static_cast<size_t>(v2_gn * V2::WG_N),
                                    static_cast<size_t>(v2_gm * V2::WG_M));
        const sycl::range<2> local(V2::WG_N, V2::WG_M);
        // Card-4 tuning: double buffers win short-M (except the TP2 mid-grid)
        // and long-K/large-M cases; single buffering wins the remaining shapes.
        const bool double_buffer = (K >= 4096 && M >= 1024) ||
                                   (K == 2048 && M <= 512 && N != 6144);
        if (double_buffer) {
            prof_emit(q.parallel_for(sycl::nd_range<2>(global, local),
                EsimdXeBit4XmxV2Kernel<true>{qp, up, dr, P_rot, Y, N, K, M, Mpad}));
        } else {
            prof_emit(q.parallel_for(sycl::nd_range<2>(global, local),
                EsimdXeBit4XmxV2Kernel<false>{qp, up, dr, P_rot, Y, N, K, M, Mpad}));
        }
        return true;
    }

    prof_emit(q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * WG_N, static_cast<size_t>(gm) * WG_M),
                          sycl::range<2>(WG_N, WG_M)),
        Kern{qp, up, dr, P_rot, Y, N, K, M, Mpad}));
    return true;
}

// Wave-16D: double-buffered SLM shares unpacked weights across four M tiles.
// With one K split, each output follows the incumbent ascending-K DPAS order.
namespace xebit4_coop {
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

ESIMD_INLINE es::simd<hf, 256> unpack_xebit4_b_fma(
    es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
    es::simd<uint16_t, 16> uw, int g
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 16> ug =
        es::simd<hf, 16>((uw >> static_cast<uint16_t>(4 * g)) &
                         static_cast<uint16_t>(0xFu)) + hf(1.0f);
    es::simd<hf, 32> ug2;
    ug2.template select<16, 2>(0) = ug;
    ug2.template select<16, 2>(1) = ug;
    const es::simd<hf, 32> bias = ug2 * hf(-1032.0f);
    const es::simd<uint32_t, 16> w0_lo = w0 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_lo = w1 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;
    es::simd<hf, 256> b;
    auto emit = [&](int pair, es::simd<uint32_t, 16> bits) SYCL_ESIMD_FUNCTION {
        bits |= 0x64006400u;
        const es::simd<hf, 32> h2 = bits.template bit_cast_view<hf>();
        b.template select<32, 1>(pair * 32) = esx::fma(h2, ug2, bias);
    };
    emit(0, (w0_lo & 0x00FFu) | ((w0_lo & 0xFF00u) << 8u));
    emit(1, ((w0_lo & 0x00FF0000u) >> 16u) | ((w0_lo & 0xFF000000u) >> 8u));
    emit(2, (w0_hi & 0x00FFu) | ((w0_hi & 0xFF00u) << 8u));
    emit(3, ((w0_hi & 0x00FF0000u) >> 16u) | ((w0_hi & 0xFF000000u) >> 8u));
    emit(4, (w1_lo & 0x00FFu) | ((w1_lo & 0xFF00u) << 8u));
    emit(5, ((w1_lo & 0x00FF0000u) >> 16u) | ((w1_lo & 0xFF000000u) >> 8u));
    emit(6, (w1_hi & 0x00FFu) | ((w1_hi & 0xFF00u) << 8u));
    emit(7, ((w1_hi & 0x00FF0000u) >> 16u) | ((w1_hi & 0xFF000000u) >> 8u));
    return b;
}

template <int TM, int TN>
ESIMD_INLINE void store_xmx_tiles(
    es::simd<float, 128> acc[TM][TN],
    const float* d_row, float* Y_out,
    int n0, int m0, int N, int M, bool apply_d_row
) SYCL_ESIMD_FUNCTION {
    const size_t N_sz = static_cast<size_t>(N);
    const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
    const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;
    es::simd<float, 16> dr[TN];
    if (apply_d_row) {
        #pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            dr[ni] = es::block_load<float, 16>(d_row + n0 + ni * 16);
        }
    }
    #pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
        const int mt = m0 + mi * 8;
        if (mt >= M) break;
        if (apply_d_row) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[mi][ni].template select<16, 1>(r * 16) *= dr[ni];
                }
            }
        }
        if (mt + 8 <= M) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                esx::lsc_store_2d<float, 16, 8>(Y_out, y_surf_w, y_surf_h, y_surf_w, n0 + ni * 16, mt, acc[mi][ni]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m_row = mt + r;
                if (m_row < M) {
                    float* yrow = Y_out + static_cast<size_t>(m_row) * N_sz + n0;
                    #pragma unroll
                    for (int ni = 0; ni < TN; ++ni) {
                        es::block_store<float, 16>(yrow + ni * 16, acc[mi][ni].template select<16, 1>(r * 16));
                    }
                }
            }
        }
    }
}

template <int TM, int TN, bool DOUBLE_BUFFER, bool KSPLIT_ON>
struct EsimdXeBit4XmxCoopKernel {
    static_assert(TM >= 1 && TM <= 4, "TM in 1..4 keeps <= 128 GRFs");
    static_assert(TN == 1 || TN == 2, "TN must be 1 or 2");
    static constexpr int WG_N = 2;
    static constexpr int WG_M = 4;
    static_assert(WG_N * WG_M <= 8, "ESIMD WG must stay <= 8 threads");
    static constexpr int M_TILE = TM * 8;
    static constexpr int N_TILE = TN * 16;
    static constexpr int BM_WG  = M_TILE * WG_M;
    static constexpr int BN_WG  = N_TILE * WG_N;
    static constexpr uint32_t BUF_BYTES = 4u * WG_N * TN * 512u;
    static constexpr uint32_t SLM_BYTES = DOUBLE_BUFFER ? (2u * BUF_BYTES) : BUF_BYTES;

    const uint32_t* q_pack;
    const uint16_t* u_pack;
    const float* d_row;
    const sycl::half* P_rot;
    float* Y;
    int N, K, M, Mpad, k_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_BYTES>();
        const int ln = static_cast<int>(it.get_local_id(0));
        const int lm = static_cast<int>(it.get_local_id(1));
        const int g0 = static_cast<int>(it.get_group(0));
        const int gn = KSPLIT_ON ? (g0 / k_splits) : g0;
        const int ks = KSPLIT_ON ? (g0 % k_splits) : 0;
        const int n0 = (gn * WG_N + ln) * N_TILE;
        const int m0 = (static_cast<int>(it.get_group(1)) * WG_M + lm) * M_TILE;

        const size_t N_sz = static_cast<size_t>(N);
        const unsigned q_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned q_surf_h = static_cast<unsigned>(K / 8) - 1u;
        const unsigned p_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h = static_cast<unsigned>(Mpad) - 1u;

        const int ur_tot   = K / 64;
        const int ur_chunk = KSPLIT_ON ? (ur_tot / k_splits) : ur_tot;
        const int ur_begin = KSPLIT_ON ? (ks * ur_chunk) : 0;
        const int ur_end   = KSPLIT_ON ? (ur_begin + ur_chunk) : ur_tot;
        float* Y_out = KSPLIT_ON ? (Y + static_cast<size_t>(ks) * static_cast<size_t>(M) * N_sz) : Y;

        es::simd<float, 128> acc[TM][TN];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = 0.0f;
        }

        auto store_b = [](uint32_t off, es::simd<hf, 256> b) SYCL_ESIMD_FUNCTION {
            es::slm_block_store<hf, 128>(off, b.template select<128, 1>(0));
            es::slm_block_store<hf, 128>(off + 256u, b.template select<128, 1>(128));
        };
        auto load_b = [](uint32_t off) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            es::simd<hf, 256> b;
            b.template select<128, 1>(0) = es::slm_block_load<hf, 128>(off);
            b.template select<128, 1>(128) = es::slm_block_load<hf, 128>(off + 256u);
            return b;
        };

        const int tid = lm * WG_N + ln;
        for (int ur = ur_begin; ur < ur_end; ++ur) {
            const uint32_t buf = DOUBLE_BUFFER ? static_cast<uint32_t>((ur - ur_begin) & 1) * BUF_BYTES : 0u;
            if constexpr (TN == 2) {
                const int nt = tid & 3;
                const int g_base = (tid >> 2) * 2;
                const int pn = gn * BN_WG + nt * 16;
                const int pr = ur * 8 + (tid >> 2) * 4;
                const auto uw = es::block_load<uint16_t, 16>(u_pack + static_cast<size_t>(ur) * N_sz + pn);
                auto w = esx::lsc_load_2d<uint32_t, 16, 4, 1, false, false>(
                    q_pack, q_surf_w, q_surf_h, q_surf_w, pn, pr);
                const uint32_t dst = buf + static_cast<uint32_t>(g_base * 4 + nt) * 512u;
                store_b(dst, unpack_xebit4_b_fma(w.template select<16, 1>(0), w.template select<16, 1>(16), uw, g_base));
                store_b(dst + 4u * 512u, unpack_xebit4_b_fma(w.template select<16, 1>(32), w.template select<16, 1>(48), uw, g_base + 1));
            } else {
                const int nt = tid & 1;
                const int g_val = tid >> 1;
                const int pn = gn * BN_WG + nt * 16;
                const int pr = ur * 8 + g_val * 2;
                const auto uw = es::block_load<uint16_t, 16>(u_pack + static_cast<size_t>(ur) * N_sz + pn);
                auto w = esx::lsc_load_2d<uint32_t, 16, 2, 1, false, false>(
                    q_pack, q_surf_w, q_surf_h, q_surf_w, pn, pr);
                const uint32_t dst = buf + static_cast<uint32_t>(g_val * 2 + nt) * 512u;
                store_b(dst, unpack_xebit4_b_fma(w.template select<16, 1>(0), w.template select<16, 1>(16), uw, g_val));
            }
            es::barrier();

            if (m0 < M) {
                #pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const int k_off = (ur * 8 + g * 2) * 8;
                    es::simd<hf, 128> a[TM];
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        if (m0 + mi * 8 < M) {
                            a[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                                P_rot, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                        }
                    }
                    const uint32_t src = buf + static_cast<uint32_t>((g * WG_N + ln) * TN) * 512u;
                    es::simd<hf, 256> b = load_b(src);
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        if (m0 + mi * 8 < M) {
                            acc[mi][0] = xmx::dpas<8, 8, float>(acc[mi][0], b, a[mi]);
                        }
                    }
                    if constexpr (TN == 2) {
                        b = load_b(src + 512u);
                        #pragma unroll
                        for (int mi = 0; mi < TM; ++mi) {
                            if (m0 + mi * 8 < M) {
                                acc[mi][1] = xmx::dpas<8, 8, float>(acc[mi][1], b, a[mi]);
                            }
                        }
                    }
                }
            }
            if constexpr (!DOUBLE_BUFFER) es::barrier();
        }

        if (m0 < M) {
            store_xmx_tiles<TM, TN>(acc, d_row, Y_out, n0, m0, N, M, !KSPLIT_ON);
        }
    }
};

template <int KS, bool APPLY_DROW>
struct EsimdKsplitReduceScaleKernel {
    const float* Y_part;
    const float* d_row;
    float* Y;
    int M, N;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int V = 64;
        const int n0 = static_cast<int>(it.get_global_id(0)) * V;
        const int m  = static_cast<int>(it.get_global_id(1));
        if (n0 >= N || m >= M) return;

        const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(N);
        const size_t off   = static_cast<size_t>(m) * static_cast<size_t>(N) + n0;

        es::simd<float, V> sum = es::block_load<float, V>(Y_part + off);
        #pragma unroll
        for (int k = 1; k < KS; ++k) {
            sum += es::block_load<float, V>(Y_part + static_cast<size_t>(k) * plane + off);
        }
        if constexpr (APPLY_DROW) {
            sum *= es::block_load<float, V>(d_row + n0);
        }
        es::block_store<float, V>(Y + off, sum);
    }
};

template <int TM, int KS>
inline void launch_coop(
    sycl::queue& q, const uint32_t* qp, const uint16_t* up, const float* dr,
    const sycl::half* P_rot, float* Y,
    int N, int K, int M, int Mpad
) {
    using Kern = EsimdXeBit4XmxCoopKernel<TM, 2, true, (KS > 1)>;
    const int gn = N / Kern::BN_WG;
    const int gm = (M + Kern::BM_WG - 1) / Kern::BM_WG;
    float* dst = Y;
    if constexpr (KS > 1) {
        const size_t need = static_cast<size_t>(KS) * M * N;
        dst = xebit4_scratch_pool().acquire_ks(q, need);
    }
    prof_emit(q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(gn * KS) * Kern::WG_N, static_cast<size_t>(gm) * Kern::WG_M},
                          {Kern::WG_N, Kern::WG_M}),
        Kern{qp, up, dr, P_rot, dst, N, K, M, Mpad, KS}));
    if constexpr (KS > 1) {
        const int chunks_n = N / 64;
        const int wg_n = (chunks_n >= 8) ? 8 : chunks_n;
        prof_emit(q.parallel_for(
            sycl::nd_range<2>({static_cast<size_t>((chunks_n + wg_n - 1) / wg_n * wg_n), static_cast<size_t>(M)},
                              {static_cast<size_t>(wg_n), 1}),
            EsimdKsplitReduceScaleKernel<KS, true>{dst, dr, Y, M, N}));
    }
}

} // namespace xebit4_coop

inline bool try_launch_xebit4_esimd_coop(
    sycl::queue& q, const uint8_t* W, const sycl::half* P_rot, float* Y,
    int N, int K, int M, int Mpad, const float* bias, bool add_to_y
) {
    static const bool use_coop = env_flag("B70_XEBIT4_COOP_XMX", true);
    static const bool use_esimd_xmx = env_flag("B70_XEBIT4_ESIMD_XMX", true);
    static const bool coop_ks_lossless = env_flag("B70_XEBIT4_COOP_KS_LOSSLESS", false);
    if (!use_coop || !use_esimd_xmx || verify_mode_on() || M < 17 || !q.is_in_order() || bias != nullptr || add_to_y)
        return false;
    if (N < 64 || (N % 64) != 0 || K < 64 || (K % 64) != 0) return false;
    constexpr long long SURF_MAX = 1LL << 24;
    if (2LL * K > SURF_MAX || 4LL * N > SURF_MAX || Mpad > SURF_MAX) return false;

    const bool int8_on = xebit4_int8_prefill_enabled();
    using Int8 = EsimdXeBit4Int8XmxKernel<true>;
    using Fp16 = EsimdXeBit4XmxKernel<4, 4, 2, true>;
    const int gm_int8 = (M + Int8::BM_WG - 1) / Int8::BM_WG;
    const int gm_fp16 = (M + Fp16::BM_WG - 1) / Fp16::BM_WG;
    const bool int8_would_run = int8_on && M >= 64 && K <= 65536 && K % 128 == 0 &&
        Mpad >= gm_int8 * Int8::BM_WG && static_cast<long long>(N / Int8::BN_WG) * gm_int8 >= 32;
    const bool fp16_would_run = M >= 64 && N % Fp16::BN_WG == 0 && Mpad >= gm_fp16 * Fp16::BM_WG &&
        static_cast<long long>(N / Fp16::BN_WG) * gm_fp16 >= 32;
    if (int8_would_run || fp16_would_run) {
        if (M >= 256 || N > 2048) return false;
        if (int8_would_run && N == 2048 && K == 512 && M >= 128) return false;
    }

    const auto* qp = reinterpret_cast<const uint32_t*>(W);
    const auto* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const auto* dr = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    auto off64 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) != 0u; };
    if (off64(qp) || off64(up) || off64(dr) || off64(P_rot) || off64(Y)) return false;

    // Split reductions change FP32 addition order. Keep large lossless projections
    // unsplit unless the operator explicitly enables the alternative reduction.
    const bool allow_ksplit = int8_on || coop_ks_lossless || M <= 32 || N <= 512;
    const int ur_tot = K / 64;
    int tm = 2;
    int ks = 1;
    if (!allow_ksplit) {
        if (N <= 2048 && M <= 64) tm = 1;
    } else if (M <= 32 || (N <= 1024 && M <= 64 && ur_tot >= 16 && ur_tot % 8 == 0)) {
        tm = 1;
        if (N <= 1024 && ur_tot >= 16 && ur_tot % 8 == 0) ks = 8;
        else if (ur_tot % 4 == 0) ks = 4;
        else if (ur_tot % 2 == 0) ks = 2;
    } else {
        const bool prefer_four = (M <= 128 && N <= 2048) || (M <= 64 && N >= 12288) ||
                                 (M > 128 && N <= 1024);
        if (prefer_four && ur_tot % 4 == 0) ks = 4;
        else if (ur_tot % 2 == 0) ks = 2;
    }
    const int bm_wg = tm * 32;
    if (Mpad < ((M + bm_wg - 1) / bm_wg) * bm_wg) return false;

    using xebit4_coop::launch_coop;
    if (tm == 1) {
        if (ks == 8)      launch_coop<1, 8>(q, qp, up, dr, P_rot, Y, N, K, M, Mpad);
        else if (ks == 4) launch_coop<1, 4>(q, qp, up, dr, P_rot, Y, N, K, M, Mpad);
        else if (ks == 2) launch_coop<1, 2>(q, qp, up, dr, P_rot, Y, N, K, M, Mpad);
        else              launch_coop<1, 1>(q, qp, up, dr, P_rot, Y, N, K, M, Mpad);
    } else {
        if (ks == 4)      launch_coop<2, 4>(q, qp, up, dr, P_rot, Y, N, K, M, Mpad);
        else if (ks == 2) launch_coop<2, 2>(q, qp, up, dr, P_rot, Y, N, K, M, Mpad);
        else              launch_coop<2, 1>(q, qp, up, dr, P_rot, Y, N, K, M, Mpad);
    }
    return true;
}


inline void launch_xebit4_gemm(
    sycl::queue& q, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias = nullptr, bool add_to_y = false,
    bool reuse_rot = false, const float* X_prerot_f32 = nullptr
) {
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W, K);
    static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);

    if (use_xmx && ::b70::dispatch_m(M) >= 8 && N >= 16 && (N % 16 == 0) && (K % 64 == 0)) {
        const int Mpad = xebit4_xmx_mpad(M);
        sycl::half* P_rot = reuse_rot
            ? xebit4_scratch_pool().borrow_rot_f16(q, static_cast<size_t>(Mpad) * static_cast<size_t>(K))
            : xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(Mpad) * static_cast<size_t>(K));
        if (!reuse_rot) {
            launch_xebit4_fwht_f16(q, X, P_rot, M, Mpad, K, meta);
        }
        if (M >= 17 && !verify_mode_on() &&
            try_launch_xebit4_esimd_coop(q, W, P_rot, Y, N, K, M, Mpad, bias, add_to_y)) return;
        const int ur_tot = K / 64;
        if (M <= 32) {
            int ks = 1;
            if (N <= 512 && ur_tot >= 16) ks = (ur_tot >= 64) ? 8 : 4;
            else if (N <= 2048 && ur_tot >= 16) ks = 4;
            if (ks > 1 && (ur_tot % ks) != 0) ks = 1;
            if (N >= 16384 && ks == 1) {
                if (M >= 32)      launch_gemm_xebit4_xmx_impl<4, 8>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                else if (M >= 16) launch_gemm_xebit4_xmx_impl<2, 8>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                else              launch_gemm_xebit4_xmx_impl<1, 8>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
            } else if (N >= 4096 && ks == 1) {
                if (M >= 32)      launch_gemm_xebit4_xmx_impl<4, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                else if (M >= 16) launch_gemm_xebit4_xmx_impl<2, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                else              launch_gemm_xebit4_xmx_impl<1, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
            } else {
                if (M >= 32)      launch_gemm_xebit4_xmx_impl<4, 2>(q, W, P_rot, Y, N, K, M, bias, add_to_y, ks);
                else if (M >= 16) launch_gemm_xebit4_xmx_impl<2, 2>(q, W, P_rot, Y, N, K, M, bias, add_to_y, ks);
                else              launch_gemm_xebit4_xmx_impl<1, 2>(q, W, P_rot, Y, N, K, M, bias, add_to_y, ks);
            }
        } else {
            if (try_launch_xebit4_int8_xmx(q, W, P_rot, Y, N, K, M, Mpad, bias, add_to_y)) return;
            // Wave-8D: ESIMD XMX dense kernel first (bit-exact to NT2/MT4/MT8; it never takes a
            // shape the K-split path would). Returns false -> the joint_matrix paths below.
            if (try_launch_xebit4_esimd_xmx(q, W, P_rot, Y, N, K, M, Mpad, bias, add_to_y)) return;
            static const bool use_nt2 = env_flag("B70_XEBIT4_XMX_NT2", true);
            if (use_nt2 && M >= 128 && (N % 128) == 0 && ((N / 128) * ((M + 31) / 32) >= 64)) {
                if ((N % 256) == 0 && ((N / 256) * ((M + 31) / 32) >= 128)) {
                    launch_gemm_xebit4_xmx_nt2_impl<8>(q, W, P_rot, Y, N, K, M, bias, add_to_y);
                } else {
                    launch_gemm_xebit4_xmx_nt2_impl<4>(q, W, P_rot, Y, N, K, M, bias, add_to_y);
                }
            } else {
                // Only use K-split when WG parallelism (gn * gm) is insufficient to fill all 32 Xe-cores!
                const int nsg_cand = (N >= 1024) ? 8 : 4;
                const bool use_mt8 = (M >= 256) && (((N + nsg_cand * 16 - 1) / (nsg_cand * 16)) * ((M + 63) / 64) >= 64);
                if (use_mt8) {
                    if (N >= 1024) launch_gemm_xebit4_xmx_impl<8, 8>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                    else           launch_gemm_xebit4_xmx_impl<8, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                } else {
                    const int gn4 = (N + 63) / 64;
                    const int gm4 = (M + 31) / 32;
                    int ks = 1;
                    if (N <= 512 && ur_tot >= 16 && (gn4 * gm4 < 64)) ks = (ur_tot >= 64) ? 8 : 4;
                    if (ks > 1 && (ur_tot % ks) != 0) ks = 1;
                    if (ks > 1) {
                        launch_gemm_xebit4_xmx_impl<2, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, ks);
                    } else if (N >= 1024) {
                        launch_gemm_xebit4_xmx_impl<4, 8>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                    } else {
                        launch_gemm_xebit4_xmx_impl<4, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
                    }
                }
            }
        }
        return;
    }

    if (X_prerot_f32 != nullptr) {
        launch_gemv_xebit4_prerotated(q, W, X_prerot_f32, Y, N, K, M, bias, add_to_y);
        return;
    }
    float* X_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(K));
    if (!reuse_rot) {
        launch_xebit4_fwht_f32(q, X, X_rot, M, K, meta);
    }
    launch_gemv_xebit4_prerotated(q, W, X_rot, Y, N, K, M, bias, add_to_y);
}

// -----------------------------------------------------------------------------
// 5. High-BW Zero-Spill ESIMD MoE & Shared-Expert Decode Kernels (M=1..7, grf_size<128>!)
//    All K-split choices depend ONLY on (N, K, top_k) — NEVER on M — guaranteeing
//    0-ULP identical reduction trees across M=1..7 (100% bit-exact MTP parity!).
//    (a) MoeGateUpSwigluXeBit4EsimdKernel<NT, KS>: NT=32 (128B bursts), KS=16, coalesced X_rot
//    (b) MoeDownReduceXeBit4EsimdKernel<NT, KS_DOWN>: NT=32 (128B bursts), KS_DOWN=4, deterministic SLM reduce
//    (c) ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, NT, KS>: Fused Gate+Up+SwiGLU reusing X_rot!
// -----------------------------------------------------------------------------
template <int NT, int KS>
struct MoeGateUpSwigluXeBit4EsimdKernel {
    const uint8_t* W_gu;      // [n_exp_loc, expert_bytes] (N_full = 2 * FF_exp, K = E)
    const float* X_rot;       // [M, K]
    const int32_t* exp_ids;   // [M * top_k]
    float* act_out;           // [M * top_k, FF_exp]
    size_t exp_bytes;
    size_t u_off;
    size_t d_off;
    int M, top_k, FF_exp, K, n_urows, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int n_tiles = FF_exp / NT;
        const int wg_id   = static_cast<int>(it.get_group(0));
        const int tid     = static_cast<int>(it.get_local_id(0));
        const int pair    = wg_id / n_tiles;
        const int n0      = (wg_id % n_tiles) * NT;
        if (pair >= M * top_k) return;

        const int eid = exp_ids[pair];
        const int m   = pair / top_k;
        if (eid < exp_lo || eid >= exp_hi) {
            if (tid == 0) {
                es::simd<float, NT> z = 0.0f;
                es::block_store<float, NT>(act_out + static_cast<size_t>(pair) * FF_exp + n0, z);
            }
            return;
        }

        const uint8_t* ew = W_gu + static_cast<size_t>(eid - exp_lo) * exp_bytes;
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(ew);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(ew + u_off);
        const float*    dr = reinterpret_cast<const float*>(ew + d_off);
        const float*    xm = X_rot + static_cast<size_t>(m) * static_cast<size_t>(K);
        const int N_gu = 2 * FF_exp;

        es::simd<float, NT> acc_g = 0.0f;
        es::simd<float, NT> acc_u = 0.0f;

        for (int ur = tid; ur < n_urows; ur += KS) {
            const size_t u_row_base = static_cast<size_t>(ur) * static_cast<size_t>(N_gu) + n0;
            const es::simd<uint16_t, NT> uw_g = es::block_load<uint16_t, NT>(up + u_row_base);
            const es::simd<uint16_t, NT> uw_u = es::block_load<uint16_t, NT>(up + u_row_base + FF_exp);

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug_g = es::simd<float, NT>((uw_g >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const es::simd<float, NT> ug_u = es::simd<float, NT>((uw_u >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;

                const es::simd<float, 16> xv = es::block_load<float, 16>(xm + ur * 64 + g * 16);
                const float sx = es::reduce<float>(xv, std::plus<>{});

                const int r_base = ur * 8 + g * 2;
                const size_t qb0 = static_cast<size_t>(r_base + 0) * static_cast<size_t>(N_gu) + n0;
                const size_t qb1 = static_cast<size_t>(r_base + 1) * static_cast<size_t>(N_gu) + n0;
                const es::simd<uint32_t, NT> qwg[2] = {
                    es::block_load<uint32_t, NT>(qp + qb0),
                    es::block_load<uint32_t, NT>(qp + qb1)
                };
                const es::simd<uint32_t, NT> qwu[2] = {
                    es::block_load<uint32_t, NT>(qp + qb0 + FF_exp),
                    es::block_load<uint32_t, NT>(qp + qb1 + FF_exp)
                };

                es::simd<float, NT> gg = 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    es::simd<uint32_t, NT> lo4 = qwg[sub] & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwg[sub] >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        gg += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[sub * 8 + b]);
                        gg += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[sub * 8 + 4 + b]);
                    }
                }
                acc_g += (gg - 8.0f * sx) * ug_g;

                es::simd<float, NT> gu = 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    es::simd<uint32_t, NT> lo4 = qwu[sub] & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwu[sub] >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        gu += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[sub * 8 + b]);
                        gu += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[sub * 8 + 4 + b]);
                    }
                }
                acc_u += (gu - 8.0f * sx) * ug_u;
            }
        }

        if constexpr (KS > 1) {
            constexpr uint32_t SLM_BYTES = static_cast<uint32_t>(KS * 2 * NT * sizeof(float));
            es::slm_init(SLM_BYTES);
            const uint32_t off = static_cast<uint32_t>(tid * 2 * NT * sizeof(float));
            es::slm_block_store<float, NT>(off, acc_g);
            es::slm_block_store<float, NT>(off + NT * sizeof(float), acc_u);
            es::barrier();
            if (tid != 0) return;
            for (int t = 1; t < KS; ++t) {
                const uint32_t to = static_cast<uint32_t>(t * 2 * NT * sizeof(float));
                acc_g += es::slm_block_load<float, NT>(to);
                acc_u += es::slm_block_load<float, NT>(to + NT * sizeof(float));
            }
        }

        const es::simd<float, NT> dg = es::block_load<float, NT>(dr + n0);
        const es::simd<float, NT> du = es::block_load<float, NT>(dr + FF_exp + n0);
        const es::simd<float, NT> gv = acc_g * dg;
        const es::simd<float, NT> uv = acc_u * du;
        const es::simd<float, NT> sig = 1.0f / (1.0f + es::exp(-gv));
        es::block_store<float, NT>(act_out + static_cast<size_t>(pair) * FF_exp + n0, gv * sig * uv);
    }
};

template <int NT, int KS_DOWN>
struct MoeDownReduceXeBit4EsimdKernel {
    const uint8_t* W_down;    // [n_exp_loc, expert_bytes] (N = E, K = FF_exp)
    const float* act_rot;     // [M * top_k, FF_exp]
    const int32_t* exp_ids;   // [M * top_k]
    const float* exp_wts;     // [M * top_k]
    float* out;               // [M, E]
    size_t exp_bytes;
    size_t u_off;
    size_t d_off;
    int M, top_k, E, FF_exp, n_urows, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr int MAX_SLOTS = (KS_DOWN > 1) ? 8 : 16;
        // Dedicated non-overlapping Stage-2 SLM region prevents any read/write alias across slots!
        constexpr uint32_t SLM_STAGE2_OFF = static_cast<uint32_t>(MAX_SLOTS * KS_DOWN * NT * sizeof(float));
        es::slm_init(static_cast<uint32_t>((MAX_SLOTS * KS_DOWN + MAX_SLOTS) * NT * sizeof(float)));

        const int n_tiles = E / NT;
        const int wg_id   = static_cast<int>(it.get_group(0));
        const int lid     = static_cast<int>(it.get_local_id(0));
        const int slot    = (KS_DOWN == 1) ? lid : (lid % top_k);
        const int ks      = (KS_DOWN == 1) ? 0   : (lid / top_k);
        const int m       = wg_id / n_tiles;
        const int n0      = (wg_id % n_tiles) * NT;
        if (m >= M) return;

        const int pair = m * top_k + slot;
        const int eid  = exp_ids[pair];
        es::simd<float, NT> acc = 0.0f;

        const bool valid_exp = (eid >= exp_lo && eid < exp_hi);
        const float* dr = nullptr;
        if (valid_exp) {
            const uint8_t* ew  = W_down + static_cast<size_t>(eid - exp_lo) * exp_bytes;
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(ew);
            const uint16_t* up = reinterpret_cast<const uint16_t*>(ew + u_off);
            dr                 = reinterpret_cast<const float*>(ew + d_off);
            const float*    xp = act_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF_exp);
            const size_t E_sz  = static_cast<size_t>(E);

            for (int ur = ks; ur < n_urows; ur += KS_DOWN) {
                const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(
                    up + static_cast<size_t>(ur) * E_sz + n0);
                const int r_ur = ur * 8;
                es::simd<uint32_t, NT> qw0 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 0) * E_sz + n0);
                es::simd<uint32_t, NT> qw1 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 1) * E_sz + n0);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const es::simd<float, NT> ug =
                        es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                    const es::simd<float, 16> xv = es::block_load<float, 16>(xp + ur * 64 + g * 16);
                    const float sx = es::reduce<float>(xv, std::plus<>{});

                    es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
                    if (g < 3) {
                        const int rn = r_ur + (g + 1) * 2;
                        qw0_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn + 0) * E_sz + n0);
                        qw1_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn + 1) * E_sz + n0);
                    }
                    es::simd<float, NT> gacc = 0.0f;
                    {
                        es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                        es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                        auto lb = lo4.template bit_cast_view<uint8_t>();
                        auto hb = hi4.template bit_cast_view<uint8_t>();
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            gacc += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[b]);
                            gacc += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[4 + b]);
                        }
                    }
                    {
                        es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                        es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                        auto lb = lo4.template bit_cast_view<uint8_t>();
                        auto hb = hi4.template bit_cast_view<uint8_t>();
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            gacc += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[8 + b]);
                            gacc += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[12 + b]);
                        }
                    }
                    acc += (gacc - 8.0f * sx) * ug;
                    if (g < 3) { qw0 = qw0_n; qw1 = qw1_n; }
                }
            }
        }

        if constexpr (KS_DOWN > 1) {
            // 2-stage deterministic reduction (disjoint Stage-1 / Stage-2 SLM regions -> 0 races, 0 extra barriers!):
            //   Stage 1: all top_k slots reduce their KS_DOWN partials in parallel + load d_row ONCE!
            //   Stage 2: lid==0 sums the top_k weighted slots in strict ascending 0..top_k-1 order!
            es::slm_block_store<float, NT>(static_cast<uint32_t>((slot * KS_DOWN + ks) * NT * sizeof(float)), acc);
            es::barrier();
            if (ks == 0) {
                if (valid_exp) {
                    for (int k = 1; k < KS_DOWN; ++k) {
                        acc += es::slm_block_load<float, NT>(static_cast<uint32_t>((slot * KS_DOWN + k) * NT * sizeof(float)));
                    }
                    const es::simd<float, NT> dv = es::block_load<float, NT>(dr + n0);
                    acc = acc * dv * exp_wts[pair];
                }
                es::slm_block_store<float, NT>(SLM_STAGE2_OFF + static_cast<uint32_t>(slot * NT * sizeof(float)), acc);
            }
            es::barrier();
            if (lid != 0) return;
            for (int s = 1; s < top_k; ++s) {
                acc += es::slm_block_load<float, NT>(SLM_STAGE2_OFF + static_cast<uint32_t>(s * NT * sizeof(float)));
            }
        } else {
            if (valid_exp) {
                const es::simd<float, NT> dv = es::block_load<float, NT>(dr + n0);
                acc = acc * dv * exp_wts[pair];
            }
            es::slm_block_store<float, NT>(static_cast<uint32_t>(slot * NT * sizeof(float)), acc);
            es::barrier();
            if (lid != 0) return;
            for (int s = 1; s < top_k; ++s) {
                acc += es::slm_block_load<float, NT>(static_cast<uint32_t>(s * NT * sizeof(float)));
            }
        }
        float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(E) + n0;
        if (add_to_out) acc += es::block_load<float, NT>(dst);
        es::block_store<float, NT>(dst, acc);
    }
};

// Fused Shared-Expert Gate+Up+SwiGLU for XeBit4 (M=1..8, reuses X_rot from moe_gate_up!)
template <int M_CONST, int NT, int KS, bool PIPE = false, bool ROW_SPLIT = false>
struct ShexpGateUpSwigluXeBit4EsimdKernel {
    const uint32_t* q_pack; // [K/8, 2 * sff]
    const uint16_t* u_pack; // [K/64, 2 * sff]
    const float* d_row;     // [2 * sff]
    const float* X_rot;     // [M_CONST, K]
    float* act_out;         // [M_CONST, sff]
    int sff, K, n_urows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int wg = static_cast<int>(it.get_group(0));
        const int n0 = ROW_SPLIT ? (wg % (sff / NT)) * NT : wg * NT;
        const int row0 = ROW_SPLIT ? (wg / (sff / NT)) * M_CONST : 0;
        const int tid = static_cast<int>(it.get_local_id(0));
        if (n0 >= sff) return;

        const int N_gu = 2 * sff;
        es::simd<float, NT> acc_g[M_CONST];
        es::simd<float, NT> acc_u[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        // PIPE: cur_* hold this u-row's 2 u vectors + 16 q vectors ([g][gate sub0, sub1, up sub0, sub1]); the next
        // u-row's are issued before the current one is consumed. Loaded values and their use are identical.
        es::simd<uint16_t, NT> cur_ug = 0u, cur_uu = 0u;
        es::simd<uint32_t, NT> cur_q[PIPE ? 16 : 1];
        auto load_ur = [&](int ur_l, es::simd<uint16_t, NT>& ug_l, es::simd<uint16_t, NT>& uu_l,
                           es::simd<uint32_t, NT>* q_l) SYCL_ESIMD_FUNCTION {
            const size_t ub = static_cast<size_t>(ur_l) * static_cast<size_t>(N_gu) + n0;
            ug_l = es::block_load<uint16_t, NT>(u_pack + ub);
            uu_l = es::block_load<uint16_t, NT>(u_pack + ub + sff);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const size_t qb = static_cast<size_t>(ur_l * 8 + g * 2 + sub) * static_cast<size_t>(N_gu) + n0;
                    q_l[g * 4 + sub]     = es::block_load<uint32_t, NT>(q_pack + qb);
                    q_l[g * 4 + 2 + sub] = es::block_load<uint32_t, NT>(q_pack + qb + sff);
                }
            }
        };
        if constexpr (PIPE) {
            if (tid < n_urows) load_ur(tid, cur_ug, cur_uu, cur_q);
        }
        for (int ur = tid; ur < n_urows; ur += KS) {
            es::simd<uint16_t, NT> uw_g, uw_u;
            es::simd<uint32_t, NT> nxt_q[PIPE ? 16 : 1];
            if constexpr (PIPE) {
                uw_g = cur_ug;
                uw_u = cur_uu;
                if (ur + KS < n_urows) load_ur(ur + KS, cur_ug, cur_uu, nxt_q);
            } else {
                const size_t u_row_base = static_cast<size_t>(ur) * static_cast<size_t>(N_gu) + n0;
                uw_g = es::block_load<uint16_t, NT>(u_pack + u_row_base);
                uw_u = es::block_load<uint16_t, NT>(u_pack + u_row_base + sff);
            }

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug_g = es::simd<float, NT>((uw_g >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const es::simd<float, NT> ug_u = es::simd<float, NT>((uw_u >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;

                const int k_g = ur * 64 + g * 16;
                es::simd<float, 16> xv[M_CONST];
                float sx[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    xv[m] = es::block_load<float, 16>(X_rot + static_cast<size_t>(row0 + m) * K + k_g);
                    sx[m] = es::reduce<float>(xv[m], std::plus<>{});
                }

                es::simd<uint32_t, NT> qwg[2], qwu[2];
                if constexpr (PIPE) {
                    qwg[0] = cur_q[g * 4 + 0]; qwg[1] = cur_q[g * 4 + 1];
                    qwu[0] = cur_q[g * 4 + 2]; qwu[1] = cur_q[g * 4 + 3];
                } else {
                    const int r_base = ur * 8 + g * 2;
                    const size_t qb0 = static_cast<size_t>(r_base + 0) * static_cast<size_t>(N_gu) + n0;
                    const size_t qb1 = static_cast<size_t>(r_base + 1) * static_cast<size_t>(N_gu) + n0;
                    qwg[0] = es::block_load<uint32_t, NT>(q_pack + qb0);
                    qwg[1] = es::block_load<uint32_t, NT>(q_pack + qb1);
                    qwu[0] = es::block_load<uint32_t, NT>(q_pack + qb0 + sff);
                    qwu[1] = es::block_load<uint32_t, NT>(q_pack + qb1 + sff);
                }

                es::simd<float, NT> gg[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) gg[m] = 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    es::simd<uint32_t, NT> lo4 = qwg[sub] & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwg[sub] >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gg[m] += q_lo * static_cast<float>(xv[m][sub * 8 + b]);
                            gg[m] += q_hi * static_cast<float>(xv[m][sub * 8 + 4 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) acc_g[m] += (gg[m] - 8.0f * sx[m]) * ug_g;

                es::simd<float, NT> gu[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) gu[m] = 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    es::simd<uint32_t, NT> lo4 = qwu[sub] & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwu[sub] >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gu[m] += q_lo * static_cast<float>(xv[m][sub * 8 + b]);
                            gu[m] += q_hi * static_cast<float>(xv[m][sub * 8 + 4 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) acc_u[m] += (gu[m] - 8.0f * sx[m]) * ug_u;
            }
            if constexpr (PIPE) {
                // No lookahead was loaded on the last u-row; leave cur_q untouched.
                if (ur + KS < n_urows) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) cur_q[i] = nxt_q[i];
                }
            }
        }

        if constexpr (KS > 1) {
            constexpr uint32_t SLM_BYTES = static_cast<uint32_t>(KS * M_CONST * 2 * NT * sizeof(float));
            es::slm_init(SLM_BYTES);
            const uint32_t off = static_cast<uint32_t>(tid * M_CONST * 2 * NT * sizeof(float));
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                es::slm_block_store<float, NT>(off + static_cast<uint32_t>((2 * m + 0) * NT * sizeof(float)), acc_g[m]);
                es::slm_block_store<float, NT>(off + static_cast<uint32_t>((2 * m + 1) * NT * sizeof(float)), acc_u[m]);
            }
            es::barrier();
            if (tid != 0) return;
            for (int t = 1; t < KS; ++t) {
                const uint32_t to = static_cast<uint32_t>(t * M_CONST * 2 * NT * sizeof(float));
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc_g[m] += es::slm_block_load<float, NT>(to + static_cast<uint32_t>((2 * m + 0) * NT * sizeof(float)));
                    acc_u[m] += es::slm_block_load<float, NT>(to + static_cast<uint32_t>((2 * m + 1) * NT * sizeof(float)));
                }
            }
        }

        const es::simd<float, NT> dg = es::block_load<float, NT>(d_row + n0);
        const es::simd<float, NT> du = es::block_load<float, NT>(d_row + sff + n0);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const es::simd<float, NT> gv  = acc_g[m] * dg;
            const es::simd<float, NT> uv  = acc_u[m] * du;
            const es::simd<float, NT> sig = 1.0f / (1.0f + es::exp(-gv));
            es::block_store<float, NT>(act_out + static_cast<size_t>(row0 + m) * static_cast<size_t>(sff) + n0, gv * sig * uv);
        }
    }
};

template <int M_CONST>
inline void launch_xebit4_shexp_gu_m_prerotated(
    sycl::queue& q, const uint8_t* W_gu, const float* X_rot, float* act_out,
    int sff, int K
) {
    const int N_gu = 2 * sff;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W_gu);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W_gu + xebit4_u_offset(N_gu, K));
    const float*    dr = reinterpret_cast<const float*>(W_gu + xebit4_d_offset(N_gu, K));
    const int n_urows = K / 64;
    if constexpr (M_CONST >= 6 && M_CONST <= 8) {
        // Wave-8G: paired 128-GRF row halves of the TP = 1 <16, 16> kernel below (same per-row bits as M = 1).
        if (w8g_xebit4::shexp_enabled() && !xebit4_is_multi_gpu() && (sff % 16) == 0 && n_urows >= 16 &&
            q.is_in_order()) {
            w8g_xebit4::launch_shexp_gu_w8g<M_CONST>(q, W_gu, X_rot, act_out, sff, K);
            return;
        }
    }
    // Wave-9A: the column tile NT only sets how many output columns one work-group carries; every column's K loop,
    // unpack, accumulation chain and ascending KS reduction are lane-local, so a narrower NT with the same KS gives the
    // same bits and NT_old / NT_new times more work-groups (sff = 128 at TP = 4 ran on 16 WGs, i.e. half the Xe cores).
    if (xebit4_is_multi_gpu() && sff <= 256 && (sff % 8) == 0 && n_urows >= 8) {
        // TP=2/4 (sff=256/128) on the WG <= 8 driver: unchanged <NT = 8, KS = 8> tiling (NT = 4 measured no faster:
        // each thread walks n_urows / 8 = 4 u-rows in series). Wave-9A: at M = 1, PIPE loads the next u-row's weights
        // while the current one computes (load timing only; same arithmetic and order). Card-4 cold-DRAM: M = 1
        // 1.06-1.08x, M = 3 1.00x, M = 8 0.91x, hence M = 1 only.
        // Wave-9O: M=6 at sff=128 fills 96 WGs with one row per WG. Per-row arithmetic and KS reduction are unchanged.
        // Wave-9S: extend that 128-GRF row split to M=2..8 at sff=128/256. At sff=256, two rows per WG are
        // fastest for M=6/8; every other width uses one row per WG. Card-5 40-layer cold-DRAM ABBA: 1.02-1.85x.
        if constexpr (M_CONST >= 2 && M_CONST <= 8) {
            if (sff == 128) {
                prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 8) * M_CONST * 8u, 8u),
                    ShexpGateUpSwigluXeBit4EsimdKernel<1, 8, 8, false, true>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
                return;
            }
            if (sff == 256) {
                if constexpr (M_CONST == 6 || M_CONST == 8) {
                    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 8) * (M_CONST / 2) * 8u, 8u),
                        ShexpGateUpSwigluXeBit4EsimdKernel<2, 8, 8, false, true>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
                } else {
                    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 8) * M_CONST * 8u, 8u),
                        ShexpGateUpSwigluXeBit4EsimdKernel<1, 8, 8, false, true>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
                }
                return;
            }
        }
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 8) * 8u, 8u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 8, 8, (M_CONST == 1)>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
        return;
    }
    if (!xebit4_is_multi_gpu() && sff <= 256 && (sff % 8) == 0 && n_urows >= 16) {
        // TP=1 kernel family on sff <= 256: KS = 16 kept, NT 16 -> 8.
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 8) * 16u, 16u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 8, 16>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
        return;
    }
    if (xebit4_is_multi_gpu() && (sff % 8) == 0 && n_urows >= 8) {
        // sff > 256 on the WG <= 8 driver: KS = 8 kept, NT 16 -> 8.
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 8) * 8u, 8u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 8, 8>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
        return;
    }
    const int n_tiles = sff / 16;
    if (!xebit4_is_multi_gpu() && n_urows >= 16) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 16u, 16u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 16, 16>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
    } else if (n_urows >= 8) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 8u, 8u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 16, 8>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
    } else if (n_urows >= 4) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 4u, 4u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 16, 4>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
    } else {
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles), 1u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 16, 1>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
    }
}

inline void launch_xebit4_shexp_gate_up_swiglu(
    sycl::queue& q, const uint8_t* W_gu, const float* X, float* act_out,
    int sff, int K, int M, bool reuse_rot = false
) {
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W_gu, K);
    float* X_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(K));
    if (!reuse_rot) {
        launch_xebit4_fwht_f32(q, X, X_rot, M, K, meta);
    }
    // Honor VerifyScope chunk width (B70_VERIFY_CHUNK) while keeping one chunk through M=8 by default.
    const int max_ch = ::b70::verify_chunk_cap(8, ::b70::kVerifyChunkMax);
    int off = 0;
    while (off < M) {
        int rem = M - off;
        if (rem > max_ch) rem = max_ch;
        const float* xm = X_rot   + static_cast<size_t>(off) * static_cast<size_t>(K);
        float* am       = act_out + static_cast<size_t>(off) * static_cast<size_t>(sff);
        if (rem >= 8)      { launch_xebit4_shexp_gu_m_prerotated<8>(q, W_gu, xm, am, sff, K); off += 8; }
        else if (rem == 7) { launch_xebit4_shexp_gu_m_prerotated<7>(q, W_gu, xm, am, sff, K); off += 7; }
        else if (rem == 6) { launch_xebit4_shexp_gu_m_prerotated<6>(q, W_gu, xm, am, sff, K); off += 6; }
        else if (rem == 5) { launch_xebit4_shexp_gu_m_prerotated<5>(q, W_gu, xm, am, sff, K); off += 5; }
        else if (rem == 4) { launch_xebit4_shexp_gu_m_prerotated<4>(q, W_gu, xm, am, sff, K); off += 4; }
        else if (rem == 3) { launch_xebit4_shexp_gu_m_prerotated<3>(q, W_gu, xm, am, sff, K); off += 3; }
        else if (rem == 2) { launch_xebit4_shexp_gu_m_prerotated<2>(q, W_gu, xm, am, sff, K); off += 2; }
        else               { launch_xebit4_shexp_gu_m_prerotated<1>(q, W_gu, xm, am, sff, K); off += 1; }
    }
}

inline void launch_xebit4_moe_gate_up_act_esimd(
    sycl::queue& q, const uint8_t* W_gu, const float* X, const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K, int exp_lo, int exp_hi, bool reuse_rot = false
) {
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W_gu, K);
    float* X_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(K));
    if (!reuse_rot) {
        launch_xebit4_fwht_f32(q, X, X_rot, M, K, meta);
    }
    const int N_gu = 2 * FF_exp;
    const size_t exp_b = xebit4_expert_bytes(N_gu, K);
    const size_t u_off = xebit4_u_offset(N_gu, K);
    const size_t d_off = xebit4_d_offset(N_gu, K);
    const int n_urows = K / 64;

    if (!xebit4_is_multi_gpu() && (FF_exp % 32) == 0 && n_urows >= 16) {
        const int n_wgs = M * top_k * (FF_exp / 32);
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * 16u, 16u),
            MoeGateUpSwigluXeBit4EsimdKernel<32, 16>{W_gu, X_rot, exp_ids, act_out, exp_b, u_off, d_off,
                                                     M, top_k, FF_exp, K, n_urows, exp_lo, exp_hi}));
    } else if ((FF_exp % 32) == 0 && n_urows >= 8) {
        const int n_wgs = M * top_k * (FF_exp / 32);
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * 8u, 8u),
            MoeGateUpSwigluXeBit4EsimdKernel<32, 8>{W_gu, X_rot, exp_ids, act_out, exp_b, u_off, d_off,
                                                    M, top_k, FF_exp, K, n_urows, exp_lo, exp_hi}));
    } else if (n_urows >= 4) {
        const int n_wgs = M * top_k * (FF_exp / 16);
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * 4u, 4u),
            MoeGateUpSwigluXeBit4EsimdKernel<16, 4>{W_gu, X_rot, exp_ids, act_out, exp_b, u_off, d_off,
                                                    M, top_k, FF_exp, K, n_urows, exp_lo, exp_hi}));
    } else {
        const int n_wgs = M * top_k * (FF_exp / 16);
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs), 1u),
            MoeGateUpSwigluXeBit4EsimdKernel<16, 1>{W_gu, X_rot, exp_ids, act_out, exp_b, u_off, d_off,
                                                    M, top_k, FF_exp, K, n_urows, exp_lo, exp_hi}));
    }
}

inline void launch_xebit4_moe_down_reduce_esimd(
    sycl::queue& q, const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp, bool add_to_out, int exp_lo, int exp_hi,
    bool act_already_rot = false
) {
    const float* act_rot = act_in;
    if (!act_already_rot) {
        const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W_down, FF_exp);
        const int total_pairs = M * top_k;
        float* rot_buf = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(total_pairs) * static_cast<size_t>(FF_exp));
        launch_xebit4_fwht_f32(q, act_in, rot_buf, total_pairs, FF_exp, meta);
        act_rot = rot_buf;
    }

    const size_t exp_b = xebit4_expert_bytes(E, FF_exp);
    const size_t u_off = xebit4_u_offset(E, FF_exp);
    const size_t d_off = xebit4_d_offset(E, FF_exp);
    const int n_urows = FF_exp / 64;

    // TP=1: KS_DOWN=4 (534 GB/s peak BW, zero multi-GPU skew).
    // TP>1: KS_DOWN=1 (WG = top_k = 8, 1 barrier only -> 481 GB/s + minimum Intel NEO IOH rwlock skew!).
    if (!xebit4_is_multi_gpu() && (E % 32) == 0 && top_k <= 8 && n_urows >= 4) {
        const int n_wgs = M * (E / 32);
        const size_t wg = static_cast<size_t>(top_k) * 4u;
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * wg, wg),
            MoeDownReduceXeBit4EsimdKernel<32, 4>{W_down, act_rot, exp_ids, exp_wts, out, exp_b, u_off, d_off,
                                                  M, top_k, E, FF_exp, n_urows, exp_lo, exp_hi, add_to_out}));
    } else if ((E % 32) == 0) {
        const int n_wgs = M * (E / 32);
        const size_t wg = static_cast<size_t>(top_k);
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * wg, wg),
            MoeDownReduceXeBit4EsimdKernel<32, 1>{W_down, act_rot, exp_ids, exp_wts, out, exp_b, u_off, d_off,
                                                  M, top_k, E, FF_exp, n_urows, exp_lo, exp_hi, add_to_out}));
    } else {
        const int n_wgs = M * (E / 16);
        const size_t wg = static_cast<size_t>(top_k);
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * wg, wg),
            MoeDownReduceXeBit4EsimdKernel<16, 1>{W_down, act_rot, exp_ids, exp_wts, out, exp_b, u_off, d_off,
                                                  M, top_k, E, FF_exp, n_urows, exp_lo, exp_hi, add_to_out}));
    }
}

// -----------------------------------------------------------------------------
// 6. Zero-Spill Grouped MoE XeBit4 XMX DPAS Prefill Kernels (M >= 8, grf_size<128>!)
//    Reuses MoeGroupPlan from xe2_gemv.hpp!
//    - MoeGroupedXmxXeBit4Kernel<MT>: FP16 DPAS against 3D XeBit4 expert bank
//    - MoeSwigluFwhtF16EsimdKernel<BLOCK>: Fused SwiGLU + Signed FWHT + FP16 conversion (1 launch!)
// -----------------------------------------------------------------------------
template <int MT>
struct MoeGroupedXmxXeBit4Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    static constexpr int M_TILE = MT * 8;
    static constexpr int SLM_PER_SG = 128;

    const uint8_t* W;
    const sycl::half* P_rot;
    float* Y;
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t exp_bytes;
    size_t u_off;
    size_t d_off;
    int N, K;
    sycl::local_accessor<float, 1> c_slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using MatA = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= d_num_tiles[0]) return;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int n0    = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;
        if (n0 >= N) return;

        const int exp_local = d_tile_exp[tile_id];
        const int row0      = d_tile_start[tile_id];
        const int len       = d_tile_len[tile_id];
        if (len <= 0) return;

        const uint8_t* ew = W + static_cast<size_t>(exp_local) * exp_bytes;
        const uint32_t* q_pack = reinterpret_cast<const uint32_t*>(ew);
        const uint16_t* u_pack = reinterpret_cast<const uint16_t*>(ew + u_off);
        const float*    d_row  = reinterpret_cast<const float*>(ew + d_off);

        const bool col_valid = (n0 + lane < N);
        const int col_n = col_valid ? (n0 + lane) : (N - 1);
        auto gp = [](const sycl::half* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const sycl::half* Pm = P_rot + static_cast<size_t>(row0) * static_cast<size_t>(K);

        MatC tot0, tot1, tot2, tot3, tot4, tot5, tot6, tot7;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else if constexpr (I == 3) return tot3;
            else if constexpr (I == 4) return tot4;
            else if constexpr (I == 5) return tot5;
            else if constexpr (I == 6) return tot6;
            else return tot7;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        MatB mb;
        jm::joint_matrix_fill(sg, mb, static_cast<sycl::half>(0.0f));
        const int n_urows = K / 64;
        const int active_mt = (len + 7) >> 3;
        const size_t N_sz = static_cast<size_t>(N);
        const size_t col_sz = static_cast<size_t>(col_n);

        for (int ur = 0; ur < n_urows; ++ur) {
            const uint16_t uw = u_pack[static_cast<size_t>(ur) * N_sz + col_sz];
            const int r_ur = ur * 8;
            uint32_t w0 = q_pack[static_cast<size_t>(r_ur + 0) * N_sz + col_sz];
            uint32_t w1 = q_pack[static_cast<size_t>(r_ur + 1) * N_sz + col_sz];
            for_const<0, 4>([&](auto g_c) {
                constexpr int g = decltype(g_c)::value;
                const int ug = static_cast<int>((uw >> (4 * g)) & 0xFu) + 1;
                const int r0 = r_ur + g * 2;
                uint32_t w0_next = 0u, w1_next = 0u;
                if constexpr (g < 3) {
                    w0_next = q_pack[static_cast<size_t>(r0 + 2) * N_sz + col_sz];
                    w1_next = q_pack[static_cast<size_t>(r0 + 3) * N_sz + col_sz];
                }
                // 0x6400 packed half2 nibble unpack (0-ULP FP16 MatB in [-128, 112], zero int->half converts!)
                detail::unpack_xebit4_matb_0x6400(sg, mb, w0, w1, ug);

                const int k_off = r0 * 8;
                if constexpr (MT <= 4) {
                    MatA a0, a1, a2, a3;
                    auto get_a = [&](auto idx) -> MatA& {
                        constexpr int I = decltype(idx)::value;
                        if constexpr (I == 0) return a0;
                        else if constexpr (I == 1) return a1;
                        else if constexpr (I == 2) return a2;
                        else return a3;
                    };
                    for_const<0, MT>([&](auto m_c) {
                        constexpr int mi = decltype(m_c)::value;
                        if (mi < active_mt) {
                            jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(mi * 8) * K + k_off), K);
                        }
                    });
                    for_const<0, MT>([&](auto m_c) {
                        constexpr int mi = decltype(m_c)::value;
                        if (mi < active_mt) {
                            MatC& cm = get_tot(m_c);
                            jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                        }
                    });
                } else {
                    for_const<0, MT / 2>([&](auto p_c) {
                        constexpr int p = decltype(p_c)::value;
                        constexpr int m0 = 2 * p;
                        constexpr int m1 = 2 * p + 1;
                        if (m1 < active_mt) {
                            MatA a0, a1;
                            jm::joint_matrix_load(sg, a0, gp(Pm + static_cast<size_t>(m0 * 8) * K + k_off), K);
                            jm::joint_matrix_load(sg, a1, gp(Pm + static_cast<size_t>(m1 * 8) * K + k_off), K);
                            MatC& c0 = get_tot(std::integral_constant<int, m0>{});
                            MatC& c1 = get_tot(std::integral_constant<int, m1>{});
                            jm::joint_matrix_mad(sg, c0, a0, mb, c0);
                            jm::joint_matrix_mad(sg, c1, a1, mb, c1);
                        } else if (m0 < active_mt) {
                            MatA a0;
                            jm::joint_matrix_load(sg, a0, gp(Pm + static_cast<size_t>(m0 * 8) * K + k_off), K);
                            MatC& c0 = get_tot(std::integral_constant<int, m0>{});
                            jm::joint_matrix_mad(sg, c0, a0, mb, c0);
                        }
                    });
                }
                if constexpr (g < 3) {
                    w0 = w0_next;
                    w1 = w1_next;
                }
            });
        }

        const float dr = d_row[col_n];
        for_const<0, MT>([&](auto mt_c) {
            jm::joint_matrix_apply(sg, get_tot(mt_c), [=](float& v) { v *= dr; });
        });

        const bool fast_store = (n0 + 16 <= N) && ((N & 3) == 0);
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            const int r_off = mt * 8;
            if (r_off >= len) return;
            if (fast_store && (r_off + 8 <= len)) {
                jm::joint_matrix_store(
                    sg, get_tot(mt_c),
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        Y + static_cast<size_t>(row0 + r_off) * N + n0),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                if (col_valid) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (r_off + e < len) {
                            Y[static_cast<size_t>(row0 + r_off + e) * N + (n0 + lane)] = c_base[e * 16 + lane];
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

// High-AI 2x-N-tile Grouped MoE Xe2 XMX Kernel for XeBit4 (MT=4, NT_SG=2, NSG=4 => BM=32, BN_WG=128, grf_size<128>!)
// Cuts MatA (P_rot) loads in half, overlaps col0 DPAS with col1 q_pack loads, uses 0x6400 half2 nibble unpack,
// and skips inactive M-slices via uniform active_mt!
struct MoeGroupedXmxXeBit4Nt2Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 4;
    static constexpr int MT = 4;
    static constexpr int M_TILE = 32;
    static constexpr int BN_SG  = 32;
    static constexpr int SLM_PER_SG = 128;

    const uint8_t* W;
    const sycl::half* P_rot;
    float* Y;
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t exp_bytes;
    size_t u_off;
    size_t d_off;
    int N, K;
    sycl::local_accessor<float, 1> c_slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using MatA = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= d_num_tiles[0]) return;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int n0    = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * BN_SG;
        if (n0 >= N) return;

        const int exp_local = d_tile_exp[tile_id];
        const int row0      = d_tile_start[tile_id];
        const int len       = d_tile_len[tile_id];
        if (len <= 0) return;

        const uint8_t* ew = W + static_cast<size_t>(exp_local) * exp_bytes;
        const uint32_t* q_pack = reinterpret_cast<const uint32_t*>(ew);
        const uint16_t* u_pack = reinterpret_cast<const uint16_t*>(ew + u_off);
        const float*    d_row  = reinterpret_cast<const float*>(ew + d_off);

        const size_t N_sz = static_cast<size_t>(N);
        const size_t c0   = static_cast<size_t>(n0 + lane);
        const size_t c1   = static_cast<size_t>(n0 + 16 + lane);
        auto gp = [](const sycl::half* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const sycl::half* Pm = P_rot + static_cast<size_t>(row0) * static_cast<size_t>(K);

        MatC t00, t10, t20, t30, t01, t11, t21, t31;
        jm::joint_matrix_fill(sg, t00, 0.0f); jm::joint_matrix_fill(sg, t10, 0.0f);
        jm::joint_matrix_fill(sg, t20, 0.0f); jm::joint_matrix_fill(sg, t30, 0.0f);
        jm::joint_matrix_fill(sg, t01, 0.0f); jm::joint_matrix_fill(sg, t11, 0.0f);
        jm::joint_matrix_fill(sg, t21, 0.0f); jm::joint_matrix_fill(sg, t31, 0.0f);

        MatB mb;
        jm::joint_matrix_fill(sg, mb, static_cast<sycl::half>(0.0f));
        const int n_urows = K / 64;
        const int active_mt = (len + 7) >> 3;

        for (int ur = 0; ur < n_urows; ++ur) {
            const uint16_t uw0 = u_pack[static_cast<size_t>(ur) * N_sz + c0];
            const uint16_t uw1 = u_pack[static_cast<size_t>(ur) * N_sz + c1];
            const int r_ur = ur * 8;
            for (int g = 0; g < 4; ++g) {
                const int r0 = r_ur + g * 2;
                const int k_off = r0 * 8;
                const int ug0 = static_cast<int>((uw0 >> (4 * g)) & 0xFu) + 1;
                const int ug1 = static_cast<int>((uw1 >> (4 * g)) & 0xFu) + 1;

                const uint32_t w00 = q_pack[static_cast<size_t>(r0 + 0) * N_sz + c0];
                const uint32_t w01 = q_pack[static_cast<size_t>(r0 + 1) * N_sz + c0];
                MatA a0, a1, a2, a3;
                jm::joint_matrix_load(sg, a0, gp(Pm + static_cast<size_t>(0) * K + k_off), K);
                if (active_mt > 1) jm::joint_matrix_load(sg, a1, gp(Pm + static_cast<size_t>( 8) * K + k_off), K);
                if (active_mt > 2) jm::joint_matrix_load(sg, a2, gp(Pm + static_cast<size_t>(16) * K + k_off), K);
                if (active_mt > 3) jm::joint_matrix_load(sg, a3, gp(Pm + static_cast<size_t>(24) * K + k_off), K);

                const uint32_t w10 = q_pack[static_cast<size_t>(r0 + 0) * N_sz + c1];
                const uint32_t w11 = q_pack[static_cast<size_t>(r0 + 1) * N_sz + c1];
                detail::unpack_xebit4_matb_0x6400(sg, mb, w00, w01, ug0);
                jm::joint_matrix_mad(sg, t00, a0, mb, t00);
                if (active_mt > 1) jm::joint_matrix_mad(sg, t10, a1, mb, t10);
                if (active_mt > 2) jm::joint_matrix_mad(sg, t20, a2, mb, t20);
                if (active_mt > 3) jm::joint_matrix_mad(sg, t30, a3, mb, t30);

                detail::unpack_xebit4_matb_0x6400(sg, mb, w10, w11, ug1);
                jm::joint_matrix_mad(sg, t01, a0, mb, t01);
                if (active_mt > 1) jm::joint_matrix_mad(sg, t11, a1, mb, t11);
                if (active_mt > 2) jm::joint_matrix_mad(sg, t21, a2, mb, t21);
                if (active_mt > 3) jm::joint_matrix_mad(sg, t31, a3, mb, t31);
            }
        }

        const float dr0 = d_row[c0];
        const float dr1 = d_row[c1];
        jm::joint_matrix_apply(sg, t00, [=](float& v) { v *= dr0; });
        jm::joint_matrix_apply(sg, t01, [=](float& v) { v *= dr1; });
        if (active_mt > 1) {
            jm::joint_matrix_apply(sg, t10, [=](float& v) { v *= dr0; });
            jm::joint_matrix_apply(sg, t11, [=](float& v) { v *= dr1; });
        }
        if (active_mt > 2) {
            jm::joint_matrix_apply(sg, t20, [=](float& v) { v *= dr0; });
            jm::joint_matrix_apply(sg, t21, [=](float& v) { v *= dr1; });
        }
        if (active_mt > 3) {
            jm::joint_matrix_apply(sg, t30, [=](float& v) { v *= dr0; });
            jm::joint_matrix_apply(sg, t31, [=](float& v) { v *= dr1; });
        }

        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        auto store_tile = [&](MatC& tm, int r_off, int n_col) {
            if (r_off >= len) return;
            if (r_off + 8 <= len) {
                jm::joint_matrix_store(
                    sg, tm,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        Y + static_cast<size_t>(row0 + r_off) * N_sz + n_col),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, tm, c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (r_off + e < len) {
                        Y[static_cast<size_t>(row0 + r_off + e) * N_sz + (n_col + lane)] = c_base[e * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        };
        store_tile(t00,  0, n0); store_tile(t01,  0, n0 + 16);
        store_tile(t10,  8, n0); store_tile(t11,  8, n0 + 16);
        store_tile(t20, 16, n0); store_tile(t21, 16, n0 + 16);
        store_tile(t30, 24, n0); store_tile(t31, 24, n0 + 16);
    }
};

// Fused SwiGLU + Block-128/64 Signed FWHT + FP16 pack directly into P_down for Grouped MoE XMX!
template <int BLOCK>
struct MoeSwigluFwhtF16EsimdKernel {
    const float* gu_work;     // [Mpad, 2 * FF_exp] (gate then up)
    const int8_t* signs;      // [FF_global]
    const int32_t* d_num_tiles;
    sycl::half* out_f16;      // [Mpad, FF_exp]
    int Mpad, FF_exp, n_blks_k, k_sign_off;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= Mpad * n_blks_k) return;

        const int row = gid / n_blks_k;
        const int blk = gid % n_blks_k;
        const int k0  = blk * BLOCK;
        const int active_rows = d_num_tiles[1];
        const size_t dst_off = static_cast<size_t>(row) * static_cast<size_t>(FF_exp) + static_cast<size_t>(k0);

        if (row >= active_rows) {
            es::simd<sycl::half, BLOCK> z = static_cast<sycl::half>(0.0f);
            es::block_store<sycl::half, BLOCK>(out_f16 + dst_off, z, al);
            return;
        }

        const size_t src_base = static_cast<size_t>(row) * static_cast<size_t>(2 * FF_exp) + static_cast<size_t>(k0);
        es::simd<float, BLOCK> gv = es::block_load<float, BLOCK>(gu_work + src_base, al);
        es::simd<float, BLOCK> uv = es::block_load<float, BLOCK>(gu_work + src_base + FF_exp, al);
        es::simd<float, BLOCK> v  = (gv / (1.0f + es::exp(-gv))) * uv;
        es::simd<int8_t, BLOCK> s8 = es::block_load<int8_t, BLOCK>(signs + k_sign_off + k0);
        detail::fwht_inplace_esimd<BLOCK>(v, s8);

        es::simd<sycl::half, BLOCK> vh = es::min(es::max(v, -65504.0f), 65504.0f);
        es::block_store<sycl::half, BLOCK>(out_f16 + dst_off, vh, al);
    }
};

// -----------------------------------------------------------------------------
// 7. Wave-7 Fused FWHT_128 Epilogue & High-BW Decode / Prefill ESIMD Kernels
//    All grf_size<128>, 0 B spill / 0 B private / 0 B scratch, 0-ULP bit-exact!
// -----------------------------------------------------------------------------

// 7a. Fast FP16 -> FP16 grouped gather (reuses P_rot from HcPreGatedMeanFwhtF16 -> 0 FWHT launches!)
inline void launch_xebit4_gather_f16(
    sycl::queue& q,
    const sycl::half* X_f16,    // [M, K]
    const int32_t* d_sorted_tok,// [active_pairs]
    const int32_t* d_num_tiles, // [1] = active_pairs
    sycl::half* out_f16,        // [Mpad, K]
    int Mpad, int K
) {
    constexpr int SG = 16;
    constexpr int WG_SG = 16;
    const int n_blk64 = K / 64; // 64 halfs = 128B per SG (4 halfs/lane = half4!)
    const size_t total_sg = static_cast<size_t>(Mpad) * static_cast<size_t>(n_blk64);
    const size_t num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * SG, WG_SG * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const size_t sg_idx = it.get_group(0) * WG_SG + sg.get_group_linear_id();
            if (sg_idx >= total_sg) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int row  = static_cast<int>(sg_idx / static_cast<size_t>(n_blk64));
            const int blk  = static_cast<int>(sg_idx % static_cast<size_t>(n_blk64));
            const int k0   = blk * 64 + lane * 4;
            const int active_rows = d_num_tiles[1];
            sycl::half* dst = out_f16 + static_cast<size_t>(row) * static_cast<size_t>(K) + k0;
            if (row >= active_rows) {
                *reinterpret_cast<sycl::half4*>(dst) = sycl::half4(static_cast<sycl::half>(0.0f));
                return;
            }
            const int tok = d_sorted_tok[row];
            const sycl::half* src = X_f16 + static_cast<size_t>(tok) * static_cast<size_t>(K) + k0;
            *reinterpret_cast<sycl::half4*>(dst) = *reinterpret_cast<const sycl::half4*>(src);
        }
    ));
}

// 7b. Fused Prefill HC Pre-Gated Mean + Block-128 Signed FWHT -> Dual Output (d_cur FP32 + P_rot FP16!)
//     Eliminates 80 FwhtSignEsimdKernel<128, true> prefill launches + 80 global d_cur round-trips!
struct HcPreGatedMeanFwhtF16EsimdKernel {
    const float* xn;         // [M, 4 * E]
    const float* gate;       // [M, 4 * E]
    const int8_t* signs;     // [E]
    float* cur_f32;          // [M, E]
    sycl::half* cur_rot_f16; // [Mpad, E]
    int M, Mpad, E, n_blks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int gid = static_cast<int>(it.get_global_id(0));
        if (gid >= Mpad * n_blks) return;
        const int m   = gid / n_blks;
        const int blk = gid % n_blks;
        const int e0  = blk * 128;
        const size_t dst_off = static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e0);

        if (m >= M) {
            es::simd<sycl::half, 128> z = static_cast<sycl::half>(0.0f);
            es::block_store<sycl::half, 128>(cur_rot_f16 + dst_off, z, al);
            return;
        }

        const size_t base = static_cast<size_t>(m) * (4u * static_cast<size_t>(E)) + static_cast<size_t>(e0);
        es::simd<float, 128> acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t off = base + static_cast<size_t>(s) * static_cast<size_t>(E);
            es::simd<float, 128> gv = es::block_load<float, 128>(gate + off, al);
            es::simd<float, 128> xv = es::block_load<float, 128>(xn + off, al);
            acc += xv * (1.0f / (1.0f + es::exp(-gv)));
        }
        acc *= 0.25f;
        es::block_store<float, 128>(cur_f32 + dst_off, acc, al);

        es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + e0);
        detail::fwht_inplace_esimd<128>(acc, s8);
        es::simd<sycl::half, 128> vh = es::min(es::max(acc, -65504.0f), 65504.0f);
        es::block_store<sycl::half, 128>(cur_rot_f16 + dst_off, vh, al);
    }
};

inline void launch_xebit4_hc_pre_gated_mean_fwht_f16(
    sycl::queue& q, const float* xn, const float* gate, float* cur_f32,
    int M, int Mpad, int E, int had_seed
) {
    const int n_blks = E / 128;
    const int total = Mpad * n_blks;
    constexpr int wg = 8; // Keep ESIMD WG<=8 to avoid Intel NEO IOH per-thread payload rwlock_wrlock cliff!
    const int glob = ((total + wg - 1) / wg) * wg;
    const int8_t* d_signs = xebit4_scratch_pool().get_signs(q, had_seed, E);
    sycl::half* P_rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(Mpad) * static_cast<size_t>(E));
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
        HcPreGatedMeanFwhtF16EsimdKernel{xn, gate, d_signs, cur_f32, P_rot, M, Mpad, E, n_blks}));
}

// 7b2. Wave-8F Fused Prefill ESIMD XMX HC-Up (Q8_0_P, K = hc_lr) + exact Sigmoid + Xn*Gate + Mean/4
//      + Block-128 Signed FWHT -> Dual Output (cur_f32 [M, E] + P_rot FP16 [Mpad, E], zero pad rows).
//      The accumulate body is EsimdXmxHcUpPreMeanKernel's (xe2_gemv.hpp) verbatim, so CurOut is bit-identical to
//      it, and CurRot is the FwhtSignEsimdKernel<128, true> image of CurOut (same fwht_inplace_esimd + clamp).
//      Replaces hc_up GEMM -> d_hc_gate [M, 4E] round trip -> HcPreGatedMeanFwhtF16 on XeBit4 prefill.
//      One WG = WG_N (8) threads = MT*8 (32) rows x 128 columns = exactly one had_block=128 block per row:
//      each thread DPASes an 8x16 tile per mi, the 8 tiles meet in 4 KiB of SLM, and thread ln FWHTs row ln.
//      grf_size<128>: the DPAS loop holds the same live set as EsimdXmxHcUpPreMeanKernel (0 B spill there); the
//      sign vector (2 GRFs) is loaded only after the loop, when g_acc is dead.
template <int MT, int WG_N>
struct EsimdXmxHcUpPreMeanFwhtKernel {
    static_assert(WG_N * 16 == 128, "EsimdXmxHcUpPreMeanFwhtKernel: one WG must span exactly one 128-column FWHT block");
    static_assert(MT >= 1 && MT <= 4, "EsimdXmxHcUpPreMeanFwhtKernel: MT in 1..4 (the 128-GRF budget of the DPAS loop)");
    static constexpr int M_TILE = MT * 8;
    static constexpr uint32_t SLM_BYTES = 8u * 128u * sizeof(float); // 8 rows x 128 cols staging tile
    const uint8_t* W;          // Q8_0_P up: [4E, K] int8 qs + [4E, K/32] fp16 scales
    const sycl::half* P_lo;    // [M, K] FP16 SiLU(lo) left in the XMX scratch by hc_down_inject (emit_up_p1)
    const float* Xn;           // [M, 4E]
    const int8_t* signs;       // [E]
    float* CurOut;             // [M, E]
    sycl::half* CurRot;        // [Mpad, E]
    int E, K, M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init(SLM_BYTES);

        const int gn_i   = static_cast<int>(it.get_group(0));
        const int gm_i   = static_cast<int>(it.get_group(1));
        const int ln     = static_cast<int>(it.get_local_id(0));
        const int e_base = gn_i * (WG_N * 16);
        const int e0     = e_base + ln * 16;
        const int m0     = gm_i * M_TILE;
        // Grid = (E / 128) x (Mpad / M_TILE) with E % 128 == 0 and Mpad % M_TILE == 0, so every e0 < E and every
        // m0 < Mpad: no thread may leave early. The only exit is a whole all-pad tile (m0 >= M is uniform across
        // the WG), which zero-fills its P_rot rows and reaches no barrier.
        if (m0 >= M) {
            const es::simd<hf, 128> z = static_cast<hf>(0.0f);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int mr = m0 + mi * 8 + ln;
                if (mr < Mpad) {
                    es::block_store<hf, 128>(CurRot + static_cast<size_t>(mr) * E + e_base, z, al);
                }
            }
            return;
        }

        const int N = 4 * E;
        const int n_blocks = K / 32;
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* D32 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const unsigned w_surf_w  = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h  = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w  = static_cast<unsigned>(n_blocks * 2) - 1u;
        const unsigned p_surf_w  = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned xn_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned xn_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> sum_acc[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) sum_acc[mi] = 0.0f;

        for (int s = 0; s < 4; ++s) {
            const int n0 = s * E + e0;
            es::simd<float, 128> g_acc[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) g_acc[mi] = 0.0f;

            for (int b0 = 0; b0 < n_blocks; b0 += 8) {
                es::simd<uint32_t, 64> d_tr = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                    D32, d_surf_w, w_surf_h, d_surf_w, b0 >> 1, n0);
                for (int bj = 0; bj < 8; ++bj) {
                    const int b = b0 + bj;
                    es::simd<uint32_t, 128> w_tr = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        W32, w_surf_w, w_surf_h, w_surf_w, b * 8, n0);
                    const es::simd<uint32_t, 16> dp = d_tr.template select<16, 1>((bj >> 1) * 16);
                    es::simd<uint16_t, 16> d16 = ((bj & 1) == 0) ? (dp & 0xFFFFu) : (dp >> 16);
                    const es::simd<hf, 16> dh = d16.template bit_cast_view<hf>();

                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<uint32_t, 64> w4 = w_tr.template select<64, 1>(h * 64);
                        es::simd<hf, 256> b_vnni;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const es::simd<uint32_t, 16> u = w4.template select<16, 1>(w * 16);
                            b_vnni.template select<16, 2>(w * 64 +  0) = es::simd<hf, 16>(es::simd<int8_t, 16>(u & 0xFFu)) * dh;
                            b_vnni.template select<16, 2>(w * 64 +  1) = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 8) & 0xFFu)) * dh;
                            b_vnni.template select<16, 2>(w * 64 + 32) = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 16) & 0xFFu)) * dh;
                            b_vnni.template select<16, 2>(w * 64 + 33) = es::simd<hf, 16>(es::simd<int8_t, 16>(u >> 24)) * dh;
                        }
                        const int k_off = b * 32 + h * 16;
                        es::simd<hf, 128> a_tiles[MT];
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            a_tiles[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                                P_lo, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            g_acc[mi] = xmx::dpas<8, 8, float>(g_acc[mi], b_vnni, a_tiles[mi]);
                        }
                    }
                }
            }
            auto exact_sigmoid64 = [](es::simd<float, 64> x) SYCL_ESIMD_FUNCTION -> es::simd<float, 64> {
                es::simd<float, 64> nx = es::min<float>(es::max<float>(-x, -88.0f), 88.0f);
                es::simd<float, 64> kf = es::rnde<float>(nx * 1.4426950408889634f);
                es::simd<int32_t, 64> ki(kf);
                es::simd<float, 64> r = (nx - kf * 0.693145751953125f) - kf * 1.4286068203094172e-6f;
                es::simd<float, 64> p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f
                    + r * (0.0416666679084301f + r * (0.008333333767950535f
                    + r * (0.0013888889225199819f + r * 0.00019841270113829523f))))));
                es::simd<uint32_t, 64> sc = es::simd<uint32_t, 64>((ki + 127) << 23);
                es::simd<float, 64> ex = p * sc.bit_cast_view<float>();
                ex.merge(0.0f, -x < -88.0f);
                es::simd<float, 64> one = 1.0f;
                es::simd<float, 64> denom = one + ex;
                es::simd<float, 64> y = es::inv(denom);
                y = y + y * (one - denom * y);
                y.merge(0.0f, -x > 88.0f);
                return y;
            };
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 128> xnv = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    Xn, xn_surf_w, xn_surf_h, xn_surf_w, n0, m0 + mi * 8);
                es::simd<float, 128> sig;
                sig.template select<64, 1>(0)  = exact_sigmoid64(g_acc[mi].template select<64, 1>(0));
                sig.template select<64, 1>(64) = exact_sigmoid64(g_acc[mi].template select<64, 1>(64));
                sum_acc[mi] += xnv * sig;
            }
        }

        // Epilogue: every thread of the WG runs all MT iterations and both barriers of each (no early exit above).
        const unsigned y_surf_w = static_cast<unsigned>(E * 4) - 1u;
        const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;
        const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + e_base);
        const uint32_t slm_col = static_cast<uint32_t>(ln * 16) * static_cast<uint32_t>(sizeof(float));
        const uint32_t slm_row = static_cast<uint32_t>(ln * 128) * static_cast<uint32_t>(sizeof(float));
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            es::simd<float, 128> cv = sum_acc[mi] * 0.25f;
            if (m0 + mi * 8 + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(CurOut, y_surf_w, y_surf_h, y_surf_w, e0, m0 + mi * 8, cv);
            } else {
                for (int r = 0; r < 8; ++r) {
                    const int mr = m0 + mi * 8 + r;
                    if (mr < M) {
                        es::simd<float, 16> rv = cv.template select<16, 1>(r * 16);
                        es::block_store<float, 16>(CurOut + static_cast<size_t>(mr) * E + e0, rv);
                    }
                }
            }
            // Stage this thread's 8x16 tile at SLM [r][ln*16 .. ln*16+15] (8 rows x 128 cols for the WG).
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const es::simd<float, 16> rv = cv.template select<16, 1>(r * 16);
                es::slm_block_store<float, 16>(
                    slm_col + static_cast<uint32_t>(r * 128) * static_cast<uint32_t>(sizeof(float)), rv);
            }
            es::barrier();
            // Thread ln owns row mr: FWHT its full 128-column block (rows M..Mpad-1 get +0.0, as in
            // HcPreGatedMeanFwhtF16EsimdKernel, so a ragged M leaves a clean P_rot).
            const int mr = m0 + mi * 8 + ln;
            if (mr < Mpad) {
                hf* dst = CurRot + static_cast<size_t>(mr) * E + e_base;
                if (mr < M) {
                    es::simd<float, 128> v = es::slm_block_load<float, 128>(slm_row);
                    detail::fwht_inplace_esimd<128>(v, s8);
                    const es::simd<hf, 128> hv = es::min(es::max(v, -65504.0f), 65504.0f);
                    es::block_store<hf, 128>(dst, hv, al);
                } else {
                    const es::simd<hf, 128> z = static_cast<hf>(0.0f);
                    es::block_store<hf, 128>(dst, z, al);
                }
            }
            if (mi + 1 < MT) es::barrier(); // the next tile overwrites the SLM rows just read
        }
    }
};

// Wave-8F gate. B70_XEBIT4_FUSE_HC_UP_PREFILL (default 1) and B70_ESIMD_XMX (default 1) are process-wide env
// switches; the kernel is on in ALL quality modes (lossless included), like B70_ESIMD_HC_UP_BF16 (default 1):
// both use exact_sigmoid64 (<= 1 ULP of IEEE). Live: next_tok=791 identical on P2048 and ragged P2000,
// -17.3 ms prefill on 1x, -12..-19 ms on 4x. B70_XEBIT4_FUSE_HC_UP_PREFILL=0 restores hc_up GEMM +
// HcPreGatedMeanFwhtF16 (the pre-Wave-8F lossless path).
inline bool xebit4_hc_up_fwht_prefill_enabled() noexcept {
    static const bool env_on = env_flag("B70_ESIMD_XMX", true) && env_flag("B70_XEBIT4_FUSE_HC_UP_PREFILL", true);
    return env_on;
}

inline bool xebit4_hc_up_fwht_prefill_shape_ok(int E, int hc_lr, int M) noexcept {
    return M >= 33 && E >= 128 && (E % 128) == 0 && hc_lr >= 256 && (hc_lr % 256) == 0;
}

// P_lo: FP16 SiLU(lo) [M, hc_lr], read in place (no copy). Writes cur_f32 [M, E] and the rotated FP16 P_rot
// [xebit4_xmx_mpad(M), E] in the XeBit4 rotation scratch, exactly where launch_xebit4_gemm(reuse_rot=true) reads.
// Returns false (nothing launched) when the shape or a 64-byte alignment does not fit.
inline bool launch_xebit4_esimd_xmx_hc_up_pre_mean_fwht(
    sycl::queue& q, const uint8_t* W, const sycl::half* P_lo, const float* Xn,
    float* cur_f32, int E, int hc_lr, int M, int had_seed
) {
    if (!xebit4_hc_up_fwht_prefill_shape_ok(E, hc_lr, M)) return false;
    auto aligned64 = [](const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; };
    const size_t N = static_cast<size_t>(4) * static_cast<size_t>(E);
    if (!aligned64(W) || !aligned64(W + N * static_cast<size_t>(hc_lr)) || !aligned64(P_lo) ||
        !aligned64(Xn) || !aligned64(cur_f32)) {
        return false;
    }
    const int mpad_xe = xebit4_xmx_mpad(M);
    const int8_t* d_signs = xebit4_scratch_pool().get_signs(q, had_seed, E);
    sycl::half* P_rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(mpad_xe) * static_cast<size_t>(E));
    if (!aligned64(P_rot)) return false;

    constexpr int MT = 4;
    constexpr int WG_N = 8; // WG = 8 threads: under the TP>1 NEO IOH cliff (ESIMD WG <= 8)
    using Kern = EsimdXmxHcUpPreMeanFwhtKernel<MT, WG_N>;
    const int gm = mpad_xe / Kern::M_TILE;   // mpad_xe is a multiple of 32 = M_TILE
    const int gn = E / (WG_N * 16);
    prof_emit(q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * WG_N, static_cast<size_t>(gm)),
                          sycl::range<2>(WG_N, 1u)),
        Kern{W, P_lo, Xn, d_signs, cur_f32, P_rot, E, hc_lr, M, mpad_xe}));
    return true;
}

// 7c. Fused Decode HC Up (Q8_0_P, hc=4, hc_lr=256) + Pre-Gated Mean + Block-128 Signed FWHT (M=1..6)
//     1 WG = 1 (m, blk) Hadamard block of 128 cols -> 16*M WGs x WG_TH threads (WG_TH=16 on 1x, WG_TH=8 on TP>1
//     to eliminate NEO IOH rwlock skew!), dual-stores cur_f32 + cur_rot!
// Wave-8C: M_CONST = 7..8 (verify only) accumulate in two static row groups
// (4 + M_CONST-4) with the same per-row arithmetic, compile in the wide GRF and
// run with WG_TH <= 32 (the 256-GRF work-group limit). Each e is computed by
// one thread, so WG_TH does not change any row's bits.
template <int M_CONST, int WG_TH>
struct HcUpPreMeanFwhtQ8PEsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8 && M_CONST <= WG_TH, "HcUpPreMeanFwhtQ8PEsimdKernel: 1 <= M_CONST <= min(8, WG_TH)");
    static_assert(M_CONST <= 6 || WG_TH <= 32, "HcUpPreMeanFwhtQ8PEsimdKernel: wide-GRF instantiations need WG_TH <= 32");
    const uint8_t* W_up;
    const float* lo;
    const float* xn;
    const int8_t* signs;
    float* cur_out;
    float* cur_rot;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 6)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init(static_cast<uint32_t>(M_CONST * 128 * sizeof(float)));

        const int blk    = static_cast<int>(it.get_group(0));
        const int lid    = static_cast<int>(it.get_local_id(0)); // 0..WG_TH-1
        const int e_base = blk * 128;
        const size_t total_n = static_cast<size_t>(4) * static_cast<size_t>(E);
        const uint8_t* qs_base = W_up;
        const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W_up + total_n * 256u);

        constexpr int N_ITERS = 128 / WG_TH;
        if constexpr (M_CONST == 1) {
            es::simd<float, 64> lo0 = es::block_load<float, 64>(lo +   0, al);
            es::simd<float, 64> lo1 = es::block_load<float, 64>(lo +  64, al);
            es::simd<float, 64> lo2 = es::block_load<float, 64>(lo + 128, al);
            es::simd<float, 64> lo3 = es::block_load<float, 64>(lo + 192, al);

            auto dot128 = [&](es::simd<uint32_t, 32>& qw, const es::simd<float, 8>& df, int off_d,
                              es::simd<float, 64>& la, es::simd<float, 64>& lb) SYCL_ESIMD_FUNCTION -> es::simd<float, 32> {
                auto cb = qw.bit_cast_view<int8_t>();
                es::simd<float, 32> a = (es::simd<float, 32>(cb.template select<32, 1>( 0)) * float(df[off_d + 0])) * la.template select<32, 1>( 0);
                a += (es::simd<float, 32>(cb.template select<32, 1>(32)) * float(df[off_d + 1])) * la.template select<32, 1>(32);
                a += (es::simd<float, 32>(cb.template select<32, 1>(64)) * float(df[off_d + 2])) * lb.template select<32, 1>( 0);
                a += (es::simd<float, 32>(cb.template select<32, 1>(96)) * float(df[off_d + 3])) * lb.template select<32, 1>(32);
                return a;
            };

            #pragma nounroll
            for (int iter = 0; iter < N_ITERS; ++iter) {
                const int local_e = iter * WG_TH + lid;
                const int e = e_base + local_e;
                const size_t r0 = static_cast<size_t>(0 * E + e);
                const size_t r1 = static_cast<size_t>(1 * E + e);
                const size_t r2 = static_cast<size_t>(2 * E + e);
                const size_t r3 = static_cast<size_t>(3 * E + e);
                es::simd<uint16_t, 8> du0 = es::block_load<uint16_t, 8>(ds_base + r0 * 8u, al);
                es::simd<uint16_t, 8> du1 = es::block_load<uint16_t, 8>(ds_base + r1 * 8u, al);
                es::simd<uint16_t, 8> du2 = es::block_load<uint16_t, 8>(ds_base + r2 * 8u, al);
                es::simd<uint16_t, 8> du3 = es::block_load<uint16_t, 8>(ds_base + r3 * 8u, al);
                es::simd<uint32_t, 32> q00 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r0 * 256u), al);
                es::simd<uint32_t, 32> q10 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r1 * 256u), al);
                es::simd<uint32_t, 32> q20 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r2 * 256u), al);
                es::simd<uint32_t, 32> q30 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r3 * 256u), al);

                const es::simd<float, 8> df0 = es::simd<sycl::half, 8>(du0.bit_cast_view<sycl::half>());
                const es::simd<float, 8> df1 = es::simd<sycl::half, 8>(du1.bit_cast_view<sycl::half>());
                const es::simd<float, 8> df2 = es::simd<sycl::half, 8>(du2.bit_cast_view<sycl::half>());
                const es::simd<float, 8> df3 = es::simd<sycl::half, 8>(du3.bit_cast_view<sycl::half>());

                es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r0 * 256u + 128u), al);
                es::simd<uint32_t, 32> q11 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r1 * 256u + 128u), al);
                es::simd<uint32_t, 32> q21 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r2 * 256u + 128u), al);
                es::simd<uint32_t, 32> q31 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r3 * 256u + 128u), al);

                const float g0 = es::reduce<float>(dot128(q00, df0, 0, lo0, lo1) + dot128(q01, df0, 4, lo2, lo3), std::plus<>{});
                const float g1 = es::reduce<float>(dot128(q10, df1, 0, lo0, lo1) + dot128(q11, df1, 4, lo2, lo3), std::plus<>{});
                const float g2 = es::reduce<float>(dot128(q20, df2, 0, lo0, lo1) + dot128(q21, df2, 4, lo2, lo3), std::plus<>{});
                const float g3 = es::reduce<float>(dot128(q30, df3, 0, lo0, lo1) + dot128(q31, df3, 4, lo2, lo3), std::plus<>{});
                const float s0 = xn[r0] * (1.0f / (1.0f + es::exp(-g0)));
                const float s1 = __builtin_fmaf(xn[r1], 1.0f / (1.0f + es::exp(-g1)), s0);
                const float s2 = __builtin_fmaf(xn[r2], 1.0f / (1.0f + es::exp(-g2)), s1);
                const float outv = __builtin_fmaf(xn[r3], 1.0f / (1.0f + es::exp(-g3)), s2) * 0.25f;
                cur_out[e] = outv;
                es::slm_scalar_store<float>(static_cast<uint32_t>(local_e * sizeof(float)), outv);
            }
        } else {
            // M=2..6: M-batched weight reuse (reads W_up ONCE for all M_CONST tokens, 0-ULP bit-exact with M=1!)
            #pragma nounroll
            for (int iter = 0; iter < N_ITERS; ++iter) {
                const int local_e = iter * WG_TH + lid;
                const int e = e_base + local_e;

                if constexpr (M_CONST >= 7) {
                    // Wave-8C verify widths: ESIMD stays at 128 GRFs. Keep packed weights (q0,q1,df = 5 GRFs)
                    // live for 1x DRAM weight read, iterate m with #pragma nounroll using the ALREADY-allocated
                    // FWHT SLM slot (m*128 + local_e) to hold running sum[m] -> PROVEN 0 B spill, 0 extra SLM!
                    #pragma nounroll
                    for (int s = 0; s < 4; ++s) {
                        const size_t row = static_cast<size_t>(s * E + e);
                        es::simd<uint16_t, 8> d_u16 = es::block_load<uint16_t, 8>(ds_base + row * 8u, al);
                        const es::simd<float, 8> df = es::simd<sycl::half, 8>(d_u16.bit_cast_view<sycl::half>());
                        es::simd<uint32_t, 32> q0 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + row * 256u), al);
                        es::simd<uint32_t, 32> q1 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + row * 256u + 128u), al);
                        auto cb0 = q0.bit_cast_view<int8_t>();
                        auto cb1 = q1.bit_cast_view<int8_t>();
                        #pragma nounroll
                        for (int m = 0; m < M_CONST; ++m) {
                            const float* lom = lo + static_cast<size_t>(m) * 256u;
                            es::simd<float, 32> a0 = es::simd<float, 32>(cb0.template select<32, 1>(0)) * float(df[0]) * es::block_load<float, 32>(lom + 0, al);
                            a0 += es::simd<float, 32>(cb0.template select<32, 1>(32)) * float(df[1]) * es::block_load<float, 32>(lom + 32, al);
                            a0 += es::simd<float, 32>(cb0.template select<32, 1>(64)) * float(df[2]) * es::block_load<float, 32>(lom + 64, al);
                            a0 += es::simd<float, 32>(cb0.template select<32, 1>(96)) * float(df[3]) * es::block_load<float, 32>(lom + 96, al);
                            es::simd<float, 32> a1 = es::simd<float, 32>(cb1.template select<32, 1>(0)) * float(df[4]) * es::block_load<float, 32>(lom + 128, al);
                            a1 += es::simd<float, 32>(cb1.template select<32, 1>(32)) * float(df[5]) * es::block_load<float, 32>(lom + 160, al);
                            a1 += es::simd<float, 32>(cb1.template select<32, 1>(64)) * float(df[6]) * es::block_load<float, 32>(lom + 192, al);
                            a1 += es::simd<float, 32>(cb1.template select<32, 1>(96)) * float(df[7]) * es::block_load<float, 32>(lom + 224, al);
                            const float gv = es::reduce<float>(a0 + a1, std::plus<>{});
                            const float xv = xn[static_cast<size_t>(m) * total_n + row];
                            const float sg = 1.0f / (1.0f + es::exp(-gv));
                            const uint32_t slm_off = static_cast<uint32_t>((m * 128 + local_e) * sizeof(float));
                            float acc_s;
                            if (s == 0) acc_s = xv * sg;
                            else        acc_s = __builtin_fmaf(xv, sg, es::slm_scalar_load<float>(slm_off));
                            if (s == 3) {
                                const float outv = acc_s * 0.25f;
                                cur_out[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e)] = outv;
                                es::slm_scalar_store<float>(slm_off, outv);
                            } else {
                                es::slm_scalar_store<float>(slm_off, acc_s);
                            }
                        }
                    }
                } else {
                float sum[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) sum[m] = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const size_t row = static_cast<size_t>(s * E + e);
                    es::simd<uint16_t, 8> d_u16 = es::block_load<uint16_t, 8>(ds_base + row * 8u, al);
                    const es::simd<float, 8> df = es::simd<sycl::half, 8>(d_u16.bit_cast_view<sycl::half>());
                    es::simd<uint32_t, 32> q0 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + row * 256u), al);
                    es::simd<uint32_t, 32> q1 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + row * 256u + 128u), al);
                    // Six rows at once spill the dot accumulators. Keep the packed
                    // weights live across triplets and keep sum[] indices static.
                    constexpr int ROWS = (M_CONST == 6) ? 3 : M_CONST;
                    auto accumulate_rows = [&](int first) SYCL_ESIMD_FUNCTION {
                        es::simd<float, 32> a0[ROWS];
                        es::simd<float, 32> a1[ROWS];
                        {
                            auto cb0 = q0.bit_cast_view<int8_t>();
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const es::simd<float, 32> wfd = es::simd<float, 32>(cb0.template select<32, 1>(j * 32)) * float(df[j]);
                                const int k_off = j * 32;
                                #pragma unroll
                                for (int m = 0; m < ROWS; ++m) {
                                    const es::simd<float, 32> lv = es::block_load<float, 32>(lo + static_cast<size_t>(first + m) * 256u + k_off, al);
                                    if (j == 0) a0[m] = wfd * lv;
                                    else        a0[m] += wfd * lv;
                                }
                            }
                        }
                        {
                            auto cb1 = q1.bit_cast_view<int8_t>();
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const es::simd<float, 32> wfd = es::simd<float, 32>(cb1.template select<32, 1>(j * 32)) * float(df[4 + j]);
                                const int k_off = (4 + j) * 32;
                                #pragma unroll
                                for (int m = 0; m < ROWS; ++m) {
                                    const es::simd<float, 32> lv = es::block_load<float, 32>(lo + static_cast<size_t>(first + m) * 256u + k_off, al);
                                    if (j == 0) a1[m] = wfd * lv;
                                    else        a1[m] += wfd * lv;
                                }
                            }
                        }
                        #pragma unroll
                        for (int m = 0; m < ROWS; ++m) {
                            const float gv = es::reduce<float>(a0[m] + a1[m], std::plus<>{});
                            const float xv = xn[static_cast<size_t>(first + m) * total_n + row];
                            const float sg = 1.0f / (1.0f + es::exp(-gv));
                            if constexpr (M_CONST == 6) {
                                if (first == 0) {
                                    if (s == 0) sum[m] = xv * sg;
                                    else        sum[m] = __builtin_fmaf(xv, sg, sum[m]);
                                } else {
                                    if (s == 0) sum[ROWS + m] = xv * sg;
                                    else        sum[ROWS + m] = __builtin_fmaf(xv, sg, sum[ROWS + m]);
                                }
                            } else {
                                if (s == 0) sum[m] = xv * sg;
                                else        sum[m] = __builtin_fmaf(xv, sg, sum[m]);
                            }
                        }
                    };
                    if constexpr (M_CONST == 6) {
                        #pragma nounroll
                        for (int first = 0; first < M_CONST; first += ROWS) accumulate_rows(first);
                    } else {
                        accumulate_rows(0);
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float outv = sum[m] * 0.25f;
                    cur_out[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e)] = outv;
                    es::slm_scalar_store<float>(static_cast<uint32_t>((m * 128 + local_e) * sizeof(float)), outv);
                }
                }  // M_CONST <= 6
            }
        }
        es::barrier();
        // Parallel FWHT_128 across all M_CONST tokens simultaneously (M_CONST <= 8 <= WG_TH)!
        if (lid < M_CONST) {
            const int m = lid;
            es::simd<float, 128> v = es::slm_block_load<float, 128>(static_cast<uint32_t>(m * 128 * sizeof(float)));
            es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + e_base);
            detail::fwht_inplace_esimd<128>(v, s8);
            es::block_store<float, 128>(cur_rot + static_cast<size_t>(m) * static_cast<size_t>(E) + e_base, v, al);
        }
    }
};

// 7c2. Wave-8F high-M (M = 6..8, E = 2048) HC Up + Pre-Gated Mean, Kimi K3.1 Pro drop-in (kimi_w8f_hcup.md).
//      Two interleaved row halves per e (rows 0..3 and 4..M-1) reuse the M<=4 register schedule: one launch,
//      2*E work-items, WG = 8, grf_size<128>, no SLM. Per-row arithmetic is the M=1 order of
//      HcUpPreMeanQ8PEsimdKernel (dot128 halves, reduce, 1/(1+exp(-g)), fmaf chain over s, *0.25f):
//      0-ULP memcmp parity vs M=1 on Card 4 (4 trials, M=1..8), AOT 0 B spill/private/scratch.
//      Cold 81-buffer HC Up M=6/7/8: 1.18x/1.25x/1.28x; with the split FWHT below: 2.04x/3.08x/3.22x.
namespace hcup_w8f {

constexpr int E = 2048;
constexpr int N = 4 * E;
constexpr int WG = 8;

template <int ROWS>
SYCL_ESIMD_FUNCTION inline void paired_rows(
    const uint8_t* W_up, const float* lo, const float* xn, float* cur_out,
    int first, int e
) {
    namespace es = sycl::ext::intel::esimd;
    constexpr auto al = es::properties{es::alignment<16>};
    const uint8_t* qs_base = W_up;
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(
        W_up + static_cast<size_t>(N) * 256u);

    float sum[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) sum[m] = 0.0f;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = static_cast<size_t>(s * E + e);
        es::simd<uint16_t, 8> d_u16 =
            es::block_load<uint16_t, 8>(ds_base + row * 8u, al);
        const es::simd<float, 8> df =
            es::simd<sycl::half, 8>(d_u16.bit_cast_view<sycl::half>());
        es::simd<uint32_t, 32> q0 = es::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(qs_base + row * 256u), al);
        es::simd<uint32_t, 32> q1 = es::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(qs_base + row * 256u + 128u), al);

        es::simd<float, 32> a0[ROWS];
        es::simd<float, 32> a1[ROWS];
        {
            auto cb0 = q0.bit_cast_view<int8_t>();
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const es::simd<float, 32> wfd =
                    es::simd<float, 32>(cb0.template select<32, 1>(j * 32)) *
                    float(df[j]);
                const int k_off = j * 32;
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const es::simd<float, 32> lv = es::block_load<float, 32>(
                        lo + static_cast<size_t>(first + m) * 256u + k_off, al);
                    if (j == 0) a0[m] = wfd * lv;
                    else        a0[m] += wfd * lv;
                }
            }
        }
        {
            auto cb1 = q1.bit_cast_view<int8_t>();
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const es::simd<float, 32> wfd =
                    es::simd<float, 32>(cb1.template select<32, 1>(j * 32)) *
                    float(df[4 + j]);
                const int k_off = (4 + j) * 32;
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const es::simd<float, 32> lv = es::block_load<float, 32>(
                        lo + static_cast<size_t>(first + m) * 256u + k_off, al);
                    if (j == 0) a1[m] = wfd * lv;
                    else        a1[m] += wfd * lv;
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            const float gv = es::reduce<float>(a0[m] + a1[m], std::plus<>{});
            const float xv = xn[static_cast<size_t>(first + m) * N + row];
            const float sg = 1.0f / (1.0f + es::exp(-gv));
            if (s == 0) sum[m] = xv * sg;
            else        sum[m] = __builtin_fmaf(xv, sg, sum[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS; ++m)
        cur_out[static_cast<size_t>(first + m) * E + e] = sum[m] * 0.25f;
}

} // namespace hcup_w8f

// High-M replacement for the HcUpPreMeanQ8PEsimdKernel M=6..8 branch (E == hcup_w8f::E only).
template <int M_CONST>
struct HcUpPreMeanQ8PPairedEsimdKernel {
    static_assert(M_CONST >= 6 && M_CONST <= 8, "HcUpPreMeanQ8PPairedEsimdKernel: M_CONST 6..8");
    const uint8_t* W_up;
    const float* lo;
    const float* xn;
    float* cur_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_id(0));
        const int e = gid >> 1;
        const int half = gid & 1;
        if (half == 0) {
            hcup_w8f::paired_rows<4>(W_up, lo, xn, cur_out, 0, e);
        } else {
            hcup_w8f::paired_rows<M_CONST - 4>(W_up, lo, xn, cur_out, 4, e);
        }
    }
};

// High-M second stage for the XeBit4 HC Up + FWHT launcher: reads the completed cur_out and applies the
// unchanged M=1 detail::fwht_inplace_esimd<128> + sign order, so cur_rot keeps the fused kernel's bits.
template <int M_CONST>
struct HcUpFwhtOnlyQ8PEsimdKernel {
    static_assert(M_CONST >= 6 && M_CONST <= 8, "HcUpFwhtOnlyQ8PEsimdKernel: M_CONST 6..8");
    const float* cur_out;
    const int8_t* signs;
    float* cur_rot;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        constexpr int N_BLKS = hcup_w8f::E / 128;
        const int gid = static_cast<int>(it.get_global_id(0));
        const int m = gid / N_BLKS;
        const int blk = gid % N_BLKS;
        const int e0 = blk * 128;
        const size_t off = static_cast<size_t>(m) * hcup_w8f::E + e0;
        es::simd<float, 128> v = es::block_load<float, 128>(cur_out + off, al);
        es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + e0);
        detail::fwht_inplace_esimd<128>(v, s8);
        es::block_store<float, 128>(cur_rot + off, v, al);
    }
};

// Two launches on the engine's in-order queue (DeviceContext::make_queue_props: always in_order, optionally
// discard_events), so the FWHT stage is ordered after HC Up without an event; the caller checks q.is_in_order().
template <int MC>
inline void launch_hcup_fwht_split_w8f(
    sycl::queue& q, const uint8_t* W_up, const float* lo_c,
    const float* xn_c, const int8_t* signs, float* out_c, float* rot_c
) {
    static_assert(MC >= 6 && MC <= 8, "launch_hcup_fwht_split_w8f: MC 6..8");
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(2 * hcup_w8f::E, hcup_w8f::WG),
        HcUpPreMeanQ8PPairedEsimdKernel<MC>{W_up, lo_c, xn_c, out_c}));
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(MC * (hcup_w8f::E / 128), hcup_w8f::WG),
        HcUpFwhtOnlyQ8PEsimdKernel<MC>{out_c, signs, rot_c}));
}

inline bool launch_xebit4_hc_up_pre_mean_fwht_q8p(
    sycl::queue& q, const uint8_t* W_up, const float* lo, const float* xn,
    float* cur_out, int E, int M, int had_seed
) {
    // 0 = disabled (TP>1 default: 2048-thread WG=8 M-batched HcUpPreMeanQ8P [392 GB/s] + WG=8 FWHT!),
    // 2 = fuse M>=1 (TP=1 default: WG=64 M-batched, 0-ULP identical across M=1..6!)
    static const int fuse_hc = env_int("B70_XEBIT4_FUSE_HC_FWHT", -1);
    const bool mgpu = xebit4_is_multi_gpu();
    const int eff_fuse = (fuse_hc >= 0) ? fuse_hc : (mgpu ? 0 : 2);
    // Wave-8B VerifyScope: in verify mode the decision follows M=1 (dispatch_m), so M_ver = 7..8
    // never falls back to a different family than serial decode. Wave-8C: the verify block runs
    // as one chunk of up to 8 rows (B70_VERIFY_CHUNK caps it).
    const bool vmode = ::b70::verify_mode_on();
    if (eff_fuse <= 0 || M <= 0 || (M > 6 && !vmode) || (E % 128) != 0) return false;
    if (::b70::dispatch_m(M) == 1 && eff_fuse < 2) return false;
    if (((reinterpret_cast<uintptr_t>(W_up) & 15u) != 0u) || ((reinterpret_cast<uintptr_t>(lo) & 15u) != 0u)) return false;
    const int8_t* d_signs = xebit4_scratch_pool().get_signs(q, had_seed, E);
    float* X_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(E));
    const size_t n_blks = static_cast<size_t>(E / 128);
    const size_t E_sz = static_cast<size_t>(E);
    // Outside verify mode: chunks of <= 6 rows (unchanged). Wave-8C verify mode:
    // one chunk of up to min(B70_VERIFY_CHUNK, 8) rows (per-e bits are M- and
    // WG_TH-independent, see the kernel).
    const int max_ch = ::b70::verify_chunk_cap(vmode ? ::b70::kVerifyChunkMax : 6, ::b70::kVerifyChunkMax);
    // Wave-8F: M = 6..8 chunks at E = 2048 run paired HC Up + standalone FWHT (two in-order launches, same bits).
    const bool split_w8f = (E == hcup_w8f::E) && q.is_in_order() &&
                           ((reinterpret_cast<uintptr_t>(cur_out) & 15u) == 0u);
    for (int off = 0; off < M;) {
        const int ch = (M - off > max_ch) ? max_ch : (M - off);
        const float* lo_c  = lo + static_cast<size_t>(off) * 256u;
        const float* xn_c  = xn + static_cast<size_t>(off) * 4u * E_sz;
        float* out_c       = cur_out + static_cast<size_t>(off) * E_sz;
        float* rot_c       = X_rot + static_cast<size_t>(off) * E_sz;
        if (split_w8f && ch >= 6) {
            if (ch == 6)      launch_hcup_fwht_split_w8f<6>(q, W_up, lo_c, xn_c, d_signs, out_c, rot_c);
            else if (ch == 7) launch_hcup_fwht_split_w8f<7>(q, W_up, lo_c, xn_c, d_signs, out_c, rot_c);
            else              launch_hcup_fwht_split_w8f<8>(q, W_up, lo_c, xn_c, d_signs, out_c, rot_c);
            off += ch;
            continue;
        }
        auto go = [&](auto m_tag, auto wg_tag) {
            constexpr int MC = decltype(m_tag)::value;
            constexpr int WG = decltype(wg_tag)::value;
            prof_emit(q.parallel_for(sycl::nd_range<1>(n_blks * static_cast<size_t>(WG), static_cast<size_t>(WG)),
                HcUpPreMeanFwhtQ8PEsimdKernel<MC, WG>{W_up, lo_c, xn_c, d_signs, out_c, rot_c, E}));
        };
        auto dispatch_wg = [&](auto wg_tag) {
            if (ch == 1)      go(std::integral_constant<int, 1>{}, wg_tag);
            else if (ch == 2) go(std::integral_constant<int, 2>{}, wg_tag);
            else if (ch == 3) go(std::integral_constant<int, 3>{}, wg_tag);
            else if (ch == 4) go(std::integral_constant<int, 4>{}, wg_tag);
            else if (ch == 5) go(std::integral_constant<int, 5>{}, wg_tag);
            else              go(std::integral_constant<int, 6>{}, wg_tag);
        };
        if (ch >= 7) {
            // Wide-GRF instantiations: WG_TH 8 on TP>1, 32 on TP=1 (64 exceeds the 256-GRF limit).
            if (mgpu) {
                if (ch == 7) go(std::integral_constant<int, 7>{}, std::integral_constant<int, 8>{});
                else         go(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
            } else {
                if (ch == 7) go(std::integral_constant<int, 7>{}, std::integral_constant<int, 32>{});
                else         go(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{});
            }
        } else if (mgpu) {
            dispatch_wg(std::integral_constant<int, 8>{});
        } else {
            dispatch_wg(std::integral_constant<int, 64>{});
        }
        off += ch;
    }
    return true;
}

// 7d. Fused QSA Output Gate (attn * sigmoid(qgate)) + Block-128 Signed FWHT -> FP32 (decode) or FP16 (prefill)!
//     Eliminates 10 FWHT launches/step + 10 global round-trips of d_attn (plus 1 per MTP draft)!
template <bool OUT_F16>
struct MulSigmoidGateFwhtEsimdKernel {
    const float* attn;
    const float* gate;
    const int8_t* signs;
    float* out_f32;
    sycl::half* out_f16;
    int M, Mpad, K, n_blks_k, k_sign_off;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int gid = static_cast<int>(it.get_global_id(0));
        const int total = (OUT_F16 ? Mpad : M) * n_blks_k;
        if (gid >= total) return;

        const int m   = gid / n_blks_k;
        const int blk = gid % n_blks_k;
        const int k0  = blk * 128;
        const size_t off = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k0);

        if constexpr (OUT_F16) {
            if (m >= M) {
                es::simd<sycl::half, 128> z = static_cast<sycl::half>(0.0f);
                es::block_store<sycl::half, 128>(out_f16 + off, z, al);
                return;
            }
        }
        es::simd<float, 128> xv = es::block_load<float, 128>(attn + off, al);
        es::simd<float, 128> gv = es::block_load<float, 128>(gate + off, al);
        es::simd<float, 128> v  = xv * (1.0f / (1.0f + es::exp(-gv)));
        es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + k_sign_off + k0);
        detail::fwht_inplace_esimd<128>(v, s8);

        if constexpr (OUT_F16) {
            es::simd<sycl::half, 128> vh = es::min(es::max(v, -65504.0f), 65504.0f);
            es::block_store<sycl::half, 128>(out_f16 + off, vh, al);
        } else {
            es::block_store<float, 128>(out_f32 + off, v, al);
        }
    }
};

inline void launch_xebit4_mul_sigmoid_gate_fwht(
    sycl::queue& q, const uint8_t* W_wo, const float* attn, const float* gate,
    int M, int K
) {
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W_wo, K);
    const int n_blks_k = K / 128;
    const int8_t* d_signs = xebit4_scratch_pool().get_signs(q, meta.had_seed, meta.had_k_global > 0 ? meta.had_k_global : K);
    static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);
    if (use_xmx && ::b70::dispatch_m(M) >= 8) {
        const int Mpad = xebit4_xmx_mpad(M);
        sycl::half* P_rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(Mpad) * static_cast<size_t>(K));
        const int total = Mpad * n_blks_k;
        const int wg = xebit4_is_multi_gpu() ? 8 : 64;
        const int glob = ((total + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
            MulSigmoidGateFwhtEsimdKernel<true>{attn, gate, d_signs, nullptr, P_rot, M, Mpad, K, n_blks_k, meta.had_k_off}));
    } else {
        float* X_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(K));
        const int total = M * n_blks_k;
        const int wg = xebit4_is_multi_gpu() ? ((total >= 8) ? 8 : 1) : ((total >= 64) ? 64 : ((total >= 16) ? 16 : 1));
        const int glob = ((total + wg - 1) / wg) * wg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
            MulSigmoidGateFwhtEsimdKernel<false>{attn, gate, d_signs, X_rot, nullptr, M, M, K, n_blks_k, meta.had_k_off}));
    }
}

// 7e. 1-Launch Fused QSA Q+K+V Decode GEMV for XeBit4 (M=1..6, NT=32, KS=8, TPW=2 -> 144 WGs, 0 B spill!)
//     Eliminates 20 wk/wv launches/step + eliminates tiny N=512 tail -> 530+ GB/s!
template <int M_CONST, int NT, int KS, int TPW>
struct GemvXeBit4QkvEsimdKernel {
    const uint32_t* qp_q; const uint16_t* up_q; const float* dr_q; float* Y_q; int N_q;
    const uint32_t* qp_k; const uint16_t* up_k; const float* dr_k; float* Y_k; int N_k;
    const uint32_t* qp_v; const uint16_t* up_v; const float* dr_v; float* Y_v; int N_v;
    const float* X_rot;
    int K, n_urows, t_q, t_qk, t_tot;

    // Wave-8C: M_CONST = 7..8 is reached from verify mode only; wide GRF there.
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 6)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int lid  = static_cast<int>(it.get_local_id(0));
        const int lt   = lid / KS;
        const int ks   = lid % KS;
        const int tile = static_cast<int>(it.get_group(0)) * TPW + lt;
        if (tile >= t_tot) return;

        const uint32_t* q_pack;
        const uint16_t* u_pack;
        const float*    d_row;
        float*          Y;
        int N, n0;
        if (tile < t_q) {
            q_pack = qp_q; u_pack = up_q; d_row = dr_q; Y = Y_q; N = N_q; n0 = tile * NT;
        } else if (tile < t_qk) {
            q_pack = qp_k; u_pack = up_k; d_row = dr_k; Y = Y_k; N = N_k; n0 = (tile - t_q) * NT;
        } else {
            q_pack = qp_v; u_pack = up_v; d_row = dr_v; Y = Y_v; N = N_v; n0 = (tile - t_qk) * NT;
        }

        es::simd<float, NT> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        const size_t N_sz = static_cast<size_t>(N);
        for (int ur = ks; ur < n_urows; ur += KS) {
            const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(u_pack + static_cast<size_t>(ur) * N_sz + n0);
            const int r_ur = ur * 8;
            es::simd<uint32_t, NT> qw0 = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(r_ur + 0) * N_sz + n0);
            es::simd<uint32_t, NT> qw1 = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(r_ur + 1) * N_sz + n0);

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug =
                    es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const int k_g = ur * 64 + g * 16;
                es::simd<float, 16> xv[M_CONST];
                float sx[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    xv[m] = es::block_load<float, 16>(X_rot + static_cast<size_t>(m) * K + k_g);
                    sx[m] = es::reduce<float>(xv[m], std::plus<>{});
                }
                es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
                if (g < 3) {
                    const int rn = r_ur + (g + 1) * 2;
                    qw0_n = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(rn + 0) * N_sz + n0);
                    qw1_n = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(rn + 1) * N_sz + n0);
                }
                es::simd<float, NT> gacc[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) gacc[m] = 0.0f;
                {
                    es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gacc[m] += q_lo * static_cast<float>(xv[m][b]);
                            gacc[m] += q_hi * static_cast<float>(xv[m][4 + b]);
                        }
                    }
                }
                {
                    es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gacc[m] += q_lo * static_cast<float>(xv[m][8 + b]);
                            gacc[m] += q_hi * static_cast<float>(xv[m][12 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) acc[m] += (gacc[m] - 8.0f * sx[m]) * ug;
                if (g < 3) { qw0 = qw0_n; qw1 = qw1_n; }
            }
        }

        constexpr uint32_t SLM_BYTES = static_cast<uint32_t>(TPW * KS * M_CONST * NT * sizeof(float));
        es::slm_init(SLM_BYTES);
        const uint32_t base_off = static_cast<uint32_t>((lt * KS + ks) * M_CONST * NT * sizeof(float));
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            es::slm_block_store<float, NT>(base_off + static_cast<uint32_t>(m * NT * sizeof(float)), acc[m]);
        }
        es::barrier();
        if constexpr (KS == 16) {
            if (ks < 4) {
                const int p0 = ks * 4;
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const uint32_t m_off = static_cast<uint32_t>(m * NT * sizeof(float));
                    es::simd<float, NT> s = es::slm_block_load<float, NT>(static_cast<uint32_t>((lt * KS + p0 + 0) * M_CONST * NT * sizeof(float)) + m_off);
                    s += es::slm_block_load<float, NT>(static_cast<uint32_t>((lt * KS + p0 + 1) * M_CONST * NT * sizeof(float)) + m_off);
                    s += es::slm_block_load<float, NT>(static_cast<uint32_t>((lt * KS + p0 + 2) * M_CONST * NT * sizeof(float)) + m_off);
                    s += es::slm_block_load<float, NT>(static_cast<uint32_t>((lt * KS + p0 + 3) * M_CONST * NT * sizeof(float)) + m_off);
                    acc[m] = s;
                }
            }
            es::barrier();
            if (ks < 4 && ks > 0) {
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    es::slm_block_store<float, NT>(static_cast<uint32_t>((lt * KS + ks) * M_CONST * NT * sizeof(float)) + static_cast<uint32_t>(m * NT * sizeof(float)), acc[m]);
                }
            }
            es::barrier();
            if (ks != 0) return;
            #pragma unroll
            for (int t = 1; t < 4; ++t) {
                const uint32_t t_off = static_cast<uint32_t>((lt * KS + t) * M_CONST * NT * sizeof(float));
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc[m] += es::slm_block_load<float, NT>(t_off + static_cast<uint32_t>(m * NT * sizeof(float)));
                }
            }
        } else {
            if (ks != 0) return;
            for (int t = 1; t < KS; ++t) {
                const uint32_t t_off = static_cast<uint32_t>((lt * KS + t) * M_CONST * NT * sizeof(float));
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc[m] += es::slm_block_load<float, NT>(t_off + static_cast<uint32_t>(m * NT * sizeof(float)));
                }
            }
        }

        const es::simd<float, NT> dr = es::block_load<float, NT>(d_row + n0);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            es::block_store<float, NT>(Y + static_cast<size_t>(m) * N_sz + n0, acc[m] * dr);
        }
    }
};

template <int M_CONST>
inline void launch_xebit4_qkv_gemv_m(
    sycl::queue& q,
    const uint8_t* Wq, float* Yq, int Nq,
    const uint8_t* Wk, float* Yk, int Nk,
    const uint8_t* Wv, float* Yv, int Nv,
    const float* X_rot, int K
) {
    constexpr int NT = 32;
    constexpr int TPW = 1;
    const int t_q = Nq / NT, t_qk = t_q + Nk / NT, t_tot = t_qk + Nv / NT;
    const int n_wgs = (t_tot + TPW - 1) / TPW;
    auto launch_ks = [&](auto ks_tag) {
        constexpr int KS = decltype(ks_tag)::value;
        const size_t wg = static_cast<size_t>(TPW * KS);
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * wg, wg),
            GemvXeBit4QkvEsimdKernel<M_CONST, NT, KS, TPW>{
                reinterpret_cast<const uint32_t*>(Wq), reinterpret_cast<const uint16_t*>(Wq + xebit4_u_offset(Nq, K)),
                reinterpret_cast<const float*>(Wq + xebit4_d_offset(Nq, K)), Yq, Nq,
                reinterpret_cast<const uint32_t*>(Wk), reinterpret_cast<const uint16_t*>(Wk + xebit4_u_offset(Nk, K)),
                reinterpret_cast<const float*>(Wk + xebit4_d_offset(Nk, K)), Yk, Nk,
                reinterpret_cast<const uint32_t*>(Wv), reinterpret_cast<const uint16_t*>(Wv + xebit4_u_offset(Nv, K)),
                reinterpret_cast<const float*>(Wv + xebit4_d_offset(Nv, K)), Yv, Nv,
                X_rot, K, K / 64, t_q, t_qk, t_tot
            }));
    };
    if (xebit4_is_multi_gpu()) launch_ks(std::integral_constant<int, 8>{});
    else                       launch_ks(std::integral_constant<int, 16>{});
}

inline void launch_xebit4_qkv_gemv_esimd(
    sycl::queue& q,
    const uint8_t* Wq, float* Yq, int Nq,
    const uint8_t* Wk, float* Yk, int Nk,
    const uint8_t* Wv, float* Yv, int Nv,
    const float* X, int K, int M, bool reuse_rot = false
) {
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(Wq, K);
    float* X_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(K));
    if (!reuse_rot) {
        launch_xebit4_fwht_f32(q, X, X_rot, M, K, meta);
    }
    // Wave-8C: KS depends on the host topology only (16 on TP=1, 8 on TP>1), so
    // verify mode runs the whole block (up to 8 rows) in one launch; outside
    // verify, chunks of <= 6 rows (unchanged).
    const bool vmode = ::b70::verify_mode_on();
    const int max_ch = ::b70::verify_chunk_cap(vmode ? ::b70::kVerifyChunkMax : 6, ::b70::kVerifyChunkMax);
    int off = 0;
    while (off < M) {
        const int rem = (M - off > max_ch) ? max_ch : (M - off);
        const float* xm = X_rot + static_cast<size_t>(off) * static_cast<size_t>(K);
        float* yqm = Yq + static_cast<size_t>(off) * static_cast<size_t>(Nq);
        float* ykm = Yk + static_cast<size_t>(off) * static_cast<size_t>(Nk);
        float* yvm = Yv + static_cast<size_t>(off) * static_cast<size_t>(Nv);
        if (rem >= 8)      { launch_xebit4_qkv_gemv_m<8>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 8; }
        else if (rem == 7) { launch_xebit4_qkv_gemv_m<7>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 7; }
        else if (rem == 6) { launch_xebit4_qkv_gemv_m<6>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 6; }
        else if (rem == 5) { launch_xebit4_qkv_gemv_m<5>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 5; }
        else if (rem == 4) { launch_xebit4_qkv_gemv_m<4>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 4; }
        else if (rem == 3) { launch_xebit4_qkv_gemv_m<3>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 3; }
        else if (rem == 2) { launch_xebit4_qkv_gemv_m<2>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 2; }
        else               { launch_xebit4_qkv_gemv_m<1>(q, Wq, yqm, Nq, Wk, ykm, Nk, Wv, yvm, Nv, xm, K); off += 1; }
    }
}

// 7f. Fused MoE Gate+Up+SwiGLU + Block-128 Signed FWHT Epilogue (M=1..7, NT=32, KS=8, 4 N-tiles/WG = 32 threads/WG!)
//     1 WG = 1 Hadamard block of 128 cols -> 32*M WGs (100% 32-core fill at M=1!), g+1 pipelined,
//     writes pre-rotated act_out directly for MoeDownReduce -> eliminates 40 FWHT launches/step!
template <int NT, int KS>
struct MoeGateUpSwigluFwhtXeBit4EsimdKernel {
    static constexpr int N_TILES_WG = 128 / NT; // 4 when NT=32
    const uint8_t* W_gu;
    const float* X_rot;
    const int32_t* exp_ids;
    const int8_t* signs_dn;
    float* act_rot_out;
    size_t exp_bytes;
    size_t u_off;
    size_t d_off;
    int M, top_k, FF_exp, K, n_urows, exp_lo, exp_hi, k_sign_off;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        // Non-overlapping SLM_FWHT_OFF eliminates read/write race between nt_id=0 reading KS partials and nt_id=2,3 writing sw!
        constexpr uint32_t SLM_RED_BYTES = static_cast<uint32_t>(N_TILES_WG * KS * 2 * NT * sizeof(float));
        constexpr uint32_t SLM_FWHT_OFF  = SLM_RED_BYTES;
        es::slm_init(SLM_RED_BYTES + static_cast<uint32_t>(128 * sizeof(float)));

        const int n_blks  = FF_exp / 128;
        const int wg_id   = static_cast<int>(it.get_group(0));
        const int lid     = static_cast<int>(it.get_local_id(0)); // 0 .. N_TILES_WG*KS - 1
        const int nt_id   = lid / KS; // 0..3
        const int ks      = lid % KS; // 0..7
        const int pair    = wg_id / n_blks;
        const int blk     = wg_id % n_blks;
        const int b0      = blk * 128;
        const int n0      = b0 + nt_id * NT;
        if (pair >= M * top_k) return;

        const int eid = exp_ids[pair];
        const int m   = pair / top_k;
        if (eid < exp_lo || eid >= exp_hi) {
            if (lid == 0) {
                es::simd<float, 128> z = 0.0f;
                es::block_store<float, 128>(act_rot_out + static_cast<size_t>(pair) * FF_exp + b0, z, al);
            }
            return;
        }

        const uint8_t* ew = W_gu + static_cast<size_t>(eid - exp_lo) * exp_bytes;
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(ew);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(ew + u_off);
        const float*    dr = reinterpret_cast<const float*>(ew + d_off);
        const float*    xm = X_rot + static_cast<size_t>(m) * static_cast<size_t>(K);
        const size_t N_gu  = static_cast<size_t>(2 * FF_exp);

        es::simd<float, NT> acc_g = 0.0f;
        es::simd<float, NT> acc_u = 0.0f;

        for (int ur = ks; ur < n_urows; ur += KS) {
            const size_t u_row_base = static_cast<size_t>(ur) * N_gu + n0;
            const es::simd<uint16_t, NT> uw_g = es::block_load<uint16_t, NT>(up + u_row_base);
            const es::simd<uint16_t, NT> uw_u = es::block_load<uint16_t, NT>(up + u_row_base + FF_exp);
            const int r_ur = ur * 8;
            es::simd<uint32_t, NT> qwg0 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 0) * N_gu + n0);
            es::simd<uint32_t, NT> qwg1 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 1) * N_gu + n0);
            es::simd<uint32_t, NT> qwu0 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 0) * N_gu + n0 + FF_exp);
            es::simd<uint32_t, NT> qwu1 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 1) * N_gu + n0 + FF_exp);

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug_g = es::simd<float, NT>((uw_g >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const es::simd<float, NT> ug_u = es::simd<float, NT>((uw_u >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const es::simd<float, 16> xv = es::block_load<float, 16>(xm + ur * 64 + g * 16);
                const float sx = es::reduce<float>(xv, std::plus<>{});

                es::simd<uint32_t, NT> qwg0_n = 0u, qwg1_n = 0u, qwu0_n = 0u, qwu1_n = 0u;
                if (g < 3) {
                    const int rn = r_ur + (g + 1) * 2;
                    const size_t qb0 = static_cast<size_t>(rn + 0) * N_gu + n0;
                    const size_t qb1 = static_cast<size_t>(rn + 1) * N_gu + n0;
                    qwg0_n = es::block_load<uint32_t, NT>(qp + qb0);
                    qwg1_n = es::block_load<uint32_t, NT>(qp + qb1);
                    qwu0_n = es::block_load<uint32_t, NT>(qp + qb0 + FF_exp);
                    qwu1_n = es::block_load<uint32_t, NT>(qp + qb1 + FF_exp);
                }

                es::simd<float, NT> gg = 0.0f;
                {
                    es::simd<uint32_t, NT> lo4 = qwg0 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwg0 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        gg += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[b]);
                        gg += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[4 + b]);
                    }
                }
                {
                    es::simd<uint32_t, NT> lo4 = qwg1 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwg1 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        gg += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[8 + b]);
                        gg += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[12 + b]);
                    }
                }
                acc_g += (gg - 8.0f * sx) * ug_g;

                es::simd<float, NT> gu = 0.0f;
                {
                    es::simd<uint32_t, NT> lo4 = qwu0 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwu0 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        gu += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[b]);
                        gu += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[4 + b]);
                    }
                }
                {
                    es::simd<uint32_t, NT> lo4 = qwu1 & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qwu1 >> 4u) & 0x0F0F0F0Fu;
                    auto lb = lo4.template bit_cast_view<uint8_t>();
                    auto hb = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        gu += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[8 + b]);
                        gu += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[12 + b]);
                    }
                }
                acc_u += (gu - 8.0f * sx) * ug_u;

                if (g < 3) {
                    qwg0 = qwg0_n; qwg1 = qwg1_n;
                    qwu0 = qwu0_n; qwu1 = qwu1_n;
                }
            }
        }

        const uint32_t off = static_cast<uint32_t>((nt_id * KS + ks) * 2 * NT * sizeof(float));
        es::slm_block_store<float, NT>(off, acc_g);
        es::slm_block_store<float, NT>(off + NT * sizeof(float), acc_u);
        es::barrier();

        if (ks == 0) {
            for (int t = 1; t < KS; ++t) {
                const uint32_t to = static_cast<uint32_t>((nt_id * KS + t) * 2 * NT * sizeof(float));
                acc_g += es::slm_block_load<float, NT>(to);
                acc_u += es::slm_block_load<float, NT>(to + NT * sizeof(float));
            }
            const es::simd<float, NT> dg  = es::block_load<float, NT>(dr + n0);
            const es::simd<float, NT> du  = es::block_load<float, NT>(dr + FF_exp + n0);
            const es::simd<float, NT> gv  = acc_g * dg;
            const es::simd<float, NT> uv  = acc_u * du;
            const es::simd<float, NT> sw  = gv * (1.0f / (1.0f + es::exp(-gv))) * uv;
            es::slm_block_store<float, NT>(SLM_FWHT_OFF + static_cast<uint32_t>(nt_id * NT * sizeof(float)), sw);
        }
        es::barrier();

        if (lid == 0) {
            es::simd<float, 128> v = es::slm_block_load<float, 128>(SLM_FWHT_OFF);
            es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs_dn + k_sign_off + b0);
            detail::fwht_inplace_esimd<128>(v, s8);
            es::block_store<float, 128>(act_rot_out + static_cast<size_t>(pair) * FF_exp + b0, v, al);
        }
    }
};

inline bool launch_xebit4_moe_gate_up_act_fwht_esimd(
    sycl::queue& q, const uint8_t* W_gu, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, float* act_rot_out,
    int M, int top_k, int FF_exp, int K, int exp_lo, int exp_hi, bool reuse_rot = false
) {
    const XeBit4PtrMeta meta_dn = XeBit4MetaRegistry::instance().get(W_down, FF_exp);
    // On TP>1, fused 128-col WG has WG=32 (or underfills 32 Xe-cores at FF_exp=128);
    // fall back to MoeGateUpSwigluXeBit4EsimdKernel<32,8> (WG=8, 32*M..64*M WGs -> 100% 32-core fill + minimal NEO skew!).
    // On TP=1 (zero multi-GPU skew), fused <32,8> (WG=32, 32*M WGs) hits peak 568 GB/s in 1 launch!
    // (Wave-8G: the guard lives in xebit4_moe_gu_fused_fwht_ok so the grouped M = 6..8 path picks the same K-split.)
    if (!xebit4_moe_gu_fused_fwht_ok(FF_exp, K, meta_dn)) return false;

    const XeBit4PtrMeta meta_gu = XeBit4MetaRegistry::instance().get(W_gu, K);
    float* X_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(K));
    if (!reuse_rot) {
        launch_xebit4_fwht_f32(q, X, X_rot, M, K, meta_gu);
    }
    const int8_t* d_signs_dn = xebit4_scratch_pool().get_signs(
        q, meta_dn.had_seed, meta_dn.had_k_global > 0 ? meta_dn.had_k_global : FF_exp);
    const int N_gu = 2 * FF_exp;
    const size_t exp_b = xebit4_expert_bytes(N_gu, K);
    const size_t u_off = xebit4_u_offset(N_gu, K);
    const size_t d_off = xebit4_d_offset(N_gu, K);
    const int n_urows  = K / 64;
    const int n_wgs    = M * top_k * (FF_exp / 128);
    constexpr size_t wg = 4u * 8u; // 32 threads/WG (TP=1 peak BW)
    prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wgs) * wg, wg),
        MoeGateUpSwigluFwhtXeBit4EsimdKernel<32, 8>{
            W_gu, X_rot, exp_ids, d_signs_dn, act_rot_out, exp_b, u_off, d_off,
            M, top_k, FF_exp, K, n_urows, exp_lo, exp_hi, meta_dn.had_k_off
        }));
    return true;
}

// 7g. Fused Shared-Expert Down + Parallel In-SLM FWHT_128(act) + In-SLM Sigmoid(dot(x, w_gate)) + Add to p_out!
//     Eliminates 80 decode launches/step (40 FWHT + 40 shexp_gate_add) + 40 global d_shexp_out round-trips!
//     Supports SFF_CONST in {128, 256, 512} (TP=4 / TP=2 / TP=1) with WG = TPW * KS = 8 ALWAYS (2x WGs = full 32-core
//     fill even at sff=128 AND half Intel NEO IOH rwlock skew!), 2 barriers, 0 B spill!
template <int M_CONST, int SFF_CONST>
struct ShexpDownGateAddXeBit4EsimdKernel {
    static constexpr int NT = 16;
    static constexpr int KS = SFF_CONST / 64;   // 8 (512), 4 (256), 2 (128)
    static constexpr int TPW = 8 / KS;          // 1 (512), 2 (256), 4 (128)
    static constexpr int WG = TPW * KS;         // 8 always
    static constexpr int N_BLKS = SFF_CONST / 128; // 4, 2, 1

    const uint32_t* q_pack; // [SFF_CONST/8, E]
    const uint16_t* u_pack; // [SFF_CONST/64, E]
    const float* d_row;     // [E]
    const float* act_in;    // [M_CONST, SFF_CONST]
    const int8_t* signs;    // [K_global]
    const float* x_cur;     // [M_CONST, 2048]
    const float* w_gate;    // [2048] (nullable; if null -> gate = 1.0)
    float* dst;             // [M_CONST, E] (added in-place!)
    int E, k_sign_off;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        // Non-overlapping SLM regions eliminate the mid-kernel reuse barrier (only 2 barriers total!):
        //   [0 .. SLM_DOT_BYTES):                       M_CONST * 16 floats (exact 16 logical gate dot partials!)
        //   [SLM_DOT_BYTES .. SLM_RED_OFF):             M_CONST * SFF_CONST floats (rotated act)
        //   [SLM_RED_OFF .. SLM_RED_OFF+SLM_RED_BYTES): TPW * KS * M_CONST * NT floats (KS reduce)
        constexpr uint32_t SLM_DOT_BYTES = static_cast<uint32_t>(M_CONST * 16 * sizeof(float));
        constexpr uint32_t SLM_ACT_BYTES = static_cast<uint32_t>(M_CONST * SFF_CONST * sizeof(float));
        constexpr uint32_t SLM_RED_OFF   = SLM_DOT_BYTES + SLM_ACT_BYTES;
        constexpr uint32_t SLM_RED_BYTES = static_cast<uint32_t>(TPW * KS * M_CONST * NT * sizeof(float));
        es::slm_init(SLM_RED_OFF + SLM_RED_BYTES);

        const int lid = static_cast<int>(it.get_local_id(0)); // 0..7
        const int lt  = lid / KS; // 0..TPW-1
        const int ks  = lid % KS; // 0..KS-1
        const int n0  = (static_cast<int>(it.get_group(0)) * TPW + lt) * NT;
        if (n0 >= E) return;

        // Wave-9A: issue this thread's whole weight slice (u row + all 8 q rows of its single ur) before the
        // gate-dot / FWHT prep so the DRAM latency overlaps it. Load timing only; the arithmetic is unchanged.
        const int ur = ks;
        const size_t E_sz = static_cast<size_t>(E);
        const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(u_pack + static_cast<size_t>(ur) * E_sz + n0);
        const int r_ur = ur * 8;
        es::simd<uint32_t, NT> qw_all[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            qw_all[r] = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(r_ur + r) * E_sz + n0);

        // 1a. Compute exact 16 logical gate dot partials (8 threads x 2 chunks of 128 floats = 2048!)
        if (w_gate != nullptr) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int p_idx = lid * 2 + c;
                const int e_off = p_idx * 128;
                const es::simd<float, 64> w0 = es::block_load<float, 64>(w_gate + e_off +  0, al);
                const es::simd<float, 64> w1 = es::block_load<float, 64>(w_gate + e_off + 64, al);
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float* xm = x_cur + static_cast<size_t>(m) * static_cast<size_t>(E) + e_off;
                    es::simd<float, 64> p = es::block_load<float, 64>(xm +  0, al) * w0
                                          + es::block_load<float, 64>(xm + 64, al) * w1;
                    const float s = es::reduce<float>(p, std::plus<>{});
                    es::slm_scalar_store<float>(static_cast<uint32_t>((m * 16 + p_idx) * sizeof(float)), s);
                }
            }
        }

        // 1b. Parallel FWHT_128 across ALL N_BLKS * M_CONST blocks using all 8 threads!
        for (int idx = lid; idx < N_BLKS * M_CONST; idx += WG) {
            const int m   = idx / N_BLKS;
            const int blk = idx % N_BLKS;
            const int k0  = blk * 128;
            const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + k_sign_off + k0);
            es::simd<float, 128> v = es::block_load<float, 128>(
                act_in + static_cast<size_t>(m) * static_cast<size_t>(SFF_CONST) + k0, al);
            detail::fwht_inplace_esimd<128>(v, s8);
            es::slm_block_store<float, 128>(
                SLM_DOT_BYTES + static_cast<uint32_t>((m * SFF_CONST + k0) * sizeof(float)), v);
        }
        es::barrier();

        // 2. XeBit4 GEMV reading rotated act directly from SLM (KS == SFF_CONST/64 -> 1 ur per thread!)
        es::simd<float, NT> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> ug =
                es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            const int k_g = ur * 64 + g * 16;
            es::simd<float, 16> xv[M_CONST];
            float sx[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                xv[m] = es::slm_block_load<float, 16>(
                    SLM_DOT_BYTES + static_cast<uint32_t>((m * SFF_CONST + k_g) * sizeof(float)));
                sx[m] = es::reduce<float>(xv[m], std::plus<>{});
            }
            const es::simd<uint32_t, NT> qw0 = qw_all[2 * g + 0];
            const es::simd<uint32_t, NT> qw1 = qw_all[2 * g + 1];
            es::simd<float, NT> gacc[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) gacc[m] = 0.0f;
            {
                es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        gacc[m] += q_lo * static_cast<float>(xv[m][b]);
                        gacc[m] += q_hi * static_cast<float>(xv[m][4 + b]);
                    }
                }
            }
            {
                es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        gacc[m] += q_lo * static_cast<float>(xv[m][8 + b]);
                        gacc[m] += q_hi * static_cast<float>(xv[m][12 + b]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[m] += (gacc[m] - 8.0f * sx[m]) * ug;
        }

        // Write partials to dedicated non-overlapping SLM_RED region -> only 1 reduce barrier!
        const uint32_t base_off = SLM_RED_OFF + static_cast<uint32_t>((lt * KS + ks) * M_CONST * NT * sizeof(float));
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            es::slm_block_store<float, NT>(base_off + static_cast<uint32_t>(m * NT * sizeof(float)), acc[m]);
        }
        es::barrier();
        if (ks != 0) return;

        for (int t = 1; t < KS; ++t) {
            const uint32_t t_off = SLM_RED_OFF + static_cast<uint32_t>((lt * KS + t) * M_CONST * NT * sizeof(float));
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                acc[m] += es::slm_block_load<float, NT>(t_off + static_cast<uint32_t>(m * NT * sizeof(float)));
            }
        }

        const es::simd<float, NT> dr = es::block_load<float, NT>(d_row + n0);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float g_val = 1.0f;
            if (w_gate != nullptr) {
                const es::simd<float, 16> dp = es::slm_block_load<float, 16>(static_cast<uint32_t>(m * 16 * sizeof(float)));
                const float tot = es::reduce<float>(dp, std::plus<>{});
                g_val = 1.0f / (1.0f + es::exp(-tot));
            }
            float* outp = dst + static_cast<size_t>(m) * E_sz + n0;
            const es::simd<float, NT> prev = es::block_load<float, NT>(outp);
            es::block_store<float, NT>(outp, prev + (acc[m] * dr) * g_val);
        }
    }
};

inline bool launch_xebit4_shexp_down_gate_add_esimd(
    sycl::queue& q, const uint8_t* W_down, const float* act_in,
    const float* x_cur, const float* w_gate, float* dst,
    int E, int sff, int M
) {
    // All M=1..8 chunks are supported (and M>8 under VerifyScope via chunking); M=7..8 use the paired 128-GRF path.
    const bool vmode = ::b70::verify_mode_on();
    if (M <= 0 || (M > 8 && !vmode) || E != 2048 || (sff != 512 && sff != 256 && sff != 128)) return false;
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W_down, sff);
    if (meta.had_block != 128) return false;
    const int8_t* d_signs = xebit4_scratch_pool().get_signs(q, meta.had_seed, meta.had_k_global > 0 ? meta.had_k_global : sff);
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W_down);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W_down + xebit4_u_offset(E, sff));
    const float*    dr = reinterpret_cast<const float*>(W_down + xebit4_d_offset(E, sff));
    constexpr size_t wg = 8u;
    const int max_ch = ::b70::verify_chunk_cap(8, ::b70::kVerifyChunkMax);
    // M=7..8 run one exact prep plus paired 128-GRF down tiles for every TP width.
    const bool w8g_ok = w8g_xebit4::shexp_enabled() && w_gate != nullptr && E == 2048 && q.is_in_order();
    for (int off = 0; off < M;) {
        const int ch = (M - off > max_ch) ? max_ch : (M - off);
        const float* act_c = act_in + static_cast<size_t>(off) * static_cast<size_t>(sff);
        const float* xc_c  = x_cur ? (x_cur + static_cast<size_t>(off) * static_cast<size_t>(E)) : nullptr;
        float* dst_c       = dst    + static_cast<size_t>(off) * static_cast<size_t>(E);
        if (w8g_ok && ch >= 7) {
            auto& pool = xebit4_scratch_pool();
            float* act_rot = pool.acquire_w8g_shexp_act_rot(q, static_cast<size_t>(8 * 512));
            float* gate    = pool.acquire_w8g_shexp_gate(q, static_cast<size_t>(8));
            if (ch == 7) {
                w8g_xebit4::launch_shexp_down_w8g<7>(q, W_down, act_c, xc_c, w_gate, dst_c, d_signs, act_rot, gate,
                                                     E, meta.had_k_off, sff);
            } else {
                w8g_xebit4::launch_shexp_down_w8g<8>(q, W_down, act_c, xc_c, w_gate, dst_c, d_signs, act_rot, gate,
                                                     E, meta.had_k_off, sff);
            }
            off += ch;
            continue;
        }
        auto launch_sff = [&](auto sff_tag) {
            constexpr int SFFC = decltype(sff_tag)::value;
            constexpr int TPWC = 8 / (SFFC / 64);
            const size_t n_wgs = static_cast<size_t>(E / (16 * TPWC));
            auto launch_m = [&](auto m_tag) {
                constexpr int MC = decltype(m_tag)::value;
                prof_emit(q.parallel_for(sycl::nd_range<1>(n_wgs * wg, wg),
                    ShexpDownGateAddXeBit4EsimdKernel<MC, SFFC>{qp, up, dr, act_c, d_signs, xc_c, w_gate, dst_c, E, meta.had_k_off}));
            };
            if (ch == 1)      launch_m(std::integral_constant<int, 1>{});
            else if (ch == 2) launch_m(std::integral_constant<int, 2>{});
            else if (ch == 3) launch_m(std::integral_constant<int, 3>{});
            else if (ch == 4) launch_m(std::integral_constant<int, 4>{});
            else if (ch == 5) launch_m(std::integral_constant<int, 5>{});
            else if (ch == 6) launch_m(std::integral_constant<int, 6>{});
            else if (ch == 7) launch_m(std::integral_constant<int, 7>{});
            else              launch_m(std::integral_constant<int, 8>{});
        };
        if (sff == 512)      launch_sff(std::integral_constant<int, 512>{});
        else if (sff == 256) launch_sff(std::integral_constant<int, 256>{});
        else                 launch_sff(std::integral_constant<int, 128>{});
        off += ch;
    }
    return true;
}

} // namespace b70
