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

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b70 {

// -----------------------------------------------------------------------------
// 1. Per-Device Cached Hadamard Sign Vectors & Reusable Rotation Scratch Pool
// -----------------------------------------------------------------------------
struct XeBit4ScratchPool {
    struct DevEntry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        std::map<std::pair<int, int>, int8_t*> signs; // (had_seed, K_global) -> device int8_t[K_global]
        float* x_rot_f32 = nullptr;
        size_t x_rot_f32_cap = 0;
        sycl::half* x_rot_f16 = nullptr;
        size_t x_rot_f16_cap = 0;
        float* ks_buf = nullptr;
        size_t ks_cap = 0;
    };

    std::mutex mu;
    std::vector<DevEntry> entries;

    ~XeBit4ScratchPool() {
        for (auto& e : entries) {
            try { e.q.wait(); } catch (...) {}
            for (auto& kv : e.signs) {
                if (kv.second) { try { sycl::free(kv.second, e.ctx); } catch (...) {} }
            }
            if (e.x_rot_f32) { try { sycl::free(e.x_rot_f32, e.ctx); } catch (...) {} }
            if (e.x_rot_f16) { try { sycl::free(e.x_rot_f16, e.ctx); } catch (...) {} }
            if (e.ks_buf)    { try { sycl::free(e.ks_buf,    e.ctx); } catch (...) {} }
        }
    }

    DevEntry& get_entry_locked(sycl::queue& q) {
        sycl::device dev = q.get_device();
        sycl::context ctx = q.get_context();
        for (auto& e : entries) {
            if (e.dev == dev) {
                if (e.ctx != ctx) {
                    try { e.q.wait(); } catch (...) {}
                    for (auto& kv : e.signs) if (kv.second) sycl::free(kv.second, e.ctx);
                    e.signs.clear();
                    if (e.x_rot_f32) { sycl::free(e.x_rot_f32, e.ctx); e.x_rot_f32 = nullptr; e.x_rot_f32_cap = 0; }
                    if (e.x_rot_f16) { sycl::free(e.x_rot_f16, e.ctx); e.x_rot_f16 = nullptr; e.x_rot_f16_cap = 0; }
                    if (e.ks_buf)    { sycl::free(e.ks_buf,    e.ctx); e.ks_buf    = nullptr; e.ks_cap        = 0; }
                    e.ctx = ctx;
                    e.q = q;
                }
                return e;
            }
        }
        entries.push_back(DevEntry{dev, ctx, q, {}, nullptr, 0, nullptr, 0, nullptr, 0});
        return entries.back();
    }

    const int8_t* get_signs(sycl::queue& q, int had_seed, int K_global) {
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        auto key = std::make_pair(had_seed, K_global);
        auto it = e.signs.find(key);
        if (it != e.signs.end()) return it->second;
        std::vector<int8_t> h_signs = xebit4_generate_signs(K_global, had_seed);
        int8_t* d_s = sycl::malloc_device<int8_t>(static_cast<size_t>(K_global), e.dev, e.ctx);
        if (!d_s) throw std::runtime_error("XeBit4ScratchPool: failed to allocate sign vector");
        q.memcpy(d_s, h_signs.data(), static_cast<size_t>(K_global)).wait();
        e.signs.emplace(key, d_s);
        return d_s;
    }

    float* acquire_rot_f32(sycl::queue& q, size_t need_elems) {
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        if (need_elems > e.x_rot_f32_cap) {
            if (e.x_rot_f32) { q.wait(); sycl::free(e.x_rot_f32, e.ctx); e.x_rot_f32 = nullptr; e.x_rot_f32_cap = 0; }
            e.x_rot_f32 = sycl::malloc_device<float>(need_elems, e.dev, e.ctx);
            if (!e.x_rot_f32) throw std::runtime_error("XeBit4ScratchPool: failed to allocate x_rot_f32");
            e.x_rot_f32_cap = need_elems;
        }
        return e.x_rot_f32;
    }

    sycl::half* acquire_rot_f16(sycl::queue& q, size_t need_elems) {
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        if (need_elems > e.x_rot_f16_cap) {
            if (e.x_rot_f16) { q.wait(); sycl::free(e.x_rot_f16, e.ctx); e.x_rot_f16 = nullptr; e.x_rot_f16_cap = 0; }
            e.x_rot_f16 = sycl::malloc_device<sycl::half>(need_elems, e.dev, e.ctx);
            if (!e.x_rot_f16) throw std::runtime_error("XeBit4ScratchPool: failed to allocate x_rot_f16");
            e.x_rot_f16_cap = need_elems;
        }
        return e.x_rot_f16;
    }

    float* acquire_ks(sycl::queue& q, size_t need_elems) {
        std::lock_guard<std::mutex> lk(mu);
        DevEntry& e = get_entry_locked(q);
        if (need_elems > e.ks_cap) {
            if (e.ks_buf) { q.wait(); sycl::free(e.ks_buf, e.ctx); e.ks_buf = nullptr; e.ks_cap = 0; }
            e.ks_buf = sycl::malloc_device<float>(need_elems, e.dev, e.ctx);
            if (!e.ks_buf) throw std::runtime_error("XeBit4ScratchPool: failed to allocate ks_buf");
            e.ks_cap = need_elems;
        }
        return e.ks_buf;
    }
};

inline XeBit4ScratchPool& xebit4_scratch_pool() {
    static XeBit4ScratchPool pool;
    return pool;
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
    const int wg = (total >= 64) ? 64 : ((total >= 16) ? 16 : 1);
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
    const int wg = 64;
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

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lt  = (KS == 1) ? lid : (lid / KS);
        const int ks  = (KS == 1) ? 0   : (lid % KS);
        const int n0  = (static_cast<int>(it.get_group(0)) * TPW + lt) * NT;
        if (n0 >= N) return;

        es::simd<float, NT> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        for (int ur = ks; ur < n_urows; ur += KS) {
            const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(
                u_pack + static_cast<size_t>(ur) * static_cast<size_t>(N) + n0);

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

                const int r_base = ur * 8 + g * 2;
                const es::simd<uint32_t, NT> qws[2] = {
                    es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(r_base + 0) * static_cast<size_t>(N) + n0),
                    es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(r_base + 1) * static_cast<size_t>(N) + n0)
                };

                es::simd<float, NT> gacc[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) gacc[m] = 0.0f;

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    es::simd<uint32_t, NT> lo4 = qws[sub] & 0x0F0F0F0Fu;
                    es::simd<uint32_t, NT> hi4 = (qws[sub] >> 4u) & 0x0F0F0F0Fu;
                    auto lo_b = lo4.template bit_cast_view<uint8_t>();
                    auto hi_b = hi4.template bit_cast_view<uint8_t>();
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const es::simd<float, NT> q_lo = es::simd<float, NT>(lo_b.template select<NT, 4>(b));
                        const es::simd<float, NT> q_hi = es::simd<float, NT>(hi_b.template select<NT, 4>(b));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            gacc[m] += q_lo * static_cast<float>(xv[m][sub * 8 + b]);
                            gacc[m] += q_hi * static_cast<float>(xv[m][sub * 8 + 4 + b]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc[m] += (gacc[m] - 8.0f * sx[m]) * ug;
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
        es::simd<float, NT> bv = 0.0f;
        if (bias) bv = es::block_load<float, NT>(bias + n0);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            es::simd<float, NT> outv = acc[m] * dr + bv;
            float* dst = Y + static_cast<size_t>(m) * static_cast<size_t>(N) + n0;
            if (add_to_y) outv += es::block_load<float, NT>(dst);
            es::block_store<float, NT>(dst, outv);
        }
    }
};

template <int M_CONST, int NT, int KS, int TPW>
inline void dispatch_gemv_xebit4_cfg(
    sycl::queue& q, const uint32_t* qp, const uint16_t* up, const float* dr,
    const float* X_rot, float* Y, const float* bias, int N, int K, int n_urows, bool add_to_y
) {
    const int n_tiles = N / NT;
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

    if ((N % 32) == 0) {
        if constexpr (M_CONST <= 2) {
            if (N >= 32768) {
                dispatch_gemv_xebit4_cfg<M_CONST, 32, 1, 64>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
                return;
            }
        }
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
    if (n_urows >= 16 && N < 1024) {
        dispatch_gemv_xebit4_cfg<M_CONST, 16, 16, 1>(q, qp, up, dr, X_rot, Y, bias, N, K, n_urows, add_to_y);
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
    int off = 0;
    while (off < M) {
        int rem = M - off;
        const float* xm = X_rot + static_cast<size_t>(off) * static_cast<size_t>(K);
        float* ym       = Y     + static_cast<size_t>(off) * static_cast<size_t>(N);
        if (rem >= 6)      { launch_gemv_xebit4_m_prerotated<6>(q, W, xm, ym, N, K, bias, add_to_y); off += 6; }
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

        MatC tot0, tot1, tot2, tot3;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else return tot3;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        MatB mb;
        jm::joint_matrix_fill(sg, mb, static_cast<sycl::half>(0.0f));

        for (int ur = ur_begin; ur < ur_end; ++ur) {
            const uint16_t uw = u_pack[static_cast<size_t>(ur) * static_cast<size_t>(N) + col_n];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int ug = static_cast<int>((uw >> (4 * g)) & 0xFu) + 1;
                const int r0 = ur * 8 + g * 2;
                const uint32_t w0 = q_pack[static_cast<size_t>(r0 + 0) * static_cast<size_t>(N) + col_n];
                const uint32_t w1 = q_pack[static_cast<size_t>(r0 + 1) * static_cast<size_t>(N) + col_n];

                sycl::half bv[16];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    bv[b]      = static_cast<sycl::half>((static_cast<int>((w0 >> (8 * b))     & 0xFu) - 8) * ug);
                    bv[4 + b]  = static_cast<sycl::half>((static_cast<int>((w0 >> (8 * b + 4)) & 0xFu) - 8) * ug);
                    bv[8 + b]  = static_cast<sycl::half>((static_cast<int>((w1 >> (8 * b))     & 0xFu) - 8) * ug);
                    bv[12 + b] = static_cast<sycl::half>((static_cast<int>((w1 >> (8 * b + 4)) & 0xFu) - 8) * ug);
                }
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](sycl::half& x) { x = bv[ei++]; });

                const int k_off = r0 * 8;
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
            }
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

inline void launch_xebit4_gemm(
    sycl::queue& q, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias = nullptr, bool add_to_y = false,
    bool reuse_rot = false
) {
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W, K);
    static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);

    if (use_xmx && M >= 8 && N >= 16 && (N % 16 == 0) && (K % 64 == 0)) {
        const int Mpad = ((M + 31) / 32) * 32;
        sycl::half* P_rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(Mpad) * static_cast<size_t>(K));
        if (!reuse_rot) {
            launch_xebit4_fwht_f16(q, X, P_rot, M, Mpad, K, meta);
        }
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
            int ks = 1;
            if (N <= 512 && ur_tot >= 16) ks = (ur_tot >= 64) ? 8 : 4;
            if (ks > 1 && (ur_tot % ks) != 0) ks = 1;
            if (ks > 1) {
                launch_gemm_xebit4_xmx_impl<2, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, ks);
            } else if (N >= 1024) {
                launch_gemm_xebit4_xmx_impl<4, 8>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
            } else {
                launch_gemm_xebit4_xmx_impl<4, 4>(q, W, P_rot, Y, N, K, M, bias, add_to_y, 1);
            }
        }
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
        es::slm_init(static_cast<uint32_t>(MAX_SLOTS * KS_DOWN * NT * sizeof(float)));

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

        if (eid >= exp_lo && eid < exp_hi) {
            const uint8_t* ew  = W_down + static_cast<size_t>(eid - exp_lo) * exp_bytes;
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(ew);
            const uint16_t* up = reinterpret_cast<const uint16_t*>(ew + u_off);
            const float*    dr = reinterpret_cast<const float*>(ew + d_off);
            const float*    xp = act_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF_exp);

            for (int ur = ks; ur < n_urows; ur += KS_DOWN) {
                const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(
                    up + static_cast<size_t>(ur) * static_cast<size_t>(E) + n0);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const es::simd<float, NT> ug =
                        es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                    const es::simd<float, 16> xv = es::block_load<float, 16>(xp + ur * 64 + g * 16);
                    const float sx = es::reduce<float>(xv, std::plus<>{});

                    const int r_base = ur * 8 + g * 2;
                    const es::simd<uint32_t, NT> qws[2] = {
                        es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_base + 0) * static_cast<size_t>(E) + n0),
                        es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_base + 1) * static_cast<size_t>(E) + n0)
                    };
                    es::simd<float, NT> gacc = 0.0f;
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        es::simd<uint32_t, NT> lo4 = qws[sub] & 0x0F0F0F0Fu;
                        es::simd<uint32_t, NT> hi4 = (qws[sub] >> 4u) & 0x0F0F0F0Fu;
                        auto lb = lo4.template bit_cast_view<uint8_t>();
                        auto hb = hi4.template bit_cast_view<uint8_t>();
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            gacc += es::simd<float, NT>(lb.template select<NT, 4>(b)) * static_cast<float>(xv[sub * 8 + b]);
                            gacc += es::simd<float, NT>(hb.template select<NT, 4>(b)) * static_cast<float>(xv[sub * 8 + 4 + b]);
                        }
                    }
                    acc += (gacc - 8.0f * sx) * ug;
                }
            }
            const es::simd<float, NT> dv = es::block_load<float, NT>(dr + n0);
            acc = acc * dv * exp_wts[pair];
        }

        es::slm_block_store<float, NT>(static_cast<uint32_t>((slot * KS_DOWN + ks) * NT * sizeof(float)), acc);
        es::barrier();
        if (lid != 0) return;

        // Deterministic fixed ascending reduction across (slot, ks) -> 0-ULP bit-exact!
        const int total_partials = top_k * KS_DOWN;
        for (int p = 1; p < total_partials; ++p) {
            acc += es::slm_block_load<float, NT>(static_cast<uint32_t>(p * NT * sizeof(float)));
        }
        float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(E) + n0;
        if (add_to_out) acc += es::block_load<float, NT>(dst);
        es::block_store<float, NT>(dst, acc);
    }
};

// Fused Shared-Expert Gate+Up+SwiGLU for XeBit4 (M=1..6, reuses X_rot from moe_gate_up!)
template <int M_CONST, int NT, int KS>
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
        const int n0  = static_cast<int>(it.get_group(0)) * NT;
        const int tid = static_cast<int>(it.get_local_id(0));
        if (n0 >= sff) return;

        const int N_gu = 2 * sff;
        es::simd<float, NT> acc_g[M_CONST];
        es::simd<float, NT> acc_u[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int ur = tid; ur < n_urows; ur += KS) {
            const size_t u_row_base = static_cast<size_t>(ur) * static_cast<size_t>(N_gu) + n0;
            const es::simd<uint16_t, NT> uw_g = es::block_load<uint16_t, NT>(u_pack + u_row_base);
            const es::simd<uint16_t, NT> uw_u = es::block_load<uint16_t, NT>(u_pack + u_row_base + sff);

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<float, NT> ug_g = es::simd<float, NT>((uw_g >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
                const es::simd<float, NT> ug_u = es::simd<float, NT>((uw_u >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;

                const int k_g = ur * 64 + g * 16;
                es::simd<float, 16> xv[M_CONST];
                float sx[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    xv[m] = es::block_load<float, 16>(X_rot + static_cast<size_t>(m) * K + k_g);
                    sx[m] = es::reduce<float>(xv[m], std::plus<>{});
                }

                const int r_base = ur * 8 + g * 2;
                const size_t qb0 = static_cast<size_t>(r_base + 0) * static_cast<size_t>(N_gu) + n0;
                const size_t qb1 = static_cast<size_t>(r_base + 1) * static_cast<size_t>(N_gu) + n0;
                const es::simd<uint32_t, NT> qwg[2] = {
                    es::block_load<uint32_t, NT>(q_pack + qb0),
                    es::block_load<uint32_t, NT>(q_pack + qb1)
                };
                const es::simd<uint32_t, NT> qwu[2] = {
                    es::block_load<uint32_t, NT>(q_pack + qb0 + sff),
                    es::block_load<uint32_t, NT>(q_pack + qb1 + sff)
                };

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
            es::block_store<float, NT>(act_out + static_cast<size_t>(m) * static_cast<size_t>(sff) + n0, gv * sig * uv);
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
    const int n_tiles = sff / 16;
    if (n_urows >= 16) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 16u, 16u),
            ShexpGateUpSwigluXeBit4EsimdKernel<M_CONST, 16, 16>{qp, up, dr, X_rot, act_out, sff, K, n_urows}));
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
    int off = 0;
    while (off < M) {
        int rem = M - off;
        const float* xm = X_rot   + static_cast<size_t>(off) * static_cast<size_t>(K);
        float* am       = act_out + static_cast<size_t>(off) * static_cast<size_t>(sff);
        if (rem >= 6)      { launch_xebit4_shexp_gu_m_prerotated<6>(q, W_gu, xm, am, sff, K); off += 6; }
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

    if ((FF_exp % 32) == 0 && n_urows >= 16) {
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
    int M, int top_k, int E, int FF_exp, bool add_to_out, int exp_lo, int exp_hi
) {
    const XeBit4PtrMeta meta = XeBit4MetaRegistry::instance().get(W_down, FF_exp);
    const int total_pairs = M * top_k;
    float* act_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(total_pairs) * static_cast<size_t>(FF_exp));
    launch_xebit4_fwht_f32(q, act_in, act_rot, total_pairs, FF_exp, meta);

    const size_t exp_b = xebit4_expert_bytes(E, FF_exp);
    const size_t u_off = xebit4_u_offset(E, FF_exp);
    const size_t d_off = xebit4_d_offset(E, FF_exp);
    const int n_urows = FF_exp / 64;

    if ((E % 32) == 0 && top_k <= 8 && n_urows >= 4) {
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

        MatC tot0, tot1, tot2, tot3;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else return tot3;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        MatB mb;
        jm::joint_matrix_fill(sg, mb, static_cast<sycl::half>(0.0f));
        const int n_urows = K / 64;

        for (int ur = 0; ur < n_urows; ++ur) {
            const uint16_t uw = u_pack[static_cast<size_t>(ur) * static_cast<size_t>(N) + col_n];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int ug = static_cast<int>((uw >> (4 * g)) & 0xFu) + 1;
                const int r0 = ur * 8 + g * 2;
                const uint32_t w0 = q_pack[static_cast<size_t>(r0 + 0) * static_cast<size_t>(N) + col_n];
                const uint32_t w1 = q_pack[static_cast<size_t>(r0 + 1) * static_cast<size_t>(N) + col_n];
                sycl::half bv[16];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    bv[b]      = static_cast<sycl::half>((static_cast<int>((w0 >> (8 * b))     & 0xFu) - 8) * ug);
                    bv[4 + b]  = static_cast<sycl::half>((static_cast<int>((w0 >> (8 * b + 4)) & 0xFu) - 8) * ug);
                    bv[8 + b]  = static_cast<sycl::half>((static_cast<int>((w1 >> (8 * b))     & 0xFu) - 8) * ug);
                    bv[12 + b] = static_cast<sycl::half>((static_cast<int>((w1 >> (8 * b + 4)) & 0xFu) - 8) * ug);
                }
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](sycl::half& x) { x = bv[ei++]; });

                const int k_off = r0 * 8;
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
            }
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

} // namespace b70
