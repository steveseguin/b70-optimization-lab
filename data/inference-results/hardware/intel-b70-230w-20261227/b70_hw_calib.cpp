// Standalone Intel Arc Pro B70 (BMG-G31) Hardware Calibration Microbenchmarks
// Measures:
//   1. vram_bw        : sustained RO / WO / COPY / TRIAD / sycl::memcpy D2D bandwidth (256 MiB & 512 MiB)
//   2. cache_sweep    : working-set sweep 4 KiB .. 256 MiB (RO & RW) + SLM read/write TB/s
//   3. launch_sync    : single submit+wait, in-order bursts N=1..500 (host wall + GPU inter-kernel gap), event/barrier
//   4. pcie_transfer  : H2D / D2H / bidir across 4 KiB .. 256 MiB (pinned USM host vs pageable host)
//   5. compute_shapes : in-register XMX DPAS peaks (BF16/FP16/INT8), FP32/FP16 vector FMA peaks,
//                       memory-backed BF16 XMX GEMM across LLM shapes, and M=1 GEMV (BF16/FP16/INT8)
//
// Zero dependencies on Arcane headers. Strictly isolated standalone SYCL/ESIMD binary.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using hf = sycl::half;
using clk = std::chrono::steady_clock;

static double now_us(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

static double event_us(const sycl::event& e) {
    auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return double(t1 - t0) / 1000.0;
}

struct Stats {
    size_t n = 0;
    double min = 0, p10 = 0, median = 0, mean = 0, p90 = 0, max = 0;
};

static Stats compute_stats(std::vector<double> v) {
    Stats s{};
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.n = v.size();
    s.min = v.front();
    s.max = v.back();
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    auto pct = [&](double p) {
        double idx = p * double(v.size() - 1);
        size_t lo = size_t(std::floor(idx));
        size_t hi = size_t(std::ceil(idx));
        double f = idx - double(lo);
        return v[lo] * (1.0 - f) + v[hi] * f;
    };
    s.p10 = pct(0.10);
    s.median = pct(0.50);
    s.p90 = pct(0.90);
    return s;
}

static std::string fmt_vec(const std::vector<double>& v, int prec = 4) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ", ";
        os << v[i];
    }
    os << "]";
    return os.str();
}

static std::string fmt_stats(const Stats& s, int prec = 4) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec)
       << "{\"n\": " << s.n
       << ", \"min\": " << s.min
       << ", \"p10\": " << s.p10
       << ", \"median\": " << s.median
       << ", \"mean\": " << s.mean
       << ", \"p90\": " << s.p90
       << ", \"max\": " << s.max << "}";
    return os.str();
}

// ============================================================================
// ESIMD Kernel Property helper (strict grf_size<128> for 0 spills on ocloc 26.44)
// ============================================================================
struct EsimdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }
};

// ============================================================================
// 0. Per-element incompressible PRNG filler (defeats Intel FlatCCS compression)
// ============================================================================
struct FillRandomKernel : EsimdProps {
    uint32_t* dst;
    size_t n_vec64;
    uint32_t seed;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = es::properties{es::alignment<64>,
                                              es::cache_hint_L1<es::cache_hint::streaming>,
                                              es::cache_hint_L2<es::cache_hint::uncached>};
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        es::simd<uint32_t, 64> lanes;
        #pragma unroll
        for (int k = 0; k < 64; ++k) lanes[k] = uint32_t(k);
        for (size_t i = gid; i < n_vec64; i += stride) {
            // Mix element index with xorshift/murmur finalizer so every word is high-entropy
            es::simd<uint32_t, 64> x = lanes + uint32_t(i * 64u) ^ seed;
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            es::block_store<uint32_t, 64>(dst + i * 64, x, props);
        }
    }
};

// ============================================================================
// 1. VRAM Bandwidth Kernels (ESIMD vectorized uint32x64 = 256B/load)
// ============================================================================
template <bool Streaming>
static inline constexpr auto rw_props() {
    if constexpr (Streaming) {
        return es::properties{es::alignment<64>, es::cache_hint_L1<es::cache_hint::streaming>,
                              es::cache_hint_L2<es::cache_hint::uncached>};
    } else {
        return es::properties{es::alignment<64>};
    }
}

template <bool Streaming>
struct VramReadKernel : EsimdProps {
    const uint32_t* src;
    uint32_t* sink;
    size_t n_vec64; // each vec64 = 64 uint32_t = 256 bytes
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = rw_props<Streaming>();
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        es::simd<uint32_t, 64> acc = 0u;
        for (size_t i = gid; i < n_vec64; i += stride) {
            acc ^= es::block_load<uint32_t, 64>(src + i * 64, props);
        }
        uint32_t x = es::reduce<uint32_t>(acc, std::plus<>{});
        if (x == 0xdeadbeefu) sink[gid & 63u] = x;
    }
};

template <bool Streaming>
struct VramWriteKernel : EsimdProps {
    uint32_t* dst;
    size_t n_vec64;
    uint32_t seed;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = rw_props<Streaming>();
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        es::simd<uint32_t, 64> val = seed + uint32_t(gid);
        for (size_t i = gid; i < n_vec64; i += stride) {
            es::block_store<uint32_t, 64>(dst + i * 64, val, props);
        }
    }
};

template <bool Streaming>
struct VramCopyKernel : EsimdProps {
    const uint32_t* src;
    uint32_t* dst;
    size_t n_vec64;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = rw_props<Streaming>();
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        for (size_t i = gid; i < n_vec64; i += stride) {
            auto v = es::block_load<uint32_t, 64>(src + i * 64, props);
            es::block_store<uint32_t, 64>(dst + i * 64, v, props);
        }
    }
};

template <bool Streaming>
struct VramTriadKernel : EsimdProps {
    const uint32_t* a;
    const uint32_t* b;
    uint32_t* dst;
    size_t n_vec64;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = rw_props<Streaming>();
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        for (size_t i = gid; i < n_vec64; i += stride) {
            auto va = es::block_load<uint32_t, 64>(a + i * 64, props);
            auto vb = es::block_load<uint32_t, 64>(b + i * 64, props);
            es::block_store<uint32_t, 64>(dst + i * 64, va + vb, props);
        }
    }
};

// ============================================================================
// 2. Cache Capacity/BW Sweep + SLM Peak Bandwidth
// ============================================================================
struct CacheReadKernel : EsimdProps {
    const uint32_t* buf;
    uint32_t* sink;
    size_t n_vec64; // buffer size in 256B chunks
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = es::properties{es::alignment<64>,
                                              es::cache_hint_L1<es::cache_hint::cached>,
                                              es::cache_hint_L2<es::cache_hint::cached>};
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        es::simd<uint32_t, 64> acc = 0u;
        size_t idx = gid % n_vec64;
        const size_t step = stride % n_vec64;
        for (int r = 0; r < iters; ++r) {
            acc ^= es::block_load<uint32_t, 64>(buf + idx * 64, props);
            idx += step;
            if (idx >= n_vec64) idx -= n_vec64;
        }
        uint32_t x = es::reduce<uint32_t>(acc, std::plus<>{});
        if (x == 0xdeadbeefu) sink[gid & 63u] = x;
    }
};

struct CacheRwKernel : EsimdProps {
    uint32_t* buf;
    size_t n_vec64;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto lprops = es::properties{es::alignment<64>,
                                               es::cache_hint_L1<es::cache_hint::cached>,
                                               es::cache_hint_L2<es::cache_hint::cached>};
        constexpr auto sprops = es::properties{es::alignment<64>,
                                               es::cache_hint_L1<es::cache_hint::write_back>,
                                               es::cache_hint_L2<es::cache_hint::write_back>};
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        size_t idx = gid % n_vec64;
        const size_t step = stride % n_vec64;
        for (int r = 0; r < iters; ++r) {
            auto v = es::block_load<uint32_t, 64>(buf + idx * 64, lprops);
            es::block_store<uint32_t, 64>(buf + idx * 64, v + 1u, sprops);
            idx += step;
            if (idx >= n_vec64) idx -= n_vec64;
        }
    }
};

template <bool WriteOnly>
struct SlmBwKernel : EsimdProps {
    uint32_t* sink;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // 32 threads x 1 KiB = 32 KiB SLM per WG
        es::slm_init<32768>();
        constexpr auto al = es::properties{es::alignment<64>};
        const uint32_t tid = uint32_t(it.get_local_id(0));
        const uint32_t base = tid * 1024u;
        es::simd<uint32_t, 64> a0 = tid + 1u, a1 = tid + 2u, a2 = tid + 3u, a3 = tid + 4u;
        if constexpr (!WriteOnly) {
            es::slm_block_store<uint32_t, 64>(base + 0u, a0, al);
            es::slm_block_store<uint32_t, 64>(base + 256u, a1, al);
            es::slm_block_store<uint32_t, 64>(base + 512u, a2, al);
            es::slm_block_store<uint32_t, 64>(base + 768u, a3, al);
            es::barrier();
        }
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            const uint32_t rot = (uint32_t(i) & 3u) * 256u;
            if constexpr (WriteOnly) {
                a0 += uint32_t(i); a1 += 2u; a2 += 3u; a3 += 4u;
                es::slm_block_store<uint32_t, 64>(base + (rot ^ 0u), a0, al);
                es::slm_block_store<uint32_t, 64>(base + (rot ^ 256u), a1, al);
                es::slm_block_store<uint32_t, 64>(base + (rot ^ 512u), a2, al);
                es::slm_block_store<uint32_t, 64>(base + (rot ^ 768u), a3, al);
            } else {
                a0 ^= es::slm_block_load<uint32_t, 64>(base + (rot ^ 0u), al);
                a1 ^= es::slm_block_load<uint32_t, 64>(base + (rot ^ 256u), al);
                a2 ^= es::slm_block_load<uint32_t, 64>(base + (rot ^ 512u), al);
                a3 ^= es::slm_block_load<uint32_t, 64>(base + (rot ^ 768u), al);
            }
        }
        if constexpr (!WriteOnly) {
            uint32_t x = es::reduce<uint32_t>(a0 ^ a1 ^ a2 ^ a3, std::plus<>{});
            if (x == 0xdeadbeefu) sink[it.get_global_id(0) & 63u] = x;
        }
    }
};

// ============================================================================
// 3. Empty Kernel for Launch & Sync Overhead
// ============================================================================
struct EmptyKernel {
    void operator()(sycl::nd_item<1>) const {}
};

// ============================================================================
// 4. Compute Peaks: In-register XMX DPAS (BF16/FP16/INT8) + Vector FMA (FP32/FP16)
// ============================================================================
template <class T>
struct XmxFloatPeakKernel : EsimdProps {
    float* sink;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::simd<float, 128> c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        es::simd<T, 256> b = T(0.5f);
        es::simd<T, 128> a = T(0.25f);
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            c0 = xmx::dpas<8, 8, float, float, T, T>(c0, b, a);
            c1 = xmx::dpas<8, 8, float, float, T, T>(c1, b, a);
            c2 = xmx::dpas<8, 8, float, float, T, T>(c2, b, a);
            c3 = xmx::dpas<8, 8, float, float, T, T>(c3, b, a);
        }
        float s = es::reduce<float>(c0 + c1 + c2 + c3, std::plus<>{});
        if (s == -123456.0f) sink[it.get_global_id(0) & 63u] = s;
    }
};

struct XmxInt8PeakKernel : EsimdProps {
    int32_t* sink;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::simd<int32_t, 128> c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        es::simd<int8_t, 512> b = int8_t(1);
        es::simd<int8_t, 256> a = int8_t(2);
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c0, b, a);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c1, b, a);
            c2 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c2, b, a);
            c3 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c3, b, a);
        }
        int32_t s = es::reduce<int32_t>(c0 + c1 + c2 + c3, std::plus<>{});
        if (s == -123456) sink[it.get_global_id(0) & 63u] = s;
    }
};

template <class T>
struct VecFmaPeakKernel : EsimdProps {
    const float* seed_ptr;
    float* sink;
    int iters;
    float b_val;
    float c_val;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const uint32_t gid = uint32_t(it.get_global_id(0));
        const float init0 = seed_ptr[gid & 63u];
        es::simd<T, 32> a0 = T(init0), a1 = T(init0 + 0.0001f), a2 = T(init0 + 0.0002f), a3 = T(init0 + 0.0003f);
        es::simd<T, 32> b = T(b_val), c = T(c_val);
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                a0 = a0 * b + c;
                a1 = a1 * b + c;
                a2 = a2 * b + c;
                a3 = a3 * b + c;
            }
        }
        float s = float(es::reduce<float>(es::simd<float, 32>(a0 + a1 + a2 + a3), std::plus<>{}));
        if (s == -123456.0f) sink[gid & 63u] = s;
    }
};

// ============================================================================
// 5. Memory-Backed BF16 XMX GEMM (C[M,N] = A[M,K] * B_vnni[N/16, K/2, 32])
//    Tile: 16 rows (MT=2) x 32 cols (NT=2) per thread, 8x16x16 DPAS
// ============================================================================
struct Bf16GemmXmxKernel : EsimdProps {
    const bf16* A;       // [M, K] row-major
    const bf16* B_vnni;  // [N/16, K/16, 256] VNNI packed for DPAS src1
    float* C;            // [M, N] row-major
    int M, N, K;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int n0 = int(it.get_global_id(0)) * 32;
        const int m0 = int(it.get_global_id(1)) * 16;
        if (n0 >= N || m0 >= M) return;
        const int nb0 = n0 / 16;
        const int kblocks = K / 16;
        const unsigned aw = unsigned(K) * 2u - 1u;
        const unsigned ah = unsigned(M) - 1u;
        es::simd<float, 128> c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
        const auto* Ap = reinterpret_cast<const uint32_t*>(A);
        const auto* B0 = B_vnni + size_t(nb0) * kblocks * 256;
        const auto* B1 = B_vnni + size_t(nb0 + 1) * kblocks * 256;
        constexpr auto wprops = es::properties{es::alignment<64>,
                                               es::cache_hint_L1<es::cache_hint::streaming>,
                                               es::cache_hint_L2<es::cache_hint::cached>};
        #pragma unroll 1
        for (int kb = 0; kb < kblocks; ++kb) {
            const int kx = kb * 8; // uint32 units = 16 bf16
            es::simd<uint32_t, 64> a0 = esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(Ap, aw, ah, aw, kx, m0);
            es::simd<uint32_t, 64> a1 = esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(Ap, aw, ah, aw, kx, m0 + 8);
            es::simd<bf16, 256> w0 = es::block_load<bf16, 256>(B0 + size_t(kb) * 256, wprops);
            es::simd<bf16, 256> w1 = es::block_load<bf16, 256>(B1 + size_t(kb) * 256, wprops);
            auto ab0 = es::simd<bf16, 128>(a0.template bit_cast_view<bf16>());
            auto ab1 = es::simd<bf16, 128>(a1.template bit_cast_view<bf16>());
            c00 = xmx::dpas<8, 8, float, float, bf16, bf16>(c00, w0, ab0);
            c01 = xmx::dpas<8, 8, float, float, bf16, bf16>(c01, w1, ab0);
            c10 = xmx::dpas<8, 8, float, float, bf16, bf16>(c10, w0, ab1);
            c11 = xmx::dpas<8, 8, float, float, bf16, bf16>(c11, w1, ab1);
        }
        const unsigned cw = unsigned(N) * 4u - 1u;
        const unsigned ch = unsigned(M) - 1u;
        esx::lsc_store_2d<float, 16, 8>(C, cw, ch, cw, n0, m0, c00);
        esx::lsc_store_2d<float, 16, 8>(C, cw, ch, cw, n0 + 16, m0, c01);
        esx::lsc_store_2d<float, 16, 8>(C, cw, ch, cw, n0, m0 + 8, c10);
        esx::lsc_store_2d<float, 16, 8>(C, cw, ch, cw, n0 + 16, m0 + 8, c11);
    }
};

// ============================================================================
// 6. Memory-Backed M=1 GEMV (BF16 / FP16 / INT8 weights, 1 output row/thread)
// ============================================================================
template <class WT>
struct GemvM1Kernel : EsimdProps {
    const WT* W; // [N, K]
    const float* x;
    float* y;
    int N, K;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int n = int(it.get_global_id(0));
        if (n >= N) return;
        const WT* row = W + size_t(n) * K;
        constexpr auto props = es::properties{es::alignment<64>,
                                              es::cache_hint_L1<es::cache_hint::streaming>,
                                              es::cache_hint_L2<es::cache_hint::uncached>};
        es::simd<float, 64> acc = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < K; k += 64) {
            es::simd<WT, 64> wv = es::block_load<WT, 64>(row + k, props);
            es::simd<float, 64> xv = es::block_load<float, 64>(x + k, es::properties{es::alignment<64>});
            acc += es::simd<float, 64>(wv) * xv;
        }
        y[n] = es::reduce<float>(acc, std::plus<>{});
    }
};

// Cold-DRAM flush helper (writes 128 MiB > L2 cache)
static void flush_l2(sycl::queue& q, uint32_t* flush_buf, size_t n_vec64) {
    q.parallel_for(sycl::nd_range<1>({n_vec64}, {64}), VramWriteKernel<true>{{}, flush_buf, n_vec64, 0x13579bdfu}).wait();
}

int main(int argc, char** argv) {
    std::string out_path = "b70_hw_calib.json";
    if (argc > 1) out_path = argv[1];

    sycl::queue q{sycl::gpu_selector_v,
                  sycl::property_list{sycl::property::queue::in_order{},
                                      sycl::property::queue::enable_profiling{}}};
    sycl::device dev = q.get_device();
    std::string dev_name = dev.get_info<sycl::info::device::name>();
    std::string driver_ver = dev.get_info<sycl::info::device::driver_version>();
    size_t max_cu = dev.get_info<sycl::info::device::max_compute_units>();
    size_t gmem_bytes = dev.get_info<sycl::info::device::global_mem_size>();
    size_t lmem_bytes = dev.get_info<sycl::info::device::local_mem_size>();
    size_t max_wg = dev.get_info<sycl::info::device::max_work_group_size>();
    uint32_t max_clk = dev.get_info<sycl::info::device::max_clock_frequency>();

    std::cout << "Device: " << dev_name << " | driver=" << driver_ver
              << " | CUs=" << max_cu << " | gmem=" << (gmem_bytes >> 20) << " MiB"
              << " | slm=" << (lmem_bytes >> 10) << " KiB | max_clk=" << max_clk << " MHz\n";

    std::ostringstream js;
    js << "{\n";
    js << "  \"schema\": \"b70-hw-calibration.v1\",\n";
    js << "  \"device\": {\n";
    js << "    \"name\": \"" << dev_name << "\",\n";
    js << "    \"driver_version\": \"" << driver_ver << "\",\n";
    js << "    \"max_compute_units\": " << max_cu << ",\n";
    js << "    \"global_mem_bytes\": " << gmem_bytes << ",\n";
    js << "    \"local_mem_bytes\": " << lmem_bytes << ",\n";
    js << "    \"max_work_group_size\": " << max_wg << ",\n";
    js << "    \"max_clock_mhz\": " << max_clk << "\n";
    js << "  },\n";

    // Allocate shared big buffers (512 MiB x 3 = 1.5 GiB on 32 GiB B70)
    const size_t MAX_BYTES = size_t(512) * 1024 * 1024;
    const size_t MAX_VEC64 = MAX_BYTES / 256;
    uint32_t* buf_a = sycl::aligned_alloc_device<uint32_t>(4096, MAX_BYTES / 4, q);
    uint32_t* buf_b = sycl::aligned_alloc_device<uint32_t>(4096, MAX_BYTES / 4, q);
    uint32_t* buf_c = sycl::aligned_alloc_device<uint32_t>(4096, MAX_BYTES / 4, q);
    uint32_t* sink_u32 = sycl::malloc_device<uint32_t>(64, q);
    float* sink_f32 = sycl::malloc_device<float>(64, q);
    int32_t* sink_i32 = sycl::malloc_device<int32_t>(64, q);
    // Init buffers with high-entropy incompressible PRNG data (prevents Intel FlatCCS 2x inflation)
    q.parallel_for(sycl::nd_range<1>({65536}, {64}), FillRandomKernel{{}, buf_a, MAX_VEC64, 0x12345678u}).wait();
    q.parallel_for(sycl::nd_range<1>({65536}, {64}), FillRandomKernel{{}, buf_b, MAX_VEC64, 0x9abcdef1u}).wait();
    q.parallel_for(sycl::nd_range<1>({65536}, {64}), FillRandomKernel{{}, buf_c, MAX_VEC64, 0x55aa33ccu}).wait();
    std::vector<float> h_seeds(64);
    for (int i = 0; i < 64; ++i) h_seeds[i] = 1.0f + 0.001f * float(i);
    float* seed_f32 = sycl::malloc_device<float>(64, q);
    q.memcpy(seed_f32, h_seeds.data(), 64 * sizeof(float)).wait();

    // ------------------------------------------------------------------------
    // 1. VRAM BANDWIDTH
    // ------------------------------------------------------------------------
    std::cout << "[1/5] vram_bw...\n";
    js << "  \"vram_bw\": [\n";
    bool first = true;
    const size_t vram_grid = 16384; // 256 WGs x 64 threads
    for (size_t mb : {size_t(256), size_t(512)}) {
        const size_t bytes = mb * 1024 * 1024;
        const size_t n_vec = bytes / 256;
        auto bench_bw = [&](const char* op, int byte_mult, auto launch_fn) {
            for (int w = 0; w < 5; ++w) launch_fn().wait();
            std::vector<double> gbps, ms_gpu, ms_host;
            for (int r = 0; r < 20; ++r) {
                auto t0 = clk::now();
                auto ev = launch_fn();
                ev.wait();
                auto t1 = clk::now();
                double us = event_us(ev);
                double hus = now_us(t0, t1);
                ms_gpu.push_back(us / 1000.0);
                ms_host.push_back(hus / 1000.0);
                gbps.push_back(double(bytes * byte_mult) / (us * 1000.0));
            }
            if (!first) js << ",\n";
            first = false;
            auto st = compute_stats(gbps);
            js << "    {\"op\": \"" << op << "\", \"size_mib\": " << mb
               << ", \"byte_mult\": " << byte_mult
               << ", \"gbps_stats\": " << fmt_stats(st, 2)
               << ", \"gpu_ms_stats\": " << fmt_stats(compute_stats(ms_gpu), 4)
               << ", \"host_ms_stats\": " << fmt_stats(compute_stats(ms_host), 4)
               << ", \"raw_gbps\": " << fmt_vec(gbps, 2) << "}";
            std::cout << "  " << op << " " << mb << " MiB: median=" << std::fixed << std::setprecision(2)
                      << st.median << " GB/s (max=" << st.max << ")\n";
        };
        bench_bw("ro_streaming", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramReadKernel<true>{{}, buf_a, sink_u32, n_vec});
        });
        bench_bw("ro_default", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramReadKernel<false>{{}, buf_a, sink_u32, n_vec});
        });
        bench_bw("wo_streaming", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramWriteKernel<true>{{}, buf_c, n_vec, 7u});
        });
        bench_bw("wo_default", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramWriteKernel<false>{{}, buf_c, n_vec, 7u});
        });
        bench_bw("copy_streaming", 2, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramCopyKernel<true>{{}, buf_a, buf_c, n_vec});
        });
        bench_bw("copy_default", 2, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramCopyKernel<false>{{}, buf_a, buf_c, n_vec});
        });
        bench_bw("triad_streaming", 3, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramTriadKernel<true>{{}, buf_a, buf_b, buf_c, n_vec});
        });
        bench_bw("sycl_memcpy_d2d", 2, [&]() {
            return q.memcpy(buf_c, buf_a, bytes);
        });
    }
    js << "\n  ],\n";

    // ------------------------------------------------------------------------
    // 2. CACHE CAPACITY & BANDWIDTH SWEEP + SLM
    // ------------------------------------------------------------------------
    std::cout << "[2/5] cache_sweep + slm...\n";
    const std::vector<size_t> ws_bytes = {
        4ull<<10, 8ull<<10, 16ull<<10, 32ull<<10, 64ull<<10, 128ull<<10, 256ull<<10, 512ull<<10,
        1ull<<20, 2ull<<20, 4ull<<20, 8ull<<20, 12ull<<20, 16ull<<20, 18ull<<20, 20ull<<20,
        24ull<<20, 32ull<<20, 64ull<<20, 128ull<<20, 256ull<<20
    };
    js << "  \"cache_sweep\": [\n";
    first = true;
    for (size_t ws : ws_bytes) {
        const size_t n_vec = ws / 256;
        // Total grid 16384 threads * 256B = 4 MiB/iter -> keep total >= 1 GiB
        const size_t grid = (ws < (64ull << 10)) ? 4096 : 16384;
        const size_t target_bytes = 2ull << 30; // 2 GiB transferred per rep
        const int iters = int(std::max<size_t>(4, std::min<size_t>(4096, target_bytes / (grid * 256))));
        const double total_bytes = double(grid) * double(iters) * 256.0;
        for (const char* mode : {"ro", "rw"}) {
            auto run_one = [&]() {
                if (std::strcmp(mode, "ro") == 0)
                    return q.parallel_for(sycl::nd_range<1>({grid}, {64}), CacheReadKernel{{}, buf_a, sink_u32, n_vec, iters});
                return q.parallel_for(sycl::nd_range<1>({grid}, {64}), CacheRwKernel{{}, buf_c, n_vec, iters});
            };
            for (int w = 0; w < 3; ++w) run_one().wait();
            std::vector<double> gbps;
            const double mult = (std::strcmp(mode, "rw") == 0) ? 2.0 : 1.0;
            for (int r = 0; r < 10; ++r) {
                auto ev = run_one();
                ev.wait();
                double us = event_us(ev);
                gbps.push_back((total_bytes * mult) / (us * 1000.0));
            }
            auto st = compute_stats(gbps);
            if (!first) js << ",\n";
            first = false;
            js << "    {\"mode\": \"" << mode << "\", \"ws_bytes\": " << ws
               << ", \"grid\": " << grid << ", \"iters\": " << iters
               << ", \"gbps_stats\": " << fmt_stats(st, 2)
               << ", \"raw_gbps\": " << fmt_vec(gbps, 2) << "}";
            std::cout << "  cache " << mode << " " << (ws >= (1ull<<20) ? std::to_string(ws>>20) + "M" : std::to_string(ws>>10) + "K")
                      << ": median=" << std::fixed << std::setprecision(1) << st.median << " GB/s\n";
        }
    }
    js << "\n  ],\n";

    // SLM peak bandwidth
    js << "  \"slm_bw\": [\n";
    first = true;
    for (const char* mode : {"read", "write"}) {
        const size_t wgs = 512;
        const size_t local = 32;
        const int iters = 2000;
        const double bytes = double(wgs) * double(local) * double(iters) * 1024.0;
        auto run_slm = [&]() {
            if (std::strcmp(mode, "read") == 0)
                return q.parallel_for(sycl::nd_range<1>({wgs * local}, {local}), SlmBwKernel<false>{{}, sink_u32, iters});
            return q.parallel_for(sycl::nd_range<1>({wgs * local}, {local}), SlmBwKernel<true>{{}, sink_u32, iters});
        };
        for (int w = 0; w < 3; ++w) run_slm().wait();
        std::vector<double> tbps;
        for (int r = 0; r < 10; ++r) {
            auto ev = run_slm();
            ev.wait();
            double us = event_us(ev);
            tbps.push_back(bytes / (us * 1e6));
        }
        auto st = compute_stats(tbps);
        if (!first) js << ",\n";
        first = false;
        js << "    {\"mode\": \"" << mode << "\", \"tbps_stats\": " << fmt_stats(st, 3)
           << ", \"raw_tbps\": " << fmt_vec(tbps, 3) << "}";
        std::cout << "  slm " << mode << ": median=" << std::fixed << std::setprecision(2) << st.median << " TB/s\n";
    }
    js << "\n  ],\n";

    // ------------------------------------------------------------------------
    // 3. KERNEL LAUNCH & SYNC OVERHEAD
    // ------------------------------------------------------------------------
    std::cout << "[3/5] launch_sync...\n";
    js << "  \"launch_sync\": {\n";
    // Warmup
    for (int w = 0; w < 20; ++w)
        q.parallel_for(sycl::nd_range<1>({1}, {1}), EmptyKernel{}).wait();

    std::vector<double> single_us;
    for (int r = 0; r < 200; ++r) {
        auto t0 = clk::now();
        q.parallel_for(sycl::nd_range<1>({1}, {1}), EmptyKernel{}).wait();
        auto t1 = clk::now();
        single_us.push_back(now_us(t0, t1));
    }
    js << "    \"single_submit_wait_us\": " << fmt_stats(compute_stats(single_us), 3) << ",\n";
    js << "    \"single_submit_wait_raw_us\": " << fmt_vec(single_us, 3) << ",\n";

    // Event wait vs barrier overhead
    std::vector<double> ev_wait_us, barrier_us;
    for (int r = 0; r < 100; ++r) {
        auto e = q.parallel_for(sycl::nd_range<1>({1}, {1}), EmptyKernel{});
        auto t0 = clk::now();
        e.wait();
        auto t1 = clk::now();
        ev_wait_us.push_back(now_us(t0, t1));
        auto b0 = clk::now();
        q.ext_oneapi_submit_barrier().wait();
        auto b1 = clk::now();
        barrier_us.push_back(now_us(b0, b1));
    }
    js << "    \"event_wait_us\": " << fmt_stats(compute_stats(ev_wait_us), 3) << ",\n";
    js << "    \"barrier_submit_wait_us\": " << fmt_stats(compute_stats(barrier_us), 3) << ",\n";

    js << "    \"bursts\": [\n";
    first = true;
    for (int n : {1, 10, 50, 200, 500}) {
        std::vector<double> wall_per_k, submit_per_k, gpu_dur, gpu_gap;
        for (int r = 0; r < 15; ++r) {
            std::vector<sycl::event> evs;
            evs.reserve(n);
            auto t0 = clk::now();
            for (int i = 0; i < n; ++i)
                evs.push_back(q.parallel_for(sycl::nd_range<1>({1}, {1}), EmptyKernel{}));
            auto ts = clk::now();
            q.wait();
            auto t1 = clk::now();
            submit_per_k.push_back(now_us(t0, ts) / double(n));
            wall_per_k.push_back(now_us(t0, t1) / double(n));
            for (int i = 0; i < n; ++i) {
                auto cs = evs[i].get_profiling_info<sycl::info::event_profiling::command_start>();
                auto ce = evs[i].get_profiling_info<sycl::info::event_profiling::command_end>();
                gpu_dur.push_back(double(ce - cs) / 1000.0);
                if (i > 0) {
                    auto pe = evs[i - 1].get_profiling_info<sycl::info::event_profiling::command_end>();
                    gpu_gap.push_back(double(int64_t(cs) - int64_t(pe)) / 1000.0);
                }
            }
        }
        if (!first) js << ",\n";
        first = false;
        js << "      {\"n\": " << n
           << ", \"submit_us_per_k\": " << fmt_stats(compute_stats(submit_per_k), 3)
           << ", \"wall_us_per_k\": " << fmt_stats(compute_stats(wall_per_k), 3)
           << ", \"gpu_kernel_dur_us\": " << fmt_stats(compute_stats(gpu_dur), 3)
           << ", \"gpu_inter_kernel_gap_us\": " << fmt_stats(compute_stats(gpu_gap), 3) << "}";
        std::cout << "  burst N=" << n << ": wall=" << std::fixed << std::setprecision(2)
                  << compute_stats(wall_per_k).median << " us/k, gpu_gap="
                  << (gpu_gap.empty() ? 0.0 : compute_stats(gpu_gap).median) << " us\n";
    }
    js << "\n    ]\n  },\n";

    // ------------------------------------------------------------------------
    // 4. HOST <-> DEVICE PCIE TRANSFER (pinned USM host vs pageable)
    // ------------------------------------------------------------------------
    std::cout << "[4/5] pcie_transfer...\n";
    const size_t MAX_PCIE = 256ull << 20;
    uint8_t* h_pinned = sycl::aligned_alloc_host<uint8_t>(4096, MAX_PCIE, q);
    uint8_t* h_page = static_cast<uint8_t*>(std::aligned_alloc(4096, MAX_PCIE));
    uint8_t* d_pcie = reinterpret_cast<uint8_t*>(buf_c);
    uint8_t* d_pcie2 = reinterpret_cast<uint8_t*>(buf_b);
    std::memset(h_pinned, 0x5a, MAX_PCIE);
    std::memset(h_page, 0x3c, MAX_PCIE);

    const std::vector<size_t> pcie_sizes = {
        4ull<<10, 16ull<<10, 64ull<<10, 256ull<<10, 1ull<<20, 4ull<<20, 16ull<<20, 64ull<<20, 256ull<<20
    };
    js << "  \"pcie_transfer\": [\n";
    first = true;
    for (size_t sz : pcie_sizes) {
        int reps = sz >= (64ull << 20) ? 10 : 15;
        auto run_xfer = [&](const char* mem, const char* dir, uint8_t* hptr) {
            auto do_one = [&]() {
                if (std::strcmp(dir, "h2d") == 0) return q.memcpy(d_pcie, hptr, sz);
                return q.memcpy(hptr, d_pcie, sz);
            };
            for (int w = 0; w < 3; ++w) do_one().wait();
            std::vector<double> us_v, gbps_v;
            for (int r = 0; r < reps; ++r) {
                auto t0 = clk::now();
                auto ev = do_one();
                ev.wait();
                auto t1 = clk::now();
                double hus = now_us(t0, t1);
                us_v.push_back(hus);
                gbps_v.push_back(double(sz) / (hus * 1000.0));
            }
            if (!first) js << ",\n";
            first = false;
            auto st = compute_stats(gbps_v);
            js << "    {\"mem\": \"" << mem << "\", \"dir\": \"" << dir << "\", \"bytes\": " << sz
               << ", \"gbps_stats\": " << fmt_stats(st, 3)
               << ", \"host_us_stats\": " << fmt_stats(compute_stats(us_v), 2)
               << ", \"raw_gbps\": " << fmt_vec(gbps_v, 3) << "}";
            if (sz >= (1ull << 20))
                std::cout << "  pcie " << mem << " " << dir << " " << (sz>>20) << "M: median="
                          << std::fixed << std::setprecision(2) << st.median << " GB/s\n";
        };
        run_xfer("pinned", "h2d", h_pinned);
        run_xfer("pinned", "d2h", h_pinned);
        run_xfer("pageable", "h2d", h_page);
        run_xfer("pageable", "d2h", h_page);
    }
    // Bidirectional pinned H2D + D2H using 2 queues
    {
        sycl::queue q2{dev, sycl::property_list{sycl::property::queue::in_order{}}};
        uint8_t* h_pinned2 = sycl::aligned_alloc_host<uint8_t>(4096, 256ull << 20, q);
        std::memset(h_pinned2, 0x77, 256ull << 20);
        for (size_t sz : {64ull << 20, 256ull << 20}) {
            for (int w = 0; w < 2; ++w) {
                auto e1 = q.memcpy(d_pcie, h_pinned, sz);
                auto e2 = q2.memcpy(h_pinned2, d_pcie2, sz);
                e1.wait(); e2.wait();
            }
            std::vector<double> gbps_v, us_v;
            for (int r = 0; r < 10; ++r) {
                auto t0 = clk::now();
                auto e1 = q.memcpy(d_pcie, h_pinned, sz);
                auto e2 = q2.memcpy(h_pinned2, d_pcie2, sz);
                e1.wait(); e2.wait();
                auto t1 = clk::now();
                double hus = now_us(t0, t1);
                us_v.push_back(hus);
                gbps_v.push_back(double(sz * 2) / (hus * 1000.0));
            }
            auto st = compute_stats(gbps_v);
            js << ",\n    {\"mem\": \"pinned\", \"dir\": \"bidir\", \"bytes\": " << sz
               << ", \"gbps_stats\": " << fmt_stats(st, 3)
               << ", \"host_us_stats\": " << fmt_stats(compute_stats(us_v), 2)
               << ", \"raw_gbps\": " << fmt_vec(gbps_v, 3) << "}";
            std::cout << "  pcie pinned bidir " << (sz>>20) << "M each: agg median="
                      << std::fixed << std::setprecision(2) << st.median << " GB/s\n";
        }
        sycl::free(h_pinned2, q);
    }
    js << "\n  ],\n";
    sycl::free(h_pinned, q);
    std::free(h_page);

    // ------------------------------------------------------------------------
    // 5. COMPUTE PEAKS + MEMORY-BACKED GEMM + M=1 GEMV
    // ------------------------------------------------------------------------
    std::cout << "[5/5] compute_shapes...\n";
    js << "  \"compute_peaks\": [\n";
    first = true;
    auto bench_peak = [&](const char* name, const char* unit, double ops_per_thread_iter, size_t grid, int iters, auto fn) {
        for (int w = 0; w < 3; ++w) fn().wait();
        std::vector<double> tps;
        for (int r = 0; r < 10; ++r) {
            auto ev = fn();
            ev.wait();
            double us = event_us(ev);
            double total_ops = ops_per_thread_iter * double(grid) * double(iters);
            tps.push_back(total_ops / (us * 1e6)); // TOP/s or TF/s
        }
        auto st = compute_stats(tps);
        if (!first) js << ",\n";
        first = false;
        js << "    {\"name\": \"" << name << "\", \"unit\": \"" << unit
           << "\", \"grid\": " << grid << ", \"iters\": " << iters
           << ", \"stats\": " << fmt_stats(st, 2)
           << ", \"raw\": " << fmt_vec(tps, 2) << "}";
        std::cout << "  peak " << name << ": median=" << std::fixed << std::setprecision(2)
                  << st.median << " " << unit << "\n";
    };
    // 4 x dpas<8,8,*,16,16>: each dpas = 2*8*16*16 = 4096 FLOPs (BF16/FP16) or 2*8*16*32 = 8192 ops (INT8)
    const size_t pk_grid = 16384; // 256 WGs x 64
    const int pk_iters = 4096;
    bench_peak("bf16_xmx_dpas", "TF/s", 4.0 * 4096.0, pk_grid, pk_iters, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxFloatPeakKernel<bf16>{{}, sink_f32, pk_iters});
    });
    bench_peak("fp16_xmx_dpas", "TF/s", 4.0 * 4096.0, pk_grid, pk_iters, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxFloatPeakKernel<hf>{{}, sink_f32, pk_iters});
    });
    bench_peak("int8_xmx_dpas", "TOP/s", 4.0 * 8192.0, pk_grid, pk_iters, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxInt8PeakKernel{{}, sink_i32, pk_iters});
    });
    // Vector FMA: 4 regs x 32 lanes x 8 unroll x 2 ops = 2048 FLOPs/iter (runtime b/c/seed prevents const folding)
    bench_peak("fp32_vec_fma", "TF/s", 4.0 * 32.0 * 8.0 * 2.0, pk_grid, pk_iters * 2, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}),
                              VecFmaPeakKernel<float>{{}, seed_f32, sink_f32, pk_iters * 2, 0.9999f, 0.0001f});
    });
    bench_peak("fp16_vec_fma", "TF/s", 4.0 * 32.0 * 8.0 * 2.0, pk_grid, pk_iters * 2, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}),
                              VecFmaPeakKernel<hf>{{}, seed_f32, sink_f32, pk_iters * 2, 0.9999f, 0.0001f});
    });
    // Also run a short sustained BF16 XMX burst (~2s) so hwmon catches real boost clock & board TDP (W)
    {
        auto bt0 = clk::now();
        int burn_iters = 0;
        while (now_us(bt0, clk::now()) < 2.0e6) {
            q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxFloatPeakKernel<bf16>{{}, sink_f32, pk_iters * 4}).wait();
            ++burn_iters;
        }
        std::cout << "  sustained_load_burn: " << burn_iters << " BF16 XMX bursts in "
                  << std::fixed << std::setprecision(2) << (now_us(bt0, clk::now()) / 1e6) << "s\n";
    }
    js << "\n  ],\n";

    // Representative LLM GEMM (BF16 XMX) & M=1 GEMV (BF16/FP16/INT8)
    struct Shape { const char* tag; int N, K; };
    const std::vector<Shape> shapes = {
        {"2048x2048", 2048, 2048},
        {"4096x4096", 4096, 4096},
        {"14336x4096", 14336, 4096},
        {"16384x6656", 16384, 6656},
    };
    const int MAX_M = 4096, MAX_N = 16384, MAX_K = 6656;
    bf16* d_A = sycl::aligned_alloc_device<bf16>(64, size_t(MAX_M) * MAX_K, q);
    bf16* d_B = reinterpret_cast<bf16*>(buf_a); // 512 MiB >> 16384*6656*2 = 208 MiB
    float* d_C = sycl::aligned_alloc_device<float>(64, size_t(MAX_M) * MAX_N, q);
    float* d_x = sycl::aligned_alloc_device<float>(64, MAX_K, q);
    float* d_y = sycl::aligned_alloc_device<float>(64, MAX_N, q);
    q.memset(d_A, 0x3c, size_t(MAX_M) * MAX_K * sizeof(bf16)).wait();
    q.memset(d_x, 0x3c, size_t(MAX_K) * sizeof(float)).wait();

    js << "  \"gemm_bf16_xmx\": [\n";
    first = true;
    for (const auto& sh : shapes) {
        for (int M : {16, 32, 128, 256, 512, 4096}) {
            if (M == 4096 && sh.N == 16384 && sh.K == 6656) {
                // still fits easily (d_C=256 MiB, d_A=52 MiB, d_B=208 MiB)
            }
            const size_t gx = size_t(sh.N) / 32;
            const size_t gy = size_t(M) / 16;
            const size_t ly = std::min<size_t>(gy, 4);
            const size_t lx = std::min<size_t>(gx, 8);
            const size_t rx = ((gx + lx - 1) / lx) * lx;
            const size_t ry = ((gy + ly - 1) / ly) * ly;
            auto run_g = [&]() {
                return q.parallel_for(sycl::nd_range<2>({rx, ry}, {lx, ly}),
                                      Bf16GemmXmxKernel{{}, d_A, d_B, d_C, M, sh.N, sh.K});
            };
            for (int w = 0; w < 3; ++w) run_g().wait();
            std::vector<double> tfs, ms_v;
            const double flops = 2.0 * double(M) * double(sh.N) * double(sh.K);
            const double bytes = double(size_t(M) * sh.K * 2 + size_t(sh.N) * sh.K * 2 + size_t(M) * sh.N * 4);
            for (int r = 0; r < 10; ++r) {
                auto ev = run_g();
                ev.wait();
                double us = event_us(ev);
                ms_v.push_back(us / 1000.0);
                tfs.push_back(flops / (us * 1e6));
            }
            auto st = compute_stats(tfs);
            auto stm = compute_stats(ms_v);
            double gbps_med = bytes / (stm.median * 1e6);
            if (!first) js << ",\n";
            first = false;
            js << "    {\"shape\": \"" << sh.tag << "\", \"M\": " << M
               << ", \"N\": " << sh.N << ", \"K\": " << sh.K
               << ", \"tfs_stats\": " << fmt_stats(st, 2)
               << ", \"ms_stats\": " << fmt_stats(stm, 4)
               << ", \"eff_gbps_median\": " << std::fixed << std::setprecision(1) << gbps_med
               << ", \"raw_ms\": " << fmt_vec(ms_v, 4) << "}";
            std::cout << "  gemm bf16 " << sh.tag << " M=" << M << ": " << std::fixed << std::setprecision(2)
                      << stm.median << " ms (" << st.median << " TF/s)\n";
        }
    }
    js << "\n  ],\n";

    js << "  \"gemv_m1\": [\n";
    first = true;
    const size_t flush_vecs = (128ull << 20) / 256;
    for (const auto& sh : shapes) {
        const size_t g = ((size_t(sh.N) + 63) / 64) * 64;
        auto run_gemv = [&](const char* dt, auto fn, size_t wbytes) {
            for (int w = 0; w < 3; ++w) { flush_l2(q, buf_c, flush_vecs); fn().wait(); }
            std::vector<double> gbps_v, us_v;
            const double bytes = double(size_t(sh.N) * sh.K * wbytes);
            for (int r = 0; r < 10; ++r) {
                flush_l2(q, buf_c, flush_vecs);
                auto ev = fn();
                ev.wait();
                double us = event_us(ev);
                us_v.push_back(us);
                gbps_v.push_back(bytes / (us * 1000.0));
            }
            auto st = compute_stats(gbps_v);
            if (!first) js << ",\n";
            first = false;
            js << "    {\"dtype\": \"" << dt << "\", \"shape\": \"" << sh.tag
               << "\", \"N\": " << sh.N << ", \"K\": " << sh.K
               << ", \"gbps_stats\": " << fmt_stats(st, 2)
               << ", \"us_stats\": " << fmt_stats(compute_stats(us_v), 2)
               << ", \"raw_us\": " << fmt_vec(us_v, 2) << "}";
            std::cout << "  gemv " << dt << " " << sh.tag << ": " << std::fixed << std::setprecision(1)
                      << st.median << " GB/s (" << compute_stats(us_v).median << " us)\n";
        };
        run_gemv("bf16", [&]() {
            return q.parallel_for(sycl::nd_range<1>({g}, {64}), GemvM1Kernel<bf16>{{}, reinterpret_cast<const bf16*>(buf_a), d_x, d_y, sh.N, sh.K});
        }, 2);
        run_gemv("fp16", [&]() {
            return q.parallel_for(sycl::nd_range<1>({g}, {64}), GemvM1Kernel<hf>{{}, reinterpret_cast<const hf*>(buf_a), d_x, d_y, sh.N, sh.K});
        }, 2);
        run_gemv("int8", [&]() {
            return q.parallel_for(sycl::nd_range<1>({g}, {64}), GemvM1Kernel<int8_t>{{}, reinterpret_cast<const int8_t*>(buf_a), d_x, d_y, sh.N, sh.K});
        }, 1);
    }
    js << "\n  ]\n";
    js << "}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();
    std::cout << "Wrote " << out_path << "\n";

    sycl::free(d_A, q);
    sycl::free(d_C, q);
    sycl::free(d_x, q);
    sycl::free(d_y, q);
    sycl::free(buf_a, q);
    sycl::free(buf_b, q);
    sycl::free(buf_c, q);
    sycl::free(sink_u32, q);
    sycl::free(sink_f32, q);
    sycl::free(sink_i32, q);
    sycl::free(seed_f32, q);
    return 0;
}
