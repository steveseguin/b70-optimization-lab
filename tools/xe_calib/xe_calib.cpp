// Portable Intel Xe GPU hardware calibration microbenchmarks (schema xe-calib.v1).
// Derived from b70_hw_calib.cpp (schema b70-hw-calibration.v1) without Arcane headers.
// All ESIMD kernels use grf_size<128>, high-entropy PRNG DRAM fills (FlatCCS-safe),
// and strict compile flags (-Wall -Wextra -Werror).

#include <level_zero/ze_api.h>

#include <sycl/sycl.hpp>
#include <sycl/backend.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <vector>

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using hf = sycl::half;
using clk = std::chrono::steady_clock;

static constexpr uint64_t kKiB = 1024ull;
static constexpr uint64_t kMiB = 1024ull * kKiB;
static constexpr size_t kSinkSlots = 16384;  // >= max global work-item count of any kernel storing to a global sink

#ifndef XE_CALIB_TARGET
#define XE_CALIB_TARGET "unknown"
#endif
#ifndef XE_CALIB_COMPILER_VERSION
#ifdef __clang_version__
#define XE_CALIB_COMPILER_VERSION __clang_version__
#else
#define XE_CALIB_COMPILER_VERSION "unknown"
#endif
#endif
#ifndef XE_CALIB_OCLOC_VERSION
#define XE_CALIB_OCLOC_VERSION "unknown"
#endif

static double now_us(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

// Returns device event duration in microseconds, or 0.0 when profiling timestamps
// are unavailable, equal, or reversed (never unsigned-wraps or divides by zero).
static double event_us(const sycl::event& e) {
    try {
        auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        if (t1 > t0) {
            const double us = double(t1 - t0) / 1000.0;
            if (std::isfinite(us) && us > 0.0) return us;
        }
    } catch (...) {
    }
    return 0.0;
}

// Collects device event-timestamp durations and host wall durations into strictly separate vectors.
// They are NEVER mixed in one stats vector, and "device" is reported only when EVERY rep has a valid
// device timestamp (zero dropped events and zero host-fallback substitutions).
struct TimedSamples {
    std::vector<double> dev_us;
    std::vector<double> host_us;
    size_t reps = 0;

    void add(const sycl::event& ev, clk::time_point t0, clk::time_point t1) {
        ++reps;
        const double d = event_us(ev);
        const double h = now_us(t0, t1);
        if (d > 0.0 && std::isfinite(d)) dev_us.push_back(d);
        if (h > 0.0 && std::isfinite(h)) host_us.push_back(h);
    }
    bool all_device() const { return reps > 0 && dev_us.size() == reps; }
    bool dropped_device() const { return dev_us.size() != reps; }
    const char* source() const {
        if (all_device()) return "device";
        if (!host_us.empty()) return "host_fallback";
        return "unavailable";
    }
    template <class F>
    static std::vector<double> project(const std::vector<double>& us, F fn) {
        std::vector<double> out;
        out.reserve(us.size());
        for (double u : us) {
            const double v = fn(u);
            if (std::isfinite(v)) out.push_back(v);
        }
        return out;
    }
    template <class F>
    std::vector<double> primary(F fn) const {
        if (std::strcmp(source(), "device") == 0) return project(dev_us, fn);
        if (std::strcmp(source(), "host_fallback") == 0) return project(host_us, fn);
        return {};
    }
    template <class F>
    std::vector<double> device_only(F fn) const { return project(dev_us, fn); }
    template <class F>
    std::vector<double> host_only(F fn) const { return project(host_us, fn); }
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += ch;
                }
        }
    }
    return out;
}

struct Stats {
    size_t n = 0;
    double min = 0, p10 = 0, median = 0, mean = 0, p90 = 0, max = 0;
};

static Stats compute_stats(std::vector<double> v) {
    Stats s{};
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.n = v.size();
    s.min = v.front();
    s.max = v.back();
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    auto pct = [&](double p) {
        double idx = p * double(v.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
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
        os << (std::isfinite(v[i]) ? v[i] : 0.0);
    }
    os << "]";
    return os.str();
}

static std::string fmt_stats(const Stats& s, int prec = 4) {
    auto fin = [](double x) { return std::isfinite(x) ? x : 0.0; };
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec)
       << "{\"n\": " << s.n
       << ", \"min\": " << fin(s.min)
       << ", \"p10\": " << fin(s.p10)
       << ", \"median\": " << fin(s.median)
       << ", \"mean\": " << fin(s.mean)
       << ", \"p90\": " << fin(s.p90)
       << ", \"max\": " << fin(s.max) << "}";
    return os.str();
}

struct EsimdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }
};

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
            es::simd<uint32_t, 64> x = (lanes + uint32_t(i * 64u)) ^ seed;
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            es::block_store<uint32_t, 64>(dst + i * 64, x, props);
        }
    }
};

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
    size_t n_vec64;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = rw_props<Streaming>();
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        es::simd<uint32_t, 64> acc = 0u;
        for (size_t i = gid; i < n_vec64; i += stride) {
            // Non-cancelling multiply-add accumulation (XOR across repeated data can cancel to zero).
            acc = acc * 1664525u + es::block_load<uint32_t, 64>(src + i * 64, props);
        }
        uint32_t x = es::reduce<uint32_t>(acc, std::plus<>{});
        sink[gid] = x;  // unconditional, disjoint per-worker store (prevents DCE without 64-slot contention)
    }
};

// Read-only cold-DRAM cache flush: reads a large high-entropy buffer with L2 allocation (L2::cached) so L2
// lines of benchmark operands are evicted by demand loads rather than bypassed or overwritten. L1 streaming
// hint avoids polluting L1. Non-cancelling multiply-add reduction defeats dead-code elimination.
struct ColdDramFlushKernel : EsimdProps {
    const uint32_t* src;
    uint32_t* sink;
    size_t n_vec64;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = es::properties{es::alignment<64>,
                                              es::cache_hint_L1<es::cache_hint::streaming>,
                                              es::cache_hint_L2<es::cache_hint::cached>};
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        es::simd<uint32_t, 64> acc = 0u;
        for (size_t i = gid; i < n_vec64; i += stride) {
            acc = acc * 1664525u + es::block_load<uint32_t, 64>(src + i * 64, props);
        }
        const uint32_t x = es::reduce<uint32_t>(acc, std::plus<>{});
        sink[gid] = x;  // unconditional, disjoint per-worker store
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
        es::simd<uint32_t, 64> lanes;
        #pragma unroll
        for (int k = 0; k < 64; ++k) lanes[k] = uint32_t(k);
        for (size_t i = gid; i < n_vec64; i += stride) {
            // Nonrepeating per-vector/per-lane lowbias32 hash: FlatCCS cannot compress it.
            es::simd<uint32_t, 64> x = (lanes + uint32_t(i * 64u)) ^ seed;
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            es::block_store<uint32_t, 64>(dst + i * 64, x, props);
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

// Partition [0, n_vec64) into `active = min(global_range, n_vec64)` disjoint contiguous
// slices, one per active worker. Every vector is touched exactly once per iteration
// across the active workers, so per-iteration bytes touched == n_vec64 * 256 B and no
// two threads ever write (or read+write) the same vector concurrently.
struct CacheReadKernel : EsimdProps {
    const uint32_t* buf;
    uint32_t* sink;
    size_t n_vec64;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto props = es::properties{es::alignment<64>,
                                              es::cache_hint_L1<es::cache_hint::cached>,
                                              es::cache_hint_L2<es::cache_hint::cached>};
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        if (n_vec64 == 0 || gid >= (stride < n_vec64 ? stride : n_vec64)) return;
        const size_t active = stride < n_vec64 ? stride : n_vec64;
        const size_t begin = (gid * n_vec64) / active;
        const size_t end = ((gid + 1) * n_vec64) / active;
        es::simd<uint32_t, 64> acc = 0u;
        for (int r = 0; r < iters; ++r) {
            for (size_t idx = begin; idx < end; ++idx) {
                // Never XOR identical cached contents across iters (even iters would self-cancel to 0).
                acc = acc * 1664525u + es::block_load<uint32_t, 64>(buf + idx * 64, props);
            }
        }
        uint32_t x = es::reduce<uint32_t>(acc, std::plus<>{});
        sink[gid] = x;  // unconditional, disjoint per-worker store (works for any iters parity)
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
        if (n_vec64 == 0 || gid >= (stride < n_vec64 ? stride : n_vec64)) return;
        const size_t active = stride < n_vec64 ? stride : n_vec64;
        const size_t begin = (gid * n_vec64) / active;
        const size_t end = ((gid + 1) * n_vec64) / active;
        for (int r = 0; r < iters; ++r) {
            for (size_t idx = begin; idx < end; ++idx) {
                auto v = es::block_load<uint32_t, 64>(buf + idx * 64, lprops);
                es::block_store<uint32_t, 64>(buf + idx * 64, v + 1u, sprops);
            }
        }
    }
};

template <bool WriteOnly>
struct SlmBwKernel : EsimdProps {
    uint32_t* sink;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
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
        if constexpr (WriteOnly) {
            // Read back the SLM locations just written so IGC cannot DSE write-only stores,
            // and combine with the accumulator values into an observable sink check.
            es::barrier();
            es::simd<uint32_t, 64> r0 = es::slm_block_load<uint32_t, 64>(base + 0u, al);
            es::simd<uint32_t, 64> r1 = es::slm_block_load<uint32_t, 64>(base + 256u, al);
            es::simd<uint32_t, 64> r2 = es::slm_block_load<uint32_t, 64>(base + 512u, al);
            es::simd<uint32_t, 64> r3 = es::slm_block_load<uint32_t, 64>(base + 768u, al);
            uint32_t x = es::reduce<uint32_t>(r0 ^ r1 ^ r2 ^ r3 ^ a0 ^ a1 ^ a2 ^ a3, std::plus<>{});
            sink[it.get_global_id(0)] = x;
        } else {
            uint32_t x = es::reduce<uint32_t>(a0 ^ a1 ^ a2 ^ a3, std::plus<>{});
            sink[it.get_global_id(0)] = x;
        }
    }
};

struct EmptyKernel {
    void operator()(sycl::nd_item<1>) const {}
};

template <class T>
struct XmxFloatPeakKernel : EsimdProps {
    float* sink;
    const float* seed_ptr;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // Four chains get distinct runtime operands from global memory so IGC cannot CSE them.
        const float sv = seed_ptr[it.get_global_id(0) & 63u];
        es::simd<float, 128> c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        es::simd<T, 256> b0 = T(sv + 0.125f), b1 = T(sv + 0.25f), b2 = T(sv + 0.375f), b3 = T(sv + 0.5f);
        es::simd<T, 128> a0 = T(sv + 0.0625f), a1 = T(sv + 0.1875f), a2 = T(sv + 0.3125f), a3 = T(sv + 0.4375f);
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            c0 = xmx::dpas<8, 8, float, float, T, T>(c0, b0, a0);
            c1 = xmx::dpas<8, 8, float, float, T, T>(c1, b1, a1);
            c2 = xmx::dpas<8, 8, float, float, T, T>(c2, b2, a2);
            c3 = xmx::dpas<8, 8, float, float, T, T>(c3, b3, a3);
        }
        float s = es::reduce<float>(c0, std::plus<>{}) + 3.0f * es::reduce<float>(c1, std::plus<>{})
                + 5.0f * es::reduce<float>(c2, std::plus<>{}) + 7.0f * es::reduce<float>(c3, std::plus<>{});
        sink[it.get_global_id(0)] = s;
    }
};

struct XmxInt8PeakKernel : EsimdProps {
    int32_t* sink;
    const float* seed_ptr;
    int iters;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int sv = int(seed_ptr[it.get_global_id(0) & 63u] * 64.0f);
        es::simd<int32_t, 128> c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        es::simd<int8_t, 512> b0 = int8_t(1 + (sv % 3)), b1 = int8_t(5 + (sv % 3));
        es::simd<int8_t, 512> b2 = int8_t(11 + (sv % 3)), b3 = int8_t(17 + (sv % 3));
        es::simd<int8_t, 256> a0 = int8_t(2 + (sv % 2)), a1 = int8_t(4 + (sv % 2));
        es::simd<int8_t, 256> a2 = int8_t(6 + (sv % 2)), a3 = int8_t(8 + (sv % 2));
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c0, b0, a0);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c1, b1, a1);
            c2 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c2, b2, a2);
            c3 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c3, b3, a3);
        }
        uint32_t s = uint32_t(es::reduce<int32_t>(c0, std::plus<>{})) * 1u
                   ^ uint32_t(es::reduce<int32_t>(c1, std::plus<>{})) * 3u
                   ^ uint32_t(es::reduce<int32_t>(c2, std::plus<>{})) * 5u
                   ^ uint32_t(es::reduce<int32_t>(c3, std::plus<>{})) * 7u;
        sink[it.get_global_id(0)] = static_cast<int32_t>(s);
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
                // Explicit ESIMD fused multiply-add intrinsic (esx::fma -> __esimd_fmadd),
                // unaffected by -ffp-contract=off splitting mul+add.
                a0 = esx::fma(a0, b, c);
                a1 = esx::fma(a1, b, c);
                a2 = esx::fma(a2, b, c);
                a3 = esx::fma(a3, b, c);
            }
        }
        float s = float(es::reduce<float>(es::simd<float, 32>(a0 + a1 + a2 + a3), std::plus<>{}));
        sink[gid] = s;
    }
};

struct Bf16GemmXmxKernel : EsimdProps {
    const bf16* A;       // [M, K] row-major
    const bf16* B_vnni;  // [N/16, K/16, 256] VNNI packed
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
            const int kx = kb * 8;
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

// ============================================================================
// RAII USM / host allocations (clean sycl::free on every path, including errors)
// ============================================================================
struct QueueDrain {
    sycl::queue& q;
    ~QueueDrain() { try { q.wait(); } catch (...) {} }
};

static size_t align_up(size_t v, size_t a) {
    return ((v + a - 1) / a) * a;
}

struct DevAlloc {
    void* p = nullptr;
    sycl::context ctx{};
    size_t bytes = 0;

    DevAlloc() = default;
    DevAlloc(size_t byte_count, size_t alignment, sycl::queue& q) : ctx(q.get_context()) {
        const size_t aligned_bytes = align_up(byte_count, alignment);
        if (aligned_bytes == 0 || byte_count == 0) return;
        p = sycl::aligned_alloc_device(alignment, aligned_bytes, q);
        if (!p) throw std::runtime_error("device allocation failed for " + std::to_string(aligned_bytes) + " bytes");
        bytes = aligned_bytes;
    }
    DevAlloc(const DevAlloc&) = delete;
    DevAlloc& operator=(const DevAlloc&) = delete;
    ~DevAlloc() {
        if (p) sycl::free(p, ctx);
    }
};

struct PinnedAlloc {
    void* p = nullptr;
    sycl::context ctx{};
    PinnedAlloc() = default;
    PinnedAlloc(size_t byte_count, sycl::queue& q) : ctx(q.get_context()) {
        const size_t aligned_bytes = align_up(byte_count, 4096);
        if (aligned_bytes == 0) return;
        p = sycl::aligned_alloc_host(4096, aligned_bytes, q);
        if (!p) throw std::runtime_error("pinned host allocation failed for " + std::to_string(aligned_bytes) + " bytes");
    }
    PinnedAlloc(const PinnedAlloc&) = delete;
    PinnedAlloc& operator=(const PinnedAlloc&) = delete;
    ~PinnedAlloc() {
        if (p) sycl::free(p, ctx);
    }
};

struct PageableAlloc {
    void* p = nullptr;
    PageableAlloc() = default;
    explicit PageableAlloc(size_t byte_count) {
        const size_t aligned_bytes = align_up(byte_count, 4096);
        if (aligned_bytes == 0) return;
        p = std::aligned_alloc(4096, aligned_bytes);
        if (!p) throw std::runtime_error("pageable host allocation failed");
    }
    PageableAlloc(const PageableAlloc&) = delete;
    PageableAlloc& operator=(const PageableAlloc&) = delete;
    ~PageableAlloc() { std::free(p); }
};

// ============================================================================
// BDF normalization & verification
// ============================================================================
static std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static bool parse_hex_field(const std::string& s, uint32_t max_val, uint32_t& out) {
    if (s.empty() || s.size() > 8) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    unsigned long v = std::strtoul(s.c_str(), nullptr, 16);
    if (v > max_val) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

static bool parse_bdf(const std::string& raw, std::string& canonical) {
    std::string s = trim(raw);
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (s.rfind("pci@", 0) == 0) s = s.substr(4);
    std::vector<std::string> colon_parts;
    size_t pos = 0;
    while (true) {
        size_t colon = s.find(':', pos);
        if (colon == std::string::npos) {
            colon_parts.push_back(s.substr(pos));
            break;
        }
        colon_parts.push_back(s.substr(pos, colon - pos));
        pos = colon + 1;
    }
    uint32_t domain = 0, bus = 0, dev = 0, fn = 0;
    std::string dev_s, fn_s;
    if (colon_parts.size() == 3) {
        if (colon_parts[0].size() > 4 || colon_parts[1].size() > 2) return false;
        if (!parse_hex_field(colon_parts[0], 0xffff, domain) ||
            !parse_hex_field(colon_parts[1], 0xff, bus)) return false;
        const size_t dot = colon_parts[2].find('.');
        if (dot == std::string::npos || colon_parts[2].find('.', dot + 1) != std::string::npos) return false;
        dev_s = colon_parts[2].substr(0, dot);
        fn_s = colon_parts[2].substr(dot + 1);
    } else if (colon_parts.size() == 2) {
        if (colon_parts[0].size() > 2) return false;
        if (!parse_hex_field(colon_parts[0], 0xff, bus)) return false;
        const size_t dot = colon_parts[1].find('.');
        if (dot == std::string::npos || colon_parts[1].find('.', dot + 1) != std::string::npos) return false;
        dev_s = colon_parts[1].substr(0, dot);
        fn_s = colon_parts[1].substr(dot + 1);
    } else {
        return false;
    }
    if (dev_s.size() > 2 || fn_s.size() != 1) return false;
    if (!parse_hex_field(dev_s, 0x1f, dev) || !parse_hex_field(fn_s, 7, fn)) return false;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%u",
                  static_cast<unsigned>(domain), static_cast<unsigned>(bus),
                  static_cast<unsigned>(dev), static_cast<unsigned>(fn));
    canonical = buf;
    return true;
}

static std::string extract_bdf(const std::string& text) {
    std::string direct;
    if (parse_bdf(text, direct)) return direct;
    // Only accept complete whitespace-delimited tokens (with optional surrounding
    // brackets/quotes/commas); never substring-match inside e.g. 0000:43:00.10 or "unknown".
    std::istringstream ss(text);
    std::string tok;
    while (ss >> tok) {
        const size_t first = tok.find_first_not_of("\"'([<");
        const size_t last = tok.find_last_not_of("\"')]> ,;");
        if (first == std::string::npos || last == std::string::npos || last < first) continue;
        if (parse_bdf(tok.substr(first, last - first + 1), direct)) return direct;
    }
    return "";
}

static std::string format_pci_address(uint32_t domain, uint32_t bus, uint32_t dev, uint32_t fn) {
    if (domain > 0xffffu || bus > 0xffu || dev > 0x1fu || fn > 7u) return "";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%u",
                  static_cast<unsigned>(domain), static_cast<unsigned>(bus),
                  static_cast<unsigned>(dev), static_cast<unsigned>(fn));
    return buf;
}

static std::string query_bdf_ze(const sycl::device& dev) {
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return "";
        void* lib = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libze_loader.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return "";
        using FnPci = ze_result_t (ZE_APICALL *)(ze_device_handle_t, ze_pci_ext_properties_t*);
        FnPci fn = nullptr;
        void* sym = dlsym(lib, "zeDevicePciGetPropertiesExt");
        static_assert(sizeof(fn) == sizeof(sym), "function pointer size mismatch");
        std::memcpy(&fn, &sym, sizeof(fn));
        if (!fn) {
            dlclose(lib);
            return "";
        }
        auto native_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        ze_pci_ext_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        props.pNext = nullptr;
        const ze_result_t rc = fn(reinterpret_cast<ze_device_handle_t>(native_dev), &props);
        dlclose(lib);
        if (rc != ZE_RESULT_SUCCESS) return "";
        return format_pci_address(props.address.domain, props.address.bus,
                                  props.address.device, props.address.function);
    } catch (...) {
        return "";
    }
}

static std::string query_pci_bdf(const sycl::device& dev, std::string& source) {
    try {
        if (dev.has(sycl::aspect::ext_intel_pci_address)) {
            const std::string raw = dev.get_info<sycl::ext::intel::info::device::pci_address>();
            const std::string bdf = extract_bdf(raw);
            if (!bdf.empty()) {
                source = "sycl:ext_intel_pci_address";
                return bdf;
            }
        }
    } catch (...) {
    }
    const std::string zebdf = query_bdf_ze(dev);
    if (!zebdf.empty()) {
        source = "ze:zeDevicePciGetPropertiesExt";
        return zebdf;
    }
    source = "unavailable";
    return "";
}

static bool sysfs_bdf_exists(const std::string& bdf) {
    if (bdf.empty()) return false;
    const std::string path = "/sys/bus/pci/devices/" + bdf + "/vendor";
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

static bool read_memavailable_kib(uint64_t& out_kib) {
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream is(line.substr(13));
            uint64_t kb = 0;
            if (is >> kb && kb > 0) {
                out_kib = kb;
                return true;
            }
            return false;
        }
    }
    return false;
}

// ============================================================================
// CLI & memory planning
// ============================================================================
struct Options {
    int device_idx = 0;
    std::string expect_bdf;
    std::string json_path = "xe_calib.json";
    bool quick = false;
    uint64_t max_vram_mib_arg = 0;
    uint64_t max_pcie_mib_arg = 0;
    bool sec_vram = true, sec_cache = true, sec_slm = true, sec_compute = true;
    bool sec_gemm = true, sec_gemv = true, sec_launch = true, sec_pcie = true;
};

static bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    for (char c : s) if (c < '0' || c > '9') return false;
    auto res = std::from_chars(s.data(), s.data() + s.size(), out, 10);
    return res.ec == std::errc{} && res.ptr == s.data() + s.size();
}

static void set_sections(Options& opt, const std::string& csv) {
    opt.sec_vram = opt.sec_cache = opt.sec_slm = opt.sec_compute = false;
    opt.sec_gemm = opt.sec_gemv = opt.sec_launch = opt.sec_pcie = false;
    std::istringstream ss(csv);
    std::string item;
    bool any = false;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (item.empty()) continue;
        any = true;
        if (item == "all") {
            opt.sec_vram = opt.sec_cache = opt.sec_slm = opt.sec_compute = true;
            opt.sec_gemm = opt.sec_gemv = opt.sec_launch = opt.sec_pcie = true;
        } else if (item == "vram") opt.sec_vram = true;
        else if (item == "cache") opt.sec_cache = true;
        else if (item == "slm") opt.sec_slm = true;
        else if (item == "compute") opt.sec_compute = true;
        else if (item == "gemm") opt.sec_gemm = true;
        else if (item == "gemv") opt.sec_gemv = true;
        else if (item == "launch") opt.sec_launch = true;
        else if (item == "pcie") opt.sec_pcie = true;
        else throw std::invalid_argument("unknown section '" + item + "' in --sections");
    }
    if (!any) throw std::invalid_argument("--sections must not be empty");
}

static void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --device <idx>        GPU index (sorted by PCI BDF; default 0)\n"
              << "  --expect-bdf <bdf>    Fail closed unless selected GPU PCI BDF matches\n"
              << "  --json <path>         Output JSON path (default xe_calib.json)\n"
              << "  --quick               Short smoke mode (~5s, fewer reps/subset)\n"
              << "  --sections <csv>      all|vram,cache,slm,compute,gemm,gemv,launch,pcie\n"
              << "  --max-vram-mib <N>    Working-set budget MiB (0=auto; always <=25% global_mem_size)\n"
              << "  --max-pcie-mib <N>    Max PCIe transfer MiB (0=auto: 64 MiB if MemAvailable<4 GiB, else 256)\n";
}

static bool parse_args(int argc, char** argv, Options& opt, std::string& err) {
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto need_val = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
                return argv[++i];
            };
            if (a == "--help" || a == "-h") {
                print_usage(argv[0]);
                return false;
            } else if (a == "--device") {
                uint64_t v = 0;
                if (!parse_u64_strict(need_val("--device"), v) || v > 100000) {
                    err = "--device expects a non-negative integer"; return false;
                }
                opt.device_idx = static_cast<int>(v);
            } else if (a == "--expect-bdf") {
                const std::string raw = need_val("--expect-bdf");
                std::string canon;
                if (!parse_bdf(raw, canon)) {
                    err = "invalid PCI BDF in --expect-bdf: '" + raw + "'"; return false;
                }
                opt.expect_bdf = canon;
            } else if (a == "--json") {
                opt.json_path = need_val("--json");
                if (opt.json_path.empty()) { err = "--json path must not be empty"; return false; }
            } else if (a == "--quick") {
                opt.quick = true;
            } else if (a == "--sections") {
                set_sections(opt, need_val("--sections"));
            } else if (a == "--max-vram-mib") {
                uint64_t v = 0;
                if (!parse_u64_strict(need_val("--max-vram-mib"), v) || v > (1ull << 20)) {
                    err = "--max-vram-mib expects an integer in [0, 1048576]"; return false;
                }
                opt.max_vram_mib_arg = v;
            } else if (a == "--max-pcie-mib") {
                uint64_t v = 0;
                if (!parse_u64_strict(need_val("--max-pcie-mib"), v) || v > 65536) {
                    err = "--max-pcie-mib expects an integer in [0, 65536]"; return false;
                }
                opt.max_pcie_mib_arg = v;
            } else {
                err = "unknown argument '" + a + "'";
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

struct ShapeSpec {
    const char* tag;
    int N, K;
};

static void append_unique(std::vector<size_t>& v, size_t x) {
    if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
}

struct WorkPlan {
    uint64_t budget_mib = 0;
    size_t budget_bytes = 0;
    size_t buf_bytes = 0;
    uint64_t pcie_max_mib = 256;
    size_t pcie_max_bytes = 0;
    std::vector<size_t> vram_sizes;
    std::vector<size_t> cache_ws;
    std::vector<size_t> pcie_sizes;
    std::vector<size_t> pcie_bidir_sizes;
    std::vector<ShapeSpec> shapes;
    std::vector<int> gemm_m;
    size_t max_k = 0, max_n = 0, max_m = 0;
    size_t dA_bytes = 0, dC_bytes = 0, dX_bytes = 0, dY_bytes = 0;
};

static uint64_t compute_pcie_max_mib(uint64_t arg, uint64_t& avail_kib_out) {
    if (!read_memavailable_kib(avail_kib_out)) {
        throw std::runtime_error("/proc/meminfo MemAvailable unreadable; refusing PCIe host allocations");
    }
    uint64_t pcie_mib = 0;
    if (arg > 0) {
        pcie_mib = arg;
    } else {
        pcie_mib = (avail_kib_out < 4ull * 1024ull * 1024ull) ? 64ull : 256ull;
    }
    // Keep the 3 host buffers (h_pinned, h_page, h_pinned2) under half of MemAvailable.
    // Host total is 2*pcie_mib + bidir_mib <= 3*pcie_mib; shrink only in auto mode.
    if (arg == 0) {
        const uint64_t avail_mib = avail_kib_out / 1024ull;
        while (pcie_mib > 1 && 3ull * pcie_mib > avail_mib / 2ull) pcie_mib /= 2ull;
    }
    return std::max<uint64_t>(1, pcie_mib);
}

static WorkPlan make_plan(const Options& opt, size_t gmem_bytes) {
    WorkPlan p;
    const uint64_t cap25_mib = static_cast<uint64_t>((gmem_bytes / 4) / kMiB);
    const uint64_t req_mib = opt.max_vram_mib_arg > 0
        ? std::min<uint64_t>(opt.max_vram_mib_arg, cap25_mib)
        : cap25_mib;
    p.budget_mib = req_mib;
    p.budget_bytes = static_cast<size_t>(req_mib * kMiB);
    uint64_t avail_kib = 0;
    if (opt.sec_pcie) {
        p.pcie_max_mib = compute_pcie_max_mib(opt.max_pcie_mib_arg, avail_kib);
    } else {
        p.pcie_max_mib = opt.max_pcie_mib_arg > 0 ? opt.max_pcie_mib_arg : 64;
        if (!read_memavailable_kib(avail_kib) && p.pcie_max_mib > 64) {
            throw std::runtime_error("/proc/meminfo MemAvailable unreadable for >64 MiB host budget");
        }
    }
    p.pcie_max_bytes = static_cast<size_t>(p.pcie_max_mib * kMiB);

    const bool need_shared = opt.sec_vram || opt.sec_cache || opt.sec_gemm ||
                             opt.sec_gemv || opt.sec_pcie;
    const std::vector<size_t> cand_buf_mib = need_shared
        ? std::vector<size_t>{512, 384, 256, 192, 128, 96, 64, 32, 16}
        : std::vector<size_t>{16};
    const std::vector<ShapeSpec> all_shapes = {
        {"2048x2048", 2048, 2048},
        {"4096x4096", 4096, 4096},
        {"14336x4096", 14336, 4096},
        {"16384x6656", 16384, 6656},
    };
    const std::vector<size_t> full_cache_ws = {
        4ull<<10, 8ull<<10, 16ull<<10, 32ull<<10, 64ull<<10, 128ull<<10, 256ull<<10, 512ull<<10,
        1ull<<20, 2ull<<20, 4ull<<20, 8ull<<20, 12ull<<20, 16ull<<20, 18ull<<20, 20ull<<20,
        24ull<<20, 32ull<<20, 64ull<<20, 128ull<<20, 256ull<<20
    };
    const std::vector<size_t> quick_cache_ws = {
        4ull<<10, 64ull<<10, 1ull<<20, 16ull<<20, 32ull<<20, 64ull<<20, 256ull<<20
    };
    const std::vector<int> m_full = {16, 32, 128, 256, 512, 4096};
    const std::vector<int> m_quick = {16, 128, 512, 4096};
    const std::vector<int>& m_cand = opt.quick ? m_quick : m_full;
    constexpr size_t kFixedSmall = 4ull * 1024ull * 1024ull; // sinks + seeds + allocator slack

    for (size_t cand_mib : cand_buf_mib) {
        const size_t buf_bytes = cand_mib * static_cast<size_t>(kMiB);
        std::vector<size_t> vram_sizes, cache_ws, pcie_sizes, bidir_sizes;
        std::vector<ShapeSpec> shapes;

        if (opt.sec_vram) {
            for (size_t mb : {size_t(256), size_t(512)}) {
                if (mb <= cand_mib) vram_sizes.push_back(mb);
            }
            if (opt.quick && !vram_sizes.empty()) {
                vram_sizes = {vram_sizes.back()};
            } else if (vram_sizes.empty() && cand_mib >= 16) {
                vram_sizes = {std::min<size_t>(cand_mib, 256)};
            }
        }
        if (opt.sec_cache) {
            for (size_t ws : (opt.quick ? quick_cache_ws : full_cache_ws)) {
                if (ws <= buf_bytes) cache_ws.push_back(ws);
            }
        }
        if (opt.sec_pcie) {
            for (size_t sz : {4ull<<10, 16ull<<10, 64ull<<10, 256ull<<10, 1ull<<20,
                              4ull<<20, 16ull<<20, 64ull<<20, 256ull<<20}) {
                if (sz <= p.pcie_max_bytes && sz <= buf_bytes && sz % 4096 == 0) pcie_sizes.push_back(sz);
            }
            const size_t pcie_cap = std::min(p.pcie_max_bytes, buf_bytes) & ~size_t(4095);
            if (pcie_cap >= 4096) {
                append_unique(pcie_sizes, pcie_cap);
                std::sort(pcie_sizes.begin(), pcie_sizes.end());
            }
            for (size_t sz : {64ull<<20, 256ull<<20}) {
                if (sz <= p.pcie_max_bytes && sz <= buf_bytes) bidir_sizes.push_back(sz);
            }
            if (bidir_sizes.empty() && pcie_cap >= 4096) bidir_sizes = {pcie_cap};
            if (opt.quick) {
                const size_t keep = std::min(p.pcie_max_bytes, buf_bytes);
                pcie_sizes.clear();
                for (size_t sz : {4ull<<10, 256ull<<10, 4ull<<20, 16ull<<20, 64ull<<20}) {
                    if (sz <= keep) pcie_sizes.push_back(sz);
                }
                append_unique(pcie_sizes, keep & ~size_t(4095));
                std::sort(pcie_sizes.begin(), pcie_sizes.end());
                bidir_sizes = {keep & ~size_t(4095)};
            }
        }

        for (const auto& sh : all_shapes) {
            const size_t b_bytes = size_t(sh.N) * size_t(sh.K) * sizeof(bf16);
            if (b_bytes <= buf_bytes) shapes.push_back(sh);
        }
        if (opt.quick && shapes.size() > 2) {
            shapes = {shapes.front(), shapes.back()};
        }

        size_t max_k = 0, max_n = 0;
        for (const auto& sh : shapes) {
            max_k = std::max<size_t>(max_k, size_t(sh.K));
            max_n = std::max<size_t>(max_n, size_t(sh.N));
        }
        const size_t dX_bytes = align_up(max_k * sizeof(float), 64);
        const size_t dY_bytes = align_up(max_n * sizeof(float), 64);
        const size_t three_bufs = 3 * buf_bytes;
        const size_t fixed_total = three_bufs + dX_bytes + dY_bytes + kFixedSmall;

        std::vector<int> gemm_m;
        size_t max_m = 0, dA_bytes = 0, dC_bytes = 0;
        if (fixed_total <= p.budget_bytes) {
            const size_t avail_ad = p.budget_bytes - fixed_total;
            for (int m : m_cand) {
                const size_t a_bytes = align_up(size_t(m) * max_k * sizeof(bf16), 64);
                const size_t c_bytes = align_up(size_t(m) * max_n * sizeof(float), 64);
                if (a_bytes + c_bytes <= avail_ad) {
                    gemm_m.push_back(m);
                    max_m = size_t(m);
                    dA_bytes = a_bytes;
                    dC_bytes = c_bytes;
                }
            }
        }

        const bool fits_budget = (fixed_total + dA_bytes + dC_bytes <= p.budget_bytes);
        const bool vram_ok = !opt.sec_vram || !vram_sizes.empty();
        const bool cache_ok = !opt.sec_cache || !cache_ws.empty();
        const bool gemm_ok = !opt.sec_gemm || (!shapes.empty() && !gemm_m.empty());
        const bool gemv_ok = !opt.sec_gemv || !shapes.empty();
        const size_t max_bidir_bytes = bidir_sizes.empty() ? 0 : *std::max_element(bidir_sizes.begin(), bidir_sizes.end());
        // Exact host allocation footprint: h_pinned (pcie_max) + h_page (pcie_max) + h_pinned2 (max_bidir).
        const size_t host_alloc_bytes = 2 * p.pcie_max_bytes + max_bidir_bytes;
        const uint64_t host_budget_bytes = (avail_kib * 1024ull) / 2ull;
        const bool host_ram_ok = !opt.sec_pcie ||
            (avail_kib > 0 && host_alloc_bytes <= host_budget_bytes);
        const bool pcie_ok = !opt.sec_pcie || (!pcie_sizes.empty() && !bidir_sizes.empty() &&
                                               pcie_sizes.back() <= p.pcie_max_bytes && host_ram_ok);

        if (fits_budget && vram_ok && cache_ok && gemm_ok && gemv_ok && pcie_ok) {
            p.buf_bytes = buf_bytes;
            p.vram_sizes = std::move(vram_sizes);
            p.cache_ws = std::move(cache_ws);
            p.pcie_sizes = std::move(pcie_sizes);
            p.pcie_bidir_sizes = std::move(bidir_sizes);
            p.shapes = std::move(shapes);
            p.gemm_m = std::move(gemm_m);
            p.max_k = max_k;
            p.max_n = max_n;
            p.max_m = max_m;
            p.dA_bytes = dA_bytes;
            p.dC_bytes = dC_bytes;
            p.dX_bytes = dX_bytes;
            p.dY_bytes = dY_bytes;
            return p;
        }
    }
    throw std::runtime_error("effective max_vram_mib budget (" + std::to_string(p.budget_mib) +
                             " MiB) or host MemAvailable budget is too small for the requested sections");
}

static std::vector<sycl::device> enumerate_gpus() {
    std::vector<sycl::platform> platforms = sycl::platform::get_platforms();
    std::vector<sycl::platform> intel_platforms;
    for (const auto& pl : platforms) {
        const std::string v = pl.get_info<sycl::info::platform::vendor>();
        if (v.find("Intel") != std::string::npos || v.find("intel") != std::string::npos) {
            intel_platforms.push_back(pl);
        }
    }
    // Fail closed: never fall back to non-Intel platforms when no Intel platform exists.
    std::vector<sycl::device> devs;
    std::set<std::string> seen_bdf;
    for (const auto& pl : intel_platforms) {
        for (const auto& d : pl.get_devices(sycl::info::device_type::gpu)) {
            std::string src;
            const std::string bdf = query_pci_bdf(d, src);
            if (!bdf.empty() && !seen_bdf.insert(bdf).second) continue;
            devs.push_back(d);
        }
    }
    std::sort(devs.begin(), devs.end(), [](const sycl::device& a, const sycl::device& b) {
        std::string sa, sb;
        const std::string ba = query_pci_bdf(a, sa);
        const std::string bb = query_pci_bdf(b, sb);
        if (ba.empty() != bb.empty()) return !ba.empty();
        if (ba != bb) return ba < bb;
        return a.get_info<sycl::info::device::name>() < b.get_info<sycl::info::device::name>();
    });
    return devs;
}

// Read-only cold-DRAM flush sized well above L2 (~24 MiB on B70), never L2-uncached writes.
static void flush_cold_dram(sycl::queue& q, const uint32_t* flush_src, uint32_t* sink, size_t flush_bytes) {
    const size_t n_vec64 = flush_bytes / 256;
    if (n_vec64 == 0) return;
    const size_t grid = std::min<size_t>(16384, std::max<size_t>(64, (n_vec64 / 64) * 64));
    q.parallel_for(sycl::nd_range<1>({grid}, {64}),
                   ColdDramFlushKernel{{}, flush_src, sink, n_vec64}).wait();
}

// ============================================================================
// Section runners (return JSON array/object fragments)
// ============================================================================
struct SharedBufs {
    uint32_t* a = nullptr;
    uint32_t* b = nullptr;
    uint32_t* c = nullptr;
    uint32_t* sink_u32 = nullptr;
    float* sink_f32 = nullptr;
    int32_t* sink_i32 = nullptr;
    float* seed_f32 = nullptr;
};

static std::string run_vram_bw(sycl::queue& q, const Options& opt, const WorkPlan& plan,
                               const SharedBufs& buf) {
    if (!opt.sec_vram) return "[]";
    std::cout << "[vram] vram_bw...\n";
    const int warmups = opt.quick ? 2 : 5;
    const int reps = opt.quick ? 5 : 20;
    const size_t vram_grid = 16384;
    std::ostringstream js;
    js << "[\n";
    bool first = true;
    for (size_t mb : plan.vram_sizes) {
        const size_t bytes = mb * static_cast<size_t>(kMiB);
        const size_t n_vec = bytes / 256;
        auto bench_bw = [&](const char* op, int byte_mult, auto launch_fn) {
            for (int w = 0; w < warmups; ++w) launch_fn().wait();
            TimedSamples ts;
            for (int r = 0; r < reps; ++r) {
                auto t0 = clk::now();
                auto ev = launch_fn();
                ev.wait();
                ts.add(ev, t0, clk::now());
            }
            const double total_bytes = double(bytes) * double(byte_mult);
            const auto gbps_of = [total_bytes](double us) { return total_bytes / (us * 1000.0); };
            const auto ms_of = [](double us) { return us / 1000.0; };
            const auto prim_gbps = ts.primary(gbps_of);
            auto st = compute_stats(prim_gbps);
            const auto gpu_st = compute_stats(ts.device_only(ms_of));  // device timestamps ONLY
            const auto host_st = compute_stats(ts.host_only(ms_of));   // host wall time ONLY
            const auto host_gbps_st = compute_stats(ts.host_only(gbps_of));
            const char* src = ts.source();
            if (!first) js << ",\n";
            first = false;
            js << "    {\"op\": \"" << op << "\", \"size_mib\": " << mb
               << ", \"byte_mult\": " << byte_mult
               << ", \"profiling_source\": \"" << src << "\""
               << ", \"sample_reps\": " << ts.reps
               << ", \"dropped_device_samples\": " << (ts.reps - ts.dev_us.size())
               << ", \"gbps_stats\": " << fmt_stats(st, 2)
               << ", \"gpu_ms_stats\": " << fmt_stats(gpu_st, 4)
               << ", \"host_ms_stats\": " << fmt_stats(host_st, 4)
               << ", \"host_gbps_stats\": " << fmt_stats(host_gbps_st, 2)
               << ", \"raw_gbps\": " << fmt_vec(prim_gbps, 2) << "}";
            std::cout << "  " << op << " " << mb << " MiB: median=" << std::fixed << std::setprecision(2)
                      << st.median << " GB/s (max=" << st.max << ", source=" << src << ")\n";
        };
        bench_bw("ro_streaming", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramReadKernel<true>{{}, buf.a, buf.sink_u32, n_vec});
        });
        bench_bw("ro_default", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramReadKernel<false>{{}, buf.a, buf.sink_u32, n_vec});
        });
        bench_bw("wo_streaming", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramWriteKernel<true>{{}, buf.c, n_vec, 7u});
        });
        bench_bw("wo_default", 1, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramWriteKernel<false>{{}, buf.c, n_vec, 7u});
        });
        bench_bw("copy_streaming", 2, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramCopyKernel<true>{{}, buf.a, buf.c, n_vec});
        });
        bench_bw("copy_default", 2, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramCopyKernel<false>{{}, buf.a, buf.c, n_vec});
        });
        bench_bw("triad_streaming", 3, [&]() {
            return q.parallel_for(sycl::nd_range<1>({vram_grid}, {64}), VramTriadKernel<true>{{}, buf.a, buf.b, buf.c, n_vec});
        });
        bench_bw("sycl_memcpy_d2d", 2, [&]() {
            return q.memcpy(buf.c, buf.a, bytes);
        });
    }
    js << "\n  ]";
    return js.str();
}

static std::string run_cache_sweep(sycl::queue& q, const Options& opt, const WorkPlan& plan,
                                   const SharedBufs& buf) {
    if (!opt.sec_cache) return "[]";
    std::cout << "[cache] cache_sweep...\n";
    const int warmups = opt.quick ? 1 : 3;
    const int reps = opt.quick ? 3 : 10;
    const size_t target_bytes = opt.quick ? (256ull << 20) : (2ull << 30);
    std::ostringstream js;
    js << "[\n";
    bool first = true;
    for (size_t ws : plan.cache_ws) {
        const size_t n_vec = ws / 256;
        const size_t grid = (ws < (64ull << 10)) ? 4096 : 16384;
        const size_t active_workers = std::min(grid, n_vec);
        const int iters = int(std::max<size_t>(4, std::min<size_t>(4096, target_bytes / (grid * 256))));
        // Disjoint contiguous slices per active worker touch every vector exactly once per
        // iteration: actual bytes touched per iter == n_vec * 256 B (not grid * 256 B).
        const double total_bytes = double(n_vec) * double(iters) * 256.0;
        for (const char* mode : {"ro", "rw"}) {
            const bool is_ro = std::strcmp(mode, "ro") == 0;
            auto run_one = [&]() {
                if (is_ro)
                    return q.parallel_for(sycl::nd_range<1>({grid}, {64}), CacheReadKernel{{}, buf.a, buf.sink_u32, n_vec, iters});
                return q.parallel_for(sycl::nd_range<1>({grid}, {64}), CacheRwKernel{{}, buf.c, n_vec, iters});
            };
            for (int w = 0; w < warmups; ++w) run_one().wait();
            const double traffic = total_bytes * (is_ro ? 1.0 : 2.0);
            const auto gbps_of = [traffic](double us) { return traffic / (us * 1000.0); };
            TimedSamples ts;
            for (int r = 0; r < reps; ++r) {
                auto t0 = clk::now();
                auto ev = run_one();
                ev.wait();
                ts.add(ev, t0, clk::now());
            }
            const auto prim = ts.primary(gbps_of);
            auto st = compute_stats(prim);
            if (!first) js << ",\n";
            first = false;
            js << "    {\"mode\": \"" << mode << "\", \"ws_bytes\": " << ws
               << ", \"grid\": " << grid << ", \"active_workers\": " << active_workers << ", \"iters\": " << iters
               << ", \"profiling_source\": \"" << ts.source() << "\""
               << ", \"dropped_device_samples\": " << (ts.reps - ts.dev_us.size())
               << ", \"gbps_stats\": " << fmt_stats(st, 2)
               << ", \"device_gbps_stats\": " << fmt_stats(compute_stats(ts.device_only(gbps_of)), 2)
               << ", \"host_gbps_stats\": " << fmt_stats(compute_stats(ts.host_only(gbps_of)), 2)
               << ", \"raw_gbps\": " << fmt_vec(prim, 2) << "}";
            std::cout << "  cache " << mode << " " << (ws >= (1ull<<20) ? std::to_string(ws>>20) + "M" : std::to_string(ws>>10) + "K")
                      << ": median=" << std::fixed << std::setprecision(1) << st.median << " GB/s\n";
        }
    }
    js << "\n  ]";
    return js.str();
}

static std::string run_slm_bw(sycl::queue& q, const Options& opt, size_t lmem_bytes,
                              size_t max_wg, const SharedBufs& buf) {
    if (!opt.sec_slm) return "[]";
    std::cout << "[slm] slm_bw...\n";
    if (lmem_bytes < 32768 || max_wg < 32) {
        std::cout << "  SKIPPED slm_bw: local_mem_size=" << lmem_bytes
                  << " B or max_work_group_size=" << max_wg << " below 32 KiB / 32-thread requirement\n";
        return "[]";
    }
    const int warmups = opt.quick ? 1 : 3;
    const int reps = opt.quick ? 3 : 10;
    const int iters = opt.quick ? 300 : 2000;
    std::ostringstream js;
    js << "[\n";
    bool first = true;
    for (const char* mode : {"read", "write"}) {
        const bool is_read = std::strcmp(mode, "read") == 0;
        const size_t wgs = 512;
        const size_t local = 32;
        const double bytes = double(wgs) * double(local) * double(iters) * 1024.0;
        auto run_slm = [&]() {
            if (is_read)
                return q.parallel_for(sycl::nd_range<1>({wgs * local}, {local}), SlmBwKernel<false>{{}, buf.sink_u32, iters});
            return q.parallel_for(sycl::nd_range<1>({wgs * local}, {local}), SlmBwKernel<true>{{}, buf.sink_u32, iters});
        };
        for (int w = 0; w < warmups; ++w) run_slm().wait();
        const auto tbps_of = [bytes](double us) { return bytes / (us * 1e6); };
        TimedSamples ts;
        for (int r = 0; r < reps; ++r) {
            auto t0 = clk::now();
            auto ev = run_slm();
            ev.wait();
            ts.add(ev, t0, clk::now());
        }
        const auto prim = ts.primary(tbps_of);
        auto st = compute_stats(prim);
        if (!first) js << ",\n";
        first = false;
        js << "    {\"mode\": \"" << mode << "\", \"profiling_source\": \"" << ts.source() << "\""
           << ", \"dropped_device_samples\": " << (ts.reps - ts.dev_us.size())
           << ", \"tbps_stats\": " << fmt_stats(st, 3)
           << ", \"device_tbps_stats\": " << fmt_stats(compute_stats(ts.device_only(tbps_of)), 3)
           << ", \"host_tbps_stats\": " << fmt_stats(compute_stats(ts.host_only(tbps_of)), 3)
           << ", \"raw_tbps\": " << fmt_vec(prim, 3) << "}";
        std::cout << "  slm " << mode << ": median=" << std::fixed << std::setprecision(2) << st.median << " TB/s\n";
    }
    js << "\n  ]";
    return js.str();
}

static std::string run_launch_sync(sycl::queue& q, const Options& opt) {
    if (!opt.sec_launch) return "{}";
    std::cout << "[launch] launch_sync...\n";
    const int warmups = opt.quick ? 5 : 20;
    const int single_reps = opt.quick ? 40 : 200;
    const int sync_reps = opt.quick ? 30 : 100;
    const int burst_reps = opt.quick ? 4 : 15;
    for (int w = 0; w < warmups; ++w)
        q.parallel_for(sycl::nd_range<1>({1}, {1}), EmptyKernel{}).wait();

    std::vector<double> single_us;
    for (int r = 0; r < single_reps; ++r) {
        auto t0 = clk::now();
        q.parallel_for(sycl::nd_range<1>({1}, {1}), EmptyKernel{}).wait();
        auto t1 = clk::now();
        single_us.push_back(now_us(t0, t1));
    }
    std::ostringstream js;
    js << "{\n";
    js << "    \"single_submit_wait_us\": " << fmt_stats(compute_stats(single_us), 3) << ",\n";
    js << "    \"single_submit_wait_raw_us\": " << fmt_vec(single_us, 3) << ",\n";

    std::vector<double> ev_wait_us, barrier_us;
    for (int r = 0; r < sync_reps; ++r) {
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
    bool first = true;
    for (int n : {1, 10, 50, 200, 500}) {
        std::vector<double> wall_per_k, submit_per_k, gpu_dur, gpu_gap;
        for (int r = 0; r < burst_reps; ++r) {
            std::vector<sycl::event> evs;
            evs.reserve(static_cast<size_t>(n));
            auto t0 = clk::now();
            for (int i = 0; i < n; ++i)
                evs.push_back(q.parallel_for(sycl::nd_range<1>({1}, {1}), EmptyKernel{}));
            auto ts = clk::now();
            q.wait();
            auto t1 = clk::now();
            submit_per_k.push_back(now_us(t0, ts) / double(n));
            wall_per_k.push_back(now_us(t0, t1) / double(n));
            for (int i = 0; i < n; ++i) {
                try {
                    auto cs = evs[static_cast<size_t>(i)].get_profiling_info<sycl::info::event_profiling::command_start>();
                    auto ce = evs[static_cast<size_t>(i)].get_profiling_info<sycl::info::event_profiling::command_end>();
                    const int64_t cs_ns = static_cast<int64_t>(cs);
                    const int64_t ce_ns = static_cast<int64_t>(ce);
                    if (ce_ns <= cs_ns) continue;
                    gpu_dur.push_back(double(ce_ns - cs_ns) / 1000.0);
                    if (i > 0) {
                        auto pe = evs[static_cast<size_t>(i - 1)].get_profiling_info<sycl::info::event_profiling::command_end>();
                        const int64_t pe_ns = static_cast<int64_t>(pe);
                        if (cs_ns > pe_ns) gpu_gap.push_back(double(cs_ns - pe_ns) / 1000.0);
                    }
                } catch (...) {
                }
            }
        }
        const size_t expected_dur = size_t(n) * size_t(burst_reps);
        const size_t expected_gap = size_t(n > 1 ? n - 1 : 0) * size_t(burst_reps);
        const bool dur_ok = gpu_dur.size() == expected_dur && expected_dur > 0;
        const bool gap_ok = gpu_gap.size() == expected_gap;
        // "device" ONLY when no burst timestamp was dropped for either duration or inter-kernel gap.
        const char* src = (dur_ok && gap_ok) ? "device" : "unavailable";
        if (!first) js << ",\n";
        first = false;
        js << "      {\"n\": " << n
           << ", \"profiling_source\": \"" << src << "\""
           << ", \"gpu_kernel_dur_profiling_source\": \"" << (dur_ok ? "device" : "unavailable") << "\""
           << ", \"gpu_inter_kernel_gap_profiling_source\": \"" << (gap_ok ? "device" : "unavailable") << "\""
           << ", \"expected_kernel_durations\": " << expected_dur
           << ", \"valid_kernel_durations\": " << gpu_dur.size()
           << ", \"expected_gaps\": " << expected_gap
           << ", \"valid_gaps\": " << gpu_gap.size()
           << ", \"submit_us_per_k\": " << fmt_stats(compute_stats(submit_per_k), 3)
           << ", \"wall_us_per_k\": " << fmt_stats(compute_stats(wall_per_k), 3)
           << ", \"gpu_kernel_dur_us\": " << fmt_stats(compute_stats(gpu_dur), 3)
           << ", \"gpu_inter_kernel_gap_us\": " << fmt_stats(compute_stats(gpu_gap), 3) << "}";
        std::cout << "  burst N=" << n << ": wall=" << std::fixed << std::setprecision(2)
                  << compute_stats(wall_per_k).median << " us/k, gpu_gap="
                  << (gpu_gap.empty() ? 0.0 : compute_stats(gpu_gap).median) << " us\n";
    }
    js << "\n    ]\n  }";
    return js.str();
}

// Deterministic SplitMix64 high-entropy fills (FlatCCS-incompressible, no uniform 0x3c/0x5a patterns).
static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void fill_host_prng(void* dst, size_t bytes, uint64_t seed) {
    uint64_t s = seed ? seed : 1ull;
    auto* p = static_cast<uint8_t*>(dst);
    size_t off = 0;
    while (off + sizeof(uint64_t) <= bytes) {
        const uint64_t v = splitmix64(s);
        std::memcpy(p + off, &v, sizeof(v));
        off += sizeof(uint64_t);
    }
    if (off < bytes) {
        const uint64_t v = splitmix64(s);
        std::memcpy(p + off, &v, bytes - off);
    }
}

// Bounded finite floating-point operand fills for GEMM/GEMV: uniform values in (-1, 1), never NaN/Inf/subnormal.
static float prng_unit_float(uint64_t& s) {
    return float(splitmix64(s) >> 40) * (1.0f / 16777216.0f);  // [0, 1) from 24 random bits
}

static uint16_t float_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static void fill_device_uniform_f32(sycl::queue& q, void* dst, size_t count, uint64_t seed) {
    if (!dst || count == 0) return;
    const size_t chunk = std::min<size_t>(count, size_t(1) << 18);  // 1 MiB staging chunks
    std::vector<float> staging(chunk);
    uint64_t s = seed ? seed : 1ull;
    for (size_t off = 0; off < count; off += chunk) {
        const size_t n = std::min(chunk, count - off);
        for (size_t i = 0; i < n; ++i) staging[i] = 2.0f * prng_unit_float(s) - 1.0f;
        q.memcpy(static_cast<uint8_t*>(dst) + off * sizeof(float), staging.data(), n * sizeof(float)).wait();
    }
}

static void fill_device_uniform_bf16(sycl::queue& q, void* dst, size_t count, uint64_t seed) {
    if (!dst || count == 0) return;
    const size_t chunk = std::min<size_t>(count, size_t(1) << 19);  // 1 MiB staging chunks
    std::vector<uint16_t> staging(chunk);
    uint64_t s = seed ? seed : 1ull;
    for (size_t off = 0; off < count; off += chunk) {
        const size_t n = std::min(chunk, count - off);
        for (size_t i = 0; i < n; ++i) staging[i] = float_to_bf16_rne(2.0f * prng_unit_float(s) - 1.0f);
        q.memcpy(static_cast<uint8_t*>(dst) + off * sizeof(uint16_t), staging.data(), n * sizeof(uint16_t)).wait();
    }
}

// Dual BF16/FP16-safe weights: random sign, FP16 exponent e16 in [1,15] (normal FP16 in [2^-14, 2)), random mantissa.
// Bit 14 is always 0 so BF16 exponent (e16<<3)|top3mant lies in [8,127] -> normal BF16 in (0, 2), never NaN/Inf/subnormal.
static void fill_device_bounded_bf16_fp16(sycl::queue& q, void* dst, size_t bytes, uint64_t seed) {
    if (!dst || bytes < sizeof(uint16_t)) return;
    const size_t total_u16 = bytes / sizeof(uint16_t);
    const size_t chunk = std::min<size_t>(total_u16, size_t(1) << 19);  // 1 MiB staging chunks
    std::vector<uint16_t> staging(chunk);
    uint64_t s = seed ? seed : 1ull;
    for (size_t off = 0; off < total_u16; off += chunk) {
        const size_t n = std::min(chunk, total_u16 - off);
        for (size_t i = 0; i < n; i += 2) {
            const uint64_t w = splitmix64(s);
            for (size_t j = 0; j < 2 && i + j < n; ++j) {
                const uint32_t r = static_cast<uint32_t>(j == 0 ? w : (w >> 32));
                staging[i + j] = static_cast<uint16_t>(((r & 1u) << 15) | (((r >> 1) % 15u + 1u) << 10) |
                                                       ((r >> 6) & 0x3ffu));
            }
        }
        q.memcpy(static_cast<uint8_t*>(dst) + off * sizeof(uint16_t), staging.data(), n * sizeof(uint16_t)).wait();
    }
}

static std::string run_pcie_transfer(sycl::queue& q, const Options& opt, const WorkPlan& plan,
                                     const SharedBufs& buf) {
    if (!opt.sec_pcie) return "[]";
    std::cout << "[pcie] pcie_transfer...\n";
    const size_t max_pcie = plan.pcie_max_bytes;
    QueueDrain drain_q{q};
    PinnedAlloc h_pinned(max_pcie, q);
    PageableAlloc h_page(max_pcie);
    QueueDrain drain_q_before_pinned_free{q};
    uint8_t* hp = static_cast<uint8_t*>(h_pinned.p);
    uint8_t* hg = static_cast<uint8_t*>(h_page.p);
    fill_host_prng(hp, max_pcie, 0x5a5a123456789abcULL);
    fill_host_prng(hg, max_pcie, 0x3c3c9876543210feULL);
    uint8_t* d_pcie = reinterpret_cast<uint8_t*>(buf.c);

    std::ostringstream js;
    js << "[\n";
    bool first = true;
    for (size_t sz : plan.pcie_sizes) {
        int reps = opt.quick ? (sz >= (64ull << 20) ? 3 : 4) : (sz >= (64ull << 20) ? 10 : 15);
        int warmups = opt.quick ? 1 : 3;
        auto run_xfer = [&](const char* mem, const char* dir, uint8_t* hptr) {
            const bool is_h2d = std::strcmp(dir, "h2d") == 0;
            auto do_one = [&]() {
                if (is_h2d) return q.memcpy(d_pcie, hptr, sz);
                return q.memcpy(hptr, d_pcie, sz);
            };
            for (int w = 0; w < warmups; ++w) do_one().wait();
            std::vector<double> us_v, gbps_v;
            for (int r = 0; r < reps; ++r) {
                auto t0 = clk::now();
                auto ev = do_one();
                ev.wait();
                auto t1 = clk::now();
                double hus = now_us(t0, t1);
                if (hus <= 0.0) hus = 1.0;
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
        run_xfer("pinned", "h2d", hp);
        run_xfer("pinned", "d2h", hp);
        run_xfer("pageable", "h2d", hg);
        run_xfer("pageable", "d2h", hg);
    }

    if (!plan.pcie_bidir_sizes.empty()) {
        sycl::queue q2{q.get_context(), q.get_device(), sycl::property_list{sycl::property::queue::in_order{}}};
        QueueDrain drain_q2{q2};
        const size_t max_bidir = *std::max_element(plan.pcie_bidir_sizes.begin(), plan.pcie_bidir_sizes.end());
        PinnedAlloc h_pinned2(max_bidir, q);
        // Inner-scope drain guards run before h_pinned2 on unwind (both queues drained).
        QueueDrain drain_q_inner_before_free{q};
        QueueDrain drain_q2_inner_before_free{q2};
        fill_host_prng(h_pinned2.p, max_bidir, 0x7777abcdef012345ULL);
        uint8_t* hp2 = static_cast<uint8_t*>(h_pinned2.p);
        uint8_t* d_pcie2 = reinterpret_cast<uint8_t*>(buf.b);
        const int reps = opt.quick ? 4 : 10;
        const int warmups = opt.quick ? 1 : 2;
        for (size_t sz : plan.pcie_bidir_sizes) {
            for (int w = 0; w < warmups; ++w) {
                auto e1 = q.memcpy(d_pcie, hp, sz);
                auto e2 = q2.memcpy(hp2, d_pcie2, sz);
                e1.wait(); e2.wait();
            }
            std::vector<double> gbps_v, us_v;
            for (int r = 0; r < reps; ++r) {
                auto t0 = clk::now();
                auto e1 = q.memcpy(d_pcie, hp, sz);
                auto e2 = q2.memcpy(hp2, d_pcie2, sz);
                e1.wait(); e2.wait();
                auto t1 = clk::now();
                double hus = now_us(t0, t1);
                if (hus <= 0.0) hus = 1.0;
                us_v.push_back(hus);
                gbps_v.push_back(double(sz * 2) / (hus * 1000.0));
            }
            auto st = compute_stats(gbps_v);
            js << (first ? "" : ",\n") << "    {\"mem\": \"pinned\", \"dir\": \"bidir\", \"bytes\": " << sz
               << ", \"gbps_stats\": " << fmt_stats(st, 3)
               << ", \"host_us_stats\": " << fmt_stats(compute_stats(us_v), 2)
               << ", \"raw_gbps\": " << fmt_vec(gbps_v, 3) << "}";
            first = false;
            std::cout << "  pcie pinned bidir " << (sz>>20) << "M each: agg median="
                      << std::fixed << std::setprecision(2) << st.median << " GB/s\n";
        }
        q2.wait_and_throw();
    }
    js << "\n  ]";
    return js.str();
}

static std::string run_compute_peaks(sycl::queue& q, const Options& opt, const SharedBufs& buf) {
    if (!opt.sec_compute) return "[]";
    std::cout << "[compute] compute_peaks...\n";
    std::ostringstream js;
    js << "[\n";
    bool first = true;
    auto bench_peak = [&](const char* name, const char* unit, double ops_per_thread_iter,
                          size_t grid, int iters, auto fn) {
        const int warmups = opt.quick ? 1 : 3;
        const int reps = opt.quick ? 4 : 10;
        for (int w = 0; w < warmups; ++w) fn().wait();
        const double total_ops = ops_per_thread_iter * double(grid) * double(iters);
        const auto rate_of = [total_ops](double us) { return total_ops / (us * 1e6); };
        TimedSamples ts;
        for (int r = 0; r < reps; ++r) {
            auto t0 = clk::now();
            auto ev = fn();
            ev.wait();
            ts.add(ev, t0, clk::now());
        }
        const auto prim = ts.primary(rate_of);
        auto st = compute_stats(prim);
        if (!first) js << ",\n";
        first = false;
        js << "    {\"name\": \"" << name << "\", \"unit\": \"" << unit
           << "\", \"grid\": " << grid << ", \"iters\": " << iters
           << ", \"profiling_source\": \"" << ts.source() << "\""
           << ", \"dropped_device_samples\": " << (ts.reps - ts.dev_us.size())
           << ", \"stats\": " << fmt_stats(st, 2)
           << ", \"device_stats\": " << fmt_stats(compute_stats(ts.device_only(rate_of)), 2)
           << ", \"host_stats\": " << fmt_stats(compute_stats(ts.host_only(rate_of)), 2)
           << ", \"raw\": " << fmt_vec(prim, 2) << "}";
        std::cout << "  peak " << name << ": median=" << std::fixed << std::setprecision(2)
                  << st.median << " " << unit << "\n";
    };
    const size_t pk_grid = 16384;
    const int pk_iters = opt.quick ? 512 : 4096;
    bench_peak("bf16_xmx_dpas", "TF/s", 4.0 * 4096.0, pk_grid, pk_iters, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxFloatPeakKernel<bf16>{{}, buf.sink_f32, buf.seed_f32, pk_iters});
    });
    bench_peak("fp16_xmx_dpas", "TF/s", 4.0 * 4096.0, pk_grid, pk_iters, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxFloatPeakKernel<hf>{{}, buf.sink_f32, buf.seed_f32, pk_iters});
    });
    bench_peak("int8_xmx_dpas", "TOP/s", 4.0 * 8192.0, pk_grid, pk_iters, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxInt8PeakKernel{{}, buf.sink_i32, buf.seed_f32, pk_iters});
    });
    bench_peak("fp32_vec_fma", "TF/s", 4.0 * 32.0 * 8.0 * 2.0, pk_grid, pk_iters * 2, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}),
                              VecFmaPeakKernel<float>{{}, buf.seed_f32, buf.sink_f32, pk_iters * 2, 0.9999f, 0.0001f});
    });
    bench_peak("fp16_vec_fma", "TF/s", 4.0 * 32.0 * 8.0 * 2.0, pk_grid, pk_iters * 2, [&]() {
        return q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}),
                              VecFmaPeakKernel<hf>{{}, buf.seed_f32, buf.sink_f32, pk_iters * 2, 0.9999f, 0.0001f});
    });
    if (!opt.quick) {
        auto bt0 = clk::now();
        int burn_iters = 0;
        while (now_us(bt0, clk::now()) < 2.0e6) {
            q.parallel_for(sycl::nd_range<1>({pk_grid}, {64}), XmxFloatPeakKernel<bf16>{{}, buf.sink_f32, buf.seed_f32, pk_iters * 4}).wait();
            ++burn_iters;
        }
        std::cout << "  sustained_load_burn: " << burn_iters << " BF16 XMX bursts in "
                  << std::fixed << std::setprecision(2) << (now_us(bt0, clk::now()) / 1e6) << "s\n";
    }
    js << "\n  ]";
    return js.str();
}

static std::string run_gemm_bf16(sycl::queue& q, const Options& opt, const WorkPlan& plan,
                                 const SharedBufs& buf, bf16* d_A, float* d_C) {
    if (!opt.sec_gemm) return "[]";
    std::cout << "[gemm] gemm_bf16_xmx...\n";
    bf16* d_B = reinterpret_cast<bf16*>(buf.a);
    const int warmups = opt.quick ? 1 : 3;
    const int reps = opt.quick ? 4 : 10;
    std::ostringstream js;
    js << "[\n";
    bool first = true;
    for (const auto& sh : plan.shapes) {
        for (int M : plan.gemm_m) {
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
            for (int w = 0; w < warmups; ++w) run_g().wait();
            const double flops = 2.0 * double(M) * double(sh.N) * double(sh.K);
            const double bytes = double(size_t(M) * size_t(sh.K) * 2 + size_t(sh.N) * size_t(sh.K) * 2 +
                                        size_t(M) * size_t(sh.N) * 4);
            const auto tfs_of = [flops](double us) { return flops / (us * 1e6); };
            const auto ms_of = [](double us) { return us / 1000.0; };
            TimedSamples ts;
            for (int r = 0; r < reps; ++r) {
                auto t0 = clk::now();
                auto ev = run_g();
                ev.wait();
                ts.add(ev, t0, clk::now());
            }
            // ms_stats and tfs_stats both come from the exact same single-domain sample set.
            const auto ms_v = ts.primary(ms_of);
            const auto tfs_v = ts.primary(tfs_of);
            auto st = compute_stats(tfs_v);
            auto stm = compute_stats(ms_v);
            double gbps_med = (stm.n > 0 && stm.median > 0) ? bytes / (stm.median * 1e6) : 0.0;
            if (!first) js << ",\n";
            first = false;
            js << "    {\"shape\": \"" << sh.tag << "\", \"M\": " << M
               << ", \"N\": " << sh.N << ", \"K\": " << sh.K
               << ", \"profiling_source\": \"" << ts.source() << "\""
               << ", \"dropped_device_samples\": " << (ts.reps - ts.dev_us.size())
               << ", \"tfs_stats\": " << fmt_stats(st, 2)
               << ", \"ms_stats\": " << fmt_stats(stm, 4)
               << ", \"device_ms_stats\": " << fmt_stats(compute_stats(ts.device_only(ms_of)), 4)
               << ", \"host_ms_stats\": " << fmt_stats(compute_stats(ts.host_only(ms_of)), 4)
               << ", \"eff_gbps_median\": " << std::fixed << std::setprecision(1) << gbps_med
               << ", \"raw_ms\": " << fmt_vec(ms_v, 4) << "}";
            std::cout << "  gemm bf16 " << sh.tag << " M=" << M << ": " << std::fixed << std::setprecision(2)
                      << stm.median << " ms (" << st.median << " TF/s)\n";
        }
    }
    js << "\n  ]";
    return js.str();
}

static std::string run_gemv_m1(sycl::queue& q, const Options& opt, const WorkPlan& plan,
                               const SharedBufs& buf, float* d_x, float* d_y) {
    if (!opt.sec_gemv) return "[]";
    std::cout << "[gemv] gemv_m1...\n";
    const int warmups = opt.quick ? 2 : 3;
    const int reps = opt.quick ? 4 : 10;
    // buf.b is disjoint from GEMV's weight source buf.a and activation d_x: reading it cold evicts L2
    // without dirtying or touching the timed GEMV operands. Only >= 32 MiB (above B70's ~24 MiB L2) may
    // be reported as read_only_cold_dram; smaller flush buffers mark the cold flush explicitly unavailable.
    constexpr size_t kMinColdFlushBytes = 32ull << 20;
    const size_t flush_bytes = std::min<size_t>(plan.buf_bytes, 256ull << 20);
    const bool cold_flush_ok = flush_bytes >= kMinColdFlushBytes;
    const char* flush_mode = cold_flush_ok ? "read_only_cold_dram" : "unavailable";
    std::ostringstream js;
    js << "[\n";
    bool first = true;
    for (const auto& sh : plan.shapes) {
        const size_t g = ((size_t(sh.N) + 63) / 64) * 64;
        auto run_gemv = [&](const char* dt, auto fn, size_t wbytes) {
            for (int w = 0; w < warmups; ++w) {
                if (cold_flush_ok) flush_cold_dram(q, buf.b, buf.sink_u32, flush_bytes);
                fn().wait();
            }
            const double bytes = double(size_t(sh.N) * size_t(sh.K) * wbytes);
            const auto gbps_of = [bytes](double us) { return bytes / (us * 1000.0); };
            const auto us_of = [](double us) { return us; };
            TimedSamples ts;
            for (int r = 0; r < reps; ++r) {
                if (cold_flush_ok) flush_cold_dram(q, buf.b, buf.sink_u32, flush_bytes);
                auto t0 = clk::now();
                auto ev = fn();
                ev.wait();
                ts.add(ev, t0, clk::now());
            }
            const auto us_v = ts.primary(us_of);
            auto st = compute_stats(ts.primary(gbps_of));
            if (!first) js << ",\n";
            first = false;
            js << "    {\"dtype\": \"" << dt << "\", \"shape\": \"" << sh.tag
               << "\", \"N\": " << sh.N << ", \"K\": " << sh.K
               << ", \"profiling_source\": \"" << ts.source() << "\""
               << ", \"dropped_device_samples\": " << (ts.reps - ts.dev_us.size())
               << ", \"flush_mode\": \"" << flush_mode << "\", \"flush_bytes\": " << flush_bytes
               << ", \"gbps_stats\": " << fmt_stats(st, 2)
               << ", \"us_stats\": " << fmt_stats(compute_stats(us_v), 2)
               << ", \"device_us_stats\": " << fmt_stats(compute_stats(ts.device_only(us_of)), 2)
               << ", \"host_us_stats\": " << fmt_stats(compute_stats(ts.host_only(us_of)), 2)
               << ", \"raw_us\": " << fmt_vec(us_v, 2) << "}";
            std::cout << "  gemv " << dt << " " << sh.tag << ": " << std::fixed << std::setprecision(1)
                      << st.median << " GB/s (" << compute_stats(us_v).median << " us, source=" << ts.source() << ")\n";
        };
        run_gemv("bf16", [&]() {
            return q.parallel_for(sycl::nd_range<1>({g}, {64}), GemvM1Kernel<bf16>{{}, reinterpret_cast<const bf16*>(buf.a), d_x, d_y, sh.N, sh.K});
        }, 2);
        run_gemv("fp16", [&]() {
            return q.parallel_for(sycl::nd_range<1>({g}, {64}), GemvM1Kernel<hf>{{}, reinterpret_cast<const hf*>(buf.a), d_x, d_y, sh.N, sh.K});
        }, 2);
        run_gemv("int8", [&]() {
            return q.parallel_for(sycl::nd_range<1>({g}, {64}), GemvM1Kernel<int8_t>{{}, reinterpret_cast<const int8_t*>(buf.a), d_x, d_y, sh.N, sh.K});
        }, 1);
    }
    js << "\n  ]";
    return js.str();
}

int main(int argc, char** argv) {
    Options opt;
    std::string arg_err;
    if (!parse_args(argc, argv, opt, arg_err)) {
        if (!arg_err.empty()) {
            std::cerr << "Error: " << arg_err << "\n";
            print_usage(argv[0]);
            return 2;
        }
        return 0; // --help
    }

    try {
        const auto gpus = enumerate_gpus();
        if (gpus.empty()) {
            std::cerr << "Error: no Intel SYCL GPU devices found\n";
            return 1;
        }
        if (opt.device_idx < 0 || static_cast<size_t>(opt.device_idx) >= gpus.size()) {
            std::cerr << "Error: --device " << opt.device_idx << " out of range (" << gpus.size() << " GPUs found)\n";
            return 2;
        }
        sycl::device dev = gpus[static_cast<size_t>(opt.device_idx)];
        std::string bdf_source;
        const std::string pci_bdf = query_pci_bdf(dev, bdf_source);
        const std::string dev_name = dev.get_info<sycl::info::device::name>();

        if (!opt.expect_bdf.empty()) {
            if (pci_bdf.empty() || pci_bdf != opt.expect_bdf) {
                std::cerr << "BDF mismatch: expected " << opt.expect_bdf
                          << " but device " << opt.device_idx << " (" << dev_name << ") reported BDF "
                          << (pci_bdf.empty() ? std::string("<unavailable>") : pci_bdf)
                          << " (source=" << bdf_source << "). Refusing to run.\n";
                return 3;
            }
        }

        sycl::context ctx{dev};
        sycl::queue q{ctx, dev, sycl::property_list{sycl::property::queue::in_order{},
                                                    sycl::property::queue::enable_profiling{}}};
        QueueDrain drain_q{q};
        const std::string driver_ver = dev.get_info<sycl::info::device::driver_version>();
        const size_t max_cu = dev.get_info<sycl::info::device::max_compute_units>();
        const size_t gmem_bytes = dev.get_info<sycl::info::device::global_mem_size>();
        const size_t lmem_bytes = dev.get_info<sycl::info::device::local_mem_size>();
        const size_t max_wg = dev.get_info<sycl::info::device::max_work_group_size>();
        const uint32_t max_clk = dev.get_info<sycl::info::device::max_clock_frequency>();

        if (max_wg < 64) {
            std::cerr << "Error: max_work_group_size=" << max_wg << " < 64; unsupported device\n";
            return 1;
        }
        WorkPlan plan = make_plan(opt, gmem_bytes);
        std::cout << "Device: " << dev_name << " | bdf=" << (pci_bdf.empty() ? "<unknown>" : pci_bdf)
                  << " | driver=" << driver_ver << " | CUs=" << max_cu
                  << " | gmem=" << (gmem_bytes >> 20) << " MiB"
                  << " | slm=" << (lmem_bytes >> 10) << " KiB | max_clk=" << max_clk << " MHz\n"
                  << "Plan: max_vram_mib=" << plan.budget_mib << " (<=25% gmem), shared buf="
                  << (plan.buf_bytes >> 20) << " MiB, max_pcie_mib=" << plan.pcie_max_mib
                  << (opt.quick ? " | QUICK mode" : "") << "\n";

        DevAlloc dbuf_a(plan.buf_bytes, 4096, q);
        DevAlloc dbuf_b(plan.buf_bytes, 4096, q);
        DevAlloc dbuf_c(plan.buf_bytes, 4096, q);
        DevAlloc dsink_u32(kSinkSlots * sizeof(uint32_t), 64, q);
        DevAlloc dsink_f32(kSinkSlots * sizeof(float), 64, q);
        DevAlloc dsink_i32(kSinkSlots * sizeof(int32_t), 64, q);
        DevAlloc dseed_f32(64 * sizeof(float), 64, q);
        DevAlloc d_A(plan.dA_bytes > 0 ? plan.dA_bytes : 256, 64, q);
        DevAlloc d_C(plan.dC_bytes > 0 ? plan.dC_bytes : 256, 64, q);
        DevAlloc d_x(plan.dX_bytes > 0 ? plan.dX_bytes : 256, 64, q);
        DevAlloc d_y(plan.dY_bytes > 0 ? plan.dY_bytes : 256, 64, q);
        // Declared AFTER the DevAllocs as well so C++ reverse-order unwinding drains q
        // BEFORE any DevAlloc destructor calls sycl::free on an exception path.
        QueueDrain drain_before_dev_free{q};

        SharedBufs buf;
        buf.a = static_cast<uint32_t*>(dbuf_a.p);
        buf.b = static_cast<uint32_t*>(dbuf_b.p);
        buf.c = static_cast<uint32_t*>(dbuf_c.p);
        buf.sink_u32 = static_cast<uint32_t*>(dsink_u32.p);
        buf.sink_f32 = static_cast<float*>(dsink_f32.p);
        buf.sink_i32 = static_cast<int32_t*>(dsink_i32.p);
        buf.seed_f32 = static_cast<float*>(dseed_f32.p);

        const size_t n_vec64 = plan.buf_bytes / 256;
        if (n_vec64 > 0) {
            const size_t init_grid = 65536;
            q.parallel_for(sycl::nd_range<1>({init_grid}, {64}), FillRandomKernel{{}, buf.a, n_vec64, 0x12345678u}).wait();
            q.parallel_for(sycl::nd_range<1>({init_grid}, {64}), FillRandomKernel{{}, buf.b, n_vec64, 0x9abcdef1u}).wait();
            q.parallel_for(sycl::nd_range<1>({init_grid}, {64}), FillRandomKernel{{}, buf.c, n_vec64, 0x55aa33ccu}).wait();
        }
        std::vector<float> h_seeds(64, 0.0f);
        for (int i = 0; i < 64; ++i) h_seeds[static_cast<size_t>(i)] = 1.0f + 0.001f * float(i);
        q.memcpy(buf.seed_f32, h_seeds.data(), 64 * sizeof(float)).wait();

        const std::string s_vram = run_vram_bw(q, opt, plan, buf);
        const std::string s_cache = run_cache_sweep(q, opt, plan, buf);
        const std::string s_slm = run_slm_bw(q, opt, lmem_bytes, max_wg, buf);
        const std::string s_launch = run_launch_sync(q, opt);
        const std::string s_pcie = run_pcie_transfer(q, opt, plan, buf);
        const std::string s_compute = run_compute_peaks(q, opt, buf);

        // Bounded finite GEMM/GEMV operands (uniform (-1,1) FP32/BF16, dual BF16/FP16 normal weights):
        // never raw random float bits (NaN/Inf/subnormal spikes). Raw bandwidth buffers above keep
        // unrestricted SplitMix64/lowbias32 PRNG bytes, so input_fill=high_entropy_prng stays truthful.
        if (opt.sec_gemm && plan.dA_bytes > 0) {
            fill_device_uniform_bf16(q, d_A.p, plan.dA_bytes / sizeof(bf16), 0xd14a55aa55aaULL);
        }
        if (opt.sec_gemv && plan.dX_bytes > 0) {
            fill_device_uniform_f32(q, d_x.p, plan.dX_bytes / sizeof(float), 0x5eedc0ffee123456ULL);
        }
        if ((opt.sec_gemm || opt.sec_gemv) && !plan.shapes.empty()) {
            size_t max_w_bytes = 0;
            for (const auto& sh : plan.shapes)
                max_w_bytes = std::max(max_w_bytes, size_t(sh.N) * size_t(sh.K) * sizeof(bf16));
            fill_device_bounded_bf16_fp16(q, buf.a, std::min(max_w_bytes, plan.buf_bytes),
                                          0x4f1d2b3c4a596877ULL);
        }

        const std::string s_gemm = run_gemm_bf16(q, opt, plan, buf,
                                                static_cast<bf16*>(d_A.p), static_cast<float*>(d_C.p));
        const std::string s_gemv = run_gemv_m1(q, opt, plan, buf,
                                             static_cast<float*>(d_x.p), static_cast<float*>(d_y.p));
        q.wait_and_throw();

        std::ostringstream js;
        js << "{\n";
        js << "  \"schema\": \"xe-calib.v1\",\n";
        js << "  \"tool_version\": \"xe_calib 1.0.0\",\n";
        js << "  \"pci_bdf\": \"" << json_escape(pci_bdf) << "\",\n";
        js << "  \"bdf_source\": \"" << json_escape(bdf_source) << "\",\n";
        js << "  \"sysfs_bdf_verified\": " << (sysfs_bdf_exists(pci_bdf) ? "true" : "false") << ",\n";
        js << "  \"quick\": " << (opt.quick ? "true" : "false") << ",\n";
        js << "  \"max_vram_mib\": " << plan.budget_mib << ",\n";
        js << "  \"max_pcie_mib\": " << plan.pcie_max_mib << ",\n";
        js << "  \"aot_target\": \"" << json_escape(XE_CALIB_TARGET) << "\",\n";
        js << "  \"compiler_version\": \"" << json_escape(XE_CALIB_COMPILER_VERSION) << "\",\n";
        js << "  \"ocloc_version\": \"" << json_escape(XE_CALIB_OCLOC_VERSION) << "\",\n";
        js << "  \"compatible_profiles\": [\"xe-calib.v1\", \"ikc.hw-profile.v1\"],\n";
        js << "  \"input_fill\": \"high_entropy_prng\",\n";
        js << "  \"write_fill\": \"high_entropy_prng_lowbias32\",\n";
        const bool cold_flush_ok_top = opt.sec_gemv && std::min<size_t>(plan.buf_bytes, 256ull << 20) >= (32ull << 20);
        js << "  \"flush_mode\": \"" << (cold_flush_ok_top ? "read_only_cold_dram" : "unavailable") << "\",\n";
        js << "  \"gemm_gemv_operand_fill\": \"bounded_finite_activations_pm1_weights_pm2\",\n";
        js << "  \"hw_profile\": {\n";
        js << "    \"schema\": \"ikc.hw-profile.v1\",\n";
        js << "    \"compiler_version\": \"" << json_escape(XE_CALIB_COMPILER_VERSION) << "\",\n";
        js << "    \"ocloc_version\": \"" << json_escape(XE_CALIB_OCLOC_VERSION) << "\",\n";
        js << "    \"driver_version\": \"" << json_escape(driver_ver) << "\",\n";
        js << "    \"aot_target\": \"" << json_escape(XE_CALIB_TARGET) << "\"\n";
        js << "  },\n";
        js << "  \"memory_plan\": {\n";
        js << "    \"gmem_quarter_mib\": " << ((gmem_bytes / 4) >> 20) << ",\n";
        js << "    \"max_vram_mib_requested\": " << opt.max_vram_mib_arg << ",\n";
        js << "    \"max_pcie_mib_requested\": " << opt.max_pcie_mib_arg << ",\n";
        js << "    \"shared_buffer_mib\": " << (plan.buf_bytes >> 20) << ",\n";
        const size_t dev_alloc_total = 3 * plan.buf_bytes + (3 * kSinkSlots + 64) * sizeof(uint32_t)
            + std::max<size_t>(plan.dA_bytes, 256) + std::max<size_t>(plan.dC_bytes, 256)
            + std::max<size_t>(plan.dX_bytes, 256) + std::max<size_t>(plan.dY_bytes, 256);
        js << "    \"total_device_alloc_bytes\": " << dev_alloc_total << ",\n";
        js << "    \"sysfs_bdf_exists\": " << (sysfs_bdf_exists(pci_bdf) ? "true" : "false") << "\n";
        js << "  },\n";
        js << "  \"device\": {\n";
        js << "    \"name\": \"" << json_escape(dev_name) << "\",\n";
        js << "    \"driver_version\": \"" << json_escape(driver_ver) << "\",\n";
        js << "    \"max_compute_units\": " << max_cu << ",\n";
        js << "    \"global_mem_bytes\": " << gmem_bytes << ",\n";
        js << "    \"local_mem_bytes\": " << lmem_bytes << ",\n";
        js << "    \"max_work_group_size\": " << max_wg << ",\n";
        js << "    \"max_clock_mhz\": " << max_clk << "\n";
        js << "  },\n";
        js << "  \"vram_bw\": " << s_vram << ",\n";
        js << "  \"cache_sweep\": " << s_cache << ",\n";
        js << "  \"slm_bw\": " << s_slm << ",\n";
        js << "  \"launch_sync\": " << s_launch << ",\n";
        js << "  \"pcie_transfer\": " << s_pcie << ",\n";
        js << "  \"compute_peaks\": " << s_compute << ",\n";
        js << "  \"gemm_bf16_xmx\": " << s_gemm << ",\n";
        js << "  \"gemv_m1\": " << s_gemv << "\n";
        js << "}\n";

        std::ofstream ofs(opt.json_path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("cannot open JSON output file '" + opt.json_path + "'");
        ofs << js.str();
        ofs.close();
        if (!ofs.good()) throw std::runtime_error("failed writing JSON output file '" + opt.json_path + "'");
        std::cout << "Wrote " << opt.json_path << " (schema xe-calib.v1)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "xe_calib fatal error: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "xe_calib fatal error: unknown exception\n";
        return 1;
    }
}
