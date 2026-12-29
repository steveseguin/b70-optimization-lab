#pragma once
// Muse Glimmer uniform Q4_K: row-major 16x256 tiles. The same allocation
// feeds bit-exact SG16 SIMT decode and coalesced Xe2 XMX verification/prefill.
#include "xe2_q4k_uniform.hpp"
#include "xe2_q4k_muse_bf16x2_dpas.hpp"
#include "platform.hpp"
#include <algorithm>
#include <atomic>
#include <thread>
#include <type_traits>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "device.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::q4k_muse_vnni {

inline constexpr int kTileBytes = 2176;
inline constexpr size_t kMaxPartialsFloats = 327680;
inline constexpr size_t kMaxPartialsFloats2M = 2 * kMaxPartialsFloats;
inline constexpr size_t max_partials_for_m(int m) { return m <= 8 ? kMaxPartialsFloats : kMaxPartialsFloats2M; }

struct alignas(64) PackedUniformQ4KTile16x256 {
    float d[16];
    float neg_min[16];
    uint32_t q[16][32]; // [row][raw Q4_K qs word], 128 bytes per row.
};
static_assert(sizeof(PackedUniformQ4KTile16x256) == kTileBytes);
static_assert(offsetof(PackedUniformQ4KTile16x256, q) == 128);

inline size_t packed_bytes(int n, int k) {
    return size_t(n / 16) * size_t(k / 256) * kTileBytes;
}

inline constexpr bool vnni_verify(int rows, int total_n, int min_m) {
    return rows >= min_m || (min_m <= 5 && rows == 4 && total_n >= 16384);
}

// DFlash-2 p.fc (6656 x 33280) wins over SimtProject starting at M=2 on Card 5
// (1.47x 2-plane, 1.76x 1-plane; 4.63x/5.26x at M=8).
inline constexpr bool vnni_verify_for(int rows, int total_n, int k, int min_m) {
    return (min_m <= 5 && k >= 33280 && rows >= 2) || vnni_verify(rows, total_n, min_m);
}

inline bool vnni_streaming_for(int n, int k) {
    static const int policy = [] {
        const char* value = std::getenv("B70_MUSE_VNNI_LSC_STREAM");
        if (!value) return -1;
        if (!std::strcmp(value, "1") || !std::strcmp(value, "true") || !std::strcmp(value, "on")) return 1;
        if (!std::strcmp(value, "0") || !std::strcmp(value, "false") || !std::strcmp(value, "off")) return 0;
        return -1;  // auto
    }();
    return policy < 0 ? packed_bytes(n, k) > (24ULL << 20) : policy == 1;
}

inline uint8_t raw_nibble(const uint8_t* block, int k) {
    const int grp = k >> 6, step = (k >> 5) & 1;
    return uint8_t((block[16 + grp * 32 + (k & 31)] >> (4 * step)) & 15u);
}

// Each worker owns whole tiles, including all writes to their packed bytes.
// A failed scan/pack invalidates the whole result. Join before reusing staging.
template<class Fn>
inline bool for_tile_rows(int tiles, bool parallel, Fn process) {
    const unsigned nthreads = parallel ?
        std::min<unsigned>(tiles, std::clamp(std::thread::hardware_concurrency(), 1u, 8u)) : 1u;
    if (nthreads <= 1) {
        for (int i = 0; i < tiles; ++i)
            if (!process(i)) return false;
        return true;
    }
    std::atomic<bool> ok{true};
    auto work = [&](unsigned id) {
        const int begin = size_t(tiles) * id / nthreads;
        const int end = size_t(tiles) * (id + 1) / nthreads;
        for (int i = begin; i < end && ok.load(std::memory_order_relaxed); ++i)
            if (!process(i)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
    };
    std::thread workers[7];
    try {
        for (unsigned i = 1; i < nthreads; ++i) workers[i - 1] = std::thread(work, i);
        work(0);
    } catch (...) {
        ok.store(false, std::memory_order_relaxed);
        for (auto& worker : workers) if (worker.joinable()) worker.join();
        throw;
    }
    for (unsigned i = 1; i < nthreads; ++i) workers[i - 1].join();
    return ok.load(std::memory_order_relaxed);
}

inline bool uniform_rows(const uint8_t* raw, int n, int k) {
    if (!raw || n <= 0 || n % 16 || k < 256 || k % 256) return false;
    const size_t stride = 16 * (k / 256);
    return for_tile_rows(n / 16, n / 16 >= 64 || size_t(n) * (k / 256) >= 16384, [&](int tr) {
        const auto* base = raw + size_t(tr) * stride * 144;
        for (size_t i = 0; i < stride; ++i) {
            uint32_t h[3];
            std::memcpy(h, base + i * 144 + 4, sizeof(h));
            if (!q4k_uniform::uniform(h[0], h[1], h[2])) return false;
        }
        return true;
    });
}

inline bool pack_uniform_q4k_rows_to_vnni(const uint8_t* raw, int N, int K, uint8_t* out) {
    if (!raw || !out || uintptr_t(out) % 64 || N <= 0 || N % 16 || K < 256 || K % 256) return false;
    const int blocks = K / 256;
    return for_tile_rows(N / 16, N / 16 >= 64, [&](int tr) {
        for (int b = 0; b < blocks; ++b) {
            auto* tile = reinterpret_cast<PackedUniformQ4KTile16x256*>(
                out + (size_t(tr) * blocks + b) * kTileBytes);
            for (int r = 0; r < 16; ++r) {
                const uint8_t* block = raw + (size_t(16 * tr + r) * blocks + b) * 144;
                uint32_t h[4];
                std::memcpy(h, block, sizeof(h));
                if (!q4k_uniform::uniform(h[1], h[2], h[3])) return false;
                tile->d[r] = f16_bits_to_f32(uint16_t(h[0]));
                tile->neg_min[r] = -f16_bits_to_f32(uint16_t(h[0] >> 16)) * float(h[2] & 63u);
                std::memcpy(tile->q[r], block + 16, 128);
            }
        }
        return true;
    });
}

inline bool uniform_kslice(const uint8_t* raw, int N, int k_off, int k_slice, int full_K) {
    if (!raw || N <= 0 || N % 16 || k_off < 0 || k_slice < 256 || k_off % 256 || k_slice % 256 ||
        full_K < k_slice || k_off > full_K - k_slice || full_K % 256)
        return false;
    const size_t full_blocks = size_t(full_K / 256);
    const size_t slice_blocks = size_t(k_slice / 256);
    const size_t off_blocks = size_t(k_off / 256);
    return for_tile_rows(N / 16, N / 16 >= 64 || size_t(N) * slice_blocks >= 16384, [&](int tr) {
        for (int r = 0; r < 16; ++r) {
            const uint8_t* row_base = raw + (size_t(16 * tr + r) * full_blocks + off_blocks) * 144;
            for (size_t b = 0; b < slice_blocks; ++b) {
                uint32_t h[3];
                std::memcpy(h, row_base + b * 144 + 4, sizeof(h));
                if (!q4k_uniform::uniform(h[0], h[1], h[2])) return false;
            }
        }
        return true;
    });
}

inline bool pack_uniform_q4k_kslice_to_vnni(const uint8_t* raw, int N, int k_off, int k_slice,
                                            int full_K, uint8_t* out) {
    if (!raw || !out || uintptr_t(out) % 64 || N <= 0 || N % 16 || k_off < 0 || k_slice < 256 ||
        k_off % 256 || k_slice % 256 || full_K < k_slice || k_off > full_K - k_slice || full_K % 256)
        return false;
    const size_t full_blocks = size_t(full_K / 256);
    const size_t slice_blocks = size_t(k_slice / 256);
    const size_t off_blocks = size_t(k_off / 256);
    return for_tile_rows(N / 16, N / 16 >= 64, [&](int tr) {
        for (size_t b = 0; b < slice_blocks; ++b) {
            auto* tile = reinterpret_cast<PackedUniformQ4KTile16x256*>(
                out + (size_t(tr) * slice_blocks + b) * kTileBytes);
            for (int r = 0; r < 16; ++r) {
                const uint8_t* block = raw + (size_t(16 * tr + r) * full_blocks + off_blocks + b) * 144;
                uint32_t h[4];
                std::memcpy(h, block, sizeof(h));
                if (!q4k_uniform::uniform(h[1], h[2], h[3])) return false;
                tile->d[r] = f16_bits_to_f32(uint16_t(h[0]));
                tile->neg_min[r] = -f16_bits_to_f32(uint16_t(h[0] >> 16)) * float(h[2] & 63u);
                std::memcpy(tile->q[r], block + 16, 128);
            }
        }
        return true;
    });
}

inline bool dpas_2m_enabled() {
    return env_flag("B70_MUSE_DPAS_2M", true);
}

inline constexpr int choose_ks(int requested, int m, int n, int k) {
    if (requested != 1 && requested != 2 && requested != 4 && requested != 8) return 0;
    if (m < 1 || m > 16 || n <= 0 || n % 16 || k < 256 || k % 256) return 0;
    // partition_start(blocks, part, ks) splits any blocks >= ks into contiguous
    // non-empty spans (including 26-, 78-, and 130-block Muse/DFlash-2 matrices).
    if ((k / 256) < requested) return 0;
    return (requested == 1 || size_t(requested) * m * n <= max_partials_for_m(m)) ? requested : 0;
}

inline constexpr int partition_start(int blocks, int part, int ks) {
    return part * blocks / ks;
}

// Aim for 1536 ESIMD workers, retaining the measured raw-kernel split as a
// starting point. Each worker consumes whole Q4_K blocks.
inline constexpr int select_ks(int preferred, int m, int n, int k, int outputs = 1) {
    if (!choose_ks(1, m, n, k)) return 0;
    int ks = preferred ? preferred : 1;
    while (ks < 8 && n / 16 * ks < 1536) ks *= 2;
    while (ks > 1 && (!choose_ks(ks, m, n, k) || size_t(ks) * m * n * outputs > max_partials_for_m(m)))
        ks /= 2;
    return ks;
}

inline constexpr int select_project_ks(int m, int n, int k) {
    return select_ks(q4k_muse_bf16x2::choose_project_ks(m, n, k), m, n, k);
}

inline constexpr int project4_width(const int (&n)[4]) {
    int total = 0;
    for (int width : n) {
        if (width <= 0 || width % 16 || width > std::numeric_limits<int>::max() - total) return 0;
        total += width;
    }
    return total;
}

inline constexpr int select_project4_ks(int m, const int (&n)[4], int k) {
    const int total = project4_width(n);
    return select_ks(q4k_muse_bf16x2::choose_project4_ks(m, total, k), m, total, k);
}

inline constexpr int select_gate_up_ks(int m, int n, int k) {
    return select_ks(q4k_muse_bf16x2::choose_gate_up_ks(m, n, k), m, n, k, 2);
}

inline uint32_t simt_word(const PackedUniformQ4KTile16x256* t, int row, int half, int lane) {
    return t->q[row][half * 16 + lane];
}

inline constexpr int prefill_mtiles(int m) { return m >= 65 ? 2 : 1; }

// Internal boundaries must not split a pair. The last matrix may end
// with a single 16-row tile, handled by the wide kernel's store guard.
inline constexpr bool prefill_wide(int m, int width, int starts = 0) {
    return m >= 65 && width >= 2048 && (starts & 31) == 0;
}

inline constexpr size_t prefill_wide_workers(int width) {
    return ((size_t(width) + 127) / 128) * 4; // four workers per group, 32 rows each
}

inline constexpr int prefill_workers(int mtiles, int tiles_per_worker) {
    return (mtiles + 8 * tiles_per_worker - 1) / (8 * tiles_per_worker) * 8;
}

#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_XE_LPG
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

inline const PackedUniformQ4KTile16x256* tile(const uint8_t* w, int row, int b, int k) {
    return reinterpret_cast<const PackedUniformQ4KTile16x256*>(w) +
           (size_t(row / 16) * (k / 256) + b);
}

// R divides the 16-row tile, so the entire subgroup uses one tile per
// matrix. Gate and up reuse the same activation loads and four-term sums.
template<int M, int R, int WG, bool GateUp = false>
inline void simt_tile(sycl::nd_item<1> it, int group,
                      const uint8_t* w, const float* x, float* y, int n, int k,
                      const uint8_t* u = nullptr) {
    constexpr int rows = GateUp ? 2 * R : R;
    const auto sg = it.get_sub_group();
    const int lane = int(sg.get_local_linear_id());
    static_assert(R == 1 || R == 2 || R == 4);
    const int row = (group * WG + int(sg.get_group_linear_id())) * R;
    if (row >= n) return;
    const int first = row & 15;
    float acc[rows][M] = {};
    for (int b = 0; b < k / 256; ++b) {
        const auto* t = tile(w, row, b, k);
        const auto* up = GateUp ? tile(u, row, b, k) : nullptr;
        float d[rows], neg_min[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const auto* src = r < R ? t : up;
            d[r] = src->d[first + r % R];
            neg_min[r] = src->neg_min[first + r % R];
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int k_local = half * 128 + (lane >> 3) * 64 + (lane & 7) * 4;
            uint32_t z[rows];
#pragma unroll
            for (int r = 0; r < rows; ++r)
                z[r] = simt_word(r < R ? t : up, first + r % R, half, lane);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xp = x + size_t(m) * k + b * 256 + k_local;
                const auto lo = *reinterpret_cast<const sycl::float4*>(xp);
                const auto hi = *reinterpret_cast<const sycl::float4*>(xp + 32);
                const float sl = lo.x() + lo.y() + lo.z() + lo.w();
                const float sh = hi.x() + hi.y() + hi.z() + hi.w();
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    float a = mac(acc[r][m], d[r], q4k_uniform::dot4<0>(z[r], lo));
                    a = mac(a, neg_min[r], sl);
                    a = mac(a, d[r], q4k_uniform::dot4<4>(z[r], hi));
                    acc[r][m] = mac(a, neg_min[r], sh);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float a = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.f;
            const size_t dst = size_t(m) * n + row + r;
            if constexpr (GateUp) {
                const float b = sycl::reduce_over_group(sg, acc[R+r][m], sycl::plus<float>()) + 0.f;
                if (!lane) y[dst] = q4k_uniform::swiglu_value(a, b);
            } else if (!lane) y[dst] = a;
        }
    }
}

struct SimtProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

template<int M, int R, int WG = 8>
struct SimtProject : SimtProps {
    const uint8_t* w;
    const float* x;
    float* y;
    int n, k;
    void operator()(sycl::nd_item<1> it) const {
        simt_tile<M, R, WG>(it, int(it.get_group(0)), w, x, y, n, k);
    }
};

template<int M, int R, int WG = 8>
struct SimtProject4 : SimtProps {
    const uint8_t *w0, *w1, *w2, *w3;
    const float* x;
    float *y0, *y1, *y2, *y3;
    int n0, n1, n2, n3, g1, g2, g3, k;
    void operator()(sycl::nd_item<1> it) const {
        int g = int(it.get_group(0));
        const uint8_t* w = w0;
        float* y = y0;
        int n = n0;
        if (g >= g3) { w = w3; y = y3; n = n3; g -= g3; }
        else if (g >= g2) { w = w2; y = y2; n = n2; g -= g2; }
        else if (g >= g1) { w = w1; y = y1; n = n1; g -= g1; }
        simt_tile<M, R, WG>(it, g, w, x, y, n, k);
    }
};

template<int M, int WG = 8, int R = 1>
struct SimtGateUp : SimtProps {
    const uint8_t *g, *u;
    const float* x;
    float* y;
    int n, k;
    void operator()(sycl::nd_item<1> it) const {
        const int group = int(it.get_group(0));
        if constexpr (R == 4 && M >= 6) {
            // Forced R=4 would keep 48..64 accumulators live. Process two
            // token batches in the same subgroup, keeping gate and up fused.
            simt_tile<4, R, WG, true>(it, group, g, x, y, n, k, u);
            simt_tile<M - 4, R, WG, true>(it, group, g, x + size_t(4) * k,
                                          y + size_t(4) * n, n, k, u);
        } else {
            simt_tile<M, R, WG, true>(it, group, g, x, y, n, k, u);
        }
    }
};

template<int R>
inline int simt_groups(int n) { return (n - 1) / (8 * R) + 1; }

inline sycl::nd_range<1> simt_range(size_t groups) { return {groups * 128, 128}; }

template<class Launch>
inline void dispatch_simt(int rows, Launch launch) {
    if (rows == 4) return launch.template operator()<4>();
    if (rows == 2) return launch.template operator()<2>();
    launch.template operator()<1>();
}

template<int M>
inline void simt_project_m(sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k,
                           int rows = 0) {
    dispatch_simt(rows ? rows : q4k_uniform::tile_rows(n, k, M, n), [&]<int R>() {
        prof_emit(q.parallel_for(simt_range(simt_groups<R>(n)), SimtProject<M, R>{{}, w, x, y, n, k}));
    });
}

inline void simt_project(sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k, int m) {
    if (!w || !x || !y || n <= 0 || n % 16 || k < 256 || k % 256 || m < 1)
        throw std::invalid_argument("Muse VNNI SIMT project: shape");
    for (int m0 = 0; m0 < m; ) {
        const int step = std::min(8, m - m0);
        const float* xm = x + size_t(m0) * k;
        float* ym = y + size_t(m0) * n;
        switch (step) {
            case 1: simt_project_m<1>(q,w,xm,ym,n,k); break; case 2: simt_project_m<2>(q,w,xm,ym,n,k); break;
            case 3: simt_project_m<3>(q,w,xm,ym,n,k); break; case 4: simt_project_m<4>(q,w,xm,ym,n,k); break;
            case 5: simt_project_m<5>(q,w,xm,ym,n,k); break; case 6: simt_project_m<6>(q,w,xm,ym,n,k); break;
            case 7: simt_project_m<7>(q,w,xm,ym,n,k); break; case 8: simt_project_m<8>(q,w,xm,ym,n,k); break;
        }
        m0 += step;
    }
}

template<int M>
inline void simt_project4_m(sycl::queue& q, const uint8_t* const (&w)[4], const float* x,
                            float* const (&y)[4], const int (&n)[4], int k, int rows = 0) {
    dispatch_simt(rows ? rows : q4k_uniform::tile_rows(project4_width(n), k, M, 16), [&]<int R>() {
        const int g1 = simt_groups<R>(n[0]), g2 = g1 + simt_groups<R>(n[1]);
        const int g3 = g2 + simt_groups<R>(n[2]), groups = g3 + simt_groups<R>(n[3]);
        prof_emit(q.parallel_for(simt_range(groups), SimtProject4<M, R>{
            {}, w[0],w[1],w[2],w[3],x,y[0],y[1],y[2],y[3],n[0],n[1],n[2],n[3],g1,g2,g3,k}));
    });
}

inline void simt_project4(sycl::queue& q, const uint8_t* const (&w)[4], const float* x,
                          float* const (&y)[4], const int (&n)[4], int k, int m) {
    if (!x || !project4_width(n) || k < 256 || k % 256 || m < 1)
        throw std::invalid_argument("Muse VNNI SIMT x4: shape or input");
    for (int j = 0; j < 4; ++j)
        if (!w[j] || !y[j]) throw std::invalid_argument("Muse VNNI SIMT x4: null weight or output");
    for (int m0 = 0; m0 < m; ) {
        const int step = std::min(8, m - m0);
        const float* xm = x + size_t(m0) * k;
        float* const ym[4] = {y[0] + size_t(m0) * n[0], y[1] + size_t(m0) * n[1],
                              y[2] + size_t(m0) * n[2], y[3] + size_t(m0) * n[3]};
        auto run = [&]<int M>() { simt_project4_m<M>(q,w,xm,ym,n,k); };
        switch (step) {
            case 1: run.template operator()<1>(); break; case 2: run.template operator()<2>(); break;
            case 3: run.template operator()<3>(); break; case 4: run.template operator()<4>(); break;
            case 5: run.template operator()<5>(); break; case 6: run.template operator()<6>(); break;
            case 7: run.template operator()<7>(); break; case 8: run.template operator()<8>(); break;
        }
        m0 += step;
    }
}

template<int M>
inline void simt_gate_m(sycl::queue& q, const uint8_t* g, const uint8_t* u, const float* x,
                        float* y, int n, int k, int rows = 1) {
    dispatch_simt(rows, [&]<int R>() {
        prof_emit(q.parallel_for(simt_range(simt_groups<R>(n)), SimtGateUp<M, 8, R>{{}, g, u, x, y, n, k}));
    });
}

inline void simt_gate_up_swiglu(sycl::queue& q, const uint8_t* g, const uint8_t* u, const float* x,
                                float* y, int n, int k, int m) {
    if (!g || !u || !x || !y || n <= 0 || n % 16 || k < 256 || k % 256 || m < 1)
        throw std::invalid_argument("Muse VNNI SIMT gate/up: shape or pointer");
    for (int m0 = 0; m0 < m; ) {
        const int step = std::min(8, m - m0);
        const float* xm = x + size_t(m0) * k;
        float* ym = y + size_t(m0) * n;
        auto run = [&]<int M>() { simt_gate_m<M>(q,g,u,xm,ym,n,k); };
        switch (step) {
            case 1: run.template operator()<1>(); break; case 2: run.template operator()<2>(); break;
            case 3: run.template operator()<3>(); break; case 4: run.template operator()<4>(); break;
            case 5: run.template operator()<5>(); break; case 6: run.template operator()<6>(); break;
            case 7: run.template operator()<7>(); break; case 8: run.template operator()<8>(); break;
        }
        m0 += step;
    }
}

// Eight SG16 subgroups per WG; each owns one row of a 256-column block.
// Sum the exact BF16 planes fed to DPAS so accumulate_scaled's -16*d term
// cancels the 0x41804180u integer unpack bias with zero 1-plane drift.
template<int Planes>
inline void pack_activation_block(sycl::nd_item<1> it, const float* x, bf16* p, float* sx,
                                  int m, int k, int padded) {
    static_assert(Planes == 1 || Planes == 2);
    const auto sg = it.get_sub_group();
    const int lane = int(sg.get_local_linear_id());
    const int id = int(it.get_group(0)) * 8 + int(sg.get_group_linear_id());
    if (id >= padded * (k / 256)) return;
    const int b = id / padded, row = id % padded;
    float sum = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const int col = b * 256 + e * 16 + lane;
        const float v = row < m ? x[size_t(row) * k + col] : 0.f;
        const size_t i = (size_t(b * 16 + e) * padded + row) * 16 + lane;
        const bf16 hi(v);
        p[i] = hi;
        sum += float(hi);
        if constexpr (Planes == 2) {
            const bf16 lo(v - float(hi));
            p[size_t(padded) * k + i] = lo;
            sum += float(lo);
        }
    }
    const float total = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
    if (!lane) sx[id] = total;
}

template<int Planes>
struct SplitActivation : SimtProps {
    const float* x;
    bf16* p;
    float* sx;
    int m, k;
    void operator()(sycl::nd_item<1> it) const {
        pack_activation_block<Planes>(it, x, p, sx, m, k, 8);
    }
};

template<int Planes>
struct PackPrefillInput : SimtProps {
    const float* x;
    bf16* p;
    float* sx;
    int m, k, padded;
    void operator()(sycl::nd_item<1> it) const {
        pack_activation_block<Planes>(it, x, p, sx, m, k, padded);
    }
};

template<int Planes = 2>
inline void split_activation(sycl::queue& q, const float* x, bf16* p, float* sx, int m, int k) {
    if (!x || !p || !sx || m < 1 || m > 16 || k < 256 || k % 256)
        throw std::invalid_argument("Muse VNNI activation split: shape");
    if (m <= 8) {
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(8) * (k / 256) * 16, 128),
                                 SplitActivation<Planes>{{}, x, p, sx, m, k}));
    } else {
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(16) * (k / 256) * 16, 128),
                                 PackPrefillInput<Planes>{{}, x, p, sx, m, k, 16}));
    }
}

struct EsimdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }
};

// Transpose eight consecutive qs words from each row into [word][row].
// Surface dimensions and pitch are byte/row maxima, X counts uint32_t words.
using QGroup = es::simd<uint32_t, 128>;

template<bool Streaming>
ESIMD_INLINE QGroup load_q_grp_2d(const PackedUniformQ4KTile16x256* t, int grp) SYCL_ESIMD_FUNCTION {
    if constexpr (Streaming)
        return esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
                                esx::cache_hint::streaming, esx::cache_hint::cached>(
            &t->q[0][0], 127u, 15u, 127u, grp * 8, 0);
    else
        return esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
            &t->q[0][0], 127u, 15u, 127u, grp * 8, 0);
}

// DPAS B is [K pair][N][even/odd K]. Each word spans two pairs.
// IEEE-754 BF16(16 + q) = 0x4180 | (q << 3); packing pairs directly avoids
// float/bf16 converts and stride-2 scatters. accumulate_scaled subtracts 16*d.
template<int NibShift>
ESIMD_INLINE es::simd<bf16, 256> unpack_2d_slice(es::simd<uint32_t, 64> w4) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 128> packed;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto u = w4.template select<16, 1>(j * 16).read();
        const auto q0 = (u >> NibShift) & 15u;
        const auto q1 = (u >> (8 + NibShift)) & 15u;
        const auto q2 = (u >> (16 + NibShift)) & 15u;
        const auto q3 = (u >> (24 + NibShift)) & 15u;
        packed.template select<16, 1>(j * 32) =
            es::simd<uint32_t, 16>(0x41804180u) | (q0 << 3) | (q1 << 19);
        packed.template select<16, 1>(j * 32 + 16) =
            es::simd<uint32_t, 16>(0x41804180u) | (q2 << 3) | (q3 << 19);
    }
    return packed.template bit_cast_view<bf16>();
}

ESIMD_INLINE es::simd<bf16, 256> unpack_group_step(QGroup words, int sub) SYCL_ESIMD_FUNCTION {
    const auto w4 = words.template select<64, 1>((sub & 1) * 64).read();
    return (sub & 2) ? unpack_2d_slice<4>(w4) : unpack_2d_slice<0>(w4);
}

using Acc = es::simd<float, 128>;

ESIMD_INLINE void accumulate_scaled(Acc& total, Acc& acc, es::simd<float, 16> d,
                                     es::simd<float, 16> neg_min,
                                     es::simd<float, 8> sums) SYCL_ESIMD_FUNCTION {
    const auto neg_min_eff = esx::fma(d, es::simd<float, 16>(-16.0f), neg_min);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const es::simd<float, 16> sum(sums[r]);
        auto out = total.template select<16, 1>(r * 16);
        out = esx::fma(d, acc.template select<16, 1>(r * 16).read(),
                       esx::fma(neg_min_eff, sum, out.read()));
    }
}

ESIMD_INLINE void accumulate_block(Acc& total, Acc& acc, const PackedUniformQ4KTile16x256* t,
                                    const float* sx) SYCL_ESIMD_FUNCTION {
    accumulate_scaled(total, acc, es::block_load<float, 16>(t->d),
                      es::block_load<float, 16>(t->neg_min), es::block_load<float, 8>(sx));
}

ESIMD_INLINE void store_tile(float* y, Acc& total, int n, int rows) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int r = 0; r < 8; ++r)
        if (r < rows) es::block_store(y + size_t(r) * n, total.template select<16, 1>(r * 16).read());
}

// Verification uses exactly one 8x16 accumulator per projection. In the
// fused gate/up case the two products consume the same activation loads.
template<int Planes, int KS, bool Streaming, bool GateUp = false>
ESIMD_INLINE void project_tile(const uint8_t* w, const bf16* p, const float* sx, float* y,
                               int n, int k, int m, int n0, int part,
                               const uint8_t* u = nullptr) SYCL_ESIMD_FUNCTION {
    const int blocks = k / 256;
    const size_t plane = size_t(8) * k;
    Acc total = 0.f, up_total = 0.f;
    const int end = partition_start(blocks, part + 1, KS);
    for (int b = partition_start(blocks, part, KS); b < end; ++b) {
        const auto* t = tile(w, n0, b, k);
        const auto* up = GateUp ? tile(u, n0, b, k) : nullptr;
        Acc acc = 0.f, up_acc = 0.f;
#pragma nounroll
        for (int grp = 0; grp < 4; ++grp) {
            const auto w_tr = load_q_grp_2d<Streaming>(t, grp);
            QGroup up_tr;
            if constexpr (GateUp) up_tr = load_q_grp_2d<Streaming>(up, grp);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const size_t offset = size_t(b * 16 + grp * 4 + sub) * 128;
                const auto ah = es::block_load<bf16, 128>(p + offset);
                es::simd<bf16, 128> al;
                if constexpr (Planes == 2) al = es::block_load<bf16, 128>(p + plane + offset);
                const auto bh = unpack_group_step(w_tr, sub);
                acc = xmx::dpas<8, 8, float>(acc, bh, ah);
                if constexpr (Planes == 2) acc = xmx::dpas<8, 8, float>(acc, bh, al);
                if constexpr (GateUp) {
                    const auto bu = unpack_group_step(up_tr, sub);
                    up_acc = xmx::dpas<8, 8, float>(up_acc, bu, ah);
                    if constexpr (Planes == 2) up_acc = xmx::dpas<8, 8, float>(up_acc, bu, al);
                }
            }
        }
        accumulate_block(total, acc, t, sx + b * 8);
        if constexpr (GateUp) accumulate_block(up_total, up_acc, up, sx + b * 8);
    }
    if constexpr (GateUp && KS > 1) {
        store_tile(y + size_t(KS) * m * n + n0, up_total, n, m);
    } else if constexpr (GateUp) {
        // Vector form of q4k_uniform::swiglu_value.
        total = (total / (1.f + es::exp(-total))) * up_total;
    }
    store_tile(y + n0, total, n, m);
}

template<int Planes, int KS, bool Streaming>
struct DpasProject : EsimdProps {
    const uint8_t* w;
    const bf16* p;
    const float* sx;
    float* y;
    int n, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= (n / 16) * KS) return;
        const int part = id % KS, n0 = (id / KS) * 16;
        project_tile<Planes, KS, Streaming>(w, p, sx, y + size_t(part) * m * n, n, k, m, n0, part);
    }
};

template<int Planes, int KS, bool Streaming>
struct DpasProject4 : EsimdProps {
    const uint8_t *w0, *w1, *w2, *w3;
    const bf16* p;
    const float* sx;
    float *y0, *y1, *y2, *y3, *partials;
    int g1, g2, g3, groups, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= groups * KS) return;
        const int part = id % KS, g = id / KS;
        const uint8_t* w = w0;
        float* y = y0;
        int begin = 0, end = g1;
        if (g >= g3)      { w = w3; y = y3; begin = g3; end = groups; }
        else if (g >= g2) { w = w2; y = y2; begin = g2; end = g3; }
        else if (g >= g1) { w = w1; y = y1; begin = g1; end = g2; }
        if constexpr (KS > 1) y = partials + (size_t(part) * groups + begin) * 16 * m;
        project_tile<Planes, KS, Streaming>(w, p, sx, y, (end - begin) * 16, k, m, (g - begin) * 16, part);
    }
};

template<int Planes, bool Streaming>
struct DpasGateUpSwiglu : EsimdProps {
    const uint8_t *g, *u;
    const bf16* p;
    const float* sx;
    float* y;
    int n, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= n / 16) return;
        project_tile<Planes, 1, Streaming, true>(g, p, sx, y, n, k, m, id * 16, 0, u);
    }
};

template<int Planes, int KS, bool Streaming>
struct DpasGateUpPartials : EsimdProps {
    const uint8_t *g, *u;
    const bf16* p;
    const float* sx;
    float* partials;
    int n, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= (n / 16) * KS) return;
        const int part = id % KS;
        project_tile<Planes, KS, Streaming, true>(g, p, sx, partials + size_t(part) * m * n,
                                                 n, k, m, (id / KS) * 16, part, u);
    }
};

// Two-M-tile verification (M = 9..16, padded = 16). Loads and unpacks each
// weight slice once across both 8-row activation tiles. In GateUp mode the
// gate and up weight groups are sequenced so w_tr and up_tr never overlap
// inside 128-GRF.
template<int Planes, int KS, bool Streaming, bool GateUp = false>
ESIMD_INLINE void project_tile_2m(const uint8_t* w, const bf16* p, const float* sx, float* y,
                                  int n, int k, int m, int n0, int part,
                                  const uint8_t* u = nullptr) SYCL_ESIMD_FUNCTION {
    const int blocks = k / 256;
    const size_t plane = size_t(16) * k;
    Acc total0 = 0.f, total1 = 0.f;
    Acc up_total0 = 0.f, up_total1 = 0.f;
    const int end = partition_start(blocks, part + 1, KS);
    for (int b = partition_start(blocks, part, KS); b < end; ++b) {
        const auto* t = tile(w, n0, b, k);
        Acc acc0 = 0.f, acc1 = 0.f;
#pragma nounroll
        for (int grp = 0; grp < 4; ++grp) {
            const auto w_tr = load_q_grp_2d<Streaming>(t, grp);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const size_t off0 = size_t(b * 16 + grp * 4 + sub) * 256;
                const auto ah0 = es::block_load<bf16, 128>(p + off0);
                const auto ah1 = es::block_load<bf16, 128>(p + off0 + 128);
                const auto bh = unpack_group_step(w_tr, sub);
                acc0 = xmx::dpas<8, 8, float>(acc0, bh, ah0);
                acc1 = xmx::dpas<8, 8, float>(acc1, bh, ah1);
                if constexpr (Planes == 2) {
                    const auto al0 = es::block_load<bf16, 128>(p + plane + off0);
                    const auto al1 = es::block_load<bf16, 128>(p + plane + off0 + 128);
                    acc0 = xmx::dpas<8, 8, float>(acc0, bh, al0);
                    acc1 = xmx::dpas<8, 8, float>(acc1, bh, al1);
                }
            }
        }
        accumulate_block(total0, acc0, t, sx + b * 16);
        accumulate_block(total1, acc1, t, sx + b * 16 + 8);
        if constexpr (GateUp) {
            const auto* up = tile(u, n0, b, k);
            Acc up_acc0 = 0.f, up_acc1 = 0.f;
#pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                const auto up_tr = load_q_grp_2d<Streaming>(up, grp);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const size_t off0 = size_t(b * 16 + grp * 4 + sub) * 256;
                    const auto ah0 = es::block_load<bf16, 128>(p + off0);
                    const auto ah1 = es::block_load<bf16, 128>(p + off0 + 128);
                    const auto bu = unpack_group_step(up_tr, sub);
                    up_acc0 = xmx::dpas<8, 8, float>(up_acc0, bu, ah0);
                    up_acc1 = xmx::dpas<8, 8, float>(up_acc1, bu, ah1);
                    if constexpr (Planes == 2) {
                        const auto al0 = es::block_load<bf16, 128>(p + plane + off0);
                        const auto al1 = es::block_load<bf16, 128>(p + plane + off0 + 128);
                        up_acc0 = xmx::dpas<8, 8, float>(up_acc0, bu, al0);
                        up_acc1 = xmx::dpas<8, 8, float>(up_acc1, bu, al1);
                    }
                }
            }
            accumulate_block(up_total0, up_acc0, up, sx + b * 16);
            accumulate_block(up_total1, up_acc1, up, sx + b * 16 + 8);
        }
    }
    if constexpr (GateUp && KS > 1) {
        float* up_y = y + size_t(KS) * m * n + n0;
        store_tile(up_y, up_total0, n, 8);
        store_tile(up_y + size_t(8) * n, up_total1, n, m - 8);
    } else if constexpr (GateUp) {
        total0 = (total0 / (1.f + es::exp(-total0))) * up_total0;
        total1 = (total1 / (1.f + es::exp(-total1))) * up_total1;
    }
    store_tile(y + n0, total0, n, 8);
    store_tile(y + size_t(8) * n + n0, total1, n, m - 8);
}

template<int Planes, int KS, bool Streaming>
struct DpasProject2M : EsimdProps {
    const uint8_t* w;
    const bf16* p;
    const float* sx;
    float* y;
    int n, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= (n / 16) * KS) return;
        const int part = id % KS, n0 = (id / KS) * 16;
        project_tile_2m<Planes, KS, Streaming>(w, p, sx, y + size_t(part) * m * n, n, k, m, n0, part);
    }
};

template<int Planes, int KS, bool Streaming>
struct DpasProject4_2M : EsimdProps {
    const uint8_t *w0, *w1, *w2, *w3;
    const bf16* p;
    const float* sx;
    float *y0, *y1, *y2, *y3, *partials;
    int g1, g2, g3, groups, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= groups * KS) return;
        const int part = id % KS, g = id / KS;
        const uint8_t* w = w0;
        float* y = y0;
        int begin = 0, end = g1;
        if (g >= g3)      { w = w3; y = y3; begin = g3; end = groups; }
        else if (g >= g2) { w = w2; y = y2; begin = g2; end = g3; }
        else if (g >= g1) { w = w1; y = y1; begin = g1; end = g2; }
        if constexpr (KS > 1) y = partials + (size_t(part) * groups + begin) * 16 * m;
        project_tile_2m<Planes, KS, Streaming>(w, p, sx, y, (end - begin) * 16, k, m, (g - begin) * 16, part);
    }
};

template<int Planes, bool Streaming>
struct DpasGateUpSwiglu2M : EsimdProps {
    const uint8_t *g, *u;
    const bf16* p;
    const float* sx;
    float* y;
    int n, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= n / 16) return;
        project_tile_2m<Planes, 1, Streaming, true>(g, p, sx, y, n, k, m, id * 16, 0, u);
    }
};

template<int Planes, int KS, bool Streaming>
struct DpasGateUpPartials2M : EsimdProps {
    const uint8_t *g, *u;
    const bf16* p;
    const float* sx;
    float* partials;
    int n, k, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_id(0));
        if (id >= (n / 16) * KS) return;
        const int part = id % KS;
        project_tile_2m<Planes, KS, Streaming, true>(g, p, sx, partials + size_t(part) * m * n,
                                                    n, k, m, (id / KS) * 16, part, u);
    }
};

ESIMD_INLINE void store_slm_slice(int s, es::simd<bf16, 256> bh) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 128> words = bh.template bit_cast_view<uint32_t>();
    es::slm_block_store<uint32_t, 64>(s * 512, words.template select<64, 1>(0));
    es::slm_block_store<uint32_t, 64>(s * 512 + 256, words.template select<64, 1>(64));
}

// Eight workers unpack two K16 slices each. Even workers with no live
// activation rows must produce their slices and reach both barriers.
template<int Planes, int MTiles>
ESIMD_INLINE void prefill_tile_slm(const uint8_t* w, const bf16* packed_x, const float* sx, float* y,
                                   int n, int k, int m, int mtiles, int n0, int mt0, int lid) SYCL_ESIMD_FUNCTION {
    const size_t plane_elems = size_t(mtiles) * 8 * k;
    Acc total[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) total[mt] = 0.f;
    for (int b = 0; b < k / 256; ++b) {
        const auto* t = tile(w, n0, b, k);
        const int grp = lid >> 1, sub = lid & 1;
        const auto w4 = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
            &t->q[0][0], 127u, 15u, 127u, grp * 8 + sub * 4, 0);
        store_slm_slice(4 * grp + sub, unpack_2d_slice<0>(w4));
        store_slm_slice(4 * grp + sub + 2, unpack_2d_slice<4>(w4));
        es::barrier();
        if (mt0 < mtiles) {
            Acc acc[MTiles];
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) acc[mt] = 0.f;
#pragma unroll 2
            for (int s = 0; s < 16; ++s) {
                es::simd<uint32_t, 128> words;
                words.template select<64, 1>(0) = es::slm_block_load<uint32_t, 64>(s * 512);
                words.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(s * 512 + 256);
                const es::simd<bf16, 256> bh = words.template bit_cast_view<bf16>();
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const int idx = mt0 + mt;
                    if (idx >= mtiles) continue;
                    const size_t off = (size_t(b * 16 + s) * mtiles + idx) * 128;
                    const auto ah = es::block_load<bf16, 128>(packed_x + off);
                    acc[mt] = xmx::dpas<8, 8, float>(acc[mt], bh, ah);
                    if constexpr (Planes == 2) {
                        const auto al = es::block_load<bf16, 128>(packed_x + plane_elems + off);
                        acc[mt] = xmx::dpas<8, 8, float>(acc[mt], bh, al);
                    }
                }
            }
            const auto d = es::block_load<float, 16>(t->d);
            const auto neg_min = es::block_load<float, 16>(t->neg_min);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                if (mt0 + mt >= mtiles) continue;
                const auto sum = es::block_load<float, 8>(sx + (b * mtiles + mt0 + mt) * 8);
                accumulate_scaled(total[mt], acc[mt], d, neg_min, sum);
            }
        }
        es::barrier();
    }
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const int base = (mt0 + mt) * 8;
        if (base < m) store_tile(y + size_t(base) * n + n0, total[mt], n, m - base);
    }
}

template<int Planes, int MTiles>
struct PrefillTiledSlm : EsimdProps {
    const uint8_t* w;
    const bf16* packed_x;
    const float* sx;
    float* y;
    int n, k, m, mtiles;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        static_assert(MTiles == 1 || MTiles == 2);
        es::slm_init<8192>();
        const int n0 = int(it.get_group(0)) * 16;
        if (n0 >= n) return;
        const int lid = int(it.get_local_id(1));
        const int mt0 = (int(it.get_group(1)) * 8 + lid) * MTiles;
        prefill_tile_slm<Planes, MTiles>(w, packed_x, sx, y, n, k, m, mtiles, n0, mt0, lid);
    }
};

template<int Planes, int MTiles>
struct PrefillTiled4Slm : EsimdProps {
    const uint8_t *w0, *w1, *w2, *w3;
    const bf16* packed_x;
    const float* sx;
    float *y0, *y1, *y2, *y3;
    int start1, start2, start3, width, k, m, mtiles;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        static_assert(MTiles == 1 || MTiles == 2);
        es::slm_init<8192>();
        const int n0 = int(it.get_group(0)) * 16;
        if (n0 >= width) return;
        const int lid = int(it.get_local_id(1));
        const int mt0 = (int(it.get_group(1)) * 8 + lid) * MTiles;
        const uint8_t* w = w0;
        float* y = y0;
        int begin = 0, end = start1;
        if (n0 >= start3)      { w = w3; y = y3; begin = start3; end = width; }
        else if (n0 >= start2) { w = w2; y = y2; begin = start2; end = start3; }
        else if (n0 >= start1) { w = w1; y = y1; begin = start1; end = start2; }
        prefill_tile_slm<Planes, MTiles>(w, packed_x, sx, y, end - begin, k, m, mtiles,
                                         n0 - begin, mt0, lid);
    }
};

// Each worker covers two N blocks and two M tiles. With an odd number
// of M tiles, reuse the last valid input for the unused accumulator.
template<int Planes>
ESIMD_INLINE void prefill_tile_wide(const uint8_t* w, const bf16* packed_x, const float* sx, float* y,
                                    int n, int k, int m, int mtiles, int n0, int mt0) SYCL_ESIMD_FUNCTION {
    const size_t plane_elems = size_t(mtiles) * 8 * k;
    const int second = mt0 + 1 < mtiles ? 1 : 0;
    Acc total[2][2];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) total[rb][mt] = 0.f;
    }
    for (int b = 0; b < k / 256; ++b) {
        const auto* t0 = tile(w, n0, b, k);
        // A lone final tile has no second weight block to read.
        const auto* t1 = n0 + 16 < n ? tile(w, n0 + 16, b, k) : t0;
        Acc acc[2][2];
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) acc[rb][mt] = 0.f;
        }
#pragma nounroll
        for (int grp = 0; grp < 4; ++grp) {
            const auto w0 = load_q_grp_2d<false>(t0, grp);
            const auto w1 = load_q_grp_2d<false>(t1, grp);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                es::simd<bf16, 128> ah[2], al[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const size_t off = (size_t(b * 16 + grp * 4 + sub) * mtiles + mt0 + mt * second) * 128;
                    ah[mt] = es::block_load<bf16, 128>(packed_x + off);
                    if constexpr (Planes == 2)
                        al[mt] = es::block_load<bf16, 128>(packed_x + plane_elems + off);
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const auto bh = unpack_group_step(rb ? w1 : w0, sub);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        acc[rb][mt] = xmx::dpas<8, 8, float>(acc[rb][mt], bh, ah[mt]);
                        if constexpr (Planes == 2)
                            acc[rb][mt] = xmx::dpas<8, 8, float>(acc[rb][mt], bh, al[mt]);
                    }
                }
            }
        }
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                accumulate_block(total[rb][mt], acc[rb][mt], rb ? t1 : t0,
                                 sx + (size_t(b) * mtiles + mt0 + mt * second) * 8);
        }
    }
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        const int row = n0 + rb * 16;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int base = (mt0 + mt) * 8;
            if (row < n && base < m) store_tile(y + size_t(base) * n + row, total[rb][mt], n, m - base);
        }
    }
}

template<int Planes>
struct PrefillTiledWide : EsimdProps {
    const uint8_t* w;
    const bf16* packed_x;
    const float* sx;
    float* y;
    int n, k, m, mtiles;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int n0 = int(it.get_global_id(0)) * 32;
        const int mt0 = int(it.get_global_id(1)) * 2;
        if (n0 >= n || mt0 >= mtiles) return;
        prefill_tile_wide<Planes>(w, packed_x, sx, y, n, k, m, mtiles, n0, mt0);
    }
};

template<int Planes>
struct PrefillTiled4Wide : EsimdProps {
    const uint8_t *w0, *w1, *w2, *w3;
    const bf16* packed_x;
    const float* sx;
    float *y0, *y1, *y2, *y3;
    int start1, start2, start3, width, k, m, mtiles;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int n0 = int(it.get_global_id(0)) * 32;
        const int mt0 = int(it.get_global_id(1)) * 2;
        if (n0 >= width || mt0 >= mtiles) return;
        const uint8_t* w = w0;
        float* y = y0;
        int begin = 0, end = start1;
        if (n0 >= start3)      { w = w3; y = y3; begin = start3; end = width; }
        else if (n0 >= start2) { w = w2; y = y2; begin = start2; end = start3; }
        else if (n0 >= start1) { w = w1; y = y1; begin = start1; end = start2; }
        prefill_tile_wide<Planes>(w, packed_x, sx, y, end - begin, k, m, mtiles,
                                      n0 - begin, mt0);
    }
};

inline void validate_prefill(const float* x, bf16* packed_x, float* sx, int m, int k, int planes) {
    if (!x || !packed_x || !sx || m < 9 || m > 256 || k < 256 || k % 256 ||
        (planes != 1 && planes != 2))
        throw std::invalid_argument("Muse VNNI prefill: shape, planes or scratch");
}

inline void pack_prefill_input(sycl::queue& q, const float* x, bf16* packed_x, float* sx,
                               int m, int k, int planes) {
    validate_prefill(x, packed_x, sx, m, k, planes);
    const int padded = (m + 7) / 8 * 8;
    const sycl::nd_range<1> grid(size_t(padded) * (k / 256) * 16, 128);
    if (planes == 1)
        prof_emit(q.parallel_for(grid, PackPrefillInput<1>{{}, x, packed_x, sx, m, k, padded}));
    else
        prof_emit(q.parallel_for(grid, PackPrefillInput<2>{{}, x, packed_x, sx, m, k, padded}));
}

template<class Launch>
inline void dispatch_prefill(sycl::queue& q, const float* x, bf16* packed_x, float* sx,
                             int width, int k, int m, int planes, bool same_input,
                             int starts, Launch launch) {
    if (same_input) validate_prefill(x, packed_x, sx, m, k, planes);
    else pack_prefill_input(q, x, packed_x, sx, m, k, planes);
    const int mtiles = (m + 7) / 8;
    auto submit = [&]<int Planes>() {
        if (prefill_wide(m, width, starts)) {
            const size_t gx = prefill_wide_workers(width);
            const size_t gy = (mtiles + 3) / 4 * 2;
            launch.template operator()<Planes, true, 2>(sycl::nd_range<2>({gx, gy}, {4, 2}), mtiles);
        } else {
            const int mt = prefill_mtiles(m);
            const size_t gy = prefill_workers(mtiles, mt);
            const sycl::nd_range<2> grid({size_t(width / 16), gy}, {1, 8});
            if (mt == 2) launch.template operator()<Planes, false, 2>(grid, mtiles);
            else launch.template operator()<Planes, false, 1>(grid, mtiles);
        }
    };
    if (planes == 1) submit.template operator()<1>();
    else submit.template operator()<2>();
}

inline void dpas_prefill(sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k, int m,
                         bf16* packed_x, float* sx, int planes, bool same_input = false) {
    if (!w || !y || n <= 0 || n % 16)
        throw std::invalid_argument("Muse VNNI prefill: weights, output or width");
    dispatch_prefill(q, x, packed_x, sx, n, k, m, planes, same_input, 0,
        [&]<int Planes, bool Wide, int MTiles>(sycl::nd_range<2> grid, int mtiles) {
            using Kernel = std::conditional_t<Wide, PrefillTiledWide<Planes>, PrefillTiledSlm<Planes, MTiles>>;
            prof_emit(q.parallel_for(grid, Kernel{
                {}, w, packed_x, sx, y, n, k, m, mtiles}));
        });
}

inline void dpas_prefill4(sycl::queue& q, const uint8_t* const (&w)[4], const float* x,
                          float* const (&y)[4], const int (&n)[4], int k, int m,
                          bf16* packed_x, float* sx, int planes, bool same_input = false) {
    const int width = project4_width(n);
    if (!width) throw std::invalid_argument("Muse VNNI prefill x4: widths");
    for (int j = 0; j < 4; ++j)
        if (!w[j] || !y[j]) throw std::invalid_argument("Muse VNNI prefill x4: null weight or output");
    const int start1 = n[0], start2 = start1 + n[1], start3 = start2 + n[2];
    dispatch_prefill(q, x, packed_x, sx, width, k, m, planes, same_input, start1 | start2 | start3,
        [&]<int Planes, bool Wide, int MTiles>(sycl::nd_range<2> grid, int mtiles) {
            using Kernel = std::conditional_t<Wide, PrefillTiled4Wide<Planes>, PrefillTiled4Slm<Planes, MTiles>>;
            prof_emit(q.parallel_for(grid, Kernel{
                {}, w[0], w[1], w[2], w[3], packed_x, sx, y[0], y[1], y[2], y[3],
                start1, start2, start3, width, k, m, mtiles}));
        });
}

template<int KS>
struct Combine4 : SimtProps {
    const float* partials;
    float *y0, *y1, *y2, *y3;
    int start1, start2, start3, total;
    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_id(0));
        if (i >= total) return;
        float v = 0.f;
#pragma unroll
        for (int part = 0; part < KS; ++part) v += partials[size_t(part) * total + i];
        if (i >= start3) y3[i - start3] = v;
        else if (i >= start2) y2[i - start2] = v;
        else if (i >= start1) y1[i - start1] = v;
        else y0[i] = v;
    }
};

template<int KS>
struct Combine : SimtProps {
    const float* partials;
    float* y;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_id(0));
        if (i >= total) return;
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < KS; ++p) v += partials[size_t(p) * total + i];
        y[i] = v;
    }
};

template<int KS>
struct CombineGate : SimtProps {
    const float* partials;
    float* y;
    int total;
    void operator()(sycl::nd_item<1> it) const {
        const int i = int(it.get_global_id(0));
        if (i >= total) return;
        const size_t stride = size_t(KS) * total;
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int p = 0; p < KS; ++p) { g += partials[size_t(p) * total + i]; u += partials[stride + size_t(p) * total + i]; }
        y[i] = q4k_uniform::swiglu_value(g,u);
    }
};

// The pack is shared across projections of the same input. Each caller
// submits one ESIMD work-item per 16 output columns and K partition.
template<class Launch>
inline void dispatch_dpas(sycl::queue& q, const float* x, bf16* p, float* sx, float* partials,
                          int n, int k, int m, int planes, int ks, bool same_input,
                          bool streaming, Launch launch) {
    if (!x || !p || !sx || (ks > 1 && !partials) || !choose_ks(ks, m, n, k))
        throw std::invalid_argument("Muse VNNI DPAS: shape or scratch");
    auto run = [&]<int Planes>() {
        if (!same_input) split_activation<Planes>(q, x, p, sx, m, k);
        auto submit = [&]<int KS>() {
            if (streaming) launch.template operator()<Planes, KS, true>();
            else launch.template operator()<Planes, KS, false>();
        };
        switch (ks) {
            case 1: return submit.template operator()<1>();
            case 2: return submit.template operator()<2>();
            case 4: return submit.template operator()<4>();
            case 8: return submit.template operator()<8>();
        }
    };
    if (planes == 1) return run.template operator()<1>();
    if (planes == 2) return run.template operator()<2>();
    throw std::invalid_argument("Muse VNNI DPAS: planes must be 1 or 2");
}

inline sycl::nd_range<1> verify_range(size_t workers) {
    return sycl::nd_range<1>((workers + 7) / 8 * 8, 8);
}

inline sycl::nd_range<1> combine_range(int total) {
    return sycl::nd_range<1>((total + 255) / 256 * 256, 256);
}

inline void dpas_project(sycl::queue& q, const uint8_t* w, const float* x, bf16* p, float* sx,
                         float* partials, float* y, int n, int k, int m, int planes = 2, int ks = 1,
                         bool same_input = false, bool streaming = false) {
    if (!w || !y) throw std::invalid_argument("Muse VNNI DPAS: null weight or output");
    if (m > 8 && m <= 16 && !dpas_2m_enabled()) {
        dpas_project(q, w, x, p, sx, partials, y, n, k, 8, planes, select_project_ks(8, n, k), false, streaming);
        dpas_project(q, w, x + size_t(8) * k, p, sx, partials, y + size_t(8) * n, n, k, m - 8,
                     planes, select_project_ks(m - 8, n, k), false, streaming);
        return;
    }
    dispatch_dpas(q, x, p, sx, partials, n, k, m, planes, ks, same_input, streaming,
        [&]<int Planes, int KS, bool Streaming>() {
            const auto grid = verify_range(size_t(n / 16) * KS);
            if (m <= 8)
                prof_emit(q.parallel_for(grid,
                    DpasProject<Planes, KS, Streaming>{{}, w, p, sx, KS == 1 ? y : partials, n, k, m}));
            else
                prof_emit(q.parallel_for(grid,
                    DpasProject2M<Planes, KS, Streaming>{{}, w, p, sx, KS == 1 ? y : partials, n, k, m}));
            if constexpr (KS > 1)
                prof_emit(q.parallel_for(combine_range(m * n), Combine<KS>{{}, partials, y, m * n}));
        });
}

inline void dpas_project4(sycl::queue& q, const uint8_t* const (&w)[4], const float* x, bf16* p, float* sx,
                          float* partials, float* const (&y)[4], const int (&n)[4], int k, int m,
                          int planes = 2, int ks = 1, bool same_input = false, bool streaming = false) {
    for (int j = 0; j < 4; ++j)
        if (!w[j] || !y[j]) throw std::invalid_argument("Muse VNNI DPAS x4: null weight or output");
    const int width = project4_width(n);
    if (m > 8 && m <= 16 && !dpas_2m_enabled()) {
        float* const y1[4] = {y[0] + size_t(8) * n[0], y[1] + size_t(8) * n[1],
                              y[2] + size_t(8) * n[2], y[3] + size_t(8) * n[3]};
        dpas_project4(q, w, x, p, sx, partials, y, n, k, 8, planes, select_project4_ks(8, n, k), false, streaming);
        dpas_project4(q, w, x + size_t(8) * k, p, sx, partials, y1, n, k, m - 8,
                      planes, select_project4_ks(m - 8, n, k), false, streaming);
        return;
    }
    dispatch_dpas(q, x, p, sx, partials, width, k, m, planes, ks, same_input, streaming,
        [&]<int Planes, int KS, bool Streaming>() {
            const int g1 = n[0] / 16, g2 = g1 + n[1] / 16, g3 = g2 + n[2] / 16;
            const auto grid = verify_range(size_t(width / 16) * KS);
            if (m <= 8)
                prof_emit(q.parallel_for(grid,
                    DpasProject4<Planes, KS, Streaming>{{}, w[0], w[1], w[2], w[3], p, sx,
                        y[0], y[1], y[2], y[3], partials, g1, g2, g3, width / 16, k, m}));
            else
                prof_emit(q.parallel_for(grid,
                    DpasProject4_2M<Planes, KS, Streaming>{{}, w[0], w[1], w[2], w[3], p, sx,
                        y[0], y[1], y[2], y[3], partials, g1, g2, g3, width / 16, k, m}));
            if constexpr (KS > 1)
                prof_emit(q.parallel_for(combine_range(m * width), Combine4<KS>{{}, partials,
                    y[0], y[1], y[2], y[3], g1 * 16 * m, g2 * 16 * m, g3 * 16 * m, m * width}));
        });
}

inline void dpas_gate_up_swiglu(sycl::queue& q, const uint8_t* g, const uint8_t* u, const float* x,
                                bf16* p, float* sx, float* partials, float* y, int n, int k, int m,
                                int planes = 2, int ks = 1, bool same_input = false, bool streaming = false) {
    if (!g || !u || !y || (ks > 1 && size_t(2) * ks * m * n > max_partials_for_m(m)))
        throw std::invalid_argument("Muse VNNI gate/up: weights, output or scratch");
    if (m > 8 && m <= 16 && !dpas_2m_enabled()) {
        dpas_gate_up_swiglu(q, g, u, x, p, sx, partials, y, n, k, 8, planes,
                            select_gate_up_ks(8, n, k), false, streaming);
        dpas_gate_up_swiglu(q, g, u, x + size_t(8) * k, p, sx, partials, y + size_t(8) * n, n, k, m - 8,
                            planes, select_gate_up_ks(m - 8, n, k), false, streaming);
        return;
    }
    dispatch_dpas(q, x, p, sx, partials, n, k, m, planes, ks, same_input, streaming,
        [&]<int Planes, int KS, bool Streaming>() {
            const auto grid = verify_range(size_t(n / 16) * KS);
            if constexpr (KS == 1) {
                if (m <= 8)
                    prof_emit(q.parallel_for(grid, DpasGateUpSwiglu<Planes, Streaming>{{}, g, u, p, sx, y, n, k, m}));
                else
                    prof_emit(q.parallel_for(grid, DpasGateUpSwiglu2M<Planes, Streaming>{{}, g, u, p, sx, y, n, k, m}));
            } else {
                if (m <= 8)
                    prof_emit(q.parallel_for(grid, DpasGateUpPartials<Planes, KS, Streaming>{
                        {}, g, u, p, sx, partials, n, k, m}));
                else
                    prof_emit(q.parallel_for(grid, DpasGateUpPartials2M<Planes, KS, Streaming>{
                        {}, g, u, p, sx, partials, n, k, m}));
                prof_emit(q.parallel_for(combine_range(m * n), CombineGate<KS>{{}, partials, y, m * n}));
            }
        });
}

#endif // !B70_XE_LPG
#endif // !B70_SHARED_HOST_ONLY
} // namespace b70::q4k_muse_vnni
