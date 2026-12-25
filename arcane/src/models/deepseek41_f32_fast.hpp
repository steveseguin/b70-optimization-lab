#pragma once
// Wave-28I: DeepSeek-V4.1 FP32 matmuls (router, Lightning indexer query and head weights) from BF16 VNNI shadows.
//
// These weights are FP32 in memory but every value is a BF16 value: the indexer tensors are BF16 in the GGUF, and the 40
// routers of the 1214 release are BF16 values stored as F32. So one BF16 plane is exact. launch_build_shadow checks each
// value; a tensor that fails keeps the shipped path. The activations are real FP32 and are split into three BF16 parts,
// x = p0 + p1 + p2, which hold all 24 bits. The shipped DPAS kernel reads FP32 weights, splits both operands into two
// parts on every call and drops the third (relL2 against FP64 2.5e-6; three parts 1e-7 to 2e-7, the FP32 kernel 3e-7).
//
// A work-group shares the split activations in SLM (two banks, one barrier per step of K). Threads may split K as well: the
// segments meet in SLM at the end, which keeps narrow outputs (N = 32, 384) on many threads.
//
// Balanced only. B70_DSV41_F32_FAST=0 allocates nothing and restores the shipped calls.
//
// Wave-28U: try_route_topk_fast, the top-6 of the router logits with one thread per token instead of a 384-item work-group
// with seven barriers. Equal bits; B70_DSV41_ROUTE_TOPK_FAST=0 restores launch_dsv41_route_top6.
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

namespace b70::dsv41_f32_fast {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf = sycl::ext::oneapi::bfloat16;

inline size_t shadow_bytes(int N, int K) { return size_t(N) * size_t(K) * sizeof(bf); }

// W is [N][K] FP32, shadow [N / 16 tiles][K / 16][8 pairs][16 columns][2] BF16. Adds to *inexact (device memory) the number
// of values that BF16 does not hold exactly; the shadow is usable only if that stays zero.
inline void launch_build_shadow(sycl::queue& q, const float* W, void* shadow, int N, int K, uint32_t* inexact) {
    auto* dst = static_cast<bf*>(shadow);
    const size_t k_len = size_t(K);
    q.submit([&](sycl::handler& h) {
        auto bad = sycl::reduction(inexact, sycl::plus<uint32_t>());
        h.parallel_for(sycl::range<1>(size_t(N) * k_len), bad, [=](sycl::id<1> i, auto& sum) {
            const size_t n = i[0] / k_len, k = i[0] % k_len;
            const uint32_t bits = sycl::bit_cast<uint32_t>(W[i[0]]);
            dst[((n / 16) * (k_len / 16) + k / 16) * 256 + ((k % 16) / 2) * 32 + (n % 16) * 2 + k % 2] =
                sycl::bit_cast<bf>(uint16_t(bits >> 16));
            sum += uint32_t((bits & 0xffffu) != 0 || (bits & 0x7f800000u) == 0x7f800000u);
        });
    });
}

// A thread owns RB * 8 rows x CB * 16 columns x 1 / S of K; a group has RT row tiles x CT column tiles x S segments.
// XP: parts of the activation. Two: the products of p0 and of the small parts use separate accumulators. A step is Q * 16
// of K per segment; the weights of its first Pre blocks are requested before the barrier. L1: keep weights in L1.
template <int RT_, int RB_, int CT_, int CB_, int S_, int XP_, bool Two_, int Q_ = 2, int Pre_ = 1, bool L1_ = false>
struct Config {
    static constexpr int RT = RT_, RB = RB_, CT = CT_, CB = CB_, S = S_, XP = XP_;
    static constexpr int Q = Q_, Pre = Pre_;
    static constexpr bool Two = Two_, L1 = L1_;
    static constexpr int threads = RT * CT * S, rows = RT * RB * 8, cols = CT * CB * 16;
    static constexpr uint32_t plane = uint32_t(rows) * S * Q * 16 * sizeof(bf);
    // The segments of phase_tiles output tiles per thread meet in SLM at a time.
    static constexpr int phase_tiles = RB * CB * threads > 256 ? RB * CB / 2 : RB * CB;
    static constexpr uint32_t sums = S > 1 ? uint32_t(threads) * phase_tiles * 512 : 0;
    static constexpr uint32_t slm = 2 * XP * plane > sums ? 2 * XP * plane : sums;
    static_assert(threads <= 64 && slm <= 128 * 1024);
};

template <class C>
struct Kernel {
    static constexpr int w_len = 256 * C::CB;
    const bf* W;
    const float* X;
    float* Y;
    size_t M, N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<C::slm>();
        run(it);
    }

    template <bool BypassL1 = false>
    ESIMD_INLINE void run(sycl::nd_item<2> it) const SYCL_ESIMD_FUNCTION {
        constexpr int RB = C::RB, CB = C::CB, S = C::S, Q = C::Q, rows = C::rows;
        const uint32_t tid = it.get_local_id(1), s = tid % S, rt = tid / S % C::RT, ct = tid / S / C::RT;
        const size_t m0 = it.get_group(0) * rows, m = m0 + rt * RB * 8;
        const size_t n = it.get_group(1) * C::cols + ct * CB * 16;
        const size_t seg = K / S;
        const bool live = m < M && n < N;
        const size_t w_step = 256, w_tile = K / 16 * w_step;
        const bf* wp = W + n / 16 * w_tile + s * (seg / 16) * w_step;

        es::simd<float, 128 * RB * CB> hi = 0.0f;
        es::simd<float, C::Two ? 128 * RB * CB : 1> lo = 0.0f;
        const uint32_t xw = uint32_t(K * sizeof(float) - 1), xh_last = uint32_t(M - 1);
#pragma unroll 1
        for (size_t k = 0; k < seg; k += Q * 16) {
            const uint32_t bank = (k / (Q * 16) & 1) ? C::XP * C::plane : 0;
            es::simd<bf, w_len> w[C::Pre];
#pragma unroll
            for (int b = 0; b < C::Pre; ++b) w[b] = load_w(wp + (k / 16 + b) * w_step, w_tile);
            // Split 8 rows x 16 columns of X at a time. The 2D load returns zero below row M.
#pragma unroll 1
            for (uint32_t u = tid; u < uint32_t(rows / 8 * S * Q); u += C::threads) {
                const uint32_t r = u % (rows / 8), kb = u / (rows / 8);
                const uint32_t col = uint32_t(kb / Q * seg + k + kb % Q * 16), row = uint32_t(m0 + r * 8);
                es::simd<float, 128> x = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    X, xw, xh_last, xw, col, row);
                const uint32_t at = bank + (kb * rows + r * 8) * 32;
#pragma unroll
                for (int p = 0; p < C::XP; ++p) {
                    const es::simd<bf, 128> part(x);
                    x -= es::simd<float, 128>(part);
                    es::slm_block_store<bf, 128>(at + p * C::plane, part);
                }
            }
            es::barrier();  // Also retires the reads of the other bank.
            if (!live) continue;
#pragma unroll
            for (int b = 0; b < Q; ++b) {
                const uint32_t xa = bank + ((s * Q + b) * rows + rt * RB * 8) * 32;
                if (b >= C::Pre) w[b % C::Pre] = load_w(wp + (k / 16 + b) * w_step, w_tile);
                auto wv = w[b % C::Pre].template select<w_len, 1>(0);
#pragma unroll
                for (int r = 0; r < RB; ++r)
#pragma unroll
                    for (int p = 0; p < C::XP; ++p) {
                        const es::simd<bf, 128> a = es::slm_block_load<bf, 128>(xa + r * 256 + p * C::plane);
#pragma unroll
                        for (int c = 0; c < CB; ++c) {
                            const int at = (r * CB + c) * 128;
                            const es::simd<bf, 256> wt = wv.template select<256, 1>(c * 256);
                            if (C::Two && p > 0) add(lo, at, wt, a);
                            else add(hi, at, wt, a);
                        }
                    }
            }
        }
        if constexpr (C::Two) hi += lo;
        if constexpr (S == 1) {
            if (!live) return;
#pragma unroll
            for (int j = 0; j < RB * CB; ++j)
                store<BypassL1>(m + j / CB * 8, n + j % CB * 16, hi.template select<128, 1>(j * 128));
        } else {
            constexpr int P = C::phase_tiles;
            constexpr uint32_t bytes = uint32_t(P) * 512;
#pragma unroll
            for (int p = 0; p < RB * CB; p += P) {
                es::barrier();  // The last bank, or the previous phase, is still being read.
#pragma unroll
                for (int j = 0; j < P; ++j)
                    es::slm_block_store<float, 128>(tid * bytes + j * 512, hi.template select<128, 1>((p + j) * 128));
                es::barrier();
                if (!live) continue;
#pragma unroll 1
                for (uint32_t j = s; j < uint32_t(P); j += S) {
                    const uint32_t at = (tid - s) * bytes + j * 512, o = p + j;
                    es::simd<float, 128> sum = es::slm_block_load<float, 128>(at);
#pragma unroll
                    for (int t = 1; t < S; ++t) sum += es::slm_block_load<float, 128>(at + t * bytes);
                    store<BypassL1>(m + o / CB * 8, n + o % CB * 16, sum);
                }
            }
        }
    }

    template <int L>
    static ESIMD_INLINE void add(es::simd<float, L>& acc, int at, es::simd<bf, 256> w, es::simd<bf, 128> a) {
        if constexpr (L > 1) {
            es::simd<float, 128> v = acc.template select<128, 1>(at);
            v = xmx::dpas<8, 8, float>(v, w, a);
            acc.template select<128, 1>(at) = v;
        }
    }

    // One 16-wide K block of CB column tiles.
    static ESIMD_INLINE es::simd<bf, w_len> load_w(const bf* wb, size_t w_tile) {
        constexpr auto props = es::properties{
            es::alignment<64>, es::cache_hint_L1<C::L1 ? es::cache_hint::cached : es::cache_hint::uncached>,
            es::cache_hint_L2<es::cache_hint::cached>};
        es::simd<bf, w_len> w;
#pragma unroll
        for (int c = 0; c < C::CB; ++c)
            w.template select<256, 1>(c * 256) =
                es::block_load<bf, 256>(wb + c * w_tile, props);
        return w;
    }

    template <bool BypassL1 = false>
    ESIMD_INLINE void store(size_t m, size_t n, es::simd<float, 128> v) const {
#pragma unroll
        for (int r = 0; r < 8; ++r)
            if (m + r < M) {
                if constexpr (BypassL1)
                    es::block_store<float, 16>(Y + (m + r) * N + n, v.template select<16, 1>(r * 16),
                                               es::properties{es::alignment<4>,
                                                              es::cache_hint_L1<es::cache_hint::uncached>,
                                                              es::cache_hint_L2<es::cache_hint::write_back>});
                else
                    es::block_store<float, 16>(Y + (m + r) * N + n, v.template select<16, 1>(r * 16),
                                               es::properties{es::alignment<4>});
            }
    }
};

template <class C>
inline bool router_args_ok(sycl::queue& q, const void* shadow, const float* X, const float* Y, int M, int N, int K) {
    const auto disjoint = [&](const void* p, size_t bytes) {
        const size_t ybytes = size_t(M) * N * sizeof(float);
        const uintptr_t y0 = uintptr_t(Y), p0 = uintptr_t(p);
        if (ybytes > UINTPTR_MAX - y0 || bytes > UINTPTR_MAX - p0) return false;
        const uintptr_t y1 = y0 + ybytes, p1 = p0 + bytes;
        return y1 <= p0 || p1 <= y0;
    };
    return shadow && X && Y && q.is_in_order() && M >= 1 && N >= 16 && N % C::cols == 0 && K % (16 * C::Q * C::S) == 0 &&
           K >= 16 && !(uintptr_t(shadow) & 63u) && !(uintptr_t(X) & 63u) && !(uintptr_t(Y) & 63u) &&
           disjoint(shadow, shadow_bytes(N, K)) && disjoint(X, size_t(M) * K * sizeof(float));
}

template <class C>
inline bool launch(sycl::queue& q, const void* shadow, const float* X, float* Y, int M, int N, int K) {
    if (!router_args_ok<C>(q, shadow, X, Y, M, N, K)) return false;
    const size_t mg = (size_t(M) + C::rows - 1) / C::rows, ng = (size_t(N) + C::cols - 1) / C::cols;
    q.parallel_for(sycl::nd_range<2>{{mg, ng * C::threads}, {1, C::threads}},
                   Kernel<C>{static_cast<const bf*>(shadow), X, Y, size_t(M), size_t(N), size_t(K)});
    return true;
}

// Card 4 choices. Widths outside kMinM .. kMaxM were not measured and keep the shipped path. The indexer query keeps two
// activation parts above M = 128 (the shipped products and error); everything else uses three.
inline constexpr int kMinM = 13, kMaxM = 512;
inline constexpr int kExperts = 384, kEmbd = 5120, kIdxQ = 4096, kQLora = 1280, kIdxHeads = 32;

// Only S and Two fix the order of the sums. Wave-28U changed the other parameters of try_router: equal bits.
//
// Each returns false without launching when the width, a buffer's alignment or an overlap does not suit it.
inline bool try_router(sycl::queue& q, const void* shadow, const float* X, float* Y, int M) {
    if (M < kMinM || M > kMaxM) return false;
    const auto go = [&]<class C>(C) { return launch<C>(q, shadow, X, Y, M, kExperts, kEmbd); };
    if (M <= 32) return go(Config<1, 1, 2, 2, 32, 3, true, 2, 1, true>{});
    if (M <= 64) return go(Config<2, 2, 1, 2, 16, 3, true, 1, 1, true>{});
    if (M <= 128) return go(Config<2, 2, 4, 1, 8, 3, true, 2, 1, true>{});
    if (M <= 256) return go(Config<4, 1, 2, 3, 8, 3, true, 2, 1, true>{});
    if (M <= 320) return go(Config<2, 4, 4, 1, 8, 3, true, 1, 1, true>{});
    return go(Config<2, 4, 6, 1, 5, 3, true, 2, 1, true>{});
}

inline bool try_idx_q_b(sycl::queue& q, const void* shadow, const float* X, float* Y, int M) {
    if (M < kMinM || M > kMaxM) return false;
    const auto go = [&]<class C>(C) { return launch<C>(q, shadow, X, Y, M, kIdxQ, kQLora); };
    if (M <= 32) return go(Config<1, 4, 8, 1, 8, 3, true, 1, 1, false>{});
    if (M <= 128) return go(Config<2, 2, 8, 2, 2, 3, true, 2, 2, true>{});
    return go(Config<2, 4, 16, 2, 1, 2, false, 4, 1, true>{});
}

inline bool try_idx_proj(sycl::queue& q, const void* shadow, const float* X, float* Y, int M) {
    if (M < kMinM || M > kMaxM) return false;
    const auto go = [&]<class C>(C) { return launch<C>(q, shadow, X, Y, M, kIdxHeads, kEmbd); };
    if (M <= 128) return go(Config<1, 1, 1, 1, 32, 3, true, 2, 2, false>{});
    return go(Config<1, 1, 2, 1, 16, 3, true, 2, 2, false>{});
}

// launch_dsv41_route_topk for one token per sub-group, equal bits. log1p is a branch with a table load, 24 of them in a row
// cost 10 us. So native math ranks the experts first; only those that can still be in the top K, seven or eight as a rule,
// get the shipped expression, all in one pass. Lane l holds experts l, l + 16, ...
//
// Why no expert is lost: let A be the native selection value, S the shipped one, |A - S| <= e. T is the K-th largest of the
// 16 per-lane maxima of A, so at least K experts have A >= T. An expert i of the true top K has S_i >= S_j for one of them,
// so A_i >= T - 2e. e is kDelta plus the rounding of the bias sum. NaN, large values and more than 16 candidates take
// all_exact().
template <int N, int K>
struct RouteTopkKernel {
    static constexpr int SG = 16, V = N / SG;
    static_assert(N % SG == 0 && V <= 32 && K <= SG);
    static constexpr float kMaxLogit = 1024.0f, kMaxSel = 1024.0f;
    static constexpr float kDelta = 1e-3f;   // |approx - score| <= 4e-4 for every FP32 x <= kMaxLogit
    const float *logits, *bias;
    int32_t* ids;
    float* weights;
    float w_scale, norm_eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }
    static float score(float x) {
        const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
        return sycl::sqrt(sp);
    }
    static float approx(float x) {
        return sycl::native::sqrt(x > 20.0f ? x : sycl::native::log(1.0f + sycl::native::exp(x)));
    }
    // FP32 order as unsigned integers, -0 equal to +0.
    static uint32_t rank_of(float sel) {
        const uint32_t bits = sycl::bit_cast<uint32_t>(sel == 0.0f ? 0.0f : sel);
        return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const size_t m = it.get_group(0);
        const float* x = logits + m * N;
        float a[V], b[V];
#pragma unroll
        for (int j = 0; j < V; ++j) a[j] = x[uint32_t(j * SG) + lane];
        if (bias) {
#pragma unroll
            for (int j = 0; j < V; ++j) b[j] = bias[uint32_t(j * SG) + lane];
        } else {
#pragma unroll
            for (int j = 0; j < V; ++j) b[j] = 0.0f;
        }
        float top = -std::numeric_limits<float>::infinity();
        uint32_t odd = 0;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const float v = approx(a[j]) + b[j];
            odd |= uint32_t(!(a[j] <= kMaxLogit)) | uint32_t(!(sycl::fabs(v) <= kMaxSel));
            a[j] = v;
            top = v > top ? v : top;
        }
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            t = sycl::reduce_over_group(sg, top, sycl::maximum<float>());
            top = top >= t ? -std::numeric_limits<float>::infinity() : top;   // equal maxima leave together: T only drops
        }
        // Fewer than K distinct maxima leave t = -inf: every expert is a candidate, so all_exact() runs.
        const float cut = t - (2.0f * kDelta + sycl::fabs(t) * 0x1p-20f);
        uint32_t cand = 0;
#pragma unroll
        for (int j = 0; j < V; ++j) cand |= a[j] >= cut ? 1u << j : 0u;
        const uint32_t n = sycl::reduce_over_group(sg, sycl::popcount(cand), sycl::plus<uint32_t>());
        if (sycl::reduce_over_group(sg, odd, sycl::bit_or<uint32_t>()) || n > uint32_t(SG) || n < uint32_t(K)) {
            all_exact(sg, lane, m);
            return;
        }
        // Candidate c, in expert order, to lane c.
        uint32_t mine = 0;
#pragma unroll 1
        for (uint32_t c = 0; c < n; ++c) {
            const uint32_t own = cand ? sycl::ctz(cand) * SG + lane : ~0u;
            const uint32_t id = sycl::reduce_over_group(sg, own, sycl::minimum<uint32_t>());
            cand = own == id ? cand & (cand - 1u) : cand;
            mine = lane == c ? id : mine;
        }
        const float s = score(x[mine]);
        const uint32_t rank = rank_of(s + (bias ? bias[mine] : 0.0f));
        uint64_t key = lane < n ? (uint64_t(rank) << 32) | uint32_t(~lane) : 0;
        uint32_t id = 0;
        float sum = 0.0f, own = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const uint64_t best = sycl::reduce_over_group(sg, key, sycl::maximum<uint64_t>());
            key = key == best ? 0 : key;
            const auto from = sycl::id<1>(~uint32_t(best));
            const uint32_t id_k = sycl::select_from_group(sg, mine, from);
            const float s_k = sycl::select_from_group(sg, s, from);
            sum = k ? sum + s_k : s_k;
            id = lane == uint32_t(k) ? id_k : id;
            own = lane == uint32_t(k) ? s_k : own;
        }
        store(lane, m, id, own, sum);
    }

    void store(uint32_t lane, size_t m, uint32_t id, float s, float sum) const {
        if (lane >= uint32_t(K)) return;
        ids[m * K + lane] = int32_t(id);
        weights[m * K + lane] = (s / (sum + norm_eps)) * w_scale;
    }

    // The shipped expression for every expert; each round takes the largest rank, the lower expert on a tie.
    void all_exact(sycl::sub_group sg, uint32_t lane, size_t m) const {
        const float* x = logits + m * N;
        uint32_t rank[V];
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const uint32_t i = uint32_t(j * SG) + lane;
            rank[j] = rank_of(score(x[i]) + (bias ? bias[i] : 0.0f));
        }
        uint32_t chosen[K]{}, mine = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            uint32_t top = rank[0], at = 0;
#pragma unroll
            for (int j = 1; j < V; ++j) {
                at = rank[j] > top ? uint32_t(j) : at;
                top = sycl::max(rank[j], top);
            }
            const uint64_t best = sycl::reduce_over_group(sg, (uint64_t(top) << 32) | uint32_t(~(at * SG + lane)),
                                                          sycl::maximum<uint64_t>());
            uint32_t id = ~uint32_t(best);
            if (uint32_t(best >> 32) == 0) id = first_free(chosen, k);
            chosen[k] = id;
            mine = lane == uint32_t(k) ? id : mine;
#pragma unroll
            for (int j = 0; j < V; ++j) rank[j] = id == uint32_t(j * SG) + lane ? 0u : rank[j];
        }
        const float s = score(x[mine]);
        float sum = sycl::group_broadcast(sg, s, 0);
#pragma unroll
        for (int k = 1; k < K; ++k) sum = sum + sycl::group_broadcast(sg, s, k);
        store(lane, m, mine, s, sum);
    }

    // Rank 0 also marks the experts already taken. It is a real rank only for a NaN of all ones, the smallest key there is,
    // so every expert left has it and the lowest free one is next.
    static uint32_t first_free(const uint32_t (&chosen)[K], int n) {
        uint32_t id = 0;
        for (int r = 0; r < n; ++r)
#pragma unroll
            for (int k = 0; k < K; ++k) id += k < n && chosen[k] == id ? 1u : 0u;
        return id;
    }
};

// Is the call one that launch_dsv41_route_topk would accept with these sizes?
inline bool topk_args_ok(sycl::queue& q, const float* logits, const float* exp_probs_b, const int32_t* out_ids,
                         const float* out_weights, int M, int n_expert, int top_k, float w_scale, float norm_eps) {
    constexpr int N = 384, K = 6;
    const auto positive = [](float x) { return x > 0.0f && x <= std::numeric_limits<float>::max(); };
    if (n_expert != N || top_k != K || M < 1 || !q.is_in_order() || !logits || !out_ids || !out_weights ||
        !positive(w_scale) || !positive(norm_eps))
        return false;
    struct Range { const void* p; size_t bytes; };
    const size_t in = size_t(M) * N * 4, out = size_t(M) * K * 4;
    const auto valid = [](Range r) { return uintptr_t(r.p) % 4 == 0 && r.bytes <= UINTPTR_MAX - uintptr_t(r.p); };
    const auto apart = [](Range a, Range b) {
        return uintptr_t(a.p) + a.bytes <= uintptr_t(b.p) || uintptr_t(b.p) + b.bytes <= uintptr_t(a.p);
    };
    const Range x{logits, in}, b{exp_probs_b, exp_probs_b ? N * sizeof(float) : 0}, i{out_ids, out}, w{out_weights, out};
    if (!valid(x) || !valid(b) || !valid(i) || !valid(w) || !apart(i, w) || !apart(i, x) || !apart(w, x) ||
        (exp_probs_b && (!apart(i, b) || !apart(w, b))))
        return false;
    return true;
}

// False without launching if topk_args_ok says no.
inline bool try_route_topk_fast(sycl::queue& q, const float* logits, const float* exp_probs_b, int32_t* out_ids,
                                float* out_weights, int M, int n_expert, int top_k, float w_scale, float norm_eps) {
    constexpr int N = 384, K = 6;
    if (!topk_args_ok(q, logits, exp_probs_b, out_ids, out_weights, M, n_expert, top_k, w_scale, norm_eps)) return false;
    using Kn = RouteTopkKernel<N, K>;
    q.parallel_for(sycl::nd_range<1>{size_t(M) * Kn::SG, size_t(Kn::SG)},
                   Kn{logits, exp_probs_b, out_ids, out_weights, w_scale, norm_eps});
    return true;
}

// sycl::exp of the SPMD kernels, bit for bit on every float (es::exp is not): see qwen4_df2_fast.hpp.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_spmd(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> log2e = sycl::bit_cast<float>(0x3FB8AA3Bu);
    const es::simd<float, N> ln2hi = sycl::bit_cast<float>(0xBF317200u), ln2lo = sycl::bit_cast<float>(0xB5BFBE8Eu);
    const es::simd<float, N> w = es::trunc<float>(es::simd<float, N>(x * log2e));
    const es::simd<float, N> f = esx::fma(w, ln2lo, esx::fma(w, ln2hi, x));
    es::simd<float, N> r = es::exp2(w) * es::exp2(es::simd<float, N>(f * log2e));
    r.merge(0.0f, x < -105.0f);
    r.merge(std::numeric_limits<float>::infinity(), x > 105.0f);
    return r;
}

// Wave-29E: the router and its top 6 in one launch, equal bits in logits, ids and weights. The last column group of a row
// block to finish (a counter per row block, L1-uncached reads) runs RouteTopkKernel's algorithm for the block's tokens:
// screen with native math, then the shipped expression for the few candidates. Every ESIMD step of score() was compared with
// the SPMD one on all 2^32 floats, NaN payloads included. |approx - score| <= 2.5e-4 here, under RouteTopkKernel::kDelta.
template <class C>
struct RouterTopkKernel {
    static constexpr int N = 384, K = 6, W = 16;
    using R = RouteTopkKernel<N, K>;
    static constexpr int TPT = C::threads / C::rows;     // threads per token
    static constexpr uint32_t TOKEN = N * 4, AT = 64;    // SLM: the counter's old value, then [rows][384]
    static constexpr uint32_t slm = C::slm > AT + C::rows * TOKEN ? C::slm : AT + C::rows * TOKEN;
    static_assert(TPT >= 1 && TPT * C::rows == C::threads && N % (TPT * W) == 0 && slm <= 128 * 1024);
    static_assert(C::S > 1 || C::RT == 1);   // Kernel<C>::run returns early when S == 1 && !live
    Kernel<C> router;
    const float* bias;
    int32_t* ids;
    float* weights;
    uint32_t* done;      // one counter per row block, zero between launches
    float w_scale, norm_eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    static ESIMD_INLINE es::simd<float, W> score(es::simd<float, W> x, int n) SYCL_ESIMD_FUNCTION {
        es::simd<float, W> sp = exp_spmd<W>(x);
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const float v = sp[j];
            sp[j] = sycl::log1p(v);
        }
        sp.merge(x, x > 20.0f);
        return es::sqrt_ieee<float, W>(sp);
    }
    static ESIMD_INLINE es::simd<uint32_t, W> rank_of(es::simd<float, W> sel) SYCL_ESIMD_FUNCTION {
        sel.merge(0.0f, sel == 0.0f);
        const es::simd<uint32_t, W> bits = sel.template bit_cast_view<uint32_t>();
        es::simd<uint32_t, W> r = bits ^ 0x80000000u;
        r.merge(~bits, (bits & 0x80000000u) != 0u);
        return r;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<slm>();
        if (bias && it.get_local_id(1) < N / 64)   // each layer has its own bias, cold in DRAM
            esx::lsc_prefetch<float, 64, esx::lsc_data_size::default_size, esx::cache_hint::uncached, esx::cache_hint::cached>(
                bias + it.get_local_id(1) * 64);
        router.template run<true>(it);
        constexpr auto fresh = es::properties{es::alignment<4>, es::cache_hint_L1<es::cache_hint::uncached>,
                                              es::cache_hint_L2<es::cache_hint::cached>};
        const uint32_t tid = it.get_local_id(1), block = it.get_group(0), groups = it.get_group_range(1);
        // Publish L1-bypassing producer stores to L2 at GPU scope before signaling arrival.
        es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
        es::barrier();   // the logits of this group are out, its SLM is free
        if (tid == 0) {
            const es::simd<uint32_t, 1> old =
                es::atomic_update<es::atomic_op::add, uint32_t, 1>(done + block, es::simd<uint32_t, 1>(0u), es::simd<uint32_t, 1>(1u));
            es::slm_scalar_store<uint32_t>(0, uint32_t(old[0]));
        }
        es::barrier();
        if (es::slm_scalar_load<uint32_t>(0) + 1 != groups) return;
        if (tid == 0)
            es::atomic_update<es::atomic_op::store, uint32_t, 1>(done + block, es::simd<uint32_t, 1>(0u), es::simd<uint32_t, 1>(0u));

        const uint32_t part = tid % TPT, slot = AT + tid / TPT * TOKEN;
        const size_t m = size_t(block) * C::rows + tid / TPT;
        uint32_t path = 0u;   // 0 = inactive (m >= M), 1 = sparse fast path, 2 = all_exact
        uint32_t n = 0u;
        es::simd<float, W> bc = 0.0f;
        es::simd<uint32_t, W> id = 0u;
        if (m < router.M) {
            es::simd<float, N> x, b = 0.0f, a;
#pragma unroll
            for (int j = 0; j < N; j += 64)
                x.template select<64, 1>(j) = es::block_load<float, 64>(router.Y + m * N + j, fresh);
            if (bias) {
#pragma unroll
                for (int j = 0; j < N; j += 64)
                    b.template select<64, 1>(j) = es::block_load<float, 64>(bias + j, es::properties{es::alignment<4>});
            }
            es::simd<float, W> top = -std::numeric_limits<float>::infinity();
            es::simd<uint16_t, 32> odd = 0;
#pragma unroll
            for (int j = 0; j < N; j += 32) {
                const es::simd<float, 32> xj = x.template select<32, 1>(j);
                es::simd<float, 32> v = es::log(es::simd<float, 32>(es::exp(xj) + 1.0f));
                v.merge(xj, xj > 20.0f);
                v = es::sqrt(v) + b.template select<32, 1>(j);
                odd |= es::simd<uint16_t, 32>(!(xj <= R::kMaxLogit)) | es::simd<uint16_t, 32>(!(es::abs<float>(v) <= R::kMaxSel));
                a.template select<32, 1>(j) = v;
                top = es::max<float>(top, es::simd<float, W>(v.template select<W, 1>(0)));
                top = es::max<float>(top, es::simd<float, W>(v.template select<W, 1>(W)));
            }
            float t = 0.0f;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                t = es::hmax<float>(top);
                top.merge(-std::numeric_limits<float>::infinity(), top >= t);
            }
            const float cut = t - (2.0f * R::kDelta + (t < 0.0f ? -t : t) * 0x1p-20f);
            es::simd<uint32_t, N / 32> cand;
#pragma unroll
            for (int j = 0; j < N / 32; ++j)
                cand[j] = es::pack_mask<32>(es::simd_mask<32>(a.template select<32, 1>(j * 32) >= cut));
            n = es::reduce<uint32_t>(es::simd<uint32_t, N / 32>(es::cbit(cand)), std::plus<>{});
            if (es::simd_mask<32>(odd != 0).any() || n > uint32_t(W) || n < uint32_t(K)) {
                path = 2u;
#pragma unroll 1
                for (uint32_t j = part; j < uint32_t(N / W); j += TPT) {
                    const es::simd<float, W> xj = x.template select<W, 1>(j * W), bj = b.template select<W, 1>(j * W);
                    const es::simd<float, W> sj = score(xj, W);
                    es::simd<float, W> sel = sj + bj;
                    sel.merge(sj, (sj != sj) & (bj != bj));   // two NaNs: the SPMD sum keeps the payload of the score
                    es::slm_block_store<uint32_t, W>(slot + j * W * 4u, rank_of(sel));
                }
            } else {
                path = 1u;
                // Candidate c, in expert order, to lane c.
                es::simd<float, W> xc = 0.0f;
                uint32_t c = 0;
#pragma unroll 1
                for (int j = 0; j < N / 32; ++j) {
                    uint32_t bits = cand[j];
#pragma unroll 1
                    while (bits) {
                        const uint32_t i = uint32_t(j) * 32u + es::fbl(bits);
                        bits &= bits - 1u;
                        id[c] = i;
                        xc[c] = float(x[i]);
                        bc[c] = float(b[i]);
                        ++c;
                    }
                }
                // Part p scores candidates p, p + TPT, ...; part 0 sorts.
                es::simd<float, W> mine = 0.0f;
                const uint32_t count = (n + TPT - 1 - part) / TPT;
                es::simd<uint32_t, W> from = es::simd<uint32_t, W>(0u, 1u) * uint32_t(TPT) + part;
                from.merge(0u, from >= uint32_t(W));
#pragma unroll 1
                for (uint32_t j = 0; j < count; ++j) mine[j] = float(xc[uint32_t(from[j])]);
                const es::simd<float, W> s = score(mine, int(count));
                es::simd_mask<W> on = es::simd<uint32_t, W>(0u, 1u) < count;
                es::slm_scatter<float, W>(es::simd<uint32_t, W>(from * 4u + slot), s, on);
            }
        }
        // Single unconditional work-group barrier for all 64 threads regardless of per-token path.
        es::barrier();
        if (part || path == 0u) return;
        if (path == 1u) {
            es::simd<float, W> s = es::slm_block_load<float, W>(slot);
            s.merge(0.0f, es::simd<uint32_t, W>(0u, 1u) >= n);
            es::simd<uint32_t, W> rank = rank_of(s + bc);
            rank.merge(0u, es::simd<uint32_t, W>(0u, 1u) >= n);
            es::simd<uint32_t, W> pick = 0u;
            es::simd<float, W> sel = 0.0f;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const uint32_t best = es::hmax<uint32_t>(rank);
                const uint32_t at = es::fbl(es::pack_mask<W>(rank == best));   // the lower expert on a tie
                pick[k] = uint32_t(id[at]);
                sel[k] = float(s[at]);
                rank[at] = 0u;
            }
            store(m, pick, sel);
        } else {
            all_exact_finish(m, slot);
        }
    }

    ESIMD_INLINE void store(size_t m, es::simd<uint32_t, W> id, es::simd<float, W> s) const SYCL_ESIMD_FUNCTION {
        float sum = s[0];
#pragma unroll
        for (int k = 1; k < K; ++k) sum = sum + float(s[k]);
        es::simd<float, W> w = es::div_ieee<float, W>(s, es::simd<float, W>(sum + norm_eps)) * w_scale;
        constexpr auto a4 = es::properties{es::alignment<4>};
        es::simd<int32_t, W> i = id;
#pragma unroll
        for (int k = 0; k < K; k += 3) {
            es::block_store<int32_t, 3>(ids + m * K + k, i.template select<3, 1>(k), a4);
            es::block_store<float, 3>(weights + m * K + k, w.template select<3, 1>(k), a4);
        }
    }

    // Phase 2 of the shipped expression (after the single unconditional work-group barrier); part 0 only.
    ESIMD_INLINE void all_exact_finish(size_t m, uint32_t slot) const SYCL_ESIMD_FUNCTION {
        constexpr auto fresh = es::properties{es::alignment<4>, es::cache_hint_L1<es::cache_hint::uncached>,
                                              es::cache_hint_L2<es::cache_hint::cached>};
        es::simd<uint32_t, N> rank;
        es::simd<uint32_t, N / 32> open = ~0u;
#pragma unroll
        for (int j = 0; j < N; j += 64) rank.template select<64, 1>(j) = es::slm_block_load<uint32_t, 64>(slot + uint32_t(j) * 4u);
        es::simd<uint32_t, W> pick = 0u;
        es::simd<float, W> xs = 0.0f;
#pragma unroll 1
        for (int k = 0; k < K; ++k) {
            const uint32_t best = es::hmax<uint32_t>(rank);
            uint32_t at = ~0u;
#pragma unroll 1
            for (int j = 0; j < N / 32; ++j) {
                const uint32_t hit = es::pack_mask<32>(es::simd_mask<32>(rank.template select<32, 1>(j * 32) == best)) & open[j];
                if (hit) {
                    at = uint32_t(j) * 32u + es::fbl(hit);
                    break;
                }
            }
            // Taken experts have rank 0. If 0 is also the best rank left, `open` keeps them out.
            open[at / 32u] = uint32_t(open[at / 32u]) & ~(1u << (at % 32u));
            rank[at] = 0u;
            pick[k] = at;
            xs[k] = es::block_load<float, 1>(router.Y + m * N + at, fresh)[0];
        }
        store(m, pick, score(xs, K));
    }
};

inline constexpr int kFuseTopkMaxM = 32, kRouterCounters = 16;

// try_router + try_route_topk_fast in one launch. done: kRouterCounters zeroed words in 64-byte aligned device memory that
// nothing else writes; they are zero again afterwards. False without launching if either call would decline.
inline bool try_router_topk(sycl::queue& q, const void* shadow, const float* X, float* logits, const float* exp_probs_b,
                            int32_t* out_ids, float* out_weights, uint32_t* done, int M, int n_expert, int top_k,
                            float w_scale, float norm_eps) {
    using C = Config<1, 1, 2, 2, 32, 3, true, 2, 1, true>;   // try_router's choice at these widths
    static_assert((kFuseTopkMaxM + C::rows - 1) / C::rows <= kRouterCounters && kExperts % C::cols == 0);
    constexpr size_t ctr = kRouterCounters * 4;
    if (M < kMinM || M > kFuseTopkMaxM || !done || uintptr_t(done) % 64 || ctr > UINTPTR_MAX - uintptr_t(done) ||
        !topk_args_ok(q, logits, exp_probs_b, out_ids, out_weights, M, n_expert, top_k, w_scale, norm_eps) ||
        !router_args_ok<C>(q, shadow, X, logits, M, kExperts, kEmbd))
        return false;
    const auto apart = [](const void* p, size_t pn, const void* r, size_t rn) {
        return uintptr_t(p) + pn <= uintptr_t(r) || uintptr_t(r) + rn <= uintptr_t(p);
    };
    const size_t in = size_t(M) * kEmbd * 4, out = size_t(M) * 6 * 4, sh = shadow_bytes(kExperts, kEmbd);
    for (const void* o : {static_cast<const void*>(out_ids), static_cast<const void*>(out_weights)})
        if (!apart(o, out, X, in) || !apart(o, out, shadow, sh) || !apart(o, out, done, ctr)) return false;
    if (!apart(done, ctr, X, in) || !apart(done, ctr, shadow, sh) || !apart(done, ctr, logits, size_t(M) * kExperts * 4) ||
        (exp_probs_b && (!apart(done, ctr, exp_probs_b, kExperts * 4) ||
                         !apart(logits, size_t(M) * kExperts * 4, exp_probs_b, kExperts * 4))))
        return false;
    const size_t mg = (size_t(M) + C::rows - 1) / C::rows, ng = kExperts / C::cols;
    q.parallel_for(sycl::nd_range<2>{{mg, ng * C::threads}, {1, C::threads}},
                   RouterTopkKernel<C>{{static_cast<const bf*>(shadow), X, logits, size_t(M), size_t(kExperts), size_t(kEmbd)},
                                       exp_probs_b, out_ids, out_weights, done, w_scale, norm_eps});
    return true;
}

} // namespace b70::dsv41_f32_fast
#endif // !B70_XE_LPG && !B70_SHARED_HOST_ONLY
