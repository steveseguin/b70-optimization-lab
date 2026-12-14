#pragma once

#include "device.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace b70 {
namespace detail {

inline bool gqa_splitk_enabled() {
    static const bool enabled = [] {
        const char* s = std::getenv("B70_GQA_SPLITK");
        return s == nullptr || (s[0] != '0' && s[0] != 'f' && s[0] != 'F');
    }();
    return enabled;
}

inline constexpr int kGqaSplitkMaxSplits = 32;
inline constexpr int kGqaSplitkMinKeys = 64;
inline constexpr int kGqaSplitkNsg = 8;
inline constexpr size_t kGqaSplitkRowCapFloats = 2u * 1024u * 1024u; // 8 MiB/device cap (never grows ScratchPool)

// Exact M=1 split count for one query row with active history length `row_len` (`end - start`).
// Keeping split count and partition boundaries a function ONLY of `row_len` preserves 0-ULP M-invariance
// across M=1 serial decode and M=2..8 speculative verify.
inline constexpr int gqa_splitk_row_splits(int row_len, int n_heads, int hd) noexcept {
    if (row_len < 128 || n_heads <= 0 || hd <= 0) return 0;
    const size_t min_floats = static_cast<size_t>(n_heads) * static_cast<size_t>(hd + 2);
    if (min_floats > kGqaSplitkRowCapFloats) return 0;
    const int head_groups = (n_heads + kGqaSplitkNsg - 1) / kGqaSplitkNsg;
    int splits = std::min(kGqaSplitkMaxSplits, std::max(1, (128 + head_groups - 1) / head_groups));
    splits = std::min(splits, std::max(1, row_len / kGqaSplitkMinKeys));
    splits = std::min(splits, static_cast<int>(kGqaSplitkRowCapFloats / min_floats));
    return std::max(1, splits);
}

inline constexpr bool gqa_splitk_straddles_128(int pos0, int M, int swa_window) noexcept {
    if (M <= 1 || pos0 < 0 || swa_window < 0 || pos0 > std::numeric_limits<int>::max() - M) return false;
    bool has_splitk = false;
    bool missing_splitk = false;
    for (int m = 0; m < M; ++m) {
        const int64_t end = static_cast<int64_t>(pos0) + m + 1;
        const int64_t start = (swa_window > 0 && end > swa_window) ? end - swa_window : 0;
        const int64_t row_len = end - start;
        if (row_len >= 128) has_splitk = true;
        else missing_splitk = true;
    }
    return has_splitk && missing_splitk;
}

template <bool Q8_KV, int HD>
struct GqaSplitKPartKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = kGqaSplitkNsg;
    static constexpr int CHUNKS = HD / (SG * 8);

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* part_o;
    float* part_ms;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_splits, swa_window;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using h8 = sycl::vec<sycl::half, 8>;
        using i8x8 = sycl::vec<int8_t, 8>;
        auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sp = wg % n_splits;
        const int tmp = wg / n_splits;
        const int hg = tmp % ((n_heads + NSG - 1) / NSG);
        const int m = tmp / ((n_heads + NSG - 1) / NSG);
        const int h = hg * NSG + sg_id;
        if (h >= n_heads) return;

        const int kvh = h / gqa_ratio;
        const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
        const int64_t end = static_cast<int64_t>(pos0) + m + 1;
        const int64_t start = (swa_window > 0 && end > swa_window) ? end - swa_window : 0;
        const int64_t row_len = end - start;
        const int row_len_i = row_len > std::numeric_limits<int>::max()
                            ? std::numeric_limits<int>::max()
                            : static_cast<int>(row_len);
        const int row_splits = gqa_splitk_row_splits(row_len_i, n_heads, HD);
        const int64_t row_block = (row_splits > 0) ? ((row_len + row_splits - 1) / row_splits) : 0;
        const int64_t k0 = start + static_cast<int64_t>(sp) * row_block;
        const int64_t k1 = (sp < row_splits) ? std::min(end, k0 + row_block) : k0;
        const size_t part_idx = head_idx * n_splits + sp;
        float* po = part_o + part_idx * HD;

        if (k0 >= k1) {
            if (lane == 0) {
                part_ms[part_idx * 2] = -1e38f;
                part_ms[part_idx * 2 + 1] = 0.0f;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) po[c * 128 + lane * 8 + e] = 0.0f;
            }
            return;
        }

        const float* qp = Q + head_idx * HD;
        float q_reg[CHUNKS * 8];
        float acc[CHUNKS * 8];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = c * 128 + lane * 8 + e;
                q_reg[c * 8 + e] = qp[d];
                acc[c * 8 + e] = 0.0f;
            }
        }

        float max_s = -std::numeric_limits<float>::infinity();
        float sum_e = 0.0f;
        const int kv_dim = n_kv_heads * HD;
        const int kv_blks = kv_dim / 32;
        constexpr int hd_blks = HD / 32;
        for (int64_t t = k0; t < k1; ++t) {
            const size_t kv_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
            float dot = 0.0f;
            h8 vf16[CHUNKS];
            i8x8 vq8[CHUNKS];
            float vscale[CHUNKS];
            if constexpr (!Q8_KV) {
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 128 + lane * 8;
                    const h8 kv = *reinterpret_cast<const h8*>(k_f16 + kv_off + d);
                    vf16[c] = *reinterpret_cast<const h8*>(v_f16 + kv_off + d);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        dot += q_reg[c * 8 + e] * static_cast<float>(kv[e]);
                }
            } else {
                const sycl::half* ksp = k_sc + static_cast<size_t>(t) * kv_blks + kvh * hd_blks;
                const sycl::half* vsp = v_sc + static_cast<size_t>(t) * kv_blks + kvh * hd_blks;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 128 + lane * 8;
                    const int blk = c * 4 + (lane >> 2);
                    const float ks = static_cast<float>(ksp[blk]);
                    const i8x8 kv = *reinterpret_cast<const i8x8*>(k_q8 + kv_off + d);
                    vq8[c] = *reinterpret_cast<const i8x8*>(v_q8 + kv_off + d);
                    vscale[c] = static_cast<float>(vsp[blk]);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        dot += q_reg[c * 8 + e] * (ks * static_cast<float>(kv[e]));
                }
            }

            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float new_max = std::max(score, max_s);
            const float alpha = (sum_e > 0.0f)
                ? ((max_s == new_max) ? 1.0f : sycl::exp(max_s - new_max))
                : 0.0f;
            const float beta = (score == -std::numeric_limits<float>::infinity())
                ? 0.0f
                : ((score == new_max) ? 1.0f : sycl::exp(score - new_max));
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float vv = [&]() {
                        if constexpr (!Q8_KV) return static_cast<float>(vf16[c][e]);
                        else return vscale[c] * static_cast<float>(vq8[c][e]);
                    }();
                    acc[c * 8 + e] = (beta > 0.0f)
                        ? (acc[c * 8 + e] * alpha + beta * vv)
                        : (acc[c * 8 + e] * alpha);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                po[c * 128 + lane * 8 + e] = acc[c * 8 + e];
        }
        if (lane == 0) {
            part_ms[part_idx * 2] = max_s;
            part_ms[part_idx * 2 + 1] = sum_e;
        }
    }
};

template <int HD>
struct GqaSplitKMergeKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 8;
    const float* part_o;
    const float* part_ms;
    float* out;
    int n_heads, n_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int h = (wg % ((n_heads + NSG - 1) / NSG)) * NSG +
                      static_cast<int>(sg.get_group_linear_id());
        const int m = wg / ((n_heads + NSG - 1) / NSG);
        if (h >= n_heads) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
        const float* ms = part_ms + head_idx * n_splits * 2;
        const float* parts = part_o + head_idx * n_splits * HD;

        float g_max = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < n_splits; ++s) {
            if (ms[s * 2 + 1] > 0.0f) g_max = std::max(g_max, ms[s * 2]);
        }
        float g_sum = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            if (ms[s * 2 + 1] > 0.0f) {
                const float w = (ms[s * 2] == g_max) ? 1.0f : sycl::exp(ms[s * 2] - g_max);
                g_sum += ms[s * 2 + 1] * w;
            }
        }
        float acc[HD / SG];
        #pragma unroll
        for (int j = 0; j < HD / SG; ++j) acc[j] = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            if (!(ms[s * 2 + 1] > 0.0f)) continue;
            const float w = (ms[s * 2] == g_max) ? 1.0f : sycl::exp(ms[s * 2] - g_max);
            #pragma unroll
            for (int c = 0; c < HD / 128; ++c) {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    acc[c * 8 + e] += parts[static_cast<size_t>(s) * HD + c * 128 + lane * 8 + e] * w;
            }
        }
        const float inv = std::isnan(g_sum) ? g_sum : ((g_sum > 0.0f) ? 1.0f / g_sum : 0.0f);
        float* op = out + head_idx * HD;
        #pragma unroll
        for (int c = 0; c < HD / 128; ++c) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) op[c * 128 + lane * 8 + e] = acc[c * 8 + e] * inv;
        }
    }
};

struct GqaSplitKScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue queue;
        float* ptr = nullptr;
        size_t cap = 0;
        Entry(sycl::device d, sycl::context c, sycl::queue q)
            : dev(std::move(d)), ctx(std::move(c)), queue(std::move(q)) {}
    };
    std::mutex mu;
    std::vector<std::unique_ptr<Entry>> entries;

    ~GqaSplitKScratchPool() {
        for (auto& e : entries) {
            try { e->queue.wait(); } catch (...) {}
            if (e->ptr) { try { sycl::free(e->ptr, e->ctx); } catch (...) {} }
        }
    }

    float* acquire(sycl::queue& q, size_t floats) {
        // Wave-13B: allocate the full 8 MiB MAX_SCRATCH_FLOATS cap on first use so multi-card
        // TP graphs (e.g. Gemma-4 L28/L29 rank-0 full attention) never grow/wait mid-forward,
        // and NEVER hold `mu` across `queue.wait()` (avoids AB-BA deadlock with TpP2pGpuBarrier!).
        constexpr size_t DEFAULT_CAP_FLOATS = 2u * 1024u * 1024u;
        const size_t want = std::max(floats, DEFAULT_CAP_FLOATS);
        const auto dev = q.get_device();
        const auto ctx = q.get_context();
        for (;;) {
            std::optional<sycl::queue> wait_q;
            {
                std::lock_guard<std::mutex> lock(mu);
                Entry* found = nullptr;
                for (auto& e : entries) {
                    if (e->dev == dev && e->ctx == ctx) { found = e.get(); break; }
                }
                if (!found) {
                    entries.push_back(std::make_unique<Entry>(dev, ctx, q));
                    found = entries.back().get();
                }
                if (found->cap >= floats && found->queue == q) {
                    return found->ptr;
                }
                if (found->ptr) {
                    // Drain prior queue outside `mu` before freeing or switching queues.
                    wait_q.emplace(found->queue);
                } else {
                    found->queue = q;
                    found->ptr = sycl::malloc_device<float>(want, q);
                    if (!found->ptr) throw std::runtime_error("GQA Split-K scratch allocation failed");
                    found->cap = want;
                    return found->ptr;
                }
            }
            if (wait_q.has_value()) {
                wait_q->wait();
                if (*wait_q != q) q.wait();
                std::lock_guard<std::mutex> lock(mu);
                Entry* found = nullptr;
                for (auto& e : entries) {
                    if (e->dev == dev && e->ctx == ctx) { found = e.get(); break; }
                }
                if (!found) continue;
                if (found->queue != *wait_q) continue;
                if (found->cap < floats) {
                    if (found->ptr) {
                        sycl::free(found->ptr, found->ctx);
                        found->ptr = nullptr;
                        found->cap = 0;
                    }
                    found->queue = q;
                    found->ptr = sycl::malloc_device<float>(want, q);
                    if (!found->ptr) throw std::runtime_error("GQA Split-K scratch allocation failed");
                    found->cap = want;
                    return found->ptr;
                }
                if (found->queue == *wait_q) {
                    found->queue = q;
                    return found->ptr;
                }
            }
        }
    }
};

inline GqaSplitKScratchPool& gqa_splitk_scratch_pool() {
    static GqaSplitKScratchPool pool;
    return pool;
}

template <bool Q8_KV, int HD>
inline bool launch_gqa_splitk_hd(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads,
    float scale, int swa_window) {
    int max_splits = 0;
    int min_splits = std::numeric_limits<int>::max();
    for (int m = 0; m < M; ++m) {
        const int64_t end = static_cast<int64_t>(pos0) + m + 1;
        const int64_t start = (swa_window > 0 && end > swa_window) ? end - swa_window : 0;
        const int64_t rl = end - start;
        const int rl_i = rl > std::numeric_limits<int>::max() ? std::numeric_limits<int>::max() : static_cast<int>(rl);
        const int rs = gqa_splitk_row_splits(rl_i, n_heads, HD);
        max_splits = std::max(max_splits, rs);
        min_splits = std::min(min_splits, rs);
    }
    if (min_splits <= 0 || max_splits <= 0) return false;
    const size_t heads = static_cast<size_t>(M) * n_heads;
    const size_t row_floats = static_cast<size_t>(n_heads) * static_cast<size_t>(max_splits) * (HD + 2);
    const size_t total_floats = static_cast<size_t>(M) * row_floats;
    if (M > 1 && total_floats > kGqaSplitkRowCapFloats) {
        const int chunk_m = std::max(1, static_cast<int>(kGqaSplitkRowCapFloats / row_floats));
        for (int off = 0; off < M; off += chunk_m) {
            const int sub_m = std::min(chunk_m, M - off);
            if (!launch_gqa_splitk_hd<Q8_KV, HD>(
                    q, Q + static_cast<size_t>(off) * n_heads * HD,
                    k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
                    out + static_cast<size_t>(off) * n_heads * HD,
                    sub_m, pos0 + off, n_heads, n_kv_heads, scale, swa_window)) {
                return false;
            }
        }
        return true;
    }
    const int head_groups = (n_heads + kGqaSplitkNsg - 1) / kGqaSplitkNsg;
    const size_t part_o_floats = heads * static_cast<size_t>(max_splits) * HD;
    float* scratch = gqa_splitk_scratch_pool().acquire(q, total_floats);
    float* part_o = scratch;
    float* part_ms = scratch + part_o_floats;
    const int gqa_ratio = n_heads / n_kv_heads;

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * head_groups * max_splits * kGqaSplitkNsg * 16, kGqaSplitkNsg * 16),
        GqaSplitKPartKernel<Q8_KV, HD>{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
            part_o, part_ms, M, pos0, n_heads, n_kv_heads, gqa_ratio, max_splits, swa_window, scale}));
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * head_groups * kGqaSplitkNsg * 16, kGqaSplitkNsg * 16),
        GqaSplitKMergeKernel<HD>{part_o, part_ms, out, n_heads, max_splits}));
    return true;
}

} // namespace detail

template <bool Q8_KV>
bool launch_gqa_splitk_if_applicable(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0) {
    if (!detail::gqa_splitk_enabled() || !q.is_in_order() || Q == nullptr || out == nullptr ||
        M < 1 || M > 8 || pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M || pos0 + M < 128 ||
        n_heads < 1 || n_kv_heads < 1 || n_heads % n_kv_heads != 0 || swa_window < 0 ||
        (head_dim != 128 && head_dim != 256 && head_dim != 512)) return false;
    if constexpr (!Q8_KV) {
        if (k_f16 == nullptr || v_f16 == nullptr ||
            (reinterpret_cast<uintptr_t>(k_f16) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(v_f16) & 15u) != 0u) return false;
    } else {
        if (k_q8 == nullptr || k_sc == nullptr || v_q8 == nullptr || v_sc == nullptr ||
            (reinterpret_cast<uintptr_t>(k_q8) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(v_q8) & 7u) != 0u) return false;
    }
    if (head_dim == 128)
        return detail::launch_gqa_splitk_hd<Q8_KV, 128>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
            out, M, pos0, n_heads, n_kv_heads, scale, swa_window);
    if (head_dim == 256)
        return detail::launch_gqa_splitk_hd<Q8_KV, 256>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
            out, M, pos0, n_heads, n_kv_heads, scale, swa_window);
    return detail::launch_gqa_splitk_hd<Q8_KV, 512>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
        out, M, pos0, n_heads, n_kv_heads, scale, swa_window);
}

} // namespace b70
