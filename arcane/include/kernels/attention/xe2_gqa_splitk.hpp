#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#ifndef B70_SHARED_HOST_ONLY
#include "prof_hook.hpp"
#include <sycl/sycl.hpp>
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>
#endif
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#endif

namespace b70 {
namespace detail {

inline constexpr int kGqaSplitkMaxSplits = 32;
inline constexpr int kGqaSplitkMinKeys = 64;
inline constexpr int kGqaSplitkNsg = 8;
inline constexpr size_t kGqaSplitkRowCapFloats = 2u * 1024u * 1024u; // 8 MiB per generic split-K chunk

// Exact M=1 split count for one query row with active history length `row_len` (`end - start`).
// Keeping split count and partition boundaries a function ONLY of `row_len` preserves 0-ULP M-invariance
// across M=1 serial decode and M=2..8 speculative verify.
inline constexpr int gqa_splitk_row_splits(int row_len, int n_heads, int hd) noexcept {
    if (row_len < 128 || n_heads <= 0 || hd <= 0) return 0;
    const uint64_t min_floats = uint64_t(n_heads) * (uint64_t(hd) + 2);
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

inline bool gqa_splitk_ranges_overlap_or_wrap(const void* a, size_t ab, const void* b, size_t bb) noexcept {
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    if (ab > UINTPTR_MAX - pa || bb > UINTPTR_MAX - pb) return true;
    return ab && bb && pa < pb + bb && pb < pa + ab;
}

inline bool gqa_splitk_scratch_conflicts(const float* scratch, size_t used_floats,
                                        const float* Q, const float* out, int M, int n_heads, int head_dim) noexcept {
    if (M <= 0 || n_heads <= 0 || head_dim <= 0 || size_t(n_heads) > SIZE_MAX / sizeof(float) / size_t(head_dim))
        return true;
    const size_t row_bytes = size_t(n_heads) * head_dim * sizeof(float);
    if (size_t(M) > SIZE_MAX / row_bytes || used_floats > SIZE_MAX / sizeof(float)) return true;
    const size_t used = used_floats * sizeof(float), tensor = size_t(M) * row_bytes;
    return gqa_splitk_ranges_overlap_or_wrap(scratch, used, Q, tensor) ||
           gqa_splitk_ranges_overlap_or_wrap(scratch, used, out, tensor);
}

} // namespace detail

inline constexpr size_t gqa_splitk_workspace_floats(
    int max_m, int max_seq_len, int n_heads, int head_dim, int swa_window = 0) noexcept {
    if (max_m <= 0 || max_seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || swa_window < 0) return 0;
    const int row_len = swa_window > 0 ? std::min(max_seq_len, swa_window) : max_seq_len;
    const int splits = detail::gqa_splitk_row_splits(row_len, n_heads, head_dim);
    if (splits <= 0) return 0;
    // row_splits bounds the entire product by the cap. Limit M before multiplying.
    const size_t row_floats = size_t(n_heads) * size_t(splits) * (size_t(head_dim) + 2);
    const size_t chunk_m = std::min(size_t(max_m), detail::kGqaSplitkRowCapFloats / row_floats);
    return chunk_m * row_floats;
}

#ifndef B70_SHARED_HOST_ONLY
// One owner per in-order submission stream. Reserve the largest chunk before
// dispatch so reuse needs neither synchronization nor allocation between layers.
struct GqaSplitKWorkspace {
    GqaSplitKWorkspace() = default;
    GqaSplitKWorkspace(const GqaSplitKWorkspace&) = delete;
    GqaSplitKWorkspace& operator=(const GqaSplitKWorkspace&) = delete;
    GqaSplitKWorkspace(GqaSplitKWorkspace&& other) noexcept
        : bound_q_(std::move(other.bound_q_)), ptr_(std::exchange(other.ptr_, nullptr)),
          cap_floats_(std::exchange(other.cap_floats_, 0)) {
        other.bound_q_.reset();
    }
    GqaSplitKWorkspace& operator=(GqaSplitKWorkspace&& other) noexcept {
        if (this != &other) {
            release();
            bound_q_ = std::move(other.bound_q_);
            ptr_ = std::exchange(other.ptr_, nullptr);
            cap_floats_ = std::exchange(other.cap_floats_, 0);
            other.bound_q_.reset();
        }
        return *this;
    }
    ~GqaSplitKWorkspace() { release(); }

    float* reserve(sycl::queue& q, size_t floats) {
        if (!q.is_in_order()) throw std::logic_error("GqaSplitKWorkspace requires an in-order queue");
        if (floats > SIZE_MAX / sizeof(float)) throw std::overflow_error("GQA split-K workspace size overflow");
        if (!bound_q_) bound_q_.emplace(q);
        if (q != *bound_q_) throw std::logic_error("GqaSplitKWorkspace used with a different queue");
        if (floats <= cap_floats_) return ptr_;
        if (ptr_) {
            bound_q_->wait_and_throw();
            sycl::free(ptr_, bound_q_->get_context());
            ptr_ = nullptr;
            cap_floats_ = 0;
        }
        const size_t want = std::max(floats, size_t(512u * 1024u));
        ptr_ = sycl::malloc_device<float>(want, q);
        if (!ptr_) throw std::runtime_error("GQA split-K workspace allocation failed");
        cap_floats_ = want;
        return ptr_;
    }
    float* ensure(sycl::queue& q, size_t floats) { return reserve(q, floats); }
    void release() noexcept {
        if (ptr_) {
            try { bound_q_->wait(); } catch (...) {}
            try { sycl::free(ptr_, bound_q_->get_context()); } catch (...) {}
            ptr_ = nullptr;
            cap_floats_ = 0;
        }
        bound_q_.reset();
    }
    float* data() const noexcept { return ptr_; }
    size_t capacity_floats() const noexcept { return cap_floats_; }
    size_t capacity_bytes() const noexcept { return cap_floats_ * sizeof(float); }

private:
    std::optional<sycl::queue> bound_q_;
    float* ptr_ = nullptr;
    size_t cap_floats_ = 0;
};

namespace detail {

inline constexpr bool gqa_splitk_supported_hd(int hd) noexcept {
    return hd == 128 || hd == 256 || hd == 512;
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

        bool has_nan = false;
        float g_max = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < n_splits; ++s) {
            const float sm = ms[s * 2];
            const float se = ms[s * 2 + 1];
            if (std::isnan(sm) || std::isnan(se)) { has_nan = true; break; }
            if (se > 0.0f) g_max = std::max(g_max, sm);
        }
        if (has_nan) {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            float* op = out + head_idx * HD;
            #pragma unroll
            for (int c = 0; c < HD / 128; ++c) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) op[c * 128 + lane * 8 + e] = nan;
            }
            return;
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

#ifndef B70_XE_LPG
// Track 2: ESIMD cooperative 4-head SLM Split-K part kernel for FP16 KV, HD=256, GQA%4==0, n_heads%4==0.
// 4 ESIMD threads share 1 KV head and cooperatively block-load 4 tokens into 4 KiB SLM per batch
// (4x fewer global KV loads, 0 spills, 0-ULP M-invariant across M=1..8, fail-closed NaN propagation,
// bt > 0 underflow guard matching V0). Uses tree reduction (non-Lossless only; rollback: B70_GQA_SPLITK_ESIMD=0).
struct GqaSplitKPartEsimd256SlmKernel {
    static constexpr int HD = 256;
    static constexpr uint32_t kSlmBytes = 4u * 256u * 2u * 2u; // 4096 B
    static constexpr uint32_t kVOff = 4u * 256u * 2u;          // 2048 B

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    float* part_o;
    float* part_ms;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_splits, swa_window;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        using hf = sycl::half;
        es::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0)); // 0..3
        const int sp = wg % n_splits;
        const int tmp = wg / n_splits;
        const int hg_cnt = n_heads / 4;
        const int hg = tmp % hg_cnt;
        const int m = tmp / hg_cnt;
        const int h = hg * 4 + lid;
        const int kvh = (hg * 4) / gqa_ratio; // uniform across all 4 threads (gqa_ratio % 4 == 0)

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
        const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
        const size_t part_idx = head_idx * n_splits + sp;
        float* po = part_o + part_idx * HD;

        // Uniform across entire WG because all 4 threads share m and sp (no divergent barriers).
        if (k0 >= k1) {
            part_ms[part_idx * 2] = -1e38f;
            part_ms[part_idx * 2 + 1] = 0.0f;
            const es::simd<float, 128> z = 0.0f;
            es::block_store<float, 128>(po, z);
            es::block_store<float, 128>(po + 128, z);
            return;
        }
        const float* qp = Q + head_idx * HD;
        const es::simd<float, 128> q0 = es::block_load<float, 128>(qp);
        const es::simd<float, 128> q1 = es::block_load<float, 128>(qp + 128);
        es::simd<float, 128> a0 = 0.0f, a1 = 0.0f;
        float max_s = -std::numeric_limits<float>::infinity();
        float sum_e = 0.0f;
        const size_t kv_dim = static_cast<size_t>(n_kv_heads) * HD;
        const size_t kvh_off = static_cast<size_t>(kvh) * HD;

        for (int64_t t = k0; t < k1; t += 4) {
            const int64_t tl = t + lid;
            if (tl < k1) {
                const size_t o = static_cast<size_t>(tl) * kv_dim + kvh_off;
                const uint32_t soff = static_cast<uint32_t>(lid) * 512u;
                es::slm_block_store<hf, 128>(soff, es::block_load<hf, 128>(k_f16 + o));
                es::slm_block_store<hf, 128>(soff + 256u, es::block_load<hf, 128>(k_f16 + o + 128));
                es::slm_block_store<hf, 128>(kVOff + soff, es::block_load<hf, 128>(v_f16 + o));
                es::slm_block_store<hf, 128>(kVOff + soff + 256u, es::block_load<hf, 128>(v_f16 + o + 128));
            }
            es::barrier();
            const int cnt = static_cast<int>(std::min<int64_t>(4, k1 - t));
            for (int j = 0; j < cnt; ++j) {
                const uint32_t soff = static_cast<uint32_t>(j) * 512u;
                const es::simd<hf, 128> kh0 = es::slm_block_load<hf, 128>(soff);
                const es::simd<hf, 128> kh1 = es::slm_block_load<hf, 128>(soff + 256u);
                const es::simd<hf, 128> vh0 = es::slm_block_load<hf, 128>(kVOff + soff);
                const es::simd<hf, 128> vh1 = es::slm_block_load<hf, 128>(kVOff + soff + 256u);
                const es::simd<float, 128> prod = q0 * es::simd<float, 128>(kh0) + q1 * es::simd<float, 128>(kh1);
                const float score = es::reduce<float>(prod, std::plus<>{}) * scale;
                if (score > max_s) {
                    const float al = (sum_e > 0.0f) ? es::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * al + 1.0f;
                    max_s = score;
                    a0 = a0 * al + es::simd<float, 128>(vh0);
                    a1 = a1 * al + es::simd<float, 128>(vh1);
                } else if (std::isnan(score) || std::isnan(max_s)) {
                    const float nan = std::numeric_limits<float>::quiet_NaN();
                    max_s = nan; sum_e = nan; a0 = nan; a1 = nan;
                } else if (score > -std::numeric_limits<float>::infinity()) {
                    const float bt = (score == max_s) ? 1.0f : es::exp(score - max_s);
                    sum_e += bt;
                    if (bt > 0.0f) {
                        a0 += es::simd<float, 128>(vh0) * bt;
                        a1 += es::simd<float, 128>(vh1) * bt;
                    }
                }
            }
            if (t + 4 < k1) es::barrier();
        }
        es::block_store<float, 128>(po, a0);
        es::block_store<float, 128>(po + 128, a1);
        part_ms[part_idx * 2] = max_s;
        part_ms[part_idx * 2 + 1] = sum_e;
    }
};
#endif // B70_XE_LPG

template <bool Q8_KV, int HD>
inline bool launch_gqa_splitk_hd(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads,
    float scale, int swa_window, float* split_scratch, size_t split_scratch_floats,
    ProfEmitFn emit = nullptr, bool esimd_hd256 = false) {
    if (!split_scratch || !Q || !out || M <= 0 || pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M ||
        swa_window < 0 || n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0 || !q.is_in_order())
        return false;
    // Active length and split count are nondecreasing. Reject a short first
    // row and validate both full tensor spans before submitting ANY chunk.
    const int first = swa_window ? std::min(pos0 + 1, swa_window) : pos0 + 1;
    const int last = swa_window ? std::min(pos0 + M, swa_window) : pos0 + M;
    const int max_splits = gqa_splitk_row_splits(last, n_heads, HD);
    if (first < 128 || max_splits <= 0) return false;
    const size_t row_floats = size_t(n_heads) * max_splits * (HD + 2);
    const size_t cap = std::min(kGqaSplitkRowCapFloats, split_scratch_floats);
    if (cap < row_floats) return false;
    const int chunk_m = std::min(M, static_cast<int>(cap / row_floats));
    if (gqa_splitk_scratch_conflicts(split_scratch, size_t(chunk_m) * row_floats, Q, out, M, n_heads, HD))
        return false;
    {
        const size_t used_bytes = size_t(chunk_m) * row_floats * sizeof(float);
        const int64_t end_pos = static_cast<int64_t>(pos0) + M;
        const int64_t start_pos = (swa_window > 0 && static_cast<int64_t>(pos0) + 1 > swa_window)
                                    ? static_cast<int64_t>(pos0) + 1 - swa_window : 0;
        const size_t kv_stride = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(HD);
        if (end_pos > 0 && start_pos >= 0 && end_pos > start_pos && kv_stride > 0) {
            const size_t s0 = static_cast<size_t>(start_pos);
            const size_t n_pos = static_cast<size_t>(end_pos - start_pos);
            if constexpr (!Q8_KV) {
                if (kv_stride > SIZE_MAX / sizeof(sycl::half) ||
                    s0 > SIZE_MAX / (kv_stride * sizeof(sycl::half)) ||
                    n_pos > SIZE_MAX / (kv_stride * sizeof(sycl::half))) return false;
                const size_t off_b = s0 * kv_stride * sizeof(sycl::half);
                const size_t len_b = n_pos * kv_stride * sizeof(sycl::half);
                if (gqa_splitk_ranges_overlap_or_wrap(split_scratch, used_bytes,
                        reinterpret_cast<const uint8_t*>(k_f16) + off_b, len_b) ||
                    gqa_splitk_ranges_overlap_or_wrap(split_scratch, used_bytes,
                        reinterpret_cast<const uint8_t*>(v_f16) + off_b, len_b)) return false;
            } else {
                const size_t sc_stride = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(HD / 32);
                if (s0 > SIZE_MAX / kv_stride || n_pos > SIZE_MAX / kv_stride ||
                    sc_stride > SIZE_MAX / sizeof(sycl::half) ||
                    s0 > SIZE_MAX / (sc_stride * sizeof(sycl::half)) ||
                    n_pos > SIZE_MAX / (sc_stride * sizeof(sycl::half))) return false;
                const size_t off_q = s0 * kv_stride, len_q = n_pos * kv_stride;
                const size_t off_s = s0 * sc_stride * sizeof(sycl::half), len_s = n_pos * sc_stride * sizeof(sycl::half);
                if (gqa_splitk_ranges_overlap_or_wrap(split_scratch, used_bytes,
                        reinterpret_cast<const uint8_t*>(k_q8) + off_q, len_q) ||
                    gqa_splitk_ranges_overlap_or_wrap(split_scratch, used_bytes,
                        reinterpret_cast<const uint8_t*>(v_q8) + off_q, len_q) ||
                    gqa_splitk_ranges_overlap_or_wrap(split_scratch, used_bytes,
                        reinterpret_cast<const uint8_t*>(k_sc) + off_s, len_s) ||
                    gqa_splitk_ranges_overlap_or_wrap(split_scratch, used_bytes,
                        reinterpret_cast<const uint8_t*>(v_sc) + off_s, len_s)) return false;
            }
        }
    }
    if (M > chunk_m) {
        for (int off = 0; off < M; ) {
            const int sub_m = std::min(chunk_m, M - off);
            const size_t offset = size_t(off) * n_heads * HD;
            if (!launch_gqa_splitk_hd<Q8_KV, HD>(
                    q, Q + offset, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out + offset,
                    sub_m, pos0 + off, n_heads, n_kv_heads, scale, swa_window, split_scratch, cap, emit, esimd_hd256))
                return false;
            off += sub_m;
        }
        return true;
    }
    const size_t heads = size_t(M) * n_heads;
    const int head_groups = (n_heads + kGqaSplitkNsg - 1) / kGqaSplitkNsg;
    const size_t part_o_floats = heads * static_cast<size_t>(max_splits) * HD;
    float* part_o = split_scratch;
    float* part_ms = split_scratch + part_o_floats;
    const int gqa_ratio = n_heads / n_kv_heads;

#ifndef B70_XE_LPG
    if constexpr (!Q8_KV && HD == 256) {
        if (esimd_hd256 && (n_heads % 4 == 0) && (gqa_ratio % 4 == 0) &&
            k_f16 != nullptr && v_f16 != nullptr &&
            ((reinterpret_cast<uintptr_t>(k_f16) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(v_f16) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(part_o) & 15u) == 0u)) {
            const sycl::event part_ev = q.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(max_splits), 4),
                GqaSplitKPartEsimd256SlmKernel{Q, k_f16, v_f16, part_o, part_ms,
                    M, pos0, n_heads, n_kv_heads, gqa_ratio, max_splits, swa_window, scale});
            if (emit) emit(part_ev);
            const sycl::event merge_ev = q.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(M) * head_groups * kGqaSplitkNsg * 16, kGqaSplitkNsg * 16),
                GqaSplitKMergeKernel<HD>{part_o, part_ms, out, n_heads, max_splits});
            if (emit) emit(merge_ev);
            return true;
        }
    }
#endif
    const sycl::event part_ev = q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * head_groups * max_splits * kGqaSplitkNsg * 16, kGqaSplitkNsg * 16),
        GqaSplitKPartKernel<Q8_KV, HD>{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
            part_o, part_ms, M, pos0, n_heads, n_kv_heads, gqa_ratio, max_splits, swa_window, scale});
    if (emit) emit(part_ev);
    const sycl::event merge_ev = q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * head_groups * kGqaSplitkNsg * 16, kGqaSplitkNsg * 16),
        GqaSplitKMergeKernel<HD>{part_o, part_ms, out, n_heads, max_splits});
    if (emit) emit(merge_ev);
    return true;
}

} // namespace detail

// enabled: the caller's B70_GQA_SPLITK switch (::b70::detail::gqa_splitk_enabled(), runtime/kernel_plan_config.hpp).
template <bool Q8_KV>
bool launch_gqa_splitk_if_applicable(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0, float* split_scratch = nullptr, size_t split_scratch_floats = 0,
    bool enabled = true, ProfEmitFn emit = nullptr, bool esimd_hd256 = false) {
    if (!enabled || !q.is_in_order() || Q == nullptr || out == nullptr ||
        M < 1 || M > 8 || pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M || pos0 + M < 128 ||
        n_heads < 1 || n_kv_heads < 1 || n_heads % n_kv_heads != 0 || swa_window < 0 ||
        !detail::gqa_splitk_supported_hd(head_dim)) return false;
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
            out, M, pos0, n_heads, n_kv_heads, scale, swa_window, split_scratch, split_scratch_floats, emit, esimd_hd256);
    if (head_dim == 256)
        return detail::launch_gqa_splitk_hd<Q8_KV, 256>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
            out, M, pos0, n_heads, n_kv_heads, scale, swa_window, split_scratch, split_scratch_floats, emit, esimd_hd256);
    return detail::launch_gqa_splitk_hd<Q8_KV, 512>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
        out, M, pos0, n_heads, n_kv_heads, scale, swa_window, split_scratch, split_scratch_floats, emit, esimd_hd256);
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
