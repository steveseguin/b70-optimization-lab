#pragma once
// Issue #214 / Wave-22P: reuse exact LFM3 RoPE angles across Q/K heads (and, for the table arm, across
// layers whose (head_dim, theta, rope_freqs) match bit-for-bit).
//
// Arm 0 (legacy, lfm3_detail::RopeKernel): one launch for Q and one for K per attention layer; every
//        (row, head, pair) work-item recomputes pow/cos/sin.
// Arm 1 (Lfm3RopeQkKernel): one launch per layer; work-item (row, pair) computes the angle, cos and sin
//        once in registers and rotates every Q head and every K head in place. 0 B scratch.
// Arm 2 (Lfm3RopeTableKernel + Lfm3RopeTableApplyKernel): chunk-local device FP32 cos/sin tables built
//        once per load-time group, then a fused Q+K apply per layer. Kept for measurement only.
//
// All arms use the same expression sequence (pow -> optional divide -> pos*freq -> cos/sin -> two
// unfused products and one add/sub per output), so outputs are bit-identical under the lab's
// -fp-model=precise -ffp-contract=off build. Inactive 1e30 divisor lanes return before touching data.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
#include "xe2_ops.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70 {

// Card-5 decision (Wave-22P): Arm 1 is the default; Arm 2 is measurement-only.
inline constexpr bool kLfm3RopeReuseDefault = true;
inline constexpr float kLfm3RopeInactive = 1.0e30f;
inline constexpr int kLfm3RopeTableMaxRows = 256;

inline bool lfm3_rope_reuse_env_enabled() noexcept {
    const char* value = std::getenv("B70_LFM3_ROPE_REUSE");
    if (!value || value[0] == '\0') return kLfm3RopeReuseDefault;
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 && std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "OFF") != 0;
}

// Load-time identity of one attention layer's RoPE angles. `freqs` is empty when the layer has no
// rope_freqs tensor; otherwise it holds the exact host bytes of the head_dim/2 factors.
struct Lfm3RopeLayerKey {
    int head_dim = 0;
    float theta = 0.0f;
    bool has_freqs = false;
    std::vector<float> freqs;
};

inline bool lfm3_rope_keys_match(const Lfm3RopeLayerKey& a, const Lfm3RopeLayerKey& b) noexcept {
    if (a.head_dim != b.head_dim || a.has_freqs != b.has_freqs) return false;
    if (std::memcmp(&a.theta, &b.theta, sizeof(float)) != 0) return false;
    if (!a.has_freqs) return true;
    if (a.freqs.size() != b.freqs.size()) return false;
    return a.freqs.empty() || std::memcmp(a.freqs.data(), b.freqs.data(), a.freqs.size() * sizeof(float)) == 0;
}

// Group ids for table sharing: layers share a group only when head_dim, theta bits, rope_freqs presence
// and rope_freqs bytes all match. Distinct per-layer rope_freqs always get distinct groups.
inline std::vector<int> lfm3_rope_table_groups(const std::vector<Lfm3RopeLayerKey>& keys,
                                               std::vector<int>* group_leaders = nullptr) {
    std::vector<int> group(keys.size(), -1);
    std::vector<int> leaders;
    for (size_t l = 0; l < keys.size(); ++l) {
        if (keys[l].head_dim <= 0 || keys[l].head_dim % 2 ||
            (keys[l].has_freqs && keys[l].freqs.size() != size_t(keys[l].head_dim / 2)))
            throw std::invalid_argument("invalid LFM3 RoPE layer key");
        for (size_t g = 0; g < leaders.size(); ++g) {
            if (lfm3_rope_keys_match(keys[size_t(leaders[g])], keys[l])) { group[l] = int(g); break; }
        }
        if (group[l] < 0) {
            group[l] = int(leaders.size());
            leaders.push_back(int(l));
        }
    }
    if (group_leaders) *group_leaders = leaders;
    return group;
}

inline size_t lfm3_rope_table_bytes(int M, int head_dim, int groups) noexcept {
    if (M <= 0 || head_dim <= 0 || (head_dim % 2) != 0 || groups <= 0) return 0;
    return size_t(M) * size_t(head_dim / 2) * 2u * sizeof(float) * size_t(groups);
}

#ifndef B70_SHARED_HOST_ONLY

namespace lfm3_rope_detail {
inline auto kernel_properties() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>
    };
}
} // namespace lfm3_rope_detail

// Arm 1: work-item (m, pair i); angle/cos/sin once, all Q heads then all K heads rotated in place.
struct Lfm3RopeQkKernel {
    float* buf_q;
    float* buf_k;
    int M, n_heads, kv_heads, head_dim, pos0;
    float theta;
    const float* rope_freqs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return lfm3_rope_detail::kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const int half = head_dim / 2;
        const size_t count = static_cast<size_t>(M) * half;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const int i = static_cast<int>(g % half);
        const int m = static_cast<int>(g / half);
        float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            if (rf == kLfm3RopeInactive) return;
            freq /= rf;
        }
        const float angle = static_cast<float>(pos0 + m) * freq;
        const float c = sycl::cos(angle);
        const float s = sycl::sin(angle);
        float* pq = buf_q + static_cast<size_t>(m) * n_heads * head_dim;
        for (int h = 0; h < n_heads; ++h) {
            float* p = pq + static_cast<size_t>(h) * head_dim;
            const float x0 = p[i];
            const float x1 = p[i + half];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x0 * s + x1 * c;
        }
        float* pk = buf_k + static_cast<size_t>(m) * kv_heads * head_dim;
        for (int h = 0; h < kv_heads; ++h) {
            float* p = pk + static_cast<size_t>(h) * head_dim;
            const float x0 = p[i];
            const float x1 = p[i + half];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x0 * s + x1 * c;
        }
    }
};

// Arm 1 register-resident form for fixed head counts: every head pair is loaded before any store, so the
// NQ+NK load chains overlap instead of serialising on possible Q/K aliasing. Same arithmetic per output.
template <int NQ, int NK>
struct Lfm3RopeQkRegKernel {
    float* buf_q;
    float* buf_k;
    int M, head_dim, pos0;
    float theta;
    const float* rope_freqs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return lfm3_rope_detail::kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const int half = head_dim / 2;
        const size_t count = static_cast<size_t>(M) * half;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const int i = static_cast<int>(g % half);
        const int m = static_cast<int>(g / half);
        float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            if (rf == kLfm3RopeInactive) return;
            freq /= rf;
        }
        float* pq = buf_q + static_cast<size_t>(m) * NQ * head_dim;
        float* pk = buf_k + static_cast<size_t>(m) * NK * head_dim;
        float q0[NQ], q1[NQ], k0[NK], k1[NK];
#pragma unroll
        for (int h = 0; h < NQ; ++h) {
            q0[h] = pq[static_cast<size_t>(h) * head_dim + i];
            q1[h] = pq[static_cast<size_t>(h) * head_dim + i + half];
        }
#pragma unroll
        for (int h = 0; h < NK; ++h) {
            k0[h] = pk[static_cast<size_t>(h) * head_dim + i];
            k1[h] = pk[static_cast<size_t>(h) * head_dim + i + half];
        }
        const float angle = static_cast<float>(pos0 + m) * freq;
        const float c = sycl::cos(angle);
        const float s = sycl::sin(angle);
#pragma unroll
        for (int h = 0; h < NQ; ++h) {
            pq[static_cast<size_t>(h) * head_dim + i] = q0[h] * c - q1[h] * s;
            pq[static_cast<size_t>(h) * head_dim + i + half] = q0[h] * s + q1[h] * c;
        }
#pragma unroll
        for (int h = 0; h < NK; ++h) {
            pk[static_cast<size_t>(h) * head_dim + i] = k0[h] * c - k1[h] * s;
            pk[static_cast<size_t>(h) * head_dim + i + half] = k0[h] * s + k1[h] * c;
        }
    }
};

// variant: 0 = auto (register form when the head counts have one), 1 = generic loop form.
inline void launch_lfm3_rope_qk(
    sycl::queue& q, float* buf_q, float* buf_k, int M, int n_heads, int kv_heads, int head_dim, int pos0,
    float theta, const float* rope_freqs, int variant = 0
) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 RoPE reuse requires an in-order SYCL queue");
    if (!buf_q || !buf_k || M <= 0 || n_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || head_dim % 2)
        throw std::invalid_argument("invalid LFM3 RoPE geometry");
    constexpr int WG = 64;
    const size_t count = static_cast<size_t>(M) * (head_dim / 2);
    const size_t glob = ((count + WG - 1) / WG) * WG;
    const sycl::nd_range<1> range(glob, WG);
    if (variant == 0 && n_heads == 16 && kv_heads == 4) {
        prof_emit(q.parallel_for(range, Lfm3RopeQkRegKernel<16, 4>{buf_q, buf_k, M, head_dim, pos0, theta,
                                                                   rope_freqs}));
    } else if (variant == 0 && n_heads == 32 && kv_heads == 8) {
        prof_emit(q.parallel_for(range, Lfm3RopeQkRegKernel<32, 8>{buf_q, buf_k, M, head_dim, pos0, theta,
                                                                   rope_freqs}));
    } else {
        prof_emit(q.parallel_for(range, Lfm3RopeQkKernel{buf_q, buf_k, M, n_heads, kv_heads, head_dim, pos0, theta,
                                                         rope_freqs}));
    }
}

// Arm 2a: dense FP32 cos/sin table, cs[(m * half + i) * 2 + {0,1}]. Inactive lanes are left unwritten;
// the apply kernel skips them via the same rope_freqs test.
struct Lfm3RopeTableKernel {
    float* cs;
    int M, head_dim, pos0;
    float theta;
    const float* rope_freqs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return lfm3_rope_detail::kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const int half = head_dim / 2;
        const size_t count = static_cast<size_t>(M) * half;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const int i = static_cast<int>(g % half);
        const int m = static_cast<int>(g / half);
        float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            if (rf == kLfm3RopeInactive) return;
            freq /= rf;
        }
        const float angle = static_cast<float>(pos0 + m) * freq;
        cs[2 * g] = sycl::cos(angle);
        cs[2 * g + 1] = sycl::sin(angle);
    }
};

// Arm 2b: fused Q+K apply from a group table.
struct Lfm3RopeTableApplyKernel {
    float* buf_q;
    float* buf_k;
    const float* cs;
    int M, n_heads, kv_heads, head_dim;
    const float* rope_freqs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return lfm3_rope_detail::kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const int half = head_dim / 2;
        const size_t count = static_cast<size_t>(M) * half;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const int i = static_cast<int>(g % half);
        const int m = static_cast<int>(g / half);
        if (rope_freqs && rope_freqs[i] == kLfm3RopeInactive) return;
        const float c = cs[2 * g];
        const float s = cs[2 * g + 1];
        float* pq = buf_q + static_cast<size_t>(m) * n_heads * head_dim;
        for (int h = 0; h < n_heads; ++h) {
            float* p = pq + static_cast<size_t>(h) * head_dim;
            const float x0 = p[i];
            const float x1 = p[i + half];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x0 * s + x1 * c;
        }
        float* pk = buf_k + static_cast<size_t>(m) * kv_heads * head_dim;
        for (int h = 0; h < kv_heads; ++h) {
            float* p = pk + static_cast<size_t>(h) * head_dim;
            const float x0 = p[i];
            const float x1 = p[i + half];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x0 * s + x1 * c;
        }
    }
};

inline void launch_lfm3_rope_table(
    sycl::queue& q, float* cs, int M, int head_dim, int pos0, float theta, const float* rope_freqs
) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 RoPE table requires an in-order SYCL queue");
    if (!cs || M <= 0 || M > kLfm3RopeTableMaxRows || head_dim <= 0 || head_dim % 2)
        throw std::invalid_argument("invalid LFM3 RoPE table geometry");
    constexpr int WG = 64;
    const size_t count = static_cast<size_t>(M) * (head_dim / 2);
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
                             Lfm3RopeTableKernel{cs, M, head_dim, pos0, theta, rope_freqs}));
}

inline void launch_lfm3_rope_table_apply(
    sycl::queue& q, float* buf_q, float* buf_k, const float* cs, int M, int n_heads, int kv_heads, int head_dim,
    const float* rope_freqs
) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 RoPE table requires an in-order SYCL queue");
    if (!buf_q || !buf_k || !cs || M <= 0 || M > kLfm3RopeTableMaxRows ||
        n_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || head_dim % 2)
        throw std::invalid_argument("invalid LFM3 RoPE table geometry");
    constexpr int WG = 64;
    const size_t count = static_cast<size_t>(M) * (head_dim / 2);
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
                             Lfm3RopeTableApplyKernel{buf_q, buf_k, cs, M, n_heads, kv_heads, head_dim, rope_freqs}));
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
