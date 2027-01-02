#pragma once
// kernels/attention/xe2_wide_splitk_gqa.hpp: split-K GQA attention for a wide batch (M slots, one query row each).
//
// Replaces launch_gqa_attn_wide_impl (linear K/V) and gemma4_ring::native::launch_gqa_attn_ring_auto<.., true> (circular K/V)
// where wide_splitk_plan() accepts the shape. Anything else returns false before a launch, and the caller runs the old kernel.
//
//   part     one work-group per (row, KV head, split), one sub-group per query head of that KV head. The group stages 16 keys of
//            K and V as FP16 in SLM once (32 KiB at HD = 512), so the G query heads share one global read. Each sub-group
//            rescales its running softmax at most once per tile, by the tile maximum.
//   combine  one work-group per (row, KV head): merges the splits' (max, sum) and partial outputs.
//
// Layouts are those of the kernels it replaces:
//   Q, out        [M, n_heads, head_dim]
//   K/V planes    [slot, rows_per_slot, n_kv_heads, head_dim]          rows_per_slot: slot_ctx, or the ring's cap
//   Q8_0 scales   [slot, rows_per_slot, n_kv_heads, head_dim / 32]
//   keys of row m [max(0, d_pos[m] + 1 - swa_window), d_pos[m] + 1), on a ring at row (position mod cap)
//
// NOT bit-identical to the old kernels: the reduction order differs, Q * scale * log2(e) and dequantized Q8_0 K/V are rounded to
// FP16, and exp is native::exp2. The split count depends on M and on the longest row, so the bits of a row depend on its batch.
//
// Include it from dense_graph.hpp and gemma4_graph.hpp only (other_models_tu), never from xe2_ops.hpp: 45 kernels. It reads no
// environment variable: the graphs parse ARC_WIDE_SPLITK (default 1; 0 restores the old kernels).
#ifndef B70_XE_LPG

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdio>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>

#define B70_HAS_WIDE_SPLITK_GQA 1
#endif

namespace b70::wide_splitk_gqa {

inline constexpr int kSubGroup = 16;
inline constexpr int kTileKeys = 16;
inline constexpr int kMaxRows = 64;
inline constexpr int kMaxSplits = 32;
inline constexpr int kMinKeysPerSplit = 64;
inline constexpr int kMinSeq = 64;

// The same mapping as gemma4_ring::native::ring_row (gemma4_swa_kv_ring.hpp), which writes the rows.
inline constexpr uint32_t ring_row(uint32_t pos, uint32_t cap) noexcept { return cap ? pos % cap : 0u; }

// Part work-groups to aim for: BMG-G31 (256 EUs), BMG-G21 (160 EUs), smaller.
inline constexpr int target_work_groups(uint32_t max_compute_units) noexcept {
    return max_compute_units >= 256 ? 128 : max_compute_units >= 160 ? 80 : 64;
}

struct WideSplitKPlan {
    bool ok = false;
    int gqa_ratio = 0;
    int n_splits = 0;
    size_t partial_floats = 0;
    size_t lse_floats = 0;
};

// Host only. pos_arr is the host copy of d_pos, so choosing the kernel needs no transfer.
inline constexpr WideSplitKPlan wide_splitk_plan(const int32_t* pos_arr, int M, int n_heads, int n_kv_heads, int head_dim,
                                                 int swa_window, bool ring, int rows_per_slot, int target_wgs) noexcept {
    WideSplitKPlan p;
    if (!pos_arr || M < 1 || M > kMaxRows || n_heads < 1 || n_kv_heads < 1 || n_heads % n_kv_heads != 0) return p;
    if (head_dim != 128 && head_dim != 256 && head_dim != 512) return p;
    const int G = n_heads / n_kv_heads;
    if (G != 2 && G != 4 && G != 8) return p;
    if (swa_window < 0 || rows_per_slot < 1 || target_wgs < 1) return p;
    if (ring && (swa_window == 0 || swa_window > rows_per_slot)) return p;   // the window must fit the ring

    int64_t end = 0;
    for (int m = 0; m < M; ++m) {
        if (pos_arr[m] < 0) return p;
        end = std::max(end, static_cast<int64_t>(pos_arr[m]) + 1);
    }
    if (!ring && end > rows_per_slot) return p;
    const int64_t window_len = swa_window > 0 ? std::min<int64_t>(end, swa_window) : end;   // keys of the longest row
    const int64_t max_seq = ring ? std::min<int64_t>(end, rows_per_slot) : window_len;
    if (max_seq < kMinSeq) return p;

    const int64_t base = static_cast<int64_t>(M) * n_kv_heads;
    const int64_t demand = (target_wgs + base - 1) / base;
    const int64_t by_keys = std::max<int64_t>(1, window_len / kMinKeysPerSplit);
    p.n_splits = static_cast<int>(std::min({static_cast<int64_t>(kMaxSplits), demand, by_keys}));
    p.gqa_ratio = G;
    const size_t parts = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(p.n_splits);
    p.partial_floats = parts * static_cast<size_t>(head_dim);
    p.lse_floats = parts * 2;
    p.ok = true;
    return p;
}

#ifdef B70_HAS_WIDE_SPLITK_GQA

using ProfEmitFn = sycl::event (*)(sycl::event);   // as in runtime/prof_hook.hpp; the graphs pass ::b70::prof_emit

// Scratch of one rank's in-order queue. All layers share it: the queue finishes one layer's combine before the next part runs.
struct WideSplitKWorkspace {
    WideSplitKWorkspace() = default;
    WideSplitKWorkspace(const WideSplitKWorkspace&) = delete;
    WideSplitKWorkspace& operator=(const WideSplitKWorkspace&) = delete;
    WideSplitKWorkspace(WideSplitKWorkspace&& o) noexcept { take(o); }
    WideSplitKWorkspace& operator=(WideSplitKWorkspace&& o) noexcept {
        if (this != &o) {
            release();
            take(o);
        }
        return *this;
    }
    ~WideSplitKWorkspace() { release(); }

    // False when the card has no room; the workspace is then still usable at its old sizes.
    [[nodiscard]] bool ensure(sycl::queue& q, size_t need_partial_floats, size_t need_lse_floats) {
        bind(q);
        return grow(d_partial, cap_partial_, need_partial_floats, kMinPartialFloats) &&
               grow(d_lse, cap_lse_, need_lse_floats, kMinLseFloats);
    }
    int target_wgs(sycl::queue& q) {
        bind(q);
        return target_wgs_;
    }
    void bind_vram_tracker(size_t* total_vram_bytes, size_t vram_limit) noexcept {
        tracked_vram_ = total_vram_bytes;
        vram_limit_ = vram_limit;
    }
    // Waits for the queue, then frees. The workspace can be used again, also with another queue. If the wait fails, a kernel
    // may still use the buffers: they are given up, not freed (and remain counted in tracked_vram_ if attached).
    void release() noexcept {
        bool idle = false;
        if (d_partial || d_lse) {
            try {
                q_->wait();
                idle = true;
            } catch (...) {
                std::fprintf(stderr, "[wide split-K] WARN: queue wait failed, %zu bytes of scratch not freed\n", capacity_bytes());
            }
            auto release_one = [&](float*& p, size_t& cap) noexcept {
                if (!p) return;
                bool freed = false;
                if (idle) {
                    try {
                        sycl::free(p, q_->get_context());
                        freed = true;
                    } catch (...) {}
                }
                if (freed && tracked_vram_) {
                    const size_t bytes = cap * sizeof(float);
                    *tracked_vram_ = *tracked_vram_ > bytes ? *tracked_vram_ - bytes : size_t{0};
                }
                p = nullptr;
                cap = 0;
            };
            release_one(d_partial, cap_partial_);
            release_one(d_lse, cap_lse_);
        }
        cap_partial_ = cap_lse_ = 0;
        target_wgs_ = 0;
        q_.reset();
    }
    size_t partial_capacity() const noexcept { return cap_partial_; }
    size_t lse_capacity() const noexcept { return cap_lse_; }
    size_t capacity_bytes() const noexcept { return (cap_partial_ + cap_lse_) * sizeof(float); }

    float* d_partial = nullptr;   // [M, n_heads, n_splits, head_dim]
    float* d_lse = nullptr;       // [M, n_heads, n_splits, 2]: log2 maximum, sum

private:
    static constexpr size_t kMinPartialFloats = size_t{256} * 1024;
    static constexpr size_t kMinLseFloats = size_t{4} * 1024;

    void bind(sycl::queue& q) {
        if (q_) {
            if (q != *q_) throw std::logic_error("WideSplitKWorkspace used with a different queue");
            return;
        }
        if (!q.is_in_order()) throw std::logic_error("WideSplitKWorkspace requires an in-order queue");
        target_wgs_ = target_work_groups(q.get_device().get_info<sycl::info::device::max_compute_units>());
        q_.emplace(q);
    }
    bool grow(float*& ptr, size_t& cap, size_t need, size_t least) {
        if (need <= cap) return true;
        const size_t want = std::max(need, least);
        if (want > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
        const size_t want_bytes = want * sizeof(float);
        if (tracked_vram_ && (want_bytes > vram_limit_ || *tracked_vram_ > vram_limit_ - want_bytes))
            return false;
        float* bigger = nullptr;
        try {
            bigger = sycl::malloc_device<float>(want, *q_);
        } catch (const sycl::exception&) {
        } catch (const std::bad_alloc&) {
        }
        if (!bigger) return false;
        if (tracked_vram_) *tracked_vram_ += want_bytes;
        if (ptr) {
            try {
                q_->wait_and_throw();   // queued kernels may still use the old buffer
            } catch (...) {
                bool freed = false;
                try {
                    sycl::free(bigger, q_->get_context());
                    freed = true;
                } catch (...) {}   // never used; keep the first error
                if (freed && tracked_vram_)
                    *tracked_vram_ = *tracked_vram_ > want_bytes ? *tracked_vram_ - want_bytes : size_t{0};
                throw;
            }
            float* const old_ptr = ptr;
            const size_t old_bytes = cap * sizeof(float);
            ptr = bigger;
            cap = want;
            bool old_freed = false;
            try {
                sycl::free(old_ptr, q_->get_context());
                old_freed = true;
            } catch (...) {}
            if (old_freed && tracked_vram_)
                *tracked_vram_ = *tracked_vram_ > old_bytes ? *tracked_vram_ - old_bytes : size_t{0};
            return true;
        }
        ptr = bigger;
        cap = want;
        return true;
    }
    void take(WideSplitKWorkspace& o) noexcept {
        q_ = std::move(o.q_);
        o.q_.reset();
        d_partial = std::exchange(o.d_partial, nullptr);
        d_lse = std::exchange(o.d_lse, nullptr);
        cap_partial_ = std::exchange(o.cap_partial_, 0);
        cap_lse_ = std::exchange(o.cap_lse_, 0);
        target_wgs_ = std::exchange(o.target_wgs_, 0);
        tracked_vram_ = std::exchange(o.tracked_vram_, nullptr);
        vram_limit_ = std::exchange(o.vram_limit_, 0);
    }

    std::optional<sycl::queue> q_;
    size_t cap_partial_ = 0;
    size_t cap_lse_ = 0;
    int target_wgs_ = 0;
    size_t* tracked_vram_ = nullptr;
    size_t vram_limit_ = 0;
};

namespace detail {

inline bool aligned_to(const void* p, uintptr_t n) noexcept { return reinterpret_cast<uintptr_t>(p) % n == 0; }

// p must be aligned to sizeof(vec<T, 8>); try_launch_wide_splitk_gqa() checks the planes.
template <typename T>
inline sycl::vec<T, 8> load8(const T* p) {
    return *reinterpret_cast<const sycl::vec<T, 8>*>(p);
}

// SIMD16 comes from the property. [[sycl::reqd_sub_group_size]] next to any kernel property warns (-Wignored-attributes).
inline auto kernel_properties() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                       sycl::ext::oneapi::experimental::sub_group_size<kSubGroup>};
}

struct Args {
    const float* q;
    const sycl::half *k_f16, *v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    float* part_o;
    float* part_ms;
    const int32_t* d_slot;
    const int32_t* d_pos;
    int M;
    int n_heads;
    int n_kv_heads;
    int n_splits;
    int rows_per_slot;
    int swa_window;
    float q_scale_log2e;
};

} // namespace detail

template <int HD, int G, bool Q8_KV, bool RING>
struct WideSplitKPartKernel {
    static constexpr int SG = kSubGroup;
    static constexpr int T_KV = kTileKeys;
    static constexpr int NPL = HD / SG;
    static constexpr int HD_BLOCKS = HD / 32;
    static_assert(HD == 128 || HD == 256 || HD == 512);
    static_assert(G == 2 || G == 4 || G == 8);
    static_assert(2 * T_KV * HD * sizeof(sycl::half) <= 32 * 1024);

    detail::Args a;
    sycl::local_accessor<sycl::half, 1> kv_slm;   // K tile, then V tile: 2 * T_KV * HD
    sycl::local_accessor<float, 1> score_slm;     // G * T_KV

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return detail::kernel_properties(); }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int wg = static_cast<int>(it.get_group(0));
        const int sp = wg % a.n_splits;
        const int tmp = wg / a.n_splits;
        const int kvh = tmp % a.n_kv_heads;
        const int m = tmp / a.n_kv_heads;
        const int qh = kvh * G + sg_id;
        const size_t head_idx = static_cast<size_t>(m) * a.n_heads + qh;
        const size_t part_idx = head_idx * a.n_splits + sp;
        float* po = a.part_o + part_idx * HD;

        const int64_t seq_len = static_cast<int64_t>(a.d_pos[m]) + 1;
        const int64_t first_t = (a.swa_window > 0 && seq_len > a.swa_window) ? seq_len - a.swa_window : 0;
        const int64_t row_len = seq_len - first_t;
        const int64_t quot = row_len / a.n_splits;
        const int64_t rem = row_len % a.n_splits;
        const int64_t k0 = first_t + sp * quot + ((sp < rem) ? sp : rem);
        const int64_t k1 = k0 + quot + ((sp < rem) ? 1 : 0);

        if (k0 >= k1) {   // a row with fewer keys than splits
            #pragma unroll
            for (int j = 0; j < NPL; ++j) po[lane + j * SG] = 0.0f;
            if (lane == 0) {
                a.part_ms[part_idx * 2] = -std::numeric_limits<float>::infinity();
                a.part_ms[part_idx * 2 + 1] = 0.0f;
            }
            return;
        }

        // Q as FP16 keeps q_reg and acc in 12 / 24 / 48 registers at HD = 128 / 256 / 512. Scores are in log2 units.
        sycl::half q_reg[NPL];
        float acc[NPL];
        const float* qp = a.q + head_idx * HD;
        #pragma unroll
        for (int j = 0; j < NPL; ++j) {
            q_reg[j] = sycl::half(qp[lane + j * SG] * a.q_scale_log2e);
            acc[j] = 0.0f;
        }

        float max_s = -std::numeric_limits<float>::infinity();
        float sum_e = 0.0f;
        const int kv_dim = a.n_kv_heads * HD;
        const int kv_blocks = a.n_kv_heads * HD_BLOCKS;
        const int slot = a.d_slot[m];
        sycl::half* ks = &kv_slm[0];
        sycl::half* vs = &kv_slm[T_KV * HD];
        float* scores = &score_slm[sg_id * T_KV];

        for (int64_t tile = k0; tile < k1; tile += T_KV) {
            const int valid = static_cast<int>((k1 - tile < T_KV) ? k1 - tile : T_KV);

            // One work item stages one 32-element block of K and of V, so it reads each Q8_0 scale once.
            for (int block = lid; block < valid * HD_BLOCKS; block += G * SG) {
                const int r = block / HD_BLOCKS;
                const int d = (block - r * HD_BLOCKS) * 32;
                const int64_t t = tile + r;
                const size_t row = RING ? ring_row(static_cast<uint32_t>(t), static_cast<uint32_t>(a.rows_per_slot))
                                        : static_cast<size_t>(t);
                const size_t tg = static_cast<size_t>(slot) * a.rows_per_slot + row;
                const size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * HD;
                const int slm_off = r * HD + d;
                if constexpr (Q8_KV) {
                    const size_t sc_off = tg * kv_blocks + static_cast<size_t>(kvh) * HD_BLOCKS + d / 32;
                    const float k_scale = static_cast<float>(a.k_sc[sc_off]);
                    const float v_scale = static_cast<float>(a.v_sc[sc_off]);
                    #pragma unroll
                    for (int u = 0; u < 32; u += 8) {
                        const auto k8 = detail::load8(a.k_q8 + kv_off + d + u);
                        const auto v8 = detail::load8(a.v_q8 + kv_off + d + u);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            ks[slm_off + u + e] = sycl::half(k_scale * static_cast<float>(k8[e]));
                            vs[slm_off + u + e] = sycl::half(v_scale * static_cast<float>(v8[e]));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 32; u += 8) {
                        const auto k8 = detail::load8(a.k_f16 + kv_off + d + u);
                        const auto v8 = detail::load8(a.v_f16 + kv_off + d + u);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            ks[slm_off + u + e] = k8[e];
                            vs[slm_off + u + e] = v8[e];
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group());

            float m_tile = -std::numeric_limits<float>::infinity();
            for (int r = 0; r < valid; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < NPL; ++j)
                    dot += static_cast<float>(q_reg[j]) * static_cast<float>(ks[r * HD + lane + j * SG]);
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (lane == 0) scores[r] = score;
                m_tile = (score > m_tile) ? score : m_tile;
            }
            sycl::group_barrier(it.get_group());   // lane 0 wrote the scores, every lane reads them

            const float m_new = (m_tile > max_s) ? m_tile : max_s;
            const float alpha = (sum_e > 0.0f) ? ((max_s == m_new) ? 1.0f : sycl::native::exp2(max_s - m_new)) : 0.0f;
            sum_e *= alpha;
            #pragma unroll
            for (int j = 0; j < NPL; ++j) acc[j] *= alpha;

            float tile_sum = 0.0f;
            for (int r = 0; r < valid; ++r) {
                const float score = scores[r];
                const float beta = (score == m_new) ? 1.0f : sycl::native::exp2(score - m_new);
                tile_sum += beta;
                #pragma unroll
                for (int j = 0; j < NPL; ++j) acc[j] += beta * static_cast<float>(vs[r * HD + lane + j * SG]);
            }
            sum_e += tile_sum;
            max_s = m_new;
            sycl::group_barrier(it.get_group());   // the next tile overwrites V
        }

        #pragma unroll
        for (int j = 0; j < NPL; ++j) po[lane + j * SG] = acc[j];
        if (lane == 0) {
            a.part_ms[part_idx * 2] = max_s;
            a.part_ms[part_idx * 2 + 1] = sum_e;
        }
    }
};

template <int HD, int G>
struct WideSplitKCombineKernel {
    static constexpr int SG = kSubGroup;
    static constexpr int NPL = HD / SG;
    detail::Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return detail::kernel_properties(); }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wg = static_cast<int>(it.get_group(0));
        const int kvh = wg % a.n_kv_heads;
        const int m = wg / a.n_kv_heads;
        const size_t head_idx = static_cast<size_t>(m) * a.n_heads + kvh * G + sg_id;
        const float* ms = a.part_ms + head_idx * a.n_splits * 2;
        const float* parts = a.part_o + head_idx * a.n_splits * HD;

        float g_max = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < a.n_splits; ++s)
            if (ms[s * 2 + 1] > 0.0f && ms[s * 2] > g_max) g_max = ms[s * 2];

        float g_sum = 0.0f;
        float acc[NPL];
        #pragma unroll
        for (int j = 0; j < NPL; ++j) acc[j] = 0.0f;
        for (int s = 0; s < a.n_splits; ++s) {
            const float se = ms[s * 2 + 1];
            if (!(se > 0.0f)) {
                g_sum += se;   // 0 for an empty split. A NaN split must not vanish from the result.
                continue;
            }
            const float sm = ms[s * 2];
            const float w = (sm == g_max) ? 1.0f : sycl::native::exp2(sm - g_max);
            g_sum += se * w;
            #pragma unroll
            for (int j = 0; j < NPL; ++j) acc[j] += parts[static_cast<size_t>(s) * HD + lane + j * SG] * w;
        }
        // NaN stays NaN here, and makes the whole output row NaN as in the old kernels.
        const float inv_sum = (g_sum > 0.0f) ? 1.0f / g_sum : g_sum;
        float* op = a.out + head_idx * HD;
        #pragma unroll
        for (int j = 0; j < NPL; ++j) op[lane + j * SG] = acc[j] * inv_sum;
    }
};

namespace detail {

template <int HD, int G, bool Q8_KV, bool RING>
inline void submit(sycl::queue& q, const Args& a, ProfEmitFn emit) {
    constexpr size_t wg = static_cast<size_t>(G) * kSubGroup;
    const size_t heads = static_cast<size_t>(a.M) * static_cast<size_t>(a.n_kv_heads);
    const sycl::event part = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv(static_cast<size_t>(2) * kTileKeys * HD, h);
        sycl::local_accessor<float, 1> scores(static_cast<size_t>(G) * kTileKeys, h);
        h.parallel_for(sycl::nd_range<1>(heads * static_cast<size_t>(a.n_splits) * wg, wg),
                       WideSplitKPartKernel<HD, G, Q8_KV, RING>{a, kv, scores});
    });
    if (emit) emit(part);
    const sycl::event combine = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(heads * wg, wg), WideSplitKCombineKernel<HD, G>{a});
    });
    if (emit) emit(combine);
}

template <int HD, bool Q8_KV, bool RING>
inline void submit_ratio(sycl::queue& q, const Args& a, int gqa_ratio, ProfEmitFn emit) {
    if (gqa_ratio == 2) submit<HD, 2, Q8_KV, RING>(q, a, emit);
    else if (gqa_ratio == 4) submit<HD, 4, Q8_KV, RING>(q, a, emit);
    else submit<HD, 8, Q8_KV, RING>(q, a, emit);
}

template <bool Q8_KV, bool RING>
inline void submit_head_dim(sycl::queue& q, const Args& a, int head_dim, int gqa_ratio, ProfEmitFn emit) {
    if (head_dim == 128) submit_ratio<128, Q8_KV, RING>(q, a, gqa_ratio, emit);
    else if (head_dim == 256) submit_ratio<256, Q8_KV, RING>(q, a, gqa_ratio, emit);
    else submit_ratio<512, Q8_KV, RING>(q, a, gqa_ratio, emit);
}

} // namespace detail

// True: the attention of all M rows is queued. False: nothing was launched, run the old kernel.
// pos_arr is the host copy of d_pos. rows_per_slot is slot_ctx for linear K/V and the ring's cap for circular K/V.
template <bool Q8_KV>
[[nodiscard]] inline bool try_launch_wide_splitk_gqa(
    sycl::queue& q, WideSplitKWorkspace& ws, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc, float* out, int M,
    const int32_t* d_slot, const int32_t* d_pos, const int32_t* pos_arr, bool ring, int rows_per_slot, int n_heads,
    int n_kv_heads, int head_dim, float scale, int swa_window, ProfEmitFn emit = nullptr) {
    if (!q.is_in_order() || !Q || !out || !d_slot || !d_pos) return false;
    if (Q8_KV ? !(k_q8 && k_sc && v_q8 && v_sc) : !(k_f16 && v_f16)) return false;
    // Rows and heads start at multiples of head_dim elements, so the planes alone decide the alignment of every load8().
    if (Q8_KV ? !(detail::aligned_to(k_q8, 8) && detail::aligned_to(v_q8, 8))
              : !(detail::aligned_to(k_f16, 16) && detail::aligned_to(v_f16, 16))) return false;
    const WideSplitKPlan p = wide_splitk_plan(pos_arr, M, n_heads, n_kv_heads, head_dim, swa_window, ring, rows_per_slot,
                                              ws.target_wgs(q));
    if (!p.ok || !ws.ensure(q, p.partial_floats, p.lse_floats)) return false;
    constexpr float kLog2e = 1.44269504088896340736f;
    const detail::Args a{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, ws.d_partial, ws.d_lse, d_slot, d_pos,
                         M, n_heads, n_kv_heads, p.n_splits, rows_per_slot, swa_window, scale * kLog2e};
    if (ring) detail::submit_head_dim<Q8_KV, true>(q, a, head_dim, p.gqa_ratio, emit);
    else detail::submit_head_dim<Q8_KV, false>(q, a, head_dim, p.gqa_ratio, emit);
    return true;
}

#endif // B70_HAS_WIDE_SPLITK_GQA

} // namespace b70::wide_splitk_gqa

#endif // B70_XE_LPG
