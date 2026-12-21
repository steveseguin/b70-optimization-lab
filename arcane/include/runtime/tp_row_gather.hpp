#pragma once
// Exact FP32 column all-gather for row-sharded projections. Preserve every
// column in the same order as the original matrix to avoid split-K sums.
// Wave-24Q: uncapped GPU mailbox synchronization, 4-row pipelined uint4 PCIe
// peer reads, and opt-in BF16 activation wire (Speed mode by default; never
// Lossless and never raw-bit MergeTopK gathers).
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

struct TpColumnPlan {
    std::array<int, 4> width{}, offset{};
    int ranks = 0, total = 0, peak = 0;
    bool all_widths_mod8 = true;

    explicit TpColumnPlan(int tp, std::array<int, 4> widths) : width(widths), ranks(tp) {
        if (tp != 2 && tp != 4) throw std::invalid_argument("FP32 gather needs 2 or 4 ranks");
        for (int i = 0; i < tp; ++i) {
            const int w = width[i];
            if (w <= 0 || w % 4 || w > std::numeric_limits<int>::max() - total)
                throw std::invalid_argument("FP32 gather needs positive float4-aligned widths");
            offset[i] = total;
            total += w;
            peak = std::max(peak, w);
            all_widths_mod8 &= (w % 8 == 0);
        }
    }

    static constexpr size_t bf16_offset_floats(size_t cap) noexcept {
        return (cap + 3u) & ~size_t(3u);
    }

    static constexpr size_t phase_floats(size_t cap) noexcept {
        return bf16_offset_floats(cap) + (((cap + 1u) / 2u + 3u) & ~size_t(3u));
    }

    void copy_host(float* dst, const float* src, int r, int rows) const {
        for (int m = 0; m < rows; ++m)
            std::memcpy(dst + size_t(m) * total + offset[r], src + size_t(m) * width[r], width[r] * sizeof(float));
    }
};

// Returns: 0 = always FP32 wire, 1 = Speed mode only (default), 2 = Balanced + Speed (never Lossless).
inline int parse_muse_tp_bf16_mode(const char* s) {
    std::string v(s ? s : "");
    for (char& c : v) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (v.empty() || v == "auto" || v == "speed" || v == "1" || v == "true" || v == "on" || v == "yes")
        return 1;
    if (v == "0" || v == "false" || v == "off" || v == "no")
        return 0;
    if (v == "all" || v == "balanced")
        return 2;
    throw std::invalid_argument(
        "Muse: B70_MUSE_TP_BF16 must be auto/speed, 1/0, all/balanced, true/false, on/off or yes/no");
}

inline bool muse_tp_bf16_active(int quality_mode, int policy) noexcept {
    return quality_mode != 0 && (policy == 2 || (policy == 1 && quality_mode == 2));
}

inline bool parse_muse_tp_megatron_mode(const char* s) {
    std::string v(s ? s : "");
    for (char& c : v) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (v.empty() || v == "auto" || v == "1" || v == "true" || v == "on" || v == "yes")
        return true;
    if (v == "0" || v == "false" || v == "off" || v == "no")
        return false;
    throw std::invalid_argument(
        "Muse: B70_MUSE_TP_MEGATRON must be auto, 1/0, true/false, on/off or yes/no");
}

} // namespace b70

#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "tp_allreduce.hpp"

namespace b70 {

// The command must own all four pointer values. The array supplied to the
// custom collective is temporary host storage.
template<int TP>
struct TpGatherColumns {
    const float* in[4];
    float* out;
    TpColumnPlan plan;
    int rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    // A dynamic index into all three arrays places an 88-byte private
    // copy per lane in memory on Xe2 at TP4. Keep the rank constant at
    // each load, including on the uneven four-way feed-forward split.
    // Use sycl::uint4 to preserve raw bits (including NaNs and -0.0f).
    template<int R>
    void copy_column(size_t m0, size_t m_step, size_t rows_u, int i) const {
        const size_t src_stride = size_t(plan.width[R]) / 4u;
        const size_t dst_stride = size_t(plan.total) / 4u;
        const size_t src_col = size_t(i - plan.offset[R]) / 4u;
        const size_t dst_col = size_t(i) / 4u;
        const auto* src4 = reinterpret_cast<const sycl::uint4*>(in[R]) + src_col;
        auto* dst4 = reinterpret_cast<sycl::uint4*>(out) + dst_col;
        size_t m = m0;
        while (m + 3u * m_step < rows_u) {
            const sycl::uint4 v0 = src4[(m + 0u * m_step) * src_stride];
            const sycl::uint4 v1 = src4[(m + 1u * m_step) * src_stride];
            const sycl::uint4 v2 = src4[(m + 2u * m_step) * src_stride];
            const sycl::uint4 v3 = src4[(m + 3u * m_step) * src_stride];
            dst4[(m + 0u * m_step) * dst_stride] = v0;
            dst4[(m + 1u * m_step) * dst_stride] = v1;
            dst4[(m + 2u * m_step) * dst_stride] = v2;
            dst4[(m + 3u * m_step) * dst_stride] = v3;
            m += 4u * m_step;
        }
        for (; m < rows_u; m += m_step) {
            dst4[m * dst_stride] = src4[m * src_stride];
        }
    }
    void operator()(sycl::nd_item<2> it) const {
        const size_t start = it.get_global_id(1) * 4u;
        if (start >= size_t(plan.total)) return;
        const int i = int(start);
        const size_t m0 = it.get_global_id(0);
        const size_t m_step = it.get_global_range(0);
        const size_t rows_u = size_t(rows);
        if constexpr (TP == 4) {
            if (i >= plan.offset[2]) {
                if (i < plan.offset[3]) return copy_column<2>(m0, m_step, rows_u, i);
                return copy_column<3>(m0, m_step, rows_u, i);
            }
        }
        if (i < plan.offset[1]) return copy_column<0>(m0, m_step, rows_u, i);
        copy_column<1>(m0, m_step, rows_u, i);
    }
};

// 4-row pipelined BF16x8 peer-read gather (16 B read -> 32 B unpacked FP32 write).
// Callers must guarantee plan.all_widths_mod8 and 16-byte alignment on in[]/out.
template<int TP>
struct TpGatherColumnsBf16 {
    const uint16_t* in[4];
    float* out;
    TpColumnPlan plan;
    int rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    static void unpack_bf16x8_to_f32bits(sycl::uint4 packed, sycl::uint4& out_lo, sycl::uint4& out_hi) noexcept {
        out_lo = sycl::uint4((packed.x() & 0xFFFFu) << 16, packed.x() & 0xFFFF0000u,
                             (packed.y() & 0xFFFFu) << 16, packed.y() & 0xFFFF0000u);
        out_hi = sycl::uint4((packed.z() & 0xFFFFu) << 16, packed.z() & 0xFFFF0000u,
                             (packed.w() & 0xFFFFu) << 16, packed.w() & 0xFFFF0000u);
    }
    template<int R>
    void copy_column_bf16(size_t m0, size_t m_step, size_t rows_u, int i) const {
        const size_t src_stride = size_t(plan.width[R]) / 8u;
        const size_t dst_stride = size_t(plan.total) / 4u;
        const size_t src_col = size_t(i - plan.offset[R]) / 8u;
        const size_t dst_col = size_t(i) / 4u;
        const auto* src8 = reinterpret_cast<const sycl::uint4*>(in[R]) + src_col;
        auto* dst4 = reinterpret_cast<sycl::uint4*>(out) + dst_col;
        size_t m = m0;
        while (m + 3u * m_step < rows_u) {
            const sycl::uint4 p0 = src8[(m + 0u * m_step) * src_stride];
            const sycl::uint4 p1 = src8[(m + 1u * m_step) * src_stride];
            const sycl::uint4 p2 = src8[(m + 2u * m_step) * src_stride];
            const sycl::uint4 p3 = src8[(m + 3u * m_step) * src_stride];
            sycl::uint4 lo, hi;
            unpack_bf16x8_to_f32bits(p0, lo, hi);
            dst4[(m + 0u * m_step) * dst_stride + 0u] = lo;
            dst4[(m + 0u * m_step) * dst_stride + 1u] = hi;
            unpack_bf16x8_to_f32bits(p1, lo, hi);
            dst4[(m + 1u * m_step) * dst_stride + 0u] = lo;
            dst4[(m + 1u * m_step) * dst_stride + 1u] = hi;
            unpack_bf16x8_to_f32bits(p2, lo, hi);
            dst4[(m + 2u * m_step) * dst_stride + 0u] = lo;
            dst4[(m + 2u * m_step) * dst_stride + 1u] = hi;
            unpack_bf16x8_to_f32bits(p3, lo, hi);
            dst4[(m + 3u * m_step) * dst_stride + 0u] = lo;
            dst4[(m + 3u * m_step) * dst_stride + 1u] = hi;
            m += 4u * m_step;
        }
        for (; m < rows_u; m += m_step) {
            sycl::uint4 lo, hi;
            unpack_bf16x8_to_f32bits(src8[m * src_stride], lo, hi);
            dst4[m * dst_stride + 0u] = lo;
            dst4[m * dst_stride + 1u] = hi;
        }
    }
    void operator()(sycl::nd_item<2> it) const {
        const size_t start = it.get_global_id(1) * 8u;
        if (start >= size_t(plan.total)) return;
        const int i = int(start);
        const size_t m0 = it.get_global_id(0);
        const size_t m_step = it.get_global_range(0);
        const size_t rows_u = size_t(rows);
        if constexpr (TP == 4) {
            if (i >= plan.offset[2]) {
                if (i < plan.offset[3]) return copy_column_bf16<2>(m0, m_step, rows_u, i);
                return copy_column_bf16<3>(m0, m_step, rows_u, i);
            }
        }
        if (i < plan.offset[1]) return copy_column_bf16<0>(m0, m_step, rows_u, i);
        copy_column_bf16<1>(m0, m_step, rows_u, i);
    }
};

// A rank writes the current IPC phase, then all ranks consume that phase and
// move on to the other one. No rank can overwrite a peer's outstanding reads.
// On a host-only link the two barriers bound the lifetime of the assembled rows.
class TpRowGather {
    std::array<TpP2pDoubleBuffer, TP_MAX_RANKS> buffers_{};
    std::vector<float> rows_;
    TPAllReduce transport_;
    // Split warmup counters by [op: 0=f32_gather, 1=bf16_gather, 2=f32_reduce, 3=bf16_reduce]
    // [verify_mode_on][size_bkt][rank] so a prefill or different size/verify/op tier cannot skip
    // the host rendezvous needed for lazy zeModuleCreate without tripping the mailbox watchdog.
    std::array<std::array<std::array<std::array<uint32_t, TP_MAX_RANKS>, 4>, 2>, 4> extra_warm_{};
    size_t capacity_ = 0;
    size_t bf16_off_ = 0;
    size_t phase_floats_ = 0;
    int max_rows_ = 0, max_shard_ = 0, max_full_ = 0;
    bool uncapped_mailbox_ = env_flag("B70_MUSE_TP_UNCAPPED_MAILBOX", true);
    bool needs_reset_ = false;

    template<int TP>
    static sycl::event enqueue(sycl::queue& q, const float* const* src, float* dst,
                               const TpColumnPlan& plan, int rows) {
        TpGatherColumns<TP> kernel{{}, dst, plan, rows};
        for (int r = 0; r < TP; ++r) kernel.in[r] = src[r];
        constexpr size_t group = 64;
        const size_t span = ((size_t(plan.total) / 4u + group - 1u) / group) * group;
        const size_t row_threads = std::min<size_t>(size_t(rows), 64u);
        return q.parallel_for(sycl::nd_range<2>({row_threads, span}, {1, group}), kernel);
    }

    template<int TP>
    static sycl::event enqueue_bf16(sycl::queue& q, const uint16_t* const* src, float* dst,
                                    const TpColumnPlan& plan, int rows) {
        TpGatherColumnsBf16<TP> kernel{{}, dst, plan, rows};
        for (int r = 0; r < TP; ++r) kernel.in[r] = src[r];
        constexpr size_t group = 64;
        const size_t span8 = ((size_t(plan.total) / 8u + group - 1u) / group) * group;
        const size_t row_threads = std::min<size_t>(size_t(rows), 64u);
        return q.parallel_for(sycl::nd_range<2>({row_threads, span8}, {1, group}), kernel);
    }

    bool gpu_mailbox_ready(size_t count, const sycl::queue& q) const {
        if (uncapped_mailbox_) {
            return transport_.p2p_gpu_barrier_enabled && transport_.p2p_gpu_ready &&
                   !transport_.diag_on && q.is_in_order();
        }
        return transport_.p2p_gpu_barrier_would_run(count, q);
    }

public:
    // True when P2P GPU mailbox is active (turns false on fallback/timeout/diag).
    bool gpu_mailbox_available() const noexcept {
        return transport_.has_p2p() && transport_.p2p_gpu_barrier_enabled &&
               transport_.p2p_gpu_ready && !transport_.diag_on;
    }
    // All DeviceContexts must outlive the transport, including on a failed load.
    void init(std::vector<DeviceContext>& devs, int max_rows, int max_shard, int max_full) {
        const int tp = int(devs.size());
        if ((tp != 2 && tp != 4) || max_rows <= 0 || max_shard < 4 || max_shard % 4 || max_full < max_shard)
            throw std::invalid_argument("Invalid FP32 gather capacities");
        capacity_ = size_t(max_rows) * max_shard;
        bf16_off_ = TpColumnPlan::bf16_offset_floats(capacity_);
        phase_floats_ = TpColumnPlan::phase_floats(capacity_);
        max_rows_ = max_rows;
        max_shard_ = max_shard;
        max_full_ = max_full;
        extra_warm_ = {};
        // tp_allreduce.hpp sizes both GPU and host fallback buffers from this count;
        // kept as phase_floats_ to preserve 1-TU isolation without editing tp_allreduce.hpp.
        transport_.init(tp, phase_floats_);
        std::array<float*, TP_MAX_RANKS> ptrs{};
        const bool requested = tp_p2p_env_enabled();
        for (int r = 0; r < tp; ++r) {
            if (!devs[r].q.is_in_order()) throw std::runtime_error("FP32 gather requires in-order queues");
            ptrs[r] = devs[r].alloc_dev<float>(2 * phase_floats_);
            buffers_[r].bind(ptrs[r], phase_floats_);
        }
        std::string why;
        if (requested && transport_.init_p2p(devs, ptrs, phase_floats_, &why, false)) {
            const bool gpu_bar = gpu_mailbox_ready(capacity_, devs[0].q);
            std::fprintf(stderr, "[TP] FP32 gather ranks=%d via P2P (%s%s)\n", tp,
                         gpu_bar ? "GPU mailbox" : "host barrier",
                         (gpu_bar && uncapped_mailbox_) ? ", uncapped" : "");
        } else {
            rows_.resize(size_t(max_rows) * max_full);
            std::fprintf(stderr, "[TP] FP32 gather ranks=%d via host (%s)\n", tp,
                         requested ? why.c_str() : "B70_TP_P2P=0");
        }
    }

    bool p2p() const noexcept { return transport_.has_p2p(); }
    float* partial(int r) const noexcept { return buffers_[r].cur(); }

    void gather(int r, sycl::queue& q, const TpColumnPlan& plan, float* dst, int rows, bool allow_bf16 = false) {
        auto& t = transport_;
        const size_t count = size_t(rows) * plan.peak;
        if (plan.ranks != t.tp || rows <= 0 || rows > max_rows_ || plan.total > max_full_ ||
            plan.peak > max_shard_ || count > capacity_ || r < 0 || r >= plan.ranks ||
            !dst || reinterpret_cast<uintptr_t>(dst) % alignof(sycl::uint4))
            throw std::invalid_argument("FP32 gather outside its plan");
        if (t.has_p2p()) {
            if (gpu_mailbox_ready(count, q)) {
                const uint32_t ph = buffers_[r].phase & 1u;
                const bool use_bf16 = allow_bf16 && plan.all_widths_mod8;
                const size_t v_bkt = ::b70::verify_mode_on() ? 1u : 0u;
                const size_t s_bkt = count <= 8192u ? 0u
                                   : (count <= 32768u ? 1u
                                   : (count <= TPAllReduce::p2p_gpu_max_elems ? 2u : 3u));
                uint32_t& warm = (use_bf16 || s_bkt == 3u)
                    ? extra_warm_[use_bf16 ? 1u : 0u][v_bkt][s_bkt][r]
                    : t.p2p_gpu_warm_cnt[v_bkt ? 3u : s_bkt][r];
                if (warm < TPAllReduce::kP2pGpuWarmCollectives) {
                    q.wait_and_throw();
                    t.barrier.arrive("FP32 gather aborted during GPU barrier warmup");
                    ++warm;
                }
                if (t.p2p_gpu_seq[r] == UINT32_MAX) t.p2p_gpu_seq[r] = 0;
                const uint32_t seq = ++t.p2p_gpu_seq[r];
                t.p2p_gpu_pending[r] = true;
                const TpP2pGpuBarrier mailbox{t.p2p_inbox[r], t.p2p_inbox[r][r], r, t.tp, seq};
                if (use_bf16) {
                    const size_t own_count = size_t(rows) * size_t(plan.width[r]);
                    uint16_t* own_bf16 = reinterpret_cast<uint16_t*>(t.p2p_own[r][ph] + bf16_off_);
                    const size_t groups = std::clamp((own_count + 1023u) / 1024u, size_t{1}, size_t{32});
                    q.parallel_for(sycl::nd_range<1>(groups * TP_P2P_REDUCE_WG, TP_P2P_REDUCE_WG),
                                   TpP2pPackBf16GpuBarrier{mailbox, t.p2p_src[r][r][ph], own_bf16, own_count});
                    const uint16_t* peers[TP_MAX_RANKS]{};
                    for (int k = 0; k < t.tp; ++k)
                        peers[k] = reinterpret_cast<const uint16_t*>(t.p2p_src[r][k][ph] + bf16_off_);
                    if (plan.ranks == 2) enqueue_bf16<2>(q, peers, dst, plan, rows);
                    else enqueue_bf16<4>(q, peers, dst, plan, rows);
                } else {
                    q.single_task(mailbox);
                    const float* srcs[TP_MAX_RANKS]{};
                    for (int k = 0; k < t.tp; ++k) srcs[k] = t.p2p_src[r][k][ph];
                    if (plan.ranks == 2) enqueue<2>(q, srcs, dst, plan, rows);
                    else enqueue<4>(q, srcs, dst, plan, rows);
                }
                buffers_[r].flip();
                // No rank may wait on a not-yet-published peer inside a shared allocator.
                t.barrier.arrive("FP32 gather aborted during mailbox submission");
                return;
            }
            t.allreduce_p2p_rank_custom(r, q, buffers_[r].phase, count, []() noexcept {},
                [&](const float* const* src, float*) {
                    return plan.ranks == 2 ? enqueue<2>(q, src, dst, plan, rows)
                                           : enqueue<4>(q, src, dst, plan, rows);
                });
            buffers_[r].flip();
        } else {
            const size_t full = size_t(rows) * plan.total;
            if (full > rows_.size()) throw std::invalid_argument("FP32 gather host storage too small");
            float* tmp = t.partials_for_phase(0)[r].data();
            // Drain the producer before any pageable transfers (NEO 26.44).
            q.wait_and_throw();
            q.memcpy(tmp, partial(r), size_t(rows) * plan.width[r] * sizeof(float)).wait_and_throw();
            plan.copy_host(rows_.data(), tmp, r, rows);
            t.barrier.arrive("FP32 gather aborted during host assembly");
            q.memcpy(dst, rows_.data(), full * sizeof(float)).wait_and_throw();
            t.barrier.arrive("FP32 gather aborted during host upload");
        }
    }

    // Wave-24R: Megatron row-parallel sum allreduce reusing the same IPC double buffer &
    // uncapped GPU mailbox (FP32 or BF16x4 wire; Lossless never calls this path).
    void allreduce_sum(int r, sycl::queue& q, float* dst, size_t count, bool allow_bf16 = false) {
        auto& t = transport_;
        const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
        const uintptr_t own_addr = reinterpret_cast<uintptr_t>(partial(r));
        const size_t dst_bytes = count * sizeof(float);
        const size_t own_bytes = phase_floats_ * sizeof(float);
        if ((t.tp != 2 && t.tp != 4) || count == 0 || count > capacity_ || count % 4 != 0 ||
            r < 0 || r >= t.tp || !dst || dst_addr % alignof(sycl::uint4) != 0 ||
            (dst_addr < own_addr + own_bytes && own_addr < dst_addr + dst_bytes))
            throw std::invalid_argument("FP32 allreduce outside its plan");
        if (t.has_p2p()) {
            if (gpu_mailbox_ready(count, q)) {
                const uint32_t ph = buffers_[r].phase & 1u;
                const bool use_bf16 = allow_bf16;
                const size_t v_bkt = ::b70::verify_mode_on() ? 1u : 0u;
                const size_t s_bkt = count <= 8192u ? 0u
                                   : (count <= 32768u ? 1u
                                   : (count <= TPAllReduce::p2p_gpu_max_elems ? 2u : 3u));
                uint32_t& warm = extra_warm_[use_bf16 ? 3u : 2u][v_bkt][s_bkt][r];
                if (warm < TPAllReduce::kP2pGpuWarmCollectives) {
                    q.wait_and_throw();
                    t.barrier.arrive("FP32 allreduce aborted during GPU barrier warmup");
                    ++warm;
                }
                if (t.p2p_gpu_seq[r] == UINT32_MAX) t.p2p_gpu_seq[r] = 0;
                const uint32_t seq = ++t.p2p_gpu_seq[r];
                t.p2p_gpu_pending[r] = true;
                const TpP2pGpuBarrier mailbox{t.p2p_inbox[r], t.p2p_inbox[r][r], r, t.tp, seq};
                if (use_bf16) {
                    uint16_t* own_bf16 = reinterpret_cast<uint16_t*>(t.p2p_own[r][ph] + bf16_off_);
                    const size_t groups = std::clamp((count + 1023u) / 1024u, size_t{1}, size_t{32});
                    q.parallel_for(sycl::nd_range<1>(groups * TP_P2P_REDUCE_WG, TP_P2P_REDUCE_WG),
                                   TpP2pPackBf16GpuBarrier{mailbox, t.p2p_src[r][r][ph], own_bf16, count});
                    const uint16_t* peers[TP_MAX_RANKS]{};
                    for (int k = 0; k < t.tp; ++k)
                        peers[k] = reinterpret_cast<const uint16_t*>(t.p2p_src[r][k][ph] + bf16_off_);
                    launch_tp_p2p_reduce<uint16_t>(q, t.tp, peers, dst, count);
                } else {
                    q.single_task(mailbox);
                    const float* srcs[TP_MAX_RANKS]{};
                    for (int k = 0; k < t.tp; ++k) srcs[k] = t.p2p_src[r][k][ph];
                    launch_tp_p2p_reduce_f32(q, t.tp, srcs, dst, count);
                }
                buffers_[r].flip();
                t.barrier.arrive("FP32 allreduce aborted during mailbox submission");
                return;
            }
            t.allreduce_p2p_rank_custom(r, q, buffers_[r].phase, count, []() noexcept {},
                [&](const float* const* src, float*) {
                    return launch_tp_p2p_reduce_f32(q, t.tp, src, dst, count);
                });
            buffers_[r].flip();
        } else {
            if (count > rows_.size()) throw std::invalid_argument("FP32 allreduce host storage too small");
            float* tmp = t.partials_for_phase(0)[r].data();
            // Drain the producer before any pageable transfers (NEO 26.44).
            q.wait_and_throw();
            q.memcpy(tmp, partial(r), count * sizeof(float)).wait_and_throw();
            t.barrier.arrive("FP32 allreduce aborted during host gather");
            if (r == 0) {
                const float* p0 = t.partials_for_phase(0)[0].data();
                const float* p1 = t.partials_for_phase(0)[1].data();
                if (t.tp == 2) {
                    for (size_t i = 0; i < count; ++i) rows_[i] = p0[i] + p1[i];
                } else {
                    const float* p2 = t.partials_for_phase(0)[2].data();
                    const float* p3 = t.partials_for_phase(0)[3].data();
                    for (size_t i = 0; i < count; ++i) rows_[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
                }
            }
            t.barrier.arrive("FP32 allreduce aborted during host sum");
            q.memcpy(dst, rows_.data(), count * sizeof(float)).wait_and_throw();
            t.barrier.arrive("FP32 allreduce aborted during host upload");
        }
    }

    template<class Submit>
    void run(std::vector<DeviceContext>& devs, Submit&& submit) {
        if (needs_reset_) throw std::logic_error("FP32 gather needs reset after an aborted operation");
        needs_reset_ = true;
        try {
            transport_.run_parallel([&](int r) {
                submit(r);
                auto& q = devs[r].q;
                transport_.enqueue_p2p_timeout(r, q);
                q.wait_and_throw();
                transport_.check_p2p_timeout(r);
            });
        } catch (...) {
            // Workers have joined. Keep all host and peer buffers alive until
            // outstanding producers and consumers finish, even on partial submission.
            for (auto& d : devs) { try { d.q.wait_and_throw(); } catch (...) {} }
            throw;
        }
        needs_reset_ = false;
    }

    void reset(std::vector<DeviceContext>& devs) {
        needs_reset_ = true;
        for (int r = 0; r < int(devs.size()); ++r) transport_.enqueue_p2p_timeout(r, devs[r].q);
        for (auto& dev : devs) dev.q.wait_and_throw();
        transport_.reset_p2p_status();
        for (auto& b : buffers_) b.reset();
        needs_reset_ = false;
    }
};

} // namespace b70
#endif
