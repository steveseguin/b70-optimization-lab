#pragma once
// Exact FP32 column all-gather for row-sharded projections. Preserve every
// column in the same order as the original matrix to avoid split-K sums.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace b70 {

struct TpColumnPlan {
    std::array<int, 4> width{}, offset{};
    int ranks = 0, total = 0, peak = 0;

    explicit TpColumnPlan(int tp, std::array<int, 4> widths) : width(widths), ranks(tp) {
        if (tp != 2 && tp != 4) throw std::invalid_argument("FP32 gather needs 2 or 4 ranks");
        for (int i = 0; i < tp; ++i) {
            const int w = width[i];
            if (w <= 0 || w % 4 || w > std::numeric_limits<int>::max() - total)
                throw std::invalid_argument("FP32 gather needs positive float4-aligned widths");
            offset[i] = total;
            total += w;
            peak = std::max(peak, w);
        }
    }

    void copy_host(float* dst, const float* src, int r, int rows) const {
        for (int m = 0; m < rows; ++m)
            std::memcpy(dst + size_t(m) * total + offset[r], src + size_t(m) * width[r], width[r] * sizeof(float));
    }
};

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

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    // A dynamic index into all three arrays places an 88-byte private
    // copy per lane in memory on Xe2 at TP4. Keep the rank constant at
    // each load, including on the uneven four-way feed-forward split.
    template<int R>
    void copy_column(float* dst, size_t m, int i) const {
        // Copy the four channels as bytes. The source and destination
        // contain floats and may carry arbitrary bit patterns.
        const float* src = in[R] + m * plan.width[R] + (i - plan.offset[R]);
        std::memcpy(dst, src, 4 * sizeof(float));
    }
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const size_t start = it.get_global_id(1) * 4;
        if (start >= size_t(plan.total)) return;
        const int i = int(start);
        float* dst = out + m * plan.total + i;
        if constexpr (TP == 4) {
            if (i >= plan.offset[2]) {
                if (i < plan.offset[3]) return copy_column<2>(dst, m, i);
                return copy_column<3>(dst, m, i);
            }
        }
        if (i < plan.offset[1]) return copy_column<0>(dst, m, i);
        copy_column<1>(dst, m, i);
    }
};

// A rank writes the current IPC phase, then all ranks consume that phase and
// move on to the other one. No rank can overwrite a peer's outstanding reads.
// On a host-only link the two barriers bound the lifetime of the assembled rows.
class TpRowGather {
    std::array<TpP2pDoubleBuffer, TP_MAX_RANKS> buffers_{};
    std::vector<float> rows_;
    TPAllReduce transport_;
    size_t capacity_ = 0;
    int max_rows_ = 0, max_shard_ = 0, max_full_ = 0;
    bool needs_reset_ = false;

    template<int TP>
    static sycl::event enqueue(sycl::queue& q, const float* const* src, float* dst,
                               const TpColumnPlan& plan, int rows) {
        TpGatherColumns<TP> kernel{{}, dst, plan};
        for (int r = 0; r < TP; ++r) kernel.in[r] = src[r];
        constexpr size_t group = 64;
        const size_t span = ((size_t(plan.total) / 4 + group - 1) / group) * group;
        return q.parallel_for(sycl::nd_range<2>({size_t(rows), span}, {1, group}), kernel);
    }

public:
    // All DeviceContexts must outlive the transport, including on a failed load.
    void init(std::vector<DeviceContext>& devs, int max_rows, int max_shard, int max_full) {
        const int tp = int(devs.size());
        if ((tp != 2 && tp != 4) || max_rows <= 0 || max_shard < 4 || max_shard % 4 || max_full < max_shard)
            throw std::invalid_argument("Invalid FP32 gather capacities");
        capacity_ = size_t(max_rows) * max_shard;
        max_rows_ = max_rows;
        max_shard_ = max_shard;
        max_full_ = max_full;
        transport_.init(tp, capacity_);
        std::array<float*, TP_MAX_RANKS> ptrs{};
        const bool requested = tp_p2p_env_enabled();
        for (int r = 0; r < tp; ++r) {
            if (!devs[r].q.is_in_order()) throw std::runtime_error("FP32 gather requires in-order queues");
            ptrs[r] = devs[r].alloc_dev<float>(2 * capacity_);
            buffers_[r].bind(ptrs[r], capacity_);
        }
        std::string why;
        if (requested && transport_.init_p2p(devs, ptrs, capacity_, &why, false)) {
            std::fprintf(stderr, "[TP] FP32 gather ranks=%d via P2P (%s)\n", tp,
                         transport_.p2p_gpu_barrier_would_run(max_shard, devs[0].q) ? "GPU mailbox" : "host barrier");
        } else {
            rows_.resize(size_t(max_rows) * max_full);
            std::fprintf(stderr, "[TP] FP32 gather ranks=%d via host (%s)\n", tp,
                         requested ? why.c_str() : "B70_TP_P2P=0");
        }
    }

    bool p2p() const noexcept { return transport_.has_p2p(); }
    float* partial(int r) const noexcept { return buffers_[r].cur(); }

    void gather(int r, sycl::queue& q, const TpColumnPlan& plan, float* dst, int rows) {
        auto& t = transport_;
        const size_t count = size_t(rows) * plan.peak;
        if (plan.ranks != t.tp || rows <= 0 || rows > max_rows_ || plan.total > max_full_ ||
            plan.peak > max_shard_ || count > capacity_ || r < 0 || r >= plan.ranks ||
            !dst || reinterpret_cast<uintptr_t>(dst) % alignof(sycl::uint4))
            throw std::invalid_argument("FP32 gather outside its plan");
        if (t.has_p2p()) {
            t.allreduce_p2p_rank_custom(r, q, buffers_[r].phase, count, []() noexcept {},
                [&](const float* const* src, float*) {
                    return plan.ranks == 2 ? enqueue<2>(q, src, dst, plan, rows)
                                           : enqueue<4>(q, src, dst, plan, rows);
                });
            buffers_[r].flip();
            // No rank may wait on a not-yet-published peer inside a shared allocator.
            if (t.p2p_gpu_barrier_would_run(count, q))
                t.barrier.arrive("FP32 gather aborted during mailbox submission");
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
