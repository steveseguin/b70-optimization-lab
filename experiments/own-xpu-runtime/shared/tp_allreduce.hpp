#pragma once
// shared/tp_allreduce.hpp — 0-ULP Bit-Exact Multi-Card TP=2/TP=4 Collective
// Aligned with inkling2/src/tp_sync_opt.hpp (Win #53C):
//   - ZERO GPU P2P / ZERO pinned USM-host / ZERO mlock (4096-byte page-aligned ordinary pageable RAM ONLY)
//   - Exact 0-ULP IEEE-754 pairwise reduction tree:
//       * TP=2: p0[i] + p1[i]
//       * TP=4: (p0[i] + p1[i]) + (p2[i] + p3[i])
//   - Bounded event-scoped user-space poll (zeEventQueryStatus) + wait_and_throw() fallback (0.0% idle CPU)
//
// Host-safe under -DB70_SHARED_HOST_ONLY (exposes reduce_sum_f32_2 & reduce_sum_f32_4 for CPU tests).

#include "platform.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
  #include "device.hpp"
  #include <sycl/sycl.hpp>
#endif

namespace b70 {

// 0-ULP exact rank-order reductions (matches inkling2/src/tp_sync_opt.hpp bit-for-bit)
inline void reduce_sum_f32_2(float* dst, const float* p0, const float* p1, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = p0[i] + p1[i];
}

inline void reduce_sum_f32_4(float* dst, const float* p0, const float* p1,
                             const float* p2, const float* p3, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
}

#ifndef B70_SHARED_HOST_ONLY

// Bounded user-space event poll (eliminates Level Zero MSI-X / OS wakeup jitter while keeping 0% idle CPU)
inline void sync_event_bounded(sycl::event& ev, int poll_us = 300) {
    if (poll_us > 0) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(poll_us);
        while (ev.get_info<sycl::info::event::command_execution_status>() !=
               sycl::info::event_command_status::complete) {
            if (std::chrono::steady_clock::now() >= deadline) break;
        }
    }
    ev.wait_and_throw();
}

struct TPAllReduce {
    int tp = 1;
    int poll_us = 300;
    std::vector<PageAlignedBuffer<float>> host_partials;
    PageAlignedBuffer<float> host_sum;

    void init(int tp_world, size_t max_elems) {
        tp = tp_world;
        poll_us = env_int("B70_TP_POLL_US", 300);
        host_partials.resize(tp);
        for (int r = 0; r < tp; ++r) host_partials[r].resize(max_elems);
        host_sum.resize(max_elems);
    }

    // Parallel D2H -> deterministic 0-ULP pairwise CPU sum -> parallel H2D + GPU residual add on every rank
    void sum_and_add_residual(
        std::vector<DeviceContext>& devs,
        const std::vector<float*>& partial_dev,
        const std::vector<float*>& x_dev,
        size_t count
    ) {
        if (tp <= 1) return;
        std::vector<sycl::event> evs(tp);
        for (int r = 0; r < tp; ++r) {
            evs[r] = devs[r].q.memcpy(host_partials[r].data(), partial_dev[r], count * sizeof(float));
        }
        for (int r = 0; r < tp; ++r) sync_event_bounded(evs[r], poll_us);

        if (tp == 2) {
            reduce_sum_f32_2(host_sum.data(), host_partials[0].data(), host_partials[1].data(), count);
        } else if (tp == 4) {
            reduce_sum_f32_4(host_sum.data(), host_partials[0].data(), host_partials[1].data(),
                             host_partials[2].data(), host_partials[3].data(), count);
        } else {
            const float* p0 = host_partials[0].data();
            const float* p1 = host_partials[1].data();
            for (size_t i = 0; i < count; ++i) {
                float s = p0[i] + p1[i];
                for (int r = 2; r < tp; ++r) s += host_partials[r][i];
                host_sum[i] = s;
            }
        }

        const int wg = 256;
        const size_t glob = ((count + wg - 1) / wg) * wg;
        for (int r = 0; r < tp; ++r) {
            float* pd = partial_dev[r];
            float* xd = x_dev[r];
            devs[r].q.memcpy(pd, host_sum.data(), count * sizeof(float));
            devs[r].q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
                size_t i = it.get_global_id(0);
                if (i < count) xd[i] += pd[i];
            });
        }
    }

    // Parallel D2H -> deterministic sum -> overwrite dst_dev[r] on every rank (no residual add)
    void sum_overwrite(
        std::vector<DeviceContext>& devs,
        const std::vector<float*>& buf_dev,
        size_t count,
        sycl::event* out_d2h0 = nullptr,
        sycl::event* out_h2d0 = nullptr
    ) {
        if (tp <= 1) return;
        std::vector<sycl::event> evs(tp);
        for (int r = 0; r < tp; ++r) {
            evs[r] = devs[r].q.memcpy(host_partials[r].data(), buf_dev[r], count * sizeof(float));
        }
        if (out_d2h0) *out_d2h0 = evs[0];
        for (int r = 0; r < tp; ++r) sync_event_bounded(evs[r], poll_us);

        if (tp == 2) {
            reduce_sum_f32_2(host_sum.data(), host_partials[0].data(), host_partials[1].data(), count);
        } else if (tp == 4) {
            reduce_sum_f32_4(host_sum.data(), host_partials[0].data(), host_partials[1].data(),
                             host_partials[2].data(), host_partials[3].data(), count);
        } else {
            for (size_t i = 0; i < count; ++i) {
                float s = host_partials[0][i] + host_partials[1][i];
                for (int r = 2; r < tp; ++r) s += host_partials[r][i];
                host_sum[i] = s;
            }
        }

        for (int r = 0; r < tp; ++r) {
            sycl::event hev = devs[r].q.memcpy(buf_dev[r], host_sum.data(), count * sizeof(float));
            if (r == 0 && out_h2d0) *out_h2d0 = hev;
        }
    }
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
