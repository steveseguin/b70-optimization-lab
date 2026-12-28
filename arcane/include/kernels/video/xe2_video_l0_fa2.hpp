#pragma once
// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// @status: experimental (single model family: minimax_h3_dit.hpp)
//
// kernels/video/xe2_video_l0_fa2.hpp — runs the 256-GRF BF16 HD=128 FA2 kernel of xe2_bf16_fa2_hd128_256grf.cl next to SYCL
// launches on the same in-order queue. Q/K/V/O are [M][heads][128] BF16; attention is non-causal and uses 1/sqrt(128).
//
// No environment reads. With B70_SHARED_HOST_ONLY only the shape and work-group rules are compiled.
//
// ORDER. l0_queue_handles() accepts only an in-order queue backed by an immediate command list. Every launch goes onto that
// list without events, so it is ordered against the SYCL KERNELS around it with no barrier and no wait. A SYCL copy may use
// another engine, and SYCL knows nothing of these launches: a copy or a wait that directly follows one may not cover it. So
// after a launch, submit a SYCL kernel before the next SYCL copy or wait, or call drain().
//
// THREADS. One runner per queue, used by the one thread that submits to that queue.
#include "xe2_video_ops.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>

#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_L0_ENABLE_SYCL_INTEROP
#define B70_L0_ENABLE_SYCL_INTEROP 1
#endif
#include "runtime/l0_kernel_dispatch.hpp"
#if __has_include("xe2_bf16_fa2_hd128_256grf_spv.hpp")
#include "xe2_bf16_fa2_hd128_256grf_spv.hpp"
#define B70_VIDEO_FA2_HAS_SPV 1
#else
#define B70_VIDEO_FA2_HAS_SPV 0
#endif

#include <cstdio>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>
#endif

namespace b70::video {

inline constexpr int kL0Fa2HeadDim = 128;
inline constexpr int kL0Fa2QueryRowsPerSg = 8;
inline constexpr int kL0Fa2KeyRows = 96;
inline constexpr int kL0Fa2SubGroupsPerWg = 16;
inline constexpr int kL0Fa2QueryRowsPerWg = kL0Fa2QueryRowsPerSg * kL0Fa2SubGroupsPerWg;
static_assert((kL0Fa2HeadDim * 2) % 64 == 0);
// log2(e) / sqrt(128): the kernel's softmax works in base 2.
inline constexpr float kL0Fa2ScaleLog2e = 0.12751743082459868f;
static_assert(kL0Fa2ScaleLog2e == static_cast<float>(1.4426950408889634 / 11.313708498984761));

// The OpenCL 2D loads require 0 < height <= 2^24 and 64 <= width <= 2^24. Sixteen SGs cover 128 queries per work-group.
constexpr bool l0_fa2_shape_ok(int M_q, int M_k, int heads) {
    constexpr int kMax2D = 1 << 24;
    if (M_q <= 0 || M_k <= 0 || heads <= 0 || M_q > kMax2D || M_k > kMax2D || heads > kMax2D / (kL0Fa2HeadDim * 2))
        return false;
    const int64_t groups_x = (int64_t{M_q} + kL0Fa2QueryRowsPerWg - 1) / kL0Fa2QueryRowsPerWg;
    return groups_x * heads <= INT32_MAX;
}

struct L0Fa2Grid {
    uint32_t local_x = 256;         // sixteen SIMD16 sub-groups, all on one head
    uint32_t local_y = 1;
    uint32_t groups_x = 1;
    uint32_t groups_y = 1;
};

constexpr L0Fa2Grid l0_fa2_grid(int M_q, int heads) {
    L0Fa2Grid g;
    g.groups_x = static_cast<uint32_t>((int64_t{M_q} + kL0Fa2QueryRowsPerWg - 1) / kL0Fa2QueryRowsPerWg);
    g.groups_y = static_cast<uint32_t>(heads);
    return g;
}

namespace detail {
static_assert(l0_fa2_shape_ok(19348, 19348, 56));
static_assert(l0_fa2_shape_ok(1, 1, 1));
static_assert(!l0_fa2_shape_ok(0, 1, 1));
static_assert(!l0_fa2_shape_ok(1, 0, 1));
static_assert(!l0_fa2_shape_ok(1, 1, 0));
static_assert(!l0_fa2_shape_ok((1 << 24) + 1, 1, 1));
static_assert(!l0_fa2_shape_ok(1, (1 << 24) + 1, 1));
static_assert(!l0_fa2_shape_ok(1, 1, (1 << 24) / 256 + 1));
static_assert(!l0_fa2_shape_ok(1 << 24, 1, 1 << 16));
static_assert(l0_fa2_grid(19348, 56).local_x == 256 && l0_fa2_grid(19348, 56).local_y == 1);
static_assert(l0_fa2_grid(19348, 56).groups_x == 152 && l0_fa2_grid(19348, 56).groups_y == 56);
static_assert(19348 % kL0Fa2QueryRowsPerSg == 4 && 19348 % kL0Fa2KeyRows == 52);
static_assert(19330 % kL0Fa2QueryRowsPerSg == 2 && 19330 % kL0Fa2KeyRows == 34);
static_assert(l0_fa2_grid(128, 1).groups_x == 1 && l0_fa2_grid(129, 1).groups_x == 2);
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY

// Move-only owner of the FA2 kernel for one queue. Default constructed, or after a failed init(), it is unavailable:
// try_attn() returns false and the caller uses the ESIMD kernel.
class L0Bf16Fa2Hd128Runner {
public:
    L0Bf16Fa2Hd128Runner() = default;
    ~L0Bf16Fa2Hd128Runner() { reset(); }
    L0Bf16Fa2Hd128Runner(const L0Bf16Fa2Hd128Runner&) = delete;
    L0Bf16Fa2Hd128Runner& operator=(const L0Bf16Fa2Hd128Runner&) = delete;
    L0Bf16Fa2Hd128Runner(L0Bf16Fa2Hd128Runner&& o) noexcept
        : state_(std::move(o.state_)), launches_(std::exchange(o.launches_, 0)), failed_(std::exchange(o.failed_, false)) {}
    L0Bf16Fa2Hd128Runner& operator=(L0Bf16Fa2Hd128Runner&& o) noexcept {
        if (this != &o) {
            reset();
            state_ = std::move(o.state_);
            launches_ = std::exchange(o.launches_, 0);
            failed_ = std::exchange(o.failed_, false);
        }
        return *this;
    }

    // Builds the embedded SPIR-V for the queue's card and checks it. Submits nothing. On failure, says why on stderr and
    // leaves the runner unavailable. The runner keeps a reference to the queue until reset().
    bool init(const sycl::queue& q) noexcept {
        reset();
        launches_ = 0;
        failed_ = false;
        try {
            const std::string why = load(q);
            if (why.empty()) return true;
            std::fprintf(stderr, "video l0 fa2: not used, the ESIMD kernel runs instead: %s\n", why.c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "video l0 fa2: not used, the ESIMD kernel runs instead: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "video l0 fa2: not used, the ESIMD kernel runs instead\n");
        }
        state_.reset();
        return false;
    }

    [[nodiscard]] bool available() const noexcept { return state_ && !state_->disabled && !state_->drain_failed && !failed_; }
    // True once the driver has refused a launch it may have started. Output is then undefined and falling back is unsafe.
    // This latch stays set until init(); a drain failure also sets it permanently for the current initialized state.
    [[nodiscard]] bool failed() const noexcept { return failed_; }
    [[nodiscard]] uint64_t launches() const noexcept { return launches_; }

    // O = softmax(Q K^T / sqrt(128)) V for every head. Returns true when launched; does not wait. False means use another
    // kernel unless failed() is set. Pointers must be 64-byte aligned and O must not overlap Q, K or V.
    [[nodiscard]] bool try_attn(const sycl::queue& q, const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
                                int M_q, int M_k, int heads) noexcept {
        if (!available() || !l0_fa2_shape_ok(M_q, M_k, heads) || !buffers_ok(Q, K, V, O, M_q, M_k, heads)) return false;
        if (!(q == state_->queue)) return false;
        const L0Fa2Grid g = l0_fa2_grid(M_q, heads);
        if (!g.groups_x || !g.groups_y) return false;
        return launch(state_->kernel, g, Q, K, V, O, int32_t{M_q}, int32_t{M_k}, int32_t{heads},
                      kL0Fa2ScaleLog2e);     // applied to the FP32 scores, not to BF16 Q
    }

    // Waits for every launch so far, on the immediate command list itself. A driver error is latched permanently: the card
    // may still use the buffers, so reset() leaks the state instead of freeing resources with uncertain in-flight use.
    bool drain() noexcept {
        if (!state_) return true;
        if (state_->drain_failed) return false;
        if (!state_->pending) return true;
        const ze_result_t rc = state_->sync(state_->handles.cl, UINT64_MAX);
        if (rc == ZE_RESULT_SUCCESS) {
            state_->pending = false;
            return true;
        }
        state_->drain_failed = true;
        failed_ = true;
        std::fprintf(stderr, "video l0 fa2: drain failed (0x%x)\n", static_cast<unsigned>(rc));
        return false;
    }

    void reset() noexcept {
        if (drain()) state_.reset();
        else (void)state_.release();
    }

private:
    using SyncFn = decltype(&zeCommandListHostSynchronize);

    struct State {
        explicit State(const sycl::queue& q) : queue(q) {}
        sycl::queue queue;              // first, so it is destroyed last: it owns the context and the command list
        L0QueueHandles handles;
        SyncFn sync = nullptr;
        L0ZebinModule module;
        L0Kernel kernel;
        bool pending = false;
        bool disabled = false;          // refused before launch: fallback remains safe
        bool drain_failed = false;      // permanent until this state is released by reset()
    };

    static SyncFn sync_function() noexcept {
        static const ZeDynLoader* const lib = new (std::nothrow) ZeDynLoader;
        return lib ? lib->symbol<SyncFn>("zeCommandListHostSynchronize") : nullptr;
    }

    static bool is_bmg(const sycl::device& d) {
        return d.has(sycl::aspect::ext_intel_device_id) && d.get_info<sycl::info::device::vendor_id>() == 0x8086u &&
               (static_cast<uint32_t>(d.get_info<sycl::ext::intel::info::device::device_id>()) & 0xFF00u) == 0xE200u;
    }

    std::string load(const sycl::queue& q) {
#if !B70_VIDEO_FA2_HAS_SPV
        (void)q;
        return "xe2_bf16_fa2_hd128_256grf_spv.hpp has not been generated";
#else
        const L0QueueHandles handles = l0_queue_handles(q);
        if (!handles) return "the queue is not an in-order Level Zero queue with an immediate command list";
        if (!is_bmg(q.get_device())) return "the card is not a BMG";
        const L0KernelApi& api = L0KernelApi::get();
        if (!api.ok) return "the Level Zero kernel functions are missing";
        state_ = std::make_unique<State>(q);
        State& s = *state_;
        s.handles = handles;
        s.sync = sync_function();
        if (!s.sync) return "zeCommandListHostSynchronize is missing";
        s.module = L0ZebinModule::load(api, handles.ctx, handles.dev, kXe2Bf16Fa2Hd128_256GrfSpv,
                                       kXe2Bf16Fa2Hd128_256GrfSpvSize, ZE_MODULE_FORMAT_IL_SPIRV,
                                       "-ze-opt-large-register-file");
        if (!s.module) return "the module does not build (" + code(s.module.result()) + "): " + s.module.build_log().substr(0, 400);
        s.kernel = L0Kernel::create(s.module, "xe2_bf16_fa2_hd128_256grf");
        if (!s.kernel) return "xe2_bf16_fa2_hd128_256grf is missing (" + code(s.kernel.result()) + ")";
        if (!s.kernel.verify_zero_spill())
            return "xe2_bf16_fa2_hd128_256grf spills: " + std::to_string(s.kernel.properties().spillMemSize) + " spill and " +
                   std::to_string(s.kernel.properties().privateMemSize) + " private bytes per thread";
        const ze_result_t rc = s.kernel.bind(static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(nullptr),
                                             static_cast<const uint16_t*>(nullptr), static_cast<uint16_t*>(nullptr), int32_t{0},
                                             int32_t{0}, int32_t{0}, 0.0f);
        if (rc != ZE_RESULT_SUCCESS) return "xe2_bf16_fa2_hd128_256grf has other arguments (" + code(rc) + ")";
        return {};
#endif
    }

    static std::string code(ze_result_t rc) {
        char text[16];
        std::snprintf(text, sizeof(text), "0x%x", static_cast<unsigned>(rc));
        return text;
    }

    static bool buffers_ok(const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O, int M_q, int M_k,
                           int heads) noexcept {
        const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };
        if (!Q || !K || !V || !O || !aligned(Q) || !aligned(K) || !aligned(V) || !aligned(O)) return false;
        // l0_fa2_shape_ok() bounds every factor before these products are formed.
        const size_t h = static_cast<size_t>(heads);
        const size_t q_bytes = static_cast<size_t>(M_q) * h * kL0Fa2HeadDim * sizeof(uint16_t);
        const size_t kv_bytes = static_cast<size_t>(M_k) * h * kL0Fa2HeadDim * sizeof(uint16_t);
        using kernels::video::detail::ranges_overlap;
        return !ranges_overlap(Q, q_bytes, O, q_bytes) && !ranges_overlap(K, kv_bytes, O, q_bytes) &&
               !ranges_overlap(V, kv_bytes, O, q_bytes);
    }

    template <class... Args>
    bool launch(L0Kernel& kernel, const L0Fa2Grid& g, const Args&... args) noexcept {
        static_assert(sizeof...(Args) == 8);
        ze_result_t rc = kernel.set_group_size(g.local_x, g.local_y);
        if (rc != ZE_RESULT_SUCCESS) {
            state_->disabled = true;
            std::fprintf(stderr,
                         "video l0 fa2: %s was refused before it started (0x%x); the ESIMD kernel runs from here on\n",
                         kernel.name().c_str(), static_cast<unsigned>(rc));
            return false;
        }
        state_->pending = true;
        rc = kernel.launch(state_->handles.cl, g.groups_x, g.groups_y, 1, args...);
        if (rc != ZE_RESULT_SUCCESS) {
            failed_ = true;
            std::fprintf(stderr, "video l0 fa2: launching %s failed (0x%x)\n", kernel.name().c_str(), static_cast<unsigned>(rc));
            return false;
        }
        ++launches_;
        return true;
    }

    std::unique_ptr<State> state_;
    uint64_t launches_ = 0;
    bool failed_ = false;
};

// Decoupled function-pointer adapter matching MiniMaxH3Fa2Hooks: (tokens, heads, head_dim).
struct L0Fa2Hooks {
    void* ctx = nullptr;
    bool (*try_attn)(void*, const sycl::queue&, const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int, int,
                     int) noexcept = nullptr;
    bool (*drain)(void*) noexcept = nullptr;
    bool (*failed)(void*) noexcept = nullptr;
};

inline L0Fa2Hooks as_minimax_h3_fa2_hooks(L0Bf16Fa2Hd128Runner& runner) noexcept {
    return {&runner,
            [](void* ctx, const sycl::queue& q, const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
               int tokens, int heads, int head_dim) noexcept {
                if (head_dim != kL0Fa2HeadDim) return false;
                return static_cast<L0Bf16Fa2Hd128Runner*>(ctx)->try_attn(q, Q, K, V, O, tokens, tokens, heads);
            },
            [](void* ctx) noexcept { return static_cast<L0Bf16Fa2Hd128Runner*>(ctx)->drain(); },
            [](void* ctx) noexcept { return static_cast<L0Bf16Fa2Hd128Runner*>(ctx)->failed(); }};
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::video
