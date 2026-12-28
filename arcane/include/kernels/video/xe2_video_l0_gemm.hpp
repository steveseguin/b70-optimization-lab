#pragma once
// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// @status: experimental (single model family: ltx25_dit.hpp and ltx25_model.hpp)
//
// kernels/video/xe2_video_l0_gemm.hpp — runs the 256-GRF BF16 XMX GEMM of xe2_bf16_xmx_256grf.cl next to SYCL launches on the
// same in-order queue. It computes what launch_bf16_xmx_gemm() of xe2_video_ops.hpp computes, for large shapes only.
//
// No environment reads. With B70_SHARED_HOST_ONLY only the shape and work-group rules are compiled.
//
// ORDER. l0_queue_handles() accepts only an in-order queue backed by an immediate command list. Every launch goes onto that
// list without events, so it is ordered against the SYCL KERNELS around it with no barrier and no wait. A SYCL copy may use
// another engine, and SYCL knows nothing of these launches: a copy or a wait that directly follows one may not cover it. So
// after a launch, submit a SYCL kernel before the next SYCL copy or wait (every LTX 2.5 step ends with one), or call drain().
//
// THREADS. One runner per queue, used by the one thread that submits to that queue.
#include "xe2_video_ops.hpp"

#include <cstdint>

#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_L0_ENABLE_SYCL_INTEROP
#define B70_L0_ENABLE_SYCL_INTEROP 1
#endif
#include "runtime/l0_kernel_dispatch.hpp"
#include "xe2_bf16_xmx_256grf_spv.hpp"

#include <array>
#include <cstdio>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>
#endif

namespace b70::video {

using kernels::video::Activation;
using kernels::video::WeightLayout;

// ---------------------------------------------------------------------------------------------------------------------
// Shape and work-group rules, host-only so that they can be tested without a GPU
// ---------------------------------------------------------------------------------------------------------------------
// Smaller / narrow products run faster on the 128-GRF ESIMD kernels (higher EU occupancy). Dispatch to 256-GRF OpenCL C only
// on the large shapes proven faster in diag_l0_gemm (RowMajor ff_in, or tall-M large-K Vnni16 ff_out).
constexpr bool l0_gemm_shape_ok(int M, int N, int K, WeightLayout layout = WeightLayout::RowMajor) {
    constexpr int kMax = 1 << 24;
    if (M < 64 || N < 256 || K < 256 || K % 16 != 0 || (int64_t{K} * 2) % 64 != 0 || M > kMax || N > kMax || K > kMax / 2)
        return false;
    if (layout == WeightLayout::RowMajor) return M >= 304 && N >= 4096 && K >= 4096;
    return M >= 1024 && N >= 4096 && K >= 8192;
}

struct L0GemmGrid {
    bool tall = true;               // a sub-group computes 64 rows x 32 outputs; otherwise 32 x 64
    uint32_t local_x = 16, local_y = 1;     // work-items: 16 per sub-group along N, one per sub-group along M
    uint32_t groups_x = 1, groups_y = 1;
    int32_t swz = 0;                // width of a band of outputs, in work-groups; 0 walks M first
};

// The kernels turn the linear group id into a tile (swizzle_nm in the .cl file), so only the PRODUCT of the group counts
// matters. It must fit in signed 32-bit int and match the number of tiles exactly.
// Winning BMG-G31 config from diag_l0_gemm: 64x32 tall SG tile with 1x4 SGs/WG (local={64,1}) and N-band swz=4.
constexpr L0GemmGrid l0_gemm_grid(int M, int N) {
    const auto tiles = [](int n, int t) { return (n + t - 1) / t; };
    L0GemmGrid g;
    g.tall = true;
    const int sg_m = 64, sg_n = 32;
    // Tall MiniMax-H3 shapes (M >= 4096) win 3.7-13.6% with 1x8 SGs/WG and M-first walk (swz=0), 0-ULP vs 1x4 swz=4.
    const bool wide_wg = M >= 4096 && tiles(N, sg_n) >= 8;
    const int wg_m = 1, wg_n = wide_wg ? 8 : ((tiles(N, sg_n) >= 4) ? 4 : 1);
    const int num_m = tiles(M, sg_m * wg_m), num_n = tiles(N, sg_n * wg_n);
    const int64_t linear_tiles = int64_t{num_m} * num_n;
    g.local_x = static_cast<uint32_t>(16 * wg_n);
    g.local_y = static_cast<uint32_t>(wg_m);
    g.groups_x = static_cast<uint32_t>(linear_tiles <= INT32_MAX ? num_n : 0);
    g.groups_y = static_cast<uint32_t>(linear_tiles <= INT32_MAX ? num_m : 0);
    g.swz = wide_wg ? 0 : (num_n >= 4 ? 4 : 0);
    return g;
}

namespace detail {
constexpr bool grid_is(int M, int N, bool tall, uint32_t lx, uint32_t ly, uint32_t gx, uint32_t gy, int32_t swz) {
    const L0GemmGrid g = l0_gemm_grid(M, N);
    return g.tall == tall && g.local_x == lx && g.local_y == ly && g.groups_x == gx && g.groups_y == gy && g.swz == swz;
}
// Verified shapes of LTX 2.5 at 256 x 256 x 145 (1x4 SGs/WG, 64x32 tile, swz=4).
static_assert(grid_is(1216, 16384, true, 64, 1, 128, 19, 4));       // stage B ff_in
static_assert(grid_is(1216, 4096, true, 64, 1, 32, 19, 4));         // stage B ff_out
static_assert(grid_is(304, 16384, true, 64, 1, 128, 5, 4));         // stage A ff_in
static_assert(grid_is(19348, 5376, true, 128, 1, 21, 303, 0));      // MiniMax-H3 fc2/out (1x8, swz=0)
static_assert(grid_is(19348, 28672, true, 128, 1, 112, 303, 0));    // MiniMax-H3 fc1 (1x8, swz=0)
static_assert(l0_gemm_shape_ok(1216, 16384, 4096, WeightLayout::RowMajor));
static_assert(l0_gemm_shape_ok(304, 16384, 4096, WeightLayout::RowMajor));
static_assert(l0_gemm_shape_ok(1216, 4096, 16384, WeightLayout::Vnni16));
static_assert(!l0_gemm_shape_ok(151, 2048, 2048, WeightLayout::Vnni16));
static_assert(!l0_gemm_shape_ok(304, 4096, 16384, WeightLayout::Vnni16));
static_assert(!l0_gemm_shape_ok(1024, 4096, 4096, WeightLayout::Vnni16));
static_assert(!l0_gemm_shape_ok(64, 256, 272, WeightLayout::RowMajor));
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY

// Move-only owner of the four kernels for one queue. Default constructed, or after a failed init(), it is unavailable:
// try_gemm() returns false and the caller uses the ESIMD kernels.
class L0Bf16Xmx256Runner {
public:
    L0Bf16Xmx256Runner() = default;
    ~L0Bf16Xmx256Runner() { reset(); }
    L0Bf16Xmx256Runner(const L0Bf16Xmx256Runner&) = delete;
    L0Bf16Xmx256Runner& operator=(const L0Bf16Xmx256Runner&) = delete;
    L0Bf16Xmx256Runner(L0Bf16Xmx256Runner&& o) noexcept
        : state_(std::move(o.state_)), launches_(std::exchange(o.launches_, 0)), failed_(std::exchange(o.failed_, false)) {}
    L0Bf16Xmx256Runner& operator=(L0Bf16Xmx256Runner&& o) noexcept {
        if (this != &o) {
            reset();
            state_ = std::move(o.state_);
            launches_ = std::exchange(o.launches_, 0);
            failed_ = std::exchange(o.failed_, false);
        }
        return *this;
    }

    // Compiles the kernels for the queue's card and checks them. Submits nothing. On any failure it says why on stderr, leaves
    // the runner unavailable and returns false. The runner keeps a reference to the queue until reset().
    bool init(const sycl::queue& q) noexcept {
        reset();
        launches_ = 0;
        failed_ = false;
        try {
            const std::string why = load(q);
            if (why.empty()) return true;
            std::fprintf(stderr, "video l0 gemm: not used, the ESIMD kernels run instead: %s\n", why.c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "video l0 gemm: not used, the ESIMD kernels run instead: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "video l0 gemm: not used, the ESIMD kernels run instead\n");
        }
        state_.reset();         // nothing was launched
        return false;
    }

    [[nodiscard]] bool available() const noexcept { return state_ && !state_->disabled && !state_->drain_failed && !failed_; }
    // True once the driver has refused a launch it may have started. The output is then undefined and falling back is not safe:
    // the caller must report an error. Stays set until init().
    [[nodiscard]] bool failed() const noexcept { return failed_; }
    [[nodiscard]] uint64_t launches() const noexcept { return launches_; }

    // C[M][N] = act(A[M][K] * W[N][K]^T + bias), all BF16. Returns true when the product was launched; it does not wait.
    // Returns false when nothing was launched: use another kernel, unless failed() is set.
    [[nodiscard]] bool try_gemm(const sycl::queue& q, const uint16_t* A, const uint16_t* W, const uint16_t* bias, uint16_t* C, int M, int N,
                                int K, WeightLayout layout, Activation act) noexcept {
        if (!available() || !l0_gemm_shape_ok(M, N, K, layout) || !buffers_ok(A, W, bias, C, M, N, K, layout)) return false;
        // The same SYCL queue has the same context, device and command list. A copy of a queue compares equal.
        if (!(q == state_->queue)) return false;
        const L0GemmGrid g = l0_gemm_grid(M, N);
        if (g.groups_x == 0 || g.groups_y == 0) return false;
        L0Kernel& kernel = state_->kernels[(layout == WeightLayout::Vnni16 ? 2u : 0u) + (g.tall ? 1u : 0u)];
        const int32_t a = act == Activation::GeluTanh ? 1 : 0;
        // Level Zero defines a null argument VALUE as a null pointer; a pointer to a null pointer is not covered by the
        // specification. L0Local passes exactly (size, nullptr).
        return bias ? launch(kernel, g, A, W, bias, C, int32_t{M}, int32_t{N}, int32_t{K}, a, g.swz)
                    : launch(kernel, g, A, W, kNullPointer, C, int32_t{M}, int32_t{N}, int32_t{K}, a, g.swz);
    }

    // Waits for every launch so far, on the command list itself. False when the driver reports an error (latched permanently
    // for this runner): the card may still use the buffers, so they must not be freed.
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
        std::fprintf(stderr, "video l0 gemm: drain failed (0x%x)\n", static_cast<unsigned>(rc));
        return false;
    }

    // Waits, then frees the kernels, the module and the queue reference, in that order. After a failed wait they are leaked,
    // because the card may still run them. Call it before the memory the launches use is freed.
    void reset() noexcept {
        if (drain()) state_.reset();
        else (void)state_.release();
    }

private:
    using SyncFn = decltype(&zeCommandListHostSynchronize);
    static constexpr L0Local kNullPointer{sizeof(void*)};
    static constexpr std::array<const char*, 4> kNames = {"rm_sg32x64_swz", "rm_sg64x32_swz", "vn_sg32x64_swz", "vn_sg64x32_swz"};

    struct State {
        explicit State(const sycl::queue& q) : queue(q) {}
        sycl::queue queue;              // first, so it is destroyed last: it owns the context and the command list
        L0QueueHandles handles;
        SyncFn sync = nullptr;
        L0ZebinModule module;
        std::array<L0Kernel, 4> kernels;
        bool pending = false;           // launched since the last drain()
        bool disabled = false;          // the driver refused a launch before it started
        bool drain_failed = false;      // a wait failed; latched permanently until reset()
    };

    // The loader is never unloaded, like the one of L0KernelApi::get().
    static SyncFn sync_function() noexcept {
        static const ZeDynLoader* const lib = new (std::nothrow) ZeDynLoader;
        return lib ? lib->symbol<SyncFn>("zeCommandListHostSynchronize") : nullptr;
    }

    // Every BMG device id is 0xE2xx: 0xE20x and 0xE21x are G21, 0xE22x is G31.
    static bool is_bmg(const sycl::device& d) {
        return d.has(sycl::aspect::ext_intel_device_id) && d.get_info<sycl::info::device::vendor_id>() == 0x8086u &&
               (static_cast<uint32_t>(d.get_info<sycl::ext::intel::info::device::device_id>()) & 0xFF00u) == 0xE200u;
    }

    // Returns why the kernels cannot be used, or an empty string.
    std::string load(const sycl::queue& q) {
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
        s.module = L0ZebinModule::load(api, handles.ctx, handles.dev, kXe2Bf16Xmx256GrfSpv, kXe2Bf16Xmx256GrfSpvSize, ZE_MODULE_FORMAT_IL_SPIRV,
                                       "-ze-opt-large-register-file");
        if (!s.module) return "the module does not build (" + code(s.module.result()) + "): " + s.module.build_log().substr(0, 400);
        for (size_t i = 0; i < kNames.size(); ++i) {
            const std::string name = kNames[i];
            L0Kernel& k = s.kernels[i];
            k = L0Kernel::create(s.module, name);
            if (!k) return name + " is missing (" + code(k.result()) + ")";
            if (!k.verify_zero_spill())
                return name + " spills: " + std::to_string(k.properties().spillMemSize) + " spill and " +
                       std::to_string(k.properties().privateMemSize) + " private bytes per thread";
            // The driver checks the number and the size of the arguments here, so a changed signature is found before a launch.
            const ze_result_t rc = k.bind(kNullPointer, kNullPointer, kNullPointer, kNullPointer, int32_t{0}, int32_t{0}, int32_t{0}, int32_t{0}, int32_t{0});
            if (rc != ZE_RESULT_SUCCESS) return name + " has other arguments (" + code(rc) + ")";
        }
        return {};
    }

    static std::string code(ze_result_t rc) {
        char text[16];
        std::snprintf(text, sizeof(text), "0x%x", static_cast<unsigned>(rc));
        return text;
    }

    static bool buffers_ok(const uint16_t* A, const uint16_t* W, const uint16_t* bias, const uint16_t* C, int M, int N, int K, WeightLayout layout) noexcept {
        const auto aligned = [](const void* p, uintptr_t n) { return reinterpret_cast<uintptr_t>(p) % n == 0; };
        if (!A || !W || !C || !aligned(A, 64) || !aligned(W, 64) || !aligned(C, 64) || !aligned(bias, 16)) return false;
        // l0_gemm_shape_ok() bounds the sizes, so no product overflows.
        const size_t m = static_cast<size_t>(M), n = static_cast<size_t>(N), k = static_cast<size_t>(K), out = m * n * 2;
        using kernels::video::detail::ranges_overlap;
        return !ranges_overlap(A, m * k * 2, C, out) && !ranges_overlap(W, kernels::video::weight_elements(layout, N, K) * 2, C, out) &&
               !ranges_overlap(bias, n * 2, C, out);
    }

    // The arguments are those of the OpenCL C kernels: (A, W, bias, C, M, N, K, act, swz).
    template <class... Args>
    bool launch(L0Kernel& kernel, const L0GemmGrid& g, const Args&... args) noexcept {
        static_assert(sizeof...(Args) == 9);
        // Up to here nothing can have been appended, so the caller may fall back.
        ze_result_t rc = kernel.set_group_size(g.local_x, g.local_y);
        if (rc != ZE_RESULT_SUCCESS) {
            state_->disabled = true;
            std::fprintf(stderr, "video l0 gemm: %s was refused before it started (0x%x); the ESIMD kernels run from here on\n", kernel.name().c_str(),
                         static_cast<unsigned>(rc));
            return false;
        }
        // Single bind+append inside kernel.launch() (avoids doubling driver calls).
        state_->pending = true;
        rc = kernel.launch(state_->handles.cl, g.groups_x, g.groups_y, 1, args...);
        if (rc != ZE_RESULT_SUCCESS) {
            failed_ = true;
            std::fprintf(stderr, "video l0 gemm: launching %s failed (0x%x)\n", kernel.name().c_str(), static_cast<unsigned>(rc));
            return false;
        }
        ++launches_;
        return true;
    }

    std::unique_ptr<State> state_;
    uint64_t launches_ = 0;
    bool failed_ = false;
};

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::video
