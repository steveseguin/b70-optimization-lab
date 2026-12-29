#pragma once
// Raw, row-invariant DeepSeek 4.1 prefill. The graph owns the mode/layout
// checks (!balanced_mode, !dense_xmx_packed, verify_rows == 0, row_invariant).
// Its VerifyScope also keeps Q5_K at M=8 on the decode arithmetic.
//
// Wave-21Y: Q8_0 at M > 8 runs one single-launch tiled prefill kernel per call
// (xe2_dsv41_lossless_q8_0.hpp, 0-ULP vs M = 1) where Card-4 cold-DRAM ABBA measured
// >= 1.05x over the M = 8 slices (q8pf::min_m); otherwise, or with
// B70_DSV41_LOSSLESS_Q8_PF=0 or B70_VERIFY_CHUNK < 8, it keeps the M = 8 slices.
// B70_DSV41_PF_SLICE_Q8_ONLY (standalone Q8 tests only) drops the K-quant kernels
// and their xe2_gemv.hpp include; every Q8_0 path is the same source either way.
//
// Wave-21Z: Q6_K (wq_b, wo_b, wo_a, dual QKV, standalone wq_a) and Q5_K (sh_down,
// wo_b, wq_b, dual shexp) at M > 8 likewise run one single-launch tiled prefill kernel
// (0-ULP vs M = 1) where Card-4 cold-DRAM ABBA measured >= 1.05x over the M = 8 / 6
// slices (kpf::min_m), and Q8_0 wq_a joins q8pf. B70_DSV41_LOSSLESS_KQUANT_PF=0 or
// B70_VERIFY_CHUNK < 8 keeps the slices. wq_a (1280 x 5120) has no slice launcher here:
// when not selected the wrapper declines and the graph keeps its project_rows path.
// B70_DSV41_KQUANT_PF_STANDALONE (standalone kernel tests only) also drops
// xe2_dsv41_woa_strided.hpp (Q5_K wo_a is then rejected) and xe2_gemv.hpp.
//
// Wave-30A: the raw Q8_0 families and the Q5_K shared expert first try the register-tiled kernels of
// deepseek41_lossless_pf_fast.hpp (0-ULP vs M = 1; B70_DSV41_LL_PF_FAST=0 disables). They take the calls whose automatic
// policy would run a single launch, never a forced legacy / single mode; a decline submits nothing.
// Wave-43A: so do all Q6_K families (B70_DSV41_LL_PF_FAST_Q6K=0 disables these alone).
#include "deepseek41_bf16_dense.hpp"
#include "deepseek41_lossless_pf_fast.hpp"
#include "dispatch_m.hpp"
#include "dsv41_plan_config.hpp"
#include "dsv41_prompt_tiles.hpp"
#include "gguf.hpp"
#include "xe2_dsv41_lossless_q8_0.hpp"
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
#include "xe2_dsv41_lossless_q5k.hpp"
#include "xe2_dsv41_lossless_q6k.hpp"
#include "xe2_dsv41_lossless_shexp.hpp"
#ifndef B70_DSV41_KQUANT_PF_STANDALONE
#include "xe2_dsv41_woa_strided.hpp"
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>

namespace b70::dsv41_lossless_pf_slice {

// Single-launch Q8_0 prefill policy.
namespace q8pf {
enum class Family : int { wq_b = 0, wo_b, sh_down, wo_a, shexp, dual_qkv, wq_a, none };
enum class Mode : int { automatic = 0, legacy = 1, single = 2 };

// Smallest M at which each family measured >= 1.05x (min over two fresh Card-4
// processes, cold-DRAM ABBA vs the M = 8 slices; test_dsv41_w21y_lossless_q8_prefill_gpu).
// 0 = never selected automatically.
inline constexpr int min_m(Family f) noexcept {
    switch (f) {
        case Family::wq_b: return 16;
        case Family::wo_b: return 9;
        case Family::sh_down: return 16;
        case Family::wo_a: return 9;
        case Family::shexp: return 64;  // Wave-22F: unrolled M<=8 DualShExp ties at M=16..32, >=1.28x at M>=64
        case Family::dual_qkv: return 32;
        case Family::wq_a: return 32;  // Wave-21Z test_dsv41_w21z_lossless_kquant_prefill_gpu
        default: return 0;
    }
}

inline constexpr Family multi_family(int N, int K) noexcept {
    namespace d = dsv41_lossless_q8_0::detail;
    return N == d::nq_b && K == d::kq_b ? Family::wq_b
         : N == d::no_b && K == d::ko_b ? Family::wo_b
         : N == d::nsh && K == d::ksh ? Family::sh_down : Family::none;
}

// multi_family plus the prefill-only wq_a shape (1280 x 5120).
inline constexpr Family pf_family(int N, int K) noexcept {
    return dsv41_lossless_q8_0::detail::supported_pf_wq_a_shape(N, K) ? Family::wq_a : multi_family(N, K);
}

namespace detail {
inline Mode& mode_override() noexcept {
    static thread_local Mode mode = Mode::automatic;
    return mode;
}
inline bool env_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LOSSLESS_Q8_PF");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
}
} // namespace detail

// Thread-local A/B override for tests and probes (nests; restores on exit).
class ModeScope {
public:
    explicit ModeScope(Mode mode) noexcept : prev_(detail::mode_override()) { detail::mode_override() = mode; }
    ~ModeScope() { detail::mode_override() = prev_; }
    ModeScope(const ModeScope&) = delete;
    ModeScope& operator=(const ModeScope&) = delete;

private:
    Mode prev_;
};

// B70_VERIFY_CHUNK < 8 is the one-row A/B control: keep the M <= 8 kernels.
inline bool selected(Family f, int M) noexcept {
    if (f == Family::none || M <= 8 || verify_chunk_width() < kVerifyChunkMax) return false;
    const Mode mode = detail::mode_override();
    if (mode != Mode::automatic) return mode == Mode::single;
    const int m = min_m(f);
    return m > 8 && M >= m && detail::env_enabled();
}
} // namespace q8pf

// Single-launch Q6_K / Q5_K prefill policy (Wave-21Z), same rules as q8pf.
namespace kpf {
enum class Family : int {
    q6k_wq_b = 0, q6k_wo_b, q6k_wq_a, q6k_wo_a, q6k_dual_qkv,
    q5k_sh_down, q5k_wo_b, q5k_wq_b, q5k_shexp, q6k_engram, none
};
enum class Mode : int { automatic = 0, legacy = 1, single = 2 };

// Smallest M at which each family measured >= 1.05x (min over two fresh Card-4
// processes, cold-DRAM ABBA vs the M = 8 / 6 slices; test_dsv41_w21z_lossless_kquant_prefill_gpu).
// 0 = never selected automatically.
inline constexpr int min_m(Family f) noexcept {
    switch (f) {
        case Family::q6k_wq_b: return 16;
        case Family::q6k_wo_b: return 16;
        case Family::q6k_wq_a: return 9;
        case Family::q6k_wo_a: return 16;
        case Family::q6k_dual_qkv: return 16;
        case Family::q5k_sh_down: return 16;
        case Family::q5k_wo_b: return 16;
        case Family::q5k_wq_b: return 0;
        case Family::q5k_shexp: return 32;
        case Family::q6k_engram: return 256;
        default: return 0;
    }
}

inline constexpr Family multi_family(uint32_t type, int N, int K) noexcept {
    if (type == GGML_Q6_K)
        return N == 32768 && K == 1280 ? Family::q6k_wq_b
             : N == 25600 && K == 6144 ? Family::q6k_engram
             : N == 5120 && K == 8192 ? Family::q6k_wo_b
             : N == 1280 && K == 5120 ? Family::q6k_wq_a : Family::none;
    if (type == GGML_Q5_K)
        return N == 5120 && K == 2304 ? Family::q5k_sh_down
             : N == 5120 && K == 8192 ? Family::q5k_wo_b
             : N == 32768 && K == 1280 ? Family::q5k_wq_b : Family::none;
    return Family::none;
}

namespace detail {
inline Mode& mode_override() noexcept {
    static thread_local Mode mode = Mode::automatic;
    return mode;
}
inline bool env_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LOSSLESS_KQUANT_PF");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
}
inline bool engram_env_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LOSSLESS_ENGRAM_Q6K_PF");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
}
} // namespace detail

// Thread-local A/B override for tests and probes (nests; restores on exit).
class ModeScope {
public:
    explicit ModeScope(Mode mode) noexcept : prev_(detail::mode_override()) { detail::mode_override() = mode; }
    ~ModeScope() { detail::mode_override() = prev_; }
    ModeScope(const ModeScope&) = delete;
    ModeScope& operator=(const ModeScope&) = delete;

private:
    Mode prev_;
};

// B70_VERIFY_CHUNK < 8 is the one-row A/B control: keep the M <= 8 kernels.
inline bool selected(Family f, int M) noexcept {
    if (f == Family::none || M <= 8 || verify_chunk_width() < kVerifyChunkMax) return false;
    const Mode mode = detail::mode_override();
    if (mode != Mode::automatic) return mode == Mode::single;
    if (f == Family::q6k_engram && !detail::engram_env_enabled()) return false;
    const int m = min_m(f);
    return m > 8 && M >= m && detail::env_enabled();
}
} // namespace kpf

template<class Fn>
bool run_row_slices(int M, int cap, Fn&& fn) {
    if (M <= 0 || cap <= 0 || cap > 8) return false;
    for (int off = 0; off < M;) {
        const int s = verify_chunk_cap(std::min(M - off, cap), kVerifyChunkMax);
        if constexpr (std::is_void_v<std::invoke_result_t<Fn&, int, int>>)
            fn(off, s);
        else if (!fn(off, s))
            return false;
        off += s;
    }
    return true;
}

struct SlicePlan {
    int total_rows = 0;
    int max_slice = 0;
    const float* x = nullptr;
    float* y = nullptr;
    int x_pitch = 0, y_pitch = 0;
    float* kv = nullptr;
    int kv_pitch = 0;

    // valid_buffers checked the complete span before the first tile.
    template<class Fn>
    bool run_prefill(Fn&& launch) const {
        return dsv41_prompt_tiles::submit(total_rows, [&](size_t off, int rows) {
            return launch(x + off * x_pitch, y + off * y_pitch, kv ? kv + off * kv_pitch : nullptr, rows);
        });
    }

    // Only a rejected plan returns false. Never ask the caller to fall back
    // over already submitted rows if a kernel's contract changes.
    template<class Fn>
    bool run(Fn&& launch) const {
        return run_row_slices(total_rows, max_slice, [&](int off, int s) {
            const size_t row = size_t(off);
            if (!launch(x + row * x_pitch, y + row * y_pitch, kv ? kv + row * kv_pitch : nullptr, s))
                throw std::logic_error("DeepSeek41: validated lossless prefill slice rejected");
        });
    }
};

namespace detail {
struct Buffer {
    const void* ptr;
    size_t rows, row_bytes, alignment;
};

// Compare complete ranges, including read/read pairs. Per-slice validation
// alone misses an early output aliasing a later input. Every supported float
// pitch is a multiple of 64 bytes, so alignment holds at every row boundary.
inline bool valid_buffers(bool in_order, int M, std::initializer_list<Buffer> buffers) noexcept {
#ifdef B70_XE_LPG
    (void)in_order; (void)M; (void)buffers;
    return false;
#else
    if (!in_order || M <= 8 || !verify_mode_on()) return false;
    for (auto a = buffers.begin(); a != buffers.end(); ++a) {
        const uintptr_t start = uintptr_t(a->ptr);
        if (!start || start % a->alignment || !a->row_bytes ||
            a->rows > (UINTPTR_MAX - start) / a->row_bytes) return false;
        const uintptr_t end = start + a->rows * a->row_bytes;
        for (auto b = buffers.begin(); b != a; ++b) {
            const uintptr_t other = uintptr_t(b->ptr);
            if (other < end && start < other + b->rows * b->row_bytes) return false;
        }
    }
    return true;
#endif
}

#if !defined(B70_DSV41_PF_SLICE_Q8_ONLY) && !defined(B70_DSV41_KQUANT_PF_STANDALONE)
static_assert(dsv41_prefill_fast::woa_1launch::k == dsv41_lossless_q8_0::detail::woa_k &&
              dsv41_prefill_fast::woa_1launch::y_pitch == dsv41_lossless_q8_0::detail::woa_y_pitch &&
              dsv41_prefill_fast::woa_1launch::x_pitch == dsv41_lossless_q8_0::detail::woa_x_pitch);
#endif
inline constexpr int woa_k = dsv41_lossless_q8_0::detail::woa_k;
inline constexpr int woa_y_pitch = dsv41_lossless_q8_0::detail::woa_y_pitch;
inline constexpr int woa_x_pitch = dsv41_lossless_q8_0::detail::woa_x_pitch;

inline Buffer weight(uint32_t type, const void* ptr, int N, size_t rb) noexcept {
    return {ptr, size_t(N), rb, type == GGML_Q8_0 ? 2u : 16u};
}
inline Buffer rows(const float* ptr, int M, int pitch) noexcept {
    return {ptr, size_t(M), size_t(pitch) * sizeof(float), 64};
}
inline bool supported_type(uint32_t type, bool q8_enabled) noexcept {
    return type == GGML_Q5_K || type == GGML_Q6_K || (type == GGML_Q8_0 && q8_enabled);
}

#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
// Decode's tuned Q6_K table returns 0 for some widths, including short
// wq_b tails. R=2 is already instantiated for every M and keeps the same
// per-output lane map and accumulation order. R=4 remains selected for wo_b.
inline int q6k_rows(int N, int K, int s) noexcept {
    const int r = dsv41_lossless_q6k::detail::q6k_mr_cfg(N, K, s);
    return r ? r : 2;
}
#endif
} // namespace detail

inline SlicePlan plan_strided_woa(bool in_order, uint32_t type, const void* w, size_t rb, int K, int N,
                                  const float* attn, float* cat, int M, bool lossless_q8_mr,
                                  bool lossless_bf16_woa = false) {
#ifdef B70_DSV41_KQUANT_PF_STANDALONE
    if (type == GGML_Q5_K) return {};  // its slice launcher lives in the dropped xe2_dsv41_woa_strided.hpp
#endif
    const bool supported = detail::supported_type(type, lossless_q8_mr) ||
                           (type == GGML_BF16 && lossless_bf16_woa);
    if (!supported || K != detail::woa_k || N != detail::woa_y_pitch ||
        rb != ggml_row_bytes(type, K) ||
        !detail::valid_buffers(in_order, M, {detail::weight(type, w, N, rb),
            detail::rows(attn, M, detail::woa_x_pitch), detail::rows(cat, M, N)})) return {};
    return {M, 8, attn, cat, detail::woa_x_pitch, N};
}

inline SlicePlan plan_dual_shexp(bool in_order, uint32_t gate_type, uint32_t up_type,
                                 const void* gate, const void* up, size_t gate_rb, size_t up_rb,
                                 const float* x, float* sh_a, float limit, int M, int FF, int K,
                                 bool lossless_q8_mr) {
    if (gate_type != up_type || !(gate_type == GGML_Q5_K || (gate_type == GGML_Q8_0 && lossless_q8_mr)) ||
        FF != 2304 || K != 5120 || !(limit > 0.0f) || !std::isfinite(limit) ||
        gate_rb != ggml_row_bytes(gate_type, K) || up_rb != gate_rb ||
        !detail::valid_buffers(in_order, M, {detail::weight(gate_type, gate, FF, gate_rb),
            detail::weight(up_type, up, FF, up_rb), detail::rows(x, M, K), detail::rows(sh_a, M, FF)})) return {};
    return {M, 8, x, sh_a, K, FF};
}

inline SlicePlan plan_dual_qkv(bool in_order, uint32_t q_type, uint32_t kv_type,
                               const void* wq, const void* wkv, size_t q_rb, size_t kv_rb,
                               const float* x, float* qa, float* kv_raw, int M, int Nq, int Nkv, int K,
                               bool lossless_q8_dual_qkv = false) {
    if (q_type != kv_type || !detail::supported_type(q_type, lossless_q8_dual_qkv) ||
        Nq != 1280 || Nkv != 512 || K != 5120 || q_rb != ggml_row_bytes(q_type, K) || kv_rb != q_rb ||
        !detail::valid_buffers(in_order, M, {detail::weight(q_type, wq, Nq, q_rb),
            detail::weight(kv_type, wkv, Nkv, kv_rb), detail::rows(x, M, K),
            detail::rows(qa, M, Nq), detail::rows(kv_raw, M, Nkv)})) return {};
    return {M, q_type == GGML_Q5_K ? 6 : 8, x, qa, K, Nq, kv_raw, Nkv};
}

inline SlicePlan plan_multirow(bool in_order, uint32_t type, const void* w, size_t rb, const float* x,
                               float* y, int M, int N, int K, bool lossless_q8_mr) {
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    if (type == GGML_Q6_K && N == 25600 && K == 6144 &&
        kpf::detail::mode_override() == kpf::Mode::automatic &&
        !kpf::selected(kpf::Family::q6k_engram, M))
        return {};
#endif
    const bool supported =
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
        (type == GGML_Q5_K && dsv41_lossless_q5k::detail::supported_shape(N, K)) ||
        (type == GGML_Q6_K && dsv41_lossless_q6k::detail::supported_shape(N, K)) ||
#endif
        (type == GGML_Q8_0 && lossless_q8_mr && dsv41_lossless_q8_0::detail::supported_shape(N, K));
    if (!supported || rb != ggml_row_bytes(type, K) ||
        !detail::valid_buffers(in_order, M, {detail::weight(type, w, N, rb),
            detail::rows(x, M, K), detail::rows(y, M, N)})) return {};
    return {M, type == GGML_Q5_K ? 6 : 8, x, y, K, N};
}

// Prefill-only wq_a (1280 x 5120): Q8_0 (with the graph's lossless_q8_mr) or Q6_K, under the
// same VerifyScope / M > 8 / buffer contract as the slice plans. There is no slice launcher.
inline constexpr int wq_a_n = 1280, wq_a_k = 5120;
inline bool plan_wq_a(bool in_order, uint32_t type, const void* w, size_t rb, const float* x, float* y, int M,
                      bool lossless_q8_mr) noexcept {
    const bool supported =
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
        type == GGML_Q6_K ||
#endif
        (type == GGML_Q8_0 && lossless_q8_mr);
    return supported && rb == ggml_row_bytes(type, wq_a_k) &&
           detail::valid_buffers(in_order, M, {detail::weight(type, w, wq_a_n, rb), detail::rows(x, M, wq_a_k),
                                               detail::rows(y, M, wq_a_n)});
}

// The kernels of deepseek41_lossless_pf_fast.hpp stand in for the automatic single launches only: every A/B control of the
// kernels before them (mode overrides, their environment switches, B70_VERIFY_CHUNK < 8) keeps its meaning.
inline bool pf_fast_q8() noexcept {
    return q8pf::detail::mode_override() == q8pf::Mode::automatic && q8pf::detail::env_enabled() &&
           verify_chunk_width() >= kVerifyChunkMax;
}
inline bool pf_fast_q5k() noexcept {
    return kpf::detail::mode_override() == kpf::Mode::automatic && kpf::detail::env_enabled() &&
           verify_chunk_width() >= kVerifyChunkMax;
}
// Also the engram switch and kpf::min_m, for the family's own row count.
inline bool pf_fast_q6k(kpf::Family f, int M) noexcept { return pf_fast_q5k() && kpf::selected(f, M); }

#ifndef B70_SHARED_HOST_ONLY
[[nodiscard]] inline bool try_launch_sliced_strided_woa_lossless(
    sycl::queue& q, uint32_t type, const void* w, size_t rb, int K, int N, const float* attn,
    float* cat, int M, bool lossless_q8_mr, bool lossless_bf16_woa = false) {
    const auto plan = plan_strided_woa(q.is_in_order(), type, w, rb, K, N, attn, cat, M,
                                       lossless_q8_mr, lossless_bf16_woa);
    [[maybe_unused]] const Dsv41Plan kernel_opts = kernel_plan::dsv41_plan();
    // Nothing is submitted before the single launch accepts, so declining falls back safely.
    if (type == GGML_Q8_0 && plan.total_rows && pf_fast_q8() && dsv41_ll_pf_fast::try_q8_strided_woa(q, w, attn, cat, M))
        return true;
    if (type == GGML_Q8_0 && plan.total_rows && q8pf::selected(q8pf::Family::wo_a, M) &&
        dsv41_lossless_q8_0::try_launch_dsv41_lossless_prefill_strided_woa_q8_0(q, w, attn, cat, M))
        return true;
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    if (type == GGML_Q6_K && plan.total_rows && pf_fast_q6k(kpf::Family::q6k_wo_a, M) &&
        plan.run_prefill([&](const float* a, float* c, float*, int rows) {
            return dsv41_ll_pf_fast::try_q6k_strided_woa(q, w, a, c, rows);
        }))
        return true;
    if (type == GGML_Q6_K && plan.total_rows && kpf::selected(kpf::Family::q6k_wo_a, M) &&
        plan.run_prefill([&](const float* a, float* c, float*, int rows) {
            return dsv41_lossless_q6k::try_launch_dsv41_lossless_prefill_strided_woa_q6k(q, w, a, c, rows, kernel_opts);
        }))
        return true;
#endif
    return plan.run([&](const float* a, float* c, float*, int s) {
        if (type == GGML_BF16)
            return launch_dsv41_lossless_strided_woa_1launch_bf16(q, w, a, c, s);
        if (type == GGML_Q8_0)
            return dsv41_lossless_q8_0::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w, a, c, s, kernel_opts);
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
        if (type == GGML_Q6_K)
            return dsv41_lossless_q6k::launch_dsv41_lossless_strided_woa_1launch_q6k(q, w, a, c, s, kernel_opts);
#ifndef B70_DSV41_KQUANT_PF_STANDALONE
        return dsv41_prefill_fast::launch_dsv41_lossless_strided_woa_1launch_q5k(q, w, a, c, s, kernel_opts);
#else
        return false;
#endif
#else
        return false;
#endif
    });
}

[[nodiscard]] inline bool try_launch_sliced_dual_shexp_lossless(
    sycl::queue& q, uint32_t gate_type, uint32_t up_type, const void* gate, const void* up,
    size_t gate_rb, size_t up_rb, const float* x, float* sh_a, float limit, int M, int FF, int K,
    bool lossless_q8_mr) {
    const auto plan = plan_dual_shexp(q.is_in_order(), gate_type, up_type, gate, up, gate_rb, up_rb,
                                      x, sh_a, limit, M, FF, K, lossless_q8_mr);
    [[maybe_unused]] const Dsv41Plan kernel_opts = kernel_plan::dsv41_plan();
    if (gate_type == GGML_Q8_0 && plan.total_rows && pf_fast_q8() &&
        dsv41_ll_pf_fast::try_q8_dual_shexp(q, gate, up, x, sh_a, limit, M, FF, K))
        return true;
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    if (gate_type == GGML_Q5_K && plan.total_rows && pf_fast_q5k() &&
        dsv41_ll_pf_fast::try_q5k_dual_shexp(q, gate, up, x, sh_a, limit, M, FF, K))
        return true;
#endif
    if (gate_type == GGML_Q8_0 && plan.total_rows && q8pf::selected(q8pf::Family::shexp, M) &&
        dsv41_lossless_q8_0::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(q, gate, up, x, sh_a, limit, M, FF, K))
        return true;
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    if (gate_type == GGML_Q5_K && plan.total_rows && kpf::selected(kpf::Family::q5k_shexp, M) &&
        plan.run_prefill([&](const float* in, float* out, float*, int rows) {
            return dsv41_lossless_shexp::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(
                q, gate, up, in, out, limit, rows, FF, K, kernel_opts);
        }))
        return true;
#endif
    return plan.run([&](const float* in, float* out, float*, int s) {
        if (gate_type == GGML_Q8_0)
            return dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_shexp_q8_0(
                q, gate, up, in, out, limit, s, FF, K);
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
        return dsv41_lossless_shexp::try_launch_dsv41_lossless_dual_shexp(
            q, gate, up, in, out, limit, s, FF, K, kernel_opts);
#else
        return false;
#endif
    });
}

[[nodiscard]] inline bool try_launch_sliced_dual_qkv_lossless(
    sycl::queue& q, uint32_t q_type, uint32_t kv_type, const void* wq, const void* wkv,
    size_t q_rb, size_t kv_rb, const float* x, float* qa, float* kv_raw, int M, int Nq, int Nkv, int K,
    bool lossless_q8_dual_qkv = false) {
    const auto plan = plan_dual_qkv(q.is_in_order(), q_type, kv_type, wq, wkv, q_rb, kv_rb,
                                    x, qa, kv_raw, M, Nq, Nkv, K, lossless_q8_dual_qkv);
    [[maybe_unused]] const Dsv41Plan kernel_opts = kernel_plan::dsv41_plan();
    // Q8_0 only reaches here with lossless_q8_dual_qkv (the graph's opt-in), which
    // also moves M <= 8 to the fused lane-mapped kernel this one matches.
    if (q_type == GGML_Q8_0 && plan.total_rows && pf_fast_q8() &&
        dsv41_ll_pf_fast::try_q8_dual_qkv(q, wq, wkv, x, qa, kv_raw, M))
        return true;
    if (q_type == GGML_Q8_0 && plan.total_rows && q8pf::selected(q8pf::Family::dual_qkv, M) &&
        dsv41_lossless_q8_0::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, wq, wkv, x, qa, kv_raw, M))
        return true;
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    if (q_type == GGML_Q6_K && plan.total_rows && pf_fast_q6k(kpf::Family::q6k_dual_qkv, M) &&
        plan.run_prefill([&](const float* in, float* a, float* kv, int rows) {
            return dsv41_ll_pf_fast::try_q6k_dual_qkv(q, wq, wkv, in, a, kv, rows);
        }))
        return true;
    if (q_type == GGML_Q6_K && plan.total_rows && kpf::selected(kpf::Family::q6k_dual_qkv, M) &&
        plan.run_prefill([&](const float* in, float* a, float* kv, int rows) {
            return dsv41_lossless_q6k::try_launch_dsv41_lossless_prefill_dual_qkv_q6k(
                q, wq, wkv, in, a, kv, rows, kernel_opts);
        }))
        return true;
#endif
    return plan.run([&](const float* in, float* a, float* kv, int s) {
        if (q_type == GGML_Q8_0)
            return dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_qkv_q8_0(
                q, wq, wkv, in, a, kv, s, 0, kernel_opts);
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
        if (q_type == GGML_Q6_K)
            return dsv41_lossless_q6k::try_launch_dsv41_lossless_dual_qkv_q6k(
                q, wq, wkv, in, a, kv, s, 0, kernel_opts);
        return dsv41_lossless_q5k::try_launch_dsv41_lossless_dual_qkv(q, wq, wkv, in, a, kv, s);
#else
        return false;
#endif
    });
}

// wq_a (1280 x 5120): the single launch when selected, else decline (nothing submitted).
[[nodiscard]] inline bool try_launch_prefill_wq_a_lossless(
    sycl::queue& q, uint32_t type, const void* w, size_t rb, const float* x, float* y, int M, bool lossless_q8_mr) {
    if (!plan_wq_a(q.is_in_order(), type, w, rb, x, y, M, lossless_q8_mr)) return false;
    if (type == GGML_Q8_0 && kpf::detail::env_enabled() && pf_fast_q8() &&
        dsv41_ll_pf_fast::try_q8_multirow(q, w, x, y, M, wq_a_n, wq_a_k))
        return true;
    if (type == GGML_Q8_0)
        return kpf::detail::env_enabled() && q8pf::selected(q8pf::Family::wq_a, M) &&
               dsv41_lossless_q8_0::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, w, x, y, M);
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    const SlicePlan plan{M, 8, x, y, wq_a_k, wq_a_n};
    const Dsv41Plan kernel_opts = kernel_plan::dsv41_plan();
    if (pf_fast_q6k(kpf::Family::q6k_wq_a, M) &&
        plan.run_prefill([&](const float* in, float* out, float*, int rows) {
            return dsv41_ll_pf_fast::try_q6k_multirow(q, w, in, out, rows, wq_a_n, wq_a_k);
        }))
        return true;
    return kpf::selected(kpf::Family::q6k_wq_a, M) &&
           plan.run_prefill([&](const float* in, float* out, float*, int rows) {
               return dsv41_lossless_q6k::try_launch_dsv41_lossless_prefill_multirow_q6k(
                   q, w, in, out, rows, wq_a_n, wq_a_k, kernel_opts);
           });
#else
    return false;
#endif
}

[[nodiscard]] inline bool try_launch_sliced_multirow_lossless(
    sycl::queue& q, uint32_t type, const void* w, size_t rb, const float* x, float* y,
    int M, int N, int K, bool lossless_q8_mr) {
    if (N == wq_a_n && K == wq_a_k) return try_launch_prefill_wq_a_lossless(q, type, w, rb, x, y, M, lossless_q8_mr);
    const auto plan = plan_multirow(q.is_in_order(), type, w, rb, x, y, M, N, K, lossless_q8_mr);
    [[maybe_unused]] const Dsv41Plan kernel_opts = kernel_plan::dsv41_plan();
    if (type == GGML_Q8_0 && plan.total_rows && pf_fast_q8() && dsv41_ll_pf_fast::try_q8_multirow(q, w, x, y, M, N, K))
        return true;
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    if (type == GGML_Q5_K && plan.total_rows && pf_fast_q5k() && dsv41_ll_pf_fast::try_q5k_multirow(q, w, x, y, M, N, K))
        return true;
#endif
    if (type == GGML_Q8_0 && plan.total_rows && q8pf::selected(q8pf::multi_family(N, K), M) &&
        dsv41_lossless_q8_0::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, y, M, N, K))
        return true;
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
    if (type == GGML_Q6_K && plan.total_rows && pf_fast_q6k(kpf::multi_family(type, N, K), M) &&
        plan.run_prefill([&](const float* in, float* out, float*, int rows) {
            return dsv41_ll_pf_fast::try_q6k_multirow(q, w, in, out, rows, N, K);
        }))
        return true;
    if (plan.total_rows && kpf::selected(kpf::multi_family(type, N, K), M) &&
        plan.run_prefill([&](const float* in, float* out, float*, int rows) {
            if (type == GGML_Q6_K)
                return dsv41_lossless_q6k::try_launch_dsv41_lossless_prefill_multirow_q6k(
                    q, w, in, out, rows, N, K, kernel_opts);
            return type == GGML_Q5_K && dsv41_lossless_q5k::try_launch_dsv41_lossless_prefill_multirow_q5k(
                                            q, w, in, out, rows, N, K, kernel_opts);
        }))
        return true;
#endif
    return plan.run([&](const float* in, float* out, float*, int s) {
        if (type == GGML_Q8_0)
            return dsv41_lossless_q8_0::try_launch_dsv41_lossless_multirow_q8_0(
                q, w, in, out, s, N, K, 0, kernel_opts);
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
        if (type == GGML_Q6_K)
            return dsv41_lossless_q6k::try_launch_dsv41_lossless_multirow_q6k(
                q, w, in, out, s, N, K, detail::q6k_rows(N, K, s));
        return dsv41_lossless_q5k::try_launch_dsv41_lossless_q5k_multi_row(
            q, w, in, out, s, N, K, 0, kernel_opts);
#else
        return false;
#endif
    });
}
#endif
} // namespace b70::dsv41_lossless_pf_slice
