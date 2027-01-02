// SPDX-License-Identifier: MIT-0
/*
 * early_reduction_policy.hpp — Pure host C++20 header-only policy & oracle for
 * Early Reduction in multi-GPU TP hybrid CPU-GPU MoE inference.
 *
 * Port of the MIT-0 ISO C99 reference for arXiv:2612.28329 (Dec 17, 2026,
 * Intel Corp. — Siju Samuel) into namespace b70::early_reduction:
 *   - 64-byte host-visible CompletionWord ABI (release publish / acquire poll)
 *   - Canonical rank 0..N-1 summation (bit-identical ranks, independent of arrival)
 *   - Fail-closed NaN/Inf, FNV-1a digest, magic/version/seq/mask/status guards
 *   - Adaptive batch cutoff and Win11 WDDM <50 ms spin cap (default 50000.0 us)
 *   - Schmitt-trigger p99 tail-guard hysteresis (+3.8% p99 ITL tail protection)
 *
 * Author-reported anchors (4x Intel Arc Pro B60, SGLang; NOT Arcane B70 silicon):
 *   - Qwen3-235B-A22B FP8 (40/128 GPU experts): -3.6% TPOT @ B=1 (92% MoE AR
 *     recovery), -2.5% @ B=2, -1.5% @ B=4. Microbench: 7.4-15.1 us/layer saved
 *     (0 us from GPU-to-GPU broadcast of CPU delta). Online 0.5 req/s: -5.3% median
 *     ITL, +3.8% p99 ITL tail risk.
 *
 * Build contract: always pass -ffp-contract=off on GCC with FMA targets
 * (-march=native / -mfma) so FP32 operations are never FMA-contracted away from
 * the oracle's non-contracted reduction order. Clang honors the pragma below.
 * icpx defaults to -fp-model=fast, which may reassociate sums: pass
 * -fp-model=precise there, or canonical rank order is not guaranteed.
 *
 * Zero SYCL, zero external dependencies beyond the C++20 standard library, and
 * ZERO heap allocations (no malloc/calloc/free/new anywhere in this header).
 * Reduction outputs are committed atomically via a zero-malloc two-pass
 * verify-then-write scheme: caller output buffers remain untouched on any error.
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <type_traits>

#if defined(__clang__) || !defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace b70::early_reduction {

/* =========================================================================
 * Constants & Limits
 * ========================================================================= */
inline constexpr std::uint32_t kMaxRanks             = 16u;
inline constexpr std::uint32_t kMaxHidden            = 65536u;
inline constexpr std::uint32_t kCompletionWordMagic  = 0x41524345u; /* "ARCE" */
inline constexpr std::uint32_t kCompletionWordVersion = 1u;
inline constexpr double        kDefaultWddmSpinCapUs = 50000.0; /* <50 ms Win11 */
inline constexpr std::uint32_t kGuardWindow          = 64u; /* [MODEL_ASSUMPTION] ring window */

/* CompletionWord bitflags (flags field is uint16_t) */
inline constexpr std::uint32_t kFlagHasCpuDelta      = (1u << 0);
inline constexpr std::uint32_t kFlagFallbackSerial   = (1u << 1);
inline constexpr std::uint32_t kFlagNanGuardTrip     = (1u << 2);
inline constexpr std::uint32_t kFlagSpinTimeout      = (1u << 3);
inline constexpr std::uint32_t kFlagZeroGpuPartial   = (1u << 4);
inline constexpr std::uint32_t kFlagZeroCpuExperts   = (1u << 5);
inline constexpr std::uint32_t kFlagDenormalFlushed  = (1u << 6);
inline constexpr std::uint32_t kFlagDetRankOrder     = (1u << 7);

/* =========================================================================
 * Status & Mode (fail-closed)
 * ========================================================================= */
enum class Status : std::int32_t {
    kOk                =  0,
    kErrInvalidArg     = -1,
    kErrNonFinite      = -2,
    kErrBadMagic       = -3,
    kErrBadVersion     = -4,
    kErrBadSeq         = -5,
    kErrBadRankMask    = -6,
    kErrBadHidden      = -7,
    kErrBadDigest      = -8,
    kErrSpinTimeout    = -9,
    kErrCwStatus       = -10
};

enum class Mode : std::int32_t {
    kEarlyReduction  = 0,
    kSerialFallback  = 1
};

/* =========================================================================
 * Portable 64-byte Host-Visible Completion Word ABI
 *
 * Runtime ordering contract (producer = host CPU, consumer = each GPU rank):
 *   1. Host writes cpu_delta[0..hidden-1] into each rank's visible staging buffer.
 *   2. Host computes payload_fnv1a64 over cpu_delta and populates fields.
 *   3. Host executes release memory fence (std::atomic_thread_fence(release)
 *      or platform PCIe write-flush barrier).
 *   4. Host publishes completion word (with ready epoch / step_seq).
 *   5. GPU rank polls with acquire fence up to wddm_spin_cap_us (<50 ms on Win11).
 * ========================================================================= */
struct CompletionWord {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t flags;
    std::uint64_t step_seq;
    std::uint32_t layer_id;
    std::uint32_t rank_mask;
    std::uint32_t hidden_dim;
    std::uint32_t num_cpu_experts_done;
    std::uint64_t payload_fnv1a64;
    std::uint64_t host_ready_epoch;
    std::int32_t  status;
    std::uint32_t reserved;
    std::uint64_t pad_reserved;
};

static_assert(sizeof(CompletionWord) == 64u, "CompletionWord ABI must be exactly 64 bytes");
static_assert(offsetof(CompletionWord, step_seq) == 8u);
static_assert(offsetof(CompletionWord, payload_fnv1a64) == 32u);
static_assert(offsetof(CompletionWord, status) == 48u);
static_assert(offsetof(CompletionWord, pad_reserved) == 56u);
static_assert(std::is_trivially_copyable_v<CompletionWord>);

/* =========================================================================
 * Topology & Step Configuration
 * ========================================================================= */
struct Config {
    std::uint32_t num_ranks;                /* [1, kMaxRanks]; typical {2, 4, 6} */
    std::uint32_t hidden_dim;               /* [1, kMaxHidden] */
    std::uint32_t num_total_experts;
    std::uint32_t num_gpu_experts;          /* 0 => all-CPU case */
    std::uint32_t num_cpu_experts;          /* 0 => GPU-only case */
    std::uint32_t batch_size;
    std::uint32_t adaptive_max_batch;       /* [MODEL_ASSUMPTION] default 4 */
    std::uint32_t layer_id;
    std::uint64_t step_seq;
    std::uint64_t host_ready_epoch;
    double        wddm_spin_cap_us;
    bool          strict_deterministic_order;
    bool          flush_subnormals_ftz;
};

struct Diagnostics {
    Mode          executed_mode;
    std::uint32_t flags;
    std::uint32_t denormal_input_count;
    std::uint32_t denormal_output_count;
    std::uint32_t non_finite_count;
    std::int32_t  first_bad_source;    /* 0=none, 1=gpu_partial, 2=cpu_expert, 3=cw */
    std::int32_t  first_bad_id;
    std::uint32_t first_bad_idx;
    bool          all_ranks_bit_identical;
};

struct DiffMetrics {
    double        max_abs_err;
    double        max_rel_err;
    std::uint64_t max_ulp_f32;
    std::uint32_t worst_idx;
    std::uint32_t non_finite_mismatch_count;
};

/* =========================================================================
 * Timing Simulator & p99 Tail-Guard Policy
 * ========================================================================= */
struct TimingParams {
    double gpu_compute_us;         /* [MODEL_ASSUMPTION] GPU expert + local work */
    double gpu_ar_us;              /* [MODEL_ASSUMPTION] GPU AllReduce */
    double barrier_sync_us;        /* [MODEL_ASSUMPTION] serial host->GPU barrier */
    double host_write_per_rank_us; /* [MODEL_ASSUMPTION] PCIe BAR write / rank */
    double host_write_fixed_us;    /* [MODEL_ASSUMPTION] CW publish fixed cost */
    double fence_poll_us;          /* [MODEL_ASSUMPTION] GPU acquire-fence + poll */
    double combine_add_us;         /* [MODEL_ASSUMPTION] vector add on GPU */
    double gpu_bcast_cpu_us;       /* [MODEL_ASSUMPTION] negative control */
    double wddm_spin_cap_us;       /* 50000.0 us Win11 WDDM cap */
};

struct TimingResult {
    double serial_us;
    double early_reduction_us;
    double early_reduction_gpu_bcast_us; /* Negative control: 0 savings */
    double saved_us;
    double ar_recovery_fraction;
    bool   spin_timeout_tripped;
};

struct GuardConfig {
    double        trip_cv_threshold;             /* [MODEL_ASSUMPTION] e.g. 0.25 */
    double        recover_cv_threshold;          /* [MODEL_ASSUMPTION] e.g. 0.14 */
    double        trip_p99_ratio_threshold;      /* [MODEL_ASSUMPTION] e.g. 1.45 */
    double        recover_p99_ratio_threshold;   /* [MODEL_ASSUMPTION] e.g. 1.25 */
    std::uint32_t trip_consecutive_windows;      /* [MODEL_ASSUMPTION] e.g. 3 */
    std::uint32_t recover_consecutive_windows;   /* [MODEL_ASSUMPTION] e.g. 5 */
    std::uint32_t cooldown_steps;                /* [MODEL_ASSUMPTION] e.g. 16 */
    std::uint32_t min_samples;                   /* [MODEL_ASSUMPTION] e.g. 16 */
    std::uint32_t adaptive_max_batch;            /* [MODEL_ASSUMPTION] e.g. 4 */
};

struct TailGuard {
    GuardConfig   cfg;
    Mode          mode;
    double        samples_us[kGuardWindow];
    std::uint32_t write_idx;
    std::uint32_t count;
    std::uint32_t bad_streak;
    std::uint32_t good_streak;
    std::uint32_t cooldown_remaining;
    std::uint64_t trip_count;
    std::uint64_t recover_count;
    std::uint64_t spin_timeout_count;
    std::uint64_t forced_batch_fallback_count;
    std::uint64_t non_finite_fallback_count;
    double        last_p50_us;
    double        last_p99_us;
    double        last_cv;
    double        last_p99_ratio;
};

static_assert(std::is_trivially_copyable_v<TailGuard>);

namespace detail {

/* Bit-level classification: std::isfinite / std::fpclassify may be folded to a
 * constant under finite-math modes (icpx defaults to -fp-model=fast) or see
 * subnormals as zero under DAZ, which would silently disarm the guards. */
inline bool is_finite(float v) {
    return (std::bit_cast<std::uint32_t>(v) & 0x7F800000u) != 0x7F800000u;
}
inline bool is_finite(double v) {
    return (std::bit_cast<std::uint64_t>(v) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}
inline bool is_subnormal(float v) {
    const std::uint32_t m = std::bit_cast<std::uint32_t>(v) & 0x7FFFFFFFu;
    return m != 0u && m < 0x00800000u;
}

/* True when two byte ranges share storage (empty / null ranges never do). */
inline bool overlaps(const void* a, std::size_t a_len, const void* b, std::size_t b_len) {
    if (a == nullptr || b == nullptr || a_len == 0u || b_len == 0u) {
        return false;
    }
    const auto pa = reinterpret_cast<std::uintptr_t>(a);
    const auto pb = reinterpret_cast<std::uintptr_t>(b);
    return (pa < pb) ? (pb - pa < a_len) : (pa - pb < b_len);
}

inline std::uint32_t expected_rank_mask(std::uint32_t num_ranks) {
    if (num_ranks == 0u || num_ranks > kMaxRanks) {
        return 0u;
    }
    return (1u << num_ranks) - 1u;
}

inline float apply_ftz_f32(float v, bool ftz, std::uint32_t* flags_opt) {
    if (ftz && detail::is_subnormal(v)) {
        if (flags_opt != nullptr) {
            *flags_opt |= kFlagDenormalFlushed;
        }
        return std::copysign(0.0f, v);
    }
    return v;
}

inline double apply_ftz_f64_from_f32(float v, bool ftz) {
    if (ftz && detail::is_subnormal(v)) {
        return static_cast<double>(std::copysign(0.0f, v));
    }
    return static_cast<double>(v);
}

inline bool validate_perm(const std::uint32_t* perm, std::uint32_t n) {
    bool seen[kMaxRanks]{};
    if (perm == nullptr || n > kMaxRanks) {
        return false;
    }
    for (std::uint32_t i = 0u; i < n; ++i) {
        if (perm[i] >= n || seen[perm[i]]) {
            return false;
        }
        seen[perm[i]] = true;
    }
    return true;
}

/* A cap above 50 ms risks the Win11 WDDM watchdog, so it is rejected. */
inline bool valid_spin_cap(double cap_us) {
    return is_finite(cap_us) && cap_us > 0.0 && cap_us <= kDefaultWddmSpinCapUs;
}

inline Status validate_config(const Config* cfg,
                              const float* gpu_partials,
                              const float* cpu_experts) {
    if (cfg == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (cfg->num_ranks == 0u || cfg->num_ranks > kMaxRanks) {
        return Status::kErrInvalidArg;
    }
    if (cfg->hidden_dim == 0u || cfg->hidden_dim > kMaxHidden) {
        return Status::kErrInvalidArg;
    }
    if (cfg->num_gpu_experts > 0u && gpu_partials == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (cfg->num_cpu_experts > 0u && cpu_experts == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (cfg->batch_size == 0u) {
        return Status::kErrInvalidArg;
    }
    if (!valid_spin_cap(cfg->wddm_spin_cap_us)) {
        return Status::kErrInvalidArg;
    }
    return Status::kOk;
}

/* Outputs are written column by column while inputs are still being read, so a
 * shared buffer would corrupt the result instead of failing. */
inline bool output_aliases_inputs(const Config* cfg,
                                  const float* gpu_partials,
                                  const float* cpu_experts,
                                  const void* out,
                                  std::size_t out_bytes) {
    const std::size_t row = static_cast<std::size_t>(cfg->hidden_dim) * sizeof(float);
    return (cfg->num_gpu_experts > 0u && overlaps(out, out_bytes, gpu_partials, row * cfg->num_ranks)) ||
           (cfg->num_cpu_experts > 0u && overlaps(out, out_bytes, cpu_experts, row * cfg->num_cpu_experts));
}

inline Status scan_inputs(const Config* cfg,
                          const float* gpu_partials,
                          const float* cpu_experts,
                          Diagnostics* diag) {
    if (cfg->num_gpu_experts > 0u) {
        for (std::uint32_t r = 0u; r < cfg->num_ranks; ++r) {
            const float* row = gpu_partials + (static_cast<std::size_t>(r) * cfg->hidden_dim);
            for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
                float v = row[i];
                if (!detail::is_finite(v)) {
                    if (diag->non_finite_count == 0u) {
                        diag->first_bad_source = 1;
                        diag->first_bad_id = static_cast<std::int32_t>(r);
                        diag->first_bad_idx = i;
                    }
                    ++diag->non_finite_count;
                } else if (detail::is_subnormal(v)) {
                    ++diag->denormal_input_count;
                }
            }
        }
    }
    if (cfg->num_cpu_experts > 0u) {
        for (std::uint32_t e = 0u; e < cfg->num_cpu_experts; ++e) {
            const float* row = cpu_experts + (static_cast<std::size_t>(e) * cfg->hidden_dim);
            for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
                float v = row[i];
                if (!detail::is_finite(v)) {
                    if (diag->non_finite_count == 0u) {
                        diag->first_bad_source = 2;
                        diag->first_bad_id = static_cast<std::int32_t>(e);
                        diag->first_bad_idx = i;
                    }
                    ++diag->non_finite_count;
                } else if (detail::is_subnormal(v)) {
                    ++diag->denormal_input_count;
                }
            }
        }
    }
    if (diag->non_finite_count > 0u) {
        diag->flags |= kFlagNanGuardTrip;
        return Status::kErrNonFinite;
    }
    return Status::kOk;
}

inline constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
inline constexpr std::uint64_t kFnvPrime       = 1099511628211ULL;

inline std::uint64_t fnv1a64_update(std::uint64_t h, const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0u; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline Status completion_pack_digest(const Config* cfg,
                                     std::uint64_t digest,
                                     bool hash_payload,
                                     std::uint32_t flags,
                                     std::int32_t status,
                                     CompletionWord* out_cw) {
    if (cfg == nullptr || out_cw == nullptr) {
        return Status::kErrInvalidArg;
    }
    CompletionWord cw{};
    cw.magic = kCompletionWordMagic;
    cw.version = static_cast<std::uint16_t>(kCompletionWordVersion);
    cw.flags = static_cast<std::uint16_t>(flags & 0xFFFFu);
    cw.step_seq = cfg->step_seq;
    cw.layer_id = cfg->layer_id;
    cw.rank_mask = expected_rank_mask(cfg->num_ranks);
    cw.hidden_dim = cfg->hidden_dim;
    cw.num_cpu_experts_done = (status == static_cast<std::int32_t>(Status::kOk))
        ? cfg->num_cpu_experts : 0u;
    cw.payload_fnv1a64 = hash_payload ? digest : kFnvOffsetBasis;
    cw.host_ready_epoch = cfg->host_ready_epoch;
    cw.status = status;
    cw.reserved = 0u;
    cw.pad_reserved = 0u;
    *out_cw = cw;
    return Status::kOk;
}

/* Per-column lane accumulators (exact order, zero heap / zero scratch arrays). */
struct ColumnPair {
    float  gpu_ar_f32;
    float  cpu_delta_f32;
    double gpu_ar_f64;
    double cpu_delta_f64;
};

inline ColumnPair compute_column_lanes(const Config* cfg,
                                       const float* gpu_partials,
                                       const float* cpu_experts,
                                       const std::uint32_t* arrival_perm,
                                       std::uint32_t col,
                                       std::uint32_t* flags_io,
                                       bool* ok_out,
                                       std::uint32_t* bad_rank_out,
                                       std::uint32_t* bad_expert_out,
                                       bool* bad_is_gpu_out) {
    ColumnPair out{0.0f, 0.0f, 0.0, 0.0};
    *ok_out = false;

    /* Lane 1: GPU partials (canonical 0..N-1 unless strict mode disabled). */
    if (cfg->num_gpu_experts > 0u) {
        for (std::uint32_t step = 0u; step < cfg->num_ranks; ++step) {
            std::uint32_t r = (!cfg->strict_deterministic_order && arrival_perm != nullptr)
                ? arrival_perm[step] : step;
            float raw = gpu_partials[static_cast<std::size_t>(r) * cfg->hidden_dim + col];
            float vf = apply_ftz_f32(raw, cfg->flush_subnormals_ftz, flags_io);
            out.gpu_ar_f32 = apply_ftz_f32(out.gpu_ar_f32 + vf, cfg->flush_subnormals_ftz, flags_io);
            out.gpu_ar_f64 += static_cast<double>(vf);
            if (!detail::is_finite(out.gpu_ar_f32) || !detail::is_finite(out.gpu_ar_f64)) {
                *bad_is_gpu_out = true;
                *bad_rank_out = r;
                return out;
            }
        }
    }

    /* Lane 2: Host CPU cold experts in deterministic index order 0..M-1. */
    for (std::uint32_t e = 0u; e < cfg->num_cpu_experts; ++e) {
        float raw = cpu_experts[static_cast<std::size_t>(e) * cfg->hidden_dim + col];
        float vf = apply_ftz_f32(raw, cfg->flush_subnormals_ftz, flags_io);
        out.cpu_delta_f32 = apply_ftz_f32(out.cpu_delta_f32 + vf, cfg->flush_subnormals_ftz, flags_io);
        out.cpu_delta_f64 += static_cast<double>(vf);
        if (!detail::is_finite(out.cpu_delta_f32) || !detail::is_finite(out.cpu_delta_f64)) {
            *bad_is_gpu_out = false;
            *bad_expert_out = e;
            return out;
        }
    }
    *ok_out = true;
    return out;
}

} // namespace detail

/* =========================================================================
 * Defaults & Utilities
 * ========================================================================= */
inline void default_config(Config* cfg, std::uint32_t num_ranks, std::uint32_t hidden_dim) {
    if (cfg == nullptr) {
        return;
    }
    *cfg = Config{};
    cfg->num_ranks = num_ranks;
    cfg->hidden_dim = hidden_dim;
    cfg->num_total_experts = 128u; /* arXiv:2612.28329 Qwen3-235B/30B setup */
    cfg->num_gpu_experts = 40u;     /* paper 40/128 GPU-resident split */
    cfg->num_cpu_experts = 88u;     /* remaining cold experts on host CPU */
    cfg->batch_size = 1u;
    cfg->adaptive_max_batch = 4u;   /* [MODEL_ASSUMPTION] paper reports B=1,2,4 gains */
    cfg->layer_id = 0u;
    cfg->step_seq = 1u;
    cfg->host_ready_epoch = 1u;
    cfg->wddm_spin_cap_us = kDefaultWddmSpinCapUs;
    cfg->strict_deterministic_order = true;
    cfg->flush_subnormals_ftz = false;
}

inline Config default_config(std::uint32_t num_ranks, std::uint32_t hidden_dim) {
    Config cfg{};
    default_config(&cfg, num_ranks, hidden_dim);
    return cfg;
}

inline void default_timing_params(TimingParams* tp, std::uint32_t num_ranks) {
    if (tp == nullptr) {
        return;
    }
    *tp = TimingParams{};
    /*
     * [MODEL_ASSUMPTION] Synthetic Xe2 timing regime calibrated so that across
     * num_ranks in {2, 4, 6}, MoE AllReduce savings fall in the arXiv:2612.28329
     * microbench window (~7.4-15.1 us/layer) and ~92% AR recovery when CPU cold
     * experts dominate the critical path. NOT measured Arcane silicon telemetry.
     */
    tp->gpu_compute_us = 28.0;
    if (num_ranks <= 1u) {
        tp->gpu_ar_us = 0.0;
    } else if (num_ranks == 2u) {
        tp->gpu_ar_us = 8.4;
    } else if (num_ranks == 4u) {
        tp->gpu_ar_us = 12.6;
    } else if (num_ranks == 6u) {
        tp->gpu_ar_us = 16.4;
    } else {
        tp->gpu_ar_us = 5.0 + 1.9 * static_cast<double>(num_ranks);
    }
    tp->barrier_sync_us = 0.0;
    tp->host_write_per_rank_us = 0.14;
    tp->host_write_fixed_us = 0.25;
    tp->fence_poll_us = 0.18;
    tp->combine_add_us = 0.10;
    tp->gpu_bcast_cpu_us = tp->gpu_ar_us; /* Negative control: 0 savings */
    tp->wddm_spin_cap_us = kDefaultWddmSpinCapUs;
}

inline TimingParams default_timing_params(std::uint32_t num_ranks) {
    TimingParams tp{};
    default_timing_params(&tp, num_ranks);
    return tp;
}

inline void default_guard_config(GuardConfig* gc) {
    if (gc == nullptr) {
        return;
    }
    *gc = GuardConfig{};
    /* [MODEL_ASSUMPTION] Hysteresis thresholds guarding against +3.8% p99 ITL tail. */
    gc->trip_cv_threshold = 0.25;
    gc->recover_cv_threshold = 0.14;
    gc->trip_p99_ratio_threshold = 1.45;
    gc->recover_p99_ratio_threshold = 1.25;
    gc->trip_consecutive_windows = 3u;
    gc->recover_consecutive_windows = 5u;
    gc->cooldown_steps = 16u;
    gc->min_samples = 16u;
    gc->adaptive_max_batch = 4u;
}

inline GuardConfig default_guard_config() {
    GuardConfig gc{};
    default_guard_config(&gc);
    return gc;
}

inline std::uint64_t fnv1a64(const void* data, std::size_t len) {
    if (data == nullptr && len != 0u) {
        return 0u;
    }
    return detail::fnv1a64_update(detail::kFnvOffsetBasis, data, len);
}

namespace detail {
inline std::uint32_t float_to_ordered_key(float f) {
    std::uint32_t u = 0u;
    if (f == 0.0f) {
        f = 0.0f; /* Canonicalize -0.0f to +0.0f */
    }
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x80000000u) != 0u) {
        return 0x80000000u - (u & 0x7FFFFFFFu);
    }
    return 0x80000000u + u;
}
} // namespace detail

inline std::uint64_t ulp_distance_f32(float a, float b) {
    if (!detail::is_finite(a) || !detail::is_finite(b)) {
        /* Equal infinities are 0 ULP apart; anything else involving Inf/NaN is not comparable. */
        const std::uint32_t ua = std::bit_cast<std::uint32_t>(a);
        const bool same_inf = ua == std::bit_cast<std::uint32_t>(b) && (ua & 0x007FFFFFu) == 0u;
        return same_inf ? 0u : std::numeric_limits<std::uint64_t>::max();
    }
    std::uint32_t ka = detail::float_to_ordered_key(a);
    std::uint32_t kb = detail::float_to_ordered_key(b);
    return (ka >= kb) ? static_cast<std::uint64_t>(ka - kb)
                      : static_cast<std::uint64_t>(kb - ka);
}

/* =========================================================================
 * Host-Visible Completion Word ABI
 * ========================================================================= */
inline Status completion_pack(const Config* cfg,
                              const float* cpu_delta,
                              std::uint32_t flags,
                              std::int32_t status,
                              CompletionWord* out_cw) {
    if (cfg == nullptr || out_cw == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (cfg->hidden_dim == 0u || cfg->hidden_dim > kMaxHidden ||
        cfg->num_ranks == 0u || cfg->num_ranks > kMaxRanks) {
        return Status::kErrInvalidArg;
    }
    if (cfg->num_cpu_experts > 0u &&
        status == static_cast<std::int32_t>(Status::kOk) && cpu_delta == nullptr) {
        return Status::kErrInvalidArg;
    }
    std::uint64_t digest = detail::kFnvOffsetBasis;
    bool has_hash = false;
    if (cfg->num_cpu_experts > 0u && cpu_delta != nullptr &&
        status == static_cast<std::int32_t>(Status::kOk)) {
        digest = fnv1a64(cpu_delta, static_cast<std::size_t>(cfg->hidden_dim) * sizeof(float));
        has_hash = true;
    }
    return detail::completion_pack_digest(cfg, digest, has_hash, flags, status, out_cw);
}

inline Status completion_validate(const Config* cfg,
                                  const CompletionWord* cw,
                                  const float* cpu_delta) {
    if (cfg == nullptr || cw == nullptr ||
        cfg->num_ranks == 0u || cfg->num_ranks > kMaxRanks ||
        cfg->hidden_dim == 0u || cfg->hidden_dim > kMaxHidden ||
        cfg->batch_size == 0u || !detail::valid_spin_cap(cfg->wddm_spin_cap_us)) {
        return Status::kErrInvalidArg;
    }
    if (cw->magic != kCompletionWordMagic) {
        return Status::kErrBadMagic;
    }
    if (cw->version != kCompletionWordVersion) {
        return Status::kErrBadVersion;
    }
    if (cw->step_seq != cfg->step_seq || cw->layer_id != cfg->layer_id) {
        return Status::kErrBadSeq;
    }
    if (cw->rank_mask != detail::expected_rank_mask(cfg->num_ranks)) {
        return Status::kErrBadRankMask;
    }
    if (cw->hidden_dim != cfg->hidden_dim) {
        return Status::kErrBadHidden;
    }
    if ((cw->flags & kFlagSpinTimeout) != 0u) {
        return Status::kErrSpinTimeout;
    }
    if ((cw->flags & kFlagNanGuardTrip) != 0u) {
        return Status::kErrNonFinite;
    }
    if (cw->status != static_cast<std::int32_t>(Status::kOk)) {
        return Status::kErrCwStatus;
    }
    if (cw->num_cpu_experts_done != cfg->num_cpu_experts) {
        return Status::kErrInvalidArg;
    }
    std::uint64_t expected_digest = detail::kFnvOffsetBasis;
    if (cfg->num_cpu_experts > 0u) {
        if (cpu_delta == nullptr) {
            return Status::kErrInvalidArg;
        }
        expected_digest = fnv1a64(cpu_delta,
                                  static_cast<std::size_t>(cfg->hidden_dim) * sizeof(float));
    }
    if (cw->payload_fnv1a64 != expected_digest) {
        return Status::kErrBadDigest;
    }
    return Status::kOk;
}

/* =========================================================================
 * Reference Reductions (Serial Baseline & Early Reduction)
 *
 * Zero-malloc two-pass atomic commit: Pass 1 verifies finiteness of every
 * intermediate and result column; Pass 2 writes caller outputs only after the
 * entire Pass 1 succeeded. On any error, out_f64 / out_f32 / out_ranks_f32 are
 * completely untouched.
 * ========================================================================= */
inline Status reduce_serial_f64(const Config* cfg,
                                const float* gpu_partials,
                                const float* cpu_experts,
                                bool delta_merged_on_rank0,
                                double* out_f64,
                                Diagnostics* out_diag) {
    Diagnostics diag{};
    diag.executed_mode = Mode::kSerialFallback;
    diag.flags = kFlagFallbackSerial | kFlagDetRankOrder;

    Status rc = detail::validate_config(cfg, gpu_partials, cpu_experts);
    if (rc != Status::kOk || out_f64 == nullptr ||
        detail::output_aliases_inputs(cfg, gpu_partials, cpu_experts, out_f64,
                                      cfg->hidden_dim * sizeof(double))) {
        if (out_diag != nullptr) *out_diag = diag;
        return (rc != Status::kOk) ? rc : Status::kErrInvalidArg;
    }
    if (cfg->num_gpu_experts == 0u) diag.flags |= kFlagZeroGpuPartial;
    if (cfg->num_cpu_experts == 0u) {
        diag.flags |= kFlagZeroCpuExperts;
    } else {
        diag.flags |= kFlagHasCpuDelta;
    }
    rc = detail::scan_inputs(cfg, gpu_partials, cpu_experts, &diag);
    if (rc != Status::kOk) {
        if (out_diag != nullptr) *out_diag = diag;
        return rc;
    }

    auto compute_col = [&](std::uint32_t col, double* result) -> Status {
        double cpu_delta = 0.0;
        for (std::uint32_t e = 0u; e < cfg->num_cpu_experts; ++e) {
            float raw = cpu_experts[static_cast<std::size_t>(e) * cfg->hidden_dim + col];
            cpu_delta += detail::apply_ftz_f64_from_f32(raw, cfg->flush_subnormals_ftz);
            if (!detail::is_finite(cpu_delta)) {
                diag.non_finite_count++;
                diag.flags |= kFlagNanGuardTrip;
                diag.first_bad_source = 2;
                diag.first_bad_id = static_cast<std::int32_t>(e);
                diag.first_bad_idx = col;
                return Status::kErrNonFinite;
            }
        }
        double acc = 0.0;
        for (std::uint32_t r = 0u; r < cfg->num_ranks; ++r) {
            double g = 0.0;
            if (cfg->num_gpu_experts > 0u) {
                float raw = gpu_partials[static_cast<std::size_t>(r) * cfg->hidden_dim + col];
                g = detail::apply_ftz_f64_from_f32(raw, cfg->flush_subnormals_ftz);
            }
            acc = (delta_merged_on_rank0 && r == 0u) ? (g + cpu_delta) : (acc + g);
            if (!detail::is_finite(acc)) {
                diag.non_finite_count++;
                diag.flags |= kFlagNanGuardTrip;
                diag.first_bad_source = 1;
                diag.first_bad_id = static_cast<std::int32_t>(r);
                diag.first_bad_idx = col;
                return Status::kErrNonFinite;
            }
        }
        if (!delta_merged_on_rank0) {
            acc += cpu_delta;
            if (!detail::is_finite(acc)) {
                diag.non_finite_count++;
                diag.flags |= kFlagNanGuardTrip;
                diag.first_bad_source = 2;
                diag.first_bad_id = -1;
                diag.first_bad_idx = col;
                return Status::kErrNonFinite;
            }
        }
        *result = acc;
        return Status::kOk;
    };

    for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
        double sink = 0.0;
        rc = compute_col(i, &sink);
        if (rc != Status::kOk) {
            if (out_diag != nullptr) *out_diag = diag;
            return rc;
        }
    }
    for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
        double v = 0.0;
        (void)compute_col(i, &v);
        out_f64[i] = v;
        if (detail::is_subnormal(static_cast<float>(v))) {
            ++diag.denormal_output_count;
        }
    }
    diag.all_ranks_bit_identical = true;
    if (out_diag != nullptr) *out_diag = diag;
    return Status::kOk;
}

inline Status reduce_serial_f32(const Config* cfg,
                                const float* gpu_partials,
                                const float* cpu_experts,
                                bool delta_merged_on_rank0,
                                float* out_f32,
                                Diagnostics* out_diag) {
    Diagnostics diag{};
    diag.executed_mode = Mode::kSerialFallback;
    diag.flags = kFlagFallbackSerial | kFlagDetRankOrder;

    Status rc = detail::validate_config(cfg, gpu_partials, cpu_experts);
    if (rc != Status::kOk || out_f32 == nullptr ||
        detail::output_aliases_inputs(cfg, gpu_partials, cpu_experts, out_f32,
                                      cfg->hidden_dim * sizeof(float))) {
        if (out_diag != nullptr) *out_diag = diag;
        return (rc != Status::kOk) ? rc : Status::kErrInvalidArg;
    }
    if (cfg->num_gpu_experts == 0u) diag.flags |= kFlagZeroGpuPartial;
    if (cfg->num_cpu_experts == 0u) {
        diag.flags |= kFlagZeroCpuExperts;
    } else {
        diag.flags |= kFlagHasCpuDelta;
    }
    rc = detail::scan_inputs(cfg, gpu_partials, cpu_experts, &diag);
    if (rc != Status::kOk) {
        if (out_diag != nullptr) *out_diag = diag;
        return rc;
    }

    auto compute_col = [&](std::uint32_t col, float* result) -> Status {
        float cpu_delta = 0.0f;
        for (std::uint32_t e = 0u; e < cfg->num_cpu_experts; ++e) {
            float raw = cpu_experts[static_cast<std::size_t>(e) * cfg->hidden_dim + col];
            float v = detail::apply_ftz_f32(raw, cfg->flush_subnormals_ftz, &diag.flags);
            cpu_delta = detail::apply_ftz_f32(cpu_delta + v, cfg->flush_subnormals_ftz, &diag.flags);
            if (!detail::is_finite(cpu_delta)) {
                diag.non_finite_count++;
                diag.flags |= kFlagNanGuardTrip;
                diag.first_bad_source = 2;
                diag.first_bad_id = static_cast<std::int32_t>(e);
                diag.first_bad_idx = col;
                return Status::kErrNonFinite;
            }
        }
        float acc = 0.0f;
        for (std::uint32_t r = 0u; r < cfg->num_ranks; ++r) {
            float g = 0.0f;
            if (cfg->num_gpu_experts > 0u) {
                float raw = gpu_partials[static_cast<std::size_t>(r) * cfg->hidden_dim + col];
                g = detail::apply_ftz_f32(raw, cfg->flush_subnormals_ftz, &diag.flags);
            }
            acc = (delta_merged_on_rank0 && r == 0u)
                ? detail::apply_ftz_f32(g + cpu_delta, cfg->flush_subnormals_ftz, &diag.flags)
                : detail::apply_ftz_f32(acc + g, cfg->flush_subnormals_ftz, &diag.flags);
            if (!detail::is_finite(acc)) {
                diag.non_finite_count++;
                diag.flags |= kFlagNanGuardTrip;
                diag.first_bad_source = 1;
                diag.first_bad_id = static_cast<std::int32_t>(r);
                diag.first_bad_idx = col;
                return Status::kErrNonFinite;
            }
        }
        if (!delta_merged_on_rank0) {
            acc = detail::apply_ftz_f32(acc + cpu_delta, cfg->flush_subnormals_ftz, &diag.flags);
            if (!detail::is_finite(acc)) {
                diag.non_finite_count++;
                diag.flags |= kFlagNanGuardTrip;
                diag.first_bad_source = 2;
                diag.first_bad_id = -1;
                diag.first_bad_idx = col;
                return Status::kErrNonFinite;
            }
        }
        *result = acc;
        return Status::kOk;
    };

    for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
        float sink = 0.0f;
        rc = compute_col(i, &sink);
        if (rc != Status::kOk) {
            if (out_diag != nullptr) *out_diag = diag;
            return rc;
        }
    }
    for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
        float v = 0.0f;
        (void)compute_col(i, &v);
        out_f32[i] = v;
        if (detail::is_subnormal(v)) {
            ++diag.denormal_output_count;
        }
    }
    diag.all_ranks_bit_identical = true;
    if (out_diag != nullptr) *out_diag = diag;
    return Status::kOk;
}

inline Status consume_and_combine_f32(const Config* cfg,
                                      const float* gpu_ar_f32,
                                      const float* cpu_delta_f32,
                                      const CompletionWord* cw,
                                      float* out_ranks_f32) {
    if (cfg == nullptr || gpu_ar_f32 == nullptr || cw == nullptr || out_ranks_f32 == nullptr) {
        return Status::kErrInvalidArg;
    }
    Status rc = completion_validate(cfg, cw, cpu_delta_f32);
    if (rc != Status::kOk) {
        return rc;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(cfg->hidden_dim) * sizeof(float);
    const std::size_t out_bytes = row_bytes * cfg->num_ranks;
    if (detail::overlaps(out_ranks_f32, out_bytes, gpu_ar_f32, row_bytes) ||
        detail::overlaps(out_ranks_f32, out_bytes, cpu_delta_f32, row_bytes)) {
        return Status::kErrInvalidArg;
    }
    /* Pass 1: validate every combined value before touching out_ranks_f32. */
    for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
        float g = detail::apply_ftz_f32(gpu_ar_f32[i], cfg->flush_subnormals_ftz, nullptr);
        float c = (cfg->num_cpu_experts > 0u)
            ? detail::apply_ftz_f32(cpu_delta_f32[i], cfg->flush_subnormals_ftz, nullptr) : 0.0f;
        float sum = detail::apply_ftz_f32(g + c, cfg->flush_subnormals_ftz, nullptr);
        if (!detail::is_finite(g) || !detail::is_finite(c) || !detail::is_finite(sum)) {
            return Status::kErrNonFinite;
        }
    }
    /* Pass 2: commit identical combined vector to every rank. */
    for (std::uint32_t r = 0u; r < cfg->num_ranks; ++r) {
        float* dst = out_ranks_f32 + static_cast<std::size_t>(r) * cfg->hidden_dim;
        for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
            float g = detail::apply_ftz_f32(gpu_ar_f32[i], cfg->flush_subnormals_ftz, nullptr);
            float c = (cfg->num_cpu_experts > 0u)
                ? detail::apply_ftz_f32(cpu_delta_f32[i], cfg->flush_subnormals_ftz, nullptr) : 0.0f;
            dst[i] = detail::apply_ftz_f32(g + c, cfg->flush_subnormals_ftz, nullptr);
        }
    }
    return Status::kOk;
}

inline Status run_early_reduction(const Config* cfg,
                                  const float* gpu_partials,
                                  const float* cpu_experts,
                                  const std::uint32_t* arrival_perm,
                                  double* out_f64,
                                  float* out_ranks_f32,
                                  CompletionWord* out_cw,
                                  Diagnostics* out_diag) {
    Diagnostics diag{};
    CompletionWord cw{};

    Status rc = detail::validate_config(cfg, gpu_partials, cpu_experts);
    if (rc != Status::kOk) {
        if (out_diag != nullptr) *out_diag = diag;
        return rc;
    }
    const std::size_t ranks_bytes =
        static_cast<std::size_t>(cfg->num_ranks) * cfg->hidden_dim * sizeof(float);
    const std::size_t f64_bytes = static_cast<std::size_t>(cfg->hidden_dim) * sizeof(double);
    if ((arrival_perm != nullptr && !detail::validate_perm(arrival_perm, cfg->num_ranks)) ||
        detail::output_aliases_inputs(cfg, gpu_partials, cpu_experts, out_ranks_f32, ranks_bytes) ||
        detail::output_aliases_inputs(cfg, gpu_partials, cpu_experts, out_f64, f64_bytes) ||
        detail::overlaps(out_ranks_f32, ranks_bytes, out_f64, f64_bytes)) {
        if (out_diag != nullptr) *out_diag = diag;
        return Status::kErrInvalidArg;
    }

    bool use_serial_fallback = (cfg->num_ranks < 2u) ||
                               (cfg->num_cpu_experts == 0u) ||
                               (cfg->batch_size > cfg->adaptive_max_batch);
    diag.executed_mode = use_serial_fallback ? Mode::kSerialFallback : Mode::kEarlyReduction;
    if (use_serial_fallback) diag.flags |= kFlagFallbackSerial;
    if (cfg->strict_deterministic_order) diag.flags |= kFlagDetRankOrder;
    if (cfg->num_gpu_experts == 0u) diag.flags |= kFlagZeroGpuPartial;
    if (cfg->num_cpu_experts == 0u) {
        diag.flags |= kFlagZeroCpuExperts;
    } else {
        diag.flags |= kFlagHasCpuDelta;
    }

    auto fail_out = [&](Status status) -> Status {
        if (out_cw != nullptr) *out_cw = cw;
        if (out_diag != nullptr) *out_diag = diag;
        return status;
    };

    rc = detail::scan_inputs(cfg, gpu_partials, cpu_experts, &diag);
    if (rc != Status::kOk) {
        (void)completion_pack(cfg, nullptr, diag.flags, static_cast<std::int32_t>(rc), &cw);
        return fail_out(rc);
    }

    /* Pass 1: compute & verify all columns and accumulate FNV-1a digest of cpu_delta_f32. */
    std::uint64_t fnv_state = detail::kFnvOffsetBasis;
    for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
        bool ok = false;
        std::uint32_t bad_idx = 0u;
        bool bad_is_gpu = false;
        detail::ColumnPair cp = detail::compute_column_lanes(
            cfg, gpu_partials, cpu_experts, arrival_perm, i, &diag.flags,
            &ok, &bad_idx, &bad_idx, &bad_is_gpu);
        if (!ok) {
            diag.non_finite_count++;
            diag.flags |= kFlagNanGuardTrip;
            diag.first_bad_source = bad_is_gpu ? 1 : 2;
            diag.first_bad_id = static_cast<std::int32_t>(bad_idx);
            diag.first_bad_idx = i;
            rc = Status::kErrNonFinite;
            (void)detail::completion_pack_digest(cfg, 0u, false, diag.flags,
                                         static_cast<std::int32_t>(rc), &cw);
            return fail_out(rc);
        }
        if (cfg->num_cpu_experts > 0u) {
            fnv_state = detail::fnv1a64_update(fnv_state, &cp.cpu_delta_f32, sizeof(float));
        }
        float c = (cfg->num_cpu_experts > 0u) ? cp.cpu_delta_f32 : 0.0f;
        float sum = detail::apply_ftz_f32(cp.gpu_ar_f32 + c, cfg->flush_subnormals_ftz, &diag.flags);
        if (!detail::is_finite(sum)) {
            diag.non_finite_count++;
            diag.flags |= kFlagNanGuardTrip;
            diag.first_bad_source = 2;
            diag.first_bad_id = -1;
            diag.first_bad_idx = i;
            rc = Status::kErrNonFinite;
            (void)detail::completion_pack_digest(cfg, 0u, false, diag.flags,
                                         static_cast<std::int32_t>(rc), &cw);
            return fail_out(rc);
        }
        if (out_f64 != nullptr && !detail::is_finite(cp.gpu_ar_f64 + cp.cpu_delta_f64)) {
            diag.non_finite_count++;
            diag.flags |= kFlagNanGuardTrip;
            diag.first_bad_source = 2;
            diag.first_bad_id = -1;
            diag.first_bad_idx = i;
            rc = Status::kErrNonFinite;
            (void)detail::completion_pack_digest(cfg, 0u, false, diag.flags,
                                         static_cast<std::int32_t>(rc), &cw);
            return fail_out(rc);
        }
    }

    (void)detail::completion_pack_digest(cfg, fnv_state, cfg->num_cpu_experts > 0u,
                                 diag.flags, static_cast<std::int32_t>(Status::kOk), &cw);

    /* Pass 2: commit identical verified FP32 vector to every rank + FP64 output. */
    diag.denormal_output_count = 0u;
    for (std::uint32_t i = 0u; i < cfg->hidden_dim; ++i) {
        bool ok = false;
        std::uint32_t dummy = 0u;
        bool bad_is_gpu = false;
        detail::ColumnPair cp = detail::compute_column_lanes(
            cfg, gpu_partials, cpu_experts, arrival_perm, i, &diag.flags,
            &ok, &dummy, &dummy, &bad_is_gpu);
        float c = (cfg->num_cpu_experts > 0u) ? cp.cpu_delta_f32 : 0.0f;
        float sum = detail::apply_ftz_f32(cp.gpu_ar_f32 + c, cfg->flush_subnormals_ftz, &diag.flags);
        if (out_ranks_f32 != nullptr) {
            for (std::uint32_t r = 0u; r < cfg->num_ranks; ++r) {
                out_ranks_f32[static_cast<std::size_t>(r) * cfg->hidden_dim + i] = sum;
            }
        }
        if (out_f64 != nullptr) {
            out_f64[i] = cp.gpu_ar_f64 + cp.cpu_delta_f64;
        }
        if (detail::is_subnormal(sum)) {
            ++diag.denormal_output_count;
        }
    }
    diag.all_ranks_bit_identical = true;
    return fail_out(Status::kOk);
}

/* =========================================================================
 * Comparison Metrics
 * ========================================================================= */
inline void compare_f32_to_f64(const float* actual_f32,
                               const double* ref_f64,
                               std::uint32_t hidden_dim,
                               DiffMetrics* out_metrics) {
    if (out_metrics == nullptr) return;
    *out_metrics = DiffMetrics{};
    if (actual_f32 == nullptr || ref_f64 == nullptr || hidden_dim == 0u) return;
    for (std::uint32_t i = 0u; i < hidden_dim; ++i) {
        double a = static_cast<double>(actual_f32[i]);
        double ref = ref_f64[i];
        float ref_as_f32 = static_cast<float>(ref);
        if (!detail::is_finite(a) || !detail::is_finite(ref)) {
            out_metrics->non_finite_mismatch_count++;
            out_metrics->max_ulp_f32 = std::numeric_limits<std::uint64_t>::max();
            out_metrics->worst_idx = i;
            continue;
        }
        double abs_err = std::fabs(a - ref);
        double denom = (std::fabs(ref) > 1e-30) ? std::fabs(ref) : 1.0;
        double rel_err = abs_err / denom;
        std::uint64_t ulp = ulp_distance_f32(actual_f32[i], ref_as_f32);
        if (abs_err > out_metrics->max_abs_err) {
            out_metrics->max_abs_err = abs_err;
            out_metrics->worst_idx = i;
        }
        if (rel_err > out_metrics->max_rel_err) out_metrics->max_rel_err = rel_err;
        if (ulp > out_metrics->max_ulp_f32) {
            out_metrics->max_ulp_f32 = ulp;
            out_metrics->worst_idx = i;
        }
    }
}

inline void compare_f32(const float* a_f32,
                        const float* b_f32,
                        std::uint32_t hidden_dim,
                        DiffMetrics* out_metrics) {
    if (out_metrics == nullptr) return;
    *out_metrics = DiffMetrics{};
    if (a_f32 == nullptr || b_f32 == nullptr || hidden_dim == 0u) return;
    for (std::uint32_t i = 0u; i < hidden_dim; ++i) {
        float a = a_f32[i];
        float b = b_f32[i];
        if (!detail::is_finite(a) || !detail::is_finite(b)) {
            if (ulp_distance_f32(a, b) != 0u) {
                out_metrics->non_finite_mismatch_count++;
                out_metrics->max_ulp_f32 = std::numeric_limits<std::uint64_t>::max();
                out_metrics->worst_idx = i;
            }
            continue;
        }
        double abs_err = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        double denom = (std::fabs(static_cast<double>(b)) > 1e-30)
            ? std::fabs(static_cast<double>(b)) : 1.0;
        double rel_err = abs_err / denom;
        std::uint64_t ulp = ulp_distance_f32(a, b);
        if (abs_err > out_metrics->max_abs_err) {
            out_metrics->max_abs_err = abs_err;
            out_metrics->worst_idx = i;
        }
        if (rel_err > out_metrics->max_rel_err) out_metrics->max_rel_err = rel_err;
        if (ulp > out_metrics->max_ulp_f32) {
            out_metrics->max_ulp_f32 = ulp;
            out_metrics->worst_idx = i;
        }
    }
}

/* =========================================================================
 * Timing Simulator & p99 Tail-Guard State Machine
 * ========================================================================= */
inline Status simulate_layer_us(const Config* cfg,
                                const TimingParams* tp,
                                double cpu_expert_us,
                                double extra_fence_jitter_us,
                                TimingResult* out_res) {
    if (cfg == nullptr || tp == nullptr || out_res == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!detail::is_finite(cpu_expert_us) || cpu_expert_us < 0.0 ||
        !detail::is_finite(extra_fence_jitter_us) || extra_fence_jitter_us < 0.0) {
        return Status::kErrInvalidArg;
    }
    if (cfg->num_ranks == 0u || cfg->num_ranks > kMaxRanks ||
        !detail::valid_spin_cap(tp->wddm_spin_cap_us)) {
        return Status::kErrInvalidArg;
    }
    for (double v : {tp->gpu_compute_us, tp->gpu_ar_us, tp->barrier_sync_us,
                     tp->host_write_per_rank_us, tp->host_write_fixed_us,
                     tp->fence_poll_us, tp->combine_add_us, tp->gpu_bcast_cpu_us}) {
        if (!detail::is_finite(v) || v < 0.0) {
            return Status::kErrInvalidArg;
        }
    }

    *out_res = TimingResult{};
    double gpu_ar_eff = (cfg->num_ranks >= 2u) ? tp->gpu_ar_us : 0.0;

    if (cfg->num_cpu_experts == 0u || cfg->num_ranks < 2u) {
        double base = (tp->gpu_compute_us > cpu_expert_us) ? tp->gpu_compute_us : cpu_expert_us;
        out_res->serial_us = base + gpu_ar_eff;
        out_res->early_reduction_us = out_res->serial_us;
        out_res->early_reduction_gpu_bcast_us = out_res->serial_us;
        out_res->saved_us = 0.0;
        out_res->ar_recovery_fraction = 0.0;
        out_res->spin_timeout_tripped = false;
        return Status::kOk;
    }

    double serial_pre_ar = (tp->gpu_compute_us > cpu_expert_us) ? tp->gpu_compute_us : cpu_expert_us;
    out_res->serial_us = serial_pre_ar + tp->barrier_sync_us + gpu_ar_eff;

    double gpu_ar_done_us = tp->gpu_compute_us + gpu_ar_eff;
    double host_write_us = tp->host_write_fixed_us + (tp->host_write_per_rank_us * cfg->num_ranks);
    double cpu_ready_us = cpu_expert_us + host_write_us + tp->fence_poll_us + extra_fence_jitter_us;

    double spin_wait_us = (cpu_ready_us > gpu_ar_done_us) ? (cpu_ready_us - gpu_ar_done_us) : 0.0;
    if (spin_wait_us >= tp->wddm_spin_cap_us) {
        /* Timed out: the early AllReduce is discarded and the layer is redone
         * serially once the CPU delta exists, so a timeout never reports a saving. */
        double spin_end_us = gpu_ar_done_us + tp->wddm_spin_cap_us;
        out_res->spin_timeout_tripped = true;
        out_res->early_reduction_us =
            ((spin_end_us > cpu_ready_us) ? spin_end_us : cpu_ready_us) +
            tp->barrier_sync_us + gpu_ar_eff;
    } else {
        double er_sync = (gpu_ar_done_us > cpu_ready_us) ? gpu_ar_done_us : cpu_ready_us;
        out_res->early_reduction_us = er_sync + tp->combine_add_us;
    }

    /* Negative control (arXiv:2612.28329): GPU-to-GPU broadcast yields ~0 savings. */
    double max_ar_cpu = (gpu_ar_done_us > cpu_expert_us) ? gpu_ar_done_us : cpu_expert_us;
    out_res->early_reduction_gpu_bcast_us = max_ar_cpu + tp->gpu_bcast_cpu_us + tp->combine_add_us;

    out_res->saved_us = out_res->serial_us - out_res->early_reduction_us;
    out_res->ar_recovery_fraction = (gpu_ar_eff > 0.0) ? (out_res->saved_us / gpu_ar_eff) : 0.0;
    return Status::kOk;
}

/* A NaN threshold, inverted hysteresis band or unreachable min_samples would
 * leave the guard permanently in early reduction, so such configs are invalid. */
inline bool guard_config_valid(const GuardConfig& c) {
    return detail::is_finite(c.trip_cv_threshold) && detail::is_finite(c.recover_cv_threshold) &&
           detail::is_finite(c.trip_p99_ratio_threshold) &&
           detail::is_finite(c.recover_p99_ratio_threshold) &&
           c.recover_cv_threshold >= 0.0 && c.recover_cv_threshold < c.trip_cv_threshold &&
           c.recover_p99_ratio_threshold >= 1.0 &&
           c.recover_p99_ratio_threshold < c.trip_p99_ratio_threshold &&
           c.trip_consecutive_windows > 0u && c.recover_consecutive_windows > 0u &&
           c.min_samples > 0u && c.min_samples <= kGuardWindow;
}

/* With an invalid cfg the guard starts, and stays, in serial fallback. */
inline void tail_guard_init(TailGuard* g, const GuardConfig* cfg) {
    if (g == nullptr) return;
    std::memset(g, 0, sizeof(*g));
    if (cfg != nullptr) {
        g->cfg = *cfg;
    } else {
        default_guard_config(&g->cfg);
    }
    g->mode = guard_config_valid(g->cfg) ? Mode::kEarlyReduction : Mode::kSerialFallback;
}

namespace detail {
inline void compute_window_stats(TailGuard* g) {
    std::array<double, kGuardWindow> sorted{};
    double sum = 0.0;
    std::uint32_t n = g->count;
    if (n == 0u) {
        g->last_p50_us = 0.0;
        g->last_p99_us = 0.0;
        g->last_cv = 0.0;
        g->last_p99_ratio = 1.0;
        return;
    }
    for (std::uint32_t i = 0u; i < n; ++i) {
        sorted[i] = g->samples_us[i];
        sum += sorted[i];
    }
    std::sort(sorted.begin(), sorted.begin() + n);
    double mean = sum / static_cast<double>(n);
    double var_sum = 0.0;
    for (std::uint32_t i = 0u; i < n; ++i) {
        double d = sorted[i] - mean;
        var_sum += d * d;
    }
    double stddev = (n > 1u) ? std::sqrt(var_sum / static_cast<double>(n - 1u)) : 0.0;
    std::uint32_t idx_p50 = static_cast<std::uint32_t>((static_cast<std::uint64_t>(n - 1u) * 50u) / 100u);
    std::uint32_t idx_p99 = static_cast<std::uint32_t>((static_cast<std::uint64_t>(n - 1u) * 99u + 99u) / 100u);
    if (idx_p99 >= n) idx_p99 = n - 1u;
    g->last_p50_us = sorted[idx_p50];
    g->last_p99_us = sorted[idx_p99];
    g->last_cv = (mean > 1e-12) ? (stddev / mean) : 0.0;
    g->last_p99_ratio = (g->last_p50_us > 1e-12) ? (g->last_p99_us / g->last_p50_us) : 1.0;
}
} // namespace detail

inline Mode tail_guard_update(TailGuard* g,
                              double cpu_expert_us,
                              std::uint32_t batch_size,
                              std::uint32_t num_ranks,
                              std::uint32_t num_cpu_experts,
                              bool spin_timeout,
                              bool non_finite_tripped) {
    if (g == nullptr) {
        return Mode::kSerialFallback;
    }
    if (!guard_config_valid(g->cfg)) {
        g->mode = Mode::kSerialFallback;
        return g->mode;
    }
    if (!detail::is_finite(cpu_expert_us) || cpu_expert_us < 0.0) {
        non_finite_tripped = true;
    } else {
        g->samples_us[g->write_idx] = cpu_expert_us;
        g->write_idx = (g->write_idx + 1u) % kGuardWindow;
        if (g->count < kGuardWindow) ++g->count;
        detail::compute_window_stats(g);
    }

    /* Fail-closed hard guards (immediate fallback + cooldown reset). */
    if (non_finite_tripped || spin_timeout) {
        if (non_finite_tripped) {
            ++g->non_finite_fallback_count;
        } else {
            ++g->spin_timeout_count;
        }
        if (g->mode == Mode::kEarlyReduction) ++g->trip_count;
        g->mode = Mode::kSerialFallback;
        g->cooldown_remaining = g->cfg.cooldown_steps;
        g->bad_streak = 0u;
        g->good_streak = 0u;
        return g->mode;
    }
    if (num_ranks < 2u || num_cpu_experts == 0u) {
        g->mode = Mode::kSerialFallback;
        g->good_streak = 0u;
        g->bad_streak = 0u;
        return g->mode;
    }
    if (batch_size > g->cfg.adaptive_max_batch) {
        ++g->forced_batch_fallback_count;
        g->mode = Mode::kSerialFallback;
        g->good_streak = 0u;
        g->bad_streak = 0u;
        return g->mode;
    }
    if (g->count < g->cfg.min_samples) {
        return g->mode;
    }

    bool bad_window = (g->last_cv >= g->cfg.trip_cv_threshold) ||
                      (g->last_p99_ratio >= g->cfg.trip_p99_ratio_threshold);
    bool good_window = (g->last_cv <= g->cfg.recover_cv_threshold) &&
                       (g->last_p99_ratio <= g->cfg.recover_p99_ratio_threshold);

    if (g->mode == Mode::kEarlyReduction) {
        if (bad_window) {
            ++g->bad_streak;
            g->good_streak = 0u;
            if (g->bad_streak >= g->cfg.trip_consecutive_windows) {
                g->mode = Mode::kSerialFallback;
                ++g->trip_count;
                g->cooldown_remaining = g->cfg.cooldown_steps;
                g->bad_streak = 0u;
            }
        } else {
            g->bad_streak = 0u;
        }
    } else {
        if (g->cooldown_remaining > 0u) {
            --g->cooldown_remaining;
            g->good_streak = 0u;
        } else if (good_window) {
            ++g->good_streak;
            g->bad_streak = 0u;
            if (g->good_streak >= g->cfg.recover_consecutive_windows) {
                g->mode = Mode::kEarlyReduction;
                ++g->recover_count;
                g->good_streak = 0u;
            }
        } else {
            g->good_streak = 0u;
        }
    }
    return g->mode;
}

} // namespace b70::early_reduction
