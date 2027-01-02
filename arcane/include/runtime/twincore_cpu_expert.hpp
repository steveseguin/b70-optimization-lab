// SPDX-License-Identifier: MIT-0
/*
 * twincore_cpu_expert.hpp — Pure host C++20 header-only reference & oracle for
 * TwinCore (arXiv:2612.28716) CPU cold-expert execution over shared
 * host-resident IKC planar Q8_0 / Q4_K slabs.
 *
 * Port of the MIT-0 ISO C99 kit twincore_cpu_expert.{h,c} into
 * namespace b70::twincore. Arithmetic order is unchanged from the kit.
 *
 * Author-reported facts (arXiv:2612.28716, Can Xiao et al., Dec 17, 2026;
 * NOT Arcane B70 silicon measurements):
 *   - Bit-for-bit identical logits vs native GPU on Qwen4-35B-A3B-FP8 and
 *     Qwen3-Omni-30B-A3B.
 *   - B=16 (15 GiB cap, FP8): 156.1 tok/s (2.10x vs GPU staging, 97.8% of
 *     non-exact hybrid, +45.78% online median).
 *   - Multi-turn shared-prefix chat (B=8, BF16): prefix reuse 114 -> 272
 *     tok/req, cutting TTFT -41.81% (1.72x).
 * arXiv:2612.37941 (Xe2 XMX numerical note): BF16/TF32 DPAS flushes subnormals
 * to zero and accumulates on dual even/odd chains; DPAS.fp16 preserves FP16
 * subnormals. This header models that order on the CPU; equality with real B70
 * DPAS output has NOT been verified.
 *
 * Every unmeasured simulator/hardware parameter is tagged [MODEL_ASSUMPTION].
 *
 * Contract:
 *   - Zero SYCL, zero heap allocation anywhere in this header.
 *   - Fail-closed: y / out_row_major / slab / view / layout / result outputs are
 *     untouched on every error. Scratch buffers (commit_scratch, ff_scratch) are
 *     caller-owned workspace and may hold partial data after an error.
 *   - Output and scratch buffers must not overlap each other, x, or the weight
 *     slab; overlap is rejected with Status::kErrInvalidArg.
 *   - Inputs must not be modified concurrently while a call is running.
 *   - Build with -ffp-contract=off on GCC; on icpx also pass -fp-model=precise
 *     (its default fast model may reassociate the reduction tree).
 *   - SwiGLU uses std::exp(float), so its last bits depend on the host libm;
 *     GEMV uses only IEEE-754 add/sub/mul and does not.
 */
#pragma once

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

namespace b70::twincore {

/* =========================================================================
 * Architecture & Layout Constants
 * ========================================================================= */
inline constexpr std::uint32_t kQ8_0BlockElems    = 32u;
inline constexpr std::uint32_t kQ4_KSblockElems   = 256u;
inline constexpr std::uint32_t kQ4_KSubblockElems = 32u;
inline constexpr std::uint32_t kQ4_KSubblocks     = 8u;
inline constexpr std::uint32_t kQ4_KQsBytes       = 128u;
inline constexpr std::uint32_t kQ4_KScalesBytes   = 12u;

/* Xe2 subgroup-16 / DPAS K-tile geometry mirrored by the deterministic tree */
inline constexpr std::uint32_t kSubgroupSize = 16u;
inline constexpr std::uint32_t kDpasKTile    = 32u;

/* IKC planar layout alignment (128 B matches Q8_0_PLANAR / WC burst lines) */
inline constexpr std::uint32_t kIkcPlaneAlign32  = 32u;
inline constexpr std::uint32_t kIkcPlaneAlign64  = 64u;
inline constexpr std::uint32_t kIkcPlaneAlign128 = 128u;
inline constexpr std::uint32_t kIkcDefaultAlign  = kIkcPlaneAlign128;

inline constexpr std::uint32_t kMaxDim           = 1048576u;
inline constexpr std::uint32_t kMaxExperts       = 65536u;
inline constexpr std::uint32_t kStackCommitElems = 128u;

inline constexpr std::uint32_t kIkcQ8_0Magic     = 0x38514B49u; /* "IKQ8" little-endian */
inline constexpr std::uint32_t kIkcQ4_KMagic     = 0x34514B49u; /* "IKQ4" little-endian */
inline constexpr std::uint32_t kIkcPlanarVersion = 1u;

/* Binary32 unit roundoff u = 2^-24 */
inline constexpr double kF32UnitRoundoff = 5.9604644775390625e-8;

/* Author-reported anchors, arXiv:2612.28716 (not Arcane measurements) */
inline constexpr double kPaperToksFp8B16          = 156.1;
inline constexpr double kPaperSpeedupVsStaging    = 2.10;
inline constexpr double kPaperPctOfNonExact       = 97.8;
inline constexpr double kPaperOnlineMedianGainPct = 45.78;
inline constexpr double kPaperPrefixReuseBefore   = 114.0;
inline constexpr double kPaperPrefixReuseAfter    = 272.0;
inline constexpr double kPaperTtftCutPct          = 41.81;
inline constexpr double kPaperTtftSpeedup         = 1.72;

static_assert(sizeof(std::size_t) == 8u, "size_t extents assume a 64-bit host");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);

/* =========================================================================
 * Status Codes (fail-closed; output buffers remain untouched on any error)
 * ========================================================================= */
enum class Status : std::int32_t {
    kOk                   =  0,
    kErrInvalidArg      = -1,
    kErrBadMagic        = -2,
    kErrBadVersion      = -3,
    kErrBadDim          = -4,
    kErrBadExpertId    = -5,
    kErrBadDtype        = -6,
    kErrBadAlignment    = -7,
    kErrTruncatedBuffer = -8,
    kErrOverlapPlanes   = -9,
    kErrSizeOverflow    = -10,
    kErrNonFinite       = -11,
    kErrSubnormal        = -12,
    kErrOverflow         = -13,
    kErrScratchTooSmall = -14
};

/* Scale plane element type */
enum class ScaleDtype : std::int32_t {
    kFp32 = 0,
    kFp16 = 1
};

/*
 * Subnormal handling policy:
 *   SubnormalPolicy::kAllowIeee         - preserve IEEE-754 subnormals
 *   SubnormalPolicy::kFtzXe2            - flush subnormals to signed zero
 *                                     (models Xe2 DPAS BF16/TF32 & IGC FTZ)
 *   SubnormalPolicy::kRejectFailClosed - return Status::kErrSubnormal without writing
 */
enum class SubnormalPolicy : std::int32_t {
    kAllowIeee         = 0,
    kFtzXe2            = 1,
    kRejectFailClosed = 2
};

/* Telemetry bitflags, written only when the call returns Status::kOk */
inline constexpr std::uint32_t kTelemFtzInput = 1u << 0;
inline constexpr std::uint32_t kTelemFtzScale = 1u << 1;
inline constexpr std::uint32_t kTelemFtzIntermediate = 1u << 2;
inline constexpr std::uint32_t kTelemSiluSaturated = 1u << 3;
inline constexpr std::uint32_t kTelemUsedTwoPass = 1u << 4;
inline constexpr std::uint32_t kTelemInPlaceVerified = 1u << 5;

struct ExecOpts {
    SubnormalPolicy subnormal_policy;
    /* Optional caller-supplied staging buffer (>= out_dim floats) for single-
     * pass atomic commit. If nullptr: uses a stack buffer for out_dim <= 128, or
     * a zero-malloc verify-then-write two-pass commit for out_dim > 128. */
    float *commit_scratch;
    std::size_t commit_scratch_len;
    /* Optional telemetry bitmask out (may be nullptr). */
    std::uint32_t *telem_flags_out;
};

/* =========================================================================
 * Shared Host-Resident IKC Planar Views (Non-Owning, Zero-Copy)
 *
 * Q8_0 planar slab layout (2 non-overlapping aligned planes):
 *   Plane 0 (qs):     std::int8_t[num_experts * out_dim * (in_dim/32) * 32]
 *   Plane 1 (scales): float or std::uint16_t[num_experts * out_dim * (in_dim/32)]
 *
 * Q4_K planar slab layout (4 non-overlapping aligned planes):
 *   Plane 0 (qs):            std::uint8_t[num_experts * out_dim * (in_dim/256) * 128]
 *   Plane 1 (scales_packed): std::uint8_t[num_experts * out_dim * (in_dim/256) * 12]
 *   Plane 2 (d):             float or std::uint16_t[num_experts * out_dim * (in_dim/256)]
 *   Plane 3 (dmin):          float or std::uint16_t[num_experts * out_dim * (in_dim/256)]
 *
 * Separating planes enables coalesced 128 B/256 B GPU loads and zero-repack
 * CPU cold-expert execution directly on the same host pages.
 * ========================================================================= */
struct Q8_0PlanarLayout {
    std::uint32_t         magic;
    std::uint32_t         version;
    std::uint32_t         num_experts;
    std::uint32_t         out_dim;
    std::uint32_t         in_dim;
    std::uint32_t         groups_per_row;
    ScaleDtype scale_dtype;
    std::uint32_t         plane_align;
    std::size_t           qs_offset;
    std::size_t           qs_bytes;
    std::size_t           scales_offset;
    std::size_t           scales_bytes;
    std::size_t           total_bytes;
};

struct Q8_0PlanarView {
    Q8_0PlanarLayout layout;
    const std::uint8_t          *slab_base;
    std::size_t                  slab_bytes;
    const std::int8_t           *qs;
    const void             *scales;
};

struct Q4_KPlanarLayout {
    std::uint32_t         magic;
    std::uint32_t         version;
    std::uint32_t         num_experts;
    std::uint32_t         out_dim;
    std::uint32_t         in_dim;
    std::uint32_t         sblocks_per_row;
    ScaleDtype scale_dtype;
    std::uint32_t         plane_align;
    std::size_t           qs_offset;
    std::size_t           qs_bytes;
    std::size_t           scales_packed_offset;
    std::size_t           scales_packed_bytes;
    std::size_t           d_offset;
    std::size_t           d_bytes;
    std::size_t           dmin_offset;
    std::size_t           dmin_bytes;
    std::size_t           total_bytes;
};

struct Q4_KPlanarView {
    Q4_KPlanarLayout layout;
    const std::uint8_t          *slab_base;
    std::size_t                  slab_bytes;
    const std::uint8_t          *qs;
    const std::uint8_t          *scales_packed;
    const void             *d;
    const void             *dmin;
};

/* Deterministic tile reduction description:
 *   Intra-tile (32 elems = 2 x SG16 lanes):
 *     even[l] = a[2*l]   * b[2*l]     (l = 0..15)
 *     odd[l]  = a[2*l+1] * b[2*l+1]   (l = 0..15)
 *     4-stage adjacent pairwise butterfly tree on even[0..15] -> tile_even
 *     4-stage adjacent pairwise butterfly tree on odd[0..15]  -> tile_odd
 *     tile_sum = tile_even + tile_odd
 *   Q8_0 epilogue per 32-elem block:
 *     tile_scaled = d_block * tile_sum
 *   Q4_K epilogue per 32-elem sub-block (no FMA contraction):
 *     tile_qdot = sg16_dual_chain(q4[0..31], x[0..31])
 *     tile_xsum = sg16_dual_chain(1.0f,      x[0..31])
 *     tile_scaled = (d_sc * tile_qdot) - (d_mn * tile_xsum)
 *   Q4_K super-block (8 sub-blocks):
 *     3-stage balanced binary tree: ((t0+t1)+(t2+t3)) + ((t4+t5)+(t6+t7))
 *   Outer row accumulation across blocks / super-blocks t = 0..T-1:
 *     acc_even += tile_val (t even), acc_odd += tile_val (t odd)
 *     row_sum = acc_even + acc_odd
 */

static_assert(std::is_trivially_copyable_v<Q8_0PlanarView>);
static_assert(std::is_trivially_copyable_v<Q4_KPlanarView>);

/* =========================================================================
 * Internal Overflow-Safe Math & Bit-Cast Helpers
 * ========================================================================= */
namespace detail {
inline std::uint32_t f32_to_bits(float v) {
    return std::bit_cast<std::uint32_t>(v);
}

inline float f32_from_bits(std::uint32_t u) {
    return std::bit_cast<float>(u);
}

inline bool f32_bits_is_non_finite(std::uint32_t u) {
    return ((u >> 23) & 0xFFu) == 0xFFu;
}

inline bool f32_bits_is_subnormal(std::uint32_t u) {
    return ((u >> 23) & 0xFFu) == 0u && (u & 0x007FFFFFu) != 0u;
}

/* Bit tests, not std::isfinite: finite-math modes may fold the latter to true. */
inline bool is_finite(float v) {
    return !f32_bits_is_non_finite(f32_to_bits(v));
}

inline bool is_finite(double v) {
    return (std::bit_cast<std::uint64_t>(v) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

inline bool mul_size(std::size_t a, std::size_t b, std::size_t *out) {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

inline bool add_size(std::size_t a, std::size_t b, std::size_t *out) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return false;
    }
    *out = a + b;
    return true;
}

inline bool is_valid_plane_align(std::uint32_t align) {
    return align == kIkcPlaneAlign32 ||
           align == kIkcPlaneAlign64 ||
           align == kIkcPlaneAlign128;
}

inline bool align_up_size(std::size_t v, std::size_t align, std::size_t *out) {
    std::size_t mask = align - 1u;
    std::size_t tmp = 0u;
    if (!add_size(v, mask, &tmp)) {
        return false;
    }
    *out = tmp & ~mask;
    return true;
}

inline bool ptr_aligned(const void *p, std::size_t align) {
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}

inline bool ranges_overlap(std::size_t a_off, std::size_t a_len,
                           std::size_t b_off, std::size_t b_len) {
    std::size_t a_end = a_off + a_len;
    std::size_t b_end = b_off + b_len;
    if (a_len == 0u || b_len == 0u) {
        return false;
    }
    return (a_off < b_end) && (b_off < a_end);
}

inline bool valid_subnormal_policy(SubnormalPolicy p) {
    return p == SubnormalPolicy::kAllowIeee ||
           p == SubnormalPolicy::kFtzXe2 ||
           p == SubnormalPolicy::kRejectFailClosed;
}

inline bool valid_scale_dtype(ScaleDtype dt) {
    return dt == ScaleDtype::kFp32 || dt == ScaleDtype::kFp16;
}

inline std::size_t scale_elem_bytes(ScaleDtype dt) {
    return (dt == ScaleDtype::kFp16) ? sizeof(std::uint16_t) : sizeof(float);
}

inline SubnormalPolicy opts_policy(const ExecOpts *opts) {
    return (opts != nullptr) ? opts->subnormal_policy : SubnormalPolicy::kAllowIeee;
}

/* Rejects non-finite values and applies the subnormal policy to one value. */
inline Status filter_f32(float v,
                         SubnormalPolicy policy,
                         std::uint32_t ftz_flag,
                         Status non_finite_err,
                         std::uint32_t *telem,
                         float *out) {
    std::uint32_t u = f32_to_bits(v);
    if (f32_bits_is_non_finite(u)) {
        return non_finite_err;
    }
    if (f32_bits_is_subnormal(u)) {
        if (policy == SubnormalPolicy::kRejectFailClosed) {
            return Status::kErrSubnormal;
        }
        if (policy == SubnormalPolicy::kFtzXe2) {
            if (telem != nullptr) {
                *telem |= ftz_flag;
            }
            *out = f32_from_bits(u & 0x80000000u);
            return Status::kOk;
        }
    }
    *out = v;
    return Status::kOk;
}

inline Status f32_mul(float a, float b,
                      SubnormalPolicy policy,
                      std::uint32_t *telem,
                      float *out) {
    float r = a * b;
    return filter_f32(r, policy, kTelemFtzIntermediate,
                      Status::kErrOverflow, telem, out);
}

inline Status f32_add(float a, float b,
                      SubnormalPolicy policy,
                      std::uint32_t *telem,
                      float *out) {
    float r = a + b;
    return filter_f32(r, policy, kTelemFtzIntermediate,
                      Status::kErrOverflow, telem, out);
}

inline Status f32_sub(float a, float b,
                      SubnormalPolicy policy,
                      std::uint32_t *telem,
                      float *out) {
    float r = a - b;
    return filter_f32(r, policy, kTelemFtzIntermediate,
                      Status::kErrOverflow, telem, out);
}
} // namespace detail

/* =========================================================================
 * IEEE-754 Binary16 Encode / Decode (Exact RNE, Pure Integer Bit Logic)
 * ========================================================================= */
inline std::uint16_t f32_to_fp16_bits(float v) {
    std::uint32_t bits = detail::f32_to_bits(v);
    std::uint16_t sign16 = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    std::int32_t  exp32 = static_cast<std::int32_t>((bits >> 23) & 0xFFu);
    std::uint32_t frac32 = bits & 0x007FFFFFu;

    if (exp32 == 0xFF) {
        if (frac32 == 0u) {
            return static_cast<std::uint16_t>(sign16 | 0x7C00u); /* +/- Inf */
        }
        return static_cast<std::uint16_t>(sign16 | 0x7E00u);     /* canonical quiet NaN */
    }

    std::int32_t exp16 = exp32 - 127 + 15;
    if (exp16 >= 31) {
        return static_cast<std::uint16_t>(sign16 | 0x7C00u);     /* overflow -> +/- Inf */
    }

    if (exp16 <= 0) {
        if (exp16 < -10) {
            return sign16;                       /* underflow -> signed zero */
        }
        std::uint32_t mant = frac32 | 0x00800000u;
        std::uint32_t shift = static_cast<std::uint32_t>(14 - exp16); /* in [14, 24] */
        std::uint32_t q = mant >> shift;
        std::uint32_t rem = mant & ((1u << shift) - 1u);
        std::uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            q += 1u;
        }
        return static_cast<std::uint16_t>(sign16 | static_cast<std::uint16_t>(q));
    }

    std::uint32_t q = frac32 >> 13;
    std::uint32_t rem = frac32 & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        q += 1u;
    }
    std::uint32_t res = (static_cast<std::uint32_t>(exp16) << 10) + q;
    return static_cast<std::uint16_t>(sign16 | static_cast<std::uint16_t>(res));
}

inline float fp16_bits_to_f32(std::uint16_t h, bool *is_subnormal_out,
                              bool *is_non_finite_out) {
    std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp  = static_cast<std::uint32_t>((h >> 10) & 0x1Fu);
    std::uint32_t mant = static_cast<std::uint32_t>(h & 0x03FFu);

    if (is_subnormal_out != nullptr) {
        *is_subnormal_out = false;
    }
    if (is_non_finite_out != nullptr) {
        *is_non_finite_out = false;
    }

    if (exp == 0x1Fu) {
        if (is_non_finite_out != nullptr) {
            *is_non_finite_out = true;
        }
        if (mant == 0u) {
            return detail::f32_from_bits(sign | 0x7F800000u);
        }
        return detail::f32_from_bits(sign | 0x7FC00000u | (mant << 13));
    }

    if (exp == 0u) {
        if (mant == 0u) {
            return detail::f32_from_bits(sign);
        }
        if (is_subnormal_out != nullptr) {
            *is_subnormal_out = true;
        }
        std::uint32_t e = 127u - 15u + 1u;
        std::uint32_t m = mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            e -= 1u;
        }
        m &= 0x03FFu;
        return detail::f32_from_bits(sign | (e << 23) | (m << 13));
    }

    return detail::f32_from_bits(sign | ((exp - 15u + 127u) << 23) | (mant << 13));
}

namespace detail {
inline Status load_scale(const void *plane,
                         std::size_t idx,
                         ScaleDtype dtype,
                         SubnormalPolicy policy,
                         std::uint32_t *telem,
                         float *out) {
    if (dtype == ScaleDtype::kFp32) {
        float v = 0.0f;
        std::memcpy(&v, static_cast<const std::uint8_t *>(plane) + idx * sizeof(float), sizeof(float));
        return filter_f32(v, policy, kTelemFtzScale,
                          Status::kErrNonFinite, telem, out);
    }
    if (dtype == ScaleDtype::kFp16) {
        std::uint16_t h = 0u;
        bool is_sub = false;
        bool is_nf = false;
        std::memcpy(&h, static_cast<const std::uint8_t *>(plane) + idx * sizeof(std::uint16_t), sizeof(std::uint16_t));
        float v = fp16_bits_to_f32(h, &is_sub, &is_nf);
        if (is_nf) {
            return Status::kErrNonFinite;
        }
        if (is_sub) {
            if (policy == SubnormalPolicy::kRejectFailClosed) {
                return Status::kErrSubnormal;
            }
            if (policy == SubnormalPolicy::kFtzXe2) {
                if (telem != nullptr) {
                    *telem |= kTelemFtzScale;
                }
                *out = f32_from_bits(static_cast<std::uint32_t>(h & 0x8000u) << 16);
                return Status::kOk;
            }
        }
        *out = v;
        return Status::kOk;
    }
    return Status::kErrBadDtype;
}

inline void store_scale(void *plane, std::size_t idx,
                        ScaleDtype dtype, float v) {
    if (dtype == ScaleDtype::kFp32) {
        std::memcpy(static_cast<std::uint8_t *>(plane) + idx * sizeof(float), &v, sizeof(float));
    } else {
        std::uint16_t h = f32_to_fp16_bits(v);
        std::memcpy(static_cast<std::uint8_t *>(plane) + idx * sizeof(std::uint16_t), &h, sizeof(std::uint16_t));
    }
}
} // namespace detail

/* =========================================================================
 * Q4_K 6-bit Packed Scale/Min Codec (GGML-compatible 12-byte layout)
 * ========================================================================= */
/* sc and mn are 6-bit (0..63); sub_idx is 0..7. Other sub-blocks keep their bits. */
inline Status q4_k_pack_scale_min(std::uint32_t sub_idx, std::uint8_t q[12],
                                  std::uint8_t sc, std::uint8_t mn) {
    if (q == nullptr || sub_idx >= kQ4_KSubblocks || sc > 63u || mn > 63u) {
        return Status::kErrInvalidArg;
    }
    if (sub_idx < 4u) {
        q[sub_idx]      = static_cast<std::uint8_t>((q[sub_idx]      & 0xC0u) | (sc & 0x3Fu));
        q[sub_idx + 4u] = static_cast<std::uint8_t>((q[sub_idx + 4u] & 0xC0u) | (mn & 0x3Fu));
    } else {
        q[sub_idx + 4u] = static_cast<std::uint8_t>((sc & 0x0Fu) | ((mn & 0x0Fu) << 4));
        q[sub_idx - 4u] = static_cast<std::uint8_t>((q[sub_idx - 4u] & 0x3Fu) | (((sc >> 4) & 0x03u) << 6));
        q[sub_idx]      = static_cast<std::uint8_t>((q[sub_idx]      & 0x3Fu) | (((mn >> 4) & 0x03u) << 6));
    }
    return Status::kOk;
}

inline Status q4_k_unpack_scale_min(std::uint32_t sub_idx, const std::uint8_t q[12],
                                    std::uint8_t *sc_out, std::uint8_t *mn_out) {
    if (q == nullptr || sc_out == nullptr || mn_out == nullptr ||
        sub_idx >= kQ4_KSubblocks) {
        return Status::kErrInvalidArg;
    }
    if (sub_idx < 4u) {
        *sc_out = static_cast<std::uint8_t>(q[sub_idx] & 0x3Fu);
        *mn_out = static_cast<std::uint8_t>(q[sub_idx + 4u] & 0x3Fu);
    } else {
        *sc_out = static_cast<std::uint8_t>((q[sub_idx + 4u] & 0x0Fu) |
                            (((q[sub_idx - 4u] >> 6) & 0x03u) << 4));
        *mn_out = static_cast<std::uint8_t>(((q[sub_idx + 4u] >> 4) & 0x0Fu) |
                            (((q[sub_idx] >> 6) & 0x03u) << 4));
    }
    return Status::kOk;
}

/* Higham forward error bound gamma_n = (n * u) / (1 - n * u) in FP64 */
inline double higham_gamma_f32(std::size_t n_ops) {
    double nu = static_cast<double>(n_ops) * kF32UnitRoundoff;
    if (nu >= 0.999) {
        return std::numeric_limits<double>::max();
    }
    return nu / (1.0 - nu);
}

/* =========================================================================
 * Planar Layout Computation & Zero-Copy Binding
 * ========================================================================= */
inline Status q8_0_planar_compute_layout(std::uint32_t num_experts,
                                         std::uint32_t out_dim,
                                         std::uint32_t in_dim,
                                         ScaleDtype scale_dtype,
                                         std::uint32_t plane_align,
                                         Q8_0PlanarLayout *out) {
    if (out == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!detail::valid_scale_dtype(scale_dtype)) {
        return Status::kErrBadDtype;
    }
    if (!detail::is_valid_plane_align(plane_align)) {
        return Status::kErrBadAlignment;
    }
    if (num_experts == 0u || num_experts > kMaxExperts) {
        return Status::kErrBadDim;
    }
    if (out_dim == 0u || out_dim > kMaxDim ||
        in_dim == 0u || in_dim > kMaxDim ||
        (in_dim % kQ8_0BlockElems) != 0u) {
        return Status::kErrBadDim;
    }

    std::uint32_t groups_per_row = in_dim / kQ8_0BlockElems;
    std::size_t n_rows = 0u;
    std::size_t n_groups = 0u;
    std::size_t qs_bytes = 0u;
    std::size_t scales_bytes = 0u;
    std::size_t scales_off = 0u;
    std::size_t total = 0u;

    if (!detail::mul_size(static_cast<std::size_t>(num_experts), static_cast<std::size_t>(out_dim), &n_rows) ||
        !detail::mul_size(n_rows, static_cast<std::size_t>(groups_per_row), &n_groups) ||
        !detail::mul_size(n_groups, kQ8_0BlockElems, &qs_bytes) ||
        !detail::mul_size(n_groups, detail::scale_elem_bytes(scale_dtype), &scales_bytes) ||
        !detail::align_up_size(qs_bytes, static_cast<std::size_t>(plane_align), &scales_off) ||
        !detail::add_size(scales_off, scales_bytes, &total) ||
        !detail::align_up_size(total, static_cast<std::size_t>(plane_align), &total)) {
        return Status::kErrSizeOverflow;
    }

    std::memset(out, 0, sizeof(*out));
    out->magic          = kIkcQ8_0Magic;
    out->version        = kIkcPlanarVersion;
    out->num_experts    = num_experts;
    out->out_dim        = out_dim;
    out->in_dim         = in_dim;
    out->groups_per_row = groups_per_row;
    out->scale_dtype    = scale_dtype;
    out->plane_align    = plane_align;
    out->qs_offset      = 0u;
    out->qs_bytes       = qs_bytes;
    out->scales_offset  = scales_off;
    out->scales_bytes   = scales_bytes;
    out->total_bytes    = total;
    return Status::kOk;
}

namespace detail {
inline Status q8_0_validate_layout_struct(const Q8_0PlanarLayout *l) {
    if (l == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (l->magic != kIkcQ8_0Magic) {
        return Status::kErrBadMagic;
    }
    if (l->version != kIkcPlanarVersion) {
        return Status::kErrBadVersion;
    }
    if (!valid_scale_dtype(l->scale_dtype)) {
        return Status::kErrBadDtype;
    }
    if (!is_valid_plane_align(l->plane_align)) {
        return Status::kErrBadAlignment;
    }
    if (l->num_experts == 0u || l->num_experts > kMaxExperts ||
        l->out_dim == 0u || l->out_dim > kMaxDim ||
        l->in_dim == 0u || l->in_dim > kMaxDim ||
        (l->in_dim % kQ8_0BlockElems) != 0u ||
        l->groups_per_row != (l->in_dim / kQ8_0BlockElems)) {
        return Status::kErrBadDim;
    }

    std::size_t n_rows = 0u, n_groups = 0u, exp_qs = 0u, exp_sc = 0u;
    if (!mul_size(static_cast<std::size_t>(l->num_experts), static_cast<std::size_t>(l->out_dim), &n_rows) ||
        !mul_size(n_rows, static_cast<std::size_t>(l->groups_per_row), &n_groups) ||
        !mul_size(n_groups, kQ8_0BlockElems, &exp_qs) ||
        !mul_size(n_groups, scale_elem_bytes(l->scale_dtype), &exp_sc)) {
        return Status::kErrSizeOverflow;
    }
    if (l->qs_bytes != exp_qs || l->scales_bytes != exp_sc) {
        return Status::kErrBadDim;
    }
    if ((l->qs_offset % l->plane_align) != 0u ||
        (l->scales_offset % l->plane_align) != 0u) {
        return Status::kErrBadAlignment;
    }

    std::size_t qs_end = 0u, sc_end = 0u;
    if (!add_size(l->qs_offset, l->qs_bytes, &qs_end) ||
        !add_size(l->scales_offset, l->scales_bytes, &sc_end)) {
        return Status::kErrSizeOverflow;
    }
    if (ranges_overlap(l->qs_offset, l->qs_bytes,
                          l->scales_offset, l->scales_bytes)) {
        return Status::kErrOverlapPlanes;
    }
    if (qs_end > l->total_bytes || sc_end > l->total_bytes) {
        return Status::kErrTruncatedBuffer;
    }
    return Status::kOk;
}
} // namespace detail

/* Zero-copy: the view points into slab_base, which must outlive it. */
inline Status q8_0_planar_bind(const Q8_0PlanarLayout *layout,
                               const void *slab_base,
                               std::size_t slab_bytes,
                               Q8_0PlanarView *view_out) {
    Status st = detail::q8_0_validate_layout_struct(layout);
    if (st != Status::kOk) {
        return st;
    }
    if (slab_base == nullptr || view_out == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!detail::ptr_aligned(slab_base, static_cast<std::size_t>(layout->plane_align))) {
        return Status::kErrBadAlignment;
    }
    if (slab_bytes < layout->total_bytes) {
        return Status::kErrTruncatedBuffer;
    }

    const std::uint8_t *base = static_cast<const std::uint8_t *>(slab_base);
    view_out->layout     = *layout;
    view_out->slab_base  = base;
    view_out->slab_bytes = slab_bytes;
    view_out->qs         = reinterpret_cast<const std::int8_t *>(base + layout->qs_offset);
    view_out->scales     = base + layout->scales_offset;
    return Status::kOk;
}

namespace detail {
inline Status q8_0_validate_view(const Q8_0PlanarView *v) {
    if (v == nullptr) {
        return Status::kErrInvalidArg;
    }
    Status st = q8_0_validate_layout_struct(&v->layout);
    if (st != Status::kOk) {
        return st;
    }
    if (v->slab_base == nullptr || v->qs == nullptr || v->scales == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!ptr_aligned(v->slab_base, static_cast<std::size_t>(v->layout.plane_align)) ||
        !ptr_aligned(v->qs, static_cast<std::size_t>(v->layout.plane_align)) ||
        !ptr_aligned(v->scales, static_cast<std::size_t>(v->layout.plane_align))) {
        return Status::kErrBadAlignment;
    }
    if (v->slab_bytes < v->layout.total_bytes) {
        return Status::kErrTruncatedBuffer;
    }
    /* Verify pointers actually reside at the declared offsets inside slab */
    if (reinterpret_cast<const std::uint8_t *>(v->qs) != v->slab_base + v->layout.qs_offset ||
        static_cast<const std::uint8_t *>(v->scales) != v->slab_base + v->layout.scales_offset) {
        return Status::kErrInvalidArg;
    }
    return Status::kOk;
}
} // namespace detail

inline Status q4_k_planar_compute_layout(std::uint32_t num_experts,
                                         std::uint32_t out_dim,
                                         std::uint32_t in_dim,
                                         ScaleDtype scale_dtype,
                                         std::uint32_t plane_align,
                                         Q4_KPlanarLayout *out) {
    if (out == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!detail::valid_scale_dtype(scale_dtype)) {
        return Status::kErrBadDtype;
    }
    if (!detail::is_valid_plane_align(plane_align)) {
        return Status::kErrBadAlignment;
    }
    if (num_experts == 0u || num_experts > kMaxExperts) {
        return Status::kErrBadDim;
    }
    if (out_dim == 0u || out_dim > kMaxDim ||
        in_dim == 0u || in_dim > kMaxDim ||
        (in_dim % kQ4_KSblockElems) != 0u) {
        return Status::kErrBadDim;
    }

    std::uint32_t sb_per_row = in_dim / kQ4_KSblockElems;
    std::size_t n_rows = 0u, n_sb = 0u;
    std::size_t qs_bytes = 0u, sp_bytes = 0u, d_bytes = 0u;
    std::size_t sp_off = 0u, d_off = 0u, dmin_off = 0u, total = 0u;
    std::size_t tmp = 0u;

    if (!detail::mul_size(static_cast<std::size_t>(num_experts), static_cast<std::size_t>(out_dim), &n_rows) ||
        !detail::mul_size(n_rows, static_cast<std::size_t>(sb_per_row), &n_sb) ||
        !detail::mul_size(n_sb, kQ4_KQsBytes, &qs_bytes) ||
        !detail::mul_size(n_sb, kQ4_KScalesBytes, &sp_bytes) ||
        !detail::mul_size(n_sb, detail::scale_elem_bytes(scale_dtype), &d_bytes) ||
        !detail::align_up_size(qs_bytes, static_cast<std::size_t>(plane_align), &sp_off) ||
        !detail::add_size(sp_off, sp_bytes, &tmp) ||
        !detail::align_up_size(tmp, static_cast<std::size_t>(plane_align), &d_off) ||
        !detail::add_size(d_off, d_bytes, &tmp) ||
        !detail::align_up_size(tmp, static_cast<std::size_t>(plane_align), &dmin_off) ||
        !detail::add_size(dmin_off, d_bytes, &tmp) ||
        !detail::align_up_size(tmp, static_cast<std::size_t>(plane_align), &total)) {
        return Status::kErrSizeOverflow;
    }

    std::memset(out, 0, sizeof(*out));
    out->magic                = kIkcQ4_KMagic;
    out->version              = kIkcPlanarVersion;
    out->num_experts          = num_experts;
    out->out_dim              = out_dim;
    out->in_dim               = in_dim;
    out->sblocks_per_row      = sb_per_row;
    out->scale_dtype          = scale_dtype;
    out->plane_align          = plane_align;
    out->qs_offset            = 0u;
    out->qs_bytes             = qs_bytes;
    out->scales_packed_offset = sp_off;
    out->scales_packed_bytes  = sp_bytes;
    out->d_offset             = d_off;
    out->d_bytes              = d_bytes;
    out->dmin_offset          = dmin_off;
    out->dmin_bytes           = d_bytes;
    out->total_bytes          = total;
    return Status::kOk;
}

namespace detail {
inline Status q4_k_validate_layout_struct(const Q4_KPlanarLayout *l) {
    if (l == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (l->magic != kIkcQ4_KMagic) {
        return Status::kErrBadMagic;
    }
    if (l->version != kIkcPlanarVersion) {
        return Status::kErrBadVersion;
    }
    if (!valid_scale_dtype(l->scale_dtype)) {
        return Status::kErrBadDtype;
    }
    if (!is_valid_plane_align(l->plane_align)) {
        return Status::kErrBadAlignment;
    }
    if (l->num_experts == 0u || l->num_experts > kMaxExperts ||
        l->out_dim == 0u || l->out_dim > kMaxDim ||
        l->in_dim == 0u || l->in_dim > kMaxDim ||
        (l->in_dim % kQ4_KSblockElems) != 0u ||
        l->sblocks_per_row != (l->in_dim / kQ4_KSblockElems)) {
        return Status::kErrBadDim;
    }

    std::size_t n_rows = 0u, n_sb = 0u, exp_qs = 0u, exp_sp = 0u, exp_d = 0u;
    if (!mul_size(static_cast<std::size_t>(l->num_experts), static_cast<std::size_t>(l->out_dim), &n_rows) ||
        !mul_size(n_rows, static_cast<std::size_t>(l->sblocks_per_row), &n_sb) ||
        !mul_size(n_sb, kQ4_KQsBytes, &exp_qs) ||
        !mul_size(n_sb, kQ4_KScalesBytes, &exp_sp) ||
        !mul_size(n_sb, scale_elem_bytes(l->scale_dtype), &exp_d)) {
        return Status::kErrSizeOverflow;
    }
    if (l->qs_bytes != exp_qs || l->scales_packed_bytes != exp_sp ||
        l->d_bytes != exp_d || l->dmin_bytes != exp_d) {
        return Status::kErrBadDim;
    }
    if ((l->qs_offset % l->plane_align) != 0u ||
        (l->scales_packed_offset % l->plane_align) != 0u ||
        (l->d_offset % l->plane_align) != 0u ||
        (l->dmin_offset % l->plane_align) != 0u) {
        return Status::kErrBadAlignment;
    }

    std::size_t offs[4] = { l->qs_offset, l->scales_packed_offset,
                       l->d_offset, l->dmin_offset };
    std::size_t lens[4] = { l->qs_bytes, l->scales_packed_bytes,
                       l->d_bytes, l->dmin_bytes };
    for (int i = 0; i < 4; ++i) {
        std::size_t end = 0u;
        if (!add_size(offs[i], lens[i], &end)) {
            return Status::kErrSizeOverflow;
        }
        if (end > l->total_bytes) {
            return Status::kErrTruncatedBuffer;
        }
        for (int j = i + 1; j < 4; ++j) {
            std::size_t end_j = 0u;
            if (!add_size(offs[j], lens[j], &end_j)) {
                return Status::kErrSizeOverflow;
            }
            if (ranges_overlap(offs[i], lens[i], offs[j], lens[j])) {
                return Status::kErrOverlapPlanes;
            }
        }
    }
    return Status::kOk;
}
} // namespace detail

/* Zero-copy: the view points into slab_base, which must outlive it. */
inline Status q4_k_planar_bind(const Q4_KPlanarLayout *layout,
                               const void *slab_base,
                               std::size_t slab_bytes,
                               Q4_KPlanarView *view_out) {
    Status st = detail::q4_k_validate_layout_struct(layout);
    if (st != Status::kOk) {
        return st;
    }
    if (slab_base == nullptr || view_out == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!detail::ptr_aligned(slab_base, static_cast<std::size_t>(layout->plane_align))) {
        return Status::kErrBadAlignment;
    }
    if (slab_bytes < layout->total_bytes) {
        return Status::kErrTruncatedBuffer;
    }

    const std::uint8_t *base = static_cast<const std::uint8_t *>(slab_base);
    view_out->layout        = *layout;
    view_out->slab_base     = base;
    view_out->slab_bytes    = slab_bytes;
    view_out->qs            = base + layout->qs_offset;
    view_out->scales_packed = base + layout->scales_packed_offset;
    view_out->d             = base + layout->d_offset;
    view_out->dmin          = base + layout->dmin_offset;
    return Status::kOk;
}

namespace detail {
inline Status q4_k_validate_view(const Q4_KPlanarView *v) {
    if (v == nullptr) {
        return Status::kErrInvalidArg;
    }
    Status st = q4_k_validate_layout_struct(&v->layout);
    if (st != Status::kOk) {
        return st;
    }
    if (v->slab_base == nullptr || v->qs == nullptr || v->scales_packed == nullptr ||
        v->d == nullptr || v->dmin == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!ptr_aligned(v->slab_base, static_cast<std::size_t>(v->layout.plane_align)) ||
        !ptr_aligned(v->qs, static_cast<std::size_t>(v->layout.plane_align)) ||
        !ptr_aligned(v->scales_packed, static_cast<std::size_t>(v->layout.plane_align)) ||
        !ptr_aligned(v->d, static_cast<std::size_t>(v->layout.plane_align)) ||
        !ptr_aligned(v->dmin, static_cast<std::size_t>(v->layout.plane_align))) {
        return Status::kErrBadAlignment;
    }
    if (v->slab_bytes < v->layout.total_bytes) {
        return Status::kErrTruncatedBuffer;
    }
    if (v->qs != v->slab_base + v->layout.qs_offset ||
        v->scales_packed != v->slab_base + v->layout.scales_packed_offset ||
        static_cast<const std::uint8_t *>(v->d) != v->slab_base + v->layout.d_offset ||
        static_cast<const std::uint8_t *>(v->dmin) != v->slab_base + v->layout.dmin_offset) {
        return Status::kErrInvalidArg;
    }
    return Status::kOk;
}

struct MemRange {
    const void *ptr;
    std::size_t bytes;
    bool        written;
};

/* False if any written range shares storage with another range. Read-only ranges
 * may overlap (gate/up/down commonly live in one slab). Null ranges are skipped. */
inline bool writes_disjoint(std::initializer_list<MemRange> ranges) {
    for (const MemRange *a = ranges.begin(); a != ranges.end(); ++a) {
        for (const MemRange *b = a + 1; b != ranges.end(); ++b) {
            if ((!a->written && !b->written) || a->ptr == nullptr || b->ptr == nullptr ||
                a->bytes == 0u || b->bytes == 0u) {
                continue;
            }
            const auto pa = reinterpret_cast<std::uintptr_t>(a->ptr);
            const auto pb = reinterpret_cast<std::uintptr_t>(b->ptr);
            if ((pa < pb) ? (pb - pa < a->bytes) : (pa - pb < b->bytes)) {
                return false;
            }
        }
    }
    return true;
}

/* Runs fn(row, commit) for every row with commit=false, then again with
 * commit=true. fn may write outputs only when commit is set, so a failure on any
 * row leaves the outputs untouched without a staging allocation. */
template <class RowFn>
inline Status verify_then_commit(std::uint32_t rows, RowFn &&fn) {
    for (bool commit : {false, true}) {
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const Status st = fn(r, commit);
            if (st != Status::kOk) {
                return st;
            }
        }
    }
    return Status::kOk;
}

/* Publishes n computed rows to y atomically: via commit_scratch when supplied,
 * a stack buffer for n <= kStackCommitElems, else verify-then-commit. */
template <class RowFn>
inline Status commit_rows(std::uint32_t n, const ExecOpts *opts, std::uint32_t *telem,
                          float *y, RowFn &&row_value) {
    float stack[kStackCommitElems];
    float *staging = (opts != nullptr && opts->commit_scratch != nullptr) ? opts->commit_scratch
                   : (n <= kStackCommitElems) ? stack : nullptr;
    if (staging == nullptr) {
        *telem |= kTelemUsedTwoPass;
        return verify_then_commit(n, [&](std::uint32_t r, bool commit) -> Status {
            float v = 0.0f;
            const Status st = row_value(r, &v);
            if (st == Status::kOk && commit) {
                y[r] = v;
            }
            return st;
        });
    }
    for (std::uint32_t r = 0u; r < n; ++r) {
        const Status st = row_value(r, &staging[r]);
        if (st != Status::kOk) {
            return st;
        }
    }
    std::memcpy(y, staging, static_cast<std::size_t>(n) * sizeof(float));
    return Status::kOk;
}

inline Status check_commit_scratch(const ExecOpts *opts, std::uint32_t n) {
    return (opts != nullptr && opts->commit_scratch != nullptr &&
            opts->commit_scratch_len < static_cast<std::size_t>(n))
        ? Status::kErrScratchTooSmall : Status::kOk;
}

/* Only the first n floats of commit_scratch are ever written. */
inline MemRange scratch_range(const ExecOpts *opts, std::uint32_t n) {
    return MemRange{(opts != nullptr) ? opts->commit_scratch : nullptr,
                    static_cast<std::size_t>(n) * sizeof(float), true};
}

template <class View>
inline MemRange slab_range(const View *v) {
    return MemRange{v->slab_base, v->layout.total_bytes, false};
}
} // namespace detail

/* =========================================================================
 * Quantize & Dequantize Helpers
 * ========================================================================= */
namespace detail {
inline std::int8_t round_clamp_i8(float x) {
    float r = (x >= 0.0f) ? std::floor(x + 0.5f) : std::ceil(x - 0.5f);
    if (r > 127.0f) {
        return 127;
    }
    if (r < -127.0f) {
        return -127;
    }
    return static_cast<std::int8_t>(r);
}

inline std::uint8_t round_clamp_u(float x, std::uint8_t max_val) {
    if (x <= 0.0f) {
        return 0u;
    }
    float r = std::floor(x + 0.5f);
    if (r >= static_cast<float>(max_val)) {
        return max_val;
    }
    return static_cast<std::uint8_t>(r);
}

/* Scale for one 32-element block as it will be stored; false if it overflows. */
inline bool q8_0_block_scale(const float *blk, ScaleDtype dtype, float *d_out) {
    float max_abs = 0.0f;
    for (std::uint32_t k = 0u; k < kQ8_0BlockElems; ++k) {
        const float av = std::fabs(blk[k]);
        if (av > max_abs) {
            max_abs = av;
        }
    }
    float d = max_abs / 127.0f;
    if (dtype == ScaleDtype::kFp16) {
        d = fp16_bits_to_f32(f32_to_fp16_bits(d), nullptr, nullptr);
    }
    *d_out = d;
    return is_finite(d);
}

struct Q4_KBlockScales {
    float scales_f[kQ4_KSubblocks];
    float mins_f[kQ4_KSubblocks];
    float d_eff;
    float dm_eff;
};

/* Scales for one 256-element super-block; false if any of them overflows. */
inline bool q4_k_block_scales(const float *src, ScaleDtype dtype, Q4_KBlockScales *out) {
    float max_scale = 0.0f;
    float max_min = 0.0f;
    for (std::uint32_t s = 0u; s < kQ4_KSubblocks; ++s) {
        const float *sub = src + static_cast<std::size_t>(s) * kQ4_KSubblockElems;
        float smin = 0.0f;
        float smax = 0.0f;
        for (std::uint32_t k = 0u; k < kQ4_KSubblockElems; ++k) {
            if (sub[k] < smin) {
                smin = sub[k];
            }
            if (sub[k] > smax) {
                smax = sub[k];
            }
        }
        out->mins_f[s]   = -smin; /* >= 0 */
        out->scales_f[s] = (smax - smin) / 15.0f;
        if (out->scales_f[s] > max_scale) {
            max_scale = out->scales_f[s];
        }
        if (out->mins_f[s] > max_min) {
            max_min = out->mins_f[s];
        }
    }
    out->d_eff = max_scale / 63.0f;
    out->dm_eff = max_min / 63.0f;
    if (dtype == ScaleDtype::kFp16) {
        out->d_eff  = fp16_bits_to_f32(f32_to_fp16_bits(out->d_eff), nullptr, nullptr);
        out->dm_eff = fp16_bits_to_f32(f32_to_fp16_bits(out->dm_eff), nullptr, nullptr);
    }
    return is_finite(out->d_eff) && is_finite(out->dm_eff);
}
} // namespace detail

inline Status q8_0_planar_quantize_expert(const Q8_0PlanarLayout *layout,
                                          void *slab_base,
                                          std::size_t slab_bytes,
                                          std::uint32_t expert_id,
                                          const float *weights_row_major) {
    Status st = detail::q8_0_validate_layout_struct(layout);
    if (st != Status::kOk) {
        return st;
    }
    if (slab_base == nullptr || weights_row_major == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!detail::ptr_aligned(slab_base, static_cast<std::size_t>(layout->plane_align))) {
        return Status::kErrBadAlignment;
    }
    if (slab_bytes < layout->total_bytes) {
        return Status::kErrTruncatedBuffer;
    }
    if (expert_id >= layout->num_experts) {
        return Status::kErrBadExpertId;
    }

    std::size_t total_elems = static_cast<std::size_t>(layout->out_dim) * layout->in_dim;
    for (std::size_t i = 0u; i < total_elems; ++i) {
        if (!detail::is_finite(weights_row_major[i])) {
            return Status::kErrNonFinite;
        }
    }
    if (!detail::writes_disjoint({{weights_row_major, total_elems * sizeof(float), false},
                                  {slab_base, layout->total_bytes, true}})) {
        return Status::kErrInvalidArg;
    }
    /* Check every block before the first slab write. */
    for (std::size_t off = 0u; off < total_elems; off += kQ8_0BlockElems) {
        float d = 0.0f;
        if (!detail::q8_0_block_scale(weights_row_major + off, layout->scale_dtype, &d)) {
            return Status::kErrOverflow;
        }
    }

    std::uint8_t *base = static_cast<std::uint8_t *>(slab_base);
    std::int8_t  *qs_plane = reinterpret_cast<std::int8_t *>(base + layout->qs_offset);
    void    *sc_plane = base + layout->scales_offset;
    std::size_t g_base = static_cast<std::size_t>(expert_id) * layout->out_dim * static_cast<std::size_t>(layout->groups_per_row);

    for (std::uint32_t r = 0u; r < layout->out_dim; ++r) {
        const float *row = weights_row_major + static_cast<std::size_t>(r) * layout->in_dim;
        for (std::uint32_t g = 0u; g < layout->groups_per_row; ++g) {
            const float *blk = row + static_cast<std::size_t>(g) * kQ8_0BlockElems;
            float d_eff = 0.0f;
            (void)detail::q8_0_block_scale(blk, layout->scale_dtype, &d_eff);
            std::size_t gidx = g_base + static_cast<std::size_t>(r) * layout->groups_per_row + static_cast<std::size_t>(g);
            detail::store_scale(sc_plane, gidx, layout->scale_dtype, d_eff);
            std::int8_t *q_dst = qs_plane + gidx * kQ8_0BlockElems;
            if (d_eff == 0.0f) {
                std::memset(q_dst, 0, kQ8_0BlockElems);
            } else {
                for (std::uint32_t k = 0u; k < kQ8_0BlockElems; ++k) {
                    q_dst[k] = detail::round_clamp_i8(blk[k] / d_eff);
                }
            }
        }
    }
    return Status::kOk;
}

inline Status q8_0_planar_dequantize_expert(const Q8_0PlanarView *view,
                                            std::uint32_t expert_id,
                                            SubnormalPolicy policy,
                                            float *out_row_major,
                                            std::size_t out_elems) {
    Status st = detail::q8_0_validate_view(view);
    if (st != Status::kOk) {
        return st;
    }
    if (!detail::valid_subnormal_policy(policy) || out_row_major == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (expert_id >= view->layout.num_experts) {
        return Status::kErrBadExpertId;
    }
    std::size_t need = static_cast<std::size_t>(view->layout.out_dim) * static_cast<std::size_t>(view->layout.in_dim);
    if (out_elems < need) {
        return Status::kErrTruncatedBuffer;
    }

    std::size_t g_base = static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(view->layout.out_dim) *
                    static_cast<std::size_t>(view->layout.groups_per_row);
    if (!detail::writes_disjoint({{out_row_major, need * sizeof(float), true},
                                  detail::slab_range(view)})) {
        return Status::kErrInvalidArg;
    }

    return detail::verify_then_commit(view->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        float *row = out_row_major + static_cast<std::size_t>(r) * static_cast<std::size_t>(view->layout.in_dim);
        for (std::uint32_t g = 0u; g < view->layout.groups_per_row; ++g) {
            std::size_t gidx = g_base + static_cast<std::size_t>(r) * static_cast<std::size_t>(view->layout.groups_per_row) + static_cast<std::size_t>(g);
            float d = 0.0f;
            st = detail::load_scale(view->scales, gidx, view->layout.scale_dtype, policy, nullptr, &d);
            if (st != Status::kOk) {
                return st;
            }
            const std::int8_t *q = view->qs + gidx * kQ8_0BlockElems;
            for (std::uint32_t k = 0u; k < kQ8_0BlockElems; ++k) {
                float w = 0.0f;
                st = detail::f32_mul(static_cast<float>(q[k]), d, policy, nullptr, &w);
                if (st != Status::kOk) {
                    return st;
                }
                if (commit) {
                    row[static_cast<std::size_t>(g) * kQ8_0BlockElems + k] = w;
                }
            }
        }
        return Status::kOk;
    });
}

inline Status q4_k_planar_quantize_expert(const Q4_KPlanarLayout *layout,
                                          void *slab_base,
                                          std::size_t slab_bytes,
                                          std::uint32_t expert_id,
                                          const float *weights_row_major) {
    Status st = detail::q4_k_validate_layout_struct(layout);
    if (st != Status::kOk) {
        return st;
    }
    if (slab_base == nullptr || weights_row_major == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!detail::ptr_aligned(slab_base, static_cast<std::size_t>(layout->plane_align))) {
        return Status::kErrBadAlignment;
    }
    if (slab_bytes < layout->total_bytes) {
        return Status::kErrTruncatedBuffer;
    }
    if (expert_id >= layout->num_experts) {
        return Status::kErrBadExpertId;
    }

    std::size_t total_elems = static_cast<std::size_t>(layout->out_dim) * layout->in_dim;
    for (std::size_t i = 0u; i < total_elems; ++i) {
        if (!detail::is_finite(weights_row_major[i])) {
            return Status::kErrNonFinite;
        }
    }
    if (!detail::writes_disjoint({{weights_row_major, total_elems * sizeof(float), false},
                                  {slab_base, layout->total_bytes, true}})) {
        return Status::kErrInvalidArg;
    }
    /* Check every super-block before the first slab write. */
    for (std::size_t off = 0u; off < total_elems; off += kQ4_KSblockElems) {
        detail::Q4_KBlockScales bs{};
        if (!detail::q4_k_block_scales(weights_row_major + off, layout->scale_dtype, &bs)) {
            return Status::kErrOverflow;
        }
    }

    std::uint8_t *base = static_cast<std::uint8_t *>(slab_base);
    std::uint8_t *qs_plane   = base + layout->qs_offset;
    std::uint8_t *sp_plane   = base + layout->scales_packed_offset;
    void    *d_plane    = base + layout->d_offset;
    void    *dmin_plane = base + layout->dmin_offset;
    std::size_t sb_base = static_cast<std::size_t>(expert_id) * layout->out_dim *
                     static_cast<std::size_t>(layout->sblocks_per_row);

    for (std::uint32_t r = 0u; r < layout->out_dim; ++r) {
        const float *row = weights_row_major + static_cast<std::size_t>(r) * layout->in_dim;
        for (std::uint32_t sb = 0u; sb < layout->sblocks_per_row; ++sb) {
            const float *src = row + static_cast<std::size_t>(sb) * kQ4_KSblockElems;
            detail::Q4_KBlockScales bs{};
            (void)detail::q4_k_block_scales(src, layout->scale_dtype, &bs);
            const float d_eff = bs.d_eff;
            const float dm_eff = bs.dm_eff;

            std::size_t sbidx = sb_base + static_cast<std::size_t>(r) * layout->sblocks_per_row + static_cast<std::size_t>(sb);
            detail::store_scale(d_plane, sbidx, layout->scale_dtype, d_eff);
            detail::store_scale(dmin_plane, sbidx, layout->scale_dtype, dm_eff);

            std::uint8_t *sp = sp_plane + sbidx * kQ4_KScalesBytes;
            std::memset(sp, 0, kQ4_KScalesBytes);
            std::uint8_t sc_q[kQ4_KSubblocks];
            std::uint8_t mn_q[kQ4_KSubblocks];
            for (std::uint32_t s = 0u; s < kQ4_KSubblocks; ++s) {
                sc_q[s] = (d_eff > 0.0f)  ? detail::round_clamp_u(bs.scales_f[s] / d_eff, 63u) : 0u;
                mn_q[s] = (dm_eff > 0.0f) ? detail::round_clamp_u(bs.mins_f[s] / dm_eff, 63u)  : 0u;
                (void)q4_k_pack_scale_min(s, sp, sc_q[s], mn_q[s]); /* inputs in range */
            }

            std::uint8_t *qd = qs_plane + sbidx * kQ4_KQsBytes;
            std::memset(qd, 0, kQ4_KQsBytes);
            for (std::uint32_t c = 0u; c < 4u; ++c) {
                std::uint32_t s_lo = 2u * c;
                std::uint32_t s_hi = 2u * c + 1u;
                float step_lo = d_eff * static_cast<float>(sc_q[s_lo]);
                float base_lo = -dm_eff * static_cast<float>(mn_q[s_lo]);
                float step_hi = d_eff * static_cast<float>(sc_q[s_hi]);
                float base_hi = -dm_eff * static_cast<float>(mn_q[s_hi]);
                const float *sub_lo = src + static_cast<std::size_t>(s_lo) * kQ4_KSubblockElems;
                const float *sub_hi = src + static_cast<std::size_t>(s_hi) * kQ4_KSubblockElems;
                for (std::uint32_t l = 0u; l < 32u; ++l) {
                    std::uint8_t q_lo = (step_lo > 0.0f)
                        ? detail::round_clamp_u((sub_lo[l] - base_lo) / step_lo, 15u) : 0u;
                    std::uint8_t q_hi = (step_hi > 0.0f)
                        ? detail::round_clamp_u((sub_hi[l] - base_hi) / step_hi, 15u) : 0u;
                    qd[c * 32u + l] = static_cast<std::uint8_t>((q_lo & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
                }
            }
        }
    }
    return Status::kOk;
}

inline Status q4_k_planar_dequantize_expert(const Q4_KPlanarView *view,
                                            std::uint32_t expert_id,
                                            SubnormalPolicy policy,
                                            float *out_row_major,
                                            std::size_t out_elems) {
    Status st = detail::q4_k_validate_view(view);
    if (st != Status::kOk) {
        return st;
    }
    if (!detail::valid_subnormal_policy(policy) || out_row_major == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (expert_id >= view->layout.num_experts) {
        return Status::kErrBadExpertId;
    }
    std::size_t need = static_cast<std::size_t>(view->layout.out_dim) * static_cast<std::size_t>(view->layout.in_dim);
    if (out_elems < need) {
        return Status::kErrTruncatedBuffer;
    }

    std::size_t sb_base = static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(view->layout.out_dim) *
                     static_cast<std::size_t>(view->layout.sblocks_per_row);
    if (!detail::writes_disjoint({{out_row_major, need * sizeof(float), true},
                                  detail::slab_range(view)})) {
        return Status::kErrInvalidArg;
    }

    return detail::verify_then_commit(view->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        float *row = out_row_major + static_cast<std::size_t>(r) * static_cast<std::size_t>(view->layout.in_dim);
        for (std::uint32_t sb = 0u; sb < view->layout.sblocks_per_row; ++sb) {
            std::size_t sbidx = sb_base + static_cast<std::size_t>(r) * static_cast<std::size_t>(view->layout.sblocks_per_row) + static_cast<std::size_t>(sb);
            float dv = 0.0f, dmv = 0.0f;
            if ((st = detail::load_scale(view->d, sbidx, view->layout.scale_dtype, policy, nullptr, &dv)) != Status::kOk ||
                (st = detail::load_scale(view->dmin, sbidx, view->layout.scale_dtype, policy, nullptr, &dmv)) != Status::kOk) {
                return st;
            }
            const std::uint8_t *sp = view->scales_packed + sbidx * kQ4_KScalesBytes;
            const std::uint8_t *qs = view->qs + sbidx * kQ4_KQsBytes;
            for (std::uint32_t c = 0u; c < 4u; ++c) {
                std::uint8_t sc_lo = 0u, mn_lo = 0u, sc_hi = 0u, mn_hi = 0u;
                (void)q4_k_unpack_scale_min(2u * c, sp, &sc_lo, &mn_lo);
                (void)q4_k_unpack_scale_min(2u * c + 1u, sp, &sc_hi, &mn_hi);
                float dsc_lo = 0.0f, dmn_lo = 0.0f, dsc_hi = 0.0f, dmn_hi = 0.0f;
                if ((st = detail::f32_mul(dv, static_cast<float>(sc_lo), policy, nullptr, &dsc_lo)) != Status::kOk ||
                    (st = detail::f32_mul(dmv, static_cast<float>(mn_lo), policy, nullptr, &dmn_lo)) != Status::kOk ||
                    (st = detail::f32_mul(dv, static_cast<float>(sc_hi), policy, nullptr, &dsc_hi)) != Status::kOk ||
                    (st = detail::f32_mul(dmv, static_cast<float>(mn_hi), policy, nullptr, &dmn_hi)) != Status::kOk) {
                    return st;
                }
                for (std::uint32_t l = 0u; l < 32u; ++l) {
                    std::uint8_t b = qs[c * 32u + l];
                    float t0 = 0.0f, t1 = 0.0f, w0 = 0.0f, w1 = 0.0f;
                    if ((st = detail::f32_mul(dsc_lo, static_cast<float>(b & 0x0Fu), policy, nullptr, &t0)) != Status::kOk ||
                        (st = detail::f32_sub(t0, dmn_lo, policy, nullptr, &w0)) != Status::kOk ||
                        (st = detail::f32_mul(dsc_hi, static_cast<float>((b >> 4) & 0x0Fu), policy, nullptr, &t1)) != Status::kOk ||
                        (st = detail::f32_sub(t1, dmn_hi, policy, nullptr, &w1)) != Status::kOk) {
                        return st;
                    }
                    std::size_t off = static_cast<std::size_t>(sb) * kQ4_KSblockElems + static_cast<std::size_t>(c) * 64u + l;
                    if (commit) {
                        row[off]       = w0;
                        row[off + 32u] = w1;
                    }
                }
            }
        }
        return Status::kOk;
    });
}

/* =========================================================================
 * Deterministic Xe2 DPAS SG16 Dual-Chain Reduction Tree Primitives
 * ========================================================================= */
namespace detail {
inline Status sg16_tree_sum(const float vals[kSubgroupSize],
                            SubnormalPolicy policy,
                            std::uint32_t *telem,
                            float *out) {
    float s8[8], s4[4], s2[2];
    Status st = Status::kOk;

    for (std::uint32_t i = 0u; i < 8u; ++i) {
        st = f32_add(vals[2u * i], vals[2u * i + 1u], policy, telem, &s8[i]);
        if (st != Status::kOk) {
            return st;
        }
    }
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        st = f32_add(s8[2u * i], s8[2u * i + 1u], policy, telem, &s4[i]);
        if (st != Status::kOk) {
            return st;
        }
    }
    for (std::uint32_t i = 0u; i < 2u; ++i) {
        st = f32_add(s4[2u * i], s4[2u * i + 1u], policy, telem, &s2[i]);
        if (st != Status::kOk) {
            return st;
        }
    }
    return f32_add(s2[0], s2[1], policy, telem, out);
}

inline Status dual_chain_tile32_dot(const float w32[kDpasKTile],
                                    const float x32[kDpasKTile],
                                    SubnormalPolicy policy,
                                    std::uint32_t *telem,
                                    float *out) {
    float even[kSubgroupSize];
    float odd[kSubgroupSize];
    Status st = Status::kOk;

    for (std::uint32_t l = 0u; l < kSubgroupSize; ++l) {
        st = f32_mul(w32[2u * l], x32[2u * l], policy, telem, &even[l]);
        if (st != Status::kOk) {
            return st;
        }
        st = f32_mul(w32[2u * l + 1u], x32[2u * l + 1u], policy, telem, &odd[l]);
        if (st != Status::kOk) {
            return st;
        }
    }
    float acc_even = 0.0f, acc_odd = 0.0f;
    if ((st = sg16_tree_sum(even, policy, telem, &acc_even)) != Status::kOk ||
        (st = sg16_tree_sum(odd, policy, telem, &acc_odd)) != Status::kOk) {
        return st;
    }
    return f32_add(acc_even, acc_odd, policy, telem, out);
}

inline Status dual_chain_tile32_sum(const float x32[kDpasKTile],
                                    SubnormalPolicy policy,
                                    std::uint32_t *telem,
                                    float *out) {
    float even[kSubgroupSize];
    float odd[kSubgroupSize];
    for (std::uint32_t l = 0u; l < kSubgroupSize; ++l) {
        even[l] = x32[2u * l];
        odd[l]  = x32[2u * l + 1u];
    }
    float acc_even = 0.0f, acc_odd = 0.0f;
    Status st = sg16_tree_sum(even, policy, telem, &acc_even);
    if (st != Status::kOk) {
        return st;
    }
    st = sg16_tree_sum(odd, policy, telem, &acc_odd);
    if (st != Status::kOk) {
        return st;
    }
    return f32_add(acc_even, acc_odd, policy, telem, out);
}

inline Status validate_x(const float *x, std::size_t x_len, std::uint32_t in_dim,
                         SubnormalPolicy policy, std::uint32_t *telem) {
    if (x == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (x_len != static_cast<std::size_t>(in_dim)) {
        return Status::kErrBadDim;
    }
    for (std::size_t i = 0u; i < x_len; ++i) {
        float tmp = 0.0f;
        Status st = filter_f32(x[i], policy, kTelemFtzInput,
                                       Status::kErrNonFinite, telem, &tmp);
        if (st != Status::kOk) {
            return st;
        }
    }
    return Status::kOk;
}
} // namespace detail

/* =========================================================================
 * Single-Row TwinCore Cold-Expert Dot Products (In-Place over Planar Views)
 * ========================================================================= */
namespace detail {
inline Status q8_0_row_dpas(const Q8_0PlanarView *w,
                            std::uint32_t expert_id,
                            std::uint32_t row,
                            const float *x,
                            SubnormalPolicy policy,
                            std::uint32_t *telem,
                            float *out) {
    std::uint32_t gpr = w->layout.groups_per_row;
    std::size_t g_base = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(row)) *
                    static_cast<std::size_t>(gpr);

    float acc_even = 0.0f;
    float acc_odd  = 0.0f;

    for (std::uint32_t g = 0u; g < gpr; ++g) {
        std::size_t gidx = g_base + static_cast<std::size_t>(g);
        float d = 0.0f;
        Status st = load_scale(w->scales, gidx, w->layout.scale_dtype,
                                       policy, telem, &d);
        if (st != Status::kOk) {
            return st;
        }
        const std::int8_t *qblk = w->qs + gidx * kQ8_0BlockElems;
        const float  *xblk = x + static_cast<std::size_t>(g) * kQ8_0BlockElems;
        float w32[kDpasKTile];
        float x32[kDpasKTile];
        for (std::uint32_t k = 0u; k < kDpasKTile; ++k) {
            w32[k] = static_cast<float>(qblk[k]);
            st = filter_f32(xblk[k], policy, kTelemFtzInput,
                               Status::kErrNonFinite, telem, &x32[k]);
            if (st != Status::kOk) {
                return st;
            }
        }
        float tile_dot = 0.0f, tile_scaled = 0.0f;
        if ((st = dual_chain_tile32_dot(w32, x32, policy, telem, &tile_dot)) != Status::kOk ||
            (st = f32_mul(d, tile_dot, policy, telem, &tile_scaled)) != Status::kOk) {
            return st;
        }
        if ((g & 1u) == 0u) {
            st = f32_add(acc_even, tile_scaled, policy, telem, &acc_even);
        } else {
            st = f32_add(acc_odd, tile_scaled, policy, telem, &acc_odd);
        }
        if (st != Status::kOk) {
            return st;
        }
    }
    return f32_add(acc_even, acc_odd, policy, telem, out);
}

inline Status q4_k_row_dpas(const Q4_KPlanarView *w,
                            std::uint32_t expert_id,
                            std::uint32_t row,
                            const float *x,
                            SubnormalPolicy policy,
                            std::uint32_t *telem,
                            float *out) {
    std::uint32_t spr = w->layout.sblocks_per_row;
    std::size_t sb_base = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(row)) *
                     static_cast<std::size_t>(spr);

    float acc_even = 0.0f;
    float acc_odd  = 0.0f;

    for (std::uint32_t sb = 0u; sb < spr; ++sb) {
        std::size_t sbidx = sb_base + static_cast<std::size_t>(sb);
        float dv = 0.0f, dmv = 0.0f;
        Status st = load_scale(w->d, sbidx, w->layout.scale_dtype,
                                       policy, telem, &dv);
        if (st != Status::kOk) {
            return st;
        }
        st = load_scale(w->dmin, sbidx, w->layout.scale_dtype,
                           policy, telem, &dmv);
        if (st != Status::kOk) {
            return st;
        }

        const std::uint8_t *sp = w->scales_packed + sbidx * kQ4_KScalesBytes;
        const std::uint8_t *qs = w->qs + sbidx * kQ4_KQsBytes;
        float sub_vals[kQ4_KSubblocks];

        for (std::uint32_t c = 0u; c < 4u; ++c) {
            for (std::uint32_t half = 0u; half < 2u; ++half) {
                std::uint32_t s = 2u * c + half;
                std::uint8_t sc_u8 = 0u, mn_u8 = 0u;
                (void)q4_k_unpack_scale_min(s, sp, &sc_u8, &mn_u8);
                float d_sc = 0.0f, d_mn = 0.0f;
                if ((st = f32_mul(dv, static_cast<float>(sc_u8), policy, telem, &d_sc)) != Status::kOk ||
                    (st = f32_mul(dmv, static_cast<float>(mn_u8), policy, telem, &d_mn)) != Status::kOk) {
                    return st;
                }
                const float *xsub = x + static_cast<std::size_t>(sb) * kQ4_KSblockElems +
                                    static_cast<std::size_t>(s) * kQ4_KSubblockElems;
                float q32[kDpasKTile];
                float x32[kDpasKTile];
                for (std::uint32_t l = 0u; l < 32u; ++l) {
                    std::uint8_t byte = qs[c * 32u + l];
                    std::uint8_t nib = (half == 0u) ? static_cast<std::uint8_t>(byte & 0x0Fu)
                                               : static_cast<std::uint8_t>((byte >> 4) & 0x0Fu);
                    q32[l] = static_cast<float>(nib);
                    st = filter_f32(xsub[l], policy, kTelemFtzInput,
                                       Status::kErrNonFinite, telem, &x32[l]);
                    if (st != Status::kOk) {
                        return st;
                    }
                }
                float qdot = 0.0f, xsum = 0.0f, p0 = 0.0f, p1 = 0.0f;
                if ((st = dual_chain_tile32_dot(q32, x32, policy, telem, &qdot)) != Status::kOk ||
                    (st = dual_chain_tile32_sum(x32, policy, telem, &xsum)) != Status::kOk ||
                    (st = f32_mul(d_sc, qdot, policy, telem, &p0)) != Status::kOk ||
                    (st = f32_mul(d_mn, xsum, policy, telem, &p1)) != Status::kOk ||
                    (st = f32_sub(p0, p1, policy, telem, &sub_vals[s])) != Status::kOk) {
                    return st;
                }
            }
        }

        /* 3-stage balanced binary tree across the 8 sub-blocks */
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float h0 = 0.0f, h1 = 0.0f, sb_sum = 0.0f;
        if ((st = f32_add(sub_vals[0], sub_vals[1], policy, telem, &q0)) != Status::kOk ||
            (st = f32_add(sub_vals[2], sub_vals[3], policy, telem, &q1)) != Status::kOk ||
            (st = f32_add(sub_vals[4], sub_vals[5], policy, telem, &q2)) != Status::kOk ||
            (st = f32_add(sub_vals[6], sub_vals[7], policy, telem, &q3)) != Status::kOk ||
            (st = f32_add(q0, q1, policy, telem, &h0)) != Status::kOk ||
            (st = f32_add(q2, q3, policy, telem, &h1)) != Status::kOk ||
            (st = f32_add(h0, h1, policy, telem, &sb_sum)) != Status::kOk) {
            return st;
        }
        if ((sb & 1u) == 0u) {
            st = f32_add(acc_even, sb_sum, policy, telem, &acc_even);
        } else {
            st = f32_add(acc_odd, sb_sum, policy, telem, &acc_odd);
        }
        if (st != Status::kOk) {
            return st;
        }
    }
    return f32_add(acc_even, acc_odd, policy, telem, out);
}
} // namespace detail

/* =========================================================================
 * Public In-Place Cold-Expert GEMV Kernels (Atomic Output Commit)
 * ========================================================================= */
namespace detail {
inline Status validate_view(const Q8_0PlanarView *v) { return q8_0_validate_view(v); }
inline Status validate_view(const Q4_KPlanarView *v) { return q4_k_validate_view(v); }

inline Status row_dpas(const Q8_0PlanarView *w, std::uint32_t expert_id, std::uint32_t row,
                       const float *x, SubnormalPolicy policy, std::uint32_t *telem, float *out) {
    return q8_0_row_dpas(w, expert_id, row, x, policy, telem, out);
}
inline Status row_dpas(const Q4_KPlanarView *w, std::uint32_t expert_id, std::uint32_t row,
                       const float *x, SubnormalPolicy policy, std::uint32_t *telem, float *out) {
    return q4_k_row_dpas(w, expert_id, row, x, policy, telem, out);
}

/* Argument checks shared by every GEMV entry point (T = float or double). */
template <class View, class T>
inline Status validate_gemv_args(const View *w, std::uint32_t expert_id,
                                 const float *x, std::size_t x_len,
                                 const T *y, const T *aux, std::size_t y_len,
                                 SubnormalPolicy policy, std::uint32_t *telem) {
    Status st = validate_view(w);
    if (st != Status::kOk) {
        return st;
    }
    if (!valid_subnormal_policy(policy) || y == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (expert_id >= w->layout.num_experts) {
        return Status::kErrBadExpertId;
    }
    if (y_len != static_cast<std::size_t>(w->layout.out_dim)) {
        return Status::kErrBadDim;
    }
    st = validate_x(x, x_len, w->layout.in_dim, policy, telem);
    if (st != Status::kOk) {
        return st;
    }
    return writes_disjoint({{x, x_len * sizeof(float), false}, slab_range(w),
                            {y, y_len * sizeof(T), true}, {aux, y_len * sizeof(T), true}})
        ? Status::kOk : Status::kErrInvalidArg;
}

template <class View>
inline Status gemv_planar(const View *w, std::uint32_t expert_id,
                          const float *x, std::size_t x_len,
                          float *y, std::size_t y_len, const ExecOpts *opts) {
    const SubnormalPolicy policy = opts_policy(opts);
    std::uint32_t telem = kTelemInPlaceVerified;
    Status st = validate_gemv_args<View, float>(w, expert_id, x, x_len, y, nullptr, y_len, policy, &telem);
    if (st != Status::kOk || (st = check_commit_scratch(opts, w->layout.out_dim)) != Status::kOk) {
        return st;
    }
    const MemRange telem_range = (opts != nullptr && opts->telem_flags_out != nullptr)
        ? MemRange{opts->telem_flags_out, sizeof(*opts->telem_flags_out), true}
        : MemRange{nullptr, 0u, false};
    if (!writes_disjoint({{x, x_len * sizeof(float), false}, slab_range(w),
                          {y, y_len * sizeof(float), true}, scratch_range(opts, w->layout.out_dim),
                          telem_range})) {
        return Status::kErrInvalidArg;
    }
    st = commit_rows(w->layout.out_dim, opts, &telem, y, [&](std::uint32_t r, float *out) {
        return row_dpas(w, expert_id, r, x, policy, &telem, out);
    });
    if (st == Status::kOk && opts != nullptr && opts->telem_flags_out != nullptr) {
        *opts->telem_flags_out = telem;
    }
    return st;
}
} // namespace detail

inline Status gemv_q8_0_planar(const Q8_0PlanarView *w, std::uint32_t expert_id,
                               const float *x, std::size_t x_len,
                               float *y, std::size_t y_len, const ExecOpts *opts) {
    return detail::gemv_planar(w, expert_id, x, x_len, y, y_len, opts);
}

inline Status gemv_q4_k_planar(const Q4_KPlanarView *w, std::uint32_t expert_id,
                               const float *x, std::size_t x_len,
                               float *y, std::size_t y_len, const ExecOpts *opts) {
    return detail::gemv_planar(w, expert_id, x, x_len, y, y_len, opts);
}

/* =========================================================================
 * SwiGLU FFN: y = router_weight * down_proj(silu(gate_proj(x)) * up_proj(x))
 * Caller provides ff_scratch[>= d_ff]; weights are read in place.
 * ========================================================================= */
namespace detail {
inline Status silu_f32(float g, SubnormalPolicy policy,
                       std::uint32_t *telem, float *out) {
    float g_eff = 0.0f;
    Status st = filter_f32(g, policy, kTelemFtzIntermediate,
                                   Status::kErrNonFinite, telem, &g_eff);
    if (st != Status::kOk) {
        return st;
    }
    if (g_eff > 80.0f) {
        if (telem != nullptr) {
            *telem |= kTelemSiluSaturated;
        }
        *out = g_eff;
        return Status::kOk;
    }
    if (g_eff < -88.0f) {
        if (telem != nullptr) {
            *telem |= kTelemSiluSaturated;
        }
        *out = -0.0f;
        return Status::kOk;
    }
    float e = std::exp(-g_eff);
    if (!is_finite(e)) {
        if (telem != nullptr) {
            *telem |= kTelemSiluSaturated;
        }
        *out = -0.0f;
        return Status::kOk;
    }
    float denom = 0.0f;
    st = f32_add(1.0f, e, policy, telem, &denom);
    if (st != Status::kOk) {
        return st;
    }
    float res = g_eff / denom;
    return filter_f32(res, policy, kTelemFtzIntermediate,
                      Status::kErrOverflow, telem, out);
}

template <class View>
inline Status validate_swiglu_views(const View *gate, const View *up, const View *down,
                                    std::uint32_t expert_id, std::size_t y_len) {
    Status st = Status::kOk;
    if ((st = validate_view(gate)) != Status::kOk ||
        (st = validate_view(up)) != Status::kOk ||
        (st = validate_view(down)) != Status::kOk) {
        return st;
    }
    if (expert_id >= gate->layout.num_experts ||
        expert_id >= up->layout.num_experts ||
        expert_id >= down->layout.num_experts) {
        return Status::kErrBadExpertId;
    }
    const std::uint32_t h_dim = gate->layout.in_dim;
    const std::uint32_t d_ff  = gate->layout.out_dim;
    if (up->layout.in_dim != h_dim || up->layout.out_dim != d_ff ||
        down->layout.in_dim != d_ff || down->layout.out_dim != h_dim ||
        y_len != static_cast<std::size_t>(h_dim)) {
        return Status::kErrBadDim;
    }
    return Status::kOk;
}

template <class View>
inline Status swiglu_planar(const View *gate, const View *up, const View *down,
                            std::uint32_t expert_id,
                            const float *x, std::size_t x_len, float router_weight,
                            float *ff_scratch, std::size_t ff_scratch_len,
                            float *y, std::size_t y_len, const ExecOpts *opts) {
    Status st = validate_swiglu_views(gate, up, down, expert_id, y_len);
    if (st != Status::kOk) {
        return st;
    }
    const SubnormalPolicy policy = opts_policy(opts);
    if (!valid_subnormal_policy(policy) || ff_scratch == nullptr || y == nullptr) {
        return Status::kErrInvalidArg;
    }
    const std::uint32_t h_dim = gate->layout.in_dim;
    const std::uint32_t d_ff  = gate->layout.out_dim;
    if (ff_scratch_len < static_cast<std::size_t>(d_ff)) {
        return Status::kErrScratchTooSmall;
    }
    std::uint32_t telem = kTelemInPlaceVerified;
    float rw_eff = 0.0f;
    if ((st = check_commit_scratch(opts, h_dim)) != Status::kOk ||
        (st = filter_f32(router_weight, policy, kTelemFtzScale,
                         Status::kErrNonFinite, &telem, &rw_eff)) != Status::kOk ||
        (st = validate_x(x, x_len, h_dim, policy, &telem)) != Status::kOk) {
        return st;
    }
    const MemRange telem_range = (opts != nullptr && opts->telem_flags_out != nullptr)
        ? MemRange{opts->telem_flags_out, sizeof(*opts->telem_flags_out), true}
        : MemRange{nullptr, 0u, false};
    if (!writes_disjoint({{x, x_len * sizeof(float), false},
                          slab_range(gate), slab_range(up), slab_range(down),
                          {y, y_len * sizeof(float), true},
                          {ff_scratch, static_cast<std::size_t>(d_ff) * sizeof(float), true},
                          scratch_range(opts, h_dim), telem_range})) {
        return Status::kErrInvalidArg;
    }

    for (std::uint32_t r = 0u; r < d_ff; ++r) {
        float g = 0.0f, u = 0.0f, sg = 0.0f;
        if ((st = row_dpas(gate, expert_id, r, x, policy, &telem, &g)) != Status::kOk ||
            (st = row_dpas(up,   expert_id, r, x, policy, &telem, &u)) != Status::kOk ||
            (st = silu_f32(g, policy, &telem, &sg)) != Status::kOk ||
            (st = f32_mul(sg, u, policy, &telem, &ff_scratch[r])) != Status::kOk) {
            return st;
        }
    }
    st = commit_rows(h_dim, opts, &telem, y, [&](std::uint32_t r, float *out) {
        float dv = 0.0f;
        const Status row_st = row_dpas(down, expert_id, r, ff_scratch, policy, &telem, &dv);
        return (row_st != Status::kOk) ? row_st : f32_mul(dv, rw_eff, policy, &telem, out);
    });
    if (st == Status::kOk && opts != nullptr && opts->telem_flags_out != nullptr) {
        *opts->telem_flags_out = telem;
    }
    return st;
}
} // namespace detail

inline Status swiglu_q8_0_planar(const Q8_0PlanarView *gate, const Q8_0PlanarView *up,
                                 const Q8_0PlanarView *down, std::uint32_t expert_id,
                                 const float *x, std::size_t x_len, float router_weight,
                                 float *ff_scratch, std::size_t ff_scratch_len,
                                 float *y, std::size_t y_len, const ExecOpts *opts) {
    return detail::swiglu_planar(gate, up, down, expert_id, x, x_len, router_weight,
                                 ff_scratch, ff_scratch_len, y, y_len, opts);
}

inline Status swiglu_q4_k_planar(const Q4_KPlanarView *gate, const Q4_KPlanarView *up,
                                 const Q4_KPlanarView *down, std::uint32_t expert_id,
                                 const float *x, std::size_t x_len, float router_weight,
                                 float *ff_scratch, std::size_t ff_scratch_len,
                                 float *y, std::size_t y_len, const ExecOpts *opts) {
    return detail::swiglu_planar(gate, up, down, expert_id, x, x_len, router_weight,
                                 ff_scratch, ff_scratch_len, y, y_len, opts);
}

/* =========================================================================
 * Independent Matching-Order Scalar Reference (Explicit Butterfly Stages)
 * ========================================================================= */
namespace detail {
inline Status ref_butterfly16(const float in[16],
                              SubnormalPolicy policy,
                              float *out) {
    float buf[16];
    for (std::uint32_t i = 0u; i < 16u; ++i) {
        buf[i] = in[i];
    }
    for (std::uint32_t count = 16u; count > 1u; count /= 2u) {
        std::uint32_t next = count / 2u;
        for (std::uint32_t i = 0u; i < next; ++i) {
            Status st = f32_add(buf[2u * i], buf[2u * i + 1u],
                                        policy, nullptr, &buf[i]);
            if (st != Status::kOk) {
                return st;
            }
        }
    }
    *out = buf[0];
    return Status::kOk;
}
} // namespace detail

inline Status gemv_q8_0_scalar_ref(const Q8_0PlanarView *w,
                                   std::uint32_t expert_id,
                                   const float *x,
                                   std::size_t x_len,
                                   float *y,
                                   std::size_t y_len,
                                   SubnormalPolicy policy) {
    Status st = detail::validate_gemv_args<Q8_0PlanarView, float>(w, expert_id, x, x_len, y, nullptr, y_len,
                                                     policy, nullptr);
    if (st != Status::kOk) {
        return st;
    }

    std::uint32_t gpr = w->layout.groups_per_row;
    return detail::verify_then_commit(w->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        float even_sum = 0.0f, odd_sum = 0.0f;
        for (std::uint32_t g = 0u; g < gpr; ++g) {
            std::size_t gidx = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(r)) *
                          static_cast<std::size_t>(gpr) + static_cast<std::size_t>(g);
            float d = 0.0f;
            if ((st = detail::load_scale(w->scales, gidx, w->layout.scale_dtype,
                                    policy, nullptr, &d)) != Status::kOk) {
                return st;
            }
            float ev[16], od[16];
            for (std::uint32_t l = 0u; l < 16u; ++l) {
                std::size_t i0 = static_cast<std::size_t>(g) * 32u + 2u * l;
                std::size_t i1 = i0 + 1u;
                float xe0 = 0.0f, xe1 = 0.0f;
                if ((st = detail::filter_f32(x[i0], policy, 0u, Status::kErrNonFinite, nullptr, &xe0)) != Status::kOk ||
                    (st = detail::filter_f32(x[i1], policy, 0u, Status::kErrNonFinite, nullptr, &xe1)) != Status::kOk ||
                    (st = detail::f32_mul(static_cast<float>(w->qs[gidx * 32u + 2u * l]), xe0, policy, nullptr, &ev[l])) != Status::kOk ||
                    (st = detail::f32_mul(static_cast<float>(w->qs[gidx * 32u + 2u * l + 1u]), xe1, policy, nullptr, &od[l])) != Status::kOk) {
                    return st;
                }
            }
            float se = 0.0f, so = 0.0f, s_blk = 0.0f, scaled = 0.0f;
            if ((st = detail::ref_butterfly16(ev, policy, &se)) != Status::kOk ||
                (st = detail::ref_butterfly16(od, policy, &so)) != Status::kOk ||
                (st = detail::f32_add(se, so, policy, nullptr, &s_blk)) != Status::kOk ||
                (st = detail::f32_mul(d, s_blk, policy, nullptr, &scaled)) != Status::kOk) {
                return st;
            }
            if ((g % 2u) == 0u) {
                st = detail::f32_add(even_sum, scaled, policy, nullptr, &even_sum);
            } else {
                st = detail::f32_add(odd_sum, scaled, policy, nullptr, &odd_sum);
            }
            if (st != Status::kOk) {
                return st;
            }
        }
        float final_v = 0.0f;
        if ((st = detail::f32_add(even_sum, odd_sum, policy, nullptr, &final_v)) != Status::kOk) {
            return st;
        }
        if (commit) {
            y[r] = final_v;
        }
        return Status::kOk;
    });
}

inline Status gemv_q4_k_scalar_ref(const Q4_KPlanarView *w,
                                   std::uint32_t expert_id,
                                   const float *x,
                                   std::size_t x_len,
                                   float *y,
                                   std::size_t y_len,
                                   SubnormalPolicy policy) {
    Status st = detail::validate_gemv_args<Q4_KPlanarView, float>(w, expert_id, x, x_len, y, nullptr, y_len,
                                                     policy, nullptr);
    if (st != Status::kOk) {
        return st;
    }

    std::uint32_t spr = w->layout.sblocks_per_row;
    return detail::verify_then_commit(w->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        float even_sum = 0.0f, odd_sum = 0.0f;
        for (std::uint32_t sb = 0u; sb < spr; ++sb) {
            std::size_t sbidx = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(r)) *
                           static_cast<std::size_t>(spr) + static_cast<std::size_t>(sb);
            float dv = 0.0f, dmv = 0.0f;
            if ((st = detail::load_scale(w->d, sbidx, w->layout.scale_dtype,
                                    policy, nullptr, &dv)) != Status::kOk ||
                (st = detail::load_scale(w->dmin, sbidx, w->layout.scale_dtype,
                                    policy, nullptr, &dmv)) != Status::kOk) {
                return st;
            }
            const std::uint8_t *sp = w->scales_packed + sbidx * kQ4_KScalesBytes;
            const std::uint8_t *qs = w->qs + sbidx * kQ4_KQsBytes;
            float subs[8];
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                std::uint8_t sc = 0u, mn = 0u;
                (void)q4_k_unpack_scale_min(s, sp, &sc, &mn);
                float d_sc = 0.0f, d_mn = 0.0f;
                if ((st = detail::f32_mul(dv, static_cast<float>(sc), policy, nullptr, &d_sc)) != Status::kOk ||
                    (st = detail::f32_mul(dmv, static_cast<float>(mn), policy, nullptr, &d_mn)) != Status::kOk) {
                    return st;
                }
                std::uint32_t c = s / 2u;
                std::uint32_t hi = s & 1u;
                float q_ev[16], q_od[16], x_ev[16], x_od[16];
                for (std::uint32_t l = 0u; l < 16u; ++l) {
                    std::uint8_t b0 = qs[c * 32u + 2u * l];
                    std::uint8_t b1 = qs[c * 32u + 2u * l + 1u];
                    float n0 = static_cast<float>(hi ? (b0 >> 4) : (b0 & 0x0Fu));
                    float n1 = static_cast<float>(hi ? (b1 >> 4) : (b1 & 0x0Fu));
                    std::size_t xi0 = static_cast<std::size_t>(sb) * 256u + static_cast<std::size_t>(s) * 32u + 2u * l;
                    if ((st = detail::filter_f32(x[xi0], policy, 0u, Status::kErrNonFinite, nullptr, &x_ev[l])) != Status::kOk ||
                        (st = detail::filter_f32(x[xi0 + 1u], policy, 0u, Status::kErrNonFinite, nullptr, &x_od[l])) != Status::kOk ||
                        (st = detail::f32_mul(n0, x_ev[l], policy, nullptr, &q_ev[l])) != Status::kOk ||
                        (st = detail::f32_mul(n1, x_od[l], policy, nullptr, &q_od[l])) != Status::kOk) {
                        return st;
                    }
                }
                float qse = 0.0f, qso = 0.0f, xse = 0.0f, xso = 0.0f;
                float qdot = 0.0f, xsum = 0.0f, p0 = 0.0f, p1 = 0.0f;
                if ((st = detail::ref_butterfly16(q_ev, policy, &qse)) != Status::kOk ||
                    (st = detail::ref_butterfly16(q_od, policy, &qso)) != Status::kOk ||
                    (st = detail::f32_add(qse, qso, policy, nullptr, &qdot)) != Status::kOk ||
                    (st = detail::ref_butterfly16(x_ev, policy, &xse)) != Status::kOk ||
                    (st = detail::ref_butterfly16(x_od, policy, &xso)) != Status::kOk ||
                    (st = detail::f32_add(xse, xso, policy, nullptr, &xsum)) != Status::kOk ||
                    (st = detail::f32_mul(d_sc, qdot, policy, nullptr, &p0)) != Status::kOk ||
                    (st = detail::f32_mul(d_mn, xsum, policy, nullptr, &p1)) != Status::kOk ||
                    (st = detail::f32_sub(p0, p1, policy, nullptr, &subs[s])) != Status::kOk) {
                    return st;
                }
            }
            float p01 = 0.0f, p23 = 0.0f, p45 = 0.0f, p67 = 0.0f;
            float l0 = 0.0f, l1 = 0.0f, sb_sum = 0.0f;
            if ((st = detail::f32_add(subs[0], subs[1], policy, nullptr, &p01)) != Status::kOk ||
                (st = detail::f32_add(subs[2], subs[3], policy, nullptr, &p23)) != Status::kOk ||
                (st = detail::f32_add(subs[4], subs[5], policy, nullptr, &p45)) != Status::kOk ||
                (st = detail::f32_add(subs[6], subs[7], policy, nullptr, &p67)) != Status::kOk ||
                (st = detail::f32_add(p01, p23, policy, nullptr, &l0)) != Status::kOk ||
                (st = detail::f32_add(p45, p67, policy, nullptr, &l1)) != Status::kOk ||
                (st = detail::f32_add(l0, l1, policy, nullptr, &sb_sum)) != Status::kOk) {
                return st;
            }
            if ((sb % 2u) == 0u) {
                st = detail::f32_add(even_sum, sb_sum, policy, nullptr, &even_sum);
            } else {
                st = detail::f32_add(odd_sum, sb_sum, policy, nullptr, &odd_sum);
            }
            if (st != Status::kOk) {
                return st;
            }
        }
        float final_v = 0.0f;
        if ((st = detail::f32_add(even_sum, odd_sum, policy, nullptr, &final_v)) != Status::kOk) {
            return st;
        }
        if (commit) {
            y[r] = final_v;
        }
        return Status::kOk;
    });
}

/* =========================================================================
 * Naive Sequential Left-to-Right FP32 Baseline (Demonstrates Order Drift)
 * ========================================================================= */
/* Left-to-right FP32 sum; exists only to show order drift. Not for production. */
inline Status gemv_q8_0_naive_seq_f32(const Q8_0PlanarView *w,
                                      std::uint32_t expert_id,
                                      const float *x,
                                      std::size_t x_len,
                                      float *y,
                                      std::size_t y_len) {
    Status st = detail::validate_gemv_args<Q8_0PlanarView, float>(w, expert_id, x, x_len, y, nullptr, y_len,
                                                     SubnormalPolicy::kAllowIeee, nullptr);
    if (st != Status::kOk) {
        return st;
    }

    return detail::verify_then_commit(w->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        float acc = 0.0f;
        for (std::uint32_t g = 0u; g < w->layout.groups_per_row; ++g) {
            std::size_t gidx = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(r)) *
                          static_cast<std::size_t>(w->layout.groups_per_row) + static_cast<std::size_t>(g);
            float d = 0.0f;
            if ((st = detail::load_scale(w->scales, gidx, w->layout.scale_dtype,
                                    SubnormalPolicy::kAllowIeee, nullptr, &d)) != Status::kOk) {
                return st;
            }
            for (std::uint32_t k = 0u; k < 32u; ++k) {
                float wv = static_cast<float>(w->qs[gidx * 32u + k]) * d;
                acc = acc + (wv * x[static_cast<std::size_t>(g) * 32u + k]);
            }
        }
        if (!detail::is_finite(acc)) {
            return Status::kErrOverflow;
        }
        if (commit) {
            y[r] = acc;
        }
        return Status::kOk;
    });
}

inline Status gemv_q4_k_naive_seq_f32(const Q4_KPlanarView *w,
                                      std::uint32_t expert_id,
                                      const float *x,
                                      std::size_t x_len,
                                      float *y,
                                      std::size_t y_len) {
    Status st = detail::validate_gemv_args<Q4_KPlanarView, float>(w, expert_id, x, x_len, y, nullptr, y_len,
                                                     SubnormalPolicy::kAllowIeee, nullptr);
    if (st != Status::kOk) {
        return st;
    }

    return detail::verify_then_commit(w->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        float acc = 0.0f;
        for (std::uint32_t sb = 0u; sb < w->layout.sblocks_per_row; ++sb) {
            std::size_t sbidx = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(r)) *
                           static_cast<std::size_t>(w->layout.sblocks_per_row) + static_cast<std::size_t>(sb);
            float dv = 0.0f, dmv = 0.0f;
            if ((st = detail::load_scale(w->d, sbidx, w->layout.scale_dtype,
                                    SubnormalPolicy::kAllowIeee, nullptr, &dv)) != Status::kOk ||
                (st = detail::load_scale(w->dmin, sbidx, w->layout.scale_dtype,
                                    SubnormalPolicy::kAllowIeee, nullptr, &dmv)) != Status::kOk) {
                return st;
            }
            const std::uint8_t *sp = w->scales_packed + sbidx * 12u;
            const std::uint8_t *qs = w->qs + sbidx * 128u;
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                std::uint8_t sc = 0u, mn = 0u;
                (void)q4_k_unpack_scale_min(s, sp, &sc, &mn);
                float d_sc = dv * static_cast<float>(sc);
                float d_mn = dmv * static_cast<float>(mn);
                std::uint32_t c = s / 2u;
                std::uint32_t hi = s & 1u;
                for (std::uint32_t l = 0u; l < 32u; ++l) {
                    std::uint8_t b = qs[c * 32u + l];
                    float q4 = static_cast<float>(hi ? (b >> 4) : (b & 0x0Fu));
                    float wv = (d_sc * q4) - d_mn;
                    acc = acc + (wv * x[static_cast<std::size_t>(sb) * 256u + static_cast<std::size_t>(s) * 32u + l]);
                }
            }
        }
        if (!detail::is_finite(acc)) {
            return Status::kErrOverflow;
        }
        if (commit) {
            y[r] = acc;
        }
        return Status::kOk;
    });
}

/* =========================================================================
 * FP64 Reference Oracles (with Exact Condition-Sum Computation)
 * ========================================================================= */
/* cond_abs_out (optional) receives the per-row condition sum |w|*|x|. */
inline Status gemv_q8_0_fp64_oracle(const Q8_0PlanarView *w,
                                    std::uint32_t expert_id,
                                    const float *x,
                                    std::size_t x_len,
                                    double *y_f64,
                                    double *cond_abs_out,
                                    std::size_t y_len,
                                    SubnormalPolicy policy) {
    Status st = detail::validate_gemv_args<Q8_0PlanarView, double>(w, expert_id, x, x_len, y_f64, cond_abs_out, y_len,
                                                     policy, nullptr);
    if (st != Status::kOk) {
        return st;
    }

    std::uint32_t gpr = w->layout.groups_per_row;
    return detail::verify_then_commit(w->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        double acc = 0.0;
        double cond = 0.0;
        for (std::uint32_t g = 0u; g < gpr; ++g) {
            std::size_t gidx = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(r)) *
                          static_cast<std::size_t>(gpr) + static_cast<std::size_t>(g);
            float d = 0.0f;
            if ((st = detail::load_scale(w->scales, gidx, w->layout.scale_dtype,
                                    policy, nullptr, &d)) != Status::kOk) {
                return st;
            }
            for (std::uint32_t k = 0u; k < 32u; ++k) {
                float xf = 0.0f;
                (void)detail::filter_f32(x[static_cast<std::size_t>(g) * 32u + k], policy, 0u,
                                    Status::kErrNonFinite, nullptr, &xf);
                double wv = static_cast<double>(d) * static_cast<double>(w->qs[gidx * 32u + k]);
                double term = wv * static_cast<double>(xf);
                acc += term;
                cond += std::fabs(term);
            }
        }
        if (commit) {
            y_f64[r] = acc;
            if (cond_abs_out != nullptr) {
                cond_abs_out[r] = cond;
            }
        }
        return Status::kOk;
    });
}

inline Status gemv_q4_k_fp64_oracle(const Q4_KPlanarView *w,
                                    std::uint32_t expert_id,
                                    const float *x,
                                    std::size_t x_len,
                                    double *y_f64,
                                    double *cond_abs_out,
                                    std::size_t y_len,
                                    SubnormalPolicy policy) {
    Status st = detail::validate_gemv_args<Q4_KPlanarView, double>(w, expert_id, x, x_len, y_f64, cond_abs_out, y_len,
                                                     policy, nullptr);
    if (st != Status::kOk) {
        return st;
    }

    std::uint32_t spr = w->layout.sblocks_per_row;
    return detail::verify_then_commit(w->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        double acc = 0.0;
        double cond = 0.0;
        for (std::uint32_t sb = 0u; sb < spr; ++sb) {
            std::size_t sbidx = (static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(w->layout.out_dim) + static_cast<std::size_t>(r)) *
                           static_cast<std::size_t>(spr) + static_cast<std::size_t>(sb);
            float dv = 0.0f, dmv = 0.0f;
            if ((st = detail::load_scale(w->d, sbidx, w->layout.scale_dtype,
                                    policy, nullptr, &dv)) != Status::kOk ||
                (st = detail::load_scale(w->dmin, sbidx, w->layout.scale_dtype,
                                    policy, nullptr, &dmv)) != Status::kOk) {
                return st;
            }
            const std::uint8_t *sp = w->scales_packed + sbidx * 12u;
            const std::uint8_t *qs = w->qs + sbidx * 128u;
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                std::uint8_t sc = 0u, mn = 0u;
                (void)q4_k_unpack_scale_min(s, sp, &sc, &mn);
                double d_sc = static_cast<double>(dv) * static_cast<double>(sc);
                double d_mn = static_cast<double>(dmv) * static_cast<double>(mn);
                std::uint32_t c = s / 2u;
                std::uint32_t hi = s & 1u;
                for (std::uint32_t l = 0u; l < 32u; ++l) {
                    std::uint8_t b = qs[c * 32u + l];
                    double q4 = static_cast<double>(hi ? (b >> 4) : (b & 0x0Fu));
                    float xf = 0.0f;
                    (void)detail::filter_f32(x[static_cast<std::size_t>(sb) * 256u + static_cast<std::size_t>(s) * 32u + l],
                                        policy, 0u, Status::kErrNonFinite, nullptr, &xf);
                    double xd = static_cast<double>(xf);
                    double t_pos = d_sc * q4 * xd;
                    double t_neg = d_mn * xd;
                    acc += (t_pos - t_neg);
                    /* Factored Q4_K condition term captures cancellation */
                    cond += std::fabs(t_pos) + std::fabs(t_neg);
                }
            }
        }
        if (commit) {
            y_f64[r] = acc;
            if (cond_abs_out != nullptr) {
                cond_abs_out[r] = cond;
            }
        }
        return Status::kOk;
    });
}

namespace detail {
inline double silu_f64(double g) {
    if (g > 500.0) {
        return g;
    }
    if (g < -500.0) {
        return 0.0;
    }
    return g / (1.0 + std::exp(-g));
}

/* FP64 dot of one dequantized weight row with x(col), left to right. */
template <class XFn>
inline Status row_dot_f64(const Q8_0PlanarView *w, std::uint32_t expert_id, std::uint32_t row,
                          SubnormalPolicy policy, XFn &&x_at, double *out) {
    const std::size_t gpr = w->layout.groups_per_row;
    const std::size_t base = (static_cast<std::size_t>(expert_id) * w->layout.out_dim + row) * gpr;
    double acc = 0.0;
    for (std::size_t g = 0u; g < gpr; ++g) {
        float d = 0.0f;
        const Status st = load_scale(w->scales, base + g, w->layout.scale_dtype, policy, nullptr, &d);
        if (st != Status::kOk) {
            return st;
        }
        const std::int8_t *q = w->qs + (base + g) * kQ8_0BlockElems;
        for (std::size_t k = 0u; k < kQ8_0BlockElems; ++k) {
            acc += (static_cast<double>(d) * static_cast<double>(q[k])) * x_at(g * kQ8_0BlockElems + k);
        }
    }
    *out = acc;
    return Status::kOk;
}

template <class XFn>
inline Status row_dot_f64(const Q4_KPlanarView *w, std::uint32_t expert_id, std::uint32_t row,
                          SubnormalPolicy policy, XFn &&x_at, double *out) {
    const std::size_t spr = w->layout.sblocks_per_row;
    const std::size_t base = (static_cast<std::size_t>(expert_id) * w->layout.out_dim + row) * spr;
    double acc = 0.0;
    for (std::size_t sb = 0u; sb < spr; ++sb) {
        float d = 0.0f, dm = 0.0f;
        Status st = Status::kOk;
        if ((st = load_scale(w->d, base + sb, w->layout.scale_dtype, policy, nullptr, &d)) != Status::kOk ||
            (st = load_scale(w->dmin, base + sb, w->layout.scale_dtype, policy, nullptr, &dm)) != Status::kOk) {
            return st;
        }
        const std::uint8_t *sp = w->scales_packed + (base + sb) * kQ4_KScalesBytes;
        const std::uint8_t *qs = w->qs + (base + sb) * kQ4_KQsBytes;
        for (std::uint32_t s = 0u; s < kQ4_KSubblocks; ++s) {
            std::uint8_t sc = 0u, mn = 0u;
            (void)q4_k_unpack_scale_min(s, sp, &sc, &mn);
            for (std::uint32_t l = 0u; l < kQ4_KSubblockElems; ++l) {
                const std::uint32_t b = qs[(s / 2u) * 32u + l];
                const double q = static_cast<double>((s & 1u) != 0u ? (b >> 4) : (b & 0x0Fu));
                const double wv = static_cast<double>(d) * static_cast<double>(sc) * q -
                                  static_cast<double>(dm) * static_cast<double>(mn);
                acc += wv * x_at(sb * kQ4_KSblockElems + s * kQ4_KSubblockElems + l);
            }
        }
    }
    *out = acc;
    return Status::kOk;
}

template <class View>
inline Status swiglu_fp64_oracle(const View *gate, const View *up, const View *down,
                                 std::uint32_t expert_id,
                                 const float *x, std::size_t x_len, double router_weight,
                                 double *ff_scratch_f64, std::size_t ff_scratch_len,
                                 double *y_f64, std::size_t y_len, SubnormalPolicy policy) {
    Status st = validate_swiglu_views(gate, up, down, expert_id, y_len);
    if (st != Status::kOk) {
        return st;
    }
    if (!valid_subnormal_policy(policy) || ff_scratch_f64 == nullptr || y_f64 == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (!is_finite(router_weight)) {
        return Status::kErrNonFinite;
    }
    const std::uint32_t d_ff = gate->layout.out_dim;
    if (ff_scratch_len < static_cast<std::size_t>(d_ff)) {
        return Status::kErrScratchTooSmall;
    }
    st = validate_x(x, x_len, gate->layout.in_dim, policy, nullptr);
    if (st != Status::kOk) {
        return st;
    }
    if (!writes_disjoint({{x, x_len * sizeof(float), false},
                          slab_range(gate), slab_range(up), slab_range(down),
                          {y_f64, y_len * sizeof(double), true},
                          {ff_scratch_f64, static_cast<std::size_t>(d_ff) * sizeof(double), true}})) {
        return Status::kErrInvalidArg;
    }
    auto x_at = [&](std::size_t i) {
        float xf = 0.0f; /* x already validated under this policy */
        (void)filter_f32(x[i], policy, 0u, Status::kErrNonFinite, nullptr, &xf);
        return static_cast<double>(xf);
    };
    for (std::uint32_t r = 0u; r < d_ff; ++r) {
        double g = 0.0, u = 0.0;
        if ((st = row_dot_f64(gate, expert_id, r, policy, x_at, &g)) != Status::kOk ||
            (st = row_dot_f64(up, expert_id, r, policy, x_at, &u)) != Status::kOk) {
            return st;
        }
        ff_scratch_f64[r] = silu_f64(g) * u;
    }
    return verify_then_commit(down->layout.out_dim, [&](std::uint32_t r, bool commit) -> Status {
        double acc = 0.0;
        const Status row_st = row_dot_f64(down, expert_id, r, policy,
                                          [&](std::size_t i) { return ff_scratch_f64[i]; }, &acc);
        if (row_st != Status::kOk) {
            return row_st;
        }
        const double v = acc * router_weight;
        if (!is_finite(v)) {
            return Status::kErrOverflow;
        }
        if (commit) {
            y_f64[r] = v;
        }
        return Status::kOk;
    });
}
} // namespace detail

inline Status swiglu_q8_0_fp64_oracle(const Q8_0PlanarView *gate, const Q8_0PlanarView *up,
                                      const Q8_0PlanarView *down, std::uint32_t expert_id,
                                      const float *x, std::size_t x_len, double router_weight,
                                      double *ff_scratch_f64, std::size_t ff_scratch_len,
                                      double *y_f64, std::size_t y_len, SubnormalPolicy policy) {
    return detail::swiglu_fp64_oracle(gate, up, down, expert_id, x, x_len, router_weight,
                                      ff_scratch_f64, ff_scratch_len, y_f64, y_len, policy);
}

inline Status swiglu_q4_k_fp64_oracle(const Q4_KPlanarView *gate, const Q4_KPlanarView *up,
                                      const Q4_KPlanarView *down, std::uint32_t expert_id,
                                      const float *x, std::size_t x_len, double router_weight,
                                      double *ff_scratch_f64, std::size_t ff_scratch_len,
                                      double *y_f64, std::size_t y_len, SubnormalPolicy policy) {
    return detail::swiglu_fp64_oracle(gate, up, down, expert_id, x, x_len, router_weight,
                                      ff_scratch_f64, ff_scratch_len, y_f64, y_len, policy);
}

/* =========================================================================
 * Prefix-Reuse & Cold-Expert vs PCIe-Staging Simulator ([MODEL_ASSUMPTION])
 *
 * The paper-anchor profile's drift and token inputs were chosen to land on the
 * paper's prefix-reuse and TTFT figures, so agreement there is calibration, not
 * evidence. Simulator output is never a measured result.
 * ========================================================================= */
enum class SimProfileId : std::int32_t {
    kPaperAnchorB8Bf16 = 0,
    kNemoChonk95B        = 1,
    kDeepSeekV41Flash   = 2
};

struct SimParams {
    const char *name;
    /* Architecture parameters (sourced vs [MODEL_ASSUMPTION] is marked per profile) */
    std::uint32_t num_layers;
    std::uint32_t num_experts;
    std::uint32_t active_experts_per_tok;
    std::uint32_t hidden_dim;
    std::uint32_t expert_ffn_dim;
    double   bytes_per_expert_param; /* [MODEL_ASSUMPTION] effective packed bpp */
    /* Serving & hardware parameters — all [MODEL_ASSUMPTION] unless anchored */
    std::uint32_t batch_size;
    double   cold_expert_frac;       /* fraction of routed experts on host RAM */
    double   pcie_h2d_bw_gbps;       /* effective PCIe H2D streaming bandwidth */
    double   cpu_ddr_bw_gbps;        /* effective CPU DRAM BW for cold experts */
    double   gpu_hot_step_ms;        /* per-token GPU hot path time (ms) */
    double   pcie_launch_stall_ms;   /* per-layer staging fence/eviction stall */
    double   combine_overhead_ms;    /* host-to-GPU activation return overhead */
    double   non_exact_speed_ratio;  /* TwinCore / non-exact step throughput */
    /* Multi-turn prefix-cache residency model ([MODEL_ASSUMPTION]) */
    std::uint32_t num_turns;
    double   shared_prefix_tokens;   /* target reusable prefix tokens/request */
    double   new_tokens_per_turn;    /* fresh uncached tokens/turn */
    double   prefill_ms_per_tok;     /* incremental prefill latency per token */
    double   non_exact_drift_prob;   /* per-token greedy flip prob (0 = exact) */
};

struct SimResult {
    double bytes_per_expert_mb;
    double bytes_staged_per_tok_mb;
    double bytes_act_transfer_per_tok_kb;
    double pcie_bytes_saved_ratio;

    double step_ms_staging;
    double step_ms_twincore;
    double step_ms_nonexact;

    double tok_s_staging;
    double tok_s_twincore;
    double tok_s_nonexact;

    double speedup_vs_staging;
    double pct_of_nonexact;

    double avg_prefix_reused_twincore;
    double avg_prefix_reused_nonexact;
    double prefix_reuse_gain_ratio;

    double ttft_ms_twincore;
    double ttft_ms_nonexact;
    double ttft_reduction_pct;
    double ttft_speedup;

    double cpu_bound_overlap_ratio;
    bool   staging_dominates_step;
};

inline Status sim_get_profile(SimProfileId id, SimParams *out) {
    if (out == nullptr) {
        return Status::kErrInvalidArg;
    }
    SimParams prof{};
    switch (id) {
    case SimProfileId::kPaperAnchorB8Bf16:
        /* Anchored to arXiv:2612.28716 outcomes (114->272 tok/req, -41.81% TTFT);
         * internal bandwidth/latency/drift parameters are [MODEL_ASSUMPTION]. */
        prof.name                   = "TwinCore Paper Anchor (B=8 BF16 chat, [MODEL_ASSUMPTION] internals)";
        prof.num_layers             = 40u;
        prof.num_experts            = 256u;
        prof.active_experts_per_tok = 8u;
        prof.hidden_dim             = 2048u;
        prof.expert_ffn_dim         = 512u;
        prof.bytes_per_expert_param = 1.00;   /* [MODEL_ASSUMPTION] FP8 cap anchor */
        prof.batch_size             = 8u;
        prof.cold_expert_frac       = 0.50;   /* [MODEL_ASSUMPTION] */
        prof.pcie_h2d_bw_gbps       = 24.0;   /* [MODEL_ASSUMPTION] PCIe 4.0 x16 eff. */
        prof.cpu_ddr_bw_gbps        = 75.0;   /* [MODEL_ASSUMPTION] dual/quad DDR5 eff. */
        prof.gpu_hot_step_ms        = 24.0;   /* [MODEL_ASSUMPTION] */
        prof.pcie_launch_stall_ms   = 0.52;   /* [MODEL_ASSUMPTION] fence/eviction stall */
        prof.combine_overhead_ms    = 1.20;   /* [MODEL_ASSUMPTION] */
        prof.non_exact_speed_ratio  = 0.978;  /* Paper: 97.8% of non-exact hybrid */
        prof.num_turns              = 6u;     /* [MODEL_ASSUMPTION] */
        prof.shared_prefix_tokens   = 272.0;  /* Paper: 272 tok/req exact reuse */
        prof.new_tokens_per_turn    = 220.0;  /* [MODEL_ASSUMPTION] yields -41.81% TTFT */
        prof.prefill_ms_per_tok     = 0.25;   /* [MODEL_ASSUMPTION] */
        prof.non_exact_drift_prob   = 0.00762;/* [MODEL_ASSUMPTION] yields ~114 tok/req */
        *out = prof;
        return Status::kOk;

    case SimProfileId::kNemoChonk95B:
        /* Sourced: 72 sublayers, E=512 routed, k=10 (+1 shared), 95.2B/6.7B active.
         * H, d_ff, bpp, BW, latency, drift are [MODEL_ASSUMPTION]. */
        prof.name                   = "NemoChonk-Nano-95B / Mistral 5 Nano ([MODEL_ASSUMPTION] host experts)";
        prof.num_layers             = 72u;
        prof.num_experts            = 512u;
        prof.active_experts_per_tok = 10u;
        prof.hidden_dim             = 3072u;  /* [MODEL_ASSUMPTION] */
        prof.expert_ffn_dim         = 768u;   /* [MODEL_ASSUMPTION] */
        prof.bytes_per_expert_param = 0.5625; /* [MODEL_ASSUMPTION] ~Q4_K / MXFP4 eff. */
        prof.batch_size             = 4u;     /* [MODEL_ASSUMPTION] */
        prof.cold_expert_frac       = 0.45;   /* [MODEL_ASSUMPTION] B70 32 GB overflow */
        prof.pcie_h2d_bw_gbps       = 24.0;   /* [MODEL_ASSUMPTION] */
        prof.cpu_ddr_bw_gbps        = 80.0;   /* [MODEL_ASSUMPTION] */
        prof.gpu_hot_step_ms        = 11.5;   /* [MODEL_ASSUMPTION] */
        prof.pcie_launch_stall_ms   = 0.28;   /* [MODEL_ASSUMPTION] */
        prof.combine_overhead_ms    = 0.90;   /* [MODEL_ASSUMPTION] */
        prof.non_exact_speed_ratio  = 0.978;  /* Paper anchor transfer [MODEL_ASSUMPTION] */
        prof.num_turns              = 8u;     /* [MODEL_ASSUMPTION] */
        prof.shared_prefix_tokens   = 2048.0; /* [MODEL_ASSUMPTION] */
        prof.new_tokens_per_turn    = 256.0;  /* [MODEL_ASSUMPTION] */
        prof.prefill_ms_per_tok     = 0.35;   /* [MODEL_ASSUMPTION] */
        prof.non_exact_drift_prob   = 0.0020; /* [MODEL_ASSUMPTION] */
        *out = prof;
        return Status::kOk;

    case SimProfileId::kDeepSeekV41Flash:
        /* Sourced: 40 CED layers (20 enc + 20 dec), 552B core + 196B Engram = 748B.
         * E=384, k=8, H=4096, d_ff=1536, bpp, BW, drift are [MODEL_ASSUMPTION]. */
        prof.name                   = "DeepSeek-V4.1-Flash-1214 ([MODEL_ASSUMPTION] host experts)";
        prof.num_layers             = 40u;
        prof.num_experts            = 384u;
        prof.active_experts_per_tok = 8u;
        prof.hidden_dim             = 4096u;  /* [MODEL_ASSUMPTION] */
        prof.expert_ffn_dim         = 1536u;  /* [MODEL_ASSUMPTION] */
        prof.bytes_per_expert_param = 0.5625; /* [MODEL_ASSUMPTION] Q4_K / UD-Q4_K_XL */
        prof.batch_size             = 4u;     /* [MODEL_ASSUMPTION] */
        prof.cold_expert_frac       = 0.60;   /* [MODEL_ASSUMPTION] host-resident pool */
        prof.pcie_h2d_bw_gbps       = 26.0;   /* [MODEL_ASSUMPTION] */
        prof.cpu_ddr_bw_gbps        = 180.0;  /* [MODEL_ASSUMPTION] multi-ch DDR5 EPYC */
        prof.gpu_hot_step_ms        = 18.0;   /* [MODEL_ASSUMPTION] */
        prof.pcie_launch_stall_ms   = 0.45;   /* [MODEL_ASSUMPTION] */
        prof.combine_overhead_ms    = 1.40;   /* [MODEL_ASSUMPTION] */
        prof.non_exact_speed_ratio  = 0.978;  /* Paper anchor transfer [MODEL_ASSUMPTION] */
        prof.num_turns              = 8u;     /* [MODEL_ASSUMPTION] */
        prof.shared_prefix_tokens   = 4096.0; /* [MODEL_ASSUMPTION] */
        prof.new_tokens_per_turn    = 320.0;  /* [MODEL_ASSUMPTION] */
        prof.prefill_ms_per_tok     = 0.55;   /* [MODEL_ASSUMPTION] */
        prof.non_exact_drift_prob   = 0.0015; /* [MODEL_ASSUMPTION] */
        *out = prof;
        return Status::kOk;

    default:
        return Status::kErrInvalidArg;
    }
}

inline Status sim_run(const SimParams *p, SimResult *out) {
    if (p == nullptr || out == nullptr) {
        return Status::kErrInvalidArg;
    }
    if (p->num_layers == 0u || p->num_experts == 0u ||
        p->active_experts_per_tok == 0u ||
        p->active_experts_per_tok > p->num_experts ||
        p->hidden_dim == 0u || p->expert_ffn_dim == 0u ||
        p->batch_size == 0u || p->num_turns == 0u) {
        return Status::kErrBadDim;
    }
    if (!detail::is_finite(p->bytes_per_expert_param) || p->bytes_per_expert_param <= 0.0 ||
        !detail::is_finite(p->cold_expert_frac) || p->cold_expert_frac < 0.0 || p->cold_expert_frac > 1.0 ||
        !detail::is_finite(p->pcie_h2d_bw_gbps) || p->pcie_h2d_bw_gbps <= 0.0 ||
        !detail::is_finite(p->cpu_ddr_bw_gbps) || p->cpu_ddr_bw_gbps <= 0.0 ||
        !detail::is_finite(p->gpu_hot_step_ms) || p->gpu_hot_step_ms <= 0.0 ||
        !detail::is_finite(p->pcie_launch_stall_ms) || p->pcie_launch_stall_ms < 0.0 ||
        !detail::is_finite(p->combine_overhead_ms) || p->combine_overhead_ms < 0.0 ||
        !detail::is_finite(p->non_exact_speed_ratio) || p->non_exact_speed_ratio <= 0.0 ||
        p->non_exact_speed_ratio > 1.0 ||
        !detail::is_finite(p->shared_prefix_tokens) || p->shared_prefix_tokens < 0.0 ||
        !detail::is_finite(p->new_tokens_per_turn) || p->new_tokens_per_turn <= 0.0 ||
        !detail::is_finite(p->prefill_ms_per_tok) || p->prefill_ms_per_tok <= 0.0 ||
        !detail::is_finite(p->non_exact_drift_prob) || p->non_exact_drift_prob < 0.0 ||
        p->non_exact_drift_prob >= 1.0) {
        return Status::kErrInvalidArg;
    }

    /* SwiGLU expert parameters = 3 * hidden_dim * expert_ffn_dim (gate, up, down) */
    double expert_params = 3.0 * static_cast<double>(p->hidden_dim) * static_cast<double>(p->expert_ffn_dim);
    double expert_bytes  = expert_params * p->bytes_per_expert_param;

    /* Expected distinct cold experts per layer across batch (coupon-collector) */
    double k_cold_draws = static_cast<double>(p->batch_size) * static_cast<double>(p->active_experts_per_tok) *
                          p->cold_expert_frac;
    double cold_pool = static_cast<double>(p->num_experts) * p->cold_expert_frac;
    double unique_cold_per_layer = 0.0;
    if (cold_pool > 0.0 && k_cold_draws > 0.0) {
        /* A pool of at most one expert is always fully touched (and 1 - 1/pool <= 0). */
        unique_cold_per_layer = (cold_pool <= 1.0)
            ? cold_pool
            : cold_pool * (1.0 - std::pow(1.0 - 1.0 / cold_pool, k_cold_draws));
    }

    double staged_bytes_per_step = static_cast<double>(p->num_layers) * unique_cold_per_layer * expert_bytes;
    double staged_bytes_per_tok  = staged_bytes_per_step / static_cast<double>(p->batch_size);

    /* TwinCore in-place CPU cold execution transfers only activations + outputs (FP32 safe = 4 B, send+recv = 2x) */
    double act_bytes_per_tok = static_cast<double>(p->num_layers) * static_cast<double>(p->active_experts_per_tok) *
                               p->cold_expert_frac * static_cast<double>(p->hidden_dim) * 2.0 * 4.0;
    double act_bytes_per_step = act_bytes_per_tok * static_cast<double>(p->batch_size);

    /* Time per decode step (ms): GB/s == 1e6 bytes/ms (SI) */
    double t_pcie_h2d_ms = staged_bytes_per_step / (p->pcie_h2d_bw_gbps * 1.0e6);
    double t_stall_ms    = (p->cold_expert_frac > 0.0)
        ? static_cast<double>(p->num_layers) * p->pcie_launch_stall_ms : 0.0;
    double step_staging  = p->gpu_hot_step_ms + t_pcie_h2d_ms + t_stall_ms;

    double t_cpu_cold_ms = staged_bytes_per_step / (p->cpu_ddr_bw_gbps * 1.0e6);
    double t_act_ms      = act_bytes_per_step / (p->pcie_h2d_bw_gbps * 1.0e6);
    double overlap_ms    = (t_cpu_cold_ms > p->gpu_hot_step_ms)
        ? t_cpu_cold_ms : p->gpu_hot_step_ms;
    double combine_ms    = (p->cold_expert_frac > 0.0)
        ? (p->combine_overhead_ms + t_act_ms) : 0.0;
    double step_twincore = overlap_ms + combine_ms;
    double step_nonexact = (p->cold_expert_frac > 0.0)
        ? (step_twincore * p->non_exact_speed_ratio) : step_twincore;

    /* Multi-turn prefix-cache survival: geometric first greedy divergence model */
    double reused_tc = p->shared_prefix_tokens;
    double reused_ne = p->shared_prefix_tokens;
    if (p->cold_expert_frac > 0.0 && p->non_exact_drift_prob > 0.0 &&
        p->shared_prefix_tokens > 0.0) {
        double q = p->non_exact_drift_prob;
        reused_ne = ((1.0 - q) / q) * (1.0 - std::pow(1.0 - q, p->shared_prefix_tokens));
        if (reused_ne > p->shared_prefix_tokens) {
            reused_ne = p->shared_prefix_tokens;
        }
    }

    double missed_ne = p->shared_prefix_tokens - reused_ne;
    double ttft_tc   = p->new_tokens_per_turn * p->prefill_ms_per_tok;
    double ttft_ne   = (p->new_tokens_per_turn + missed_ne) * p->prefill_ms_per_tok;

    SimResult res{};
    res.bytes_per_expert_mb          = expert_bytes / (1024.0 * 1024.0);
    res.bytes_staged_per_tok_mb      = staged_bytes_per_tok / (1024.0 * 1024.0);
    res.bytes_act_transfer_per_tok_kb = act_bytes_per_tok / 1024.0;
    res.pcie_bytes_saved_ratio       = (act_bytes_per_tok > 0.0)
        ? (staged_bytes_per_tok / act_bytes_per_tok) : 0.0;

    res.step_ms_staging  = step_staging;
    res.step_ms_twincore = step_twincore;
    res.step_ms_nonexact = step_nonexact;

    res.tok_s_staging  = (1000.0 * static_cast<double>(p->batch_size)) / step_staging;
    res.tok_s_twincore = (1000.0 * static_cast<double>(p->batch_size)) / step_twincore;
    res.tok_s_nonexact = (1000.0 * static_cast<double>(p->batch_size)) / step_nonexact;

    res.speedup_vs_staging = res.tok_s_twincore / res.tok_s_staging;
    res.pct_of_nonexact    = 100.0 * (res.tok_s_twincore / res.tok_s_nonexact);

    res.avg_prefix_reused_twincore = reused_tc;
    res.avg_prefix_reused_nonexact = reused_ne;
    res.prefix_reuse_gain_ratio    = (reused_ne > 0.0) ? (reused_tc / reused_ne) : 0.0;

    res.ttft_ms_twincore    = ttft_tc;
    res.ttft_ms_nonexact    = ttft_ne;
    res.ttft_reduction_pct  = (ttft_ne > 0.0) ? 100.0 * (1.0 - (ttft_tc / ttft_ne)) : 0.0;
    res.ttft_speedup        = (ttft_tc > 0.0) ? (ttft_ne / ttft_tc) : 0.0;

    res.cpu_bound_overlap_ratio = t_cpu_cold_ms / p->gpu_hot_step_ms;
    res.staging_dominates_step  = (t_pcie_h2d_ms + t_stall_ms) > p->gpu_hot_step_ms;
    for (double v : {res.tok_s_staging, res.tok_s_twincore, res.tok_s_nonexact,
                     res.speedup_vs_staging, res.pct_of_nonexact, res.bytes_staged_per_tok_mb,
                     res.bytes_act_transfer_per_tok_kb, res.pcie_bytes_saved_ratio,
                     res.prefix_reuse_gain_ratio, res.ttft_ms_twincore, res.ttft_ms_nonexact,
                     res.ttft_speedup, res.cpu_bound_overlap_ratio}) {
        if (!detail::is_finite(v)) {
            return Status::kErrOverflow;
        }
    }
    *out = res;
    return Status::kOk;
}

/* Human-readable status string */
inline const char *status_str(Status st) {
    switch (st) {
    case Status::kOk: return "kOk";
    case Status::kErrInvalidArg: return "kErrInvalidArg";
    case Status::kErrBadMagic: return "kErrBadMagic";
    case Status::kErrBadVersion: return "kErrBadVersion";
    case Status::kErrBadDim: return "kErrBadDim";
    case Status::kErrBadExpertId: return "kErrBadExpertId";
    case Status::kErrBadDtype: return "kErrBadDtype";
    case Status::kErrBadAlignment: return "kErrBadAlignment";
    case Status::kErrTruncatedBuffer: return "kErrTruncatedBuffer";
    case Status::kErrOverlapPlanes: return "kErrOverlapPlanes";
    case Status::kErrSizeOverflow: return "kErrSizeOverflow";
    case Status::kErrNonFinite: return "kErrNonFinite";
    case Status::kErrSubnormal: return "kErrSubnormal";
    case Status::kErrOverflow: return "kErrOverflow";
    case Status::kErrScratchTooSmall: return "kErrScratchTooSmall";
    }
    return "kErrUnknown";
}

} // namespace b70::twincore
