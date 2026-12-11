#pragma once
// dflash2_kernels.hpp: Round 19 Track 1 — Native DFlash2 Drafter Kernels & Host References.
// Target model: incoai/Inkling-2-Mini-DFlash2 (5-layer Qwen3 SWA-2048 backbone, B=8, E=2304, F=6912,
// HQ=32, HKV=8, HD=128, conv_kernel_size=2, conv_group_size=16, selector_rank=256, selector_top_k=16,
// final_logit_softcapping=30.0, selector_softcap_mode="after_correction", mask_token_id=200056).
//
// Building blocks provided (each with overflow-safe Plan::validate / Plan::make, exact host reference,
// and strictly IEEE 0-spill grf_size<128> reqd_sub_group_size(16) SYCL device kernel):
//   1. dflash2_conv           : Pre/post grouped dynamic depthwise conv across B slots (side=0/1, K=2, G=16),
//                               with optional fused FP16 output for feeding dspreg / dsp_mm_x.
//   2. dflash2_topk16         : Per-slot top-16 extraction over Vs logits (with optional shortlist hmap),
//                               strict total order (finite > non-finite, desc value, asc token ID),
//                               2-stage SG16 bitonic-merge SYCL kernel + exact host bitonic emulator.
//   3. dflash2_selector_gate  : gate = selector_hidden * y ([n_draft][R] from [n_draft][E]), F32 & Q8_0.
//   4. dflash2_selector_score : [n_draft][16][16] bilinear transition scores with anchor at pos 1,
//                               predecessor chaining at pos 2..n_draft, F32 & Q8_0 codebooks,
//                               and explicit SoftcapMode (None / BeforeCorrection / AfterCorrection).
//   5. dflash2_walk_lattice   : Exact CPU greedy lattice walk matching common/speculative.cpp:1783-1838,
//                               returning draft[0..n_out-1] and calibrated per-step confidence probs[0..n_out-1].
//
// Host-only mode: define INK_DFLASH2_HOST_ONLY before including this header (no SYCL headers included).
// Zero macros are defined by this header.

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#ifndef INK_DFLASH2_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::dflash2 {

// ---- Inkling-2-Mini-DFlash2 canonical constants ---------------------------------------------------------------

inline constexpr int SG_SIZE = 16;          // Xe2 sub-group width
inline constexpr int GRF_SIZE = 128;        // Explicit GRF budget (0 spills)
inline constexpr int DEFAULT_B = 8;         // Block size (1 anchor + 7 draft slots)
inline constexpr int MAX_B = 16;            // Max supported block size (covers Ripple-16 too)
inline constexpr int MAX_DRAFT = MAX_B - 1; // Max draft steps per block
inline constexpr int DEFAULT_E = 2304;      // Hidden size
inline constexpr int DEFAULT_CONV_K = 2;    // Dynamic conv kernel taps
inline constexpr int MAX_CONV_K = 8;        // Upper guard on conv kernel taps
inline constexpr int DEFAULT_CONV_G = 16;   // Channels per dynamic conv group
inline constexpr int TOP_K = 16;            // Selector top-k candidates (matches SG_SIZE)
inline constexpr int DEFAULT_RANK = 256;    // Selector bilinear rank R
inline constexpr int SCORE_R_TILE = 128;    // SLM tile along rank R (16 KiB total SLM)
inline constexpr int TOPK_AG = 32;          // Stage-1 chunks per row for topk16
inline constexpr int TOPK_WG = 256;         // Work-group size for topk16 (16 SG16s)
inline constexpr int GGUF_Q8_BLK = 32;      // Elements per GGUF Q8_0 block
inline constexpr int GGUF_Q8_BYTES = 34;    // 2-byte FP16 scale + 32 int8 codes

enum class SoftcapMode : int {
    None = 0,             // No softcap applied in selector
    BeforeCorrection = 1, // llama.cpp default: softcap(unary) + bilinear_corr
    AfterCorrection = 2,  // Inkling-2-Mini-DFlash2: softcap(unary + bilinear_corr)
};

// ---- overflow-safe arithmetic, pointer validation, and exact IEEE helpers -------------------------------------

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool mul3_ok(size_t a, size_t b, size_t c, size_t &out) noexcept {
    size_t ab = 0;
    return mul_ok(a, b, ab) && mul_ok(ab, c, out);
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t x = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - x;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}

inline bool softcap_mode_ok(SoftcapMode m) noexcept {
    return m == SoftcapMode::None || m == SoftcapMode::BeforeCorrection || m == SoftcapMode::AfterCorrection;
}

inline bool is_finite_f32(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return (u & 0x7F800000u) != 0x7F800000u;
}

inline bool is_nan_f32(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return (u & 0x7FFFFFFFu) > 0x7F800000u;
}

// Exact IEEE-754 binary16 -> binary32 decode (portable across host and SYCL device, zero UB).
inline uint32_t f16_to_f32_bits(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return s;
        const float sub = static_cast<float>(m) * 0x1p-24f;
        return std::bit_cast<uint32_t>(sub) | s;
    }
    if (e == 31u) {
        if (m == 0u) return s | 0x7F800000u;
        return s | 0x7FC00000u | (m << 13);
    }
    return s | ((e + 112u) << 23) | (m << 13);
}

inline float f16_to_f32(uint16_t h) noexcept { return std::bit_cast<float>(f16_to_f32_bits(h)); }

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches sycl::half cast bit-for-bit).
inline uint16_t f32_to_f16_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu));
    if (abs_u >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u >= 0x38800000u) {
        const uint32_t exp_m = abs_u - 0x38000000u;
        const uint32_t round_bias = 0x0FFFu + ((exp_m >> 13) & 1u);
        return static_cast<uint16_t>(sign | ((exp_m + round_bias) >> 13));
    }
    if (abs_u <= 0x33000000u) return static_cast<uint16_t>(sign);
    const uint32_t e = abs_u >> 23;
    const uint32_t sh = 126u - e;
    const uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
    uint32_t q = mant >> sh;
    const uint32_t rem = mant & ((1u << sh) - 1u);
    const uint32_t half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    return static_cast<uint16_t>(sign | q);
}

// Decode element `col` of row `row` in a GGUF Q8_0 matrix ([rows][cols/32] blocks of 34 bytes).
inline float read_q8_elem(const uint8_t *base, int row, int col, int cols) noexcept {
    const size_t n_blks = static_cast<size_t>(cols / GGUF_Q8_BLK);
    const size_t blk_idx = static_cast<size_t>(row) * n_blks + static_cast<size_t>(col / GGUF_Q8_BLK);
    const uint8_t *blk = base + blk_idx * static_cast<size_t>(GGUF_Q8_BYTES);
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float d = f16_to_f32(d_bits);
    const int8_t q = static_cast<int8_t>(blk[2 + (col % GGUF_Q8_BLK)]);
    return static_cast<float>(q) * d;
}

inline bool q8_matrix_bytes_checked(int rows, int cols, size_t &out) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % GGUF_Q8_BLK) != 0) return false;
    return mul3_ok(static_cast<size_t>(rows), static_cast<size_t>(cols / GGUF_Q8_BLK),
                   static_cast<size_t>(GGUF_Q8_BYTES), out);
}

// Softcap helper: cap * tanh(x / cap) when cap > 0, rejecting ANY non-finite input (NaN, +Inf, -Inf) as -INFINITY
// so overflowing sums can NEVER be promoted to +-cap (e.g. -30 or +30).
inline float apply_softcap_host(float x, float cap) noexcept {
    if (!is_finite_f32(x)) return -std::numeric_limits<float>::infinity();
    if (cap <= 0.0f) return x;
    return cap * std::tanh(x / cap);
}

// Standard SWA cutoff (matches llama-hparams.h:598 LLAMA_SWA_TYPE_STANDARD):
// Cached key kp is masked for query position qp iff qp - kp >= win (using widened int64 arithmetic).
// Block keys (j >= nctx) are non-causal and ALWAYS admitted.
inline constexpr bool swa_cached_key_masked(int qp, int kp, int win) noexcept {
    return (static_cast<int64_t>(qp) - static_cast<int64_t>(kp)) >= static_cast<int64_t>(win);
}

// Strict total order on top-k candidates (val, id):
//   1. Finite values ALWAYS beat non-finite values (NaN, +Inf, -Inf are rejected).
//   2. Among two finite values: larger value wins; exact ties break by smaller token ID.
//   3. Among two non-finite values: smaller token ID wins (canonical output value is -INFINITY).
// Because this is a strict total order on distinct IDs, parallel tree / bitonic merges are associative & exact.
struct Cand {
    float val;
    int32_t id;
};

inline Cand make_cand(float raw_val, int32_t id) noexcept {
    if (!is_finite_f32(raw_val)) {
        return Cand{-std::numeric_limits<float>::infinity(), id};
    }
    return Cand{raw_val, id};
}

inline Cand make_sentinel_cand() noexcept {
    return Cand{-std::numeric_limits<float>::infinity(), std::numeric_limits<int32_t>::max()};
}

inline bool cand_better(const Cand &a, const Cand &b) noexcept {
    const bool af = is_finite_f32(a.val);
    const bool bf = is_finite_f32(b.val);
    if (af != bf) return af;
    if (!af) return a.id < b.id;
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
}

// Host-side 16-lane bitonic sort (ascending or descending) and 16+16 bitonic top-16 merge.
// Mirrors the exact SG16 permute_group_by_xor schedule of the SYCL topk16 kernel.
inline void bitonic_sort16_host(Cand lanes[TOP_K], bool ascending) noexcept {
    for (int k = 2; k <= TOP_K; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            Cand next[TOP_K];
            for (int ln = 0; ln < TOP_K; ++ln) {
                const int partner = ln ^ j;
                const Cand a = lanes[ln];
                const Cand b = lanes[partner];
                const bool dir_desc = ((ln & k) == 0) ? !ascending : ascending;
                const bool keep_better = (ln < partner) == dir_desc;
                const bool a_is_better = cand_better(a, b);
                next[ln] = (keep_better ? a_is_better : !a_is_better) ? a : b;
            }
            for (int ln = 0; ln < TOP_K; ++ln) lanes[ln] = next[ln];
        }
    }
}

// Merge sorted-descending `acc[0..15]` with arbitrary `inc[0..15]`, writing sorted-descending top-16 back to `acc`.
inline void bitonic_merge_top16_host(Cand acc[TOP_K], const Cand inc_in[TOP_K], bool inc_already_desc) noexcept {
    Cand inc[TOP_K];
    if (inc_already_desc) {
        for (int ln = 0; ln < TOP_K; ++ln) inc[ln] = inc_in[TOP_K - 1 - ln]; // reverse -> ascending
    } else {
        for (int ln = 0; ln < TOP_K; ++ln) inc[ln] = inc_in[ln];
        bitonic_sort16_host(inc, /*ascending=*/true);
    }
    // Stage 0 of 32-element descending bitonic merge: acc[0..15] (desc) vs inc[0..15] (asc).
    for (int ln = 0; ln < TOP_K; ++ln) {
        if (cand_better(inc[ln], acc[ln])) acc[ln] = inc[ln];
    }
    // Final 4 descending merge stages (stride 8, 4, 2, 1) on the 16-element bitonic sequence.
    for (int stride = TOP_K >> 1; stride > 0; stride >>= 1) {
        Cand next[TOP_K];
        for (int ln = 0; ln < TOP_K; ++ln) {
            const int partner = ln ^ stride;
            const Cand a = acc[ln];
            const Cand b = acc[partner];
            const bool hi_lane = (ln & stride) == 0;
            const bool a_is_better = cand_better(a, b);
            next[ln] = (hi_lane ? a_is_better : !a_is_better) ? a : b;
        }
        for (int ln = 0; ln < TOP_K; ++ln) acc[ln] = next[ln];
    }
}

} // namespace detail

// ===============================================================================================================
// 1. dflash2_conv: Pre/Post 2-Tap Grouped Dynamic Depthwise Conv (matches dflash2.cpp:53-116)
// ===============================================================================================================
// Layout (all contiguous row-major, matching GGML ne0-fastest):
//   hidden  : [B][E]                        (F32)
//   dynamic : [B][2][K][n_groups]           (F32, n_groups = E / group_size; flat row stride = 2 * K * n_groups)
//   base    : [2][K][E]                     (F32, flat offset = (side * K + tap) * E + c)
//   out     : [B][E]                        (F32, disjoint from hidden / dynamic / base)
//   out_h16 : optional [B][E]               (uint16_t / sycl::half bits, nullable, disjoint from inputs & out)
//
// Formula for slot t in [0, B), channel c in [0, E), group g = c / group_size, n_taps = min(K, B):
//   w(t, side, tap, c) = base[(side * K + tap) * E + c] + dynamic[t * (2*K*n_groups) + (side*K + tap)*n_groups + g]
//   x_shifted(t, tap, c) = (t >= tap) ? hidden[(t - tap) * E + c] : 0.0f
//   out[t][c] = sum_{tap=0}^{n_taps-1} w(t, side, tap, c) * x_shifted(t, tap, c)
//               (with tap=0 initializing acc directly, matching ggml's `result ? add(result, term) : term`).

struct ConvPlanInput {
    int block_size = 0;         // B in [1, MAX_B] (typically 8)
    int hidden_size = 0;        // E > 0, multiple of group_size (typically 2304)
    int kernel_size = 0;        // K in [1, MAX_CONV_K] (typically 2)
    int group_size = 0;         // G > 0, divides E (typically 16)
    int side = -1;              // 0 (pre-op) or 1 (post-op)

    const float *hidden = nullptr;
    size_t hidden_elems = 0;    // >= B * E

    const float *dynamic = nullptr;
    size_t dynamic_elems = 0;   // >= B * 2 * K * (E / G)

    const float *base = nullptr;
    size_t base_elems = 0;      // >= 2 * K * E

    float *out = nullptr;
    size_t out_elems = 0;       // >= B * E

    uint16_t *out_h16 = nullptr; // optional fused FP16 output (nullable)
    size_t out_h16_elems = 0;    // >= B * E when out_h16 != nullptr
};

class ConvPlan {
  public:
    ConvPlan() = delete;
    ConvPlan(const ConvPlan &) = default;
    ConvPlan(ConvPlan &&) = default;
    ConvPlan &operator=(const ConvPlan &) = delete;
    ConvPlan &operator=(ConvPlan &&) = delete;

    static bool validate(const ConvPlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.block_size < 1 || in.block_size > MAX_B) return fail("block_size out of [1, MAX_B]");
        if (in.hidden_size <= 0) return fail("hidden_size must be positive");
        if (in.kernel_size < 1 || in.kernel_size > MAX_CONV_K) return fail("kernel_size out of [1, MAX_CONV_K]");
        if (in.group_size <= 0 || (in.hidden_size % in.group_size) != 0)
            return fail("group_size must positively divide hidden_size");
        if (in.side != 0 && in.side != 1) return fail("side must be 0 or 1");

        const size_t B = static_cast<size_t>(in.block_size);
        const size_t E = static_cast<size_t>(in.hidden_size);
        const size_t K = static_cast<size_t>(in.kernel_size);
        const size_t n_groups = static_cast<size_t>(in.hidden_size / in.group_size);

        size_t be = 0, dyn_need = 0, base_need = 0;
        if (!detail::mul_ok(B, E, be) || be > static_cast<size_t>(INT_MAX))
            return fail("B * E overflows INT_MAX");
        size_t dyn_row = 0;
        if (!detail::mul3_ok(2u, K, n_groups, dyn_row) || !detail::mul_ok(B, dyn_row, dyn_need))
            return fail("dynamic size overflow");
        if (!detail::mul3_ok(2u, K, E, base_need))
            return fail("base size overflow");

        if (!in.hidden || !in.dynamic || !in.base || !in.out) return fail("required pointer is null");
        if (!detail::aligned_ok(in.hidden, alignof(float)) ||
            !detail::aligned_ok(in.dynamic, alignof(float)) ||
            !detail::aligned_ok(in.base, alignof(float)) ||
            !detail::aligned_ok(in.out, alignof(float))) {
            return fail("float pointer not 4-byte aligned");
        }
        if (in.hidden_elems < be) return fail("hidden_elems smaller than B * E");
        if (in.dynamic_elems < dyn_need) return fail("dynamic_elems smaller than B * 2 * K * n_groups");
        if (in.base_elems < base_need) return fail("base_elems smaller than 2 * K * E");
        if (in.out_elems < be) return fail("out_elems smaller than B * E");

        size_t h_bytes = 0, d_bytes = 0, b_bytes = 0, o_bytes = 0;
        if (!detail::mul_ok(in.hidden_elems, sizeof(float), h_bytes) ||
            !detail::mul_ok(in.dynamic_elems, sizeof(float), d_bytes) ||
            !detail::mul_ok(in.base_elems, sizeof(float), b_bytes) ||
            !detail::mul_ok(in.out_elems, sizeof(float), o_bytes)) {
            return fail("buffer byte size overflow");
        }
        if (!detail::range_ok(in.hidden, h_bytes) || !detail::range_ok(in.dynamic, d_bytes) ||
            !detail::range_ok(in.base, b_bytes) || !detail::range_ok(in.out, o_bytes)) {
            return fail("buffer extent overflows address space");
        }
        if (detail::ranges_overlap(in.out, o_bytes, in.hidden, h_bytes) ||
            detail::ranges_overlap(in.out, o_bytes, in.dynamic, d_bytes) ||
            detail::ranges_overlap(in.out, o_bytes, in.base, b_bytes)) {
            return fail("out overlaps an input buffer");
        }
        if (in.out_h16 != nullptr) {
            if (!detail::aligned_ok(in.out_h16, alignof(uint16_t))) return fail("out_h16 not 2-byte aligned");
            if (in.out_h16_elems < be) return fail("out_h16_elems smaller than B * E");
            size_t oh_bytes = 0;
            if (!detail::mul_ok(in.out_h16_elems, sizeof(uint16_t), oh_bytes) ||
                !detail::range_ok(in.out_h16, oh_bytes)) {
                return fail("out_h16 byte extent overflow");
            }
            if (detail::ranges_overlap(in.out_h16, oh_bytes, in.hidden, h_bytes) ||
                detail::ranges_overlap(in.out_h16, oh_bytes, in.dynamic, d_bytes) ||
                detail::ranges_overlap(in.out_h16, oh_bytes, in.base, b_bytes) ||
                detail::ranges_overlap(in.out_h16, oh_bytes, in.out, o_bytes)) {
                return fail("out_h16 overlaps another buffer");
            }
        }
        return true;
    }

    static ConvPlan make(const ConvPlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::dflash2::ConvPlan::make: ") + (why ? why : "invalid input"));
        }
        return ConvPlan(in);
    }

    int B() const noexcept { return in_.block_size; }
    int E() const noexcept { return in_.hidden_size; }
    int K() const noexcept { return in_.kernel_size; }
    int G() const noexcept { return in_.group_size; }
    int n_groups() const noexcept { return in_.hidden_size / in_.group_size; }
    int n_taps() const noexcept { return std::min(in_.kernel_size, in_.block_size); }
    int side() const noexcept { return in_.side; }
    const float *hidden() const noexcept { return in_.hidden; }
    const float *dynamic() const noexcept { return in_.dynamic; }
    const float *base() const noexcept { return in_.base; }
    float *out() const noexcept { return in_.out; }
    uint16_t *out_h16() const noexcept { return in_.out_h16; }

  private:
    explicit ConvPlan(const ConvPlanInput &in) noexcept : in_(in) {}
    ConvPlanInput in_;
};

inline void conv_host(const ConvPlan &plan) noexcept {
    const int B = plan.B();
    const int E = plan.E();
    const int K = plan.K();
    const int G = plan.G();
    const int n_groups = plan.n_groups();
    const int n_taps = plan.n_taps();
    const int side = plan.side();
    const float *hidden = plan.hidden();
    const float *dynamic = plan.dynamic();
    const float *base = plan.base();
    float *out = plan.out();
    uint16_t *out_h16 = plan.out_h16();

    const size_t base_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(E);
    const size_t dyn_stride = static_cast<size_t>(2) * static_cast<size_t>(K) * static_cast<size_t>(n_groups);
    const size_t dyn_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(n_groups);

    for (int t = 0; t < B; ++t) {
        const size_t dyn_row = static_cast<size_t>(t) * dyn_stride + dyn_side_off;
        for (int c = 0; c < E; ++c) {
            const int g = c / G;
            float acc = 0.0f;
            for (int tap = 0; tap < n_taps; ++tap) {
                const float wb = base[base_side_off + static_cast<size_t>(tap) * static_cast<size_t>(E) +
                                      static_cast<size_t>(c)];
                const float wd = dynamic[dyn_row + static_cast<size_t>(tap) * static_cast<size_t>(n_groups) +
                                         static_cast<size_t>(g)];
                const float w = wb + wd;
                const float xv = (t >= tap) ? hidden[static_cast<size_t>(t - tap) * static_cast<size_t>(E) +
                                                     static_cast<size_t>(c)]
                                            : 0.0f;
                const float term = w * xv;
                acc = (tap == 0) ? term : (acc + term);
            }
            const size_t out_idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            out[out_idx] = acc;
            if (out_h16 != nullptr) {
                out_h16[out_idx] = detail::f32_to_f16_bits(acc);
            }
        }
    }
}

// ===============================================================================================================
// 2. dflash2_topk16: Exact Per-Slot Top-16 Extraction Over Vs Logits
// ===============================================================================================================
// Scans `n_rows` rows (typically 7, slots 1..7), each of stride `ld` floats, examining columns [0, Vs).
// Optional `hmap` maps column index c -> real token ID hmap[c]; if null, token ID is c.
// Output `cand_ids[n_rows][16]` and `unary[n_rows][16]` are strictly sorted descending by `detail::cand_better`.
// Non-finite logits (NaN, +Inf, -Inf) are rejected (cannot beat any finite value; canonicalized to -INFINITY).
// If Vs < 16, remaining entries are filled with sentinel (id = INT32_MAX, val = -INFINITY).

struct TopKPlanInput {
    int n_rows = 0;             // [1, MAX_B] (typically 7)
    int Vs = 0;                 // Valid vocab columns to scan (> 0, <= ld)
    int ld = 0;                 // Row stride of logits in floats (>= Vs)

    const float *logits = nullptr;
    size_t logits_elems = 0;    // >= n_rows * ld

    const int32_t *hmap = nullptr; // Optional shortlist map [Vs] (nullable)
    size_t hmap_elems = 0;         // >= Vs when hmap != nullptr

    int32_t *cand_ids = nullptr;   // Output [n_rows][16]
    size_t cand_ids_elems = 0;     // >= n_rows * 16

    float *unary = nullptr;        // Output [n_rows][16]
    size_t unary_elems = 0;        // >= n_rows * 16

    // Stage-1->2 device scratch (required for SYCL launch; optional/nullable for host-only calls).
    float *scratch_val = nullptr;  // [n_rows * TOPK_AG * 16]
    size_t scratch_val_elems = 0;
    int32_t *scratch_id = nullptr; // [n_rows * TOPK_AG * 16]
    size_t scratch_id_elems = 0;
};

class TopKPlan {
  public:
    TopKPlan() = delete;
    TopKPlan(const TopKPlan &) = default;
    TopKPlan(TopKPlan &&) = default;
    TopKPlan &operator=(const TopKPlan &) = delete;
    TopKPlan &operator=(TopKPlan &&) = delete;

    static size_t scratch_elems_for(int n_rows) noexcept {
        if (n_rows <= 0) return 0;
        return static_cast<size_t>(n_rows) * static_cast<size_t>(TOPK_AG) * static_cast<size_t>(TOP_K);
    }

    static bool validate(const TopKPlanInput &in, bool require_scratch = false, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.n_rows < 1 || in.n_rows > MAX_B) return fail("n_rows out of [1, MAX_B]");
        if (in.Vs <= 0 || in.ld < in.Vs) return fail("require 0 < Vs <= ld");
        if (in.Vs > INT_MAX - TOPK_WG) return fail("Vs too close to INT_MAX for chunk indexing");

        size_t log_need = 0, out_need = 0;
        if (!detail::mul_ok(static_cast<size_t>(in.n_rows), static_cast<size_t>(in.ld), log_need))
            return fail("logits size overflow");
        if (!detail::mul_ok(static_cast<size_t>(in.n_rows), static_cast<size_t>(TOP_K), out_need))
            return fail("output size overflow");

        if (!in.logits || !in.cand_ids || !in.unary) return fail("required pointer is null");
        if (!detail::aligned_ok(in.logits, alignof(float)) ||
            !detail::aligned_ok(in.cand_ids, alignof(int32_t)) ||
            !detail::aligned_ok(in.unary, alignof(float))) {
            return fail("pointer not 4-byte aligned");
        }
        if (in.logits_elems < log_need) return fail("logits_elems smaller than n_rows * ld");
        if (in.cand_ids_elems < out_need) return fail("cand_ids_elems smaller than n_rows * 16");
        if (in.unary_elems < out_need) return fail("unary_elems smaller than n_rows * 16");

        size_t log_b = 0, cid_b = 0, un_b = 0;
        if (!detail::mul_ok(in.logits_elems, sizeof(float), log_b) ||
            !detail::mul_ok(in.cand_ids_elems, sizeof(int32_t), cid_b) ||
            !detail::mul_ok(in.unary_elems, sizeof(float), un_b)) {
            return fail("buffer byte size overflow");
        }
        if (!detail::range_ok(in.logits, log_b) || !detail::range_ok(in.cand_ids, cid_b) ||
            !detail::range_ok(in.unary, un_b)) {
            return fail("buffer extent overflows address space");
        }
        if (detail::ranges_overlap(in.cand_ids, cid_b, in.logits, log_b) ||
            detail::ranges_overlap(in.unary, un_b, in.logits, log_b) ||
            detail::ranges_overlap(in.cand_ids, cid_b, in.unary, un_b)) {
            return fail("outputs overlap logits or each other");
        }

        size_t hmap_b = 0;
        if (in.hmap != nullptr) {
            if (!detail::aligned_ok(in.hmap, alignof(int32_t))) return fail("hmap not 4-byte aligned");
            if (in.hmap_elems < static_cast<size_t>(in.Vs)) return fail("hmap_elems smaller than Vs");
            if (!detail::mul_ok(in.hmap_elems, sizeof(int32_t), hmap_b) || !detail::range_ok(in.hmap, hmap_b))
                return fail("hmap byte extent overflow");
            if (detail::ranges_overlap(in.cand_ids, cid_b, in.hmap, hmap_b) ||
                detail::ranges_overlap(in.unary, un_b, in.hmap, hmap_b)) {
                return fail("outputs overlap hmap");
            }
        }

        const bool has_any_scratch = (in.scratch_val != nullptr) || (in.scratch_id != nullptr);
        if (require_scratch || has_any_scratch) {
            if (!in.scratch_val || !in.scratch_id) return fail("scratch_val and scratch_id must both be non-null");
            if (!detail::aligned_ok(in.scratch_val, alignof(float)) ||
                !detail::aligned_ok(in.scratch_id, alignof(int32_t))) {
                return fail("scratch pointer not 4-byte aligned");
            }
            const size_t sc_need = scratch_elems_for(in.n_rows);
            if (in.scratch_val_elems < sc_need || in.scratch_id_elems < sc_need)
                return fail("scratch capacity smaller than n_rows * TOPK_AG * 16");
            size_t sv_b = 0, si_b = 0;
            if (!detail::mul_ok(in.scratch_val_elems, sizeof(float), sv_b) ||
                !detail::mul_ok(in.scratch_id_elems, sizeof(int32_t), si_b) ||
                !detail::range_ok(in.scratch_val, sv_b) || !detail::range_ok(in.scratch_id, si_b)) {
                return fail("scratch byte extent overflow");
            }
            if (detail::ranges_overlap(in.scratch_val, sv_b, in.scratch_id, si_b) ||
                detail::ranges_overlap(in.scratch_val, sv_b, in.logits, log_b) ||
                detail::ranges_overlap(in.scratch_id, si_b, in.logits, log_b) ||
                detail::ranges_overlap(in.scratch_val, sv_b, in.cand_ids, cid_b) ||
                detail::ranges_overlap(in.scratch_id, si_b, in.cand_ids, cid_b) ||
                detail::ranges_overlap(in.scratch_val, sv_b, in.unary, un_b) ||
                detail::ranges_overlap(in.scratch_id, si_b, in.unary, un_b) ||
                (in.hmap && (detail::ranges_overlap(in.scratch_val, sv_b, in.hmap, hmap_b) ||
                             detail::ranges_overlap(in.scratch_id, si_b, in.hmap, hmap_b)))) {
                return fail("scratch overlaps another buffer");
            }
        }
        return true;
    }

    static TopKPlan make(const TopKPlanInput &in, bool require_scratch = false) {
        const char *why = nullptr;
        if (!validate(in, require_scratch, &why)) {
            throw std::invalid_argument(std::string("ink::dflash2::TopKPlan::make: ") + (why ? why : "invalid input"));
        }
        return TopKPlan(in);
    }

    int n_rows() const noexcept { return in_.n_rows; }
    int Vs() const noexcept { return in_.Vs; }
    int ld() const noexcept { return in_.ld; }
    const float *logits() const noexcept { return in_.logits; }
    const int32_t *hmap() const noexcept { return in_.hmap; }
    int32_t *cand_ids() const noexcept { return in_.cand_ids; }
    float *unary() const noexcept { return in_.unary; }
    float *scratch_val() const noexcept { return in_.scratch_val; }
    int32_t *scratch_id() const noexcept { return in_.scratch_id; }

  private:
    explicit TopKPlan(const TopKPlanInput &in) noexcept : in_(in) {}
    TopKPlanInput in_;
};

// Exact scalar reference top-16 via insertion into a sorted 16-element descending array.
inline void topk16_host(const TopKPlan &plan) noexcept {
    const int n_rows = plan.n_rows();
    const int Vs = plan.Vs();
    const int ld = plan.ld();
    const float *logits = plan.logits();
    const int32_t *hmap = plan.hmap();
    int32_t *cand_ids = plan.cand_ids();
    float *unary = plan.unary();

    for (int r = 0; r < n_rows; ++r) {
        detail::Cand top[TOP_K];
        for (int k = 0; k < TOP_K; ++k) top[k] = detail::make_sentinel_cand();

        const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(ld);
        for (int c = 0; c < Vs; ++c) {
            const int32_t tid = hmap ? hmap[c] : c;
            const detail::Cand cand = detail::make_cand(row[c], tid);
            if (!detail::cand_better(cand, top[TOP_K - 1])) continue;
            int pos = TOP_K - 1;
            while (pos > 0 && detail::cand_better(cand, top[pos - 1])) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = cand;
        }
        for (int k = 0; k < TOP_K; ++k) {
            cand_ids[static_cast<size_t>(r) * TOP_K + k] = top[k].id;
            unary[static_cast<size_t>(r) * TOP_K + k] = top[k].val;
        }
    }
}

// Host-side emulation of the exact 2-stage SG16 bitonic-merge GPU algorithm (verifies bit-exactness under ASan/UBSan).
inline void topk16_bitonic_host(const TopKPlan &plan) noexcept {
    constexpr int NSG = TOPK_WG / SG_SIZE; // 16
    const int n_rows = plan.n_rows();
    const int Vs = plan.Vs();
    const int ld = plan.ld();
    const float *logits = plan.logits();
    const int32_t *hmap = plan.hmap();
    int32_t *cand_ids = plan.cand_ids();
    float *unary = plan.unary();
    const int span = 1 + (Vs - 1) / TOPK_AG;

    for (int r = 0; r < n_rows; ++r) {
        const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(ld);
        detail::Cand stage1[TOPK_AG][TOP_K];

        // Stage 1: TOPK_AG chunks per row, each with NSG=16 SG16s.
        for (int a = 0; a < TOPK_AG; ++a) {
            const int lo = a * span;
            const int hi = std::min(Vs, lo + span);
            detail::Cand sg_top[NSG][TOP_K];

            for (int sgi = 0; sgi < NSG; ++sgi) {
                for (int ln = 0; ln < TOP_K; ++ln) sg_top[sgi][ln] = detail::make_sentinel_cand();
                for (int base_c = lo + sgi * SG_SIZE; base_c < hi; base_c += TOPK_WG) {
                    detail::Cand inc[TOP_K];
                    bool any_better = false;
                    const detail::Cand thresh = sg_top[sgi][TOP_K - 1];
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const int c = base_c + ln;
                        if (c < hi) {
                            const int32_t tid = hmap ? hmap[c] : c;
                            inc[ln] = detail::make_cand(row[c], tid);
                        } else {
                            inc[ln] = detail::make_sentinel_cand();
                        }
                        if (detail::cand_better(inc[ln], thresh)) any_better = true;
                    }
                    if (any_better) {
                        detail::bitonic_merge_top16_host(sg_top[sgi], inc, /*inc_already_desc=*/false);
                    }
                }
            }
            // Tree reduction across NSG=16 sub-groups: 8 -> 4 -> 2 -> 1
            for (int half = NSG / 2; half > 0; half >>= 1) {
                for (int sgi = 0; sgi < half; ++sgi) {
                    detail::bitonic_merge_top16_host(sg_top[sgi], sg_top[sgi + half], /*inc_already_desc=*/true);
                }
            }
            for (int ln = 0; ln < TOP_K; ++ln) stage1[a][ln] = sg_top[0][ln];
        }

        // Stage 2: 1 WG per row (NSG=16 SG16s, each loads 2 chunks from TOPK_AG=32, then tree-reduces).
        detail::Cand sg2[NSG][TOP_K];
        for (int sgi = 0; sgi < NSG; ++sgi) {
            for (int ln = 0; ln < TOP_K; ++ln) sg2[sgi][ln] = stage1[2 * sgi][ln];
            detail::bitonic_merge_top16_host(sg2[sgi], stage1[2 * sgi + 1], /*inc_already_desc=*/true);
        }
        for (int half = NSG / 2; half > 0; half >>= 1) {
            for (int sgi = 0; sgi < half; ++sgi) {
                detail::bitonic_merge_top16_host(sg2[sgi], sg2[sgi + half], /*inc_already_desc=*/true);
            }
        }
        for (int k = 0; k < TOP_K; ++k) {
            cand_ids[static_cast<size_t>(r) * TOP_K + k] = sg2[0][k].id;
            unary[static_cast<size_t>(r) * TOP_K + k] = sg2[0][k].val;
        }
    }
}

// ===============================================================================================================
// 3. dflash2_selector_gate: gate[s][r] = sum_e W_hidden[r][e] * y[s][e] (F32 & Q8_0)
// ===============================================================================================================

struct GatePlanInput {
    int n_draft = 0;            // [1, MAX_DRAFT] (typically 7)
    int hidden_size = 0;        // E > 0 (multiple of 32 for Q8_0; typically 2304)
    int rank = 0;               // R > 0 (typically 256)
    bool weight_is_q8 = false;  // false: W is F32 [R][E]; true: W is GGUF Q8_0 [R][E/32 * 34 B]

    const void *W = nullptr;    // selector_hidden.weight
    size_t w_bytes = 0;

    const float *y = nullptr;   // Final normed hidden states [n_draft][E] (slots 1..n_draft)
    size_t y_elems = 0;         // >= n_draft * E

    float *gate = nullptr;      // Output [n_draft][R]
    size_t gate_elems = 0;      // >= n_draft * R
};

class GatePlan {
  public:
    GatePlan() = delete;
    GatePlan(const GatePlan &) = default;
    GatePlan(GatePlan &&) = default;
    GatePlan &operator=(const GatePlan &) = delete;
    GatePlan &operator=(GatePlan &&) = delete;

    static bool validate(const GatePlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.n_draft < 1 || in.n_draft > MAX_DRAFT) return fail("n_draft out of [1, MAX_DRAFT]");
        if (in.hidden_size <= 0 || in.rank <= 0) return fail("hidden_size and rank must be positive");
        if (in.weight_is_q8 && (in.hidden_size % GGUF_Q8_BLK) != 0)
            return fail("Q8_0 hidden_size must be a multiple of 32");
        {
            size_t total_out = 0;
            if (!detail::mul_ok(static_cast<size_t>(in.n_draft), static_cast<size_t>(in.rank), total_out) ||
                total_out > static_cast<size_t>(INT_MAX - 128)) {
                return fail("n_draft * rank overflows INT_MAX");
            }
        }

        size_t w_need = 0;
        if (in.weight_is_q8) {
            if (!detail::q8_matrix_bytes_checked(in.rank, in.hidden_size, w_need))
                return fail("Q8_0 weight byte size overflow");
        } else {
            if (!detail::mul3_ok(static_cast<size_t>(in.rank), static_cast<size_t>(in.hidden_size),
                                 sizeof(float), w_need)) {
                return fail("F32 weight byte size overflow");
            }
        }
        size_t y_need = 0, g_need = 0, y_bytes = 0, g_bytes = 0;
        if (!detail::mul_ok(static_cast<size_t>(in.n_draft), static_cast<size_t>(in.hidden_size), y_need) ||
            !detail::mul_ok(static_cast<size_t>(in.n_draft), static_cast<size_t>(in.rank), g_need) ||
            !detail::mul_ok(in.y_elems, sizeof(float), y_bytes) ||
            !detail::mul_ok(in.gate_elems, sizeof(float), g_bytes)) {
            return fail("buffer size overflow");
        }
        if (!in.W || !in.y || !in.gate) return fail("required pointer is null");
        if (!in.weight_is_q8 && !detail::aligned_ok(in.W, alignof(float)))
            return fail("F32 W not 4-byte aligned");
        if (!detail::aligned_ok(in.y, alignof(float)) || !detail::aligned_ok(in.gate, alignof(float)))
            return fail("y or gate not 4-byte aligned");
        if (in.w_bytes < w_need) return fail("w_bytes smaller than required");
        if (in.y_elems < y_need) return fail("y_elems smaller than n_draft * E");
        if (in.gate_elems < g_need) return fail("gate_elems smaller than n_draft * R");
        if (!detail::range_ok(in.W, in.w_bytes) || !detail::range_ok(in.y, y_bytes) ||
            !detail::range_ok(in.gate, g_bytes)) {
            return fail("buffer extent overflows address space");
        }
        if (detail::ranges_overlap(in.gate, g_bytes, in.W, in.w_bytes) ||
            detail::ranges_overlap(in.gate, g_bytes, in.y, y_bytes)) {
            return fail("gate overlaps W or y");
        }
        return true;
    }

    static GatePlan make(const GatePlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::dflash2::GatePlan::make: ") + (why ? why : "invalid input"));
        }
        return GatePlan(in);
    }

    int n_draft() const noexcept { return in_.n_draft; }
    int E() const noexcept { return in_.hidden_size; }
    int R() const noexcept { return in_.rank; }
    bool weight_is_q8() const noexcept { return in_.weight_is_q8; }
    const void *W() const noexcept { return in_.W; }
    const float *y() const noexcept { return in_.y; }
    float *gate() const noexcept { return in_.gate; }

  private:
    explicit GatePlan(const GatePlanInput &in) noexcept : in_(in) {}
    GatePlanInput in_;
};

inline void selector_gate_host(const GatePlan &plan) noexcept {
    const int n_draft = plan.n_draft();
    const int E = plan.E();
    const int R = plan.R();
    const float *y = plan.y();
    float *gate = plan.gate();

    if (plan.weight_is_q8()) {
        const uint8_t *wq = static_cast<const uint8_t *>(plan.W());
        for (int s = 0; s < n_draft; ++s) {
            const float *ys = y + static_cast<size_t>(s) * static_cast<size_t>(E);
            for (int r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (int e = 0; e < E; ++e) {
                    const float w = detail::read_q8_elem(wq, r, e, E);
                    acc = acc + (w * ys[e]);
                }
                gate[static_cast<size_t>(s) * static_cast<size_t>(R) + static_cast<size_t>(r)] = acc;
            }
        }
    } else {
        const float *wf = static_cast<const float *>(plan.W());
        for (int s = 0; s < n_draft; ++s) {
            const float *ys = y + static_cast<size_t>(s) * static_cast<size_t>(E);
            for (int r = 0; r < R; ++r) {
                const float *wr = wf + static_cast<size_t>(r) * static_cast<size_t>(E);
                float acc = 0.0f;
                for (int e = 0; e < E; ++e) {
                    acc = acc + (wr[e] * ys[e]);
                }
                gate[static_cast<size_t>(s) * static_cast<size_t>(R) + static_cast<size_t>(r)] = acc;
            }
        }
    }
}

// ===============================================================================================================
// 4. dflash2_selector_score: [n_draft][16][16] Bilinear Transition Scores + Softcap Mode
// ===============================================================================================================
// Matches dflash2.cpp:155-204 + sglang_inkling_dflash2.py:93-115:
//   - step == 0: predecessor is anchor_id (replicated across p = 0..15, matching dflash2.cpp:176).
//   - step >= 1: predecessor p is cand_ids[step - 1][p].
//   - successor k is cand_ids[step][k].
//   - cond[r] = prev_codebook[pred_id][r] * gate[step][r]
//   - corr[p][k] = sum_{r=0}^{R-1} cond[r] * next_codebook[succ_id][r]   (strict ascending r = 0..R-1)
//   - SoftcapMode::None             : scores[s][p][k] = unary[s][k] + corr[p][k]
//   - SoftcapMode::BeforeCorrection : scores[s][p][k] = softcap(unary[s][k]) + corr[p][k]
//   - SoftcapMode::AfterCorrection  : scores[s][p][k] = softcap(unary[s][k] + corr[p][k])
//   - Masked / rejected non-finite unary entries (!isfinite(unary[s][k])) stay -INFINITY so tanh never promotes them.
//   - Out-of-range token IDs (< 0 or >= vocab_cb) safely decode as 0.0f (zero OOB reads even on corrupted GPU buffers).

struct ScorePlanInput {
    int n_draft = 0;            // [1, MAX_DRAFT] (typically 7)
    int rank = 0;               // R > 0 (multiple of 32 for Q8_0; typically 256)
    int vocab_cb = 0;           // Codebook row count Vp (> 0, e.g. 201024)
    int32_t anchor_id = -1;     // Anchor token ID at block slot 0 (must be in [0, vocab_cb))
    bool codebook_is_q8 = false;// false: F32 [Vp][R]; true: GGUF Q8_0 [Vp][R/32 * 34 B]
    float softcap = 30.0f;      // Softcap value (must be finite; > 0 when mode != None)
    SoftcapMode softcap_mode = SoftcapMode::AfterCorrection;

    const float *gate = nullptr;       // [n_draft][R]
    size_t gate_elems = 0;

    const int32_t *cand_ids = nullptr; // [n_draft][16]
    size_t cand_ids_elems = 0;

    const float *unary = nullptr;      // [n_draft][16] (RAW logits from topk16)
    size_t unary_elems = 0;

    const void *prev_cb = nullptr;     // selector_predecessor.weight [vocab_cb][R]
    size_t prev_cb_bytes = 0;

    const void *next_cb = nullptr;     // selector_successor.weight [vocab_cb][R]
    size_t next_cb_bytes = 0;

    float *scores = nullptr;           // Output [n_draft][16][16]
    size_t scores_elems = 0;
};

class ScorePlan {
  public:
    ScorePlan() = delete;
    ScorePlan(const ScorePlan &) = default;
    ScorePlan(ScorePlan &&) = default;
    ScorePlan &operator=(const ScorePlan &) = delete;
    ScorePlan &operator=(ScorePlan &&) = delete;

    static bool validate(const ScorePlanInput &in, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.n_draft < 1 || in.n_draft > MAX_DRAFT) return fail("n_draft out of [1, MAX_DRAFT]");
        if (in.rank <= 0 || in.rank > INT_MAX - SCORE_R_TILE)
            return fail("rank out of (0, INT_MAX - SCORE_R_TILE]");
        if (in.vocab_cb <= 0) return fail("vocab_cb must be positive");
        if (in.anchor_id < 0 || in.anchor_id >= in.vocab_cb) return fail("anchor_id out of [0, vocab_cb)");
        if (in.codebook_is_q8 && (in.rank % GGUF_Q8_BLK) != 0)
            return fail("Q8_0 rank must be a multiple of 32");
        if (!detail::softcap_mode_ok(in.softcap_mode)) return fail("invalid softcap_mode");
        if (!detail::is_finite_f32(in.softcap) || in.softcap < 0.0f) return fail("softcap must be finite and >= 0");
        if (in.softcap_mode != SoftcapMode::None && in.softcap <= 0.0f)
            return fail("softcap must be > 0 when softcap_mode != None");

        size_t cb_need = 0;
        if (in.codebook_is_q8) {
            if (!detail::q8_matrix_bytes_checked(in.vocab_cb, in.rank, cb_need))
                return fail("Q8_0 codebook byte size overflow");
        } else {
            if (!detail::mul3_ok(static_cast<size_t>(in.vocab_cb), static_cast<size_t>(in.rank),
                                 sizeof(float), cb_need)) {
                return fail("F32 codebook byte size overflow");
            }
        }
        size_t gate_need = 0, cand_need = 0, score_need = 0;
        if (!detail::mul_ok(static_cast<size_t>(in.n_draft), static_cast<size_t>(in.rank), gate_need) ||
            !detail::mul_ok(static_cast<size_t>(in.n_draft), static_cast<size_t>(TOP_K), cand_need) ||
            !detail::mul3_ok(static_cast<size_t>(in.n_draft), static_cast<size_t>(TOP_K),
                             static_cast<size_t>(TOP_K), score_need)) {
            return fail("tensor size overflow");
        }
        if (!in.gate || !in.cand_ids || !in.unary || !in.prev_cb || !in.next_cb || !in.scores)
            return fail("required pointer is null");
        if (!detail::aligned_ok(in.gate, alignof(float)) ||
            !detail::aligned_ok(in.cand_ids, alignof(int32_t)) ||
            !detail::aligned_ok(in.unary, alignof(float)) ||
            !detail::aligned_ok(in.scores, alignof(float))) {
            return fail("float/int32 pointer not 4-byte aligned");
        }
        if (!in.codebook_is_q8 &&
            (!detail::aligned_ok(in.prev_cb, alignof(float)) || !detail::aligned_ok(in.next_cb, alignof(float)))) {
            return fail("F32 codebook pointer not 4-byte aligned");
        }
        if (in.gate_elems < gate_need) return fail("gate_elems smaller than n_draft * R");
        if (in.cand_ids_elems < cand_need) return fail("cand_ids_elems smaller than n_draft * 16");
        if (in.unary_elems < cand_need) return fail("unary_elems smaller than n_draft * 16");
        if (in.prev_cb_bytes < cb_need) return fail("prev_cb_bytes smaller than codebook size");
        if (in.next_cb_bytes < cb_need) return fail("next_cb_bytes smaller than codebook size");
        if (in.scores_elems < score_need) return fail("scores_elems smaller than n_draft * 256");

        size_t g_b = 0, c_b = 0, u_b = 0, s_b = 0;
        if (!detail::mul_ok(in.gate_elems, sizeof(float), g_b) ||
            !detail::mul_ok(in.cand_ids_elems, sizeof(int32_t), c_b) ||
            !detail::mul_ok(in.unary_elems, sizeof(float), u_b) ||
            !detail::mul_ok(in.scores_elems, sizeof(float), s_b)) {
            return fail("buffer byte size overflow");
        }
        if (!detail::range_ok(in.gate, g_b) || !detail::range_ok(in.cand_ids, c_b) ||
            !detail::range_ok(in.unary, u_b) || !detail::range_ok(in.prev_cb, in.prev_cb_bytes) ||
            !detail::range_ok(in.next_cb, in.next_cb_bytes) || !detail::range_ok(in.scores, s_b)) {
            return fail("buffer extent overflows address space");
        }
        if (detail::ranges_overlap(in.scores, s_b, in.gate, g_b) ||
            detail::ranges_overlap(in.scores, s_b, in.cand_ids, c_b) ||
            detail::ranges_overlap(in.scores, s_b, in.unary, u_b) ||
            detail::ranges_overlap(in.scores, s_b, in.prev_cb, in.prev_cb_bytes) ||
            detail::ranges_overlap(in.scores, s_b, in.next_cb, in.next_cb_bytes)) {
            return fail("scores overlaps an input buffer");
        }
        return true;
    }

    static ScorePlan make(const ScorePlanInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::dflash2::ScorePlan::make: ") + (why ? why : "invalid input"));
        }
        return ScorePlan(in);
    }

    int n_draft() const noexcept { return in_.n_draft; }
    int R() const noexcept { return in_.rank; }
    int vocab_cb() const noexcept { return in_.vocab_cb; }
    int32_t anchor_id() const noexcept { return in_.anchor_id; }
    bool codebook_is_q8() const noexcept { return in_.codebook_is_q8; }
    float softcap() const noexcept { return in_.softcap; }
    SoftcapMode softcap_mode() const noexcept { return in_.softcap_mode; }
    const float *gate() const noexcept { return in_.gate; }
    const int32_t *cand_ids() const noexcept { return in_.cand_ids; }
    const float *unary() const noexcept { return in_.unary; }
    const void *prev_cb() const noexcept { return in_.prev_cb; }
    const void *next_cb() const noexcept { return in_.next_cb; }
    float *scores() const noexcept { return in_.scores; }

  private:
    explicit ScorePlan(const ScorePlanInput &in) noexcept : in_(in) {}
    ScorePlanInput in_;
};

inline void selector_score_host(const ScorePlan &plan) noexcept {
    const int n_draft = plan.n_draft();
    const int R = plan.R();
    const int Vcb = plan.vocab_cb();
    const int32_t anchor_id = plan.anchor_id();
    const bool is_q8 = plan.codebook_is_q8();
    const float cap = plan.softcap();
    const SoftcapMode mode = plan.softcap_mode();
    const float *gate = plan.gate();
    const int32_t *cand_ids = plan.cand_ids();
    const float *unary = plan.unary();
    const void *prev_cb = plan.prev_cb();
    const void *next_cb = plan.next_cb();
    float *scores = plan.scores();

    auto read_cb = [is_q8, R, Vcb](const void *cb, int32_t id, int r) noexcept -> float {
        if (id < 0 || id >= Vcb) return 0.0f;
        if (is_q8) return detail::read_q8_elem(static_cast<const uint8_t *>(cb), id, r, R);
        return static_cast<const float *>(cb)[static_cast<size_t>(id) * static_cast<size_t>(R) +
                                              static_cast<size_t>(r)];
    };

    for (int s = 0; s < n_draft; ++s) {
        const float *gs = gate + static_cast<size_t>(s) * static_cast<size_t>(R);
        for (int p = 0; p < TOP_K; ++p) {
            const int32_t pred_id = (s == 0) ? anchor_id : cand_ids[static_cast<size_t>(s - 1) * TOP_K + p];
            const bool pred_ok = (pred_id >= 0 && pred_id < Vcb);
            for (int k = 0; k < TOP_K; ++k) {
                const int32_t succ_id = cand_ids[static_cast<size_t>(s) * TOP_K + k];
                const bool succ_ok = (succ_id >= 0 && succ_id < Vcb);
                const float u = unary[static_cast<size_t>(s) * TOP_K + k];
                float out_val = -std::numeric_limits<float>::infinity();
                if (pred_ok && succ_ok && detail::is_finite_f32(u)) {
                    float acc = 0.0f;
                    for (int r = 0; r < R; ++r) {
                        const float cond = read_cb(prev_cb, pred_id, r) * gs[r];
                        const float succ = read_cb(next_cb, succ_id, r);
                        acc = acc + (cond * succ);
                    }
                    if (detail::is_finite_f32(acc)) {
                        if (mode == SoftcapMode::BeforeCorrection) {
                            const float sum = detail::apply_softcap_host(u, cap) + acc;
                            out_val = detail::is_finite_f32(sum) ? sum : -std::numeric_limits<float>::infinity();
                        } else if (mode == SoftcapMode::AfterCorrection) {
                            const float sum = u + acc;
                            out_val = detail::is_finite_f32(sum) ? detail::apply_softcap_host(sum, cap)
                                                                 : -std::numeric_limits<float>::infinity();
                        } else {
                            const float sum = u + acc;
                            out_val = detail::is_finite_f32(sum) ? sum : -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                scores[(static_cast<size_t>(s) * TOP_K + static_cast<size_t>(p)) * TOP_K + static_cast<size_t>(k)] =
                    out_val;
            }
        }
    }
}

// ===============================================================================================================
// 5. dflash2_walk_lattice: Exact CPU Greedy Lattice Walk (matches common/speculative.cpp:1783-1838)
// ===============================================================================================================

struct WalkParams {
    int n_draft = 0;        // [1, MAX_DRAFT] (typically 7)
    int n_min = 0;          // Minimum draft length; if n_out < n_min, returns 0 drafts ([0, n_draft])
    float p_min = 0.0f;     // Per-step argmax softmax confidence cutoff in [0, 1] (0 disables early stop)
    float temp = 1.0f;      // Softmax temperature (> 0, finite; 1.0f for greedy)
    int vocab_limit = 0;    // Optional upper exclusive token bound (> 0: reject cand_ids >= vocab_limit)
};

struct WalkResult {
    int n_out = 0;
    int32_t draft[MAX_DRAFT] = {};
    float probs[MAX_DRAFT] = {};
    int32_t chosen_k[MAX_DRAFT] = {};
};

inline bool validate_walk_inputs(const int32_t *cand_ids, size_t cand_ids_elems,
                                 const float *scores, size_t scores_elems,
                                 const WalkParams &params, const char **why = nullptr) noexcept {
    auto fail = [&](const char *msg) noexcept -> bool {
        if (why) *why = msg;
        return false;
    };
    if (params.n_draft < 1 || params.n_draft > MAX_DRAFT) return fail("n_draft out of [1, MAX_DRAFT]");
    if (params.n_min < 0 || params.n_min > params.n_draft) return fail("n_min out of [0, n_draft]");
    if (!detail::is_finite_f32(params.p_min) || params.p_min < 0.0f || params.p_min > 1.0f)
        return fail("p_min must be finite in [0, 1]");
    if (!detail::is_finite_f32(params.temp) || params.temp <= 0.0f)
        return fail("temp must be finite and > 0");
    if (params.vocab_limit < 0) return fail("vocab_limit must be >= 0");
    if (!cand_ids || !scores) return fail("cand_ids or scores is null");
    const size_t cand_need = static_cast<size_t>(params.n_draft) * static_cast<size_t>(TOP_K);
    const size_t score_need = static_cast<size_t>(params.n_draft) * static_cast<size_t>(TOP_K) * static_cast<size_t>(TOP_K);
    if (cand_ids_elems < cand_need) return fail("cand_ids_elems smaller than n_draft * 16");
    if (scores_elems < score_need) return fail("scores_elems smaller than n_draft * 256");
    return true;
}

inline WalkResult walk_lattice(const int32_t *cand_ids, size_t cand_ids_elems,
                               const float *scores, size_t scores_elems,
                               const WalkParams &params) {
    const char *why = nullptr;
    if (!validate_walk_inputs(cand_ids, cand_ids_elems, scores, scores_elems, params, &why)) {
        throw std::invalid_argument(std::string("ink::dflash2::walk_lattice: ") + (why ? why : "invalid input"));
    }

    auto cand_id_valid = [&](int32_t tok) noexcept -> bool {
        if (tok < 0 || tok == std::numeric_limits<int32_t>::max()) return false;
        if (params.vocab_limit > 0 && tok >= params.vocab_limit) return false;
        return true;
    };

    WalkResult res{};
    int32_t predecessor = 0;

    for (int s = 0; s < params.n_draft; ++s) {
        const int32_t *row_cands = cand_ids + static_cast<size_t>(s) * TOP_K;
        const float *row_scores =
            scores + (static_cast<size_t>(s) * TOP_K + static_cast<size_t>(predecessor)) * TOP_K;

        // Argmax matching std::max_element (strict > keeps lowest k on ties), rejecting non-finite scores & invalid IDs.
        int best_k = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < TOP_K; ++k) {
            if (!cand_id_valid(row_cands[k])) continue;
            const float v = row_scores[k];
            if (!detail::is_finite_f32(v)) continue;
            if (best_k < 0 || v > best_val) {
                best_k = k;
                best_val = v;
            }
        }
        if (best_k < 0) {
            break; // All candidates at this step were non-finite / invalid; stop cleanly.
        }

        // Calibrated per-step confidence: softmax(scores / temp)[best_k] = 1 / sum_k exp((s_k - s_max) / temp).
        float sum = 0.0f;
        for (int k = 0; k < TOP_K; ++k) {
            if (!cand_id_valid(row_cands[k])) continue;
            const float v = row_scores[k];
            if (!detail::is_finite_f32(v)) continue; // Masked/invalid candidates contribute 0 mass.
            sum += std::exp((v - best_val) / params.temp);
        }
        const float prob = (sum > 0.0f && detail::is_finite_f32(sum)) ? (1.0f / sum) : 0.0f;
        if (params.p_min > 0.0f && prob < params.p_min) {
            break;
        }

        const int32_t tok = row_cands[best_k];
        res.draft[res.n_out] = tok;
        res.probs[res.n_out] = prob;
        res.chosen_k[res.n_out] = best_k;
        ++res.n_out;
        predecessor = best_k;
    }

    if (res.n_out < params.n_min) {
        res.n_out = 0;
    }
    return res;
}

// ===============================================================================================================
// DEVICE SECTION: Strictly IEEE 0-Spill grf_size<128> reqd_sub_group_size(16) SYCL Kernels
// ===============================================================================================================

#ifndef INK_DFLASH2_HOST_ONLY

namespace detail {

inline float apply_softcap_dev(float x, float cap) noexcept {
    if (!is_finite_f32(x)) return -INFINITY;
    if (cap <= 0.0f) return x;
    return cap * sycl::tanh(x / cap);
}

inline Cand sg_select_cand(const sycl::sub_group &sg, const Cand &c, uint32_t lane) noexcept {
    return Cand{sycl::select_from_group(sg, c.val, lane), sycl::select_from_group(sg, c.id, lane)};
}

inline Cand sg_xor_cand(const sycl::sub_group &sg, const Cand &c, uint32_t mask) noexcept {
    return Cand{sycl::permute_group_by_xor(sg, c.val, mask), sycl::permute_group_by_xor(sg, c.id, mask)};
}

// 16-lane SG16 bitonic sort in registers (ascending or descending under cand_better).
inline Cand sg_bitonic_sort16(const sycl::sub_group &sg, Cand cur, int ln, bool ascending) noexcept {
#pragma unroll
    for (int k = 2; k <= TOP_K; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const Cand other = sg_xor_cand(sg, cur, static_cast<uint32_t>(j));
            const int partner = ln ^ j;
            const bool dir_desc = ((ln & k) == 0) ? !ascending : ascending;
            const bool keep_better = (ln < partner) == dir_desc;
            const bool cur_is_better = cand_better(cur, other);
            cur = (keep_better ? cur_is_better : !cur_is_better) ? cur : other;
        }
    }
    return cur;
}

// SG16 bitonic merge of sorted-descending `acc` with `inc` (either unsorted or already sorted-descending).
inline Cand sg_bitonic_merge_top16(const sycl::sub_group &sg, Cand acc, Cand inc, int ln,
                                   bool inc_already_desc) noexcept {
    if (inc_already_desc) {
        inc = sg_select_cand(sg, inc, static_cast<uint32_t>(TOP_K - 1 - ln)); // reverse -> ascending
    } else {
        inc = sg_bitonic_sort16(sg, inc, ln, /*ascending=*/true);
    }
    if (cand_better(inc, acc)) acc = inc;
#pragma unroll
    for (int stride = TOP_K >> 1; stride > 0; stride >>= 1) {
        const Cand other = sg_xor_cand(sg, acc, static_cast<uint32_t>(stride));
        const bool hi_lane = (ln & stride) == 0;
        const bool acc_is_better = cand_better(acc, other);
        acc = (hi_lane ? acc_is_better : !acc_is_better) ? acc : other;
    }
    return acc;
}

} // namespace detail

// ---- 1. SYCL Kernel: dflash2_conv (0 SLM, 0 barriers, grf_size<128>, 0 spills) --------------------------------

struct ConvK {
    static constexpr int WG = 128;

    const float *hidden;
    const float *dynamic;
    const float *base;
    float *out;
    uint16_t *out_h16;
    int B;
    int E;
    int K;
    int G;
    int n_groups;
    int n_taps;
    int side;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = static_cast<size_t>(B) * static_cast<size_t>(E);
        if (idx >= total) return;

        const int t = static_cast<int>(idx / static_cast<size_t>(E));
        const int c = static_cast<int>(idx % static_cast<size_t>(E));
        const int g = c / G;

        const size_t base_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(E);
        const size_t k_ng = static_cast<size_t>(K) * static_cast<size_t>(n_groups);
        const size_t dyn_row =
            static_cast<size_t>(t) * (static_cast<size_t>(2) * k_ng) +
            static_cast<size_t>(side) * k_ng;

        float acc = 0.0f;
        for (int tap = 0; tap < n_taps; ++tap) {
            const float wb = base[base_side_off + static_cast<size_t>(tap) * static_cast<size_t>(E) +
                                  static_cast<size_t>(c)];
            const float wd = dynamic[dyn_row + static_cast<size_t>(tap) * static_cast<size_t>(n_groups) +
                                     static_cast<size_t>(g)];
            const float w = wb + wd;
            const float xv = (t >= tap)
                                 ? hidden[static_cast<size_t>(t - tap) * static_cast<size_t>(E) +
                                          static_cast<size_t>(c)]
                                 : 0.0f;
            const float term = w * xv;
            acc = (tap == 0) ? term : (acc + term);
        }
        out[idx] = acc;
        if (out_h16 != nullptr) {
            out_h16[idx] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(acc));
        }
    }
};

inline sycl::event launch_conv(sycl::queue &q, const ConvPlan &plan) {
    const size_t total = static_cast<size_t>(plan.B()) * static_cast<size_t>(plan.E());
    const size_t nwg = (total + ConvK::WG - 1u) / ConvK::WG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(nwg * ConvK::WG), sycl::range<1>(ConvK::WG)),
                       ConvK{plan.hidden(), plan.dynamic(), plan.base(), plan.out(), plan.out_h16(),
                             plan.B(), plan.E(), plan.K(), plan.G(), plan.n_groups(), plan.n_taps(), plan.side()});
    });
}

// ---- 2. SYCL Kernels: dflash2_topk16 (2-stage SG16 bitonic merge, 2 KiB SLM, grf_size<128>, 0 spills) --------

struct TopKStage1K {
    static constexpr int WG = TOPK_WG;
    static constexpr int NSG = WG / SG_SIZE;

    const float *logits;
    const int32_t *hmap;
    float *scratch_val;
    int32_t *scratch_id;
    int Vs;
    int ld;
    int span;
    sycl::local_accessor<float, 1> sm_v;
    sycl::local_accessor<int32_t, 1> sm_i;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int g = static_cast<int>(it.get_group(0));
        const int r = g / TOPK_AG;
        const int a = g % TOPK_AG;
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(ld);
        const int lo = a * span;
        const int hi = sycl::min(Vs, lo + span);

        detail::Cand acc = detail::make_sentinel_cand();
        for (int base_c = lo + sgi * SG_SIZE; base_c < hi; base_c += WG) {
            const int c = base_c + ln;
            detail::Cand inc = detail::make_sentinel_cand();
            if (c < hi) {
                const int32_t tid = hmap ? hmap[c] : c;
                inc = detail::make_cand(row[c], tid);
            }
            const detail::Cand thresh = detail::sg_select_cand(sg, acc, static_cast<uint32_t>(TOP_K - 1));
            if (sycl::any_of_group(sg, detail::cand_better(inc, thresh))) {
                acc = detail::sg_bitonic_merge_top16(sg, acc, inc, ln, /*inc_already_desc=*/false);
            }
        }

        // Tree reduction across NSG=16 sub-groups via 2 KiB SLM.
        sm_v[sgi * TOP_K + ln] = acc.val;
        sm_i[sgi * TOP_K + ln] = acc.id;
        sycl::group_barrier(it.get_group());

        for (int half = NSG / 2; half > 0; half >>= 1) {
            if (sgi < half) {
                const detail::Cand other{sm_v[(sgi + half) * TOP_K + ln], sm_i[(sgi + half) * TOP_K + ln]};
                acc = detail::sg_bitonic_merge_top16(sg, acc, other, ln, /*inc_already_desc=*/true);
                sm_v[sgi * TOP_K + ln] = acc.val;
                sm_i[sgi * TOP_K + ln] = acc.id;
            }
            sycl::group_barrier(it.get_group());
        }

        if (sgi == 0) {
            const size_t out_off = static_cast<size_t>(g) * static_cast<size_t>(TOP_K) + static_cast<size_t>(ln);
            scratch_val[out_off] = acc.val;
            scratch_id[out_off] = acc.id;
        }
    }
};

struct TopKStage2K {
    static constexpr int WG = TOPK_WG;
    static constexpr int NSG = WG / SG_SIZE;

    const float *scratch_val;
    const int32_t *scratch_id;
    int32_t *cand_ids;
    float *unary;
    sycl::local_accessor<float, 1> sm_v;
    sycl::local_accessor<int32_t, 1> sm_i;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(TOPK_AG) * static_cast<size_t>(TOP_K);
        const size_t off0 = row_off + static_cast<size_t>(2 * sgi) * static_cast<size_t>(TOP_K) + static_cast<size_t>(ln);
        const size_t off1 = off0 + static_cast<size_t>(TOP_K);

        detail::Cand acc{scratch_val[off0], scratch_id[off0]};
        const detail::Cand b{scratch_val[off1], scratch_id[off1]};
        acc = detail::sg_bitonic_merge_top16(sg, acc, b, ln, /*inc_already_desc=*/true);

        sm_v[sgi * TOP_K + ln] = acc.val;
        sm_i[sgi * TOP_K + ln] = acc.id;
        sycl::group_barrier(it.get_group());

        for (int half = NSG / 2; half > 0; half >>= 1) {
            if (sgi < half) {
                const detail::Cand other{sm_v[(sgi + half) * TOP_K + ln], sm_i[(sgi + half) * TOP_K + ln]};
                acc = detail::sg_bitonic_merge_top16(sg, acc, other, ln, /*inc_already_desc=*/true);
                sm_v[sgi * TOP_K + ln] = acc.val;
                sm_i[sgi * TOP_K + ln] = acc.id;
            }
            sycl::group_barrier(it.get_group());
        }

        if (sgi == 0) {
            const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(TOP_K) + static_cast<size_t>(ln);
            cand_ids[out_off] = acc.id;
            unary[out_off] = acc.val;
        }
    }
};

inline sycl::event launch_topk16(sycl::queue &q, const TopKPlan &plan) {
    if (!plan.scratch_val() || !plan.scratch_id()) {
        throw std::invalid_argument("ink::dflash2::launch_topk16: TopKPlan missing scratch buffers");
    }
    const int span = 1 + (plan.Vs() - 1) / TOPK_AG;
    const size_t n_rows = static_cast<size_t>(plan.n_rows());
    auto ev1 = q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> sm_v(TopKStage1K::NSG * TOP_K, h);
        sycl::local_accessor<int32_t, 1> sm_i(TopKStage1K::NSG * TOP_K, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_rows * static_cast<size_t>(TOPK_AG) * TopKStage1K::WG),
                              sycl::range<1>(TopKStage1K::WG)),
            TopKStage1K{plan.logits(), plan.hmap(), plan.scratch_val(), plan.scratch_id(),
                        plan.Vs(), plan.ld(), span, sm_v, sm_i});
    });
    return q.submit([&](sycl::handler &h) {
        h.depends_on(ev1);
        sycl::local_accessor<float, 1> sm_v(TopKStage2K::NSG * TOP_K, h);
        sycl::local_accessor<int32_t, 1> sm_i(TopKStage2K::NSG * TOP_K, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_rows * TopKStage2K::WG), sycl::range<1>(TopKStage2K::WG)),
            TopKStage2K{plan.scratch_val(), plan.scratch_id(), plan.cand_ids(), plan.unary(), sm_v, sm_i});
    });
}

// ---- 3. SYCL Kernel: dflash2_selector_gate (0 SLM, grf_size<128>, 0 spills) -----------------------------------
// Each work-item computes one output gate[s][r] in strict ascending e = 0..E-1 order -> bit-identical to host.

template <bool Q8>
struct SelectorGateK {
    static constexpr int WG = 128;

    const void *W;
    const float *y;
    float *gate;
    int n_draft;
    int E;
    int R;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= n_draft * R) return;
        const int s = idx / R;
        const int r = idx % R;
        const float *ys = y + static_cast<size_t>(s) * static_cast<size_t>(E);

        float acc = 0.0f;
        if constexpr (Q8) {
            const uint8_t *wq = static_cast<const uint8_t *>(W);
            const size_t n_blks = static_cast<size_t>(E / GGUF_Q8_BLK);
            const uint8_t *row_ptr = wq + static_cast<size_t>(r) * n_blks * static_cast<size_t>(GGUF_Q8_BYTES);
            for (int b = 0; b < static_cast<int>(n_blks); ++b) {
                const uint8_t *blk = row_ptr + static_cast<size_t>(b) * static_cast<size_t>(GGUF_Q8_BYTES);
                const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const float d = detail::f16_to_f32(d_bits);
                const int e0 = b * GGUF_Q8_BLK;
#pragma unroll 4
                for (int j = 0; j < GGUF_Q8_BLK; ++j) {
                    const float w = static_cast<float>(static_cast<int8_t>(blk[2 + j])) * d;
                    acc = acc + (w * ys[e0 + j]);
                }
            }
        } else {
            const float *wr = static_cast<const float *>(W) + static_cast<size_t>(r) * static_cast<size_t>(E);
            for (int e = 0; e < E; ++e) {
                acc = acc + (wr[e] * ys[e]);
            }
        }
        gate[idx] = acc;
    }
};

inline sycl::event launch_selector_gate(sycl::queue &q, const GatePlan &plan) {
    const size_t total = static_cast<size_t>(plan.n_draft()) * static_cast<size_t>(plan.R());
    const size_t nwg = (total + SelectorGateK<false>::WG - 1u) / SelectorGateK<false>::WG;
    return q.submit([&](sycl::handler &h) {
        if (plan.weight_is_q8()) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * SelectorGateK<true>::WG),
                                  sycl::range<1>(SelectorGateK<true>::WG)),
                SelectorGateK<true>{plan.W(), plan.y(), plan.gate(), plan.n_draft(), plan.E(), plan.R()});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * SelectorGateK<false>::WG),
                                  sycl::range<1>(SelectorGateK<false>::WG)),
                SelectorGateK<false>{plan.W(), plan.y(), plan.gate(), plan.n_draft(), plan.E(), plan.R()});
        }
    });
}

// ---- 4. SYCL Kernel: dflash2_selector_score (16 KiB SLM, grf_size<128>, 0 spills) ----------------------------
// 1 work-group per draft step s in [0, n_draft), WG = 256 (16 SG16s):
//   - Sub-group sgi handles predecessor p = sgi in [0, 16)
//   - Lane ln handles successor k = ln in [0, 16)
//   - Tiled along rank R in chunks of SCORE_R_TILE=128 -> 16 KiB SLM total, zero bank conflicts,
//     strict ascending r = 0..R-1 accumulation -> bit-identical to selector_score_host!

template <bool Q8>
struct SelectorScoreK {
    static constexpr int WG = TOP_K * SG_SIZE; // 256 (16 SG16s)

    const float *gate;
    const int32_t *cand_ids;
    const float *unary;
    const void *prev_cb;
    const void *next_cb;
    float *scores;
    int R;
    int Vcb;
    int32_t anchor_id;
    float cap;
    int mode_i;
    sycl::local_accessor<float, 1> pred_s; // [16][SCORE_R_TILE]
    sycl::local_accessor<float, 1> succ_s; // [SCORE_R_TILE][16] (transposed for bank-free lane reads)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int s = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int p = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());

        const float *gs = gate + static_cast<size_t>(s) * static_cast<size_t>(R);
        float acc = 0.0f;

        for (int r0 = 0; r0 < R; r0 += SCORE_R_TILE) {
            const int rm = sycl::min(SCORE_R_TILE, R - r0);
            for (int idx = li; idx < TOP_K * rm; idx += WG) {
                const int pp = idx / rm;
                const int rr = idx % rm;
                const int r = r0 + rr;
                const int32_t pid = (s == 0) ? anchor_id : cand_ids[static_cast<size_t>(s - 1) * TOP_K + pp];
                float pr = 0.0f;
                if (pid >= 0 && pid < Vcb) {
                    if constexpr (Q8) {
                        pr = detail::read_q8_elem(static_cast<const uint8_t *>(prev_cb), pid, r, R);
                    } else {
                        pr = static_cast<const float *>(prev_cb)[static_cast<size_t>(pid) * static_cast<size_t>(R) +
                                                                 static_cast<size_t>(r)];
                    }
                }
                pred_s[pp * SCORE_R_TILE + rr] = pr * gs[r];
            }
            for (int idx = li; idx < TOP_K * rm; idx += WG) {
                const int kk = idx / rm;
                const int rr = idx % rm;
                const int r = r0 + rr;
                const int32_t sid = cand_ids[static_cast<size_t>(s) * TOP_K + kk];
                float sc = 0.0f;
                if (sid >= 0 && sid < Vcb) {
                    if constexpr (Q8) {
                        sc = detail::read_q8_elem(static_cast<const uint8_t *>(next_cb), sid, r, R);
                    } else {
                        sc = static_cast<const float *>(next_cb)[static_cast<size_t>(sid) * static_cast<size_t>(R) +
                                                                 static_cast<size_t>(r)];
                    }
                }
                succ_s[rr * TOP_K + kk] = sc;
            }
            sycl::group_barrier(it.get_group());

            for (int rr = 0; rr < rm; ++rr) {
                const float c = pred_s[p * SCORE_R_TILE + rr];
                const float sv = succ_s[rr * TOP_K + ln];
                acc = acc + (c * sv);
            }
            sycl::group_barrier(it.get_group());
        }

        const int32_t pred_id = (s == 0) ? anchor_id : cand_ids[static_cast<size_t>(s - 1) * TOP_K + static_cast<size_t>(p)];
        const int32_t succ_id = cand_ids[static_cast<size_t>(s) * TOP_K + static_cast<size_t>(ln)];
        const bool ids_ok = (pred_id >= 0 && pred_id < Vcb && succ_id >= 0 && succ_id < Vcb);
        const float u = unary[static_cast<size_t>(s) * TOP_K + static_cast<size_t>(ln)];
        float out_val = -INFINITY;
        if (ids_ok && detail::is_finite_f32(u) && detail::is_finite_f32(acc)) {
            if (mode_i == static_cast<int>(SoftcapMode::BeforeCorrection)) {
                const float sum = detail::apply_softcap_dev(u, cap) + acc;
                out_val = detail::is_finite_f32(sum) ? sum : -INFINITY;
            } else if (mode_i == static_cast<int>(SoftcapMode::AfterCorrection)) {
                const float sum = u + acc;
                out_val = detail::is_finite_f32(sum) ? detail::apply_softcap_dev(sum, cap) : -INFINITY;
            } else {
                const float sum = u + acc;
                out_val = detail::is_finite_f32(sum) ? sum : -INFINITY;
            }
        }
        scores[(static_cast<size_t>(s) * TOP_K + static_cast<size_t>(p)) * TOP_K + static_cast<size_t>(ln)] = out_val;
    }
};

inline sycl::event launch_selector_score(sycl::queue &q, const ScorePlan &plan) {
    const size_t n_draft = static_cast<size_t>(plan.n_draft());
    const int mode_i = static_cast<int>(plan.softcap_mode());
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> pred_s(TOP_K * SCORE_R_TILE, h);
        sycl::local_accessor<float, 1> succ_s(SCORE_R_TILE * TOP_K, h);
        if (plan.codebook_is_q8()) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_draft * SelectorScoreK<true>::WG),
                                  sycl::range<1>(SelectorScoreK<true>::WG)),
                SelectorScoreK<true>{plan.gate(), plan.cand_ids(), plan.unary(), plan.prev_cb(), plan.next_cb(),
                                     plan.scores(), plan.R(), plan.vocab_cb(), plan.anchor_id(),
                                     plan.softcap(), mode_i, pred_s, succ_s});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_draft * SelectorScoreK<false>::WG),
                                  sycl::range<1>(SelectorScoreK<false>::WG)),
                SelectorScoreK<false>{plan.gate(), plan.cand_ids(), plan.unary(), plan.prev_cb(), plan.next_cb(),
                                      plan.scores(), plan.R(), plan.vocab_cb(), plan.anchor_id(),
                                      plan.softcap(), mode_i, pred_s, succ_s});
        }
    });
}

#endif // INK_DFLASH2_HOST_ONLY

} // namespace ink::dflash2
