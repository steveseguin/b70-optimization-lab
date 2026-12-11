#pragma once
// wide_softcap_argmax.hpp: Mega-Win #59E — Fused In-Place Logit Softcap + Greedy Argmax Pass 1
// (namespace ink::wsam).
//
// Root Cause:
//   On wide c=32 all-greedy decode (n_rows = 32, vocab = 201,024, vocab_padded = ld >= vocab),
//   incumbent engine.hpp runs ops::softcap over 32 * ld FP32 logits (read + write = 51.46 MB) and
//   immediately runs ops::argmax_rows2 pass 1, which rereads all 32 * 201,024 (25.73 MB) capped FP32
//   values from VRAM just to compute per-WG (max_val, max_idx) scratch pairs!
//
// Design (100% 0-ULP GPU-vs-GPU bit-exact to ops::softcap + ops::argmax_rows2, 0 B private, 0 B spill):
//   - SoftcapArgmaxPass1K (plain default IGC lowering — NO grf_size/reqd_sub_group_size attributes so
//     IGC uses the exact same sycl-post-link / SIMD32 `__spirv_ocl_tanh` math lowering as ops::softcap,
//     naturally compiling to simd_size=32, grf_count=128, 0 B private, 0 B spill):
//       * Exact incumbent grid & span partition: nrows * AG (AG = 64) WGs of AW = 256 threads,
//         span = (vocab + AG - 1) / AG, lo = a * span, hi = min(vocab, lo + span).
//       * Reads each raw logit ONCE, computes the EXACT incumbent softcap expression
//           `const float v = sycl::tanh(raw * (1.0f / cap)) * cap;`
//         stores the rounded FP32 word back to `logits[r * ld + i]` (preserving full observable capped
//         logits for downstream consumers / binary-logit oracles), AND feeds that rounded capped word
//         into the exact incumbent argmax update `if (bi == vocab || v > bv) { bv = v; bi = i; }`.
//       * When ld > vocab, also caps the padding slice [vocab, ld) into `logits` (matching ops::softcap
//         across all `nrows * ld` elements) WITHOUT feeding any padding element into argmax!
//       * Uses exact incumbent `sycl::reduce_over_group(it.get_group(), ...)` for both maximum<float>
//         and minimum<int32_t>, guaranteeing bit-identical (pv, pi) including signed zeros & NaNs!
//   - SoftcapArgmaxPass2K (plain default IGC lowering, exact mirror of ops::argmax_rows2 pass 2):
//       * nrows WGs of AG = 64 threads reducing (pv[g], pi[g]) -> out_ids[r] (+ optional out_val[r]).
//
// Host-only mode: define INK_WSAM_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are left defined by this header.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef INK_WSAM_HOST_ONLY
#include "device.hpp"
#include "ops.hpp"
#endif

namespace ink::wsam {

inline constexpr int ARGMAX_G = 64;             // matches ops::ARGMAX_G
inline constexpr int PASS1_WG = 256;            // matches ops::argmax_rows2 AW = 256
inline constexpr int PASS2_WG = ARGMAX_G;       // 64
inline constexpr int MAX_ROWS = 256;            // covers c=1..32 and wider decode batches
inline constexpr int MAX_VOCAB = 1 << 24;       // 16M upper bound (production vocab = 201,024)
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_I32 = alignof(int32_t);

constexpr int pass1_span(int vocab) noexcept {
    return (vocab + ARGMAX_G - 1) / ARGMAX_G;
}

// ---- host validation helpers -----------------------------------------------------------------------------------

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0u) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::wsam::Plan: ") + msg);
}

} // namespace detail

// ---- Immutable Fail-Closed Plan --------------------------------------------------------------------------------

// All capacities and dimensions default to 0 (fail-closed): callers must provide explicit verified extents.
struct Spec {
    float *logits = nullptr;       // [nrows, ld] FP32 in-place (read raw, write capped)
    int32_t *out_ids = nullptr;    // [nrows] greedy argmax token IDs
    float *pv = nullptr;           // [nrows * ARGMAX_G] pass-1 scratch max values
    int32_t *pi = nullptr;         // [nrows * ARGMAX_G] pass-1 scratch max indices
    float *out_val = nullptr;      // optional [nrows] max capped logit values (nullptr if unused)
    int vocab = 0;                 // valid vocab columns per row in [1, MAX_VOCAB]
    int ld = 0;                    // padded row stride vocab_padded >= vocab, <= MAX_VOCAB
    int nrows = 0;                 // active rows in [1, MAX_ROWS]
    float cap = 0.0f;              // softcap value: finite, > 0.0f, finite 1.0f / cap
    size_t logits_floats = 0;      // verified float capacity of logits (>= nrows * ld)
    size_t out_ids_elems = 0;      // verified int32_t capacity of out_ids (>= nrows)
    size_t pv_floats = 0;          // verified float capacity of pv (>= nrows * ARGMAX_G)
    size_t pi_elems = 0;           // verified int32_t capacity of pi (>= nrows * ARGMAX_G)
    size_t out_val_floats = 0;     // verified float capacity of out_val (>= nrows when out_val != nullptr)
};

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static bool validate(const Spec &s, const char **why = nullptr) noexcept {
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (s.vocab < 1 || s.vocab > MAX_VOCAB) return fail("vocab must be in [1, 2^24]");
        if (s.ld < s.vocab || s.ld > MAX_VOCAB) return fail("ld must be in [vocab, 2^24]");
        if (s.nrows < 1 || s.nrows > MAX_ROWS) return fail("nrows must be in [1, 256]");
        if (!std::isfinite(s.cap) || s.cap <= 0.0f || !std::isfinite(1.0f / s.cap)) {
            return fail("cap must be finite, > 0, with finite reciprocal");
        }
        if (s.logits == nullptr) return fail("null logits");
        if (s.out_ids == nullptr) return fail("null out_ids");
        if (s.pv == nullptr) return fail("null pv");
        if (s.pi == nullptr) return fail("null pi");

        if (!detail::aligned_ok(s.logits, ALIGN_F32)) return fail("logits misaligned");
        if (!detail::aligned_ok(s.out_ids, ALIGN_I32)) return fail("out_ids misaligned");
        if (!detail::aligned_ok(s.pv, ALIGN_F32)) return fail("pv misaligned");
        if (!detail::aligned_ok(s.pi, ALIGN_I32)) return fail("pi misaligned");
        if (s.out_val != nullptr && !detail::aligned_ok(s.out_val, ALIGN_F32)) return fail("out_val misaligned");

        size_t lg_need = 0u, lg_bytes = 0u;
        size_t id_need = static_cast<size_t>(s.nrows);
        size_t id_bytes = 0u;
        size_t sc_need = 0u, pv_bytes = 0u, pi_bytes = 0u;
        size_t ov_bytes = 0u;
        if (!detail::mul_ok(static_cast<size_t>(s.nrows), static_cast<size_t>(s.ld), lg_need) ||
            !detail::mul_ok(lg_need, sizeof(float), lg_bytes) ||
            !detail::mul_ok(id_need, sizeof(int32_t), id_bytes) ||
            !detail::mul_ok(id_need, static_cast<size_t>(ARGMAX_G), sc_need) ||
            !detail::mul_ok(sc_need, sizeof(float), pv_bytes) ||
            !detail::mul_ok(sc_need, sizeof(int32_t), pi_bytes) ||
            !detail::mul_ok(id_need, sizeof(float), ov_bytes)) {
            return fail("byte extent overflow");
        }

        if (s.logits_floats < lg_need) return fail("logits capacity < nrows * ld floats");
        if (s.out_ids_elems < id_need) return fail("out_ids capacity < nrows elements");
        if (s.pv_floats < sc_need) return fail("pv capacity < nrows * ARGMAX_G floats");
        if (s.pi_elems < sc_need) return fail("pi capacity < nrows * ARGMAX_G elements");
        if (s.out_val != nullptr && s.out_val_floats < id_need) return fail("out_val capacity < nrows floats");

        if (!detail::range_ok(s.logits, lg_bytes)) return fail("logits address range overflows");
        if (!detail::range_ok(s.out_ids, id_bytes)) return fail("out_ids address range overflows");
        if (!detail::range_ok(s.pv, pv_bytes)) return fail("pv address range overflows");
        if (!detail::range_ok(s.pi, pi_bytes)) return fail("pi address range overflows");
        if (s.out_val != nullptr && !detail::range_ok(s.out_val, ov_bytes)) {
            return fail("out_val address range overflows");
        }

        // Strict pairwise disjointness across all written buffers
        if (detail::ranges_overlap(s.logits, lg_bytes, s.out_ids, id_bytes)) return fail("logits overlaps out_ids");
        if (detail::ranges_overlap(s.logits, lg_bytes, s.pv, pv_bytes)) return fail("logits overlaps pv");
        if (detail::ranges_overlap(s.logits, lg_bytes, s.pi, pi_bytes)) return fail("logits overlaps pi");
        if (detail::ranges_overlap(s.out_ids, id_bytes, s.pv, pv_bytes)) return fail("out_ids overlaps pv");
        if (detail::ranges_overlap(s.out_ids, id_bytes, s.pi, pi_bytes)) return fail("out_ids overlaps pi");
        if (detail::ranges_overlap(s.pv, pv_bytes, s.pi, pi_bytes)) return fail("pv overlaps pi");
        if (s.out_val != nullptr) {
            if (detail::ranges_overlap(s.out_val, ov_bytes, s.logits, lg_bytes)) return fail("out_val overlaps logits");
            if (detail::ranges_overlap(s.out_val, ov_bytes, s.out_ids, id_bytes)) return fail("out_val overlaps out_ids");
            if (detail::ranges_overlap(s.out_val, ov_bytes, s.pv, pv_bytes)) return fail("out_val overlaps pv");
            if (detail::ranges_overlap(s.out_val, ov_bytes, s.pi, pi_bytes)) return fail("out_val overlaps pi");
        }
        return true;
    }

    static Plan make(const Spec &s) {
        const char *why = nullptr;
        if (!validate(s, &why)) {
            detail::require(false, why ? why : "invalid spec");
        }
        return Plan(s);
    }

    const Spec &spec() const noexcept { return s_; }
    float *logits() const noexcept { return s_.logits; }
    int32_t *out_ids() const noexcept { return s_.out_ids; }
    float *pv() const noexcept { return s_.pv; }
    int32_t *pi() const noexcept { return s_.pi; }
    float *out_val() const noexcept { return s_.out_val; }
    int vocab() const noexcept { return s_.vocab; }
    int ld() const noexcept { return s_.ld; }
    int nrows() const noexcept { return s_.nrows; }
    float cap() const noexcept { return s_.cap; }
    int span() const noexcept { return pass1_span(s_.vocab); }
    bool valid() const noexcept { return valid_; }

private:
    Spec s_{};
    bool valid_ = false;

    explicit Plan(const Spec &s) noexcept : s_(s), valid_(true) {}
};

static_assert(!std::is_default_constructible_v<Plan> && !std::is_copy_assignable_v<Plan>,
              "ink::wsam::Plan must be immutable");

// ---- Host-executable structural reference model (exact pass-1/pass-2 tie & NaN semantics) ----------------------
// Note: host libm std::tanh can differ by 1-2 ULP from BMG GPU SIMD32 sycl::tanh; the authoritative 0-ULP
// bit-exact oracle is GPU-vs-GPU comparison against incumbent ops::softcap + ops::argmax_rows2.

inline float softcap_host_scalar(float x, float cap) noexcept {
    return std::tanh(x * (1.0f / cap)) * cap;
}

inline void eval_host(const Plan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::wsam::eval_host: invalid plan");
    const Spec &s = plan.spec();
    const int n = s.vocab;
    const int ld = s.ld;
    const int nrows = s.nrows;
    const float cap = s.cap;
    const int span = pass1_span(n);

    // Pass 1: exact same per-WG slice + AW-strided lane loop + IEEE fmax / min reduction as device kernel
    for (int r = 0; r < nrows; ++r) {
        float *xr = s.logits + static_cast<size_t>(r) * static_cast<size_t>(ld);
        for (int a = 0; a < ARGMAX_G; ++a) {
            const int lo = a * span;
            const int hi = (lo + span < n) ? (lo + span) : n;
            float lane_v[PASS1_WG];
            int lane_i[PASS1_WG];
            for (int l = 0; l < PASS1_WG; ++l) {
                float bv = -std::numeric_limits<float>::infinity();
                int bi = n;
                for (int i = lo + l; i < hi; i += PASS1_WG) {
                    const float v = softcap_host_scalar(xr[i], cap);
                    xr[i] = v;
                    if (bi == n || v > bv) {
                        bv = v;
                        bi = i;
                    }
                }
                lane_v[l] = bv;
                lane_i[l] = bi;
            }
            float m = lane_v[0];
            for (int l = 1; l < PASS1_WG; ++l) m = std::fmax(m, lane_v[l]);
            int idx = n;
            for (int l = 0; l < PASS1_WG; ++l) {
                const int ci = (lane_i[l] < n && lane_v[l] == m) ? lane_i[l] : n;
                if (ci < idx) idx = ci;
            }
            s.pv[r * ARGMAX_G + a] = m;
            s.pi[r * ARGMAX_G + a] = idx;
        }
        // Cap padding elements [vocab, ld) in-place without feeding argmax
        for (int i = n; i < ld; ++i) {
            xr[i] = softcap_host_scalar(xr[i], cap);
        }
    }

    // Pass 2: exact AG=64 group reduction
    for (int r = 0; r < nrows; ++r) {
        const int base = r * ARGMAX_G;
        float m = s.pv[base];
        for (int l = 1; l < ARGMAX_G; ++l) m = std::fmax(m, s.pv[base + l]);
        int idx = n;
        for (int l = 0; l < ARGMAX_G; ++l) {
            const float bv = s.pv[base + l];
            const int bi = s.pi[base + l];
            const int ci = (bi < n && bv == m) ? bi : n;
            if (ci < idx) idx = ci;
        }
        s.out_ids[r] = idx;
        if (s.out_val != nullptr) s.out_val[r] = m;
    }
}

#ifndef INK_WSAM_HOST_ONLY

static_assert(ARGMAX_G == ops::ARGMAX_G, "ink::wsam: ARGMAX_G disagrees with ops::ARGMAX_G");

// ---- Pass 1 Device Kernel: SoftcapArgmaxPass1K (plain default IGC lowering -> 0-ULP tanh match, 0 B priv/spill)

struct SoftcapArgmaxPass1K {
    float *logits;
    float *pv;
    int32_t *pi;
    size_t ld;
    int vocab;
    int span;
    float cap;

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int r = g / ARGMAX_G;
        const int a = g % ARGMAX_G;
        const int l = static_cast<int>(it.get_local_id(0));

        float *xr = gptr(logits) + static_cast<size_t>(r) * ld;
        float *pv_g = gptr(pv);
        int32_t *pi_g = gptr(pi);

        const int n = vocab;
        const int lo = a * span;
        const int hi = sycl::min(n, lo + span);
        const float c_val = cap;

        float bv = -INFINITY;
        int32_t bi = n;
        for (int i = lo + l; i < hi; i += PASS1_WG) {
            const float v = sycl::tanh(xr[i] * (1.0f / c_val)) * c_val;
            xr[i] = v;
            if (bi == n || v > bv) {
                bv = v;
                bi = i;
            }
        }

        // Cap any padding tail [vocab, ld) in-place (distributed evenly across AG WGs) without affecting argmax!
        const int ld_i = static_cast<int>(ld);
        if (ld_i > n) {
            const int pad = ld_i - n;
            const int pspan = (pad + ARGMAX_G - 1) / ARGMAX_G;
            const int plo = n + a * pspan;
            const int phi = sycl::min(ld_i, plo + pspan);
            for (int i = plo + l; i < phi; i += PASS1_WG) {
                xr[i] = sycl::tanh(xr[i] * (1.0f / c_val)) * c_val;
            }
        }

        const float m = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
        const int32_t idx = sycl::reduce_over_group(it.get_group(), (bi < n && bv == m) ? bi : n, sycl::minimum<int32_t>());
        if (l == 0) {
            pv_g[g] = m;
            pi_g[g] = idx;
        }
    }
};

// ---- Pass 2 Device Kernel: SoftcapArgmaxPass2K (exact mirror of ops::argmax_rows2 pass 2, 0 B priv/spill) ------

struct SoftcapArgmaxPass2K {
    const float *pv;
    const int32_t *pi;
    int32_t *out_ids;
    float *out_val;
    int vocab;

    void operator()(sycl::nd_item<1> it) const {
        const int r = static_cast<int>(it.get_group(0));
        const int l = static_cast<int>(it.get_local_id(0));
        const int g = r * ARGMAX_G + l;
        const float bv = gptr(pv)[g];
        const int32_t bi = gptr(pi)[g];
        const int n = vocab;
        const float m = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
        const int32_t idx = sycl::reduce_over_group(it.get_group(), (bi < n && bv == m) ? bi : n, sycl::minimum<int32_t>());
        if (l == 0) {
            gptr(out_ids)[r] = idx;
            if (out_val != nullptr) gptr(out_val)[r] = m;
        }
    }
};

// Lazy template launchers (0 unused kernel instantiations if header is included without calling).
template <class = void>
inline sycl::event launch_pass1(sycl::queue &q, const Plan &plan) {
    detail::require(plan.valid(), "launch_pass1: invalid plan");
    const Spec &s = plan.spec();
    const size_t n_wgs = static_cast<size_t>(s.nrows) * static_cast<size_t>(ARGMAX_G);
    const sycl::nd_range<1> nr(sycl::range<1>(n_wgs * static_cast<size_t>(PASS1_WG)),
                               sycl::range<1>(static_cast<size_t>(PASS1_WG)));
    const int span = plan.span();
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(nr, SoftcapArgmaxPass1K{s.logits, s.pv, s.pi, static_cast<size_t>(s.ld),
                                               s.vocab, span, s.cap});
    });
}

template <class = void>
inline sycl::event launch_pass2(sycl::queue &q, const Plan &plan, const sycl::event *dep = nullptr) {
    detail::require(plan.valid(), "launch_pass2: invalid plan");
    const Spec &s = plan.spec();
    const sycl::nd_range<1> nr(sycl::range<1>(static_cast<size_t>(s.nrows) * static_cast<size_t>(PASS2_WG)),
                               sycl::range<1>(static_cast<size_t>(PASS2_WG)));
    return q.submit([&](sycl::handler &h) {
        if (dep != nullptr) h.depends_on(*dep);
        h.parallel_for(nr, SoftcapArgmaxPass2K{s.pv, s.pi, s.out_ids, s.out_val, s.vocab});
    });
}

template <class = void>
inline sycl::event launch_softcap_argmax(sycl::queue &q, const Plan &plan) {
    const sycl::event e1 = launch_pass1(q, plan);
    return launch_pass2(q, plan, &e1);
}

#endif // INK_WSAM_HOST_ONLY

} // namespace ink::wsam
