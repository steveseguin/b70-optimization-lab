#pragma once
// loop_mix_nopriv.hpp: Mega-Win #59G Tier-1 standalone header — Zero-Private Scalarized Loop-Mix Kernels
// (namespace ink::lmnp).
//
// Motivation:
//   Production ink_run.win58 .ze_info inspection exposed massive IGC private stacks on live recurrent loop-mix kernels:
//     - ink::fz::mix_scores_many (loop_mix_scores, 2x/step, ALL M):     private = 3,840 B (MixArgs st[12], qp[8], dd[8])
//     - ink::fz::mix_out4        (loop_mix_out, 24x/step, M > 16):      private = 3,584 B (MixArgs st[12], p[12], acc[4][9])
//     - ink::ops::mix_out        (loop_mix_out, 2x/step, M <= 16):      MixArgs st[12] + p[12] private stack + 2,304x
//                                                                       redundant softmax & 4x redundant state reads
//
// Mechanism (0 B private, 0 B spill, 0 extra VRAM, grf_size<128>, 0-ULP bit-exact in FMA & -DINK_NO_FMA):
//   1. LoopMixScoresNoPrivK (replaces fz::mix_scores_many):
//      - Flattens st[0..11] into 12 scalar pointer functor fields selected via branchless sel12 + gptr (zero MixArgs array).
//      - Loads x[l + 256*u] (u = 0..8) ONCE into 9 scalar registers xv0..xv8, cutting global x reads by 2x!
//      - Drops the redundant 2nd barrier inside wg_sum (3 -> 2 WG barriers; slm is never reused after tot).
//      - Scalarizes qp0..qp7 and dd0..dd7 (zero C-arrays, zero lambdas).
//   2. LoopMixOut4NoPrivK (replaces fz::mix_out4 for M > 16 / c=32 wide / prefill):
//      - Flattens st[0..11] and q0..q3 into plain scalar fields (zero MixArgs / sycl::int4 runtime indexing).
//      - Computes the 4 softmaxes directly in SLM sp[4 * 12] (zero float p[12] private array!).
//      - Scalarizes all 36 accumulators a00..a38 into plain registers (zero float acc[4][9] private array!).
//   3. LoopMixOutAllNoPrivK (replaces ops::mix_out at loop_mix_pre for M = 1..16):
//      - Groups 4 queries per 256-thread WG (12 WGs/token for nq=48), computing each softmax ONCE in SLM sp[4 * 12]
//        instead of 2,304 times, reading each state ONCE per 4 queries (4x fewer state loads), with 0 B private stack
//        and 0-ULP bit-exact parity with ops::mix_out.
//
// Host-only mode: define INK_LMNP_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are defined by this header.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef INK_LMNP_HOST_ONLY
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::lmnp {

inline constexpr int MIX_MAX = 12;          // matches ink::ops::MIX_MAX
inline constexpr int WG = 256;              // matches ink::ops::OPS_WG
inline constexpr int SG_SIZE = 16;          // matches ink::SG
inline constexpr int NSG = WG / SG_SIZE;    // 16
inline constexpr int MV = 9;                // ceil(2304 / 256)
inline constexpr int MAX_N = MV * WG;       // 2304
inline constexpr int QG_SCORES = 8;         // queries per WG in LoopMixScoresNoPrivK
inline constexpr int QG_OUT = 4;            // queries per WG in LoopMixOutAllNoPrivK / LoopMixOut4NoPrivK
inline constexpr int MAX_NQ = 256;
inline constexpr int MAX_NTOK = 4096;
inline constexpr size_t MAX_LD = size_t(1u) << 24;
inline constexpr float RMS_EPS = 1e-6f;
inline constexpr size_t ALIGN_F32 = alignof(float);

// ---- shared host/device scalar arithmetic helpers --------------------------------------------------------------

#ifdef INK_LMNP_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
#endif

inline float sqrt_f32(float x) noexcept {
#ifndef INK_LMNP_HOST_ONLY
    return sycl::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

inline float exp_f32(float x) noexcept {
#ifndef INK_LMNP_HOST_ONLY
    return sycl::exp(x);
#else
    return std::exp(x);
#endif
}

inline float fmax_f32(float a, float b) noexcept {
#ifndef INK_LMNP_HOST_ONLY
    return sycl::fmax(a, b);
#else
    return std::fmax(a, b);
#endif
}

// ---- common host validation helpers ----------------------------------------------------------------------------

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa || nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}

inline size_t state_span_floats(int ntok, size_t ld, int n) noexcept {
    return static_cast<size_t>(ntok - 1) * ld + static_cast<size_t>(n);
}

inline void req_scores(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::lmnp::ScoresPlan: ") + msg);
}

inline void req_out4(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::lmnp::Out4Plan: ") + msg);
}

inline void req_out_all(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::lmnp::OutAllPlan: ") + msg);
}

template <class T>
[[gnu::always_inline]] inline T sel12(int s,
                                      T v0, T v1, T v2, T v3,
                                      T v4, T v5, T v6, T v7,
                                      T v8, T v9, T v10, T v11) noexcept {
    return (s == 0) ? v0 : (s == 1) ? v1 : (s == 2) ? v2 : (s == 3) ? v3
         : (s == 4) ? v4 : (s == 5) ? v5 : (s == 6) ? v6 : (s == 7) ? v7
         : (s == 8) ? v8 : (s == 9) ? v9 : (s == 10) ? v10 : v11;
}

[[gnu::always_inline]] inline const float *query_ptr(const float *qag, const float *qbg,
                                                     int nqa, int n, int jj) noexcept {
    return (jj < nqa) ? (qag + static_cast<size_t>(jj) * static_cast<size_t>(n))
                      : (qbg + static_cast<size_t>(jj - nqa) * static_cast<size_t>(n));
}

} // namespace detail

// ---- immutable fail-closed Plans (capacities default to 0, never silently valid) -------------------------------

struct ScoresInput {
    std::array<const float *, MIX_MAX> st{};
    std::array<size_t, MIX_MAX> st_floats{};
    int ns = 0;
    size_t ld = 0;
    const float *qa = nullptr;
    int nqa = 0;
    size_t qa_floats = 0;
    const float *qb = nullptr;
    int nqb = 0;
    size_t qb_floats = 0;
    float *inv = nullptr;
    size_t inv_floats = 0;
    float *sc = nullptr;
    size_t sc_floats = 0;
    int n = 0;
    int ntok = 0;
};

class ScoresPlan {
public:
    ScoresPlan() = delete;
    ScoresPlan(const ScoresPlan &) = default;
    ScoresPlan(ScoresPlan &&) = default;
    ScoresPlan &operator=(const ScoresPlan &) = delete;
    ScoresPlan &operator=(ScoresPlan &&) = delete;

    static bool validate(const ScoresInput &in, std::string *why = nullptr) noexcept {
        try {
            (void)make(in);
            return true;
        } catch (const std::invalid_argument &e) {
            if (why) *why = e.what();
            return false;
        }
    }

    static ScoresPlan make(const ScoresInput &in) {
        detail::req_scores(in.ns >= 1 && in.ns <= MIX_MAX, "ns must be in [1, 12]");
        detail::req_scores(in.n >= 1 && in.n <= MAX_N, "n must be in [1, 2304]");
        detail::req_scores(in.ntok >= 1 && in.ntok <= MAX_NTOK, "ntok must be in [1, 4096]");
        detail::req_scores(in.ld >= static_cast<size_t>(in.n) && in.ld <= MAX_LD, "ld must be in [n, 2^24]");
        detail::req_scores(in.nqa >= 0 && in.nqb >= 0, "nqa and nqb must be non-negative");
        const int64_t nq64 = static_cast<int64_t>(in.nqa) + static_cast<int64_t>(in.nqb);
        detail::req_scores(nq64 >= 1 && nq64 <= MAX_NQ, "nqa + nqb must be in [1, 256]");
        const int nq = static_cast<int>(nq64);

        const size_t st_need = detail::state_span_floats(in.ntok, in.ld, in.n);
        const size_t st_bytes = st_need * sizeof(float);
        for (int s = 0; s < in.ns; ++s) {
            const size_t su = static_cast<size_t>(s);
            detail::req_scores(in.st[su] != nullptr, "null state pointer st[s]");
            detail::req_scores(detail::aligned_ok(in.st[su], ALIGN_F32), "state pointer st[s] misaligned");
            detail::req_scores(in.st_floats[su] >= st_need, "st_floats[s] capacity insufficient");
            detail::req_scores(detail::range_ok(in.st[su], st_bytes), "st[s] address range overflow");
        }

        size_t qa_bytes = 0;
        if (in.nqa > 0) {
            detail::req_scores(in.qa != nullptr, "null qa");
            detail::req_scores(detail::aligned_ok(in.qa, ALIGN_F32), "qa misaligned");
            const size_t qa_need = static_cast<size_t>(in.nqa) * static_cast<size_t>(in.n);
            detail::req_scores(in.qa_floats >= qa_need, "qa_floats capacity insufficient");
            qa_bytes = qa_need * sizeof(float);
            detail::req_scores(detail::range_ok(in.qa, qa_bytes), "qa address range overflow");
        }

        size_t qb_bytes = 0;
        if (in.nqb > 0) {
            detail::req_scores(in.qb != nullptr, "null qb");
            detail::req_scores(detail::aligned_ok(in.qb, ALIGN_F32), "qb misaligned");
            const size_t qb_need = static_cast<size_t>(in.nqb) * static_cast<size_t>(in.n);
            detail::req_scores(in.qb_floats >= qb_need, "qb_floats capacity insufficient");
            qb_bytes = qb_need * sizeof(float);
            detail::req_scores(detail::range_ok(in.qb, qb_bytes), "qb address range overflow");
        }

        detail::req_scores(in.inv != nullptr, "null inv");
        detail::req_scores(detail::aligned_ok(in.inv, ALIGN_F32), "inv misaligned");
        const size_t inv_need = static_cast<size_t>(in.ntok) * static_cast<size_t>(MIX_MAX);
        detail::req_scores(in.inv_floats >= inv_need, "inv_floats capacity insufficient");
        const size_t inv_bytes = inv_need * sizeof(float);
        detail::req_scores(detail::range_ok(in.inv, inv_bytes), "inv address range overflow");

        detail::req_scores(in.sc != nullptr, "null sc");
        detail::req_scores(detail::aligned_ok(in.sc, ALIGN_F32), "sc misaligned");
        const size_t sc_need = static_cast<size_t>(in.ntok) * static_cast<size_t>(nq) * static_cast<size_t>(MIX_MAX);
        detail::req_scores(in.sc_floats >= sc_need, "sc_floats capacity insufficient");
        const size_t sc_bytes = sc_need * sizeof(float);
        detail::req_scores(detail::range_ok(in.sc, sc_bytes), "sc address range overflow");

        // Strict output disjointness: inv and sc must not overlap each other or any input.
        detail::req_scores(!detail::ranges_overlap(in.inv, inv_bytes, in.sc, sc_bytes), "inv overlaps sc");
        for (int s = 0; s < in.ns; ++s) {
            const float *stp = in.st[static_cast<size_t>(s)];
            detail::req_scores(!detail::ranges_overlap(in.inv, inv_bytes, stp, st_bytes), "inv overlaps st[s]");
            detail::req_scores(!detail::ranges_overlap(in.sc, sc_bytes, stp, st_bytes), "sc overlaps st[s]");
        }
        if (in.nqa > 0) {
            detail::req_scores(!detail::ranges_overlap(in.inv, inv_bytes, in.qa, qa_bytes), "inv overlaps qa");
            detail::req_scores(!detail::ranges_overlap(in.sc, sc_bytes, in.qa, qa_bytes), "sc overlaps qa");
        }
        if (in.nqb > 0) {
            detail::req_scores(!detail::ranges_overlap(in.inv, inv_bytes, in.qb, qb_bytes), "inv overlaps qb");
            detail::req_scores(!detail::ranges_overlap(in.sc, sc_bytes, in.qb, qb_bytes), "sc overlaps qb");
        }

        const int ngq = (nq + QG_SCORES - 1) / QG_SCORES;
        const size_t total_wgs = static_cast<size_t>(in.ntok) * static_cast<size_t>(in.ns) * static_cast<size_t>(ngq);
        detail::req_scores(total_wgs <= static_cast<size_t>(std::numeric_limits<int>::max()),
                           "work-group count exceeds INT_MAX");

        ScoresInput clean = in;
        for (int s = in.ns; s < MIX_MAX; ++s) clean.st[static_cast<size_t>(s)] = nullptr;
        return ScoresPlan(clean, nq, ngq, total_wgs);
    }

    const std::array<const float *, MIX_MAX> &st() const noexcept { return in_.st; }
    int ns() const noexcept { return in_.ns; }
    size_t ld() const noexcept { return in_.ld; }
    const float *qa() const noexcept { return in_.qa; }
    int nqa() const noexcept { return in_.nqa; }
    const float *qb() const noexcept { return in_.qb; }
    int nqb() const noexcept { return in_.nqb; }
    int nq() const noexcept { return nq_; }
    int ngq() const noexcept { return ngq_; }
    float *inv() const noexcept { return in_.inv; }
    float *sc() const noexcept { return in_.sc; }
    int n() const noexcept { return in_.n; }
    int ntok() const noexcept { return in_.ntok; }
    size_t total_wgs() const noexcept { return total_wgs_; }
    bool valid() const noexcept { return valid_; }

private:
    ScoresInput in_{};
    int nq_ = 0;
    int ngq_ = 0;
    size_t total_wgs_ = 0;
    bool valid_ = false;

    ScoresPlan(const ScoresInput &in, int nq, int ngq, size_t total_wgs) noexcept
        : in_(in), nq_(nq), ngq_(ngq), total_wgs_(total_wgs), valid_(true) {}
};

struct Out4Input {
    std::array<const float *, MIX_MAX> st{};
    std::array<size_t, MIX_MAX> st_floats{};
    int ns = 0;
    size_t ld = 0;
    const float *inv = nullptr;
    size_t inv_floats = 0;
    const float *sc = nullptr;
    size_t sc_floats = 0;
    int nq_total = 0;
    std::array<int, 4> qi{-1, -1, -1, -1};
    float *out0 = nullptr;
    size_t out0_floats = 0;
    float *out1 = nullptr;
    size_t out1_floats = 0;
    int n = 0;
    int ntok = 0;
};

class Out4Plan {
public:
    Out4Plan() = delete;
    Out4Plan(const Out4Plan &) = default;
    Out4Plan(Out4Plan &&) = default;
    Out4Plan &operator=(const Out4Plan &) = delete;
    Out4Plan &operator=(Out4Plan &&) = delete;

    static bool validate(const Out4Input &in, std::string *why = nullptr) noexcept {
        try {
            (void)make(in);
            return true;
        } catch (const std::invalid_argument &e) {
            if (why) *why = e.what();
            return false;
        }
    }

    static Out4Plan make(const Out4Input &in) {
        detail::req_out4(in.ns >= 1 && in.ns <= MIX_MAX, "ns must be in [1, 12]");
        detail::req_out4(in.n >= 1 && in.n <= MAX_N, "n must be in [1, 2304]");
        detail::req_out4(in.ntok >= 1 && in.ntok <= MAX_NTOK, "ntok must be in [1, 4096]");
        detail::req_out4(in.ld >= static_cast<size_t>(in.n) && in.ld <= MAX_LD, "ld must be in [n, 2^24]");
        detail::req_out4(in.nq_total >= 1 && in.nq_total <= MAX_NQ, "nq_total must be in [1, 256]");
        for (int k = 0; k < 4; ++k) {
            detail::req_out4(in.qi[static_cast<size_t>(k)] >= 0 && in.qi[static_cast<size_t>(k)] < in.nq_total,
                             "qi[k] out of range [0, nq_total)");
        }

        const size_t st_need = detail::state_span_floats(in.ntok, in.ld, in.n);
        const size_t st_bytes = st_need * sizeof(float);
        for (int s = 0; s < in.ns; ++s) {
            const size_t su = static_cast<size_t>(s);
            detail::req_out4(in.st[su] != nullptr, "null state pointer st[s]");
            detail::req_out4(detail::aligned_ok(in.st[su], ALIGN_F32), "state pointer st[s] misaligned");
            detail::req_out4(in.st_floats[su] >= st_need, "st_floats[s] capacity insufficient");
            detail::req_out4(detail::range_ok(in.st[su], st_bytes), "st[s] address range overflow");
        }

        detail::req_out4(in.inv != nullptr, "null inv");
        detail::req_out4(detail::aligned_ok(in.inv, ALIGN_F32), "inv misaligned");
        const size_t inv_need = static_cast<size_t>(in.ntok) * static_cast<size_t>(MIX_MAX);
        detail::req_out4(in.inv_floats >= inv_need, "inv_floats capacity insufficient");
        const size_t inv_bytes = inv_need * sizeof(float);
        detail::req_out4(detail::range_ok(in.inv, inv_bytes), "inv address range overflow");

        detail::req_out4(in.sc != nullptr, "null sc");
        detail::req_out4(detail::aligned_ok(in.sc, ALIGN_F32), "sc misaligned");
        const size_t sc_need =
            static_cast<size_t>(in.ntok) * static_cast<size_t>(in.nq_total) * static_cast<size_t>(MIX_MAX);
        detail::req_out4(in.sc_floats >= sc_need, "sc_floats capacity insufficient");
        const size_t sc_bytes = sc_need * sizeof(float);
        detail::req_out4(detail::range_ok(in.sc, sc_bytes), "sc address range overflow");

        detail::req_out4(in.out0 != nullptr, "null out0");
        detail::req_out4(detail::aligned_ok(in.out0, ALIGN_F32), "out0 misaligned");
        const size_t out_need = static_cast<size_t>(2) * static_cast<size_t>(in.ntok) * static_cast<size_t>(in.n);
        detail::req_out4(in.out0_floats >= out_need, "out0_floats capacity insufficient");
        const size_t out_bytes = out_need * sizeof(float);
        detail::req_out4(detail::range_ok(in.out0, out_bytes), "out0 address range overflow");

        detail::req_out4(in.out1 != nullptr, "null out1");
        detail::req_out4(detail::aligned_ok(in.out1, ALIGN_F32), "out1 misaligned");
        detail::req_out4(in.out1_floats >= out_need, "out1_floats capacity insufficient");
        detail::req_out4(detail::range_ok(in.out1, out_bytes), "out1 address range overflow");

        // Strict output disjointness: out0 and out1 must not overlap each other or any input.
        detail::req_out4(!detail::ranges_overlap(in.out0, out_bytes, in.out1, out_bytes), "out0 overlaps out1");
        detail::req_out4(!detail::ranges_overlap(in.out0, out_bytes, in.inv, inv_bytes), "out0 overlaps inv");
        detail::req_out4(!detail::ranges_overlap(in.out0, out_bytes, in.sc, sc_bytes), "out0 overlaps sc");
        detail::req_out4(!detail::ranges_overlap(in.out1, out_bytes, in.inv, inv_bytes), "out1 overlaps inv");
        detail::req_out4(!detail::ranges_overlap(in.out1, out_bytes, in.sc, sc_bytes), "out1 overlaps sc");
        for (int s = 0; s < in.ns; ++s) {
            const float *stp = in.st[static_cast<size_t>(s)];
            detail::req_out4(!detail::ranges_overlap(in.out0, out_bytes, stp, st_bytes), "out0 overlaps st[s]");
            detail::req_out4(!detail::ranges_overlap(in.out1, out_bytes, stp, st_bytes), "out1 overlaps st[s]");
        }

        Out4Input clean = in;
        for (int s = in.ns; s < MIX_MAX; ++s) clean.st[static_cast<size_t>(s)] = nullptr;
        return Out4Plan(clean);
    }

    const std::array<const float *, MIX_MAX> &st() const noexcept { return in_.st; }
    int ns() const noexcept { return in_.ns; }
    size_t ld() const noexcept { return in_.ld; }
    const float *inv() const noexcept { return in_.inv; }
    const float *sc() const noexcept { return in_.sc; }
    int nq_total() const noexcept { return in_.nq_total; }
    const std::array<int, 4> &qi() const noexcept { return in_.qi; }
    float *out0() const noexcept { return in_.out0; }
    float *out1() const noexcept { return in_.out1; }
    int n() const noexcept { return in_.n; }
    int ntok() const noexcept { return in_.ntok; }
    bool valid() const noexcept { return valid_; }

private:
    Out4Input in_{};
    bool valid_ = false;

    explicit Out4Plan(const Out4Input &in) noexcept : in_(in), valid_(true) {}
};

struct OutAllInput {
    std::array<const float *, MIX_MAX> st{};
    std::array<size_t, MIX_MAX> st_floats{};
    int ns = 0;
    size_t ld = 0;
    int nq = 0;
    int nq_total = 0; // 0 => defaults to nq (same convention as ops::mix_out)
    int q0 = 0;
    const float *inv = nullptr;
    size_t inv_floats = 0;
    const float *sc = nullptr;
    size_t sc_floats = 0;
    float *out = nullptr;
    size_t out_floats = 0;
    int n = 0;
    int ntok = 0;
};

class OutAllPlan {
public:
    OutAllPlan() = delete;
    OutAllPlan(const OutAllPlan &) = default;
    OutAllPlan(OutAllPlan &&) = default;
    OutAllPlan &operator=(const OutAllPlan &) = delete;
    OutAllPlan &operator=(OutAllPlan &&) = delete;

    static bool validate(const OutAllInput &in, std::string *why = nullptr) noexcept {
        try {
            (void)make(in);
            return true;
        } catch (const std::invalid_argument &e) {
            if (why) *why = e.what();
            return false;
        }
    }

    static OutAllPlan make(const OutAllInput &in) {
        detail::req_out_all(in.ns >= 1 && in.ns <= MIX_MAX, "ns must be in [1, 12]");
        detail::req_out_all(in.n >= 1 && in.n <= MAX_N, "n must be in [1, 2304]");
        detail::req_out_all(in.ntok >= 1 && in.ntok <= MAX_NTOK, "ntok must be in [1, 4096]");
        detail::req_out_all(in.ld >= static_cast<size_t>(in.n) && in.ld <= MAX_LD, "ld must be in [n, 2^24]");
        detail::req_out_all(in.nq >= 1 && in.nq <= MAX_NQ, "nq must be in [1, 256]");
        const int nq_tot = (in.nq_total == 0) ? in.nq : in.nq_total;
        detail::req_out_all(nq_tot >= in.nq && nq_tot <= MAX_NQ, "nq_total must be in [nq, 256]");
        detail::req_out_all(in.q0 >= 0 && in.q0 <= nq_tot - in.nq, "q0 out of range [0, nq_total - nq]");

        const size_t st_need = detail::state_span_floats(in.ntok, in.ld, in.n);
        const size_t st_bytes = st_need * sizeof(float);
        for (int s = 0; s < in.ns; ++s) {
            const size_t su = static_cast<size_t>(s);
            detail::req_out_all(in.st[su] != nullptr, "null state pointer st[s]");
            detail::req_out_all(detail::aligned_ok(in.st[su], ALIGN_F32), "state pointer st[s] misaligned");
            detail::req_out_all(in.st_floats[su] >= st_need, "st_floats[s] capacity insufficient");
            detail::req_out_all(detail::range_ok(in.st[su], st_bytes), "st[s] address range overflow");
        }

        detail::req_out_all(in.inv != nullptr, "null inv");
        detail::req_out_all(detail::aligned_ok(in.inv, ALIGN_F32), "inv misaligned");
        const size_t inv_need = static_cast<size_t>(in.ntok) * static_cast<size_t>(MIX_MAX);
        detail::req_out_all(in.inv_floats >= inv_need, "inv_floats capacity insufficient");
        const size_t inv_bytes = inv_need * sizeof(float);
        detail::req_out_all(detail::range_ok(in.inv, inv_bytes), "inv address range overflow");

        detail::req_out_all(in.sc != nullptr, "null sc");
        detail::req_out_all(detail::aligned_ok(in.sc, ALIGN_F32), "sc misaligned");
        const size_t sc_need =
            static_cast<size_t>(in.ntok) * static_cast<size_t>(nq_tot) * static_cast<size_t>(MIX_MAX);
        detail::req_out_all(in.sc_floats >= sc_need, "sc_floats capacity insufficient");
        const size_t sc_bytes = sc_need * sizeof(float);
        detail::req_out_all(detail::range_ok(in.sc, sc_bytes), "sc address range overflow");

        detail::req_out_all(in.out != nullptr, "null out");
        detail::req_out_all(detail::aligned_ok(in.out, ALIGN_F32), "out misaligned");
        const size_t out_need = static_cast<size_t>(in.nq) * static_cast<size_t>(in.ntok) * static_cast<size_t>(in.n);
        detail::req_out_all(in.out_floats >= out_need, "out_floats capacity insufficient");
        const size_t out_bytes = out_need * sizeof(float);
        detail::req_out_all(detail::range_ok(in.out, out_bytes), "out address range overflow");

        // Strict output disjointness
        detail::req_out_all(!detail::ranges_overlap(in.out, out_bytes, in.inv, inv_bytes), "out overlaps inv");
        detail::req_out_all(!detail::ranges_overlap(in.out, out_bytes, in.sc, sc_bytes), "out overlaps sc");
        for (int s = 0; s < in.ns; ++s) {
            const float *stp = in.st[static_cast<size_t>(s)];
            detail::req_out_all(!detail::ranges_overlap(in.out, out_bytes, stp, st_bytes), "out overlaps st[s]");
        }

        const int ngq = (in.nq + QG_OUT - 1) / QG_OUT;
        const size_t total_wgs = static_cast<size_t>(in.ntok) * static_cast<size_t>(ngq);
        detail::req_out_all(total_wgs <= static_cast<size_t>(std::numeric_limits<int>::max()),
                            "work-group count exceeds INT_MAX");

        OutAllInput clean = in;
        clean.nq_total = nq_tot;
        for (int s = in.ns; s < MIX_MAX; ++s) clean.st[static_cast<size_t>(s)] = nullptr;
        return OutAllPlan(clean, ngq, total_wgs);
    }

    const std::array<const float *, MIX_MAX> &st() const noexcept { return in_.st; }
    int ns() const noexcept { return in_.ns; }
    size_t ld() const noexcept { return in_.ld; }
    int nq() const noexcept { return in_.nq; }
    int nq_total() const noexcept { return in_.nq_total; }
    int q0() const noexcept { return in_.q0; }
    int ngq() const noexcept { return ngq_; }
    const float *inv() const noexcept { return in_.inv; }
    const float *sc() const noexcept { return in_.sc; }
    float *out() const noexcept { return in_.out; }
    int n() const noexcept { return in_.n; }
    int ntok() const noexcept { return in_.ntok; }
    size_t total_wgs() const noexcept { return total_wgs_; }
    bool valid() const noexcept { return valid_; }

private:
    OutAllInput in_{};
    int ngq_ = 0;
    size_t total_wgs_ = 0;
    bool valid_ = false;

    OutAllPlan(const OutAllInput &in, int ngq, size_t total_wgs) noexcept
        : in_(in), ngq_(ngq), total_wgs_(total_wgs), valid_(true) {}
};

// ---- host-executable exact reference models (available in both host-only and device builds) --------------------

inline void sg_xor_sum_host(float v[SG_SIZE]) noexcept {
    for (int off = SG_SIZE / 2; off > 0; off >>= 1) {
        float nxt[SG_SIZE];
        for (int lane = 0; lane < SG_SIZE; ++lane) nxt[lane] = add_f32(v[lane], v[lane ^ off]);
        for (int lane = 0; lane < SG_SIZE; ++lane) v[lane] = nxt[lane];
    }
}

inline void eval_scores_host(const ScoresPlan &plan) {
    detail::req_scores(plan.valid(), "eval_scores_host: invalid plan");
    const int ns = plan.ns();
    const int n = plan.n();
    const int ntok = plan.ntok();
    const int nq = plan.nq();
    const int ngq = plan.ngq();

    for (int t = 0; t < ntok; ++t) {
        for (int s = 0; s < ns; ++s) {
            const float *x = plan.st()[static_cast<size_t>(s)] + static_cast<size_t>(t) * plan.ld();
            for (int qg = 0; qg < ngq; ++qg) {
                const int base_j = qg * QG_SCORES;
                const int nqg = std::min(QG_SCORES, nq - base_j);

                float slm[NSG];
                for (int sid = 0; sid < NSG; ++sid) {
                    float sgv[SG_SIZE];
                    for (int lane = 0; lane < SG_SIZE; ++lane) {
                        const int l = sid * SG_SIZE + lane;
                        float acc = 0.0f;
                        for (int i = l; i < n; i += WG) acc = mac_f32(acc, x[i], x[i]);
                        sgv[lane] = acc;
                    }
                    sg_xor_sum_host(sgv);
                    slm[sid] = sgv[0];
                }
                float tot = 0.0f;
                for (int i = 0; i < NSG; ++i) tot = add_f32(tot, slm[i]);
                const float is = 1.0f / sqrt_f32(tot / static_cast<float>(n) + RMS_EPS);
                if (qg == 0) plan.inv()[static_cast<size_t>(t) * MIX_MAX + static_cast<size_t>(s)] = is;

                float slmq[QG_SCORES][NSG];
                for (int sid = 0; sid < NSG; ++sid) {
                    float dd_sg[QG_SCORES][SG_SIZE];
                    for (int j = 0; j < QG_SCORES; ++j) {
                        for (int lane = 0; lane < SG_SIZE; ++lane) dd_sg[j][lane] = 0.0f;
                    }
                    for (int lane = 0; lane < SG_SIZE; ++lane) {
                        const int l = sid * SG_SIZE + lane;
                        for (int i = l; i < n; i += WG) {
                            const float xi = mul_f32(x[i], is);
                            for (int j = 0; j < nqg; ++j) {
                                const float *qp = detail::query_ptr(plan.qa(), plan.qb(), plan.nqa(), n, base_j + j);
                                dd_sg[j][lane] = mac_f32(dd_sg[j][lane], xi, qp[i]);
                            }
                        }
                    }
                    for (int j = 0; j < QG_SCORES; ++j) {
                        if (j < nqg) {
                            sg_xor_sum_host(dd_sg[j]);
                            slmq[j][sid] = dd_sg[j][0];
                        } else {
                            slmq[j][sid] = 0.0f;
                        }
                    }
                }
                for (int j = 0; j < nqg; ++j) {
                    float tt = 0.0f;
                    for (int i = 0; i < NSG; ++i) tt = add_f32(tt, slmq[j][i]);
                    plan.sc()[(static_cast<size_t>(t) * static_cast<size_t>(nq) + static_cast<size_t>(base_j + j)) *
                                  MIX_MAX +
                              static_cast<size_t>(s)] = tt;
                }
            }
        }
    }
}

inline void softmax_state_host(const float *scr, int ns, int n, float *sp_dst) noexcept {
    const float scale = 1.0f / sqrt_f32(static_cast<float>(n));
    float mx = -INFINITY;
    for (int s = 0; s < ns; ++s) mx = fmax_f32(mx, mul_f32(scr[s], scale));
    float sum = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float e = exp_f32(mul_f32(scr[s], scale) - mx);
        sp_dst[s] = e;
        sum = add_f32(sum, e);
    }
    const float isum = 1.0f / sum;
    for (int s = 0; s < ns; ++s) sp_dst[s] = mul_f32(sp_dst[s], isum);
}

inline void eval_out4_host(const Out4Plan &plan) {
    detail::req_out4(plan.valid(), "eval_out4_host: invalid plan");
    const int ns = plan.ns();
    const int n = plan.n();
    const int ntok = plan.ntok();
    const int NQ = plan.nq_total();

    for (int t = 0; t < ntok; ++t) {
        float sp[4][MIX_MAX]{};
        for (int k = 0; k < 4; ++k) {
            const float *scr =
                plan.sc() + (static_cast<size_t>(t) * static_cast<size_t>(NQ) + static_cast<size_t>(plan.qi()[static_cast<size_t>(k)])) * MIX_MAX;
            softmax_state_host(scr, ns, n, sp[k]);
        }
        const float *iv = plan.inv() + static_cast<size_t>(t) * MIX_MAX;
        for (int i = 0; i < n; ++i) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int s = 0; s < ns; ++s) {
                const float xv = mul_f32(plan.st()[static_cast<size_t>(s)][static_cast<size_t>(t) * plan.ld() + static_cast<size_t>(i)], iv[s]);
                a0 = mac_f32(a0, xv, sp[0][s]);
                a1 = mac_f32(a1, xv, sp[1][s]);
                a2 = mac_f32(a2, xv, sp[2][s]);
                a3 = mac_f32(a3, xv, sp[3][s]);
            }
            plan.out0()[static_cast<size_t>(t) * static_cast<size_t>(n) + static_cast<size_t>(i)] = a0;
            plan.out0()[(static_cast<size_t>(ntok) + static_cast<size_t>(t)) * static_cast<size_t>(n) + static_cast<size_t>(i)] = a1;
            plan.out1()[static_cast<size_t>(t) * static_cast<size_t>(n) + static_cast<size_t>(i)] = a2;
            plan.out1()[(static_cast<size_t>(ntok) + static_cast<size_t>(t)) * static_cast<size_t>(n) + static_cast<size_t>(i)] = a3;
        }
    }
}

inline void eval_out_all_host(const OutAllPlan &plan) {
    detail::req_out_all(plan.valid(), "eval_out_all_host: invalid plan");
    const int ns = plan.ns();
    const int n = plan.n();
    const int ntok = plan.ntok();
    const int nq = plan.nq();
    const int NQ = plan.nq_total();
    const int q0 = plan.q0();

    for (int t = 0; t < ntok; ++t) {
        const float *iv = plan.inv() + static_cast<size_t>(t) * MIX_MAX;
        for (int j = 0; j < nq; ++j) {
            float sp[MIX_MAX]{};
            const float *scr =
                plan.sc() + (static_cast<size_t>(t) * static_cast<size_t>(NQ) + static_cast<size_t>(q0 + j)) * MIX_MAX;
            softmax_state_host(scr, ns, n, sp);
            float *dst = plan.out() + (static_cast<size_t>(j) * static_cast<size_t>(ntok) + static_cast<size_t>(t)) * static_cast<size_t>(n);
            for (int i = 0; i < n; ++i) {
                float acc = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    const float xv = mul_f32(plan.st()[static_cast<size_t>(s)][static_cast<size_t>(t) * plan.ld() + static_cast<size_t>(i)], iv[s]);
                    acc = mac_f32(acc, xv, sp[s]);
                }
                dst[i] = acc;
            }
        }
    }
}

// ---- device SYCL kernels & launchers ---------------------------------------------------------------------------

#ifndef INK_LMNP_HOST_ONLY

static_assert(MIX_MAX == ops::MIX_MAX, "ink::lmnp: MIX_MAX disagrees with ink::ops::MIX_MAX");
static_assert(WG == ops::OPS_WG, "ink::lmnp: WG disagrees with ink::ops::OPS_WG");
static_assert(SG_SIZE == SG, "ink::lmnp: SG_SIZE disagrees with ink::SG");

namespace detail {

[[gnu::always_inline]] inline void scores_q8_step(
    int idx, int n, float xv, float is, int nqg,
    const float *qp0, const float *qp1, const float *qp2, const float *qp3,
    const float *qp4, const float *qp5, const float *qp6, const float *qp7,
    float &dd0, float &dd1, float &dd2, float &dd3,
    float &dd4, float &dd5, float &dd6, float &dd7) noexcept {
    if (idx < n) {
        const float xi = xv * is;
        if (nqg == QG_SCORES) {
            dd0 = mac(dd0, xi, qp0[idx]);
            dd1 = mac(dd1, xi, qp1[idx]);
            dd2 = mac(dd2, xi, qp2[idx]);
            dd3 = mac(dd3, xi, qp3[idx]);
            dd4 = mac(dd4, xi, qp4[idx]);
            dd5 = mac(dd5, xi, qp5[idx]);
            dd6 = mac(dd6, xi, qp6[idx]);
            dd7 = mac(dd7, xi, qp7[idx]);
        } else {
            if (0 < nqg) dd0 = mac(dd0, xi, qp0[idx]);
            if (1 < nqg) dd1 = mac(dd1, xi, qp1[idx]);
            if (2 < nqg) dd2 = mac(dd2, xi, qp2[idx]);
            if (3 < nqg) dd3 = mac(dd3, xi, qp3[idx]);
            if (4 < nqg) dd4 = mac(dd4, xi, qp4[idx]);
            if (5 < nqg) dd5 = mac(dd5, xi, qp5[idx]);
            if (6 < nqg) dd6 = mac(dd6, xi, qp6[idx]);
            if (7 < nqg) dd7 = mac(dd7, xi, qp7[idx]);
        }
    }
}

[[gnu::always_inline]] inline void out4_accum_step(
    const float *x, int idx, int n, float is,
    float p0, float p1, float p2, float p3,
    float &a0, float &a1, float &a2, float &a3) noexcept {
    if (idx < n) {
        const float xv = x[idx] * is;
        a0 = mac(a0, xv, p0);
        a1 = mac(a1, xv, p1);
        a2 = mac(a2, xv, p2);
        a3 = mac(a3, xv, p3);
    }
}

[[gnu::always_inline]] inline void out_all_store_step(
    float *outg, int idx, int n, int nqg, size_t ntok_s, size_t n_s, size_t t_s, size_t qbase_s,
    float a0, float a1, float a2, float a3) noexcept {
    if (idx < n) {
        const size_t i_s = static_cast<size_t>(idx);
        if (nqg == QG_OUT) {
            outg[((qbase_s + 0u) * ntok_s + t_s) * n_s + i_s] = a0;
            outg[((qbase_s + 1u) * ntok_s + t_s) * n_s + i_s] = a1;
            outg[((qbase_s + 2u) * ntok_s + t_s) * n_s + i_s] = a2;
            outg[((qbase_s + 3u) * ntok_s + t_s) * n_s + i_s] = a3;
        } else {
            if (0 < nqg) outg[((qbase_s + 0u) * ntok_s + t_s) * n_s + i_s] = a0;
            if (1 < nqg) outg[((qbase_s + 1u) * ntok_s + t_s) * n_s + i_s] = a1;
            if (2 < nqg) outg[((qbase_s + 2u) * ntok_s + t_s) * n_s + i_s] = a2;
            if (3 < nqg) outg[((qbase_s + 3u) * ntok_s + t_s) * n_s + i_s] = a3;
        }
    }
}

} // namespace detail

// 1. Zero-private replacement for ink::fz::mix_scores_many (3,840 B -> 0 B private, 0 B spill, 2x fewer x loads, 2 barriers)
struct LoopMixScoresNoPrivK {
    const float *st0, *st1, *st2, *st3, *st4, *st5, *st6, *st7, *st8, *st9, *st10, *st11;
    int ns;
    size_t ld;
    const float *qa;
    int nqa;
    const float *qb;
    int nq;
    int ngq;
    float *inv;
    float *sc;
    int n;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int g = static_cast<int>(it.get_group(0));
        const int qg = g % ngq;
        const int ts = g / ngq;
        const int t = ts / ns;
        const int s = ts % ns;
        const int sid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int l = static_cast<int>(it.get_local_id(0));

        const float *x_base = detail::sel12(s, gptr(st0), gptr(st1), gptr(st2), gptr(st3),
                                            gptr(st4), gptr(st5), gptr(st6), gptr(st7),
                                            gptr(st8), gptr(st9), gptr(st10), gptr(st11));
        const float *x = x_base + static_cast<size_t>(t) * ld;

        // Single global load of x into 9 scalar registers xv0..xv8 (eliminates incumbent's 2nd pass over x!).
        const float xv0 = (l + 0 * WG < n) ? x[l + 0 * WG] : 0.0f;
        const float xv1 = (l + 1 * WG < n) ? x[l + 1 * WG] : 0.0f;
        const float xv2 = (l + 2 * WG < n) ? x[l + 2 * WG] : 0.0f;
        const float xv3 = (l + 3 * WG < n) ? x[l + 3 * WG] : 0.0f;
        const float xv4 = (l + 4 * WG < n) ? x[l + 4 * WG] : 0.0f;
        const float xv5 = (l + 5 * WG < n) ? x[l + 5 * WG] : 0.0f;
        const float xv6 = (l + 6 * WG < n) ? x[l + 6 * WG] : 0.0f;
        const float xv7 = (l + 7 * WG < n) ? x[l + 7 * WG] : 0.0f;
        const float xv8 = (l + 8 * WG < n) ? x[l + 8 * WG] : 0.0f;

        float acc = 0.0f;
        if (l + 0 * WG < n) acc = mac(acc, xv0, xv0);
        if (l + 1 * WG < n) acc = mac(acc, xv1, xv1);
        if (l + 2 * WG < n) acc = mac(acc, xv2, xv2);
        if (l + 3 * WG < n) acc = mac(acc, xv3, xv3);
        if (l + 4 * WG < n) acc = mac(acc, xv4, xv4);
        if (l + 5 * WG < n) acc = mac(acc, xv5, xv5);
        if (l + 6 * WG < n) acc = mac(acc, xv6, xv6);
        if (l + 7 * WG < n) acc = mac(acc, xv7, xv7);
        if (l + 8 * WG < n) acc = mac(acc, xv8, xv8);

        // Exact wg_sum<256> reduction without redundant 2nd barrier (slm is never reused after tot).
        const float sv = sg_sum(sg, acc);
        if (lane == 0) slm[sid] = sv;
        it.barrier(sycl::access::fence_space::local_space);

        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < NSG; ++i) tot += slm[i];
        const float is = 1.0f / sycl::sqrt(tot / static_cast<float>(n) + RMS_EPS);
        if (l == 0 && qg == 0) gptr(inv)[static_cast<size_t>(t) * MIX_MAX + static_cast<size_t>(s)] = is;

        const int base_j = qg * QG_SCORES;
        const int nqg = sycl::min(QG_SCORES, nq - base_j);
        const float *qag = gptr(qa);
        const float *qbg = gptr(qb);
        const float *qp0 = (0 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 0) : nullptr;
        const float *qp1 = (1 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 1) : nullptr;
        const float *qp2 = (2 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 2) : nullptr;
        const float *qp3 = (3 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 3) : nullptr;
        const float *qp4 = (4 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 4) : nullptr;
        const float *qp5 = (5 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 5) : nullptr;
        const float *qp6 = (6 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 6) : nullptr;
        const float *qp7 = (7 < nqg) ? detail::query_ptr(qag, qbg, nqa, n, base_j + 7) : nullptr;

        float dd0 = 0.0f, dd1 = 0.0f, dd2 = 0.0f, dd3 = 0.0f;
        float dd4 = 0.0f, dd5 = 0.0f, dd6 = 0.0f, dd7 = 0.0f;
        detail::scores_q8_step(l + 0 * WG, n, xv0, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 1 * WG, n, xv1, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 2 * WG, n, xv2, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 3 * WG, n, xv3, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 4 * WG, n, xv4, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 5 * WG, n, xv5, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 6 * WG, n, xv6, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 7 * WG, n, xv7, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);
        detail::scores_q8_step(l + 8 * WG, n, xv8, is, nqg, qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7, dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7);

        const float r0 = (0 < nqg) ? sg_sum(sg, dd0) : 0.0f;
        const float r1 = (1 < nqg) ? sg_sum(sg, dd1) : 0.0f;
        const float r2 = (2 < nqg) ? sg_sum(sg, dd2) : 0.0f;
        const float r3 = (3 < nqg) ? sg_sum(sg, dd3) : 0.0f;
        const float r4 = (4 < nqg) ? sg_sum(sg, dd4) : 0.0f;
        const float r5 = (5 < nqg) ? sg_sum(sg, dd5) : 0.0f;
        const float r6 = (6 < nqg) ? sg_sum(sg, dd6) : 0.0f;
        const float r7 = (7 < nqg) ? sg_sum(sg, dd7) : 0.0f;
        if (lane == 0) {
            slmq[0 * NSG + sid] = r0;
            slmq[1 * NSG + sid] = r1;
            slmq[2 * NSG + sid] = r2;
            slmq[3 * NSG + sid] = r3;
            slmq[4 * NSG + sid] = r4;
            slmq[5 * NSG + sid] = r5;
            slmq[6 * NSG + sid] = r6;
            slmq[7 * NSG + sid] = r7;
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (l < nqg) {
            float tt = 0.0f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) tt += slmq[l * NSG + i];
            gptr(sc)[(static_cast<size_t>(t) * static_cast<size_t>(nq) + static_cast<size_t>(base_j + l)) * MIX_MAX +
                     static_cast<size_t>(s)] = tt;
        }
    }
};

// 2. Zero-private replacement for ink::fz::mix_out4 (3,584 B -> 0 B private, 0 B spill)
struct LoopMixOut4NoPrivK {
    const float *st0, *st1, *st2, *st3, *st4, *st5, *st6, *st7, *st8, *st9, *st10, *st11;
    int ns;
    size_t ld;
    const float *inv;
    const float *sc;
    int nq_total;
    int q0, q1, q2, q3;
    float *out0;
    float *out1;
    int n;
    int ntok;
    sycl::local_accessor<float, 1> sp;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int l = static_cast<int>(it.get_local_id(0));
        const float *scg = gptr(sc);

        // Compute the 4 softmaxes directly in SLM sp[4 * MIX_MAX] (zero float p[12] private array!).
        if (l < 4) {
            const int qk = (l == 0) ? q0 : ((l == 1) ? q1 : ((l == 2) ? q2 : q3));
            const float *scr =
                scg + (static_cast<size_t>(t) * static_cast<size_t>(nq_total) + static_cast<size_t>(qk)) * MIX_MAX;
            const float scale = 1.0f / sycl::sqrt(static_cast<float>(n));
            float mx = -INFINITY;
            for (int s = 0; s < ns; ++s) mx = sycl::fmax(mx, scr[s] * scale);
            float sum = 0.0f;
            for (int s = 0; s < ns; ++s) {
                const float e = sycl::exp(scr[s] * scale - mx);
                sp[l * MIX_MAX + s] = e;
                sum += e;
            }
            const float isum = 1.0f / sum;
            for (int s = 0; s < ns; ++s) {
                sp[l * MIX_MAX + s] = sp[l * MIX_MAX + s] * isum;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float *iv = gptr(inv) + static_cast<size_t>(t) * MIX_MAX;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f, a08 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f, a18 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f, a24 = 0.0f, a25 = 0.0f, a26 = 0.0f, a27 = 0.0f, a28 = 0.0f;
        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f, a34 = 0.0f, a35 = 0.0f, a36 = 0.0f, a37 = 0.0f, a38 = 0.0f;

        const size_t t_ld = static_cast<size_t>(t) * ld;
        for (int s = 0; s < ns; ++s) {
            const float *x = detail::sel12(s, gptr(st0), gptr(st1), gptr(st2), gptr(st3),
                                           gptr(st4), gptr(st5), gptr(st6), gptr(st7),
                                           gptr(st8), gptr(st9), gptr(st10), gptr(st11)) +
                             t_ld;
            const float is = iv[s];
            const float p0 = sp[0 * MIX_MAX + s];
            const float p1 = sp[1 * MIX_MAX + s];
            const float p2 = sp[2 * MIX_MAX + s];
            const float p3 = sp[3 * MIX_MAX + s];
            detail::out4_accum_step(x, l + 0 * WG, n, is, p0, p1, p2, p3, a00, a10, a20, a30);
            detail::out4_accum_step(x, l + 1 * WG, n, is, p0, p1, p2, p3, a01, a11, a21, a31);
            detail::out4_accum_step(x, l + 2 * WG, n, is, p0, p1, p2, p3, a02, a12, a22, a32);
            detail::out4_accum_step(x, l + 3 * WG, n, is, p0, p1, p2, p3, a03, a13, a23, a33);
            detail::out4_accum_step(x, l + 4 * WG, n, is, p0, p1, p2, p3, a04, a14, a24, a34);
            detail::out4_accum_step(x, l + 5 * WG, n, is, p0, p1, p2, p3, a05, a15, a25, a35);
            detail::out4_accum_step(x, l + 6 * WG, n, is, p0, p1, p2, p3, a06, a16, a26, a36);
            detail::out4_accum_step(x, l + 7 * WG, n, is, p0, p1, p2, p3, a07, a17, a27, a37);
            detail::out4_accum_step(x, l + 8 * WG, n, is, p0, p1, p2, p3, a08, a18, a28, a38);
        }

        float *o0 = gptr(out0);
        float *o1 = gptr(out1);
        const size_t n_s = static_cast<size_t>(n);
        const size_t t_s = static_cast<size_t>(t);
        const size_t ntok_s = static_cast<size_t>(ntok);
        const size_t off0 = t_s * n_s;
        const size_t off1 = (ntok_s + t_s) * n_s;
        if (l + 0 * WG < n) { const size_t i = static_cast<size_t>(l + 0 * WG); o0[off0 + i] = a00; o0[off1 + i] = a10; o1[off0 + i] = a20; o1[off1 + i] = a30; }
        if (l + 1 * WG < n) { const size_t i = static_cast<size_t>(l + 1 * WG); o0[off0 + i] = a01; o0[off1 + i] = a11; o1[off0 + i] = a21; o1[off1 + i] = a31; }
        if (l + 2 * WG < n) { const size_t i = static_cast<size_t>(l + 2 * WG); o0[off0 + i] = a02; o0[off1 + i] = a12; o1[off0 + i] = a22; o1[off1 + i] = a32; }
        if (l + 3 * WG < n) { const size_t i = static_cast<size_t>(l + 3 * WG); o0[off0 + i] = a03; o0[off1 + i] = a13; o1[off0 + i] = a23; o1[off1 + i] = a33; }
        if (l + 4 * WG < n) { const size_t i = static_cast<size_t>(l + 4 * WG); o0[off0 + i] = a04; o0[off1 + i] = a14; o1[off0 + i] = a24; o1[off1 + i] = a34; }
        if (l + 5 * WG < n) { const size_t i = static_cast<size_t>(l + 5 * WG); o0[off0 + i] = a05; o0[off1 + i] = a15; o1[off0 + i] = a25; o1[off1 + i] = a35; }
        if (l + 6 * WG < n) { const size_t i = static_cast<size_t>(l + 6 * WG); o0[off0 + i] = a06; o0[off1 + i] = a16; o1[off0 + i] = a26; o1[off1 + i] = a36; }
        if (l + 7 * WG < n) { const size_t i = static_cast<size_t>(l + 7 * WG); o0[off0 + i] = a07; o0[off1 + i] = a17; o1[off0 + i] = a27; o1[off1 + i] = a37; }
        if (l + 8 * WG < n) { const size_t i = static_cast<size_t>(l + 8 * WG); o0[off0 + i] = a08; o0[off1 + i] = a18; o1[off0 + i] = a28; o1[off1 + i] = a38; }
    }
};

// 3. Zero-private replacement for ink::ops::mix_out (M <= 16 loop_mix_out: 0 B private, 0 B spill, 4x fewer st reads, 2304x fewer softmaxes)
struct LoopMixOutAllNoPrivK {
    const float *st0, *st1, *st2, *st3, *st4, *st5, *st6, *st7, *st8, *st9, *st10, *st11;
    int ns;
    size_t ld;
    int nq;
    int nq_total;
    int q0;
    int ngq;
    const float *inv;
    const float *sc;
    float *out;
    int n;
    int ntok;
    sycl::local_accessor<float, 1> sp;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int qg = g % ngq;
        const int t = g / ngq;
        const int l = static_cast<int>(it.get_local_id(0));
        const int qbase = qg * QG_OUT;
        const int nqg = sycl::min(QG_OUT, nq - qbase);
        const float *scg = gptr(sc);

        if (l < nqg) {
            const float *scr =
                scg + (static_cast<size_t>(t) * static_cast<size_t>(nq_total) + static_cast<size_t>(q0 + qbase + l)) * MIX_MAX;
            const float scale = 1.0f / sycl::sqrt(static_cast<float>(n));
            float mx = -INFINITY;
            for (int s = 0; s < ns; ++s) mx = sycl::fmax(mx, scr[s] * scale);
            float sum = 0.0f;
            for (int s = 0; s < ns; ++s) {
                const float e = sycl::exp(scr[s] * scale - mx);
                sp[l * MIX_MAX + s] = e;
                sum += e;
            }
            const float isum = 1.0f / sum;
            for (int s = 0; s < ns; ++s) {
                sp[l * MIX_MAX + s] = sp[l * MIX_MAX + s] * isum;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float *iv = gptr(inv) + static_cast<size_t>(t) * MIX_MAX;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f, a08 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f, a18 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f, a24 = 0.0f, a25 = 0.0f, a26 = 0.0f, a27 = 0.0f, a28 = 0.0f;
        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f, a34 = 0.0f, a35 = 0.0f, a36 = 0.0f, a37 = 0.0f, a38 = 0.0f;

        const size_t t_ld = static_cast<size_t>(t) * ld;
        for (int s = 0; s < ns; ++s) {
            const float *x = detail::sel12(s, gptr(st0), gptr(st1), gptr(st2), gptr(st3),
                                           gptr(st4), gptr(st5), gptr(st6), gptr(st7),
                                           gptr(st8), gptr(st9), gptr(st10), gptr(st11)) +
                             t_ld;
            const float is = iv[s];
            const float p0 = (0 < nqg) ? sp[0 * MIX_MAX + s] : 0.0f;
            const float p1 = (1 < nqg) ? sp[1 * MIX_MAX + s] : 0.0f;
            const float p2 = (2 < nqg) ? sp[2 * MIX_MAX + s] : 0.0f;
            const float p3 = (3 < nqg) ? sp[3 * MIX_MAX + s] : 0.0f;
            detail::out4_accum_step(x, l + 0 * WG, n, is, p0, p1, p2, p3, a00, a10, a20, a30);
            detail::out4_accum_step(x, l + 1 * WG, n, is, p0, p1, p2, p3, a01, a11, a21, a31);
            detail::out4_accum_step(x, l + 2 * WG, n, is, p0, p1, p2, p3, a02, a12, a22, a32);
            detail::out4_accum_step(x, l + 3 * WG, n, is, p0, p1, p2, p3, a03, a13, a23, a33);
            detail::out4_accum_step(x, l + 4 * WG, n, is, p0, p1, p2, p3, a04, a14, a24, a34);
            detail::out4_accum_step(x, l + 5 * WG, n, is, p0, p1, p2, p3, a05, a15, a25, a35);
            detail::out4_accum_step(x, l + 6 * WG, n, is, p0, p1, p2, p3, a06, a16, a26, a36);
            detail::out4_accum_step(x, l + 7 * WG, n, is, p0, p1, p2, p3, a07, a17, a27, a37);
            detail::out4_accum_step(x, l + 8 * WG, n, is, p0, p1, p2, p3, a08, a18, a28, a38);
        }

        float *outg = gptr(out);
        const size_t ntok_s = static_cast<size_t>(ntok);
        const size_t n_s = static_cast<size_t>(n);
        const size_t t_s = static_cast<size_t>(t);
        const size_t qbase_s = static_cast<size_t>(qbase);
        detail::out_all_store_step(outg, l + 0 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a00, a10, a20, a30);
        detail::out_all_store_step(outg, l + 1 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a01, a11, a21, a31);
        detail::out_all_store_step(outg, l + 2 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a02, a12, a22, a32);
        detail::out_all_store_step(outg, l + 3 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a03, a13, a23, a33);
        detail::out_all_store_step(outg, l + 4 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a04, a14, a24, a34);
        detail::out_all_store_step(outg, l + 5 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a05, a15, a25, a35);
        detail::out_all_store_step(outg, l + 6 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a06, a16, a26, a36);
        detail::out_all_store_step(outg, l + 7 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a07, a17, a27, a37);
        detail::out_all_store_step(outg, l + 8 * WG, n, nqg, ntok_s, n_s, t_s, qbase_s, a08, a18, a28, a38);
    }
};

// ---- lazy template launchers (zero unused kernel instantiations) -----------------------------------------------

template <class = void>
inline sycl::event launch_scores(sycl::queue &q, const ScoresPlan &plan, const sycl::event *dep = nullptr) {
    detail::req_scores(plan.valid(), "launch_scores: invalid plan");
    const auto &st = plan.st();
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WG)),
                               sycl::range<1>(static_cast<size_t>(WG)));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(NSG), h);
        sycl::local_accessor<float, 1> slmq(static_cast<size_t>(QG_SCORES * NSG), h);
        h.parallel_for(nr, LoopMixScoresNoPrivK{
                               st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11],
                               plan.ns(), plan.ld(), plan.qa(), plan.nqa(), plan.qb(), plan.nq(), plan.ngq(),
                               plan.inv(), plan.sc(), plan.n(), slm, slmq});
    });
}

template <class = void>
inline sycl::event launch_out4(sycl::queue &q, const Out4Plan &plan, const sycl::event *dep = nullptr) {
    detail::req_out4(plan.valid(), "launch_out4: invalid plan");
    const auto &st = plan.st();
    const auto &qi = plan.qi();
    const sycl::nd_range<1> nr(sycl::range<1>(static_cast<size_t>(plan.ntok()) * static_cast<size_t>(WG)),
                               sycl::range<1>(static_cast<size_t>(WG)));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> sp(static_cast<size_t>(4 * MIX_MAX), h);
        h.parallel_for(nr, LoopMixOut4NoPrivK{
                               st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11],
                               plan.ns(), plan.ld(), plan.inv(), plan.sc(), plan.nq_total(),
                               qi[0], qi[1], qi[2], qi[3], plan.out0(), plan.out1(), plan.n(), plan.ntok(), sp});
    });
}

template <class = void>
inline sycl::event launch_out_all(sycl::queue &q, const OutAllPlan &plan, const sycl::event *dep = nullptr) {
    detail::req_out_all(plan.valid(), "launch_out_all: invalid plan");
    const auto &st = plan.st();
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WG)),
                               sycl::range<1>(static_cast<size_t>(WG)));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> sp(static_cast<size_t>(QG_OUT * MIX_MAX), h);
        h.parallel_for(nr, LoopMixOutAllNoPrivK{
                               st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11],
                               plan.ns(), plan.ld(), plan.nq(), plan.nq_total(), plan.q0(), plan.ngq(),
                               plan.inv(), plan.sc(), plan.out(), plan.n(), plan.ntok(), sp});
    });
}

#endif // !INK_LMNP_HOST_ONLY

} // namespace ink::lmnp
