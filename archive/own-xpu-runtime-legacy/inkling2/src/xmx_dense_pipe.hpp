#pragma once
// xmx_dense_pipe.hpp: Win #53D (XDensePipe) — Pipelined ESIMD Attention-Output (w:attn_output) &
//                     Attention-Input (w:attn_in_xe) Kernels (namespace ink::xdp).
//
// Targets 3.09 ms/step across 1x/2x/4xB70 (w:attn_output 0.935 ms @ 386 GB/s, 42% occupancy +
// w:attn_in_xe 2.156 ms @ 475 GB/s, 2.36 waves on SWA), 100% 0-ULP bit-exact with incumbent
// xdr2::XWoG2M1/M28 & xdm28::XDGroupEJFast & xd::dgroupej<1> in both FMA and -DINK_NO_FMA builds,
// pinned to grf_size<128> with 0 B private / 0 B spill:
//
//   Part 1 — w:attn_output (Q8E, rows=2304, cols in {3072, 1536, 768}, M in {1, 2, 4, 5, 8}):
//     WoArm::WO_SCALE_COAL_TAIL (0): G2 (ng_thr = (ng + 1) / 2) + 1x256 B upfront scale block_load
//                                    (8 -> 1 scale msg, constant-offset rotate) + 2-arg ex::dpas +
//                                    parallel ng_thr-thread SLM fold & hoisted tl.res + coalesced
//                                    EjTail (32+16 & 64 block_loads + 32+16 block_stores replacing
//                                    7x gather<16> and 3x scatter<16>).
//     WoArm::WO_PINGPONG_TAIL   (1): Everything in WO_SCALE_COAL_TAIL + 2-block ping-pong (cw0/cw1)
//                                    overlapping j+1 512 B block_load with pairs_from_blk + ex::dpas +
//                                    inter-group g1 prefetch at j == 6 before computing j == 7.
//     WoArm::WO_G1_COAL_TAIL    (2): G1 (ng_thr = ng -> 2x occupancy: 6.75 thr/XVE on 3072) +
//                                    1x256 B upfront scales + 2-arg ex::dpas + parallel coalesced EjTail.
//
//   Part 2 — w:attn_in_xe (Q8E, Q6C, Q6E, BFE, cols=2304 -> ng=9 on 1xB70 & TP=2/4, M in {1, 2, 4, 5, 8}):
//     InArm::IN_G1_PIPE         (0): G1 (ng_thr = ng) + 2-arg ex::dpas (frees 16 GRFs vs xdm28!) +
//                                    1x256 B upfront Q8E/Q6C scales + 2-block ping-pong (STRM_2).
//     InArm::IN_G3_BALANCED     (1): Balanced 3-group fold (ng_thr = (ng + 2) / 3 -> 9/3 = 3 thr/WG,
//                                    100% symmetric, fits all 538 SWA WGs in 1 wave, 3x fewer barriers) +
//                                    2-arg ex::dpas + 1x256 B upfront Q8E/Q6C scales + sequential
//                                    g0 -> g1 -> g2 inter-group prefetch.
//
// Host-only verification: define INK_XDP_HOST_ONLY before including to compile all Plan validators
// and host arm emulators under pure C++20 without SYCL. Zero macros are left defined at EOF.

#if defined(INK_XDP_HOST_ONLY) && !defined(INK_XDR2_HOST_ONLY)
#define INK_XDR2_HOST_ONLY
#define INK_XDP_DEFINED_XDR2_HOST_ONLY 1
#endif

#include "xmx_dense_r2.hpp"

#if defined(INK_XDP_DEFINED_XDR2_HOST_ONLY)
#undef INK_XDR2_HOST_ONLY
#undef INK_XDP_DEFINED_XDR2_HOST_ONLY
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::xdp {

#ifndef INK_XDP_HOST_ONLY
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;
#endif

// Re-export geometry & layout constants from xdr2 (single source of truth)
inline constexpr int ROWS = xdr2::ROWS;
inline constexpr int COLS_BLK = xdr2::COLS_BLK;
inline constexpr int NGM = xdr2::NGM;
inline constexpr int COLS_MAX = xdr2::COLS_MAX;
inline constexpr int JOBS_MAX = xdr2::JOBS_MAX;
inline constexpr int WO_COLS = xdr2::WO_COLS;

inline constexpr int EK_Q8 = xdr2::EK_Q8;
inline constexpr int EK_BF = xdr2::EK_BF;
inline constexpr int EK_Q6 = xdr2::EK_Q6;

inline constexpr size_t TG_Q8 = xdr2::TG_Q8;
inline constexpr size_t TG_Q6E = xdr2::TG_Q6E;
inline constexpr size_t TG_BF = xdr2::TG_BF;
inline constexpr size_t Q6C_BODY = xdr2::Q6C_BODY;
inline constexpr size_t Q6C_DB = xdr2::Q6C_DB;
inline constexpr size_t Q6C_TILE = xdr2::Q6C_TILE;
inline constexpr size_t Q6C_NIB_OFF = xdr2::Q6C_NIB_OFF;
inline constexpr size_t Q6C_CR_OFF = xdr2::Q6C_CR_OFF;
inline constexpr size_t Q6C_SC_OFF = xdr2::Q6C_SC_OFF;

using JobSpecM1 = xdr2::JobSpecM1;
using JobSpecM28 = xdr2::JobSpecM28;
using TailSpec = xdr2::TailSpec;
using EjJob = xdr2::EjG2Job;
using EjJobs = xdr2::EjG2Jobs;
using EjTail = xdr2::EjG2Tail;
using EjNone = xdr2::EjG2None;

// ---- Candidate Arm Enumerations ---------------------------------------------------------------------------------

enum class WoArm : int {
    WO_SCALE_COAL_TAIL = 0,
    WO_PINGPONG_TAIL = 1,
    WO_G1_COAL_TAIL = 2,
};
inline constexpr int NUM_WO_ARMS = 3;

constexpr bool wo_arm_ok(WoArm a) noexcept { return (int)a >= 0 && (int)a < NUM_WO_ARMS; }

inline const char *wo_arm_name(WoArm a) noexcept {
    switch (a) {
    case WoArm::WO_SCALE_COAL_TAIL: return "WO_SCALE_COAL_TAIL";
    case WoArm::WO_PINGPONG_TAIL: return "WO_PINGPONG_TAIL";
    case WoArm::WO_G1_COAL_TAIL: return "WO_G1_COAL_TAIL";
    }
    return "UNKNOWN";
}

constexpr int wo_local_size(WoArm a, int ng) noexcept {
    return (a == WoArm::WO_G1_COAL_TAIL) ? ng : ((ng + 1) / 2);
}

enum class InArm : int {
    IN_G1_PIPE = 0,
    IN_G3_BALANCED = 1,
};
inline constexpr int NUM_IN_ARMS = 2;

constexpr bool in_arm_ok(InArm a) noexcept { return (int)a >= 0 && (int)a < NUM_IN_ARMS; }

inline const char *in_arm_name(InArm a) noexcept {
    switch (a) {
    case InArm::IN_G1_PIPE: return "IN_G1_PIPE";
    case InArm::IN_G3_BALANCED: return "IN_G3_BALANCED";
    }
    return "UNKNOWN";
}

constexpr int in_local_size(InArm a, int ng) noexcept {
    return (a == InArm::IN_G3_BALANCED) ? ((ng + 2) / 3) : ng;
}

namespace detail {
[[noreturn]] inline void refuse(const char *what) { throw std::invalid_argument(std::string("xdp::Plan: ") + what); }
} // namespace detail

// ---- Host-Validated Immutable Plans (fail-closed, wrap & strengthen xdr2 validators + arm binding) --------------

class WoM1Plan {
  public:
    WoM1Plan() = delete;
    WoM1Plan(const WoM1Plan &) = default;
    WoM1Plan(WoM1Plan &&) = default;
    WoM1Plan &operator=(const WoM1Plan &) = delete;
    WoM1Plan &operator=(WoM1Plan &&) = delete;

    static WoM1Plan make(WoArm arm, int rows, int cols, const uint8_t *W, size_t w_bytes,
                         const float *x, size_t x_bytes, float *y, size_t y_bytes, const TailSpec *ts = nullptr) {
        if (!wo_arm_ok(arm)) detail::refuse("unknown WoArm");
        xdr2::WoG2M1Plan base = xdr2::WoG2M1Plan::make(rows, cols, W, w_bytes, x, x_bytes, y, y_bytes, ts);
        return WoM1Plan(arm, base);
    }

    WoArm arm() const noexcept { return arm_; }
    int rows() const noexcept { return base_.rows(); }
    int cols() const noexcept { return base_.cols(); }
    int nrb() const noexcept { return base_.nrb(); }
    int ng() const noexcept { return base_.ng(); }
    int local_size() const noexcept { return wo_local_size(arm_, ng()); }
    int num_wgs() const noexcept { return base_.num_wgs(); }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }
    bool has_tail() const noexcept { return base_.has_tail(); }
    const uint8_t *W() const noexcept { return base_.W(); }
    const float *x() const noexcept { return base_.x(); }
    float *y() const noexcept { return base_.y(); }
    const EjTail &tail() const noexcept { return base_.tail(); }
    const xdr2::WoG2M1Plan &base() const noexcept { return base_; }

  private:
    WoM1Plan(WoArm arm, const xdr2::WoG2M1Plan &base) noexcept : arm_(arm), base_(base) {}
    WoArm arm_;
    xdr2::WoG2M1Plan base_;
};
static_assert(!std::is_default_constructible_v<WoM1Plan> && !std::is_copy_assignable_v<WoM1Plan> &&
                  !std::is_move_assignable_v<WoM1Plan>,
              "xdp::WoM1Plan must be immutable");

class WoM28Plan {
  public:
    WoM28Plan() = delete;
    WoM28Plan(const WoM28Plan &) = default;
    WoM28Plan(WoM28Plan &&) = default;
    WoM28Plan &operator=(const WoM28Plan &) = delete;
    WoM28Plan &operator=(WoM28Plan &&) = delete;

    static WoM28Plan make(WoArm arm, int mr, int rows, int cols, int mst, int ldy,
                          const uint8_t *W, size_t w_bytes, const uint16_t *P, size_t p_bytes,
                          float *y, size_t y_bytes, const TailSpec *ts = nullptr) {
        if (!wo_arm_ok(arm)) detail::refuse("unknown WoArm");
        xdr2::WoG2M28Plan base =
            xdr2::WoG2M28Plan::make(mr, rows, cols, mst, ldy, W, w_bytes, P, p_bytes, y, y_bytes, ts);
        return WoM28Plan(arm, base);
    }

    WoArm arm() const noexcept { return arm_; }
    int mr() const noexcept { return base_.mr(); }
    int rows() const noexcept { return base_.rows(); }
    int cols() const noexcept { return base_.cols(); }
    int mst() const noexcept { return base_.mst(); }
    int ldy() const noexcept { return base_.ldy(); }
    int nrb() const noexcept { return base_.nrb(); }
    int ng() const noexcept { return base_.ng(); }
    int local_size() const noexcept { return wo_local_size(arm_, ng()); }
    int num_wgs() const noexcept { return base_.num_wgs(); }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }
    bool has_tail() const noexcept { return base_.has_tail(); }
    const uint8_t *W() const noexcept { return base_.W(); }
    const uint16_t *P() const noexcept { return base_.P(); }
    float *y() const noexcept { return base_.y(); }
    const EjTail &tail() const noexcept { return base_.tail(); }
    const xdr2::WoG2M28Plan &base() const noexcept { return base_; }

  private:
    WoM28Plan(WoArm arm, const xdr2::WoG2M28Plan &base) noexcept : arm_(arm), base_(base) {}
    WoArm arm_;
    xdr2::WoG2M28Plan base_;
};
static_assert(!std::is_default_constructible_v<WoM28Plan> && !std::is_copy_assignable_v<WoM28Plan> &&
                  !std::is_move_assignable_v<WoM28Plan>,
              "xdp::WoM28Plan must be immutable");

class InM1Plan {
  public:
    InM1Plan() = delete;
    InM1Plan(const InM1Plan &) = default;
    InM1Plan(InM1Plan &&) = default;
    InM1Plan &operator=(const InM1Plan &) = delete;
    InM1Plan &operator=(InM1Plan &&) = delete;

    static InM1Plan make(InArm arm, bool has_q6c, int cols, const JobSpecM1 *js, int nj) {
        if (!in_arm_ok(arm)) detail::refuse("unknown InArm");
        xdr2::EjG2M1Plan base = xdr2::EjG2M1Plan::make(has_q6c, cols, js, nj);
        const int lsz = in_local_size(arm, base.ng());
        size_t thr = 0;
        if (!xdr2::detail::mul_ok((size_t)base.num_wgs(), (size_t)lsz, thr) || thr > (size_t)INT_MAX)
            detail::refuse("InM1Plan thread grid overflow");
        return InM1Plan(arm, base);
    }

    InArm arm() const noexcept { return arm_; }
    bool has_q6c() const noexcept { return base_.has_q6c(); }
    int cols() const noexcept { return base_.cols(); }
    int ng() const noexcept { return base_.ng(); }
    int local_size() const noexcept { return in_local_size(arm_, ng()); }
    int num_wgs() const noexcept { return base_.num_wgs(); }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }
    const EjJobs &jobs() const noexcept { return base_.jobs(); }
    const xdr2::EjG2M1Plan &base() const noexcept { return base_; }

  private:
    InM1Plan(InArm arm, const xdr2::EjG2M1Plan &base) noexcept : arm_(arm), base_(base) {}
    InArm arm_;
    xdr2::EjG2M1Plan base_;
};
static_assert(!std::is_default_constructible_v<InM1Plan> && !std::is_copy_assignable_v<InM1Plan> &&
                  !std::is_move_assignable_v<InM1Plan>,
              "xdp::InM1Plan must be immutable");

class InM28Plan {
  public:
    InM28Plan() = delete;
    InM28Plan(const InM28Plan &) = default;
    InM28Plan(InM28Plan &&) = default;
    InM28Plan &operator=(const InM28Plan &) = delete;
    InM28Plan &operator=(InM28Plan &&) = delete;

    static InM28Plan make(InArm arm, int mr, bool has_q6c, int cols, int mst, const JobSpecM28 *js, int nj) {
        if (!in_arm_ok(arm)) detail::refuse("unknown InArm");
        xdr2::EjG2M28Plan base = xdr2::EjG2M28Plan::make(mr, has_q6c, cols, mst, js, nj);
        const int lsz = in_local_size(arm, base.ng());
        size_t thr = 0;
        if (!xdr2::detail::mul_ok((size_t)base.num_wgs(), (size_t)lsz, thr) || thr > (size_t)INT_MAX)
            detail::refuse("InM28Plan thread grid overflow");
        return InM28Plan(arm, base);
    }

    InArm arm() const noexcept { return arm_; }
    int mr() const noexcept { return base_.mr(); }
    bool has_q6c() const noexcept { return base_.has_q6c(); }
    int cols() const noexcept { return base_.cols(); }
    int mst() const noexcept { return base_.mst(); }
    int ng() const noexcept { return base_.ng(); }
    int cm() const noexcept { return base_.cm(); }
    int local_size() const noexcept { return in_local_size(arm_, ng()); }
    int num_wgs() const noexcept { return base_.num_wgs(); }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }
    const EjJobs &jobs() const noexcept { return base_.jobs(); }
    const xdr2::EjG2M28Plan &base() const noexcept { return base_; }

  private:
    InM28Plan(InArm arm, const xdr2::EjG2M28Plan &base) noexcept : arm_(arm), base_(base) {}
    InArm arm_;
    xdr2::EjG2M28Plan base_;
};
static_assert(!std::is_default_constructible_v<InM28Plan> && !std::is_copy_assignable_v<InM28Plan> &&
                  !std::is_move_assignable_v<InM28Plan>,
              "xdp::InM28Plan must be immutable");

// ---- Pure-Host Arm Emulators (exact mirror of device schedules for Tier-0 ASan/UBSan verification) --------------

namespace host_ref {

inline void deinterleave_tail_state(const float *si_blk, const float *cv_blk,
                                    float s0[16], float s1[16], float s2[16],
                                    float w0[16], float w1[16], float w2[16], float w3[16]) noexcept {
    // Mirrors coalesced 32+16 block_load + select<16, 3> and 64 block_load + select<16, 4>
    float st_raw[48];
    std::memcpy(st_raw, si_blk, 32u * sizeof(float));
    std::memcpy(st_raw + 32, si_blk + 32, 16u * sizeof(float));
    float cv_raw[64];
    std::memcpy(cv_raw, cv_blk, 64u * sizeof(float));
    for (int n = 0; n < 16; ++n) {
        s0[n] = st_raw[3 * n + 0];
        s1[n] = st_raw[3 * n + 1];
        s2[n] = st_raw[3 * n + 2];
        w0[n] = cv_raw[4 * n + 0];
        w1[n] = cv_raw[4 * n + 1];
        w2[n] = cv_raw[4 * n + 2];
        w3[n] = cv_raw[4 * n + 3];
    }
}

inline void store_interleaved_state(float *sv_blk, const float a1[16], const float a2[16], const float x3[16]) noexcept {
    // Mirrors in-register select<16, 3> interleave + 32+16 coalesced block_store
    float st_out[48];
    for (int n = 0; n < 16; ++n) {
        st_out[3 * n + 0] = a1[n];
        st_out[3 * n + 1] = a2[n];
        st_out[3 * n + 2] = x3[n];
    }
    std::memcpy(sv_blk, st_out, 32u * sizeof(float));
    std::memcpy(sv_blk + 32, st_out + 32, 16u * sizeof(float));
}

// Host emulator of XWoPipeM1 (exact upfront 256B scale rotate, ping-pong / G1 / G2 thread mapping, coalesced tail).
inline void run_wo_m1_host(const WoM1Plan &plan) {
    const int ng = plan.ng();
    const int nrb = plan.nrb();
    const int lsz = plan.local_size();
    const bool is_g1 = (plan.arm() == WoArm::WO_G1_COAL_TAIL);
    const bool is_pp = (plan.arm() == WoArm::WO_PINGPONG_TAIL);
    const uint8_t *W = plan.W();
    const float *x = plan.x();
    float *y = plan.y();
    const bool ht = plan.has_tail();
    const EjTail &tl = plan.tail();

    auto run_q8_grp = [&](const uint8_t *wp, const float *xp, float out[16]) {
        uint16_t s_all[128];
        std::memcpy(s_all, wp + 4096, 128u * sizeof(uint16_t));
        for (int n = 0; n < 16; ++n) out[n] = 0.0f;
        auto do_blk = [&](int j, const uint16_t s16[16]) {
            float c[16] = {};
            for (int s = 0; s < 2; ++s) {
                uint16_t a0[16], a1[16], a2[16];
                for (int k = 0; k < 16; ++k) xdr2::host_ref::split3_f32(xp[32 * j + 16 * s + k], a0[k], a1[k], a2[k]);
                float w_mat[16][16];
                for (int n = 0; n < 16; ++n)
                    for (int k = 0; k < 16; ++k)
                        w_mat[n][k] = static_cast<float>(static_cast<int8_t>(wp[512 * j + 256 * s + 64 * (k / 4) + 4 * n + (k % 4)]));
                float f0[16], f1[16], f2[16];
                for (int k = 0; k < 16; ++k) {
                    f0[k] = xdr2::host_ref::bf16_to_f32(a0[k]);
                    f1[k] = xdr2::host_ref::bf16_to_f32(a1[k]);
                    f2[k] = xdr2::host_ref::bf16_to_f32(a2[k]);
                }
                for (int n = 0; n < 16; ++n) {
                    float acc = xdr2::host_ref::dpas16_step((s == 0) ? 0.0f : c[n], w_mat[n], f0);
                    acc = xdr2::host_ref::dpas16_step(acc, w_mat[n], f1);
                    acc = xdr2::host_ref::dpas16_step(acc, w_mat[n], f2);
                    c[n] = acc;
                }
            }
            for (int n = 0; n < 16; ++n) {
                const float dj = xdr2::host_ref::fp16_to_f32_exact(s16[n]);
                out[n] = std::fmaf(dj, c[n], out[n]);
            }
        };
        if (is_pp) {
            for (int j = 0; j < 8; j += 2) {
                do_blk(j, s_all);
                do_blk(j + 1, s_all + 16);
                if (j < 6) std::memmove(s_all, s_all + 32, 96u * sizeof(uint16_t));
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                do_blk(j, s_all);
                if (j < 7) std::memmove(s_all, s_all + 16, 112u * sizeof(uint16_t));
            }
        }
    };

    for (int r16 = 0; r16 < nrb; ++r16) {
        float slm[NGM][16] = {};
        for (int ti = 0; ti < lsz; ++ti) {
            if (is_g1) {
                run_q8_grp(W + ((size_t)r16 * (size_t)ng + (size_t)ti) * TG_Q8, x + (size_t)ti * 256u, slm[ti]);
            } else {
                const int g0 = 2 * ti, g1 = g0 + 1;
                run_q8_grp(W + ((size_t)r16 * (size_t)ng + (size_t)g0) * TG_Q8, x + (size_t)g0 * 256u, slm[g0]);
                if (g1 < ng)
                    run_q8_grp(W + ((size_t)r16 * (size_t)ng + (size_t)g1) * TG_Q8, x + (size_t)g1 * 256u, slm[g1]);
            }
        }
        float tot[16];
        for (int n = 0; n < 16; ++n) {
            float partials[NGM];
            for (int q = 0; q < ng; ++q) partials[q] = slm[q][n];
            tot[n] = xdr2::host_ref::fold_ascending(partials, ng);
        }
        if (!ht) {
            std::memcpy(y + (size_t)r16 * 16u, tot, 16u * sizeof(float));
        } else {
            float s0[16], s1[16], s2[16], w0[16], w1[16], w2[16], w3[16];
            deinterleave_tail_state(tl.si + (size_t)r16 * 48u, tl.cv + (size_t)r16 * 64u, s0, s1, s2, w0, w1, w2, w3);
            float rv[16] = {};
            if (tl.res) std::memcpy(rv, tl.res + (size_t)r16 * 16u, 16u * sizeof(float));
            for (int n = 0; n < 16; ++n) {
                float s = xdr2::host_ref::tail_mac(0.0f, s0[n], w0[n]);
                s = xdr2::host_ref::tail_mac(s, s1[n], w1[n]);
                s = xdr2::host_ref::tail_mac(s, s2[n], w2[n]);
                s = xdr2::host_ref::tail_mac(s, tot[n], w3[n]);
                const float o = (tot[n] + s) * tl.sc;
                y[(size_t)r16 * 16u + (size_t)n] = o;
                if (tl.res) tl.fo[(size_t)r16 * 16u + (size_t)n] = rv[n] + o;
            }
            store_interleaved_state(tl.so + (size_t)r16 * 48u, s1, s2, tot);
        }
    }
}

// Host emulator of XWoPipeM28 (exact upfront 256B scale rotate, parallel fold + hoisted tl.res, coalesced EjTail).
inline void run_wo_m28_host(const WoM28Plan &plan) {
    const int mr = plan.mr(), ng = plan.ng(), nrb = plan.nrb(), mst = plan.mst(), ldy = plan.ldy();
    const int lsz = plan.local_size();
    const bool is_g1 = (plan.arm() == WoArm::WO_G1_COAL_TAIL);
    const bool is_pp = (plan.arm() == WoArm::WO_PINGPONG_TAIL);
    const size_t ps = (size_t)ng * (size_t)COLS_BLK * (size_t)mr;
    const uint8_t *W = plan.W();
    const uint16_t *P = plan.P();
    float *y = plan.y();
    const bool ht = plan.has_tail();
    const EjTail &tl = plan.tail();

    auto run_q8_grp = [&](const uint8_t *wp, const uint16_t *pg, float out[8 * 16]) {
        uint16_t s_all[128];
        std::memcpy(s_all, wp + 4096, 128u * sizeof(uint16_t));
        for (int i = 0; i < mr * 16; ++i) out[i] = 0.0f;
        auto do_blk = [&](int j, const uint16_t s16[16]) {
            float c[8][16] = {};
            for (int s = 0; s < 2; ++s) {
                float w_mat[16][16];
                for (int n = 0; n < 16; ++n)
                    for (int k = 0; k < 16; ++k)
                        w_mat[n][k] = static_cast<float>(static_cast<int8_t>(wp[512 * j + 256 * s + 64 * (k / 4) + 4 * n + (k % 4)]));
                const size_t step_off = ((size_t)j * 2u + (size_t)s) * (size_t)mr * 16u;
                for (int p = 0; p < 3; ++p) {
                    const uint16_t *pa = pg + (size_t)p * ps + step_off;
                    for (int t = 0; t < mr; ++t) {
                        float a16[16];
                        for (int k = 0; k < 16; ++k) a16[k] = xdr2::host_ref::bf16_to_f32(pa[(size_t)t * 16u + (size_t)k]);
                        for (int n = 0; n < 16; ++n) {
                            c[t][n] = xdr2::host_ref::dpas16_step((s == 0 && p == 0) ? 0.0f : c[t][n], w_mat[n], a16);
                        }
                    }
                }
            }
            for (int n = 0; n < 16; ++n) {
                const float dj = xdr2::host_ref::fp16_to_f32_exact(s16[n]);
                for (int t = 0; t < mr; ++t) out[t * 16 + n] = std::fmaf(dj, c[t][n], out[t * 16 + n]);
            }
        };
        if (is_pp) {
            for (int j = 0; j < 8; j += 2) {
                do_blk(j, s_all);
                do_blk(j + 1, s_all + 16);
                if (j < 6) std::memmove(s_all, s_all + 32, 96u * sizeof(uint16_t));
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                do_blk(j, s_all);
                if (j < 7) std::memmove(s_all, s_all + 16, 112u * sizeof(uint16_t));
            }
        }
    };

    for (int r16 = 0; r16 < nrb; ++r16) {
        float slm[NGM][8 * 16] = {};
        for (int ti = 0; ti < lsz; ++ti) {
            auto run_g = [&](int gi) {
                const uint16_t *pg = P + (size_t)gi * 16u * (size_t)mr * 16u;
                run_q8_grp(W + ((size_t)r16 * (size_t)ng + (size_t)gi) * TG_Q8, pg, slm[gi]);
            };
            if (is_g1) {
                run_g(ti);
            } else {
                const int g0 = 2 * ti, g1 = g0 + 1;
                run_g(g0);
                if (g1 < ng) run_g(g1);
            }
        }
        // Parallel fold across all lsz threads (mirrors device SLM_FOLD + SLM_RES staging)
        float folded[8][16] = {};
        float res_buf[8][16] = {};
        for (int ti = 0; ti < lsz; ++ti) {
            for (int t = ti; t < mst; t += lsz) {
                for (int n = 0; n < 16; ++n) {
                    float partials[NGM];
                    for (int q = 0; q < ng; ++q) partials[q] = slm[q][t * 16 + n];
                    folded[t][n] = xdr2::host_ref::fold_ascending(partials, ng);
                }
                if (ht && tl.res) {
                    std::memcpy(res_buf[t], tl.res + (size_t)t * (size_t)ldy + (size_t)r16 * 16u, 16u * sizeof(float));
                }
            }
        }
        if (!ht) {
            for (int t = 0; t < mst; ++t) {
                std::memcpy(y + (size_t)t * (size_t)ldy + (size_t)r16 * 16u, folded[t], 16u * sizeof(float));
            }
        } else {
            float a0[16], a1[16], a2[16], w0[16], w1[16], w2[16], w3[16];
            deinterleave_tail_state(tl.si + (size_t)r16 * 48u, tl.cv + (size_t)r16 * 64u, a0, a1, a2, w0, w1, w2, w3);
            for (int t = 0; t < mst; ++t) {
                const float *x3 = folded[t];
                for (int n = 0; n < 16; ++n) {
                    float s = xdr2::host_ref::tail_mac(0.0f, a0[n], w0[n]);
                    s = xdr2::host_ref::tail_mac(s, a1[n], w1[n]);
                    s = xdr2::host_ref::tail_mac(s, a2[n], w2[n]);
                    s = xdr2::host_ref::tail_mac(s, x3[n], w3[n]);
                    const float o = (x3[n] + s) * tl.sc;
                    y[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] = o;
                    if (tl.res) tl.fo[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] = res_buf[t][n] + o;
                }
                float *sv = (t == mst - 1) ? tl.so : (tl.stok ? tl.stok + (size_t)t * tl.sst : nullptr);
                if (sv) store_interleaved_state(sv + (size_t)r16 * 48u, a1, a2, x3);
                std::memcpy(a0, a1, sizeof(a0));
                std::memcpy(a1, a2, sizeof(a1));
                std::memcpy(a2, x3, sizeof(a2));
            }
        }
    }
}

// Host emulator of XInPipeM1 (IN_G1_PIPE vs IN_G3_BALANCED, Q8E / Q6C / Q6E / BFE).
inline void run_in_m1_host(const InM1Plan &plan) {
    const EjJobs &jb = plan.jobs();
    const int ng = plan.ng();
    const int lsz = plan.local_size();
    const bool has_q6c = plan.has_q6c();
    const bool is_g3 = (plan.arm() == InArm::IN_G3_BALANCED);

    for (int w = 0; w < jb.nrb; ++w) {
        int jn = 0;
        for (int k = 1; k < jb.nj; ++k)
            if (w >= jb.j[k].rb0) jn = k;
        const EjJob &J = jb.j[jn];
        const int rv = (J.lk >> 14) & 0x3fff;
        const int kj = (J.lk >> 28) & 3;
        const int r16 = w - J.rb0;
        const float *x = static_cast<const float *>(J.in);

        float slm[NGM][16] = {};
        auto run_grp = [&](int gi) {
            xdr2::host_ref::group_m1_host(kj, has_q6c, J.W, rv, ng, r16, gi, x + (size_t)gi * 256u, slm[gi]);
        };
        for (int ti = 0; ti < lsz; ++ti) {
            if (is_g3) {
                const int g_end = std::min(3 * ti + 3, ng);
                for (int gi = 3 * ti; gi < g_end; ++gi) run_grp(gi);
            } else {
                run_grp(ti);
            }
        }
        const int valid = (rv - r16 * 16 < 16) ? 8 : 16;
        for (int n = 0; n < valid; ++n) {
            float partials[NGM];
            for (int q = 0; q < ng; ++q) partials[q] = slm[q][n];
            J.y[(size_t)r16 * 16u + (size_t)n] = xdr2::host_ref::fold_ascending(partials, ng);
        }
    }
}

// Host emulator of XInPipeM28 (IN_G1_PIPE vs IN_G3_BALANCED, Q8E / Q6C / Q6E / BFE).
inline void run_in_m28_host(const InM28Plan &plan) {
    const EjJobs &jb = plan.jobs();
    const int mr = plan.mr(), ng = plan.ng(), mst = plan.mst(), cols = plan.cols();
    const int lsz = plan.local_size();
    const bool has_q6c = plan.has_q6c();
    const bool is_g3 = (plan.arm() == InArm::IN_G3_BALANCED);
    const size_t ps = (size_t)cols * (size_t)mr;

    for (int w = 0; w < jb.nrb; ++w) {
        int jn = 0;
        for (int k = 1; k < jb.nj; ++k)
            if (w >= jb.j[k].rb0) jn = k;
        const EjJob &J = jb.j[jn];
        const int ldy = J.lk & 0x3fff;
        const int rv = (J.lk >> 14) & 0x3fff;
        const int kj = (J.lk >> 28) & 3;
        const int r16 = w - J.rb0;
        const uint16_t *P = static_cast<const uint16_t *>(J.in);

        float slm[NGM][8 * 16] = {};
        auto run_grp = [&](int gi) {
            const uint16_t *pg = P + (size_t)gi * 16u * (size_t)mr * 16u;
            const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
            if (kj == EK_BF) xdr2::host_ref::group_bf_m28_host(J.W + u * TG_BF, pg, ps, mr, slm[gi]);
            else if (kj == EK_Q6) {
                if (has_q6c) {
                    const uint8_t *dp = J.W + (size_t)(rv >> 4) * (size_t)ng * Q6C_BODY + u * Q6C_DB;
                    xdr2::host_ref::group_q6c_m28_host(J.W + u * Q6C_BODY, dp, pg, ps, mr, slm[gi]);
                } else {
                    xdr2::host_ref::group_q6e_m28_host(J.W + u * TG_Q6E, pg, ps, mr, slm[gi]);
                }
            } else {
                xdr2::host_ref::group_q8_m28_host(J.W + u * TG_Q8, pg, ps, mr, slm[gi]);
            }
        };
        for (int ti = 0; ti < lsz; ++ti) {
            if (is_g3) {
                const int g_end = std::min(3 * ti + 3, ng);
                for (int gi = 3 * ti; gi < g_end; ++gi) run_grp(gi);
            } else {
                run_grp(ti);
            }
        }
        const int valid = (rv - r16 * 16 < 16) ? 8 : 16;
        for (int ti = 0; ti < lsz; ++ti) {
            for (int t = ti; t < mst; t += lsz) {
                for (int n = 0; n < valid; ++n) {
                    float partials[NGM];
                    for (int q = 0; q < ng; ++q) partials[q] = slm[q][t * 16 + n];
                    J.y[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] =
                        xdr2::host_ref::fold_ascending(partials, ng);
                }
            }
        }
    }
}

} // namespace host_ref

// ---- Device ESIMD Kernels (grf_size<128>, 0 B private, 0 B spill, 0-ULP bit-exact) ------------------------------

#ifndef INK_XDP_HOST_ONLY

namespace kdetail {

// ---- Coalesced EjTail Helpers (replaces 7x gather<16> & 3x scatter<16> with 32+16 & 64 block_load/store) --------

SYCL_ESIMD_FUNCTION inline void load_tail_state_coal(const EjTail &tl, int r16,
                                                     es::simd<float, 16> &s0, es::simd<float, 16> &s1,
                                                     es::simd<float, 16> &s2, es::simd<float, 16> &w0,
                                                     es::simd<float, 16> &w1, es::simd<float, 16> &w2,
                                                     es::simd<float, 16> &w3) {
    // Explicit 4-byte alignment matches TailSpec contract (aligned(si/cv, 4)); oneAPI defaults block_load to 16 B
    constexpr auto al4 = es::properties{es::alignment<4>};
    const float *sp = tl.si + (size_t)r16 * 48u;
    const float *tp = tl.cv + (size_t)r16 * 64u;
    es::simd<float, 48> st_raw;
    st_raw.template select<32, 1>(0) = es::block_load<float, 32>(sp, al4);
    st_raw.template select<16, 1>(32) = es::block_load<float, 16>(sp + 32, al4);
    es::simd<float, 64> cv_raw = es::block_load<float, 64>(tp, al4);
    s0 = st_raw.template select<16, 3>(0);
    s1 = st_raw.template select<16, 3>(1);
    s2 = st_raw.template select<16, 3>(2);
    w0 = cv_raw.template select<16, 4>(0);
    w1 = cv_raw.template select<16, 4>(1);
    w2 = cv_raw.template select<16, 4>(2);
    w3 = cv_raw.template select<16, 4>(3);
}

SYCL_ESIMD_FUNCTION inline void store_tail_state_coal(float *sv,
                                                      const es::simd<float, 16> &a1,
                                                      const es::simd<float, 16> &a2,
                                                      const es::simd<float, 16> &x3) {
    // Explicit 4-byte alignment matches TailSpec contract (4-byte-aligned so/stok and odd sst)
    constexpr auto al4 = es::properties{es::alignment<4>};
    es::simd<float, 48> st_out;
    st_out.template select<16, 3>(0) = a1;
    st_out.template select<16, 3>(1) = a2;
    st_out.template select<16, 3>(2) = x3;
    es::block_store<float, 32>(sv, st_out.template select<32, 1>(0), al4);
    es::block_store<float, 16>(sv + 32, st_out.template select<16, 1>(32), al4);
}

SYCL_ESIMD_FUNCTION inline void exec_tail_m1_coal(const EjTail &tl, int r16, int ng,
                                                  const es::simd<float, 16> &s0, const es::simd<float, 16> &s1,
                                                  const es::simd<float, 16> &s2, const es::simd<float, 16> &w0,
                                                  const es::simd<float, 16> &w1, const es::simd<float, 16> &w2,
                                                  const es::simd<float, 16> &w3, const es::simd<float, 16> &rv,
                                                  float *y) {
    const uint32_t zmask = (uint32_t)(tl.sc < -1e30f);
    const es::simd<float, 16> tot = xdr2::kdetail::fold_row_transposed(ng, 0);
    es::simd<float, 16> s = xdr2::kdetail::mac16_tail(es::simd<float, 16>(0.0f), s0, w0, zmask);
    s = xdr2::kdetail::mac16_tail(s, s1, w1, zmask);
    s = xdr2::kdetail::mac16_tail(s, s2, w2, zmask);
    s = xdr2::kdetail::mac16_tail(s, tot, w3, zmask);
    es::simd<float, 16> o = (tot + s) * tl.sc;
    es::block_store<float, 16>(y + (size_t)r16 * 16u, o);
    if (tl.res) {
        es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
        const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
        es::block_store<float, 16>(tl.fo + (size_t)r16 * 16u, rv + o_rnd);
    }
    store_tail_state_coal(tl.so + (size_t)r16 * 48u, s1, s2, tot);
}

// Parallel ng_thr-thread SLM fold + hoisted tl.res stage + coalesced EjTail (total SLM = (NGM + 2)*MR*64 <= 7,168 B).
template <int MR>
SYCL_ESIMD_FUNCTION inline void run_tail_m28_par_coal(const EjTail &tl, int ti, int ng_thr, int ng, int r16,
                                                      int mst, int ldy, float *y) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr uint32_t SLM_FOLD_OFF = (uint32_t)(NGM * MR * 16 * 4);
    constexpr uint32_t SLM_RES_OFF = SLM_FOLD_OFF + (uint32_t)(MR * 16 * 4);

    // Overlap ti==0 coalesced state/conv loads with other threads finishing their K-groups before Barrier #1
    es::simd<float, 16> a0, a1, a2, w0, w1, w2, w3;
    if (ti == 0) load_tail_state_coal(tl, r16, a0, a1, a2, w0, w1, w2, w3);
    es::barrier();

    // Parallel SLM fold + parallel tl.res loads across ALL ng_thr threads!
    for (int t = ti; t < mst; t += ng_thr) {
        const es::simd<float, 16> x3 = xdr2::kdetail::fold_row_transposed(ng, t);
        es::slm_block_store<float, 16>(SLM_FOLD_OFF + (uint32_t)(t * 64), x3);
        if (tl.res) {
            const es::simd<float, 16> rv16 = es::block_load<float, 16>(tl.res + (size_t)t * (size_t)ldy + (size_t)r16 * 16u, al);
            es::slm_block_store<float, 16>(SLM_RES_OFF + (uint32_t)(t * 64), rv16);
        }
    }
    es::barrier();
    if (ti != 0) return;

    const uint32_t zmask = (uint32_t)(tl.sc < -1e30f);
#pragma unroll 1
    for (int t = 0; t < mst; ++t) {
        const es::simd<float, 16> x3 = es::slm_block_load<float, 16>(SLM_FOLD_OFF + (uint32_t)(t * 64));
        es::simd<float, 16> s = xdr2::kdetail::mac16_tail(es::simd<float, 16>(0.0f), a0, w0, zmask);
        s = xdr2::kdetail::mac16_tail(s, a1, w1, zmask);
        s = xdr2::kdetail::mac16_tail(s, a2, w2, zmask);
        s = xdr2::kdetail::mac16_tail(s, x3, w3, zmask);
        es::simd<float, 16> o = (x3 + s) * tl.sc;
        es::block_store<float, 16>(y + (size_t)t * (size_t)ldy + (size_t)r16 * 16u, o);
        if (tl.res) {
            es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
            const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
            const es::simd<float, 16> rv16 = es::slm_block_load<float, 16>(SLM_RES_OFF + (uint32_t)(t * 64));
            es::block_store<float, 16>(tl.fo + (size_t)t * (size_t)ldy + (size_t)r16 * 16u, rv16 + o_rnd);
        }
        float *sv = (t == mst - 1) ? tl.so : (tl.stok ? tl.stok + (size_t)t * tl.sst : nullptr);
        if (sv) store_tail_state_coal(sv + (size_t)r16 * 48u, a1, a2, x3);
        a0 = a1;
        a1 = a2;
        a2 = x3;
    }
}

// ---- Inter-Group Prefetch Helpers (L1+L2 hint at j==7 of previous group) ----------------------------------------

SYCL_ESIMD_FUNCTION inline void prefetch_next_q8_grp(const uint8_t *next_wp) {
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                                       es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp), pf);
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp + 256), pf);
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp + 4096), pf);
}

SYCL_ESIMD_FUNCTION inline void prefetch_next_q6c_grp(const uint8_t *next_wp) {
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                                       es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp + Q6C_NIB_OFF), pf);
    es::prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(next_wp + Q6C_CR_OFF), pf);
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp + Q6C_SC_OFF), pf);
}

SYCL_ESIMD_FUNCTION inline void prefetch_next_q6e_grp(const uint8_t *next_wp) {
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                                       es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp), pf);
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp + 256), pf);
    es::prefetch<float, 32>(reinterpret_cast<const float *>(next_wp + 4096), pf);
}

SYCL_ESIMD_FUNCTION inline void prefetch_next_bf_grp(const uint8_t *next_wp) {
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                                       es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp), pf);
    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(next_wp + 256), pf);
}

// ---- M=1 Group Compute: 1x256 B Upfront Scales + Optional 2-Block Ping-Pong (0 B private, 0 B spill) -----------

// Q8E M=1: 1x256 B upfront scales + constant-offset shift (1-block streaming or 2-block ping-pong + next_wp prefetch)
template <bool PINGPONG>
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_q8_m1_pipe(const uint8_t *wp, const float *xp,
                                                                const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<uint16_t, 128> s_all = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp + 4096), al);
    es::simd<float, 16> g = 0.0f;

    auto compute_blk = [&](es::simd<uint32_t, 128> &cw, es::simd<uint16_t, 16> s16, int j) SYCL_ESIMD_FUNCTION {
        es::simd<float, 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 16> a0, a1, a2;
            xdr2::kdetail::split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = xdr2::kdetail::pairs_from_blk<S>(cw);
            xdr2::kdetail::dpas3_step<1, S == 0>(c, B, pa);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
        g = esx::fma(dj, c, g);
    };

    if constexpr (PINGPONG) {
        es::simd<uint32_t, 128> cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 128> cw1 =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), al);
            compute_blk(cw0, s_all.template select<16, 1>(0), j);
            if (j < 6) {
                cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 2)), al);
            } else if (next_wp) {
                prefetch_next_q8_grp(next_wp);
            }
            compute_blk(cw1, s_all.template select<16, 1>(16), j + 1);
            s_all.template select<96, 1>(0) = s_all.template select<96, 1>(32);
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 128> cw_j =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            if (j == 7 && next_wp) prefetch_next_q8_grp(next_wp);
            compute_blk(cw_j, s_all.template select<16, 1>(0), j);
            s_all.template select<112, 1>(0) = s_all.template select<112, 1>(16);
        }
    }
    return g;
}

// Q6C M=1: 1x256 B upfront int8 scales (sw_all) + constant-offset shift + optional ping-pong
template <bool PINGPONG>
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_q6c_m1_pipe(const uint8_t *wp, const uint8_t *dp,
                                                                 const float *xp, const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    const es::simd<float, 16> df = q6c::Dec::base<q6c::CVT_INT>(dp);
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<uint32_t, 64> sw_all =
        es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_SC_OFF), al);
    es::simd<float, 16> g = 0.0f;

    auto compute_blk = [&](es::simd<uint32_t, 64> &nw, es::simd<uint32_t, 32> &cr,
                           es::simd<uint32_t, 8> sw, int j) SYCL_ESIMD_FUNCTION {
        auto sb = sw.template bit_cast_view<int8_t>();
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 16> a0, a1, a2;
            xdr2::kdetail::split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = xdr2::kdetail::pairs_from_q6c_blk<S>(nw, cr);
            es::simd<float, 16> c;
            xdr2::kdetail::dpas3_step<1, true>(c, B, pa);
            const es::simd<float, 16> scf = sb.template select<16, 1>(16 * S);
            const es::simd<float, 16> ds = df * scf;
            g = esx::fma(ds, c, g);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    };

    if constexpr (PINGPONG) {
        es::simd<uint32_t, 64> nw0 =
            es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF), al);
        es::simd<uint32_t, 32> cr0 =
            es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 64> nw1 =
                es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * (j + 1)), al);
            es::simd<uint32_t, 32> cr1 =
                es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * (j + 1)), al);
            compute_blk(nw0, cr0, sw_all.template select<8, 1>(0), j);
            if (j < 6) {
                nw0 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * (j + 2)), al);
                cr0 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * (j + 2)), al);
            } else if (next_wp) {
                prefetch_next_q6c_grp(next_wp);
            }
            compute_blk(nw1, cr1, sw_all.template select<8, 1>(8), j + 1);
            sw_all.template select<48, 1>(0) = sw_all.template select<48, 1>(16);
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 64> nw_j =
                es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * j), al);
            es::simd<uint32_t, 32> cr_j =
                es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * j), al);
            if (j == 7 && next_wp) prefetch_next_q6c_grp(next_wp);
            compute_blk(nw_j, cr_j, sw_all.template select<8, 1>(0), j);
            sw_all.template select<56, 1>(0) = sw_all.template select<56, 1>(8);
        }
    }
    return g;
}

// Q6E M=1: optional 2-block ping-pong + next_wp prefetch
template <bool PINGPONG>
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_q6e_m1_pipe(const uint8_t *wp, const float *xp,
                                                                 const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<float, 16> g = 0.0f;

    auto compute_blk = [&](es::simd<uint32_t, 128> &cw, es::simd<float, 32> &s6, int j) SYCL_ESIMD_FUNCTION {
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 16> a0, a1, a2;
            xdr2::kdetail::split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = xdr2::kdetail::pairs_from_blk<S>(cw);
            es::simd<float, 16> c;
            xdr2::kdetail::dpas3_step<1, true>(c, B, pa);
            const es::simd<float, 16> ds = s6.template select<16, 1>(16 * S);
            g = esx::fma(ds, c, g);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    };

    if constexpr (PINGPONG) {
        es::simd<uint32_t, 128> cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 128> cw1 =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), al);
            es::simd<float, 32> s6_0 = es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
            compute_blk(cw0, s6_0, j);
            if (j < 6) {
                cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 2)), al);
            } else if (next_wp) {
                prefetch_next_q6e_grp(next_wp);
            }
            es::simd<float, 32> s6_1 =
                es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * (j + 1)), al);
            compute_blk(cw1, s6_1, j + 1);
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 128> cw_j =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            es::simd<float, 32> s6_j = es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
            if (j == 7 && next_wp) prefetch_next_q6e_grp(next_wp);
            compute_blk(cw_j, s6_j, j);
        }
    }
    return g;
}

// BFE M=1: streaming 512 B/step + optional next_wp prefetch
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_bf_m1_pipe(const uint8_t *wp, const float *xp,
                                                                const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<float, 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        if (j == 7 && next_wp) prefetch_next_bf_grp(next_wp);
        es::simd<float, 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 128> b_s =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j + 512 * S), al);
            es::simd<uint32_t, 16> a0, a1, a2;
            xdr2::kdetail::split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B =
                b_s.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
            xdr2::kdetail::dpas3_step<1, S == 0>(c, B, pa);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        g = esx::fma(es::simd<float, 16>(1.0f), c, g);
    }
    return g;
}

// ---- M=2..8 Group Compute: 2-arg DPAS (-16 GRFs) + 1x256 B Upfront Scales + Optional Ping-Pong -----------------

template <int MR, bool PINGPONG>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_q8_m28_pipe(const uint8_t *wp, const uint16_t *pg,
                                                                      size_t ps, const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<uint16_t, 128> s_all = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp + 4096), al);
    es::simd<float, MR * 16> g = 0.0f;

    auto compute_blk = [&](es::simd<uint32_t, 128> &cw, es::simd<uint16_t, 16> s16, int j) SYCL_ESIMD_FUNCTION {
        es::simd<float, MR * 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + (size_t)p * ps + ((size_t)j * 2u + (size_t)S) * (size_t)MR * 16u, al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = xdr2::kdetail::pairs_from_blk<S>(cw);
            xdr2::kdetail::dpas3_step<MR, S == 0>(c, B, pa_s);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
        for (int t = 0; t < MR; ++t)
            g.template select<16, 1>(16 * t) = esx::fma(dj, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                        es::simd<float, 16>(g.template select<16, 1>(16 * t)));
    };

    if constexpr (PINGPONG) {
        es::simd<uint32_t, 128> cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 128> cw1 =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), al);
            compute_blk(cw0, s_all.template select<16, 1>(0), j);
            if (j < 6) {
                cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 2)), al);
            } else if (next_wp) {
                prefetch_next_q8_grp(next_wp);
            }
            compute_blk(cw1, s_all.template select<16, 1>(16), j + 1);
            s_all.template select<96, 1>(0) = s_all.template select<96, 1>(32);
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 128> cw_j =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            if (j == 7 && next_wp) prefetch_next_q8_grp(next_wp);
            compute_blk(cw_j, s_all.template select<16, 1>(0), j);
            s_all.template select<112, 1>(0) = s_all.template select<112, 1>(16);
        }
    }
    return g;
}

template <int MR, bool PINGPONG>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_q6c_m28_pipe(const uint8_t *wp, const uint8_t *dp,
                                                                       const uint16_t *pg, size_t ps,
                                                                       const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    const es::simd<float, 16> df = q6c::Dec::base<q6c::CVT_INT>(dp);
    es::simd<uint32_t, 64> sw_all =
        es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_SC_OFF), al);
    es::simd<float, MR * 16> g = 0.0f;

    auto compute_blk = [&](es::simd<uint32_t, 64> &nw, es::simd<uint32_t, 32> &cr,
                           es::simd<uint32_t, 8> sw, int j) SYCL_ESIMD_FUNCTION {
        auto sb = sw.template bit_cast_view<int8_t>();
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + (size_t)p * ps + ((size_t)j * 2u + (size_t)S) * (size_t)MR * 16u, al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = xdr2::kdetail::pairs_from_q6c_blk<S>(nw, cr);
            es::simd<float, MR * 16> c;
            xdr2::kdetail::dpas3_step<MR, true>(c, B, pa_s);
            const es::simd<float, 16> scf = sb.template select<16, 1>(16 * S);
            const es::simd<float, 16> ds = df * scf;
#pragma unroll
            for (int t = 0; t < MR; ++t)
                g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                            es::simd<float, 16>(g.template select<16, 1>(16 * t)));
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    };

    if constexpr (PINGPONG) {
        es::simd<uint32_t, 64> nw0 =
            es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF), al);
        es::simd<uint32_t, 32> cr0 =
            es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 64> nw1 =
                es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * (j + 1)), al);
            es::simd<uint32_t, 32> cr1 =
                es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * (j + 1)), al);
            compute_blk(nw0, cr0, sw_all.template select<8, 1>(0), j);
            if (j < 6) {
                nw0 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * (j + 2)), al);
                cr0 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * (j + 2)), al);
            } else if (next_wp) {
                prefetch_next_q6c_grp(next_wp);
            }
            compute_blk(nw1, cr1, sw_all.template select<8, 1>(8), j + 1);
            sw_all.template select<48, 1>(0) = sw_all.template select<48, 1>(16);
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 64> nw_j =
                es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * j), al);
            es::simd<uint32_t, 32> cr_j =
                es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * j), al);
            if (j == 7 && next_wp) prefetch_next_q6c_grp(next_wp);
            compute_blk(nw_j, cr_j, sw_all.template select<8, 1>(0), j);
            sw_all.template select<56, 1>(0) = sw_all.template select<56, 1>(8);
        }
    }
    return g;
}

template <int MR, bool PINGPONG>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_q6e_m28_pipe(const uint8_t *wp, const uint16_t *pg,
                                                                       size_t ps, const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, MR * 16> g = 0.0f;

    auto compute_blk = [&](es::simd<uint32_t, 128> &cw, es::simd<float, 32> &s6, int j) SYCL_ESIMD_FUNCTION {
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + (size_t)p * ps + ((size_t)j * 2u + (size_t)S) * (size_t)MR * 16u, al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = xdr2::kdetail::pairs_from_blk<S>(cw);
            es::simd<float, MR * 16> c;
            xdr2::kdetail::dpas3_step<MR, true>(c, B, pa_s);
            const es::simd<float, 16> ds = s6.template select<16, 1>(16 * S);
#pragma unroll
            for (int t = 0; t < MR; ++t)
                g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                            es::simd<float, 16>(g.template select<16, 1>(16 * t)));
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    };

    if constexpr (PINGPONG) {
        es::simd<uint32_t, 128> cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 128> cw1 =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), al);
            es::simd<float, 32> s6_0 = es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
            compute_blk(cw0, s6_0, j);
            if (j < 6) {
                cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 2)), al);
            } else if (next_wp) {
                prefetch_next_q6e_grp(next_wp);
            }
            es::simd<float, 32> s6_1 =
                es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * (j + 1)), al);
            compute_blk(cw1, s6_1, j + 1);
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 128> cw_j =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            es::simd<float, 32> s6_j = es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
            if (j == 7 && next_wp) prefetch_next_q6e_grp(next_wp);
            compute_blk(cw_j, s6_j, j);
        }
    }
    return g;
}

template <int MR>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_bf_m28_pipe(const uint8_t *wp, const uint16_t *pg,
                                                                      size_t ps, const uint8_t *next_wp = nullptr) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, MR * 16> g = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        if (j == 7 && next_wp) prefetch_next_bf_grp(next_wp);
        es::simd<float, MR * 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + (size_t)p * ps + ((size_t)j * 2u + (size_t)S) * (size_t)MR * 16u, al);
            es::simd<uint32_t, 128> b_s =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j + 512 * S), al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B =
                b_s.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
            xdr2::kdetail::dpas3_step<MR, S == 0>(c, B, pa_s);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
#pragma unroll
        for (int t = 0; t < MR; ++t)
            g.template select<16, 1>(16 * t) =
                esx::fma(es::simd<float, 16>(1.0f), es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                         es::simd<float, 16>(g.template select<16, 1>(16 * t)));
    }
    return g;
}

} // namespace kdetail

// ---- Kernel 1: XWoPipeM1<WoArm, TAIL> (M=1 Q8E Attention-Output, grf_size<128>) --------------------------------

template <WoArm A, bool TAIL = false>
struct XWoPipeM1 {
    static_assert(wo_arm_ok(A), "XWoPipeM1: invalid WoArm");
    const uint8_t *W;
    const float *x;
    float *y;
    int ng;
    [[no_unique_address]] std::conditional_t<TAIL, EjTail, EjNone> tl;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        constexpr bool IS_G1 = (A == WoArm::WO_G1_COAL_TAIL);
        constexpr bool IS_PP = (A == WoArm::WO_PINGPONG_TAIL);
        es::slm_init<NGM * 16 * 4>();
        const int ti = (int)it.get_local_id(0);
        const int r16 = (int)it.get_group(0);

        if constexpr (TAIL) {
            if (ti == 0) xdr2::kdetail::prefetch_tail_rowblk<1>(tl, r16, 1, 0);
        }

        if constexpr (IS_G1) {
            const es::simd<float, 16> g0 =
                kdetail::group_q8_m1_pipe<false>(W + ((size_t)r16 * (size_t)ng + (size_t)ti) * TG_Q8, x + (size_t)ti * 256u);
            es::slm_block_store<float, 16>((uint32_t)(ti * 64), g0);
        } else {
            const int g0_idx = 2 * ti;
            const int g1_idx = g0_idx + 1;
            const uint8_t *w0 = W + ((size_t)r16 * (size_t)ng + (size_t)g0_idx) * TG_Q8;
            const uint8_t *w1 = (g1_idx < ng) ? (w0 + TG_Q8) : nullptr;
            const es::simd<float, 16> g0 =
                kdetail::group_q8_m1_pipe<IS_PP>(w0, x + (size_t)g0_idx * 256u, IS_PP ? w1 : nullptr);
            es::slm_block_store<float, 16>((uint32_t)(g0_idx * 64), g0);
            if (g1_idx < ng) {
                const es::simd<float, 16> g1 = kdetail::group_q8_m1_pipe<IS_PP>(w1, x + (size_t)g1_idx * 256u, nullptr);
                es::slm_block_store<float, 16>((uint32_t)(g1_idx * 64), g1);
            }
        }

        es::simd<float, 16> s0, s1, s2, w0, w1, w2, w3, rv;
        if constexpr (TAIL) {
            if (ti == 0) {
                kdetail::load_tail_state_coal(tl, r16, s0, s1, s2, w0, w1, w2, w3);
                if (tl.res) rv = es::block_load<float, 16>(tl.res + (size_t)r16 * 16u, al);
            }
        }
        es::barrier();

        if (ti == 0) {
            if constexpr (TAIL) {
                kdetail::exec_tail_m1_coal(tl, r16, ng, s0, s1, s2, w0, w1, w2, w3, rv, y);
            } else {
                es::simd<float, 16> tot = xdr2::kdetail::fold_row_transposed(ng, 0);
                es::block_store<float, 16>(y + (size_t)r16 * 16u, tot);
            }
        }
    }
};

template <WoArm A, bool TAIL = false>
inline sycl::event launch_wo_m1(sycl::queue &q, const WoM1Plan &plan) {
    if (plan.arm() != A || plan.has_tail() != TAIL)
        throw std::invalid_argument("xdp::launch_wo_m1: plan arm/tail mismatch");
    XWoPipeM1<A, TAIL> fn{plan.W(), plan.x(), plan.y(), plan.ng(), {}};
    if constexpr (TAIL) fn.tl = plan.tail();
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())), fn);
}

// ---- Kernel 2: XWoPipeM28<WoArm, MR, TAIL> (M=2..8 Q8E Attention-Output, grf_size<128>) -------------------------

template <WoArm A, int MR, bool TAIL = false>
struct XWoPipeM28 {
    static_assert(wo_arm_ok(A), "XWoPipeM28: invalid WoArm");
    static_assert(MR == 2 || MR == 4 || MR == 8, "XWoPipeM28: power-of-two MR in {2, 4, 8}");
    const uint8_t *W;
    const uint16_t *P;
    float *y;
    int ng;
    int ldy;
    int mst;
    [[no_unique_address]] std::conditional_t<TAIL, EjTail, EjNone> tl;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr bool IS_G1 = (A == WoArm::WO_G1_COAL_TAIL);
        constexpr bool IS_PP = (A == WoArm::WO_PINGPONG_TAIL);
        if constexpr (TAIL) {
            es::slm_init<(NGM + 2) * MR * 16 * 4>(); // 7,168 B @ MR=8 (<= 8 KiB slot!)
        } else {
            es::slm_init<NGM * MR * 16 * 4>(); // 6,144 B @ MR=8
        }
        const int ti = (int)it.get_local_id(0);
        const int r16 = (int)it.get_group(0);
        const int ng_thr = IS_G1 ? ng : ((ng + 1) >> 1);
        const size_t ps = (size_t)ng * (size_t)COLS_BLK * (size_t)MR;

        if constexpr (TAIL) {
            if (ti == 0) xdr2::kdetail::prefetch_tail_rowblk<MR>(tl, r16, mst, ldy);
        }

        if constexpr (IS_G1) {
            const uint16_t *pg = P + (size_t)ti * 16u * (size_t)MR * 16u;
            es::simd<float, MR * 16> g =
                kdetail::group_q8_m28_pipe<MR, false>(W + ((size_t)r16 * (size_t)ng + (size_t)ti) * TG_Q8, pg, ps);
            xdr2::kdetail::store_slm_transposed<MR>(ti, mst, g);
        } else {
            const int g0_idx = 2 * ti;
            const int g1_idx = g0_idx + 1;
            const uint8_t *w0 = W + ((size_t)r16 * (size_t)ng + (size_t)g0_idx) * TG_Q8;
            const uint8_t *w1 = (g1_idx < ng) ? (w0 + TG_Q8) : nullptr;
            {
                const uint16_t *pg0 = P + (size_t)g0_idx * 16u * (size_t)MR * 16u;
                es::simd<float, MR * 16> g0 =
                    kdetail::group_q8_m28_pipe<MR, IS_PP>(w0, pg0, ps, IS_PP ? w1 : nullptr);
                xdr2::kdetail::store_slm_transposed<MR>(g0_idx, mst, g0);
            }
            if (g1_idx < ng) {
                const uint16_t *pg1 = P + (size_t)g1_idx * 16u * (size_t)MR * 16u;
                es::simd<float, MR * 16> g1 = kdetail::group_q8_m28_pipe<MR, IS_PP>(w1, pg1, ps, nullptr);
                xdr2::kdetail::store_slm_transposed<MR>(g1_idx, mst, g1);
            }
        }

        if constexpr (TAIL) {
            kdetail::run_tail_m28_par_coal<MR>(tl, ti, ng_thr, ng, r16, mst, ldy, y);
        } else {
            xdr2::kdetail::reduce_and_store_m28<MR, false>(ti, ng_thr, ng, r16, 16, mst, ldy, y);
        }
    }
};

template <WoArm A, int MR, bool TAIL = false>
inline sycl::event launch_wo_m28(sycl::queue &q, const WoM28Plan &plan) {
    if (plan.arm() != A || plan.mr() != MR || plan.has_tail() != TAIL)
        throw std::invalid_argument("xdp::launch_wo_m28: plan arm/mr/tail mismatch");
    XWoPipeM28<A, MR, TAIL> fn{plan.W(), plan.P(), plan.y(), plan.ng(), plan.ldy(), plan.mst(), {}};
    if constexpr (TAIL) fn.tl = plan.tail();
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())), fn);
}

// ---- Kernel 3: XInPipeM1<InArm, HAS_Q6C> (Multi-Job M=1 Attention-Input, grf_size<128>) -------------------------

template <InArm A, bool HAS_Q6C = false>
struct XInPipeM1 {
    static_assert(in_arm_ok(A), "XInPipeM1: invalid InArm");
    EjJobs jb;
    int cols;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr bool IS_G3 = (A == InArm::IN_G3_BALANCED);
        constexpr bool IS_PP = (A == InArm::IN_G1_PIPE);
        es::slm_init<NGM * 16 * 4>();
        const int ng = cols / COLS_BLK;
        const int ti = (int)it.get_local_id(0);
        const int w = (int)it.get_group(0);

        const uint8_t *jW = jb.j[0].W;
        const void *jin = jb.j[0].in;
        float *jy = jb.j[0].y;
        int jlk = jb.j[0].lk, jrb0 = jb.j[0].rb0;
#pragma unroll
        for (int k = 1; k < JOBS_MAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jW = jb.j[k].W;
                jin = jb.j[k].in;
                jy = jb.j[k].y;
                jlk = jb.j[k].lk;
                jrb0 = jb.j[k].rb0;
            }
        }

        const int rv = (jlk >> 14) & 0x3fff;
        const int kj = (jlk >> 28) & 3;
        const int r16 = w - jrb0;
        const float *x = static_cast<const float *>(jin);

        auto run_grp = [&](int gi, bool has_next) SYCL_ESIMD_FUNCTION {
            const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
            const float *xp = x + (size_t)gi * 256u;
            es::simd<float, 16> g;
            if (kj == EK_BF) {
                const uint8_t *wp = jW + u * TG_BF;
                g = kdetail::group_bf_m1_pipe(wp, xp, has_next ? (wp + TG_BF) : nullptr);
            } else if (kj == EK_Q6) {
                if constexpr (HAS_Q6C) {
                    const size_t db_base = (size_t)(rv >> 4) * (size_t)ng * Q6C_BODY;
                    const uint8_t *wp = jW + u * Q6C_BODY;
                    g = kdetail::group_q6c_m1_pipe<IS_PP>(wp, jW + db_base + u * Q6C_DB, xp,
                                                          has_next ? (wp + Q6C_BODY) : nullptr);
                } else {
                    const uint8_t *wp = jW + u * TG_Q6E;
                    g = kdetail::group_q6e_m1_pipe<IS_PP>(wp, xp, has_next ? (wp + TG_Q6E) : nullptr);
                }
            } else {
                const uint8_t *wp = jW + u * TG_Q8;
                g = kdetail::group_q8_m1_pipe<IS_PP>(wp, xp, has_next ? (wp + TG_Q8) : nullptr);
            }
            es::slm_block_store<float, 16>((uint32_t)(gi * 64), g);
        };

        if constexpr (IS_G3) {
            const int g_end = (3 * ti + 3 < ng) ? (3 * ti + 3) : ng;
#pragma unroll 1
            for (int gi = 3 * ti; gi < g_end; ++gi) run_grp(gi, gi + 1 < g_end);
        } else {
            run_grp(ti, false);
        }

        es::barrier();
        if (ti == 0) {
            es::simd<float, 16> tot = xdr2::kdetail::fold_row_transposed(ng, 0);
            if (rv - r16 * 16 < 16) es::block_store<float, 8>(jy + (size_t)r16 * 16u, tot.template select<8, 1>(0));
            else es::block_store<float, 16>(jy + (size_t)r16 * 16u, tot);
        }
    }
};

template <InArm A, bool HAS_Q6C = false>
inline sycl::event launch_in_m1(sycl::queue &q, const InM1Plan &plan) {
    if (plan.arm() != A || plan.has_q6c() != HAS_Q6C)
        throw std::invalid_argument("xdp::launch_in_m1: plan arm/has_q6c mismatch");
    XInPipeM1<A, HAS_Q6C> fn{plan.jobs(), plan.cols()};
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())), fn);
}

// ---- Kernel 4: XInPipeM28<InArm, MR, HAS_Q6C> (Multi-Job M=2..8 Attention-Input, grf_size<128>) -----------------

template <InArm A, int MR, bool HAS_Q6C = false>
struct XInPipeM28 {
    static_assert(in_arm_ok(A), "XInPipeM28: invalid InArm");
    static_assert(MR == 2 || MR == 4 || MR == 8, "XInPipeM28: power-of-two MR in {2, 4, 8}");
    EjJobs jb;
    int cm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr bool IS_G3 = (A == InArm::IN_G3_BALANCED);
        constexpr bool IS_PP = (A == InArm::IN_G1_PIPE);
        es::slm_init<NGM * MR * 16 * 4>();
        const int cols = cm & 0xffff, mst = cm >> 16;
        const int ng = cols / COLS_BLK;
        const int ng_thr = IS_G3 ? ((ng + 2) / 3) : ng;
        const int ti = (int)it.get_local_id(0);
        const int w = (int)it.get_group(0);

        const uint8_t *jW = jb.j[0].W;
        const void *jin = jb.j[0].in;
        float *jy = jb.j[0].y;
        int jlk = jb.j[0].lk, jrb0 = jb.j[0].rb0;
#pragma unroll
        for (int k = 1; k < JOBS_MAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jW = jb.j[k].W;
                jin = jb.j[k].in;
                jy = jb.j[k].y;
                jlk = jb.j[k].lk;
                jrb0 = jb.j[k].rb0;
            }
        }

        const int ldy = jlk & 0x3fff;
        const int rv = (jlk >> 14) & 0x3fff;
        const int kj = (jlk >> 28) & 3;
        const int r16 = w - jrb0;
        const size_t ps = (size_t)cols * (size_t)MR;
        const uint16_t *P = static_cast<const uint16_t *>(jin);

        auto run_grp = [&](int gi, bool has_next) SYCL_ESIMD_FUNCTION {
            const uint16_t *pg = P + (size_t)gi * 16u * (size_t)MR * 16u;
            const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
            es::simd<float, MR * 16> g;
            if (kj == EK_BF) {
                const uint8_t *wp = jW + u * TG_BF;
                g = kdetail::group_bf_m28_pipe<MR>(wp, pg, ps, has_next ? (wp + TG_BF) : nullptr);
            } else if (kj == EK_Q6) {
                if constexpr (HAS_Q6C) {
                    const size_t db_base = (size_t)(rv >> 4) * (size_t)ng * Q6C_BODY;
                    const uint8_t *wp = jW + u * Q6C_BODY;
                    g = kdetail::group_q6c_m28_pipe<MR, IS_PP>(wp, jW + db_base + u * Q6C_DB, pg, ps,
                                                               has_next ? (wp + Q6C_BODY) : nullptr);
                } else {
                    const uint8_t *wp = jW + u * TG_Q6E;
                    g = kdetail::group_q6e_m28_pipe<MR, IS_PP>(wp, pg, ps, has_next ? (wp + TG_Q6E) : nullptr);
                }
            } else {
                const uint8_t *wp = jW + u * TG_Q8;
                g = kdetail::group_q8_m28_pipe<MR, IS_PP>(wp, pg, ps, has_next ? (wp + TG_Q8) : nullptr);
            }
            xdr2::kdetail::store_slm_transposed<MR>(gi, mst, g);
        };

        if constexpr (IS_G3) {
            const int g_end = (3 * ti + 3 < ng) ? (3 * ti + 3) : ng;
#pragma unroll 1
            for (int gi = 3 * ti; gi < g_end; ++gi) run_grp(gi, gi + 1 < g_end);
        } else {
            run_grp(ti, false);
        }

        xdr2::kdetail::reduce_and_store_m28<MR, true>(ti, ng_thr, ng, r16, rv, mst, ldy, jy);
    }
};

template <InArm A, int MR, bool HAS_Q6C = false>
inline sycl::event launch_in_m28(sycl::queue &q, const InM28Plan &plan) {
    if (plan.arm() != A || plan.mr() != MR || plan.has_q6c() != HAS_Q6C)
        throw std::invalid_argument("xdp::launch_in_m28: plan arm/mr/has_q6c mismatch");
    XInPipeM28<A, MR, HAS_Q6C> fn{plan.jobs(), plan.cm()};
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())), fn);
}

#endif // INK_XDP_HOST_ONLY

} // namespace ink::xdp
