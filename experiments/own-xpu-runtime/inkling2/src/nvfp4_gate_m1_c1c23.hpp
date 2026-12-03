#pragma once
// nvfp4_gate_m1_c1c23.hpp: Win #61A-3 — Plane-Parallel c1/c23 Split (& K9 comparison arms) for M=1
// NVFP4 SEP_PACK moe_gate_up (namespace ink::nvgu_m1).
//
// Targets M=1 occupancy starvation on n_ff-split TP=4 (256/320) & TP=2 (576) shards while maintaining
// strict 0-ULP bit-exactness against incumbent nvsp::XGateS<nvsp::Arm::SEP_PACK> in BOTH FMA and
// -DINK_NO_FMA (-ffp-contract=off) builds, with grf_size<128> and 0 B private / 0 B spill.
//
// Arms:
//   - Arm::C1C23_4SG (0): Codex Track A #3 spec — 4 SG16s/WG (WG=64) per (expert, 16 output rows):
//       gate/up x (c1 plane 0 / c23 planes 1+2) in exact xfull_pack PF=4 K order across all 9 16-step
//       segments. Stores all 4 x 9 x 16 = 576 floats (2,304 B SLM), 1 local-space barrier, then SG 0
//       replays exact `tot = tot + (c1 + c23)` from +0.0f in segment order g = 0..8, applies dev::act,
//       and writes 3-plane BF16 split3_store into Hp.
//   - Arm::K9_9SG    (1): Diagnostic 9-segment K-split (9 SG16s/WG, WG=144, 1,152 B SLM, 1 barrier):
//       1 SG per 16-step K-segment computing gate+up together via s3_pack<1> (1x weight reads, 0.5x A
//       reads), storing 9 x 2 x 16 floats to SLM, 1 barrier, SG 0 folds g = 0..8 from +0.0f + act +
//       split3_store. Tests empirical 0-ULP parity vs XGateS (verifying #59I root cause) and speed.
//   - Arm::K9_18SG   (2): Diagnostic 18-SG (9 segments x 2 branches, WG=288, 1,152 B SLM, 1 barrier):
//       1 SG per (branch, segment) running exact PF=4 single-segment body (1x weight reads), 1 barrier,
//       SG 0 folds g = 0..8 from +0.0f + act + split3_store.
//
// Build switch (zero leaked macros):
//   -DINK_NVGU_M1_HOST_ONLY : pure host C++20 (no SYCL) for Tier-0 ASan+UBSan verification.

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(INK_NVGU_M1_HOST_ONLY) && !defined(INK_NVSP_HOST_ONLY)
#define INK_NVSP_HOST_ONLY 1
#define INK_NVGU_M1_OWNS_NVSP_HOST 1
#endif

#include "xmx_nvfp4_scale_pack.hpp"

#ifdef INK_NVGU_M1_OWNS_NVSP_HOST
#undef INK_NVSP_HOST_ONLY
#undef INK_NVGU_M1_OWNS_NVSP_HOST
#endif

#ifndef INK_NVGU_M1_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

#if defined(__clang__)
#define INK_NVGU_M1_UNROLL _Pragma("unroll")
#define INK_NVGU_M1_NOUNROLL _Pragma("nounroll")
#else
#define INK_NVGU_M1_UNROLL
#define INK_NVGU_M1_NOUNROLL
#endif

namespace ink::nvgu_m1 {

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF = 128;
inline constexpr int NSEG = 9;                     // 2304 / 16 = 144 steps = 9 x 16-step segments
inline constexpr int COLS_REQ = NSEG * nvsp::SEG * 16; // 2304
inline constexpr int NUM_ARMS = 3;

// SLM float counts & byte budgets (all bank-conflict-free on Xe2 32-bank SLM):
//   C1C23_4SG: 4 SGs x 9 segments x 16 lanes = 576 floats = 2,304 B
//   K9_9SG:    9 segments x 2 branches x 16  = 288 floats = 1,152 B
//   K9_18SG:   9 segments x 2 branches x 16  = 288 floats = 1,152 B
inline constexpr size_t SLM_C1C23_FLOATS = 4u * static_cast<size_t>(NSEG) * 16u;
inline constexpr size_t SLM_C1C23_BYTES = SLM_C1C23_FLOATS * sizeof(float);
inline constexpr size_t SLM_K9_FLOATS = static_cast<size_t>(NSEG) * 2u * 16u;
inline constexpr size_t SLM_K9_BYTES = SLM_K9_FLOATS * sizeof(float);

static_assert(COLS_REQ == 2304, "nvgu_m1: expected cols == 2304");
static_assert(SLM_C1C23_BYTES == 2304u, "nvgu_m1: C1C23_4SG SLM budget must be exactly 2,304 B");
static_assert(SLM_K9_BYTES == 1152u, "nvgu_m1: K9 SLM budget must be exactly 1,152 B");

enum class Arm : int {
    C1C23_4SG = 0, // 4 SG16s/WG (gate/up x c1/c23), 2,304 B SLM, 1 barrier
    K9_9SG = 1,    // 9 SG16s/WG (1 SG per segment, gate+up paired), 1,152 B SLM, 1 barrier
    K9_18SG = 2,   // 18 SG16s/WG (branch x segment), 1,152 B SLM, 1 barrier
};

constexpr bool arm_valid(Arm a) noexcept {
    const int v = static_cast<int>(a);
    return v >= 0 && v < NUM_ARMS;
}

constexpr const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::C1C23_4SG: return "C1C23_4SG";
    case Arm::K9_9SG: return "K9_9SG";
    case Arm::K9_18SG: return "K9_18SG";
    }
    return "UNKNOWN";
}

constexpr size_t slm_idx_c1c23(int branch, int is_c23, int seg, int ln) noexcept {
    return (static_cast<size_t>(branch * 2 + is_c23) * static_cast<size_t>(NSEG) + static_cast<size_t>(seg)) * 16u +
           static_cast<size_t>(ln);
}

constexpr size_t slm_idx_k9(int seg, int branch, int ln) noexcept {
    return (static_cast<size_t>(seg) * 2u + static_cast<size_t>(branch)) * 16u + static_cast<size_t>(ln);
}

namespace detail {

constexpr bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) % align) == 0u;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (nbytes == 0u) return true;
    if (p == nullptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return addr <= std::numeric_limits<uintptr_t>::max() - nbytes;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (na == 0u || nb == 0u || a == nullptr || b == nullptr) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return a0 < b0 + nb && b0 < a0 + na;
}

inline void require(bool cond, const char *what) {
    if (!cond) throw std::invalid_argument(std::string("ink::nvgu_m1: ") + what);
}

#ifdef INK_NVGU_M1_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
#endif

} // namespace detail

// ---- Immutable Fail-Closed Plan --------------------------------------------------------------------------------

struct Spec {
    nvsp::CertView cert{};        // SEP_PACK certified gate|up tensor: rows == 2 * nff, cols == 2304
    int cols = 0;                 // input width (must be 2304 = 9 * 16 * 16)
    int nff = 0;                  // local intermediate width (positive multiple of 16)
    int tiles = 0;                // upper bound on active tiles (>= 0, <= g.cap)
    nvsp::detail::Tiles g{};      // ntiles[1], tile_exp / tile_s0 / tile_n [g.cap]
    const uint16_t *P = nullptr;  // 3-plane BF16 input activations [3][pp]
    size_t pp = 0;                // uint16_t plane stride (>= p_rows * cols, even)
    size_t p_cap = 0;             // total uint16_t capacity (>= 2 * pp + p_rows * cols)
    int p_rows = 0;               // >= 1
    bool one = true;              // true: all tiles read row 0 of P
    const float *escale = nullptr; // optional [ne] per-expert scale (nullptr disables)
    size_t escale_cap = 0;        // floats (>= ne when non-null, else 0)
    float beta = 0.0f;            // finite > 0
    float lb = 0.0f;              // finite
    uint16_t *Hp = nullptr;       // 3-plane BF16 output [3][hpp]
    size_t hpp = 0;               // uint16_t plane stride (>= hp_rows * nff)
    size_t hp_cap = 0;            // total uint16_t capacity (>= 2 * hpp + hp_rows * nff)
    int hp_rows = 0;              // >= 1
};

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Spec &s, Arm arm = Arm::C1C23_4SG) {
        using namespace detail;
        require(arm_valid(arm), "Plan: invalid Arm");
        require(s.cols == COLS_REQ, "Plan: cols must be 2304 (9 full 16-step segments)");
        require(s.nff >= 16 && (s.nff % 16) == 0 && s.nff <= INT_MAX / 2,
                "Plan: nff must be a positive multiple of 16 with 2*nff in int");
        require(s.cert.ok() && s.cert.arm() == nvsp::Arm::SEP_PACK, "Plan: cert must be ok SEP_PACK");
        require(aligned_ok(s.cert.W(), 64u), "Plan: W null or not 64-byte aligned");
        const nvsp::Geo &geo = s.cert.geo();
        require(geo.rows == 2 * s.nff && geo.cols == s.cols && geo.steps == NSEG * nvsp::SEG &&
                    geo.ngroups == NSEG && geo.ne > 0 && geo.tensor_bytes > 0u,
                "Plan: cert geometry mismatch");
        require(range_ok(s.cert.W(), geo.tensor_bytes), "Plan: W address range wraps");

        require(s.tiles >= 0 && static_cast<size_t>(s.tiles) <= s.g.cap, "Plan: tiles out of g.cap bounds");
        require(aligned_ok(s.g.ntiles, 4u) && aligned_ok(s.g.tile_exp, 4u) &&
                    aligned_ok(s.g.tile_s0, 4u) && aligned_ok(s.g.tile_n, 4u),
                "Plan: group arrays null or misaligned");
        size_t gb = 0u;
        require(mul_ok(s.g.cap, sizeof(int32_t), gb) && range_ok(s.g.ntiles, 4u) &&
                    range_ok(s.g.tile_exp, gb) && range_ok(s.g.tile_s0, gb) && range_ok(s.g.tile_n, gb),
                "Plan: group array address ranges wrap");

        require(s.p_rows >= 1, "Plan: p_rows must be >= 1");
        require(nvsp::a_ok(s.P, s.pp, s.cols), "Plan: P/pp/cols failed nvsp::a_ok");
        size_t prow = 0u, pneed = 0u, pb = 0u;
        require(mul_ok(static_cast<size_t>(s.p_rows), static_cast<size_t>(s.cols), prow) && s.pp >= prow,
                "Plan: pp < p_rows * cols");
        require(mul_ok(s.pp, 2u, pneed) && pneed <= SIZE_MAX - prow && pneed + prow <= s.p_cap &&
                    mul_ok(s.p_cap, sizeof(uint16_t), pb) && range_ok(s.P, pb),
                "Plan: P capacity too small or wraps");

        require(s.hp_rows >= 1 && aligned_ok(s.Hp, 2u), "Plan: Hp null, misaligned, or hp_rows < 1");
        size_t hrow = 0u, hneed = 0u, hb = 0u;
        require(mul_ok(static_cast<size_t>(s.hp_rows), static_cast<size_t>(s.nff), hrow) && s.hpp >= hrow,
                "Plan: hpp < hp_rows * nff");
        require(mul_ok(s.hpp, 2u, hneed) && hneed <= SIZE_MAX - hrow && hneed + hrow <= s.hp_cap &&
                    mul_ok(s.hp_cap, sizeof(uint16_t), hb) && range_ok(s.Hp, hb),
                "Plan: Hp capacity too small or wraps");

        require(std::isfinite(s.beta) && s.beta > 0.0f && std::isfinite(s.lb),
                "Plan: beta must be finite > 0 and lb finite");
        size_t eb = 0u;
        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, 4u) && s.escale_cap >= static_cast<size_t>(geo.ne) &&
                        mul_ok(s.escale_cap, sizeof(float), eb) && range_ok(s.escale, eb),
                    "Plan: escale misaligned, capacity < ne, or wraps");
        } else {
            require(s.escale_cap == 0u, "Plan: null escale must have escale_cap == 0");
        }

        // Strict non-overlap between Hp output and every input buffer
        require(!ranges_overlap(s.Hp, hb, s.cert.W(), geo.tensor_bytes) &&
                    !ranges_overlap(s.Hp, hb, s.P, pb) &&
                    !ranges_overlap(s.Hp, hb, s.escale, eb) &&
                    !ranges_overlap(s.Hp, hb, s.g.ntiles, 4u) &&
                    !ranges_overlap(s.Hp, hb, s.g.tile_exp, gb) &&
                    !ranges_overlap(s.Hp, hb, s.g.tile_s0, gb) &&
                    !ranges_overlap(s.Hp, hb, s.g.tile_n, gb),
                "Plan: Hp overlaps an input buffer");

        const int wg_sg = (arm == Arm::C1C23_4SG) ? 4 : (arm == Arm::K9_9SG ? 9 : 18);
        size_t g1 = 0u, g2 = 0u;
        require(static_cast<size_t>(s.tiles) <= static_cast<size_t>(INT_MAX) &&
                    mul_ok(static_cast<size_t>(s.nff / 16), static_cast<size_t>(wg_sg), g1) &&
                    mul_ok(g1, static_cast<size_t>(SG_SIZE), g2) && g2 <= static_cast<size_t>(INT_MAX),
                "Plan: launch grid overflows int");

        return Plan(s, arm);
    }

    const Spec &spec() const noexcept { return s_; }
    Arm arm() const noexcept { return arm_; }

  private:
    Plan(const Spec &s, Arm arm) noexcept : s_(s), arm_(arm) {}
    Spec s_;
    Arm arm_;
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable");
static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ---- Pure-Host 0-ULP Exact Reference (Tier-0 ASan+UBSan) -------------------------------------------------------

namespace host_ref {

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline void split3_host(float x, uint16_t *dst, size_t hpp) noexcept {
    const uint16_t a = f32_to_bf16_rn(x);
    const float r1 = x - bf16_to_f32(a);
    const uint16_t b = f32_to_bf16_rn(r1);
    const uint16_t c = f32_to_bf16_rn(r1 - bf16_to_f32(b));
    dst[0] = a;
    dst[hpp] = b;
    dst[2u * hpp] = c;
}

inline float act_host(float g, float u, float s, bool sc, float beta, float lb) noexcept {
    if (sc) {
        g = detail::mul_f32(g, s);
        u = detail::mul_f32(u, s);
    }
    const float a = detail::mul_f32(std::tanh(detail::mul_f32(g, 1.0f / beta)) * beta,
                                    1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(detail::mul_f32(u, 1.0f / lb)) * lb;
    return detail::mul_f32(a, u);
}

inline void dpas1_host(const uint16_t a[16], const std::array<std::array<uint32_t, 8>, 16> &b,
                       std::array<float, 16> &c) noexcept {
    for (int ln = 0; ln < 16; ++ln) {
        float acc = c[ln];
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = b[ln][j];
            const float b0 = bf16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
            const float b1 = bf16_to_f32(static_cast<uint16_t>(w >> 16));
            acc = detail::add_f32(acc, detail::mul_f32(bf16_to_f32(a[2 * j]), b0));
            acc = detail::add_f32(acc, detail::mul_f32(bf16_to_f32(a[2 * j + 1]), b1));
        }
        c[ln] = acc;
    }
}

struct SegPair {
    std::array<float, 16> c1{};
    std::array<float, 16> c23{};
};

inline SegPair eval_block_seg_planes_host(const uint8_t *We, const nvsp::Geo &g, int blk, int seg,
                                          const uint16_t *pa, size_t pp) noexcept {
    const int k0 = seg * nvsp::SEG;
    const uint8_t *cb = We + static_cast<size_t>(blk) * static_cast<size_t>(g.steps) * static_cast<size_t>(nvsp::CSB);
    const uint32_t d = nvsp::ldg<uint32_t>(
        We + g.desc_off + (static_cast<size_t>(blk) * static_cast<size_t>(g.ngroups) + static_cast<size_t>(seg)) * 4u);
    const uint8_t *pay = We + g.pay_off;

    std::array<nvsp::Words4, 16> x{};
    for (int ln = 0; ln < 16; ++ln) {
        x[ln] = nvsp::expand_row<0, false>(nvsp::load_row<false>(pay, g.pay_cap, d, nvsp::SEG, ln), d, nvsp::SEG);
    }

    SegPair sp{};
    for (int kk = 0; kk < nvsp::SEG; ++kk) {
        std::array<std::array<uint32_t, 8>, 16> bw{};
        for (int ln = 0; ln < 16; ++ln) {
            const uint64_t cw = nvsp::code_fetch1(cb, k0 + kk, ln);
            const uint32_t sc = nvsp::pass_byte(x[ln], kk);
            nvd::DecPP<nvd::HostOps>::words(cw, sc, bw[ln].data());
        }
        const uint16_t *pk = pa + static_cast<size_t>(k0 + kk) * 16u;
        dpas1_host(pk, bw, sp.c1);
        dpas1_host(pk + pp, bw, sp.c23);
        dpas1_host(pk + 2u * pp, bw, sp.c23);
    }
    return sp;
}

inline void eval(const Plan &p) noexcept {
    const Spec &s = p.spec();
    const nvsp::Geo &geo = s.cert.geo();
    const uint8_t *W = s.cert.W();
    const int nt = s.g.ntiles[0];
    if (nt <= 0) return;
    const int ngr = s.nff / 16;
    const bool sc = (s.escale != nullptr);

    for (int t = 0; t < s.tiles; ++t) {
        if (t >= nt) continue;
        const int cnt = s.g.tile_n[t];
        const int s0 = s.g.tile_s0[t];
        if (cnt != 1 || s0 < 0 || s0 >= s.hp_rows || (!s.one && s0 >= s.p_rows)) continue;
        const int raw_e = s.g.tile_exp[t];
        const int e = (raw_e < 0) ? 0 : (raw_e >= geo.ne ? geo.ne - 1 : raw_e);
        const uint8_t *We = W + static_cast<size_t>(e) * geo.estride;
        const size_t row0 = s.one ? 0u : static_cast<size_t>(s0);
        const uint16_t *pa = s.P + row0 * static_cast<size_t>(s.cols);
        const float es = sc ? s.escale[e] : 1.0f;

        for (int gi = 0; gi < ngr; ++gi) {
            std::array<float, 16> tg{}, tu{};
            for (int seg = 0; seg < NSEG; ++seg) {
                const SegPair gp = eval_block_seg_planes_host(We, geo, gi, seg, pa, s.pp);
                const SegPair up = eval_block_seg_planes_host(We, geo, ngr + gi, seg, pa, s.pp);
                for (int ln = 0; ln < 16; ++ln) {
                    const float gs = detail::add_f32(gp.c1[ln], gp.c23[ln]);
                    const float us = detail::add_f32(up.c1[ln], up.c23[ln]);
                    tg[ln] = detail::add_f32(tg[ln], gs);
                    tu[ln] = detail::add_f32(tu[ln], us);
                }
            }
            for (int ln = 0; ln < 16; ++ln) {
                const float v = act_host(tg[ln], tu[ln], es, sc, s.beta, s.lb);
                split3_host(v, s.Hp + static_cast<size_t>(s0) * static_cast<size_t>(s.nff) +
                                   static_cast<size_t>(gi) * 16u + static_cast<size_t>(ln),
                            s.hpp);
            }
        }
    }
}

} // namespace host_ref

// ---- Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 B priv / 0 B spill) -----------------------------

#ifndef INK_NVGU_M1_HOST_ONLY

namespace detail {

// Executes exact xfull_pack PF=4 schedule across all 9 16-step segments for ONE plane group:
//   IS_C23 == false: plane 0 only (c1)
//   IS_C23 == true:  planes 1 then 2 in exact K order (c23)
// Writes each segment's 16-lane accumulator directly into SLM at slm[slm_base + g * 16 + ln].
template <bool IS_C23>
inline void xfull_pack_plane(sycl::sub_group sg, int ln, const uint8_t *cb, const uint8_t *dp,
                             const uint8_t *pay, size_t cap, int steps, int ng,
                             const uint16_t *pa, size_t pp,
                             sycl::local_accessor<float, 1> slm, size_t slm_base) {
    constexpr int PF = nvsp::PLAIN_PF; // 4
    const nvsp::DevX1T<false> o{sg, ln};
    uint64_t r[PF];
    o.template codes<PF>(cb, 0, r);
    const uint32_t dl = o.desc_lanes(dp, ng);
    uint32_t dc = o.bcast(dl, 0);
    nvsp::RowWords gw = o.group(pay, cap, dc, nvsp::SEG);

    int g = 0;
    for (int k0 = 0; k0 < steps; k0 += nvsp::SEG, ++g) {
        nvsp::Words4 x = o.template expand<0>(gw, dc, nvsp::SEG);
        if (g + 1 < ng) {
            dc = o.bcast(dl, g + 1);
            gw = o.group(pay, cap, dc, nvsp::SEG);
        }
        float acc = 0.0f;
        for (int b = 0; b < nvsp::SEG; b += PF) {
            const int kb = k0 + b;
            const int kn = nvsp::imin(kb + PF, steps - PF);
            uint64_t n[PF];
            o.template codes<PF>(cb, kn, n);
            o.prefetch_sep(cb, nullptr, nvsp::imin(kb + nvsp::PLAIN_PD, steps - PF));
            INK_NVGU_M1_UNROLL
            for (int i = 0; i < PF; ++i) {
                const nvd_int8 bw = o.bop(o.raw(r[i], x, i));
                const uint16_t *pk = pa + static_cast<size_t>(kb + i) * 16u;
                if constexpr (!IS_C23) {
                    const short a0 = o.load_a(pk);
                    acc = o.dpas(a0, bw, acc);
                } else {
                    const short a1 = o.load_a(pk + pp);
                    const short a2 = o.load_a(pk + 2u * pp);
                    acc = o.dpas(a1, bw, acc);
                    acc = o.dpas(a2, bw, acc);
                }
            }
            INK_NVGU_M1_UNROLL
            for (int i = 0; i < PF; ++i) r[i] = n[i];
            o.rotate(x);
        }
        slm[slm_base + static_cast<size_t>(g) * 16u + static_cast<size_t>(ln)] = acc;
    }
}

// Single-segment (16-step) exact PF=4 body for one block (used by K9_18SG).
inline float xseg_pack_1blk(sycl::sub_group sg, int ln, const uint8_t *cb, uint32_t dc,
                            const uint8_t *pay, size_t cap, int k0,
                            const uint16_t *pa, size_t pp) {
    constexpr int PF = nvsp::PLAIN_PF; // 4
    const nvsp::DevX1T<false> o{sg, ln};
    uint64_t r[PF];
    o.template codes<PF>(cb, k0, r);
    nvsp::Words4 x = o.template expand<0>(o.group(pay, cap, dc, nvsp::SEG), dc, nvsp::SEG);

    float c1 = 0.0f, c23 = 0.0f;
    const int k_end = k0 + nvsp::SEG;
    for (int b = 0; b < nvsp::SEG; b += PF) {
        const int kb = k0 + b;
        const int kn = nvsp::imin(kb + PF, k_end - PF);
        uint64_t n[PF];
        o.template codes<PF>(cb, kn, n);
        o.prefetch_sep(cb, nullptr, nvsp::imin(kb + nvsp::PLAIN_PD, k_end - PF));
        INK_NVGU_M1_UNROLL
        for (int i = 0; i < PF; ++i) {
            const nvd_int8 bw = o.bop(o.raw(r[i], x, i));
            const uint16_t *pk = pa + static_cast<size_t>(kb + i) * 16u;
            const short a0 = o.load_a(pk);
            const short a1 = o.load_a(pk + pp);
            const short a2 = o.load_a(pk + 2u * pp);
            c1 = o.dpas(a0, bw, c1);
            c23 = o.dpas(a1, bw, c23);
            c23 = o.dpas(a2, bw, c23);
        }
        INK_NVGU_M1_UNROLL
        for (int i = 0; i < PF; ++i) r[i] = n[i];
        o.rotate(x);
    }
    return c1 + c23;
}

struct PairF32 {
    float y0;
    float y1;
};

// Single-segment (16-step) exact dual-block (gate+up) M=1 body matching s3_pack<1, 0> (used by K9_9SG).
inline PairF32 s3_pack_m1_seg16(sycl::sub_group sg, int ln, const uint8_t *We, const nvsp::LayoutDev &L,
                                int blk0, int blk1, int seg, const uint16_t *pa, size_t pp, int cols) {
    const int k0 = seg * nvsp::SEG;
    const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
    const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
    const uint32_t d0 = nvsp::ldg<uint32_t>(
        We + L.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
    const uint32_t d1 = nvsp::ldg<uint32_t>(
        We + L.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
    const uint8_t *pay = We + L.pay_off;
    const size_t cap = L.pay_cap;

    uint64_t r0 = nvsp::code_fetch1(c0, k0, ln);
    uint64_t r1 = nvsp::code_fetch1(c1, k0, ln);
    nvsp::Words4 x0 = nvsp::expand_row<0, false>(nvsp::load_row<false>(pay, cap, d0, nvsp::SEG, ln), d0, nvsp::SEG);
    nvsp::Words4 x1 = nvsp::expand_row<0, false>(nvsp::load_row<false>(pay, cap, d1, nvsp::SEG, ln), d1, nvsp::SEG);

    float c1a = 0.0f, c23a = 0.0f, c1b = 0.0f, c23b = 0.0f;
    for (int b = 0; b < nvsp::SEG; b += nvsp::TP) {
        uint32_t q0 = x0.w[0], q1 = x1.w[0];
        INK_NVGU_M1_NOUNROLL
        for (int i = 0; i < nvsp::TP; ++i) {
            const int kk = b + i;
            const int kn = s3p::next_pass(k0, kk, nvsp::SEG, 1);
            const uint64_t n0 = nvsp::code_fetch1(c0, kn, ln);
            const uint64_t n1 = nvsp::code_fetch1(c1, kn, ln);
            const nvd_int8 bw0 = nvsp::dev::b_operand_pp(nvsp::dev::Raw{r0, q0 & 0xFFu});
            const nvd_int8 bw1 = nvsp::dev::b_operand_pp(nvsp::dev::Raw{r1, q1 & 0xFFu});
            const uint16_t *pk = pa + static_cast<size_t>(k0 + kk) * 16u;
            const short x0a = nvsp::dev::load_a1(sg, pk, cols);
            const short x1a = nvsp::dev::load_a1(sg, pk + pp, cols);
            const short x2a = nvsp::dev::load_a1(sg, pk + 2u * pp, cols);
            c1a = nvsp::dev::dpas1(x0a, bw0, c1a);
            c23a = nvsp::dev::dpas1(x1a, bw0, c23a);
            c23a = nvsp::dev::dpas1(x2a, bw0, c23a);
            c1b = nvsp::dev::dpas1(x0a, bw1, c1b);
            c23b = nvsp::dev::dpas1(x1a, bw1, c23b);
            c23b = nvsp::dev::dpas1(x2a, bw1, c23b);
            q0 >>= 8;
            q1 >>= 8;
            r0 = n0;
            r1 = n1;
        }
        x0.w[0] = x0.w[1]; x0.w[1] = x0.w[2]; x0.w[2] = x0.w[3];
        x1.w[0] = x1.w[1]; x1.w[1] = x1.w[2]; x1.w[2] = x1.w[3];
    }
    return PairF32{c1a + c23a, c1b + c23b};
}

} // namespace detail

// Kernel 0 (Arm::C1C23_4SG): 4 SG16s/WG (WG=64), 2,304 B SLM, 1 barrier.
struct XGateM1C1C23K {
    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, nff, p_rows, hp_rows;
    nvsp::DevGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    nvsp::dev::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<float, 1> slm; // 4 * 9 * 16 = 576 floats = 2,304 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        // 100% WG-uniform fail-closed guards before any barrier
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        const int s0 = g.tile_s0[t];
        if (cnt != 1 || s0 < 0 || s0 >= hp_rows || (!one && s0 >= p_rows)) return;

        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id()); // 0..3
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int gi = static_cast<int>(it.get_group(1));           // 0..nff/16 - 1
        const int branch = sgi >> 1;                                // 0=gate, 1=up
        const int is_c23 = sgi & 1;                                 // 0=c1, 1=c23

        {
            const int blk = branch * (nff / 16) + gi;
            const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
            const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
            const uint8_t *cb = We + static_cast<size_t>(blk) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
            const uint8_t *dp = We + L.desc_off + static_cast<size_t>(blk) * static_cast<size_t>(L.ngroups) * 4u;
            const size_t row0 = one ? 0u : static_cast<size_t>(s0);
            const uint16_t *pa = P + row0 * static_cast<size_t>(cols);
            const size_t slm_base = static_cast<size_t>(sgi) * static_cast<size_t>(NSEG) * 16u;
            if (is_c23 == 0) {
                detail::xfull_pack_plane<false>(sg, ln, cb, dp, We + L.pay_off, L.pay_cap,
                                                L.steps, L.ngroups, pa, pp, slm, slm_base);
            } else {
                detail::xfull_pack_plane<true>(sg, ln, cb, dp, We + L.pay_off, L.pay_cap,
                                               L.steps, L.ngroups, pa, pp, slm, slm_base);
            }
        }

        it.barrier(sycl::access::fence_space::local_space);
        if (sgi != 0) return;

        // Phase 2 (disjoint live range): replay exact `tot = tot + (c1 + c23)` in segment order g = 0..8
        float tg = 0.0f;
        float tu = 0.0f;
        INK_NVGU_M1_UNROLL
        for (int seg = 0; seg < NSEG; ++seg) {
            const float g1 = slm[slm_idx_c1c23(0, 0, seg, ln)];
            const float g23 = slm[slm_idx_c1c23(0, 1, seg, ln)];
            const float u1 = slm[slm_idx_c1c23(1, 0, seg, ln)];
            const float u23 = slm[slm_idx_c1c23(1, 1, seg, ln)];
            const float gs = g1 + g23;
            const float us = u1 + u23;
            tg = tg + gs;
            tu = tu + us;
        }
        const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
        const bool sc = (op.escale != nullptr);
        const float es = sc ? op.escale[e] : 1.0f;
        ink::split3_store(nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb),
                          Hp + static_cast<size_t>(s0) * static_cast<size_t>(nff) +
                              static_cast<size_t>(gi) * 16u + static_cast<size_t>(ln),
                          hpp);
    }
};

// Kernel 1 (Arm::K9_9SG): 9 SG16s/WG (WG=144), 1,152 B SLM, 1 barrier.
struct XGateM1K9PairedK {
    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, nff, p_rows, hp_rows;
    nvsp::DevGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    nvsp::dev::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<float, 1> slm; // 9 * 2 * 16 = 288 floats = 1,152 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        const int s0 = g.tile_s0[t];
        if (cnt != 1 || s0 < 0 || s0 >= hp_rows || (!one && s0 >= p_rows)) return;

        const auto sg = it.get_sub_group();
        const int seg = static_cast<int>(sg.get_group_linear_id()); // 0..8
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int gi = static_cast<int>(it.get_group(1));           // 0..nff/16 - 1

        {
            const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
            const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
            const int blk0 = gi;
            const int blk1 = (nff / 16) + gi;
            const size_t row0 = one ? 0u : static_cast<size_t>(s0);
            const uint16_t *pa = P + row0 * static_cast<size_t>(cols);
            const detail::PairF32 res = detail::s3_pack_m1_seg16(sg, ln, We, L, blk0, blk1, seg, pa, pp, cols);
            slm[slm_idx_k9(seg, 0, ln)] = res.y0;
            slm[slm_idx_k9(seg, 1, ln)] = res.y1;
        }

        it.barrier(sycl::access::fence_space::local_space);
        if (seg != 0) return;

        float tg = 0.0f;
        float tu = 0.0f;
        INK_NVGU_M1_UNROLL
        for (int s = 0; s < NSEG; ++s) {
            tg = tg + slm[slm_idx_k9(s, 0, ln)];
            tu = tu + slm[slm_idx_k9(s, 1, ln)];
        }
        const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
        const bool sc = (op.escale != nullptr);
        const float es = sc ? op.escale[e] : 1.0f;
        ink::split3_store(nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb),
                          Hp + static_cast<size_t>(s0) * static_cast<size_t>(nff) +
                              static_cast<size_t>(gi) * 16u + static_cast<size_t>(ln),
                          hpp);
    }
};

// Kernel 2 (Arm::K9_18SG): 18 SG16s/WG (WG=288), 1,152 B SLM, 1 barrier.
struct XGateM1K9Split18K {
    const uint8_t *W;
    nvsp::LayoutDev L;
    int cols, nff, p_rows, hp_rows;
    nvsp::DevGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    nvsp::dev::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    sycl::local_accessor<float, 1> slm; // 9 * 2 * 16 = 288 floats = 1,152 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        const int s0 = g.tile_s0[t];
        if (cnt != 1 || s0 < 0 || s0 >= hp_rows || (!one && s0 >= p_rows)) return;

        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id()); // 0..17
        const int ln = static_cast<int>(sg.get_local_linear_id());  // 0..15
        const int gi = static_cast<int>(it.get_group(1));           // 0..nff/16 - 1
        const int branch = sgi / NSEG;                              // 0=gate, 1=up
        const int seg = sgi % NSEG;                                 // 0..8

        {
            const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
            const uint8_t *We = W + static_cast<size_t>(e) * L.estride;
            const int blk = branch * (nff / 16) + gi;
            const uint8_t *cb = We + static_cast<size_t>(blk) * static_cast<size_t>(L.steps) * static_cast<size_t>(nvsp::CSB);
            const uint32_t dc = nvsp::ldg<uint32_t>(
                We + L.desc_off + (static_cast<size_t>(blk) * static_cast<size_t>(L.ngroups) + static_cast<size_t>(seg)) * 4u);
            const size_t row0 = one ? 0u : static_cast<size_t>(s0);
            const uint16_t *pa = P + row0 * static_cast<size_t>(cols);
            slm[slm_idx_k9(seg, branch, ln)] =
                detail::xseg_pack_1blk(sg, ln, cb, dc, We + L.pay_off, L.pay_cap, seg * nvsp::SEG, pa, pp);
        }

        it.barrier(sycl::access::fence_space::local_space);
        if (sgi != 0) return;

        float tg = 0.0f;
        float tu = 0.0f;
        INK_NVGU_M1_UNROLL
        for (int s = 0; s < NSEG; ++s) {
            tg = tg + slm[slm_idx_k9(s, 0, ln)];
            tu = tu + slm[slm_idx_k9(s, 1, ln)];
        }
        const int e = nvsp::clamp_expert(g.tile_exp[t], L.ne);
        const bool sc = (op.escale != nullptr);
        const float es = sc ? op.escale[e] : 1.0f;
        ink::split3_store(nvsp::dev::act(tg, tu, es, sc, op.beta, op.lb),
                          Hp + static_cast<size_t>(s0) * static_cast<size_t>(nff) +
                              static_cast<size_t>(gi) * 16u + static_cast<size_t>(ln),
                          hpp);
    }
};

template <Arm A>
inline sycl::event launch_arm(sycl::queue &q, const Plan &p) {
    static_assert(arm_valid(A), "nvgu_m1::launch_arm: invalid arm");
    if (p.arm() != A) throw std::invalid_argument("ink::nvgu_m1::launch_arm: plan arm mismatch");
    const Spec &s = p.spec();
    if (s.tiles == 0) return sycl::event{};
    const int ngr = s.nff / 16;
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(s.cert.geo());
    const nvsp::DevGroups g = nvsp::DevGroups::of(s.g);
    const nvsp::dev::ActOp op{s.escale, s.beta, s.lb};

    if constexpr (A == Arm::C1C23_4SG) {
        constexpr size_t WG = 4u * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_C1C23_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(s.tiles), static_cast<size_t>(ngr) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGateM1C1C23K{s.cert.W(), L, s.cols, s.nff, s.p_rows, s.hp_rows, g,
                                         s.P, s.pp, s.one, op, s.Hp, s.hpp, slm});
        });
    } else if constexpr (A == Arm::K9_9SG) {
        constexpr size_t WG = static_cast<size_t>(NSEG) * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K9_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(s.tiles), static_cast<size_t>(ngr) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGateM1K9PairedK{s.cert.W(), L, s.cols, s.nff, s.p_rows, s.hp_rows, g,
                                            s.P, s.pp, s.one, op, s.Hp, s.hpp, slm});
        });
    } else {
        constexpr size_t WG = 2u * static_cast<size_t>(NSEG) * static_cast<size_t>(SG_SIZE);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(SLM_K9_FLOATS, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(s.tiles), static_cast<size_t>(ngr) * WG),
                                             sycl::range<2>(1u, WG)),
                           XGateM1K9Split18K{s.cert.W(), L, s.cols, s.nff, s.p_rows, s.hp_rows, g,
                                             s.P, s.pp, s.one, op, s.Hp, s.hpp, slm});
        });
    }
}

inline sycl::event launch(sycl::queue &q, const Plan &p) {
    switch (p.arm()) {
    case Arm::C1C23_4SG: return launch_arm<Arm::C1C23_4SG>(q, p);
    case Arm::K9_9SG: return launch_arm<Arm::K9_9SG>(q, p);
    case Arm::K9_18SG: return launch_arm<Arm::K9_18SG>(q, p);
    }
    throw std::invalid_argument("ink::nvgu_m1::launch: invalid arm");
}

#endif // INK_NVGU_M1_HOST_ONLY

} // namespace ink::nvgu_m1

#undef INK_NVGU_M1_UNROLL
#undef INK_NVGU_M1_NOUNROLL
