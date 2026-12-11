#pragma once
// attn_win_norm_once.hpp: Round 18 Rank #5 Tier-1 study header — normalize each window-attention probability ONCE
// in-place in existing SLM S before the P.V loop (namespace ink::awn).
//
// Motivation:
//   Both incumbent fused windowed attention kernels — fz::attn_win_fused<3, 3, CS> (WG=1024, saturated window >512)
//   and fz::attn_win_fused_short<512, CS> (WG=512, short window <=512) — store unnormalized exp(score - mx) in SLM
//   S[g * WG + key], then repeatedly compute S[g * WG + key] * iv[g] inside the P.V loop across every channel subgroup
//   (4x redundant multiplies at CS=2, 8x at CS=1, plus 3 live iv[GH] registers across P.V).
//
// Mechanism (ZERO extra VRAM, ZERO extra SLM):
//   After the incumbent inverse st[GH + g] = 1.0f / (tt + exp(sink - st[g])) is ready, every live key thread
//   (l < nk) normalizes its GH=3 head entries ONCE in-place in existing SLM S:
//       S[g * WG + l] = S[g * WG + l] * st[GH + g];
//   followed by a converged local barrier:
//       it.barrier(sycl::access::fence_space::local_space);
//   The P.V loop then reads pre-normalized S directly with zero iv[g] multiplies and zero iv[g] live registers.
//   Supports both independent arms:
//     - Arm::LONG_NORM  (WG=1024, CS in {1, 2}): general / saturated window (nk <= 1024), SLM <= incumbent (21,528 B at CS=2, 28,440 B at CS=1)
//     - Arm::SHORT_NORM (WG=512,  CS in {1, 2}): short window (nk <= 512), SLM == incumbent (11,928 B at CS=2, 15,768 B at CS=1)
//
// Bit-exactness contract (BOTH FMA and -DINK_NO_FMA; -fp-model=precise -ffp-contract=off):
//   - Exact same QK dot-product order (16-lane HV16 loads, ascending d0, ink::mac), scale, relative bias table add,
//     -INFINITY mask for l >= nk, subgroup max, ascending NS-part max fold, and fmax with sink.
//   - Exact same 128 lane-strided softmax chains (AW=128), SG16 xor butterfly (sg_sum), ascending 8-part fold, sink exp,
//     and FP32 reciprocal 1.0f / (tt + exp(sink - mx)).
//   - Exact same FP32 product S[g * WG + key] * iv[g] computed once instead of repeatedly inside P.V; P.V preserves
//     exact whole-block, whole-SG-in-partial-block, and edge-key paths, exact ink::mac order, ascending block fold,
//     exact sigmoid gate, and exact PeOut / pe_store 3-plane BF16 output (including zero-padding rows m..mp-1).
//
// Host-only mode: define INK_AWN_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are defined by this header.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef INK_AWN_HOST_ONLY
#include "live_plan.hpp"
#else
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::awn {

inline constexpr int G = 3;
inline constexpr int GH = 3;
inline constexpr int HD = 128;
inline constexpr int SG_SIZE = 16;
inline constexpr int AW = 128;       // ops::ATT_WG
inline constexpr int PVB = 128;      // fz::PVB
inline constexpr int WIN_MAX = 1024;
inline constexpr int WG_LONG = 1024;
inline constexpr int WG_SHORT = 512;
inline constexpr int NTOK_MAX = 8;
inline constexpr int NKVH_MAX = 256;
inline constexpr int EXT_MAX = 65536;
inline constexpr int POS_INT_MARGIN = WG_LONG + PVB; // prevents signed int overflow in lo+l, p-j, kb+PVB-1, g0+SG-1
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_HV16 = 32; // 16 x binary16 (sycl::vec<sycl::half, 16>)
inline constexpr size_t ALIGN_PE = alignof(uint16_t);

constexpr int safe_pos_margin(int wg) noexcept {
    const int inc_margin = (GH - 1) * wg;
    return POS_INT_MARGIN > inc_margin ? POS_INT_MARGIN : inc_margin;
}
constexpr int safe_pos_max(int wg) noexcept {
    return std::numeric_limits<int>::max() - safe_pos_margin(wg);
}

#ifdef INK_AWN_HOST_ONLY
using Half = uint16_t;
#else
using Half = sycl::half;
#endif

static_assert(sizeof(Half) == 2 && alignof(Half) == 2, "ink::awn::Half must be 2-byte sized and aligned");

enum class Arm : int {
    INCUMBENT = 0,
    LONG_NORM = 1,
    SHORT_NORM = 2,
};

constexpr bool arm_norm_ok(Arm a) noexcept { return a == Arm::LONG_NORM || a == Arm::SHORT_NORM; }
constexpr bool wg_ok(int wg) noexcept { return wg == WG_SHORT || wg == WG_LONG; }
constexpr bool cs_ok(int cs) noexcept { return cs == 1 || cs == 2; }
constexpr int arm_wg(Arm a) noexcept { return a == Arm::SHORT_NORM ? WG_SHORT : WG_LONG; }
constexpr int num_blocks_cap(int wg) noexcept { return wg / PVB + 1; }
constexpr int num_sgs(int wg) noexcept { return wg / SG_SIZE; }
constexpr int ch_per_split(int cs) noexcept { return HD / cs; }

constexpr size_t slm_floats(int wg, int cs) noexcept {
    return static_cast<size_t>(GH * HD) +
           static_cast<size_t>(GH * wg) +
           static_cast<size_t>(GH * num_blocks_cap(wg) * ch_per_split(cs)) +
           static_cast<size_t>(GH * num_sgs(wg)) +
           static_cast<size_t>(2 * GH);
}

constexpr size_t slm_bytes(int wg, int cs) noexcept { return slm_floats(wg, cs) * sizeof(float); }

constexpr bool km_mask_ok(int km) noexcept {
    if (km < 15) return false;
    const uint32_t u = static_cast<uint32_t>(km);
    return (u & (u + 1u)) == 0u;
}

inline const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::INCUMBENT: return "INCUMBENT";
    case Arm::LONG_NORM: return "LONG_NORM";
    case Arm::SHORT_NORM: return "SHORT_NORM";
    default: return "?";
    }
}

inline Arm parse_arm(const char *s, Arm def = Arm::LONG_NORM) {
    if (!s) return def;
    const std::string t(s);
    if (t == "0" || t == "INCUMBENT" || t == "incumbent") return Arm::INCUMBENT;
    if (t == "1" || t == "LONG_NORM" || t == "long_norm" || t == "long") return Arm::LONG_NORM;
    if (t == "2" || t == "SHORT_NORM" || t == "short_norm" || t == "short") return Arm::SHORT_NORM;
    throw std::invalid_argument("ink::awn: invalid arm '" + t + "'");
}

static_assert(slm_bytes(WG_SHORT, 2) == 11928, "ink::awn: SHORT_NORM CS=2 SLM budget mismatch");
static_assert(slm_bytes(WG_SHORT, 1) == 15768, "ink::awn: SHORT_NORM CS=1 SLM budget mismatch");
static_assert(slm_bytes(WG_LONG, 2) == 21528 && slm_bytes(WG_LONG, 2) <= 28440, "ink::awn: LONG_NORM CS=2 SLM exceeds incumbent");
static_assert(slm_bytes(WG_LONG, 1) == 28440, "ink::awn: LONG_NORM CS=1 SLM budget mismatch");

// ---- shared scalar arithmetic helpers --------------------------------------------------------------------------

inline float mac_f32(float acc, float a, float b) noexcept {
#ifndef INK_AWN_HOST_ONLY
    return ink::mac(acc, a, b);
#elif defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

inline float half_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 31u;
    const uint32_t man = h & 1023u;
    if (exp == 0u) {
        if (man == 0u) return std::bit_cast<float>(sign);
        const float v = std::ldexp(static_cast<float>(man), -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        if (man == 0u) return std::bit_cast<float>(sign | 0x7f800000u);
        // Quiet NaN preserving payload bits identically to IEEE binary16->binary32 conversion.
        return std::bit_cast<float>(sign | 0x7fc00000u | (man << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (man << 13));
}

inline uint16_t bf_rn_host(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf_f_host(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline void split3_host(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = bf_rn_host(x);
    const float r1 = x - bf_f_host(a);
    b = bf_rn_host(r1);
    c = bf_rn_host(r1 - bf_f_host(b));
}

inline void pe_store_host(const PeOut &o, int t, int k, float v) noexcept {
    const size_t ps = static_cast<size_t>(o.cols) * static_cast<size_t>(o.mp);
    const int tg = o.t0 + t;
    uint16_t a = 0, b = 0, c = 0;
    split3_host(v, a, b, c);
    const size_t at = pe_index(o.mp, tg, k);
    o.pe[at] = a;
    o.pe[ps + at] = b;
    o.pe[2 * ps + at] = c;
    if (tg == 0) {
        for (int u = o.m; u < o.mp; ++u) {
            const size_t z = pe_index(o.mp, u, k);
            o.pe[z] = 0;
            o.pe[ps + z] = 0;
            o.pe[2 * ps + z] = 0;
        }
    }
}

// ---- host validation & immutable Plan --------------------------------------------------------------------------

// Capacities default to 0 (never silently valid): callers must always supply explicit buffer extents.
struct Input {
    const float *Q = nullptr;
    const Half *K = nullptr;
    const float *tab = nullptr;
    const Half *Vt = nullptr;
    const float *sink = nullptr;
    const float *gate = nullptr;
    float *out = nullptr;
    PeOut pe{};
    int vld = 0;
    int pos0 = -1;
    int ntok = 0;
    int nh = 0;
    int nkvh = 0;
    int hd = 0;
    int ext = 0;
    int win = 0;
    float scale = 0.0f;
    int km = 0;
    bool skip = true;
    int cs = 2;
    Arm arm = Arm::LONG_NORM;
    size_t q_floats = 0;
    size_t k_halves = 0;
    size_t tab_floats = 0;
    size_t vt_halves = 0;
    size_t sink_floats = 0;
    size_t gate_floats = 0;
    size_t out_floats = 0;
    size_t pe_halfwords = 0;
};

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

inline bool mul3_ok(size_t a, size_t b, size_t c, size_t &out) noexcept {
    size_t ab = 0;
    return mul_ok(a, b, ab) && mul_ok(ab, c, out);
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

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::awn::Plan: ") + msg);
}

} // namespace detail

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Input &in) {
        detail::require(arm_norm_ok(in.arm), "arm must be LONG_NORM or SHORT_NORM");
        detail::require(cs_ok(in.cs), "cs must be 1 or 2");
        detail::require(in.hd == HD, "hd must be 128");
        detail::require(in.nkvh >= 1 && in.nkvh <= NKVH_MAX, "nkvh out of range [1, 256]");
        detail::require(in.nh == in.nkvh * G, "nh must equal nkvh * 3");
        detail::require(in.ntok >= 1 && in.ntok <= NTOK_MAX, "ntok out of range [1, 8]");
        detail::require(in.ext >= 1 && in.ext <= EXT_MAX, "ext out of range [1, 65536]");
        detail::require(in.win >= 1 && in.win <= WIN_MAX, "win out of range [1, 1024]");
        detail::require(in.pos0 >= 0, "pos0 must be non-negative");
        detail::require(std::isfinite(in.scale), "scale must be finite");
        detail::require(km_mask_ok(in.km), "km must be (power-of-two - 1) >= 15");
        detail::require(in.vld >= 16 && (in.vld % 16) == 0, "vld must be positive multiple of 16");

        const int wg = arm_wg(in.arm);
        const int64_t p_last64 = static_cast<int64_t>(in.pos0) + static_cast<int64_t>(in.ntok - 1);
        detail::require(p_last64 <= static_cast<int64_t>(safe_pos_max(wg)),
                        "pos0 + ntok - 1 exceeds safe int parity margin");
        const int p_last = static_cast<int>(p_last64);
        const int lo_min = std::max(0, in.pos0 - in.win + 1);
        const int lo_last = std::max(0, p_last - in.win + 1);
        const int nk_max = p_last - lo_last + 1;
        detail::require(nk_max >= 1 && nk_max <= wg, "row length exceeds arm work-group geometry");
        int nb_max = 0;
        for (int t = 0; t < in.ntok; ++t) {
            const int pt = in.pos0 + t;
            const int lot = std::max(0, pt - in.win + 1);
            const int nbt = pt / PVB - lot / PVB + 1;
            if (nbt > nb_max) nb_max = nbt;
        }
        detail::require(nb_max >= 1 && nb_max <= num_blocks_cap(wg), "PV block count exceeds work-group capacity");

        // Exact maximum ring slot touched by any row t in [0, ntok) and any live/clamped key j in [lo_min, p_last].
        const uint64_t span = static_cast<uint64_t>(p_last) - static_cast<uint64_t>(lo_min);
        const uint64_t lo_slot = static_cast<uint64_t>(lo_min & in.km);
        const uint64_t hi_slot = static_cast<uint64_t>(p_last & in.km);
        const uint64_t max_slot = (span >= static_cast<uint64_t>(in.km) || lo_slot > hi_slot)
                                      ? static_cast<uint64_t>(in.km)
                                      : hi_slot;
        const uint64_t need_slots64 = max_slot + 1u;
        detail::require(need_slots64 <= static_cast<uint64_t>(in.vld), "vld smaller than accessed key/value slot extent");
        detail::require(need_slots64 <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()), "need_slots overflow");
        const size_t need_slots = static_cast<size_t>(need_slots64);

        detail::require(in.Q != nullptr, "null Q");
        detail::require(in.K != nullptr, "null K");
        detail::require(in.tab != nullptr, "null tab");
        detail::require(in.Vt != nullptr, "null Vt");
        detail::require(in.sink != nullptr, "null sink");
        detail::require(in.gate != nullptr, "null gate");
        detail::require(in.out != nullptr, "null out");

        detail::require(detail::aligned_ok(in.Q, ALIGN_F32), "Q not 4-byte aligned");
        detail::require(detail::aligned_ok(in.K, ALIGN_HV16), "K not 32-byte aligned for HV16 loads");
        detail::require(detail::aligned_ok(in.tab, ALIGN_F32), "tab not 4-byte aligned");
        detail::require(detail::aligned_ok(in.Vt, ALIGN_HV16), "Vt not 32-byte aligned for HV16 loads");
        detail::require(detail::aligned_ok(in.sink, ALIGN_F32), "sink not 4-byte aligned");
        detail::require(detail::aligned_ok(in.gate, ALIGN_F32), "gate not 4-byte aligned");
        detail::require(detail::aligned_ok(in.out, ALIGN_F32), "out not 4-byte aligned");

        size_t q_need = 0, k_need = 0, tab_need = 0, vt_need = 0, sink_need = 0, gate_need = 0, out_need = 0;
        detail::require(detail::mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), static_cast<size_t>(HD), q_need),
                        "Q element count overflow");
        detail::require(detail::mul3_ok(need_slots, static_cast<size_t>(in.nkvh), static_cast<size_t>(HD), k_need),
                        "K element count overflow");
        detail::require(detail::mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), static_cast<size_t>(in.ext), tab_need),
                        "tab element count overflow");
        detail::require(detail::mul3_ok(static_cast<size_t>(in.nkvh), static_cast<size_t>(HD), static_cast<size_t>(in.vld), vt_need),
                        "Vt element count overflow");
        detail::require(detail::mul_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), sink_need),
                        "sink element count overflow");
        gate_need = q_need;
        out_need = q_need;

        detail::require(in.q_floats >= q_need, "q_floats capacity insufficient");
        detail::require(in.k_halves >= k_need, "k_halves capacity insufficient");
        detail::require(in.tab_floats >= tab_need, "tab_floats capacity insufficient");
        detail::require(in.vt_halves >= vt_need, "vt_halves capacity insufficient");
        detail::require(in.sink_floats >= sink_need, "sink_floats capacity insufficient");
        detail::require(in.gate_floats >= gate_need, "gate_floats capacity insufficient");
        detail::require(in.out_floats >= out_need, "out_floats capacity insufficient");

        size_t q_bytes = 0, k_bytes = 0, tab_bytes = 0, vt_bytes = 0, sink_bytes = 0, gate_bytes = 0, out_bytes = 0;
        detail::require(detail::mul_ok(q_need, sizeof(float), q_bytes), "Q byte size overflow");
        detail::require(detail::mul_ok(k_need, sizeof(Half), k_bytes), "K byte size overflow");
        detail::require(detail::mul_ok(tab_need, sizeof(float), tab_bytes), "tab byte size overflow");
        detail::require(detail::mul_ok(vt_need, sizeof(Half), vt_bytes), "Vt byte size overflow");
        detail::require(detail::mul_ok(sink_need, sizeof(float), sink_bytes), "sink byte size overflow");
        detail::require(detail::mul_ok(gate_need, sizeof(float), gate_bytes), "gate byte size overflow");
        detail::require(detail::mul_ok(out_need, sizeof(float), out_bytes), "out byte size overflow");

        detail::require(detail::range_ok(in.Q, q_bytes), "Q address range overflow");
        detail::require(detail::range_ok(in.K, k_bytes), "K address range overflow");
        detail::require(detail::range_ok(in.tab, tab_bytes), "tab address range overflow");
        detail::require(detail::range_ok(in.Vt, vt_bytes), "Vt address range overflow");
        detail::require(detail::range_ok(in.sink, sink_bytes), "sink address range overflow");
        detail::require(detail::range_ok(in.gate, gate_bytes), "gate address range overflow");
        detail::require(detail::range_ok(in.out, out_bytes), "out address range overflow");

        size_t pe_bytes = 0;
        if (in.pe.pe != nullptr) {
            detail::require(detail::aligned_ok(in.pe.pe, ALIGN_PE), "pe.pe not 2-byte aligned");
            detail::require(in.pe.t0 == 0 && in.pe.m == in.ntok && pe_shape_ok(in.pe, in.ntok, in.nh * HD),
                            "PeOut shape invalid for single-sequence launch");
            size_t pe_need = 0;
            detail::require(detail::mul3_ok(static_cast<size_t>(3), static_cast<size_t>(in.pe.cols),
                                            static_cast<size_t>(in.pe.mp), pe_need),
                            "PeOut element count overflow");
            detail::require(in.pe_halfwords >= pe_need, "pe_halfwords capacity insufficient");
            detail::require(detail::mul_ok(pe_need, sizeof(uint16_t), pe_bytes), "PeOut byte size overflow");
            detail::require(detail::range_ok(in.pe.pe, pe_bytes), "PeOut address range overflow");
        }

        // Strict output disjointness: out and optional pe.pe must not overlap each other or any read-only input.
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.Q, q_bytes), "out overlaps Q");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.K, k_bytes), "out overlaps K");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.tab, tab_bytes), "out overlaps tab");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.Vt, vt_bytes), "out overlaps Vt");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.sink, sink_bytes), "out overlaps sink");
        detail::require(!detail::ranges_overlap(in.out, out_bytes, in.gate, gate_bytes), "out overlaps gate");
        if (in.pe.pe != nullptr) {
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.out, out_bytes), "pe overlaps out");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.Q, q_bytes), "pe overlaps Q");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.K, k_bytes), "pe overlaps K");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.tab, tab_bytes), "pe overlaps tab");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.Vt, vt_bytes), "pe overlaps Vt");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.sink, sink_bytes), "pe overlaps sink");
            detail::require(!detail::ranges_overlap(in.pe.pe, pe_bytes, in.gate, gate_bytes), "pe overlaps gate");
        }

        size_t total_wgs = 0, total_items = 0;
        detail::require(detail::mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nkvh),
                                        static_cast<size_t>(in.cs), total_wgs),
                        "work-group count overflow");
        detail::require(total_wgs <= static_cast<size_t>(std::numeric_limits<int>::max()), "work-group count exceeds INT_MAX");
        detail::require(detail::mul_ok(total_wgs, static_cast<size_t>(wg), total_items), "nd_range global size overflow");

        return Plan(in, wg, nk_max, nb_max, need_slots, total_wgs);
    }

    const float *Q() const noexcept { return in_.Q; }
    const Half *K() const noexcept { return in_.K; }
    const float *tab() const noexcept { return in_.tab; }
    const Half *Vt() const noexcept { return in_.Vt; }
    const float *sink() const noexcept { return in_.sink; }
    const float *gate() const noexcept { return in_.gate; }
    float *out() const noexcept { return in_.out; }
    PeOut pe() const noexcept { return in_.pe; }
    int vld() const noexcept { return in_.vld; }
    int pos0() const noexcept { return in_.pos0; }
    int ntok() const noexcept { return in_.ntok; }
    int nh() const noexcept { return in_.nh; }
    int nkvh() const noexcept { return in_.nkvh; }
    int hd() const noexcept { return in_.hd; }
    int ext() const noexcept { return in_.ext; }
    int win() const noexcept { return in_.win; }
    float scale() const noexcept { return in_.scale; }
    int km() const noexcept { return in_.km; }
    bool skip() const noexcept { return in_.skip; }
    int cs() const noexcept { return in_.cs; }
    Arm arm() const noexcept { return in_.arm; }
    int wg() const noexcept { return wg_; }
    int nk_max() const noexcept { return nk_max_; }
    int nb_max() const noexcept { return nb_max_; }
    size_t need_slots() const noexcept { return need_slots_; }
    size_t total_wgs() const noexcept { return total_wgs_; }
    bool valid() const noexcept { return valid_; }

private:
    Input in_{};
    int wg_ = 0;
    int nk_max_ = 0;
    int nb_max_ = 0;
    size_t need_slots_ = 0;
    size_t total_wgs_ = 0;
    bool valid_ = false;

    Plan(const Input &in, int wg, int nk_max, int nb_max, size_t need_slots, size_t total_wgs) noexcept
        : in_(in), wg_(wg), nk_max_(nk_max), nb_max_(nb_max), need_slots_(need_slots), total_wgs_(total_wgs), valid_(true) {}
};

// ---- host-executable kernel model (exact SLM lifecycle, normalize-once phase, and P.V branches) ----------------

#ifdef INK_AWN_HOST_ONLY

inline void sg_xor_sum_host(float v[SG_SIZE]) noexcept {
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        float prev[SG_SIZE];
        for (int lane = 0; lane < SG_SIZE; ++lane) prev[lane] = v[lane];
        for (int lane = 0; lane < SG_SIZE; ++lane) v[lane] = prev[lane] + prev[lane ^ o];
    }
}

inline void eval_host(const Plan &plan) {
    detail::require(plan.valid(), "eval_host: invalid plan");
    const int wg = plan.wg();
    const int cs_total = plan.cs();
    const int nb_cap = num_blocks_cap(wg);
    const int ns = num_sgs(wg);
    const int ch = ch_per_split(cs_total);
    const float slm_poison = std::bit_cast<float>(0x7fc0deadu);

    std::vector<float> qs(static_cast<size_t>(GH * HD));
    std::vector<float> S(static_cast<size_t>(GH * wg));
    std::vector<float> part(static_cast<size_t>(GH * nb_cap * ch));
    std::vector<float> red(static_cast<size_t>(GH * ns));
    std::array<float, 2 * GH> st{};

    for (size_t gq = 0; gq < plan.total_wgs(); ++gq) {
        const int cs = static_cast<int>(gq % static_cast<size_t>(cs_total));
        const int grp = static_cast<int>(gq / static_cast<size_t>(cs_total));
        const int t = grp / plan.nkvh();
        const int kvh = grp % plan.nkvh();
        const int p = plan.pos0() + t;
        const int lo = std::max(0, p - plan.win() + 1);
        const int nk = p - lo + 1;
        const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(plan.nh()) + static_cast<size_t>(kvh) * G;

        // Poison all SLM before each work-group to catch any uninitialized or out-of-bounds SLM read.
        std::fill(qs.begin(), qs.end(), slm_poison);
        std::fill(S.begin(), S.end(), slm_poison);
        std::fill(part.begin(), part.end(), slm_poison);
        std::fill(red.begin(), red.end(), slm_poison);
        st.fill(slm_poison);

        // Phase 1: Q -> qs[GH * HD]
        for (int l = 0; l < GH * HD; ++l) qs[static_cast<size_t>(l)] = plan.Q()[row0 * HD + static_cast<size_t>(l)];

        // Phase 2: scores + per-SG maxima
        for (int sgi = 0; sgi < ns; ++sgi) {
            bool any_in = false;
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                if (sgi * SG_SIZE + lane < nk) any_in = true;
            }
            float sg_max[GH];
            for (int g = 0; g < GH; ++g) sg_max[g] = -INFINITY;
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int l = sgi * SG_SIZE + lane;
                const int j = lo + l;
                const bool in = l < nk;
                float sc[GH] = {0.0f, 0.0f, 0.0f};
                if (!plan.skip() || any_in) {
                    const uint16_t *kr = plan.K() +
                                         static_cast<size_t>((in ? j : p) & plan.km()) * static_cast<size_t>(plan.nkvh()) * HD +
                                         static_cast<size_t>(kvh) * HD;
                    for (int d0 = 0; d0 < HD; d0 += SG_SIZE) {
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float kf = half_bits_to_f32(kr[d0 + u]);
                            for (int g = 0; g < GH; ++g) {
                                sc[g] = mac_f32(sc[g], qs[static_cast<size_t>(g * HD + d0 + u)], kf);
                            }
                        }
                    }
                }
                const int dist = p - j;
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * plan.scale();
                    if (in && dist < plan.ext()) {
                        v = v + plan.tab()[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(plan.ext()) +
                                           static_cast<size_t>(dist)];
                    }
                    v = in ? v : -INFINITY;
                    S[static_cast<size_t>(g * wg + l)] = v;
                    sg_max[g] = (lane == 0) ? v : std::fmax(sg_max[g], v);
                }
            }
            for (int g = 0; g < GH; ++g) red[static_cast<size_t>(g * ns + sgi)] = sg_max[g];
        }

        // Phase 3: row maxima + sink
        for (int g = 0; g < GH; ++g) {
            float mx = -INFINITY;
            for (int i = 0; i < ns; ++i) mx = std::fmax(mx, red[static_cast<size_t>(g * ns + i)]);
            st[static_cast<size_t>(g)] = std::fmax(mx, plan.sink()[row0 + static_cast<size_t>(g)]);
        }

        // Phase 4: 128 lane-strided softmax exp + SG16 xor butterfly
        for (int g = 0; g < GH; ++g) {
            const float mx = st[static_cast<size_t>(g)];
            for (int s = 0; s < AW / SG_SIZE; ++s) {
                float sgv[SG_SIZE];
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int a = s * SG_SIZE + lane;
                    float acc = 0.0f;
                    for (int i = a; i < nk; i += AW) {
                        const float e = std::exp(S[static_cast<size_t>(g * wg + i)] - mx);
                        S[static_cast<size_t>(g * wg + i)] = e;
                        acc += e;
                    }
                    sgv[lane] = acc;
                }
                sg_xor_sum_host(sgv);
                red[static_cast<size_t>(g * ns + s)] = sgv[0];
            }
        }

        // Phase 5: ascending 8-part fold + sink exp + exact inverse
        for (int g = 0; g < GH; ++g) {
            float tt = 0.0f;
            for (int i = 0; i < AW / SG_SIZE; ++i) tt += red[static_cast<size_t>(g * ns + i)];
            st[static_cast<size_t>(GH + g)] =
                1.0f / (tt + std::exp(plan.sink()[row0 + static_cast<size_t>(g)] - st[static_cast<size_t>(g)]));
        }

        // Phase 6 (NEW): normalize each live head/key entry ONCE in-place in existing SLM S.
        for (int l = 0; l < nk; ++l) {
            float iv[GH];
            for (int g = 0; g < GH; ++g) iv[g] = st[static_cast<size_t>(GH + g)];
            for (int g = 0; g < GH; ++g) {
                const size_t idx = static_cast<size_t>(g * wg + l);
                S[idx] = S[idx] * iv[g];
            }
        }

        // Phase 7: P.V reading pre-normalized S directly (zero iv multiplies!)
        const int nb = p / PVB - lo / PVB + 1;
        auto run_block = [&](int bi, int lc) {
            const int c = cs * ch + lc;
            const int kb = (lo / PVB + bi) * PVB;
            const int ja = std::max(lo, kb);
            const int jb = std::min(p, kb + PVB - 1);
            const uint16_t *vr = plan.Vt() + static_cast<size_t>(kvh * HD + c) * static_cast<size_t>(plan.vld());
            float acc[GH] = {0.0f, 0.0f, 0.0f};
            if (ja == kb && jb == kb + PVB - 1) {
                for (int j0 = 0; j0 < PVB; j0 += SG_SIZE) {
                    const uint16_t *vp = vr + ((kb + j0) & plan.km());
                    const int rel0 = (kb - lo) + j0;
                    float pv[GH][SG_SIZE];
                    for (int g = 0; g < GH; ++g) {
                        for (int lane = 0; lane < SG_SIZE; ++lane) {
                            pv[g][lane] = S[static_cast<size_t>(g * wg + (rel0 + lane))];
                        }
                    }
                    for (int u = 0; u < SG_SIZE; ++u) {
                        const float vf = half_bits_to_f32(vp[u]);
                        for (int g = 0; g < GH; ++g) acc[g] = mac_f32(acc[g], pv[g][u], vf);
                    }
                }
            } else if (ja <= jb) {
                for (int j0 = (ja - kb) & ~(SG_SIZE - 1); kb + j0 <= jb; j0 += SG_SIZE) {
                    const int g0 = kb + j0;
                    if (g0 >= ja && g0 + SG_SIZE - 1 <= jb) {
                        const uint16_t *vp = vr + (g0 & plan.km());
                        const int rel0 = g0 - lo;
                        float pv[GH][SG_SIZE];
                        for (int g = 0; g < GH; ++g) {
                            for (int lane = 0; lane < SG_SIZE; ++lane) {
                                pv[g][lane] = S[static_cast<size_t>(g * wg + (rel0 + lane))];
                            }
                        }
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float vf = half_bits_to_f32(vp[u]);
                            for (int g = 0; g < GH; ++g) acc[g] = mac_f32(acc[g], pv[g][u], vf);
                        }
                    } else {
                        for (int j = std::max(ja, g0); j <= std::min(jb, g0 + SG_SIZE - 1); ++j) {
                            const float vf = half_bits_to_f32(vr[j & plan.km()]);
                            const int rel = j - lo;
                            for (int g = 0; g < GH; ++g) {
                                acc[g] = mac_f32(acc[g], S[static_cast<size_t>(g * wg + rel)], vf);
                            }
                        }
                    }
                }
            }
            for (int g = 0; g < GH; ++g) {
                part[static_cast<size_t>((g * nb_cap + bi) * ch + lc)] = acc[g];
            }
        };
        const int active_pv = std::min(nb, nb_cap - 1) * ch;
        for (int l = 0; l < active_pv; ++l) {
            const int bi = l / ch;
            const int lc = l % ch;
            run_block(bi, lc);
            if (nb == nb_cap && bi == 0) run_block(nb_cap - 1, lc);
        }

        // Phase 8: ascending block fold + sigmoid gate + out & optional PeOut stores
        for (int l = 0; l < GH * ch; ++l) {
            const int g = l / ch;
            const int lc = l % ch;
            const int c = cs * ch + lc;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) {
                acc += part[static_cast<size_t>((g * nb_cap + bi) * ch + lc)];
            }
            const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(c);
            const float v = acc * (1.0f / (1.0f + std::exp(-plan.gate()[i])));
            plan.out()[i] = v;
            if (plan.pe().pe) {
                pe_store_host(plan.pe(), t, static_cast<int>(i - static_cast<size_t>(t) * static_cast<size_t>(plan.nh()) * HD), v);
            }
        }
    }
}

#else // Device SYCL kernels & launchers

static_assert(SG_SIZE == SG, "ink::awn: SG_SIZE disagrees with ink::SG");
static_assert(AW == ops::ATT_WG, "ink::awn: AW disagrees with ink::ops::ATT_WG");
static_assert(PVB == fz::PVB, "ink::awn: PVB disagrees with ink::fz::PVB");

template <int WG, int CS>
struct AttnWinNormK {
    static_assert(wg_ok(WG), "AttnWinNormK: WG must be 512 or 1024");
    static_assert(cs_ok(CS), "AttnWinNormK: CS must be 1 or 2");
    static constexpr int NB = num_blocks_cap(WG);
    static constexpr int NS = num_sgs(WG);
    static constexpr int CH = ch_per_split(CS);
    static_assert(GH * AW <= WG && GH * HD <= WG && GH * CH <= WG && CH % SG == 0 && (NB - 1) * CH <= WG,
                  "AttnWinNormK: work-group geometry invariant failed");

    const float *Q;
    const sycl::half *K;
    const float *tab;
    const sycl::half *Vt;
    const float *sink;
    const float *gate;
    float *out;
    PeOut pe;
    int vld;
    int pos0;
    int nh;
    int nkvh;
    int ext;
    int win;
    int km;
    float scale;
    bool skip;
    sycl::local_accessor<float, 1> qs;
    sycl::local_accessor<float, 1> S;
    sycl::local_accessor<float, 1> part;
    sycl::local_accessor<float, 1> red;
    sycl::local_accessor<float, 1> st;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        using HV16 = sycl::vec<sycl::half, 16>;
        auto sg = it.get_sub_group();
        const int gq = static_cast<int>(it.get_group(0));
        const int cs = gq % CS;
        const int grp = gq / CS;
        const int t = grp / nkvh;
        const int kvh = grp % nkvh;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int l = sgi * SG + lane;

        const int p = pos0 + t;
        const int lo = sycl::max(0, p - win + 1);
        const int nk = p - lo + 1;
        const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(kvh) * G;

        const float *Qg = gptr(Q);
        const sycl::half *Kg = gptr(K);
        const float *tabg = gptr(tab);
        const sycl::half *Vtg = gptr(Vt);
        const float *sinkg = gptr(sink);
        const float *gateg = gptr(gate);
        float *outg = gptr(out);

        // Phase 1: Q -> SLM qs[GH * HD]
        if (l < GH * HD) qs[l] = Qg[row0 * HD + static_cast<size_t>(l)];
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 2: scores (thread l = key lo + l) + per-SG maxima
        {
            const int j = lo + l;
            const bool in = l < nk;
            float sc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) sc[g] = 0.0f;
            if (!skip || sycl::any_of_group(sg, in)) {
                const sycl::half *kr = Kg +
                                       static_cast<size_t>((in ? j : p) & km) * static_cast<size_t>(nkvh) * HD +
                                       static_cast<size_t>(kvh) * HD;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const HV16 kk = *reinterpret_cast<const HV16 *>(kr + d0);
                    float qv[GH];
#pragma unroll
                    for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float kf = static_cast<float>(kk[u]);
#pragma unroll
                        for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                    }
                }
            }
            const int dist = p - j;
#pragma unroll
            for (int g = 0; g < GH; ++g) {
                float v = sc[g] * scale;
                if (in && dist < ext) {
                    v = v + tabg[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(ext) + static_cast<size_t>(dist)];
                }
                v = in ? v : -INFINITY;
                S[g * WG + l] = v;
                const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                if (lane == 0) red[g * NS + sgi] = m;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 3: row maxima across NS sub-groups + sink
        if (l < GH) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, sinkg[row0 + static_cast<size_t>(l)]);
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 4: softmax exponentials + 128 lane-strided sums + SG16 xor butterfly
        if (l < GH * AW) {
            const int g = l / AW;
            const int a = l % AW;
            const float mx = st[g];
            float acc = 0.0f;
            for (int i = a; i < nk; i += AW) {
                const float e = sycl::exp(S[g * WG + i] - mx);
                S[g * WG + i] = e;
                acc += e;
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) red[g * NS + a / SG] = acc;
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 5: ascending 8-part fold + sink exp + exact FP32 reciprocal
        if (l < GH) {
            float tt = 0.0f;
            for (int i = 0; i < AW / SG; ++i) tt += red[l * NS + i];
            st[GH + l] = 1.0f / (tt + sycl::exp(sinkg[row0 + static_cast<size_t>(l)] - st[l]));
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 6: normalize each live head/key probability ONCE in-place in existing SLM S.
        if (l < nk) {
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
#pragma unroll
            for (int g = 0; g < GH; ++g) S[g * WG + l] = S[g * WG + l] * iv[g];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 7: P.V block parts reading pre-normalized S directly (zero iv[g] multiplies in P.V).
        const int nb = p / PVB - lo / PVB + 1;
        auto block = [&](int bi, int lc) {
            const int c = cs * CH + lc;
            const int kb = (lo / PVB + bi) * PVB;
            const int ja = sycl::max(lo, kb);
            const int jb = sycl::min(p, kb + PVB - 1);
            const sycl::half *vr = Vtg + static_cast<size_t>(kvh * HD + c) * static_cast<size_t>(vld);
            float acc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) acc[g] = 0.0f;
            if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
                for (int j0 = 0; j0 < PVB; j0 += SG) {
                    const HV16 vv = *reinterpret_cast<const HV16 *>(vr + ((kb + j0) & km));
                    const int rel = (kb - lo) + j0 + lane;
                    float pv[GH];
#pragma unroll
                    for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + rel];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float vf = static_cast<float>(vv[u]);
#pragma unroll
                        for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                    }
                }
            } else if (ja <= jb) {
                for (int j0 = (ja - kb) & ~(SG - 1); kb + j0 <= jb; j0 += SG) {
                    const int g0 = kb + j0;
                    if (g0 >= ja && g0 + SG - 1 <= jb) {
                        const HV16 vv = *reinterpret_cast<const HV16 *>(vr + (g0 & km));
                        const int rel = (g0 - lo) + lane;
                        float pv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + rel];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float vf = static_cast<float>(vv[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                        }
                    } else {
                        for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                            const float vf = static_cast<float>(vr[j & km]);
                            const int rel = j - lo;
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], S[g * WG + rel], vf);
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GH; ++g) part[(g * NB + bi) * CH + lc] = acc[g];
        };
        if (l < sycl::min(nb, NB - 1) * CH) {
            const int bi = l / CH;
            const int lc = l % CH;
            block(bi, lc);
            if (nb == NB && bi == 0) block(NB - 1, lc);
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 8: ascending block fold + sigmoid gate + out & optional PeOut stores
        if (l < GH * CH) {
            const int g = l / CH;
            const int lc = l % CH;
            const int c = cs * CH + lc;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + lc];
            const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(c);
            const float v = acc * (1.0f / (1.0f + sycl::exp(-gateg[i])));
            outg[i] = v;
            if (pe.pe) {
                PeOut pg = pe;
                pg.pe = gptr(pe.pe);
                pe_store(pg, t, static_cast<int>(i - static_cast<size_t>(t) * static_cast<size_t>(nh) * HD), v);
            }
        }
    }
};

template <int WG, int CS>
inline sycl::event launch_geom(sycl::queue &q, const Plan &plan) {
    static_assert(wg_ok(WG), "ink::awn::launch_geom: WG must be 512 or 1024");
    static_assert(cs_ok(CS), "ink::awn::launch_geom: CS must be 1 or 2");
    detail::require(plan.valid(), "launch_geom: invalid plan");
    detail::require(plan.wg() == WG, "launch_geom: plan.wg() disagrees with template WG");
    detail::require(plan.cs() == CS, "launch_geom: plan.cs() disagrees with template CS");

    constexpr int NB = num_blocks_cap(WG);
    constexpr int NS = num_sgs(WG);
    constexpr int CH = ch_per_split(CS);
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WG)),
                               sycl::range<1>(static_cast<size_t>(WG)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(static_cast<size_t>(GH * HD), h);
        sycl::local_accessor<float, 1> S(static_cast<size_t>(GH * WG), h);
        sycl::local_accessor<float, 1> part(static_cast<size_t>(GH * NB * CH), h);
        sycl::local_accessor<float, 1> red(static_cast<size_t>(GH * NS), h);
        sycl::local_accessor<float, 1> st(static_cast<size_t>(2 * GH), h);
        h.parallel_for(nr, AttnWinNormK<WG, CS>{
                               plan.Q(), plan.K(), plan.tab(), plan.Vt(), plan.sink(), plan.gate(), plan.out(),
                               plan.pe(), plan.vld(), plan.pos0(), plan.nh(), plan.nkvh(), plan.ext(), plan.win(),
                               plan.km(), plan.scale(), plan.skip(), qs, S, part, red, st});
    });
}

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &plan) {
    detail::require(plan.valid(), "launch: invalid plan");
    if (plan.wg() == WG_LONG) {
        if (plan.cs() == 2) return launch_geom<WG_LONG, 2>(q, plan);
        return launch_geom<WG_LONG, 1>(q, plan);
    }
    if (plan.wg() == WG_SHORT) {
        if (plan.cs() == 2) return launch_geom<WG_SHORT, 2>(q, plan);
        return launch_geom<WG_SHORT, 1>(q, plan);
    }
    throw std::invalid_argument("ink::awn::launch: unsupported geometry");
}

#endif // INK_AWN_HOST_ONLY

} // namespace ink::awn
