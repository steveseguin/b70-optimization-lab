#pragma once
// tp_down_combine.hpp: Win #55B — Fused M=1 moe_down + tp2_combine (TP=2 & TP=4 decode, namespace ink::tpdc).
//
// Eliminates ALL 48 separate tp2_combine (TP2LocalCombineFlatK) launches and all 73.7 KB/app yk[8][E] DRAM
// round-trips at M=1 on TP=2 and TP=4 (40 NVFP4 apps + 8 XQ apps = 48/48 apps):
//   - Kernel 1: XDownCombineNvfp4K<ALLOW_NS4> (NVFP4 SEP_PACK, nff_loc in {256, 320, 576, 1152}, E=2304):
//       144 WGs x 8 SG16s (128 work-items/WG), grf_size<128>, 512 B SLM (float[8][16]), 1 local-space barrier.
//       SG k computes slot k via nvsp::plain_body<Arm::SEP_PACK, ALLOW_NS4> (ALLOW_NS4=false when nff%128==0,
//       ALLOW_NS4=true for 64-aligned ns=4 tails 320/576), stores to SLM, barriers once, then SG 0 performs the
//       exact TP2LocalCombineFlatK ascending k=0..7 weighted combine directly into y_out[E].
//   - Kernel 2: XDownCombineXqK<F> (layers 20-23 Q5_0 / IQ4_NL, nff_loc in {256, 320, 576, 1152}, E=2304):
//       144 WGs x 8 SG16s (128 work-items/WG), grf_size<128>, 512 B handoff + LUT SLM (<= 4,608 B), 2 local-space
//       barriers. SG k runs exact xqd::XFullQD<F, 1, 5, 2> body (including explicit sycl::fma(s, c, gs) even under
//       -DINK_NO_FMA), stores to SLM, barriers once, then SG 0 performs exact TP2LocalCombineFlatK combine -> y_out[E].
//
// Supports BOTH:
//   - n_ff-split TP (e_lo=0, e_hi=128, sloc=nullptr -> hp_row=k, 0 sloc loads), AND
//   - expert-split TP (e_lo, e_hi, optional compacted sloc != nullptr -> skips off-card SGs before any DRAM read!).
//
// Numerical contract (0-ULP bit-exact in BOTH FMA and -DINK_NO_FMA):
//   - Exact match to nvsp::XDownOnlyS + tp2m::TP2LocalCombineFlatK (NVFP4) and
//     xqd::full1<1, 5> + tp2m::TP2LocalCombineFlatK (XQ), including 0-active (+0.0f), 1-active (-0.0f preserved!),
//     and arbitrary 2..8 active slots in strict ascending k=0..7 order.
//
// Build switches (zero macro leakage):
//   -DINK_TPDC_HOST_ONLY : pure host C++20 (no SYCL) for Tier-0 ASan+UBSan verification.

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

#if defined(INK_TPDC_HOST_ONLY) && !defined(INK_NVSP_HOST_ONLY)
#define INK_NVSP_HOST_ONLY 1
#define INK_TPDC_OWNS_NVSP_HOST 1
#endif
#if defined(INK_TPDC_HOST_ONLY) && !defined(INK_XQDT_HOST_ONLY)
#define INK_XQDT_HOST_ONLY 1
#define INK_TPDC_OWNS_XQDT_HOST 1
#endif

#include "xmx_nvfp4_scale_pack.hpp"
#include "xmx_q_down_tail.hpp"

#ifdef INK_TPDC_OWNS_NVSP_HOST
#undef INK_NVSP_HOST_ONLY
#undef INK_TPDC_OWNS_NVSP_HOST
#endif
#ifdef INK_TPDC_OWNS_XQDT_HOST
#undef INK_XQDT_HOST_ONLY
#undef INK_TPDC_OWNS_XQDT_HOST
#endif

#ifndef INK_TPDC_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#if defined(__clang__)
#define INK_TPDC_UNROLL _Pragma("unroll")
#else
#define INK_TPDC_UNROLL
#endif

namespace ink::tpdc {

inline constexpr int NU = 8;                     // routed expert slots for M=1
inline constexpr int STRIP = 16;                 // output channels per work-group (one SG16)
inline constexpr int SG_SIZE = 16;               // Intel Xe2 sub-group width
inline constexpr int WG_SG = NU;                 // 8 SG16s per work-group
inline constexpr int WG_ITEMS = WG_SG * SG_SIZE; // 128 work-items per work-group
inline constexpr int GRF = 128;                  // 0 B spill / 0 B private register target
inline constexpr int NE_GLOBAL_MAX = 128;        // Inkling-2 max experts
inline constexpr int E_MIN = 16;
inline constexpr int E_MAX = 16384;
inline constexpr int NFF_MIN = 64;
inline constexpr int NFF_MAX = 4096;
inline constexpr size_t HANDOFF_FLOATS = (size_t)NU * (size_t)STRIP; // 128 floats = 512 B SLM

constexpr bool nvfp4_needs_ns4(int nff) noexcept { return (nff % 128) != 0; }
constexpr int groups_for_e(int E) noexcept { return E / STRIP; }
constexpr size_t handoff_index(int k, int ln) noexcept { return (size_t)k * (size_t)STRIP + (size_t)ln; }
// Singleton M=1 sloc validation: non-negative, row-in-tile low nibble == 0, and tile/row index < hp_rows.
constexpr bool sloc_singleton_ok(int loc, int hp_rows) noexcept {
    return loc >= 0 && (loc & 15) == 0 && (loc >> 4) < hp_rows;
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
    if (!cond) throw std::invalid_argument(std::string("ink::tpdc: ") + what);
}

#ifdef INK_TPDC_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
#endif

} // namespace detail

// Exact scalar combine matching tp2m::TP2LocalCombineFlatK bit-for-bit across 0..8 active slots,
// preserving +0.0f on 0 active slots and -0.0f on 1 active slot (identical in FMA and -DINK_NO_FMA).
inline float combine_slots_f32(const float yv[NU], const int32_t ids[NU], const int32_t *sloc,
                               const float wts[NU], const float *escale,
                               int e_lo, int e_hi, int hp_rows) noexcept {
    const bool has_es = (escale != nullptr);
    float acc = 0.0f;
    bool any = false;
    for (int j = 0; j < NU; ++j) {
        const int ej = ids[j];
        const int lj = sloc ? sloc[j] : (j << 4);
        if (!sloc_singleton_ok(lj, hp_rows) || ej < e_lo || ej >= e_hi) continue;
        float v = yv[j];
        if (has_es) v = detail::mul_f32(v, escale[ej]);
        v = detail::mul_f32(v, wts[j]);
        acc = any ? detail::add_f32(acc, v) : v;
        any = true;
    }
    return acc;
}

// ---- Plan 1: Immutable Fail-Closed NVFP4 Fused M=1 Down + Local Combine Plan -----------------------------------

struct Nvfp4Spec {
    nvsp::CertView cert{};         // SEP_PACK certified down tensor: rows == E, cols == nff, ne == e_hi - e_lo
    int E = 0;                     // output channels (multiple of 16 in [16, 16384])
    int nff = 0;                   // local intermediate width (multiple of 64 in [64, 4096])
    int ne_global = NE_GLOBAL_MAX; // global expert count (1..128)
    int e_lo = 0;                  // inclusive local expert start in [0, ne_global)
    int e_hi = 0;                  // exclusive local expert end in (e_lo, ne_global]
    const uint16_t *Hp = nullptr;  // 3-plane BF16 activations [3][hpp], row hp_row at Hp + hp_row * nff
    size_t hpp = 0;                // uint16_t plane stride (>= hp_rows * nff)
    size_t hp_cap = 0;             // total uint16_t capacity (>= 3 * hpp)
    int hp_rows = 0;               // valid rows in Hp (>= NU)
    const int32_t *ids = nullptr;  // [NU] global routed expert IDs
    size_t ids_cap = 0;
    const int32_t *sloc = nullptr; // optional [NU] slot-to-tile/row map (nullptr -> hp_row = k)
    size_t sloc_cap = 0;
    const float *wts = nullptr;    // [NU] router weights
    size_t wts_cap = 0;
    const float *escale = nullptr; // optional [ne_global] global down_s scales (indexed by global ids[j])
    size_t escale_cap = 0;
    float *y_out = nullptr;        // [E] combined local partial output (tp2_y_local)
    size_t y_out_cap = 0;
};

class Nvfp4Plan {
  public:
    Nvfp4Plan() = delete;
    Nvfp4Plan(const Nvfp4Plan &) = default;
    Nvfp4Plan(Nvfp4Plan &&) = default;
    Nvfp4Plan &operator=(const Nvfp4Plan &) = delete;
    Nvfp4Plan &operator=(Nvfp4Plan &&) = delete;

    static Nvfp4Plan make(const Nvfp4Spec &s) {
        using namespace detail;
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % STRIP) == 0, "Nvfp4Plan: E must be multiple of 16 in [16, 16384]");
        require(s.nff >= NFF_MIN && s.nff <= NFF_MAX && (s.nff % 64) == 0,
                "Nvfp4Plan: nff must be multiple of 64 in [64, 4096]");
        require(s.ne_global >= 1 && s.ne_global <= NE_GLOBAL_MAX, "Nvfp4Plan: ne_global out of range [1, 128]");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= s.ne_global, "Nvfp4Plan: invalid [e_lo, e_hi) range");
        const int ne_loc = s.e_hi - s.e_lo;

        require(s.cert.ok() && s.cert.arm() == nvsp::Arm::SEP_PACK, "Nvfp4Plan: cert must be ok SEP_PACK");
        require(aligned_ok(s.cert.W(), 64u), "Nvfp4Plan: W null or not 64-byte aligned");
        const nvsp::Geo &g = s.cert.geo();
        require(g.rows == s.E && g.cols == s.nff && g.ne == ne_loc, "Nvfp4Plan: cert geometry mismatch (E, nff, ne_loc)");
        require(g.steps == s.nff / 16 && (g.steps % nvsp::TP) == 0 && g.tensor_bytes > 0u,
                "Nvfp4Plan: cert steps/tensor_bytes invalid");
        require(range_ok(s.cert.W(), g.tensor_bytes), "Nvfp4Plan: W address range wraps");

        require(s.hp_rows >= NU && s.hp_rows <= INT_MAX / s.nff, "Nvfp4Plan: hp_rows out of range");
        require(nvsp::a_ok(s.Hp, s.hpp, s.nff), "Nvfp4Plan: Hp/hpp/nff alignment check failed");
        size_t hp_plane_need = 0, hp_need_u16 = 0, hp_cap_b = 0;
        require(mul_ok((size_t)s.hp_rows, (size_t)s.nff, hp_plane_need) && s.hpp >= hp_plane_need,
                "Nvfp4Plan: hpp smaller than hp_rows * nff");
        require(mul_ok((size_t)3u, s.hpp, hp_need_u16) && s.hp_cap >= hp_need_u16 &&
                    mul_ok(s.hp_cap, sizeof(uint16_t), hp_cap_b) && range_ok(s.Hp, hp_cap_b),
                "Nvfp4Plan: Hp capacity too small or address range wraps");

        size_t ids_b = 0, sloc_b = 0, wts_b = 0, es_b = 0, yo_b = 0;
        require(aligned_ok(s.ids, alignof(int32_t)) && s.ids_cap >= (size_t)NU &&
                    mul_ok(s.ids_cap, sizeof(int32_t), ids_b) && range_ok(s.ids, ids_b),
                "Nvfp4Plan: ids invalid or capacity < 8");
        if (s.sloc != nullptr) {
            require(aligned_ok(s.sloc, alignof(int32_t)) && s.sloc_cap >= (size_t)NU &&
                        mul_ok(s.sloc_cap, sizeof(int32_t), sloc_b) && range_ok(s.sloc, sloc_b),
                    "Nvfp4Plan: sloc invalid or capacity < 8");
        } else {
            require(s.sloc_cap == 0u, "Nvfp4Plan: null sloc must have sloc_cap == 0");
        }
        require(aligned_ok(s.wts, alignof(float)) && s.wts_cap >= (size_t)NU &&
                    mul_ok(s.wts_cap, sizeof(float), wts_b) && range_ok(s.wts, wts_b),
                "Nvfp4Plan: wts invalid or capacity < 8");
        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, alignof(float)) && s.escale_cap >= (size_t)s.ne_global &&
                        mul_ok(s.escale_cap, sizeof(float), es_b) && range_ok(s.escale, es_b),
                    "Nvfp4Plan: escale invalid or capacity < ne_global");
        } else {
            require(s.escale_cap == 0u, "Nvfp4Plan: null escale must have escale_cap == 0");
        }
        require(aligned_ok(s.y_out, alignof(float)) && s.y_out_cap >= (size_t)s.E &&
                    mul_ok(s.y_out_cap, sizeof(float), yo_b) && range_ok(s.y_out, yo_b),
                "Nvfp4Plan: y_out invalid or capacity < E");

        // Strict non-overlap between y_out and every read buffer over full declared capacities
        require(!ranges_overlap(s.y_out, yo_b, s.cert.W(), g.tensor_bytes) &&
                    !ranges_overlap(s.y_out, yo_b, s.Hp, hp_cap_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.ids, ids_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.sloc, sloc_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.wts, wts_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.escale, es_b),
                "Nvfp4Plan: y_out overlaps input buffer");

        size_t total_wi = 0;
        require(mul_ok((size_t)groups_for_e(s.E), (size_t)WG_ITEMS, total_wi) && total_wi <= (size_t)INT_MAX,
                "Nvfp4Plan: launch grid overflow");

        return Nvfp4Plan(s);
    }

    const Nvfp4Spec &spec() const noexcept { return s_; }
    int E() const noexcept { return s_.E; }
    int nff() const noexcept { return s_.nff; }
    int nwg() const noexcept { return groups_for_e(s_.E); }
    bool needs_ns4() const noexcept { return nvfp4_needs_ns4(s_.nff); }

  private:
    explicit Nvfp4Plan(const Nvfp4Spec &s) noexcept : s_(s) {}
    Nvfp4Spec s_;
};

static_assert(!std::is_default_constructible_v<Nvfp4Plan>, "Nvfp4Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Nvfp4Plan>, "Nvfp4Plan must be immutable");

// ---- Plan 2: Immutable Fail-Closed XQ (Q5_0 / IQ4_NL) Fused M=1 Down + Local Combine Plan ----------------------

struct XqSpec {
    int fmt = -1;                  // xqdt::F_Q5_0 (0) or xqdt::F_IQ4_NL (1)
    int E = 0;                     // output channels (multiple of 16 in [16, 16384])
    int nff = 0;                   // local intermediate width (multiple of 64 in [64, 4096])
    int ne_global = NE_GLOBAL_MAX; // global expert count (1..128)
    int e_lo = 0;                  // inclusive local expert start in [0, ne_global)
    int e_hi = 0;                  // exclusive local expert end in (e_lo, ne_global]
    const uint8_t *W = nullptr;    // XQ-repacked down weights [e_hi - e_lo][estride]
    size_t estride = 0;            // byte stride per local expert (8B aligned, >= (E/16) * rb16(nff))
    size_t w_bytes = 0;            // verified byte capacity (>= (e_hi - e_lo) * estride)
    const uint16_t *Hp = nullptr;  // 3-plane BF16 activations (16B aligned, hpp % 8 == 0)
    size_t hpp = 0;
    size_t hp_cap = 0;
    int hp_rows = 0;
    const int32_t *ids = nullptr;
    size_t ids_cap = 0;
    const int32_t *sloc = nullptr; // optional [NU] slot-to-tile/row map (nullptr -> hp_row = k)
    size_t sloc_cap = 0;
    const float *wts = nullptr;
    size_t wts_cap = 0;
    const float *escale = nullptr; // optional [ne_global] global down_s scales
    size_t escale_cap = 0;
    float *y_out = nullptr;        // [E] combined local partial output
    size_t y_out_cap = 0;
};

class XqPlan {
  public:
    XqPlan() = delete;
    XqPlan(const XqPlan &) = default;
    XqPlan(XqPlan &&) = default;
    XqPlan &operator=(const XqPlan &) = delete;
    XqPlan &operator=(XqPlan &&) = delete;

    static XqPlan make(const XqSpec &s) {
        using namespace detail;
        require(xqdt::fmt_ok(s.fmt), "XqPlan: fmt must be F_Q5_0 or F_IQ4_NL");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % STRIP) == 0, "XqPlan: E must be multiple of 16 in [16, 16384]");
        require(s.nff >= NFF_MIN && s.nff <= NFF_MAX && (s.nff % 64) == 0,
                "XqPlan: nff must be multiple of 64 in [64, 4096]");
        require(s.ne_global >= 1 && s.ne_global <= NE_GLOBAL_MAX, "XqPlan: ne_global out of range [1, 128]");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= s.ne_global, "XqPlan: invalid [e_lo, e_hi) range");
        const int ne_loc = s.e_hi - s.e_lo;

        require(aligned_ok(s.W, xqdt::ALIGN_W) && (s.estride % xqdt::ALIGN_W) == 0u,
                "XqPlan: W/estride must be 8-byte aligned");
        const size_t r16 = xqdt::rb16_bytes(s.fmt, s.nff);
        size_t min_estride = 0, w_need = 0;
        require(r16 > 0u && mul_ok((size_t)groups_for_e(s.E), r16, min_estride) && s.estride >= min_estride,
                "XqPlan: estride smaller than (E/16) * rb16(nff)");
        require(mul_ok((size_t)ne_loc, s.estride, w_need) && s.w_bytes >= w_need && range_ok(s.W, s.w_bytes),
                "XqPlan: w_bytes too small or address range wraps");

        require(s.hp_rows >= NU && s.hp_rows <= INT_MAX / s.nff, "XqPlan: hp_rows out of range");
        require(xqdt::a4_ok(s.Hp, s.hpp, s.nff), "XqPlan: Hp/hpp/nff failed us4 16-byte alignment check");
        size_t hp_plane_need = 0, hp_need_u16 = 0, hp_cap_b = 0;
        require(mul_ok((size_t)s.hp_rows, (size_t)s.nff, hp_plane_need) && s.hpp >= hp_plane_need,
                "XqPlan: hpp smaller than hp_rows * nff");
        require(mul_ok((size_t)3u, s.hpp, hp_need_u16) && s.hp_cap >= hp_need_u16 &&
                    mul_ok(s.hp_cap, sizeof(uint16_t), hp_cap_b) && range_ok(s.Hp, hp_cap_b),
                "XqPlan: Hp capacity too small or address range wraps");

        size_t ids_b = 0, sloc_b = 0, wts_b = 0, es_b = 0, yo_b = 0;
        require(aligned_ok(s.ids, alignof(int32_t)) && s.ids_cap >= (size_t)NU &&
                    mul_ok(s.ids_cap, sizeof(int32_t), ids_b) && range_ok(s.ids, ids_b),
                "XqPlan: ids invalid or capacity < 8");
        if (s.sloc != nullptr) {
            require(aligned_ok(s.sloc, alignof(int32_t)) && s.sloc_cap >= (size_t)NU &&
                        mul_ok(s.sloc_cap, sizeof(int32_t), sloc_b) && range_ok(s.sloc, sloc_b),
                    "XqPlan: sloc invalid or capacity < 8");
        } else {
            require(s.sloc_cap == 0u, "XqPlan: null sloc must have sloc_cap == 0");
        }
        require(aligned_ok(s.wts, alignof(float)) && s.wts_cap >= (size_t)NU &&
                    mul_ok(s.wts_cap, sizeof(float), wts_b) && range_ok(s.wts, wts_b),
                "XqPlan: wts invalid or capacity < 8");
        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, alignof(float)) && s.escale_cap >= (size_t)s.ne_global &&
                        mul_ok(s.escale_cap, sizeof(float), es_b) && range_ok(s.escale, es_b),
                    "XqPlan: escale invalid or capacity < ne_global");
        } else {
            require(s.escale_cap == 0u, "XqPlan: null escale must have escale_cap == 0");
        }
        require(aligned_ok(s.y_out, alignof(float)) && s.y_out_cap >= (size_t)s.E &&
                    mul_ok(s.y_out_cap, sizeof(float), yo_b) && range_ok(s.y_out, yo_b),
                "XqPlan: y_out invalid or capacity < E");

        require(!ranges_overlap(s.y_out, yo_b, s.W, s.w_bytes) &&
                    !ranges_overlap(s.y_out, yo_b, s.Hp, hp_cap_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.ids, ids_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.sloc, sloc_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.wts, wts_b) &&
                    !ranges_overlap(s.y_out, yo_b, s.escale, es_b),
                "XqPlan: y_out overlaps input buffer");

        size_t total_wi = 0;
        require(mul_ok((size_t)groups_for_e(s.E), (size_t)WG_ITEMS, total_wi) && total_wi <= (size_t)INT_MAX,
                "XqPlan: launch grid overflow");

        return XqPlan(s);
    }

    const XqSpec &spec() const noexcept { return s_; }
    int fmt() const noexcept { return s_.fmt; }
    int E() const noexcept { return s_.E; }
    int nff() const noexcept { return s_.nff; }
    int nwg() const noexcept { return groups_for_e(s_.E); }

  private:
    explicit XqPlan(const XqSpec &s) noexcept : s_(s) {}
    XqSpec s_;
};

static_assert(!std::is_default_constructible_v<XqPlan>, "XqPlan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<XqPlan>, "XqPlan must be immutable");

// ---- Host-Safe Exact Reference Evaluators (shared by Tier-0 ASan+UBSan tests & host validation) ----------------

namespace host_ref {

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(u);
}

// 16-lane host adapter matching nvsp::DevX1T<ALLOW_NS4> for nvsp::xfull_pack
template <bool ALLOW_NS4>
struct HostX1T {
    using Code = std::array<uint64_t, 16>;
    using Raw = std::array<nvsp::LRaw, 16>;
    using B = std::array<std::array<uint32_t, 8>, 16>;
    using A = std::array<uint16_t, 16>;
    using C = std::array<float, 16>;
    using DL = std::array<uint32_t, 16>;
    using G = std::array<nvsp::RowWords, 16>;
    using X = std::array<nvsp::Words4, 16>;

    void prefetch_sep(const uint8_t *, const uint8_t *, int) const noexcept {}

    template <int PF>
    void codes(const uint8_t *cb, int k, Code *c) const noexcept {
        for (int i = 0; i < PF; ++i)
            for (int ln = 0; ln < 16; ++ln) c[i][ln] = nvsp::code_fetch1(cb, k + i, ln);
    }

    DL desc_lanes(const uint8_t *dp, int ng) const noexcept {
        DL r{};
        for (int ln = 0; ln < 16; ++ln) r[ln] = (ln < ng) ? nvsp::ldg<uint32_t>(dp + (size_t)ln * 4u) : 0u;
        return r;
    }

    uint32_t bcast(const DL &dl, int g) const noexcept { return dl[g]; }

    G group(const uint8_t *pay, size_t cap, uint32_t d, int ns) const noexcept {
        G r{};
        for (int ln = 0; ln < 16; ++ln) r[ln] = nvsp::load_row<ALLOW_NS4>(pay, cap, d, ns, ln);
        return r;
    }

    template <int MUT = 0>
    static X expand(const G &g, uint32_t d, int ns) noexcept {
        X r{};
        for (int ln = 0; ln < 16; ++ln) r[ln] = nvsp::expand_row<MUT, ALLOW_NS4>(g[ln], d, ns);
        return r;
    }

    static Raw raw(const Code &c, const X &x, int i) noexcept {
        Raw r{};
        for (int ln = 0; ln < 16; ++ln) r[ln] = nvsp::LRaw{c[ln], (x[ln].w[0] >> (8 * i)) & 0xFFu};
        return r;
    }

    static void rotate(X &x) noexcept {
        for (int ln = 0; ln < 16; ++ln) {
            x[ln].w[0] = x[ln].w[1];
            x[ln].w[1] = x[ln].w[2];
            x[ln].w[2] = x[ln].w[3];
        }
    }

    static B bop(const Raw &r) noexcept {
        B b{};
        for (int ln = 0; ln < 16; ++ln) nvd::DecPP<nvd::HostOps>::words(r[ln].cw, r[ln].sc, b[ln].data());
        return b;
    }

    static A load_a(const uint16_t *p) noexcept {
        A a{};
        for (int k = 0; k < 16; ++k) a[k] = p[k];
        return a;
    }

    static C dpas(const A &a, const B &b, C c) noexcept {
        // Exact DPAS 1x16x16 BF16->FP32 dot product per lane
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
        return c;
    }

    static C zero() noexcept { return C{}; }

    static C add(const C &u, const C &v) noexcept {
        C r{};
        for (int ln = 0; ln < 16; ++ln) r[ln] = detail::add_f32(u[ln], v[ln]);
        return r;
    }
};

// Host reference of XDownCombineNvfp4K (both ALLOW_NS4=false and ALLOW_NS4=true)
inline void eval_nvfp4_host(const Nvfp4Plan &p) {
    const Nvfp4Spec &s = p.spec();
    const nvsp::Geo &g = s.cert.geo();
    const uint8_t *W = s.cert.W();
    const int nblk = p.nwg();

    for (int b = 0; b < nblk; ++b) {
        float st[NU][STRIP]{};
        for (int k = 0; k < NU; ++k) {
            const int e = s.ids[k];
            const int loc = s.sloc ? s.sloc[k] : (k << 4);
            if (!sloc_singleton_ok(loc, s.hp_rows) || e < s.e_lo || e >= s.e_hi) continue;
            const int hp_row = loc >> 4;
            const int e_loc = e - s.e_lo;
            const uint8_t *We = W + (size_t)e_loc * g.estride;
            const uint8_t *cb = We + (size_t)b * (size_t)g.steps * nvsp::CSB;
            const uint8_t *dp = We + g.desc_off + (size_t)b * (size_t)g.ngroups * 4u;
            const uint8_t *pay = We + g.pay_off;
            const uint16_t *pa = s.Hp + (size_t)hp_row * (size_t)s.nff;
            std::array<float, 16> res{};
            if (p.needs_ns4()) {
                HostX1T<true> o{};
                res = nvsp::xfull_pack(o, cb, dp, pay, g.pay_cap, g.steps, g.ngroups, pa, s.hpp);
            } else {
                HostX1T<false> o{};
                res = nvsp::xfull_pack(o, cb, dp, pay, g.pay_cap, g.steps, g.ngroups, pa, s.hpp);
            }
            for (int ln = 0; ln < STRIP; ++ln) st[k][ln] = res[ln];
        }
        for (int ln = 0; ln < STRIP; ++ln) {
            float yv[NU];
            for (int k = 0; k < NU; ++k) yv[k] = st[k][ln];
            s.y_out[(size_t)b * (size_t)STRIP + (size_t)ln] =
                combine_slots_f32(yv, s.ids, s.sloc, s.wts, s.escale, s.e_lo, s.e_hi, s.hp_rows);
        }
    }
}

// Host reference of unfused 2-stage (slot_partials[NU][E] + TP2LocalCombineFlatK)
inline void eval_unfused_combine_host(const float *y_slots, const int32_t *ids, const int32_t *sloc,
                                      const float *wts, const float *escale, float *y_out,
                                      int E, int e_lo, int e_hi, int hp_rows) noexcept {
    for (int c = 0; c < E; ++c) {
        float yv[NU];
        for (int k = 0; k < NU; ++k) yv[k] = y_slots[(size_t)k * (size_t)E + (size_t)c];
        y_out[c] = combine_slots_f32(yv, ids, sloc, wts, escale, e_lo, e_hi, hp_rows);
    }
}

} // namespace host_ref

// ---- Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 B private / 0 B spill) --------------------------

#ifndef INK_TPDC_HOST_ONLY

// Kernel 1: Fused M=1 NVFP4 SEP_PACK moe_down + TP local combine (512 B SLM, 1 local-space barrier)
template <bool ALLOW_NS4>
struct XDownCombineNvfp4K {
    static constexpr int GRF_N = GRF;
    const uint8_t *W;
    nvsp::LayoutDev L;
    int nff;
    int e_lo;
    int e_hi;
    int hp_rows;
    const uint16_t *Hp;
    size_t hpp;
    const int32_t *ids;
    const int32_t *sloc;
    const float *wts;
    const float *escale;
    float *y_out;
    sycl::local_accessor<float, 1> st; // [NU * STRIP] = 128 floats = 512 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_N>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int k = (int)sg.get_group_linear_id();  // slot 0..7
        const int ln = (int)sg.get_local_linear_id(); // lane 0..15
        const int b = (int)it.get_group(0);           // strip 0..(E/16 - 1)

        const int e = ids[k];
        const int loc = sloc ? sloc[k] : (k << 4);
        float tot = 0.0f;
        if (sloc_singleton_ok(loc, hp_rows) && e >= e_lo && e < e_hi) {
            const int hp_row = loc >> 4;
            const int e_loc = e - e_lo;
            const nvsp::DevX1T<ALLOW_NS4> o{sg, ln};
            tot = nvsp::plain_body<nvsp::Arm::SEP_PACK, ALLOW_NS4>(
                o, W + (size_t)e_loc * L.estride, L, b, Hp + (size_t)hp_row * (size_t)nff, hpp);
        }
        st[handoff_index(k, ln)] = tot;
        it.barrier(sycl::access::fence_space::local_space);
        if (k != 0) return;

        const bool has_es = (escale != nullptr);
        float acc = 0.0f;
        bool any = false;
        INK_TPDC_UNROLL
        for (int j = 0; j < NU; ++j) {
            const int ej = ids[j];
            const int lj = sloc ? sloc[j] : (j << 4);
            if (!sloc_singleton_ok(lj, hp_rows) || ej < e_lo || ej >= e_hi) continue;
            float v = st[handoff_index(j, ln)];
            if (has_es) v = v * escale[ej];
            v = v * wts[j];
            acc = any ? (acc + v) : v;
            any = true;
        }
        y_out[(size_t)b * (size_t)STRIP + (size_t)ln] = acc;
    }
};

// Kernel 2: Fused M=1 XQ (Q5_0 / IQ4_NL) moe_down + TP local combine (512 B handoff + LUT SLM, 2 local barriers)
template <int F>
struct XDownCombineXqK {
    static_assert(F == xq::F_Q5_0 || F == xq::F_IQ4_NL, "tpdc::XDownCombineXqK: F must be F_Q5_0 or F_IQ4_NL");
    using LF = xq::Lay<F>;
    static_assert(!LF::KQ && !LF::GD, "tpdc::XDownCombineXqK: down formats have no min or group data");
    static constexpr int PB = xqdt::PB;

    const uint8_t *W;
    size_t estride;
    int nff;
    int e_lo;
    int e_hi;
    int hp_rows;
    const uint16_t *Hp;
    size_t hpp;
    const int32_t *ids;
    const int32_t *sloc;
    const float *wts;
    const float *escale;
    float *y_out;
    sycl::local_accessor<float, 1> handoff; // [NU * STRIP] = 512 B
    sycl::local_accessor<uint32_t, 1> lt;   // xq::Lut<F>::N u32s: 4096 B (Q5_0) or 1024 B (IQ4_NL)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int k = (int)sg.get_group_linear_id();  // slot 0..7
        const int ln = (int)sg.get_local_linear_id(); // lane 0..15
        const int b = (int)it.get_group(0);           // strip 0..(E/16 - 1)

        // 1. Cooperatively populate the code-pair LUT in SLM, then SLM-only barrier.
        {
            const int lid = (int)it.get_local_linear_id();
            for (int i = lid; i < xq::Lut<F>::N; i += WG_ITEMS) lt[i] = xq::lut_pair<F>(i);
            it.barrier(sycl::access::fence_space::local_space);
        }

        // 2. Exact xqd::XFullQD<F, 1, 5, 2> body for active local slot k.
        const int e = ids[k];
        const int loc = sloc ? sloc[k] : (k << 4);
        float tot = 0.0f;
        if (sloc_singleton_ok(loc, hp_rows) && e >= e_lo && e < e_hi) {
            const int hp_row = loc >> 4;
            const int e_loc = e - e_lo;
            const uint8_t *w = W + (size_t)e_loc * estride + (size_t)b * LF::rb16(nff);
            const uint16_t *pa = Hp + (size_t)hp_row * (size_t)nff;
            const int nb = nff / 32;

            xq::QRaw r[PB];
            INK_TPDC_UNROLL
            for (int i = 0; i < PB; ++i) r[i] = xq::fetch<F>(w + LF::unit(i), nullptr, ln);

            float gs = 0.0f;
            xqd::A4 an[3];
            INK_TPDC_UNROLL
            for (int q = 0; q < 3; ++q) an[q] = xqd::load_a4(sg, pa + xqd::a4_off(0, q, hpp));

            for (int b0 = 0; b0 < nb; b0 += PB) {
                xqd::A4 au[3];
                INK_TPDC_UNROLL
                for (int q = 0; q < 3; ++q) au[q] = an[q];

                xq::QRaw n[PB];
                INK_TPDC_UNROLL
                for (int i = 0; i < PB; ++i) {
                    const int bn = sycl::min(b0 + PB + i, nb - 1);
                    n[i] = xq::fetch<F>(w + LF::unit(bn), nullptr, ln);
                }
                const int b1 = sycl::min(b0 + PB, nb - PB);
                INK_TPDC_UNROLL
                for (int q = 0; q < 3; ++q) an[q] = xqd::load_a4(sg, pa + xqd::a4_off(b1, q, hpp));

                INK_TPDC_UNROLL
                for (int i = 0; i < PB; ++i) {
                    const int bi = b0 + i;
                    float s, nm;
                    xq::scale<F>(r[i], s, nm);
                    float c = 0.0f;
                    INK_TPDC_UNROLL
                    for (int h = 0; h < 2; ++h) {
                        const nvd_int8 bw = xqd::b_words<F>(r[i], h, &lt[0]);
                        short a[3];
                        INK_TPDC_UNROLL
                        for (int q = 0; q < 3; ++q) a[q] = (short)au[q].e[xqd::a4_elem(i, h)];
                        INK_TPDC_UNROLL
                        for (int q = 0; q < 3; ++q) c = nvd::dpas1(a[xqd::chain_q(xqd::chain_index(h, q))], bw, c);
                    }
                    // Explicit sycl::fma even under -DINK_NO_FMA: exact parity with xqd::XFullQD::body & xq::XFullQ::body.
                    gs = sycl::fma(s, c, gs);
                    if (xqd::fold_after(bi, nb)) {
                        tot = tot + gs;
                        gs = 0.0f;
                    }
                }
                INK_TPDC_UNROLL
                for (int i = 0; i < PB; ++i) r[i] = n[i];
            }
        }

        // 3. Publish to SLM handoff and barrier, then SG 0 runs exact TP2LocalCombineFlatK reduction.
        handoff[handoff_index(k, ln)] = tot;
        it.barrier(sycl::access::fence_space::local_space);
        if (k != 0) return;

        const bool has_es = (escale != nullptr);
        float acc = 0.0f;
        bool any = false;
        INK_TPDC_UNROLL
        for (int j = 0; j < NU; ++j) {
            const int ej = ids[j];
            const int lj = sloc ? sloc[j] : (j << 4);
            if (!sloc_singleton_ok(lj, hp_rows) || ej < e_lo || ej >= e_hi) continue;
            float v = handoff[handoff_index(j, ln)];
            if (has_es) v = v * escale[ej];
            v = v * wts[j];
            acc = any ? (acc + v) : v;
            any = true;
        }
        y_out[(size_t)b * (size_t)STRIP + (size_t)ln] = acc;
    }
};

template <bool ALLOW_NS4, class = void>
inline sycl::event launch_nvfp4_t(sycl::queue &q, const Nvfp4Plan &p) {
    const Nvfp4Spec &s = p.spec();
    if constexpr (!ALLOW_NS4) {
        if (p.needs_ns4()) throw std::invalid_argument("ink::tpdc::launch_nvfp4_t<false>: nff requires ALLOW_NS4=true");
    }
    const nvsp::LayoutDev L = nvsp::LayoutDev::of(s.cert.geo());
    const size_t nwg = (size_t)p.nwg();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st(HANDOFF_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * (size_t)WG_ITEMS), sycl::range<1>((size_t)WG_ITEMS)),
            XDownCombineNvfp4K<ALLOW_NS4>{s.cert.W(), L, s.nff, s.e_lo, s.e_hi, s.hp_rows,
                                          s.Hp, s.hpp, s.ids, s.sloc, s.wts, s.escale, s.y_out, st});
    });
}

template <class = void>
inline sycl::event launch_nvfp4(sycl::queue &q, const Nvfp4Plan &p) {
    if (p.needs_ns4()) return launch_nvfp4_t<true>(q, p);
    return launch_nvfp4_t<false>(q, p);
}

template <int F, class = void>
inline sycl::event launch_xq_t(sycl::queue &q, const XqPlan &p) {
    static_assert(F == xq::F_Q5_0 || F == xq::F_IQ4_NL, "tpdc::launch_xq_t: F must be F_Q5_0 or F_IQ4_NL");
    if (p.fmt() != F) throw std::invalid_argument("ink::tpdc::launch_xq_t: plan format mismatch");
    const XqSpec &s = p.spec();
    const size_t nwg = (size_t)p.nwg();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> handoff(HANDOFF_FLOATS, h);
        sycl::local_accessor<uint32_t, 1> lt(xq::Lut<F>::N, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * (size_t)WG_ITEMS), sycl::range<1>((size_t)WG_ITEMS)),
            XDownCombineXqK<F>{s.W, s.estride, s.nff, s.e_lo, s.e_hi, s.hp_rows,
                               s.Hp, s.hpp, s.ids, s.sloc, s.wts, s.escale, s.y_out, handoff, lt});
    });
}

template <class = void>
inline sycl::event launch_xq(sycl::queue &q, const XqPlan &p) {
    if (p.fmt() == xqdt::F_Q5_0) return launch_xq_t<xq::F_Q5_0>(q, p);
    if (p.fmt() == xqdt::F_IQ4_NL) return launch_xq_t<xq::F_IQ4_NL>(q, p);
    throw std::invalid_argument("ink::tpdc::launch_xq: unsupported format");
}

#endif // INK_TPDC_HOST_ONLY

} // namespace ink::tpdc

#undef INK_TPDC_UNROLL
