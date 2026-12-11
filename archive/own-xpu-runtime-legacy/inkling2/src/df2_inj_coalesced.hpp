#pragma once
// df2_inj_coalesced.hpp: Win #62C-2 — Coalesced xlane + SubgroupBlockReadINTEL Q8_0P Injection GEMV
// for DFlash2 Context Injection (ConcatFeatXlaneK, RmsNormXlaneK, Q8PR2CoalescedFcK, Q8PR2CoalescedKvBatch5K).
// Namespace: ink::df2injc
//
// Root cause solved:
//   Incumbent Q8PR2Il4K (w:fc, 9216->2304) and Q8PR2Il4KvBatch5K (df2_inj_kv5, 10x 2304->1024) issue:
//     - 128B-strided float4 activation gathers across the 16 lanes of each sub-group (16 cache lines/load), and
//     - 32B-strided Q8_0P weight gathers (2x 16B gathers + 2B-strided scale gather per row).
//
// Mechanism (0 B extra VRAM, 0 WG barriers, 0 B private memory, 0 B spill, grf_size<128>, SG=16):
//   1. ConcatFeatXlaneK drops in for ConcatFeatK, writing fcat directly in xlane order (ink::xlane_at:
//      j = c0/16 outer, Q = (col%32)/4 middle, lane = c&15 inner, float4 innermost; exact same byte size for 4*E=9216).
//   2. RmsNormXlaneK drops in for ops::rms_norm on inp_g -> yl (reusing existing yl or fcat buffer, 0 B extra VRAM),
//      using 1 WG barrier (wg_sum_once) and exact ops::rms_norm mac order (0-ULP in FMA and -DINK_NO_FMA).
//   3. Q8PR2CoalescedFcK<M> (M=1..8) and Q8PR2CoalescedKvBatch5K<M> (M=1..8):
//      - Unit-stride coalesced 256B activation loads from xlane layout (0 B SLM for x, 0 WG barriers).
//      - Coalesced 512B __spirv_SubgroupBlockReadINTEL<Uint8> for 16 chunks of row0/row1 + 32B
//        __spirv_SubgroupBlockReadINTEL<uint16_t> for 16 FP16 scales -> single bank-conflict-free per-SG SLM
//        transpose tile (16 * 9 dwords = 576 B/SG, +1 dword stride padding, gcd(9,32)=1) -> 0-cycle
//        sycl::group_barrier(sg) -> RawQ8P registers (ZERO SLM reads inside the Q=0..7 MAC loop!).
//      - Exact tail handling for nc % 16 == 8 (canonical cols=2304, nc=72 -> 256B SubgroupBlockReadINTEL<Uint4>) and
//        general nc % 16 != 0.
//      - Exact same decode_word4, Q=0..7 mac4 chain, acc += s chunk order, and sg_sum XOR butterfly ->
//        0-ULP bit-exact to df2inj::Q8PR2Il4K and df2ib::Q8PR2Il4KvBatch5K in BOTH FMA and -DINK_NO_FMA.
//
// Host-only mode: define INK_DF2INJC_HOST_ONLY before including. Zero macros are left defined.

#if defined(INK_DF2INJC_HOST_ONLY) && !defined(INK_DF2IB_HOST_ONLY)
#define INK_DF2IB_HOST_ONLY 1
#define INK_DF2INJC_SET_IB_HOST 1
#endif

#include "df2_inj_batch.hpp"
#include "xlane.hpp"

#ifdef INK_DF2INJC_SET_IB_HOST
#undef INK_DF2IB_HOST_ONLY
#undef INK_DF2INJC_SET_IB_HOST
#endif

#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ink::df2injc {

inline constexpr int SG_SIZE = 16;
inline constexpr int GRF_SIZE = 128;
inline constexpr int CHUNK_EL = 32;
inline constexpr int TILE_STRIDE = 9;                     // 8 dwords + 1 dword bank-conflict pad (gcd(9, 32) == 1)
inline constexpr int TILE_DWORDS = SG_SIZE * TILE_STRIDE; // 144 dwords = 576 B per SG
inline constexpr int NORM_WG = 256;
inline constexpr int NORM_E_CANON = 2304;                 // 9 * 256
inline constexpr int NL = df2ib::NL;                      // 5 layers

namespace detail {

using df2inj::detail::add_ok;
using df2inj::detail::aligned_ok;
using df2inj::detail::mul_ok;
using df2inj::detail::no_addr_wrap;
using df2inj::detail::require;
using df2inj::detail::sgw_valid;
using df2inj::detail::spans_overlap;

#ifndef INK_DF2INJC_HOST_ONLY

using Uint8 = unsigned int __attribute__((ext_vector_type(8)));
using Uint4 = unsigned int __attribute__((ext_vector_type(4)));
static_assert(sizeof(Uint8) == 32 && sizeof(Uint4) == 16, "df2injc: unexpected vector size");

// Coalesced 512-byte SG16 block read of 16 Q8_0P chunks (128 dwords) from 16B-aligned row + c0*32.
[[gnu::always_inline]] inline Uint8 load_block_u8(const uint8_t *p) noexcept {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        reinterpret_cast<const uint32_t *>(p));
    return __spirv_SubgroupBlockReadINTEL<Uint8>(mp.get_decorated());
#else
    Uint8 r{};
    const uint32_t *u = reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(p, 16));
    for (int i = 0; i < 8; ++i) r[i] = u[i * SG_SIZE];
    return r;
#endif
}

// Coalesced 256-byte SG16 block read of 8 Q8_0P chunks (64 dwords) from 16B-aligned row + c0*32 (tail rem == 8).
[[gnu::always_inline]] inline Uint4 load_block_u4(const uint8_t *p) noexcept {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        reinterpret_cast<const uint32_t *>(p));
    return __spirv_SubgroupBlockReadINTEL<Uint4>(mp.get_decorated());
#else
    Uint4 r{};
    const uint32_t *u = reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(p, 16));
    for (int i = 0; i < 4; ++i) r[i] = u[i * SG_SIZE];
    return r;
#endif
}

// Coalesced 32-byte SG16 block read of 16 FP16 scales from 16B-aligned row + cols + c0*2.
[[gnu::always_inline]] inline uint16_t load_block_u16(const uint8_t *p) noexcept {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        reinterpret_cast<const uint16_t *>(p));
    return __spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated());
#else
    return *reinterpret_cast<const uint16_t *>(__builtin_assume_aligned(p, 2));
#endif
}

// Single-barrier work-group sum identical in floating-point order to ops::wg_sum<WG>.
template <int WG>
[[gnu::always_inline]] inline float wg_sum_once(sycl::nd_item<1> it, float v,
                                                const sycl::local_accessor<float, 1> &slm) noexcept {
    const auto sg = it.get_sub_group();
    v = ink::sg_sum(sg, v);
    constexpr int NSG = WG / SG_SIZE;
    const int sid = static_cast<int>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0) slm[sid] = v;
    it.barrier(sycl::access::fence_space::local_space);
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < NSG; ++i) t += slm[i];
    return t;
}

template <class T, size_t ALIGN = alignof(T)>
[[gnu::always_inline]] inline void store_aligned(void *p, const T &v) noexcept {
    std::memcpy(__builtin_assume_aligned(p, ALIGN), &v, sizeof(v));
}

#endif // !INK_DF2INJC_HOST_ONLY

} // namespace detail

// ================================================================================================================
// 1. Immutable Fail-Closed Plans
// ================================================================================================================

struct ConcatFeatXlaneSpec {
    const float *feat = nullptr; // [4][T][E], 16B aligned
    size_t feat_elems = 0;       // >= 4 * T * E
    float *out = nullptr;        // [nc][xlane_floats(4*E)], 16B aligned, disjoint from feat
    size_t out_elems = 0;        // >= nc * xlane_floats(4*E)
    int T = 0;                   // > 0
    int E = 0;                   // > 0, multiple of 32
    int c0 = 0;                  // >= 0
    int nc = 0;                  // >= 1, c0 + nc <= T
};

class ConcatFeatXlanePlan {
  public:
    ConcatFeatXlanePlan() = delete;
    ConcatFeatXlanePlan(const ConcatFeatXlanePlan &) = default;
    ConcatFeatXlanePlan(ConcatFeatXlanePlan &&) = default;
    ConcatFeatXlanePlan &operator=(const ConcatFeatXlanePlan &) = delete;
    ConcatFeatXlanePlan &operator=(ConcatFeatXlanePlan &&) = delete;

    static ConcatFeatXlanePlan make(const ConcatFeatXlaneSpec &s) {
        using namespace detail;
        require(s.T > 0 && s.E > 0 && (s.E % CHUNK_EL) == 0, "df2injc::ConcatFeatXlanePlan: bad T/E");
        require(s.c0 >= 0 && s.nc >= 1 && s.c0 <= s.T - s.nc, "df2injc::ConcatFeatXlanePlan: bad c0/nc");
        require(s.feat != nullptr && aligned_ok(s.feat, df2inj::X_ALIGN),
                "df2injc::ConcatFeatXlanePlan: feat null or not 16B aligned");
        require(s.out != nullptr && aligned_ok(s.out, df2inj::X_ALIGN),
                "df2injc::ConcatFeatXlanePlan: out null or not 16B aligned");

        size_t four_e = 0u, te = 0u, feat_need = 0u, feat_cap_b = 0u, feat_need_b = 0u;
        require(mul_ok(4u, static_cast<size_t>(s.E), four_e) && four_e <= static_cast<size_t>(INT_MAX) &&
                    mul_ok(static_cast<size_t>(s.T), static_cast<size_t>(s.E), te) &&
                    mul_ok(4u, te, feat_need) && s.feat_elems >= feat_need &&
                    mul_ok(s.feat_elems, sizeof(float), feat_cap_b) &&
                    mul_ok(feat_need, sizeof(float), feat_need_b) &&
                    no_addr_wrap(s.feat, feat_cap_b),
                "df2injc::ConcatFeatXlanePlan: feat size/overflow/wrap");

        const size_t lxl = ink::xlane_floats(static_cast<int>(four_e));
        size_t out_need = 0u, out_cap_b = 0u, out_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.nc), lxl, out_need) && s.out_elems >= out_need &&
                    mul_ok(s.out_elems, sizeof(float), out_cap_b) &&
                    mul_ok(out_need, sizeof(float), out_need_b) &&
                    no_addr_wrap(s.out, out_cap_b),
                "df2injc::ConcatFeatXlanePlan: out size/overflow/wrap");
        require(!spans_overlap(s.out, out_need_b, s.feat, feat_need_b),
                "df2injc::ConcatFeatXlanePlan: out overlaps feat");

        const size_t total4 = out_need / 4u;
        require(total4 <= static_cast<size_t>(INT_MAX), "df2injc::ConcatFeatXlanePlan: grid overflow");
        return ConcatFeatXlanePlan(s, lxl, total4);
    }

    const ConcatFeatXlaneSpec &spec() const noexcept { return s_; }
    size_t lxl() const noexcept { return lxl_; }
    size_t total_v4() const noexcept { return total4_; }

  private:
    ConcatFeatXlanePlan(const ConcatFeatXlaneSpec &s, size_t lxl, size_t total4) noexcept
        : s_(s), lxl_(lxl), total4_(total4) {}
    ConcatFeatXlaneSpec s_;
    size_t lxl_;
    size_t total4_;
};

static_assert(!std::is_default_constructible_v<ConcatFeatXlanePlan> &&
                  !std::is_copy_assignable_v<ConcatFeatXlanePlan>,
              "ConcatFeatXlanePlan must be immutable");

struct RmsNormXlaneSpec {
    const float *x = nullptr;    // [nrows][ldx], 4B aligned
    size_t x_elems = 0;          // >= (nrows-1)*ldx + E
    const float *w = nullptr;    // [E], nullable, 4B aligned
    size_t w_elems = 0;          // >= E when w != nullptr
    float *yl = nullptr;         // [nrows][xlane_floats(E)], 16B aligned, disjoint from x/w/y
    size_t yl_elems = 0;         // >= nrows * xlane_floats(E)
    float *y = nullptr;          // optional plain output [nrows][ldy], nullable (may alias x if ldx == ldy)
    size_t y_elems = 0;          // >= (nrows-1)*ldy + E when y != nullptr
    int E = NORM_E_CANON;        // > 0, multiple of 32
    int nrows = 0;               // >= 1
    int ldx = 0;                 // 0 -> E, else >= E
    int ldy = 0;                 // 0 -> E, else >= E
    float eps = 1e-6f;
};

class RmsNormXlanePlan {
  public:
    RmsNormXlanePlan() = delete;
    RmsNormXlanePlan(const RmsNormXlanePlan &) = default;
    RmsNormXlanePlan(RmsNormXlanePlan &&) = default;
    RmsNormXlanePlan &operator=(const RmsNormXlanePlan &) = delete;
    RmsNormXlanePlan &operator=(RmsNormXlanePlan &&) = delete;

    static RmsNormXlanePlan make(const RmsNormXlaneSpec &s_in) {
        using namespace detail;
        RmsNormXlaneSpec s = s_in;
        if (s.ldx == 0) s.ldx = s.E;
        if (s.ldy == 0) s.ldy = s.E;
        require(s.E > 0 && (s.E % CHUNK_EL) == 0, "df2injc::RmsNormXlanePlan: E must be positive multiple of 32");
        require(s.nrows >= 1 && s.nrows <= INT_MAX / NORM_WG, "df2injc::RmsNormXlanePlan: bad nrows");
        require(s.ldx >= s.E && s.ldy >= s.E, "df2injc::RmsNormXlanePlan: ldx/ldy < E");
        require(std::isfinite(s.eps) && s.eps >= 0.0f, "df2injc::RmsNormXlanePlan: bad eps");
        require(s.x != nullptr && aligned_ok(s.x, alignof(float)), "df2injc::RmsNormXlanePlan: bad x");
        require(s.yl != nullptr && aligned_ok(s.yl, df2inj::X_ALIGN),
                "df2injc::RmsNormXlanePlan: yl null or not 16B aligned");
        if (s.w) require(aligned_ok(s.w, alignof(float)), "df2injc::RmsNormXlanePlan: w misaligned");
        if (s.y) require(aligned_ok(s.y, alignof(float)), "df2injc::RmsNormXlanePlan: y misaligned");

        size_t x_span = 0u, x_need = 0u, x_cap_b = 0u, x_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.nrows - 1), static_cast<size_t>(s.ldx), x_span) &&
                    add_ok(x_span, static_cast<size_t>(s.E), x_need) && s.x_elems >= x_need &&
                    mul_ok(s.x_elems, sizeof(float), x_cap_b) && mul_ok(x_need, sizeof(float), x_need_b) &&
                    no_addr_wrap(s.x, x_cap_b),
                "df2injc::RmsNormXlanePlan: x size/overflow/wrap");

        const size_t lxl = ink::xlane_floats(s.E);
        size_t yl_need = 0u, yl_cap_b = 0u, yl_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.nrows), lxl, yl_need) && s.yl_elems >= yl_need &&
                    mul_ok(s.yl_elems, sizeof(float), yl_cap_b) && mul_ok(yl_need, sizeof(float), yl_need_b) &&
                    no_addr_wrap(s.yl, yl_cap_b),
                "df2injc::RmsNormXlanePlan: yl size/overflow/wrap");
        require(!spans_overlap(s.yl, yl_need_b, s.x, x_need_b), "df2injc::RmsNormXlanePlan: yl overlaps x");

        size_t w_b = 0u;
        if (s.w) {
            require(s.w_elems >= static_cast<size_t>(s.E) && mul_ok(s.w_elems, sizeof(float), w_b) &&
                        no_addr_wrap(s.w, w_b),
                    "df2injc::RmsNormXlanePlan: w size/wrap");
            require(!spans_overlap(s.yl, yl_need_b, s.w, static_cast<size_t>(s.E) * sizeof(float)),
                    "df2injc::RmsNormXlanePlan: yl overlaps w");
        }
        if (s.y) {
            size_t y_span = 0u, y_need = 0u, y_cap_b = 0u, y_need_b = 0u;
            require(mul_ok(static_cast<size_t>(s.nrows - 1), static_cast<size_t>(s.ldy), y_span) &&
                        add_ok(y_span, static_cast<size_t>(s.E), y_need) && s.y_elems >= y_need &&
                        mul_ok(s.y_elems, sizeof(float), y_cap_b) && mul_ok(y_need, sizeof(float), y_need_b) &&
                        no_addr_wrap(s.y, y_cap_b),
                    "df2injc::RmsNormXlanePlan: y size/wrap");
            require(!spans_overlap(s.y, y_need_b, s.yl, yl_need_b), "df2injc::RmsNormXlanePlan: y overlaps yl");
            if (static_cast<const void *>(s.y) == static_cast<const void *>(s.x)) {
                require(s.ldx == s.ldy, "df2injc::RmsNormXlanePlan: in-place y requires ldx == ldy");
            } else {
                require(!spans_overlap(s.y, y_need_b, s.x, x_need_b), "df2injc::RmsNormXlanePlan: y partially overlaps x");
            }
            if (s.w) {
                require(!spans_overlap(s.y, y_need_b, s.w, static_cast<size_t>(s.E) * sizeof(float)),
                        "df2injc::RmsNormXlanePlan: y overlaps w");
            }
        }
        return RmsNormXlanePlan(s, lxl);
    }

    const RmsNormXlaneSpec &spec() const noexcept { return s_; }
    size_t lxl() const noexcept { return lxl_; }

  private:
    RmsNormXlanePlan(const RmsNormXlaneSpec &s, size_t lxl) noexcept : s_(s), lxl_(lxl) {}
    RmsNormXlaneSpec s_;
    size_t lxl_;
};

static_assert(!std::is_default_constructible_v<RmsNormXlanePlan> &&
                  !std::is_copy_assignable_v<RmsNormXlanePlan>,
              "RmsNormXlanePlan must be immutable");

// Plan for Q8PR2CoalescedFcK (xlane input x: ldx >= xlane_floats(cols), multiple of 4, default sgw=2).
class CoalescedFcPlan {
  public:
    CoalescedFcPlan() = delete;
    CoalescedFcPlan(const CoalescedFcPlan &) = default;
    CoalescedFcPlan(CoalescedFcPlan &&) = default;
    CoalescedFcPlan &operator=(const CoalescedFcPlan &) = delete;
    CoalescedFcPlan &operator=(CoalescedFcPlan &&) = delete;

    static CoalescedFcPlan make(const df2inj::Spec &s_in) {
        using namespace detail;
        df2inj::Spec s = s_in;
        require(s.cols > 0 && (s.cols % CHUNK_EL) == 0, "df2injc::CoalescedFcPlan: cols must be multiple of 32");
        const size_t lxl = ink::xlane_floats(s.cols);
        require(lxl <= static_cast<size_t>(INT_MAX), "df2injc::CoalescedFcPlan: lxl overflow");
        if (s.ldx == 0) s.ldx = static_cast<int>(lxl);
        require(static_cast<size_t>(s.ldx) >= lxl && (s.ldx % 4) == 0,
                "df2injc::CoalescedFcPlan: ldx must be >= xlane_floats(cols) and multiple of 4");
        if (s.sgw == 0) s.sgw = 2;
        require(s.M >= df2inj::M_MIN && s.M <= df2inj::M_MAX, "df2injc::CoalescedFcPlan: M must be in [1, 8]");
        size_t x_span = 0u, x_need_xl = 0u, x_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldx), x_span) &&
                    add_ok(x_span, lxl, x_need_xl) && s.x_cap >= x_need_xl &&
                    mul_ok(x_need_xl, sizeof(float), x_need_b),
                "df2injc::CoalescedFcPlan: x_cap < (M-1)*ldx + xlane_floats(cols)");
        const df2inj::Plan inner = df2inj::Plan::make(s, df2inj::Arm::R2_IL4_G128);
        size_t y_span = 0u, y_need = 0u, y_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldy), y_span) &&
                    add_ok(y_span, static_cast<size_t>(s.rows), y_need) &&
                    mul_ok(y_need, sizeof(float), y_need_b) &&
                    !spans_overlap(s.y, y_need_b, s.x, x_need_b),
                "df2injc::CoalescedFcPlan: y overlaps xlane x");
        return CoalescedFcPlan(inner, lxl);
    }

    const df2inj::Spec &spec() const noexcept { return inner_.spec(); }
    int sgw() const noexcept { return inner_.sgw(); }
    size_t ngr() const noexcept { return inner_.ngr(); }
    size_t global_wi() const noexcept { return inner_.global_wi(); }
    size_t local_wi() const noexcept { return inner_.local_wi(); }
    size_t lxl() const noexcept { return lxl_; }

  private:
    CoalescedFcPlan(const df2inj::Plan &p, size_t lxl) noexcept : inner_(p), lxl_(lxl) {}
    df2inj::Plan inner_;
    size_t lxl_;
};

static_assert(!std::is_default_constructible_v<CoalescedFcPlan> &&
                  !std::is_copy_assignable_v<CoalescedFcPlan>,
              "CoalescedFcPlan must be immutable");

// Plan for Q8PR2CoalescedKvBatch5K (xlane input x: ldx >= xlane_floats(cols), M in [1, 8], default sgw=2).
class CoalescedKvBatch5Plan {
  public:
    CoalescedKvBatch5Plan() = delete;
    CoalescedKvBatch5Plan(const CoalescedKvBatch5Plan &) = default;
    CoalescedKvBatch5Plan(CoalescedKvBatch5Plan &&) = default;
    CoalescedKvBatch5Plan &operator=(const CoalescedKvBatch5Plan &) = delete;
    CoalescedKvBatch5Plan &operator=(CoalescedKvBatch5Plan &&) = delete;

    static CoalescedKvBatch5Plan make(const df2ib::KvBatch5Spec &s_in) {
        using namespace detail;
        df2ib::KvBatch5Spec s = s_in;
        require(s.cols > 0 && (s.cols % CHUNK_EL) == 0, "df2injc::CoalescedKvBatch5Plan: cols must be multiple of 32");
        const size_t lxl = ink::xlane_floats(s.cols);
        require(lxl <= static_cast<size_t>(INT_MAX), "df2injc::CoalescedKvBatch5Plan: lxl overflow");
        if (s.ldx == 0) s.ldx = static_cast<int>(lxl);
        require(static_cast<size_t>(s.ldx) >= lxl && (s.ldx % 4) == 0,
                "df2injc::CoalescedKvBatch5Plan: ldx must be >= xlane_floats(cols) and multiple of 4");
        if (s.sgw == 0) s.sgw = 2;
        require(s.M >= df2inj::M_MIN && s.M <= df2ib::M_BATCH_MAX,
                "df2injc::CoalescedKvBatch5Plan: M must be in [1, 8]");
        size_t x_span = 0u, x_need_xl = 0u, x_need_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldx), x_span) &&
                    add_ok(x_span, lxl, x_need_xl) && s.x_cap >= x_need_xl &&
                    mul_ok(x_need_xl, sizeof(float), x_need_b),
                "df2injc::CoalescedKvBatch5Plan: x_cap < (M-1)*ldx + xlane_floats(cols)");
        const df2ib::KvBatch5Plan inner = df2ib::KvBatch5Plan::make_m18(s);
        size_t y_span = 0u, y_one = 0u, y_l4 = 0u, y_tot = 0u, y_tot_b = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldy), y_span) &&
                    add_ok(y_span, static_cast<size_t>(s.rows), y_one) &&
                    mul_ok(static_cast<size_t>(NL - 1), s.layer_stride_y, y_l4) &&
                    add_ok(y_l4, y_one, y_tot) && mul_ok(y_tot, sizeof(float), y_tot_b) &&
                    !spans_overlap(s.kc5, y_tot_b, s.x, x_need_b) &&
                    !spans_overlap(s.vc5, y_tot_b, s.x, x_need_b),
                "df2injc::CoalescedKvBatch5Plan: kc5/vc5 overlaps xlane x");
        return CoalescedKvBatch5Plan(inner, lxl);
    }

    const df2ib::KvBatch5Spec &spec() const noexcept { return inner_.spec(); }
    int sgw() const noexcept { return inner_.spec().sgw; }
    size_t ngr() const noexcept { return inner_.ngr(); }
    size_t global_dim1() const noexcept { return inner_.global_dim1(); }
    size_t local_dim1() const noexcept { return inner_.local_dim1(); }
    size_t lxl() const noexcept { return lxl_; }

  private:
    CoalescedKvBatch5Plan(const df2ib::KvBatch5Plan &p, size_t lxl) noexcept : inner_(p), lxl_(lxl) {}
    df2ib::KvBatch5Plan inner_;
    size_t lxl_;
};

static_assert(!std::is_default_constructible_v<CoalescedKvBatch5Plan> &&
                  !std::is_copy_assignable_v<CoalescedKvBatch5Plan>,
              "CoalescedKvBatch5Plan must be immutable");

// ================================================================================================================
// 2. Pure-Host 0-ULP Reference Helpers
// ================================================================================================================

namespace host_ref {

inline void eval_concat_feat_xlane(const ConcatFeatXlanePlan &p) noexcept {
    const auto &s = p.spec();
    const size_t lxl = p.lxl();
    const size_t row_w = 4u * static_cast<size_t>(s.E);
    for (int t = 0; t < s.nc; ++t) {
        float *dst = s.out + static_cast<size_t>(t) * lxl;
        std::memset(dst, 0, lxl * sizeof(float));
        for (size_t col = 0; col < row_w; ++col) {
            const size_t fj = col / static_cast<size_t>(s.E);
            const size_t ch = col % static_cast<size_t>(s.E);
            dst[ink::xlane_at(static_cast<int>(col))] =
                s.feat[(fj * static_cast<size_t>(s.T) + static_cast<size_t>(s.c0 + t)) * static_cast<size_t>(s.E) + ch];
        }
    }
}

inline void eval_rms_norm_xlane(const RmsNormXlanePlan &p) noexcept {
    const auto &s = p.spec();
    const size_t lxl = p.lxl();
    constexpr int NSG = NORM_WG / SG_SIZE;
    for (int r = 0; r < s.nrows; ++r) {
        const float *xr = s.x + static_cast<size_t>(r) * static_cast<size_t>(s.ldx);
        float *ylr = s.yl + static_cast<size_t>(r) * lxl;
        float *yr = s.y ? (s.y + static_cast<size_t>(r) * static_cast<size_t>(s.ldy)) : nullptr;
        std::array<float, NSG> sg_sums{};
        for (int sid = 0; sid < NSG; ++sid) {
            std::array<float, SG_SIZE> lanes{};
            for (int ln = 0; ln < SG_SIZE; ++ln) {
                const int li = sid * SG_SIZE + ln;
                float acc = 0.0f;
                for (int i = li; i < s.E; i += NORM_WG) {
                    acc = df2inj::detail::host_mac_f32(acc, xr[i], xr[i]);
                }
                lanes[static_cast<size_t>(ln)] = acc;
            }
            sg_sums[static_cast<size_t>(sid)] = df2inj::detail::host_sg_sum(lanes);
        }
        float tot = 0.0f;
        for (int sid = 0; sid < NSG; ++sid) tot += sg_sums[static_cast<size_t>(sid)];
        const float scale = 1.0f / std::sqrt(tot / static_cast<float>(s.E) + s.eps);
        for (int i = 0; i < s.E; ++i) {
            const float v = s.w ? ((xr[i] * scale) * s.w[i]) : (xr[i] * scale);
            ylr[ink::xlane_at(i)] = v;
            if (yr) yr[i] = v;
        }
    }
}

} // namespace host_ref

// ================================================================================================================
// 3. SYCL Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 B priv / 0 B spill)
// ================================================================================================================

#ifndef INK_DF2INJC_HOST_ONLY

// Drop-in replacement for df2_detail::ConcatFeatK writing fcat directly in xlane layout (coalesced 256B stores).
struct ConcatFeatXlaneK {
    static constexpr int WG = 128;
    const float *feat;
    float *out;
    int T;
    int E;
    int c0;
    int nc;
    size_t lxl4;
    size_t total4;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const size_t idx4 = it.get_global_id(0);
        if (idx4 >= total4) return;

        const size_t t = idx4 / lxl4;
        const size_t rem4 = idx4 % lxl4;
        const size_t ln = rem4 & 15u;
        const size_t jq = rem4 >> 4;
        const size_t q = jq & 7u;
        const size_t j_grp = jq >> 3;
        const size_t c_chunk = j_grp * 16u + ln;
        const size_t nc_chunks = static_cast<size_t>(4 * E) / static_cast<size_t>(CHUNK_EL);

        sycl::vec<float, 4> v{0.0f, 0.0f, 0.0f, 0.0f};
        if (c_chunk < nc_chunks) {
            const size_t col0 = c_chunk * 32u + q * 4u;
            const size_t fj = col0 / static_cast<size_t>(E);
            const size_t ch = col0 % static_cast<size_t>(E);
            const float *src = ink::gptr(feat) +
                               (fj * static_cast<size_t>(T) + static_cast<size_t>(c0) + t) * static_cast<size_t>(E) +
                               ch;
            v = df2inj::detail::load_aligned<sycl::vec<float, 4>, df2inj::X_ALIGN>(src);
        }
        detail::store_aligned<sycl::vec<float, 4>, df2inj::X_ALIGN>(ink::gptr(out) + idx4 * 4u, v);
    }
};

// Drop-in RMSNorm emitting xlane layout (1 WG barrier, exact ops::rms_norm mac order, 0 B priv / 0 B spill).
template <bool CANON_E = true>
struct RmsNormXlaneK {
    static constexpr int WG = NORM_WG;
    const float *x;
    const float *w;
    float *yl;
    float *y;
    int E;
    int ldx;
    int ldy;
    size_t lxl;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const int r = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float *xr = ink::gptr(x) + static_cast<size_t>(r) * static_cast<size_t>(ldx);
        const float *wg = w ? ink::gptr(w) : nullptr;
        float *ylr = ink::gptr(yl) + static_cast<size_t>(r) * lxl;
        float *yr = y ? (ink::gptr(y) + static_cast<size_t>(r) * static_cast<size_t>(ldy)) : nullptr;

        if constexpr (CANON_E) {
            const float x0 = xr[li + 0 * WG];
            const float x1 = xr[li + 1 * WG];
            const float x2 = xr[li + 2 * WG];
            const float x3 = xr[li + 3 * WG];
            const float x4 = xr[li + 4 * WG];
            const float x5 = xr[li + 5 * WG];
            const float x6 = xr[li + 6 * WG];
            const float x7 = xr[li + 7 * WG];
            const float x8 = xr[li + 8 * WG];

            const float w0 = wg ? wg[li + 0 * WG] : 0.0f;
            const float w1 = wg ? wg[li + 1 * WG] : 0.0f;
            const float w2 = wg ? wg[li + 2 * WG] : 0.0f;
            const float w3 = wg ? wg[li + 3 * WG] : 0.0f;
            const float w4 = wg ? wg[li + 4 * WG] : 0.0f;
            const float w5 = wg ? wg[li + 5 * WG] : 0.0f;
            const float w6 = wg ? wg[li + 6 * WG] : 0.0f;
            const float w7 = wg ? wg[li + 7 * WG] : 0.0f;
            const float w8 = wg ? wg[li + 8 * WG] : 0.0f;

            float s = 0.0f;
            s = ink::mac(s, x0, x0);
            s = ink::mac(s, x1, x1);
            s = ink::mac(s, x2, x2);
            s = ink::mac(s, x3, x3);
            s = ink::mac(s, x4, x4);
            s = ink::mac(s, x5, x5);
            s = ink::mac(s, x6, x6);
            s = ink::mac(s, x7, x7);
            s = ink::mac(s, x8, x8);

            const float tot = detail::wg_sum_once<WG>(it, s, slm);
            const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(NORM_E_CANON) + eps);

            auto emit = [&](int u, float xv, float wv) {
                const int i = li + u * WG;
                const float v = wg ? ((xv * scale) * wv) : (xv * scale);
                ylr[ink::xlane_at(i)] = v;
                if (yr) yr[i] = v;
            };
            emit(0, x0, w0);
            emit(1, x1, w1);
            emit(2, x2, w2);
            emit(3, x3, w3);
            emit(4, x4, w4);
            emit(5, x5, w5);
            emit(6, x6, w6);
            emit(7, x7, w7);
            emit(8, x8, w8);
            return;
        }

        float s = 0.0f;
        for (int i = li; i < E; i += WG) s = ink::mac(s, xr[i], xr[i]);
        const float tot = detail::wg_sum_once<WG>(it, s, slm);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E) + eps);
        for (int i = li; i < E; i += WG) {
            const float v = wg ? ((xr[i] * scale) * wg[i]) : (xr[i] * scale);
            ylr[ink::xlane_at(i)] = v;
            if (yr) yr[i] = v;
        }
    }
};

// Shared exact coalesced xlane + SubgroupBlockReadINTEL R=2 Q8_0P sub-group body (576 B/SG SLM transpose -> RawQ8P regs).
// OVERLAP_V01=true issues row0 and row1 block reads back-to-back (best for w:fc M=1..6);
// OVERLAP_V01=false keeps peak GRFs minimal (best for w:fc M=7..8 and df2_inj_kv5 M=1..8).
template <int M, bool OVERLAP_V01 = false>
[[gnu::always_inline]] inline void run_q8p_r2_coalesced_sg(
    const sycl::sub_group &sg, int r0, int lane, int tile0_off,
    const sycl::local_accessor<uint32_t, 1> &slm,
    const uint8_t *Wg, size_t rb, int rows, int cols,
    const float *xg_xlane, int ldx_xlane, float *yg, int ldy) {
    if (r0 >= rows) return;
    const bool has1 = (r0 + 1 < rows);
    const uint8_t *row0 = Wg + static_cast<size_t>(r0) * rb;
    const uint8_t *row1 = has1 ? (Wg + static_cast<size_t>(r0 + 1) * rb) : nullptr;
    const size_t cols_sz = static_cast<size_t>(cols);
    const size_t ldx_sz = static_cast<size_t>(ldx_xlane);
    const size_t ldy_sz = static_cast<size_t>(ldy);
    const int nc = cols / CHUNK_EL;

    const int ch_w = lane >> 3; // 0 or 1
    const int q_w = lane & 7;   // 0..7

    df2inj::detail::RegVec<M> acc0{}, acc1{};

    for (int c0 = 0, j = 0; c0 < nc; c0 += SG_SIZE, ++j) {
        const int rem = nc - c0;
        const bool full16 = (rem >= SG_SIZE);
        const bool active = full16 || (lane < rem);
        const size_t q_off = static_cast<size_t>(c0) * 32u;
        const size_t s_off = cols_sz + static_cast<size_t>(c0) * 2u;

        df2inj::detail::RawQ8P r0_raw{}, r1_raw{};
        if (full16) {
            const detail::Uint8 v0 = detail::load_block_u8(row0 + q_off);
            const uint16_t dh0 = detail::load_block_u16(row0 + s_off);
            detail::Uint8 v1{};
            uint16_t dh1 = 0u;
            if constexpr (OVERLAP_V01) {
                if (has1) {
                    v1 = detail::load_block_u8(row1 + q_off);
                    dh1 = detail::load_block_u16(row1 + s_off);
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                slm[tile0_off + (2 * k + ch_w) * TILE_STRIDE + q_w] = v0[k];
            }
            sycl::group_barrier(sg);
            r0_raw.wa = sycl::vec<uint32_t, 4>{
                slm[tile0_off + lane * TILE_STRIDE + 0], slm[tile0_off + lane * TILE_STRIDE + 1],
                slm[tile0_off + lane * TILE_STRIDE + 2], slm[tile0_off + lane * TILE_STRIDE + 3]};
            r0_raw.wb = sycl::vec<uint32_t, 4>{
                slm[tile0_off + lane * TILE_STRIDE + 4], slm[tile0_off + lane * TILE_STRIDE + 5],
                slm[tile0_off + lane * TILE_STRIDE + 6], slm[tile0_off + lane * TILE_STRIDE + 7]};
            r0_raw.d = df2inj::detail::dev_h2f_u16(dh0);
            sycl::group_barrier(sg);

            if (has1) {
                if constexpr (!OVERLAP_V01) {
                    v1 = detail::load_block_u8(row1 + q_off);
                    dh1 = detail::load_block_u16(row1 + s_off);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    slm[tile0_off + (2 * k + ch_w) * TILE_STRIDE + q_w] = v1[k];
                }
                sycl::group_barrier(sg);
                r1_raw.wa = sycl::vec<uint32_t, 4>{
                    slm[tile0_off + lane * TILE_STRIDE + 0], slm[tile0_off + lane * TILE_STRIDE + 1],
                    slm[tile0_off + lane * TILE_STRIDE + 2], slm[tile0_off + lane * TILE_STRIDE + 3]};
                r1_raw.wb = sycl::vec<uint32_t, 4>{
                    slm[tile0_off + lane * TILE_STRIDE + 4], slm[tile0_off + lane * TILE_STRIDE + 5],
                    slm[tile0_off + lane * TILE_STRIDE + 6], slm[tile0_off + lane * TILE_STRIDE + 7]};
                r1_raw.d = df2inj::detail::dev_h2f_u16(dh1);
                sycl::group_barrier(sg);
            }
        } else if (rem == 8) {
            const detail::Uint4 v0 = detail::load_block_u4(row0 + q_off);
            detail::Uint4 v1{};
            if constexpr (OVERLAP_V01) {
                if (has1) v1 = detail::load_block_u4(row1 + q_off);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                slm[tile0_off + (2 * k + ch_w) * TILE_STRIDE + q_w] = v0[k];
            }
            sycl::group_barrier(sg);
            if (active) {
                const size_t c_sz = static_cast<size_t>(c0 + lane);
                r0_raw.wa = sycl::vec<uint32_t, 4>{
                    slm[tile0_off + lane * TILE_STRIDE + 0], slm[tile0_off + lane * TILE_STRIDE + 1],
                    slm[tile0_off + lane * TILE_STRIDE + 2], slm[tile0_off + lane * TILE_STRIDE + 3]};
                r0_raw.wb = sycl::vec<uint32_t, 4>{
                    slm[tile0_off + lane * TILE_STRIDE + 4], slm[tile0_off + lane * TILE_STRIDE + 5],
                    slm[tile0_off + lane * TILE_STRIDE + 6], slm[tile0_off + lane * TILE_STRIDE + 7]};
                r0_raw.d = df2inj::detail::dev_h2f_u16(
                    df2inj::detail::load_aligned<uint16_t, 2u>(row0 + cols_sz + c_sz * 2u));
            }
            sycl::group_barrier(sg);
            if (has1) {
                if constexpr (!OVERLAP_V01) {
                    v1 = detail::load_block_u4(row1 + q_off);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    slm[tile0_off + (2 * k + ch_w) * TILE_STRIDE + q_w] = v1[k];
                }
                sycl::group_barrier(sg);
                if (active) {
                    const size_t c_sz = static_cast<size_t>(c0 + lane);
                    r1_raw.wa = sycl::vec<uint32_t, 4>{
                        slm[tile0_off + lane * TILE_STRIDE + 0], slm[tile0_off + lane * TILE_STRIDE + 1],
                        slm[tile0_off + lane * TILE_STRIDE + 2], slm[tile0_off + lane * TILE_STRIDE + 3]};
                    r1_raw.wb = sycl::vec<uint32_t, 4>{
                        slm[tile0_off + lane * TILE_STRIDE + 4], slm[tile0_off + lane * TILE_STRIDE + 5],
                        slm[tile0_off + lane * TILE_STRIDE + 6], slm[tile0_off + lane * TILE_STRIDE + 7]};
                    r1_raw.d = df2inj::detail::dev_h2f_u16(
                        df2inj::detail::load_aligned<uint16_t, 2u>(row1 + cols_sz + c_sz * 2u));
                }
                sycl::group_barrier(sg);
            }
        } else if (active) {
            const size_t c_sz = static_cast<size_t>(c0 + lane);
            r0_raw = df2inj::detail::load_q8p_raw(row0, cols_sz, c_sz);
            if (has1) r1_raw = df2inj::detail::load_q8p_raw(row1, cols_sz, c_sz);
        }

        if (active) {
            df2inj::detail::RegVec<M> s0{}, s1{};
            df2inj::detail::unroll<8>([&]<int Q>() {
                const auto o0 = df2inj::detail::decode_word4(r0_raw.template word<Q>(), r0_raw.d);
                const auto o1 = has1 ? df2inj::detail::decode_word4(r1_raw.template word<Q>(), r1_raw.d)
                                     : sycl::vec<float, 4>{0.0f, 0.0f, 0.0f, 0.0f};
                const size_t x_off = (static_cast<size_t>(j * 8 + Q) * 16u + static_cast<size_t>(lane)) * 4u;
                df2inj::detail::unroll<M>([&]<int Im>() {
                    const auto xv = df2inj::detail::load_aligned<sycl::vec<float, 4>, df2inj::X_ALIGN>(
                        xg_xlane + static_cast<size_t>(Im) * ldx_sz + x_off);
                    s0.template at<Im>() = df2inj::detail::mac4(s0.template get<Im>(), o0, xv);
                    if (has1) s1.template at<Im>() = df2inj::detail::mac4(s1.template get<Im>(), o1, xv);
                });
            });
            df2inj::detail::unroll<M>([&]<int Im>() {
                acc0.template at<Im>() += s0.template get<Im>();
                if (has1) acc1.template at<Im>() += s1.template get<Im>();
            });
        }
    }

    df2inj::detail::unroll<M>([&]<int Im>() {
        const float v0 = ink::sg_sum(sg, acc0.template get<Im>());
        if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = v0;
    });
    if (has1) {
        df2inj::detail::unroll<M>([&]<int Im>() {
            const float v1 = ink::sg_sum(sg, acc1.template get<Im>());
            if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0 + 1)] = v1;
        });
    }
}

// Kernel 1: Coalesced Q8_0P FC GEMV (w:fc, M=1..8, 576 B/SG SLM, 0 WG barriers, 0 B priv / 0 B spill, grf_size<128>).
template <int M>
struct Q8PR2CoalescedFcK {
    static_assert(M >= df2inj::M_MIN && M <= df2inj::M_MAX, "Q8PR2CoalescedFcK: M in [1, 8]");
    static constexpr bool OVERLAP_V01 = (M <= 6);

    const uint8_t *W;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int sgw;
    sycl::local_accessor<uint32_t, 1> slm; // sgw * TILE_DWORDS (576 B/SG)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int r0 = (static_cast<int>(it.get_group(0)) * sgw + sgi) * 2;
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        run_q8p_r2_coalesced_sg<M, OVERLAP_V01>(sg, r0, lane, sgi * TILE_DWORDS, slm, ink::gptr(W), rb, rows, cols,
                                                ink::gptr(x), ldx, ink::gptr(y), ldy);
    }
};

// Kernel 2: Coalesced 5-layer batched K+V Q8_0P GEMV (df2_inj_kv5, M=1..8, 576 B/SG SLM, 0 WG barriers, 0 B spill).
template <int M>
struct Q8PR2CoalescedKvBatch5K {
    static_assert(M >= df2inj::M_MIN && M <= df2ib::M_BATCH_MAX, "Q8PR2CoalescedKvBatch5K: M in [1, 8]");

    const uint8_t *wk0, *wk1, *wk2, *wk3, *wk4;
    const uint8_t *wv0, *wv1, *wv2, *wv3, *wv4;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *kc5;
    float *vc5;
    int ldy;
    size_t layer_stride_y;
    int sgw;
    sycl::local_accessor<uint32_t, 1> slm; // sgw * TILE_DWORDS (576 B/SG)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF_SIZE>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const int lkv = static_cast<int>(it.get_group(0)); // 0..9 (2*layer + is_v)
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int r0 = (static_cast<int>(it.get_group(1)) * sgw + sgi) * 2;
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const uint8_t *Wg = nullptr;
        switch (lkv) {
        case 0: Wg = ink::gptr(wk0); break;
        case 1: Wg = ink::gptr(wv0); break;
        case 2: Wg = ink::gptr(wk1); break;
        case 3: Wg = ink::gptr(wv1); break;
        case 4: Wg = ink::gptr(wk2); break;
        case 5: Wg = ink::gptr(wv2); break;
        case 6: Wg = ink::gptr(wk3); break;
        case 7: Wg = ink::gptr(wv3); break;
        case 8: Wg = ink::gptr(wk4); break;
        default: Wg = ink::gptr(wv4); break;
        }
        const int layer = lkv >> 1;
        const bool is_v = (lkv & 1) != 0;
        float *yg = ink::gptr(is_v ? vc5 : kc5) + static_cast<size_t>(layer) * layer_stride_y;

        run_q8p_r2_coalesced_sg<M, false>(sg, r0, lane, sgi * TILE_DWORDS, slm, Wg, rb, rows, cols,
                                          ink::gptr(x), ldx, yg, ldy);
    }
};

// ================================================================================================================
// 4. Launchers
// ================================================================================================================

inline sycl::event launch_concat_feat_xlane(sycl::queue &q, const ConcatFeatXlanePlan &p) {
    const auto &s = p.spec();
    const size_t nwg = (p.total_v4() + ConcatFeatXlaneK::WG - 1u) / ConcatFeatXlaneK::WG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * ConcatFeatXlaneK::WG), sycl::range<1>(ConcatFeatXlaneK::WG)),
            ConcatFeatXlaneK{s.feat, s.out, s.T, s.E, s.c0, s.nc, p.lxl() / 4u, p.total_v4()});
    });
}

inline sycl::event launch_rms_norm_xlane(sycl::queue &q, const RmsNormXlanePlan &p) {
    const auto &s = p.spec();
    const size_t gwi = static_cast<size_t>(s.nrows) * NORM_WG;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NORM_WG / SG_SIZE, h);
        if (s.E == NORM_E_CANON) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(gwi), sycl::range<1>(NORM_WG)),
                RmsNormXlaneK<true>{s.x, s.w, s.yl, s.y, s.E, s.ldx, s.ldy, p.lxl(), s.eps, slm});
        } else {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(gwi), sycl::range<1>(NORM_WG)),
                RmsNormXlaneK<false>{s.x, s.w, s.yl, s.y, s.E, s.ldx, s.ldy, p.lxl(), s.eps, slm});
        }
    });
}

template <int M>
inline sycl::event launch_fc_coalesced_m(sycl::queue &q, const CoalescedFcPlan &p) {
    const auto &s = p.spec();
    if (s.M != M) throw std::invalid_argument("df2injc::launch_fc_coalesced_m: plan M mismatch");
    const size_t slm_dw = static_cast<size_t>(s.sgw) * TILE_DWORDS;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> slm(slm_dw, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(p.global_wi()), sycl::range<1>(p.local_wi())),
            Q8PR2CoalescedFcK<M>{s.W, s.rb, s.rows, s.cols, s.x, s.ldx, s.y, s.ldy, s.sgw, slm});
    });
}

inline sycl::event launch_fc_coalesced(sycl::queue &q, const CoalescedFcPlan &p) {
    switch (p.spec().M) {
    case 1: return launch_fc_coalesced_m<1>(q, p);
    case 2: return launch_fc_coalesced_m<2>(q, p);
    case 3: return launch_fc_coalesced_m<3>(q, p);
    case 4: return launch_fc_coalesced_m<4>(q, p);
    case 5: return launch_fc_coalesced_m<5>(q, p);
    case 6: return launch_fc_coalesced_m<6>(q, p);
    case 7: return launch_fc_coalesced_m<7>(q, p);
    case 8: return launch_fc_coalesced_m<8>(q, p);
    default: throw std::invalid_argument("df2injc::launch_fc_coalesced: M must be in [1, 8]");
    }
}

template <int M>
inline sycl::event launch_kv_batch5_coalesced_m(sycl::queue &q, const CoalescedKvBatch5Plan &p) {
    const auto &s = p.spec();
    if (s.M != M) throw std::invalid_argument("df2injc::launch_kv_batch5_coalesced_m: plan M mismatch");
    const size_t slm_dw = static_cast<size_t>(s.sgw) * TILE_DWORDS;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> slm(slm_dw, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(2 * NL), p.global_dim1()),
                              sycl::range<2>(1u, p.local_dim1())),
            Q8PR2CoalescedKvBatch5K<M>{s.wk[0], s.wk[1], s.wk[2], s.wk[3], s.wk[4],
                                       s.wv[0], s.wv[1], s.wv[2], s.wv[3], s.wv[4],
                                       s.rb, s.rows, s.cols, s.x, s.ldx, s.kc5, s.vc5, s.ldy,
                                       s.layer_stride_y, s.sgw, slm});
    });
}

inline sycl::event launch_kv_batch5_coalesced(sycl::queue &q, const CoalescedKvBatch5Plan &p) {
    switch (p.spec().M) {
    case 1: return launch_kv_batch5_coalesced_m<1>(q, p);
    case 2: return launch_kv_batch5_coalesced_m<2>(q, p);
    case 3: return launch_kv_batch5_coalesced_m<3>(q, p);
    case 4: return launch_kv_batch5_coalesced_m<4>(q, p);
    case 5: return launch_kv_batch5_coalesced_m<5>(q, p);
    case 6: return launch_kv_batch5_coalesced_m<6>(q, p);
    case 7: return launch_kv_batch5_coalesced_m<7>(q, p);
    case 8: return launch_kv_batch5_coalesced_m<8>(q, p);
    default: throw std::invalid_argument("df2injc::launch_kv_batch5_coalesced: M must be in [1, 8]");
    }
}

#endif // !INK_DF2INJC_HOST_ONLY

} // namespace ink::df2injc
