#pragma once
// df2_packed_side0.hpp: Win #61C-2 — Packed Side-0 Conv Output Directly for Q8 QKV and Q4 Gate/Up DPAS.
// Namespace: ink::df2ps0
//
// Mechanism:
//   - Side-0 conv writes FP16 output directly into DPAS-ready packed layout:
//       xh16[((c / 16) * 8 + t) * 16 + (c & 15)]
//     reusing the exact existing 36,864-byte activation buffer (8 * 2304 * 2 B), 0 B SLM, 0 barriers.
//   - Both Q8 QKV (`df2_qkv`, KS=8) and Q4 Gate/Up/SiLU (`df2_ffn_gus`, KS=4) consumers replace
//     8 x 64-byte `Us2` SG16 block reads per K-block `b` with TWO 256-byte `Us8` SG16 block reads
//     at halfword offsets `256 * b` (cols 32*b + 0..15) and `256 * b + 128` (cols 32*b + 16..31).
//   - Preserves exact 0-ULP DPAS operand bits, operand lifetimes, DPAS order, ascending KS=8/4 SLM
//     reduction from +0.0f, and SiLU (`0 B priv / 0 B spill` at `grf_size<128>`, 4,096 B SLM, 1 barrier).
//
// Host-only mode: define INK_DF2PS0_HOST_ONLY before including (no SYCL headers included). Zero macros leaked.

#if defined(INK_DF2PS0_HOST_ONLY)
#ifndef INK_DF2CF_HOST_ONLY
#define INK_DF2CF_HOST_ONLY 1
#define INK_DF2PS0_SET_CF_HOST 1
#endif
#ifndef INK_DF2QKV_HOST_ONLY
#define INK_DF2QKV_HOST_ONLY 1
#define INK_DF2PS0_SET_QKV_HOST 1
#endif
#ifndef INK_DF2Q4_HOST_ONLY
#define INK_DF2Q4_HOST_ONLY 1
#define INK_DF2PS0_SET_Q4_HOST 1
#endif
#endif

#include "df2_conv_fuse.hpp"
#include "df2_qkv_fuse.hpp"
#include "df2_q4_reg.hpp"

#ifdef INK_DF2PS0_SET_Q4_HOST
#undef INK_DF2Q4_HOST_ONLY
#undef INK_DF2PS0_SET_Q4_HOST
#endif
#ifdef INK_DF2PS0_SET_QKV_HOST
#undef INK_DF2QKV_HOST_ONLY
#undef INK_DF2PS0_SET_QKV_HOST
#endif
#ifdef INK_DF2PS0_SET_CF_HOST
#undef INK_DF2CF_HOST_ONLY
#undef INK_DF2PS0_SET_CF_HOST
#endif

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::df2ps0 {

inline constexpr int SLOTS = 8;                           // B = 8 (fixed DPAS M=8)
inline constexpr int SG_SIZE = 16;                        // Xe2 sub-group width
inline constexpr int GRF_SIZE = 128;                      // explicit GRF budget (0 B priv / 0 B spill)
inline constexpr int CONV_WG = 128;                       // 8 SGs/WG (matches df2cf::CONV_WG)
inline constexpr int MAX_CONV_K = dflash2::MAX_CONV_K;    // 8
inline constexpr int PACK_BLOCK_H16 = 256;                // 2 * 8 * 16 halfwords per K-block (32 cols x 8 slots)
inline constexpr int PACK_STEP_H16 = 128;                 // 8 * 16 halfwords per DPAS step (16 cols x 8 slots)
inline constexpr size_t ALIGN_PACKED_H16 = 16;            // matches df2qkv::ALIGN_X and df2q4::ALIGN_X

// Bijective packed index for slot t in [0..7], channel c in [0..E-1] (E % 16 == 0).
constexpr size_t packed_h16_index(int t, int c) noexcept {
    return (static_cast<size_t>(c >> 4) * static_cast<size_t>(SLOTS) + static_cast<size_t>(t)) *
               static_cast<size_t>(SG_SIZE) +
           static_cast<size_t>(c & 15);
}

// ================================================================================================================
// 1. Immutable Fail-Closed Plan: Packed Side-0 FP16-Only Conv Producer
// ================================================================================================================

struct ConvSide0PackedInput {
    int block_size = 0;          // must be 8 (SLOTS)
    int hidden_size = 0;         // E > 0, multiple of 32 (divisible by group_size)
    int kernel_size = 0;         // K in [1, MAX_CONV_K]
    int group_size = 0;          // G > 0, divides E
    int side = 0;                // must be 0 (pre-op)

    const float *hidden = nullptr;
    size_t hidden_elems = 0;     // >= 8 * E

    const float *dynamic = nullptr;
    size_t dynamic_elems = 0;    // >= 8 * 2 * K * (E / G)

    const float *base = nullptr;
    size_t base_elems = 0;       // >= 2 * K * E

    uint16_t *out_h16 = nullptr; // 16-byte aligned packed FP16 output (uint16_t storage), disjoint from inputs
#ifndef INK_DF2PS0_HOST_ONLY
    sycl::half *out_half = nullptr; // 16-byte aligned packed FP16 output (live sycl::half storage), disjoint from inputs
#endif
    size_t out_h16_elems = 0;    // >= 8 * E
};

class ConvSide0PackedPlan {
  public:
    ConvSide0PackedPlan() = delete;
    ConvSide0PackedPlan(const ConvSide0PackedPlan &) = default;
    ConvSide0PackedPlan(ConvSide0PackedPlan &&) = default;
    ConvSide0PackedPlan &operator=(const ConvSide0PackedPlan &) = delete;
    ConvSide0PackedPlan &operator=(ConvSide0PackedPlan &&) = delete;

    static bool validate(const ConvSide0PackedInput &in, const char **why = nullptr) noexcept {
        using namespace dflash2::detail;
        auto fail = [&](const char *msg) noexcept -> bool {
            if (why) *why = msg;
            return false;
        };
        if (in.block_size != SLOTS) return fail("ConvSide0Packed requires block_size == 8");
        if (in.hidden_size <= 0 || (in.hidden_size % 32) != 0)
            return fail("ConvSide0Packed requires hidden_size > 0 and multiple of 32");
        if (in.kernel_size < 1 || in.kernel_size > MAX_CONV_K) return fail("kernel_size out of [1, MAX_CONV_K]");
        if (in.group_size <= 0 || (in.hidden_size % in.group_size) != 0)
            return fail("group_size must positively divide hidden_size");
        if (in.side != 0) return fail("ConvSide0Packed requires side == 0");

        const size_t B = static_cast<size_t>(in.block_size);
        const size_t E = static_cast<size_t>(in.hidden_size);
        const size_t K = static_cast<size_t>(in.kernel_size);
        const size_t n_groups = static_cast<size_t>(in.hidden_size / in.group_size);

        size_t be = 0, dyn_row = 0, dyn_need = 0, base_need = 0;
        if (!mul_ok(B, E, be) || be > static_cast<size_t>(INT_MAX)) return fail("B * E overflows INT_MAX");
        if (!mul3_ok(2u, K, n_groups, dyn_row) || !mul_ok(B, dyn_row, dyn_need)) return fail("dynamic size overflow");
        if (!mul3_ok(2u, K, E, base_need)) return fail("base size overflow");

        if (!in.hidden || !in.dynamic || !in.base) return fail("required pointer is null");
#ifndef INK_DF2PS0_HOST_ONLY
        if ((in.out_h16 != nullptr) == (in.out_half != nullptr))
            return fail("exactly one of out_h16 or out_half must be non-null");
        const void *out_ptr = in.out_half ? static_cast<const void *>(in.out_half) : static_cast<const void *>(in.out_h16);
#else
        if (!in.out_h16) return fail("required pointer is null");
        const void *out_ptr = static_cast<const void *>(in.out_h16);
#endif
        if (!aligned_ok(in.hidden, alignof(float)) || !aligned_ok(in.dynamic, alignof(float)) ||
            !aligned_ok(in.base, alignof(float))) {
            return fail("float input pointer not 4-byte aligned");
        }
        if (!aligned_ok(out_ptr, ALIGN_PACKED_H16)) return fail("out_h16 must be 16-byte aligned");

        if (in.hidden_elems < be) return fail("hidden_elems smaller than 8 * E");
        if (in.dynamic_elems < dyn_need) return fail("dynamic_elems smaller than 8 * 2 * K * n_groups");
        if (in.base_elems < base_need) return fail("base_elems smaller than 2 * K * E");
        if (in.out_h16_elems < be) return fail("out_h16_elems smaller than 8 * E");

        size_t h_bytes = 0, d_bytes = 0, b_bytes = 0, oh_bytes = 0;
        if (!mul_ok(in.hidden_elems, sizeof(float), h_bytes) ||
            !mul_ok(in.dynamic_elems, sizeof(float), d_bytes) ||
            !mul_ok(in.base_elems, sizeof(float), b_bytes) ||
            !mul_ok(in.out_h16_elems, sizeof(uint16_t), oh_bytes)) {
            return fail("buffer byte size overflow");
        }
        if (!range_ok(in.hidden, h_bytes) || !range_ok(in.dynamic, d_bytes) || !range_ok(in.base, b_bytes) ||
            !range_ok(out_ptr, oh_bytes)) {
            return fail("buffer extent overflows address space");
        }
        if (ranges_overlap(out_ptr, oh_bytes, in.hidden, h_bytes) ||
            ranges_overlap(out_ptr, oh_bytes, in.dynamic, d_bytes) ||
            ranges_overlap(out_ptr, oh_bytes, in.base, b_bytes)) {
            return fail("out_h16 overlaps an input buffer");
        }
        return true;
    }

    static ConvSide0PackedPlan make(const ConvSide0PackedInput &in) {
        const char *why = nullptr;
        if (!validate(in, &why)) {
            throw std::invalid_argument(std::string("ink::df2ps0::ConvSide0PackedPlan::make: ") +
                                        (why ? why : "invalid input"));
        }
        return ConvSide0PackedPlan(in);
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
    uint16_t *out_h16() const noexcept { return in_.out_h16; }
#ifndef INK_DF2PS0_HOST_ONLY
    sycl::half *out_half() const noexcept { return in_.out_half; }
#endif

  private:
    explicit ConvSide0PackedPlan(const ConvSide0PackedInput &in) noexcept : in_(in) {}
    ConvSide0PackedInput in_;
};

static_assert(!std::is_default_constructible_v<ConvSide0PackedPlan> &&
                  !std::is_copy_assignable_v<ConvSide0PackedPlan> &&
                  !std::is_move_assignable_v<ConvSide0PackedPlan>,
              "ConvSide0PackedPlan must be immutable");

// ================================================================================================================
// 2. Immutable Fail-Closed Plans: Packed Consumers (Q8 QKV & Q4 Gate/Up/SiLU)
// ================================================================================================================

class QkvPackedPlan {
  public:
    QkvPackedPlan() = delete;
    QkvPackedPlan(const QkvPackedPlan &) = default;
    QkvPackedPlan(QkvPackedPlan &&) = default;
    QkvPackedPlan &operator=(const QkvPackedPlan &) = delete;
    QkvPackedPlan &operator=(QkvPackedPlan &&) = delete;

    static bool validate(const df2qkv::QkvSpec &s, const char **why = nullptr) noexcept {
        return df2qkv::QkvPlan::validate(s, why);
    }

    static QkvPackedPlan make(const df2qkv::QkvSpec &s) {
        return QkvPackedPlan(df2qkv::QkvPlan::make(s));
    }

    const df2qkv::QkvSpec &spec() const noexcept { return inner_.spec(); }
    int Nq() const noexcept { return inner_.Nq(); }
    int Nk() const noexcept { return inner_.Nk(); }
    int Nv() const noexcept { return inner_.Nv(); }
    int K() const noexcept { return inner_.K(); }
    int kb() const noexcept { return inner_.kb(); }
    int kbs() const noexcept { return inner_.kbs(); }
    int wgs_q() const noexcept { return inner_.wgs_q(); }
    int wgs_k() const noexcept { return inner_.wgs_k(); }
    int wgs_v() const noexcept { return inner_.wgs_v(); }
    int nwg() const noexcept { return inner_.nwg(); }
    size_t global_wi() const noexcept { return inner_.global_wi(); }

  private:
    explicit QkvPackedPlan(const df2qkv::QkvPlan &p) noexcept : inner_(p) {}
    df2qkv::QkvPlan inner_;
};

static_assert(!std::is_default_constructible_v<QkvPackedPlan> &&
                  !std::is_copy_assignable_v<QkvPackedPlan> &&
                  !std::is_move_assignable_v<QkvPackedPlan>,
              "QkvPackedPlan must be immutable");

class GateUpSiluPackedPlan {
  public:
    GateUpSiluPackedPlan() = delete;
    GateUpSiluPackedPlan(const GateUpSiluPackedPlan &) = default;
    GateUpSiluPackedPlan(GateUpSiluPackedPlan &&) = default;
    GateUpSiluPackedPlan &operator=(const GateUpSiluPackedPlan &) = delete;
    GateUpSiluPackedPlan &operator=(GateUpSiluPackedPlan &&) = delete;

    static bool validate(const df2q4::GateUpSiluPlanInput &in, const char **why = nullptr) noexcept {
        return df2q4::GateUpSiluPlan::validate(in, why);
    }

    static GateUpSiluPackedPlan make(const df2q4::GateUpSiluPlanInput &in) {
        return GateUpSiluPackedPlan(df2q4::GateUpSiluPlan::make(in));
    }

    int N() const noexcept { return inner_.N(); }
    int K() const noexcept { return inner_.K(); }
    int ntiles() const noexcept { return inner_.ntiles(); }
    int kb() const noexcept { return inner_.kb(); }
    int kbs() const noexcept { return inner_.kbs(); }
    int nwg() const noexcept { return inner_.nwg(); }
    const uint8_t *W_gate() const noexcept { return inner_.W_gate(); }
    const uint8_t *W_up() const noexcept { return inner_.W_up(); }
    const uint16_t *X() const noexcept { return inner_.X(); }
    uint16_t *GH() const noexcept { return inner_.GH(); }

  private:
    explicit GateUpSiluPackedPlan(const df2q4::GateUpSiluPlan &p) noexcept : inner_(p) {}
    df2q4::GateUpSiluPlan inner_;
};

static_assert(!std::is_default_constructible_v<GateUpSiluPackedPlan> &&
                  !std::is_copy_assignable_v<GateUpSiluPackedPlan> &&
                  !std::is_move_assignable_v<GateUpSiluPackedPlan>,
              "GateUpSiluPackedPlan must be immutable");

// ================================================================================================================
// 3. Pure-Host 0-ULP Reference Implementations
// ================================================================================================================

inline void conv_side0_packed_host(const ConvSide0PackedPlan &plan) noexcept {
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
    uint16_t *out_h16 = plan.out_h16();

    const size_t base_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(E);
    const size_t k_ng = static_cast<size_t>(K) * static_cast<size_t>(n_groups);

    for (int t = 0; t < B; ++t) {
        const size_t dyn_row = static_cast<size_t>(t) * (2u * k_ng) + static_cast<size_t>(side) * k_ng;
        for (int c = 0; c < E; ++c) {
            const int g = c / G;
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
            out_h16[packed_h16_index(t, c)] = dflash2::detail::f32_to_f16_bits(acc);
        }
    }
}

namespace detail {

inline void run_q8_packed_proj_host(const uint8_t *W, const uint16_t *X_packed, float *Y,
                                    int N, int K) noexcept {
    constexpr int KS = df2qkv::KS_FIXED;
    const int ntiles = N / dspreg::TILE_ROWS;
    const int KB = K / dspreg::TILE_K;
    const int kbs = KB / KS;

    for (int nt = 0; nt < ntiles; ++nt) {
        float red[dspreg::SLM_RED_FLOATS];
        for (int sgi = 0; sgi < dspreg::WG_SG; ++sgi) {
            const int b0 = sgi * kbs;
            const uint8_t *wt = W + dspreg::tile_byte_offset(nt, KB, b0);
            float acc[SLOTS][SG_SIZE]{};
            for (int b = 0; b < kbs; ++b) {
                const uint8_t *tile = wt + static_cast<size_t>(b) * dspreg::TILE_BYTES;
                const uint16_t *x_blk = X_packed + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    uint32_t bw0[8], bw1[8];
                    dspreg::decode_tile_lane_bwords(tile, ln, bw0, bw1);
                    for (int t = 0; t < SLOTS; ++t) {
                        const uint16_t *xr0 = x_blk + static_cast<size_t>(t) * SG_SIZE;
                        const uint16_t *xr1 = x_blk + PACK_STEP_H16 + static_cast<size_t>(t) * SG_SIZE;
                        acc[t][ln] = dspreg::detail::host_dpas_dot16(xr0, bw0, acc[t][ln]);
                        acc[t][ln] = dspreg::detail::host_dpas_dot16(xr1, bw1, acc[t][ln]);
                    }
                }
            }
            for (int t = 0; t < SLOTS; ++t)
                for (int ln = 0; ln < SG_SIZE; ++ln) red[sgi * 128 + t * 16 + ln] = acc[t][ln];
        }
        for (int li = 0; li < dspreg::WG_ITEMS; ++li) {
            float v = 0.0f;
            for (int k2 = 0; k2 < KS; ++k2) v = v + red[k2 * 128 + li];
            Y[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] = v;
        }
    }
}

} // namespace detail

inline void qkv_packed_host(const QkvPackedPlan &plan) noexcept {
    const df2qkv::QkvSpec &s = plan.spec();
    detail::run_q8_packed_proj_host(s.Wq, s.X, s.Yq, s.Nq, s.K);
    detail::run_q8_packed_proj_host(s.Wk, s.X, s.Yk, s.Nk, s.K);
    detail::run_q8_packed_proj_host(s.Wv, s.X, s.Yv, s.Nv, s.K);
}

inline void gate_up_silu_packed_host(const GateUpSiluPackedPlan &plan) noexcept {
    const int N = plan.N(), ntiles = plan.ntiles(), KB = plan.kb(), kbs = plan.kbs();
    const uint8_t *Wg = plan.W_gate(), *Wu = plan.W_up();
    const uint16_t *X_packed = plan.X();
    uint16_t *GH = plan.GH();

    for (int nt = 0; nt < ntiles; ++nt) {
        float red[dspreg::SLM_RED_FLOATS];
        for (int sgi = 0; sgi < df2q4::WG_SG; ++sgi) {
            const bool is_up = (sgi >= df2q4::GUS_KS);
            const int ks = sgi & (df2q4::GUS_KS - 1);
            const int b0 = ks * kbs;
            const uint8_t *wt = (is_up ? Wu : Wg) + df2q4::tile_byte_offset(nt, KB, b0);
            float acc[SLOTS][SG_SIZE]{};
            for (int b = 0; b < kbs; ++b) {
                const uint8_t *tile = wt + static_cast<size_t>(b) * df2q4::TILE_BYTES;
                const uint16_t *x_blk = X_packed + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    uint32_t bw0[8], bw1[8];
                    df2q4::detail::decode_tile_lane_bwords(tile, ln, bw0, bw1);
                    for (int t = 0; t < SLOTS; ++t) {
                        const uint16_t *xr0 = x_blk + static_cast<size_t>(t) * SG_SIZE;
                        const uint16_t *xr1 = x_blk + PACK_STEP_H16 + static_cast<size_t>(t) * SG_SIZE;
                        acc[t][ln] = dspreg::detail::host_dpas_dot16(xr0, bw0, acc[t][ln]);
                        acc[t][ln] = dspreg::detail::host_dpas_dot16(xr1, bw1, acc[t][ln]);
                    }
                }
            }
            for (int t = 0; t < SLOTS; ++t)
                for (int ln = 0; ln < SG_SIZE; ++ln) red[sgi * 128 + t * 16 + ln] = acc[t][ln];
        }
        for (int li = 0; li < df2q4::WG_ITEMS; ++li) {
            float g = 0.0f, u = 0.0f;
            for (int k2 = 0; k2 < df2q4::GUS_KS; ++k2) {
                g = g + red[k2 * 128 + li];
                u = u + red[(df2q4::GUS_KS + k2) * 128 + li];
            }
            const float out_v = (g / (1.0f + std::exp(-g))) * u;
            GH[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] =
                dspreg::f32_to_f16_bits(out_v);
        }
    }
}

// ================================================================================================================
// 4. SYCL Device Kernels (grf_size<128>, reqd_sub_group_size(16), 0 B priv / 0 B spill)
// ================================================================================================================

#ifndef INK_DF2PS0_HOST_ONLY

namespace detail {

using Us8 = unsigned short __attribute__((ext_vector_type(8)));
static_assert(sizeof(Us8) == 16, "ink::df2ps0: unexpected Us8 size");

// Exact 0-ULP ConvK evaluation for explicit (t, c).
inline float eval_conv_tc_dev(const float *hidden, const float *dynamic, const float *base,
                              int t, int c, int E, int K, int G, int n_groups, int n_taps, int side) noexcept {
    const int g = c / G;
    const size_t base_side_off = static_cast<size_t>(side) * static_cast<size_t>(K) * static_cast<size_t>(E);
    const size_t k_ng = static_cast<size_t>(K) * static_cast<size_t>(n_groups);
    const size_t dyn_row = static_cast<size_t>(t) * (2u * k_ng) + static_cast<size_t>(side) * k_ng;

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
    return acc;
}

// Load BOTH 8 x 16 FP16 A tiles for K-block `b_global` using ONLY TWO 256-byte SG16 `Us8` block reads
// (at halfword offsets 256*b_global and 256*b_global + 128), replacing 8 x 64-byte `Us2` block reads.
inline void load_a_pair_packed(const uint16_t *x_blk, dspreg::detail::Short8 &a0, dspreg::detail::Short8 &a1) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp0 = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        x_blk);
    const auto mp1 = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(
        x_blk + PACK_STEP_H16);
    const Us8 v0 = __spirv_SubgroupBlockReadINTEL<Us8>(mp0.get_decorated());
    const Us8 v1 = __spirv_SubgroupBlockReadINTEL<Us8>(mp1.get_decorated());
#pragma unroll
    for (int t = 0; t < SLOTS; ++t) {
        a0[t] = static_cast<short>(v0[t]);
        a1[t] = static_cast<short>(v1[t]);
    }
#else
    for (int t = 0; t < SLOTS; ++t) {
        a0[t] = static_cast<short>(x_blk[t * SG_SIZE]);
        a1[t] = static_cast<short>(x_blk[PACK_STEP_H16 + t * SG_SIZE]);
    }
#endif
}

} // namespace detail

// Producer variant A (Flat grid, same thread mapping as ConvSide0H16K, packed store):
// 0 B SLM, 0 barriers, grf_size<128>, reqd_sub_group_size(16).
template <typename OutT>
struct ConvSide0PackedFlatKT {
    static_assert(std::is_same_v<OutT, uint16_t> || std::is_same_v<OutT, sycl::half>,
                  "ConvSide0PackedFlatKT: OutT must be uint16_t or sycl::half");
    static constexpr int WG = CONV_WG;

    const float *hidden;
    const float *dynamic;
    const float *base;
    OutT *out_h16;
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
        const float acc = detail::eval_conv_tc_dev(hidden, dynamic, base, t, c, E, K, G, n_groups, n_taps, side);
        if constexpr (std::is_same_v<OutT, sycl::half>) {
            out_h16[packed_h16_index(t, c)] = static_cast<sycl::half>(acc);
        } else {
            out_h16[packed_h16_index(t, c)] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(acc));
        }
    }
};
using ConvSide0PackedFlatK = ConvSide0PackedFlatKT<uint16_t>;
using ConvSide0PackedFlatHalfK = ConvSide0PackedFlatKT<sycl::half>;

// Producer variant B (Tile grid: 1 WG = 1 8x16 packed tile, contiguous 256 B store + L1 base/hidden reuse):
// 0 B SLM, 0 barriers, grf_size<128>, reqd_sub_group_size(16).
template <typename OutT>
struct ConvSide0PackedTileKT {
    static_assert(std::is_same_v<OutT, uint16_t> || std::is_same_v<OutT, sycl::half>,
                  "ConvSide0PackedTileKT: OutT must be uint16_t or sycl::half");
    static constexpr int WG = CONV_WG;

    const float *hidden;
    const float *dynamic;
    const float *base;
    OutT *out_h16;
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
        const size_t tid = it.get_global_id(0);
        const size_t total = static_cast<size_t>(B) * static_cast<size_t>(E);
        if (tid >= total) return;
        const int c16 = static_cast<int>(tid >> 7);
        const int t = static_cast<int>((tid >> 4) & 7u);
        const int c = (c16 << 4) | static_cast<int>(tid & 15u);
        const float acc = detail::eval_conv_tc_dev(hidden, dynamic, base, t, c, E, K, G, n_groups, n_taps, side);
        if constexpr (std::is_same_v<OutT, sycl::half>) {
            out_h16[tid] = static_cast<sycl::half>(acc);
        } else {
            out_h16[tid] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(acc));
        }
    }
};
using ConvSide0PackedTileK = ConvSide0PackedTileKT<uint16_t>;
using ConvSide0PackedTileHalfK = ConvSide0PackedTileKT<sycl::half>;

// Packed Q8 QKV Consumer (KS=8, 4,096 B SLM, 1 local-space barrier, grf_size<128>, 0 B priv / 0 B spill).
template <int KS = df2qkv::KS_FIXED>
struct DspFfnQkvRegPackedK {
    static_assert(KS == df2qkv::KS_FIXED, "ink::df2ps0::DspFfnQkvRegPackedK: KS must be 8");
    static constexpr int T = SLOTS;
    static constexpr int NSG = df2qkv::WG_SG;
    static constexpr int NTW = NSG / KS; // 1 tile per WG
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *Wq;
    const uint8_t *Wk;
    const uint8_t *Wv;
    const uint16_t *X;
    float *Yq;
    float *Yk;
    float *Yv;
    int Nq;
    int Nk;
    int Nv;
    int wgs_q;
    int wgs_k;
    int KB;
    int kbs;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const int ks = sgi;

        const bool is_q = (wg < wgs_q);
        const bool is_k = (!is_q) && (wg < wgs_q + wgs_k);
        const uint8_t *W = is_q ? Wq : (is_k ? Wk : Wv);
        float *Y = is_q ? Yq : (is_k ? Yk : Yv);
        const int N = is_q ? Nq : (is_k ? Nk : Nv);
        const int nt = is_q ? wg : (is_k ? (wg - wgs_q) : (wg - wgs_q - wgs_k));

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        const int b0 = ks * kbs;
        const uint8_t *wt = W + dspreg::tile_byte_offset(nt, KB, b0);

        dspreg::detail::Uint8 cur_q = dspreg::detail::load_tile_codes(wt);
        float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(dspreg::detail::load_tile_scale_bits(wt)));

        for (int b = 0; b < kbs; ++b) {
            const int bb = (b + 1 < kbs) ? (b + 1) : b;
            const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(df2qkv::TILE_BYTES);

            const dspreg::detail::Uint8 nxt_q = dspreg::detail::load_tile_codes(nx);
            const uint16_t nxt_d_bits = dspreg::detail::load_tile_scale_bits(nx);

            const uint16_t *x_blk = X + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
            dspreg::detail::Short8 a0, a1;
            detail::load_a_pair_packed(x_blk, a0, a1);

            const dspreg::detail::Int8 b_step0 =
                dspreg::detail::decode_step_b(cur_q[0], cur_q[1], cur_q[2], cur_q[3], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a0, b_step0, acc);

            const dspreg::detail::Int8 b_step1 =
                dspreg::detail::decode_step_b(cur_q[4], cur_q[5], cur_q[6], cur_q[7], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a1, b_step1, acc);

            cur_q = nxt_q;
            cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        float v = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            v = v + red[k2 * 128 + li];
        }
        Y[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] = v;
    }
};

// Packed Q4 Gate/Up/SiLU Consumer (KS=4 gate + KS=4 up, 4,096 B SLM, 1 local-space barrier, grf_size<128>).
struct DspQ4GateUpSiluPackedK {
    static constexpr int T = SLOTS;
    static constexpr int NSG = df2q4::WG_SG;
    static constexpr int KS = df2q4::GUS_KS;
    static constexpr int GRF = GRF_SIZE;

    const uint8_t *W_gate;
    const uint8_t *W_up;
    const uint16_t *X;
    sycl::half *GH;
    int N;
    int KB;
    int kbs;
    sycl::local_accessor<float, 1> red;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int nt = static_cast<int>(it.get_group(0));
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int li = static_cast<int>(it.get_local_id(0));
        const bool is_up = (sgi >= KS);
        const int ks = sgi & (KS - 1);

        dspreg::detail::Float8 acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int b0 = ks * kbs;
        const uint8_t *wt = (is_up ? W_up : W_gate) + df2q4::tile_byte_offset(nt, KB, b0);

        df2q4::detail::Uint4 cur_q = df2q4::detail::load_q4_tile_codes(wt);
        float cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(df2q4::detail::load_q4_tile_scale_bits(wt)));

        for (int b = 0; b < kbs; ++b) {
            const int bb = (b + 1 < kbs) ? (b + 1) : b;
            const uint8_t *nx = wt + static_cast<size_t>(bb) * static_cast<size_t>(df2q4::TILE_BYTES);

            const df2q4::detail::Uint4 nxt_q = df2q4::detail::load_q4_tile_codes(nx);
            const uint16_t nxt_d_bits = df2q4::detail::load_q4_tile_scale_bits(nx);

            const uint16_t *x_blk = X + static_cast<size_t>(b0 + b) * static_cast<size_t>(PACK_BLOCK_H16);
            dspreg::detail::Short8 a0, a1;
            detail::load_a_pair_packed(x_blk, a0, a1);

            const dspreg::detail::Int8 b0w = df2q4::detail::decode_q4_step_b(cur_q[0], cur_q[1], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a0, b0w, acc);

            const dspreg::detail::Int8 b1w = df2q4::detail::decode_q4_step_b(cur_q[2], cur_q[3], cur_d);
            acc = dspreg::detail::dpas_f16_8x16x16(a1, b1w, acc);

            cur_q = nxt_q;
            cur_d = static_cast<float>(sycl::bit_cast<sycl::half>(nxt_d_bits));
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            red[sgi * 128 + t * 16 + ln] = acc[t];
        }

        it.barrier(sycl::access::fence_space::local_space);

        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KS; ++k2) {
            g = g + red[k2 * 128 + li];
            u = u + red[(KS + k2) * 128 + li];
        }
        const float out_v = (g / (1.0f + sycl::exp(-g))) * u;
        GH[static_cast<size_t>(li / 16) * static_cast<size_t>(N) + static_cast<size_t>(nt * 16 + (li % 16))] =
            static_cast<sycl::half>(out_v);
    }
};

// ---- Launchers -------------------------------------------------------------------------------------------------

inline sycl::event launch_conv_side0_packed_flat(sycl::queue &q, const ConvSide0PackedPlan &plan) {
    if (!plan.out_h16())
        throw std::invalid_argument("ink::df2ps0::launch_conv_side0_packed_flat: plan uses out_half");
    const size_t total = static_cast<size_t>(plan.B()) * static_cast<size_t>(plan.E());
    const size_t nwg = (total + ConvSide0PackedFlatK::WG - 1u) / ConvSide0PackedFlatK::WG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * ConvSide0PackedFlatK::WG), sycl::range<1>(ConvSide0PackedFlatK::WG)),
            ConvSide0PackedFlatK{plan.hidden(), plan.dynamic(), plan.base(), plan.out_h16(),
                                 plan.B(), plan.E(), plan.K(), plan.G(), plan.n_groups(), plan.n_taps(), plan.side()});
    });
}

inline sycl::event launch_conv_side0_packed_tile(sycl::queue &q, const ConvSide0PackedPlan &plan) {
    if (!plan.out_h16())
        throw std::invalid_argument("ink::df2ps0::launch_conv_side0_packed_tile: use launch_conv_side0_packed_tile_half for sycl::half");
    const size_t total = static_cast<size_t>(plan.B()) * static_cast<size_t>(plan.E());
    const size_t nwg = (total + ConvSide0PackedTileK::WG - 1u) / ConvSide0PackedTileK::WG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * ConvSide0PackedTileK::WG), sycl::range<1>(ConvSide0PackedTileK::WG)),
            ConvSide0PackedTileK{plan.hidden(), plan.dynamic(), plan.base(), plan.out_h16(),
                                 plan.B(), plan.E(), plan.K(), plan.G(), plan.n_groups(), plan.n_taps(), plan.side()});
    });
}

inline sycl::event launch_conv_side0_packed_tile_half(sycl::queue &q, const ConvSide0PackedPlan &plan) {
    if (!plan.out_half())
        throw std::invalid_argument("ink::df2ps0::launch_conv_side0_packed_tile_half: plan must specify out_half");
    const size_t total = static_cast<size_t>(plan.B()) * static_cast<size_t>(plan.E());
    const size_t nwg = (total + ConvSide0PackedTileHalfK::WG - 1u) / ConvSide0PackedTileHalfK::WG;
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * ConvSide0PackedTileHalfK::WG), sycl::range<1>(ConvSide0PackedTileHalfK::WG)),
            ConvSide0PackedTileHalfK{plan.hidden(), plan.dynamic(), plan.base(), plan.out_half(),
                                     plan.B(), plan.E(), plan.K(), plan.G(), plan.n_groups(), plan.n_taps(), plan.side()});
    });
}

inline sycl::event launch_qkv_packed(sycl::queue &q, const QkvPackedPlan &p, const sycl::event *dep = nullptr) {
    const df2qkv::QkvSpec &s = p.spec();
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> red(df2qkv::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(p.global_wi()), sycl::range<1>(df2qkv::WG_ITEMS)),
            DspFfnQkvRegPackedK<df2qkv::KS_FIXED>{s.Wq, s.Wk, s.Wv, s.X, s.Yq, s.Yk, s.Yv,
                                                  s.Nq, s.Nk, s.Nv, p.wgs_q(), p.wgs_k(), p.kb(), p.kbs(), red});
    });
}

inline sycl::event launch_gate_up_silu_packed(sycl::queue &q, const GateUpSiluPackedPlan &plan,
                                              const sycl::event *dep = nullptr) {
    const size_t global_wi = static_cast<size_t>(plan.nwg()) * static_cast<size_t>(df2q4::WG_ITEMS);
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> red(dspreg::SLM_RED_FLOATS, h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_wi), sycl::range<1>(df2q4::WG_ITEMS)),
            DspQ4GateUpSiluPackedK{plan.W_gate(), plan.W_up(), plan.X(), reinterpret_cast<sycl::half *>(plan.GH()),
                                   plan.N(), plan.kb(), plan.kbs(), red});
    });
}

#endif // INK_DF2PS0_HOST_ONLY

} // namespace ink::df2ps0
