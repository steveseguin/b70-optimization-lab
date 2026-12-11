#pragma once
// xmx_nvfp4_dec.hpp: Round 14 A1 screen (a study header: production xmx_moe.hpp / xmx_moe_down_tail.hpp are untouched).
// Exact NVFP4 -> bf16 decoders for the one-token XFull body, i.e. the gate|up product xm::full_prod<1, 0, 4, 2, 128, 8, 1>
// and the fused down + FFN tail dt::DownTail<1, 0, true> (44 of the 48 applications of a plain decode step). Each arm
// forms the 8 packed bf16 pairs of one B-tile column (lane n = row n of a 16-row block) in DPAS operand order:
//   word j = bf16(value 2j) | bf16(value 2j + 1) << 16, value i < 8 = the low nibble of code byte i, 8 + i its high
//   nibble (xm::decode16's order; xm::decode_raw writes the same words to local memory for XProd).
//
// Exactness (every arm, every (code, scale byte) pair, sign of zero included): the incumbent's value is the float
//   kv(c) x 2^-15 x (ue4m3_bits(sc) x 2^15), kv = 2 |E2M1| in {0, 1, 2, 3, 4, 6, 8, 12} with the code's sign, and
//   ue4m3_bits = UE4M3 / 2 with byte 0x7F -> +0 (bit 7 ignored otherwise: 0xFF is 240, 0x80 is 0). Its significand has
//   at most 2 x 4 = 6 bits, so the float product is exact, its low 16 bits are ZERO and its bf16 is its top 16 bits;
//   its sign is always the code's sign bit (code 8 gives -0; a negative code at a zero scale gives -0). |v| >= 2^-10 or
//   v = 0, and |v| <= 2880: no float or bf16 subnormal, no Inf, no NaN can occur.
//
// Arms (ARM):
//   0 INC     the incumbent: NVFP4P::pair half codes (codes 0, 1, 8, 9 on half subnormals), fp16 -> fp32, x the scale
//             ue4m3_bits(sc) x 2^15 (pl::ue4m3_bits: integer exponent / mantissa fields, a separate e = 0 path, the 0x7F
//             select, x 32768), top halves. On the card INC is xm::decode_vals / xm::decode_raw themselves; DecInc below
//             is their line-for-line host copy (the control the host test checks against an independent reference).
//   1 PPAIR   the same half codes and per-value fp16 -> fp32 x d, but (a) the scale from ONE half conversion: the UE4M3
//             byte's low 7 bits are already a half's exponent and top mantissa fields, h = (sc << 7) & 0x3F80 is
//             ue4m3_bits(sc) x 2^-7 exactly (e = 0 lands on half subnormals, converted exactly as the codes 1 / 9 are),
//             d = f(h) x 2^22, 0x7F -> +0 by one select; and (b) the pair word (bits(F_lo) >> 16) | bits(F_hi) with no
//             0xFFFF0000 mask (F_hi's low 16 bits are zero, above). With DLV 1 these 8 words ARE the DPAS B operand;
//             with DLV 0 the 16 floats' top halves go to joint_matrix_apply element by element, as INC's do.
//   2 PPAIR2  PPAIR's half codes and scale, but each bf16 made by the card's own fp32 -> bf16 conversion
//             (__spirv_ConvertFToBF16INTEL, round to nearest even of an exact value = the value) and written as one of
//             the 16 halfword lanes of the B operand (a ushort16 bit-cast to int8 for DLV 1): no shift / or pack, so the
//             compiler may write each conversion (or a mixed-mode multiply) straight into its operand halfword.
// Delivery (DLV):
//   0 JM      production's route: joint_matrix B filled element by element (joint_matrix_apply), A and C joint_matrix.
//   1 BI      the B operand as the 8 words: the SIMD16 DPAS builtin intel_sub_group_bf16_bf16_matrix_mad_k16(short a,
//             int8 b, float acc) (IGC __builtin_IB_sub_group16_fdpas_f_f_bf_bf_8_1, the instruction joint_matrix_mad
//             issues for an M = 1 bf16 tile; libigc has the overload _Z40..._k16sDv8_if); A = input part k at lane k by
//             a sub-group block read (ALD 1, default), joint_matrix_load + a one-element apply (ALD 0) or a lane load
//             (ALD 2); C, the segment fold and the store as floats (M = 1: one accumulator element per lane).
// Unchanged in every arm: xm::fetchn<4> (the 4-step SOA fetch), the L1 prefetch 8 steps ahead, the work-group geometry
// (1,152 sub-groups), the three bf16 input parts, c1 / c23 from +0 per segment of 16 steps, c1 = c1 + c23 and
// tot = tot + c1, the epilogues (SITU act + split3_store; fz::combine / conv_out / conv_save), every address.
//
// Host-safe part (no SYCL) first: tools/test_nvfp4_dec.cpp includes this header with -DINK_NVFP4_DEC_HOST_ONLY and runs
// the very decoder templates below with HostOps (an exact model of the card's fp16 -> fp32 and fp32 -> bf16).
// The device part (XFullD, DownTailD, gate_up, down_tail) is for tools/benches/{isa,bench}_nvfp4_dec.cpp only.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ink::nvd {
constexpr uint32_t MAG2 = 0x0E000E00u, SGN2 = 0x80008000u; // NVFP4P::pair's masks: magnitudes at 9-11 / 25-27, signs

template <int SH> constexpr uint32_t shf(uint32_t w) {
    if constexpr (SH >= 0) return w << SH;
    else return w >> (-SH);
}
// NVFP4P::pair's bits with the shift a constant: the codes at bits 9 - SH .. 12 - SH and 25 - SH .. 28 - SH of w as two
// halves, each kv(code) x 2^-15 (codes 0, 1, 8, 9 on half zeros / subnormals)
template <int SH> constexpr uint32_t hpair(uint32_t w) { return (shf<SH>(w) & MAG2) | (shf<SH + 3>(w) & SGN2); }

// ---- the host model of the card's conversions (exact; tools/test_nvfp4_dec.cpp checks it on all 65,536 halves) ----
struct HostOps {
    static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
    static float f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
    // IEEE binary16 -> binary32, subnormals kept (the card converts half subnormals exactly: test_fp4dec, codes 1 / 9)
    static float h2f(uint16_t h) {
        const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
        if (e == 0) return f32(bits((float)m * 0x1p-24f) | s); // m x 2^-24: exact, a normal float (or +0, then the sign)
        if (e == 31) return f32(s | 0x7F800000u | (m << 13));  // Inf / NaN (never produced by a decoder)
        return f32(s | ((e + 112u) << 23) | (m << 13));
    }
    // binary32 -> bfloat16, round to nearest even (the card's ConvertFToBF16INTEL for finite values)
    static uint16_t f2bf(float f) {
        const uint32_t u = bits(f);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u); // quiet NaN
        return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
};

// ---- ARM 0 INC: xm::decode_vals / xm::decode_raw (and pl::ue4m3_bits, pl::NVFP4P::pair), the same expressions ----
template <class O> inline float ue4m3_bits(uint8_t x) {
    const int e = (x >> 3) & 0xF, m = x & 0x7;
    const uint32_t u = e ? ((uint32_t)(e + 119) << 23) | ((uint32_t)m << 20) : 0u;
    float f = O::f32(u);
    if (e == 0) f = (float)m * 0x1p-10f;
    return (x == 0x7F) ? 0.0f : f;
}
template <class O> inline void inc_pair(uint32_t w, int sh, float d, float &a, float &b) {
    const uint32_t m = sh >= 0 ? (w << sh) : (w >> -sh);
    const uint32_t s = sh + 3 >= 0 ? (w << (sh + 3)) : (w >> -(sh + 3));
    const uint32_t bits = (m & 0x0E000E00u) | (s & 0x80008000u);
    a = O::h2f((uint16_t)bits) * d;
    b = O::h2f((uint16_t)(bits >> 16)) * d;
}
template <class O> struct DecInc {
    static constexpr int ID = 0;
    // xm::decode_vals: the 16 floats in k order
    static void vals(uint64_t cw, uint32_t sc, float *v) {
        const uint32_t c[2] = {(uint32_t)cw, (uint32_t)(cw >> 32)};
        const float d = ue4m3_bits<O>((uint8_t)sc) * 32768.0f;
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t x = c[hh];
            const int j0 = 4 * hh;
            inc_pair<O>(x, 9, d, v[j0 + 0], v[j0 + 2]);
            inc_pair<O>(x, 5, d, v[8 + j0 + 0], v[8 + j0 + 2]);
            inc_pair<O>(x, 1, d, v[j0 + 1], v[j0 + 3]);
            inc_pair<O>(x, -3, d, v[8 + j0 + 1], v[8 + j0 + 3]);
        }
    }
    // xm::decode_raw's words (os = 1); XFull's joint_matrix_apply takes the same top halves element by element
    static void words(uint64_t cw, uint32_t sc, uint32_t *o) {
        float v[16];
        vals(cw, sc, v);
        for (int j = 0; j < 8; ++j) o[j] = (O::bits(v[2 * j]) >> 16) | (O::bits(v[2 * j + 1]) & 0xFFFF0000u);
    }
};

// ---- ARM 1 PPAIR ----
// MUT != 0: deliberate defects for the host test's mutation-sensitivity check (never instantiated on the card)
template <class O, int MUT = 0> struct DecPP {
    static constexpr int ID = 1;
    // ue4m3_bits(sc) x 2^15: half bits (sc << 7) & 0x3F80 (exponent field e = bits 3-6 of sc, mantissa m = bits 0-2 at
    // the top of the half's mantissa) = ue4m3_bits(sc) x 2^-7 exactly (e > 0: 2^(e-15)(1 + m/8); e = 0: the half
    // subnormal m x 2^-17), times 2^22 (exact); sc == 0x7F -> +0 (ue4m3_bits; 0xFF stays 240 x 2^15). sc <= 0xFF.
    static float scale(uint32_t sc) {
        uint32_t hb = (sc << 7) & 0x3F80u;
        if constexpr (MUT == 1) hb = (sc << 7) & 0x7F80u; // keeps bit 7 (wrong for sc >= 0x80)
        float f = O::h2f((uint16_t)hb);
        if constexpr (MUT == 2) f = (hb & 0x3C00u) ? f : 0.0f; // UE4M3 subnormal scales flushed to zero
        float d = f * 0x1p22f;
        if constexpr (MUT == 3) d = f * 0x1p21f; // one binade low
        if constexpr (MUT == 4) return d;        // no 0x7F rule
        if constexpr (MUT == 5) return (sc & 0x7Fu) == 0x7Fu ? 0.0f : d; // 0xFF zeroed as well
        return (sc & 0xFFu) == 0x7Fu ? 0.0f : d;
    }
    // the 16 floats in k order (DLV 0 takes their top halves as decode_vals'); the incumbent's placement with constant
    // shifts: p9 holds values (4hh, 4hh + 2), p1 (4hh + 1, 4hh + 3), p5 (8 + 4hh, 8 + 4hh + 2), pm (8 + 4hh + 1, + 3)
    static void vals(uint64_t cw, uint32_t sc, float *v) {
        const float d = scale(sc);
        auto f = [d](uint32_t h16) { return O::h2f((uint16_t)h16) * d; };
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t x = hh ? (uint32_t)(cw >> 32) : (uint32_t)cw;
            uint32_t p9 = hpair<9>(x), p1 = hpair<1>(x);
            const uint32_t p5 = hpair<5>(x), pm = hpair<-3>(x);
            if constexpr (MUT == 6) p9 = shf<9>(x) & MAG2; // signs of two values dropped
            if constexpr (MUT == 7) p1 = hpair<2>(x);      // a misplaced code field
            const int i = 4 * hh;
            v[i + 0] = f(p9 & 0xFFFFu);
            v[i + 2] = f(p9 >> 16);
            v[i + 1] = f(p1 & 0xFFFFu);
            v[i + 3] = f(p1 >> 16);
            v[8 + i + 0] = f(p5 & 0xFFFFu);
            v[8 + i + 2] = f(p5 >> 16);
            v[8 + i + 1] = f(pm & 0xFFFFu);
            v[8 + i + 3] = f(pm >> 16);
        }
    }
    // the 8 B words: (bits(v[2j]) >> 16) | bits(v[2j + 1]), no 0xFFFF0000 mask (v[2j + 1]'s low 16 bits are zero)
    static void words(uint64_t cw, uint32_t sc, uint32_t *o) {
        float v[16];
        vals(cw, sc, v);
        for (int j = 0; j < 8; ++j) {
            o[j] = (O::bits(v[2 * j]) >> 16) | O::bits(v[2 * j + 1]);
            if constexpr (MUT == 8) o[j] = (O::bits(v[2 * j + 1]) >> 16) | O::bits(v[2 * j]); // pair halves swapped
        }
    }
};

// ---- ARM 2 PPAIR2: halfword lanes from the card's fp32 -> bf16 conversion ----
template <class O, int MUT = 0> struct DecPP2 {
    static constexpr int ID = 2;
    // the 16 bf16 values in k order (hv[2j] | hv[2j + 1] << 16 = word j)
    static void halves(uint64_t cw, uint32_t sc, uint16_t *hv) {
        float d = DecPP<O>::scale(sc);
        if constexpr (MUT == 3) d = d * 2.0f; // one binade high
        auto b = [d](uint32_t h16) { return O::f2bf(O::h2f((uint16_t)h16) * d); };
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t x = hh ? (uint32_t)(cw >> 32) : (uint32_t)cw;
            uint32_t p9 = hpair<9>(x);
            const uint32_t p1 = hpair<1>(x), p5 = hpair<5>(x), pm = hpair<-3>(x);
            if constexpr (MUT == 1) p9 = p9 & ~SGN2; // signs of two values dropped
            const int i = 4 * hh;
            hv[i + 0] = b(p9 & 0xFFFFu);
            hv[i + 2] = b(p9 >> 16);
            hv[i + 1] = b(p1 & 0xFFFFu);
            hv[i + 3] = b(p1 >> 16);
            hv[8 + i + 0] = b(p5 & 0xFFFFu);
            hv[8 + i + 2] = b(p5 >> 16);
            hv[8 + i + 1] = b(pm & 0xFFFFu);
            hv[8 + i + 3] = b(pm >> 16);
            if constexpr (MUT == 2) { const uint16_t t = hv[i]; hv[i] = hv[i + 1]; hv[i + 1] = t; } // k order broken
        }
    }
    static void words(uint64_t cw, uint32_t sc, uint32_t *o) {
        uint16_t hv[16];
        halves(cw, sc, hv);
        for (int j = 0; j < 8; ++j) o[j] = (uint32_t)hv[2 * j] | ((uint32_t)hv[2 * j + 1] << 16);
    }
};
} // namespace ink::nvd

#ifndef INK_NVFP4_DEC_HOST_ONLY
#include "xmx_moe_down_tail.hpp" // xmx_moe.hpp (XFull, fetchn, decode_vals / decode_raw, act), fused.hpp (the tail ops)
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#include <stdexcept>

typedef int nvd_int8 __attribute__((ext_vector_type(8)));
typedef unsigned short nvd_us16 __attribute__((ext_vector_type(16)));
#ifdef __SYCL_DEVICE_ONLY__
// OpenCL cl_intel_subgroup_matrix_multiply_accumulate, sub-group size 16, M = 1 (IGC BiF; mangled _Z40..._k16sDv8_if)
SYCL_EXTERNAL float intel_sub_group_bf16_bf16_matrix_mad_k16(short a, nvd_int8 b, float acc);
#endif

namespace ink::nvd {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;
constexpr int SEG = xm::SEG;
// ALD 1's sub-group block read takes 16 consecutive halfwords from a 4-byte aligned address (cl_intel_subgroups_short):
// every A row of an M = 1 step (P + row0 cols + 16 k + part pp) is one, given P 4-byte aligned and cols, pp even
inline bool a_ok(const uint16_t *P, size_t pp, int cols) {
    return P != nullptr && ((uintptr_t)P & 3u) == 0 && pp % 2 == 0 && cols > 0 && cols % 2 == 0;
}
inline bool gate_up_ok(int cols, int nff, const uint16_t *P, size_t pp) {
    constexpr int PF = 4;
    if (cols <= 0 || nff <= 0 || cols % 16 || nff % 16) return false;
    const int steps = cols / 16;
    if (steps % PF || SEG % PF || (steps % SEG) % PF) return false;
    return a_ok(P, pp, cols);
}

struct DevOps {
    static uint32_t bits(float f) { return sycl::bit_cast<uint32_t>(f); }
    static float f32(uint32_t u) { return sycl::bit_cast<float>(u); }
    static float h2f(uint16_t h) { return (float)sycl::bit_cast<sycl::half>(h); }
    static uint16_t f2bf(float f) {
#ifdef __SYCL_DEVICE_ONLY__
        return (uint16_t)__spirv_ConvertFToBF16INTEL(f);
#else
        return HostOps::f2bf(f); // host compilation of the kernels only (never runs)
#endif
    }
};
template <int ARM> struct ArmDec;
template <> struct ArmDec<0> { using T = DecInc<DevOps>; static constexpr const char *name = "INC"; };
template <> struct ArmDec<1> { using T = DecPP<DevOps>; static constexpr const char *name = "PPAIR"; };
template <> struct ArmDec<2> { using T = DecPP2<DevOps>; static constexpr const char *name = "PPAIR2"; };
enum : int { JM = 0, BI = 1 };

inline float dpas1(short a, nvd_int8 b, float c) { // C[0][lane] += sum_k A[0][k] B[k][lane]: one dpas.8x1 (bf, bf -> f)
#ifdef __SYCL_DEVICE_ONLY__
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}
// A of an M = 1 tile: lane k holds input part value k of the step (p[k], 16 consecutive bf16 of a part row)
template <int ALD> inline short load_a(sycl::sub_group sg, const uint16_t *p, int ld) {
    if constexpr (ALD == 0) {
        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 1, 16, jm::layout::row_major>;
        A a;
        jm::joint_matrix_load(sg, a,
                              sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                  reinterpret_cast<const bf *>(p)),
                              ld);
        short s = 0;
        jm::joint_matrix_apply(sg, a, [&](bf &y) { s = sycl::bit_cast<short>(y); });
        return s;
    } else if constexpr (ALD == 1) {
        (void)ld;
#ifdef __SYCL_DEVICE_ONLY__
        const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(p);
        return (short)__spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated());
#else
        (void)sg;
        return (short)p[0];
#endif
    } else {
        (void)ld;
        return (short)p[sg.get_local_linear_id()];
    }
}
// the B operand of one step from a decoder (DLV 1)
template <class D> inline nvd_int8 b_operand(const xm::Raw &r) {
    if constexpr (D::ID == 2) {
        uint16_t t[16];
        D::halves(r.cw, r.sc, t);
        nvd_us16 hv;
#pragma unroll
        for (int e = 0; e < 16; ++e) hv[e] = t[e];
        return sycl::bit_cast<nvd_int8>(hv);
    } else {
        uint32_t o[8];
        if constexpr (D::ID == 0) xm::decode_raw(r, o, 1); // the production words themselves
        else D::words(r.cw, r.sc, o);
        nvd_int8 b;
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = (int)o[j];
        return b;
    }
}

// XFull<1, MODE, 4, 2, 128, 8, 1> with the decoder ARM and the delivery DLV (ARM 0 + DLV 0 is production's code)
template <int MODE, int ARM, int DLV, int ALD = 1> struct XFullD {
    static_assert(MODE == 0 || MODE == 1, "nvd::XFullD: MODE 0 gate|up, 1 down");
    static_assert(DLV == JM || DLV == BI, "nvd::XFullD: delivery 0 (joint_matrix) or 1 (builtin)");
    static_assert(ALD >= 0 && ALD <= 2, "nvd::XFullD: A load 0, 1 or 2");
    using Dc = typename ArmDec<ARM>::T;
    static constexpr int MMAX = 1, PF = 4, SRF = 2, GRF = 128, PD = 8; // HL 1 (L1 prefetch), SWAP false
    const uint8_t *W; size_t estride; int cols, nff;
    MoeGroups g; const uint16_t *P; size_t pp; bool one;
    xm::ActOp op; uint16_t *Hp; size_t hpp; float *Y; int ldy;
    sycl::local_accessor<float, 1> st;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    // XFull's prefetch: the whole pass of steps kp.. (PF 4: lines 0-8 of its 9), one 64-byte L1 prefetch per lane
    static void prefetch(const uint8_t *w, int kb, int ln, int steps) {
        namespace sx = sycl::ext::oneapi::experimental;
        constexpr int PL = (PF < xm::TP ? xm::TP : PF) * xm::TB / 64;
        const int kp = sycl::min(kb + PD, steps - PF);
        const uint8_t *pp8 = w + (size_t)(kp & ~(xm::TP - 1)) * xm::TB + (size_t)sycl::min(ln, PL - 1) * 64;
        sx::prefetch((void *)pp8, 64, sx::properties{sx::prefetch_hint_L1});
    }
    // DLV 0: XFull::body<1> with the B fill from the arm (ARM 0: decode_vals + the production apply, unchanged)
    void body_jm(sycl::sub_group sg, int sgi, int ln, const uint8_t *w, size_t row0) const {
        using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 1, 16>;
        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 1, 16, jm::layout::row_major>;
        using B = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        auto gp = [](const bf *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); };
        const int steps = cols / 16;
        xm::Raw r[PF];
        xm::fetchn<PF>(w, 0, ln, r);
        C c1, c23, tot;
        jm::joint_matrix_fill(sg, tot, 0.0f);
        B rb;
        jm::joint_matrix_fill(sg, rb, bf(0.0f));
        const bf *pa = reinterpret_cast<const bf *>(P) + row0 * cols;
        for (int k0 = 0; k0 < steps; k0 += SEG) {
            const int ns = sycl::min(SEG, steps - k0);
            jm::joint_matrix_fill(sg, c1, 0.0f);
            jm::joint_matrix_fill(sg, c23, 0.0f);
            for (int b = 0; b < ns; b += PF) {
                const int kb = k0 + b, kn = sycl::min(kb + PF, steps - PF);
                xm::Raw n[PF];
                xm::fetchn<PF>(w, kn, ln, n);
                prefetch(w, kb, ln, steps);
#pragma unroll
                for (int i = 0; i < PF; ++i) {
                    if constexpr (ARM != 2) { // ARM 0: production's own decode_vals; ARM 1: PPAIR's floats, same apply
                        float v[16];
                        if constexpr (ARM == 0) xm::decode_vals(r[i], v);
                        else Dc::vals(r[i].cw, r[i].sc, v);
                        int e = 0;
                        jm::joint_matrix_apply(sg, rb, [&](bf &x) { x = sycl::bit_cast<bf>((uint16_t)(sycl::bit_cast<uint32_t>(v[e]) >> 16)); ++e; });
                    } else {
                        uint16_t hv[16];
                        Dc::halves(r[i].cw, r[i].sc, hv);
                        int e = 0;
                        jm::joint_matrix_apply(sg, rb, [&](bf &x) { x = sycl::bit_cast<bf>(hv[e]); ++e; });
                    }
                    A x0, x1, x2;
                    const bf *pk = pa + (size_t)(kb + i) * 16;
                    jm::joint_matrix_load(sg, x0, gp(pk), cols);
                    jm::joint_matrix_load(sg, x1, gp(pk + pp), cols);
                    jm::joint_matrix_load(sg, x2, gp(pk + 2 * pp), cols);
                    jm::joint_matrix_mad(sg, c1, x0, rb, c1);
                    jm::joint_matrix_mad(sg, c23, x1, rb, c23);
                    jm::joint_matrix_mad(sg, c23, x2, rb, c23);
                }
#pragma unroll
                for (int i = 0; i < PF; ++i) r[i] = n[i];
            }
            jm::joint_matrix_apply(sg, c1, c23, [](float &u, float &v) { u = u + v; });
            jm::joint_matrix_apply(sg, tot, c1, [](float &u, float &v) { u = u + v; });
        }
        jm::joint_matrix_store(sg, tot, st.template get_multi_ptr<sycl::access::decorated::no>() + (size_t)sgi * MMAX * 16, 16,
                               jm::layout::row_major);
    }
    // DLV 1: the same steps, sums and stores with the 8 words as the B operand of the builtin DPAS
    void body_bi(sycl::sub_group sg, int sgi, int ln, const uint8_t *w, size_t row0) const {
        const int steps = cols / 16;
        xm::Raw r[PF];
        xm::fetchn<PF>(w, 0, ln, r);
        float tot = 0.0f;
        const uint16_t *pa = P + row0 * cols;
        for (int k0 = 0; k0 < steps; k0 += SEG) {
            const int ns = sycl::min(SEG, steps - k0);
            float c1 = 0.0f, c23 = 0.0f;
            for (int b = 0; b < ns; b += PF) {
                const int kb = k0 + b, kn = sycl::min(kb + PF, steps - PF);
                xm::Raw n[PF];
                xm::fetchn<PF>(w, kn, ln, n);
                prefetch(w, kb, ln, steps);
#pragma unroll
                for (int i = 0; i < PF; ++i) {
                    const nvd_int8 bw = b_operand<Dc>(r[i]);
                    const uint16_t *pk = pa + (size_t)(kb + i) * 16;
                    const short a0 = load_a<ALD>(sg, pk, cols), a1 = load_a<ALD>(sg, pk + pp, cols), a2 = load_a<ALD>(sg, pk + 2 * pp, cols);
                    c1 = dpas1(a0, bw, c1);
                    c23 = dpas1(a1, bw, c23);
                    c23 = dpas1(a2, bw, c23);
                }
#pragma unroll
                for (int i = 0; i < PF; ++i) r[i] = n[i];
            }
            c1 = c1 + c23;   // joint_matrix_apply(c1, c23): u = u + v
            tot = tot + c1;  // joint_matrix_apply(tot, c1)
        }
        st[(size_t)sgi * MMAX * 16 + ln] = tot; // joint_matrix_store(tot, st + sgi * MMAX * 16, 16, row_major): [0][ln]
    }
    void body(sycl::sub_group sg, int sgi, int ln, const uint8_t *w, size_t row0) const {
        if constexpr (DLV == JM) body_jm(sg, sgi, ln, w, row0);
        else body_bi(sg, sgi, ln, w, row0);
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const { // XFull::operator() (MMAX 1, SWAP false)
        const int t = (int)it.get_group(0);
        if (t >= g.ntiles[0]) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int gi = (int)it.get_group(1);
        const int steps = cols / 16, cnt = g.tile_n[t], s0 = g.tile_s0[t];
        const int blk = MODE == 0 ? sgi * (nff / 16) + gi : gi * SRF + sgi; // tile layout block (16 rows)
        const uint8_t *w = W + (size_t)g.tile_exp[t] * estride + (size_t)blk * steps * xm::TB;
        const size_t row0 = one ? 0 : (size_t)s0;
        body(sg, sgi, ln, w, row0);
        const float *sp = &st[0];
        if constexpr (MODE == 0) {
            sycl::group_barrier(it.get_group());
            const int lid = (int)it.get_local_linear_id();
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[g.tile_exp[t]] : 1.0f;
            for (int id = lid; id < cnt * 16; id += 32) {
                const int r = id / 16, c = id % 16;
                split3_store(xm::act(sp[r * 16 + c], sp[MMAX * 16 + r * 16 + c], es, sc, op.beta, op.lb), Hp + (size_t)(s0 + r) * nff + gi * 16 + c, hpp);
            }
        } else {
            sycl::group_barrier(sg);
            for (int r = 0; r < cnt; ++r) Y[(size_t)g.slots[s0 + r] * ldy + blk * 16 + ln] = sp[(size_t)sgi * MMAX * 16 + r * 16 + ln];
        }
    }
};

// dt::DownTail<1, 0, true> with XFullD<1, ARM, DLV, ALD>::body in place of XFull<1, 1, 4, 2, 128, 8, 1>::body<1>
template <int ARM, int DLV, int ALD = 1> struct DownTailD {
    using XF = XFullD<1, ARM, DLV, ALD>;
    const uint8_t *W; size_t estride; int nff;
    const int32_t *ids; const uint16_t *Hp; size_t hpp;
    dt::TailJob t;
    sycl::local_accessor<float, 1> st; // [8][16] floats: the body's epilogue stores
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<dt::GRF>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int nwg = (int)it.get_group_range(0), g = (int)it.get_group(0);
        const int b = dt::strip_of(g, sgi, nwg, 1, 0), k = dt::slot_of(sgi), steps = nff / 16;
        const XF x{.W = W, .estride = estride, .cols = nff, .nff = nff, .g = MoeGroups{}, .P = Hp, .pp = hpp, .one = false,
                   .op = xm::ActOp{nullptr, 0.0f, 0.0f}, .Hp = nullptr, .hpp = 0, .Y = nullptr, .ldy = 0, .st = st};
        const uint8_t *w = W + dt::wblock_off(ids[k], estride, b, steps);
        x.body(sg, sgi, ln, w, (size_t)k);
        const float *sp = &st[0];
        const int c = b * 16 + ln;
        float win[4] = {0.0f, 0.0f, 0.0f, 0.0f}, fi = 0.0f;
        if (k == 0) {
#pragma unroll
            for (int i = 0; i < 3; ++i) win[i] = t.st_in[dt::st_index(t.off, c, i)];
            fi = t.fi[c];
        }
        it.barrier(sycl::access::fence_space::local_space); // as production (Audit #53: SLM-only work-group barrier)
        if (k != 0) return;
        win[3] = fz::combine(sp + dt::slm_tail_base(dt::strip_in_wg(sgi)), t.escale, ids, t.w, dt::NU, dt::STRIP, 0, ln);
        const float o = fz::conv_out(win, t.cw, c, nullptr, t.scale);
        t.ffn_out[c] = o;
        t.out[c] = fi + o;
        fz::conv_save(t.st_out, t.off, c, win);
    }
};

// = xm::full_prod<1, 0, 4, 2, 128, 8, 1> (one-token gate|up) with the arm's body
template <int ARM, int DLV, int ALD = 1>
inline sycl::event gate_up(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, MoeGroups g, int tiles,
                           const uint16_t *P, size_t pp, bool one, xm::ActOp op, uint16_t *Hp, size_t hpp) {
    constexpr int PF = 4, sgw = 2;
    const int steps = cols / 16;
    if (cols % 16 || steps % PF || SEG % PF || (steps % SEG) % PF || nff % 16) throw std::runtime_error("nvd::gate_up: shapes");
    if (DLV == BI && ALD == 1 && !a_ok(P, pp, cols)) throw std::runtime_error("nvd::gate_up: block-read alignment");
    const int ngr = nff / 16;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st((size_t)sgw * 16, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)tiles, (size_t)ngr * sgw * 16), sycl::range<2>(1, (size_t)sgw * 16)),
                       XFullD<0, ARM, DLV, ALD>{W, estride, cols, nff, g, P, pp, one, op, Hp, hpp, nullptr, 0, st});
    });
}
// = dt::down_tail<1, 0> (one-token down product + FFN tail) with the arm's body
template <int ARM, int DLV, int ALD = 1> inline sycl::event down_tail(sycl::queue &q, const dt::DownJob &d, const dt::TailJob &t) {
    if (!dt::fused_ok(1, 0, d, t)) throw std::runtime_error("nvd::down_tail: shapes, pointers, strides or overlapping ranges");
    if (DLV == BI && ALD == 1 && !a_ok(d.Hp, d.hpp, d.nff)) throw std::runtime_error("nvd::down_tail: block-read alignment");
    const size_t nwg = (size_t)dt::groups(d.E, 1), wi = (size_t)dt::wg_items(1);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st((size_t)dt::slm_floats(1), h);
        h.parallel_for(sycl::nd_range<1>(nwg * wi, wi), DownTailD<ARM, DLV, ALD>{d.W, d.estride, d.nff, d.ids, d.Hp, d.hpp, t, st});
    });
}
} // namespace ink::nvd
#endif // INK_NVFP4_DEC_HOST_ONLY
