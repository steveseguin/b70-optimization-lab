#pragma once
#include "dsv41_plan_types.hpp"
#ifdef B70_SHARED_HOST_ONLY
namespace b70::dsv41_moe_dpas {

inline bool moe_dpas_ksplit_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_ksplit; }
inline bool moe_dpas_dec_ksplit_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_dec_ksplit; }
inline bool moe_dpas_w22m_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_w22m; }
inline bool moe_dpas_wgn16_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_wgn16; }
inline bool moe_dpas_m16_all_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_m16_all; }

struct Dsv41MoeDpasWorkspace {
    bool packed_lut = true;
    bool ksplit = false;
    bool dec_ksplit = false;
    bool w22m = true;
    bool wgn16 = true;
    bool m16 = true;
    bool m16_all = true;
    bool w20w_fast_pf = true;
    bool w21a_gu_nt2 = false;
    int s32_bw = 0;

    void apply_plan(const Dsv41Plan& p) noexcept {
        packed_lut = p.iq1_packed_lut;
        ksplit = p.moe_dpas_ksplit;
        dec_ksplit = p.moe_dpas_dec_ksplit;
        w22m = p.moe_dpas_w22m;
        wgn16 = p.moe_dpas_wgn16;
        m16 = p.moe_dpas_m16;
        m16_all = p.moe_dpas_m16_all;
        w20w_fast_pf = p.w20w_moe_pf;
        w21a_gu_nt2 = p.w21a_gu_nt2;
    }
};
} // namespace b70::dsv41_moe_dpas
#else
// DeepSeek-V4.1-Flash grouped routed-MoE XMX DPAS kernels for Xe2 (B70).
// Supports IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S across M = 1..max_m
// with exact 0-ULP M-invariance, asymmetric SwiGLU clamping, and FP32 activation
// fallback when dn_type is non-I-quant (e.g. blk.00 GGML_Q2_K).

#include "xe2_iq12_moe_dpas_m8.hpp"   // also pulls in xe2_iq3_moe_dpas_m8.hpp
#include "dsv41_ep_types.hpp"
#include "prof_sink.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace b70::dsv41_moe_dpas {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

// Wave-20R experiments. ksplit (WG_K=4 for ec<=2 vs WG_K=1 for ec>=3) breaks 0-ULP M-invariance across M=1 (--spec 0) vs M=2..6 (--spec 5), so it stays opt-in (false); wgn16 (RC=16 M=512) is 0-ULP (default ON).
inline bool moe_dpas_ksplit_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_ksplit; }

// Wave-20T. Uniform WG_K=4 GateUp for every non-SLM-A M<=8 tile (RC 2, 4 and 8):
// each row sees the same K order and fold whatever its tile height, so the
// M=1 (--spec 0) and M=2..8 (--spec 5) outputs stay 0-ULP. Takes precedence over ksplit.
// Opt-in (false): Card 4 cold-DRAM ABBA, all 7 I-quants, E2E GateUp+Down was
// 0.85-0.92x at M=1, 0.89-0.99x at M=2, ~flat at M=4, 1.05-1.09x only for IQ1 at M=6.
inline bool moe_dpas_dec_ksplit_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_dec_ksplit; }

// Wave-22M. Default-on policy gate for selective Balanced decode scheduling.
// No (format, pass, M) cell is promoted until it clears both the 1.05x ABBA
// bar and the no-regression bar; the empty promotion set is an exact no-op.
inline bool moe_dpas_w22m_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_w22m; }

inline bool moe_dpas_wgn16_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_wgn16; }

// Wave-20S. Extends the RC=16 hybrid plan (and its WG_N=16 / NT=2 variants) from
// IQ1 to every DSV41 I-quant. Off restores the exact Wave-20R dispatch.
inline bool moe_dpas_m16_all_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept { return plan.moe_dpas_m16_all; }

inline constexpr bool is_dsv41_dpas_type(uint32_t wtype) noexcept {
    return iq12_moe_dpas::is_iq12_dpas_type(wtype) || iq3_moe_dpas::is_iq3_dpas_type(wtype);
}

inline constexpr bool is_iq1(uint32_t type) noexcept {
    return type == GGML_IQ1_M || type == GGML_IQ1_S;
}

// Formats with an RC=16 (SLM A) GateUp and DownScale kernel under m16_all.
inline constexpr bool supports_m16_gu(uint32_t type) noexcept {
    return is_dsv41_dpas_type(type);
}

inline constexpr bool supports_m16_dn(uint32_t type) noexcept {
    return is_dsv41_dpas_type(type);
}

// One common hit plan feeds both passes. Without m16_all only IQ1 accepts 16 rows.
// The default follows Dsv41Plan::moe_dpas_m16_all (true) so three-argument callers match the workspace flag.
inline constexpr bool supports_m16(uint32_t gu, uint32_t dn, bool slm_a,
                                   bool m16_all = true) noexcept {
    if (!m16_all) return slm_a && is_iq1(gu) && (is_iq1(dn) || !is_dsv41_dpas_type(dn));
    return slm_a && supports_m16_gu(gu) && (supports_m16_dn(dn) || !is_dsv41_dpas_type(dn));
}

// Wave-20S per-format prefill variants under m16_all, chosen on Card 4 (all 0 spills).
// WG_N=16 RC16 was flat for IQ2_XS (GateUp 0.995-1.003x, Down NT2 1.013x), so it keeps WG_N=8.
// NT=2 wins for every format at RC4/RC8 and, paired with WG_N=16, at RC16.
template <uint32_t WType>
inline constexpr bool m16_all_wgn16() noexcept {
    return is_dsv41_dpas_type(WType) && WType != GGML_IQ2_XS;
}

template <uint32_t WType>
inline constexpr bool m16_all_nt2() noexcept {
    return is_dsv41_dpas_type(WType);
}

namespace detail {

inline constexpr size_t round_up_256(size_t v) noexcept {
    return (v + 255u) & ~size_t(255u);
}

inline size_t checked_mul(size_t a, size_t b, const char* msg) {
    if (a && b > std::numeric_limits<size_t>::max() / a) {
        throw std::invalid_argument(msg);
    }
    return a * b;
}

template <class A, class B>
inline void require_disjoint(const A* a, size_t na, const B* b, size_t nb) {
    const size_t ax = checked_mul(na, sizeof(A), "DSV41 byte extent overflow");
    const size_t by = checked_mul(nb, sizeof(B), "DSV41 byte extent overflow");
    if (dsv41_ep::ranges_overlap_bytes(a, ax, b, by)) {
        throw std::invalid_argument("launch_dsv41_routed_moe_dpas: overlapping buffer range");
    }
}

inline bool valid_down_output(const float* out, const hf* out_hf) noexcept {
    return out_hf ? iq3_moe_dpas::aligned16(out_hf) : iq3_moe_dpas::aligned16(out);
}

#if !defined(B70_XE_LPG)
// Wave-46A: 32 columns of a hit row, finite FP16, to E4M3FN bytes; s gets their E8M0 byte (see dsv41_ep::EpMxRows). s is the
// smallest shared exponent that keeps the largest magnitude at or below 448 = 1.75 * 2^8, so nothing saturates.
ESIMD_INLINE es::simd<uint8_t, 32> mx_encode(es::simd<hf, 32> y, uint32_t& s) SYCL_ESIMD_FUNCTION {
    es::simd<uint16_t, 32> a = y.template bit_cast_view<uint16_t>();
    a &= uint16_t(0x7fff);
    es::simd<uint16_t, 1> top = es::hmax<uint16_t>(a);
    es::simd<float, 1> topf = es::simd<hf, 1>(top.template bit_cast_view<hf>());
    es::simd<int32_t, 1> e = topf.template bit_cast_view<int32_t>();
    e = es::max(es::simd<int32_t, 1>(((e + 0x1fffff) >> 23) - 8), 0);   // + 1 above 1.75 * 2^n
    s = uint32_t(int32_t(e[0]));
    es::simd<int32_t, 1> inv = (254 - e) << 23;                         // 2^(127 - s)
    es::simd<float, 32> v = y;
    v *= float(inv.template bit_cast_view<float>()[0]);
    // Exact in FP16 from 2^-14 up, and below 2^-10 every number becomes zero. Adding 2^(e + 7) to a number of exponent e >= -6
    // rounds it to a multiple of 2^(e - 3), ties to even; the low bits of the sum are that multiple.
    es::simd<hf, 32> h = v;
    es::simd<uint16_t, 32> b = h.template bit_cast_view<uint16_t>();
    es::simd<uint16_t, 32> sign = (b >> 8) & uint16_t(0x80);
    b &= uint16_t(0x7fff);
    es::simd<uint16_t, 32> eb = es::max(es::simd<uint16_t, 32>(b & uint16_t(0x7c00)), uint16_t(9 << 10));
    es::simd<uint16_t, 32> mb = eb + uint16_t(7 << 10);
    es::simd<hf, 32> sum = es::simd<hf, 32>(b.template bit_cast_view<hf>()) + es::simd<hf, 32>(mb.template bit_cast_view<hf>());
    es::simd<uint16_t, 32> c = sum.template bit_cast_view<uint16_t>();
    c = (c - mb) + (eb >> 7) - uint16_t(9 << 3);
    c |= sign;
    return es::simd<uint8_t, 32>(c);
}
ESIMD_INLINE void mx_store(uint8_t* data, size_t scale_off, size_t slot, int E, int col32, es::simd<hf, 32> y) SYCL_ESIMD_FUNCTION {
    uint32_t s;
    es::block_store<uint8_t, 32>(data + slot * size_t(E) + size_t(col32) * 32, mx_encode(y, s));
    es::scatter<uint8_t, 1>(data + scale_off + slot * (size_t(E) / 32) + size_t(col32), es::simd<uint32_t, 1>(0u),
                            es::simd<uint8_t, 1>(uint8_t(s)));
}
// The rows of a down pass that wrote FP16, in the bytes of a pass that writes MXFP8 itself.
struct EsimdDsv41MxConvertKernel {
    const hf* src;
    uint8_t* data;
    size_t scale_off;
    int E;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t slot = it.get_global_id(0), c = it.get_global_id(1) * 4;   // 128 columns
        es::simd<hf, 128> y = es::block_load<hf, 128>(src + slot * size_t(E) + c * 32);
        y = es::min(es::max(y, es::simd<hf, 128>(hf(-65504.0f))), es::simd<hf, 128>(hf(65504.0f)));
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            mx_store(data, scale_off, slot, E, int(c) + j, es::simd<hf, 32>(y.template select<32, 1>(j * 32)));
    }
};
#endif

inline constexpr size_t block_bytes(uint32_t wtype) noexcept {
    return iq12_moe_dpas::is_iq12_dpas_type(wtype)
        ? iq12_moe_dpas::block_bytes(wtype)
        : iq3_moe_dpas::block_bytes(wtype);
}

inline constexpr size_t xmx_tile_bytes(uint32_t wtype) noexcept {
    return 16u * block_bytes(wtype);
}

template <uint32_t WType>
inline constexpr size_t tile_dw() noexcept {
    if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
        return iq12_moe_dpas::tile_dw<WType>();
    } else if constexpr (WType == GGML_IQ3_S) {
        return iq3_moe_dpas::kIq3sTileDw;
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        return iq3_moe_dpas::kIq3xxsTileDw;
    }
}

template <uint32_t WType>
inline constexpr int lut_dw_for() noexcept {
    if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
        return iq12_moe_dpas::lut_dw_for<WType>();
    } else if constexpr (WType == GGML_IQ3_S) {
        return 1024;
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        return 512;
    }
}

// Carbon Pro, Wave-20M. IQ1_M and IQ1_S share the eight-trit grid.
// Each 16-bit entry holds magnitude bits 0..7 and sign bits 8..15.
// Replicate it 15 bits apart to generate two adjacent FP16 values per dword.
consteval auto make_iq1m_packed2b(const uint64_t (&grid)[2048]) {
    std::array<uint32_t, 1024> packed{};
    for (size_t i = 0; i < 2048; ++i) {
        uint32_t m_bits = 0;
        uint32_t s_bits = 0;
        for (size_t j = 0; j < 8; ++j) {
            const int8_t v = static_cast<int8_t>((grid[i] >> (8 * j)) & 255u);
            if (v != -1 && v != 0 && v != 1) {
                throw "unexpected non-trit in iq1s_grid";
            }
            if (v != 0) m_bits |= (1u << j);
            if (v < 0)  s_bits |= (1u << j);
        }
        const uint32_t code16 = m_bits | (s_bits << 8u);
        packed[i >> 1] |= code16 << ((i & 1u) * 16u);
    }
    return packed;
}

consteval bool verify_iq1m_packed2b_roundtrip(
    const std::array<uint32_t, 1024>& packed,
    const std::array<uint32_t, 4 * 2048>& ref_quads
) {
    for (size_t i = 0; i < 2048; ++i) {
        const uint32_t raw = packed[i >> 1];
        const uint32_t code16 = (raw >> ((i & 1u) * 16u)) & 0xFFFFu;
        const uint32_t c32 = code16 | (code16 << 15u);
        for (int k = 0; k < 4; ++k) {
            const uint32_t t = (k == 0) ? c32 : (c32 >> static_cast<uint32_t>(2 * k));
            const uint32_t mag = (t & 0x00010001u) * 0x3C00u;
            const uint32_t sgn = (t & 0x01000100u) << 7u;
            const uint32_t w = mag | sgn;
            if (w != ref_quads[4 * i + k]) return false;
        }
    }
    return true;
}

alignas(64) inline constexpr auto kIq1mPacked2b = make_iq1m_packed2b(iquant_detail::iq1s_grid);
static_assert(sizeof(kIq1mPacked2b) == 4096u, "4 KiB LUT expected");
static_assert(verify_iq1m_packed2b_roundtrip(kIq1mPacked2b, iq12_moe_dpas::iq1m_hf),
              "iq1m_packed2b must decode bit-for-bit identically to iq1m_hf");

// Wave-25M. Dword k of an entry without the per-k shift: the magnitude bits of elements 2k and
// 2k + 1 sit at c32 bits 2k and 16 + 2k, so masking in place and multiplying by 0x3C00 >> 2k
// gives 0x3C00 per set bit; the sign bits sit at 8 + 2k and 24 + 2k, and shift left by 7 - 2k.
consteval bool verify_iq1m_packed2b_inplace(const std::array<uint32_t, 1024>& packed) {
    for (size_t i = 0; i < 2048; ++i) {
        const uint32_t code16 = (packed[i >> 1] >> ((i & 1u) * 16u)) & 0xFFFFu;
        const uint32_t c32 = code16 | (code16 << 15u);
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t t = c32 >> (2u * k);
            const uint32_t ref = ((t & 0x00010001u) * 0x3C00u) | ((t & 0x01000100u) << 7u);
            const uint32_t got = ((c32 & (0x00010001u << (2u * k))) * (0x3C00u >> (2u * k))) |
                                 ((c32 << (7u - 2u * k)) & 0x80008000u);
            if (got != ref) return false;
        }
    }
    return true;
}
static_assert(verify_iq1m_packed2b_inplace(kIq1mPacked2b), "Wave-25M IQ1 in-place trit extraction");

// Wave-25O. Bit-field insert: (t & ~mask) | ((v << off) & mask), mask = ((1 << width) - 1) << off.
// Calls the intrinsic directly: esx::bf_insert's operand static_assert rejects uint32_t in oneAPI 2026.1.
ESIMD_INLINE es::simd<uint32_t, 16> dsv41_bfi(uint32_t width, uint32_t off, es::simd<uint32_t, 16> v,
                                              es::simd<uint32_t, 16> t) SYCL_ESIMD_FUNCTION {
    return __esimd_bfi<uint32_t, 16>(es::simd<uint32_t, 16>(width).data(), es::simd<uint32_t, 16>(off).data(),
                                     v.data(), t.data());
}

// Takes SLM byte offsets (LUT index << 1). Wave-25O callers build them with iq1_packed2b_off.
ESIMD_INLINE void unpack_iq1_packed2b_off_vnni_16(
    es::simd<uint32_t, 16> off0,
    es::simd<uint32_t, 16> off1,
    es::simd<uint32_t, 16> delta_signs,
    es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    // 16-bit gathers return each lane's code16 directly (no select shift or mask).
    const es::simd<uint32_t, 16> code0 = es::slm_gather<uint16_t, 16>(off0);
    const es::simd<uint32_t, 16> code1 = es::slm_gather<uint16_t, 16>(off1);

    es::simd<uint32_t, 16> d0_u =
        0x30003000u | ((delta_signs & 0x08u) << 12u) | ((delta_signs & 0x08u) << 28u);
    es::simd<uint32_t, 16> d1_u =
        0x30003000u | ((delta_signs & 0x80u) <<  8u) | ((delta_signs & 0x80u) << 24u);
    const es::simd<hf, 32> d0_h = d0_u.template bit_cast_view<hf>();
    const es::simd<hf, 32> d1_h = d1_u.template bit_cast_view<hf>();

    auto emit8 = [&](int g, const es::simd<uint32_t, 16>& code16, const es::simd<hf, 32>& dh) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 16> c32 = code16 | (code16 << 15u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const es::simd<uint32_t, 16> mag = (c32 & (0x00010001u << (2 * k))) * (0x3C00u >> (2 * k));
            const es::simd<uint32_t, 16> sgn = (c32 << static_cast<uint32_t>(7 - 2 * k)) & 0x80008000u;
            es::simd<uint32_t, 16> w = mag | sgn;
            bw.template select<32, 1>((4 * g + k) * 32) = w.template bit_cast_view<hf>() + dh;
        }
    };
    emit8(0, code0, d0_h);
    emit8(1, code1, d1_h);
}

ESIMD_INLINE void unpack_iq1_packed2b_vnni_16(
    es::simd<uint32_t, 16> ix0,
    es::simd<uint32_t, 16> ix1,
    es::simd<uint32_t, 16> delta_signs,
    es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    unpack_iq1_packed2b_off_vnni_16(ix0 << 1u, ix1 << 1u, delta_signs, bw);
}

// Wave-25O. SLM byte offset (((q >> QS) & 0xFF) | (((h >> HS) & 7) << 8)) << 1 of the packed
// IQ1 LUT, built with two bit-field inserts instead of the and/shl/or chain plus the final << 1.
// Card 4, 0-ULP: IQ1_S / IQ1_M 1.05-1.09x at M = 32..512 (proof: verify_wave25o_bfi).
template <uint32_t QS, uint32_t HS>
ESIMD_INLINE es::simd<uint32_t, 16> iq1_packed2b_off(es::simd<uint32_t, 16> q,
                                                     es::simd<uint32_t, 16> h) SYCL_ESIMD_FUNCTION {
    if constexpr (QS != 0) q = q >> QS;
    if constexpr (HS != 0) h = h >> HS;
    const es::simd<uint32_t, 16> lo = dsv41_bfi(8u, 1u, q, es::simd<uint32_t, 16>(0u));
    return dsv41_bfi(3u, 9u, h, lo);
}

inline constexpr size_t kTotalLutDw =
    kIq1mPacked2b.size() +
    iq12_moe_dpas::iq2s_hf.size() +
    iq12_moe_dpas::iq2xs_hf.size() +
    iq12_moe_dpas::iq2xxs_hf.size() +
    iq12_moe_dpas::iq1m_hf.size() +
    iq3_moe_dpas::iq3s_hf.size() +
    iq3_moe_dpas::iq3xxs_hf.size();

struct MetaOffsets {
    size_t exp = 0;
    size_t cnt = 0;
    size_t tok = 0;
    size_t slot = 0;
    size_t wt = 0;
    size_t total = 0;
};

inline MetaOffsets compute_meta_offsets(int n_tiles, int stride = 8) {
    if (n_tiles < 0 || (stride != 8 && stride != 16))
        throw std::invalid_argument("DSV41 invalid tile layout");
    // Five aligned regions, at most 200 bytes per tile plus alignment padding.
    static_assert(sizeof(size_t) >= 8);
    const size_t n = static_cast<size_t>(n_tiles);
    MetaOffsets o{};
    o.exp   = 0u;
    o.cnt   = o.exp  + round_up_256(checked_mul(n, sizeof(int32_t), "DSV41 meta overflow"));
    o.tok   = o.cnt  + round_up_256(checked_mul(n, sizeof(int32_t), "DSV41 meta overflow"));
    o.slot  = o.tok  + round_up_256(checked_mul(n, size_t(stride) * sizeof(int32_t), "DSV41 meta overflow"));
    o.wt    = o.slot + round_up_256(checked_mul(n, size_t(stride) * sizeof(int32_t), "DSV41 meta overflow"));
    o.total = o.wt   + round_up_256(checked_mul(n, size_t(stride) * sizeof(float), "DSV41 meta overflow"));
    return o;
}

template <bool Inverse>
inline bool convert_dsv41_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                      int n_experts, int N, int K) {
    if (!q.is_in_order() || !weights || (reinterpret_cast<uintptr_t>(weights) & 1u) != 0 ||
        !is_dsv41_dpas_type(type) || n_experts <= 0 || n_experts > 512 ||
        N <= 0 || (N % 16) != 0 || K <= 0 || K > 5120 || (K % 256) != 0)
        return false;
    const size_t nb = static_cast<size_t>(K) / 256u;
    const size_t band_hw = nb * (xmx_tile_bytes(type) / sizeof(uint16_t));
    const size_t groups = static_cast<size_t>(n_experts) * static_cast<size_t>(N / 16);
    constexpr size_t wg = 128u;
    if (groups > std::numeric_limits<size_t>::max() / wg) return false;
    auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> tmp(band_hw, h);
        auto run_iq12 = [&]<uint32_t WT>() {
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           iq12_moe_dpas::ConvertIq12BandKernel<WT, Inverse>{
                               reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        };
        auto run_iq3 = [&]<uint32_t WT>() {
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           iq3_moe_dpas::ConvertIq3BandKernel<WT, Inverse>{
                               reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        };
        if (type == GGML_IQ2_S)        run_iq12.template operator()<GGML_IQ2_S>();
        else if (type == GGML_IQ2_XS)  run_iq12.template operator()<GGML_IQ2_XS>();
        else if (type == GGML_IQ2_XXS) run_iq12.template operator()<GGML_IQ2_XXS>();
        else if (type == GGML_IQ1_S)   run_iq12.template operator()<GGML_IQ1_S>();
        else if (type == GGML_IQ1_M)   run_iq12.template operator()<GGML_IQ1_M>();
        else if (type == GGML_IQ3_S)   run_iq3.template operator()<GGML_IQ3_S>();
        else                           run_iq3.template operator()<GGML_IQ3_XXS>();
    });
    ::b70::prof_emit(ev);
    q.wait_and_throw();
    return true;
}

// Convert [M, E] FP32 activations into clamped FP16 in ws.d_x_hf.
struct Dsv41PackXHalfKernel {
    const float* x;
    hf* x_hf;
    size_t n_elems; // M * E (divisible by 256)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_linear_id() * 4u;
        if (idx >= n_elems) return;
        const auto v = *reinterpret_cast<const sycl::float4*>(x + idx);
        sycl::vec<hf, 4> h;
        h[0] = static_cast<hf>(sycl::fmin(sycl::fmax(v[0], -65504.0f), 65504.0f));
        h[1] = static_cast<hf>(sycl::fmin(sycl::fmax(v[1], -65504.0f), 65504.0f));
        h[2] = static_cast<hf>(sycl::fmin(sycl::fmax(v[2], -65504.0f), 65504.0f));
        h[3] = static_cast<hf>(sycl::fmin(sycl::fmax(v[3], -65504.0f), 65504.0f));
        *reinterpret_cast<sycl::vec<hf, 4>*>(x_hf + idx) = h;
    }
};

// Load up to cnt <= RC activation rows into DPAS A matrices a0 (first 16 K) and a1 (second 16 K).
template <typename ElemT, bool CacheL1, int RC = 8>
ESIMD_INLINE void load_act_rows_32(
    const ElemT* act_base,
    int stride_k,
    int k0,
    int cnt,
    const es::simd<int32_t, 8>& row_ids,
    es::simd<hf, RC * 16>& a0,
    es::simd<hf, RC * 16>& a1
) SYCL_ESIMD_FUNCTION {
    a0 = hf(0.0f);
    a1 = hf(0.0f);
    const int n_rows = (cnt < RC) ? cnt : RC;
    for (int c = 0; c < n_rows; ++c) {
        const int r = row_ids[c];
        const ElemT* p = act_base + static_cast<size_t>(r) * static_cast<size_t>(stride_k) + k0;
        es::simd<hf, 32> xc;
        if constexpr (std::is_same_v<ElemT, float>) {
            const es::simd<float, 32> xf = es::block_load<float, 32>(p);
            xc = es::simd<hf, 32>(es::min(es::max(xf, -65504.0f), 65504.0f));
        } else if constexpr (CacheL1) {
            xc = es::block_load<hf, 32>(p, es::properties{
                es::cache_hint_L1<es::cache_hint::cached>,
                es::cache_hint_L2<es::cache_hint::cached>
            });
        } else {
            xc = es::block_load<hf, 32>(p);
        }
        a0.template select<16, 1>(c * 16) = xc.template select<16, 1>(0);
        a1.template select<16, 1>(c * 16) = xc.template select<16, 1>(16);
    }
}

template <int RC>
ESIMD_INLINE void scale_acc_rc(
    es::simd<float, RC * 16>& acc,
    es::simd<float, RC * 16> sub_acc,
    const es::simd<float, 16>& scale
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int r = 0; r < RC; ++r) {
        const es::simd<float, 16> a_m = acc.template select<16, 1>(r * 16);
        const es::simd<float, 16> s_m = sub_acc.template select<16, 1>(r * 16);
        acc.template select<16, 1>(r * 16) = esx::fma(scale, s_m, a_m);
    }
}

template <bool Packed>
ESIMD_INLINE void unpack_iq1(es::simd<uint32_t, 16> lo, es::simd<uint32_t, 16> hi,
                             es::simd<uint32_t, 16> signs, es::simd<hf, 256>& bw) SYCL_ESIMD_FUNCTION {
    if constexpr (Packed) unpack_iq1_packed2b_vnni_16(lo, hi, signs, bw);
    else iq12_moe_dpas::unpack_iq1_vnni_16(lo, hi, signs, bw);
}

// Wave-25M. IQ2 sign expansion in two ops per dword instead of five: with r = s | s << 15,
// r << (15 - 2k) puts sign 2k at bit 15 and sign 2k + 1 at bit 31 (bits 8..15 of s never
// reach either). The eighth IQ2_XXS / IQ2_XS sign is the parity of the other seven (cbit).
consteval bool verify_iq2_sign_masks() {
    for (uint32_t s7 = 0; s7 < 128; ++s7) {
        uint32_t p = s7 ^ (s7 >> 4u);
        p ^= p >> 2u;
        p ^= p >> 1u;
        const uint32_t ref8 = s7 | ((p & 1u) << 7u);
        const uint32_t new8 = s7 | (static_cast<uint32_t>(__builtin_popcount(s7)) << 7u);
        if ((new8 & 0xFFu) != ref8 || new8 > 0xFFFFu) return false;
    }
    for (uint32_t s = 0; s < 256; ++s) {
        for (uint32_t junk : {0u, 0x100u, 0x5A00u, 0xFF00u}) {
            const uint32_t r = (s | junk) | ((s | junk) << 15u);
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t ref = ((s & (1u << (2u * k))) << (15u - 2u * k)) |
                                     ((s & (2u << (2u * k))) << (30u - 2u * k));
                if (((r << (15u - 2u * k)) & 0x80008000u) != ref) return false;
            }
        }
    }
    return true;
}
static_assert(verify_iq2_sign_masks(), "Wave-25M IQ2 sign masks must match unpack_iq2_vnni_16");

// Host model of the device bit-field insert (dsv41_bfi), for the proofs below.
consteval uint32_t bfi_ref(uint32_t width, uint32_t off, uint32_t v, uint32_t t) {
    const uint32_t mask = ((1u << width) - 1u) << off;
    return (t & ~mask) | ((v << off) & mask);
}

// Wave-25O proofs. (1) iq2_sign_r_from7 yields the same sign masks as the Wave-25M
// r = s8 | s8 << 15 with s8 = s7 | cbit(s7) << 7 (whose bits 8..9 were carry junk).
// (2) iq1_packed2b_off equals ((q8 | h3 << 8) << 1) for every q / h with junk high bits.
consteval bool verify_wave25o_bfi() {
    for (uint32_t s7 = 0; s7 < 128; ++s7) {
        const uint32_t old8 = s7 | (static_cast<uint32_t>(__builtin_popcount(s7)) << 7u);
        const uint32_t old_r = old8 | (old8 << 15u);
        const uint32_t s8 = bfi_ref(1u, 7u, static_cast<uint32_t>(__builtin_popcount(s7)), s7);
        const uint32_t new_r = bfi_ref(8u, 15u, s8, s8);
        for (uint32_t k = 0; k < 4; ++k) {
            if (((old_r << (15u - 2u * k)) & 0x80008000u) != ((new_r << (15u - 2u * k)) & 0x80008000u)) return false;
        }
    }
    for (uint32_t junk : {0u, 0xFFFFF800u, 0xA5A5A000u}) {
        for (uint32_t q = 0; q < 256; ++q) {
            for (uint32_t h = 0; h < 8; ++h) {
                const uint32_t qj = q | (junk & ~0xFFu), hj = h | (junk & ~7u);
                if (bfi_ref(3u, 9u, hj, bfi_ref(8u, 1u, qj, 0u)) != ((q | (h << 8u)) << 1u)) return false;
            }
            // IQ2 SLM byte offsets: (q << 4) & 0xFF0 and (q << 4) & 0x1FF0.
            if (bfi_ref(8u, 4u, q | junk, 0u) != (((q | junk) << 4u) & 0xFF0u)) return false;
            if (bfi_ref(9u, 4u, q | junk, 0u) != (((q | junk) << 4u) & 0x1FF0u)) return false;
            if (bfi_ref(9u, 4u, q | 0x100u | junk, 0u) != (((q | 0x100u | junk) << 4u) & 0x1FF0u)) return false;
        }
    }
    return true;
}
static_assert(verify_wave25o_bfi(), "Wave-25O bit-field inserts must match the Wave-25M sign and offset forms");

// Wave-25O. The Wave-25M r = s8 | s8 << 15 (s8 = s7 | parity << 7) built with cbit plus two
// bit-field inserts instead of shl/or pairs: Card 4, 0-ULP, IQ2_XXS 1.02-1.03x and IQ2_XS
// 1.04-1.06x at M = 512. s7 must hold the seven signs in bits 0..6 and zeros above.
ESIMD_INLINE es::simd<uint32_t, 16> iq2_sign_r_from7(es::simd<uint32_t, 16> s7) SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 16> s8 = dsv41_bfi(1u, 7u, es::cbit(s7), s7);
    return dsv41_bfi(8u, 15u, s8, s8);
}

// Bit-identical to iq12_moe_dpas::unpack_iq2_vnni_16, taking SLM byte offsets (index << 4)
// and sign words already expanded by iq2_sign_r_from7.
ESIMD_INLINE void unpack_iq2_off_r_vnni_16(
    es::simd<uint32_t, 16> off0, es::simd<uint32_t, 16> r0,
    es::simd<uint32_t, 16> off1, es::simd<uint32_t, 16> r1,
    es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    auto bw_u32 = bw.template bit_cast_view<uint32_t>();
    auto emit8 = [&](int g, es::simd<uint32_t, 16> off, es::simd<uint32_t, 16> r) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 64> gv = es::slm_gather<uint32_t, 64, 4>(off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bw_u32.template select<16, 1>((4 * g + k) * 16) =
                gv.template select<16, 1>(16 * k) ^ ((r << static_cast<uint32_t>(15 - 2 * k)) & 0x80008000u);
        }
    };
    emit8(0, off0, r0);
    emit8(1, off1, r1);
}

// RC=16 reuses each VNNI weight tile for two independent eight-row DPAS
// instructions. Every row keeps the RC<=8 accumulation order, so results are 0-ULP.
template <int RC>
ESIMD_INLINE es::simd<float, RC * 16> dsv41_dpas(
    es::simd<float, RC * 16> acc, const es::simd<hf, 256>& bw,
    es::simd<hf, RC * 16> a
) SYCL_ESIMD_FUNCTION {
    if constexpr (RC == 16) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const es::simd<float, 128> src = acc.template select<128, 1>(i * 128);
            const es::simd<hf, 128> rows = a.template select<128, 1>(i * 128);
            acc.template select<128, 1>(i * 128) = xmx::dpas<8, 8, float>(src, bw, rows);
        }
        return acc;
    } else {
        return xmx::dpas<8, RC, float>(acc, bw, a);
    }
}

template <int RC>
ESIMD_INLINE es::simd<float, RC * 16> iq1_dpas(
    es::simd<float, RC * 16> acc, const es::simd<hf, 256>& bw,
    es::simd<hf, RC * 16> a
) SYCL_ESIMD_FUNCTION {
    return dsv41_dpas<RC>(acc, bw, a);
}

// Paired tiles share A across Gate+Up or two adjacent Down output tiles.
template <uint32_t WType, bool Paired, int RC = 8, bool Packed = false, typename LoadA>
ESIMD_INLINE void eval_iq12_tile_rc(
    const uint32_t* t0,
    const uint32_t* t1,
    int b,
    LoadA&& load_a,
    es::simd<float, RC * 16>& acc0,
    es::simd<float, RC * 16>& acc1
) SYCL_ESIMD_FUNCTION {
    using iq12_moe_dpas::kIq1mOffQhDw;
    using iq12_moe_dpas::kIq1mOffQsDw;
    using iq12_moe_dpas::kIq1mOffScalesDw;
    using iq12_moe_dpas::kIq1sOffDHw;
    using iq12_moe_dpas::kIq1sOffQhDw;
    using iq12_moe_dpas::kIq1sOffQsDw;
    using iq12_moe_dpas::kIq2sOffDHw;
    using iq12_moe_dpas::kIq2sOffQhDw;
    using iq12_moe_dpas::kIq2sOffQsDw;
    using iq12_moe_dpas::kIq2sOffScalesDw;
    using iq12_moe_dpas::kIq2sOffSignsDw;
    using iq12_moe_dpas::kIq2xsOffDHw;
    using iq12_moe_dpas::kIq2xsOffQsDw;
    using iq12_moe_dpas::kIq2xsOffScalesDw;
    using iq12_moe_dpas::kIq2xxsOffDHw;
    using iq12_moe_dpas::kIq2xxsOffQvDw;
    using iq12_moe_dpas::kIq2xxsOffSvDw;
    using iq12_moe_dpas::load_stream_cached;
    using iq12_moe_dpas::unpack_iq2_vnni_16;

    if constexpr (WType == GGML_IQ2_S) {
        es::simd<uint16_t, 16> d0_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq2sOffDHw);
        const es::simd<float, 16> dq0 = es::simd<float, 16>(d0_u.template bit_cast_view<hf>()) * 0.25f;
        es::simd<uint32_t, 32> qh0 = load_stream_cached<uint32_t, 32>(t0 + kIq2sOffQhDw);
        es::simd<uint32_t, 32> sc0 = load_stream_cached<uint32_t, 32>(t0 + kIq2sOffScalesDw);

        es::simd<float, 16> dq1{};
        es::simd<uint32_t, 32> qh1{};
        es::simd<uint32_t, 32> sc1{};
        if constexpr (Paired) {
            es::simd<uint16_t, 16> d1_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq2sOffDHw);
            dq1 = es::simd<float, 16>(d1_u.template bit_cast_view<hf>()) * 0.25f;
            qh1 = load_stream_cached<uint32_t, 32>(t1 + kIq2sOffQhDw);
            sc1 = load_stream_cached<uint32_t, 32>(t1 + kIq2sOffScalesDw);
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qs0 = load_stream_cached<uint32_t, 64>(t0 + kIq2sOffQsDw + half * 64u);
            es::simd<uint32_t, 64> sg0 = load_stream_cached<uint32_t, 64>(t0 + kIq2sOffSignsDw + half * 64u);
            const es::simd<uint32_t, 16> qh0_h = qh0.template select<16, 1>(half * 16);
            const es::simd<uint32_t, 16> sc0_h = sc0.template select<16, 1>(half * 16);

            es::simd<uint32_t, 64> qs1{};
            es::simd<uint32_t, 64> sg1{};
            es::simd<uint32_t, 16> qh1_h{};
            es::simd<uint32_t, 16> sc1_h{};
            if constexpr (Paired) {
                qs1 = load_stream_cached<uint32_t, 64>(t1 + kIq2sOffQsDw + half * 64u);
                sg1 = load_stream_cached<uint32_t, 64>(t1 + kIq2sOffSignsDw + half * 64u);
                qh1_h = qh1.template select<16, 1>(half * 16);
                sc1_h = sc1.template select<16, 1>(half * 16);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t sh = static_cast<uint32_t>(8 * j);
                es::simd<hf, RC * 16> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 64>& qs, es::simd<uint32_t, 64>& sg,
                                   const es::simd<uint32_t, 16>& qh_h, const es::simd<uint32_t, 16>& sc_h,
                                   const es::simd<float, 16>& dq, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qs_ib = qs.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> sg_ib = sg.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> qh_ib = (qh_h >> sh) & 0xFFu;
                    const es::simd<uint32_t, 16> sc_ib = (sc_h >> sh) & 0xFFu;
                    es::simd<hf, 256> bw;
                    unpack_iq2_vnni_16(
                        (qs_ib & 0xFFu)         | ((qh_ib & 0x03u) << 8u), sg_ib & 0xFFu,
                        ((qs_ib >> 8u) & 0xFFu) | (((qh_ib >> 2u) & 0x03u) << 8u), (sg_ib >> 8u) & 0xFFu,
                        bw);
                    const es::simd<float, RC * 16> s0 = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a0);
                    scale_acc_rc<RC>(acc, s0, dq * (0.5f + es::simd<float, 16>(sc_ib & 0x0Fu)));

                    unpack_iq2_vnni_16(
                        ((qs_ib >> 16u) & 0xFFu) | (((qh_ib >> 4u) & 0x03u) << 8u), (sg_ib >> 16u) & 0xFFu,
                        (qs_ib >> 24u)           | (((qh_ib >> 6u) & 0x03u) << 8u), sg_ib >> 24u,
                        bw);
                    const es::simd<float, RC * 16> s1 = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a1);
                    scale_acc_rc<RC>(acc, s1, dq * (0.5f + es::simd<float, 16>(sc_ib >> 4u)));
                };
                run_one(qs0, sg0, qh0_h, sc0_h, dq0, acc0);
                if constexpr (Paired) {
                    run_one(qs1, sg1, qh1_h, sc1_h, dq1, acc1);
                }
            }
        }
    } else if constexpr (WType == GGML_IQ2_XS) {
        es::simd<uint16_t, 16> d0_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq2xsOffDHw);
        const es::simd<float, 16> dq0 = es::simd<float, 16>(d0_u.template bit_cast_view<hf>()) * 0.25f;
        es::simd<uint32_t, 32> sc0 = load_stream_cached<uint32_t, 32>(t0 + kIq2xsOffScalesDw);

        es::simd<float, 16> dq1{};
        es::simd<uint32_t, 32> sc1{};
        if constexpr (Paired) {
            es::simd<uint16_t, 16> d1_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq2xsOffDHw);
            dq1 = es::simd<float, 16>(d1_u.template bit_cast_view<hf>()) * 0.25f;
            sc1 = load_stream_cached<uint32_t, 32>(t1 + kIq2xsOffScalesDw);
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qs0 = load_stream_cached<uint32_t, 128>(t0 + kIq2xsOffQsDw + half * 128u);
            const es::simd<uint32_t, 16> sc0_h = sc0.template select<16, 1>(half * 16);

            es::simd<uint32_t, 128> qs1{};
            es::simd<uint32_t, 16> sc1_h{};
            if constexpr (Paired) {
                qs1 = load_stream_cached<uint32_t, 128>(t1 + kIq2xsOffQsDw + half * 128u);
                sc1_h = sc1.template select<16, 1>(half * 16);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t sh = static_cast<uint32_t>(8 * j);
                es::simd<hf, RC * 16> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 128>& qs, const es::simd<uint32_t, 16>& sc_h,
                                   const es::simd<float, 16>& dq, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> sc_ib = (sc_h >> sh) & 0xFFu;
                    es::simd<hf, 256> bw;
                    {
                        const es::simd<uint32_t, 16> qs_lo = qs.template select<16, 1>(j * 32 + 0);
                        unpack_iq2_off_r_vnni_16(dsv41_bfi(9u, 4u, qs_lo, es::simd<uint32_t, 16>(0u)),
                                                 iq2_sign_r_from7((qs_lo >> 9u) & 127u),
                                                 (qs_lo >> 12u) & 0x1FF0u, iq2_sign_r_from7(qs_lo >> 25u), bw);
                        const es::simd<float, RC * 16> s0 = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a0);
                        scale_acc_rc<RC>(acc, s0, dq * (0.5f + es::simd<float, 16>(sc_ib & 0x0Fu)));
                    }
                    {
                        const es::simd<uint32_t, 16> qs_hi = qs.template select<16, 1>(j * 32 + 16);
                        unpack_iq2_off_r_vnni_16(dsv41_bfi(9u, 4u, qs_hi, es::simd<uint32_t, 16>(0u)),
                                                 iq2_sign_r_from7((qs_hi >> 9u) & 127u),
                                                 (qs_hi >> 12u) & 0x1FF0u, iq2_sign_r_from7(qs_hi >> 25u), bw);
                        const es::simd<float, RC * 16> s1 = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a1);
                        scale_acc_rc<RC>(acc, s1, dq * (0.5f + es::simd<float, 16>(sc_ib >> 4u)));
                    }
                };
                run_one(qs0, sc0_h, dq0, acc0);
                if constexpr (Paired) {
                    run_one(qs1, sc1_h, dq1, acc1);
                }
            }
        }
    } else if constexpr (WType == GGML_IQ2_XXS) {
        es::simd<uint16_t, 16> d0_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq2xxsOffDHw);
        const es::simd<float, 16> dq0 = es::simd<float, 16>(d0_u.template bit_cast_view<hf>()) * 0.25f;

        es::simd<float, 16> dq1{};
        if constexpr (Paired) {
            es::simd<uint16_t, 16> d1_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq2xxsOffDHw);
            dq1 = es::simd<float, 16>(d1_u.template bit_cast_view<hf>()) * 0.25f;
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qv0 = load_stream_cached<uint32_t, 64>(t0 + kIq2xxsOffQvDw + half * 64u);
            es::simd<uint32_t, 64> sv0 = load_stream_cached<uint32_t, 64>(t0 + kIq2xxsOffSvDw + half * 64u);

            es::simd<uint32_t, 64> qv1{};
            es::simd<uint32_t, 64> sv1{};
            if constexpr (Paired) {
                qv1 = load_stream_cached<uint32_t, 64>(t1 + kIq2xxsOffQvDw + half * 64u);
                sv1 = load_stream_cached<uint32_t, 64>(t1 + kIq2xxsOffSvDw + half * 64u);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                es::simd<hf, RC * 16> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 64>& qv, es::simd<uint32_t, 64>& sv,
                                   const es::simd<float, 16>& dq, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qv_ib = qv.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> sv_ib = sv.template select<16, 1>(j * 16);
                    const es::simd<float, 16> db = dq * (0.5f + es::simd<float, 16>(sv_ib >> 28u));
                    es::simd<hf, 256> bw;
                    unpack_iq2_off_r_vnni_16(dsv41_bfi(8u, 4u, qv_ib, es::simd<uint32_t, 16>(0u)),
                                             iq2_sign_r_from7(sv_ib & 127u),
                                             (qv_ib >> 4u) & 0xFF0u, iq2_sign_r_from7((sv_ib >> 7u) & 127u), bw);
                    es::simd<float, RC * 16> sub_acc = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a0);
                    unpack_iq2_off_r_vnni_16((qv_ib >> 12u) & 0xFF0u, iq2_sign_r_from7((sv_ib >> 14u) & 127u),
                                             (qv_ib >> 20u) & 0xFF0u, iq2_sign_r_from7((sv_ib >> 21u) & 127u), bw);
                    sub_acc = dsv41_dpas<RC>(sub_acc, bw, a1);
                    scale_acc_rc<RC>(acc, sub_acc, db);
                };
                run_one(qv0, sv0, dq0, acc0);
                if constexpr (Paired) {
                    run_one(qv1, sv1, dq1, acc1);
                }
            }
        }
    } else if constexpr (WType == GGML_IQ1_S) {
        es::simd<uint16_t, 16> d0_bits = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq1sOffDHw);
        const es::simd<float, 16> d0 = es::simd<float, 16>(d0_bits.template bit_cast_view<hf>());

        es::simd<float, 16> d1{};
        if constexpr (Paired) {
            es::simd<uint16_t, 16> d1_bits = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq1sOffDHw);
            d1 = es::simd<float, 16>(d1_bits.template bit_cast_view<hf>());
        }

        // Wave-25M: load both blocks' qs with the pair's qh. Card 4 kept the per-block load only for
        // the paired unpacked-LUT GateUp (M <= 8 without SLM A), where the hoist was 0.96-0.97x.
        constexpr bool kHoistQs = Packed || !Paired;
        #pragma nounroll
        for (int pair = 0; pair < 4; ++pair) {
            const es::simd<uint32_t, 16> qh0_pair = load_stream_cached<uint32_t, 16>(t0 + kIq1sOffQhDw + pair * 16);
            es::simd<uint32_t, 16> qh1_pair{};
            es::simd<uint32_t, 32> qs0_pair{};
            es::simd<uint32_t, 32> qs1_pair{};
            if constexpr (kHoistQs) {
                qs0_pair = load_stream_cached<uint32_t, 32>(t0 + kIq1sOffQsDw + pair * 32);
            }
            if constexpr (Paired) {
                qh1_pair = load_stream_cached<uint32_t, 16>(t1 + kIq1sOffQhDw + pair * 16);
                if constexpr (kHoistQs) {
                    qs1_pair = load_stream_cached<uint32_t, 32>(t1 + kIq1sOffQsDw + pair * 32);
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ib = 2 * pair + j;
                es::simd<hf, RC * 16> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](const uint32_t* tile, es::simd<uint32_t, 32>& qs_pair,
                                   const es::simd<uint32_t, 16>& qh_pair,
                                   const es::simd<float, 16>& d, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qh = (qh_pair >> (16 * j)) & 0xFFFFu;
                    es::simd<uint32_t, 16> qs;
                    if constexpr (kHoistQs) qs = qs_pair.template select<16, 1>(j * 16);
                    else                    qs = load_stream_cached<uint32_t, 16>(tile + kIq1sOffQsDw + ib * 16);
                    const es::simd<float, 16> db = d * es::simd<float, 16>(1u + 2u * ((qh >> 12u) & 7u));
                    const es::simd<uint32_t, 16> delta_signs = (qh >> 15u) * 0x88u;
                    es::simd<hf, 256> bw;
                    if constexpr (Packed)
                        unpack_iq1_packed2b_off_vnni_16(iq1_packed2b_off<0, 0>(qs, qh),
                                                        iq1_packed2b_off<8, 3>(qs, qh), delta_signs, bw);
                    else unpack_iq1<false>(
                        (qs & 0xFFu)         | ((qh & 7u) << 8u),
                        ((qs >> 8u) & 0xFFu) | (((qh >> 3u) & 7u) << 8u), delta_signs, bw);
                    es::simd<float, RC * 16> sub_acc = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a0);
                    if constexpr (Packed)
                        unpack_iq1_packed2b_off_vnni_16(iq1_packed2b_off<16, 6>(qs, qh),
                                                        iq1_packed2b_off<24, 9>(qs, qh), delta_signs, bw);
                    else unpack_iq1<false>(
                        ((qs >> 16u) & 0xFFu) | (((qh >> 6u) & 7u) << 8u),
                        (qs >> 24u)           | (((qh >> 9u) & 7u) << 8u), delta_signs, bw);
                    sub_acc = dsv41_dpas<RC>(sub_acc, bw, a1);
                    scale_acc_rc<RC>(acc, sub_acc, db);
                };
                run_one(t0, qs0_pair, qh0_pair, d0, acc0);
                if constexpr (Paired) {
                    run_one(t1, qs1_pair, qh1_pair, d1, acc1);
                }
            }
        }
    } else {
        static_assert(WType == GGML_IQ1_M);
        es::simd<uint32_t, 32> sc0 = load_stream_cached<uint32_t, 32>(t0 + kIq1mOffScalesDw);
        const es::simd<uint32_t, 16> sc0_lo = sc0.template select<16, 1>(0);
        const es::simd<uint32_t, 16> sc0_hi = sc0.template select<16, 1>(16);
        es::simd<uint16_t, 16> d0_bits =
            ((sc0_lo >> 12u) & 0x000Fu) | ((sc0_lo >> 24u) & 0x00F0u) |
            ((sc0_hi >>  4u) & 0x0F00u) | ((sc0_hi >> 16u) & 0xF000u);
        const es::simd<float, 16> dv0 = es::simd<float, 16>(d0_bits.template bit_cast_view<hf>());

        es::simd<uint32_t, 16> sc1_lo{}, sc1_hi{};
        es::simd<float, 16> dv1{};
        if constexpr (Paired) {
            es::simd<uint32_t, 32> sc1 = load_stream_cached<uint32_t, 32>(t1 + kIq1mOffScalesDw);
            sc1_lo = sc1.template select<16, 1>(0);
            sc1_hi = sc1.template select<16, 1>(16);
            es::simd<uint16_t, 16> d1_bits =
                ((sc1_lo >> 12u) & 0x000Fu) | ((sc1_lo >> 24u) & 0x00F0u) |
                ((sc1_hi >>  4u) & 0x0F00u) | ((sc1_hi >> 16u) & 0xF000u);
            dv1 = es::simd<float, 16>(d1_bits.template bit_cast_view<hf>());
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qs0 = load_stream_cached<uint32_t, 64>(t0 + kIq1mOffQsDw + half * 64u);
            es::simd<uint32_t, 32> qh0 = load_stream_cached<uint32_t, 32>(t0 + kIq1mOffQhDw + half * 32u);
            const es::simd<uint32_t, 16> sc0_h = (half == 0) ? sc0_lo : sc0_hi;

            es::simd<uint32_t, 64> qs1{};
            es::simd<uint32_t, 32> qh1{};
            es::simd<uint32_t, 16> sc1_h{};
            if constexpr (Paired) {
                qs1 = load_stream_cached<uint32_t, 64>(t1 + kIq1mOffQsDw + half * 64u);
                qh1 = load_stream_cached<uint32_t, 32>(t1 + kIq1mOffQhDw + half * 32u);
                sc1_h = (half == 0) ? sc1_lo : sc1_hi;
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t sc_sh = static_cast<uint32_t>((j >> 1) * 16 + (j & 1) * 6);
                es::simd<hf, RC * 16> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 64>& qs, es::simd<uint32_t, 32>& qh,
                                   const es::simd<uint32_t, 16>& sc_h, const es::simd<float, 16>& dv,
                                   es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qs_ib = qs.template select<16, 1>(j * 16);
                    es::simd<uint32_t, 16> qh_dw = qh.template select<16, 1>((j >> 1) * 16);
                    const es::simd<uint32_t, 16> qh_ib = (j & 1) ? (qh_dw >> 16u) : (qh_dw & 0xFFFFu);
                    es::simd<hf, 256> bw;
                    {
                        const es::simd<uint32_t, 16> qh_lo = qh_ib & 0xFFu;
                        const es::simd<float, 16> db0 = dv * es::simd<float, 16>(1u + 2u * ((sc_h >> sc_sh) & 7u));
                        if constexpr (Packed)
                            unpack_iq1_packed2b_off_vnni_16(iq1_packed2b_off<0, 0>(qs_ib, qh_ib),
                                                            iq1_packed2b_off<8, 4>(qs_ib, qh_ib), qh_lo, bw);
                        else unpack_iq1<false>(
                            (qs_ib & 0xFFu)         | ((qh_lo & 0x07u) << 8u),
                            ((qs_ib >> 8u) & 0xFFu) | (((qh_lo >> 4u) & 0x07u) << 8u), qh_lo, bw);
                        const es::simd<float, RC * 16> s0 = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a0);
                        scale_acc_rc<RC>(acc, s0, db0);
                    }
                    {
                        const es::simd<uint32_t, 16> qh_hi = (qh_ib >> 8u) & 0xFFu;
                        const es::simd<float, 16> db1 = dv * es::simd<float, 16>(1u + 2u * ((sc_h >> (sc_sh + 3u)) & 7u));
                        if constexpr (Packed)
                            unpack_iq1_packed2b_off_vnni_16(iq1_packed2b_off<16, 8>(qs_ib, qh_ib),
                                                            iq1_packed2b_off<24, 12>(qs_ib, qh_ib), qh_hi, bw);
                        else unpack_iq1<false>(
                            ((qs_ib >> 16u) & 0xFFu) | ((qh_hi & 0x07u) << 8u),
                            (qs_ib >> 24u)           | (((qh_hi >> 4u) & 0x07u) << 8u), qh_hi, bw);
                        const es::simd<float, RC * 16> s1 = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a1);
                        scale_acc_rc<RC>(acc, s1, db1);
                    }
                };
                run_one(qs0, qh0, sc0_h, dv0, acc0);
                if constexpr (Paired) {
                    run_one(qs1, qh1, sc1_h, dv1, acc1);
                }
            }
        }
    }
}

// Unified single (Down) or paired (Gate+Up) tile evaluation for IQ3_S / IQ3_XXS.
template <uint32_t WType, bool Paired, int RC = 8, typename LoadA>
ESIMD_INLINE void eval_iq3_tile(
    const uint32_t* t0,
    const uint32_t* t1,
    int b,
    LoadA&& load_a,
    es::simd<float, RC * 16>& acc0,
    es::simd<float, RC * 16>& acc1
) SYCL_ESIMD_FUNCTION {
    using iq3_moe_dpas::kIq3sOffDHw;
    using iq3_moe_dpas::kIq3sOffQhDw;
    using iq3_moe_dpas::kIq3sOffQsDw;
    using iq3_moe_dpas::kIq3sOffScalesDw;
    using iq3_moe_dpas::kIq3sOffSignsDw;
    using iq3_moe_dpas::kIq3xxsOffDHw;
    using iq3_moe_dpas::kIq3xxsOffQsDw;
    using iq3_moe_dpas::kIq3xxsOffSvDw;
    using iq3_moe_dpas::load_stream_cached;
    using iq3_moe_dpas::unpack_iq3s_vnni_16;
    using iq3_moe_dpas::unpack_iq3xxs_vnni_16;

    if constexpr (WType == GGML_IQ3_S) {
        const es::simd<uint32_t, 16> sc0 = load_stream_cached<uint32_t, 16>(t0 + kIq3sOffScalesDw);
        es::simd<uint16_t, 16> d0_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq3sOffDHw);
        const es::simd<float, 16> dv0 = es::simd<float, 16>(d0_u.template bit_cast_view<hf>());
        es::simd<uint32_t, 32> qh0 = load_stream_cached<uint32_t, 32>(t0 + kIq3sOffQhDw);

        es::simd<uint32_t, 16> sc1{};
        es::simd<float, 16> dv1{};
        es::simd<uint32_t, 32> qh1{};
        if constexpr (Paired) {
            sc1 = load_stream_cached<uint32_t, 16>(t1 + kIq3sOffScalesDw);
            es::simd<uint16_t, 16> d1_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq3sOffDHw);
            dv1 = es::simd<float, 16>(d1_u.template bit_cast_view<hf>());
            qh1 = load_stream_cached<uint32_t, 32>(t1 + kIq3sOffQhDw);
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qs0 = load_stream_cached<uint32_t, 128>(t0 + kIq3sOffQsDw + half * 128u);
            es::simd<uint32_t, 64>  sg0 = load_stream_cached<uint32_t, 64>(t0 + kIq3sOffSignsDw + half * 64u);
            const es::simd<uint32_t, 16> qh0_h = qh0.template select<16, 1>(half * 16);

            es::simd<uint32_t, 128> qs1{};
            es::simd<uint32_t, 64>  sg1{};
            es::simd<uint32_t, 16>  qh1_h{};
            if constexpr (Paired) {
                qs1 = load_stream_cached<uint32_t, 128>(t1 + kIq3sOffQsDw + half * 128u);
                sg1 = load_stream_cached<uint32_t, 64>(t1 + kIq3sOffSignsDw + half * 64u);
                qh1_h = qh1.template select<16, 1>(half * 16);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t qh_sh = static_cast<uint32_t>(8 * j);
                const uint32_t sc_sh = static_cast<uint32_t>(4 * ib);
                es::simd<hf, RC * 16> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 128>& qs, es::simd<uint32_t, 64>& sg,
                                   const es::simd<uint32_t, 16>& qh_h, const es::simd<uint32_t, 16>& sc,
                                   const es::simd<float, 16>& dv, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qh_ib = (qh_h >> qh_sh) & 0xFFu;
                    const es::simd<uint32_t, 16> sg_ib = sg.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> sn    = (sc >> sc_sh) & 15u;
                    const es::simd<float, 16> db       = dv * es::simd<float, 16>(1u + 2u * sn);
                    es::simd<hf, 256> bw;
                    unpack_iq3s_vnni_16(qs.template select<16, 1>(j * 32 + 0),  qh_ib & 0x0Fu,        sg_ib & 0xFFFFu, bw);
                    es::simd<float, RC * 16> sub_acc = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a0);
                    unpack_iq3s_vnni_16(qs.template select<16, 1>(j * 32 + 16), (qh_ib >> 4u) & 0x0Fu, sg_ib >> 16u,   bw);
                    sub_acc = dsv41_dpas<RC>(sub_acc, bw, a1);
                    scale_acc_rc<RC>(acc, sub_acc, db);
                };
                run_one(qs0, sg0, qh0_h, sc0, dv0, acc0);
                if constexpr (Paired) {
                    run_one(qs1, sg1, qh1_h, sc1, dv1, acc1);
                }
            }
        }
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        es::simd<uint16_t, 16> d0_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq3xxsOffDHw);
        const es::simd<float, 16> dv0 = es::simd<float, 16>(d0_u.template bit_cast_view<hf>()) * 0.5f;
        es::simd<float, 16> dv1{};
        if constexpr (Paired) {
            es::simd<uint16_t, 16> d1_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq3xxsOffDHw);
            dv1 = es::simd<float, 16>(d1_u.template bit_cast_view<hf>()) * 0.5f;
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qs0 = load_stream_cached<uint32_t, 128>(t0 + kIq3xxsOffQsDw + half * 128u);
            es::simd<uint32_t, 64>  sv0 = load_stream_cached<uint32_t, 64>(t0 + kIq3xxsOffSvDw + half * 64u);
            es::simd<uint32_t, 128> qs1{};
            es::simd<uint32_t, 64>  sv1{};
            if constexpr (Paired) {
                qs1 = load_stream_cached<uint32_t, 128>(t1 + kIq3xxsOffQsDw + half * 128u);
                sv1 = load_stream_cached<uint32_t, 64>(t1 + kIq3xxsOffSvDw + half * 64u);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                es::simd<hf, RC * 16> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 128>& qs, es::simd<uint32_t, 64>& sv,
                                   const es::simd<float, 16>& dv, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> sv_ib = sv.template select<16, 1>(j * 16);
                    const es::simd<float, 16> db = dv * (0.5f + es::simd<float, 16>(sv_ib >> 28u));
                    es::simd<hf, 256> bw;
                    unpack_iq3xxs_vnni_16(qs.template select<16, 1>(j * 32 + 0),  sv_ib, 0, bw);
                    es::simd<float, RC * 16> sub_acc = dsv41_dpas<RC>(es::simd<float, RC * 16>(0.0f), bw, a0);
                    unpack_iq3xxs_vnni_16(qs.template select<16, 1>(j * 32 + 16), sv_ib, 1, bw);
                    sub_acc = dsv41_dpas<RC>(sub_acc, bw, a1);
                    scale_acc_rc<RC>(acc, sub_acc, db);
                };
                run_one(qs0, sv0, dv0, acc0);
                if constexpr (Paired) {
                    run_one(qs1, sv1, dv1, acc1);
                }
            }
        }
    }
}

inline constexpr int kInlineMaxTiles = 12;

struct InlineGuMeta12 {
    uint32_t exp_cnt[kInlineMaxTiles];
    uint32_t tok_slot[kInlineMaxTiles * 8];
};

struct InlineDnMeta12 {
    uint32_t exp_cnt[kInlineMaxTiles];
    uint16_t slot[kInlineMaxTiles * 8];
    float wt[kInlineMaxTiles * 8];
};

// Each 32-element strip has one producer per row. With 16 threads the
// second eight take the odd rows, sharing the same A tile and barriers.
template <int RC, int WG_N>
ESIMD_INLINE void stage_act_rows(const hf* src, int pitch, int b, int tid, int cnt,
    const es::simd<int32_t, RC == 16 ? 16 : 8>& rows, uint32_t base) SYCL_ESIMD_FUNCTION {
    static_assert(WG_N == 8 || WG_N == 16);
    const int strip = WG_N == 8 ? tid : tid % 8;
    for (int c = WG_N == 8 ? 0 : tid / 8; c < RC; c += WG_N / 8) {
        es::simd<hf, 32> xc = hf(0.0f);
        if (c < cnt) {
            xc = es::block_load<hf, 32>(src + size_t(rows[c]) * pitch + b * 256 + strip * 32,
                es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                               es::cache_hint_L2<es::cache_hint::cached>});
        }
        const uint32_t off = base + static_cast<uint32_t>(2 * strip * RC + c) * 32u;
        es::slm_block_store<hf, 16>(off, xc.template select<16, 1>(0));
        es::slm_block_store<hf, 16>(off + RC * 32u, xc.template select<16, 1>(16));
    }
}

template <uint32_t WType, bool ACT_OUT_FP32, int RC = 8, bool USE_SLM_A = false, bool Packed = false,
          int WG_N_ = 8, int WG_K = 1, int N_TILES = 1>
struct EsimdDsv41GateUpDpasKernel {
    static_assert(is_dsv41_dpas_type(WType));
    static_assert(!Packed || is_iq1(WType));
    // IQ1 needs the packed 4 KiB LUT for SLM A; every other format fits with its own LUT.
    static constexpr bool WIDE_OK = USE_SLM_A && (Packed || !is_iq1(WType));
    static_assert(N_TILES == 1 || (N_TILES == 2 && WIDE_OK && WG_K == 1 && (RC == 4 || RC == 8) && WG_N_ == 8));
    static_assert(RC == 4 || RC == 8 || (WIDE_OK && RC == 16) ||
                  (RC == 2 && !USE_SLM_A && (WG_K == 4 || (WType == GGML_IQ1_M && Packed) || WType == GGML_IQ2_XXS)));
    static constexpr int META_RC = RC == 16 ? 16 : 8;
    static constexpr int WG_N = WG_N_;
    static constexpr int LUT_DW = Packed ? 1024 : lut_dw_for<WType>();
    static constexpr size_t TILE_DW = tile_dw<WType>();
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;
    static constexpr uint32_t SLM_A_BASE = SLM_GRID_BYTES;
    static constexpr int THREADS = WG_N * WG_K;
    static_assert((WG_K == 1 && (WG_N == 8 || (WG_N == 16 && WIDE_OK))) ||
                  (WG_K == 4 && !USE_SLM_A && (WG_N == 4 || WG_N == 2) && RC <= 8));
    static constexpr uint32_t PARTIAL_BYTES = RC * 16 * sizeof(float);
    static constexpr uint32_t SLM_TOTAL_BYTES = SLM_GRID_BYTES + (USE_SLM_A ? RC * 512u : 0u)
        + (WG_K > 1 ? 2 * THREADS * PARTIAL_BYTES : 0u);
    // Legacy RC4/RC8 IQ1 SLM A (32 KiB LUT) stays unbounded; the wide variants fit in 32 KiB.
    static_assert(!(RC == 2 || RC == 16 || WG_N == 16 || WG_K > 1 || N_TILES == 2) ||
                  SLM_TOTAL_BYTES <= (RC == 2 && WG_K == 1 ? 16384u : 32768u));

    const uint32_t* W_gate;
    const uint32_t* W_up;
    const hf* d_x_hf;
    const uint32_t* grid_lut;
    const int32_t* d_u_exp;     // nullable: when null, read inl (zero H2D memcpy / wait)
    const int32_t* d_u_cnt;
    const int32_t* d_u_tok;
    const int32_t* d_u_slot;
    InlineGuMeta12 inl;
    hf* act_hf;
    float* fallback_act_f32;
    size_t exp_dw_gu;
    int FF, K;
    float clamp_exp;
    int tile_offset = 0;
    int stride = 8;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_TOTAL_BYTES>();
        const size_t u_blk = static_cast<size_t>(tile_offset) + it.get_group(0);
        const int loc_flat = static_cast<int>(it.get_local_id(1));

        iq3_moe_dpas::load_lut_slm<LUT_DW, THREADS>(grid_lut, loc_flat);
        es::barrier();

        const int part = WG_K == 1 ? 0 : loc_flat / WG_N;
        const int lane = WG_K == 1 ? loc_flat : loc_flat % WG_N;
        const int wg_n = (static_cast<int>(it.get_group(1)) * WG_N + lane) * N_TILES;
        const int n0 = wg_n * 16;
        const bool valid_n0 = (n0 < FF);
        const bool valid_n1 = (N_TILES == 2) && (n0 + 16 < FF);
        if constexpr (!USE_SLM_A && WG_K == 1) {
            if (!valid_n0) return;
        }

        int le = 0, cnt = 0;
        es::simd<int32_t, META_RC> toks = 0;
        es::simd<int32_t, META_RC> slots = 0;
        if (RC == 16 || d_u_exp) {
            le = d_u_exp[u_blk];
            cnt = d_u_cnt[u_blk];
            toks = es::block_load<int32_t, META_RC>(d_u_tok + u_blk * stride);
            slots = es::block_load<int32_t, META_RC>(d_u_slot + u_blk * stride);
        } else {
            #pragma unroll
            for (int k = 0; k < kInlineMaxTiles; ++k) {
                if (static_cast<int>(u_blk) == k) {
                    const uint32_t ec = inl.exp_cnt[k];
                    le = static_cast<int>(ec & 0xFFFFu);
                    cnt = static_cast<int>(ec >> 16u);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const uint32_t ts = inl.tok_slot[k * 8 + c];
                        toks[c] = static_cast<int32_t>(ts & 0xFFFFu);
                        slots[c] = static_cast<int32_t>(ts >> 16u);
                    }
                }
            }
        }

        const int nb = K / 256;
        const size_t tile_off = valid_n0
            ? (static_cast<size_t>(le) * exp_dw_gu + static_cast<size_t>(wg_n) * nb * TILE_DW)
            : 0u;
        const uint32_t* wg_tile_base = W_gate + tile_off;
        const uint32_t* wu_tile_base = W_up   + tile_off;

        es::simd<float, RC * 16> acc_g0 = 0.0f;
        es::simd<float, RC * 16> acc_u0 = 0.0f;
        es::simd<float, RC * 16> acc_g1 = 0.0f;
        es::simd<float, RC * 16> acc_u1 = 0.0f;

        #pragma nounroll
        for (int b = part; b < nb; b += WG_K) {
            if constexpr (USE_SLM_A) {
                if (b > 0) es::barrier();
                stage_act_rows<RC, WG_N>(d_x_hf, K, b, loc_flat, cnt, toks, SLM_A_BASE);
                es::barrier();
            }
            if (valid_n0) {
                const uint32_t* tg0 = wg_tile_base + static_cast<size_t>(b) * TILE_DW;
                const uint32_t* tu0 = wu_tile_base + static_cast<size_t>(b) * TILE_DW;
                auto load_a = [&](int blk32, es::simd<hf, RC * 16>& a0, es::simd<hf, RC * 16>& a1) SYCL_ESIMD_FUNCTION {
                    if constexpr (USE_SLM_A) {
                        const int ib = blk32 & 7;
                        a0 = es::slm_block_load<hf, RC * 16>(SLM_A_BASE + static_cast<uint32_t>((2 * ib + 0) * RC) * 32u);
                        a1 = es::slm_block_load<hf, RC * 16>(SLM_A_BASE + static_cast<uint32_t>((2 * ib + 1) * RC) * 32u);
                    } else {
                        load_act_rows_32<hf, true, RC>(d_x_hf, K, blk32 * 32, cnt, toks, a0, a1);
                    }
                };
                if constexpr (N_TILES == 2) {
                    const uint32_t* tg1 = tg0 + static_cast<size_t>(nb) * TILE_DW;
                    const uint32_t* tu1 = tu0 + static_cast<size_t>(nb) * TILE_DW;
                    if (valid_n1) {
                        if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
                            eval_iq12_tile_rc<WType, true, RC, Packed>(tg0, tg1, b, load_a, acc_g0, acc_g1);
                            eval_iq12_tile_rc<WType, true, RC, Packed>(tu0, tu1, b, load_a, acc_u0, acc_u1);
                        } else {
                            eval_iq3_tile<WType, true, RC>(tg0, tg1, b, load_a, acc_g0, acc_g1);
                            eval_iq3_tile<WType, true, RC>(tu0, tu1, b, load_a, acc_u0, acc_u1);
                        }
                    } else {
                        if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
                            eval_iq12_tile_rc<WType, true, RC, Packed>(tg0, tu0, b, load_a, acc_g0, acc_u0);
                        } else {
                            eval_iq3_tile<WType, true, RC>(tg0, tu0, b, load_a, acc_g0, acc_u0);
                        }
                    }
                } else {
                    if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
                        eval_iq12_tile_rc<WType, true, RC, Packed>(tg0, tu0, b, load_a, acc_g0, acc_u0);
                    } else {
                        eval_iq3_tile<WType, true, RC>(tg0, tu0, b, load_a, acc_g0, acc_u0);
                    }
                }
            }
        }

        if constexpr (WG_K > 1) {
            // All lanes reach the barrier, including N padding. Part zero
            // combines in a fixed order before either nonlinear operation.
            const uint32_t off = SLM_GRID_BYTES + loc_flat * 2u * PARTIAL_BYTES;
            es::slm_block_store<float, RC * 16>(off, acc_g0);
            es::slm_block_store<float, RC * 16>(off + PARTIAL_BYTES, acc_u0);
            es::barrier();
            if (part != 0) return;
            #pragma unroll
            for (int i = 1; i < WG_K; ++i) {
                const uint32_t src = off + i * WG_N * 2u * PARTIAL_BYTES;
                acc_g0 += es::slm_block_load<float, RC * 16>(src);
                acc_u0 += es::slm_block_load<float, RC * 16>(src + PARTIAL_BYTES);
            }
        }

        if (valid_n0) {
            const es::simd<float, 16> lim_hi(clamp_exp);
            const es::simd<float, 16> lim_lo(-clamp_exp);
            const int n_out = (cnt < RC) ? cnt : RC;
            for (int c = 0; c < n_out; ++c) {
                const int slot = slots[c];
                auto store = [&](es::simd<float, RC * 16>& acc_g,
                                 es::simd<float, RC * 16>& acc_u, int col) SYCL_ESIMD_FUNCTION {
                    const es::simd<float, 16> sg = acc_g.template select<16, 1>(c * 16);
                    const es::simd<float, 16> su = acc_u.template select<16, 1>(c * 16);
                    const es::simd<float, 16> g  = es::min(sg, lim_hi);
                    const es::simd<float, 16> u  = es::min(es::max(su, lim_lo), lim_hi);
                    const es::simd<float, 16> sw = (g / (1.0f + es::exp(-g))) * u;
                    if constexpr (ACT_OUT_FP32) {
                        es::block_store<float, 16>(fallback_act_f32 + static_cast<size_t>(slot) * FF + col, sw);
                    } else {
                        es::block_store<hf, 16>(act_hf + static_cast<size_t>(slot) * FF + col,
                                                es::simd<hf, 16>(es::min(es::max(sw, -65504.0f), 65504.0f)));
                    }
                };
                store(acc_g0, acc_u0, n0);
                if (valid_n1) store(acc_g1, acc_u1, n0 + 16);
            }
        }
    }
};

// Keep OUT_FP16 last in the JIT name for the FP32/FP16 pair audit.
template <uint32_t WType, int RC, bool USE_SLM_A, bool Packed, int N_TILES, int WG_N_, bool OUT_FP16>
struct EsimdDsv41DownScaleDpasKernelImpl {
    static_assert(is_dsv41_dpas_type(WType));
    static constexpr bool WIDE_OK = USE_SLM_A && (Packed || !is_iq1(WType));
    static_assert(N_TILES == 1 || (N_TILES == 2 && WIDE_OK));
    static_assert(!Packed || is_iq1(WType));
    static_assert(RC == 4 || RC == 8 || (WIDE_OK && RC == 16) ||
                  (RC == 2 && !USE_SLM_A && ((WType == GGML_IQ1_M && Packed) || WType == GGML_IQ2_XXS)));
    static constexpr int META_RC = RC == 16 ? 16 : 8;
    static constexpr int WG_N = WG_N_;
    static constexpr int LUT_DW = Packed ? 1024 : lut_dw_for<WType>();
    static constexpr size_t TILE_DW = tile_dw<WType>();
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;
    static constexpr uint32_t SLM_A_BASE = SLM_GRID_BYTES;
    static constexpr uint32_t SLM_TOTAL_BYTES = SLM_GRID_BYTES + (USE_SLM_A ? static_cast<uint32_t>(RC * 512) : 0u);

    static_assert(WG_N == 8 || (WG_N == 16 && WIDE_OK));
    static_assert(!(RC == 2 || RC == 16 || WG_N == 16 || N_TILES == 2) ||
                  SLM_TOTAL_BYTES <= (RC == 2 ? 16384u : 32768u));

    const uint32_t* W_down;
    const hf* act_hf;
    const uint32_t* grid_lut;
    const int32_t* d_u_exp;     // nullable: when null, read inl (zero H2D memcpy / wait)
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    const float* d_u_wt;
    InlineDnMeta12 inl;
    float* out;
    size_t exp_dw;
    int E, FF;
    int tile_offset = 0;
    int stride = 8;
    hf* out_hf = nullptr;  // Trailing to preserve existing FP32 aggregate initializers.

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_TOTAL_BYTES>();
        const size_t u_blk = static_cast<size_t>(tile_offset) + it.get_group(0);
        const int loc_flat = static_cast<int>(it.get_local_id(1));

        iq3_moe_dpas::load_lut_slm<LUT_DW, WG_N>(grid_lut, loc_flat);
        es::barrier();

        // E is a multiple of 256, so an NT=2 workgroup always has both tiles.
        const int wg_n = (static_cast<int>(it.get_group(1)) * WG_N + loc_flat) * N_TILES;
        const int n0 = wg_n * 16;
        const bool valid_n = (n0 < E);
        if constexpr (!USE_SLM_A) {
            if (!valid_n) return;
        }

        int le = 0, cnt = 0;
        es::simd<int32_t, META_RC> slots = 0;
        es::simd<float, META_RC> wts = 0.0f;
        if (RC == 16 || d_u_exp) {
            le = d_u_exp[u_blk];
            cnt = d_u_cnt[u_blk];
            slots = es::block_load<int32_t, META_RC>(d_u_slot + u_blk * stride);
            wts = es::block_load<float, META_RC>(d_u_wt + u_blk * stride);
        } else {
            #pragma unroll
            for (int k = 0; k < kInlineMaxTiles; ++k) {
                if (static_cast<int>(u_blk) == k) {
                    const uint32_t ec = inl.exp_cnt[k];
                    le = static_cast<int>(ec & 0xFFFFu);
                    cnt = static_cast<int>(ec >> 16u);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        slots[c] = static_cast<int32_t>(inl.slot[k * 8 + c]);
                        wts[c] = inl.wt[k * 8 + c];
                    }
                }
            }
        }

        const int nb = FF / 256;
        const uint32_t* w_exp = W_down + (valid_n ? (static_cast<size_t>(le) * exp_dw) : 0u);

        es::simd<float, RC * 16> acc = 0.0f;
        es::simd<float, RC * 16> acc1 = 0.0f;

        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            if constexpr (USE_SLM_A) {
                if (b > 0) es::barrier();
                stage_act_rows<RC, WG_N>(act_hf, FF, b, loc_flat, cnt, slots, SLM_A_BASE);
                es::barrier();
            }
            if (valid_n) {
                const uint32_t* tile = w_exp + (static_cast<size_t>(wg_n) * nb + b) * TILE_DW;
                auto load_a = [&](int blk32, es::simd<hf, RC * 16>& a0, es::simd<hf, RC * 16>& a1) SYCL_ESIMD_FUNCTION {
                    if constexpr (USE_SLM_A) {
                        const int ib = blk32 & 7;
                        a0 = es::slm_block_load<hf, RC * 16>(SLM_A_BASE + static_cast<uint32_t>((2 * ib + 0) * RC) * 32u);
                        a1 = es::slm_block_load<hf, RC * 16>(SLM_A_BASE + static_cast<uint32_t>((2 * ib + 1) * RC) * 32u);
                    } else {
                        load_act_rows_32<hf, true, RC>(act_hf, FF, blk32 * 32, cnt, slots, a0, a1);
                    }
                };
                const auto* tile1 = N_TILES == 2 ? tile + size_t(nb) * TILE_DW : nullptr;
                if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
                    eval_iq12_tile_rc<WType, N_TILES == 2, RC, Packed>(tile, tile1, b, load_a, acc, acc1);
                } else {
                    eval_iq3_tile<WType, N_TILES == 2, RC>(tile, tile1, b, load_a, acc, acc1);
                }
            }
        }

        if (valid_n) {
            const int n_out = (cnt < RC) ? cnt : RC;
            for (int c = 0; c < n_out; ++c) {
                const int slot = slots[c];
                const float wt = wts[c];
                if constexpr (OUT_FP16) {
                    hf* dst = out_hf + static_cast<size_t>(slot) * E + n0;
                    const es::simd<float, 16> y0 = acc.template select<16, 1>(c * 16) * wt;
                    es::block_store<hf, 16>(dst, es::simd<hf, 16>(es::min(es::max(y0, -65504.0f), 65504.0f)));
                    if constexpr (N_TILES == 2) {
                        const es::simd<float, 16> y1 = acc1.template select<16, 1>(c * 16) * wt;
                        es::block_store<hf, 16>(dst + 16, es::simd<hf, 16>(es::min(es::max(y1, -65504.0f), 65504.0f)));
                    }
                } else {
                    es::block_store<float, 16>(
                        out + static_cast<size_t>(slot) * E + n0,
                        acc.template select<16, 1>(c * 16) * wt);
                    if constexpr (N_TILES == 2) {
                        es::block_store<float, 16>(
                            out + static_cast<size_t>(slot) * E + n0 + 16,
                            acc1.template select<16, 1>(c * 16) * wt);
                    }
                }
            }
        }
    }
};

template <uint32_t WType, int RC = 8, bool USE_SLM_A = false, bool Packed = false, int N_TILES = 1,
          bool OUT_FP16 = false, int WG_N = 8>
using EsimdDsv41DownScaleDpasKernel =
    EsimdDsv41DownScaleDpasKernelImpl<WType, RC, USE_SLM_A, Packed, N_TILES, WG_N, OUT_FP16>;

template <typename Fn>
inline void dispatch_dsv41_type(uint32_t wtype, Fn&& fn) {
    if (wtype == GGML_IQ2_S)        fn.template operator()<GGML_IQ2_S>();
    else if (wtype == GGML_IQ2_XS)  fn.template operator()<GGML_IQ2_XS>();
    else if (wtype == GGML_IQ2_XXS) fn.template operator()<GGML_IQ2_XXS>();
    else if (wtype == GGML_IQ1_S)   fn.template operator()<GGML_IQ1_S>();
    else if (wtype == GGML_IQ1_M)   fn.template operator()<GGML_IQ1_M>();
    else if (wtype == GGML_IQ3_S)   fn.template operator()<GGML_IQ3_S>();
    else                            fn.template operator()<GGML_IQ3_XXS>();
}

} // namespace detail

#if !defined(B70_XE_LPG)
// Wave-46A: n FP16 hit rows to MXFP8 rows, for every down pass without an MXFP8 store of its own.
inline sycl::event launch_dsv41_mx_convert(sycl::queue& q, const hf* src, const dsv41_ep::EpMxRows& mx, int n, int E) {
    if (!q.is_in_order() || n < 1 || E < 1024 || E % 1024 != 0 || !mx.data || !src ||
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(mx.data) | mx.scale_off) & 63u) != 0)
        throw std::invalid_argument("launch_dsv41_mx_convert: invalid buffers");
    const size_t data_bytes = dsv41_ep::checked_mul(size_t(n), size_t(E), "launch_dsv41_mx_convert: data overflow");
    const size_t src_bytes = dsv41_ep::checked_mul(data_bytes, sizeof(hf), "launch_dsv41_mx_convert: src overflow");
    const size_t scale_bytes = data_bytes / 32;
    if (mx.scale_off < data_bytes || mx.scale_off > std::numeric_limits<size_t>::max() - scale_bytes ||
        dsv41_ep::ranges_overlap_bytes(src, src_bytes, mx.data, mx.scale_off + scale_bytes))
        throw std::invalid_argument("launch_dsv41_mx_convert: invalid buffers");
    auto ev = q.parallel_for(sycl::nd_range<2>({size_t(n), size_t(E) / 128}, {1, 8}),
                             detail::EsimdDsv41MxConvertKernel{src, mx.data, mx.scale_off, E});
    ::b70::prof_emit(ev);
    return ev;
}
#endif

inline bool repack_dsv41_moe_to_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                                int n_experts, int N, int K) {
    return detail::convert_dsv41_gpu_inplace<false>(q, type, weights, n_experts, N, K);
}

inline bool unrepack_dsv41_moe_from_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                                    int n_experts, int N, int K) {
    return detail::convert_dsv41_gpu_inplace<true>(q, type, weights, n_experts, N, K);
}

struct Dsv41MoeDpasWorkspace {
    sycl::half* d_x_hf = nullptr;        // [max_m * E]
    sycl::half* d_act_hf = nullptr;      // [max_hits * FF]
    uint8_t*    d_meta = nullptr;        // packed device tile metadata + slot weights
    uint32_t*   d_luts = nullptr;
    const uint32_t* d_packed2b = nullptr;
    size_t meta_bytes = 0;
    bool packed_lut = true;
    bool ksplit = false;
    bool dec_ksplit = false;
    bool w22m = true;
    bool wgn16 = true;
    bool m16 = true;
    bool m16_all = true;
    // Wave-20W. SLM-A DownScale runs NT=2 (WG_N=8) on non-hybrid plans too, as
    // hybrid plans already do. 0-ULP; false restores the exact Wave-20V dispatch.
    // Card 4 cold-DRAM ABBA, 512 hits/64 experts: RC8 Down 1.12-1.29x (IQ1_M, IQ2_XXS, IQ2_XS).
    // WG_N=16 at RC8 and a double-buffered SLM A tile were 0-ULP but lost (W20W Track A).
    bool w20w_fast_pf = true;
    // Wave-21A GateUp NT=2 (opt-in false): Card 5 micro-ABBA won for IQ1_S/IQ2_XXS RC=8,
    // but live 6x B70 EP=6 prefill lost -0.6%..-0.9% from halving N-groups (18 -> 9),
    // so keep opt-in via B70_DSV41_W21A_GU_NT2=1 while default stays N_TILES=1.
    bool w21a_gu_nt2 = false;

    void apply_plan(const Dsv41Plan& p) noexcept {
        packed_lut = p.iq1_packed_lut;
        ksplit = p.moe_dpas_ksplit;
        dec_ksplit = p.moe_dpas_dec_ksplit;
        w22m = p.moe_dpas_w22m;
        wgn16 = p.moe_dpas_wgn16;
        m16 = p.moe_dpas_m16;
        m16_all = p.moe_dpas_m16_all;
        w20w_fast_pf = p.w20w_moe_pf;
        w21a_gu_nt2 = p.w21a_gu_nt2;
    }
    // Wave-25L Track A. M = 9..64 GateUp tile plans (set by the caller, never from env here):
    //   0 = exact Wave-25K dispatch;
    //   1 = Wave-20T uniform WG_K=4 GateUp (RC2/RC4/RC8) lifted past M <= 8 (caller passes use_slm_a=false);
    //   2 = hybrid: 1-2 hit tiles take the non-SLM-A RC2 WG_K=4 GateUp, the rest keep SLM-A (use_slm_a=true).
    // Modes 1/2 also make the planner split the <=2-row prefix at M = 9..64 (pack_dsv41_moe_meta split_wide).
    int s32_bw = 0;
    const uint32_t *d_iq2s_hf = nullptr, *d_iq2xs_hf = nullptr, *d_iq2xxs_hf = nullptr,
                   *d_iq1m_hf = nullptr, *d_iq3s_hf = nullptr, *d_iq3xxs_hf = nullptr;
    int max_m = 0, max_hits = 0, alloc_e = 0, alloc_ff = 0;
    mutable uint64_t meta_upload_gen = 0;

    template <uint32_t WType>
    const uint32_t* lut_for() const noexcept {
        if constexpr (WType == GGML_IQ2_S)        return d_iq2s_hf;
        else if constexpr (WType == GGML_IQ2_XS)  return d_iq2xs_hf;
        else if constexpr (WType == GGML_IQ2_XXS) return d_iq2xxs_hf;
        else if constexpr (WType == GGML_IQ1_S || WType == GGML_IQ1_M) return d_iq1m_hf;
        else if constexpr (WType == GGML_IQ3_S)   return d_iq3s_hf;
        else {
            static_assert(WType == GGML_IQ3_XXS);
            return d_iq3xxs_hf;
        }
    }

    size_t compute_total_bytes(int max_m_in, int max_hits_in, int E, int FF) {
        using namespace detail;
        if (max_m_in < 1 || max_hits_in < 1 || E <= 0 || (E % 256) != 0 || FF <= 0 || (FF % 256) != 0) {
            throw std::invalid_argument("Dsv41MoeDpasWorkspace::allocate: invalid dimensions");
        }
        const size_t x_elems    = checked_mul(static_cast<size_t>(max_m_in), static_cast<size_t>(E), "DSV41 ws overflow");
        const size_t act_elems  = checked_mul(static_cast<size_t>(max_hits_in), static_cast<size_t>(FF), "DSV41 ws overflow");
        const size_t x_bytes    = round_up_256(checked_mul(x_elems, sizeof(hf), "DSV41 ws overflow"));
        const size_t act_bytes  = round_up_256(checked_mul(act_elems, sizeof(hf), "DSV41 ws overflow"));
        // One tile per hit is the worst case, including every aligned array.
        meta_bytes = compute_meta_offsets(max_hits_in, 16).total;
        const size_t lut_bytes  = round_up_256(kTotalLutDw * sizeof(uint32_t));
        if (x_bytes > std::numeric_limits<size_t>::max() - act_bytes) throw std::invalid_argument("DSV41 ws overflow");
        size_t total = x_bytes + act_bytes;
        if (total > std::numeric_limits<size_t>::max() - meta_bytes) throw std::invalid_argument("DSV41 ws overflow");
        total += meta_bytes;
        if (total > std::numeric_limits<size_t>::max() - lut_bytes) throw std::invalid_argument("DSV41 ws overflow");
        total += lut_bytes;
        return total;
    }

    size_t allocate(std::nullptr_t, int max_m_in, int max_hits_in, int E = 5120, int FF = 2304) {
        return compute_total_bytes(max_m_in, max_hits_in, E, FF);
    }

    template <class DeviceCtx>
    size_t allocate(DeviceCtx* d, int max_m_in, int max_hits_in, int E = 5120, int FF = 2304) {
        using namespace detail;
        const size_t total = compute_total_bytes(max_m_in, max_hits_in, E, FF);
        if (!d) return total;
        const size_t x_elems    = checked_mul(static_cast<size_t>(max_m_in), static_cast<size_t>(E), "DSV41 ws overflow");
        const size_t act_elems  = checked_mul(static_cast<size_t>(max_hits_in), static_cast<size_t>(FF), "DSV41 ws overflow");

        d_x_hf   = d->template alloc_dev<hf>(x_elems);
        d_act_hf = d->template alloc_dev<hf>(act_elems);
        d_meta   = d->template alloc_dev<uint8_t>(meta_bytes);
        d_luts   = d->template alloc_dev<uint32_t>(kTotalLutDw);
        max_m    = max_m_in;
        max_hits = max_hits_in;
        alloc_e  = E;
        alloc_ff = FF;
        meta_upload_gen = 0;

        uint32_t* dst = d_luts;
        auto bind_lut = [&](const auto& arr) -> const uint32_t* {
            const uint32_t* p = dst;
            dst += arr.size();
            return p;
        };
        d_packed2b  = bind_lut(kIq1mPacked2b);
        d_iq2s_hf   = bind_lut(iq12_moe_dpas::iq2s_hf);
        d_iq2xs_hf  = bind_lut(iq12_moe_dpas::iq2xs_hf);
        d_iq2xxs_hf = bind_lut(iq12_moe_dpas::iq2xxs_hf);
        d_iq1m_hf   = bind_lut(iq12_moe_dpas::iq1m_hf);
        d_iq3s_hf   = bind_lut(iq3_moe_dpas::iq3s_hf);
        d_iq3xxs_hf = bind_lut(iq3_moe_dpas::iq3xxs_hf);

        auto lut_stage = std::make_unique<std::vector<uint32_t>>(kTotalLutDw);
        uint32_t* hp = lut_stage->data();
        auto copy_lut = [&](const auto& arr) {
            std::memcpy(hp, arr.data(), arr.size() * sizeof(uint32_t));
            hp += arr.size();
        };
        copy_lut(kIq1mPacked2b);
        copy_lut(iq12_moe_dpas::iq2s_hf);
        copy_lut(iq12_moe_dpas::iq2xs_hf);
        copy_lut(iq12_moe_dpas::iq2xxs_hf);
        copy_lut(iq12_moe_dpas::iq1m_hf);
        copy_lut(iq3_moe_dpas::iq3s_hf);
        copy_lut(iq3_moe_dpas::iq3xxs_hf);
        bool submitted = false;
        bool drained = false;
        try {
            d->q.memcpy(d_luts, lut_stage->data(), kTotalLutDw * sizeof(uint32_t));
            submitted = true;
            d->q.wait_and_throw();
            drained = true;
        } catch (...) {
            if (submitted && !drained) {
                // Retain the host staging buffer if DMA completion could not be confirmed.
                (void)lut_stage.release();
            }
            throw;
        }
        return total;
    }
};

struct Dsv41MoEDpasPreparedPlan {
    int n_hits = 0;
    int M = 0;
    int min_tok = 0;
    int max_tok = -1;
    int n_tiles = 0;
    int n_tiles_le2 = 0;  // Decode-only prefix of the <=4 bucket.
    int n_tiles_le4 = 0;
    int n_tiles_9to16 = 0;
    int stride() const noexcept { return n_tiles_9to16 ? 16 : 8; }
    bool use_inline = false;
    bool meta_uploaded = false;
    size_t meta_bytes = 0;
    const uint8_t* ws_meta = nullptr;
    uint64_t upload_gen = 0;
    detail::InlineGuMeta12 gu_inl{};
    detail::InlineDnMeta12 dn_inl{};
};

inline void launch_dsv41_pack_x_half(
    sycl::queue& q,
    const float* x_f32,
    hf* x_hf_out,
    size_t n_elems
) {
    if (!q.is_in_order() || !x_f32 || !x_hf_out ||
        !iq3_moe_dpas::aligned16(x_f32) || !iq3_moe_dpas::aligned16(x_hf_out) ||
        (n_elems % 4u) != 0 || n_elems == 0) {
        throw std::invalid_argument("launch_dsv41_pack_x_half: invalid argument or alignment");
    }
    detail::require_disjoint(x_hf_out, n_elems, x_f32, n_elems);
    const size_t n_vec = n_elems / 4u;
    constexpr size_t wg = 256u;
    const size_t groups = (n_vec + wg - 1u) / wg;
    auto ev_pack = q.parallel_for(
        sycl::nd_range<1>(groups * wg, wg),
        detail::Dsv41PackXHalfKernel{x_f32, x_hf_out, n_elems});
    ::b70::prof_emit(ev_pack);
}

inline constexpr int kMinM16Tiles = 12;
// Wave-20T RC8 K-split GateUp workgroup width (Card 4 ABBA, test_dsv41_w20t_moe_dec_ksplit_gpu).
inline constexpr int kDecRc8WgN = 4;
// Wave-25L Track A: largest M that the s32_bw tile plans (Dsv41MoeDpasWorkspace::s32_bw) apply to.
inline constexpr int kS32BwMaxM = 64;

// Card-5 repeated cold-DRAM ABBA: these RC8 pairs cleared 1.04x at both hit counts.
// RC4 regressed everywhere; all other RC8 pairs missed 1.04x at 512 hits on repeat.
template <uint32_t WT, int RC>
inline constexpr bool w21a_gu_nt2_promoted = RC == 8 &&
    (WT == GGML_IQ1_S || WT == GGML_IQ2_XXS);

// Wave-29H: pinned host stage of one rank's d_meta uploads (B70_DSV41_EP_PINNED_META), freed with its queue drained.
struct Dsv41PinnedMetaFree {
    sycl::queue* q = nullptr;
    void operator()(uint8_t* p) const noexcept {
        if (!p || !q) return;
        bool drained = false;
        try { q->wait_and_throw(); drained = true; } catch (...) {}
        if (!drained) {
            std::fprintf(stderr, "[dsv41_moe_dpas] WARN: skipping free of pinned d_meta stage after failed drain\n");
            return;
        }
        try { sycl::free(p, *q); } catch (...) {
            std::fprintf(stderr, "[dsv41_moe_dpas] WARN: sycl::free(pinned d_meta stage) failed\n");
        }
    }
};
using Dsv41PinnedMetaStage = dsv41_ep::detail::PinnedDoubleStage<sycl::event, Dsv41PinnedMetaFree>;
// One pinned buffer as pack_dsv41_moe_meta's stage: fixed size.
struct Dsv41PinnedMetaView {
    uint8_t* ptr = nullptr;
    size_t count = 0;
    uint8_t* data() const noexcept { return ptr; }
    void resize(size_t) const { throw std::invalid_argument("DSV41 pinned meta stage capacity exceeded"); }
};

// Host-only grouping, also exercised by the sanitizer test. Preserve original slot
// order within each expert, including experts that span several full tiles.
template <class Stage>
inline Dsv41MoEDpasPreparedPlan pack_dsv41_moe_meta(
    const dsv41_ep::EpRankHit* hits, int n_hits, int M, int n_local_experts,
    Stage& host_stage, bool allow_m16, bool split_small = false,
    bool split_wide = false
) {
    using namespace detail;
    if (!hits || n_hits < 1 || M < 1 || n_local_experts < 1)
        throw std::invalid_argument("pack_dsv41_moe_meta: invalid dimensions");
    std::array<int, 512> stack_head{};
    std::array<int, 512> stack_cnt{};
    std::array<int, 512 * dsv41_ep::kTopK> stack_next;
    std::vector<int> heap_head, heap_cnt, heap_next;
    int* head = nullptr;
    int* exp_cnt = nullptr;
    int* next = nullptr;
    if (n_local_experts <= 512) {
        stack_head.fill(-1);
        head = stack_head.data();
        exp_cnt = stack_cnt.data();
    } else {
        heap_head.assign(static_cast<size_t>(n_local_experts), -1);
        heap_cnt.assign(static_cast<size_t>(n_local_experts), 0);
        head = heap_head.data();
        exp_cnt = heap_cnt.data();
    }
    if (size_t(n_hits) <= stack_next.size()) {
        next = stack_next.data();
    } else {
        heap_next.resize(static_cast<size_t>(n_hits));
        next = heap_next.data();
    }

    int min_tok = M;
    int max_tok = -1;
    for (int j = n_hits - 1; j >= 0; --j) {
        const auto& h = hits[j];
        if (h.token_idx < 0 || h.token_idx >= M ||
            h.local_expert < 0 || h.local_expert >= n_local_experts ||
            !std::isfinite(h.weight)) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid EpRankHit");
        }
        if (h.token_idx < min_tok) min_tok = h.token_idx;
        if (h.token_idx > max_tok) max_tok = h.token_idx;
        next[j] = head[h.local_expert];
        head[h.local_expert] = j;
        ++exp_cnt[h.local_expert];
    }

    // Count full 16s and remainders of 9..15 first. If the third launch
    // would be too small, repartition all experts at 8, including long tails.
    int large = 0;
    if (allow_m16) {
        for (int le = 0; le < n_local_experts; ++le)
            large += exp_cnt[le] / 16 + (exp_cnt[le] % 16 > 8);
    }
    Dsv41MoEDpasPreparedPlan plan{};
    plan.n_tiles_9to16 = large >= kMinM16Tiles ? large : 0;
    const int stride = plan.stride();
    const bool prefix = (split_small && M <= 8) || (split_wide && M > 8 && M <= kS32BwMaxM);
    for (int le = 0; le < n_local_experts; ++le) {
        const int ec = exp_cnt[le];
        plan.n_tiles += ec / stride + (ec % stride != 0);
        if (ec % stride && ec % stride <= 4) {
            ++plan.n_tiles_le4;
            if (prefix && ec % stride <= 2) ++plan.n_tiles_le2;
        }
    }
    plan.n_hits = n_hits;
    plan.M = M;
    plan.min_tok = min_tok;
    plan.max_tok = max_tok;
    plan.use_inline = stride == 8 && plan.n_tiles <= kInlineMaxTiles &&
                      max_tok <= UINT16_MAX && n_local_experts <= UINT16_MAX;

    int le2_u = 0;
    int le4_u = plan.n_tiles_le2;
    int gt4_u = plan.n_tiles_le4;
    int gt8_u = plan.n_tiles - plan.n_tiles_9to16;
    auto next_tile = [&](int rows) {
        if (prefix && rows <= 2) return le2_u++;
        if (rows <= 4) return le4_u++;
        return rows <= 8 ? gt4_u++ : gt8_u++;
    };
    if (plan.use_inline) {
        for (int le = 0; le < n_local_experts; ++le) {
            int rem = exp_cnt[le];
            int j = head[le];
            while (j != -1) {
                const int expected_c = rem < 8 ? rem : 8;
                const int u = next_tile(expected_c);
                int c = 0;
                while (j != -1 && c < 8) {
                    const uint32_t tok = static_cast<uint32_t>(hits[j].token_idx);
                    const uint32_t slot = static_cast<uint32_t>(j);
                    plan.gu_inl.tok_slot[u * 8 + c] = (tok & 0xFFFFu) | (slot << 16u);
                    plan.dn_inl.slot[u * 8 + c] = static_cast<uint16_t>(slot);
                    plan.dn_inl.wt[u * 8 + c] = hits[j].weight;
                    j = next[j];
                    ++c;
                }
                const uint32_t ec = (static_cast<uint32_t>(le) & 0xFFFFu) | (static_cast<uint32_t>(c) << 16u);
                plan.gu_inl.exp_cnt[u] = ec;
                plan.dn_inl.exp_cnt[u] = ec;
                rem -= c;
            }
        }
    } else {
        const MetaOffsets mo = compute_meta_offsets(plan.n_tiles, stride);
        if (host_stage.count < mo.total || !host_stage.data()) {
            host_stage.resize(mo.total);
        }

        auto* h_exp  = reinterpret_cast<int32_t*>(host_stage.data() + mo.exp);
        auto* h_cnt  = reinterpret_cast<int32_t*>(host_stage.data() + mo.cnt);
        auto* h_tok  = reinterpret_cast<int32_t*>(host_stage.data() + mo.tok);
        auto* h_slot = reinterpret_cast<int32_t*>(host_stage.data() + mo.slot);
        auto* h_wt   = reinterpret_cast<float*>(host_stage.data() + mo.wt);

        for (int le = 0; le < n_local_experts; ++le) {
            int rem = exp_cnt[le];
            int j = head[le];
            while (j != -1) {
                const int expected_c = std::min(rem, stride);
                const int u = next_tile(expected_c);
                const size_t base = size_t(u) * stride;
                h_exp[u] = le;
                int c = 0;
                while (j != -1 && c < stride) {
                    h_tok[base + c]  = hits[j].token_idx;
                    h_slot[base + c] = j;
                    h_wt[base + c]   = hits[j].weight;
                    j = next[j];
                    ++c;
                }
                h_cnt[u] = c;
                for (int p = c; p < stride; ++p) {
                    h_tok[base + p]  = 0;
                    h_slot[base + p] = 0;
                    h_wt[base + p]   = 0.0f;
                }
                rem -= c;
            }
        }

        plan.meta_bytes = mo.total;
    }
    return plan;
}

template <class HostStage>
inline Dsv41MoEDpasPreparedPlan prepare_dsv41_routed_moe_dpas_meta(
    sycl::queue& q,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M, int n_local_experts,
    const Dsv41MoeDpasWorkspace& ws, HostStage& host_stage,
    bool async_upload = false, bool allow_m16 = false, Dsv41PinnedMetaStage* pinned = nullptr
) {
    if (!q.is_in_order() || ws.max_m < M || ws.max_hits < n_hits || !iq3_moe_dpas::aligned16(ws.d_meta))
        throw std::invalid_argument("prepare_dsv41_routed_moe_dpas_meta: invalid argument or alignment");
    // A pinned stage waits only for the copy that last read this buffer; d_meta itself is ordered by the in-order queue.
    const bool pin = pinned && pinned->ready() && pinned->bytes() >= ws.meta_bytes;
    Dsv41PinnedMetaView view{pin ? pinned->acquire() : nullptr, pin ? pinned->bytes() : 0};
    const auto pack = [&](auto& stage) {
        return pack_dsv41_moe_meta(hits, n_hits, M, n_local_experts, stage,
                                   allow_m16 && ws.packed_lut && ws.m16, ws.ksplit || ws.dec_ksplit,
                                   ws.s32_bw != 0);
    };
    auto plan = pin ? pack(view) : pack(host_stage);
    if (!plan.use_inline) {
        if (plan.meta_bytes > ws.meta_bytes) throw std::invalid_argument("DSV41 meta capacity exceeded");
        const uint64_t next_gen = ++ws.meta_upload_gen;
        if (pin) {
            sycl::event ev = q.memcpy(ws.d_meta, view.data(), plan.meta_bytes);
            pinned->commit(ev);
            if (!async_upload) {
                q.wait_and_throw();
            }
        } else {
            q.memcpy(ws.d_meta, host_stage.data(), plan.meta_bytes);
            if (!async_upload) {
                q.wait_and_throw();
            }
        }
        plan.meta_uploaded = true;
        plan.ws_meta = ws.d_meta;
        plan.upload_gen = next_gen;
    }
    return plan;
}

// out_gu_launches (optional, host only): number of GateUp kernel launches this call enqueued.
// When prepacked_x_hf is null, one FP32->FP16 packing event is emitted before GateUp; the next
// *out_gu_launches events are GateUp, and the remaining events are DownScale.
// Reset to 0 on entry, before the arguments are checked.
inline bool launch_dsv41_routed_moe_dpas_prepared(
    sycl::queue& q,
    uint32_t gu_type, const uint8_t* w_gate, const uint8_t* w_up,
    uint32_t dn_type, const uint8_t* w_down,
    const float* x, float* out, float* fallback_act_f32,
    const Dsv41MoEDpasPreparedPlan& plan,
    int n_local_experts, int FF, int E, float clamp_exp,
    const Dsv41MoeDpasWorkspace& ws,
    const hf* prepacked_x_hf = nullptr,
    bool use_slm_a = true,
    bool use_rc4 = true,
    hf* out_hf = nullptr,
    int* out_gu_launches = nullptr
) {
    using namespace detail;
    using iq3_moe_dpas::aligned16;
    if (out_gu_launches) *out_gu_launches = 0;

    const int n_hits = plan.n_hits;
    const int M = plan.M;
    const int min_tok = plan.min_tok;
    const int max_tok = plan.max_tok;
    const int n_tiles = plan.n_tiles;
    const int large = plan.n_tiles_9to16;
    const bool hybrid = large > 0;
    if (!q.is_in_order() || !is_dsv41_dpas_type(gu_type) ||
        n_hits < 1 || M < 1 || min_tok < 0 || max_tok < min_tok || max_tok >= M ||
        n_tiles < 1 || n_tiles > n_hits || large < 0 || large > n_tiles ||
        plan.n_tiles_le2 < 0 || plan.n_tiles_le2 > plan.n_tiles_le4 ||
        plan.n_tiles_le4 < 0 || plan.n_tiles_le4 > n_tiles - large || n_local_experts <= 0 ||
        (hybrid && (large < kMinM16Tiles || !ws.m16 || !ws.packed_lut ||
                    !supports_m16(gu_type, dn_type, use_slm_a, ws.m16_all))) ||
        (plan.use_inline && (hybrid || n_tiles > kInlineMaxTiles || n_hits > 8 * n_tiles)) ||
        FF <= 0 || (FF % 256) != 0 || E <= 0 || (E % 256) != 0 ||
        !(clamp_exp > 0.0f) || !std::isfinite(clamp_exp) ||
        ws.max_m < M || ws.max_hits < n_hits || ws.alloc_e != E || ws.alloc_ff != FF ||
        !aligned16(w_gate) || !aligned16(w_up) ||
        (prepacked_x_hf ? !aligned16(prepacked_x_hf) : (!aligned16(x) || !aligned16(ws.d_x_hf))) ||
        !aligned16(ws.d_act_hf) || !aligned16(ws.d_meta) || !aligned16(ws.d_luts)) {
        throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid argument or alignment");
    }
    const int n_tiles_le4 = use_rc4 ? plan.n_tiles_le4 : 0;

    const bool run_down = is_dsv41_dpas_type(dn_type);
    const bool fp16_out = out_hf != nullptr;
    size_t dn_exp_bytes = 0;
    if (run_down) {
        if (!aligned16(w_down) || !valid_down_output(out, out_hf)) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid w_down or out");
        }
    } else {
        if (out_hf || !aligned16(fallback_act_f32)) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid fallback_act_f32 or unexpected out_hf");
        }
    }

    const size_t x_elems = checked_mul(static_cast<size_t>(M), static_cast<size_t>(E), "DSV41 extent overflow");
    const size_t act_elems = checked_mul(static_cast<size_t>(n_hits), static_cast<size_t>(FF), "DSV41 extent overflow");
    const size_t out_elems = checked_mul(static_cast<size_t>(n_hits), static_cast<size_t>(E), "DSV41 extent overflow");
    const size_t gu_exp_bytes = checked_mul(
        checked_mul(static_cast<size_t>(E / 256), block_bytes(gu_type), "DSV41 bank overflow"),
        static_cast<size_t>(FF), "DSV41 bank overflow");
    const size_t gu_bank_bytes = checked_mul(static_cast<size_t>(n_local_experts), gu_exp_bytes, "DSV41 bank overflow");

    if (run_down) {
        dn_exp_bytes = checked_mul(
            checked_mul(static_cast<size_t>(FF / 256), block_bytes(dn_type), "DSV41 bank overflow"),
            static_cast<size_t>(E), "DSV41 bank overflow");
        const size_t dn_bank_bytes = checked_mul(static_cast<size_t>(n_local_experts), dn_exp_bytes, "DSV41 bank overflow");
        auto check_output = [&](auto* dst) {
            if (x) require_disjoint(dst, out_elems, x, x_elems);
            require_disjoint(dst, out_elems, w_gate, gu_bank_bytes);
            require_disjoint(dst, out_elems, w_up, gu_bank_bytes);
            require_disjoint(dst, out_elems, w_down, dn_bank_bytes);
            require_disjoint(dst, out_elems, prepacked_x_hf ? prepacked_x_hf : ws.d_x_hf, x_elems);
            require_disjoint(dst, out_elems, ws.d_act_hf, act_elems);
        };
        if (fp16_out) check_output(out_hf);
        else          check_output(out);
        if (prepacked_x_hf) require_disjoint(ws.d_act_hf, act_elems, prepacked_x_hf, x_elems);
    } else {
        if (x) require_disjoint(fallback_act_f32, act_elems, x, x_elems);
        require_disjoint(fallback_act_f32, act_elems, w_gate, gu_bank_bytes);
        require_disjoint(fallback_act_f32, act_elems, w_up, gu_bank_bytes);
        require_disjoint(fallback_act_f32, act_elems, prepacked_x_hf ? prepacked_x_hf : ws.d_x_hf, x_elems);
        require_disjoint(fallback_act_f32, act_elems, ws.d_act_hf, act_elems);
    }

    const int32_t* d_u_exp  = nullptr;
    const int32_t* d_u_cnt  = nullptr;
    const int32_t* d_u_tok  = nullptr;
    const int32_t* d_u_slot = nullptr;
    const float*   d_u_wt   = nullptr;
    if (!plan.use_inline) {
        if (!plan.meta_uploaded || plan.ws_meta != ws.d_meta || plan.upload_gen == 0 ||
            plan.upload_gen != ws.meta_upload_gen) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas_prepared: metadata not uploaded or stale");
        }
        const MetaOffsets mo = compute_meta_offsets(n_tiles, plan.stride());
        if (plan.meta_bytes != mo.total || mo.total > ws.meta_bytes)
            throw std::invalid_argument("DSV41 invalid metadata extent");
        d_u_exp  = reinterpret_cast<const int32_t*>(ws.d_meta + mo.exp);
        d_u_cnt  = reinterpret_cast<const int32_t*>(ws.d_meta + mo.cnt);
        d_u_tok  = reinterpret_cast<const int32_t*>(ws.d_meta + mo.tok);
        d_u_slot = reinterpret_cast<const int32_t*>(ws.d_meta + mo.slot);
        d_u_wt   = reinterpret_cast<const float*>(ws.d_meta + mo.wt);
    }

    // 1. Pack only the active token span [min_tok .. max_tok] FP32 inputs -> clamped FP16 in ws.d_x_hf
    // unless caller already supplied prepacked FP16 activations.
    const hf* x_hf_src = prepacked_x_hf;
    if (!x_hf_src) {
        const size_t span_off = static_cast<size_t>(min_tok) * static_cast<size_t>(E);
        const size_t span_elems = static_cast<size_t>(max_tok - min_tok + 1) * static_cast<size_t>(E);
        launch_dsv41_pack_x_half(q, x + span_off, ws.d_x_hf + span_off, span_elems);
        x_hf_src = ws.d_x_hf;
    }

    // The hybrid plan keeps small buckets and appends the 9..16 row bucket.
    const bool shape = E == 5120 && FF == 2304;
    const bool wgn16 = ws.wgn16 && shape && run_down && (M == 512 || (ws.m16_all && M == 256));
    // Wave-20T: dec covers every tile height; the RC2 prefix stays a pure bucket boundary.
    const bool s32_bw = ws.s32_bw != 0 && shape && run_down && M > 8 && M <= kS32BwMaxM;
    const bool dec = shape && !use_slm_a && run_down &&
                     ((ws.dec_ksplit && M <= 8) || (s32_bw && ws.s32_bw == 1));
    // Wave-25L hybrid: the <=2-row prefix runs non-SLM-A RC2 WG_K=4 GateUp, the rest keeps SLM-A.
    const int hyb_le2 = s32_bw && ws.s32_bw == 2 && use_slm_a ? plan.n_tiles_le2 : 0;
    const int small = !dec && ws.ksplit && shape && !use_slm_a && M <= 8 && run_down ? plan.n_tiles_le2 : 0;
    auto buckets = [&]<bool Wide>(auto launch, int first = 0) {
        const int end8 = n_tiles - large;
        if (n_tiles_le4 > first) launch.template operator()<4>(first, n_tiles_le4 - first);
        const int start8 = std::max(first, n_tiles_le4);
        if (end8 > start8) launch.template operator()<8>(start8, end8 - start8);
        if constexpr (Wide) {
            if (large) launch.template operator()<16>(end8, large);
        }
    };

    // 2. Gate + Up + Clamped SwiGLU -> ws.d_act_hf (or fallback_act_f32 when dn_type falls back).
    {
        const size_t exp_dw_gu = gu_exp_bytes / sizeof(uint32_t);
        auto launch_gu = [&]<uint32_t WT, bool ACT_OUT_FP32, int RC, bool SLM_A, bool Packed,
                             int WN = 8, int WK = 1, int NT = 1>(int offset, int count) {
            using Kernel = EsimdDsv41GateUpDpasKernel<WT, ACT_OUT_FP32, RC, SLM_A, Packed, WN, WK, NT>;
            const uint32_t* lut = Packed ? ws.d_packed2b : ws.lut_for<WT>();
            if (!aligned16(lut)) throw std::invalid_argument("launch_dsv41_routed_moe_dpas: null gate/up LUT");
            const size_t out_tiles = (static_cast<size_t>(FF / 16) + NT - 1u) / NT;
            const size_t groups = (out_tiles + Kernel::WG_N - 1u) / Kernel::WG_N;
            auto ev_gu = q.parallel_for(
                sycl::nd_range<2>({static_cast<size_t>(count), groups * Kernel::THREADS}, {1, Kernel::THREADS}),
                Kernel{reinterpret_cast<const uint32_t*>(w_gate), reinterpret_cast<const uint32_t*>(w_up),
                       x_hf_src, lut, d_u_exp, d_u_cnt, d_u_tok, d_u_slot, plan.gu_inl,
                       ws.d_act_hf, fallback_act_f32, exp_dw_gu, FF, E, clamp_exp, offset, plan.stride()});
            ::b70::prof_emit(ev_gu);
            if (out_gu_launches) ++*out_gu_launches;
        };
        auto dispatch_gu = [&]<uint32_t WT, bool ACT_OUT_FP32, bool SLM_A>() {
            // Only the experimental RC2 path needs the compressed IQ1 LUT on decode.
            int first = 0;
            if constexpr (SLM_A && !ACT_OUT_FP32) {
                if (hyb_le2 && (!is_iq1(WT) || ws.packed_lut)) {
                    launch_gu.template operator()<WT, false, 2, false, is_iq1(WT), 4, 4>(0, hyb_le2);
                    first = hyb_le2;
                }
            }
            if constexpr (!SLM_A && !ACT_OUT_FP32) {
                // IQ1 needs the 4 KiB packed LUT to fit the K-split partials in 32 KiB SLM.
                if (dec && (!is_iq1(WT) || ws.packed_lut)) {
                    constexpr bool P = is_iq1(WT);
                    const int le2 = plan.n_tiles_le2;
                    const int le4 = std::max(le2, n_tiles_le4);
                    if (le2) launch_gu.template operator()<WT, false, 2, false, P, 4, 4>(0, le2);
                    if (le4 > le2) launch_gu.template operator()<WT, false, 4, false, P, 4, 4>(le2, le4 - le2);
                    if (n_tiles > le4) launch_gu.template operator()<WT, false, 8, false, P, kDecRc8WgN, 4>(le4, n_tiles - le4);
                    return;
                }
            }
            if constexpr (!SLM_A && !ACT_OUT_FP32 && (WT == GGML_IQ1_M || WT == GGML_IQ2_XXS)) {
                if (small && (WT != GGML_IQ1_M || ws.packed_lut)) {
                    launch_gu.template operator()<WT, false, 2, false, WT == GGML_IQ1_M, 4, 4>(0, small);
                    first = small;
                }
            }
            if constexpr (SLM_A && is_iq1(WT)) {
                if (ws.packed_lut) {
                    buckets.template operator()<SLM_A>([&]<int RC>(int off, int count) {
                        if constexpr (RC == 16 && !ACT_OUT_FP32 && (WT == GGML_IQ1_M || m16_all_wgn16<WT>())) {
                            if (wgn16 && (WT == GGML_IQ1_M || ws.m16_all)) return launch_gu.template operator()<WT, false, RC, true, true, 16>(off, count);
                        }
                        if constexpr (w21a_gu_nt2_promoted<WT, RC>) {
                            if (ws.w21a_gu_nt2) return launch_gu.template operator()<WT, ACT_OUT_FP32, RC, SLM_A, true, 8, 1, 2>(off, count);
                        }
                        launch_gu.template operator()<WT, ACT_OUT_FP32, RC, SLM_A, true>(off, count);
                    }, first);
                    return;
                }
            }
            if constexpr (SLM_A && !is_iq1(WT)) {
                // Wave-20S: a hybrid plan only exists here when ws.m16_all accepted it.
                if (hybrid) {
                    buckets.template operator()<true>([&]<int RC>(int off, int count) {
                        if constexpr (RC == 16 && !ACT_OUT_FP32 && m16_all_wgn16<WT>()) {
                            if (wgn16) return launch_gu.template operator()<WT, false, RC, true, false, 16>(off, count);
                        }
                        if constexpr (w21a_gu_nt2_promoted<WT, RC>) {
                            if (ws.w21a_gu_nt2) return launch_gu.template operator()<WT, ACT_OUT_FP32, RC, true, false, 8, 1, 2>(off, count);
                        }
                        launch_gu.template operator()<WT, ACT_OUT_FP32, RC, true, false>(off, count);
                    }, first);
                    return;
                }
            }
            buckets.template operator()<false>([&]<int RC>(int off, int count) {
                if constexpr (SLM_A && !is_iq1(WT) && w21a_gu_nt2_promoted<WT, RC>) {
                    if (ws.w21a_gu_nt2) return launch_gu.template operator()<WT, ACT_OUT_FP32, RC, SLM_A, false, 8, 1, 2>(off, count);
                }
                launch_gu.template operator()<WT, ACT_OUT_FP32, RC, SLM_A, false>(off, count);
            }, first);
        };
        dispatch_dsv41_type(gu_type, [&]<uint32_t WT>() {
            if (run_down) {
                if (use_slm_a) dispatch_gu.template operator()<WT, false, true>();
                else           dispatch_gu.template operator()<WT, false, false>();
            } else {
                if (use_slm_a) dispatch_gu.template operator()<WT, true, true>();
                else           dispatch_gu.template operator()<WT, true, false>();
            }
        });
    }

    if (!run_down) {
        return false;
    }

    // 3. Down + fused slot weight scale -> FP32 or clamped FP16 at [slot * E + n0].
    {
        const size_t exp_dw_dn = dn_exp_bytes / sizeof(uint32_t);
        auto launch_dn = [&]<uint32_t WT, int RC, bool SLM_A, bool Packed, int NT>(int offset, int count) {
            const uint32_t* lut = Packed ? ws.d_packed2b : ws.lut_for<WT>();
            if (!aligned16(lut)) throw std::invalid_argument("launch_dsv41_routed_moe_dpas: null down LUT");
            auto submit = [&]<bool OUT_FP16, int WN = 8>() {
                using Kernel = EsimdDsv41DownScaleDpasKernel<WT, RC, SLM_A, Packed, NT, OUT_FP16, WN>;
                const size_t groups = (static_cast<size_t>(E / 16 / NT) + Kernel::WG_N - 1u) / Kernel::WG_N;
                auto ev_dn = q.parallel_for(
                    sycl::nd_range<2>({static_cast<size_t>(count), groups * Kernel::WG_N}, {1, Kernel::WG_N}),
                    Kernel{reinterpret_cast<const uint32_t*>(w_down), ws.d_act_hf, lut,
                           d_u_exp, d_u_cnt, d_u_slot, d_u_wt, plan.dn_inl, out,
                           exp_dw_dn, E, FF, offset, plan.stride(), out_hf});
                ::b70::prof_emit(ev_dn);
            };
            if constexpr (RC == 16 && SLM_A && (Packed || !is_iq1(WT)) &&
                          (WT == GGML_IQ1_M || m16_all_wgn16<WT>())) {
                if (wgn16 && (WT == GGML_IQ1_M || ws.m16_all)) {
                    if (fp16_out) return submit.template operator()<true, 16>();
                    return submit.template operator()<false, 16>();
                }
            }
            if (fp16_out) submit.template operator()<true>();
            else          submit.template operator()<false>();
        };
        auto dispatch_dn = [&]<uint32_t WT, bool SLM_A>() {
            if constexpr (SLM_A && is_iq1(WT)) {
                if (ws.packed_lut) {
                    if (hybrid) {
                        buckets.template operator()<true>([&]<int RC>(int off, int count) {
                            launch_dn.template operator()<WT, RC, true, true, 2>(off, count);
                        });
                        return;
                    }
                    buckets.template operator()<false>([&]<int RC>(int off, int count) {
                        if (ws.w20w_fast_pf) launch_dn.template operator()<WT, RC, true, true, 2>(off, count);
                        else                 launch_dn.template operator()<WT, RC, true, true, 1>(off, count);
                    });
                    return;
                }
            }
            if constexpr (SLM_A && !is_iq1(WT)) {
                if (hybrid) {
                    buckets.template operator()<true>([&]<int RC>(int off, int count) {
                        if constexpr (m16_all_nt2<WT>()) launch_dn.template operator()<WT, RC, true, false, 2>(off, count);
                        else                             launch_dn.template operator()<WT, RC, true, false, 1>(off, count);
                    });
                    return;
                }
                if (ws.w20w_fast_pf) {
                    buckets.template operator()<false>([&]<int RC>(int off, int count) {
                        launch_dn.template operator()<WT, RC, true, false, 2>(off, count);
                    });
                    return;
                }
            }
            buckets.template operator()<false>([&]<int RC>(int off, int count) {
                launch_dn.template operator()<WT, RC, SLM_A, false, 1>(off, count);
            }, 0);
        };
        dispatch_dsv41_type(dn_type, [&]<uint32_t WT>() {
            if (use_slm_a) dispatch_dn.template operator()<WT, true>();
            else           dispatch_dn.template operator()<WT, false>();
        });
    }

    return true;
}

template <class HostStage>
inline bool launch_dsv41_routed_moe_dpas(
    sycl::queue& q,
    uint32_t gu_type, const uint8_t* w_gate, const uint8_t* w_up,
    uint32_t dn_type, const uint8_t* w_down,
    const float* x, float* out, float* fallback_act_f32,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M,
    int n_local_experts, int FF, int E, float clamp_exp,
    const Dsv41MoeDpasWorkspace& ws,
    HostStage& host_stage,
    const hf* prepacked_x_hf = nullptr,
    bool use_slm_a = true,
    bool use_rc4 = true,
    hf* out_hf = nullptr,
    int* out_gu_launches = nullptr
) {
    const Dsv41MoEDpasPreparedPlan plan =
        prepare_dsv41_routed_moe_dpas_meta(q, hits, n_hits, M, n_local_experts, ws, host_stage,
                                          false, supports_m16(gu_type, dn_type, use_slm_a, ws.m16_all));
    return launch_dsv41_routed_moe_dpas_prepared(
        q, gu_type, w_gate, w_up, dn_type, w_down, x, out, fallback_act_f32,
        plan, n_local_experts, FF, E, clamp_exp, ws, prepacked_x_hf, use_slm_a, use_rc4, out_hf,
        out_gu_launches);
}

} // namespace b70::dsv41_moe_dpas
#endif // B70_SHARED_HOST_ONLY
