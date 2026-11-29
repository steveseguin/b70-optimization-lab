#pragma once
// xmx_moe_wide_v3.hpp: standalone R15 XFullWide ablations. Production engine.hpp and xmx_moe_wide_v2.hpp are untouched.
//   XFullWideV3<MODE, 1> SCALE4: incumbent joint_matrix arithmetic; one packed four-scale word per lane and weight stream,
//                                plus one-step 64-bit code lookahead (four code loads + one scale load per four steps).
//   XFullWideV3<MODE, 2> PPAIR_BI: incumbent fetch16t lookahead; Win #27 DecPP and direct SG16 BF16 DPAS builtins.
//   XFullWideV3<MODE, 3> COMB: SCALE4 and PPAIR_BI together.
// All arms: PF=1, NB=2, GRF=128, no SLM, no barriers, SEG=16 reset/fold order, three ordered input-part DPAS operations.
// Direct A component r is an SG16 block read of row r alone (rows are cols apart). C component r is that row's lane-column
// accumulator. Gate|up activates/splits live rows and writes +0 BF16 to every padded H plane; down stores live slots only.
//
// Host-only index/fetch helpers are shared with tools/test_wide_moe_v3.cpp. Define INK_WIDE_V3_HOST_ONLY to exclude SYCL.
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef INK_WIDE_V3_HOST_ONLY
#ifndef INK_WIDE_V2_HOST_ONLY
#define INK_WIDE_V2_HOST_ONLY 1
#define INK_W3_OWNED_V2_HOST_ONLY 1
#endif
#ifndef INK_NVFP4_DEC_HOST_ONLY
#define INK_NVFP4_DEC_HOST_ONLY 1
#define INK_W3_OWNED_NVD_HOST_ONLY 1
#endif
#endif
#include "xmx_moe_wide_v2.hpp"
#include "xmx_nvfp4_dec.hpp"
#ifdef INK_W3_OWNED_V2_HOST_ONLY
#undef INK_WIDE_V2_HOST_ONLY
#undef INK_W3_OWNED_V2_HOST_ONLY
#endif
#ifdef INK_W3_OWNED_NVD_HOST_ONLY
#undef INK_NVFP4_DEC_HOST_ONLY
#undef INK_W3_OWNED_NVD_HOST_ONLY
#endif

namespace ink::xw3 {
constexpr int SEG = xw2::SEG, TP = xw2::TP, NB = 2, GRF = 128;

// One 64-bit code word; unlike xm::fetch16t this does not read the scale byte.
inline uint64_t fetch_code1(const uint8_t *wb, int k, int ln) {
    const uint8_t *p = wb + xw2::code_off(k, ln);
#ifdef __SYCL_DEVICE_ONLY__
    return *reinterpret_cast<const uint64_t *>(p);
#else
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}
// The four scale bytes of the pass containing k. Passes are complete because xw2::pf_ok(steps, 1) requires steps % 4 == 0.
inline uint32_t fetch_scale4(const uint8_t *wb, int k, int ln) {
    const uint8_t *p = wb + xw2::scale_off(k & ~(TP - 1), ln);
#ifdef __SYCL_DEVICE_ONLY__
    return *reinterpret_cast<const uint32_t *>(p);
#else
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}
constexpr uint32_t scale4_byte(uint32_t packed, int k) { return (packed >> (8 * (k & (TP - 1)))) & 0xFFu; }
constexpr bool scale4_advance(int k, int steps) { return (k & (TP - 1)) == TP - 1 && k + 1 < steps; }
constexpr int scale4_loads(int steps) { return steps > 0 && steps % TP == 0 ? steps / TP : 0; }
constexpr int code_loads(int steps) { return steps > 0 ? steps + 1 : 0; } // incumbent's final repeated lookahead included
// Input part base + this offset is the SG16 block-read address for row r, step k; block lane q then reads halfword q.
constexpr size_t a_row_offset(int p0, int r, int cols, int k) { return (size_t)(p0 + r) * (size_t)cols + (size_t)16 * k; }
} // namespace ink::xw3

#ifndef INK_WIDE_V3_HOST_ONLY
#include <type_traits>

typedef short xw3_short2 __attribute__((ext_vector_type(2)));
typedef short xw3_short4 __attribute__((ext_vector_type(4)));
typedef short xw3_short8 __attribute__((ext_vector_type(8)));
typedef float xw3_float2 __attribute__((ext_vector_type(2)));
typedef float xw3_float4 __attribute__((ext_vector_type(4)));
typedef float xw3_float8 __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL xw3_float2 intel_sub_group_bf16_bf16_matrix_mad_k16(xw3_short2 a, nvd_int8 b, xw3_float2 acc);
SYCL_EXTERNAL xw3_float4 intel_sub_group_bf16_bf16_matrix_mad_k16(xw3_short4 a, nvd_int8 b, xw3_float4 acc);
SYCL_EXTERNAL xw3_float8 intel_sub_group_bf16_bf16_matrix_mad_k16(xw3_short8 a, nvd_int8 b, xw3_float8 acc);
#endif

namespace ink::xw3 {
namespace jm = sycl::ext::oneapi::experimental::matrix;
namespace xm = ink::xm;
using bf = sycl::ext::oneapi::bfloat16;
using PP = nvd::DecPP<nvd::DevOps>;

template <int M> struct AType;
template <> struct AType<1> { using T = short; };
template <> struct AType<2> { using T = xw3_short2; };
template <> struct AType<4> { using T = xw3_short4; };
template <> struct AType<8> { using T = xw3_short8; };
template <int M> struct FType;
template <> struct FType<1> { using T = float; };
template <> struct FType<2> { using T = xw3_float2; };
template <> struct FType<4> { using T = xw3_float4; };
template <> struct FType<8> { using T = xw3_float8; };
template <int M> using AVec = typename AType<M>::T;
template <int M> using FVec = typename FType<M>::T;
template <int M, class V> inline auto get_elem(const V &v, int r) {
    if constexpr (M == 1) return v;
    else return v[r];
}
template <int M, class V, class X> inline void set_elem(V &v, int r, X x) {
    if constexpr (M == 1) v = x;
    else v[r] = x;
}

template <int M> inline FVec<M> zero_acc() {
    FVec<M> v{};
#pragma unroll
    for (int r = 0; r < M; ++r) set_elem<M>(v, r, 0.0f);
    return v;
}
// M=1/2/4/8 map to the four proven SG16 builtins. Host compilation only satisfies the compiler; kernels never run there.
template <int M> inline FVec<M> dpas_m(AVec<M> a, nvd_int8 b, FVec<M> acc) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (M == 1) return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
    else if constexpr (M == 2) return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
    else if constexpr (M == 4) return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
    else if constexpr (M == 8) return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
#else
    (void)a; (void)b;
    return acc;
#endif
}
inline short block_a(const uint16_t *p) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(p);
    return (short)__spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated());
#else
    return (short)p[0];
#endif
}
template <int M> inline AVec<M> load_a_rows(const uint16_t *p, int cols) {
    AVec<M> a{};
#pragma unroll
    for (int r = 0; r < M; ++r) set_elem<M>(a, r, block_a(p + (size_t)r * cols));
    return a;
}
template <int M> inline AVec<M> load_a_jm(sycl::sub_group sg, const uint16_t *p, int cols) {
    if constexpr (M == 1) {
        return block_a(p);
    } else {
        using JA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, M, 16, jm::layout::row_major>;
        JA x;
        jm::joint_matrix_load(sg, x,
                              sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                  reinterpret_cast<const bf *>(p)),
                              cols);
        short t[M] = {};
        int e = 0;
        jm::joint_matrix_apply(sg, x, [&](bf &y) {
            if (e < M) t[e] = sycl::bit_cast<short>(y);
            ++e;
        });
        AVec<M> a{};
#pragma unroll
        for (int r = 0; r < M; ++r) set_elem<M>(a, r, t[r]);
        return a;
    }
}

// ARM 2: source-equivalent incumbent one-step Raw lookahead.
struct RawLookahead {
    xm::Raw r0, r1, n0, n1;
    void init(const uint8_t *w0, const uint8_t *w1, int ln) {
        r0 = xm::fetch16t(w0, 0, ln); r1 = xm::fetch16t(w1, 0, ln);
    }
    void next(int kn, const uint8_t *w0, const uint8_t *w1, int ln) {
        n0 = xm::fetch16t(w0, kn, ln); n1 = xm::fetch16t(w1, kn, ln);
    }
    xm::Raw cur0(int) const { return r0; }
    xm::Raw cur1(int) const { return r1; }
    void advance(int, int, const uint8_t *, const uint8_t *, int) { r0 = n0; r1 = n1; }
};
// ARM 1/3: code lookahead plus one packed scale word per stream. The next scale is loaded only after the current Raw has
// extracted its byte. The last step repeats its code lookahead but has no next scale and never reads at k == steps.
struct ScaleLookahead {
    uint64_t c0, c1, n0, n1;
    uint32_t s0, s1;
    void init(const uint8_t *w0, const uint8_t *w1, int ln) {
        c0 = fetch_code1(w0, 0, ln); c1 = fetch_code1(w1, 0, ln);
        s0 = fetch_scale4(w0, 0, ln); s1 = fetch_scale4(w1, 0, ln);
    }
    void next(int kn, const uint8_t *w0, const uint8_t *w1, int ln) {
        n0 = fetch_code1(w0, kn, ln); n1 = fetch_code1(w1, kn, ln);
    }
    xm::Raw cur0(int k) const { return xm::Raw{c0, scale4_byte(s0, k)}; }
    xm::Raw cur1(int k) const { return xm::Raw{c1, scale4_byte(s1, k)}; }
    void advance(int k, int steps, const uint8_t *w0, const uint8_t *w1, int ln) {
        c0 = n0; c1 = n1;
        if (scale4_advance(k, steps)) { s0 = fetch_scale4(w0, k + 1, ln); s1 = fetch_scale4(w1, k + 1, ln); }
    }
};

template <int MODE, int ARM> struct XFullWideV3 {
    static_assert(MODE == 0 || MODE == 1, "xw3::XFullWideV3: gate|up (0) or down (1)");
    static_assert(ARM >= 1 && ARM <= 5, "xw3::XFullWideV3: SCALE4=1, PPAIR_BI=2, COMB=3, COMB_ABR3=4, COMB_M12=5");
    const uint8_t *W; size_t estride; int cols, nff;
    xw::Plan w; const int32_t *slots;
    const uint16_t *P; size_t pp;
    xm::ActOp op; uint16_t *Hp; size_t hpp; float *Y; int ldy;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    // ARM 1 (all M) or ARM 5 (M>=4): incumbent's joint_matrix body with only its weight fetch changed to SCALE4.
    template <int M> void body_jm(sycl::sub_group sg, int ln, const uint8_t *w0, const uint8_t *w1, int u, int t) const {
        static_assert(ARM == 1 || ARM == 5, "body_jm is SCALE4 or COMB_M12");
        using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16>;
        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, M, 16, jm::layout::row_major>;
        using B = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        auto gp = [](const bf *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); };
        const int steps = cols / 16, p0 = w.cp0[t];
        ScaleLookahead f; f.init(w0, w1, ln);
        C c1_0, c23_0, tot_0, c1_1, c23_1, tot_1;
        B rb_0, rb_1;
        jm::joint_matrix_fill(sg, tot_0, 0.0f); jm::joint_matrix_fill(sg, tot_1, 0.0f);
        jm::joint_matrix_fill(sg, rb_0, bf(0.0f)); jm::joint_matrix_fill(sg, rb_1, bf(0.0f));
        const bf *pa = reinterpret_cast<const bf *>(P) + (size_t)p0 * cols;
        for (int k0 = 0; k0 < steps; k0 += SEG) {
            const int ns = sycl::min(SEG, steps - k0);
            jm::joint_matrix_fill(sg, c1_0, 0.0f); jm::joint_matrix_fill(sg, c23_0, 0.0f);
            jm::joint_matrix_fill(sg, c1_1, 0.0f); jm::joint_matrix_fill(sg, c23_1, 0.0f);
            for (int b = 0; b < ns; ++b) {
                const int kb = k0 + b, kn = xw2::fk_next(kb, 1, steps);
                f.next(kn, w0, w1, ln);
                const xm::Raw r0 = f.cur0(kb), r1 = f.cur1(kb);
                {
                    float v[16]; xm::decode_vals(r0, v); int e = 0;
                    jm::joint_matrix_apply(sg, rb_0, [&](bf &x) { x = sycl::bit_cast<bf>((uint16_t)(sycl::bit_cast<uint32_t>(v[e]) >> 16)); ++e; });
                }
                {
                    float v[16]; xm::decode_vals(r1, v); int e = 0;
                    jm::joint_matrix_apply(sg, rb_1, [&](bf &x) { x = sycl::bit_cast<bf>((uint16_t)(sycl::bit_cast<uint32_t>(v[e]) >> 16)); ++e; });
                }
                f.advance(kb, steps, w0, w1, ln);
                A x0, x1, x2;
                const bf *pk = pa + (size_t)kb * 16;
                jm::joint_matrix_load(sg, x0, gp(pk), cols);
                jm::joint_matrix_load(sg, x1, gp(pk + pp), cols);
                jm::joint_matrix_load(sg, x2, gp(pk + 2 * pp), cols);
                jm::joint_matrix_mad(sg, c1_0, x0, rb_0, c1_0);
                jm::joint_matrix_mad(sg, c23_0, x1, rb_0, c23_0);
                jm::joint_matrix_mad(sg, c23_0, x2, rb_0, c23_0);
                jm::joint_matrix_mad(sg, c1_1, x0, rb_1, c1_1);
                jm::joint_matrix_mad(sg, c23_1, x1, rb_1, c23_1);
                jm::joint_matrix_mad(sg, c23_1, x2, rb_1, c23_1);
            }
            jm::joint_matrix_apply(sg, c1_0, c23_0, [](float &x, float &y) { x = x + y; });
            jm::joint_matrix_apply(sg, tot_0, c1_0, [](float &x, float &y) { x = x + y; });
            jm::joint_matrix_apply(sg, c1_1, c23_1, [](float &x, float &y) { x = x + y; });
            jm::joint_matrix_apply(sg, tot_1, c1_1, [](float &x, float &y) { x = x + y; });
        }
        const int cnt = w.cn[t];
        if constexpr (MODE == 0) {
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[w.cexp[t]] : 1.0f, beta = op.beta, lb = op.lb;
            jm::joint_matrix_apply(sg, tot_0, tot_1, [=](float &x, float &y) { x = xm::act(x, y, es, sc, beta, lb); });
            float hv[M]; int e = 0;
            jm::joint_matrix_apply(sg, tot_0, [&](float &x) { hv[e] = x; ++e; });
            uint16_t *ho = Hp + (size_t)p0 * nff + xw2::fk_col(0, 2, u, 0) + ln;
#pragma unroll
            for (int r = 0; r < M; ++r) {
                uint16_t *o = ho + (size_t)r * nff;
                if (r < cnt) split3_store(hv[r], o, hpp);
                else { o[0] = 0; o[hpp] = 0; o[2 * hpp] = 0; }
            }
        } else {
            const int s0 = w.cs0[t];
            {
                float yv[M]; int e = 0;
                jm::joint_matrix_apply(sg, tot_0, [&](float &x) { yv[e] = x; ++e; });
                const int col = xw2::fk_col(1, 2, u, 0) + ln;
#pragma unroll
                for (int r = 0; r < M; ++r) if (r < cnt) Y[(size_t)slots[s0 + r] * ldy + col] = yv[r];
            }
            {
                float yv[M]; int e = 0;
                jm::joint_matrix_apply(sg, tot_1, [&](float &x) { yv[e] = x; ++e; });
                const int col = xw2::fk_col(1, 2, u, 1) + ln;
#pragma unroll
                for (int r = 0; r < M; ++r) if (r < cnt) Y[(size_t)slots[s0 + r] * ldy + col] = yv[r];
            }
        }
    }

    // ARM 2/3/4/5: packed PPAIR B operands and direct M-row DPAS. ARM 4 uses 2D joint_matrix_load for M>=4 (abr3).
    template <int M> void body_bi(sycl::sub_group sg, int ln, const uint8_t *w0, const uint8_t *w1, int u, int t) const {
        static_assert(ARM >= 2 && ARM <= 5, "body_bi is PPAIR_BI, COMB, COMB_ABR3, or COMB_M12");
        using Fetch = std::conditional_t<ARM == 2, RawLookahead, ScaleLookahead>;
        constexpr bool USE_JM_A = (ARM == 4 && M >= 4);
        const int steps = cols / 16, p0 = w.cp0[t];
        Fetch f; f.init(w0, w1, ln);
        FVec<M> tot_0 = zero_acc<M>(), tot_1 = zero_acc<M>();
        const uint16_t *pa = P + (size_t)p0 * cols;
        for (int k0 = 0; k0 < steps; k0 += SEG) {
            const int ns = sycl::min(SEG, steps - k0);
            FVec<M> c1_0 = zero_acc<M>(), c23_0 = zero_acc<M>(), c1_1 = zero_acc<M>(), c23_1 = zero_acc<M>();
            for (int b = 0; b < ns; ++b) {
                const int kb = k0 + b, kn = xw2::fk_next(kb, 1, steps);
                f.next(kn, w0, w1, ln);
                const xm::Raw r0 = f.cur0(kb), r1 = f.cur1(kb);
                const nvd_int8 b0 = nvd::b_operand<PP>(r0), b1 = nvd::b_operand<PP>(r1);
                f.advance(kb, steps, w0, w1, ln);
                const uint16_t *pk = pa + (size_t)kb * 16;
                const AVec<M> x0 = USE_JM_A ? load_a_jm<M>(sg, pk, cols) : load_a_rows<M>(pk, cols);
                const AVec<M> x1 = USE_JM_A ? load_a_jm<M>(sg, pk + pp, cols) : load_a_rows<M>(pk + pp, cols);
                const AVec<M> x2 = USE_JM_A ? load_a_jm<M>(sg, pk + 2 * pp, cols) : load_a_rows<M>(pk + 2 * pp, cols);
                c1_0 = dpas_m<M>(x0, b0, c1_0);
                c23_0 = dpas_m<M>(x1, b0, c23_0);
                c23_0 = dpas_m<M>(x2, b0, c23_0);
                c1_1 = dpas_m<M>(x0, b1, c1_1);
                c23_1 = dpas_m<M>(x1, b1, c23_1);
                c23_1 = dpas_m<M>(x2, b1, c23_1);
            }
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float s0 = get_elem<M>(c1_0, r) + get_elem<M>(c23_0, r);
                set_elem<M>(tot_0, r, get_elem<M>(tot_0, r) + s0);
                const float s1 = get_elem<M>(c1_1, r) + get_elem<M>(c23_1, r);
                set_elem<M>(tot_1, r, get_elem<M>(tot_1, r) + s1);
            }
        }
        const int cnt = w.cn[t];
        if constexpr (MODE == 0) {
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[w.cexp[t]] : 1.0f;
            uint16_t *ho = Hp + (size_t)p0 * nff + xw2::fk_col(0, 2, u, 0) + ln;
#pragma unroll
            for (int r = 0; r < M; ++r) {
                uint16_t *o = ho + (size_t)r * nff;
                if (r < cnt) split3_store(xm::act(get_elem<M>(tot_0, r), get_elem<M>(tot_1, r), es, sc, op.beta, op.lb), o, hpp);
                else { o[0] = 0; o[hpp] = 0; o[2 * hpp] = 0; }
            }
        } else {
            const int s0 = w.cs0[t];
#pragma unroll
            for (int r = 0; r < M; ++r) if (r < cnt) {
                Y[(size_t)slots[s0 + r] * ldy + xw2::fk_col(1, 2, u, 0) + ln] = get_elem<M>(tot_0, r);
                Y[(size_t)slots[s0 + r] * ldy + xw2::fk_col(1, 2, u, 1) + ln] = get_elem<M>(tot_1, r);
            }
        }
    }

    template <int M> void body(sycl::sub_group sg, int ln, const uint8_t *w0, const uint8_t *w1, int u, int t) const {
        if constexpr (ARM == 1 || (ARM == 5 && M >= 4)) body_jm<M>(sg, ln, w0, w1, u, t);
        else body_bi<M>(sg, ln, w0, w1, u, t);
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        if (t >= w.count[xw::C_CHUNKS]) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int u = (int)it.get_group(1) * xw2::SR + sgi, steps = cols / 16, cnt = w.cn[t];
        const uint8_t *We = W + (size_t)w.cexp[t] * estride;
        const uint8_t *w0 = We + (size_t)xw2::fk_block(MODE, 2, nff, u, 0) * steps * xw2::TB;
        const uint8_t *w1 = We + (size_t)xw2::fk_block(MODE, 2, nff, u, 1) * steps * xw2::TB;
        if (cnt <= 1) body<1>(sg, ln, w0, w1, u, t);
        else if (cnt <= 2) body<2>(sg, ln, w0, w1, u, t);
        else if (cnt <= 4) body<4>(sg, ln, w0, w1, u, t);
        else body<8>(sg, ln, w0, w1, u, t);
    }
};

template <int ARM> inline sycl::event full_wide_gu(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, xw::Plan w,
                                                    int chmax, const uint16_t *P, size_t pp, int prs, xm::ActOp op, uint16_t *Hp, size_t hpp) {
    if (!xw2::fk_gu_shape_ok(1, W, estride, cols, nff, w, chmax, P, pp, prs, Hp, hpp) ||
        (ARM >= 2 && !nvd::a_ok(P, pp, cols)))
        throw std::runtime_error("xw3::full_wide_gu: shapes, pointers, strides or A alignment");
    const size_t width = (size_t)xw2::fk_units(0, 2, nff, 0) * 16;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)chmax, width), sycl::range<2>(1, xw2::SR * 16)),
                          XFullWideV3<0, ARM>{W, estride, cols, nff, w, nullptr, P, pp, op, Hp, hpp, nullptr, 0});
}
template <int ARM> inline sycl::event full_wide_dn(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int rows, xw::Plan w,
                                                    int chmax, const int32_t *slots, const uint16_t *Hp, size_t hpp, int prs, float *Y, int ldy) {
    if (!xw2::fk_dn_shape_ok(1, 2, W, estride, cols, rows, w, chmax, slots, Hp, hpp, prs, Y, ldy) ||
        (ARM >= 2 && !nvd::a_ok(Hp, hpp, cols)))
        throw std::runtime_error("xw3::full_wide_dn: shapes, pointers, strides or A alignment");
    const size_t width = (size_t)xw2::fk_units(1, 2, cols, rows) * 16;
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)chmax, width), sycl::range<2>(1, xw2::SR * 16)),
                          XFullWideV3<1, ARM>{W, estride, cols, cols, w, slots, Hp, hpp, xm::ActOp{nullptr, 0.0f, 0.0f}, nullptr, 0, Y, ldy});
}
} // namespace ink::xw3
#endif // INK_WIDE_V3_HOST_ONLY
