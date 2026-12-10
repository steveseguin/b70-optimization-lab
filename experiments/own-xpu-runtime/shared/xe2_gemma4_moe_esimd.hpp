#pragma once
// Raw Q8_0 Gemma 4 routed FFN for single-token decode and M=2..5 verify.
// Eight expert slots share one ordered down reduction per token.
#include "device.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <stdexcept>

namespace b70::gemma4_moe_esimd {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

// Strict OpenCL tanh on Xe2. The operation order and polynomial coefficients
// follow the Intel Graphics Compiler 2.43.9 lowering of __spirv_ocl_tanh(float)
// inside MoeGateUpActScalarKernel<Q8_0, true> on bmg_g31.
// VC may contract scalar products across an ordinary add even with contraction
// disabled at the C++ frontend. Keep this add as an explicit single ISA op.
SYCL_ESIMD_FUNCTION inline float add_rounded(float a, float b) {
#ifdef __SYCL_DEVICE_ONLY__
    float sum;
    asm("add (M1, 1) %0 %1 %2"
        : "=rw"(sum) : "rw"(a), "rw"(b));
    return sum;
#else
    return a + b;
#endif
}

SYCL_ESIMD_FUNCTION inline float gelu_tanh_argument(float g) {
    return 0.7978845608028654f * add_rounded(g, 0.044715f * g * g * g);
}

SYCL_ESIMD_FUNCTION inline float tanh_exp_polynomial(float r) {
    float p = add_rounded(0x1.a0d2cep-13f * r, 0x1.6e879cp-10f);
    p = add_rounded(r * p, 0x1.111210p-7f);
    p = add_rounded(r * p, 0x1.555382p-5f);
    p = add_rounded(r * p, 0x1.555554p-3f);
    return add_rounded(r * p, 0.5f);
}

SYCL_ESIMD_FUNCTION inline float incumbent_tanh(float x) {
    const uint32_t abs_bits = sycl::bit_cast<uint32_t>(x) & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return sycl::bit_cast<float>(0x7fffffffu);
    const float a = sycl::bit_cast<float>(abs_bits);
    if (a < 0x1.e3cf40p-11f) return x;
    if (a < 0x1.596a4ep-2f) {
        const float x2 = x * x;
        const float x3 = x2 * x;
        const float x5 = x2 * x3;
        const float sinh = add_rounded(add_rounded(x3 * 0x1.555556p-3f, x5 * 0x1.111112p-7f), x);
        const float p = tanh_exp_polynomial(a);
        const float exponential = add_rounded(add_rounded(a, a * (a * p)), 1.0f);
        const float cosh = add_rounded(exponential * 0.25f, es::inv(exponential * 4.0f)) * 2.0f;
        return sinh * es::inv(cosh);
    }
    if (a < 0x1.30fc18p+4f) {
        const float z = x * 2.0f;
        const float n = es::floor<float>(add_rounded(z * 0x1.715476p+0f, 0.5f));
        float r = __builtin_fmaf(n, -0x1.62e400p-1f, z);
        r = __builtin_fmaf(n, -0x1.7f7d1cp-20f, r);
        const float p = tanh_exp_polynomial(r);
        const float exponential = es::exp2(n) * add_rounded(add_rounded(r, (r * r) * p), 1.0f);
        const float num = add_rounded(exponential, -1.0f);
        const float den = add_rounded(exponential, 1.0f);
        return num == den ? 1.0f : num * es::inv(den);
    }
    return x > 0.0f ? 1.0f : -1.0f;
}

using Acc = es::simd<float, 16>;
using Input = es::simd<float, 32>;

// Match the scalar subgroup's two signed bytes per lane and one scaled FMA.
SYCL_ESIMD_FUNCTION inline Acc accumulate(Acc acc, es::simd<int8_t, 32> bytes,
                                         uint16_t bits, Input x) {
    Input weights(bytes);
    Input products = weights * x;
    Acc pairs = products.select<16, 2>(0) + products.select<16, 2>(1);
    const float scale = static_cast<float>(sycl::bit_cast<sycl::half>(bits));
    return esx::fma(pairs, Acc(scale), acc);
}

// Two adjacent 34-byte blocks occupy exactly seventeen dwords. The caller
// selects this load for dword-aligned weights with an even block count.
SYCL_ESIMD_FUNCTION inline void pair_dot(const uint8_t* ptr, Input x0, Input x1, Acc& acc) {
    const auto* words = reinterpret_cast<const uint32_t*>(ptr);
    es::simd<uint32_t, 17> raw;
    raw.select<16, 1>(0) = es::block_load<uint32_t, 16>(words, es::properties{es::alignment<4>});
    raw[16] = words[16];
    auto bytes = raw.bit_cast_view<int8_t>();
    auto halves = raw.bit_cast_view<uint16_t>();
    acc = accumulate(acc, bytes.select<32, 1>(2).read(), halves[0], x0);
    acc = accumulate(acc, bytes.select<32, 1>(36).read(), halves[17], x1);
}

SYCL_ESIMD_FUNCTION inline void single_dot(const uint8_t* ptr, Input x, Acc& acc) {
    es::simd<uint16_t, 16> packed = es::block_load<uint16_t, 16>(
        reinterpret_cast<const uint16_t*>(ptr + 2), es::properties{es::alignment<2>});
    acc = accumulate(acc, packed.bit_cast_view<int8_t>().read(),
                     *reinterpret_cast<const uint16_t*>(ptr), x);
}

// Eight packed blocks need one 256-byte load and one 16-byte tail.
SYCL_ESIMD_FUNCTION inline void octet_dot(const uint8_t* ptr, const Input (&xs)[8], Acc& acc) {
    const auto* words = reinterpret_cast<const uint32_t*>(ptr);
    es::simd<uint32_t, 68> raw;
    constexpr auto a4 = es::properties{es::alignment<4>};
    raw.select<64, 1>(0) = es::block_load<uint32_t, 64>(words, a4);
    raw.select<4, 1>(64) = es::block_load<uint32_t, 4>(words + 64, a4);
    auto bytes = raw.bit_cast_view<int8_t>();
    auto halves = raw.bit_cast_view<uint16_t>();
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        acc = accumulate(acc, bytes.select<32, 1>(34 * i + 2).read(), halves[17 * i], xs[i]);
}

SYCL_ESIMD_FUNCTION inline void dual_octet_dot(const uint8_t* ptr, const Input (&x0)[8],
                                               const Input (&x1)[8], Acc& a0, Acc& a1) {
    const auto* words = reinterpret_cast<const uint32_t*>(ptr);
    es::simd<uint32_t, 68> raw;
    constexpr auto a4 = es::properties{es::alignment<4>};
    raw.select<64, 1>(0) = es::block_load<uint32_t, 64>(words, a4);
    raw.select<4, 1>(64) = es::block_load<uint32_t, 4>(words + 64, a4);
    auto bytes = raw.bit_cast_view<int8_t>();
    auto halves = raw.bit_cast_view<uint16_t>();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto packed = bytes.select<32, 1>(34 * i + 2).read();
        const uint16_t scale = halves[17 * i];
        a0 = accumulate(a0, packed, scale, x0[i]);
        a1 = accumulate(a1, packed, scale, x1[i]);
    }
}

SYCL_ESIMD_FUNCTION inline void dual_pair_dot(const uint8_t* ptr, Input x00, Input x01,
                                              Input x10, Input x11, Acc& a0, Acc& a1) {
    const auto* words = reinterpret_cast<const uint32_t*>(ptr);
    es::simd<uint32_t, 17> raw;
    raw.select<16, 1>(0) = es::block_load<uint32_t, 16>(words, es::properties{es::alignment<4>});
    raw[16] = words[16];
    auto bytes = raw.bit_cast_view<int8_t>();
    auto halves = raw.bit_cast_view<uint16_t>();
    const auto packed0 = bytes.select<32, 1>(2).read();
    const auto packed1 = bytes.select<32, 1>(36).read();
    a0 = accumulate(a0, packed0, halves[0], x00);
    a0 = accumulate(a0, packed1, halves[17], x01);
    a1 = accumulate(a1, packed0, halves[0], x10);
    a1 = accumulate(a1, packed1, halves[17], x11);
}

SYCL_ESIMD_FUNCTION inline void dual_single_dot(const uint8_t* ptr, Input x0, Input x1,
                                                Acc& a0, Acc& a1) {
    es::simd<uint16_t, 16> packed = es::block_load<uint16_t, 16>(
        reinterpret_cast<const uint16_t*>(ptr + 2), es::properties{es::alignment<2>});
    const auto bytes = packed.bit_cast_view<int8_t>().read();
    const uint16_t scale = *reinterpret_cast<const uint16_t*>(ptr);
    a0 = accumulate(a0, bytes, scale, x0);
    a1 = accumulate(a1, bytes, scale, x1);
}

template <int Rows, bool Target>
struct Gemma4MoeGateUpGeGluQ8EsimdKernel {
    const uint8_t* gu;
    const float* x;
    const int32_t* ids;
    float* act;
    int embedding, hidden, experts;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int E = Target ? 2816 : embedding, F = Target ? 704 : hidden;
        const size_t start = it.get_global_linear_id() * Rows;
        const size_t slot = start / F;
        const int eid = ids[slot];
        if (static_cast<unsigned>(eid) >= static_cast<unsigned>(experts)) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) act[start + r] = 0.0f;
            return;
        }
        const int blocks = E / 32;
        const size_t rb = size_t(blocks) * 34;
        const size_t plane = size_t(F) * rb;
        const uint8_t* gate = gu + size_t(eid) * 2 * plane + (start % F) * rb;
        Acc g[Rows], u[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            g[r] = 0.0f;
            u[r] = 0.0f;
        }
        if (Target || ((blocks & 1) == 0 && !(reinterpret_cast<uintptr_t>(gu) & 3u))) {
            int b = 0;
            for (; b + 8 <= blocks; b += 8) {
                Input xs[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    xs[i] = es::block_load<float, 32>(x + (b + i) * 32);
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const uint8_t* p = gate + r * rb + size_t(b) * 34;
                    octet_dot(p, xs, g[r]);
                    octet_dot(p + plane, xs, u[r]);
                }
            }
            for (; b < blocks; b += 2) {
                const Input x0 = es::block_load<float, 32>(x + b * 32);
                const Input x1 = es::block_load<float, 32>(x + b * 32 + 32);
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const uint8_t* p = gate + r * rb + size_t(b) * 34;
                    pair_dot(p, x0, x1, g[r]);
                    pair_dot(p + plane, x0, x1, u[r]);
                }
            }
        } else {
            for (int b = 0; b < blocks; ++b) {
                const Input xb = es::block_load<float, 32>(x + b * 32);
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const uint8_t* p = gate + r * rb + size_t(b) * 34;
                    single_dot(p, xb, g[r]);
                    single_dot(p + plane, xb, u[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float gv = es::reduce<float>(g[r], std::plus<>{});
            const float uv = es::reduce<float>(u[r], std::plus<>{});
            act[start + r] = 0.5f * gv * (1.0f + incumbent_tanh(gelu_tanh_argument(gv))) * uv;
        }
    }
};

template <bool Target>
struct Gemma4MoeDownQ8EsimdKernel {
    const uint8_t* down;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    int embedding, hidden, experts;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int E = Target ? 2816 : embedding, F = Target ? 704 : hidden;
        es::slm_init(256);
        const size_t row0 = it.get_group(0) * 8;
        const int slot = it.get_local_linear_id();
        const int blocks = F / 32;
        const size_t rb = size_t(blocks) * 34;
        const int eid = ids[slot];
        const bool active = static_cast<unsigned>(eid) < static_cast<unsigned>(experts);
        const uint8_t* base = down + (size_t(active ? eid : 0) * E + row0) * rb;
        const float* x = act + size_t(slot) * F;
        Acc acc[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        if (active) {
            if (Target || ((blocks & 1) == 0 && !(reinterpret_cast<uintptr_t>(down) & 3u))) {
                int b = 0;
                for (; b + 8 <= blocks; b += 8) {
                    Input xs[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        xs[i] = es::block_load<float, 32>(x + (b + i) * 32);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        octet_dot(base + r * rb + size_t(b) * 34, xs, acc[r]);
                }
                for (; b < blocks; b += 2) {
                    const Input x0 = es::block_load<float, 32>(x + b * 32);
                    const Input x1 = es::block_load<float, 32>(x + b * 32 + 32);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        pair_dot(base + r * rb + size_t(b) * 34, x0, x1, acc[r]);
                }
            } else {
                for (int b = 0; b < blocks; ++b) {
                    const Input xb = es::block_load<float, 32>(x + b * 32);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        single_dot(base + r * rb + size_t(b) * 34, xb, acc[r]);
                }
            }
        }
        es::simd<float, 8> dots;
        #pragma unroll
        for (int r = 0; r < 8; ++r) dots[r] = es::reduce<float>(acc[r], std::plus<>{});
        // Each thread writes one expert column. After the barrier it owns one row.
        es::slm_scatter<float, 8>((es::simd<uint32_t, 8>(0, 8) + uint32_t(slot)) * 4u, dots);
        es::barrier();
        dots = es::slm_block_load<float, 8>(slot * 32u);
        const auto weights = es::block_load<float, 8>(wts);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (static_cast<unsigned>(ids[j]) < static_cast<unsigned>(experts))
                sum = __builtin_fmaf(float(weights[j]), float(dots[j]), sum);
        }
        out[row0 + slot] = sum;
    }
};

// Multi-token verify groups repeated experts without device scratch. Each first
// occurrence computes matching rows in pairs, sharing each weight load while
// preserving the incumbent per-row accumulation and ordered down reduction.
template <int Rows, bool Target>
struct Gemma4MoeGateUpGeGluQ8MultiEsimdKernel {
    const uint8_t* gu;
    const float* x;
    const int32_t* ids;
    float* act;
    int embedding, hidden, experts;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int E = Target ? 2816 : embedding, F = Target ? 704 : hidden;
        const size_t index = it.get_global_linear_id();
        const int pair = index / F;
        const int f = index % F;
        const int eid = ids[pair];
        float* dst = act + index;
        if (static_cast<unsigned>(eid) >= static_cast<unsigned>(experts)) {
            *dst = 0.0f;
            return;
        }
        for (int p = 0; p < pair; ++p)
            if (ids[p] == eid) return;
        const int blocks = E / 32;
        const size_t rb = size_t(blocks) * 34;
        const size_t plane = size_t(F) * rb;
        const uint8_t* gate = gu + size_t(eid) * 2 * plane + f * rb;
        for (int q = pair; q < Rows * 8; ++q) {
            if (ids[q] != eid) continue;
            const int q0 = q;
            int q2 = q + 1;
            while (q2 < Rows * 8 && ids[q2] != eid) ++q2;
            const float* src0 = x + (q / 8) * E;
            Acc g0 = 0.0f, u0 = 0.0f;
            if (q2 < Rows * 8) {
                const float* src1 = x + (q2 / 8) * E;
                Acc g1 = 0.0f, u1 = 0.0f;
                if (Target || ((blocks & 1) == 0 && !(reinterpret_cast<uintptr_t>(gu) & 3u))) {
                    int b = 0;
                    for (; b + 8 <= blocks; b += 8) {
                        Input xs0[8], xs1[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            xs0[i] = es::block_load<float, 32>(src0 + (b + i) * 32);
                            xs1[i] = es::block_load<float, 32>(src1 + (b + i) * 32);
                        }
                        dual_octet_dot(gate + size_t(b) * 34, xs0, xs1, g0, g1);
                        dual_octet_dot(gate + plane + size_t(b) * 34, xs0, xs1, u0, u1);
                    }
                    for (; b < blocks; b += 2) {
                        const Input x00 = es::block_load<float, 32>(src0 + b * 32);
                        const Input x01 = es::block_load<float, 32>(src0 + b * 32 + 32);
                        const Input x10 = es::block_load<float, 32>(src1 + b * 32);
                        const Input x11 = es::block_load<float, 32>(src1 + b * 32 + 32);
                        dual_pair_dot(gate + size_t(b) * 34, x00, x01, x10, x11, g0, g1);
                        dual_pair_dot(gate + plane + size_t(b) * 34, x00, x01, x10, x11, u0, u1);
                    }
                } else {
                    for (int b = 0; b < blocks; ++b) {
                        const Input xb0 = es::block_load<float, 32>(src0 + b * 32);
                        const Input xb1 = es::block_load<float, 32>(src1 + b * 32);
                        dual_single_dot(gate + size_t(b) * 34, xb0, xb1, g0, g1);
                        dual_single_dot(gate + plane + size_t(b) * 34, xb0, xb1, u0, u1);
                    }
                }
                const float gv = es::reduce<float>(g1, std::plus<>{});
                const float uv = es::reduce<float>(u1, std::plus<>{});
                act[q2 * F + f] = 0.5f * gv * (1.0f + incumbent_tanh(gelu_tanh_argument(gv))) * uv;
                q = q2;
            } else {
                if (Target || ((blocks & 1) == 0 && !(reinterpret_cast<uintptr_t>(gu) & 3u))) {
                    int b = 0;
                    for (; b + 8 <= blocks; b += 8) {
                        Input xs[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                            xs[i] = es::block_load<float, 32>(src0 + (b + i) * 32);
                        octet_dot(gate + size_t(b) * 34, xs, g0);
                        octet_dot(gate + plane + size_t(b) * 34, xs, u0);
                    }
                    for (; b < blocks; b += 2) {
                        const Input x0 = es::block_load<float, 32>(src0 + b * 32);
                        const Input x1 = es::block_load<float, 32>(src0 + b * 32 + 32);
                        pair_dot(gate + size_t(b) * 34, x0, x1, g0);
                        pair_dot(gate + plane + size_t(b) * 34, x0, x1, u0);
                    }
                } else {
                    for (int b = 0; b < blocks; ++b) {
                        const Input xb = es::block_load<float, 32>(src0 + b * 32);
                        single_dot(gate + size_t(b) * 34, xb, g0);
                        single_dot(gate + plane + size_t(b) * 34, xb, u0);
                    }
                }
            }
            const float gv = es::reduce<float>(g0, std::plus<>{});
            const float uv = es::reduce<float>(u0, std::plus<>{});
            act[q0 * F + f] = 0.5f * gv * (1.0f + incumbent_tanh(gelu_tanh_argument(gv))) * uv;
        }
    }
};

template <int Rows, bool Target>
struct Gemma4MoeDownQ8MultiEsimdKernel {
    const uint8_t* down;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    int embedding, hidden, experts;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int E = Target ? 2816 : embedding, F = Target ? 704 : hidden;
        constexpr int pairs = Rows * 8;
        es::slm_init(pairs * 32);
        const size_t row0 = size_t(it.get_group(0)) * 8;
        const int lane = it.get_local_linear_id();
        const int blocks = F / 32;
        const size_t rb = size_t(blocks) * 34;
        #pragma unroll
        for (int pair = lane; pair < pairs; pair += 8) {
            const int eid = ids[pair];
            const bool active = static_cast<unsigned>(eid) < static_cast<unsigned>(experts);
            bool duplicate = false;
            if (active) {
                #pragma unroll
                for (int p = 0; p < pairs; ++p) {
                    if (p >= pair) break;
                    duplicate |= ids[p] == eid;
                }
            }
            if (duplicate) continue;
            const uint8_t* base = down + (size_t(active ? eid : 0) * E + row0) * rb;
            for (int q = pair; q < pairs; ++q) {
                if (active ? ids[q] != eid : q != pair) continue;
                const int q0 = q;
                int q2 = q + 1;
                if (active)
                    while (q2 < pairs && ids[q2] != eid) ++q2;
                else
                    q2 = pairs;
                const float* x0 = act + size_t(q) * F;
                if (q2 < pairs) {
                    const float* x1 = act + size_t(q2) * F;
                    es::simd<float, 8> dots0, dots1;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        Acc acc0 = 0.0f, acc1 = 0.0f;
                        const uint8_t* weights = base + r * rb;
                        if (Target || ((blocks & 1) == 0 && !(reinterpret_cast<uintptr_t>(down) & 3u))) {
                            int b = 0;
                            for (; b + 8 <= blocks; b += 8) {
                                Input xs0[8], xs1[8];
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    xs0[i] = es::block_load<float, 32>(x0 + (b + i) * 32);
                                    xs1[i] = es::block_load<float, 32>(x1 + (b + i) * 32);
                                }
                                dual_octet_dot(weights + size_t(b) * 34, xs0, xs1, acc0, acc1);
                            }
                            for (; b < blocks; b += 2) {
                                const Input x00 = es::block_load<float, 32>(x0 + b * 32);
                                const Input x01 = es::block_load<float, 32>(x0 + b * 32 + 32);
                                const Input x10 = es::block_load<float, 32>(x1 + b * 32);
                                const Input x11 = es::block_load<float, 32>(x1 + b * 32 + 32);
                                dual_pair_dot(weights + size_t(b) * 34, x00, x01, x10, x11, acc0, acc1);
                            }
                        } else {
                            for (int b = 0; b < blocks; ++b) {
                                const Input xb0 = es::block_load<float, 32>(x0 + b * 32);
                                const Input xb1 = es::block_load<float, 32>(x1 + b * 32);
                                dual_single_dot(weights + size_t(b) * 34, xb0, xb1, acc0, acc1);
                            }
                        }
                        dots0[r] = es::reduce<float>(acc0, std::plus<>{});
                        dots1[r] = es::reduce<float>(acc1, std::plus<>{});
                    }
                    es::slm_scatter<float, 8>(
                        (es::simd<uint32_t, 8>(0, 8) + uint32_t((q0 / 8) * 64 + q0 % 8)) * 4u, dots0);
                    es::slm_scatter<float, 8>(
                        (es::simd<uint32_t, 8>(0, 8) + uint32_t((q2 / 8) * 64 + q2 % 8)) * 4u, dots1);
                    q = q2;
                } else {
                    Acc acc[8];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
                    if (active) {
                        if (Target || ((blocks & 1) == 0 && !(reinterpret_cast<uintptr_t>(down) & 3u))) {
                            int b = 0;
                            for (; b + 8 <= blocks; b += 8) {
                                Input xs[8];
                                #pragma unroll
                                for (int i = 0; i < 8; ++i)
                                    xs[i] = es::block_load<float, 32>(x0 + (b + i) * 32);
                                #pragma unroll
                                for (int r = 0; r < 8; ++r)
                                    octet_dot(base + r * rb + size_t(b) * 34, xs, acc[r]);
                            }
                            for (; b < blocks; b += 2) {
                                const Input xb0 = es::block_load<float, 32>(x0 + b * 32);
                                const Input xb1 = es::block_load<float, 32>(x0 + b * 32 + 32);
                                #pragma unroll
                                for (int r = 0; r < 8; ++r)
                                    pair_dot(base + r * rb + size_t(b) * 34, xb0, xb1, acc[r]);
                            }
                        } else {
                            for (int b = 0; b < blocks; ++b) {
                                const Input xb = es::block_load<float, 32>(x0 + b * 32);
                                #pragma unroll
                                for (int r = 0; r < 8; ++r)
                                    single_dot(base + r * rb + size_t(b) * 34, xb, acc[r]);
                            }
                        }
                    }
                    es::simd<float, 8> dots0;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) dots0[r] = es::reduce<float>(acc[r], std::plus<>{});
                    es::slm_scatter<float, 8>(
                        (es::simd<uint32_t, 8>(0, 8) + uint32_t((q / 8) * 64 + q % 8)) * 4u, dots0);
                    continue;
                }
            }
        }
        es::barrier();
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const auto dots = es::slm_block_load<float, 8>((m * 64 + lane * 8) * 4u);
            const auto weights = es::block_load<float, 8>(wts + m * 8);
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (static_cast<unsigned>(ids[m * 8 + j]) < static_cast<unsigned>(experts))
                    sum = __builtin_fmaf(float(weights[j]), float(dots[j]), sum);
            }
            out[size_t(m) * E + row0 + lane] = sum;
        }
    }
};

// BF16 uses the same paired-product accumulation as Q8_0, without scales or
// integer unpacking. A pair of 32-element rows is one 128-byte weight load.
SYCL_ESIMD_FUNCTION inline Input bf16_input(es::simd<uint16_t, 32> packed) {
    es::simd<uint32_t, 32> wide = es::simd<uint32_t, 32>(packed) << 16;
    return wide.bit_cast_view<float>().read();
}

SYCL_ESIMD_FUNCTION inline Acc accumulate_bf16(Acc acc, Input weights, Input x) {
    Input products = weights * x;
    const Acc pairs = products.select<16, 2>(0) + products.select<16, 2>(1);
    return acc + pairs;
}

SYCL_ESIMD_FUNCTION inline void pair_bf16_dot(const uint16_t* ptr, Input x0, Input x1, Acc& acc) {
    auto raw = es::block_load<uint16_t, 64>(ptr, es::properties{es::alignment<16>});
    acc = accumulate_bf16(acc, bf16_input(raw.select<32, 1>(0).read()), x0);
    acc = accumulate_bf16(acc, bf16_input(raw.select<32, 1>(32).read()), x1);
}

SYCL_ESIMD_FUNCTION inline void single_bf16_dot(const uint16_t* ptr, Input x, Acc& acc) {
    const auto raw = es::block_load<uint16_t, 32>(ptr, es::properties{es::alignment<16>});
    acc = accumulate_bf16(acc, bf16_input(raw), x);
}

SYCL_ESIMD_FUNCTION inline void dual_pair_bf16_dot(const uint16_t* ptr, Input x00, Input x01,
                                                   Input x10, Input x11, Acc& a0, Acc& a1) {
    auto raw = es::block_load<uint16_t, 64>(ptr, es::properties{es::alignment<16>});
    const Input w0 = bf16_input(raw.select<32, 1>(0).read());
    const Input w1 = bf16_input(raw.select<32, 1>(32).read());
    a0 = accumulate_bf16(a0, w0, x00);
    a0 = accumulate_bf16(a0, w1, x01);
    a1 = accumulate_bf16(a1, w0, x10);
    a1 = accumulate_bf16(a1, w1, x11);
}

SYCL_ESIMD_FUNCTION inline void dual_single_bf16_dot(const uint16_t* ptr, Input x0, Input x1,
                                                     Acc& a0, Acc& a1) {
    const auto raw = es::block_load<uint16_t, 32>(ptr, es::properties{es::alignment<16>});
    const Input w = bf16_input(raw);
    a0 = accumulate_bf16(a0, w, x0);
    a1 = accumulate_bf16(a1, w, x1);
}

template <int Rows>
struct Gemma4MoeGateUpGeGluBf16MultiEsimdKernel {
    const uint16_t* gu;
    const float* x;
    const int32_t* ids;
    float* act;
    int embedding, hidden, experts;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t index = it.get_global_linear_id();
        const int pair = index / hidden;
        const int f = index % hidden;
        const int eid = ids[pair];
        float* dst = act + index;
        if (static_cast<unsigned>(eid) >= static_cast<unsigned>(experts)) {
            *dst = 0.0f;
            return;
        }
        for (int p = 0; p < pair; ++p)
            if (ids[p] == eid) return;
        const int blocks = embedding / 32;
        const size_t rb = size_t(embedding) * 2;
        const size_t plane = size_t(hidden) * rb;
        const uint16_t* gate = gu + size_t(eid) * 2 * plane / 2 + size_t(f) * embedding;
        for (int q = pair; q < Rows * 8; ++q) {
            if (ids[q] != eid) continue;
            const int q0 = q;
            int q2 = q + 1;
            while (q2 < Rows * 8 && ids[q2] != eid) ++q2;
            const float* src0 = x + (q / 8) * embedding;
            Acc g0 = 0.0f, u0 = 0.0f;
            if (q2 < Rows * 8) {
                const float* src1 = x + (q2 / 8) * embedding;
                Acc g1 = 0.0f, u1 = 0.0f;
                int b = 0;
                for (; b + 2 <= blocks; b += 2) {
                    const Input x00 = es::block_load<float, 32>(src0 + b * 32);
                    const Input x01 = es::block_load<float, 32>(src0 + b * 32 + 32);
                    const Input x10 = es::block_load<float, 32>(src1 + b * 32);
                    const Input x11 = es::block_load<float, 32>(src1 + b * 32 + 32);
                    dual_pair_bf16_dot(gate + size_t(b) * 32, x00, x01, x10, x11, g0, g1);
                    dual_pair_bf16_dot(gate + plane / 2 + size_t(b) * 32, x00, x01, x10, x11, u0, u1);
                }
                if (b < blocks) {
                    const Input xb0 = es::block_load<float, 32>(src0 + b * 32);
                    const Input xb1 = es::block_load<float, 32>(src1 + b * 32);
                    dual_single_bf16_dot(gate + size_t(b) * 32, xb0, xb1, g0, g1);
                    dual_single_bf16_dot(gate + plane / 2 + size_t(b) * 32, xb0, xb1, u0, u1);
                }
                const float gv = es::reduce<float>(g1, std::plus<>{});
                const float uv = es::reduce<float>(u1, std::plus<>{});
                act[q2 * hidden + f] = 0.5f * gv * (1.0f + incumbent_tanh(gelu_tanh_argument(gv))) * uv;
                q = q2;
            } else {
                int b = 0;
                for (; b + 2 <= blocks; b += 2) {
                    const Input x0 = es::block_load<float, 32>(src0 + b * 32);
                    const Input x1 = es::block_load<float, 32>(src0 + b * 32 + 32);
                    pair_bf16_dot(gate + size_t(b) * 32, x0, x1, g0);
                    pair_bf16_dot(gate + plane / 2 + size_t(b) * 32, x0, x1, u0);
                }
                if (b < blocks) {
                    const Input xb = es::block_load<float, 32>(src0 + b * 32);
                    single_bf16_dot(gate + size_t(b) * 32, xb, g0);
                    single_bf16_dot(gate + plane / 2 + size_t(b) * 32, xb, u0);
                }
            }
            const float gv = es::reduce<float>(g0, std::plus<>{});
            const float uv = es::reduce<float>(u0, std::plus<>{});
            act[q0 * hidden + f] = 0.5f * gv * (1.0f + incumbent_tanh(gelu_tanh_argument(gv))) * uv;
        }
    }
};

template <int Rows>
struct Gemma4MoeDownBf16MultiEsimdKernel {
    const uint16_t* down;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    int embedding, hidden, experts;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int pairs = Rows * 8;
        es::slm_init(pairs * 32);
        const size_t row0 = size_t(it.get_group(0)) * 8;
        const int lane = it.get_local_linear_id();
        const int blocks = hidden / 32;
        #pragma unroll
        for (int pair = lane; pair < pairs; pair += 8) {
            const int eid = ids[pair];
            const bool active = static_cast<unsigned>(eid) < static_cast<unsigned>(experts);
            bool duplicate = false;
            if (active) {
                #pragma unroll
                for (int p = 0; p < pairs; ++p) {
                    if (p >= pair) break;
                    duplicate |= ids[p] == eid;
                }
            }
            if (duplicate) continue;
            const uint16_t* base = down + (size_t(active ? eid : 0) * embedding + row0) * hidden;
            for (int q = pair; q < pairs; ++q) {
                if (active ? ids[q] != eid : q != pair) continue;
                const int q0 = q;
                int q2 = q + 1;
                if (active)
                    while (q2 < pairs && ids[q2] != eid) ++q2;
                else
                    q2 = pairs;
                const float* x0 = act + size_t(q) * hidden;
                if (q2 < pairs) {
                    const float* x1 = act + size_t(q2) * hidden;
                    es::simd<float, 8> dots0, dots1;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        Acc acc0 = 0.0f, acc1 = 0.0f;
                        const uint16_t* weights = base + r * hidden;
                        int b = 0;
                        for (; b + 2 <= blocks; b += 2) {
                            const Input x00 = es::block_load<float, 32>(x0 + b * 32);
                            const Input x01 = es::block_load<float, 32>(x0 + b * 32 + 32);
                            const Input x10 = es::block_load<float, 32>(x1 + b * 32);
                            const Input x11 = es::block_load<float, 32>(x1 + b * 32 + 32);
                            dual_pair_bf16_dot(weights + size_t(b) * 32, x00, x01, x10, x11, acc0, acc1);
                        }
                        if (b < blocks) {
                            const Input xb0 = es::block_load<float, 32>(x0 + b * 32);
                            const Input xb1 = es::block_load<float, 32>(x1 + b * 32);
                            dual_single_bf16_dot(weights + size_t(b) * 32, xb0, xb1, acc0, acc1);
                        }
                        dots0[r] = es::reduce<float>(acc0, std::plus<>{});
                        dots1[r] = es::reduce<float>(acc1, std::plus<>{});
                    }
                    es::slm_scatter<float, 8>(
                        (es::simd<uint32_t, 8>(0, 8) + uint32_t((q0 / 8) * 64 + q0 % 8)) * 4u, dots0);
                    es::slm_scatter<float, 8>(
                        (es::simd<uint32_t, 8>(0, 8) + uint32_t((q2 / 8) * 64 + q2 % 8)) * 4u, dots1);
                    q = q2;
                } else {
                    Acc acc[8];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
                    if (active) {
                        int b = 0;
                        for (; b + 2 <= blocks; b += 2) {
                            const Input xb0 = es::block_load<float, 32>(x0 + b * 32);
                            const Input xb1 = es::block_load<float, 32>(x0 + b * 32 + 32);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                pair_bf16_dot(base + r * hidden + size_t(b) * 32, xb0, xb1, acc[r]);
                        }
                        if (b < blocks) {
                            const Input xb = es::block_load<float, 32>(x0 + b * 32);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                single_bf16_dot(base + r * hidden + size_t(b) * 32, xb, acc[r]);
                        }
                    }
                    es::simd<float, 8> dots0;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) dots0[r] = es::reduce<float>(acc[r], std::plus<>{});
                    es::slm_scatter<float, 8>(
                        (es::simd<uint32_t, 8>(0, 8) + uint32_t((q / 8) * 64 + q % 8)) * 4u, dots0);
                    continue;
                }
            }
        }
        es::barrier();
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const auto dots = es::slm_block_load<float, 8>((m * 64 + lane * 8) * 4u);
            const auto weights = es::block_load<float, 8>(wts + m * 8);
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (static_cast<unsigned>(ids[m * 8 + j]) < static_cast<unsigned>(experts))
                    sum = __builtin_fmaf(float(weights[j]), float(dots[j]), sum);
            }
            out[size_t(m) * embedding + row0 + lane] = sum;
        }
    }
};

template <int Rows>
inline void launch_bf16(sycl::queue& q, const uint16_t* gu, const uint16_t* down,
                        const float* x, const int32_t* ids, const float* wts,
                        float* act, float* out, int E, int F, int experts = 128) {
    static_assert(Rows >= 1 && Rows <= 5);
    if (!q.is_in_order() || !gu || !down || !x || !ids || !wts || !act || !out ||
        E <= 0 || F <= 0 || experts <= 0 || (E % 32) || (F % 32) ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(down)) & 15u))
        throw std::invalid_argument("Gemma4 BF16 ESIMD MoE requires an in-order queue, 16-byte aligned buffers, and 32-element dimensions");
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(Rows) * 8 * F, 16),
        Gemma4MoeGateUpGeGluBf16MultiEsimdKernel<Rows>{gu, x, ids, act, E, F, experts}));
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(E), 8),
        Gemma4MoeDownBf16MultiEsimdKernel<Rows>{down, act, ids, wts, out, E, F, experts}));
}

inline void launch_bf16_m(sycl::queue& q, const uint16_t* gu, const uint16_t* down,
                          const float* x, const int32_t* ids, const float* wts,
                          float* act, float* out, int E, int F, int M, int experts = 128) {
    switch (M) {
        case 1: launch_bf16<1>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 2: launch_bf16<2>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 3: launch_bf16<3>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 4: launch_bf16<4>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 5: launch_bf16<5>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        default: throw std::invalid_argument("Gemma4 BF16 ESIMD MoE supports M in [1, 5]");
    }
}

inline void launch_bf16_m(sycl::queue& q, const uint8_t* gu, const uint8_t* down,
                          const float* x, const int32_t* ids, const float* wts,
                          float* act, float* out, int E, int F, int M, int experts = 128) {
    if (((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(down)) & 15u) != 0)
        throw std::invalid_argument("Gemma4 BF16 ESIMD MoE requires 16-byte aligned weight pointers");
    launch_bf16_m(q, reinterpret_cast<const uint16_t*>(gu), reinterpret_cast<const uint16_t*>(down),
                  x, ids, wts, act, out, E, F, M, experts);
}

template <int Rows>
inline void launch(sycl::queue& q, const uint8_t* gu, const uint8_t* down,
                   const float* x, const int32_t* ids, const float* wts,
                   float* act, float* out, int E, int F, int experts = 128) {
    static_assert(Rows >= 1 && Rows <= 5);
    if (!q.is_in_order() || !gu || !down || !x || !ids || !wts || !act || !out ||
        E <= 0 || F <= 0 || experts <= 0 || (E % 32) || (F % 32) ||
        ((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(down)) & 1u))
        throw std::invalid_argument("Gemma4 ESIMD MoE requires an in-order queue, valid aligned buffers, and Q8 block dimensions");
    auto run = [&]<bool Target>() {
        if constexpr (Rows == 1) {
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(8) * F, 16),
                Gemma4MoeGateUpGeGluQ8EsimdKernel<1, Target>{gu, x, ids, act, E, F, experts}));
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(E), 8),
                Gemma4MoeDownQ8EsimdKernel<Target>{down, act, ids, wts, out, E, F, experts}));
        } else {
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(Rows) * 8 * F, 16),
                Gemma4MoeGateUpGeGluQ8MultiEsimdKernel<Rows, Target>{gu, x, ids, act, E, F, experts}));
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(E), 8),
                Gemma4MoeDownQ8MultiEsimdKernel<Rows, Target>{down, act, ids, wts, out, E, F, experts}));
        }
    };
    if (E == 2816 && F == 704 && !((reinterpret_cast<uintptr_t>(gu) | reinterpret_cast<uintptr_t>(down)) & 3u))
        run.template operator()<true>();
    else
        run.template operator()<false>();
}

inline void launch_m(sycl::queue& q, const uint8_t* gu, const uint8_t* down,
                     const float* x, const int32_t* ids, const float* wts,
                     float* act, float* out, int E, int F, int M, int experts = 128) {
    switch (M) {
        case 1: launch<1>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 2: launch<2>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 3: launch<3>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 4: launch<4>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        case 5: launch<5>(q, gu, down, x, ids, wts, act, out, E, F, experts); break;
        default: throw std::invalid_argument("Gemma4 ESIMD MoE supports M in [1, 5]");
    }
}

inline bool enabled() {
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = env_flag("B70_GEMMA4_MOE_ESIMD", true);
    return on;
#endif
}
} // namespace b70::gemma4_moe_esimd
