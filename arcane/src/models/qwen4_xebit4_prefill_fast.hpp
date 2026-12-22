#pragma once
// Wave-26F: routed XeBit4 experts for Qwen4 prefill (Balanced / Speed, TP=1), the XeBit4 twin of the Wave-26D K-quant
// kernels in qwen4_wide_fast.hpp. Replaces launch_moe_ffn_xebit4_xmx from kXbPfMinRoutes routes up.
//
// Routes are grouped into tiles of up to 32 rows of one expert. A work-group owns one tile: it stages the rotated FP16
// rows in SLM once, so each thread only loads its own weight columns. Gate, up, SwiGLU and the FWHT that the down
// weights expect share one launch; the former path needed a gather, a GEMM and an activation launch.
//   XeBit4: w[n][k] = d[n] * (u[n][k / 16] + 1) * (q[n][k] - 8). The integer part lies in [-128, 112] and is exact in
//   FP16, and d is applied to the FP32 sums, so the weights add no rounding and cannot overflow.
// Not bit-identical to the former path: K is summed in another grouping and the routed outputs are kept as FP16.
// Activation rows and output slots outside the accurate FP16 range carry an FP32 multiplier (XbPfAux) instead of being
// clamped or rounded as subnormals.
// B70_QWEN4_XEBIT4_PREFILL_FAST=0 restores the former path.
#include "qwen4_wide_fast.hpp"
#include "xe2_gemv.hpp"
#include "xe2_xebit4.hpp"
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

#ifndef B70_XE_LPG
namespace b70::qwen4_wide::xmx_wide {

inline constexpr int kXbPfRows = 32;
inline constexpr int kXbPfMinRoutes = 3072;   // 384 rows at top-8, 512 at top-6: 1.42x and up. Below, the gain falls to 1.1-1.35x.

// Multipliers behind the FP16 activations: slot [routes, 64], one per 32 outputs in tile order, 0 = none; then row
// [routes + 32], one per activation row. Together with act they take 1284 of the 2048 bytes per route of an FP32 act.
struct XbPfAux {
    float *slot, *row;
    XbPfAux(hf* act, int routes) : slot(reinterpret_cast<float*>(act + size_t(routes) * 512)), row(slot + size_t(routes) * 64) {}
};

// Multiplier for FP16 storage of values up to `top`; 1 when FP16 holds them well or `top` is non-finite.
SYCL_ESIMD_FUNCTION inline float xb_pf_mul(float top) {
    if (!(top == top) || top == std::numeric_limits<float>::infinity()) return 1.f;
    return top > 65504.f || (top < 0.01f && top > 1e-20f) ? top * (1.f / 32768.f) : 1.f;
}

struct XbActRot {   // rotated FP16 token rows [rows, 2048]
    const hf* x; const int32_t* tok; int t, cnt;
    SYCL_ESIMD_FUNCTION void begin(int b) const {   // 512 K per chunk
        if (b) es::barrier();   // the previous chunk has been read by all threads
        if (t < cnt) {
            const hf* s = x + size_t(int(es::block_load<int32_t, 1>(tok + t)[0])) * 2048 + b * 512;
            #pragma unroll 1
            for (int k = 0; k < 512; k += 128)
                pf_stage(pf_swap<128>(es::block_load<hf, 128>(s + k, es::properties{es::alignment<64>})), t, k);
        }
        es::barrier();
    }
};
struct XbActTile {   // FP16 rows of the tile, already rotated and in K order
    const hf* a; int t, cnt;
    SYCL_ESIMD_FUNCTION void begin(int) const {
        if (t < cnt)
            #pragma unroll 1
            for (int k = 0; k < 512; k += 128)
                pf_stage(es::block_load<hf, 128>(a + size_t(t) * 512 + k, es::properties{es::alignment<64>}), t, k);
        es::barrier();
    }
};

// acc[t] = a[8 MT rows][K] . (u + 1)(q - 8)[K][16 columns from col[t]], still without d.
template<int NT, int MT, int K, int N, class Act>
SYCL_ESIMD_FUNCTION inline void xb_pf_acc(es::simd<float, 128> (&acc)[NT][MT], const uint8_t* ew, int c0, int step, const Act& act) {
    constexpr auto al = es::properties{es::alignment<16>};
    const auto* q = reinterpret_cast<const uint32_t*>(ew);
    const auto* u = reinterpret_cast<const uint16_t*>(ew + ::b70::xebit4_u_offset(N, K));
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[n][i] = 0.f;
    #pragma unroll 1
    for (int b = 0; b < K / 512; ++b) {
        act.begin(b);
        #pragma unroll 1
        for (int ur = 0; ur < 8; ++ur) {
            const int r = b * 8 + ur;
            es::simd<uint32_t, 128> w[NT];
            es::simd<uint16_t, 16> uw[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                w[n] = esx::lsc_load_2d<uint32_t, 16, 8>(q, N * 4 - 1, K / 8 - 1, N * 4 - 1, c0 + n * step, r * 8);
                uw[n] = es::block_load<uint16_t, 16>(u + size_t(r) * N + c0 + n * step, al);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                es::simd<hf, 128> a[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) a[i] = pf_tile(ur * 4 + g, i);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const es::simd<hf, 16> s16 = es::simd<uint16_t, 16>(((uw[n] >> uint16_t(4 * g)) & uint16_t(15)) + uint16_t(1));
                    es::simd<hf, 32> s;
                    s.template select<16, 2>(0) = s16;
                    s.template select<16, 2>(1) = s16;
                    const es::simd<hf, 32> z0 = s * hf(-1032.f);   // exact: 129 * s fits 11 bits
                    es::simd<hf, 256> bv;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {   // K elements (0, 2), (1, 3) of each 4: the order of pf_swap
                        es::simd<uint32_t, 16> v = w[n].template select<16, 1>((g * 2 + j / 4) * 16);
                        v = ((v >> uint32_t(j % 4 / 2 * 4 + j % 2 * 8)) & 0x000F000Fu) | 0x64006400u;   // 1024 + q
                        bv.template select<32, 1>(j * 32) = esx::fma<hf, 32>(v.template bit_cast_view<hf>().read(), s, z0);   // one rounding: exact
                    }
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) acc[n][i] = es::xmx::dpas<8, 8, float>(acc[n][i], bv, a[i]);
                }
            }
        }
    }
}

// act [routes, 512] = FP16(FWHT(silu(gate) * up)) in tile order, K order as above. 32 threads per tile, 16 columns each.
struct XbPfGateUp : Grf128 {
    static constexpr int K = 2048, FF = 512, N = 1024;
    const uint8_t* w; const hf* x; const int8_t* signs; const int32_t *n_tiles, *exp, *start, *len, *tok; hf* act; XbPfAux aux;
    template<class Plan>
    XbPfGateUp(const uint8_t* g, const hf* xx, const int8_t* s, hf* a, const Plan& p)
        : w(g), x(xx), signs(s), n_tiles(p.d_num_tiles), exp(p.d_tile_exp), start(p.d_tile_start), len(p.d_tile_len),
          tok(p.d_sorted_tok), act(a), aux(a, p.total_pairs) {}
    template<int MT>
    SYCL_ESIMD_FUNCTION void run(int e, int m0, int cnt, int c) const {
        const uint8_t* ew = w + size_t(e) * ::b70::xebit4_expert_bytes(N, K);
        es::simd<float, 128> acc[2][MT];
        xb_pf_acc<2, MT, K, N>(acc, ew, c * 16, FF, XbActRot{x, tok + m0, c, cnt});
        const auto* d = reinterpret_cast<const float*>(ew + ::b70::xebit4_d_offset(N, K)) + c * 16;
        const es::simd<float, 16> dg = es::block_load<float, 16>(d), du = es::block_load<float, 16>(d + FF);
        es::barrier();   // the activations below reuse the staging area: [row][512] FP32
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const es::simd<float, 16> g = acc[0][i].template select<16, 1>(r * 16) * dg;
                const es::simd<float, 16> v = g / (1.f + es::exp(es::simd<float, 16>(-g))) * (acc[1][i].template select<16, 1>(r * 16) * du);
                es::slm_block_store<float, 16>(uint32_t(((i * 8 + r) * FF + c * 16) * 4), v);
            }
        es::barrier();
        if (c >= cnt) return;
        float top = 0.f;
        #pragma unroll 1
        for (int k = 0; k < FF; k += 64) {
            const float v = es::hmax<float>(es::abs<float>(es::slm_block_load<float, 64>(uint32_t((c * FF + k) * 4))));
            top = v > top ? v : top;
        }
        // Guard against 128x intermediate growth in fwht_inplace_esimd<128> by scaling before the butterfly.
        const bool big_fin = (top == top) && top != std::numeric_limits<float>::infinity() &&
                             top > (std::numeric_limits<float>::max() * (1.f / 128.f));
        const float mul = big_fin ? (top * (1.f / 32768.f)) : xb_pf_mul(top * 11.4f);
        const float inv = 1.f / mul;
        es::block_store<float, 1>(aux.row + m0 + c, es::simd<float, 1>(mul));
        es::block_store<float, 64>(aux.slot + size_t(m0 + c) * 64, es::simd<float, 64>(0.f), es::properties{es::alignment<64>});
        #pragma unroll 1
        for (int k = 0; k < FF; k += 128) {
            es::simd<float, 128> v;
            v.template select<64, 1>(0) = es::slm_block_load<float, 64>(uint32_t((c * FF + k) * 4));
            v.template select<64, 1>(64) = es::slm_block_load<float, 64>(uint32_t((c * FF + k + 64) * 4));
            if (mul != 1.f) v *= inv;
            ::b70::detail::fwht_inplace_esimd<128>(v, es::block_load<int8_t, 128>(signs + k));
            es::block_store<hf, 128>(act + size_t(m0 + c) * FF + k,
                pf_swap<128>(es::simd<hf, 128>(v)), es::properties{es::alignment<64>});
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kXbPfRows * FF * 4>();
        const int t = int(it.get_group(0)), c = int(it.get_local_id(0));
        const es::simd<int32_t, 1> nt = es::block_load<int32_t, 1>(n_tiles);
        if (t >= int(nt[0])) return;
        const int e = es::block_load<int32_t, 1>(exp + t)[0], m0 = es::block_load<int32_t, 1>(start + t)[0], cnt = es::block_load<int32_t, 1>(len + t)[0];
        if (cnt > 24) run<4>(e, m0, cnt, c);
        else if (cnt > 16) run<3>(e, m0, cnt, c);
        else if (cnt > 8) run<2>(e, m0, cnt, c);
        else run<1>(e, m0, cnt, c);
    }
};

// slots [routes, 2048] = FP16(act . down) at the route's own slot. 64 threads per tile, 32 columns each.
struct XbPfDown : Grf128 {
    static constexpr int K = 512, E = 2048;
    const uint8_t* w; const hf* act; const int32_t *n_tiles, *exp, *start, *len, *slot; hf* out; XbPfAux aux;
    template<class Plan>
    XbPfDown(const uint8_t* d, hf* a, hf* o, const Plan& p)
        : w(d), act(a), n_tiles(p.d_num_tiles), exp(p.d_tile_exp), start(p.d_tile_start), len(p.d_tile_len), slot(p.d_sorted_slot), out(o),
          aux(a, p.total_pairs) {}
    template<int MT>
    SYCL_ESIMD_FUNCTION void run(int e, int m0, int cnt, int c) const {
        const uint8_t* ew = w + size_t(e) * ::b70::xebit4_expert_bytes(E, K);
        es::simd<float, 128> acc[2][MT];
        xb_pf_acc<2, MT, K, E>(acc, ew, c * 32, 16, XbActTile{act + size_t(m0) * K, c, cnt});
        const es::simd<float, 32> d = es::block_load<float, 32>(reinterpret_cast<const float*>(ew + ::b70::xebit4_d_offset(E, K)) + c * 32);
        const es::simd<float, 32> mul = es::block_load<float, 32>(aux.row + m0);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const es::simd<int32_t, 8> s = es::gather<int32_t, 8>(slot + m0 + i * 8, es::simd<uint32_t, 8>(0u, 4u),
                                                                  es::simd<int32_t, 8>(i * 8, 1) < cnt, es::simd<int32_t, 8>(0));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (i * 8 + r >= cnt) continue;
                es::simd<float, 32> v;
                v.template select<16, 1>(0) = acc[0][i].template select<16, 1>(r * 16);
                v.template select<16, 1>(16) = acc[1][i].template select<16, 1>(r * 16);
                v *= d;
                v *= float(mul[i * 8 + r]);
                const float f = xb_pf_mul(es::hmax<float>(es::abs<float>(v)));
                if (f != 1.f) {
                    v *= 1.f / f;
                    es::block_store<float, 1>(aux.slot + size_t(m0 + i * 8 + r) * 64 + c, es::simd<float, 1>(f));
                }
                es::block_store<hf, 32>(out + size_t(int(s[r])) * E + c * 32, es::simd<hf, 32>(v));
            }
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kPfSlm>();
        const int t = int(it.get_group(0)), c = int(it.get_local_id(0));
        const es::simd<int32_t, 1> nt = es::block_load<int32_t, 1>(n_tiles);
        if (t >= int(nt[0])) return;
        const int e = es::block_load<int32_t, 1>(exp + t)[0], m0 = es::block_load<int32_t, 1>(start + t)[0], cnt = es::block_load<int32_t, 1>(len + t)[0];
        if (cnt > 24) run<4>(e, m0, cnt, c);
        else if (cnt > 16) run<3>(e, m0, cnt, c);
        else if (cnt > 8) run<2>(e, m0, cnt, c);
        else run<1>(e, m0, cnt, c);
    }
};

// out [rows, 2048] = sum over the top_k slots, in route order, of weight * slot * multiplier.
struct XbPfReduce : Grf128 {
    static constexpr int E = 2048;
    const hf* slots; const float* mul; const int32_t* pos; const float* wts; float* out; int top_k;
    XbPfReduce(const hf* s, const float* f, const int32_t* p, const float* w, float* o, int k) : slots(s), mul(f), pos(p), wts(w), out(o), top_k(k) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_global_id(0)), m = id / 16, c = id % 16;
        es::simd<float, 128> sum = 0.f;
        #pragma unroll 1
        for (int k = 0; k < top_k; ++k) {
            const size_t s = size_t(m) * top_k + k;
            const int p = es::block_load<int32_t, 1>(pos + s)[0];
            if (p < 0) continue;   // not in the plan: no slot was written
            const float w = es::block_load<float, 1>(wts + s)[0];
            const es::simd<float, 4> f = es::block_load<float, 4>(mul + size_t(p) * 64 + c * 4);
            es::simd<float, 128> v = es::block_load<hf, 128>(slots + s * E + c * 128, al);
            if ((f != 0.f).any())
                #pragma unroll
                for (int i = 0; i < 4; ++i) v.template select<32, 1>(i * 32) *= f[i] != 0.f ? float(f[i]) : 1.f;
            sum += v * w;
        }
        es::block_store<float, 128>(out + size_t(m) * E + c * 128, sum, al);
    }
};

// One prefill chunk of routed experts on one card: fused gate/up [256, 1024, 2048] and down [256, 2048, 512].
struct XbPfArgs {
    const uint8_t *gate_up = nullptr, *down = nullptr;
    const float* x = nullptr;         // [rows, 2048]
    const int32_t* ids = nullptr;     // [rows, top_k]; ids outside [0, 256) are skipped
    const float* weights = nullptr;   // [rows, top_k]
    hf* act = nullptr;                // scratch [rows * top_k, 1024]: FP16 activations, then XbPfAux
    hf* slots = nullptr;              // scratch [rows * top_k, 2048]
    float* out = nullptr;             // [rows, 2048]
    int rows = 0, top_k = 0;
    bool reuse_rot = false;           // the pool's FP16 rotation already holds x
};

inline bool xb_pf_ok(const sycl::queue& q, const XbPfArgs& a) {
    const int64_t routes = int64_t(a.rows) * a.top_k;
    if (!q.is_in_order() || a.rows < 1 || a.top_k < 1 || a.top_k > 8 || routes < kXbPfMinRoutes || routes * 2048 > INT32_MAX) return false;
    for (const void* p : {static_cast<const void*>(a.gate_up), static_cast<const void*>(a.down), static_cast<const void*>(a.x),
                          static_cast<const void*>(a.act), static_cast<const void*>(a.slots), static_cast<const void*>(a.out)})
        if (!p || (reinterpret_cast<uintptr_t>(p) & 63u)) return false;
    for (const void* p : {static_cast<const void*>(a.ids), static_cast<const void*>(a.weights)})
        if (!p || (reinterpret_cast<uintptr_t>(p) & 3u)) return false;
    auto& registry = ::b70::XeBit4MetaRegistry::instance();
    for (const auto& m : {std::pair{registry.get(a.gate_up, 2048), 2048}, std::pair{registry.get(a.down, 512), 512}}) {
        const int64_t kg = m.first.had_k_global > 0 ? m.first.had_k_global : m.second;
        if (m.first.had_block != 128 || m.first.had_k_off < 0 || (m.first.had_k_off % 128) != 0 ||
            (kg % 64) != 0 || int64_t(m.first.had_k_off) + m.second > kg) return false;
    }
    return true;
}

// Plan, rotation (unless reused), gate, up, SwiGLU and the down-side rotation. The rotation of x stays in the pool.
inline ::b70::MoeGroupPlan launch_xb_pf_gate_up(sycl::queue& q, const XbPfArgs& a) {
    if (!xb_pf_ok(q, a)) throw std::invalid_argument("xb_pf_gate_up preconditions");
    const int routes = a.rows * a.top_k;
    ::b70::MoeGroupPlan plan;
    plan.m_tile = kXbPfRows;
    float* unused = nullptr;
    ::b70::moe_scratch_pool().acquire(q, ::b70::moe_max_tiles_bound(routes, kXbPfRows, 0, 256), routes, 0, plan, unused);
    ::b70::launch_moe_group_plan(q, a.ids, a.rows, a.top_k, 0, 256, kXbPfRows, plan);
    auto& pool = ::b70::xebit4_scratch_pool();
    const int padded = ::b70::xebit4_xmx_mpad(a.rows);
    const size_t need = size_t(padded) * 2048;
    hf* rot = a.reuse_rot ? pool.borrow_rot_f16(q, need) : pool.acquire_rot_f16(q, need);
    if (!a.reuse_rot)
        ::b70::launch_xebit4_fwht_f16(q, a.x, rot, a.rows, padded, 2048, ::b70::XeBit4MetaRegistry::instance().get(a.gate_up, 2048));
    const auto dn = ::b70::XeBit4MetaRegistry::instance().get(a.down, 512);
    const int8_t* signs = pool.get_signs(q, dn.had_seed, dn.had_k_global > 0 ? dn.had_k_global : 512) + dn.had_k_off;
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(plan.max_tiles) * 32, 32), XbPfGateUp(a.gate_up, rot, signs, a.act, plan)));
    return plan;
}

inline void launch_xb_pf_down(sycl::queue& q, const XbPfArgs& a, const ::b70::MoeGroupPlan& plan) {
    if (plan.m_tile != kXbPfRows || plan.max_tiles <= 0 || int64_t(plan.total_pairs) != int64_t(a.rows) * a.top_k)
        throw std::invalid_argument("xb_pf_down preconditions");
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(plan.max_tiles) * 64, 64), XbPfDown(a.down, a.act, a.slots, plan)));
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(a.rows) * 16, 16),
        XbPfReduce(a.slots, XbPfAux(a.act, plan.total_pairs).slot, plan.d_slot_to_pos, a.weights, a.out, a.top_k)));
}

} // namespace b70::qwen4_wide::xmx_wide
#endif
