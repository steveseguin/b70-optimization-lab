#pragma once
// Routed XeBit4 experts for Qwen4 prefill (Balanced / Speed, TP=1), the XeBit4 twin of the Wave-26D K-quant kernels in
// qwen4_wide_fast.hpp. Replaces launch_moe_ffn_xebit4_xmx from kXbPfMinRoutes routes up. Wave-26F ran FP16 DPAS here,
// Wave-26L runs s8 x s8 -> s32: twice the K per systolic step and half the activation bytes.
//
// Routes are grouped into tiles of up to 32 rows of one expert. A work-group owns one tile: it stages the rotated INT8
// rows in SLM once, so each thread only loads its own weight columns. Gate, up, SwiGLU and the FWHT that the down
// weights expect share one launch; the former path needed a gather, a GEMM and an activation launch.
//   XeBit4: w[n][k] = d[n] * (u[n][k / 16] + 1) * (q[n][k] - 8). The integer part lies in [-128, 112], so it is an exact
//   signed byte and the s32 sums are exact. d and the row multiplier are applied to the sums in FP32.
// Approximate: x and the activations are rounded to 8 bits with one multiplier per row, as in the dense Balanced
// projections. Relative L2 against FP64 on random data: 1.4% on average, 2.0% in the worst row (FP16 kernels: 0.04%, 0.05%).
// Output slots outside the accurate FP16 range carry an FP32 multiplier (XbPfAux) instead of being clamped.
// B70_QWEN4_XEBIT4_PREFILL_FAST=0 or B70_XEBIT4_INT8_PREFILL=0 restores the former path.
#include "kernel_plan_config.hpp"
#include "qwen4_wide_fast.hpp"
#include "xe2_gemv.hpp"
#include "xe2_xebit4.hpp"
#include "qwen4_xb_prefill_fast.hpp"
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

#ifndef B70_XE_LPG
namespace b70::qwen4_wide::xmx_wide {

inline constexpr int kXbPfRows = 32;
inline constexpr int kXbPfMinRoutes = 3072;   // 384 rows at top-8, 512 at top-6: 1.42x and up. Below, the gain falls to 1.1-1.35x.

// FP32 multipliers behind the INT8 activations: slot [routes, 64], one per 32 outputs in tile order, 0 = none; then row
// [routes + 32], one per activation row. Together with act they take 772 of the 2048 bytes per route of an FP32 act.
struct XbPfAux {
    float *slot, *row;
    XbPfAux(int8_t* act, int routes) : slot(reinterpret_cast<float*>(act + size_t(routes) * 512)), row(slot + size_t(routes) * 64) {}
};

// Multiplier for FP16 storage of values up to `top`; 1 when FP16 holds them well or `top` is non-finite.
SYCL_ESIMD_FUNCTION inline float xb_pf_mul(float top) {
    if (!(top == top) || top == std::numeric_limits<float>::infinity()) return 1.f;
    return top > 65504.f || (top < 0.01f && top > 1e-20f) ? top * (1.f / 32768.f) : 1.f;
}

// The INT8 rows of one tile in SLM as [K step of 32][row][32], so that 8 rows of a step are one DPAS operand.
SYCL_ESIMD_FUNCTION inline uint32_t xb_pf_at(int step, int row) { return uint32_t((step * 32 + row) * 32); }

// Thread t < cnt stages row t of the tile.
template<int K>
SYCL_ESIMD_FUNCTION inline void xb_pf_stage(const int8_t* row, int t, int cnt) {
    if (t < cnt)
        #pragma unroll 1
        for (int k = 0; k < K; k += 256) {
            es::simd<int8_t, 256> v = es::block_load<int8_t, 256>(row + k, es::properties{es::alignment<64>});
            #pragma unroll
            for (int s = 0; s < 8; ++s)
                es::slm_block_store<int8_t, 32>(xb_pf_at(k / 32 + s, t), v.template select<32, 1>(s * 32), es::properties{es::alignment<32>});
        }
    es::barrier();
}

// acc[t] = a[8 MT staged rows][K] . (u + 1)(q - 8)[K][16 columns from c0 + t * step], s32 and exact, still without d.
template<int NT, int MT, int K, int N>
SYCL_ESIMD_FUNCTION inline void xb_pf_acc(es::simd<int32_t, 128> (&acc)[NT][MT], const uint8_t* ew, int c0, int step) {
    const auto* q = reinterpret_cast<const uint32_t*>(ew);
    const auto* u = reinterpret_cast<const uint16_t*>(ew + ::b70::xebit4_u_offset(N, K));
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[n][i] = 0;
    #pragma unroll 1
    for (int r = 0; r < K / 64; ++r) {
        es::simd<uint32_t, 128> w[NT];
        es::simd<uint16_t, 16> uw[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            w[n] = esx::lsc_load_2d<uint32_t, 16, 8>(q, N * 4 - 1, K / 8 - 1, N * 4 - 1, c0 + n * step, r * 8);
            uw[n] = es::block_load<uint16_t, 16>(u + size_t(r) * N + c0 + n * step, es::properties{es::alignment<16>});
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<int8_t, 256> a[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i) a[i] = es::slm_block_load<int8_t, 256>(xb_pf_at(r * 2 + h, i * 8), es::properties{es::alignment<64>});
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                es::simd<uint16_t, 256> v = qwen4_xb::vnni8(w[n].template bit_cast_view<uint16_t>().template select<128, 1>(h * 128), uw[n], h * 2);
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    acc[n][i] = es::xmx::dpas<8, 8, int32_t>(acc[n][i], es::simd<int8_t, 512>(v.template bit_cast_view<int8_t>()), a[i]);
            }
        }
    }
}

// act [routes, 512] = INT8(FWHT(silu(gate) * up)) in tile order, one multiplier per row. 32 threads per tile, 16 columns each.
struct XbPfGateUp : Grf128 {
    static constexpr int K = 2048, FF = 512, N = 1024;
    const uint8_t* w; const int8_t* x; const float* xs; const int8_t* signs; const int32_t *n_tiles, *exp, *start, *len, *tok; int8_t* act; XbPfAux aux;
    template<class Plan>
    XbPfGateUp(const uint8_t* g, const int8_t* xx, const float* sc, const int8_t* s, int8_t* a, const Plan& p)
        : w(g), x(xx), xs(sc), signs(s), n_tiles(p.d_num_tiles), exp(p.d_tile_exp), start(p.d_tile_start), len(p.d_tile_len),
          tok(p.d_sorted_tok), act(a), aux(a, p.total_pairs) {}
    template<int MT>
    SYCL_ESIMD_FUNCTION void run(int e, int m0, int cnt, int c) const {
        constexpr auto al = es::properties{es::alignment<64>};
        const uint8_t* ew = w + size_t(e) * ::b70::xebit4_expert_bytes(N, K);
        const es::simd_mask<32> live = es::simd<int32_t, 32>(0, 1) < cnt;
        const es::simd<int32_t, 32> row = es::gather<int32_t, 32>(tok + m0, es::simd<uint32_t, 32>(0u, 4u), live, es::simd<int32_t, 32>(0));
        const es::simd<float, 32> scale = es::gather<float, 32>(xs, es::simd<uint32_t, 32>(row * 4), live, es::simd<float, 32>(0.f));
        es::simd<int32_t, 128> acc[2][MT];
        xb_pf_stage<K>(x + size_t(int(row[c])) * K, c, cnt);
        xb_pf_acc<2, MT, K, N>(acc, ew, c * 16, FF);
        const auto* d = reinterpret_cast<const float*>(ew + ::b70::xebit4_d_offset(N, K)) + c * 16;
        const es::simd<float, 16> dg = es::block_load<float, 16>(d), du = es::block_load<float, 16>(d + FF);
        es::barrier();   // the activations below reuse the staging area: [row][512] FP32
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float s = scale[i * 8 + r];
                const es::simd<float, 16> g = es::simd<float, 16>(acc[0][i].template select<16, 1>(r * 16)) * (dg * s);
                const es::simd<float, 16> v = g / (1.f + es::exp(es::simd<float, 16>(-g))) *
                                              (es::simd<float, 16>(acc[1][i].template select<16, 1>(r * 16)) * (du * s));
                es::slm_block_store<float, 16>(uint32_t(((i * 8 + r) * FF + c * 16) * 4), v, al);
            }
        es::barrier();
        if (c >= cnt) return;
        // 2^-7 (exact) keeps the 128x growth inside the FWHT finite; the multiplier takes it back.
        es::simd<float, FF> y;
        float top = 0.f;
        bool finite = true;
        #pragma unroll 1
        for (int k = 0; k < FF; k += 128) {
            es::simd<float, 128> v;
            v.template select<64, 1>(0) = es::slm_block_load<float, 64>(uint32_t((c * FF + k) * 4), al);
            v.template select<64, 1>(64) = es::slm_block_load<float, 64>(uint32_t((c * FF + k + 64) * 4), al);
            v *= 1.f / 128.f;
            ::b70::detail::fwht_inplace_esimd<128>(v, es::block_load<int8_t, 128>(signs + k));
            const es::simd<float, 128> m = es::abs<float>(v);
            finite = finite && (m <= std::numeric_limits<float>::max()).all();   // a maximum would drop a NaN
            const float t = es::hmax<float>(m);
            top = t > top ? t : top;
            y.template select<128, 1>(k) = v;
        }
        const bool some = finite && top > 1e-30f;   // below that 127 / top may overflow, and the row counts as zero
        const float inv = some ? 127.f / top : 0.f;
        es::block_store<float, 1>(aux.row + m0 + c, es::simd<float, 1>(some ? top * (128.f / 127.f) : finite ? 0.f : std::numeric_limits<float>::quiet_NaN()));
        es::block_store<float, 64>(aux.slot + size_t(m0 + c) * 64, es::simd<float, 64>(0.f), al);
        #pragma unroll 1
        for (int k = 0; k < FF; k += 128) {
            es::simd<int8_t, 128> b = 0;   // a non-finite row is NaN through its multiplier
            if (some) b = es::simd<int8_t, 128>(es::min(es::max(es::rnde<float>(es::simd<float, 128>(y.template select<128, 1>(k) * inv)),
                                                                  es::simd<float, 128>(-127.f)),
                                                         es::simd<float, 128>(127.f)));
            es::block_store<int8_t, 128>(act + size_t(m0 + c) * FF + k, b, al);
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static_assert(K == FF * 4);   // both uses of the SLM take 64 KB
        es::slm_init<kXbPfRows * K>();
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
    const uint8_t* w; const int8_t* act; const int32_t *n_tiles, *exp, *start, *len, *slot; hf* out; XbPfAux aux;
    template<class Plan>
    XbPfDown(const uint8_t* d, int8_t* a, hf* o, const Plan& p)
        : w(d), act(a), n_tiles(p.d_num_tiles), exp(p.d_tile_exp), start(p.d_tile_start), len(p.d_tile_len), slot(p.d_sorted_slot), out(o),
          aux(a, p.total_pairs) {}
    template<int MT>
    SYCL_ESIMD_FUNCTION void run(int e, int m0, int cnt, int c) const {
        const uint8_t* ew = w + size_t(e) * ::b70::xebit4_expert_bytes(E, K);
        es::simd<int32_t, 128> acc[2][MT];
        xb_pf_stage<K>(act + size_t(m0 + c) * K, c, cnt);
        xb_pf_acc<2, MT, K, E>(acc, ew, c * 32, 16);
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
                v *= d * float(mul[i * 8 + r]);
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
        es::slm_init<kXbPfRows * K>();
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
    int8_t* act = nullptr;            // scratch [rows * top_k, 2048]: INT8 activations [rows * top_k, 512], then XbPfAux
    hf* slots = nullptr;              // scratch [rows * top_k, 2048]
    float* out = nullptr;             // [rows, 2048]
    int rows = 0, top_k = 0;
    bool reuse_rot = false;           // the pool's FP16 rotation already holds x
    int8_t* xq = nullptr;             // scratch [rows, 2048]: the rotation as INT8
    float* xs = nullptr;              // scratch [rows]: its multipliers
};

inline bool xb_pf_ok(const sycl::queue& q, const XbPfArgs& a) {
    const int64_t routes = int64_t(a.rows) * a.top_k;
    if (!q.is_in_order() || a.rows < 1 || a.top_k < 1 || a.top_k > 8 || routes < kXbPfMinRoutes || routes * 2048 > INT32_MAX) return false;
    for (const void* p : {static_cast<const void*>(a.gate_up), static_cast<const void*>(a.down), static_cast<const void*>(a.x),
                          static_cast<const void*>(a.act), static_cast<const void*>(a.slots), static_cast<const void*>(a.out),
                          static_cast<const void*>(a.xq), static_cast<const void*>(a.xs)})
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

// Plan, rotation (unless reused), INT8 rows, gate, up, SwiGLU and the down-side rotation. The rotation of x stays in the pool.
// group(plan) launches the kernel that fills the plan.
template<class Group>
inline ::b70::MoeGroupPlan launch_xb_pf_gate_up(sycl::queue& q, const XbPfArgs& a, const Group& group) {
    if (!xb_pf_ok(q, a)) throw std::invalid_argument("xb_pf_gate_up preconditions");
    const int routes = a.rows * a.top_k;
    ::b70::MoeGroupPlan plan;
    plan.m_tile = kXbPfRows;
    float* unused = nullptr;
    ::b70::moe_scratch_pool().acquire(q, ::b70::moe_max_tiles_bound(routes, kXbPfRows, 0, 256), routes, 0, plan, unused);
    group(plan);
    auto& pool = ::b70::xebit4_scratch_pool();
    const int padded = ::b70::xebit4_xmx_mpad(a.rows);
    const size_t need = size_t(padded) * 2048;
    hf* rot = a.reuse_rot ? pool.borrow_rot_f16(q, need) : pool.acquire_rot_f16(q, need);
    if (!a.reuse_rot)
        ::b70::launch_xebit4_fwht_f16(q, pool, ::b70::kernel_plan::xebit4_plan(), a.x, rot, a.rows, padded, 2048, ::b70::XeBit4MetaRegistry::instance().get(a.gate_up, 2048));
    prof_emit(qwen4_xb::launch_quant(q, rot, a.xq, a.xs, 2048, a.rows));
    const auto dn = ::b70::XeBit4MetaRegistry::instance().get(a.down, 512);
    const int8_t* signs = pool.get_signs(q, dn.had_seed, dn.had_k_global > 0 ? dn.had_k_global : 512) + dn.had_k_off;
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(plan.max_tiles) * 32, 32), XbPfGateUp(a.gate_up, a.xq, a.xs, signs, a.act, plan)));
    return plan;
}
inline ::b70::MoeGroupPlan launch_xb_pf_gate_up(sycl::queue& q, const XbPfArgs& a) {
    return launch_xb_pf_gate_up(q, a, [&](const ::b70::MoeGroupPlan& p) {
        ::b70::launch_moe_group_plan(q, a.ids, a.rows, a.top_k, 0, 256, kXbPfRows, p);
    });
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
