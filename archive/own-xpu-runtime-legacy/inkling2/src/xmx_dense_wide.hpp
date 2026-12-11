// xmx_dense_wide.hpp: the Q8E / Q6E / BFE attention matrices for steps of 9-32 tokens on the matrix engines (Tier-1
// passed 2026-11-28, card 0; the INK_WIDE_MULTI engine runs wide16<2,1> and wide32<2,2> through wide_ej, INK_WIDE_DENSE),
// with the arithmetic of xd::dense (the engine's path past 8 tokens otherwise,
// engine.hpp mm_xe: XDense<4, 4|1, 2, 2, 4, false, 8, false, LE, BF, Q6> on 64 padded token rows) and of xd::dgroupej
// (1-8 tokens), bit for bit:
//   - inputs in three bf16 parts (bfsplit.hpp split3: x = x1 + x2 + x3 exactly), Q8 / Q6 codes exact in bf16, bf16
//     weights as they are;
//   - per output (token, row) and block of 32 inputs (Q6E: per step of 16) one DPAS chain from +0: x1, x2, x3 of the
//     block's first step, then x1, x2, x3 of its second (Q6E: from +0 again at every step); group sum = fma(scale,
//     chain, group sum) from +0 over the group's 8 blocks (Q6E: 16 steps, the step's float scale; BFE: 1.0f); total =
//     total + group sum from +0, the groups in order (xd::dense's group ends, XDGroupEJ's fold);
//   - DPAS rows do not depend on the other rows of their tile, and every row of every tile runs this one sequence: the
//     bits do not depend on the tile, the padding, the number of tokens or the thread that computed them.
// The weight operand comes from XDGroupEJ's "pairs" decode (the same instructions and bits), the inputs from
// xd::splite<MP>'s PE parts (MP = 16 or 32; splite is generic in MP: no new split kernel). xd::dense's 64-row grid runs
// one work-group per 128 rows through all 2,304 inputs one after the other (~64 us per matrix at 9-32 tokens, whatever
// its rows: INK_PROF 2026-11-28, attn_rel's 384 rows as attn_q's 3,072); here a work-group is one block of 16 rows with
// a thread per group of 256 inputs (as dgroupej), and a thread carries NT token tiles of 8 so that one decoded weight
// operand feeds NT tiles (TS = 2: two threads per group, each with half the tiles, each decoding the weights itself).
// Tiles past the step's last token are skipped.
// The body is xmx_dense_wide_body.hpp (one source for the card and for the host test's emulation); geometry and index
// maps: xmx_dense_wide_plan.hpp. Host test: tools/test_wide_dense.cpp; Tier-1: tools/benches/bench_wide_dense.cpp;
// machine code: tools/benches/isa_wide_dense.cpp.
#pragma once
#include "xmx_esimd.hpp"
#define XDW_FN SYCL_ESIMD_FUNCTION
#include "xmx_dense_wide_body.hpp"
#include <string>

namespace ink::xdw {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;
static_assert((int)WK_Q8 == (int)xd::EK_Q8 && (int)WK_BF == (int)xd::EK_BF && (int)WK_Q6 == (int)xd::EK_Q6, "xdw: job kinds are xd's");
static_assert(UNIT_Q8 == xd::TG && UNIT_Q6 == xd::TG6, "xdw: Q8E / Q6E unit sizes are xd's");
static_assert(JMAX == xd::EJ_MAX, "xdw: jobs per launch are xd's");

// the body's API on the card: the instructions XDGroupEJ uses
struct DevApi {
    template <class T, int N> using simd = es::simd<T, N>;
    using bf16 = sycl::ext::oneapi::bfloat16;
    using half = sycl::half;
    template <class T, int N> static SYCL_ESIMD_FUNCTION es::simd<T, N> load(const T *p) {
        return es::block_load<T, N>(p, es::properties{es::alignment<16>});
    }
    template <class T, int N> static SYCL_ESIMD_FUNCTION void store(T *p, const es::simd<T, N> &v) { es::block_store<T, N>(p, v); }
    static SYCL_ESIMD_FUNCTION es::simd<float, 128> dpas(es::simd<float, 128> c, es::simd<bf16, 256> b, es::simd<bf16, 128> a) {
        return ex::dpas<8, 8, float, float>(c, b, a);
    }
    static SYCL_ESIMD_FUNCTION es::simd<float, 16> fma(es::simd<float, 16> a, es::simd<float, 16> b, es::simd<float, 16> c) {
        return esx::fma(a, b, c);
    }
    static SYCL_ESIMD_FUNCTION void slm_store(uint32_t off, es::simd<float, 128> v) { es::slm_block_store<float, 128>(off, v); }
    static SYCL_ESIMD_FUNCTION es::simd<float, 128> slm_load(uint32_t off) { return es::slm_block_load<float, 128>(off); }
};

// NT token tiles per thread, TS threads per group, local memory for NG groups, GRF registers
template <int NT, int TS, int NG, int GRF = 128> struct XWideEJ {
    using Body = WideBody<DevApi, NT, TS, NG>;
    static constexpr int NTT = Body::NTT, MP = Body::MP;
    // (XDGroupEJ's members: the job table and one int; a second int member made IGC 2026.1 crash there)
    xd::EJobs jb; int cm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<slm_bytes(NG, NTT)>();
        const int lid = (int)it.get_local_id(0), w = (int)it.get_group(0);
        Body::phase1(jb, cm, lid, w);
        es::barrier();
        Body::phase2(jb, cm, lid, w);
    }
};
static_assert(sizeof(XWideEJ<2, 1, 9>) == 272 && sizeof(XWideEJ<4, 1, 12>) == 272, "XWideEJ: XDGroupEJ's argument block (272 bytes)");

// the jobs (parts in xd::splite<MP> layout, MP = XWideEJ<NT, TS, NG>::MP) on tokens 0 .. mst - 1
template <int NT, int TS, int NG, int GRF = 128>
inline sycl::event wide_ej(sycl::queue &q, const xd::EJobs &jb, int cols, int mst) {
    using K = XWideEJ<NT, TS, NG, GRF>;
    // the table decoded as the kernel decodes it (lk_kind: the whole high nibble) and refused before any submission
    if (const char *why = refuse_jobs(jb, cols, mst, K::MP, NG)) throw std::runtime_error(std::string("xdw::wide_ej: ") + why);
    const int ng = cols / 256;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)jb.nrb * TS * ng), sycl::range<1>((size_t)TS * ng)), K{jb, cm_pack(cols, mst)});
}
// shape s of xmx_dense_wide_plan.hpp SHAPES (0 <2,1>, 1 <1,2>: 16-token parts; 2 <4,1>, 3 <2,2>: 32), local memory by cols
// (a template whose launches depend on the queue's type, so that only a translation unit that calls it instantiates all
// eight kernels: the engine, INK_WIDE_MULTI, launches its two shapes through wide_ej and instantiates only those four)
template <class Queue = sycl::queue> inline sycl::event wide(Queue &q, int s, const xd::EJobs &jb, int cols, int mst) {
    const bool g9 = cols_ok(cols) && ng_class(cols / 256) == 9;
    switch (s) {
    case 0: return g9 ? wide_ej<2, 1, 9>(q, jb, cols, mst) : wide_ej<2, 1, 12>(q, jb, cols, mst);
    case 1: return g9 ? wide_ej<1, 2, 9>(q, jb, cols, mst) : wide_ej<1, 2, 12>(q, jb, cols, mst);
    case 2: return g9 ? wide_ej<4, 1, 9>(q, jb, cols, mst) : wide_ej<4, 1, 12>(q, jb, cols, mst);
    case 3: return g9 ? wide_ej<2, 2, 9>(q, jb, cols, mst) : wide_ej<2, 2, 12>(q, jb, cols, mst);
    default: throw std::runtime_error("xdw::wide: shape 0-3");
    }
}
// the parts of a step of M <= mp tokens for these kernels: xd::splite<16> or <32> (rows M .. mp - 1 zero)
inline sycl::event split(sycl::queue &q, int mp, const float *x, int ldx, int M, int cols, uint16_t *Pe) {
    if (!x || !Pe || M < 1 || M > mp || !cols_ok(cols) || ldx < cols || reinterpret_cast<uintptr_t>(Pe) % 16)
        throw std::runtime_error("xdw::split: shapes or pointers");
    if (mp == 16) return xd::splite<16>(q, x, ldx, M, cols, Pe);
    if (mp == 32) return xd::splite<32>(q, x, ldx, M, cols, Pe);
    throw std::runtime_error("xdw::split: parts of 16 or 32 tokens");
}
} // namespace ink::xdw
