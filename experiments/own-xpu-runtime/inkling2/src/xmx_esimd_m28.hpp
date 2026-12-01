#pragma once
// xmx_esimd_m28.hpp: Round 21-B Win #39 — Fast M=2..8 ESIMD Attention-Input & Attention-Output Kernels.
//
// Card 0 Tier-1 GPU Gate #15 verified winner (FMA timing & -DINK_NO_FMA exactness, 0 spills, numGRF=128, 0 diffs, 0 faults):
//   STRM_1 (1-block rolled streaming, 8 GRFs cw) + PAR_RED=true (transposed live-row parallel SLM fold) + PA_STEP:
//     - w:attn_in_xe (48 apps, Q8E+BFE+Q6C/Q6E): -0.280 to -0.375 ms/step (16/16 wins, 504-519 GB/s)
//     - w:attn_output no-tail (48 apps, Q8E):    -0.236 to -0.289 ms/step (16/16 wins)
//     - w:attn_output + EjTail (incl MR=8 tail): -0.212 to -0.281 ms/step (16/16 wins; 15/16 at M=3, -48 attn_tail launches at M=5..8)
//
// Targets (from Win #38 INK_PROF on Inkling-2-Mini DFlash2 code 319t, avg M=5.14, 20.511 ms/step):
//   1. w:attn_in_xe  (2.572 ms/step at M=5.14 vs 1.749 ms at M=1 = +0.823 ms slower on identical 1.025 GB weights;
//                     33 apps via xd::dgroupej<MP> + 15 apps via q6c::dgroupej_c<MP, 128, false, false, V_Q6C>)
//   2. w:attn_output (1.034 ms/step at M=5.14 vs 0.843 ms at M=1 = +0.191 ms slower on identical 361 MB weights,
//                     plus 48 separate attn_tail launches/step at M=5..8 because incumbent MR=8 disables EjTail)
//
// Root causes fixed (100% BIT-EXACT against incumbent xd::XDGroupEJ and q6c::XQ6C):
//   (a) Eliminates 64-GRF upfront weight pinning (`cw[1024]` = 4,096 B in Q8E/Q6E; `nw[512]+cw[256]+sw[64]` = 52 GRFs
//       in Q6C; `s6[256]` = 16 GRFs in Q6E) that pushed MR=8 past 128 GRFs (forcing auto-256-GRF half occupancy in
//       XDGroupEJ<8> and GRF spills in grf_size<128> XQ6C<8>). Streams 1 block (STRM=1/3, 8 GRFs) or 2 double-buffered
//       blocks (STRM=2, 16 GRFs) in a compact rolled j-loop, explicitly pinned to grf_size<128> for 8 threads/XVE.
//   (b) Optional per-step PE activation loads (PA_MODE=0: 12 GRFs at MR=8 vs PA_MODE=1: 24 GRFs), issued before
//       `pairs` decode so L1 latency hides behind int8->bf16 unpack.
//   (c) Parallel-row transposed SLM reduction (PAR_RED=true): stores ONLY live rows `t < mst` to `(t * NGM + gi) * 64`
//       (cutting SLM writes by up to 37.5% at M=5, MR=8), then threads `t = gi; t < mst; t += ng` reduce distinct
//       rows in parallel using wide SLM block loads (128+16 for ng=9, 128+64 for ng=12) in exact ascending q=0..ng-1
//       order from +0.0f — replacing serial 9/12-way gi==0 folding.
//   (d) Streaming 1-token-at-a-time EjTail (`HAS_TAIL=true`) cuts tail live GRFs to ~21 GRFs (disjoint from group),
//       enabling zero-spill fused attn_tail at MR=8 as well as MR=2 and MR=4!
//   (e) Dedicated single-job `XWoQ8Fast<MR, STRM, PAR_RED, PA_MODE, TAIL>` for w:attn_output (WO_COLS=3072, ng=12
//       compile-time constant, Q8E-only, zero job search, zero BFE/Q6 dead code, 32 B / 96 B functor).
//
// Note per DO-NOT-REPEAT.md (R14-A3): keeps power-of-two DPAS repeat counts MR in {2, 4, 8} (pe_mp(ntok)); never uses
// non-power-of-two dpas.8x{3,5,6,7}.
//
// Mock/host testing: define INK_XDM28_MOCK_ESIMD before including (after supplying mock sycl/esimd + xmx_esimd +
// xmx_q6e_compact declarations). Zero macros are left defined by this header.

#ifndef INK_XDM28_MOCK_ESIMD
#include "xmx_esimd.hpp"
#include "xmx_q6e_compact.hpp"
#endif

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::xdm28 {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;

inline constexpr int ROWS = 16;
inline constexpr int COLS_BLK = 256;
inline constexpr int NGM = 12;
inline constexpr int COLS_MAX = NGM * COLS_BLK; // 3072
inline constexpr int JOBS_MAX = xd::EJ_MAX;     // 8
inline constexpr int LIM14 = 1 << 14;
inline constexpr int WO_COLS = xd::WO_COLS;     // 3072
inline constexpr int WO_NG = WO_COLS / COLS_BLK; // 12

// Weight streaming strategies (all 100% bit-exact):
//   STRM_1   (1): 1-block streaming, rolled j=0..7 loop (8 GRFs cw, minimal I-cache)
//   STRM_2   (2): 2-block double-buffered ping-pong, rolled j=0,2,4,6 loop (16 GRFs cw0+cw1)
//   STRM_1PF (3): 1-block streaming + L1/L2 prefetch of block j+1, rolled j=0..7 loop (8 GRFs cw)
enum Strm : int { STRM_1 = 1, STRM_2 = 2, STRM_1PF = 3 };

// PE activation load granularity:
//   PA_STEP (0): load MR*16 halfwords x 3 parts inside step s=0..1 (12 GRFs at MR=8)
//   PA_BLK  (1): load MR*32 halfwords x 3 parts once per block j (24 GRFs at MR=8, incumbent)
enum PaMode : int { PA_STEP = 0, PA_BLK = 1 };

namespace detail {
inline bool mul_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_mul_overflow(a, b, &r); }
inline bool add_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_add_overflow(a, b, &r); }
inline bool aligned(const void *p, size_t a) noexcept { return p && (reinterpret_cast<uintptr_t>(p) % a == 0); }
struct Range { uintptr_t a = 0, b = 0; };
inline bool overlap(const Range &x, const Range &y) noexcept { return x.a < y.b && y.a < x.b; }
inline bool make_range(const void *p, size_t n, Range &r) noexcept {
    if (!p) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (n > UINTPTR_MAX - a) return false;
    r = Range{a, a + n};
    return true;
}
[[noreturn]] inline void refuse(const char *what) { throw std::invalid_argument(std::string("xdm28::Plan: ") + what); }

constexpr size_t unit_bytes(int kind, bool has_q6c) noexcept {
    return kind == xd::EK_BF ? 8192u
         : kind == xd::EK_Q6 ? (has_q6c ? (size_t)q6c::TILE : (size_t)xd::TG6)
                             : (size_t)xd::TG;
}
} // namespace detail

// ---- Host-validated immutable Plans (fail-closed, zero-init rejected) ------------------------------------------

struct JobSpec {
    const void *w = nullptr;
    size_t w_bytes = 0;
    int kind = xd::EK_Q8; // xd::EK_Q8, xd::EK_BF, xd::EK_Q6 (Q6E when !has_q6c, Q6C when has_q6c)
    int rows = 0;
    const uint16_t *p = nullptr;
    size_t p_bytes = 0;
    float *y = nullptr;
    size_t y_bytes = 0;
    int ldy = 0;
};

struct TailSpec {
    const float *cv = nullptr;   size_t cv_floats = 0;
    const float *si = nullptr;   size_t si_floats = 0;
    float *so = nullptr;         size_t so_floats = 0;
    float *stok = nullptr;       size_t stok_floats = 0;
    const float *res = nullptr;  size_t res_floats = 0;
    float *fo = nullptr;         size_t fo_floats = 0;
    size_t sst = 0;
    float sc = 0.0f;
};

class EjPlan {
public:
    EjPlan() = delete;
    EjPlan(const EjPlan &) = default;
    EjPlan(EjPlan &&) = default;
    EjPlan &operator=(const EjPlan &) = delete;
    EjPlan &operator=(EjPlan &&) = delete;

    static EjPlan make(int mr, bool has_q6c, int cols, int mst, const JobSpec *js, int nj, const TailSpec *ts = nullptr) {
        using namespace detail;
        if (mr != 2 && mr != 4 && mr != 8) refuse("mr must be 2, 4 or 8");
        if (cols < COLS_BLK || cols > COLS_MAX || cols % COLS_BLK) refuse("cols must be 256..3072 multiple of 256");
        if (mst < 1 || mst > mr) refuse("mst must be in 1..mr");
        if (!js || nj < 1 || nj > JOBS_MAX) refuse("nj must be in 1..8");

        const size_t ng = (size_t)(cols / COLS_BLK);
        Range rw[JOBS_MAX], rp[JOBS_MAX], ry[JOBS_MAX];
        EjPlan plan(mr, has_q6c, cols, mst);

        for (int k = 0; k < nj; ++k) {
            const JobSpec &J = js[k];
            if (J.kind != xd::EK_Q8 && J.kind != xd::EK_BF && J.kind != xd::EK_Q6) refuse("invalid job kind");
            if (J.rows < 1 || J.rows >= LIM14 || J.rows % (J.kind == xd::EK_BF ? 8 : ROWS))
                refuse("rows (Q8/Q6: %16, BF: %8, <16384)");
            if (J.ldy < J.rows || J.ldy >= LIM14 || J.ldy % 4) refuse("ldy (>= rows, %4, <16384)");
            const size_t wal = (J.kind == xd::EK_Q6 && has_q6c) ? 64u : 16u;
            if (!aligned(J.w, wal)) refuse("weights alignment");
            if (!aligned(J.p, 16) || !aligned(J.y, 16)) refuse("inputs/outputs 16-byte alignment");

            const size_t nrb = (size_t)(J.rows + ROWS - 1) / ROWS;
            size_t t = 0, wneed = 0, pneed = 0, yneed = 0;
            if (!mul_ok(nrb, ng, t) || !mul_ok(t, unit_bytes(J.kind, has_q6c), wneed)) refuse("weights size overflow");
            if (!mul_ok((size_t)cols, (size_t)3 * (size_t)mr * sizeof(uint16_t), pneed)) refuse("inputs size overflow");
            if (!mul_ok((size_t)(mst - 1), (size_t)J.ldy, t) || !add_ok(t, (size_t)J.rows, t) || !mul_ok(t, sizeof(float), yneed))
                refuse("outputs size overflow");
            if (J.w_bytes < wneed) refuse("w_bytes too small");
            if (J.p_bytes < pneed) refuse("p_bytes too small");
            if (J.y_bytes < yneed) refuse("y_bytes too small");
            if (!make_range(J.w, wneed, rw[k]) || !make_range(J.p, pneed, rp[k]) || !make_range(J.y, yneed, ry[k]))
                refuse("address range overflow");
            if ((size_t)plan.jb_.nrb + nrb > (size_t)(INT_MAX / NGM)) refuse("row blocks overflow");

            plan.jb_.j[k] = xd::EJob{static_cast<const uint8_t *>(J.w), J.p, J.y,
                                     J.ldy | (J.rows << 14) | (J.kind << 28), plan.jb_.nrb};
            plan.jb_.nrb += (int)nrb;
            plan.jb_.nj = k + 1;
        }
        for (int a = 0; a < nj; ++a)
            for (int b = 0; b < nj; ++b) {
                if (overlap(ry[a], rw[b]) || overlap(ry[a], rp[b])) refuse("output overlaps weights or inputs");
                if (a != b && overlap(ry[a], ry[b])) refuse("two outputs overlap");
            }

        if (ts && ts->cv) {
#ifdef INK_NO_FMA
            refuse("tail unsupported in INK_NO_FMA build");
#endif
            if (nj != 1 || js[0].kind != xd::EK_Q8 || has_q6c) refuse("tail requires single Q8E job without Q6C");
            const int rows = js[0].rows, ldy = js[0].ldy;
            if (rows < 16 || rows % 16) refuse("tail rows % 16");
            if (!aligned(ts->cv, 4) || !aligned(ts->si, 4) || !aligned(ts->so, 4)) refuse("tail cv/si/so 4-byte alignment");
            if (!(ts->sc >= -1e30f)) refuse("tail sc must be >= -1e30f (opaque zero bit barrier)");

            const size_t cv_need = (size_t)rows * 4u, st_need = (size_t)rows * 3u;
            if (ts->cv_floats < cv_need || ts->si_floats < st_need || ts->so_floats < st_need)
                refuse("tail cv/si/so capacity too small");

            size_t cv_bytes = 0, st_bytes = 0;
            if (!mul_ok(cv_need, sizeof(float), cv_bytes) || !mul_ok(st_need, sizeof(float), st_bytes))
                refuse("tail cv/si/so byte size overflow");

            Range rcv{}, rsi{}, rso{}, rstok{}, rres{}, rfo{};
            if (!make_range(ts->cv, cv_bytes, rcv) || !make_range(ts->si, st_bytes, rsi) ||
                !make_range(ts->so, st_bytes, rso))
                refuse("tail cv/si/so address overflow");
            if (overlap(ry[0], rcv) || overlap(ry[0], rsi) || overlap(ry[0], rso)) refuse("y overlaps tail buffers");
            if (overlap(rso, rw[0]) || overlap(rso, rp[0]) || overlap(rso, rcv)) refuse("so overlaps inputs");
            if (ts->so != ts->si && overlap(rso, rsi)) refuse("so partially overlaps si");

            if (ts->stok) {
                if (!aligned(ts->stok, 4) || ts->sst == 0) refuse("tail stok alignment or sst");
                if (mst > 2 && ts->sst < st_need) refuse("tail sst < 3*rows");
                if (mst > 1) {
                    size_t off = 0, stok_need = 0, stok_bytes = 0;
                    if (!mul_ok((size_t)(mst - 2), ts->sst, off) || !add_ok(off, st_need, stok_need) ||
                        !mul_ok(stok_need, sizeof(float), stok_bytes))
                        refuse("tail stok size overflow");
                    if (ts->stok_floats < stok_need) refuse("tail stok capacity too small");
                    if (!make_range(ts->stok, stok_bytes, rstok)) refuse("tail stok address overflow");
                    if (overlap(rstok, rw[0]) || overlap(rstok, rp[0]) || overlap(rstok, ry[0]) ||
                        overlap(rstok, rcv) || overlap(rstok, rsi) || overlap(rstok, rso))
                        refuse("stok overlaps another buffer");
                }
            }
            if (ts->res) {
                if (!aligned(ts->res, 16) || !aligned(ts->fo, 16)) refuse("tail res/fo 16-byte alignment");
                size_t rf_need = 0, rf_bytes = 0, t = 0;
                if (!mul_ok((size_t)(mst - 1), (size_t)ldy, t) || !add_ok(t, (size_t)rows, rf_need) ||
                    !mul_ok(rf_need, sizeof(float), rf_bytes))
                    refuse("tail res/fo size overflow");
                if (ts->res_floats < rf_need || ts->fo_floats < rf_need) refuse("tail res/fo capacity too small");
                if (!make_range(ts->res, rf_bytes, rres) || !make_range(ts->fo, rf_bytes, rfo))
                    refuse("tail res/fo address overflow");
                if (overlap(ry[0], rres) || overlap(ry[0], rfo) || overlap(rso, rres) || overlap(rso, rfo) ||
                    overlap(rfo, rw[0]) || overlap(rfo, rp[0]) || overlap(rfo, rcv) || overlap(rfo, rsi) ||
                    overlap(rfo, rres))
                    refuse("fo/res overlaps another buffer");
                if (ts->stok && mst > 1 && (overlap(rfo, rstok) || overlap(rres, rstok)))
                    refuse("fo/res overlaps stok");
            }

            plan.has_tail_ = true;
            plan.tl_ = xd::EjTail{ts->cv, ts->si, ts->so, ts->stok, ts->res, ts->fo, ts->sst, ts->sc};
        }
        return plan;
    }

    int mr() const noexcept { return mr_; }
    bool has_q6c() const noexcept { return has_q6c_; }
    bool has_tail() const noexcept { return has_tail_; }
    int cols() const noexcept { return cols_; }
    int mst() const noexcept { return mst_; }
    int ng() const noexcept { return cols_ / COLS_BLK; }
    int cm() const noexcept { return cols_ | (mst_ << 16); }
    const xd::EJobs &jobs() const noexcept { return jb_; }
    const xd::EjTail &tail() const noexcept { return tl_; }
    size_t threads() const noexcept { return (size_t)jb_.nrb * (size_t)ng(); }

private:
    EjPlan(int mr, bool has_q6c, int cols, int mst) noexcept : mr_(mr), cols_(cols), mst_(mst), has_q6c_(has_q6c) {}
    int mr_, cols_, mst_;
    bool has_q6c_, has_tail_ = false;
    xd::EJobs jb_{};
    xd::EjTail tl_{};
};

// Dedicated single-job Q8E plan for w:attn_output (WO_COLS = 3072, ng = 12).
class WoPlan {
public:
    WoPlan() = delete;
    WoPlan(const WoPlan &) = default;
    WoPlan(WoPlan &&) = default;
    WoPlan &operator=(const WoPlan &) = delete;
    WoPlan &operator=(WoPlan &&) = delete;

    static WoPlan make(int mr, int rows, int mst, int ldy, const uint8_t *W, size_t w_bytes,
                       const uint16_t *P, size_t p_bytes, float *y, size_t y_bytes, const TailSpec *ts = nullptr) {
        JobSpec js{};
        js.w = W; js.w_bytes = w_bytes; js.kind = xd::EK_Q8; js.rows = rows;
        js.p = P; js.p_bytes = p_bytes; js.y = y; js.y_bytes = y_bytes; js.ldy = ldy;
        EjPlan ep = EjPlan::make(mr, false, WO_COLS, mst, &js, 1, ts);
        return WoPlan(mr, rows, mst, ldy, W, P, y, ep.has_tail(), ep.tail());
    }

    int mr() const noexcept { return mr_; }
    int rows() const noexcept { return rows_; }
    int mst() const noexcept { return mst_; }
    int ldy() const noexcept { return ldy_; }
    bool has_tail() const noexcept { return has_tail_; }
    const uint8_t *W() const noexcept { return W_; }
    const uint16_t *P() const noexcept { return P_; }
    float *y() const noexcept { return y_; }
    const xd::EjTail &tail() const noexcept { return tl_; }
    size_t threads() const noexcept { return (size_t)(rows_ / ROWS) * (size_t)WO_NG; }

private:
    WoPlan(int mr, int rows, int mst, int ldy, const uint8_t *W, const uint16_t *P, float *y, bool ht, xd::EjTail tl) noexcept
        : mr_(mr), rows_(rows), mst_(mst), ldy_(ldy), has_tail_(ht), W_(W), P_(P), y_(y), tl_(tl) {}
    int mr_, rows_, mst_, ldy_;
    bool has_tail_;
    const uint8_t *W_;
    const uint16_t *P_;
    float *y_;
    xd::EjTail tl_;
};

// ---- Shared ESIMD building blocks (bit-exact with XDGroupEJ & XQ6C) --------------------------------------------

namespace kdetail {

// Convert 1 step (16 inputs x 16 rows = 256 bytes at offset 256*s of a 512-byte Q8E/Q6E block) into DPAS B operand.
// Exact same "pairs" instruction sequence as XDGroupEJ::group (xmx_esimd.hpp:371-383).
template <int S>
SYCL_ESIMD_FUNCTION inline es::simd<sycl::ext::oneapi::bfloat16, 256>
pairs_from_blk(es::simd<uint32_t, 128> &cw_blk) {
    auto cb = cw_blk.template bit_cast_view<int8_t>();
    es::simd<uint32_t, 128> bq;
    auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int o = 64 * (4 * S + kk / 2) + 2 * (kk % 2);
        es::simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
        es::simd<float, 16> f0 = cb.template select<16, 4>(o);
        bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
        auto f0w = f0.template bit_cast_view<uint16_t>();
        bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
    }
    return bq.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
}

// Q6C step decode from a 2-step block (nw_blk: 64 u32 = 256 B; cw_blk: 32 u32 = 128 B). Exact match with q6c::Dec.
template <int S>
SYCL_ESIMD_FUNCTION inline es::simd<sycl::ext::oneapi::bfloat16, 256>
pairs_from_q6c_blk(es::simd<uint32_t, 64> &nw_blk, es::simd<uint32_t, 32> &cw_blk) {
    const es::simd<uint32_t, 16> n0 = nw_blk.template select<16, 1>(32 * S);
    const es::simd<uint32_t, 16> n1 = nw_blk.template select<16, 1>(32 * S + 16);
    const es::simd<uint32_t, 16> cr = cw_blk.template select<16, 1>(16 * S);
    es::simd<uint32_t, 64> d;
    d.template select<16, 1>(0)  = q6c::codes4<0>(n0, cr);
    d.template select<16, 1>(16) = q6c::codes4<1>(n0, cr);
    d.template select<16, 1>(32) = q6c::codes4<2>(n1, cr);
    d.template select<16, 1>(48) = q6c::codes4<3>(n1, cr);
    es::simd<uint32_t, 128> bq = q6c::Dec::pairs(d);
    return bq.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
}

// One 32-input Q8E block (j) compute: loads PE parts (PA_MODE=0 per step, PA_MODE=1 per block), runs 2x3 DPAS, FMA.
template <int MR, int PA_MODE>
SYCL_ESIMD_FUNCTION inline void
compute_q8_blk(es::simd<uint32_t, 128> &cw_blk, es::simd<uint16_t, 16> s16,
               const uint16_t *pg, size_t ps, int j,
               es::simd<float, MR * 16> &g, const es::simd<float, MR * 16> &zero) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<uint16_t, (PA_MODE == PA_BLK ? MR * 32 : 16)> pa_blk[3];
    if constexpr (PA_MODE == PA_BLK) {
#pragma unroll
        for (int p = 0; p < 3; ++p)
            pa_blk[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
    }
    es::simd<float, MR * 16> c;
    auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, (PA_MODE == PA_STEP ? MR * 16 : 16)> pa_s[3];
        if constexpr (PA_MODE == PA_STEP) {
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
        }
        const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_blk<S>(cw_blk);
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            es::simd<uint16_t, MR * 16> a;
            if constexpr (PA_MODE == PA_STEP) a = pa_s[p];
            else a = pa_blk[p].template select<MR * 16, 1>(S * MR * 16);
            const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab = a.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
            c = ex::dpas<8, MR, float, float>((S == 0 && p == 0) ? zero : c, B, ab);
        }
    };
    run_step.template operator()<0>();
    run_step.template operator()<1>();
    const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
    for (int t = 0; t < MR; ++t)
        g.template select<16, 1>(16 * t) = esx::fma(dj, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                    es::simd<float, 16>(g.template select<16, 1>(16 * t)));
}

// One 32-input Q6E block (j) compute: rescales per step (2 steps of 16 inputs).
template <int MR, int PA_MODE>
SYCL_ESIMD_FUNCTION inline void
compute_q6e_blk(es::simd<uint32_t, 128> &cw_blk, es::simd<float, 32> &s6_blk,
                const uint16_t *pg, size_t ps, int j,
                es::simd<float, MR * 16> &g, const es::simd<float, MR * 16> &zero) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<uint16_t, (PA_MODE == PA_BLK ? MR * 32 : 16)> pa_blk[3];
    if constexpr (PA_MODE == PA_BLK) {
#pragma unroll
        for (int p = 0; p < 3; ++p)
            pa_blk[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
    }
    auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, (PA_MODE == PA_STEP ? MR * 16 : 16)> pa_s[3];
        if constexpr (PA_MODE == PA_STEP) {
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
        }
        const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_blk<S>(cw_blk);
        es::simd<float, MR * 16> c;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            es::simd<uint16_t, MR * 16> a;
            if constexpr (PA_MODE == PA_STEP) a = pa_s[p];
            else a = pa_blk[p].template select<MR * 16, 1>(S * MR * 16);
            const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab = a.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
            c = ex::dpas<8, MR, float, float>(p == 0 ? zero : c, B, ab);
        }
        const es::simd<float, 16> ds = s6_blk.template select<16, 1>(16 * S);
#pragma unroll
        for (int t = 0; t < MR; ++t)
            g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                        es::simd<float, 16>(g.template select<16, 1>(16 * t)));
    };
    run_step.template operator()<0>();
    run_step.template operator()<1>();
}

// One 32-input Q6C block (j) compute: streams nibbles (256 B) + crumbs (128 B) + int8 scales (32 B).
template <int MR, int PA_MODE>
SYCL_ESIMD_FUNCTION inline void
compute_q6c_blk(es::simd<uint32_t, 64> &nw_blk, es::simd<uint32_t, 32> &cw_blk, es::simd<uint32_t, 8> &sw_blk,
                const es::simd<float, 16> &df, const uint16_t *pg, size_t ps, int j,
                es::simd<float, MR * 16> &g, const es::simd<float, MR * 16> &zero) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<uint16_t, (PA_MODE == PA_BLK ? MR * 32 : 16)> pa_blk[3];
    if constexpr (PA_MODE == PA_BLK) {
#pragma unroll
        for (int p = 0; p < 3; ++p)
            pa_blk[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
    }
    auto sb = sw_blk.template bit_cast_view<int8_t>();
    auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
        es::simd<uint16_t, (PA_MODE == PA_STEP ? MR * 16 : 16)> pa_s[3];
        if constexpr (PA_MODE == PA_STEP) {
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
        }
        const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_q6c_blk<S>(nw_blk, cw_blk);
        es::simd<float, MR * 16> c;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            es::simd<uint16_t, MR * 16> a;
            if constexpr (PA_MODE == PA_STEP) a = pa_s[p];
            else a = pa_blk[p].template select<MR * 16, 1>(S * MR * 16);
            const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab = a.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
            c = ex::dpas<8, MR, float, float>(p == 0 ? zero : c, B, ab);
        }
        const es::simd<float, 16> scf = sb.template select<16, 1>(16 * S);
        const es::simd<float, 16> ds = df * scf;
#pragma unroll
        for (int t = 0; t < MR; ++t)
            g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                        es::simd<float, 16>(g.template select<16, 1>(16 * t)));
    };
    run_step.template operator()<0>();
    run_step.template operator()<1>();
}

// Group compute for Q8E (256 inputs = 8 blocks of 32).
template <int MR, int STRM, int PA_MODE>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16>
group_q8(const uint8_t *wp, const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    es::simd<float, MR * 16> g = 0.0f;
    const es::simd<float, MR * 16> zero = 0.0f;

    if constexpr (STRM == STRM_2) {
        es::simd<uint32_t, 128> cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 128> cw1 =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), al);
            es::simd<uint16_t, 32> sp =
                es::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t *>(wp + 4096 + 32 * j), al);
            compute_q8_blk<MR, PA_MODE>(cw0, sp.template select<16, 1>(0), pg, ps, j, g, zero);
            if (j < 6) {
                cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 2)), al);
            }
            compute_q8_blk<MR, PA_MODE>(cw1, sp.template select<16, 1>(16), pg, ps, j + 1, g, zero);
        }
    } else {
        if constexpr (STRM == STRM_1PF) {
            es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 4096), pf);
        }
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 128> cw_j =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            if constexpr (STRM == STRM_1PF) {
                if (j < 7) {
                    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), pf);
                    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1) + 256), pf);
                }
            }
            es::simd<uint16_t, 16> s16 =
                es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(wp + 4096 + 32 * j), al);
            compute_q8_blk<MR, PA_MODE>(cw_j, s16, pg, ps, j, g, zero);
        }
    }
    return g;
}

// Group compute for Q6E (256 inputs = 8 blocks of 32, 16 float-scale steps).
template <int MR, int STRM, int PA_MODE>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16>
group_q6e(const uint8_t *wp, const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    es::simd<float, MR * 16> g = 0.0f;
    const es::simd<float, MR * 16> zero = 0.0f;

    if constexpr (STRM == STRM_2) {
        es::simd<uint32_t, 128> cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 128> cw1 =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), al);
            es::simd<float, 32> s6_0 =
                es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
            compute_q6e_blk<MR, PA_MODE>(cw0, s6_0, pg, ps, j, g, zero);
            if (j < 6) {
                cw0 = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 2)), al);
            }
            es::simd<float, 32> s6_1 =
                es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * (j + 1)), al);
            compute_q6e_blk<MR, PA_MODE>(cw1, s6_1, pg, ps, j + 1, g, zero);
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 128> cw_j =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            if constexpr (STRM == STRM_1PF) {
                if (j < 7) {
                    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1)), pf);
                    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 512 * (j + 1) + 256), pf);
                }
            }
            es::simd<float, 32> s6_j =
                es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
            compute_q6e_blk<MR, PA_MODE>(cw_j, s6_j, pg, ps, j, g, zero);
        }
    }
    return g;
}

// Group compute for Q6C (compact 3328 B body + 32 B d trailer; streams 2 steps/iter, 6.5-13 GRFs instead of 52).
template <int MR, int STRM, int PA_MODE>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16>
group_q6c(const uint8_t *wp, const uint8_t *dp, const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    const es::simd<float, 16> df = q6c::Dec::base<q6c::CVT_INT>(dp);
    es::simd<float, MR * 16> g = 0.0f;
    const es::simd<float, MR * 16> zero = 0.0f;

    if constexpr (STRM == STRM_2) {
        es::simd<uint32_t, 64> nw0 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + q6c::NIB_OFF), al);
        es::simd<uint32_t, 32> cw0 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + q6c::CR_OFF), al);
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            es::simd<uint32_t, 64> nw1 =
                es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + q6c::NIB_OFF + 256 * (j + 1)), al);
            es::simd<uint32_t, 32> cw1 =
                es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + q6c::CR_OFF + 128 * (j + 1)), al);
            es::simd<uint32_t, 16> swp =
                es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(wp + q6c::SC_OFF + 32 * j), al);
            es::simd<uint32_t, 8> sw0 = swp.template select<8, 1>(0);
            compute_q6c_blk<MR, PA_MODE>(nw0, cw0, sw0, df, pg, ps, j, g, zero);
            if (j < 6) {
                nw0 = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + q6c::NIB_OFF + 256 * (j + 2)), al);
                cw0 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + q6c::CR_OFF + 128 * (j + 2)), al);
            }
            es::simd<uint32_t, 8> sw1 = swp.template select<8, 1>(8);
            compute_q6c_blk<MR, PA_MODE>(nw1, cw1, sw1, df, pg, ps, j + 1, g, zero);
        }
    } else {
        if constexpr (STRM == STRM_1PF) {
            es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + q6c::SC_OFF), pf);
        }
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            es::simd<uint32_t, 64> nw_j =
                es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + q6c::NIB_OFF + 256 * j), al);
            es::simd<uint32_t, 32> cw_j =
                es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + q6c::CR_OFF + 128 * j), al);
            if constexpr (STRM == STRM_1PF) {
                if (j < 7) {
                    es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + q6c::NIB_OFF + 256 * (j + 1)), pf);
                    es::prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + q6c::CR_OFF + 128 * (j + 1)), pf);
                }
            }
            es::simd<uint32_t, 8> sw_j =
                es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(wp + q6c::SC_OFF + 32 * j), al);
            compute_q6c_blk<MR, PA_MODE>(nw_j, cw_j, sw_j, df, pg, ps, j, g, zero);
        }
    }
    return g;
}

// Group compute for BFE (already streams 1024 B per block j; rolled for compact I-cache).
template <int MR, int STRM, int PA_MODE>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16>
group_bf(const uint8_t *wp, const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    es::simd<float, MR * 16> g = 0.0f;
    const es::simd<float, MR * 16> zero = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<uint16_t, (PA_MODE == PA_BLK ? MR * 32 : 16)> pa_blk[3];
        if constexpr (PA_MODE == PA_BLK) {
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_blk[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
        }
        if constexpr (STRM == STRM_1PF) {
            if (j < 7) {
                es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 1024 * (j + 1)), pf);
                es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 1024 * (j + 1) + 256), pf);
                es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 1024 * (j + 1) + 512), pf);
                es::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 1024 * (j + 1) + 768), pf);
            }
        }
        es::simd<float, MR * 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, (PA_MODE == PA_STEP ? MR * 16 : 16)> pa_s[3];
            if constexpr (PA_MODE == PA_STEP) {
#pragma unroll
                for (int p = 0; p < 3; ++p)
                    pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
            }
            es::simd<uint32_t, 128> b2 =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j + 512 * S), al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = b2.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                es::simd<uint16_t, MR * 16> a;
                if constexpr (PA_MODE == PA_STEP) a = pa_s[p];
                else a = pa_blk[p].template select<MR * 16, 1>(S * MR * 16);
                const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab = a.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
                c = ex::dpas<8, MR, float, float>((S == 0 && p == 0) ? zero : c, B, ab);
            }
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
#pragma unroll
        for (int t = 0; t < MR; ++t)
            g.template select<16, 1>(16 * t) = esx::fma(es::simd<float, 16>(1.0f),
                                                        es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                        es::simd<float, 16>(g.template select<16, 1>(16 * t)));
    }
    return g;
}

// Wide ascending SLM fold for ONE token row `t` stored contiguously at `base = t * NGM * 64` (PAR_RED=true).
template <int FIXED_NG = 0>
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> fold_row_transposed(int ng, int t) {
    const uint32_t base = (uint32_t)(t * NGM * 64);
    es::simd<float, 16> tot = 0.0f;
    if constexpr (FIXED_NG == NGM) {
        es::simd<float, NGM * 16> sv;
        sv.template select<128, 1>(0) = es::slm_block_load<float, 128>(base);
        sv.template select<64, 1>(128) = es::slm_block_load<float, 64>(base + 512u);
#pragma unroll
        for (int q = 0; q < NGM; ++q) tot = tot + sv.template select<16, 1>(16 * q);
    } else if (ng == NGM) {
        es::simd<float, NGM * 16> sv;
        sv.template select<128, 1>(0) = es::slm_block_load<float, 128>(base);
        sv.template select<64, 1>(128) = es::slm_block_load<float, 64>(base + 512u);
#pragma unroll
        for (int q = 0; q < NGM; ++q) tot = tot + sv.template select<16, 1>(16 * q);
    } else if (ng == 9) {
        es::simd<float, 128> sv0 = es::slm_block_load<float, 128>(base);
        es::simd<float, 16> sv1 = es::slm_block_load<float, 16>(base + 512u);
#pragma unroll
        for (int q = 0; q < 8; ++q) tot = tot + sv0.template select<16, 1>(16 * q);
        tot = tot + sv1;
    } else {
        for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, 16>(base + (uint32_t)(q * 64));
    }
    return tot;
}

// Store group partial sums to SLM: transposed (live rows t < mst only) when PAR_RED, else incumbent contiguous block.
template <int MR, bool PAR_RED>
SYCL_ESIMD_FUNCTION inline void store_slm(int gi, int mst, es::simd<float, MR * 16> &g) {
    if constexpr (PAR_RED) {
#pragma unroll
        for (int t = 0; t < MR; ++t) {
            if (t < mst) {
                es::simd<float, 16> gt = g.template select<16, 1>(16 * t);
                es::slm_block_store<float, 16>((uint32_t)((t * NGM + gi) * 64), gt);
            }
        }
    } else {
        es::slm_block_store<float, MR * 16>((uint32_t)(gi * MR * 16 * 4), g);
    }
}

// Normal (non-tail) SLM fold + output stores.
template <int MR, bool PAR_RED, int FIXED_NG = 0, bool ALLOW_HALF = true>
SYCL_ESIMD_FUNCTION inline void reduce_and_store(int gi, int ng, int r16, int rv, int mst, int ldy, float *y) {
    es::barrier();
    if constexpr (PAR_RED) {
        const bool half = ALLOW_HALF ? (rv - r16 * 16 < 16) : false;
        if constexpr (FIXED_NG >= MR) {
            if (gi < mst) {
                es::simd<float, 16> tot = fold_row_transposed<FIXED_NG>(ng, gi);
                if (half) es::block_store<float, 8>(y + (size_t)gi * ldy + r16 * 16, tot.template select<8, 1>(0));
                else es::block_store<float, 16>(y + (size_t)gi * ldy + r16 * 16, tot);
            }
        } else {
            for (int t = gi; t < mst; t += ng) {
                es::simd<float, 16> tot = fold_row_transposed<0>(ng, t);
                if (half) es::block_store<float, 8>(y + (size_t)t * ldy + r16 * 16, tot.template select<8, 1>(0));
                else es::block_store<float, 16>(y + (size_t)t * ldy + r16 * 16, tot);
            }
        }
    } else {
        if (gi == 0) {
            es::simd<float, MR * 16> tot = 0.0f;
            for (int q = 0; q < ng; ++q)
                tot = tot + es::slm_block_load<float, MR * 16>((uint32_t)(q * MR * 16 * 4));
            const bool half = ALLOW_HALF ? (rv - r16 * 16 < 16) : false;
#pragma unroll
            for (int t = 0; t < MR; ++t)
                if (t < mst) {
                    if (half) es::block_store<float, 8>(y + (size_t)t * ldy + r16 * 16, tot.template select<8, 1>(16 * t));
                    else es::block_store<float, 16>(y + (size_t)t * ldy + r16 * 16, tot.template select<16, 1>(16 * t));
                }
        }
    }
}

// Prefetch tail taps, states, and residuals for thread 0 while group computes.
template <int MR>
SYCL_ESIMD_FUNCTION inline void prefetch_tail(const xd::EjTail &tl, int r16, int mst, int ldy) {
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch<float, 64>(tl.cv + (size_t)r16 * 64, pf);
    es::prefetch<float, 32>(tl.si + (size_t)r16 * 48, pf);
    es::prefetch<float, 16>(tl.si + (size_t)r16 * 48 + 32, pf);
    if (tl.res)
#pragma unroll
        for (int t = 0; t < MR; ++t)
            if (t < mst) es::prefetch<float, 16>(tl.res + (size_t)t * ldy + r16 * 16, pf);
}

// Streaming 1-token-at-a-time EjTail (zero-spill even at MR=8, 100% bit-exact with XDGroupEJ::tail & fz::attn_tail).
template <int MR, bool PAR_RED, int FIXED_NG = 0>
SYCL_ESIMD_FUNCTION inline void run_tail(const xd::EjTail &tl, int gi, int r16, int ng, int mst, int ldy, float *y) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, 16> s0, s1, s2, w0, w1, w2, w3;
    if (gi == 0) {
        const es::simd<uint32_t, 16> o3(0u, 12u), o4(0u, 16u);
        const float *sp = tl.si + (size_t)r16 * 48, *tp = tl.cv + (size_t)r16 * 64;
        s0 = es::gather<float, 16>(sp, o3);
        s1 = es::gather<float, 16>(sp, o3 + 4u);
        s2 = es::gather<float, 16>(sp, o3 + 8u);
        w0 = es::gather<float, 16>(tp, o4);
        w1 = es::gather<float, 16>(tp, o4 + 4u);
        w2 = es::gather<float, 16>(tp, o4 + 8u);
        w3 = es::gather<float, 16>(tp, o4 + 12u);
    }
    es::barrier();
    if (gi != 0) return;

    auto mac16 = [](const es::simd<float, 16> &acc, const es::simd<float, 16> &a, const es::simd<float, 16> &b) SYCL_ESIMD_FUNCTION {
#ifdef INK_NO_FMA
        const es::simd<float, 16> p = a * b;
        return es::simd<float, 16>(acc + p);
#else
        return es::simd<float, 16>(esx::fma(a, b, acc));
#endif
    };
    const uint32_t zmask = (uint32_t)(tl.sc < -1e30f);
    const es::simd<uint32_t, 16> o3(0u, 12u);
    es::simd<float, 16> a0 = s0, a1 = s1, a2 = s2;

#pragma unroll 1
    for (int t = 0; t < mst; ++t) {
        es::simd<float, 16> x3;
        if constexpr (PAR_RED) {
            x3 = fold_row_transposed<FIXED_NG>(ng, t);
        } else {
            x3 = 0.0f;
            for (int q = 0; q < ng; ++q)
                x3 = x3 + es::slm_block_load<float, 16>((uint32_t)((q * MR + t) * 64));
        }
        es::simd<float, 16> s = mac16(es::simd<float, 16>(0.0f), a0, w0);
        s = mac16(s, a1, w1);
        s = mac16(s, a2, w2);
        s = mac16(s, x3, w3);
        es::simd<float, 16> o = (x3 + s) * tl.sc;
        es::block_store<float, 16>(y + (size_t)t * ldy + r16 * 16, o);
        if (tl.res) {
            es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
            const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
            const es::simd<float, 16> rv16 = es::block_load<float, 16>(tl.res + (size_t)t * ldy + r16 * 16, al);
            es::block_store<float, 16>(tl.fo + (size_t)t * ldy + r16 * 16, rv16 + o_rnd);
        }
        float *sv = t == mst - 1 ? tl.so : tl.stok ? tl.stok + (size_t)t * tl.sst : nullptr;
        if (sv) {
            sv += (size_t)r16 * 48;
            es::scatter<float, 16>(sv, o3, a1);
            es::scatter<float, 16>(sv, o3 + 4u, a2);
            es::scatter<float, 16>(sv, o3 + 8u, x3);
        }
        a0 = a1; a1 = a2; a2 = x3;
    }
}

} // namespace kdetail

// ---- Kernel 1: Multi-job Attention-Input / General XDGroupEJFast (explicit grf_size<128>) ----------------------

template <int MR, int STRM = STRM_2, bool PAR_RED = true, int PA_MODE = PA_STEP, bool HAS_Q6C = false, bool HAS_TAIL = false>
struct XDGroupEJFast {
    static_assert(MR == 2 || MR == 4 || MR == 8, "XDGroupEJFast: power-of-two MR in {2, 4, 8}");
    static_assert(STRM == STRM_1 || STRM == STRM_2 || STRM == STRM_1PF, "XDGroupEJFast: STRM in {1, 2, 3}");
    static_assert(PA_MODE == PA_STEP || PA_MODE == PA_BLK, "XDGroupEJFast: PA_MODE in {0, 1}");
    static_assert(!(HAS_Q6C && HAS_TAIL), "XDGroupEJFast: tail is Q8E-only");

    xd::EJobs jb;
    int cm;
    [[no_unique_address]] std::conditional_t<HAS_TAIL, xd::EjTail, xd::EjNone> tl;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<NGM * MR * 16 * 4>();
        const int cols = cm & 0xffff, mst = cm >> 16;
        const int ng = cols / COLS_BLK, gi = (int)it.get_local_id(0), w = (int)it.get_group(0);
        const uint8_t *jW = jb.j[0].W;
        const uint16_t *jP = jb.j[0].P;
        float *jy = jb.j[0].y;
        int jlk = jb.j[0].lk, jrb0 = jb.j[0].rb0;
#pragma unroll
        for (int k = 1; k < JOBS_MAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jW = jb.j[k].W;
                jP = jb.j[k].P;
                jy = jb.j[k].y;
                jlk = jb.j[k].lk;
                jrb0 = jb.j[k].rb0;
            }
        }
        const int r16 = w - jrb0;
        const int ldy = jlk & 0x3fff, rv = (jlk >> 14) & 0x3fff;
        const int kj = (jlk >> 28) & 3;
        const size_t ps = (size_t)cols * MR;
        const uint16_t *pg = jP + (size_t)gi * 8 * 2 * MR * 16;
        const size_t u = (size_t)r16 * ng + gi;

        if constexpr (HAS_TAIL) {
            if (tl.cv && gi == 0) kdetail::prefetch_tail<MR>(tl, r16, mst, ldy);
        }

        es::simd<float, MR * 16> g;
        if (kj == xd::EK_BF) {
            g = kdetail::group_bf<MR, STRM, PA_MODE>(jW + u * 8192u, pg, ps);
        } else if (kj == xd::EK_Q6) {
            if constexpr (HAS_Q6C) {
                g = kdetail::group_q6c<MR, STRM, PA_MODE>(jW + u * (size_t)q6c::BODY,
                                                          jW + (size_t)(rv >> 4) * ng * (size_t)q6c::BODY + u * (size_t)q6c::DB,
                                                          pg, ps);
            } else {
                g = kdetail::group_q6e<MR, STRM, PA_MODE>(jW + u * (size_t)xd::TG6, pg, ps);
            }
        } else {
            g = kdetail::group_q8<MR, STRM, PA_MODE>(jW + u * (size_t)xd::TG, pg, ps);
        }

        kdetail::store_slm<MR, PAR_RED>(gi, mst, g);
        if constexpr (HAS_TAIL) {
            if (tl.cv) {
                kdetail::run_tail<MR, PAR_RED, 0>(tl, gi, r16, ng, mst, ldy, jy);
                return;
            }
        }
        kdetail::reduce_and_store<MR, PAR_RED, 0, true>(gi, ng, r16, rv, mst, ldy, jy);
    }
};

static_assert(sizeof(XDGroupEJFast<8, STRM_2, true, PA_STEP, false, false>) == 272 &&
                  sizeof(XDGroupEJFast<8, STRM_2, true, PA_STEP, true, false>) == 272,
              "XDGroupEJFast without tail must remain 272 bytes");

template <int MR, int STRM = STRM_2, bool PAR_RED = true, int PA_MODE = PA_STEP, bool HAS_Q6C = false, bool HAS_TAIL = false>
inline sycl::event launch_ej(sycl::queue &q, const EjPlan &plan) {
    if (plan.mr() != MR || plan.has_q6c() != HAS_Q6C)
        throw std::invalid_argument("xdm28::launch_ej: plan mr/has_q6c mismatch");
    if (plan.has_tail() && !HAS_TAIL)
        throw std::invalid_argument("xdm28::launch_ej: plan requires HAS_TAIL=true");
    XDGroupEJFast<MR, STRM, PAR_RED, PA_MODE, HAS_Q6C, HAS_TAIL> fn{plan.jobs(), plan.cm(), {}};
    if constexpr (HAS_TAIL) fn.tl = plan.tail();
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.ng())), fn);
}

// ---- Kernel 2: Specialized Single-Job Attention-Output XWoQ8Fast (WO_COLS=3072, ng=12, Q8E-only, grf_size<128>) ----

template <int MR, int STRM = STRM_2, bool PAR_RED = true, int PA_MODE = PA_STEP, bool TAIL = false>
struct XWoQ8Fast {
    static_assert(MR == 2 || MR == 4 || MR == 8, "XWoQ8Fast: power-of-two MR in {2, 4, 8}");
    static_assert(STRM == STRM_1 || STRM == STRM_2 || STRM == STRM_1PF, "XWoQ8Fast: STRM in {1, 2, 3}");
    static_assert(PA_MODE == PA_STEP || PA_MODE == PA_BLK, "XWoQ8Fast: PA_MODE in {0, 1}");

    const uint8_t *W;
    const uint16_t *P;
    float *y;
    int ldy;
    int mst;
    [[no_unique_address]] std::conditional_t<TAIL, xd::EjTail, xd::EjNone> tl;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<WO_NG * MR * 16 * 4>();
        const int gi = (int)it.get_local_id(0), r16 = (int)it.get_group(0);
        constexpr size_t ps = (size_t)WO_COLS * MR;
        const uint16_t *pg = P + (size_t)gi * 8 * 2 * MR * 16;

        if constexpr (TAIL) {
            if (gi == 0) kdetail::prefetch_tail<MR>(tl, r16, mst, ldy);
        }

        es::simd<float, MR * 16> g =
            kdetail::group_q8<MR, STRM, PA_MODE>(W + ((size_t)r16 * WO_NG + gi) * (size_t)xd::TG, pg, ps);

        kdetail::store_slm<MR, PAR_RED>(gi, mst, g);
        if constexpr (TAIL) {
            kdetail::run_tail<MR, PAR_RED, WO_NG>(tl, gi, r16, WO_NG, mst, ldy, y);
        } else {
            kdetail::reduce_and_store<MR, PAR_RED, WO_NG, false>(gi, WO_NG, r16, 16, mst, ldy, y);
        }
    }
};

template <int MR, int STRM = STRM_2, bool PAR_RED = true, int PA_MODE = PA_STEP, bool TAIL = false>
inline sycl::event launch_wo(sycl::queue &q, const WoPlan &plan) {
    if (plan.mr() != MR || plan.has_tail() != TAIL)
        throw std::invalid_argument("xdm28::launch_wo: plan mr/tail mismatch");
    XWoQ8Fast<MR, STRM, PAR_RED, PA_MODE, TAIL> fn{plan.W(), plan.P(), plan.y(), plan.ldy(), plan.mst(), {}};
    if constexpr (TAIL) fn.tl = plan.tail();
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)WO_NG)), fn);
}

// Production Win #39 fast launchers (Tier-1 Gate #15 winner: STRM_1, PAR_RED=true, PA_STEP; grf_size<128>, 0 spills).
template <int MR, bool HAS_Q6C = false, bool HAS_TAIL = false>
inline sycl::event launch_ej_fast(sycl::queue &q, const EjPlan &plan) {
    return launch_ej<MR, STRM_1, true, PA_STEP, HAS_Q6C, HAS_TAIL>(q, plan);
}
template <int MR, bool TAIL = false>
inline sycl::event launch_wo_fast(sycl::queue &q, const WoPlan &plan) {
    return launch_wo<MR, STRM_1, true, PA_STEP, TAIL>(q, plan);
}

} // namespace ink::xdm28
