// xmx_q6c_dense.hpp: super-tiled Q6C prompt GEMM (T > 8, matching xd::dense<4,4,2,2,4,false,8,false,true,false,true>
// on K_Q6_KE bit-for-bit in both FMA and -DINK_NO_FMA builds, directly reading K_Q6_KC's 3,360 B/tile layout).
//
// Arithmetic (identical to xd::XDense<4,4,2,2,4,false,8,false,true,false,true> and XQ6C / XDGroupEJ<EK_Q6>):
//   - Inputs: xd::split BF16 parts P[3][Mpad][cols] with part stride pp (tokens >= Mst padded to 0 up to Mpad % 64 == 0).
//   - Weights: Q6C compact tiles (xmx_q6e_compact.hpp: BODY = 3,328 B per 16x256 tile at u * BODY, DB = 32 B of fp16 d
//     at nt * BODY + u * DB; total 3,360 B/tile vs Q6E's 5,120 B/tile, saving 34.375% weight traffic).
//   - Per 64-token x 128-row work-group (SM=4 x SR=4 = 16 sub-groups of 16 lanes; NM=2 x NB=2 = 16 tokens x 32 rows per
//     sub-group), double-buffered SLM staging of KC=4 steps (64 inputs) per chunk (CPG=4 chunks per 256-input super-block):
//     each sub-group cooperatively fetches NU=2 (tile, step) units of Q6C nibbles (128 B block read), crumbs (64 B block
//     read), int8 scales (16 B), and once per super-block (c % CPG == 0) the 16 fp16 bases d (32 B).
//   - Decode into SLM produces the exact same 128 uint32 packed BF16 B-operand words (codes4 + bf16 pairs) and exact same
//     16 fp32 scale words (h2f_bits(d) * float(sc), integer IEEE binary16->binary32 avoiding any subnormal flush) as Q6E.
//   - Inner loop: per step s of 16 inputs, one DPAS chain from +0 over the 3 BF16 input parts (a0, a1, a2), then
//     gs = sycl::fma(ds, c1, gs) (explicit FMA in both FMA and -DINK_NO_FMA builds); at each 256-input super-block
//     boundary (every CPG=4 chunks), tot = tot + gs and gs = 0.0f. Outputs stored only for tokens < Mst and rows < rows.
//
// Host-only use (tools/test_q6c_dense.cpp, g++ without SYCL): define INK_Q6CD_HOST_ONLY before the include and undefine
// it right after. ISA-only use (tools/isa_q6c_dense.cpp, isolating only XDenseQ6C with zero baseline-kernel includes):
// define INK_Q6CD_ISA_ONLY before the include and undefine it right after. This header defines no macro of its own.
#pragma once

#if defined(INK_Q6CD_HOST_ONLY) || defined(INK_Q6CD_ISA_ONLY)
#ifndef INK_Q6C_HOST_ONLY
#define INK_Q6C_HOST_ONLY
#include "xmx_q6e_compact.hpp"
#undef INK_Q6C_HOST_ONLY
#else
#include "xmx_q6e_compact.hpp"
#endif
#else
#include "xmx_q6e_compact.hpp"
#endif

namespace ink::q6c {

// ---- super-tile geometry (matching xd::dense<4, 4, 2, 2, 4, false, 8, false, true, false, true>) ----
inline constexpr int D_SM = 4;                  // sub-groups along M (tokens)
inline constexpr int D_SR = 4;                  // sub-groups along R (output rows)
inline constexpr int D_NM = 2;                  // 8-token DPAS tiles per sub-group
inline constexpr int D_NB = 2;                  // 16-row DPAS tiles per sub-group
inline constexpr int D_KC = 4;                  // 16-input steps per SLM chunk
inline constexpr int D_MTILE = 8 * D_NM * D_SM; // 64 tokens per work-group
inline constexpr int D_RTILE = ROWS * D_NB * D_SR; // 128 output rows per work-group
inline constexpr int D_NSG = D_SM * D_SR;       // 16 sub-groups (256 work-items) per work-group
inline constexpr int D_CPG = STEPS / D_KC;      // 4 chunks per 256-input Q6_K super-block
inline constexpr int D_U = D_SR * D_NB * D_KC;  // 32 (tile, step) decode units per chunk
inline constexpr int D_NU = D_U / D_NSG;        // 2 decode units per sub-group per chunk
inline constexpr int D_TILE = 128;              // 128 uint32 (256 bf16) per packed 16x16 B tile
inline constexpr int D_BUF = D_U * D_TILE;      // 4,096 uint32 (8,192 bf16, 16 KiB) per B buffer
inline constexpr int D_SBUF = D_U * ROWS;       // 512 floats (2 KiB) per scale buffer
inline constexpr int D_ROWS_MAX = 1 << 30;      // matches xd::dense default rv = 1 << 30

static_assert(D_KC > 0 && D_KC % 2 == 0 && STEPS % D_KC == 0, "q6c dense: KC must divide 16 steps per super-block");
static_assert(D_U % D_NSG == 0, "q6c dense: decode units must divide evenly across sub-groups");
static_assert(D_MTILE == 64 && D_RTILE == 128 && D_NSG == 16 && D_CPG == 4 && D_NU == 2, "q6c dense: 64x128 super-tile geometry");

// ---- host/shared lane decode matching XDenseQ6C's exact SLM operands ----
inline uint32_t dense_bf_bits_host(int8_t v) { return std::bit_cast<uint32_t>(static_cast<float>(v)) >> 16; }

// Decodes step s (0..15) of row ln (0..15) from Q6C tile body bd and base pointer dd into:
//   b8[0..7]: the 8 packed uint32 BF16 pairs for column ln of the 16x16 B tile (exact match to d_q8_pairs)
//   scale:    the fp32 scale word h2f_bits(d) * float(sc)
inline void dense_decode_lane(const uint8_t *bd, const uint8_t *dd, int s, int ln, uint32_t b8[8], float &scale) {
    uint32_t n0 = 0, n1 = 0, cr = 0;
    std::memcpy(&n0, bd + NIB_OFF + 128 * s + 4 * ln, 4);
    std::memcpy(&n1, bd + NIB_OFF + 128 * s + 64 + 4 * ln, 4);
    std::memcpy(&cr, bd + CR_OFF + 64 * s + 4 * ln, 4);
    const uint32_t d[4] = {codes4<0>(n0, cr), codes4<1>(n0, cr), codes4<2>(n1, cr), codes4<3>(n1, cr)};
    for (int w = 0; w < 4; ++w)
        for (int h = 0; h < 2; ++h) {
            const uint32_t u = d[w] >> (16 * h);
            const int8_t c0 = static_cast<int8_t>(u & 0xffu);
            const int8_t c1 = static_cast<int8_t>((u >> 8) & 0xffu);
            b8[2 * w + h] = dense_bf_bits_host(c0) | (dense_bf_bits_host(c1) << 16);
        }
    const uint16_t dh = static_cast<uint16_t>(dd[2 * ln] | (dd[2 * ln + 1] << 8));
    const float df = std::bit_cast<float>(h2f_bits<HostLanes>(static_cast<uint32_t>(dh)));
    scale = df * static_cast<float>(static_cast<int8_t>(bd[SC_OFF + 16 * s + ln]));
}

namespace detail {
[[noreturn]] inline void refuse_dense(const char *what) {
    throw std::invalid_argument(std::string("q6c::DensePlan: ") + what);
}
} // namespace detail

// Launch specification for XDenseQ6C:
//   w (w_bytes): Q6C matrix [rows][cols], 64-byte aligned, nt * TILE bytes
//   p (p_bytes): xd::split BF16 parts P[3][mpad][cols] with part stride pp (in uint16_t elements), 16-byte aligned
//   y (y_bytes): fp32 output Y[mst][ldy], 16-byte aligned; only tokens < mst and rows < rows are written
struct DenseSpec {
    const void *w = nullptr;
    size_t w_bytes = 0;
    int rows = 0;
    int cols = 0;
    const void *p = nullptr;
    size_t p_bytes = 0;
    size_t pp = 0;
    int mpad = 0;
    int mst = 0;
    float *y = nullptr;
    size_t y_bytes = 0;
    int ldy = 0;
};

// Immutable once constructed: DensePlan::make validates every shape, alignment, capacity, overflow, and aliasing
// precondition required by XDenseQ6C.
class DensePlan {
public:
    static DensePlan make(const DenseSpec &s) {
        using namespace detail;
        if (s.rows <= 0 || s.rows > D_ROWS_MAX || s.rows % D_RTILE != 0)
            refuse_dense("rows (positive multiple of 128, <= 2^30)");
        if (s.cols <= 0 || s.cols % COLS != 0) refuse_dense("cols (positive multiple of 256)");
        if (s.mpad <= 0 || s.mpad % D_MTILE != 0) refuse_dense("mpad (positive multiple of 64)");
        if (s.mst <= 0 || s.mst > s.mpad) refuse_dense("mst (1..mpad)");
        if (s.ldy < s.rows || s.ldy % 4 != 0) refuse_dense("ldy (>= rows, multiple of 4)");
        if (s.pp % 8 != 0) refuse_dense("part stride pp (multiple of 8 uint16)");
        if (!s.w || !s.p || !s.y) refuse_dense("null pointer");
        if (!aligned(s.w, 64)) refuse_dense("weights alignment (64 bytes)");
        if (!aligned(s.p, 16)) refuse_dense("inputs alignment (16 bytes)");
        if (!aligned(s.y, 16)) refuse_dense("outputs alignment (16 bytes)");

        const size_t nrb = static_cast<size_t>(s.rows / ROWS);
        const size_t ng = static_cast<size_t>(s.cols / COLS);
        size_t nt = 0, wneed = 0;
        if (!mul_ok(nrb, ng, nt) || !mul_ok(nt, static_cast<size_t>(TILE), wneed)) refuse_dense("weights size overflow");
        if (s.w_bytes < wneed) refuse_dense("weights capacity");

        size_t min_pp = 0, p2 = 0, pelems = 0, pneed = 0;
        if (!mul_ok(static_cast<size_t>(s.mpad), static_cast<size_t>(s.cols), min_pp)) refuse_dense("inputs size overflow");
        if (s.pp < min_pp) refuse_dense("part stride pp (< mpad * cols)");
        if (!mul_ok(static_cast<size_t>(2), s.pp, p2) || !add_ok(p2, min_pp, pelems) || !mul_ok(pelems, sizeof(uint16_t), pneed))
            refuse_dense("inputs size overflow");
        if (s.p_bytes < pneed) refuse_dense("inputs capacity");

        size_t yt = 0, yelems = 0, yneed = 0;
        if (!mul_ok(static_cast<size_t>(s.mst - 1), static_cast<size_t>(s.ldy), yt) ||
            !add_ok(yt, static_cast<size_t>(s.rows), yelems) ||
            !mul_ok(yelems, sizeof(float), yneed))
            refuse_dense("outputs size overflow");
        if (s.y_bytes < yneed) refuse_dense("outputs capacity");

        const size_t wg_m = static_cast<size_t>(s.mpad / D_MTILE);
        const size_t wg_r = static_cast<size_t>(s.rows / D_RTILE);
        size_t gr_items = 0;
        if (!mul_ok(wg_r, static_cast<size_t>(D_NSG * ROWS), gr_items)) refuse_dense("launch range overflow");

        const uintptr_t wa = reinterpret_cast<uintptr_t>(s.w);
        const uintptr_t pa = reinterpret_cast<uintptr_t>(s.p);
        const uintptr_t ya = reinterpret_cast<uintptr_t>(s.y);
        if (wa > UINTPTR_MAX - wneed || pa > UINTPTR_MAX - pneed || ya > UINTPTR_MAX - yneed)
            refuse_dense("address range overflow");
        const Range rw{wa, wa + wneed}, rp{pa, pa + pneed}, ry{ya, ya + yneed};
        if (overlap(ry, rw) || overlap(ry, rp)) refuse_dense("output overlaps weights or inputs");

        return DensePlan(static_cast<const uint8_t *>(s.w), static_cast<const uint16_t *>(s.p), s.y,
                         nt, s.pp, wneed, pneed, yneed, wg_m, wg_r,
                         s.rows, s.cols, s.mpad, s.mst, s.ldy);
    }

    DensePlan(const DensePlan &) = default;
    DensePlan &operator=(const DensePlan &) = delete;

    const uint8_t *w() const { return w_; }
    const uint16_t *p() const { return p_; }
    float *y() const { return y_; }
    size_t nt() const { return nt_; }
    size_t pp() const { return pp_; }
    size_t w_bytes() const { return w_bytes_; }
    size_t p_bytes() const { return p_bytes_; }
    size_t y_bytes() const { return y_bytes_; }
    size_t wg_m() const { return wg_m_; }
    size_t wg_r() const { return wg_r_; }
    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int ng() const { return cols_ / COLS; }
    int mpad() const { return mpad_; }
    int mst() const { return mst_; }
    int ldy() const { return ldy_; }

private:
    DensePlan(const uint8_t *w, const uint16_t *p, float *y,
              size_t nt, size_t pp, size_t w_bytes, size_t p_bytes, size_t y_bytes,
              size_t wg_m, size_t wg_r, int rows, int cols, int mpad, int mst, int ldy)
        : w_(w), p_(p), y_(y), nt_(nt), pp_(pp), w_bytes_(w_bytes), p_bytes_(p_bytes), y_bytes_(y_bytes),
          wg_m_(wg_m), wg_r_(wg_r), rows_(rows), cols_(cols), mpad_(mpad), mst_(mst), ldy_(ldy) {}

    const uint8_t *w_;
    const uint16_t *p_;
    float *y_;
    size_t nt_, pp_, w_bytes_, p_bytes_, y_bytes_, wg_m_, wg_r_;
    int rows_, cols_, mpad_, mst_, ldy_;
};

static_assert(!std::is_default_constructible_v<DensePlan> && !std::is_copy_assignable_v<DensePlan>,
              "q6c::DensePlan: immutable once constructed");

} // namespace ink::q6c

#ifndef INK_Q6CD_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace ink::q6c {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using d_bf = sycl::ext::oneapi::bfloat16;

// Scalar-lane adapter for h2f_bits inside SYCL sub-group kernels (each lane converts its own row's fp16 d)
struct SyclLane {
    using U = uint32_t;
    static inline U sel(bool c, U a, U b) { return c ? a : b; }
    static inline U itof_bits(U m) { return sycl::bit_cast<uint32_t>(static_cast<float>(m)); }
};

inline uint32_t d_bf_bits(int8_t v) { return sycl::bit_cast<uint32_t>(static_cast<float>(v)) >> 16; }

inline void d_q8_pairs(sycl::vec<uint32_t, 4> c, uint32_t *o, int os) {
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t u = c[w] >> (16 * h);
            o[(2 * w + h) * os] = d_bf_bits(static_cast<int8_t>(u & 0xffu)) |
                                  (d_bf_bits(static_cast<int8_t>((u >> 8) & 0xffu)) << 16);
        }
}

struct XDenseQ6C {
    static constexpr int SM = D_SM, SR = D_SR, NM = D_NM, NB = D_NB, KC = D_KC;
    static constexpr int NSG = D_NSG, U = D_U, NU = D_NU, CPG = D_CPG;
    static constexpr int TILE_W = D_TILE, BUF = D_BUF, SBUF = D_SBUF;

    const uint8_t *W;
    const uint16_t *P;
    float *Y;
    size_t nt;
    size_t pp;
    int cols;
    int Mst;
    int ldy;
    sycl::local_accessor<d_bf, 1> bs;
    sycl::local_accessor<float, 1> ss;
    sycl::local_accessor<float, 1> stg;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int mi = sgi % SM;
        const int ri = sgi / SM;
        const int ng = cols / COLS;
        const int steps = cols / 16;
        const int nch = steps / KC;
        const int r16w = static_cast<int>(it.get_group(1)) * SR * NB;
        const int t0 = (static_cast<int>(it.get_group(0)) * SM + mi) * NM * 8;

        uint32_t *bw = reinterpret_cast<uint32_t *>(&bs[0]);
        const uint8_t *d_base = W + nt * static_cast<size_t>(BODY);

        sycl::vec<uint32_t, 2> raw_n[NU];
        uint32_t raw_c[NU];
        int8_t raw_sc[NU];
        uint16_t raw_dh[NU] = {};
        float df[NU] = {};

        auto fetch = [&](int c) {
            const int g = c / CPG;
            const int s0 = (c % CPG) * KC;
            const bool new_g = (c % CPG) == 0;
#pragma unroll
            for (int i = 0; i < NU; ++i) {
                const int u = sgi + i * NSG;
                const int tile = u / KC;
                const int kk = u % KC;
                const int s = s0 + kk;
                const size_t u_tile = static_cast<size_t>(r16w + tile) * static_cast<size_t>(ng) + static_cast<size_t>(g);
                const uint8_t *bd = W + u_tile * static_cast<size_t>(BODY);
                raw_n[i] = sg.load<2>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                    const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(bd + NIB_OFF + 128 * s))));
                raw_c[i] = sg.load(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                    const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(bd + CR_OFF + 64 * s))));
                raw_sc[i] = static_cast<int8_t>(bd[SC_OFF + 16 * s + ln]);
                if (new_g) {
                    raw_dh[i] = *reinterpret_cast<const uint16_t *>(d_base + u_tile * static_cast<size_t>(DB) + 2 * ln);
                }
            }
        };

        auto put = [&](int buf, int c) {
            const bool new_g = (c % CPG) == 0;
#pragma unroll
            for (int i = 0; i < NU; ++i) {
                const int u = sgi + i * NSG;
                const int tile = u / KC;
                const int kk = u % KC;
                const uint32_t n0 = raw_n[i][0], n1 = raw_n[i][1], cr = raw_c[i];
                sycl::vec<uint32_t, 4> d;
                d[0] = codes4<0>(n0, cr);
                d[1] = codes4<1>(n0, cr);
                d[2] = codes4<2>(n1, cr);
                d[3] = codes4<3>(n1, cr);
                d_q8_pairs(d, bw + buf * BUF + (tile * KC + kk) * TILE_W + ln, 16);
                if (new_g) {
                    df[i] = sycl::bit_cast<float>(h2f_bits<SyclLane>(static_cast<uint32_t>(raw_dh[i])));
                }
                ss[buf * SBUF + u * 16 + ln] = df[i] * static_cast<float>(raw_sc[i]);
            }
        };

        using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;
        using A = jm::joint_matrix<sycl::sub_group, d_bf, jm::use::a, 8, 16, jm::layout::row_major>;
        using B = jm::joint_matrix<sycl::sub_group, d_bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        C c1[NB][NM], gs[NB][NM], tot[NB][NM], cz;
        jm::joint_matrix_fill(sg, cz, 0.0f);
#pragma unroll
        for (int j = 0; j < NB; ++j)
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                jm::joint_matrix_fill(sg, tot[j][m], 0.0f);
                jm::joint_matrix_fill(sg, gs[j][m], 0.0f);
            }

        auto lp = [](auto &acc, size_t off) { return acc.template get_multi_ptr<sycl::access::decorated::no>() + off; };
        auto gp = [](const d_bf *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); };
        const d_bf *Pt = reinterpret_cast<const d_bf *>(P) + static_cast<size_t>(t0) * static_cast<size_t>(cols);

        fetch(0);
        put(0, 0);
        sycl::group_barrier(it.get_group());

        for (int c = 0; c < nch; ++c) {
            const int buf = c & 1;
            if (c + 1 < nch) fetch(c + 1);
#pragma unroll
            for (int kk = 0; kk < KC; ++kk) {
                const int k = c * KC + kk;
                B b[NB];
#pragma unroll
                for (int j = 0; j < NB; ++j)
                    jm::joint_matrix_load(
                        sg, b[j],
                        lp(bs, static_cast<size_t>(buf) * BUF * 2 + static_cast<size_t>((ri * NB + j) * KC + kk) * TILE_W * 2),
                        32);
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    A a0, a1, a2;
                    const d_bf *pa = Pt + static_cast<size_t>(m * 8) * static_cast<size_t>(cols) + static_cast<size_t>(k) * 16;
                    jm::joint_matrix_load(sg, a0, gp(pa), cols);
                    jm::joint_matrix_load(sg, a1, gp(pa + pp), cols);
                    jm::joint_matrix_load(sg, a2, gp(pa + 2 * pp), cols);
#pragma unroll
                    for (int j = 0; j < NB; ++j) {
                        jm::joint_matrix_mad(sg, c1[j][m], a0, b[j], cz);
                        jm::joint_matrix_mad(sg, c1[j][m], a1, b[j], c1[j][m]);
                        jm::joint_matrix_mad(sg, c1[j][m], a2, b[j], c1[j][m]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const float dj = ss[buf * SBUF + ((ri * NB + j) * KC + kk) * 16 + ln];
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        jm::joint_matrix_apply(sg, gs[j][m], c1[j][m], [=](float &x, float &y) { x = sycl::fma(dj, y, x); });
                    }
                }
            }
            if ((c + 1) % CPG == 0) {
#pragma unroll
                for (int j = 0; j < NB; ++j)
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        jm::joint_matrix_apply(sg, tot[j][m], gs[j][m], [](float &x, float &y) { x = x + y; });
                        jm::joint_matrix_fill(sg, gs[j][m], 0.0f);
                    }
            }
            if (c + 1 < nch) put(buf ^ 1, c + 1);
            sycl::group_barrier(it.get_group());
        }

#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const int row = (r16w + ri * NB + j) * 16;
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const int tm = t0 + m * 8;
                if (tm + 8 <= Mst) {
                    jm::joint_matrix_store(
                        sg, tot[j][m],
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            Y + static_cast<size_t>(tm) * static_cast<size_t>(ldy) + row),
                        ldy, jm::layout::row_major);
                } else if (tm < Mst) {
                    float *sp = &stg[0] + static_cast<size_t>(sgi) * 128;
                    jm::joint_matrix_store(sg, tot[j][m], lp(stg, static_cast<size_t>(sgi) * 128), 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int r = 0; r < 8 && tm + r < Mst; ++r)
                        Y[static_cast<size_t>(tm + r) * static_cast<size_t>(ldy) + row + ln] = sp[r * 16 + ln];
                    sycl::group_barrier(sg);
                }
            }
        }
    }
};

template <class = void>
inline sycl::event dense_q6c(sycl::queue &q, const DensePlan &plan) {
    using K = XDenseQ6C;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<d_bf, 1> bs(static_cast<size_t>(2 * K::BUF * 2), h);
        sycl::local_accessor<float, 1> ss(static_cast<size_t>(2 * K::SBUF), h);
        sycl::local_accessor<float, 1> stg(static_cast<size_t>(K::NSG * 128), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(plan.wg_m(), plan.wg_r() * static_cast<size_t>(K::NSG * ROWS)),
                              sycl::range<2>(1, static_cast<size_t>(K::NSG * ROWS))),
            K{plan.w(), plan.p(), plan.y(), plan.nt(), plan.pp(), plan.cols(), plan.mst(), plan.ldy(), bs, ss, stg});
    });
}

} // namespace ink::q6c
#endif // INK_Q6CD_HOST_ONLY
