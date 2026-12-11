// Three independent loop-control modules in one launch. The third grid dimension selects the module; each work-group
// otherwise replays ctl_norm_tiles, DenseT/DenseT2, or CtlOutR64 without changing its floating-point operation order.
// All Xd, z, cur/msg, weights, and output storage is caller-owned: these wrappers allocate no device global scratch.
// Every output (Xd, dense y, or CtlOp::y) must be disjoint from every other output and from every input/weight buffer
// read by that launch. Read-only inputs, including z, may be shared only when no output overlaps them.
#pragma once
#include "tok_tiles.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ink {

struct CtlNormTiles3Module {
    const float *a = nullptr, *b = nullptr;
    float *Xd = nullptr;
};
struct DenseT3Module {
    WView w{};
    const float *Xd = nullptr;
    float *y = nullptr;
    int ldy = 0;
};
template <class WT = float> struct CtlOut3Module {
    const WT *Wg = nullptr, *Wf = nullptr;
    const float *z = nullptr;
    CtlOp op{};
};
struct CtlWideScratch3 {
    std::array<float *, 3> Xd{}, z{};
    size_t alias_floats = 0;
};

namespace ctl3_detail {

inline void check_m(int M, const char *who) {
    if (M < 16 || M > 32) throw std::runtime_error(who);
}
inline size_t bytes(size_t n, size_t s, const char *what) {
    if (s && n > std::numeric_limits<size_t>::max() / s) throw std::runtime_error(what);
    return n * s;
}
// Validate kind/type compatibility, complete decoder blocks, row alignment, and minimum row bytes addressed by the
// selected decoder. Larger aligned padded strides remain valid; smaller or misaligned strides or mismatched kind/type
// pairs are rejected before alias ranges are derived from rb.
struct WeightSpec {
    size_t min_rb = 0;
    size_t align = 1;
};
inline WeightSpec validate_weight_view(const WView &w, int cols) {
    if (!w.t) throw std::runtime_error("dense_t_3: null tensor");
    const uint32_t ty = w.t->type;
    auto req_type = [&](uint32_t want) {
        if (ty != want) throw std::runtime_error("dense_t_3: weight view kind disagrees with tensor type");
    };
    auto req_mult = [&](int mult) {
        if (cols % mult != 0) throw std::runtime_error("dense_t_3: cols is not a multiple of decoder block size");
    };
    switch (w.kind) {
    case K_RAW: {
        size_t al = 1;
        switch (ty) {
        case G_F32: al = sizeof(float); break;
        case G_F16: case G_BF16: al = sizeof(uint16_t); break;
        case G_Q8_0: case G_Q5_0: case G_IQ4_NL: req_mult(32); break;
        case G_NVFP4: req_mult(64); break;
        case G_Q4_K: case G_Q5_K: case G_Q6_K: case G_IQ4_XS: req_mult(256); break;
        default: throw std::runtime_error("dense_t_3: unsupported raw tensor type");
        }
        return {w.t->row_bytes(), al};
    }
    case K_Q8_0P: req_type(G_Q8_0); req_mult(32); return {pl::Q8_0P::stride((size_t)(cols / 32) * 34), 4};
    case K_NVFP4P: req_type(G_NVFP4); req_mult(64); return {pl::NVFP4P::stride((size_t)(cols / 64) * 36), 4};
    case K_Q6_KP: req_type(G_Q6_K); req_mult(256); return {pl::Q6_KP::stride((size_t)(cols / 256) * 210), 16};
    case K_Q5_0P: req_type(G_Q5_0); req_mult(32); return {pl::Q5_0P::stride(cols), 4};
    case K_IQ4_NLP: req_type(G_IQ4_NL); req_mult(32); return {pl::IQ4_NLP::stride(cols), 4};
    case K_IQ4_XSP: req_type(G_IQ4_XS); req_mult(256); return {pl::IQ4_XSP::stride(cols), 4};
    case K_Q4_KP: req_type(G_Q4_K); req_mult(256); return {pl::Q4_KP::stride(cols), 4};
    case K_Q5_KP: req_type(G_Q5_K); req_mult(256); return {pl::Q5_KP::stride(cols), 4};
    case K_F32L: req_type(G_F32); req_mult(32); return {bytes(xlane_floats(cols), sizeof(float), "dense_t_3: F32L row size overflow"), alignof(sycl::vec<float, 4>)};
    case K_Q6_KU: req_type(G_Q6_K); req_mult(256); return {pl::Q6_KU::stride(cols), sizeof(float)};
    case K_F32H: req_type(G_F32); req_mult(32); return {bytes((size_t)cols, sizeof(uint16_t), "dense_t_3: F32H row size overflow"), sizeof(uint16_t)};
    default: throw std::runtime_error("dense_t_3: unsupported weight layout");
    }
}
struct Range {
    std::uintptr_t lo = 0, hi = 0;
};
inline Range range(const void *p, size_t nbytes, const char *what) {
    if (!p) throw std::runtime_error(what);
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    if (nbytes > std::numeric_limits<std::uintptr_t>::max() - lo) throw std::runtime_error(what);
    return {lo, lo + nbytes};
}
inline bool overlap(Range a, Range b) { return a.lo < b.hi && b.lo < a.hi; }
inline void reject_overlap(Range a, Range b, const char *what) {
    if (overlap(a, b)) throw std::runtime_error(what);
}

struct CtlNormTiles3K {
    std::array<CtlNormTiles3Module, 3> mod;
    int E, M;
    float eps;
    bool reuse_a;
    sycl::local_accessor<float, 1> sc; // MOE_TS, exactly as ctl_norm_tiles
    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        constexpr int WG = 256, NSG = WG / SG;
        const CtlNormTiles3Module &m = mod[it.get_group(2)];
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id(), jb = (int)it.get_group(1);
        if (reuse_a && jb == 0) return;
        const int t0 = (int)it.get_group(0) * MOE_TS;
        const float *x = jb ? m.b : m.a;
        const int cps = E / NSG;
        { // token t0 + sgi's scale
            const float *xr = x + (size_t)sycl::min(t0 + sgi, M - 1) * E;
            float p[NSG];
#pragma unroll
            for (int i = 0; i < NSG; ++i) p[i] = 0.0f;
#pragma unroll
            for (int u = 0; u < 9; ++u)
#pragma unroll
                for (int i = 0; i < NSG; ++i) {
                    const float v = xr[WG * u + SG * i + lane];
                    p[i] = mac(p[i], v, v);
                }
            float tot = 0.0f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) tot += sg_sum(sg, p[i]);
            if (lane == 0) sc[sgi] = 1.0f / sycl::sqrt(tot / E + eps);
        }
        sycl::group_barrier(it.get_group());
        const int tok = t0 + lane;
        const bool in = tok < M;
        const float s = sc[lane];
        const float *xr = x + (size_t)sycl::min(tok, M - 1) * E;
        float *xo = m.Xd + ((size_t)it.get_group(0) * 2 * E + (size_t)jb * E) * MOE_TS + lane;
        for (int c = sgi * cps; c < (sgi + 1) * cps; c += 4) {
            const sycl::vec<float, 4> v = *(const sycl::vec<float, 4> *)(xr + c);
#pragma unroll
            for (int k = 0; k < 4; ++k) xo[(size_t)(c + k) * MOE_TS] = in ? v[k] * s : 0.0f;
        }
    }
};

template <class D, int R> struct DenseT3K {
    std::array<DenseT3Module, 3> mod;
    int rows, cols, M;
    int sgw;
    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        const DenseT3Module &m = mod[it.get_group(2)];
        const int t = (int)it.get_group(0);
        auto sg = it.get_sub_group();
        const int r0 = ((int)it.get_group(1) * sgw + (int)sg.get_group_linear_id()) * R;
        if (r0 >= rows) return;
        const int lane = (int)sg.get_local_linear_id();
        const uint8_t *rp[R];
        for (int j = 0; j < R; ++j) rp[j] = m.w.p + (size_t)sycl::min(r0 + j, rows - 1) * m.w.rb;
        float res[R];
        tile_dots<D, R>(sg, rp, cols, m.Xd + (size_t)t * cols * MOE_TS, lane, res);
        const int tok = t * MOE_TS + lane;
        if (tok < M)
            for (int j = 0; j < R; ++j)
                if (r0 + j < rows) m.y[(size_t)tok * m.ldy + r0 + j] = res[j];
    }
};

template <class D, int R> struct DenseT23K {
    std::array<DenseT3Module, 3> mod;
    int rows, cols, M, tiles;
    int sgw;
    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        const DenseT3Module &m = mod[it.get_group(2)];
        const int t0 = 2 * (int)it.get_group(0), t1 = sycl::min(t0 + 1, tiles - 1);
        auto sg = it.get_sub_group();
        const int r0 = ((int)it.get_group(1) * sgw + (int)sg.get_group_linear_id()) * R;
        if (r0 >= rows) return;
        const int lane = (int)sg.get_local_linear_id();
        const uint8_t *rp[R];
        for (int j = 0; j < R; ++j) rp[j] = m.w.p + (size_t)sycl::min(r0 + j, rows - 1) * m.w.rb;
        float res0[R], res1[R];
        tile_dots2<D, R>(sg, rp, cols, m.Xd + (size_t)t0 * cols * MOE_TS, m.Xd + (size_t)t1 * cols * MOE_TS, lane, res0, res1);
        const int tok0 = t0 * MOE_TS + lane, tok1 = (t0 + 1) * MOE_TS + lane;
        if (tok0 < M)
            for (int j = 0; j < R; ++j)
                if (r0 + j < rows) m.y[(size_t)tok0 * m.ldy + r0 + j] = res0[j];
        if (tok1 < M)
            for (int j = 0; j < R; ++j)
                if (r0 + j < rows) m.y[(size_t)tok1 * m.ldy + r0 + j] = res1[j];
    }
};

template <int ABL, class WT> struct CtlOutR643K {
    static constexpr int K = 64, NSG = 8, LS = 17;
    static constexpr bool H = std::is_same_v<WT, uint16_t>;
    std::array<CtlOut3Module<WT>, 3> mod;
    int rows, M;
    sycl::local_accessor<float, 1> sm; // NSG x 2 x 16 x LS, exactly as CtlOutR64
    static void wload(sycl::sub_group sg, const WT *w, float *a) {
        if constexpr (H) {
            const int lane = (int)sg.get_local_linear_id();
#pragma unroll
            for (int c = 0; c < 4; ++c) a[c] = cert::f32_from_hi16(w[16 * c + lane]);
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto p = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(const_cast<float *>(w + 16 * c));
                a[c] = sg.load(p);
            }
        }
    }
    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        const CtlOut3Module<WT> &m = mod[it.get_group(2)];
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int t0 = (int)it.get_group(0) * 16, tok = sycl::min(t0 + lane, M - 1), n = m.op.n;
        const int rb = ((int)it.get_group(1) * NSG + sgi) * 16;
        if (rb >= rows) return; // the same for the whole sub-group (no work-group barriers below)
        float x[K];
#pragma unroll
        for (int i = 0; i < K / 4; ++i) {
            const sycl::vec<float, 4> v = *(const sycl::vec<float, 4> *)(m.z + (size_t)tok * K + 4 * i);
#pragma unroll
            for (int k = 0; k < 4; ++k) x[4 * i + k] = v[k];
        }
        const int mo = sgi * 2 * 16 * LS;
        float ag[4], af[4];
        wload(sg, m.Wg + (size_t)rb * K, ag);
        wload(sg, m.Wf + (size_t)rb * K, af);
        for (int j = 0; j < 16; ++j) {
            float ng[4], nf[4];
            const int jn = sycl::min(j + 1, 15);
            wload(sg, m.Wg + (size_t)(rb + jn) * K, ng);
            wload(sg, m.Wf + (size_t)(rb + jn) * K, nf);
            float g0 = 0.0f, g1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
            if constexpr ((ABL & 2) != 0) { g0 = ag[0] * x[0]; f0 = af[0] * x[1]; g1 = ag[3] * x[63]; f1 = af[3] * x[62]; }
            else {
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    g0 = mac(g0, sycl::select_from_group(sg, ag[i / 16], i % 16), x[i]);
                    f0 = mac(f0, sycl::select_from_group(sg, af[i / 16], i % 16), x[i]);
                    g1 = mac(g1, sycl::select_from_group(sg, ag[2 + i / 16], i % 16), x[32 + i]);
                    f1 = mac(f1, sycl::select_from_group(sg, af[2 + i / 16], i % 16), x[32 + i]);
                }
            }
            sm[mo + j * LS + lane] = (0.0f + g0) + (0.0f + g1);
            sm[mo + 16 * LS + j * LS + lane] = (0.0f + f0) + (0.0f + f1);
#pragma unroll
            for (int c = 0; c < 4; ++c) { ag[c] = ng[c]; af[c] = nf[c]; }
        }
        sycl::group_barrier(sg);
        const int tn = sycl::min(16, M - t0);
#pragma unroll 1
        for (int tl = 0; tl < tn; ++tl) { // CtlOp's expression, lane = row rb + lane
            const size_t jx = (size_t)(t0 + tl) * n + rb + lane;
            const float g = sm[mo + lane * LS + tl], f = sm[mo + 16 * LS + lane * LS + tl];
            float c, msg;
            if constexpr ((ABL & 4) != 0) { c = 1.0f; msg = (float)tl; }
            else { c = m.op.cur[jx]; msg = m.op.msg[jx]; }
            const float fo = (ABL & 1) ? f : sycl::tanh(f), ga = (ABL & 1) ? g : sycl::tanh(g);
            m.op.y[jx] = (fo * -1.0f + 1.0f) * c + ga * msg;
        }
    }
};

} // namespace ctl3_detail

// Zero-new-VRAM layout for the wide engine: module 0 reuses its existing Xd and ctl_z. The other two modules alias
// an arena whose prior consumer has completed and whose next consumer is queued after ctl_out_3 (the pre-attention P
// scratch in the in-order engine queue). At E=2304, rank=64, M=32 the alias needs 299,008 floats, below the minimum
// windowed P allocation of 1,024 keys x 24 heads x 16 rows = 393,216 floats. No attention data may remain live in P.
inline size_t ctl_wide_alias_floats(int E, int M) {
    ctl3_detail::check_m(M, "ctl_wide_alias_floats: M must be in 16..32");
    if (E != 2304) throw std::runtime_error("ctl_wide_alias_floats: E must be 2304");
    const size_t tiles = (size_t)(M + MOE_TS - 1) / MOE_TS;
    return 2 * tiles * 2 * (size_t)E * MOE_TS + 2 * (size_t)M * 64;
}
inline CtlWideScratch3 ctl_wide_scratch3(float *Xd0, float *z0, float *alias, size_t alias_count, int E, int M) {
    const size_t need = ctl_wide_alias_floats(E, M);
    if (alias_count < need) throw std::runtime_error("ctl_wide_scratch3: alias arena too small");
    const size_t tiles = (size_t)(M + MOE_TS - 1) / MOE_TS, xn = tiles * 2 * (size_t)E * MOE_TS, zn = (size_t)M * 64;
    const auto xr = ctl3_detail::range(Xd0, xn * sizeof(float), "ctl_wide_scratch3: invalid Xd0");
    const auto zr = ctl3_detail::range(z0, zn * sizeof(float), "ctl_wide_scratch3: invalid z0");
    const auto ar = ctl3_detail::range(alias, need * sizeof(float), "ctl_wide_scratch3: invalid alias");
    ctl3_detail::reject_overlap(ar, xr, "ctl_wide_scratch3: alias overlaps Xd0");
    ctl3_detail::reject_overlap(ar, zr, "ctl_wide_scratch3: alias overlaps z0");
    ctl3_detail::reject_overlap(xr, zr, "ctl_wide_scratch3: Xd0 overlaps z0");
    CtlWideScratch3 s;
    s.Xd = {Xd0, alias, alias + xn};
    s.z = {z0, alias + 2 * xn, alias + 2 * xn + zn};
    s.alias_floats = need;
    return s;
}

// One launch for three ctl_norm_tiles operations. If reuse_a is true, every module skips its a/jb==0 half just as in
// ctl_norm_tiles; its a pointer may then be null. Xd remains writable and must obey the disjointness rule above.
inline sycl::event ctl_norm_tiles_3(sycl::queue &q, const std::array<CtlNormTiles3Module, 3> &mod, int E, int M, float eps,
                                    bool reuse_a = false) {
    constexpr int WG = 256;
    ctl3_detail::check_m(M, "ctl_norm_tiles_3: M must be in 16..32");
    if (E != 9 * WG) throw std::runtime_error("ctl_norm_tiles_3: rows of 9 x 256 values only");
    const int tiles = (M + MOE_TS - 1) / MOE_TS;
    const size_t in_bytes = ctl3_detail::bytes((size_t)M * E, sizeof(float), "ctl_norm_tiles_3: input size overflow");
    const size_t out_bytes = ctl3_detail::bytes((size_t)tiles * 2 * E * MOE_TS, sizeof(float), "ctl_norm_tiles_3: Xd size overflow");
    std::array<ctl3_detail::Range, 3> ar{}, br{}, out{};
    for (int i = 0; i < 3; ++i) {
        if (!reuse_a) ar[i] = ctl3_detail::range(mod[i].a, in_bytes, "ctl_norm_tiles_3: invalid a");
        br[i] = ctl3_detail::range(mod[i].b, in_bytes, "ctl_norm_tiles_3: invalid b");
        out[i] = ctl3_detail::range(mod[i].Xd, out_bytes, "ctl_norm_tiles_3: invalid Xd");
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (!reuse_a) ctl3_detail::reject_overlap(out[i], ar[j], "ctl_norm_tiles_3: Xd aliases a");
            ctl3_detail::reject_overlap(out[i], br[j], "ctl_norm_tiles_3: Xd aliases b");
        }
        for (int j = 0; j < i; ++j) ctl3_detail::reject_overlap(out[i], out[j], "ctl_norm_tiles_3: Xd outputs alias");
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> sc(MOE_TS, h);
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t)tiles, (size_t)2 * WG, 3), sycl::range<3>(1, WG, 1)),
                       ctl3_detail::CtlNormTiles3K{mod, E, M, eps, reuse_a, sc});
    });
}

// One launch for three dense_t operations. All three WViews must select the same decoder (including K_Q6_KU) and have
// identical rows, columns, and row stride. R, pair, and sgw are common; Xd, y, and ldy are per module.
inline sycl::event dense_t_3(sycl::queue &q, const std::array<DenseT3Module, 3> &mod, int M, DTune dt = {}) {
    ctl3_detail::check_m(M, "dense_t_3: M must be in 16..32");
    if (dt.sgw < 1) throw std::runtime_error("dense_t_3: sgw must be positive");
    for (int i = 0; i < 3; ++i)
        if (!mod[i].w.t) throw std::runtime_error("dense_t_3: null tensor");
    const int rows = (int)mod[0].w.t->rows(), cols = (int)mod[0].w.t->ne[0];
    if (rows < 1 || cols < 1 || cols % 32 || !mod[0].w.rb) throw std::runtime_error("dense_t_3: invalid weight geometry");
    for (int i = 1; i < 3; ++i) {
        if (mod[i].w.kind != mod[0].w.kind || mod[i].w.t->type != mod[0].w.t->type)
            throw std::runtime_error("dense_t_3: modules must use a common decoder");
        if ((int)mod[i].w.t->rows() != rows || (int)mod[i].w.t->ne[0] != cols || mod[i].w.rb != mod[0].w.rb)
            throw std::runtime_error("dense_t_3: modules must use common weight geometry");
    }
    const ctl3_detail::WeightSpec wspec = ctl3_detail::validate_weight_view(mod[0].w, cols);
    if (mod[0].w.rb < wspec.min_rb) throw std::runtime_error("dense_t_3: weight row stride is too small for its decoder");
    if (wspec.align > 1 && (mod[0].w.rb % wspec.align) != 0)
        throw std::runtime_error("dense_t_3: weight row stride is misaligned for its decoder");
    const int tiles = (M + MOE_TS - 1) / MOE_TS;
    const size_t xd_bytes = ctl3_detail::bytes((size_t)tiles * cols * MOE_TS, sizeof(float), "dense_t_3: Xd size overflow");
    const size_t w_bytes = ctl3_detail::bytes((size_t)rows, mod[0].w.rb, "dense_t_3: weight size overflow");
    std::array<ctl3_detail::Range, 3> xd{}, wr{}, out{};
    for (int i = 0; i < 3; ++i) {
        if (mod[i].ldy < rows) throw std::runtime_error("dense_t_3: ldy must be at least rows");
        const size_t y_bytes = ctl3_detail::bytes((size_t)M * mod[i].ldy, sizeof(float), "dense_t_3: y size overflow");
        xd[i] = ctl3_detail::range(mod[i].Xd, xd_bytes, "dense_t_3: invalid Xd");
        wr[i] = ctl3_detail::range(mod[i].w.p, w_bytes, "dense_t_3: invalid weights");
        if (wspec.align > 1 && (wr[i].lo % wspec.align) != 0)
            throw std::runtime_error("dense_t_3: weight pointer is misaligned for its decoder");
        out[i] = ctl3_detail::range(mod[i].y, y_bytes, "dense_t_3: invalid y");
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            ctl3_detail::reject_overlap(out[i], xd[j], "dense_t_3: y aliases Xd");
            ctl3_detail::reject_overlap(out[i], wr[j], "dense_t_3: y aliases weights");
        }
        for (int j = 0; j < i; ++j) ctl3_detail::reject_overlap(out[i], out[j], "dense_t_3: y outputs alias");
    }
    sycl::event e;
#ifdef INK_CTL3_BENCH
    auto body = [&]<class D>() {
        auto go = [&]<int R>() {
            const int nsg = (rows + R - 1) / R, ngr = (nsg + dt.sgw - 1) / dt.sgw;
            if (dt.pair) {
                sycl::nd_range<3> nr(sycl::range<3>((size_t)(tiles + 1) / 2, (size_t)ngr * dt.sgw * SG, 3),
                                     sycl::range<3>(1, (size_t)dt.sgw * SG, 1));
                e = q.parallel_for(nr, ctl3_detail::DenseT23K<D, R>{mod, rows, cols, M, tiles, dt.sgw});
                return;
            }
            sycl::nd_range<3> nr(sycl::range<3>((size_t)tiles, (size_t)ngr * dt.sgw * SG, 3),
                                 sycl::range<3>(1, (size_t)dt.sgw * SG, 1));
            e = q.parallel_for(nr, ctl3_detail::DenseT3K<D, R>{mod, rows, cols, M, dt.sgw});
        };
        switch (dt.R) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 4: go.template operator()<4>(); break;
        case 8: go.template operator()<8>(); break;
        default: throw std::runtime_error("dense_t_3: R must be 1, 2, 4 or 8");
        }
    };
    if (mod[0].w.kind == K_Q6_KU) body.template operator()<pl::Q6_KU>();
    else with_decoder(mod[0].w, body);
#else
    if (dt.R != 4 || dt.pair) throw std::runtime_error("dense_t_3: production control path supports R=4, pair=false");
    const int nsg = (rows + 3) / 4, ngr = (nsg + dt.sgw - 1) / dt.sgw;
    const sycl::nd_range<3> nr(sycl::range<3>((size_t)tiles, (size_t)ngr * dt.sgw * SG, 3),
                               sycl::range<3>(1, (size_t)dt.sgw * SG, 1));
    if (mod[0].w.kind == K_F32H)
        e = q.parallel_for(nr, ctl3_detail::DenseT3K<pl::F32H, 4>{mod, rows, cols, M, dt.sgw});
    else if (mod[0].w.kind == K_RAW && mod[0].w.t->type == G_F32)
        e = q.parallel_for(nr, ctl3_detail::DenseT3K<pl::Raw<fmt::F<G_F32>>, 4>{mod, rows, cols, M, dt.sgw});
    else
        throw std::runtime_error("dense_t_3: production control path supports K_F32H and FP32 K_RAW");
#endif
    return e;
}

// One launch for three ctl_out_r64 operations. WT=float reads FP32 rows; WT=uint16_t restores certified F32 halfwords.
// rows and M are common, while Wg/Wf, z, and the complete CtlOp (cur/msg/y/n) are per module.
template <int ABL = 0, class WT = float>
inline sycl::event ctl_out_3(sycl::queue &q, const std::array<CtlOut3Module<WT>, 3> &mod, int rows, int M) {
    static_assert(std::is_same_v<WT, float> || std::is_same_v<WT, uint16_t>, "ctl_out_3: FP32 rows or certified halfwords");
    using KS = ctl3_detail::CtlOutR643K<ABL, WT>;
    ctl3_detail::check_m(M, "ctl_out_3: M must be in 16..32");
    if (rows < 1 || rows % 16) throw std::runtime_error("ctl_out_3: rows must be a positive multiple of 16");
    const int tiles = (M + 15) / 16, ngr = (rows + 16 * KS::NSG - 1) / (16 * KS::NSG);
    const size_t z_bytes = ctl3_detail::bytes((size_t)M * KS::K, sizeof(float), "ctl_out_3: z size overflow");
    const size_t v_bytes = ctl3_detail::bytes((size_t)M * rows, sizeof(float), "ctl_out_3: vector size overflow");
    const size_t w_bytes = ctl3_detail::bytes((size_t)rows * KS::K, sizeof(WT), "ctl_out_3: weight size overflow");
    std::array<ctl3_detail::Range, 3> z{}, cur{}, msg{}, wg{}, wf{}, out{};
    for (int i = 0; i < 3; ++i) {
        if (mod[i].op.n != rows) throw std::runtime_error("ctl_out_3: op.n must equal rows");
        z[i] = ctl3_detail::range(mod[i].z, z_bytes, "ctl_out_3: invalid z");
        cur[i] = ctl3_detail::range(mod[i].op.cur, v_bytes, "ctl_out_3: invalid cur");
        msg[i] = ctl3_detail::range(mod[i].op.msg, v_bytes, "ctl_out_3: invalid msg");
        wg[i] = ctl3_detail::range(mod[i].Wg, w_bytes, "ctl_out_3: invalid Wg");
        wf[i] = ctl3_detail::range(mod[i].Wf, w_bytes, "ctl_out_3: invalid Wf");
        out[i] = ctl3_detail::range(mod[i].op.y, v_bytes, "ctl_out_3: invalid y");
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            ctl3_detail::reject_overlap(out[i], z[j], "ctl_out_3: y aliases z");
            ctl3_detail::reject_overlap(out[i], cur[j], "ctl_out_3: y aliases cur");
            ctl3_detail::reject_overlap(out[i], msg[j], "ctl_out_3: y aliases msg");
            ctl3_detail::reject_overlap(out[i], wg[j], "ctl_out_3: y aliases Wg");
            ctl3_detail::reject_overlap(out[i], wf[j], "ctl_out_3: y aliases Wf");
        }
        for (int j = 0; j < i; ++j) ctl3_detail::reject_overlap(out[i], out[j], "ctl_out_3: y outputs alias");
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> sm((size_t)KS::NSG * 2 * 16 * KS::LS, h);
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t)tiles, (size_t)ngr * KS::NSG * SG, 3),
                                         sycl::range<3>(1, (size_t)KS::NSG * SG, 1)),
                       KS{mod, rows, M, sm});
    });
}

} // namespace ink
