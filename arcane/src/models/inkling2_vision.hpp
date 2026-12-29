#pragma once
// Inkling-2-Mini image encoder for the native graph (Wave-8W M7): an 8-bit RGB picture -> the rows the text model reads
// in place of token rows (2304 floats each, fed without the token norm; Inkling2Graph::add_picture). Weights: the
// mmproj GGUF (clip.vision.projector_type "inkling2v": a 23-block ViT of width 1024, 16 heads of 64, 20 x 20 patches,
// 2D RoPE, a 2 x 2 merge and a two-matrix GELU projector; BF16 matrices, F32 vectors).
//
// Clean-room for b70::Inkling2Graph. The legacy engine's encoder (inkling2/src/vision.hpp) was read for the math and
// for its summation orders, which the scalar reference path retains:
//   - pixels: pad right / bottom to multiples of 40 with -1, (v - 127.5) / 127.5, planar, rounded to FP16;
//   - patch embedding: per output, a fused multiply-add chain over the 1200 patch values in (channel, y, x) order,
//     plus the position table (bilinear with half-pixel centres and edge clamp when the grid is not 32 x 32);
//   - every matrix product (BF16 weights decoded exactly, F32 inputs): the 32-value chunks of a row go to the 16 lanes
//     of a sub-group round robin; a lane sums each of its chunks with a fused multiply-add chain from 0 and adds the
//     chunk sums in order; the lanes then add by xor-shuffles 8, 4, 2, 1. Bias, GELU (erf) and the layer-scaled
//     residual are the same single operations the legacy separate launches perform, applied to that sum;
//   - LayerNorm: 256 threads per row; sums by sub-group xor-shuffles then the 16 sub-group sums in order;
//   - attention: per query row and key block of 32 (two groups of 16, lane = key), the scores (fused multiply-add
//     chain over the 64 channels, x 0.125), the running maximum, the rescale factor, exp, the block sum (two groups,
//     then xor-shuffles 8, 4, 2, 1), then P.V by keys in order; out = o x (1 / L). The legacy kernel holds 16 query
//     rows per sub-group in a 256-register file; this one holds 8 in the 128-register file: each row's operations
//     and their order are unchanged.
// The scalar reference uses 128 GRFs and subgroups of 16. The default XMX path uses tiled DPAS
// products and FP16 attention operands. INK_VISION_MM=exact selects the reference arithmetic.
// Host memory is ordinary pageable RAM. The in-order queue consumes raw RGB before block 0 reuses its staging area.
// Host-safe under -DB70_SHARED_HOST_ONLY: the geometry check and the RGB file reader.

#include "gguf.hpp"
#include "kernel_plan_config.hpp"
#include "platform.hpp"
#include "inkling2_cache.hpp"   // ink_state::Xxh64, copy_wait, DrainOnThrow

#ifndef B70_SHARED_HOST_ONLY
#include "xe2_vit_ops.hpp"
#include "kernels/dpas/xe2_vit_preproc.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::ink_vision {

inline constexpr int C = 1024, NH = 16, HD = 64, FF = 4096, NL = 23, PS = 20, GRID = 32, OUT = 2304;
inline constexpr int KP = 3 * PS * PS;       // values per patch
inline constexpr int SG = 16, NORM_WG = 256;
inline constexpr float EPS = 1.0e-5f;
inline constexpr uint32_t GGML_F32 = 0, GGML_BF16 = 30;
inline constexpr int max_rows_limit = 4096;   // rows per picture at most (INK_VISION_MAX_ROWS: 1 .. this)

// A picture's geometry, every quantity checked in 64 bits before anything is allocated: padded to multiples of 40
// (nx x ny), wp x hp patches of 20 x 20, one row per 2 x 2 patch group (rows = wp / 2 x hp / 2), rgb_bytes = w x h x 3.
struct ImageGeometry {
    int w = 0, h = 0, nx = 0, ny = 0, wp = 0, hp = 0, rows = 0;
    size_t rgb_bytes = 0;
};
// The one geometry check for every entry point (serve I, INK_IMAGE_TEST, Encoder::encode): 1 <= max_rows <= 4096,
// w, h >= 1 and the rows they give at most max_rows. std::invalid_argument otherwise.
inline ImageGeometry check_image_geometry(int64_t w, int64_t h, int64_t max_rows) {
    if (max_rows < 1 || max_rows > max_rows_limit)
        throw std::invalid_argument("vision: rows per picture must be 1.." + std::to_string(max_rows_limit) + " (got " +
                                    std::to_string(max_rows) + ")");
    if (w < 1 || h < 1) throw std::invalid_argument("vision: empty picture");
    // Each side gives at least one 40-pixel group, so neither may exceed 40 x max_rows (and no product overflows).
    if (w > 40 * max_rows || h > 40 * max_rows)
        throw std::invalid_argument("vision: a " + std::to_string(w) + " x " + std::to_string(h) +
                                    " picture gives more than " + std::to_string(max_rows) + " rows");
    const int64_t gx = (w + 39) / 40, gy = (h + 39) / 40, rows = gx * gy;
    if (rows > max_rows)
        throw std::invalid_argument("vision: the picture gives " + std::to_string(rows) + " rows, more than " +
                                    std::to_string(max_rows));
    ImageGeometry g;
    g.w = int(w); g.h = int(h);
    g.nx = int(40 * gx); g.ny = int(40 * gy);
    g.wp = int(2 * gx); g.hp = int(2 * gy);
    g.rows = int(rows);
    g.rgb_bytes = size_t(w) * size_t(h) * 3;
    return g;
}

// Exactly `bytes` bytes of an RGB file: opened without blocking (a FIFO or device never holds the caller), a regular
// file of exactly that size (shorter or longer is refused), read from that descriptor. std::invalid_argument otherwise.
inline std::vector<uint8_t> read_rgb_file(const std::string& path, size_t bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) throw std::invalid_argument("cannot open " + path + ": " + std::strerror(errno));
    struct Closer { int fd; ~Closer() { ::close(fd); } } closer{fd};
    struct stat st {};
    if (::fstat(fd, &st) != 0) throw std::invalid_argument("cannot stat " + path + ": " + std::strerror(errno));
    if (!S_ISREG(st.st_mode)) throw std::invalid_argument(path + " is not a regular file");
    if (st.st_size < 0 || uint64_t(st.st_size) != uint64_t(bytes))
        throw std::invalid_argument(path + " holds " + std::to_string(int64_t(st.st_size)) + " bytes, not the " +
                                    std::to_string(bytes) + " RGB bytes of the picture");
    std::vector<uint8_t> out(bytes);
    for (size_t off = 0; off < bytes;) {
        const ssize_t r = ::pread(fd, out.data() + off, std::min<size_t>(bytes - off, size_t(64) << 20), off_t(off));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) throw std::invalid_argument("cannot read " + path + ": " + std::strerror(errno));
        if (r == 0) throw std::invalid_argument(path + " became shorter while being read");
        off += size_t(r);
    }
    return out;
}

#ifndef B70_SHARED_HOST_ONLY
namespace detail {

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }
};

inline float sg_sum(sycl::sub_group sg, float v) {
#pragma clang fp contract(off)
    for (int o = SG / 2; o > 0; o >>= 1) v = v + sycl::permute_group_by_xor(sg, v, o);
    return v;
}
// Sum over a 256-thread work-group: each sub-group's xor-shuffle sum, then the 16 of them in order from 0.
inline float wg_sum(sycl::nd_item<1> it, float v, float* slm) {
#pragma clang fp contract(off)
    auto sg = it.get_sub_group();
    v = sg_sum(sg, v);
    if (sg.get_local_linear_id() == 0) slm[sg.get_group_linear_id()] = v;
    sycl::group_barrier(it.get_group());
    float t = 0.0f;
    for (int i = 0; i < NORM_WG / SG; ++i) t = t + slm[i];
    sycl::group_barrier(it.get_group());
    return t;
}
inline sycl::nd_range<1> flat_range(size_t items) {
    return sycl::nd_range<1>((items + 255) / 256 * 256, 256);
}

// LayerNorm of rows of C floats: mean, centred values, variance, then (v x 1/sqrt(var + eps)) x w + b. x may be y.
struct LayerNorm : Props {
    const float *x, *w, *b;
    float* y;
    sycl::local_accessor<float, 1> slm;
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp contract(off)
        constexpr int MV = C / NORM_WG;
        const int r = int(it.get_group(0)), l = int(it.get_local_id(0));
        const float* xr = x + size_t(r) * C;
        float xv[MV];
        float s = 0.0f;
#pragma unroll
        for (int u = 0; u < MV; ++u) { xv[u] = xr[l + NORM_WG * u]; s = s + xv[u]; }
        const float mean = wg_sum(it, s, &slm[0]) / float(C);
        float s2 = 0.0f;
#pragma unroll
        for (int u = 0; u < MV; ++u) { xv[u] = xv[u] - mean; s2 = sycl::fma(xv[u], xv[u], s2); }
        const float var = wg_sum(it, s2, &slm[0]) / float(C);
        const float sc = 1.0f / sycl::sqrt(var + EPS);
        float* yr = y + size_t(r) * C;
#pragma unroll
        for (int u = 0; u < MV; ++u) {
            const int i = l + NORM_WG * u;
            yr[i] = (xv[u] * sc) * w[i] + b[i];
        }
    }
};

enum Epilogue { EPI_STORE, EPI_BIAS, EPI_GELU, EPI_RESIDUAL };

// y[t][r] = epilogue(sum_k W[r][k] x[t][k]) for tokens t < n, W: rows x cols BF16. A sub-group computes R x T
// (row, token) sums; a work-group of NSG sub-groups takes NSG x R consecutive rows of one T-token tile.
//   EPI_STORE: y = s; EPI_BIAS: y = s + bias; EPI_GELU: v = s (+ bias), y = 0.5 v (1 + erf(v / sqrt 2));
//   EPI_RESIDUAL: y = y + (s + bias) x scale.
template<int EPI>
struct Matmul : Props {
    static constexpr int R = 4, T = 4, NSG = 8;
    static_assert(R * T == SG, "one (row, token) sum per lane at the end");
    const uint16_t* w;
    const float* x;
    float* y;
    const float *bias, *scale;
    int rows, cols, n, row_groups;
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp contract(off)
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), sgi = int(sg.get_group_linear_id());
        const int g = int(it.get_group(0)), rg = g % row_groups, t0 = (g / row_groups) * T;
        const int r0 = (rg * NSG + sgi) * R;
        const int nc = cols / 32;
        const uint16_t* wr[R];
        const float* xr[T];
#pragma unroll
        for (int r = 0; r < R; ++r) wr[r] = w + size_t(r0 + r) * size_t(cols);
#pragma unroll
        for (int t = 0; t < T; ++t) xr[t] = x + size_t(sycl::min(t0 + t, n - 1)) * size_t(cols);
        float acc[R][T];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
        for (int c = lane; c < nc; c += SG) {
            float s[R][T];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < T; ++t) s[r][t] = 0.0f;
#pragma unroll 2
            for (int i0 = 0; i0 < 32; i0 += 4) {
                float wf[R][4], xf[T][4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const sycl::vec<uint32_t, 2> p = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(wr[r] + c * 32 + i0);
                    wf[r][0] = sycl::bit_cast<float>(uint32_t(p[0] << 16));
                    wf[r][1] = sycl::bit_cast<float>(uint32_t(p[0] & 0xffff0000u));
                    wf[r][2] = sycl::bit_cast<float>(uint32_t(p[1] << 16));
                    wf[r][3] = sycl::bit_cast<float>(uint32_t(p[1] & 0xffff0000u));
                }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(xr[t] + c * 32 + i0);
                    xf[t][0] = v[0]; xf[t][1] = v[1]; xf[t][2] = v[2]; xf[t][3] = v[3];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int t = 0; t < T; ++t) s[r][t] = sycl::fma(wf[r][j], xf[t][j], s[r][t]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < T; ++t) acc[r][t] = acc[r][t] + s[r][t];
        }
        float mine = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = sg_sum(sg, acc[r][t]);
                if (lane == r * T + t) mine = v;
            }
        const int r = r0 + lane / T, t = t0 + lane % T;
        if (t >= n) return;
        float* out = y + size_t(t) * size_t(rows) + size_t(r);
        if constexpr (EPI == EPI_STORE) {
            *out = mine;
        } else if constexpr (EPI == EPI_BIAS) {
            *out = mine + bias[r];
        } else if constexpr (EPI == EPI_GELU) {
            const float v = bias ? mine + bias[r] : mine;
            *out = 0.5f * v * (1.0f + sycl::erf(v * 0.70710678118654752440f));
        } else {
            *out = *out + (mine + bias[r]) * scale[r];
        }
    }
};

// The same sums with one token per lane: lane t builds its (row, token) sum as Matmul's sub-group does, chunk c into
// virtual lane c % 16 (a fused multiply-add chain from 0 per chunk, chunk sums added in order), then the 16 virtual
// lanes added in sg_sum's xor-shuffle tree:
//   (((v0+v8)+(v4+v12))+((v2+v10)+(v6+v14)))+(((v1+v9)+(v5+v13))+((v3+v11)+(v7+v15))).
// Each weight word is read once for the sub-group's 16 tokens (lane-spread, then broadcast). cols: a multiple of 512.
// (Adding the virtual lanes as soon as both halves of a pair exist holds 5 sums per row instead of 16, but 8 rows per
// sub-group then still spill at 128 registers, and 4 rows run slower that way: 38.3 vs 35.0 ms per 640 x 360 picture.)
template<int EPI, int R>
struct MatmulT : Props {
    static constexpr int NSG = 8;
    const uint16_t* w;
    const float* x;
    float* y;
    const float *bias, *scale;
    int rows, cols, n, row_groups;
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp contract(off)
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), sgi = int(sg.get_group_linear_id());
        const int g = int(it.get_group(0)), rg = g % row_groups, t = (g / row_groups) * SG + lane;
        const int r0 = (rg * NSG + sgi) * R;
        const float* xr = x + size_t(sycl::min(t, n - 1)) * size_t(cols);
        const uint32_t* wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wr[r] = reinterpret_cast<const uint32_t*>(w + size_t(r0 + r) * size_t(cols));
        float acc[SG][R];
#pragma unroll
        for (int v = 0; v < SG; ++v)
#pragma unroll
            for (int r = 0; r < R; ++r) acc[v][r] = 0.0f;
        const int nc = cols / 32;
        for (int c0 = 0; c0 < nc; c0 += SG) {
#pragma unroll
            for (int v = 0; v < SG; ++v) {
                const int c = c0 + v;
                float lo[R], hi[R], s[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t word = wr[r][c * 16 + lane];
                    lo[r] = sycl::bit_cast<float>(uint32_t(word << 16));
                    hi[r] = sycl::bit_cast<float>(uint32_t(word & 0xffff0000u));
                    s[r] = 0.0f;
                }
                const float* xc = xr + c * 32;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(xc + 4 * q);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int i = 4 * q + j;   // element i of the chunk: word i / 2, half i % 2
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            s[r] = sycl::fma(sycl::select_from_group(sg, (i & 1) ? hi[r] : lo[r], i / 2), xv[j], s[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[v][r] = acc[v][r] + s[r];
            }
        }
        if (t >= n) return;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float sum = (((acc[0][r] + acc[8][r]) + (acc[4][r] + acc[12][r])) +
                               ((acc[2][r] + acc[10][r]) + (acc[6][r] + acc[14][r]))) +
                              (((acc[1][r] + acc[9][r]) + (acc[5][r] + acc[13][r])) +
                               ((acc[3][r] + acc[11][r]) + (acc[7][r] + acc[15][r])));
            const int row = r0 + r;
            float* out = y + size_t(t) * size_t(rows) + size_t(row);
            if constexpr (EPI == EPI_STORE) {
                *out = sum;
            } else if constexpr (EPI == EPI_BIAS) {
                *out = sum + bias[row];
            } else if constexpr (EPI == EPI_GELU) {
                const float v = bias ? sum + bias[row] : sum;
                *out = 0.5f * v * (1.0f + sycl::erf(v * 0.70710678118654752440f));
            } else {
                *out = *out + (sum + bias[row]) * scale[row];
            }
        }
    }
};

// 2D RoPE of the 16 heads of each row: dims 0..31 by the column position, 32..63 by the row position; the class row at
// (0, 0), patch p at (p % wp + 1, p / wp + 1); adjacent pairs, cos / sin from the host tables.
struct Rope : Props {
    float* x;
    const float *co, *si;
    int np, wp;
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp contract(off)
        const size_t id = it.get_global_linear_id();
        if (id >= size_t(np) * NH * 32) return;
        const int i = int(id / (NH * 32)), hh = int(id % (NH * 32)) / 32, j = int(id % 32);
        const int pw = i == 0 ? 0 : (i - 1) % wp + 1, ph = i == 0 ? 0 : (i - 1) / wp + 1;
        const int hf = j / 16, jj = j % 16, p = hf ? ph : pw;
        float* v = x + size_t(i) * C + hh * HD + hf * 32 + 2 * jj;
        const float c = co[p * 16 + jj], s = si[p * 16 + jj];
        const float x0 = v[0], x1 = v[1];
        v[0] = x0 * c - x1 * s;
        v[1] = x0 * s + x1 * c;
    }
};

// Bidirectional attention of all rows and heads, scale 0.125: a work-group = NSG sub-groups of NR query rows, one head;
// key blocks of 32 staged in local memory (see the header for the per-row order).
template<int NR_>
struct Attention : Props {
    static constexpr int NR = NR_, NSG = 8, KB = 32, QT = NR * NSG;
    const float *q, *k, *v;
    float* out;
    int np;
    sycl::local_accessor<float, 2> ks, vs;
    void operator()(sycl::nd_item<2> it) const {
#pragma clang fp contract(off)
        auto sg = it.get_sub_group();
        const int sgi = int(it.get_local_id(0)), lane = int(it.get_local_id(1)), t = sgi * SG + lane;
        const int g = int(it.get_group(0)), hh = g % NH, r0 = (g / NH) * QT + sgi * NR;
        float ql[NR][4], o[NR][4], M[NR], L[NR];
#pragma unroll
        for (int a = 0; a < NR; ++a) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                ql[a][m] = r0 + a < np ? q[size_t(r0 + a) * C + hh * HD + lane + 16 * m] : 0.0f;
                o[a][m] = 0.0f;
            }
            M[a] = -INFINITY;
            L[a] = 0.0f;
        }
        for (int k0 = 0; k0 < np; k0 += KB) {
            for (int e2 = t; e2 < KB * HD; e2 += NSG * SG) {
                const int rr = e2 / HD, c = e2 % HD;
                const bool in = k0 + rr < np;
                ks[rr][c] = in ? k[size_t(k0 + rr) * C + hh * HD + c] : 0.0f;
                vs[rr][c] = in ? v[size_t(k0 + rr) * C + hh * HD + c] : 0.0f;
            }
            sycl::group_barrier(it.get_group());
            float sc[2][NR];
#pragma unroll
            for (int gq = 0; gq < 2; ++gq) {
#pragma unroll
                for (int a = 0; a < NR; ++a) sc[gq][a] = 0.0f;
                // 16 channels at a time with compile-time lane indices (a broadcast operand, not a shuffle)
#pragma unroll 1
                for (int m = 0; m < 4; ++m) {
                    float qa[NR];
#pragma unroll
                    for (int a = 0; a < NR; ++a) qa[a] = m == 0 ? ql[a][0] : m == 1 ? ql[a][1] : m == 2 ? ql[a][2] : ql[a][3];
#pragma unroll
                    for (int cc = 0; cc < 16; ++cc) {   // channel c = 16 m + cc, ascending
                        const float kf = ks[16 * gq + lane][16 * m + cc];
#pragma unroll
                        for (int a = 0; a < NR; ++a)
                            sc[gq][a] = sycl::fma(sycl::select_from_group(sg, qa[a], cc), kf, sc[gq][a]);
                    }
                }
                const bool in = k0 + 16 * gq + lane < np;
#pragma unroll
                for (int a = 0; a < NR; ++a) sc[gq][a] = in ? sc[gq][a] * 0.125f : -INFINITY;
            }
#pragma unroll
            for (int a = 0; a < NR; ++a) {
                const float mb = sycl::reduce_over_group(sg, sycl::fmax(sc[0][a], sc[1][a]), sycl::maximum<float>());
                const float mn = sycl::fmax(M[a], mb), al = sycl::exp(M[a] - mn);
                M[a] = mn;
                sc[0][a] = sycl::exp(sc[0][a] - mn);
                sc[1][a] = sycl::exp(sc[1][a] - mn);
                float ls = sc[0][a] + sc[1][a];
                ls = ls + sycl::permute_group_by_xor(sg, ls, 8);
                ls = ls + sycl::permute_group_by_xor(sg, ls, 4);
                ls = ls + sycl::permute_group_by_xor(sg, ls, 2);
                ls = ls + sycl::permute_group_by_xor(sg, ls, 1);
                L[a] = L[a] * al + ls;
#pragma unroll
                for (int m = 0; m < 4; ++m) o[a][m] = o[a][m] * al;
            }
#pragma unroll
            for (int gq = 0; gq < 2; ++gq)
#pragma unroll
                for (int u = 0; u < 16; ++u) {
                    float vf[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) vf[m] = vs[16 * gq + u][lane + 16 * m];
#pragma unroll
                    for (int a = 0; a < NR; ++a) {
                        const float pb = sycl::select_from_group(sg, sc[gq][a], u);
#pragma unroll
                        for (int m = 0; m < 4; ++m) o[a][m] = sycl::fma(pb, vf[m], o[a][m]);
                    }
                }
            sycl::group_barrier(it.get_group());
        }
#pragma unroll
        for (int a = 0; a < NR; ++a)
            if (r0 + a < np) {
                const float inv = 1.0f / L[a];
#pragma unroll
                for (int m = 0; m < 4; ++m) out[size_t(r0 + a) * C + hh * HD + lane + 16 * m] = o[a][m] * inv;
            }
    }
};

// Rows 1..P: the patch embedding (a fused multiply-add chain over the patch's 1200 values in (channel, y, x) order)
// plus the position table; row 0: the class embedding plus its position. A work-group = 256 outputs of one patch.
struct PatchEmbed : Props {
    const float *pix, *wpe, *pos, *cls, *clsp;
    float* x;
    int wp, hp;
    bool projected;
    sycl::local_accessor<float, 1> col;
    void operator()(sycl::nd_item<1> it) const {
#pragma clang fp contract(off)
        const int p = int(it.get_group(0)) / (C / 256), o = int(it.get_group(0)) % (C / 256) * 256 + int(it.get_local_id(0));
        const int px = p % wp, py = p / wp, l = int(it.get_local_id(0));
        const size_t offset = size_t(1 + p) * C + o;
        float acc = 0.0f;
        if (projected) {
            acc = x[offset];
        } else {
            for (int k = l; k < KP; k += 256) col[k] = pix[size_t(p) * KP + k];
            sycl::group_barrier(it.get_group());
            const float* wr = wpe + size_t(o) * KP;
            for (int k = 0; k < KP; ++k) acc = sycl::fma(col[k], wr[k], acc);
        }
        float pe;
        if (wp == GRID && hp == GRID) {
            pe = pos[size_t(py * GRID + px) * C + o];
        } else {   // half-pixel bilinear, edge clamp, no antialias
            const float fx = float(wp) / float(GRID), fy = float(hp) / float(GRID);
            const float yy = (float(py) + 0.5f) / fy - 0.5f, xx = (float(px) + 0.5f) / fx - 0.5f;
            int y0 = int(sycl::floor(yy)), x0 = int(sycl::floor(xx));
            int y1 = y0 + 1, x1 = x0 + 1;
            y0 = sycl::clamp(y0, 0, GRID - 1); y1 = sycl::clamp(y1, 0, GRID - 1);
            x0 = sycl::clamp(x0, 0, GRID - 1); x1 = sycl::clamp(x1, 0, GRID - 1);
            const float dy = sycl::clamp(yy - float(y0), 0.0f, 1.0f), dx = sycl::clamp(xx - float(x0), 0.0f, 1.0f);
            const float a = pos[size_t(y0 * GRID + x0) * C + o], b = pos[size_t(y0 * GRID + x1) * C + o];
            const float c2 = pos[size_t(y1 * GRID + x0) * C + o], d2 = pos[size_t(y1 * GRID + x1) * C + o];
            pe = a * (1.0f - dx) * (1.0f - dy) + b * dx * (1.0f - dy) + c2 * (1.0f - dx) * dy + d2 * dx * dy;
        }
        x[offset] = acc + pe;
        if (p == 0) x[o] = cls[o] + clsp[o];
    }
};

// The 2 x 2 merge without the class row: z[r] = rows (top-left, top-right, bottom-left, bottom-right) of group r.
struct Merge : Props {
    const float* x;
    float* z;
    int m, wp;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id();
        if (id >= size_t(m) * 4 * C) return;
        const int r = int(id / (4 * C)), j = int(id % (4 * C)), c = j % C, q4 = j / C, dx = q4 % 2, dy = q4 / 2;
        const int mw = wp / 2, xb = r % mw, yb = r / mw;
        z[id] = x[size_t(1 + (2 * yb + dy) * wp + 2 * xb + dx) * C + c];
    }
};

}  // namespace detail

// The encoder on one card. alloc(bytes) returns card memory the caller owns (and frees with its device context),
// so the caller's VRAM accounting and reserve apply.
class Encoder {
public:
    static constexpr int attn_rows = 8;   // query rows per sub-group (128 registers, no spill)
    static constexpr int token_rows = 4;  // MatmulT: rows per sub-group
    struct Mat { const uint16_t* w = nullptr; int rows = 0, cols = 0; };
    struct Blk { const float *ln1w, *ln1b, *qb, *kb, *vb, *ob, *ls1, *ln2w, *ln2b, *upb, *downb, *ls2; Mat q, k, v, o, up, down; };

    // max_rows_: rows per picture at most, 1 .. max_rows_limit (std::invalid_argument otherwise).
    Encoder(const std::string& path, sycl::queue& queue, const std::function<void*(size_t)>& alloc, int max_rows_ = 4096,
            int row_block = 512)
        : q(queue), alloc_rgb(alloc), max_rows(checked_max_rows(max_rows_)), rb(std::max(4, row_block)) {
        if (!q.is_in_order()) throw std::invalid_argument("Inkling vision requires an in-order queue");
        GGUFFile g(path);
        auto pt = g.meta_s.find("clip.vision.projector_type");
        if (pt == g.meta_s.end() || pt->second != "inkling2v")
            throw std::runtime_error("vision: " + path + " is not an Inkling-2 image encoder (clip.vision.projector_type inkling2v)");
        // Every architecture value the file supplies must be the one this encoder's fixed computation uses.
        for (const auto& [key, value] : {std::pair<const char*, int64_t>{"clip.vision.embedding_length", C},
                                         {"clip.vision.attention.head_count", NH}, {"clip.vision.feed_forward_length", FF},
                                         {"clip.vision.block_count", NL}, {"clip.vision.patch_size", PS},
                                         {"clip.vision.image_size", GRID * PS}, {"clip.vision.projection_dim", OUT},
                                         {"clip.vision.spatial_merge_size", 2}})
            if (const auto it = g.meta_i.find(key); it != g.meta_i.end() && it->second != value)
                throw std::runtime_error("vision: " + path + ": " + key + " = " + std::to_string(it->second) +
                                         ", this encoder computes " + std::to_string(value));
        if (const auto it = g.meta_f.find("clip.vision.attention.layer_norm_epsilon");
            it != g.meta_f.end() && float(it->second) != EPS)
            throw std::runtime_error("vision: " + path + ": clip.vision.attention.layer_norm_epsilon is not 1e-5");
        PageAlignedBuffer<uint8_t> stage;
        stage.resize(size_t(8) << 20);
        ink_state::DrainOnThrow drain(q);   // after stage: an unwinding upload drains before stage is freed
        ink_state::Xxh64 ident;             // projector identity: every tensor's name, type, shape and bytes
        auto upload = [&](const std::string& name, uint32_t type, std::initializer_list<uint64_t> shape) -> const void* {
            const TensorInfo* t = g.find(name);
            if (!t) throw std::runtime_error("vision: missing " + name);
            if (t->type != type) throw std::runtime_error("vision: " + name + " has an unexpected type");
            if (t->n_dims != shape.size()) throw std::runtime_error("vision: " + name + " has an unexpected rank");
            size_t i = 0;
            for (uint64_t ne : shape)
                if (t->ne[i++] != ne) throw std::runtime_error("vision: " + name + " has an unexpected shape");
            for (; i < 4; ++i)
                if (t->ne[i] != 1) throw std::runtime_error("vision: " + name + " has an unexpected shape");
            const size_t want = (type == GGML_BF16 ? 2u : 4u) * [&] { size_t c = 1; for (uint64_t ne : shape) c *= ne; return c; }();
            if (t->nbytes != want || !t->host_ptr) throw std::runtime_error("vision: " + name + " has an unexpected size");
            ident.update(name.data(), name.size());
            ident.update(&t->type, sizeof(t->type));
            ident.update(t->ne, sizeof(t->ne));
            auto* dst = static_cast<uint8_t*>(alloc(want));
            for (size_t off = 0; off < want; off += stage.count) {
                const size_t n = std::min(stage.count, want - off);
                std::memcpy(stage.data(), t->host_ptr + off, n);
                ident.update(stage.data(), n);
                ink_state::copy_wait(q, dst + off, stage.data(), n);
            }
            weight_bytes += want;
            return dst;
        };
        auto vec = [&](const std::string& name, uint64_t n) { return static_cast<const float*>(upload(name, GGML_F32, {n})); };
        auto mat = [&](const std::string& name, int cols, int rows) {
            Mat m;
            m.w = static_cast<const uint16_t*>(upload(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)}));
            m.rows = rows;
            m.cols = cols;
            return m;
        };
        patch = static_cast<const float*>(upload("v.patch_embd.weight", GGML_F32, {PS, PS, 3, C}));
        pos = static_cast<const float*>(upload("v.position_embd.weight", GGML_F32, {C, GRID * GRID}));
        cls = vec("v.class_embd", C);
        clsp = vec("v.class_position_embd.weight", C);
        prew = vec("v.pre_ln.weight", C);
        preb = vec("v.pre_ln.bias", C);
        mm1 = mat("mm.1.weight", 4 * C, 4 * C);
        mm2 = mat("mm.2.weight", 4 * C, OUT);
        blocks.resize(NL);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            Blk& b = blocks[size_t(l)];
            b.ln1w = vec(p + "ln1.weight", C); b.ln1b = vec(p + "ln1.bias", C);
            b.q = mat(p + "attn_q.weight", C, C); b.qb = vec(p + "attn_q.bias", C);
            b.k = mat(p + "attn_k.weight", C, C); b.kb = vec(p + "attn_k.bias", C);
            b.v = mat(p + "attn_v.weight", C, C); b.vb = vec(p + "attn_v.bias", C);
            b.o = mat(p + "attn_out.weight", C, C); b.ob = vec(p + "attn_out.bias", C);
            b.ls1 = vec(p + "ls1.weight", C); b.ls2 = vec(p + "ls2.weight", C);
            b.ln2w = vec(p + "ln2.weight", C); b.ln2b = vec(p + "ln2.bias", C);
            b.up = mat(p + "ffn_up.weight", C, FF); b.upb = vec(p + "ffn_up.bias", FF);
            b.down = mat(p + "ffn_down.weight", FF, C); b.downb = vec(p + "ffn_down.bias", C);
        }
        max_np = 4 * max_rows + 1;
        max_side = 2 * max_rows;
        auto falloc = [&](size_t n) { return static_cast<float*>(alloc(n * sizeof(float))); };
        const size_t hidden_count = size_t(max_np) * C;
        const size_t ff_count = size_t(rb) * FF;
        // H and F are both dead between the V projection and the next layer norm.
        // Allocate them together so packed attention can use the full interval.
        X = falloc(hidden_count);
        H = falloc(hidden_count + ff_count);
        attention_scratch_bytes = (hidden_count + ff_count) * sizeof(float);
        F = H + hidden_count;
        A = falloc(hidden_count);
        QKV = falloc(3 * hidden_count);
        // After attention, QKV is dead until the next layer (or merger). Use
        // its full FFN row capacity when it exceeds the text batch allocation.
        const int qkv_ff_rows = int(3 * hidden_count / FF);
        if (xmx && qkv_ff_rows > rb) {
            F = QKV;
            rb = qkv_ff_rows;
        }
        rc = falloc(size_t(max_side + 1) * 16);
        rs = falloc(size_t(max_side + 1) * 16);
        buffer_bytes = (hidden_count * 6 + ff_count + size_t(2) * (max_side + 1) * 16) * sizeof(float);
        // The absolute row/column index is the only input to these tables. Keep every valid prefix resident.
        const size_t axis_count = size_t(max_side + 1) * 16;
        PageAlignedBuffer<float> trig;
        trig.resize(2 * axis_count);
        ink_state::DrainOnThrow drain_trig(q);
        const float sf = ::powf(10000.0f, -2.0f / 32.0f);
        for (int p = 0; p <= max_side; ++p) {
            float th = float(p);
            for (int j = 0; j < 16; ++j) {
                trig[p * 16 + j] = ::cosf(th);
                trig[axis_count + p * 16 + j] = ::sinf(th);
                th = th * sf;
            }
        }
        q.memcpy(rc, trig.data(), axis_count * sizeof(float));
        ink_state::copy_wait(q, rs, trig.data() + axis_count, axis_count * sizeof(float));
        projector_id = ident.digest();
    }

    // Kernel events by kind for a caller's timing (a queue made with enable_profiling); null: none kept.
    std::vector<std::pair<const char*, sycl::event>>* trace = nullptr;

    size_t device_bytes() const { return weight_bytes + buffer_bytes; }
    bool uses_xmx() const { return xmx; }
    int max_picture_rows() const { return max_rows; }
    // XXH64 of every projector tensor (name, type, shape, bytes): the encoder's identity in picture digests.
    // Wave-16U: tagged while the XMX GEMMs run 1-pass (balanced / speed), so a mode switch never reuses rows.
    uint64_t projector_identity() const {
        return (xmx && ::b70::vit_fast_fp16_enabled()) ? ::b70::vit_fast_fp16_identity(projector_id) : projector_id;
    }
    double last_seconds() const { return last_s; }

    // Rows (M x 2304 floats) for an 8-bit RGB picture (w x h, rows top first; rgb_len: exactly w x h x 3) into out.
    void encode(const uint8_t* rgb, size_t rgb_len, int w, int h, PageAlignedBuffer<float>& out, int& M) {
        const ImageGeometry geo = check_image_geometry(w, h, max_rows);
        if (!rgb || rgb_len != geo.rgb_bytes)
            throw std::invalid_argument("vision: a " + std::to_string(w) + " x " + std::to_string(h) + " picture needs " +
                                        std::to_string(geo.rgb_bytes) + " RGB bytes (got " + std::to_string(rgb_len) + ")");
        const int nx = geo.nx, ny = geo.ny, wp = geo.wp, hp = geo.hp, P = wp * hp, np = P + 1;
        M = geo.rows;
        ink_state::DrainOnThrow drain_all(q);   // out (the caller's) and the card buffers stay valid until a drain
        const auto t0 = std::chrono::steady_clock::now();
        if (gpu_preproc) {
            // H is dead until block 0's layer_norm. QKV holds [patch][channel][ky][kx] for the embedding.
            uint8_t* d_rgb = reinterpret_cast<uint8_t*>(H);
            if (rgb_len > size_t(max_np) * C * sizeof(float)) {
                if (!d_rgb_extra) {
                    // The caller owns arena allocations. A single overflow allocation covers every admissible image.
                    const size_t max_rgb_bytes = size_t(max_np - 1) * KP;
                    d_rgb_extra = static_cast<uint8_t*>(alloc_rgb(max_rgb_bytes));
                    buffer_bytes += max_rgb_bytes;
                }
                d_rgb = d_rgb_extra;
            }
            q.memcpy(d_rgb, rgb, rgb_len);
            vit_preproc::ink_patchify(q, d_rgb, QKV, w, h, nx, ny, PS);
        } else {
            PageAlignedBuffer<float> pix;
            pix.resize(size_t(3) * nx * ny);
            ink_state::DrainOnThrow drain(q);   // drain before pix is freed
            const float padv = float(sycl::half((-1.0f - 127.5f) / 127.5f));
            for (int c = 0; c < 3; ++c)
                for (int y = 0; y < ny; ++y)
                    for (int x = 0; x < nx; ++x) {
                        float v = padv;
                        if (x < w && y < h) v = float(sycl::half((float(rgb[(size_t(y) * w + x) * 3 + c]) - 127.5f) / 127.5f));
                        const size_t patch_index = size_t(y / PS) * wp + x / PS;
                        const int component = (c * PS + y % PS) * PS + x % PS;
                        pix.data()[patch_index * KP + component] = v;
                    }
            ink_state::copy_wait(q, QKV, pix.data(), pix.count * sizeof(float));   // (free until the first block)
        }
        const float* pixd = QKV;
        if (xmx)
            note("patch", vit_xe2::matmul(q, patch, pixd, X + C, nullptr, nullptr, C, KP, P,
                                         false, vit_xe2::Activation::none, ::b70::vit_fast_fp16_enabled()));
        note("patch", q.submit([&](sycl::handler& hd) {
            detail::PatchEmbed k{{}, pixd, patch, pos, cls, clsp, X, wp, hp, xmx,
                                 sycl::local_accessor<float, 1>(xmx ? 1 : KP, hd)};
            hd.parallel_for(sycl::nd_range<1>(size_t(P) * C, 256), k);
        }));
        layer_norm(X, X, prew, preb, np);
        float *Q = QKV, *K = QKV + size_t(max_np) * C, *V = QKV + size_t(2) * max_np * C;
        for (int l = 0; l < NL; ++l) {
            const Blk& b = blocks[size_t(l)];
            layer_norm(X, H, b.ln1w, b.ln1b, np);
            matmul<detail::EPI_BIAS>(b.q, H, Q, np, b.qb, nullptr);
            matmul<detail::EPI_BIAS>(b.k, H, K, np, b.kb, nullptr);
            matmul<detail::EPI_BIAS>(b.v, H, V, np, b.vb, nullptr);
            rope(Q, np, wp);
            rope(K, np, wp);
            attention(Q, K, V, np);
            matmul<detail::EPI_RESIDUAL>(b.o, A, X, np, b.ob, b.ls1);
            layer_norm(X, H, b.ln2w, b.ln2b, np);
            for (int r0 = 0; r0 < np; r0 += rb) {
                const int nr = std::min(rb, np - r0);
                matmul<detail::EPI_GELU>(b.up, H + size_t(r0) * C, F, nr, b.upb, nullptr);
                matmul<detail::EPI_RESIDUAL>(b.down, F, X + size_t(r0) * C, nr, b.downb, b.ls2);
            }
        }
        float *Z = QKV, *Z2 = QKV + size_t(M) * 4 * C, *Y = QKV + size_t(2) * M * 4 * C;
        {
            const float* xs = X;
            const int m = M;
            note("merge", q.parallel_for(detail::flat_range(size_t(M) * 4 * C), detail::Merge{{}, xs, Z, m, wp}));
        }
        matmul<detail::EPI_GELU>(mm1, Z, Z2, M, nullptr, nullptr);
        matmul<detail::EPI_STORE>(mm2, Z2, Y, M, nullptr, nullptr);
        out.resize(size_t(M) * OUT);
        ink_state::copy_wait(q, out.data(), Y, size_t(M) * OUT * sizeof(float));
        last_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

private:
    static int checked_max_rows(int v) {
        (void)check_image_geometry(1, 1, v);   // throws unless 1 <= v <= max_rows_limit
        return v;
    }
    sycl::queue& q;
    const bool gpu_preproc = ::b70::kernel_plan::vit_gpu_preproc_enabled();
    std::function<void*(size_t)> alloc_rgb;
    uint8_t* d_rgb_extra = nullptr;
    // Both historical scalar layouts remain available. Exact also selects the original attention reduction.
    const bool xmx = [] {
        const char* v = std::getenv("INK_VISION_MM");
        return ::b70::kernel_plan::vit_xmx_enabled() && (!v || !*v || std::strcmp(v, "xmx") == 0);
    }();
    const bool lane_per_token = [] {
        const char* v = std::getenv("INK_VISION_MM");
        return !(v && std::string(v) == "lanes");
    }();
    int max_rows, rb, max_np = 0, max_side = 0;
    uint64_t projector_id = 0;
    const float *patch = nullptr, *pos = nullptr, *cls = nullptr, *clsp = nullptr, *prew = nullptr, *preb = nullptr;
    Mat mm1, mm2;
    std::vector<Blk> blocks;
    float *X = nullptr, *H = nullptr, *A = nullptr, *QKV = nullptr, *F = nullptr, *rc = nullptr, *rs = nullptr;
    size_t weight_bytes = 0, buffer_bytes = 0, attention_scratch_bytes = 0;
    double last_s = 0.0;

    void note(const char* kind, sycl::event e) {
        if (trace) trace->emplace_back(kind, std::move(e));
    }
    void layer_norm(const float* x, float* y, const float* w, const float* b, int nrows) {
        note("norm", q.submit([&](sycl::handler& h) {
            detail::LayerNorm k{{}, x, w, b, y, sycl::local_accessor<float, 1>(NORM_WG / SG, h)};
            h.parallel_for(sycl::nd_range<1>(size_t(nrows) * NORM_WG, NORM_WG), k);
        }));
    }
    template<int EPI>
    void matmul(const Mat& m, const float* x, float* y, int n, const float* bias, const float* scale) {
        if (xmx) {
            constexpr auto activation = EPI == detail::EPI_GELU ? vit_xe2::Activation::gelu_erf
                                                                : vit_xe2::Activation::none;
            note("matmul", vit_xe2::matmul(q, m.w, x, y, bias, scale, m.rows, m.cols, n,
                                          EPI == detail::EPI_RESIDUAL, activation, ::b70::vit_fast_fp16_enabled()));
            return;
        }
        if (lane_per_token) {
            using K = detail::MatmulT<EPI, token_rows>;
            if (m.rows % (token_rows * K::NSG) || m.cols % 512) throw std::logic_error("vision: matrix shape");
            const int row_groups = m.rows / (token_rows * K::NSG), tiles = (n + SG - 1) / SG;
            note("matmul", q.parallel_for(sycl::nd_range<1>(size_t(tiles) * row_groups * K::NSG * SG, K::NSG * SG),
                                          K{{}, m.w, x, y, bias, scale, m.rows, m.cols, n, row_groups}));
            return;
        }
        using K = detail::Matmul<EPI>;
        if (m.rows % (K::R * K::NSG) || m.cols % 32) throw std::logic_error("vision: matrix shape");
        const int row_groups = m.rows / (K::R * K::NSG), tiles = (n + K::T - 1) / K::T;
        note("matmul", q.parallel_for(sycl::nd_range<1>(size_t(tiles) * row_groups * K::NSG * SG, K::NSG * SG),
                                      K{{}, m.w, x, y, bias, scale, m.rows, m.cols, n, row_groups}));
    }
    void rope(float* x, int np, int wp) {
        note("rope", q.parallel_for(detail::flat_range(size_t(np) * NH * 32), detail::Rope{{}, x, rc, rs, np, wp}));
    }
    void attention(const float* qp, const float* kp, const float* vp, int np) {
        if (xmx) {
            note("attention", vit_xe2::attention(q, qp, kp, vp, A, np, NH, HD, C, 0.125f,
                                                H, attention_scratch_bytes));
            return;
        }
        using K = detail::Attention<attn_rows>;
        const int nblk = (np + K::QT - 1) / K::QT;
        float* out = A;
        note("attention", q.submit([&](sycl::handler& h) {
            K k{{}, qp, kp, vp, out, np, sycl::local_accessor<float, 2>(sycl::range<2>(K::KB, HD + 1), h),
                sycl::local_accessor<float, 2>(sycl::range<2>(K::KB, HD), h)};
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(nblk) * NH * K::NSG, SG), sycl::range<2>(K::NSG, SG)), k);
        }));
    }
};
#endif // B70_SHARED_HOST_ONLY

}  // namespace b70::ink_vision
