#pragma once
// wide_q6_out.hpp: Production wide K_Q6_KP output projection (nl = 17..32) for ink_run_multi (Win #40).
// Instantiates ONLY ONE GPU kernel: Q6KTileR4K (paired 2-tile, R=4 rows/SG -> 8 FMA chains, SGW=8 -> 128 lanes/WG,
// grf_size<256>, #pragma unroll 1 on vi=0..15; 0 spills in FMA and -DINK_NO_FMA, 0 B extra VRAM using existing Xd).
//
// Exactness: 100% bit-for-bit identical to gemv_v(K_Q6_KP) / Gemv1R<pl::Q6_KP, 1> in both FMA and -DINK_NO_FMA builds
// (same (d * sc) * (q - 32) FP32 decode, same 32-element ordered mac() chains, same ascending chunk sums, same br4 XOR
// butterfly tree).
//
// Host-only mode: define INK_WQ6O_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are defined by this header.

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef INK_WQ6O_HOST_ONLY
#include "tok_tiles.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::wq6o {

inline constexpr int SG_SIZE = 16;
inline constexpr int M_MIN = 17;              // paired 2-tile window (17..32)
inline constexpr int M_MAX = 32;
inline constexpr int COLS_MIN = 256;
inline constexpr int COLS_MAX = 4608;
inline constexpr int ROWS_MAX = 1 << 24;
inline constexpr int MAX_LD = 1 << 25;
inline constexpr int TILE_SGW = 8;            // 128 threads/WG = 32 rows/WG
inline constexpr int TILE_R = 4;              // 4 rows/SG x 2 tiles = 8 independent FMA chains
inline constexpr int KIND_Q6_KP = 3;          // matches ink::K_Q6_KP
inline constexpr uint32_t TYPE_Q6_K = 14u;    // matches ink::G_Q6_K
inline constexpr size_t ALIGN_W = 16;
inline constexpr size_t ALIGN_XD = 16;

constexpr size_t q6kp_min_rb(int cols) noexcept {
    const size_t file_rb = static_cast<size_t>(cols / 256) * 210u;
    return ((file_rb + 15u) / 16u) * 16u;
}
constexpr int nchunks(int cols) noexcept { return cols / 32; }
constexpr size_t xd_tile_floats(int cols) noexcept {
    return static_cast<size_t>(2) * static_cast<size_t>(cols) * 16u;
}
constexpr size_t xd_tile_index(int tile, int cols, int col, int lane) noexcept {
    return (static_cast<size_t>(tile) * static_cast<size_t>(cols) + static_cast<size_t>(col)) * 16u +
           static_cast<size_t>(lane);
}
constexpr int br4_idx(int x) noexcept {
    return ((x & 1) << 3) | ((x & 2) << 1) | ((x & 4) >> 1) | ((x & 8) >> 3);
}

// ---- shared scalar arithmetic helpers --------------------------------------------------------------------------

#ifdef INK_WQ6O_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float sub_f32(float a, float b) noexcept { return a - b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
inline float h2f_u16(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0u) { f <<= 1; --e; }
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((f & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = (frac == 0u) ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (frac << 13));
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}
inline float h2f_ptr(const uint8_t *p) noexcept {
    const uint16_t b = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return h2f_u16(b);
}
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float sub_f32(float a, float b) noexcept { return a - b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
inline float h2f_ptr(const uint8_t *p) noexcept { return ink::fmt::h2f(p); }
#endif

// Shared per-lane decoder matching LaneDec<pl::Q6_KP>::get bit-for-bit on host and device.
inline void lane_dec_q6kp(const uint8_t *row, int cols, int c, int lane, float &lo, float &hi) noexcept {
    const int sb = c >> 3, ib = c & 7, n = ib >> 2, w = ib & 3;
    const uint8_t *ql = row + static_cast<size_t>(128 * sb + 64 * n + 32 * (w & 1));
    const uint8_t *qh = row + static_cast<size_t>(cols / 2 + 64 * sb + 32 * n);
    const int8_t *sc = reinterpret_cast<const int8_t *>(row + static_cast<size_t>(cols / 2 + cols / 4)) +
                       (16 * sb + 8 * n + 2 * w);
    const float d = h2f_ptr(row + static_cast<size_t>(cols / 2 + cols / 4 + cols / 16 + 2 * sb));
    const int lo_shift = (w >> 1) * 4, hi_shift = 2 * w;
    const uint32_t q0 = ((ql[lane] >> lo_shift) & 0xFu) | (((qh[lane] >> hi_shift) & 3u) << 4);
    const uint32_t q1 = ((ql[16 + lane] >> lo_shift) & 0xFu) | (((qh[16 + lane] >> hi_shift) & 3u) << 4);
    lo = mul_f32(mul_f32(d, static_cast<float>(sc[0])), sub_f32(static_cast<float>(q0), 32.0f));
    hi = mul_f32(mul_f32(d, static_cast<float>(sc[1])), sub_f32(static_cast<float>(q1), 32.0f));
}

// ---- host validation & immutable Plan --------------------------------------------------------------------------

struct Spec {
    const uint8_t *W = nullptr;
    size_t rb = 0;
    size_t w_bytes = 0;
    int rows = 0;
    int cols = 0;
    int kind = -1;
    uint32_t gtype = ~0u;
    const float *x = nullptr;       // optional for launch_tile_r4_256 (required non-null for launch() / gather)
    int ldx = 0;
    size_t x_floats = 0;
    float *xd = nullptr;
    size_t xd_floats = 0;
    float *y = nullptr;
    int ldy = 0;
    size_t y_floats = 0;
    int nl = 0;
};

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0 && (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
}
inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::wq6o::Plan: ") + msg);
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

} // namespace detail

// 64-bit raw ne[] validation BEFORE calling Tensor::rows() or narrowing to int (prevents rows() overflow).
inline void check_wview_dims(int n_dims, const int64_t ne[4]) {
    detail::require(n_dims == 2 && ne[2] == 1 && ne[3] == 1, "WView tensor must be 2D [cols, rows, 1, 1]");
    detail::require(ne[0] >= static_cast<int64_t>(COLS_MIN) && ne[0] <= static_cast<int64_t>(COLS_MAX) &&
                    (ne[0] % 256) == 0,
                    "WView 64-bit cols out of range [256, 4608] or not multiple of 256");
    detail::require(ne[1] >= 1 && ne[1] <= static_cast<int64_t>(ROWS_MAX), "WView 64-bit rows out of range");
}

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Spec &s) {
        using namespace detail;
        require(s.nl >= M_MIN && s.nl <= M_MAX, "nl must be in [17, 32]");
        require(s.rows >= 1 && s.rows <= ROWS_MAX, "rows out of range");
        require(s.cols >= COLS_MIN && s.cols <= COLS_MAX && (s.cols % 256) == 0,
                "cols must be a multiple of 256 in [256, 4608]");
        require(s.kind == KIND_Q6_KP, "weight kind must be K_Q6_KP");
        require(s.gtype == TYPE_Q6_K, "tensor type must be G_Q6_K");
        const size_t min_rb = q6kp_min_rb(s.cols);
        require(s.rb >= min_rb && (s.rb % ALIGN_W) == 0, "rb must be 16-byte aligned and >= Q6_KP min stride");
        require(s.ldy >= s.rows && s.ldy <= MAX_LD, "ldy out of range");
        require(s.W != nullptr && s.xd != nullptr && s.y != nullptr, "null W/xd/y pointer");
        require(aligned_ok(s.W, ALIGN_W), "W must be 16-byte aligned");
        require(aligned_ok(s.xd, ALIGN_XD), "xd must be 16-byte aligned");
        require(aligned_ok(s.y, alignof(float)), "y must be 4-byte aligned");

        size_t w_need = 0;
        require(mul_ok(static_cast<size_t>(s.rows), s.rb, w_need), "W byte size overflow");
        require(s.w_bytes >= w_need, "W capacity too small");

        const size_t xd_need_f = xd_tile_floats(s.cols);
        size_t xd_bytes = 0;
        require(mul_ok(xd_need_f, sizeof(float), xd_bytes), "xd byte size overflow");
        require(s.xd_floats >= xd_need_f, "xd capacity too small");

        const size_t y_need_f = static_cast<size_t>(s.nl - 1) * static_cast<size_t>(s.ldy) + static_cast<size_t>(s.rows);
        size_t y_bytes = 0;
        require(mul_ok(y_need_f, sizeof(float), y_bytes), "y byte size overflow");
        require(s.y_floats >= y_need_f, "y capacity too small");

        require(range_ok(s.W, w_need), "W address range overflows");
        require(range_ok(s.xd, xd_bytes), "xd address range overflows");
        require(range_ok(s.y, y_bytes), "y address range overflows");

        require(!overlap(s.xd, xd_bytes, s.W, w_need), "xd overlaps W");
        require(!overlap(s.xd, xd_bytes, s.y, y_bytes), "xd overlaps y");
        require(!overlap(s.y, y_bytes, s.W, w_need), "y overlaps W");

        if (s.x != nullptr) {
            require(s.ldx >= s.cols && s.ldx <= MAX_LD, "ldx out of range");
            require(aligned_ok(s.x, alignof(float)), "x must be 4-byte aligned");
            const size_t x_need_f = static_cast<size_t>(s.nl - 1) * static_cast<size_t>(s.ldx) + static_cast<size_t>(s.cols);
            size_t x_bytes = 0;
            require(mul_ok(x_need_f, sizeof(float), x_bytes), "x byte size overflow");
            require(s.x_floats >= x_need_f, "x capacity too small");
            require(range_ok(s.x, x_bytes), "x address range overflows");
            require(!overlap(s.xd, xd_bytes, s.x, x_bytes), "xd overlaps x");
            require(!overlap(s.y, y_bytes, s.x, x_bytes), "y overlaps x");
        }
        return Plan(s);
    }

    const uint8_t *W() const noexcept { return s_.W; }
    size_t rb() const noexcept { return s_.rb; }
    int rows() const noexcept { return s_.rows; }
    int cols() const noexcept { return s_.cols; }
    const float *x() const noexcept { return s_.x; }
    int ldx() const noexcept { return s_.ldx; }
    float *xd() const noexcept { return s_.xd; }
    float *y() const noexcept { return s_.y; }
    int ldy() const noexcept { return s_.ldy; }
    int nl() const noexcept { return s_.nl; }
    bool valid() const noexcept { return valid_; }

private:
    Spec s_{};
    bool valid_ = false;
    explicit Plan(const Spec &s) noexcept : s_(s), valid_(true) {}
};

static_assert(!std::is_default_constructible_v<Plan> && !std::is_copy_assignable_v<Plan>,
              "ink::wq6o::Plan must be immutable once constructed");

// ---- host-executable production kernel model -------------------------------------------------------------------

inline void gather_tile_host(const Plan &p) {
    detail::require(p.valid() && p.x() != nullptr, "gather_tile_host: plan requires non-null x");
    const float *x = p.x();
    float *xd = p.xd();
    for (int tile = 0; tile < 2; ++tile) {
        for (int col = 0; col < p.cols(); ++col) {
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int tok = tile * 16 + lane;
                xd[xd_tile_index(tile, p.cols(), col, lane)] =
                    tok < p.nl() ? x[static_cast<size_t>(tok) * static_cast<size_t>(p.ldx()) + static_cast<size_t>(col)]
                                 : 0.0f;
            }
        }
    }
}

inline void eval_tile_r4_host(const Plan &p) {
    detail::require(p.valid(), "eval_tile_r4_host: invalid plan");
    const int nc = nchunks(p.cols());
    const int nl = p.nl();
    const int nsg = (p.rows() + TILE_R - 1) / TILE_R;

    for (int s = 0; s < nsg; ++s) {
        const int r0 = s * TILE_R;
        const uint8_t *rp[TILE_R];
        for (int j = 0; j < TILE_R; ++j) {
            const int r = (r0 + j < p.rows()) ? (r0 + j) : (p.rows() - 1);
            rp[j] = p.W() + static_cast<size_t>(r) * p.rb();
        }
        float st0[SG_SIZE][TILE_R][4]{}, st1[SG_SIZE][TILE_R][4]{};
        float res0[SG_SIZE][TILE_R]{}, res1[SG_SIZE][TILE_R]{};

        for (int vi = 0; vi < 16; ++vi) {
            const int v = br4_idx(vi);
            float acc0[SG_SIZE][TILE_R]{}, acc1[SG_SIZE][TILE_R]{};
            for (int c = v; c < nc; c += SG_SIZE) {
                float lo[SG_SIZE][TILE_R], hi[SG_SIZE][TILE_R];
                for (int l = 0; l < SG_SIZE; ++l)
                    for (int j = 0; j < TILE_R; ++j)
                        lane_dec_q6kp(rp[j], p.cols(), c, l, lo[l][j], hi[l][j]);
                float s0[SG_SIZE][TILE_R]{}, s1[SG_SIZE][TILE_R]{};
                for (int i = 0; i < 32; ++i) {
                    const int src = i & 15;
                    const bool is_hi = i >= 16;
                    for (int l = 0; l < SG_SIZE; ++l) {
                        const float a = p.xd()[xd_tile_index(0, p.cols(), 32 * c + i, l)];
                        const float b = p.xd()[xd_tile_index(1, p.cols(), 32 * c + i, l)];
                        for (int j = 0; j < TILE_R; ++j) {
                            const float w = is_hi ? hi[src][j] : lo[src][j];
                            s0[l][j] = mac_f32(s0[l][j], w, a);
                            s1[l][j] = mac_f32(s1[l][j], w, b);
                        }
                    }
                }
                for (int l = 0; l < SG_SIZE; ++l)
                    for (int j = 0; j < TILE_R; ++j) {
                        acc0[l][j] = add_f32(acc0[l][j], s0[l][j]);
                        acc1[l][j] = add_f32(acc1[l][j], s1[l][j]);
                    }
            }
            for (int l = 0; l < SG_SIZE; ++l) {
                for (int j = 0; j < TILE_R; ++j) {
                    float v0 = acc0[l][j], v1 = acc1[l][j];
                    int lev = 0;
                    for (int tt = vi; tt & 1; tt >>= 1) {
                        v0 = add_f32(st0[l][j][lev], v0);
                        v1 = add_f32(st1[l][j][lev], v1);
                        ++lev;
                    }
                    if (lev < 4) {
                        st0[l][j][lev] = v0;
                        st1[l][j][lev] = v1;
                    } else {
                        res0[l][j] = v0;
                        res1[l][j] = v1;
                    }
                }
            }
        }
        for (int l = 0; l < SG_SIZE; ++l) {
            for (int j = 0; j < TILE_R; ++j) {
                if (r0 + j < p.rows()) {
                    p.y()[static_cast<size_t>(l) * static_cast<size_t>(p.ldy()) + static_cast<size_t>(r0 + j)] = res0[l][j];
                    if (16 + l < nl) {
                        p.y()[static_cast<size_t>(16 + l) * static_cast<size_t>(p.ldy()) + static_cast<size_t>(r0 + j)] =
                            res1[l][j];
                    }
                }
            }
        }
    }
}

inline void eval_host(const Plan &p) {
    gather_tile_host(p);
    eval_tile_r4_host(p);
}

// ---- SYCL device kernel (ONLY 1 kernel instantiated: Q6KTileR4K) -----------------------------------------------
#ifndef INK_WQ6O_HOST_ONLY

static_assert(KIND_Q6_KP == K_Q6_KP && TYPE_Q6_K == G_Q6_K && SG_SIZE == SG, "wq6o constant mismatch");

inline Spec make_spec(const WView &w, size_t w_bytes,
                      const float *x, int ldx, size_t x_floats,
                      float *xd, size_t xd_floats,
                      float *y, int ldy, size_t y_floats,
                      int nl) {
    detail::require(w.t != nullptr, "WView has null tensor descriptor");
    detail::require(w.t->ne.size() == 4, "WView tensor must have 4-element ne[]");
    check_wview_dims(w.t->n_dims, w.t->ne.data());
    detail::require(w.t->rows() == w.t->ne[1], "WView rows() disagrees with ne[1]");
    Spec s{};
    s.W = w.p; s.rb = w.rb; s.w_bytes = w_bytes;
    s.rows = static_cast<int>(w.t->ne[1]);
    s.cols = static_cast<int>(w.t->ne[0]);
    s.kind = w.kind; s.gtype = w.t->type;
    s.x = x; s.ldx = ldx; s.x_floats = x_floats;
    s.xd = xd; s.xd_floats = xd_floats;
    s.y = y; s.ldy = ldy; s.y_floats = y_floats;
    s.nl = nl;
    return s;
}

struct Q6KTileR4K {
    const uint8_t *W;
    size_t rb;
    int rows, cols, nl, ldy;
    const float *xd;
    float *y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int r0 = (static_cast<int>(it.get_group(0)) * TILE_SGW + static_cast<int>(sg.get_group_linear_id())) * TILE_R;
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t *Wp = gptr(W);
        const uint8_t *rp[TILE_R];
#pragma unroll
        for (int j = 0; j < TILE_R; ++j) rp[j] = Wp + static_cast<size_t>(sycl::min(r0 + j, rows - 1)) * rb;

        const float *xt0 = gptr(xd);
        const float *xt1 = xt0 + static_cast<size_t>(cols) * 16u;
        const int nc = cols >> 5;

        float st0[TILE_R][4], st1[TILE_R][4];
        float res0[TILE_R], res1[TILE_R];

#pragma unroll 1
        for (int vi = 0; vi < 16; ++vi) {
            const int v = br4_idx(vi);
            float acc0[TILE_R], acc1[TILE_R];
#pragma unroll
            for (int j = 0; j < TILE_R; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

            for (int c = v; c < nc; c += SG_SIZE) {
                float lo[TILE_R], hi[TILE_R], s0[TILE_R], s1[TILE_R];
#pragma unroll
                for (int j = 0; j < TILE_R; ++j) {
                    lane_dec_q6kp(rp[j], cols, c, lane, lo[j], hi[j]);
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    auto m0 = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::yes>(
                        const_cast<float *>(xt0 + static_cast<size_t>(32 * 16 * c + 128 * q)));
                    auto m1 = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::yes>(
                        const_cast<float *>(xt1 + static_cast<size_t>(32 * 16 * c + 128 * q)));
                    const sycl::vec<float, 8> a = sg.load<8>(m0);
                    const sycl::vec<float, 8> b = sg.load<8>(m1);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int i = 8 * q + k;
                        const int src = i & 15;
                        const bool is_hi = (i >= 16);
#pragma unroll
                        for (int j = 0; j < TILE_R; ++j) {
                            const float w = sycl::select_from_group(sg, is_hi ? hi[j] : lo[j], src);
                            s0[j] = mac_f32(s0[j], w, a[k]);
                            s1[j] = mac_f32(s1[j], w, b[k]);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < TILE_R; ++j) {
                    acc0[j] += s0[j];
                    acc1[j] += s1[j];
                }
            }
#pragma unroll
            for (int j = 0; j < TILE_R; ++j) {
                float v0 = acc0[j], v1 = acc1[j];
                int lev = 0;
                for (int tt = vi; tt & 1; tt >>= 1) {
                    v0 = st0[j][lev] + v0;
                    v1 = st1[j][lev] + v1;
                    ++lev;
                }
                if (lev < 4) {
                    st0[j][lev] = v0;
                    st1[j][lev] = v1;
                } else {
                    res0[j] = v0;
                    res1[j] = v1;
                }
            }
        }

        float *yp = gptr(y);
#pragma unroll
        for (int j = 0; j < TILE_R; ++j) {
            if (r0 + j < rows) {
                yp[static_cast<size_t>(lane) * static_cast<size_t>(ldy) + static_cast<size_t>(r0 + j)] = res0[j];
                if (16 + lane < nl) {
                    yp[static_cast<size_t>(16 + lane) * static_cast<size_t>(ldy) + static_cast<size_t>(r0 + j)] = res1[j];
                }
            }
        }
    }
};

// Launches Q6KTileR4K on already-gathered Xd (engine.hpp keeps its existing dense_gather + xd_keep cache!).
inline sycl::event launch_tile_r4_256(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_tile_r4_256: invalid plan");
    const int nsg = (p.rows() + TILE_R - 1) / TILE_R;
    const int ngr = (nsg + TILE_SGW - 1) / TILE_SGW;
    const sycl::nd_range<1> nr(static_cast<size_t>(ngr) * TILE_SGW * SG_SIZE, static_cast<size_t>(TILE_SGW) * SG_SIZE);
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, Q6KTileR4K{p.W(), p.rb(), p.rows(), p.cols(), p.nl(), p.ldy(), p.xd(), p.y()});
    });
}

// Standalone gather + projection helper (out-of-order-queue safe via depends_on).
inline sycl::event launch(sycl::queue &q, const Plan &p) {
    detail::require(p.valid() && p.x() != nullptr, "launch: plan requires non-null x");
    const sycl::event ev_gather = dense_gather(q, p.x(), p.ldx(), p.nl(), p.cols(), p.xd());
    return launch_tile_r4_256(q, p, &ev_gather);
}

#endif // INK_WQ6O_HOST_ONLY

} // namespace ink::wq6o
