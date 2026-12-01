#pragma once
// out_q6_m28.hpp: Win #51B + Win #52A (OutQ6KM<M>) — Dedicated grf_size<128> streaming K_Q6_KP w:output kernels
// for M = 2..8 (namespace ink::oq6).
//
// Motivation (1xB70 M=8 roofline):
//   output.weight is [2304, 201024] K_Q6_KP (rb = 1,904 B -> 382.75 MB -> 0.630 ms @ 608 GB/s peak).
//   Incumbent GemvMultiM<8, true, true> (R=2, sgw=1, grf_size<256>) materializes o[2][32] + xs[32] (96+ GRFs),
//   halves Xe2 thread occupancy (grf_size<256>), dispatches 16-thread WGs (sgw=1), and runs serial 32-FMA chains ->
//   388 GB/s (0.986 ms, leaving 0.356 ms on the table).
//
// Three grf_size<128>/grf_size<256> arms (all 0-ULP bit-identical to GemvMultiM<M, true, true> and
// Gemv1R<pl::Q6_KP, 1, true> in BOTH FMA and -DINK_NO_FMA builds, 0 B extra VRAM; acceptance target: 0 B spill on all
// arms and 0 B private memory on Arm::R4_STREAM_256, enforced per build by the fail-hard resource gate in
// tools/bench_out_q6_m28.cpp):
//   - Arm::R2_STREAM (0 B SLM, 0 barriers, grf_size<128>, SGW=8 = 128 threads/WG, R=2 rows/SG = 16 rows/WG):
//       Streams Q6_KP 4 elements/quad (q=0..7) directly from row bytes into 2*M independent s[2][M] accumulators
//       (no o[2][32], no xs[32], grf_size<128> 2x occupancy + FMA ILP; optimal at M=2..7).
//   - Arm::R2_SLM (M * 1,024 B <= 8 KiB SLM, grf_size<128>, SGW=8 = 128 threads/WG, R=2 rows/SG = 16 rows/WG):
//       Cooperatively stages each half-chunk (q=0..3, then q=4..7) of xlane finl across all 8 SGs in bank-conflict-free
//       AoSoA SLM (slm[m*256 + q*64 + comp*16 + lane]), cutting finl L1 reads 8x (7.41 GB -> 0.93 GB).
//   - Arm::R4_STREAM_256 (Win #52A: 0 B SLM, 0 barriers, grf_size<256>, SGW=8 = 128 threads/WG, R=4 rows/SG = 32 rows/WG):
//       Streams Q6_KP 4 elements/quad (q=0..7) across 4 rows/SG, halving L1D x bandwidth & x loads vs R2_STREAM
//       (7.41 GB -> 3.70 GB at M=8) while staying comfortably inside 256 GRFs (~148 GRFs peak at M=8; design target:
//       0 B private, 0 B spill, verified per build by the fail-hard resource gate).
//
// Host-only mode: define INK_OQ6_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are leaked by this header.

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef INK_OQ6_HOST_ONLY
#include "gemv2.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#endif

#if defined(__clang__)
#define INK_OQ6_UNROLL _Pragma("unroll")
#else
#define INK_OQ6_UNROLL
#endif

namespace ink::oq6 {

inline constexpr int SG_SIZE = 16;
inline constexpr int M_MIN = 2;
inline constexpr int M_MAX = 8;
inline constexpr int R_ROWS = 2;             // 2 rows per sub-group (R2_STREAM / R2_SLM -> 16 rows/WG)
inline constexpr int R4_ROWS = 4;            // 4 rows per sub-group (R4_STREAM_256 -> 32 rows/WG)
inline constexpr int R_ROWS_MAX = 4;         // max rows per sub-group across all arms
inline constexpr int SGW = 8;                // 8 sub-groups (128 work-items) per work-group
inline constexpr int COLS_MIN = 256;
inline constexpr int COLS_MAX = 16384;
inline constexpr int ROWS_MAX = 1 << 24;
inline constexpr int MAX_LD = 1 << 25;
inline constexpr size_t ALIGN_W = 16;
inline constexpr size_t ALIGN_X = 16;
inline constexpr size_t ALIGN_Y = 4;

enum class Arm : int {
    R2_STREAM = 0,     // 0 B SLM, 0 barriers, grf_size<128>, SGW=8, R=2 (16 rows/WG)
    R2_SLM = 1,        // M * 1,024 B (<= 8 KiB) bank-conflict-free SLM for xlane finl, grf_size<128>, SGW=8, R=2 (16 rows/WG)
    R4_STREAM_256 = 2, // 0 B SLM, 0 barriers, grf_size<256>, SGW=8, R=4 (32 rows/WG; 2x fewer L1D x reads vs R2)
};

constexpr int rows_per_sg(Arm arm) noexcept {
    return (arm == Arm::R4_STREAM_256) ? R4_ROWS : R_ROWS;
}

constexpr size_t q6kp_min_rb(int cols) noexcept {
    const size_t file_rb = static_cast<size_t>(cols / 256) * 210u;
    return ((file_rb + 15u) / 16u) * 16u;
}

constexpr size_t xlane_floats_exact(int cols) noexcept {
    return static_cast<size_t>((cols / 32 + 15) / 16) * 512u;
}

constexpr size_t slm_floats_for_m(int M) noexcept {
    return static_cast<size_t>(M) * 256u; // 4 quads x 16 lanes x 4 floats per vector (M=8 -> 2,048 floats = 8,192 B)
}

constexpr size_t slm_bytes_for_m(int M) noexcept {
    return slm_floats_for_m(M) * sizeof(float);
}

static_assert(slm_bytes_for_m(M_MAX) == 8192u, "oq6: R2_SLM max SLM budget must be exact 8 KiB");

// ---- shared scalar arithmetic helpers (identical to formats.hpp / planar.hpp / gemv.hpp) ------------------------

#ifdef INK_OQ6_HOST_ONLY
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
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0u) {
                f <<= 1;
                --e;
            }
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

// Exact 4-element Q6_KP quad decode (identical to pl::Q6_KP::decode32 for quad i = 4*h + q in 0..7):
//   q6 = ((wl >> lo_shift) & 0x0F0F0F0Fu) | (((wh >> hi_shift) & 0x03030303u) << 4)
//   w[b] = ds * ((float)qb[b] - 32.0f)
inline void decode_q6kp_quad(uint32_t wl, uint32_t wh, int lo_shift, int hi_shift, float ds,
                             float &w0, float &w1, float &w2, float &w3) noexcept {
    const uint32_t q6 = ((wl >> lo_shift) & 0x0F0F0F0Fu) | (((wh >> hi_shift) & 0x03030303u) << 4);
    w0 = mul_f32(ds, sub_f32(static_cast<float>(q6 & 0xFFu), 32.0f));
    w1 = mul_f32(ds, sub_f32(static_cast<float>((q6 >> 8) & 0xFFu), 32.0f));
    w2 = mul_f32(ds, sub_f32(static_cast<float>((q6 >> 16) & 0xFFu), 32.0f));
    w3 = mul_f32(ds, sub_f32(static_cast<float>((q6 >> 24) & 0xFFu), 32.0f));
}

// ---- host validation & immutable OutQ6Plan ----------------------------------------------------------------------

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0u && (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline bool add_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}
inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::oq6::OutQ6Plan: ") + msg);
}

} // namespace detail

struct Spec {
    const uint8_t *W = nullptr; // K_Q6_KP weights [rows][rb]
    size_t rb = 0;              // row stride in bytes (>= q6kp_min_rb(cols), multiple of 16)
    size_t w_bytes = 0;         // verified capacity of W in bytes
    const float *x = nullptr;   // xlane-ordered inputs [M][ldx]
    int ldx = 0;                // stride between vectors in floats (>= xlane_floats_exact(cols), multiple of 4)
    size_t x_floats = 0;        // verified capacity of x in floats
    float *y = nullptr;         // output logits [M][ldy]
    int ldy = 0;                // stride between output vectors in floats (>= rows)
    size_t y_floats = 0;        // verified capacity of y in floats
    int rows = 0;               // number of output rows (e.g. 201024, 100512, 50256, 49290)
    int cols = 0;               // embedding dim (multiple of 256, e.g. 2304)
    int M = 0;                  // number of vectors in [2, 8]
    Arm arm = Arm::R2_STREAM;   // execution arm
};

class OutQ6Plan {
  public:
    OutQ6Plan() = delete;
    OutQ6Plan(const OutQ6Plan &) = default;
    OutQ6Plan(OutQ6Plan &&) = default;
    OutQ6Plan &operator=(const OutQ6Plan &) = delete;
    OutQ6Plan &operator=(OutQ6Plan &&) = delete;

    static OutQ6Plan make(const Spec &s) {
        using namespace detail;
        require(s.arm == Arm::R2_STREAM || s.arm == Arm::R2_SLM || s.arm == Arm::R4_STREAM_256, "invalid arm");
        require(s.M >= M_MIN && s.M <= M_MAX, "M must be in [2, 8]");
        require(s.cols >= COLS_MIN && s.cols <= COLS_MAX && (s.cols % 256) == 0,
                "cols must be a multiple of 256 in [256, 16384]");
        require(s.rows >= 1 && s.rows <= ROWS_MAX, "rows must be in [1, 1<<24]");
        const size_t min_rb = q6kp_min_rb(s.cols);
        require(s.rb >= min_rb && (s.rb % ALIGN_W) == 0u, "rb must be >= q6kp_min_rb(cols) and 16-byte aligned");
        const size_t min_lx = xlane_floats_exact(s.cols);
        require(s.ldx > 0 && static_cast<size_t>(s.ldx) >= min_lx && (s.ldx % 4) == 0 && s.ldx <= MAX_LD,
                "ldx must be >= xlane_floats(cols), multiple of 4, and <= MAX_LD");
        require(s.ldy >= s.rows && s.ldy <= MAX_LD, "ldy must be in [rows, MAX_LD]");

        require(aligned_ok(s.W, ALIGN_W), "W null or not 16-byte aligned");
        require(aligned_ok(s.x, ALIGN_X), "x null or not 16-byte aligned");
        require(aligned_ok(s.y, ALIGN_Y), "y null or not 4-byte aligned");

        size_t w_need = 0;
        require(mul_ok(static_cast<size_t>(s.rows), s.rb, w_need), "W byte size overflow");
        require(s.w_bytes >= w_need && range_ok(s.W, s.w_bytes), "W capacity too small or address range overflow");

        size_t x_pref = 0, x_need = 0, x_bytes = 0;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldx), x_pref) &&
                    add_ok(x_pref, min_lx, x_need),
                "x element extent overflow");
        require(s.x_floats >= x_need && mul_ok(s.x_floats, sizeof(float), x_bytes) && range_ok(s.x, x_bytes),
                "x capacity too small or address range overflow");

        size_t y_pref = 0, y_need = 0, y_bytes = 0;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldy), y_pref) &&
                    add_ok(y_pref, static_cast<size_t>(s.rows), y_need),
                "y element extent overflow");
        require(s.y_floats >= y_need && mul_ok(s.y_floats, sizeof(float), y_bytes) && range_ok(s.y, y_bytes),
                "y capacity too small or address range overflow");

        require(!overlap(s.y, y_bytes, s.W, s.w_bytes), "y overlaps W");
        require(!overlap(s.y, y_bytes, s.x, x_bytes), "y overlaps x");

        const size_t r_sg = static_cast<size_t>(rows_per_sg(s.arm));
        const size_t nsg = (static_cast<size_t>(s.rows) + r_sg - 1u) / r_sg;
        const size_t nwg = (nsg + static_cast<size_t>(SGW) - 1u) / static_cast<size_t>(SGW);
        size_t gsize = 0;
        require(mul_ok(nwg, static_cast<size_t>(SGW * SG_SIZE), gsize) && gsize <= static_cast<size_t>(INT_MAX),
                "grid size overflows int");

        return OutQ6Plan(s, nwg);
    }

    const Spec &spec() const noexcept { return s_; }
    Arm arm() const noexcept { return s_.arm; }
    size_t nwg() const noexcept { return nwg_; }
    bool valid() const noexcept { return valid_; }

  private:
    Spec s_{};
    size_t nwg_ = 0;
    bool valid_ = false;
    OutQ6Plan(const Spec &s, size_t nwg) noexcept : s_(s), nwg_(nwg), valid_(true) {}
};
static_assert(!std::is_default_constructible_v<OutQ6Plan> && !std::is_copy_assignable_v<OutQ6Plan> &&
                  !std::is_move_assignable_v<OutQ6Plan>,
              "OutQ6Plan must be immutable");

// ---- pure-host reference mirror (exact 16-lane XOR butterfly & Q6_KP streaming decode) --------------------------

inline float host_sg_sum16(const std::array<float, SG_SIZE> &lane_vals) noexcept {
    std::array<float, SG_SIZE> v = lane_vals;
    for (int off = SG_SIZE / 2; off > 0; off >>= 1) {
        std::array<float, SG_SIZE> nxt{};
        for (int l = 0; l < SG_SIZE; ++l) {
            nxt[static_cast<size_t>(l)] = add_f32(v[static_cast<size_t>(l)], v[static_cast<size_t>(l ^ off)]);
        }
        v = nxt;
    }
    return v[0];
}

// Host mirror of OutQ6KM<M> (verifies Arm::R2_STREAM, Arm::R2_SLM, and Arm::R4_STREAM_256 byte-exact math & indexing on CPU).
inline void eval_host(const OutQ6Plan &p) {
    detail::require(p.valid(), "eval_host: invalid plan");
    const Spec &s = p.spec();
    const int r_sg = rows_per_sg(s.arm);
    const int nc = s.cols / 32;
    const int nturns = (nc + SG_SIZE - 1) / SG_SIZE;
    const size_t nwg = p.nwg();

    for (size_t wg = 0; wg < nwg; ++wg) {
        std::array<std::array<std::array<std::array<float, SG_SIZE>, M_MAX>, R_ROWS_MAX>, SGW> acc{};
        std::array<float, slm_floats_for_m(M_MAX)> slm{};
        for (int j = 0; j < nturns; ++j) {
            std::array<std::array<std::array<std::array<float, SG_SIZE>, M_MAX>, R_ROWS_MAX>, SGW> cs{};
            for (int h = 0; h < 2; ++h) {
                if (s.arm == Arm::R2_SLM) {
                    const size_t x_half = static_cast<size_t>(j * 2 + h) * 256u;
                    const int total_q = s.M * 64;
                    for (int idx = 0; idx < total_q; ++idx) {
                        const int m = idx >> 6;
                        const int ql_i = idx & 63;
                        const int q = ql_i >> 4;
                        const int ln = ql_i & 15;
                        const size_t sb_slm =
                            static_cast<size_t>(m) * 256u + static_cast<size_t>(q) * 64u + static_cast<size_t>(ln);
                        if (j * SG_SIZE + ln < nc) {
                            const float *xp = s.x + static_cast<size_t>(m) * static_cast<size_t>(s.ldx) +
                                              x_half + static_cast<size_t>(ql_i) * 4u;
                            slm[sb_slm + 0u] = xp[0];
                            slm[sb_slm + 16u] = xp[1];
                            slm[sb_slm + 32u] = xp[2];
                            slm[sb_slm + 48u] = xp[3];
                        } else {
                            slm[sb_slm + 0u] = 0.0f;
                            slm[sb_slm + 16u] = 0.0f;
                            slm[sb_slm + 32u] = 0.0f;
                            slm[sb_slm + 48u] = 0.0f;
                        }
                    }
                }
                for (int sgi = 0; sgi < SGW; ++sgi) {
                    const int r0 = (static_cast<int>(wg) * SGW + sgi) * r_sg;
                    if (r0 >= s.rows) continue;
                    for (int k = 0; k < r_sg; ++k) {
                        const int r = r0 + k;
                        if (r >= s.rows) continue;
                        const uint8_t *row = s.W + static_cast<size_t>(r) * s.rb;
                        for (int ln = 0; ln < SG_SIZE; ++ln) {
                            const int c = j * SG_SIZE + ln;
                            if (c >= nc) continue;
                            const int sb = c >> 3, ib = c & 7, n = ib >> 2, w = ib & 3;
                            const int lo_shift = (w >> 1) * 4, hi_shift = 2 * w;
                            const float d = h2f_ptr(row + s.cols / 2 + s.cols / 4 + s.cols / 16 + 2 * sb);
                            const int8_t *sc =
                                reinterpret_cast<const int8_t *>(row + s.cols / 2 + s.cols / 4) + 16 * sb + 8 * n + 2 * w;
                            const float ds = mul_f32(d, static_cast<float>(sc[h]));
                            const uint8_t *ql = row + 128 * sb + 64 * n + 32 * (w & 1) + 16 * h;
                            const uint8_t *qh = row + s.cols / 2 + 64 * sb + 32 * n + 16 * h;
                            for (int q = 0; q < 4; ++q) {
                                uint32_t wl = 0, wh = 0;
                                std::memcpy(&wl, ql + 4 * q, 4);
                                std::memcpy(&wh, qh + 4 * q, 4);
                                float w0, w1, w2, w3;
                                decode_q6kp_quad(wl, wh, lo_shift, hi_shift, ds, w0, w1, w2, w3);
                                for (int m = 0; m < s.M; ++m) {
                                    float x0, x1, x2, x3;
                                    if (s.arm == Arm::R2_SLM) {
                                        const size_t sb_slm = static_cast<size_t>(m) * 256u +
                                                              static_cast<size_t>(q) * 64u + static_cast<size_t>(ln);
                                        x0 = slm[sb_slm + 0u];
                                        x1 = slm[sb_slm + 16u];
                                        x2 = slm[sb_slm + 32u];
                                        x3 = slm[sb_slm + 48u];
                                    } else {
                                        const float *xp = s.x + static_cast<size_t>(m) * static_cast<size_t>(s.ldx) +
                                                          static_cast<size_t>(j * 8 + h * 4 + q) * 64u +
                                                          static_cast<size_t>(ln) * 4u;
                                        x0 = xp[0];
                                        x1 = xp[1];
                                        x2 = xp[2];
                                        x3 = xp[3];
                                    }
                                    float sv = cs[static_cast<size_t>(sgi)][static_cast<size_t>(k)][static_cast<size_t>(m)]
                                                 [static_cast<size_t>(ln)];
                                    sv = mac_f32(sv, w0, x0);
                                    sv = mac_f32(sv, w1, x1);
                                    sv = mac_f32(sv, w2, x2);
                                    sv = mac_f32(sv, w3, x3);
                                    cs[static_cast<size_t>(sgi)][static_cast<size_t>(k)][static_cast<size_t>(m)]
                                      [static_cast<size_t>(ln)] = sv;
                                }
                            }
                        }
                    }
                }
            }
            for (int sgi = 0; sgi < SGW; ++sgi) {
                const int r0 = (static_cast<int>(wg) * SGW + sgi) * r_sg;
                if (r0 >= s.rows) continue;
                for (int k = 0; k < r_sg; ++k) {
                    if (r0 + k >= s.rows) continue;
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        if (j * SG_SIZE + ln >= nc) continue;
                        for (int m = 0; m < s.M; ++m) {
                            auto &a = acc[static_cast<size_t>(sgi)][static_cast<size_t>(k)][static_cast<size_t>(m)]
                                         [static_cast<size_t>(ln)];
                            a = add_f32(a, cs[static_cast<size_t>(sgi)][static_cast<size_t>(k)][static_cast<size_t>(m)]
                                             [static_cast<size_t>(ln)]);
                        }
                    }
                }
            }
        }
        for (int sgi = 0; sgi < SGW; ++sgi) {
            const int r0 = (static_cast<int>(wg) * SGW + sgi) * r_sg;
            if (r0 >= s.rows) continue;
            for (int k = 0; k < r_sg; ++k) {
                const int r = r0 + k;
                if (r >= s.rows) continue;
                for (int m = 0; m < s.M; ++m) {
                    s.y[static_cast<size_t>(m) * static_cast<size_t>(s.ldy) + static_cast<size_t>(r)] =
                        host_sg_sum16(acc[static_cast<size_t>(sgi)][static_cast<size_t>(k)][static_cast<size_t>(m)]);
                }
            }
        }
    }
}

// ---- SYCL device kernels & launchers (omitted in pure-host builds) ----------------------------------------------

#ifndef INK_OQ6_HOST_ONLY

static inline sycl::vec<uint32_t, 4> load_u4_bytes(const uint8_t *p) noexcept {
    uint32_t tmp[4];
    std::memcpy(tmp, p, sizeof(tmp));
    return sycl::vec<uint32_t, 4>(tmp[0], tmp[1], tmp[2], tmp[3]);
}

static inline sycl::vec<float, 4> load_f4_global(const float *p) noexcept {
    sycl::vec<float, 4> v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                       sycl::access::decorated::no>(p));
    return v;
}

// Arm 0: R2_STREAM — 0 B SLM, 0 barriers, grf_size<128>, SGW=8 (128 work-items/WG), R=2 rows/SG.
// Streams Q6_KP 4 elements/quad (q=0..7) directly into 2*M independent s[2][M] chains (0 B spill target, verified per build).
template <int M>
struct OutQ6StreamK {
    const uint8_t *W;
    size_t rb;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int rows;
    int cols;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int r0 = (static_cast<int>(it.get_group(0)) * SGW + sgi) * R_ROWS;
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t *Wp = ink::gptr(W);
        const float *xp0 = ink::gptr(x);
        float *yp = ink::gptr(y);

        const uint8_t *row0 = Wp + static_cast<size_t>(r0) * rb;
        const uint8_t *row1 = Wp + static_cast<size_t>(sycl::min(r0 + 1, rows - 1)) * rb;

        float acc0[M];
        float acc1[M];
        INK_OQ6_UNROLL
        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        const int nc = cols / 32;
        const int half_cols = cols / 2;
        const int sc_base = cols / 2 + cols / 4;
        const int d_base = cols / 2 + cols / 4 + cols / 16;

        for (int c = lane, j = 0; c < nc; c += SG_SIZE, ++j) {
            const int sb = c >> 3;
            const int ib = c & 7;
            const int n = ib >> 2;
            const int w = ib & 3;
            const int lo_shift = (w >> 1) * 4;
            const int hi_shift = 2 * w;

            const size_t ql_c = static_cast<size_t>(128 * sb + 64 * n + 32 * (w & 1));
            const size_t qh_c = static_cast<size_t>(half_cols + 64 * sb + 32 * n);
            const size_t sc_c = static_cast<size_t>(sc_base + 16 * sb + 8 * n + 2 * w);
            const size_t d_c = static_cast<size_t>(d_base + 2 * sb);

            const float d0 = ink::fmt::h2f(row0 + d_c);
            const float d1 = ink::fmt::h2f(row1 + d_c);
            const int8_t *sc0 = reinterpret_cast<const int8_t *>(row0 + sc_c);
            const int8_t *sc1 = reinterpret_cast<const int8_t *>(row1 + sc_c);
            const float ds0[2] = {d0 * static_cast<float>(sc0[0]), d0 * static_cast<float>(sc0[1])};
            const float ds1[2] = {d1 * static_cast<float>(sc1[0]), d1 * static_cast<float>(sc1[1])};

            float s0[M];
            float s1[M];
            INK_OQ6_UNROLL
            for (int m = 0; m < M; ++m) {
                s0[m] = 0.0f;
                s1[m] = 0.0f;
            }

            INK_OQ6_UNROLL
            for (int h = 0; h < 2; ++h) {
                using U4 = sycl::vec<uint32_t, 4>;
                const U4 ql0 = load_u4_bytes(row0 + ql_c + static_cast<size_t>(16 * h));
                const U4 qh0 = load_u4_bytes(row0 + qh_c + static_cast<size_t>(16 * h));
                const U4 ql1 = load_u4_bytes(row1 + ql_c + static_cast<size_t>(16 * h));
                const U4 qh1 = load_u4_bytes(row1 + qh_c + static_cast<size_t>(16 * h));

                INK_OQ6_UNROLL
                for (int q = 0; q < 4; ++q) {
                    float a0, a1, a2, a3, b0, b1, b2, b3;
                    decode_q6kp_quad(ql0[q], qh0[q], lo_shift, hi_shift, ds0[h], a0, a1, a2, a3);
                    decode_q6kp_quad(ql1[q], qh1[q], lo_shift, hi_shift, ds1[h], b0, b1, b2, b3);
                    const size_t x_off = static_cast<size_t>(j * 8 + h * 4 + q) * 64u + static_cast<size_t>(lane) * 4u;
                    INK_OQ6_UNROLL
                    for (int m = 0; m < M; ++m) {
                        const sycl::vec<float, 4> xv =
                            load_f4_global(xp0 + static_cast<size_t>(m) * static_cast<size_t>(ldx) + x_off);
                        s0[m] = mac_f32(s0[m], a0, xv[0]);
                        s1[m] = mac_f32(s1[m], b0, xv[0]);
                        s0[m] = mac_f32(s0[m], a1, xv[1]);
                        s1[m] = mac_f32(s1[m], b1, xv[1]);
                        s0[m] = mac_f32(s0[m], a2, xv[2]);
                        s1[m] = mac_f32(s1[m], b2, xv[2]);
                        s0[m] = mac_f32(s0[m], a3, xv[3]);
                        s1[m] = mac_f32(s1[m], b3, xv[3]);
                    }
                }
            }
            INK_OQ6_UNROLL
            for (int m = 0; m < M; ++m) {
                acc0[m] += s0[m];
                acc1[m] += s1[m];
            }
        }

        INK_OQ6_UNROLL
        for (int m = 0; m < M; ++m) {
            const float v0 = ink::sg_sum(sg, acc0[m]);
            const float v1 = ink::sg_sum(sg, acc1[m]);
            if (lane == 0) {
                yp[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r0)] = v0;
                if (r0 + 1 < rows) {
                    yp[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r0 + 1)] = v1;
                }
            }
        }
    }
};

// Arm 1: R2_SLM — M * 1,024 B (<= 8 KiB) bank-conflict-free AoSoA SLM for xlane finl, grf_size<128>, SGW=8, R=2.
// All 128 threads in the WG cooperatively stage each half-chunk of finl (8x fewer L1 reads), then 100% WG-uniform barriers.
template <int M>
struct OutQ6SlmK {
    const uint8_t *W;
    size_t rb;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int rows;
    int cols;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int lid = sgi * SG_SIZE + lane;
        const int r0 = (static_cast<int>(it.get_group(0)) * SGW + sgi) * R_ROWS;
        const uint8_t *Wp = ink::gptr(W);
        const float *xp0 = ink::gptr(x);
        float *yp = ink::gptr(y);

        // Clamp row pointers so partial tail WGs keep all 8 SGs alive for 100% WG-uniform barriers.
        const uint8_t *row0 = Wp + static_cast<size_t>(sycl::min(r0, rows - 1)) * rb;
        const uint8_t *row1 = Wp + static_cast<size_t>(sycl::min(r0 + 1, rows - 1)) * rb;

        float acc0[M];
        float acc1[M];
        INK_OQ6_UNROLL
        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        const int nc = cols / 32;
        const int nturns = (nc + SG_SIZE - 1) / SG_SIZE;
        const int half_cols = cols / 2;
        const int sc_base = cols / 2 + cols / 4;
        const int d_base = cols / 2 + cols / 4 + cols / 16;

        for (int j = 0; j < nturns; ++j) {
            const int c = j * SG_SIZE + lane;
            const bool active = (c < nc) && (r0 < rows);
            const int c_safe = sycl::min(c, nc - 1);
            const int sb = c_safe >> 3;
            const int ib = c_safe & 7;
            const int n = ib >> 2;
            const int w = ib & 3;
            const int lo_shift = (w >> 1) * 4;
            const int hi_shift = 2 * w;
            const size_t ql_c = static_cast<size_t>(128 * sb + 64 * n + 32 * (w & 1));
            const size_t qh_c = static_cast<size_t>(half_cols + 64 * sb + 32 * n);
            const size_t sc_c = static_cast<size_t>(sc_base + 16 * sb + 8 * n + 2 * w);
            const size_t d_c = static_cast<size_t>(d_base + 2 * sb);

            float d0 = 0.0f, d1 = 0.0f;
            float ds0[2] = {0.0f, 0.0f}, ds1[2] = {0.0f, 0.0f};
            if (active) {
                d0 = ink::fmt::h2f(row0 + d_c);
                d1 = ink::fmt::h2f(row1 + d_c);
                const int8_t *sc0 = reinterpret_cast<const int8_t *>(row0 + sc_c);
                const int8_t *sc1 = reinterpret_cast<const int8_t *>(row1 + sc_c);
                ds0[0] = d0 * static_cast<float>(sc0[0]);
                ds0[1] = d0 * static_cast<float>(sc0[1]);
                ds1[0] = d1 * static_cast<float>(sc1[0]);
                ds1[1] = d1 * static_cast<float>(sc1[1]);
            }

            float s0[M];
            float s1[M];
            INK_OQ6_UNROLL
            for (int m = 0; m < M; ++m) {
                s0[m] = 0.0f;
                s1[m] = 0.0f;
            }

            INK_OQ6_UNROLL
            for (int h = 0; h < 2; ++h) {
                // Cooperative load of half-chunk (M * 64 float4s = M * 1,024 B) into 0-bank-conflict AoSoA SLM.
                // Guard unwritten finl padding on final turn (j * SG_SIZE + ln >= nc); barriers stay strictly unconditional.
                if (j > 0 || h > 0) it.barrier(sycl::access::fence_space::local_space);
                const size_t x_half = static_cast<size_t>(j * 2 + h) * 256u;
                for (int idx = lid; idx < M * 64; idx += SGW * SG_SIZE) {
                    const int m = idx >> 6;
                    const int ql_i = idx & 63;
                    const int q = ql_i >> 4;
                    const int ln = ql_i & 15;
                    const size_t sb_slm =
                        static_cast<size_t>(m) * 256u + static_cast<size_t>(q) * 64u + static_cast<size_t>(ln);
                    if (j * SG_SIZE + ln < nc) {
                        const sycl::vec<float, 4> xv = load_f4_global(
                            xp0 + static_cast<size_t>(m) * static_cast<size_t>(ldx) + x_half + static_cast<size_t>(ql_i) * 4u);
                        slm[sb_slm + 0u] = xv[0];
                        slm[sb_slm + 16u] = xv[1];
                        slm[sb_slm + 32u] = xv[2];
                        slm[sb_slm + 48u] = xv[3];
                    } else {
                        slm[sb_slm + 0u] = 0.0f;
                        slm[sb_slm + 16u] = 0.0f;
                        slm[sb_slm + 32u] = 0.0f;
                        slm[sb_slm + 48u] = 0.0f;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (active) {
                    using U4 = sycl::vec<uint32_t, 4>;
                    const U4 ql0 = load_u4_bytes(row0 + ql_c + static_cast<size_t>(16 * h));
                    const U4 qh0 = load_u4_bytes(row0 + qh_c + static_cast<size_t>(16 * h));
                    const U4 ql1 = load_u4_bytes(row1 + ql_c + static_cast<size_t>(16 * h));
                    const U4 qh1 = load_u4_bytes(row1 + qh_c + static_cast<size_t>(16 * h));

                    INK_OQ6_UNROLL
                    for (int q = 0; q < 4; ++q) {
                        float a0, a1, a2, a3, b0, b1, b2, b3;
                        decode_q6kp_quad(ql0[q], qh0[q], lo_shift, hi_shift, ds0[h], a0, a1, a2, a3);
                        decode_q6kp_quad(ql1[q], qh1[q], lo_shift, hi_shift, ds1[h], b0, b1, b2, b3);
                        const size_t q_slm = static_cast<size_t>(q) * 64u + static_cast<size_t>(lane);
                        INK_OQ6_UNROLL
                        for (int m = 0; m < M; ++m) {
                            const size_t sb_slm = static_cast<size_t>(m) * 256u + q_slm;
                            const float x0 = slm[sb_slm + 0u];
                            const float x1 = slm[sb_slm + 16u];
                            const float x2 = slm[sb_slm + 32u];
                            const float x3 = slm[sb_slm + 48u];
                            s0[m] = mac_f32(s0[m], a0, x0);
                            s1[m] = mac_f32(s1[m], b0, x0);
                            s0[m] = mac_f32(s0[m], a1, x1);
                            s1[m] = mac_f32(s1[m], b1, x1);
                            s0[m] = mac_f32(s0[m], a2, x2);
                            s1[m] = mac_f32(s1[m], b2, x2);
                            s0[m] = mac_f32(s0[m], a3, x3);
                            s1[m] = mac_f32(s1[m], b3, x3);
                        }
                    }
                }
            }
            if (active) {
                INK_OQ6_UNROLL
                for (int m = 0; m < M; ++m) {
                    acc0[m] += s0[m];
                    acc1[m] += s1[m];
                }
            }
        }

        if (r0 < rows) {
            INK_OQ6_UNROLL
            for (int m = 0; m < M; ++m) {
                const float v0 = ink::sg_sum(sg, acc0[m]);
                const float v1 = ink::sg_sum(sg, acc1[m]);
                if (lane == 0) {
                    yp[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r0)] = v0;
                    if (r0 + 1 < rows) {
                        yp[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r0 + 1)] = v1;
                    }
                }
            }
        }
    }
};

// Arm 2: R4_STREAM_256 (Win #52A) — 0 B SLM, 0 barriers, grf_size<256>, SGW=8 (128 work-items/WG), R=4 rows/SG (32 rows/WG).
// Streams Q6_KP 4 elements/quad (q=0..7) across 4 rows/SG, halving L1D x bandwidth & x loads vs R2_STREAM
// (acceptance criterion: 0 B private and 0 B spill across M=2..8, verified per build by the resource gate).
template <int M>
struct OutQ6StreamR4K {
    const uint8_t *W;
    size_t rb;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int rows;
    int cols;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int r0 = (static_cast<int>(it.get_group(0)) * SGW + sgi) * R4_ROWS;
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t *Wp = ink::gptr(W);
        const float *xp0 = ink::gptr(x);
        float *yp = ink::gptr(y);

        const uint8_t *row0 = Wp + static_cast<size_t>(r0) * rb;
        const uint8_t *row1 = Wp + static_cast<size_t>(sycl::min(r0 + 1, rows - 1)) * rb;
        const uint8_t *row2 = Wp + static_cast<size_t>(sycl::min(r0 + 2, rows - 1)) * rb;
        const uint8_t *row3 = Wp + static_cast<size_t>(sycl::min(r0 + 3, rows - 1)) * rb;

        float acc0[M];
        float acc1[M];
        float acc2[M];
        float acc3[M];
        INK_OQ6_UNROLL
        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
            acc2[m] = 0.0f;
            acc3[m] = 0.0f;
        }

        const int nc = cols / 32;
        const int half_cols = cols / 2;
        const int sc_base = cols / 2 + cols / 4;
        const int d_base = cols / 2 + cols / 4 + cols / 16;

        for (int c = lane, j = 0; c < nc; c += SG_SIZE, ++j) {
            const int sb = c >> 3;
            const int ib = c & 7;
            const int n = ib >> 2;
            const int w = ib & 3;
            const int lo_shift = (w >> 1) * 4;
            const int hi_shift = 2 * w;

            const size_t ql_c = static_cast<size_t>(128 * sb + 64 * n + 32 * (w & 1));
            const size_t qh_c = static_cast<size_t>(half_cols + 64 * sb + 32 * n);
            const size_t sc_c = static_cast<size_t>(sc_base + 16 * sb + 8 * n + 2 * w);
            const size_t d_c = static_cast<size_t>(d_base + 2 * sb);

            const float d0 = ink::fmt::h2f(row0 + d_c);
            const float d1 = ink::fmt::h2f(row1 + d_c);
            const float d2 = ink::fmt::h2f(row2 + d_c);
            const float d3 = ink::fmt::h2f(row3 + d_c);
            const int8_t *sc0 = reinterpret_cast<const int8_t *>(row0 + sc_c);
            const int8_t *sc1 = reinterpret_cast<const int8_t *>(row1 + sc_c);
            const int8_t *sc2 = reinterpret_cast<const int8_t *>(row2 + sc_c);
            const int8_t *sc3 = reinterpret_cast<const int8_t *>(row3 + sc_c);
            const float ds0[2] = {d0 * static_cast<float>(sc0[0]), d0 * static_cast<float>(sc0[1])};
            const float ds1[2] = {d1 * static_cast<float>(sc1[0]), d1 * static_cast<float>(sc1[1])};
            const float ds2[2] = {d2 * static_cast<float>(sc2[0]), d2 * static_cast<float>(sc2[1])};
            const float ds3[2] = {d3 * static_cast<float>(sc3[0]), d3 * static_cast<float>(sc3[1])};

            float s0[M];
            float s1[M];
            float s2[M];
            float s3[M];
            INK_OQ6_UNROLL
            for (int m = 0; m < M; ++m) {
                s0[m] = 0.0f;
                s1[m] = 0.0f;
                s2[m] = 0.0f;
                s3[m] = 0.0f;
            }

            INK_OQ6_UNROLL
            for (int h = 0; h < 2; ++h) {
                using U4 = sycl::vec<uint32_t, 4>;
                const size_t hoff = static_cast<size_t>(16 * h);
                const U4 ql0 = load_u4_bytes(row0 + ql_c + hoff);
                const U4 qh0 = load_u4_bytes(row0 + qh_c + hoff);
                const U4 ql1 = load_u4_bytes(row1 + ql_c + hoff);
                const U4 qh1 = load_u4_bytes(row1 + qh_c + hoff);
                const U4 ql2 = load_u4_bytes(row2 + ql_c + hoff);
                const U4 qh2 = load_u4_bytes(row2 + qh_c + hoff);
                const U4 ql3 = load_u4_bytes(row3 + ql_c + hoff);
                const U4 qh3 = load_u4_bytes(row3 + qh_c + hoff);

                INK_OQ6_UNROLL
                for (int q = 0; q < 4; ++q) {
                    float a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, e0, e1, e2, e3;
                    decode_q6kp_quad(ql0[q], qh0[q], lo_shift, hi_shift, ds0[h], a0, a1, a2, a3);
                    decode_q6kp_quad(ql1[q], qh1[q], lo_shift, hi_shift, ds1[h], b0, b1, b2, b3);
                    decode_q6kp_quad(ql2[q], qh2[q], lo_shift, hi_shift, ds2[h], c0, c1, c2, c3);
                    decode_q6kp_quad(ql3[q], qh3[q], lo_shift, hi_shift, ds3[h], e0, e1, e2, e3);
                    const size_t x_off = static_cast<size_t>(j * 8 + h * 4 + q) * 64u + static_cast<size_t>(lane) * 4u;
                    INK_OQ6_UNROLL
                    for (int m = 0; m < M; ++m) {
                        const sycl::vec<float, 4> xv = load_f4_global(
                            xp0 + static_cast<size_t>(m) * static_cast<size_t>(ldx) + x_off);
                        s0[m] = mac_f32(s0[m], a0, xv[0]);
                        s1[m] = mac_f32(s1[m], b0, xv[0]);
                        s2[m] = mac_f32(s2[m], c0, xv[0]);
                        s3[m] = mac_f32(s3[m], e0, xv[0]);
                        s0[m] = mac_f32(s0[m], a1, xv[1]);
                        s1[m] = mac_f32(s1[m], b1, xv[1]);
                        s2[m] = mac_f32(s2[m], c1, xv[1]);
                        s3[m] = mac_f32(s3[m], e1, xv[1]);
                        s0[m] = mac_f32(s0[m], a2, xv[2]);
                        s1[m] = mac_f32(s1[m], b2, xv[2]);
                        s2[m] = mac_f32(s2[m], c2, xv[2]);
                        s3[m] = mac_f32(s3[m], e2, xv[2]);
                        s0[m] = mac_f32(s0[m], a3, xv[3]);
                        s1[m] = mac_f32(s1[m], b3, xv[3]);
                        s2[m] = mac_f32(s2[m], c3, xv[3]);
                        s3[m] = mac_f32(s3[m], e3, xv[3]);
                    }
                }
            }
            INK_OQ6_UNROLL
            for (int m = 0; m < M; ++m) {
                acc0[m] += s0[m];
                acc1[m] += s1[m];
                acc2[m] += s2[m];
                acc3[m] += s3[m];
            }
        }

        INK_OQ6_UNROLL
        for (int m = 0; m < M; ++m) {
            const float v0 = ink::sg_sum(sg, acc0[m]);
            const float v1 = ink::sg_sum(sg, acc1[m]);
            const float v2 = ink::sg_sum(sg, acc2[m]);
            const float v3 = ink::sg_sum(sg, acc3[m]);
            if (lane == 0) {
                const size_t base = static_cast<size_t>(m) * static_cast<size_t>(ldy);
                yp[base + static_cast<size_t>(r0)] = v0;
                if (r0 + 1 < rows) yp[base + static_cast<size_t>(r0 + 1)] = v1;
                if (r0 + 2 < rows) yp[base + static_cast<size_t>(r0 + 2)] = v2;
                if (r0 + 3 < rows) yp[base + static_cast<size_t>(r0 + 3)] = v3;
            }
        }
    }
};

template <Arm A, int M_LO = M_MIN, int M_HI = M_MAX>
inline sycl::event launch_arm(sycl::queue &q, const OutQ6Plan &p) {
    static_assert(M_LO >= M_MIN && M_HI <= M_MAX && M_LO <= M_HI, "oq6::launch_arm: invalid [M_LO, M_HI]");
    detail::require(p.valid(), "launch_arm: invalid plan");
    detail::require(p.arm() == A, "launch_arm: plan arm mismatch");
    const Spec &s = p.spec();
    const sycl::nd_range<1> nr(sycl::range<1>(p.nwg() * static_cast<size_t>(SGW * SG_SIZE)),
                               sycl::range<1>(static_cast<size_t>(SGW * SG_SIZE)));
    auto go = [&]<int MM>() -> sycl::event {
        if constexpr (M_LO <= MM && MM <= M_HI) {
            if constexpr (A == Arm::R2_STREAM) {
                return q.parallel_for(nr, OutQ6StreamK<MM>{s.W, s.rb, s.x, s.ldx, s.y, s.ldy, s.rows, s.cols});
            } else if constexpr (A == Arm::R4_STREAM_256) {
                return q.parallel_for(nr, OutQ6StreamR4K<MM>{s.W, s.rb, s.x, s.ldx, s.y, s.ldy, s.rows, s.cols});
            } else {
                return q.submit([&](sycl::handler &h) {
                    sycl::local_accessor<float, 1> slm(slm_floats_for_m(MM), h);
                    h.parallel_for(nr, OutQ6SlmK<MM>{s.W, s.rb, s.x, s.ldx, s.y, s.ldy, s.rows, s.cols, slm});
                });
            }
        } else {
            throw std::invalid_argument("ink::oq6::launch_arm: M outside [M_LO, M_HI]");
        }
    };
    switch (s.M) {
    case 2: return go.template operator()<2>();
    case 3: return go.template operator()<3>();
    case 4: return go.template operator()<4>();
    case 5: return go.template operator()<5>();
    case 6: return go.template operator()<6>();
    case 7: return go.template operator()<7>();
    case 8: return go.template operator()<8>();
    default: throw std::invalid_argument("ink::oq6::launch_arm: M must be in [2, 8]");
    }
}

template <int M_LO = M_MIN, int M_HI = M_MAX, int ARM_MASK = 7>
inline sycl::event launch(sycl::queue &q, const OutQ6Plan &p) {
    static_assert(M_LO >= M_MIN && M_HI <= M_MAX && M_LO <= M_HI, "oq6::launch: invalid [M_LO, M_HI]");
    static_assert((ARM_MASK & ~7) == 0 && ARM_MASK != 0, "oq6::launch: ARM_MASK must be a non-zero subset of 1|2|4");
    detail::require(p.valid(), "launch: invalid plan");
    if (p.arm() == Arm::R2_STREAM) {
        if constexpr ((ARM_MASK & 1) != 0) return launch_arm<Arm::R2_STREAM, M_LO, M_HI>(q, p);
        else throw std::invalid_argument("ink::oq6::launch: R2_STREAM disabled by ARM_MASK");
    } else if (p.arm() == Arm::R2_SLM) {
        if constexpr ((ARM_MASK & 2) != 0) return launch_arm<Arm::R2_SLM, M_LO, M_HI>(q, p);
        else throw std::invalid_argument("ink::oq6::launch: R2_SLM disabled by ARM_MASK");
    } else if (p.arm() == Arm::R4_STREAM_256) {
        if constexpr ((ARM_MASK & 4) != 0) return launch_arm<Arm::R4_STREAM_256, M_LO, M_HI>(q, p);
        else throw std::invalid_argument("ink::oq6::launch: R4_STREAM_256 disabled by ARM_MASK");
    }
    throw std::invalid_argument("ink::oq6::launch: invalid arm");
}

#endif // INK_OQ6_HOST_ONLY

} // namespace ink::oq6

#ifdef INK_OQ6_UNROLL
#undef INK_OQ6_UNROLL
#endif
