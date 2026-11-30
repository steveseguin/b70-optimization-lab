#pragma once
// xmx_small3_scale4.hpp: Round 18 Rank #2 Tier-1 study — aligned 32-bit 4-scale-per-word fetch (SCALE4)
// ported from XFullWideV3 (src/xmx_moe_wide_v3.hpp) into narrow segmented XSmall3P (src/xmx_small3_ppair.hpp).
// Production src/engine.hpp and src/xmx_small3_ppair.hpp are untouched.
//
// Design:
//   - Keeps PF = 1 (one 64-bit code word of lookahead per stream — NOT PF = 4 code prefetch, which is closed
//     in DO-NOT-REPEAT.md due to lengthened code live ranges / register pressure).
//   - Widens ONLY the scale fetch: loads one aligned 32-bit packed 4-scale word per stream per 4 K steps
//     (pass of TP = 4 steps in xm::repack_tiles' SOA tile layout: 4 bytes at pb + 512 + 4 * ln).
//   - Selects scale byte (s >> (8 * (k & 3))) & 0xFFu in incumbent order and advances to the next 4-scale word
//     on ((b & 3) == 3 && b + 1 < ns), after decoding the current step's B operands so the next scale4 load
//     hides behind the 6 DPAS instructions and NEVER reads past the end of the segment (including down's 8-step
//     tail segment 4 on K = 1152, steps 64..71).
//   - Preserves parallel K segments (SEG = 16; gate|up 9 x 16 = 144 steps; down 4 x 16 + 8 = 72 steps),
//     SR = 4 sub-groups/WG, abr3 hybrid A-load (ABR_DEF = 0x3: per-row block reads for M = 1, 2;
//     joint_matrix_load for M = 4, 8), 1/2/4/8 SG16 BF16 DPAS builtin dispatch, exact c1 and c23 accumulators
//     and segment fold (c1 + c23), exact S layout and stores, 0 SLM, 0 barriers, 0 global scratch, grf_size<128>.
//   - Exactness in BOTH FMA and -DINK_NO_FMA builds: every (step, lane) receives the identical 64-bit code word
//     and uint8_t scale byte as xm::fetch16t / s3p::XSmall3P, decoded by nvd::DecPP (no mac() involved).
//
// Host-only mode: define INK_S3S4_HOST_ONLY before including this header to exclude SYCL and run the exact
// same index helpers, Plan::make validation, and seg_body / run_sg schedule on the host under ASan/UBSan.
// Zero macros are leaked by this header.

#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(INK_S3S4_HOST_ONLY) && !defined(INK_NVFP4_DEC_HOST_ONLY)
#define INK_NVFP4_DEC_HOST_ONLY 1
#define INK_S3S4_OWNED_NVD_HOST_ONLY 1
#endif
#include "xmx_nvfp4_dec.hpp"
#ifdef INK_S3S4_OWNED_NVD_HOST_ONLY
#undef INK_NVFP4_DEC_HOST_ONLY
#undef INK_S3S4_OWNED_NVD_HOST_ONLY
#endif

namespace ink::s3s4 {

static_assert(std::endian::native == std::endian::little,
              "ink::s3s4 requires little-endian byte order for 32-bit packed 4-scale reads");

inline constexpr int SEG = 16;         // steps of 16 inputs per parallel K segment (xm::SEG)
inline constexpr int TB = 144;         // bytes per (16 rows, 1 step) in tile layout (xm::TB)
inline constexpr int TP = 4;           // steps per SOA pass in tile layout (xm::TP)
inline constexpr int TPB = TP * TB;    // 576 bytes per 4-step pass
inline constexpr int SR_DEF = 4;       // sub-groups (row-block pairs) per work-group
inline constexpr int ABR_DEF = 0x3;    // production abr3: block reads for M = 1, 2; joint_matrix_load for M = 4, 8

static_assert(SEG % TP == 0, "ink::s3s4: SEG must be divisible by TP = 4 so every segment starts on a 4-step pass");

constexpr int imin(int a, int b) noexcept { return a < b ? a : b; }
// Tile DPAS row width for a tile of cnt rows (MMAX = 1: always 1; MMAX = 8: 1 / 2 / 4 / 8)
constexpr int width_of(int mmax, int cnt) noexcept {
    return mmax == 1 || cnt <= 1 ? 1 : cnt <= 2 ? 2 : cnt <= 4 ? 4 : 8;
}
// ABR mask bit for DPAS width M in {1, 2, 4, 8}
constexpr int wbit(int m) noexcept { return m == 1 ? 0 : m == 2 ? 1 : m == 4 ? 2 : 3; }

// Weight block (16 rows) and first output column for row-block rbk, B tile j in {0, 1}
template <int MODE> constexpr int blkof(int nff, int rbk, int j) noexcept {
    return MODE == 1 ? rbk * 2 + j : j * (nff / 16) + rbk;
}
template <int MODE> constexpr int colof(int nff, int rbk, int j) noexcept {
    return MODE == 1 ? rbk * 32 + j * 16 : j * nff + rbk * 16;
}

// Work-group's K segment and sub-group's row block (identical to XSmall3 / XSmall3P)
struct Place {
    int steps, nseg, seg, rbk, k0, ns;
};
constexpr Place place(int cols, int gi, int sgi, int sr) noexcept {
    const int steps = cols / 16;
    const int nseg = (steps + SEG - 1) / SEG;
    const int seg = gi % nseg;
    const int k0 = seg * SEG;
    return Place{steps, nseg, seg, (gi / nseg) * sr + sgi, k0, imin(SEG, steps - k0)};
}

// PF = 1 code lookahead step inside segment [k0, k0 + ns): clamps to last step k0 + ns - 1
constexpr int next_pass(int k0, int b, int ns) noexcept { return k0 + imin(b + 1, ns - 1); }

// Byte offsets inside a 16-row weight block wb in xm::repack_tiles SOA layout:
// pass k & ~3 at byte (k & ~3) * 144:
//   - step s = k & 3 codes for lane ln: 128 * s + 8 * ln (8 bytes, 8-byte aligned)
//   - step s = k & 3 scale for lane ln: 512 + 4 * ln + s (1 byte)
//   - all 4 scales for lane ln:         512 + 4 * ln     (4 bytes, 4-byte aligned)
constexpr size_t code_off(int k, int ln) noexcept {
    return static_cast<size_t>(k & ~(TP - 1)) * static_cast<size_t>(TB) +
           128u * static_cast<size_t>(k & (TP - 1)) + 8u * static_cast<size_t>(ln);
}
constexpr size_t scale_off(int k, int ln) noexcept {
    return static_cast<size_t>(k & ~(TP - 1)) * static_cast<size_t>(TB) +
           512u + 4u * static_cast<size_t>(ln) + static_cast<size_t>(k & (TP - 1));
}
constexpr size_t scale4_off(int k, int ln) noexcept {
    return static_cast<size_t>(k & ~(TP - 1)) * static_cast<size_t>(TB) +
           512u + 4u * static_cast<size_t>(ln);
}

// One 64-bit code word for (k, ln); does NOT read the scale byte.
inline uint64_t fetch_code1(const uint8_t *wb, int k, int ln) noexcept {
    const uint8_t *p = wb + code_off(k, ln);
#ifdef __SYCL_DEVICE_ONLY__
    return *reinterpret_cast<const uint64_t *>(p);
#else
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

// Aligned 32-bit packed 4-scale word for the 4-step pass containing k, lane ln.
// Valid whenever steps % TP == 0 (enforced by shape_ok / Plan::make, matching xm::repack_tiles).
inline uint32_t fetch_scale4(const uint8_t *wb, int k, int ln) noexcept {
    const uint8_t *p = wb + scale4_off(k, ln);
#ifdef __SYCL_DEVICE_ONLY__
    return *reinterpret_cast<const uint32_t *>(p);
#else
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

// Select step k's scale byte from its 4-scale packed word (little-endian: byte 0 = step 0 .. byte 3 = step 3).
constexpr uint32_t scale4_byte(uint32_t packed, int k) noexcept {
    return (packed >> (8 * (k & (TP - 1)))) & 0xFFu;
}

// True on the last step of a 4-step scale pass inside a segment when another 4-step pass remains in [0, ns).
// Never true on b = ns - 1, preventing any out-of-bounds read on full 16-step or tail 8-step segments.
constexpr bool scale4_advance(int b, int ns) noexcept {
    return (b & (TP - 1)) == (TP - 1) && b + 1 < ns;
}

// Per-stream load counts for a segment of ns steps (ns > 0, ns % 4 == 0).
constexpr int scale4_loads(int ns) noexcept { return ns > 0 && ns % TP == 0 ? ns / TP : 0; }
constexpr int code_loads(int ns) noexcept { return ns > 0 ? ns + 1 : 0; } // init + ns lookahead fetches

// A: halfword offset of part p (plane stride pp), row r, step kk from pa = P + row0 * cols + 16 * k0
constexpr size_t a_off(int p, size_t pp, int r, int cols, int kk) noexcept {
    return static_cast<size_t>(p) * pp + static_cast<size_t>(r) * static_cast<size_t>(cols) +
           static_cast<size_t>(kk) * 16u;
}
// S: (tile t, segment seg) slab base (in size_t to prevent int overflow), and row m / lane n offset
constexpr size_t s_base(int t, int nseg, int seg, int mmax, int ncol) noexcept {
    return (static_cast<size_t>(t) * static_cast<size_t>(nseg) + static_cast<size_t>(seg)) *
           static_cast<size_t>(mmax) * static_cast<size_t>(ncol);
}
constexpr size_t s_off(int m, int ncol, int n) noexcept {
    return static_cast<size_t>(m) * static_cast<size_t>(ncol) + static_cast<size_t>(n);
}

// Shape legality for SCALE4 segmented narrow expert product:
// cols must be a positive multiple of 16 * TP = 64 so steps % 4 == 0 and every segment length ns is in {4, 8, 12, 16}.
constexpr bool shape_ok(int cols, int nrb, int sr) noexcept {
    if (cols <= 0 || cols % (16 * TP) != 0 || nrb <= 0 || sr <= 0 || sr > 64 || nrb % sr != 0) return false;
    const int steps = cols / 16;
    return steps % TP == 0 && (steps % SEG) % TP == 0;
}

// Alignment check for per-row SG16 halfword block reads (cl_intel_subgroups_short): P 4-byte aligned, pp & cols even.
inline bool a_ok(const uint16_t *P, size_t pp, int cols) noexcept {
    return P != nullptr && (reinterpret_cast<std::uintptr_t>(P) & 3u) == 0u &&
           (pp & 1u) == 0u && cols > 0 && (cols & 1) == 0;
}

// Trivially copyable device/host kernel argument bundle.
struct Job {
    const uint8_t *W = nullptr;
    size_t estride = 0;
    int cols = 0, nff = 0, ncol = 0;
    const int32_t *ntiles = nullptr;
    const int32_t *tile_n = nullptr;
    const int32_t *tile_s0 = nullptr;
    const int32_t *tile_exp = nullptr;
    const uint16_t *P = nullptr;
    size_t pp = 0;
    bool one = false;
    float *S = nullptr;
};
static_assert(std::is_trivially_copyable_v<Job>, "s3s4::Job must be trivially copyable for SYCL kernels");

// ---- Host validation & immutable Plan --------------------------------------------------------------------------
//
// Trusted-producer contract for device-resident tile metadata:
//   Plan::make validates all host-known shapes, capacities, alignments, arithmetic overflows, address wraps,
//   and output disjointness. At execution time, run_sg reads the device-resident tile table (ntiles[0],
//   tile_exp[t], tile_s0[t], tile_n[t]) directly without per-tile bounds clamping in the inner kernel.
//   Callers MUST guarantee that the tile table comes from a trusted grouping producer (moe_group,
//   moe_route_group, or moe_route_group_opt) or has been validated via validate_tile_metadata() before launch:
//     - 0 <= ntiles[0] <= tiles
//     - for every active tile t in [0, ntiles[0]):
//         0 <= tile_exp[t] < n_expert
//         1 <= tile_n[t] <= mmax
//         if !one: tile_s0[t] >= 0 and tile_s0[t] + width_of(mmax, tile_n[t]) <= p_rows
//         if  one: width_of(mmax, tile_n[t]) <= p_rows (already guaranteed by Plan::make's p_rows >= mmax)
//   Note: a tile with cnt = 5 dispatches DPAS width 8 (width_of(8, 5) == 8), so P MUST have 8 readable rows
//   starting at row0 = (one ? 0 : tile_s0[t]), including padded rows m in [cnt, width_of(mmax, cnt)).

// Explicit capacities default to 0 (never silently valid): callers must always supply real buffer extents.
struct Input {
    const uint8_t *W = nullptr;
    size_t estride = 0;
    int cols = 0;
    int nff = 0;
    int ncol = 0;
    int nrb = 0;
    int n_expert = 0;
    int tiles = 0;      // tile-table launch bound (0 = legal no-op)
    int mmax = 8;       // 1 or 8
    int mode = 0;       // 0 = gate|up, 1 = down
    int sr = SR_DEF;    // sub-groups per work-group (production: 4)
    int abr = ABR_DEF;  // 4-bit width mask for per-row A block reads (production: 0x3)
    const int32_t *ntiles = nullptr;
    const int32_t *tile_n = nullptr;
    const int32_t *tile_s0 = nullptr;
    const int32_t *tile_exp = nullptr;
    const uint16_t *P = nullptr;
    size_t pp = 0;      // uint16_t plane stride in P (3 planes)
    int p_rows = 0;     // allocated rows per plane in P (must be >= mmax when tiles > 0)
    bool one = false;
    float *S = nullptr;

    // Explicit buffer capacities from each pointer onward.
    size_t w_bytes = 0;
    size_t ntiles_i32 = 0;
    size_t tile_n_i32 = 0;
    size_t tile_s0_i32 = 0;
    size_t tile_exp_i32 = 0;
    size_t p_u16 = 0;
    size_t s_floats = 0;
};

namespace detail {

inline bool checked_mul(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0u) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb)
        return true;
    return xa < xb + nb && xb < xa + na;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::s3s4::Plan: ") + msg);
}

} // namespace detail

// Host-side validator for untrusted or host-staged tile metadata tables (outside the timed GPU kernel).
// Enforces the trusted-producer contract documented above:
//   0 <= ntiles <= tiles, 0 <= tile_exp[t] < n_expert, 1 <= tile_n[t] <= mmax,
//   and (when !one) tile_s0[t] >= 0 with tile_s0[t] + width_of(mmax, tile_n[t]) <= p_rows.
// Throws std::invalid_argument on any violation.
inline void validate_tile_metadata(int32_t ntiles_val, const int32_t *tile_exp, const int32_t *tile_s0,
                                   const int32_t *tile_n, int tiles, int n_expert, int p_rows,
                                   int mmax = 8, bool one = false) {
    detail::require(tiles >= 0, "validate_tile_metadata: tiles must be non-negative");
    detail::require(n_expert > 0, "validate_tile_metadata: n_expert must be positive");
    detail::require(p_rows >= 0, "validate_tile_metadata: p_rows must be non-negative");
    detail::require(mmax == 1 || mmax == 8, "validate_tile_metadata: mmax must be 1 or 8");
    detail::require(ntiles_val >= 0 && ntiles_val <= tiles,
                    "validate_tile_metadata: ntiles out of [0, tiles]");
    if (ntiles_val == 0) return;
    detail::require(tile_exp != nullptr, "validate_tile_metadata: null tile_exp");
    detail::require(tile_n != nullptr, "validate_tile_metadata: null tile_n");
    if (!one) {
        detail::require(tile_s0 != nullptr, "validate_tile_metadata: null tile_s0");
    }
    const size_t p_rows_u = static_cast<size_t>(p_rows);
    for (int32_t t = 0; t < ntiles_val; ++t) {
        const int32_t exp = tile_exp[t];
        const int32_t cnt = tile_n[t];
        detail::require(exp >= 0 && exp < n_expert, "validate_tile_metadata: tile_exp out of [0, n_expert)");
        detail::require(cnt >= 1 && cnt <= mmax, "validate_tile_metadata: tile_n out of [1, mmax]");
        const size_t w = static_cast<size_t>(width_of(mmax, cnt));
        if (!one) {
            const int32_t s0 = tile_s0[t];
            detail::require(s0 >= 0, "validate_tile_metadata: negative tile_s0");
            const size_t s0_u = static_cast<size_t>(s0);
            detail::require(s0_u <= p_rows_u && w <= p_rows_u - s0_u,
                            "validate_tile_metadata: tile_s0 + dispatched_width exceeds p_rows");
        } else {
            detail::require(w <= p_rows_u, "validate_tile_metadata: dispatched_width exceeds p_rows");
        }
    }
}

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Input &in) {
        detail::require(in.mode == 0 || in.mode == 1, "mode must be 0 (gate|up) or 1 (down)");
        detail::require(in.mmax == 1 || in.mmax == 8, "mmax must be 1 or 8");
        detail::require(in.sr > 0 && in.sr <= 64, "sr must be in 1..64");
        detail::require(in.abr >= 0 && in.abr <= 15, "abr must be a 4-bit width mask (0..15)");
        detail::require(in.tiles >= 0, "tiles must be non-negative");
        detail::require(shape_ok(in.cols, in.nrb, in.sr),
                        "invalid shape (cols must be positive multiple of 64, nrb positive multiple of sr)");
        detail::require(in.n_expert > 0, "n_expert must be positive");
        detail::require(in.ncol > 0, "ncol must be positive");

        if (in.mode == 0) {
            detail::require(in.nff > 0 && (in.nff % 16) == 0, "MODE 0: nff must be positive multiple of 16");
            detail::require(in.nrb == in.nff / 16, "MODE 0: nrb must equal nff / 16");
            detail::require(static_cast<size_t>(in.ncol) >= 2u * static_cast<size_t>(in.nff),
                            "MODE 0: ncol must be >= 2 * nff");
        } else {
            detail::require(in.nff >= 0, "MODE 1: nff must be non-negative");
            detail::require(static_cast<size_t>(in.ncol) >= 32u * static_cast<size_t>(in.nrb),
                            "MODE 1: ncol must be >= 32 * nrb");
        }

        const size_t steps = static_cast<size_t>(in.cols) / 16u;
        const size_t nseg = (steps + static_cast<size_t>(SEG) - 1u) / static_cast<size_t>(SEG);
        const size_t wg_y = static_cast<size_t>(in.sr) * 16u;
        size_t ngi = 0, grid_y = 0, tile_segs = 0;
        detail::require(detail::checked_mul(static_cast<size_t>(in.nrb / in.sr), nseg, ngi) &&
                            detail::checked_mul(ngi, wg_y, grid_y) &&
                            ngi <= static_cast<size_t>(INT_MAX) &&
                            grid_y <= static_cast<size_t>(INT_MAX),
                        "grid Y dimension overflow");
        detail::require(detail::checked_mul(static_cast<size_t>(in.tiles), nseg, tile_segs) &&
                            tile_segs <= static_cast<size_t>(INT_MAX),
                        "tiles * nseg overflow");

        if (in.tiles == 0) {
            return Plan(in, static_cast<int>(steps), static_cast<int>(nseg), grid_y, wg_y, true);
        }

        detail::require(in.p_rows >= in.mmax, "p_rows must be >= mmax when tiles > 0");

        // Compute required element/byte counts with overflow checking.
        size_t blk_cnt = 0, blk_steps = 0, w_expert_need = 0, w_need = 0;
        detail::require(detail::checked_mul(2u, static_cast<size_t>(in.nrb), blk_cnt) &&
                            detail::checked_mul(blk_cnt, steps, blk_steps) &&
                            detail::checked_mul(blk_steps, static_cast<size_t>(TB), w_expert_need),
                        "weight expert byte count overflow");
        detail::require(in.estride >= w_expert_need, "estride smaller than 2 * nrb * steps * TB");
        detail::require((in.estride % alignof(uint64_t)) == 0u, "estride must be 8-byte aligned");
        detail::require(detail::checked_mul(static_cast<size_t>(in.n_expert), in.estride, w_need),
                        "weight total byte count overflow");

        size_t p_plane_min = 0, p_need = 0, p_b = 0;
        detail::require(detail::checked_mul(static_cast<size_t>(in.p_rows), static_cast<size_t>(in.cols), p_plane_min),
                        "P plane element count overflow");
        detail::require(in.pp >= p_plane_min, "pp smaller than p_rows * cols");
        detail::require(detail::checked_mul(in.pp, 3u, p_need) &&
                            detail::checked_mul(p_need, sizeof(uint16_t), p_b),
                        "P byte size overflow");

        size_t s1 = 0, s_need = 0, s_b = 0;
        detail::require(detail::checked_mul(tile_segs, static_cast<size_t>(in.mmax), s1) &&
                            detail::checked_mul(s1, static_cast<size_t>(in.ncol), s_need) &&
                            detail::checked_mul(s_need, sizeof(float), s_b),
                        "S byte size overflow");

        const size_t tiles_u = static_cast<size_t>(in.tiles);
        size_t ntiles_b = 0, tiles_b = 0;
        detail::require(detail::checked_mul(1u, sizeof(int32_t), ntiles_b) &&
                            detail::checked_mul(tiles_u, sizeof(int32_t), tiles_b),
                        "tile metadata byte size overflow");

        // Null pointer checks.
        detail::require(in.W != nullptr, "null W");
        detail::require(in.ntiles != nullptr, "null ntiles");
        detail::require(in.tile_n != nullptr, "null tile_n");
        detail::require(in.tile_s0 != nullptr, "null tile_s0");
        detail::require(in.tile_exp != nullptr, "null tile_exp");
        detail::require(in.P != nullptr, "null P");
        detail::require(in.S != nullptr, "null S");

        // Explicit capacity checks.
        detail::require(in.w_bytes >= w_need, "W capacity < n_expert * estride");
        detail::require(in.ntiles_i32 >= 1u, "ntiles capacity < 1");
        detail::require(in.tile_n_i32 >= tiles_u, "tile_n capacity < tiles");
        detail::require(in.tile_s0_i32 >= tiles_u, "tile_s0 capacity < tiles");
        detail::require(in.tile_exp_i32 >= tiles_u, "tile_exp capacity < tiles");
        detail::require(in.p_u16 >= p_need, "P capacity < 3 * pp");
        detail::require(in.s_floats >= s_need, "S capacity < tiles * nseg * mmax * ncol");

        // Alignment checks.
        detail::require(detail::aligned_ok(in.W, alignof(uint64_t)),
                        "W must be 8-byte aligned for 64-bit code and 32-bit scale4 loads");
        detail::require(detail::aligned_ok(in.ntiles, alignof(int32_t)), "ntiles misaligned");
        detail::require(detail::aligned_ok(in.tile_n, alignof(int32_t)), "tile_n misaligned");
        detail::require(detail::aligned_ok(in.tile_s0, alignof(int32_t)), "tile_s0 misaligned");
        detail::require(detail::aligned_ok(in.tile_exp, alignof(int32_t)), "tile_exp misaligned");
        detail::require(detail::aligned_ok(in.P, alignof(uint16_t)), "P misaligned");
        if (in.abr != 0) {
            detail::require(a_ok(in.P, in.pp, in.cols),
                            "ABR != 0 requires P 4-byte aligned, pp even, and cols even");
        }
        detail::require(detail::aligned_ok(in.S, alignof(float)), "S misaligned");

        // Address-range wrap checks.
        detail::require(detail::range_ok(in.W, w_need), "W address range wraps");
        detail::require(detail::range_ok(in.ntiles, ntiles_b), "ntiles address range wraps");
        detail::require(detail::range_ok(in.tile_n, tiles_b), "tile_n address range wraps");
        detail::require(detail::range_ok(in.tile_s0, tiles_b), "tile_s0 address range wraps");
        detail::require(detail::range_ok(in.tile_exp, tiles_b), "tile_exp address range wraps");
        detail::require(detail::range_ok(in.P, p_b), "P address range wraps");
        detail::require(detail::range_ok(in.S, s_b), "S address range wraps");

        // Strict output disjointness: S must not overlap any read-only input range.
        detail::require(!detail::ranges_overlap(in.S, s_b, in.W, w_need), "S overlaps W");
        detail::require(!detail::ranges_overlap(in.S, s_b, in.ntiles, ntiles_b), "S overlaps ntiles");
        detail::require(!detail::ranges_overlap(in.S, s_b, in.tile_n, tiles_b), "S overlaps tile_n");
        detail::require(!detail::ranges_overlap(in.S, s_b, in.tile_s0, tiles_b), "S overlaps tile_s0");
        detail::require(!detail::ranges_overlap(in.S, s_b, in.tile_exp, tiles_b), "S overlaps tile_exp");
        detail::require(!detail::ranges_overlap(in.S, s_b, in.P, p_b), "S overlaps P");

        return Plan(in, static_cast<int>(steps), static_cast<int>(nseg), grid_y, wg_y, false);
    }

    bool valid() const noexcept { return valid_; }
    bool empty() const noexcept { return empty_; }
    int mode() const noexcept { return mode_; }
    int mmax() const noexcept { return mmax_; }
    int sr() const noexcept { return sr_; }
    int abr() const noexcept { return abr_; }
    int tiles() const noexcept { return tiles_; }
    int nrb() const noexcept { return nrb_; }
    int n_expert() const noexcept { return n_expert_; }
    int steps() const noexcept { return steps_; }
    int nseg() const noexcept { return nseg_; }
    size_t grid_y() const noexcept { return grid_y_; }
    size_t wg_y() const noexcept { return wg_y_; }
    Job job() const noexcept { return job_; }

private:
    Job job_{};
    int mode_ = 0;
    int mmax_ = 8;
    int sr_ = SR_DEF;
    int abr_ = ABR_DEF;
    int tiles_ = 0;
    int nrb_ = 0;
    int n_expert_ = 0;
    int steps_ = 0;
    int nseg_ = 0;
    size_t grid_y_ = 0;
    size_t wg_y_ = 0;
    bool empty_ = true;
    bool valid_ = false;

    Plan(const Input &in, int steps, int nseg, size_t grid_y, size_t wg_y, bool empty) noexcept
        : job_{in.W, in.estride, in.cols, in.nff, in.ncol, in.ntiles, in.tile_n,
               in.tile_s0, in.tile_exp, in.P, in.pp, in.one, in.S},
          mode_(in.mode), mmax_(in.mmax), sr_(in.sr), abr_(in.abr), tiles_(in.tiles),
          nrb_(in.nrb), n_expert_(in.n_expert), steps_(steps), nseg_(nseg),
          grid_y_(grid_y), wg_y_(wg_y), empty_(empty), valid_(true) {}
};

// ---- Shared segment schedule (runs identically on GPU via DevSG and on host via HostSG) ------------------------
//
// MUT != 0: deliberate schedule/SCALE4 defects for host mutation-sensitivity tests (never instantiated on GPU):
//   1: c23 takes part 2 before part 1
//   2: the two B operands swapped
//   3: next code lookahead fetched one step late
//   4: x0 read from part 1
//   5: fold drops part-0 chain (c23 + c23)
//   6: wrong scale4 byte selection (k + 1 instead of k)
//   7: never reload scale4 word across 4-step boundaries
//   8: reload scale4 one step early ((b & 3) == 2 && b + 2 < ns)
template <int M, int MUT = 0, class O>
inline void seg_body(const O &o, const uint8_t *w0, const uint8_t *w1, int k0, int ns,
                     const uint16_t *pa, size_t pp, int cols, float *so, float *so1) {
    using Code = typename O::Code;
    using Scale4 = typename O::Scale4;
    using A = typename O::template A<M>;
    using C = typename O::template C<M>;

    Code c0 = o.fetch_code(w0, k0);
    Code c1 = o.fetch_code(w1, k0);
    Scale4 s0 = o.fetch_scale4(w0, k0);
    Scale4 s1 = o.fetch_scale4(w1, k0);

    C c1a = o.template zero<M>(), c23a = o.template zero<M>();
    C c1b = o.template zero<M>(), c23b = o.template zero<M>();

    for (int b = 0; b < ns; ++b) {
        const int k = k0 + b;
        int kn = next_pass(k0, b, ns);
        if constexpr (MUT == 3) kn = k0 + imin(b + 2, ns - 1);

        // 1-step 64-bit code lookahead only (PF = 1).
        const Code n0 = o.fetch_code(w0, kn);
        const Code n1 = o.fetch_code(w1, kn);

        const int ks = (MUT == 6) ? (k + 1) : k;
        auto bw0 = o.bop(c0, s0, ks);
        auto bw1 = o.bop(c1, s1, ks);
        if constexpr (MUT == 2) {
            const auto tmp = bw0;
            bw0 = bw1;
            bw1 = tmp;
        }

        // Advance code word and (every 4th step strictly before segment end) issue the next 32-bit scale4 load
        // before A loads and the 6 DPAS ops so its latency hides behind DPAS without extending live ranges.
        c0 = n0;
        c1 = n1;
        if constexpr (MUT == 7) {
            // mutant: stuck on initial scale4 word
        } else if constexpr (MUT == 8) {
            if ((b & (TP - 1)) == (TP - 2) && b + 2 < ns) {
                s0 = o.fetch_scale4(w0, k + 2);
                s1 = o.fetch_scale4(w1, k + 2);
            }
        } else {
            if (scale4_advance(b, ns)) {
                s0 = o.fetch_scale4(w0, k + 1);
                s1 = o.fetch_scale4(w1, k + 1);
            }
        }

        const A x0 = o.template load_a<M>(pa + a_off(MUT == 4 ? 1 : 0, pp, 0, cols, b));
        const A x1 = o.template load_a<M>(pa + a_off(1, pp, 0, cols, b));
        const A x2 = o.template load_a<M>(pa + a_off(2, pp, 0, cols, b));

        c1a = o.template dpas<M>(x0, bw0, c1a);
        if constexpr (MUT == 1) {
            c23a = o.template dpas<M>(x2, bw0, c23a);
            c23a = o.template dpas<M>(x1, bw0, c23a);
        } else {
            c23a = o.template dpas<M>(x1, bw0, c23a);
            c23a = o.template dpas<M>(x2, bw0, c23a);
        }
        c1b = o.template dpas<M>(x0, bw1, c1b);
        c23b = o.template dpas<M>(x1, bw1, c23b);
        c23b = o.template dpas<M>(x2, bw1, c23b);
    }

    if constexpr (MUT == 5) {
        o.template store<M>(so, o.template add<M>(c23a, c23a));
        o.template store<M>(so1, o.template add<M>(c23b, c23b));
    } else {
        o.template store<M>(so, o.template add<M>(c1a, c23a));
        o.template store<M>(so1, o.template add<M>(c1b, c23b));
    }
}

// One sub-group (tile t, work-group column gi, sub-group sgi): exact counterpart of s3p::run_sg.
// Precondition (trusted-producer contract): 0 <= j.ntiles[0] <= tiles, 0 <= j.tile_exp[t] < n_expert,
// 1 <= j.tile_n[t] <= MMAX, and (j.one ? 0 : j.tile_s0[t]) + width_of(MMAX, j.tile_n[t]) <= p_rows.
template <int MMAX, int MODE, int SR, int MUT = 0, class O>
inline void run_sg(const O &o, const Job &j, int t, int gi, int sgi) {
    static_assert(MMAX == 1 || MMAX == 8, "s3s4::run_sg: MMAX must be 1 or 8");
    static_assert(MODE == 0 || MODE == 1, "s3s4::run_sg: MODE must be 0 (gate|up) or 1 (down)");
    if (t >= j.ntiles[0]) return;
    const Place q = place(j.cols, gi, sgi, SR);
    const int cnt = j.tile_n[t];
    const uint8_t *We = j.W + static_cast<size_t>(j.tile_exp[t]) * j.estride;
    const uint8_t *w0 = We + static_cast<size_t>(blkof<MODE>(j.nff, q.rbk, 0)) * static_cast<size_t>(q.steps) * static_cast<size_t>(TB);
    const uint8_t *w1 = We + static_cast<size_t>(blkof<MODE>(j.nff, q.rbk, 1)) * static_cast<size_t>(q.steps) * static_cast<size_t>(TB);
    const size_t row0 = j.one ? 0u : static_cast<size_t>(j.tile_s0[t]);
    float *sb = j.S + s_base(t, q.nseg, q.seg, MMAX, j.ncol);
    float *so = sb + colof<MODE>(j.nff, q.rbk, 0);
    float *so1 = sb + colof<MODE>(j.nff, q.rbk, 1);
    const uint16_t *pa = j.P + row0 * static_cast<size_t>(j.cols) + static_cast<size_t>(q.k0) * 16u;
    if constexpr (MMAX == 1) {
        seg_body<1, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
    } else {
        if (cnt <= 1) seg_body<1, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
        else if (cnt <= 2) seg_body<2, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
        else if (cnt <= 4) seg_body<4, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
        else seg_body<8, MUT>(o, w0, w1, q.k0, q.ns, pa, j.pp, j.cols, so, so1);
    }
}

} // namespace ink::s3s4

#ifndef INK_S3S4_HOST_ONLY

typedef short s3s4_short2 __attribute__((ext_vector_type(2)));
typedef short s3s4_short4 __attribute__((ext_vector_type(4)));
typedef short s3s4_short8 __attribute__((ext_vector_type(8)));
typedef float s3s4_float2 __attribute__((ext_vector_type(2)));
typedef float s3s4_float4 __attribute__((ext_vector_type(4)));
typedef float s3s4_float8 __attribute__((ext_vector_type(8)));

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL s3s4_float2 intel_sub_group_bf16_bf16_matrix_mad_k16(s3s4_short2 a, nvd_int8 b, s3s4_float2 acc);
SYCL_EXTERNAL s3s4_float4 intel_sub_group_bf16_bf16_matrix_mad_k16(s3s4_short4 a, nvd_int8 b, s3s4_float4 acc);
SYCL_EXTERNAL s3s4_float8 intel_sub_group_bf16_bf16_matrix_mad_k16(s3s4_short8 a, nvd_int8 b, s3s4_float8 acc);
#endif

namespace ink::s3s4 {

namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;

static_assert(SEG == xm::SEG && TB == xm::TB && TP == xm::TP,
              "s3s4: tile layout constants differ from xmx_moe.hpp");
static_assert(sizeof(s3s4_short8) == 16 && sizeof(s3s4_float8) == 32 && sizeof(nvd_int8) == 32,
              "s3s4: operand vector sizes");

template <int M> struct DT;
template <> struct DT<1> { using A = short; using C = float; };
template <> struct DT<2> { using A = s3s4_short2; using C = s3s4_float2; };
template <> struct DT<4> { using A = s3s4_short4; using C = s3s4_float4; };
template <> struct DT<8> { using A = s3s4_short8; using C = s3s4_float8; };

template <int M> inline typename DT<M>::C dpas_m(typename DT<M>::A a, nvd_int8 b, typename DT<M>::C c) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8, "s3s4::dpas_m: M must be 1, 2, 4, or 8");
#ifdef __SYCL_DEVICE_ONLY__
    return ::intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <int M> inline float lane_el(typename DT<M>::C c, int m) {
    if constexpr (M == 1) {
        (void)m;
        return c;
    } else {
        return c[m];
    }
}

template <int M> inline typename DT<M>::A load_rows(sycl::sub_group sg, const uint16_t *p, int cols) {
    if constexpr (M == 1) {
        return nvd::load_a<1>(sg, p, cols);
    } else {
        typename DT<M>::A a{};
#if defined(__clang__)
#pragma unroll
#endif
        for (int r = 0; r < M; ++r) a[r] = nvd::load_a<1>(sg, p + static_cast<size_t>(r) * static_cast<size_t>(cols), cols);
        return a;
    }
}

template <int M> inline typename DT<M>::A load_jm(sycl::sub_group sg, const uint16_t *p, int cols) {
    if constexpr (M == 1) {
        return nvd::load_a<0>(sg, p, cols);
    } else {
        using JA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, M, 16, jm::layout::row_major>;
        JA x;
        jm::joint_matrix_load(
            sg, x,
            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                reinterpret_cast<const bf *>(p)),
            cols);
        short t[M] = {};
        int e = 0;
        jm::joint_matrix_apply(sg, x, [&](bf &y) {
            if (e < M) t[e] = sycl::bit_cast<short>(y);
            ++e;
        });
        typename DT<M>::A a{};
#if defined(__clang__)
#pragma unroll
#endif
        for (int r = 0; r < M; ++r) a[r] = t[r];
        return a;
    }
}

// Device operations policy for seg_body (1 lane of an SG16 sub-group).
template <int ABR> struct DevSG {
    sycl::sub_group sg;
    int ln, cols, ncol;
    using Code = uint64_t;
    using Scale4 = uint32_t;
    template <int M> using A = typename DT<M>::A;
    template <int M> using C = typename DT<M>::C;

    Code fetch_code(const uint8_t *w, int k) const { return fetch_code1(w, k, ln); }
    Scale4 fetch_scale4(const uint8_t *w, int k) const { return s3s4::fetch_scale4(w, k, ln); }
    nvd_int8 bop(Code c, Scale4 s4, int k) const {
        return nvd::b_operand<nvd::DecPP<nvd::DevOps>>(xm::Raw{c, scale4_byte(s4, k)});
    }
    template <int M> A<M> load_a(const uint16_t *p) const {
        if constexpr ((ABR >> wbit(M)) & 1) return load_rows<M>(sg, p, cols);
        else return load_jm<M>(sg, p, cols);
    }
    template <int M> C<M> dpas(A<M> a, nvd_int8 b, C<M> c) const { return dpas_m<M>(a, b, c); }
    template <int M> static C<M> zero() { return C<M>{}; }
    template <int M> static C<M> add(C<M> u, C<M> v) { return u + v; }
    template <int M> void store(float *so, C<M> c) const {
#if defined(__clang__)
#pragma unroll
#endif
        for (int m = 0; m < M; ++m) so[s_off(m, ncol, ln)] = lane_el<M>(c, m);
    }
};

template <int MMAX, int MODE, int SR = SR_DEF, int ABR = ABR_DEF>
struct XSmall3S4 {
    static_assert(MMAX == 1 || MMAX == 8, "s3s4::XSmall3S4: MMAX must be 1 or 8");
    static_assert(MODE == 0 || MODE == 1, "s3s4::XSmall3S4: MODE must be 0 (gate|up) or 1 (down)");
    static_assert(SR > 0 && SR <= 64, "s3s4::XSmall3S4: SR must be in 1..64");
    static_assert(ABR >= 0 && ABR <= 15, "s3s4::XSmall3S4: ABR must be a 4-bit width mask");
    static constexpr int GRF = 128;

    Job job;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int gi = static_cast<int>(it.get_group(1));
        const DevSG<ABR> o{sg, ln, job.cols, job.ncol};
        run_sg<MMAX, MODE, SR>(o, job, t, gi, sgi);
    }
};

// Typed launcher instantiating ONLY the requested <MMAX, MODE, SR, ABR> kernel.
template <int MMAX, int MODE, int SR = SR_DEF, int ABR = ABR_DEF>
inline sycl::event launch_exact(sycl::queue &q, const Plan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::s3s4::launch_exact: invalid plan");
    if (plan.mmax() != MMAX || plan.mode() != MODE || plan.sr() != SR || plan.abr() != ABR) {
        throw std::invalid_argument("ink::s3s4::launch_exact: plan parameters do not match template arguments");
    }
    if (plan.empty()) return sycl::event{};
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(plan.tiles()), plan.grid_y()),
                              sycl::range<2>(1u, plan.wg_y())),
            XSmall3S4<MMAX, MODE, SR, ABR>{plan.job()});
    });
}

// Generic runtime dispatcher guarded by template <class = void> so minimal TUs (e.g. ISA probes) do not
// eagerly instantiate unused kernel variants simply by including this header.
template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::s3s4::launch: invalid plan");
    if (plan.sr() != SR_DEF) {
        throw std::invalid_argument("ink::s3s4::launch: generic launcher supports SR = 4 (use launch_exact for others)");
    }
    if (plan.abr() != ABR_DEF) {
        throw std::invalid_argument("ink::s3s4::launch: generic launcher supports ABR = 0x3 (use launch_exact for others)");
    }
    if (plan.mmax() == 8 && plan.mode() == 0) return launch_exact<8, 0, SR_DEF, ABR_DEF>(q, plan);
    if (plan.mmax() == 8 && plan.mode() == 1) return launch_exact<8, 1, SR_DEF, ABR_DEF>(q, plan);
    if (plan.mmax() == 1 && plan.mode() == 0) return launch_exact<1, 0, SR_DEF, ABR_DEF>(q, plan);
    if (plan.mmax() == 1 && plan.mode() == 1) return launch_exact<1, 1, SR_DEF, ABR_DEF>(q, plan);
    throw std::invalid_argument("ink::s3s4::launch: unsupported (mmax, mode) combination");
}

} // namespace ink::s3s4
#endif // INK_S3S4_HOST_ONLY
