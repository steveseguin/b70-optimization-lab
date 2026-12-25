#pragma once
// Muse Glimmer 1.5 uniform Q4_K projections as s8 x s8 -> s32 DPAS for Xe2 (BMG-G31), M = 2..512.
//
// Weights stay the PackedUniformQ4KTile16x256 tiles of xe2_q4k_muse_vnni_dpas.hpp: no second copy, no repacking. A
// transposed 2D load of eight qs words is [K / 4 = 8][N = 16][4 K-bytes], the VNNI operand of an s8 DPAS. The low nibbles
// are K 0..31 of the 64-K group and the high nibbles K 32..63; codes 0..15 are valid s8 as they are.
//
//   y[n] = sum over 256-K blocks of  d[n] * sum(q x) + neg_min[n] * sum(x)
//
// Only the activations are rounded, and both sums use the same rounded values. Two modes:
//   p32   one scale per row and 32 K. The DPAS starts from the bits of 1.5 * 2^23, so its s32 result read as FP32 is
//         1.5 * 2^23 + dot, exact for |dot| <= 32 * 15 * 127 = 60960 < 2^22. Scales have two zero low mantissa bits, so
//         1.5 * 2^23 * scale is exact. The split kernels, which wait for the weights, take it out of every 32 K: exact,
//         two operations. The team kernels, which wait for the arithmetic, take it out once per 256 K: odd 32-K blocks
//         are rounded negated and carry a negative scale (the qwen4_q8p trick), so the constants nearly cancel on the
//         way. That one operation rounds next to 1.5 * 2^23 * scale: about a tenth of the error of the 8-bit
//         activations (host model of the test), 1% of it in quadrature.
//   p256  one scale per row and 256 K. The s32 sum runs over all eight 32-K blocks, |dot| <= 487680 < 2^31, and is
//         converted once per 256 K.
//
// Kernels:
//   Split (M <= 32)                     KS threads share the K of 16 columns, read their own weights and add up in SLM.
//                                       Gate / up above 16 rows: twice KS threads, a half of the rows each (SplitGateUp32Kernel).
//   Team  (above)                       one work-group owns all rows of 32 columns (gate / up: 16 columns of both
//                                       matrices) and stages the weights in SLM, three buffers and a split barrier.
//   TeamTile (above 128 rows, Team::balanced)  the same schedule with 16 columns per work-group: twice the work-groups
//                                       where 32 columns leave the last wave of the card half empty. Same bits as Team.
// Gate / up keeps both sums of a tile in registers and writes SiLU(gate) * up only.
//
// Lossy against the BF16 2-plane kernels: the activations have 8 bits. Never for Lossless mode, and rows computed by
// Split and Team differ in the order of the FP32 sums, so do not compare their bits.
#include "dispatch_m.hpp"
#include "xe2_q4k_muse_vnni_dpas.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace b70::muse::i8fast {

enum class Mode { p32, p256 };

inline constexpr int kMinRows = 2, kMaxRows = 512, kSplitRows = 32, kSplitRowsNarrow = 16;
inline constexpr int kMaxDim = 1 << 20;   // keeps every size below in range
inline constexpr int kBias = 0x4b400000;  // 12582912.0f = 1.5 * 2^23
inline constexpr float kBiasF = 12582912.0f;

// ---------------------------------------------------------------------------------------------------------------------
// Rounded activations: one record per 256-K block and tile of 8 rows, [K / 256][pad_rows(M) / 8].
//   int8 [8 blocks of 32 K][8 rows][32 K], then FP32
//   p32:  scale [8 blocks][8 rows] (negative for odd blocks), sum(x) [8 rows], bias offset [8 rows]
//   p256: scale [8 rows], sum(x) [8 rows]
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t kRecX = 8 * 8 * 32;
template <Mode MO> inline constexpr size_t kRec = kRecX + (MO == Mode::p32 ? 320 : 64);
static_assert(kRec<Mode::p32> % 256 == 64 && kRec<Mode::p256> % 256 == 64);   // RowRecords clears 256 bytes at a time, then 64
// The p32 records that gate / up writes itself (Wire::write). A work-group owns one 32-K block, so what needs all eight of
// them is left to the reader: int8 and scale as above, then the sum of the rounded values [8 blocks][8 rows] in place of
// sum(x) and offset. The sums and not scale * sum: QuantKernel adds the products up with FMAs, so a rounded product would
// change bits.
inline constexpr size_t kRecPartP32 = kRecX + 256 + 256;
static_assert(kRecPartP32 == 2560 && kRecPartP32 % 256 == 0);

// Whole tiles of the kernel that reads them; the rows past M are zero.
inline constexpr int pad_rows(int M) noexcept { return M <= 8 ? 8 : M <= 16 ? 16 : (M + 31) / 32 * 32; }

// No tile without a row. False for 17 .. 24, 33 .. 56, 65 .. 88 ...: there a kernel that writes its records row by row is slower
// than the launches it replaces, because one thread clears the empty tiles. The graph then keeps those launches.
inline constexpr bool full_tiles(int M) noexcept { return pad_rows(M) / 8 == (M + 7) / 8; }

inline constexpr bool shape_ok(int M, int K) noexcept {
    return M >= kMinRows && M <= kMaxRows && K >= 256 && K % 256 == 0 && K <= kMaxDim;
}
inline constexpr bool width_ok(int N) noexcept { return N >= 16 && N % 16 == 0 && N <= kMaxDim; }

// Exact bytes written to the scratch, 0 for a shape no launcher takes.
inline constexpr size_t scratch_bytes(int M, int K, Mode mode = Mode::p32) noexcept {
    if (!shape_ok(M, K)) return 0;
    return size_t(K / 256) * size_t(pad_rows(M) / 8) * (mode == Mode::p32 ? kRec<Mode::p32> : kRec<Mode::p256>);
}
// The graph's prefill_packed: two BF16 planes of 256 rows, 32.5 MiB with the DFlash-2 p.fc (K = 33280). 512 rows of
// rounded activations take less than that at every K.
inline constexpr size_t prefill_packed_bytes(int max_k) noexcept {
    return max_k > 0 ? size_t(2) * 256 * size_t(max_k) * 2 : 0;
}
static_assert(scratch_bytes(512, 33280, Mode::p32) == 19701760 && scratch_bytes(512, 33280, Mode::p256) == 17571840);
static_assert(scratch_bytes(512, 33280) <= prefill_packed_bytes(33280) &&
              scratch_bytes(512, 19968) <= prefill_packed_bytes(19968));

// Threads per 16 columns in the split kernel: as many as fit the 2048 hardware threads of a B70 in one wave. It does not
// depend on M, so a row keeps its bits for every M <= 16, and for every M in 17 .. 32 (wide_ks below).
inline constexpr int select_ks(int width, int K) noexcept {
    for (int ks : {8, 4, 3, 2})
        if (width / 16 * ks <= 2048 && K / 256 >= ks) return ks;
    return 1;
}
// 17 .. 32 rows: the fastest split of the target's matrices on card 0, select_ks for every other shape. Up to 16 rows nothing here
// applies. test_muse_1x_w1i_gpu.cpp times the others. try_project2 and try_project3 keep select_ks, and with it their promise of
// the bits of separate launches for the shapes that are not listed here.
inline constexpr int wide_ks(int width, int K, Mode mode, bool gate_up) noexcept {
    if (gate_up) {
        for (int ks : {8, 6, 4, 3, 2})
            if (K / 256 >= ks) return ks;
        return 1;
    }
    if (width == 4608 && K == 6656) return 6;                             // Q, K, V and the attention gate (split/non-fused)
    if (width == 6656 && K == 19968) return mode == Mode::p256 ? 4 : 8;   // down
    if (width == 202048 && K == 6656 && mode == Mode::p32) return 2;      // head
    return select_ks(width, K);
}
// The split kernels run up to 32 rows, the team kernels above.
inline constexpr bool split_rows(int M, [[maybe_unused]] bool gate_up) noexcept { return M <= kSplitRows; }
inline constexpr bool ks_ok(int ks, int K) noexcept {   // 0: select_ks
    return ks == 0 || ((ks == 1 || ks == 2 || ks == 3 || ks == 4 || ks == 6 || ks == 8) && K / 256 >= ks);
}

// Fused matrices keep the bits of separate launches up to 32 rows only when each of those splits K like the fused one.
inline constexpr bool fused_ks_ok(std::initializer_list<int> n, int K) {
    int width = 0;
    for (int v : n) width += v;
    return std::all_of(n.begin(), n.end(), [&](int v) { return select_ks(v, K) == select_ks(width, K); });
}

// Three fused matrices keep the bits of three separate launches only with the split that each of those takes. 0: they differ.
inline constexpr int project3_ks(const int (&n)[3], int K) {
    const int ks = select_ks(n[0], K);
    return select_ks(n[1], K) == ks && select_ks(n[2], K) == ks ? ks : 0;
}

// Work-groups of the team kernels above 128 rows.
//   whole     TeamKernel: 32 columns.          down, wo 208, Q / K / V / gate 272
//   balanced  TeamTileKernel: 16 columns.      down, wo 416, Q / K / V / gate 544
//             gate / up above 256 rows with p256: 32 columns of both matrices, so that two threads share every activation. The
//             bits of `whole`, and 1 to 2% faster. Everything else of gate / up is as `whole`.
enum class Team { whole, balanced };
inline constexpr int kBalancedMinRows = 129;

// ---------------------------------------------------------------------------------------------------------------------
// Settings of the target and of DFlash-2, read once per graph. An unknown value keeps the default and is reported.
//   B70_MUSE_INT8_DPAS   auto | 1 | 0       auto and 1: Balanced and Speed. Nothing turns it on in Lossless.
//   B70_MUSE_INT8_MODE   auto | p32 | p256  auto: p32 in Balanced, p256 in Speed
//   B70_MUSE_INT8_MIN_M  2 .. 16            narrowest verification or draft step (default 2). Prompt chunks start at 9 rows.
// ---------------------------------------------------------------------------------------------------------------------
struct Config {
    bool on = false;
    std::optional<Mode> forced;
    int min_m = kMinRows;
    Team team = Team::whole;   // the graph sets it from B70_MUSE_PREFILL_TEAM_KS
    bool tune = false;         // the graph sets it from B70_MUSE_INT8_BW_TUNE: the two below

    bool enabled(QualityMode q) const noexcept { return on && (q == QualityMode::Balanced || q == QualityMode::Speed); }
    // Threads per 16 columns of the split kernels for the two largest matrices of the target, 0 = select_ks. Measured on card 0
    // against select_ks at 16 and 3 rows: gate / up 6 instead of 1 (1.3% and 4%), down 3 instead of 4 (1.6 to 2.4% and 1.3%).
    // The sums over K run in another order: other bits, relL2 below 1e-6. No M here either, see select_ks.
    // M > 16 returns 0 so wide_ks applies even when B70_MUSE_INT8_BW_TUNE=1.
    int split_ks(int N, int K, bool gate_up, int M = 0) const noexcept {
        if (!tune || M > kSplitRowsNarrow) return 0;
        return gate_up ? (N == 19968 && K == 6656 ? 6 : 0) : N == 6656 && K == 19968 ? 3 : 0;
    }
    Team gate_up_team() const noexcept { return tune ? Team::balanced : Team::whole; }
    Mode mode(QualityMode q) const noexcept { return forced.value_or(q == QualityMode::Speed ? Mode::p256 : Mode::p32); }
};
inline const char* mode_name(Mode m) noexcept { return m == Mode::p32 ? "p32" : "p256"; }

inline Config parse_config(const char* dpas, const char* mode, const char* min_m, std::string* problems = nullptr) {
    const auto is = [](const char* s, std::initializer_list<const char*> names) {
        return std::any_of(names.begin(), names.end(), [s](const char* n) { return !std::strcmp(s, n); });
    };
    const auto bad = [&](const char* name, const char* value, const char* used) {
        if (problems) *problems += std::string("[Muse] unknown ") + name + "=" + value + "; using " + used + "\n";
    };
    Config c;
    c.on = true;
    if (dpas && is(dpas, {"0", "off", "false"})) c.on = false;
    else if (dpas && !is(dpas, {"", "auto", "1", "on", "true"})) bad("B70_MUSE_INT8_DPAS", dpas, "auto");
    if (mode && is(mode, {"p32"})) c.forced = Mode::p32;
    else if (mode && is(mode, {"p256"})) c.forced = Mode::p256;
    else if (mode && !is(mode, {"", "auto"})) bad("B70_MUSE_INT8_MODE", mode, "auto");
    if (min_m && *min_m) {
        char* end = nullptr;
        const long v = std::strtol(min_m, &end, 10);
        if (end == min_m || *end) bad("B70_MUSE_INT8_MIN_M", min_m, "2");
        else c.min_m = int(std::clamp(v, 2L, 16L));
    }
    return c;
}
inline Config env_config() {
    std::string problems;
    const Config c = parse_config(std::getenv("B70_MUSE_INT8_DPAS"), std::getenv("B70_MUSE_INT8_MODE"),
                                  std::getenv("B70_MUSE_INT8_MIN_M"), &problems);
    if (!problems.empty()) std::fputs(problems.c_str(), stderr);
    return c;
}

// The graph lends one buffer to these kernels and to the BF16 ones, and the target and DFlash-2 share it. This records
// whether the last launch into it was an int8 one, and of what, so that neither kind reads the other's activations.
// same_input is the caller's word that x has not changed since the launch before; the record alone never proves that.
struct ScratchUse {
    struct Input {
        const float* x = nullptr;
        int M = 0, K = 0;
        Mode mode = Mode::p32;
        bool operator==(const Input&) const = default;
    } int8;   // x is null: no int8 launch since the last BF16 one

    // launch(same) submits i8fast kernels, or returns false and has submitted nothing.
    template <class Launch>
    bool run_int8(const Input& in, bool same_input, Launch&& launch) {
        if (!launch(same_input && int8 == in)) return false;
        int8 = in;
        return true;
    }
    // Before a BF16 launch: its same_input, which does not hold behind an int8 launch.
    bool reuse_bf16(bool same_input) noexcept {
        const bool same = same_input && !int8.x;
        int8 = {};
        return same;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Checks. Host code only, so they can be tested without a device; no launcher submits anything unless they pass.
// ---------------------------------------------------------------------------------------------------------------------
struct Span {
    const void* p;
    size_t n;
};
// Every span is 64-byte aligned and does not wrap; the first `out` ones are written and overlap no other span.
template <size_t C>
inline bool spans_ok(const Span (&s)[C], size_t out) noexcept {
    for (const auto& v : s)
        if (!v.p || (uintptr_t(v.p) & 63u) || v.n > UINTPTR_MAX - uintptr_t(v.p)) return false;
    for (size_t i = 0; i < out; ++i)
        for (size_t j = 0; j < C; ++j)
            if (i != j && uintptr_t(s[i].p) < uintptr_t(s[j].p) + s[j].n && uintptr_t(s[j].p) < uintptr_t(s[i].p) + s[i].n)
                return false;
    return true;
}
inline size_t row_floats(int M, int n) noexcept { return size_t(M) * size_t(n) * sizeof(float); }

// cap: bytes behind `scratch`. With same_input the scratch must still hold this x, M, K and mode, and x is not read.
inline bool quant_ok(const float* x, const void* scratch, size_t cap, int M, int K, Mode mode, bool same_input) noexcept {
    if (!shape_ok(M, K) || cap < scratch_bytes(M, K, mode)) return false;
    const Span s{scratch, scratch_bytes(M, K, mode)};
    return same_input ? spans_ok({s}, 0) : spans_ok({s, {x, row_floats(M, K)}}, 1);
}
inline bool project_ok(const uint8_t* w, const float* x, const void* scratch, size_t cap, const float* y, int N, int K,
                       int M, Mode mode, bool same_input, int ks) noexcept {
    if (!width_ok(N) || !quant_ok(x, scratch, cap, M, K, mode, same_input) || !ks_ok(ks, K)) return false;
    const Span xs = same_input ? Span{scratch, 0} : Span{x, row_floats(M, K)};
    return spans_ok({{y, row_floats(M, N)}, {scratch, scratch_bytes(M, K, mode)}, xs,
                     {w, q4k_muse_vnni::packed_bytes(N, K)}}, 2);
}
inline bool project4_ok(const uint8_t* const (&w)[4], const float* x, const void* scratch, size_t cap,
                        float* const (&y)[4], const int (&n)[4], int K, int M, Mode mode, bool same_input, int ks) noexcept {
    int width = 0;
    for (int v : n) {
        if (!width_ok(v)) return false;
        width += v;
    }
    if (width > kMaxDim || !quant_ok(x, scratch, cap, M, K, mode, same_input) || !ks_ok(ks, K)) return false;
    const auto wb = [&](int j) { return Span{w[j], q4k_muse_vnni::packed_bytes(n[j], K)}; };
    const auto yb = [&](int j) { return Span{y[j], row_floats(M, n[j])}; };
    const Span xs = same_input ? Span{scratch, 0} : Span{x, row_floats(M, K)};
    return spans_ok({yb(0), yb(1), yb(2), yb(3), {scratch, scratch_bytes(M, K, mode)}, xs, wb(0), wb(1), wb(2), wb(3)}, 5);
}
// ks is always select_ks, so that the bits are those of two try_project calls.
inline bool project2_ok(const uint8_t* const (&w)[2], const float* x, const void* scratch, size_t cap,
                        float* const (&y)[2], const int (&n)[2], int K, int M, Mode mode, bool same_input,
                        Team team = Team::whole) noexcept {
    if (!width_ok(n[0]) || !width_ok(n[1]) || n[0] + n[1] > kMaxDim || !quant_ok(x, scratch, cap, M, K, mode, same_input)) return false;
    if (split_rows(M, false) && !fused_ks_ok({n[0], n[1]}, K)) return false;
    if (team == Team::balanced && mode == Mode::p256 && M >= kBalancedMinRows && K >= 6656 &&
        (n[0] % 32 == 0) != (n[1] % 32 == 0)) return false;
    const Span xs = same_input ? Span{scratch, 0} : Span{x, row_floats(M, K)};
    return spans_ok({{y[0], row_floats(M, n[0])}, {y[1], row_floats(M, n[1])}, {scratch, scratch_bytes(M, K, mode)}, xs,
                     {w[0], q4k_muse_vnni::packed_bytes(n[0], K)}, {w[1], q4k_muse_vnni::packed_bytes(n[1], K)}}, 3);
}
inline bool project3_ok(const uint8_t* const (&w)[3], const float* x, const void* scratch, size_t cap,
                        float* const (&y)[3], const int (&n)[3], int K, int M, Mode mode, bool same_input, int ks) noexcept {
    for (int v : n)
        if (!width_ok(v)) return false;
    if (n[0] + n[1] + n[2] > kMaxDim || !quant_ok(x, scratch, cap, M, K, mode, same_input) || !ks_ok(ks, K)) return false;
    if (!ks && split_rows(M, false) && !project3_ks(n, K)) return false;
    const auto wb = [&](int j) { return Span{w[j], q4k_muse_vnni::packed_bytes(n[j], K)}; };
    const auto yb = [&](int j) { return Span{y[j], row_floats(M, n[j])}; };
    const Span xs = same_input ? Span{scratch, 0} : Span{x, row_floats(M, K)};
    return spans_ok({yb(0), yb(1), yb(2), {scratch, scratch_bytes(M, K, mode)}, xs, wb(0), wb(1), wb(2)}, 4);
}
inline bool gate_up_ok(const uint8_t* g, const uint8_t* u, const float* x, const void* scratch, size_t cap, const float* y,
                       int N, int K, int M, Mode mode, bool same_input, int ks) noexcept {
    if (!project_ok(g, x, scratch, cap, y, N, K, M, mode, same_input, ks)) return false;
    return spans_ok({{y, row_floats(M, N)}, {scratch, scratch_bytes(M, K, mode)},
                     {u, q4k_muse_vnni::packed_bytes(N, K)}}, 2);
}

// gate / up straight to the p32 records of `down`, whose K is the width of gate and up.
inline constexpr bool direct_shape_ok(int M, int ff) noexcept {
    return M >= kBalancedMinRows && M <= kMaxRows && M % 32 == 0 && ff >= 256 && ff % 256 == 0 && ff <= kMaxDim;
}
inline constexpr size_t direct_bytes(int M, int ff) noexcept {
    return direct_shape_ok(M, ff) ? size_t(ff / 256) * size_t(M / 8) * kRecPartP32 : 0;
}
static_assert(direct_bytes(512, 19968) == 12779520 && direct_bytes(512, 19968) <= size_t(512) * 19968 * 4);
// g, u [ff, K], d [N, ff]. rec: the rounded x of gate / up, already written. part: `cap` bytes for the records between the two.
struct DirectFf {
    const uint8_t *g, *u, *d;
    const void* rec;
    size_t rec_cap;
    void* part;
    size_t cap;
    float* y;
    int ff, K, N, M;
};
inline bool direct_ff_ok(const DirectFf& a) noexcept {
    if (!direct_shape_ok(a.M, a.ff) || !shape_ok(a.M, a.K) || !width_ok(a.N) || a.N % 32) return false;
    const size_t part = direct_bytes(a.M, a.ff), rec = scratch_bytes(a.M, a.K, Mode::p32);
    if (a.cap < part || a.rec_cap < rec) return false;
    return spans_ok({{a.part, part}, {a.y, row_floats(a.M, a.N)}, {a.rec, rec}, {a.g, q4k_muse_vnni::packed_bytes(a.ff, a.K)},
                     {a.u, q4k_muse_vnni::packed_bytes(a.ff, a.K)}, {a.d, q4k_muse_vnni::packed_bytes(a.N, a.ff)}}, 2);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace vnni = ::b70::q4k_muse_vnni;
using Tile = vnni::PackedUniformQ4KTile16x256;
using Props = vnni::EsimdProps;   // grf_size<128>
using Acc = es::simd<float, 128>;   // [8 rows][16 columns]
using Words = es::simd<uint32_t, 128>;

// ---------------------------------------------------------------------------------------------------------------------
// Quantizer: one thread per record. A block with Inf, NaN or a value beyond 1e30 gets the scale NaN and so reaches the
// output instead of being masked; a block below 1e-30 becomes zero.
// ---------------------------------------------------------------------------------------------------------------------
template <int C>
ESIMD_INLINE void make_scales(es::simd<uint32_t, C> top, es::simd<float, C>& s, es::simd<float, C>& inv) SYCL_ESIMD_FUNCTION {
    const es::simd_mask<C> bad = top > sycl::bit_cast<uint32_t>(1e30f);
    const es::simd_mask<C> none = bad | (top < sycl::bit_cast<uint32_t>(1e-30f));
    top.merge(sycl::bit_cast<uint32_t>(127.0f), none);
    es::simd<float, C> v = top.template bit_cast_view<float>();
    v *= 1.0f / 127.0f;
    es::simd<uint32_t, C> bits = v.template bit_cast_view<uint32_t>() & ~3u;
    s = bits.template bit_cast_view<float>();
    inv = 1.0f / s;
    inv.merge(0.0f, none);
    s.merge(0.0f, none);
    s.merge(sycl::bit_cast<float>(0x7fc00000u), bad);
}

// One row of 256 K; v is only read. put(j, bytes) takes the 32 bytes of 32-K block j. s: the scales as stored (p256: only s[0]).
template <Mode MO> inline constexpr int kScales = MO == Mode::p32 ? 8 : 1;
template <Mode MO, class Put>
ESIMD_INLINE void quant_row(es::simd<float, 256>& v, Put put, es::simd<float, kScales<MO>>& s, float& sx, float& off) SYCL_ESIMD_FUNCTION {
    constexpr int C = kScales<MO>;   // scales per 256 K
    constexpr int W = 256 / C;
    es::simd<uint32_t, C> top;                  // the largest |x| as bits: NaN > Inf > every number
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        es::simd<uint32_t, 32> a = 0u;
        #pragma unroll
        for (int i = 0; i < W; i += 32) {
            es::simd<float, 32> e = v.template select<32, 1>(j * W + i);
            a = es::max<uint32_t>(a, es::simd<uint32_t, 32>(e.template bit_cast_view<uint32_t>() & 0x7fffffffu));
        }
        top[j] = es::hmax<uint32_t>(a);
    }
    es::simd<float, C> inv;
    make_scales<C>(top, s, inv);
    if constexpr (MO == Mode::p32) {
        s.template select<4, 2>(1) *= -1.0f;
        inv.template select<4, 2>(1) *= -1.0f;
    }
    float ssum = 0.0f, qsum = 0.0f;
    sx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = j / (8 / C);
        // The low byte of 1.5 * 2^23 + q is q.
        es::simd<float, 32> f = esx::fma<float, 32>(es::simd<float, 32>(v.template select<32, 1>(j * 32)),
                                                  es::simd<float, 32>(float(inv[c])), es::simd<float, 32>(kBiasF));
        put(j, es::simd<int8_t, 32>(f.template bit_cast_view<int8_t>().template select<32, 4>(0)));
        f -= kBiasF;
        const float sum = es::reduce<float>(f, std::plus<>());   // integers: exact
        if constexpr (MO == Mode::p32) {
            sx = esx::fma<float, 1>(es::simd<float, 1>(float(s[j])), es::simd<float, 1>(sum), es::simd<float, 1>(sx))[0];
            ssum += float(s[j]);
        } else {
            qsum += sum;
        }
    }
    if constexpr (MO == Mode::p32) off = ssum * -kBiasF;
    else sx = float(s[0]) * qsum;
}

// One record. load(row) returns the 256 floats of a row below M; the rows from M on become zero.
template <Mode MO, class Load>
ESIMD_INLINE void quant_record(uint8_t* rec, int row0, int M, Load load) SYCL_ESIMD_FUNCTION {
    constexpr auto al = es::properties{es::alignment<64>};
    es::simd<int8_t, 2048> y = int8_t(0);            // [32-K block][row][32]
    es::simd<float, (kRec<MO> - kRecX) / 4> aux = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (row0 + r < M) {
            es::simd<float, 256> v = load(row0 + r);
            es::simd<float, kScales<MO>> s;
            float sx, off;
            quant_row<MO>(v, [&](int j, es::simd<int8_t, 32> q) SYCL_ESIMD_FUNCTION { y.template select<32, 1>((j * 8 + r) * 32) = q; }, s, sx, off);
            if constexpr (MO == Mode::p32) {
                aux.template select<8, 8>(r) = s;
                aux[64 + r] = sx;
                aux[72 + r] = off;
            } else {
                aux[r] = s[0];
                aux[8 + r] = sx;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        es::block_store<int8_t, 256>(reinterpret_cast<int8_t*>(rec) + j * 256,
                                     es::simd<int8_t, 256>(y.template select<256, 1>(j * 256)), al);
    float* const tail = reinterpret_cast<float*>(rec + kRecX);
    if constexpr (MO == Mode::p32) {
        es::block_store<float, 64>(tail, es::simd<float, 64>(aux.template select<64, 1>(0)), al);
        es::block_store<float, 16>(tail + 64, es::simd<float, 16>(aux.template select<16, 1>(64)), al);
    } else {
        es::block_store<float, 16>(tail, aux, al);
    }
}

template <Mode MO>
struct QuantKernel : Props {
    const float* x;
    uint8_t* out;
    int M, K, mtiles;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int b = int(it.get_global_id(0)), mt = int(it.get_global_id(1));
        quant_record<MO>(out + (size_t(b) * mtiles + mt) * kRec<MO>, mt * 8, M, [&](int row) SYCL_ESIMD_FUNCTION {
            constexpr auto al = es::properties{es::alignment<64>};
            const float* src = x + size_t(row) * K + size_t(b) * 256;
            es::simd<float, 256> v;
            v.template select<128, 1>(0) = es::block_load<float, 128>(src, al);
            v.template select<128, 1>(128) = es::block_load<float, 128>(src + 128, al);
            return v;
        });
    }
};

// The same records from threads that hold 256 K of one row each.
template <Mode MO>
struct RowRecords {
    uint8_t* out;
    int mtiles;
    static constexpr int kAux = MO == Mode::p32 ? 10 : 2;   // FP32 values of a row behind the bytes
    // Row r of a record: its 32 bytes in each of the eight 32-K blocks, and its aux values.
    static ESIMD_INLINE void put_row(uint8_t* rec, int r, es::simd<int8_t, 256> y, es::simd<float, 16> aux) SYCL_ESIMD_FUNCTION {
        esx::lsc_store_2d<int8_t, 32, 8>(reinterpret_cast<int8_t*>(rec), 255u, 7u, 255u, r * 32, 0, y);
        es::simd<uint32_t, 16> at(uint32_t(r) * 4u, 32u);   // p32: [8 blocks][8 rows], sum(x), offset. p256: scale, sum(x)
        es::simd_mask<16> on = es::simd<uint32_t, 16>(0u, 1u) < uint32_t(kAux);
        es::scatter<float, 16>(reinterpret_cast<float*>(rec + kRecX), at, aux, on);
    }
    ESIMD_INLINE void operator()(es::simd<float, 256>& v, int m, int b, int M) const SYCL_ESIMD_FUNCTION {
        uint8_t* rec = out + (size_t(b) * mtiles + m / 8) * kRec<MO>;
        {
            es::simd<int8_t, 256> y;
            es::simd<float, 16> aux = 0.0f;
            es::simd<float, kScales<MO>> s;
            float sx, off;
            quant_row<MO>(v, [&](int j, es::simd<int8_t, 32> q) SYCL_ESIMD_FUNCTION { y.template select<32, 1>(j * 32) = q; }, s, sx, off);
            if constexpr (MO == Mode::p32) {
                aux.template select<8, 1>(0) = s;
                aux[8] = sx;
                aux[9] = off;
            } else {
                aux[0] = s[0];
                aux[1] = sx;
            }
            // Rows of other work-groups share the record, but no byte.
            put_row(rec, m & 7, y, aux);
        }
        if (m + 1 < M) return;
        // The last row also clears the rows behind it, up to pad_rows(M).
        #pragma unroll 1
        for (int r = (m & 7) + 1; r < 8; ++r) put_row(rec, r, int8_t(0), 0.0f);
        #pragma unroll 1
        for (int mt = m / 8 + 1; mt < mtiles; ++mt) {
            rec += kRec<MO>;
            // Correct but slow, 50 us per tile on a B70 (73 us with 64-byte stores): see full_tiles().
            constexpr auto al = es::properties{es::alignment<64>};
            uint32_t* const p = reinterpret_cast<uint32_t*>(rec);
            const es::simd<uint32_t, 64> zero = 0u;
            #pragma unroll
            for (size_t o = 0; o < kRec<MO> / 256 * 64; o += 64) es::block_store<uint32_t, 64>(p + o, zero, al);
            es::block_store<uint32_t, 16>(p + kRec<MO> / 4 - 16, es::simd<uint32_t, 16>(0u), al);
        }
    }
};

// sycl::exp of the SIMT kernels, bit for bit (es::exp is not); from qwen4_df2_fast.hpp.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_simt(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> log2e = sycl::bit_cast<float>(0x3FB8AA3Bu);
    const es::simd<float, N> ln2hi = sycl::bit_cast<float>(0xBF317200u);
    const es::simd<float, N> ln2lo = sycl::bit_cast<float>(0xB5BFBE8Eu);
    const es::simd<float, N> w = es::trunc<float>(es::simd<float, N>(x * log2e));
    const es::simd<float, N> f = esx::fma(w, ln2lo, esx::fma(w, ln2hi, x));
    es::simd<float, N> r = es::exp2(w) * es::exp2(es::simd<float, N>(f * log2e));
    r.merge(es::simd<float, N>(0.0f), x < sycl::bit_cast<float>(0xC2D20000u));
    r.merge(es::simd<float, N>(INFINITY), x > sycl::bit_cast<float>(0x42D20000u));
    return r;
}

// launch_mul_sigmoid_gate and QuantKernel in one launch: the records of x * sigmoid(gate), and x keeps its old values.
// BY_ROW: a thread per row and 256 K. Otherwise one per record, as in QuantKernel.
template <Mode MO, bool BY_ROW>
struct AttnGateQuantKernel : Props {
    const float *x, *gate;
    uint8_t* out;
    int M, K, mtiles;
    ESIMD_INLINE es::simd<float, 256> gated(int row, int b) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t at = size_t(row) * K + size_t(b) * 256;
        es::simd<float, 256> v, g;
        #pragma unroll
        for (int i = 0; i < 256; i += 128) {
            v.template select<128, 1>(i) = es::block_load<float, 128>(x + at + i, al);
            g.template select<128, 1>(i) = es::block_load<float, 128>(gate + at + i, al);
        }
        #pragma unroll
        for (int i = 0; i < 256; i += 64) {
            const es::simd<float, 64> den = 1.0f + exp_simt<64>(es::simd<float, 64>(-g.template select<64, 1>(i)));
            v.template select<64, 1>(i) *= es::div_ieee(es::simd<float, 64>(1.0f), den);
        }
        return v;
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int b = int(it.get_global_id(0)), i = int(it.get_global_id(1));   // i: row or tile of 8
        if constexpr (BY_ROW) {
            es::simd<float, 256> v = gated(i, b);
            RowRecords<MO>{out, mtiles}(v, i, b, M);
        } else {
            quant_record<MO>(out + (size_t(b) * mtiles + i) * kRec<MO>, i * 8, M, [&](int row) SYCL_ESIMD_FUNCTION { return gated(row, b); });
        }
    }
};
// A row per thread wins while the rows do not fill the card, a tile per thread above. Neither beats two launches for a few
// rows with empty tiles.
inline constexpr int kGateByRow = 128;
inline constexpr bool gate_by_row(int M) noexcept { return M <= kGateByRow && full_tiles(M); }
inline constexpr bool gate_quant_pays(int M) noexcept { return M > kGateByRow || full_tiles(M); }

// ---------------------------------------------------------------------------------------------------------------------
// One 256-K block: MT tiles of 8 rows against 16 columns of NP matrices.
// ---------------------------------------------------------------------------------------------------------------------
struct Head {   // d and neg_min of 16 columns
    es::simd<float, 16> d, neg;
};
// How the split kernels read the weights. The graph runs `streaming`; test_muse_1x_w1f_gpu.cpp times the others.
//   ahead     streaming, and the words of the next 64-K group are on their way to registers during the products of this one
enum class Read { streaming, plain, cached, uncached, ahead };
template <Read R>
ESIMD_INLINE Words load_words(const Tile* t, int grp) SYCL_ESIMD_FUNCTION {
    using hint = esx::cache_hint;
    const auto at = [&]<hint L1, hint L2>() SYCL_ESIMD_FUNCTION -> Words {
        return esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false, L1, L2>(&t->q[0][0], 127u, 15u, 127u, grp * 8, 0);
    };
    if constexpr (R == Read::plain) return at.template operator()<hint::none, hint::none>();
    else if constexpr (R == Read::cached) return at.template operator()<hint::cached, hint::cached>();
    else if constexpr (R == Read::uncached) return at.template operator()<hint::uncached, hint::cached>();
    else return vnni::load_q_grp_2d<true>(t, grp);
}
// Weights from the tiles themselves. Every byte is read once per launch, so nothing is kept in L1.
template <int NP, Read R = Read::streaming>
struct TileSource {
    static constexpr Read kRead = R;
    const Tile *t0, *t1;
    ESIMD_INLINE const Tile* at(int p) const SYCL_ESIMD_FUNCTION { return NP == 2 && p ? t1 : t0; }
    ESIMD_INLINE Words words(int p, int grp) const SYCL_ESIMD_FUNCTION { return load_words<R>(at(p), grp); }
    ESIMD_INLINE Head head(int p) const SYCL_ESIMD_FUNCTION {
        es::simd<float, 32> h = es::block_load<float, 32>(at(p)->d, es::properties{es::alignment<64>});
        return {h.template select<16, 1>(0), h.template select<16, 1>(16)};
    }
};
// Weights staged in SLM at base + p * kTileBytes: the head, then the transposed words of the four 64-K groups.
struct SlmSource {
    static constexpr Read kRead = Read::plain;
    uint32_t base;
    ESIMD_INLINE Words words(int p, int grp) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const uint32_t o = base + uint32_t(p * vnni::kTileBytes + 128 + grp * 512);
        Words w;
        w.template select<64, 1>(0) = es::slm_block_load<uint32_t, 64>(o, al);
        w.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(o + 256u, al);
        return w;
    }
    ESIMD_INLINE Head head(int p) const SYCL_ESIMD_FUNCTION {
        es::simd<float, 32> h = es::slm_block_load<float, 32>(base + uint32_t(p * vnni::kTileBytes),
                                                                   es::properties{es::alignment<64>});
        return {h.template select<16, 1>(0), h.template select<16, 1>(16)};
    }
};

ESIMD_INLINE es::simd<int8_t, 512> nibbles(Words raw, int h) SYCL_ESIMD_FUNCTION {
    Words w = h ? Words((raw >> 4) & 0x0f0f0f0fu) : Words(raw & 0x0f0f0f0fu);
    return w.template bit_cast_view<int8_t>();
}

// EXACT (p32 only): the bias leaves with every 32 K, straight into the total; no block sums. The one-operation form needs
// a block sum besides every total, and with the start value and the result of the DPAS only two of them fit 128 registers.
// PART: records of kRecPartP32 bytes.
template <Mode MO, bool EXACT, int MT, int NP, bool PART = false, class Source>
ESIMD_INLINE void add_block(Acc (&tot)[NP][MT], const uint8_t* rec, const Source& src) SYCL_ESIMD_FUNCTION {
    constexpr auto al = es::properties{es::alignment<64>};
    constexpr bool P32 = MO == Mode::p32;
    constexpr size_t REC = PART ? kRecPartP32 : kRec<MO>;
    static_assert(P32 || !EXACT);
    static_assert(!PART || (P32 && !EXACT));
    static_assert(MT * NP <= (P32 && !EXACT ? 2 : 4));
    using T = std::conditional_t<P32, float, int32_t>;
    const auto aux = [&](int i, int o) SYCL_ESIMD_FUNCTION {
        return es::block_load<float, 16>(reinterpret_cast<const float*>(rec + i * REC + kRecX) + o, al);
    };
    es::simd<float, 16> tail[MT];   // p32: sum(x), offset. p256: scale, sum(x)
    es::simd<T, 128> blk[EXACT ? 1 : NP][EXACT ? 1 : MT];
    Head head[NP];
    if constexpr (EXACT) {
        #pragma unroll
        for (int p = 0; p < NP; ++p) head[p] = src.head(p);
    }
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        if constexpr (PART) {   // sum(x) and offset, in the order and with the FMAs of quant_row
            es::simd<float, 8> sx = 0.0f, ssum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                es::simd<float, 16> sc = aux(i, j * 8), qs = aux(i, 64 + j * 8);
                #pragma unroll
                for (int k = 0; k < 16; k += 8) {
                    const es::simd<float, 8> sj = sc.template select<8, 1>(k), qj = qs.template select<8, 1>(k);
                    sx = esx::fma<float, 8>(sj, qj, sx);
                    ssum += sj;
                }
            }
            ssum *= -kBiasF;
            tail[i].template select<8, 1>(0) = sx;
            tail[i].template select<8, 1>(8) = ssum;
        } else {
            tail[i] = aux(i, P32 ? 64 : 0);
        }
        if constexpr (!EXACT) {
            #pragma unroll
            for (int p = 0; p < NP; ++p) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if constexpr (P32) blk[p][i].template select<16, 1>(r * 16) = tail[i].template replicate_w<16, 1>(8 + r);
                    else blk[p][i].template select<16, 1>(r * 16) = 0;
                }
            }
        }
    }
    constexpr bool AHEAD = Source::kRead == Read::ahead;
    Words next[AHEAD ? NP : 1];
    if constexpr (AHEAD) {
        #pragma unroll
        for (int p = 0; p < NP; ++p) next[p] = src.words(p, 0);
    }
    #pragma nounroll
    for (int grp = 0; grp < 4; ++grp) {
        Words raw[NP];
        #pragma unroll
        for (int p = 0; p < NP; ++p) {
            if constexpr (AHEAD) {
                raw[p] = next[p];
                if (grp < 3) next[p] = src.words(p, grp + 1);
            } else {
                raw[p] = src.words(p, grp);
            }
        }
        es::simd<float, 16> s[MT];
        if constexpr (P32) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) s[i] = aux(i, grp * 16);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<int8_t, 256> a[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                a[i] = es::block_load<int8_t, 256>(reinterpret_cast<const int8_t*>(rec + i * REC) + (grp * 2 + h) * 256, al);
            #pragma unroll
            for (int p = 0; p < NP; ++p) {
                const es::simd<int8_t, 512> w = nibbles(raw[p], h);
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if constexpr (!P32) {
                        blk[p][i] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(blk[p][i], w, a[i]);
                    } else {
                        es::simd<int32_t, 128> v = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                            es::simd<int32_t, 128>(kBias), w, a[i]);
                        es::simd<float, 128> f = v.template bit_cast_view<float>();
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const es::simd<float, 16> fr = f.template select<16, 1>(r * 16);
                            const float sr = s[i][h * 8 + r];
                            if constexpr (EXACT) {
                                const es::simd<float, 16> g = esx::fma<float, 16>(fr, es::simd<float, 16>(sr), es::simd<float, 16>(sr * -kBiasF));
                                tot[p][i].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                    g, head[p].d, es::simd<float, 16>(tot[p][i].template select<16, 1>(r * 16)));
                            } else {
                                blk[p][i].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                    fr, es::simd<float, 16>(sr), es::simd<float, 16>(blk[p][i].template select<16, 1>(r * 16)));
                            }
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < NP; ++p) {
        if constexpr (!EXACT) head[p] = src.head(p);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const es::simd<float, 16> sx = tail[i].template replicate_w<16, 1>(P32 ? r : 8 + r);
                es::simd<float, 16> t = tot[p][i].template select<16, 1>(r * 16);
                t = esx::fma<float, 16>(head[p].neg, sx, t);
                if constexpr (!EXACT) {
                    es::simd<float, 16> v = es::simd<T, 16>(blk[p][i].template select<16, 1>(r * 16));
                    if constexpr (!P32) v *= float(tail[i][r]);
                    t = esx::fma<float, 16>(head[p].d, v, t);
                }
                tot[p][i].template select<16, 1>(r * 16) = t;
            }
        }
    }
}

template <int C>   // q4k_uniform::swiglu_value
ESIMD_INLINE es::simd<float, C> swiglu(es::simd<float, C> g, es::simd<float, C> u) SYCL_ESIMD_FUNCTION {
    return (g / (1.0f + es::exp(es::simd<float, C>(-g)))) * u;
}

// Rows m .. m + 7 of 16 columns; those from M on are not written.
ESIMD_INLINE void store_rows(float* y, int N, int M, int m, int n, Acc v) SYCL_ESIMD_FUNCTION {
    if (m + 8 <= M) {
        const unsigned w = unsigned(N) * 4u - 1u;
        esx::lsc_store_2d<float, 16, 8>(y, w, unsigned(M) - 1u, w, n, m, v);
        return;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        if (m + r < M)
            es::block_store<float, 16>(y + size_t(m + r) * N + n, es::simd<float, 16>(v.template select<16, 1>(r * 16)),
                                       es::properties{es::alignment<64>});
}

// ---------------------------------------------------------------------------------------------------------------------
// GEMM. Up to four matrices on one x, or gate (0) and up (1) of equal width. e1 .. e3: the first work-group of matrices
// 1 .. 3. Separate members, because an array indexed at run time would go to private memory.
// ---------------------------------------------------------------------------------------------------------------------
struct Args {
    const uint8_t *w0, *w1, *w2, *w3;
    float *y0, *y1, *y2, *y3;
    int n0, n1, n2, n3, e1, e2, e3;
    const uint8_t* rec;
    int K, M, mtiles;
};
struct Plane {
    const uint8_t* w;
    float* y;
    int N, g;   // g: work-group within the matrix
};
template <bool GU>
ESIMD_INLINE Plane plane(const Args& a, int g) SYCL_ESIMD_FUNCTION {
    if constexpr (GU) return {a.w0, a.y0, a.n0, g};
    if (g < a.e1) return {a.w0, a.y0, a.n0, g};
    if (g < a.e2) return {a.w1, a.y1, a.n1, g - a.e1};
    if (g < a.e3) return {a.w2, a.y2, a.n2, g - a.e2};
    return {a.w3, a.y3, a.n3, g - a.e3};
}

template <Mode MO, int MT, int KS, bool GU, Read R = Read::streaming>
struct SplitKernel : Props {
    static constexpr int NP = GU ? 2 : 1, kLocal = KS, kCols = 16;
    static constexpr uint32_t kPart = MT * 512, kSlm = KS * NP * kPart;
    static_assert(MT * NP <= 4 && kSlm <= 2048u * KS);
    Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (KS > 1) es::slm_init<kSlm>();
        constexpr auto al = es::properties{es::alignment<64>};
        const Plane pl = plane<GU>(a, int(it.get_group(0)));
        const int part = int(it.get_local_id(0)), col = pl.g * 16, blocks = a.K / 256;
        Acc tot[NP][MT];
        #pragma unroll
        for (int p = 0; p < NP; ++p) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) tot[p][i] = 0.0f;
        }
        const int end = vnni::partition_start(blocks, part + 1, KS);
        #pragma unroll 1
        for (int b = vnni::partition_start(blocks, part, KS); b < end; ++b) {
            const TileSource<NP, R> src{vnni::tile(pl.w, col, b, a.K), GU ? vnni::tile(a.w1, col, b, a.K) : nullptr};
            add_block<MO, MO == Mode::p32, MT, NP>(tot, a.rec + size_t(b) * a.mtiles * kRec<MO>, src);
        }
        if constexpr (KS == 1) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if constexpr (GU) tot[0][i] = swiglu<128>(tot[0][i], tot[1][i]);
                store_rows(pl.y, pl.N, a.M, i * 8, col, tot[0][i]);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < NP; ++p) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint32_t o = uint32_t(part * NP + p) * kPart + uint32_t(i) * 512u;
                    es::slm_block_store<float, 64>(o, es::simd<float, 64>(tot[p][i].template select<64, 1>(0)), al);
                    es::slm_block_store<float, 64>(o + 256u, es::simd<float, 64>(tot[p][i].template select<64, 1>(64)), al);
                }
            }
            es::barrier();
            const auto sum = [&](int p, int row) SYCL_ESIMD_FUNCTION {
                es::simd<float, 16> v = es::slm_block_load<float, 16>(uint32_t(p) * kPart + uint32_t(row) * 64u, al);
                #pragma unroll
                for (int k = 1; k < KS; ++k)
                    v += es::slm_block_load<float, 16>(uint32_t(k * NP + p) * kPart + uint32_t(row) * 64u, al);
                return v;
            };
            #pragma unroll 1
            for (int row = part; row < a.M; row += KS) {   // a.M <= 8 * MT
                es::simd<float, 16> v = sum(0, row);
                if constexpr (GU) v = swiglu<16>(v, sum(1, row));
                es::block_store<float, 16>(pl.y + size_t(row) * pl.N + col, v, al);
            }
        }
    }
};

// Gate / up of 17 .. 32 rows. Four sums of 8 x 16 are all a thread can hold, that is 16 rows of both matrices, so a work-group
// has two halves of KS threads: rows 0 .. 15 and 16 .. 31 of the same 16 columns. Each half is a SplitKernel<MO, 2, KS, true> with
// its own records and its own half of the SLM, and gives its bits. The halves never wait for each other before the sums over K;
// they only sit on one Xe core, so that the second one finds the weights in L1.
template <Mode MO, int KS, Read R = Read::cached>
struct SplitGateUp32Kernel : Props {
    static constexpr int NP = 2, MT = 2, kLocal = 2 * KS, kCols = 16;
    static constexpr uint32_t kPart = MT * 512, kHalf = KS * NP * kPart, kSlm = 2 * kHalf;
    static_assert(kSlm == 2048u * kLocal && kLocal <= 64);
    Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (KS > 1) es::slm_init<kSlm>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int tid = int(it.get_local_id(0)), half = tid / KS, part = tid % KS;
        const int col = int(it.get_group(0)) * 16, blocks = a.K / 256, m0 = half * 16;
        Acc tot[NP][MT];
        #pragma unroll
        for (int p = 0; p < NP; ++p) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) tot[p][i] = 0.0f;
        }
        const int end = vnni::partition_start(blocks, part + 1, KS);
        #pragma unroll 1
        for (int b = vnni::partition_start(blocks, part, KS); b < end; ++b) {
            const TileSource<NP, R> src{vnni::tile(a.w0, col, b, a.K), vnni::tile(a.w1, col, b, a.K)};
            add_block<MO, MO == Mode::p32, MT, NP>(tot, a.rec + (size_t(b) * a.mtiles + half * MT) * kRec<MO>, src);
        }
        if constexpr (KS == 1) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) store_rows(a.y0, a.n0, a.M, m0 + i * 8, col, swiglu<128>(tot[0][i], tot[1][i]));
        } else {
            const uint32_t base = uint32_t(half) * kHalf;
            #pragma unroll
            for (int p = 0; p < NP; ++p) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint32_t o = base + uint32_t(part * NP + p) * kPart + uint32_t(i) * 512u;
                    es::slm_block_store<float, 64>(o, es::simd<float, 64>(tot[p][i].template select<64, 1>(0)), al);
                    es::slm_block_store<float, 64>(o + 256u, es::simd<float, 64>(tot[p][i].template select<64, 1>(64)), al);
                }
            }
            es::barrier();
            const auto sum = [&](int p, int row) SYCL_ESIMD_FUNCTION {
                es::simd<float, 16> v = es::slm_block_load<float, 16>(base + uint32_t(p) * kPart + uint32_t(row) * 64u, al);
                #pragma unroll
                for (int k = 1; k < KS; ++k)
                    v += es::slm_block_load<float, 16>(base + uint32_t(k * NP + p) * kPart + uint32_t(row) * 64u, al);
                return v;
            };
            const int rows = std::min(16, a.M - m0);
            #pragma unroll 1
            for (int row = part; row < rows; row += KS)
                es::block_store<float, 16>(a.y0 + size_t(m0 + row) * a.n0 + col, swiglu<16>(sum(0, row), sum(1, row)), al);
        }
    }
};

// ROWS >= M rows. A thread holds four sums of 8 x 16 (p32: two): 8 MT rows of one column tile, or of gate and up.
template <Mode MO, int ROWS, bool GU>
struct TeamKernel : Props {
    static constexpr int NP = GU ? 2 : 1, MT = (MO == Mode::p32 ? 2 : 4) / NP, kCols = GU ? 16 : 32, NB = 3;
    static constexpr int kLocal = ROWS / (8 * MT) * (GU ? 1 : 2);
    static constexpr uint32_t kBuf = 2 * vnni::kTileBytes, kSlm = NB * kBuf;
    // At most 2 KB of SLM per thread, so that every hardware thread of an Xe core can be resident.
    static_assert(kLocal >= 8 && kLocal <= 64 && (kLocal & (kLocal - 1)) == 0 && kSlm <= 2048u * kLocal);
    Args a;

    // Eight 64-K groups per step, one per thread; the threads take turns.
    ESIMD_INLINE void stage(const Plane& pl, int t, int b, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const int unit = (t - b * 8) & (kLocal - 1);
        if (unit >= 8) return;
        const int c = unit >> 2, grp = unit & 3, col = pl.g * kCols + (GU ? 0 : c * 16);
        if (col >= pl.N) return;   // an odd number of column tiles: the partner thread has nothing to compute either
        const Tile* tl = vnni::tile(GU && c ? a.w1 : pl.w, col, b, a.K);
        const uint32_t o = buf + uint32_t(c * vnni::kTileBytes);
        Words w = vnni::load_q_grp_2d<false>(tl, grp);
        if (grp == 0) es::slm_block_store<float, 32>(o, es::block_load<float, 32>(tl->d, al), al);
        es::slm_block_store<uint32_t, 64>(o + 128u + uint32_t(grp) * 512u, es::simd<uint32_t, 64>(w.template select<64, 1>(0)), al);
        es::slm_block_store<uint32_t, 64>(o + 384u + uint32_t(grp) * 512u, es::simd<uint32_t, 64>(w.template select<64, 1>(64)), al);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const Plane pl = plane<GU>(a, int(it.get_group(0)));
        const int t = int(it.get_local_id(0)), c = GU ? 0 : t & 1, blocks = a.K / 256;
        const int m0 = (GU ? t : t >> 1) * MT * 8, col = pl.g * kCols + c * 16;
        const bool live = m0 < a.M && col < pl.N;   // the others still stage and meet every barrier
        Acc tot[NP][MT];
        #pragma unroll
        for (int p = 0; p < NP; ++p) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) tot[p][i] = 0.0f;
        }
        stage(pl, t, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < blocks) stage(pl, t, b + 1, uint32_t((b + 1) % NB) * kBuf);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            if (live)
                add_block<MO, false, MT, NP>(tot, a.rec + (size_t(b) * a.mtiles + m0 / 8) * kRec<MO>,
                                      SlmSource{uint32_t(b % NB) * kBuf + uint32_t(c * vnni::kTileBytes)});
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            if constexpr (GU) tot[0][i] = swiglu<128>(tot[0][i], tot[1][i]);
            store_rows(pl.y, pl.N, a.M, m0 + i * 8, col, tot[0][i]);
        }
    }
};

// TeamKernel for other work-groups: NC columns by ROWS rows, `mg` of them behind each other for M rows.
//   KP    1: every thread takes all of K. 2: two teams, each with its own buffers, take half of K and meet in SLM at the
//         end. Half as many steps in a row, but the sums over K run in two parts, so other bits.
//   PAIR  a thread takes two column tiles by half the rows, like gate / up, and reads every activation once for both.
//   GU    gate / up: a thread takes 16 columns of both matrices, like TeamKernel<..., true>.
// With KP = 1 every sum runs in the order of TeamKernel, so the bits are the same, whatever the rest.
// test_muse_1x_w1d_gpu.cpp and test_muse_1x_w1f_gpu.cpp (GU) time the others.
//   WIRE  write: gate / up of p32 leaves its result only as the records of kRecPartP32 bytes that `down` reads. A work-group
//         owns one 32-K block of them, and two threads the same eight rows. read: such records as input.
enum class Wire { none, write, read };
template <Mode MO, int ROWS, int NC, int KP = 1, bool PAIR = false, bool GU = false, Wire WIRE = Wire::none>
struct TeamTileKernel : Props {
    static constexpr int NP = PAIR || GU ? 2 : 1, MT = (MO == Mode::p32 ? 2 : 4) / NP, kCols = NC, kRows = ROWS, NB = 3;
    // CT: tiles of a buffer. CG: threads side by side, each on NP of them.
    static constexpr int CT = NC / 16 * (GU ? 2 : 1), CG = CT / NP, kPart = ROWS / (8 * MT) * CG, kLocal = kPart * KP, kUnits = 4 * CT;
    static constexpr uint32_t kBuf = CT * vnni::kTileBytes, kSum = NP * MT * 512, kSums = KP * NB * kBuf;
    static constexpr uint32_t kSlm = kSums + (KP - 1) * kPart * kSum;
    static constexpr bool kFits = kPart >= kUnits && (kPart & (kPart - 1)) == 0 && kLocal <= 64 && kSlm <= 2048u * kLocal &&
                                  kSlm <= 65536u;   // at most 2 KB of SLM per thread , as in TeamKernel
    static_assert((NC == 16 || NC == 32) && (KP == 1 || KP == 2) && (!PAIR || NC == 32) && !(PAIR && GU));
    static_assert(WIRE == Wire::none || (MO == Mode::p32 && MT == 1));
    static_assert(WIRE != Wire::write || (GU && NC == 32 && KP == 1 && CG == 2 && 2 * kPart * 32 <= int(kBuf)));
    static constexpr size_t REC = WIRE == Wire::read ? kRecPartP32 : kRec<MO>;
    Args a;
    int mg;

    // v: 16 of the 32 columns of a record's 32-K block, for its eight rows. Threads t and t ^ 1 hold the two halves. Every thread
    // of the work-group calls it. slm: two buffers that no thread reads any more.
    ESIMD_INLINE void write_part(Acc v, uint8_t* rec, int j, int t, bool live, uint32_t slm) const SYCL_ESIMD_FUNCTION {
        constexpr auto al32 = es::properties{es::alignment<32>};
        const uint32_t half_sum = slm + uint32_t(kPart) * 32u;
        const int c = t & 1;
        es::simd<uint32_t, 128> bits = v.template bit_cast_view<uint32_t>() & 0x7fffffffu;
        es::simd<uint32_t, 8> top;
        #pragma unroll
        for (int r = 0; r < 8; ++r) top[r] = es::hmax<uint32_t>(es::simd<uint32_t, 16>(bits.template select<16, 1>(r * 16)));
        es::slm_block_store<uint32_t, 8>(slm + uint32_t(t) * 32u, top, al32);
        es::barrier();
        top = es::max<uint32_t>(top, es::slm_block_load<uint32_t, 8>(slm + uint32_t(t ^ 1) * 32u, al32));
        es::simd<float, 8> s, inv, sum;
        make_scales<8>(top, s, inv);
        if (j & 1) {
            s *= -1.0f;
            inv *= -1.0f;
        }
        es::simd<int8_t, 128> y;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, 16> f = esx::fma<float, 16>(es::simd<float, 16>(v.template select<16, 1>(r * 16)),
                                                      es::simd<float, 16>(float(inv[r])), es::simd<float, 16>(kBiasF));
            y.template select<16, 1>(r * 16) = f.template bit_cast_view<int8_t>().template select<16, 4>(0);
            f -= kBiasF;
            sum[r] = es::reduce<float>(f, std::plus<>());   // integers: exact
        }
        es::slm_block_store<float, 8>(half_sum + uint32_t(t) * 32u, sum, al32);
        es::barrier();
        if (!live) return;
        // Rows of 32 bytes, two in 64: the even rows, then the odd ones.
        int8_t* const block = reinterpret_cast<int8_t*>(rec) + j * 256;
        #pragma unroll
        for (int o = 0; o < 2; ++o) {
            es::simd<int8_t, 64> rows;
            #pragma unroll
            for (int r = 0; r < 4; ++r) rows.template select<16, 1>(r * 16) = y.template select<16, 1>((2 * r + o) * 16);
            esx::lsc_store_2d<int8_t, 16, 4>(block, 63u, 3u, 63u, o * 32 + c * 16, 0, rows);
        }
        if (c) return;
        sum += es::slm_block_load<float, 8>(half_sum + uint32_t(t ^ 1) * 32u, al32);
        float* const tail = reinterpret_cast<float*>(rec + kRecX) + j * 8;
        es::block_store<float, 8>(tail, s, al32);
        es::block_store<float, 8>(tail + 64, sum, al32);
    }

    // The weights of block b, one 64-K group per thread; the threads of a part take turns.
    ESIMD_INLINE void stage(const Plane& pl, int t, int step, int b, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const int unit = (t - step * kUnits) & (kPart - 1);
        if (unit >= kUnits) return;
        const int raw_c = unit >> 2, grp = unit & 3;
        int col = pl.g * NC + (GU ? raw_c >> 1 : raw_c) * 16;
        // For PAIR=true on an odd 16-col tail, mirror tile 0 into slot 1 so add_block<...,NP=2> never reads uninitialized SLM.
        if (col >= pl.N) {
            if constexpr (PAIR) col = pl.g * NC;
            else return;
        }
        const Tile* tl = vnni::tile(GU && (raw_c & 1) ? a.w1 : pl.w, col, b, a.K);
        const uint32_t o = buf + uint32_t(raw_c * vnni::kTileBytes);
        Words w = vnni::load_q_grp_2d<false>(tl, grp);
        if (grp == 0) es::slm_block_store<float, 32>(o, es::block_load<float, 32>(tl->d, al), al);
        es::slm_block_store<uint32_t, 64>(o + 128u + uint32_t(grp) * 512u, es::simd<uint32_t, 64>(w.template select<64, 1>(0)), al);
        es::slm_block_store<uint32_t, 64>(o + 384u + uint32_t(grp) * 512u, es::simd<uint32_t, 64>(w.template select<64, 1>(64)), al);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        static_assert(kFits);
        es::slm_init<kSlm>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int g = int(it.get_group(0)), id = int(it.get_local_id(0));
        const Plane pl = plane<GU>(a, g / mg);
        const int kp = id / kPart, t = id % kPart, c = t % CG;
        const int m0 = (g % mg) * ROWS + t / CG * MT * 8, col = pl.g * NC + c * 16;
        const int blocks = a.K / 256, steps = (blocks + KP - 1) / KP, first = kp * steps, count = std::min(steps, blocks - first);
        const uint32_t base = uint32_t(kp * NB) * kBuf;
        const bool live = m0 < a.M && col < pl.N;   // the others still stage and meet every barrier
        Acc tot[NP][MT];
        #pragma unroll
        for (int p = 0; p < NP; ++p) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) tot[p][i] = 0.0f;
        }
        if (count > 0) stage(pl, t, 0, first, base);
        es::barrier();
        #pragma unroll 1
        for (int s = 0; s < steps; ++s) {   // the buffers and the split barrier of TeamKernel
            if (s + 1 < count) stage(pl, t, s + 1, first + s + 1, base + uint32_t((s + 1) % NB) * kBuf);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            if (live && s < count)
                add_block<MO, false, MT, NP, WIRE == Wire::read>(tot, a.rec + (size_t(first + s) * a.mtiles + m0 / 8) * REC,
                                             SlmSource{base + uint32_t(s % NB) * kBuf + uint32_t(c * NP * vnni::kTileBytes)});
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if constexpr (KP == 2) {
            const uint32_t o = kSums + uint32_t(t) * kSum;
            const auto at = [&](int p, int i, int half) SYCL_ESIMD_FUNCTION {
                return o + uint32_t(p * MT + i) * 512u + uint32_t(half) * 256u;
            };
            if (kp) {
                #pragma unroll
                for (int p = 0; p < NP; ++p) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                            es::slm_block_store<float, 64>(at(p, i, h), es::simd<float, 64>(tot[p][i].template select<64, 1>(h * 64)), al);
                    }
                }
            }
            es::barrier();
            if (kp) return;
            #pragma unroll
            for (int p = 0; p < NP; ++p) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        tot[p][i].template select<64, 1>(h * 64) += es::slm_block_load<float, 64>(at(p, i, h), al);
                }
            }
        }
        if constexpr (WIRE == Wire::write) {
            // The buffer after the last one was read for the last time three steps ago.
            const int block = pl.g / 8;
            uint8_t* const base = reinterpret_cast<uint8_t*>(pl.y);
            uint8_t* const rec = live ? base + (size_t(block) * a.mtiles + m0 / 8) * kRecPartP32 : base;
            write_part(swiglu<128>(tot[0][0], tot[1][0]), rec, pl.g & 7, t, live, uint32_t(steps % NB) * kBuf);
            return;
        }
        if (!live) return;
        if constexpr (GU) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) store_rows(pl.y, pl.N, a.M, m0 + i * 8, col, swiglu<128>(tot[0][i], tot[1][i]));
            return;
        }
        #pragma unroll
        for (int p = 0; p < NP; ++p) {
            if (col + p * 16 >= pl.N) continue;   // PAIR: an odd number of column tiles
            #pragma unroll
            for (int i = 0; i < MT; ++i) store_rows(pl.y, pl.N, a.M, m0 + i * 8, col + p * 16, tot[p][i]);
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launchers. The queue is in order. Weights are vnni tiles; every pointer is 64-byte aligned; scratch holds
// scratch_bytes(M, K, mode) and overlaps nothing else. The try_ forms return false before submitting anything, the void
// forms throw std::invalid_argument like the other Muse kernels. ks: threads per 16 columns up to 32 rows, 0 = select_ks.
// ---------------------------------------------------------------------------------------------------------------------
template <class Kr>
inline size_t place(Args& a) {   // fills e1 .. e3 and returns the work-groups
    const auto groups = [](int n) { return (n + Kr::kCols - 1) / Kr::kCols; };
    a.e1 = groups(a.n0);
    a.e2 = a.e1 + groups(a.n1);
    a.e3 = a.e2 + groups(a.n2);
    return size_t(a.e3 + groups(a.n3));
}
template <class Kr>
inline void submit(sycl::queue& q, Args a) {
    const size_t total = place<Kr>(a);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(total * Kr::kLocal, Kr::kLocal), Kr{{}, a}));
}
template <class Kr>   // TeamTileKernel
inline void submit_tile(sycl::queue& q, Args a) {
    const int mg = (a.M + Kr::kRows - 1) / Kr::kRows;
    const size_t total = place<Kr>(a) * size_t(mg);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(total * Kr::kLocal, Kr::kLocal), Kr{{}, a, mg}));
}
template <Mode MO, int MT, bool GU>
inline void submit_split(sycl::queue& q, const Args& a, int ks) {
    switch (ks) {
        case 8: return submit<SplitKernel<MO, MT, 8, GU>>(q, a);
        case 6: return submit<SplitKernel<MO, MT, 6, GU>>(q, a);
        case 4: return submit<SplitKernel<MO, MT, 4, GU>>(q, a);
        case 3: return submit<SplitKernel<MO, MT, 3, GU>>(q, a);
        case 2: return submit<SplitKernel<MO, MT, 2, GU>>(q, a);
        default: return submit<SplitKernel<MO, MT, 1, GU>>(q, a);
    }
}
// Requires a.M in [17, 32] (a.mtiles == 4) so half = 1 reads valid rows 16..31.
template <Mode MO>
inline void submit_gate_up32(sycl::queue& q, const Args& a, int ks) {
    if (a.M <= kSplitRowsNarrow || a.M > kSplitRows || a.mtiles != 4)
        throw std::logic_error("Muse: SplitGateUp32Kernel requires M in [17, 32] and mtiles == 4");
    switch (ks) {
        case 8: return submit<SplitGateUp32Kernel<MO, 8>>(q, a);
        case 6: return submit<SplitGateUp32Kernel<MO, 6>>(q, a);
        case 4: return submit<SplitGateUp32Kernel<MO, 4>>(q, a);
        case 3: return submit<SplitGateUp32Kernel<MO, 3>>(q, a);
        case 2: return submit<SplitGateUp32Kernel<MO, 2>>(q, a);
        default: return submit<SplitGateUp32Kernel<MO, 1>>(q, a);
    }
}
template <Mode MO, bool GU>
inline void gemm(sycl::queue& q, const Args& a, int ks, [[maybe_unused]] Team team) {
    if (!ks) {
        const int width = a.n0 + a.n1 + a.n2 + a.n3;
        ks = a.M <= kSplitRowsNarrow ? select_ks(width, a.K) : wide_ks(width, a.K, MO, GU);
    }
    if (a.M <= 8) return submit_split<MO, 1, GU>(q, a, ks);
    if (a.M <= kSplitRowsNarrow) return submit_split<MO, 2, GU>(q, a, ks);
    if (a.M <= kSplitRows) {
        if constexpr (GU) return submit_gate_up32<MO>(q, a, ks);
        else return submit_split<MO, 4, GU>(q, a, ks);
    }
    if constexpr (MO == Mode::p32)
        if (a.M <= 64) return submit<TeamKernel<MO, 64, GU>>(q, a);
    if constexpr (GU && MO == Mode::p256)
        if (team == Team::balanced && a.M > 256) return submit_tile<TeamTileKernel<MO, 512, 32, 1, false, true>>(q, a);
    if constexpr (!GU)
        if (team == Team::balanced && a.M >= kBalancedMinRows) {
            const bool pair_ok = (a.n0 % 32 == 0) && (a.n1 % 32 == 0) && (a.n2 % 32 == 0) && (a.n3 % 32 == 0);
            // Measured Card-0 PICK winners (all 0 spills, 256-row tiles win on L2 reuse even at M=512).
            if constexpr (MO == Mode::p256) {
                if (pair_ok && a.K >= 6656) return submit_tile<TeamTileKernel<MO, 256, 32, 2, true>>(q, a);
                if (pair_ok) return submit_tile<TeamTileKernel<MO, 256, 32, 1, true>>(q, a);
            } else {
                // KP = 1, the bits of TeamKernel: two parts of K moved the greedy text of Balanced (wave 1D).
                if (pair_ok && a.K >= 16384) return submit_tile<TeamTileKernel<MO, 256, 32, 1, true>>(q, a);
            }
            return submit_tile<TeamTileKernel<MO, 256, 16>>(q, a);
        }
    if (a.M <= 128) submit<TeamKernel<MO, 128, GU>>(q, a);
    else if (a.M <= 256) submit<TeamKernel<MO, 256, GU>>(q, a);
    else submit<TeamKernel<MO, 512, GU>>(q, a);
}
template <bool GU>
inline void launch(sycl::queue& q, const Args& a, Mode mode, int ks, Team team = Team::whole) {
    if (mode == Mode::p32) gemm<Mode::p32, GU>(q, a, ks, team);
    else gemm<Mode::p256, GU>(q, a, ks, team);
}
inline void launch_quant(sycl::queue& q, const float* x, void* scratch, int M, int K, Mode mode) {
    const int mtiles = pad_rows(M) / 8;
    const sycl::nd_range<2> grid({size_t(K / 256), size_t(mtiles)}, {1, 1});
    auto* out = static_cast<uint8_t*>(scratch);
    if (mode == Mode::p32) ::b70::prof_emit(q.parallel_for(grid, QuantKernel<Mode::p32>{{}, x, out, M, K, mtiles}));
    else ::b70::prof_emit(q.parallel_for(grid, QuantKernel<Mode::p256>{{}, x, out, M, K, mtiles}));
}

// The records of x * sigmoid(gate), as launch_mul_sigmoid_gate and try_quant_act leave them. x is not written: only for a
// caller that reads the scratch alone afterwards.
inline bool attn_gate_quant_ok(const float* x, const float* gate, const void* scratch, size_t cap, int M, int K, Mode mode) noexcept {
    return quant_ok(x, scratch, cap, M, K, mode, false) && quant_ok(gate, scratch, cap, M, K, mode, false);
}
template <Mode MO>
inline void launch_attn_gate_quant(sycl::queue& q, const float* x, const float* gate, void* scratch, int M, int K, bool by_row) {
    const int mtiles = pad_rows(M) / 8;
    auto* const out = static_cast<uint8_t*>(scratch);
    const sycl::nd_range<2> grid({size_t(K / 256), size_t(by_row ? M : mtiles)}, {1, 1});
    if (by_row) ::b70::prof_emit(q.parallel_for(grid, AttnGateQuantKernel<MO, true>{{}, x, gate, out, M, K, mtiles}));
    else ::b70::prof_emit(q.parallel_for(grid, AttnGateQuantKernel<MO, false>{{}, x, gate, out, M, K, mtiles}));
}
[[nodiscard]] inline bool try_attn_gate_quant(sycl::queue& q, const float* x, const float* gate, void* scratch, size_t cap,
                                              int M, int K, Mode mode) {
    if (!q.is_in_order() || !attn_gate_quant_ok(x, gate, scratch, cap, M, K, mode)) return false;
    if (mode == Mode::p32) launch_attn_gate_quant<Mode::p32>(q, x, gate, scratch, M, K, gate_by_row(M));
    else launch_attn_gate_quant<Mode::p256>(q, x, gate, scratch, M, K, gate_by_row(M));
    return true;
}

[[nodiscard]] inline bool try_quant_act(sycl::queue& q, const float* x, void* scratch, size_t cap, int M, int K, Mode mode,
                                        bool same_input = false) {
    if (!q.is_in_order() || !quant_ok(x, scratch, cap, M, K, mode, same_input)) return false;
    if (!same_input) launch_quant(q, x, scratch, M, K, mode);
    return true;
}

// y [M, N] = x [M, K] . W^T
[[nodiscard]] inline bool try_project(sycl::queue& q, const uint8_t* w, const float* x, void* scratch, size_t cap, float* y,
                                      int N, int K, int M, Mode mode, bool same_input = false, int ks = 0,
                                      Team team = Team::whole) {
    if (!q.is_in_order() || !project_ok(w, x, scratch, cap, y, N, K, M, mode, same_input, ks)) return false;
    if (!same_input) launch_quant(q, x, scratch, M, K, mode);
    launch<false>(q, Args{w, nullptr, nullptr, nullptr, y, nullptr, nullptr, nullptr, N, 0, 0, 0, 0, 0, 0,
                          static_cast<const uint8_t*>(scratch), K, M, pad_rows(M) / 8}, mode, ks, team);
    return true;
}

// Four matrices (Q, K, V, attention gate) on one x and one quantization.
[[nodiscard]] inline bool try_project4(sycl::queue& q, const uint8_t* const (&w)[4], const float* x, void* scratch,
                                       size_t cap, float* const (&y)[4], const int (&n)[4], int K, int M, Mode mode,
                                       bool same_input = false, int ks = 0, Team team = Team::whole) {
    if (!q.is_in_order() || !project4_ok(w, x, scratch, cap, y, n, K, M, mode, same_input, ks)) return false;
    if (!same_input) launch_quant(q, x, scratch, M, K, mode);
    launch<false>(q, Args{w[0], w[1], w[2], w[3], y[0], y[1], y[2], y[3], n[0], n[1], n[2], n[3], 0, 0, 0,
                          static_cast<const uint8_t*>(scratch), K, M, pad_rows(M) / 8}, mode, ks, team);
    return true;
}

// Two matrices on one x: one quantization and one launch with the bits of two try_project calls.
[[nodiscard]] inline bool try_project2(sycl::queue& q, const uint8_t* const (&w)[2], const float* x, void* scratch,
                                       size_t cap, float* const (&y)[2], const int (&n)[2], int K, int M, Mode mode,
                                       bool same_input = false, Team team = Team::whole) {
    if (!q.is_in_order() || !project2_ok(w, x, scratch, cap, y, n, K, M, mode, same_input, team)) return false;
    if (!same_input) launch_quant(q, x, scratch, M, K, mode);
    launch<false>(q, Args{w[0], w[1], nullptr, nullptr, y[0], y[1], nullptr, nullptr, n[0], n[1], 0, 0, 0, 0, 0,
                          static_cast<const uint8_t*>(scratch), K, M, pad_rows(M) / 8}, mode, split_rows(M, false) ? select_ks(n[0] + n[1], K) : 0, team);
    return true;
}

// Three matrices (Q, K, V) on one x: one quantization and one launch with the bits of three try_project calls. With ks = 0
// and up to 32 rows, false also when those calls would split K differently.
[[nodiscard]] inline bool try_project3(sycl::queue& q, const uint8_t* const (&w)[3], const float* x, void* scratch,
                                       size_t cap, float* const (&y)[3], const int (&n)[3], int K, int M, Mode mode,
                                       bool same_input = false, int ks = 0, Team team = Team::whole) {
    if (!q.is_in_order() || !project3_ok(w, x, scratch, cap, y, n, K, M, mode, same_input, ks)) return false;
    if (!same_input) launch_quant(q, x, scratch, M, K, mode);
    launch<false>(q, Args{w[0], w[1], w[2], nullptr, y[0], y[1], y[2], nullptr, n[0], n[1], n[2], 0, 0, 0, 0,
                          static_cast<const uint8_t*>(scratch), K, M, pad_rows(M) / 8}, mode, ks ? ks : project3_ks(n, K), team);
    return true;
}

// y [M, N] = SiLU(x . G^T) * (x . U^T)
[[nodiscard]] inline bool try_gate_up_swiglu(sycl::queue& q, const uint8_t* g, const uint8_t* u, const float* x, void* scratch,
                                             size_t cap, float* y, int N, int K, int M, Mode mode, bool same_input = false,
                                             int ks = 0, Team team = Team::whole) {
    if (!q.is_in_order() || !gate_up_ok(g, u, x, scratch, cap, y, N, K, M, mode, same_input, ks)) return false;
    if (!same_input) launch_quant(q, x, scratch, M, K, mode);
    launch<true>(q, Args{g, u, nullptr, nullptr, y, nullptr, nullptr, nullptr, N, 0, 0, 0, 0, 0, 0,
                         static_cast<const uint8_t*>(scratch), K, M, pad_rows(M) / 8}, mode, ks, team);
    return true;
}

// SiLU(gate) * up and `down` in two launches, without the FP32 values and the quantizer between them. p32 and Team::balanced:
// the bits of try_gate_up_swiglu and try_project. a.rec holds the records of x; a.part ends up with the ones in between.
[[nodiscard]] inline bool try_direct_ff(sycl::queue& q, const DirectFf& a) {
    if (!q.is_in_order() || !direct_ff_ok(a)) return false;
    const int mtiles = a.M / 8;
    submit_tile<TeamTileKernel<Mode::p32, 256, 32, 1, false, true, Wire::write>>(
        q, Args{a.g, a.u, nullptr, nullptr, static_cast<float*>(a.part), nullptr, nullptr, nullptr, a.ff, 0, 0, 0, 0, 0, 0,
                static_cast<const uint8_t*>(a.rec), a.K, a.M, mtiles});
    submit_tile<TeamTileKernel<Mode::p32, 256, 32, 1, true, false, Wire::read>>(
        q, Args{a.d, nullptr, nullptr, nullptr, a.y, nullptr, nullptr, nullptr, a.N, 0, 0, 0, 0, 0, 0,
                static_cast<const uint8_t*>(a.part), a.ff, a.M, mtiles});
    return true;
}

inline void quant_act_p32(sycl::queue& q, const float* x, void* scratch, size_t cap, int M, int K, bool same_input = false) {
    if (!try_quant_act(q, x, scratch, cap, M, K, Mode::p32, same_input))
        throw std::invalid_argument("Muse int8 quant_act_p32: shape, pointer or scratch");
}
inline void quant_act_p256(sycl::queue& q, const float* x, void* scratch, size_t cap, int M, int K, bool same_input = false) {
    if (!try_quant_act(q, x, scratch, cap, M, K, Mode::p256, same_input))
        throw std::invalid_argument("Muse int8 quant_act_p256: shape, pointer or scratch");
}
inline void project(sycl::queue& q, const uint8_t* w, const float* x, void* scratch, size_t cap, float* y, int N, int K, int M,
                    Mode mode, bool same_input = false, int ks = 0) {
    if (!try_project(q, w, x, scratch, cap, y, N, K, M, mode, same_input, ks))
        throw std::invalid_argument("Muse int8 project: shape, pointer or scratch");
}
inline void project4(sycl::queue& q, const uint8_t* const (&w)[4], const float* x, void* scratch, size_t cap,
                     float* const (&y)[4], const int (&n)[4], int K, int M, Mode mode, bool same_input = false, int ks = 0) {
    if (!try_project4(q, w, x, scratch, cap, y, n, K, M, mode, same_input, ks))
        throw std::invalid_argument("Muse int8 project4: shape, pointer or scratch");
}
inline void gate_up_swiglu(sycl::queue& q, const uint8_t* g, const uint8_t* u, const float* x, void* scratch, size_t cap,
                           float* y, int N, int K, int M, Mode mode, bool same_input = false, int ks = 0) {
    if (!try_gate_up_swiglu(q, g, u, x, scratch, cap, y, N, K, M, mode, same_input, ks))
        throw std::invalid_argument("Muse int8 gate_up_swiglu: shape, pointer or scratch");
}
#endif

} // namespace b70::muse::i8fast
