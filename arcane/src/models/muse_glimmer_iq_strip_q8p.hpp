#pragma once
// Wave-2AP, v2 in Wave-2AQ, v3 in Wave-2AR: prompt chunks on the permuted I-quant, Q2_0, Q3_K and Q2_K matrices of Muse Glimmer 1.5 with 8-bit DPAS,
// y[M, N] = W[N, K] x[M, K].
//
// DpasKernel of muse_glimmer_iquant_fast.hpp decodes every weight once per 16 (32) rows of x and reads x as FP32. Here x is rounded to int8
// once, and the weights go through a strip in L2, up to 2048 rows by a part of K at a time:
//
//   QuantKernel          x -> int8 [M, K] and one FP32 scale per row and 32 K (p32) or, QuantKernel256, 256 K (p256). Once, for all of K, and
//                        for all matrices that share x and the arithmetic (ActKey)
//   UnpackKernel<T>      rows n0 .. n0 + n and k0 .. k0 + k of W -> int8 [n, k] and FP32 scales. Every weight is decoded once, whatever M is
//   StripQ8pTeamKernel   y[:, n0 .. n0 + n] from the two, in place with the pitch of y. k0 = 0 writes it, the later parts of K read it and go
//                        on with the sum. The order of every sum is that of one part, so the bits do not depend on the parts
//
// LOSSY: never for Lossless. x is always rounded. Weights are exact, codes times scale with nothing rounded, but for those that chain_all rounds
// (below):
//
//   IQ3_S 1 .. 15, IQ3_XXS 4 .. 62, IQ2_* 8 / 25 / 43, all with a sign, IQ4_XS -127 .. 113, Q2_0 -1 .. 2      the values of the grids
//   IQ1_S, IQ1_M   v +- 0.125 with v = -1, 0, 1: eight times that is one of -9, -7, -1, 1, 7, 9, and the scale has the 1 / 8
//   Q3_K           d * (s - 32) * q, s - 32 = -32 .. 31, q = -4 .. 3: the code is (32 - s) * q = -128 .. 124 and the scale is -d. The other
//                  sign would not do: -32 * -4 is 128
//   Q2_K           d * s * q - dmin * m, s and m = 0 .. 15, q = 0 .. 3: the code is s * q = 0 .. 45 and the scale is d. The mins take the sums of x
//                  over 16 K, which QuantKernel256 leaves beside the codes. p256 only: p32 refuses it, and the caller goes on with DpasKernel
//   IQ2_S, IQ2_XS, IQ1_M have a scale per 16 K whose ratio to the next does not fit a code. In p32 their strips hold one per 16 K, and the 32 K of
//                  a DPAS take two of them, each with half of the weights zero (two_scales)
//
// Which type takes which sum over 256 K (Math, math_of()). Without chain_all this is Hybrid-B of Wave-2AQ:
//   p32     all I-quants and Q2_0: acc += s * (d * dot) in FP32 for every DPAS, two FMAs per row. Wave-2AP, unchanged
//   chain   Q3_K, p256. One d per 256 K, so the eight DPAS add up by themselves, and FP32 comes once per 256 K
//   mins    Q2_K, p256. chain, and one more DPAS per 256 K for the mins
// p256 rounds x coarser, since the largest of 256 x sets the step: about twice the relL2 of p32 for gaussian x (1.2e-2, not 6.3e-3). So only the
// types with a single d per 256 K take it, whose GEMM it rids of nearly all FP32 work: Q3_K gains 1.35x to 1.44x over p32, Q2_K 2.8x to 3.3x over
// DpasKernel (512 rows, warm). I-quants have a scale per 32 K or 16 K and need a multiplication per DPAS in any case. p256 with integer factors was
// tried for them: IQ2_S fell to 0.88x - 0.95x of p32, the others gained 0 to 5%, for twice the error. Q2_0 has four d in 256 K.
//
// chain_all (Wave-2AR): I-quants and Q2_0 take chain too, with the GEMM of Q3_K as it is. UnpackKernel gives the 256 K of a row one FP32 unit and
// rounds the WEIGHTS to multiples of it: code = grid value * scale * inv, |code| <= 127, unit = d / inv (Codes::requant()). This is a second loss, on
// top of that of x. inv is 1, and the weights stay exact, where the largest scale of the 256 K lets all products fit a code: 9 s <= 127 for IQ1_S and
// IQ1_M, 15 s <= 127 for IQ3_S. All matrices are p256 then, so those of a group share one rounded x whatever their types are.
//
// Scale planes are [block of K][row], not [row][block]: 16 rows are one cache line for the writer and for the reader. Codes lie as DPAS takes them, in
// VNNI blocks of 16 rows x 32 K (code_at()): neither side transposes anything.
// UnpackKernel (Wave-2AS) packs codes directly into VNNI dwords: integer/pair-LUT for Q3_K/Q2_K/Q2_0/IQ1_*/IQ4_XS, FP16 SLM grids for IQ3_*/IQ2_*.
// No memory of its own: the caller lends dead buffers (Room), and plan() refuses what does not fit or overlaps. No switches are read here.
// gemm_v2 (Wave-2AT): other strips and one more GEMM for `chain`, with the same bits. See pick_split_v2() and test_muse_2at_strip_gemm_gpu.cpp.
// Kernels: 11 UnpackKernel, 2 QuantKernel, 5 StripQ8pTeamKernel, one of them for gemm_v2. Without that one, four more than Wave-2AP: QuantKernel256, UnpackKernel<Q2_K>, chain and mins. None
// more for chain_all, which UnpackKernel is told at run time.
#include "muse_glimmer_iquant_fast.hpp"
#include "muse_glimmer_k23_fast.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace b70::muse::iqstrip {

inline constexpr int kMinRows = 256;       // default of Request::min_m. 188 rows lost to DpasKernel on every shape (0.44 - 0.90x)
inline constexpr int kMaxRows = 4096;      // of x
inline constexpr int kMaxK = 32768, kMaxN = 1 << 20;
inline constexpr int kMaxChunk = 2048;     // rows of W per strip: with 512 rows of x a thread for each of the 2048 places of the card
inline constexpr int kMinChunk = 128;      // smaller strips cost more in launches than they save, unless the matrix has no more rows
inline constexpr int kMinPart = 2048;      // K per strip, unless the matrix has less
inline constexpr int kCores = 32;
// What one GEMM launch touches: its strip, its part of the rounded x and its columns of y. L2 has 24 MiB, but the packed weights of the next
// strip and the other parts of x pass through it too. v1 let strip and x alone have 23.5 MiB: `down` fell from 68 to 33 TOPS.
inline constexpr size_t kL2Set = size_t(14) << 20;

inline constexpr bool is_k23(uint32_t t) noexcept { return t == GGML_Q3_K || t == GGML_Q2_K; }
// How the sum over 256 K is made, see above. Q2_K has no p32: supported_type() refuses it there.
enum class Math { p32, chain, mins };
// use_p32 goes before chain_all.
inline constexpr Math math_of(uint32_t t, bool use_p32 = true, bool chain_all = false) noexcept {
    if (t == GGML_Q2_K) return Math::mins;
    if (use_p32) return Math::p32;
    return chain_all || t == GGML_Q3_K ? Math::chain : Math::p32;
}
static_assert(math_of(GGML_IQ3_S, false) == Math::p32 && math_of(GGML_IQ2_S, false) == Math::p32 && math_of(GGML_Q2_0, false) == Math::p32 &&
              math_of(GGML_Q3_K, false) == Math::chain && math_of(GGML_Q3_K, true) == Math::p32 && math_of(GGML_Q2_K, false) == Math::mins);
static_assert(math_of(GGML_IQ3_S, false, true) == Math::chain && math_of(GGML_Q2_0, false, true) == Math::chain && math_of(GGML_Q3_K, false, true) == Math::chain &&
              math_of(GGML_Q2_K, false, true) == Math::mins && math_of(GGML_IQ3_S, true, true) == Math::p32);
inline constexpr bool supported_type(uint32_t t, bool use_p32 = true) noexcept {
    return iqfast::supported_type(t) || t == GGML_Q3_K || (t == GGML_Q2_K && !use_p32);
}
// Two scales per 32 K.
inline constexpr bool two_scales(uint32_t t) noexcept { return t == GGML_IQ2_S || t == GGML_IQ2_XS || t == GGML_IQ1_M; }
// The largest |v| of what a decoder of iqfast makes of the grid of a type, times 8 for IQ1_S and IQ1_M (v +- 0.125).
inline constexpr bool in_eighths(uint32_t t) noexcept { return t == GGML_IQ1_S || t == GGML_IQ1_M; }
inline constexpr int max_value(uint32_t t) noexcept {
    switch (t) {
        case GGML_IQ3_S:   return 15;
        case GGML_IQ3_XXS: return 62;
        case GGML_IQ2_S:
        case GGML_IQ2_XS:
        case GGML_IQ2_XXS: return 43;
        case GGML_IQ1_S:
        case GGML_IQ1_M:   return 9;
        case GGML_Q2_0:    return 2;
        default:           return 127;   // IQ4_XS
    }
}
template <class Grid>
inline constexpr int max_of_grid(const Grid& g) noexcept {
    int most = 0;
    for (const auto v : g)
        for (size_t j = 0; j < sizeof(v); ++j) most = std::max(most, int(v >> (8 * j) & 255u));
    return most;
}
static_assert(max_of_grid(iquant_detail::iq3s_grid) == max_value(GGML_IQ3_S) && max_of_grid(iquant_detail::iq3xxs_grid) == max_value(GGML_IQ3_XXS) &&
              max_of_grid(iquant_detail::iq2s_grid) == max_value(GGML_IQ2_S) && max_of_grid(iquant_detail::iq2xs_grid) == max_value(GGML_IQ2_XS) &&
              max_of_grid(iquant_detail::iq2xxs_grid) == max_value(GGML_IQ2_XXS));
// What chain_all makes of the largest product of value and scale. The factors are FP16, off by 2^-11 at most: 126.5 * (1 + 2^-11) = 126.56, which FP16
// holds as at most 126.5625 and rounds to 127, whether the product is rounded before the sum or not. 128, which would wrap around, starts at 127.5.
inline constexpr float kTopCode = 126.5f;
inline constexpr int pad32(int n) noexcept { return (n + 31) / 32 * 32; }   // rows of x
inline constexpr int pad64(int n) noexcept { return (n + 63) / 64 * 64; }   // rows of a strip: whole work-groups

// 32 bytes per row and 256 K, as rows of whole cache lines, which is also the narrowest surface of a 2D load. In a strip of Q2_K they are 16 m and
// m of the 16 mins (uint8), and beside the rounded x the 16 sums over 16 K, split into 16 h + l (int8): |sum| <= 16 * 127, h = -127 .. 127,
// l = -8 .. 7. One DPAS over the 32 bytes is the sum of m * sum.
inline constexpr int side_pitch(int K) noexcept { return (K / 256 * 32 + 63) / 64 * 64; }

// The rounded x: codes [pad32(M)][K], scales, sums. Offsets in bytes.
struct ActLayout { size_t scales, sums, bytes; };
inline constexpr ActLayout act_layout(int M, int K, bool p32, bool sums) noexcept {
    const size_t pad = size_t(pad32(M)), at = pad * size_t(K), to = at + pad * size_t(K / (p32 ? 32 : 256)) * sizeof(float);
    return {at, to, to + (sums ? pad * size_t(side_pitch(K)) : 0)};
}
inline constexpr size_t act_bytes(int M, int K, bool p32 = true, bool sums = false) noexcept { return act_layout(M, K, p32, sums).bytes; }

// A strip: pad64(n) * K bytes of codes (code_at()), then planes [block of K][pad64(n)] of FP32. p32: `factors`, a scale per 32 K or 16 K. chain and
// mins: `units`, a scale per 256 K. mins: -dmin per 256 K too, and the mins, [pad64(n)][side_pitch(K)] bytes. Offsets in bytes.
struct StripLayout { size_t factors, units, neg_mins, mins, bytes; };
inline constexpr StripLayout strip_layout(uint32_t t, int n, int K, bool use_p32, bool chain_all = false) noexcept {
    const Math m = math_of(t, use_p32, chain_all);
    const size_t pad = size_t(pad64(n)), plane = pad * size_t(K / 256) * sizeof(float);
    StripLayout l{};
    l.factors = pad * size_t(K);
    l.units = l.factors + (m == Math::p32 ? plane * (two_scales(t) ? 16 : 8) : 0);
    l.neg_mins = l.units + (m == Math::p32 ? 0 : plane);
    l.mins = l.neg_mins + (m == Math::mins ? plane : 0);
    l.bytes = l.mins + (m == Math::mins ? pad * size_t(side_pitch(K)) : 0);
    return l;
}
// The codes are [band of 16 rows][K / 32] blocks of kCodeBlock bytes, a block is [8][16 rows][4 K] as DPAS reads it. A tile of W is 4 KiB in one piece,
// and so are the two blocks that a thread of the GEMM loads. The bands from n on are never written.
inline constexpr size_t kCodeBlock = 512;
inline constexpr size_t code_at(int K, int band, int block) noexcept { return (size_t(band) * size_t(K / 32) + size_t(block)) * kCodeBlock; }
inline constexpr size_t strip_bytes(uint32_t t, int n, int K, bool use_p32 = true, bool chain_all = false) noexcept {
    return strip_layout(t, n, K, use_p32, chain_all).bytes;
}
inline constexpr size_t strip_row_bytes(uint32_t t, int K, bool use_p32 = true, bool chain_all = false) noexcept {
    return strip_bytes(t, 64, K, use_p32, chain_all) / 64;
}
static_assert(code_at(3328, 2048 / 16, 0) == strip_layout(GGML_IQ3_S, 2048, 3328, false).factors);
inline constexpr size_t weight_bytes(uint32_t t, int N, int K) noexcept {
    return size_t(N) * size_t(K / 256) * iqfast::xt16::block_bytes_per_256(t);
}
static_assert(act_bytes(512, 6656) == 3833856 && act_bytes(512, 19968) == 11501568);
static_assert(act_bytes(512, 6656, false) == 3461120 && act_bytes(512, 6656, false, true) == 3887104 && act_bytes(512, 19968, false, true) == 11661312);
static_assert(strip_bytes(GGML_IQ3_S, 2048, 3328) == 7667712 && strip_bytes(GGML_IQ2_S, 1984, 3328) == 8253440);
static_assert(strip_bytes(GGML_Q3_K, 2048, 3328, false) == 6922240 && strip_bytes(GGML_Q2_K, 2048, 3328, false) == 7946240);
static_assert(strip_bytes(GGML_IQ2_S, 2048, 3328, false, true) == 6922240 && strip_bytes(GGML_IQ2_S, 2048, 3328, false) == 8519680);

// A work-group of StripQ8pTeamKernel: 256 rows of x by 64 columns of y on 32 threads. Two of them fill a core.
inline constexpr int kTeamRows = 256, kTeamCols = 64;

// Which work-group does what: panels of kPanel groups along N. Inside a panel the rows of x are the outer loop and the panel the inner one, so
// neighbours share x, and the weights of a panel are used up for all rows of x before the next panel. The last panel may be narrower.
inline constexpr int kPanel = 4;
struct GroupXY { int gx, gy; };   // along N, along M
inline constexpr GroupXY panel_swizzle(int g, int gx_tot, int gy_tot) noexcept {
    const int full = kPanel * gy_tot, p = g / full, r = g - p * full, left = gx_tot - p * kPanel, w = left < kPanel ? left : kPanel;
    return {p * kPanel + r % w, r / w};
}
inline constexpr bool swizzle_ok(int gx_tot, int gy_tot) noexcept {
    bool seen[64 * 16] = {};
    if (gx_tot * gy_tot > 64 * 16) return false;
    for (int g = 0; g < gx_tot * gy_tot; ++g) {
        const GroupXY i = panel_swizzle(g, gx_tot, gy_tot);
        if (i.gx < 0 || i.gx >= gx_tot || i.gy < 0 || i.gy >= gy_tot || seen[i.gx * gy_tot + i.gy]) return false;
        seen[i.gx * gy_tot + i.gy] = true;
    }
    return true;
}
static_assert(swizzle_ok(1, 1) && swizzle_ok(32, 2) && swizzle_ok(31, 2) && swizzle_ok(5, 3) && swizzle_ok(2, 16) && swizzle_ok(33, 1));

struct Split { int n = 0, k = 0; };   // rows and K per strip
// The parts of K, all of the same size but for the last one: 1, 2, .. of them down to kMinPart. f(parts, k).
template <class F>
inline constexpr void each_part(int K, F f) noexcept {
    for (int parts = 1;; ++parts) {
        const int k = (K / 256 + parts - 1) / parts * 256;
        if (parts > 1 && k < kMinPart) return;
        f(parts, k);
        if (k == 256) return;
    }
}
// The least room that pick_split() takes. One byte less is refused.
inline constexpr size_t min_strip_bytes(uint32_t t, int N, int K, bool use_p32 = true, bool chain_all = false) noexcept {
    size_t least = SIZE_MAX;
    each_part(K, [&](int, int k) { least = std::min(least, strip_bytes(t, std::min(N, kMinChunk), k, use_p32, chain_all)); });
    return least;
}
// The strips with the lowest estimate, among those that fit `room` and `l2_set`. Unit: an eighth of the time that a full card takes per K.
// One work-group per core takes 5 of these, not 4, since it leaves half of the threads out; and every strip costs kLaunch, for two launches.
// At 200 TOPS that is 20 us, half of what the host needs to submit two launches. Both numbers are estimates, not measurements. No choice changes
// a bit of y.
inline constexpr long long kLaunch = 16000;
// gemm_v2 (Wave-2AT), for `chain` alone. With K in parts a narrower last strip is charged as a full one, and equal estimates go to strips without a
// rest: `down` takes 4 x 1664 rows at 512 rows of x, not 3 x 1920 + 896 (GEMM +2 to +6%). In one part (`wo`) the narrow strip is as cheap as pick_split()
// has it, and 4 x 1664 lost 2 to 6%. Up to 256 rows of x are one team along M: 2048 rows of W leave half of the card's threads idle, so strips have up to
// 4096 rows there, and kL2SetOneTeam bytes. {}: nothing fits, the other estimate decides.
inline constexpr int kMaxChunkOneTeam = 4096;
inline constexpr size_t kL2SetOneTeam = size_t(16) << 20;
inline constexpr Split pick_split_v2(uint32_t t, int M, int N, int K, size_t room, size_t l2_set, bool sums, bool chain_all) noexcept {
    const int all = pad64(N), least = std::min(all, kMinChunk), gy = (M + kTeamRows - 1) / kTeamRows;
    const int most = std::min(all, gy == 1 ? kMaxChunkOneTeam : kMaxChunk);
    const size_t l2 = gy == 1 && l2_set == kL2Set ? kL2SetOneTeam : l2_set;
    const auto wave = [&](int n) {
        const int per_core = ((n + kTeamCols - 1) / kTeamCols * gy + kCores - 1) / kCores;
        return (long long)(per_core / 2 * 8 + per_core % 2 * 5);
    };
    Split best;
    long long best_cost = 0;
    bool best_rest = false;
    each_part(K, [&](int parts, int k) {   // from few parts to many
        const size_t row = strip_row_bytes(t, k, false, chain_all), act = act_bytes(M, k, false, sums), y = size_t(M) * sizeof(float);
        for (int n = most; n >= least; n -= 64) {
            if (size_t(n) * row > room || size_t(n) * (row + y) + act > l2) continue;
            const int last = N % n;
            const long long full = wave(n) * K + parts * kLaunch;
            const long long cost = N / n * full + (!last ? 0 : parts > 1 ? full : wave(last) * K + kLaunch);
            const bool rest = last != 0, same = best.n && cost == best_cost && rest == best_rest;
            if (!best.n || cost < best_cost || (cost == best_cost && rest < best_rest) || (same && k == best.k)) best = {n, k}, best_cost = cost, best_rest = rest;
        }
    });
    return best;
}
inline constexpr Split pick_split(uint32_t t, int M, int N, int K, size_t room, bool use_p32 = true, size_t l2_set = kL2Set,
                                  bool include_sums = false, bool chain_all = false, bool gemm_v2 = false) noexcept {
    if (gemm_v2 && math_of(t, use_p32, chain_all) == Math::chain)
        if (const Split v2 = pick_split_v2(t, M, N, K, room, l2_set, include_sums, chain_all); v2.n) return v2;
    const int all = pad64(N), least = std::min(all, kMinChunk), gy = (M + kTeamRows - 1) / kTeamRows;
    const auto wave = [&](int n) {
        const int per_core = ((n + kTeamCols - 1) / kTeamCols * gy + kCores - 1) / kCores;
        return (long long)(per_core / 2 * 8 + per_core % 2 * 5);
    };
    Split best;
    long long best_cost = 0;
    each_part(K, [&](int parts, int k) {
        const Math math = math_of(t, use_p32, chain_all);
        const bool with_sums = math == Math::mins || (include_sums && math != Math::p32);
        const size_t row = strip_row_bytes(t, k, use_p32, chain_all), act = act_bytes(M, k, math == Math::p32, with_sums), y = size_t(M) * sizeof(float);
        const size_t l2 = std::max<size_t>(act < l2_set ? (l2_set - act) / (row + y) : 0, 256);
        const int most = int(std::min({room / row, l2, size_t(kMaxChunk), size_t(all)}) / 64 * 64);
        Split mine;
        long long mine_cost = 0;
        for (int n = most; n >= least; n -= 64) {   // the smallest n of equal ones: even strips
            const int rest = N % n;
            const long long cost = N / n * (wave(n) * K + parts * kLaunch) + (rest ? wave(rest) * K + parts * kLaunch : 0);
            if (!mine.n || cost <= mine_cost) mine = {n, k}, mine_cost = cost;
        }
        if (mine.n && (!best.n || mine_cost < best_cost)) best = mine, best_cost = mine_cost;
    });
    return best;
}
// The matrices of Muse at 512 rows: gate and up, Q and the attention gate, down, wo.
inline constexpr bool split_is(Split s, int n, int k) noexcept { return s.n == n && s.k == k; }
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 19968, 6656, size_t(8) << 20), 2048, 3328));
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 4096, 6656, size_t(8) << 20), 2048, 3328));
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 6656, 19968, size_t(28) << 20), 1664, 4096));
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 6656, 4096, size_t(36) << 20), 1664, 4096));
// p256.
static_assert(split_is(pick_split(GGML_Q3_K, 512, 19968, 6656, size_t(8) << 20, false), 2048, 3328));
static_assert(split_is(pick_split(GGML_Q2_K, 512, 19968, 6656, size_t(8) << 20, false), 2048, 3328));
static_assert(split_is(pick_split(GGML_Q3_K, 512, 6656, 19968, size_t(28) << 20, false), 1920, 4096));   // its strip has less beside the codes
static_assert(split_is(pick_split(GGML_Q2_K, 512, 6656, 19968, size_t(28) << 20, false), 1664, 4096));
// chain_all: as Q3_K.
static_assert(split_is(pick_split(GGML_IQ2_S, 512, 19968, 6656, size_t(8) << 20, false, kL2Set, true, true), 2048, 3328));
static_assert(split_is(pick_split(GGML_IQ2_S, 512, 6656, 19968, size_t(28) << 20, false, kL2Set, false, true), 1920, 4096));
// gemm_v2, and never for p32 or mins.
static_assert(split_is(pick_split(GGML_IQ2_S, 512, 19968, 6656, size_t(8) << 20, false, kL2Set, true, true, true), 2048, 3328));
static_assert(split_is(pick_split(GGML_IQ2_S, 512, 6656, 19968, size_t(28) << 20, false, kL2Set, false, true, true), 1664, 4096));
static_assert(split_is(pick_split(GGML_IQ2_S, 512, 6656, 4096, size_t(36) << 20, false, kL2Set, false, true, true), 1920, 4096));
static_assert(split_is(pick_split(GGML_IQ2_S, 256, 19968, 6656, size_t(8) << 20, false, kL2Set, true, true, true), 3328, 2304));
static_assert(split_is(pick_split(GGML_IQ2_S, 256, 6656, 19968, size_t(28) << 20, false, kL2Set, false, true, true), 3328, 3328));
static_assert(split_is(pick_split(GGML_IQ3_S, 512, 6656, 19968, size_t(28) << 20, true, kL2Set, false, false, true), 1664, 4096));

struct Room {
    void* p = nullptr;
    size_t bytes = 0;
};
// What a buffer of rounded x holds, for the matrices that share x. The caller keeps one and clears it before x or the buffer is written by
// anything but try_launch(), and before another queue takes over. try_launch() fills it in whenever it rounds x. The arithmetic is part of it: a
// matrix in p32 never takes what one in p256 has left, nor the other way round, and x is rounded again at every change. With chain_all there is none.
struct ActKey {
    const float* x = nullptr;    // nullptr: nothing
    const void* act = nullptr;
    int M = 0, K = 0;
    bool p32 = false, sums = false;
    bool operator==(const ActKey&) const = default;
};
struct Request {
    uint32_t type = 0;
    const void* w = nullptr;    // the permuted tiles of iqfast / k23fast
    const float* x = nullptr;   // [M, K]
    float* y = nullptr;         // [M, N]
    int M = 0, N = 0, K = 0;
    Room strip;                 // dead memory, 64-byte aligned
    Room act;                   // the same for the rounded x. Empty: it goes to the front of `strip`
    int min_m = kMinRows;
    bool use_p32 = true;        // the arithmetic of Wave-2AP: p32 for all, without Q2_K. false: p256 for Q3_K and Q2_K, no change for the others
    bool sums = false;          // chain: leave the sums over 16 K in `act` for a Q2_K matrix that shares it. p32 ignores it
    bool same_input = false;    // x may be in `act` already: it is not rounded again if *kept says so, and it is otherwise
    ActKey* kept = nullptr;     // of the caller. Needs a room of its own for `act`
    size_t l2_set = kL2Set;
    bool chain_all = false;     // p256 for the I-quants and Q2_0 too, with WEIGHTS rounded to int8. use_p32 goes before it
    bool gemm_v2 = false;       // chain: the strips of pick_split_v2() and scales loaded ahead of the DPAS. The same bits, no change for p32 and mins
};
struct Plan {
    int chunk = 0;              // rows of W per strip, a multiple of 64. 0: refused
    int part = 0;               // K per strip, a multiple of 256
    int8_t *act = nullptr, *strip = nullptr;
    size_t act_bytes = 0, strip_bytes = 0;
    Math math = Math::p32;
    bool sums = false;          // `act` gets the sums over 16 K
    explicit operator bool() const noexcept { return chunk > 0; }
};

// Every condition but those of the queue and of the grids. Nothing is launched or read. `luts`: the whole allocation of the grids, if there is
// one. y, the strip and the rounded x must stay clear of it for every type, since other matrices read it.
inline Plan plan(const Request& r, const Room& luts = {}) noexcept {
    // The bounds come first: with them no product below leaves size_t.
    if (!supported_type(r.type, r.use_p32) || r.M < 1 || r.M < r.min_m || r.M > kMaxRows || r.N < 16 || r.N > kMaxN || r.N % 16 || r.K < 256 || r.K > kMaxK ||
        r.K % 256)
        return {};
    if (!(is_k23(r.type) ? k23fast::can_dispatch(r.type, r.N, r.K, r.M) : iqfast::can_dispatch(r.type, r.N, r.K, r.M))) return {};
    const auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
    if (!r.w || !r.x || !r.y || !r.strip.p || (addr(r.w) & 3u) || ((addr(r.x) | addr(r.y) | addr(r.strip.p) | addr(r.act.p)) & 63u)) return {};

    const Math math = math_of(r.type, r.use_p32, r.chain_all);
    const bool sums = math == Math::mins || (r.sums && math != Math::p32);
    const size_t act = act_bytes(r.M, r.K, math == Math::p32, sums);   // a multiple of 64
    const bool inside = !r.act.p;
    if (act > (inside ? r.strip.bytes : r.act.bytes)) return {};
    const size_t room = r.strip.bytes - (inside ? act : 0);
    if (room < min_strip_bytes(r.type, r.N, r.K, r.use_p32, r.chain_all)) return {};
    const Split split = pick_split(r.type, r.M, r.N, r.K, room, r.use_p32, r.l2_set, sums, r.chain_all, r.gemm_v2);
    if (!split.n) return {};
    const size_t strip = strip_bytes(r.type, split.n, split.k, r.use_p32, r.chain_all);
    if (strip > room) return {};

    struct Span { uintptr_t p; size_t n; };
    const Span spans[] = {{addr(r.x), size_t(r.M) * size_t(r.K) * sizeof(float)},
                          {addr(r.y), size_t(r.M) * size_t(r.N) * sizeof(float)},
                          {addr(r.w), weight_bytes(r.type, r.N, r.K)},
                          {addr(r.strip.p), inside ? act + strip : strip},
                          {addr(r.act.p), inside ? 0 : act},
                          {addr(luts.p), luts.p ? luts.bytes : 0}};
    for (const Span& a : spans)
        if (a.n > UINTPTR_MAX - a.p) return {};
    for (const Span& a : spans)
        for (const Span& b : spans)
            if (&a < &b && a.n && b.n && a.p < b.p + b.n && b.p < a.p + a.n) return {};
    // As integers: a caller that only plans may have made the addresses up.
    const uintptr_t s = addr(r.strip.p);
    return {split.n, split.k, reinterpret_cast<int8_t*>(inside ? s : addr(r.act.p)), reinterpret_cast<int8_t*>(inside ? s + act : s), act, strip, math, sums};
}
inline ActKey act_key(const Request& r, const Plan& p) noexcept { return {r.x, p.act, r.M, r.K, p.math == Math::p32, p.sums}; }
// Whether `act` holds x just as this launch wants it. Never if it shares the room of the strip, which is written over.
inline bool act_kept(const Request& r, const Plan& p) noexcept { return p && r.same_input && r.kept && r.act.p && *r.kept == act_key(r, p); }

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace dev {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace iqd = iqfast::dev;
using hf = sycl::half;
using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;
using Acc = es::simd<float, 128>;   // [8 rows of x][16 columns of y]

inline constexpr int kBias = 0x4b400000;   // the bits of 1.5 * 2^23. An integer below 2^22 on top of them is that FP32 plus the integer
inline constexpr float kBiasF = 12582912.0f;
// A DPAS of p32, the eight of chain and mins, |code| <= 128 in all of them, and the one for the mins.
static_assert(32 * 128 * 127 < (1 << 22) && 256 * 128 * 127 < (1 << 22) && 16 * (240 * 127 + 15 * 8) < (1 << 22));

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};
inline constexpr auto kAl64 = es::properties{es::alignment<64>};
// The codes of a strip, 256 bytes per message. With hints these are LSC messages and not the legacy ones.
inline constexpr auto kToL2 = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>, es::alignment<64>};
inline constexpr auto kFromL2 = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<64>};

// ---------------------------------------------------------------------------------------------------------------------
// x -> int8. One thread per 16 rows x 64 K. Rows from M on read as zero and become zeros, up to pad32(M). 32 K with Inf, NaN or a value past
// 1e30 get the scale NaN, and so reach y. Those below 1e-30 become zero.
// ---------------------------------------------------------------------------------------------------------------------
struct QuantKernel : Props {
    static constexpr int WG = 4;
    const float* X;
    int8_t* codes;    // [pad][K]
    float* scales;    // [K / 32][pad]
    int M, K, pad;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int m0 = int(it.get_global_id(0)) * 16, k0 = int(it.get_global_id(1)) * 64;
        const unsigned xw = unsigned(K) * 4u - 1u, cw = unsigned(K) - 1u;
        es::simd<int8_t, 1024> out;   // [16 rows][64 K]
        iqd::each<2>([&](auto half) SYCL_ESIMD_FUNCTION {
            constexpr int H = half;
            es::simd<float, 256> a = esx::lsc_load_2d<float, 16, 16, 1, false, false>(X, xw, unsigned(M) - 1u, xw, k0 + H * 32, m0);
            es::simd<float, 256> b = esx::lsc_load_2d<float, 16, 16, 1, false, false>(X, xw, unsigned(M) - 1u, xw, k0 + H * 32 + 16, m0);
            U16 top;   // the largest |x| of each row as bits: NaN > Inf > every number
            iqd::each<16>([&](auto row) SYCL_ESIMD_FUNCTION {
                constexpr int R = row;
                const U16 u = U16(a.template bit_cast_view<uint32_t>().template select<16, 1>(R * 16)) & 0x7fffffffu;
                const U16 v = U16(b.template bit_cast_view<uint32_t>().template select<16, 1>(R * 16)) & 0x7fffffffu;
                top[R] = es::hmax<uint32_t>(U16(es::max<uint32_t>(u, v)));
            });
            const es::simd_mask<16> bad = top > sycl::bit_cast<uint32_t>(1e30f);
            const es::simd_mask<16> none = bad | (top < sycl::bit_cast<uint32_t>(1e-30f));
            top.merge(sycl::bit_cast<uint32_t>(127.0f), none);
            F16 s = top.template bit_cast_view<float>();
            s *= 1.0f / 127.0f;
            // To the nearest multiple of 4 ulp: 127 gives 1, and x that are integers already stay what they are.
            U16 bits = (U16(s.template bit_cast_view<uint32_t>()) + 2u) & ~3u;
            s = bits.template bit_cast_view<float>();
            F16 inv = 1.0f / s;
            inv.merge(0.0f, none);
            s.merge(0.0f, none);
            s.merge(sycl::bit_cast<float>(0x7fc00000u), bad);
            iqd::each<16>([&](auto row) SYCL_ESIMD_FUNCTION {   // the low byte of 1.5 * 2^23 + q is q
                constexpr int R = row;
                const F16 i = float(inv[R]);
                F16 f = esx::fma<float, 16>(F16(a.template select<16, 1>(R * 16)), i, F16(kBiasF));
                F16 g = esx::fma<float, 16>(F16(b.template select<16, 1>(R * 16)), i, F16(kBiasF));
                out.template select<16, 1>(R * 64 + H * 32) = f.template bit_cast_view<int8_t>().template select<16, 4>(0);
                out.template select<16, 1>(R * 64 + H * 32 + 16) = g.template bit_cast_view<int8_t>().template select<16, 4>(0);
            });
            es::block_store<float, 16>(scales + size_t(k0 / 32 + H) * pad + m0, s, kAl64);
        });
        auto dw = out.template bit_cast_view<uint32_t>();
        iqd::each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int I = i;
            esx::lsc_store_2d<uint32_t, 16, 8>(reinterpret_cast<uint32_t*>(codes), cw, unsigned(pad) - 1u, cw, k0 / 4, m0 + I * 8,
                                               es::simd<uint32_t, 128>(dw.template select<128, 1>(I * 128)));
        });
    }
};

// For p256: a scale per 256 K, and the sums over 16 K if there is a place for them. One thread per 8 rows x 256 K, row by row.
struct QuantKernel256 : Props {
    static constexpr int WG = 4, ROWS = 8;
    const float* X;
    int8_t* codes;    // [pad][K]
    float* scales;    // [K / 256][pad]
    int8_t* sums;     // [pad][side_pitch(K)], or nullptr
    int M, K, pad;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int m0 = int(it.get_global_id(0)) * ROWS, b = int(it.get_global_id(1));
        es::simd<float, ROWS> scale = 0.0f;
        es::simd<int8_t, ROWS * 32> side = int8_t(0);
        #pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = m0 + r;
            es::simd<float, 256> v = 0.0f;
            if (row < M) {
                const float* const src = X + size_t(row) * K + size_t(b) * 256;
                iqd::each<4>([&](auto i) SYCL_ESIMD_FUNCTION { v.template select<64, 1>(i * 64) = es::block_load<float, 64>(src + i * 64, kAl64); });
            }
            es::simd<uint32_t, 64> most = 0u;   // the largest |x| as bits: NaN > Inf > every number
            iqd::each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
                const es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(v.template bit_cast_view<uint32_t>().template select<64, 1>(i * 64)) & 0x7fffffffu;
                most = es::max<uint32_t>(most, u);
            });
            // As in QuantKernel, for one row.
            es::simd<uint32_t, 1> top = es::hmax<uint32_t>(most);
            const es::simd_mask<1> bad = top > sycl::bit_cast<uint32_t>(1e30f);
            const es::simd_mask<1> none = bad | (top < sycl::bit_cast<uint32_t>(1e-30f));
            top.merge(sycl::bit_cast<uint32_t>(127.0f), none);
            es::simd<float, 1> s = top.template bit_cast_view<float>();
            s *= 1.0f / 127.0f;
            es::simd<uint32_t, 1> bits = (es::simd<uint32_t, 1>(s.template bit_cast_view<uint32_t>()) + 2u) & ~3u;
            s = bits.template bit_cast_view<float>();
            es::simd<float, 1> inv = 1.0f / s;
            inv.merge(0.0f, none);
            s.merge(0.0f, none);
            s.merge(sycl::bit_cast<float>(0x7fc00000u), bad);
            scale.template select<1, 1>(r) = s;
            const float i1 = inv[0];
            es::simd<int8_t, 256> q;
            iqd::each<8>([&](auto i) SYCL_ESIMD_FUNCTION {
                es::simd<float, 32> f = esx::fma<float, 32>(es::simd<float, 32>(v.template select<32, 1>(i * 32)), es::simd<float, 32>(i1), es::simd<float, 32>(kBiasF));
                q.template select<32, 1>(i * 32) = f.template bit_cast_view<int8_t>().template select<32, 4>(0);
            });
            es::block_store<int8_t, 256>(codes + size_t(row) * K + size_t(b) * 256, q, kAl64);
            if (sums) {
                const es::simd<int16_t, 128> a = es::simd<int16_t, 128>(q.template select<128, 2>(0)) + es::simd<int16_t, 128>(q.template select<128, 2>(1));
                const es::simd<int16_t, 16> sum = halve(halve(halve(a)));
                const es::simd<int16_t, 16> h = es::simd<int16_t, 16>(sum + int16_t(8)) >> int16_t(4);
                const es::simd<int16_t, 16> l = sum - es::simd<int16_t, 16>(h << int16_t(4));
                side.template select<16, 1>(r * 32) = es::simd<int8_t, 16>(h);
                side.template select<16, 1>(r * 32 + 16) = es::simd<int8_t, 16>(l);
            }
        }
        es::block_store<float, ROWS>(scales + size_t(b) * pad + m0, scale, es::properties{es::alignment<32>});
        if (sums) {
            const unsigned width = unsigned(side_pitch(K)) - 1u;
            esx::lsc_store_2d<uint32_t, 8, ROWS>(reinterpret_cast<uint32_t*>(sums), width, unsigned(pad) - 1u, width, b * 8, m0,
                                                 es::simd<uint32_t, 64>(side.template bit_cast_view<uint32_t>()));
        }
    }
    // The sums of neighbours.
    template <int N>
    ESIMD_INLINE static es::simd<int16_t, N / 2> halve(es::simd<int16_t, N> v) SYCL_ESIMD_FUNCTION {
        return v.template select<N / 2, 2>(0) + v.template select<N / 2, 2>(1);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Tiles -> strip. One thread per tile of 16 rows x 256 K, with the decoders of DpasKernel.
// ---------------------------------------------------------------------------------------------------------------------
// The largest of the 8 fields of 4 bits of each dword. Shifted to the top a field needs no mask: what is below it does not change the top bits of the
// maximum.
ESIMD_INLINE U16 top_nibble(U16 w) SYCL_ESIMD_FUNCTION {
    U16 most = w;
    iqd::each<7>([&](auto i) SYCL_ESIMD_FUNCTION { most = es::max<uint32_t>(most, U16(w << uint32_t(4 * i + 4))); });
    return most >> 28u;
}

// Codes are made four to a dword, columns 4 j to 4 j + 3 of a row, which is a dword of the strip as DPAS takes it: nothing is transposed.
using Rows = es::simd<uint16_t, 32>;   // two 16-bit lanes for each of the 16 rows
ESIMD_INLINE U16 bytes4(U16 v) SYCL_ESIMD_FUNCTION { return v * 0x01010101u; }
// Two's complement of four codes -128 .. 127 from their signed sum of c << 8 j. With 128 on top of each no byte borrows from the next.
ESIMD_INLINE U16 wrap_bytes(U16 sum) SYCL_ESIMD_FUNCTION { return U16(sum + 0x80808080u) ^ 0x80808080u; }
// t[x] for the 2 bits x of every byte; the other bits of x are ignored. t: a code in all four bytes.
ESIMD_INLINE U16 pick4(U16 x, U16 t0, U16 t1, U16 t2, U16 t3) SYCL_ESIMD_FUNCTION {
    constexpr es::bfn_t F = (es::bfn_t::x & es::bfn_t::z) | (es::bfn_t::y & ~es::bfn_t::z);
    const U16 a = iqd::and_bits(x, 0x01010101u) * 255u, b = iqd::and_bits(x >> 1u, 0x01010101u) * 255u;
    return es::bfn<F>(U16(es::bfn<F>(t3, t2, a)), U16(es::bfn<F>(t1, t0, a)), b);
}
// Four fields of 2 bits, in the low byte, to a byte each.
ESIMD_INLINE U16 spread4(U16 v) SYCL_ESIMD_FUNCTION {
    v = iqd::and_bits(v, 0xffu);
    v = iqd::and_bits(v | (v << 12u), 0x000f000fu);
    return iqd::and_bits(v | (v << 6u), 0x03030303u);
}
// The grids of iqfast are FP16. In SLM they are int8, four to a dword: half the bytes for every gather. IQ2_* have the values 8, 25 and 43 alone, and
// v >> 4 = 0, 1, 2 in their place. All threads of the group together.
template <int LUT_DW, int THREADS, bool INDEX>
ESIMD_INLINE void grid8_to_slm(const uint32_t* grid, int tid) SYCL_ESIMD_FUNCTION {
    constexpr int per = LUT_DW / THREADS, step = per < 64 ? per : 64;
    static_assert(per * THREADS == LUT_DW && per % step == 0 && step >= 8);
    #pragma unroll
    for (int i = 0; i < per; i += step) {
        const int at = tid * per + i;
        es::simd<uint32_t, step> g = iqd::load<step>(grid + at);
        es::simd<int16_t, step * 2> v = es::simd<hf, step * 2>(g.template bit_cast_view<hf>());   // integers: exact
        if constexpr (INDEX) v >>= int16_t(4);
        es::simd<uint8_t, step * 2> b = v.template bit_cast_view<uint8_t>().template select<step * 2, 2>(0);
        es::slm_block_store<uint32_t, step / 2>(uint32_t(at) * 2u, es::simd<uint32_t, step / 2>(b.template bit_cast_view<uint32_t>()));
    }
    es::barrier();
}
inline constexpr bool grid_of_3(uint32_t t) noexcept { return t == GGML_IQ2_S || t == GGML_IQ2_XS || t == GGML_IQ2_XXS; }
template <class Grid>
inline constexpr bool grid_is(const Grid& g, bool (*ok)(int)) noexcept {
    for (const auto v : g)
        for (size_t j = 0; j < sizeof(v); ++j)
            if (!ok(int(v >> (8 * j) & 255u))) return false;
    return true;
}
inline constexpr bool ok_iq2(int v) noexcept { return v == 8 || v == 25 || v == 43; }
static_assert(grid_is(iquant_detail::iq2s_grid, ok_iq2) && grid_is(iquant_detail::iq2xs_grid, ok_iq2) && grid_is(iquant_detail::iq2xxs_grid, ok_iq2));
// Grid magnitude bounds (IQ3_* use Wave-2AR FP16 SLM path; IQ2_* verified for exact table range).
static_assert(grid_is(iquant_detail::iq3s_grid, [](int v) { return v % 2 == 1 && v <= 15; }) &&
              grid_is(iquant_detail::iq3xxs_grid, [](int v) { return (v % 8 == 4 && v <= 52) || v == 62; }));

// The decoder of a type, its integer codes and their scale. In p32 a code is a value of the grid. In chain it is that times its scale, on one unit for
// 256 K.
template <uint32_t WType>
struct Codes {
    using F = iqd::Fmt<WType>;
    static constexpr int LUT_DW = F::LUT_DW, TILE = F::TILE;
    // SINGLE: one d for 256 K, and Fmt::scale() is d times an integer, or for HALVES an integer + 0.5. Q2_0 has four d and nothing else.
    static constexpr bool EIGHTHS = in_eighths(WType), SINGLE = WType != GGML_Q2_0,
                          HALVES = WType == GGML_IQ3_XXS || WType == GGML_IQ2_S || WType == GGML_IQ2_XS || WType == GGML_IQ2_XXS;
    static_assert(F::TWO_SCALES == two_scales(WType));
    F f;
    bool p32;
    F16 inv, step;             // chain
    // code = value * times to the nearest integer, ties to even. Wave-2AR had it from an FP16 mad, 1.5 * 2^10 + v * times, whose one rounding is this
    // one (VC makes a mad of a product and a sum under -ffp-contract=off too). See set_factor().
    static constexpr bool IQ3 = WType == GGML_IQ3_S || WType == GGML_IQ3_XXS;
    static constexpr bool FP16_GRID = IQ3 || grid_of_3(WType);
    es::simd<hf, 32> times;    // IQ4_XS, IQ3_*, IQ2_*
    U16 t0, t1, t2;            // IQ1_*, Q2_0: the codes of the few values, in all four bytes
    ESIMD_INLINE void block(const uint32_t* tile, bool use_p32) SYCL_ESIMD_FUNCTION {
        f.block(tile);
        p32 = use_p32;
        if (p32) set_factor(F16(EIGHTHS ? 8.0f : 1.0f));
        else requant(tile);
    }
    ESIMD_INLINE void iblock(const uint32_t* tile, int ib) SYCL_ESIMD_FUNCTION { f.iblock(tile, ib); }
    // inv and the unit of a row, from its largest scale s: values up to v times scales up to s fit in +-127 as they are, or v s becomes kTopCode.
    ESIMD_INLINE void requant(const uint32_t* tile) SYCL_ESIMD_FUNCTION {
        F16 d{};
        if constexpr (SINGLE) {
            d = f.d;
            f.d = HALVES ? 2.0f : 1.0f;   // from here on Fmt::scale() is an integer: 2 * (s + 0.5), 1 + 2 s or s - 32
        }
        F16 span = largest(tile) * float(max_value(WType));
        // All scales zero: codes and unit are zero. Non-finite span/d: substitute safe operands before div/mul and canonicalize unit to qNaN
        // so bias removal never sees Inf - Inf.
        const U16 bits = span.template bit_cast_view<uint32_t>();
        const es::simd_mask<16> bad = bits >= 0x7f800000u;
        const es::simd_mask<16> none = (bits == 0u) | bad;
        F16 safe_span = span;
        safe_span.merge(1.0f, none);
        inv = kTopCode / safe_span;
        step = safe_span * (1.0f / kTopCode);
        if constexpr (SINGLE) {
            const es::simd_mask<16> fits = safe_span <= 127.0f;   // products of integers: exact
            inv.merge(1.0f, fits);
            step.merge(1.0f, fits);
        }
        inv.merge(0.0f, none);
        step.merge(0.0f, bits == 0u);
        es::simd_mask<16> nan_unit = bad;
        if constexpr (SINGLE) {
            const U16 dbits = U16(d.template bit_cast_view<uint32_t>()) & 0x7fffffffu;
            const es::simd_mask<16> dbad = dbits >= 0x7f800000u;
            inv.merge(0.0f, dbad);
            nan_unit = nan_unit | dbad;
            if constexpr (HALVES) d *= 0.5f;
            if constexpr (EIGHTHS) d *= 0.125f;
            step *= d;
        }
        step.merge(sycl::bit_cast<float>(0x7fc00000u), nan_unit);
        // To 22 bits, so that the GEMM has unit * 1.5 * 2^23 without rounding. A step that is d has 11 and stays.
        const U16 sbits = step.template bit_cast_view<uint32_t>();
        U16 even = (sbits + 2u) & ~3u;
        even.merge(sbits, (sbits & 0x7fffffffu) >= 0x7f800000u);
        step = even.template bit_cast_view<float>();
        step += 0.0f;   // no -0.0
    }
    // The largest |scale| of 256 K, as Fmt::scale() has them after requant() has replaced d.
    ESIMD_INLINE F16 largest([[maybe_unused]] const uint32_t* tile) SYCL_ESIMD_FUNCTION {
        if constexpr (WType == GGML_Q2_0) {
            es::simd<uint32_t, 32> raw = iqd::load<32>(tile + 256);
            es::simd<float, 64> d = es::simd<hf, 64>(raw.template bit_cast_view<hf>());
            es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(d.template bit_cast_view<uint32_t>()) & 0x7fffffffu;   // NaN > Inf > every number
            U16 most = u.template select<16, 1>(0);
            iqd::each<3>([&](auto i) SYCL_ESIMD_FUNCTION { most = es::max<uint32_t>(most, U16(u.template select<16, 1>(i * 16 + 16))); });
            return F16(most.template bit_cast_view<float>());
        } else if constexpr (WType == GGML_IQ4_XS) {
            F16 most = 0.0f;
            iqd::each<8>([&](auto i) SYCL_ESIMD_FUNCTION { most = es::max<float>(most, F16(es::abs<float>(F16(f.template scale<0>(i))))); });
            return most;
        } else {   // 1 + 2 s
            U16 s;
            if constexpr (WType == GGML_IQ3_S) {
                s = top_nibble(f.sc);
            } else if constexpr (WType == GGML_IQ2_S || WType == GGML_IQ2_XS) {
                s = es::max<uint32_t>(top_nibble(f.sc.template select<16, 1>(0)), top_nibble(f.sc.template select<16, 1>(16)));
            } else if constexpr (WType == GGML_IQ3_XXS || WType == GGML_IQ2_XXS) {   // the top 4 bits of a dword per 32 K
                constexpr int AT = WType == GGML_IQ3_XXS ? 256 : 128;
                const es::simd<uint32_t, 64> a = iqd::load<64>(tile + AT), b = iqd::load<64>(tile + AT + 64);
                es::simd<uint32_t, 64> most = es::max<uint32_t>(a, b);
                s = most.template select<16, 1>(0);
                iqd::each<3>([&](auto i) SYCL_ESIMD_FUNCTION { s = es::max<uint32_t>(s, U16(most.template select<16, 1>(i * 16 + 16))); });
                s >>= 28u;
            } else if constexpr (WType == GGML_IQ1_S) {   // bits 12 to 14 of a halfword per 32 K
                es::simd<uint32_t, 64> qh = iqd::load<64>(tile + 128);
                s = 0u;
                iqd::each<4>([&](auto i) SYCL_ESIMD_FUNCTION {
                    const U16 w = qh.template select<16, 1>(i * 16);
                    s = es::max<uint32_t>(s, U16(es::max<uint32_t>(U16(w << 17u), U16(w << 1u))));
                });
                s >>= 29u;
            } else {   // four times 3 bits in the low 12 of four halfwords
                static_assert(WType == GGML_IQ1_M);
                s = 0u;
                iqd::each<8>([&](auto i) SYCL_ESIMD_FUNCTION {
                    const U16 w = f.sc.template select<16, 1>(i / 4 * 16);
                    constexpr uint32_t UP = 13 - 3 * (i % 4);   // of the high halfword
                    s = es::max<uint32_t>(s, U16(es::max<uint32_t>(U16(w << (UP + 16u)), U16(w << UP))));
                });
                s >>= 29u;
            }
            return F16(1u + 2u * s);
        }
    }
    // For the 16 K of STEP. Below 2^-14, which only Q2_0 can have, a factor may be flushed: its codes are zero in any case.
    template <int STEP>
    ESIMD_INLINE void sub_scale(int ib) SYCL_ESIMD_FUNCTION {
        if (p32) return;
        F16 raw_s = f.template scale<STEP>(ib);
        if constexpr (!SINGLE) raw_s.merge(0.0f, inv == 0.0f);   // avoid Inf * 0 before multiplication
        F16 s = raw_s * inv;
        if constexpr (EIGHTHS) s *= 8.0f;
        set_factor(F16(es::simd<hf, 16>(s)));   // the 11 bits that the FP16 factor of Wave-2AR had
    }
    // FP16 whose low byte is the code: 1.5 * 2^10 + code. Exact in p32, to the nearest integer in chain.
    ESIMD_INLINE es::simd<hf, 32> biased(es::simd<hf, 32> v) SYCL_ESIMD_FUNCTION { return v * times + hf(1536.0f); }
    // |V| m as four equal bytes: 6 + 11 bits, exact in FP32, and rounded once.
    static ESIMD_INLINE U16 code_of(F16 m, float v) SYCL_ESIMD_FUNCTION {
        F16 c = esx::fma<float, 16>(m, F16(v), F16(kBiasF));
        return bytes4(iqd::and_bits(U16(c.template bit_cast_view<uint32_t>()), 0xffu));
    }
    ESIMD_INLINE void set_factor(F16 m) SYCL_ESIMD_FUNCTION {
        if constexpr (WType == GGML_IQ4_XS || FP16_GRID) {
            const es::simd<hf, 16> h = m;
            times.template select<16, 2>(0) = h;
            times.template select<16, 2>(1) = h;
        } else if constexpr (EIGHTHS) {
            t0 = code_of(m, 0.125f), t1 = code_of(m, 0.875f), t2 = code_of(m, 1.125f);
        } else {
            static_assert(WType == GGML_Q2_0);
            t0 = code_of(m, -1.0f), t1 = code_of(m, 1.0f), t2 = code_of(m, 2.0f);
        }
    }
    // Columns 4 J to 4 J + 3 of the 16 K of STEP go to out(J, dword).
    template <int STEP, class Out>
    ESIMD_INLINE void codes(Out out) SYCL_ESIMD_FUNCTION {
        using iqd::and_bits, iqd::merge_bits, iqd::shift_left;
        if constexpr (FP16_GRID) {
            // Wave-2AR exact FP16 SLM grid path: f.unpack() XORs sign bits directly onto FP16 with zero uint8->hf conversion.
            iqd::Vnni w;
            f.template unpack<STEP>(w);
            iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
                constexpr int J = j;
                es::simd<hf, 32> h0 = biased(es::simd<hf, 32>(w.template select<32, 1>(2 * J * 32)));
                es::simd<hf, 32> h1 = biased(es::simd<hf, 32>(w.template select<32, 1>((2 * J + 1) * 32)));
                const U16 a0 = h0.template bit_cast_view<uint32_t>(), a1 = h1.template bit_cast_view<uint32_t>();
                const U16 r0 = merge_bits(a0, a0 >> 8u, 0xffu), r1 = merge_bits(a1, a1 >> 8u, 0xffu);
                out(j, merge_bits(r0, r1 << 16u, 0xffffu));
            });
        } else if constexpr (EIGHTHS) {
            iqd::each<2>([&](auto g) SYCL_ESIMD_FUNCTION {
                constexpr int G = g, L = 2 * STEP + G, UP = WType == GGML_IQ1_M ? 9 - 4 * L : 9 - 3 * L;
                const U16 v = es::slm_gather<uint16_t, 16>(U16(and_bits(merge_bits(shift_left<1 - 8 * L>(f.q), shift_left<UP>(f.qh), 0x1ffu), 0xffeu)));
                // v + 2 = 1, 2, 3. 8 (v + delta) is -7, 1, 9 or, with the sign, -9, -1, 7.
                const U16 s = WType == GGML_IQ1_M ? U16(f.qh >> uint32_t(3 + 4 * L)) : U16(f.qh >> 15u);
                const es::simd_mask<16> minus = (s & 1u) != 0u;
                U16 a = t1, b = t0, c = t2;
                a.merge(t2, minus);
                c.merge(t1, minus);
                a = U16(U16(a ^ 0x7f7f7f7fu) + 0x01010101u) ^ 0x80808080u;                     // negate biased-128 bytes
                b.merge(U16(U16(U16(b ^ 0x7f7f7f7fu) + 0x01010101u) ^ 0x80808080u), minus);
                iqd::each<2>([&](auto h) SYCL_ESIMD_FUNCTION {
                    out(std::integral_constant<int, 2 * G + h>{}, pick4(spread4(v >> uint32_t(8 * h)), a, a, b, c));
                });
            });
        } else if constexpr (WType == GGML_Q2_0) {
            const U16 v = f.q.template select<16, 1>(STEP * 16), zero = 0u;
            iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION { out(j, pick4(spread4(v >> uint32_t(8 * j)), t0, zero, t1, t2)); });
        } else {   // IQ4_XS, 7 + 11 bits: too wide for 16-bit integers. The mad is the one of Wave-2AR, off int8 pairs
            static_assert(WType == GGML_IQ4_XS);
            iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
                constexpr int J = j, H = 4 * STEP;
                const U16 v = f.q.template select<16, 1>(J * 16);
                es::simd<uint32_t, 32> ix;   // (code of byte 0 + 16 * code of byte 1) * 2, then of bytes 2 and 3
                ix.template select<16, 1>(0) = and_bits(merge_bits(shift_left<1 - H>(v), shift_left<-3 - H>(v), 0x1fu), 0x1feu);
                ix.template select<16, 1>(16) = and_bits(merge_bits(shift_left<-15 - H>(v), shift_left<-19 - H>(v), 0x1fu), 0x1feu);
                es::simd<uint16_t, 32> two = es::slm_gather<uint16_t, 32>(ix);
                U16 r;
                iqd::each<2>([&](auto h) SYCL_ESIMD_FUNCTION {
                    es::simd<uint16_t, 16> p = two.template select<16, 1>(h * 16);
                    es::simd<hf, 32> c = es::simd<int8_t, 32>(p.template bit_cast_view<int8_t>());
                    c = c * times + hf(1536.0f);
                    const U16 w = c.template bit_cast_view<uint32_t>();
                    const U16 n = merge_bits(w, w >> 8u, 0xffu);
                    if constexpr (h == 0) r = n;
                    else r = merge_bits(r, n << 16u, 0xffffu);
                });
                out(j, r);
            });
        }
    }
    // p32 alone.
    template <int STEP>
    ESIMD_INLINE F16 scale(int ib) SYCL_ESIMD_FUNCTION {
        F16 s = f.template scale<STEP>(ib);
        if constexpr (EIGHTHS) s *= 0.125f;
        return s;
    }
    ESIMD_INLINE F16 unit() SYCL_ESIMD_FUNCTION { return step; }   // chain alone
};
template <>
struct Codes<GGML_Q3_K> {
    using F = k23fast::dev::Fmt<GGML_Q3_K>;
    static constexpr int LUT_DW = 0, TILE = int(k23fast::tile_dw(GGML_Q3_K));
    static constexpr bool FP16_GRID = false;
    F f;
    U16 minus;   // 32 - s of the 16 rows
    ESIMD_INLINE void block(const uint32_t*, bool) SYCL_ESIMD_FUNCTION {}
    ESIMD_INLINE void iblock(const uint32_t* tile, int ib) SYCL_ESIMD_FUNCTION { f.read(tile, ib); }
    // The 6 bits of Fmt::scale().
    template <int STEP>
    ESIMD_INLINE void sub_scale(int ib) SYCL_ESIMD_FUNCTION {
        const int sub = 2 * ib + STEP, byte = 8 * (sub & 3);
        const U16 sc = k23fast::dev::and_bits(
            k23fast::dev::merge_bits(f.lo >> uint32_t(byte + 4 * (sub >> 3)), (f.hi >> uint32_t(byte + 2 * (sub >> 2))) << 4u, 15u), 63u);
        minus = 32u - sc;
    }
    // (q + 4 hbit - 4) (32 - s) of four columns in one product, a sum of codes << 8 j modulo 2^32.
    template <int STEP, class Out>
    ESIMD_INLINE void codes(Out out) SYCL_ESIMD_FUNCTION {
        iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
            const U16 v = k23fast::dev::and_bits(U16(f.c.template select<16, 1>((STEP * 4 + j) * 16)), 0x07070707u);
            out(j, wrap_bytes(U16(v - 0x04040404u) * minus));
        });
    }
    template <int STEP>
    ESIMD_INLINE F16 scale(int) SYCL_ESIMD_FUNCTION { return -f.d; }
    ESIMD_INLINE F16 unit() SYCL_ESIMD_FUNCTION { return -f.d; }
};
template <>
struct Codes<GGML_Q2_K> {
    using F = k23fast::dev::Fmt<GGML_Q2_K>;
    static constexpr int LUT_DW = 0, TILE = int(k23fast::tile_dw(GGML_Q2_K));
    static constexpr bool FP16_GRID = false;
    F f;
    U16 times;   // s of the 16 rows
    ESIMD_INLINE void block(const uint32_t*, bool) SYCL_ESIMD_FUNCTION {}
    ESIMD_INLINE void iblock(const uint32_t* tile, int ib) SYCL_ESIMD_FUNCTION { f.read(tile, ib); }
    // The 4 bits of Fmt::scale().
    template <int STEP>
    ESIMD_INLINE void sub_scale(int ib) SYCL_ESIMD_FUNCTION {
        times = k23fast::dev::and_bits(f.sc >> uint32_t(8 * (2 * (ib & 1) + STEP)), 15u);
    }
    // s q <= 45: no byte carries into the next.
    template <int STEP, class Out>
    ESIMD_INLINE void codes(Out out) SYCL_ESIMD_FUNCTION {
        iqd::each<4>([&](auto j) SYCL_ESIMD_FUNCTION {
            out(j, U16(k23fast::dev::and_bits(U16(f.c.template select<16, 1>((STEP * 4 + j) * 16)), 0x03030303u) * times));
        });
    }
    ESIMD_INLINE F16 unit() SYCL_ESIMD_FUNCTION { return F16(f.dd.bit_cast_view<hf>().select<16, 2>(0)); }
    ESIMD_INLINE F16 neg_min() SYCL_ESIMD_FUNCTION { return -F16(f.dd.bit_cast_view<hf>().select<16, 2>(1)); }
    // 16 m, then m, of the 16 blocks of 16 K, for 16 rows. A dword of the tile has four times s + 16 m.
    ESIMD_INLINE static es::simd<uint32_t, 128> mins(const uint32_t* tile) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 64> sc = k23fast::dev::load<64>(tile + 256);
        es::simd<uint32_t, 128> out;   // [16 rows][8]
        iqd::each<4>([&](auto g) SYCL_ESIMD_FUNCTION {
            const U16 v = sc.template select<16, 1>(g * 16);
            out.template select<16, 8>(g) = v & 0xf0f0f0f0u;
            out.template select<16, 8>(g + 4) = (v >> 4u) & 0x0f0f0f0fu;
        });
        return out;
    }
};

// Threads per group, a parameter for the sweep of test_muse_2as_unpack_gpu.cpp. Only this one is in production.
inline constexpr int kUnpackWG = 32;
template <uint32_t WType, int THREADS = kUnpackWG>
struct UnpackKernel : Props {
    using C = Codes<WType>;
    static constexpr int WG = THREADS, TILE = C::TILE, DS = two_scales(WType) ? 2 : 1;
    static constexpr bool PACK = iqd::packed_grid(WType), FP16_GRID = C::FP16_GRID;
    static constexpr uint32_t SLM = uint32_t(C::LUT_DW) * (PACK ? 1 : FP16_GRID ? 4 : 2);
    static_assert(SLM <= WG * 2048);
    const uint32_t *W, *grid;   // W: the first tile of the strip
    int8_t* codes;              // see code_at()
    float* scales;              // [K / 32 * DS][pad]. p32 alone
    float *units, *neg_mins;    // [K / 256][pad]. units: chain and mins. neg_mins and mins: Q2_K alone
    uint8_t* mins;              // [n][side_pitch(K)]
    int n, K, pad, band;        // K of the strip. band: tiles of 16 whole rows of W
    bool p32;                   // or chain: one kernel for both. Q2_K has neither, and false here
    static constexpr bool MINS = WType == GGML_Q2_K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (SLM > 0) es::slm_init<SLM>();
        const int nb = K / 256, t = int(it.get_global_id(0));
        const bool live = t < n / 16 * nb;   // the others still copy their part of the grid
        const uint32_t* const tile = W + (live ? (size_t(t / nb) * band + t % nb) * TILE : 0);
        if constexpr (PACK || FP16_GRID) iqd::grid_to_slm<C::LUT_DW, WG, PACK>(grid, int(it.get_local_id(0)));
        else if constexpr (SLM > 0) grid8_to_slm<C::LUT_DW, WG, false>(grid, int(it.get_local_id(0)));
        if (!live) return;
        const int row0 = t / nb * 16, b = t % nb;
        C c;
        c.block(tile, p32);
        uint32_t* const out = reinterpret_cast<uint32_t*>(codes + code_at(K, t / nb, b * 8));   // 4 KiB in one piece
        iqd::each<8>([&](auto i) SYCL_ESIMD_FUNCTION {
            constexpr int IB = i;
            c.iblock(tile, IB);
            es::simd<uint32_t, 128> dw;   // [8][16 rows], four codes each
            put<0, IB>(c, dw);
            put<1, IB>(c, dw);
            es::block_store<uint32_t, 64>(out + IB * 128, es::simd<uint32_t, 64>(dw.template select<64, 1>(0)), kToL2);
            es::block_store<uint32_t, 64>(out + IB * 128 + 64, es::simd<uint32_t, 64>(dw.template select<64, 1>(64)), kToL2);
            if constexpr (!MINS)
                if (p32)
                    iqd::each<DS>([&](auto step) SYCL_ESIMD_FUNCTION {
                        constexpr int STEP = step;
                        es::block_store<float, 16>(scales + size_t((b * 8 + IB) * DS + STEP) * pad + row0, F16(c.template scale<STEP>(IB)), kAl64);
                    });
        });
        const size_t block = size_t(b) * pad;
        if (!p32) es::block_store<float, 16>(units + block + row0, F16(c.unit()), kAl64);
        if constexpr (MINS) {
            es::block_store<float, 16>(neg_mins + block + row0, F16(c.neg_min()), kAl64);
            es::simd<uint32_t, 128> m = C::mins(tile);
            const unsigned side = unsigned(side_pitch(K)) - 1u, height = unsigned(n) - 1u;
            iqd::each<2>([&](auto i) SYCL_ESIMD_FUNCTION {
                constexpr int I = i;
                esx::lsc_store_2d<uint32_t, 8, 8>(reinterpret_cast<uint32_t*>(mins), side, height, side, b * 8, row0 + I * 8,
                                                  es::simd<uint32_t, 64>(m.template select<64, 1>(I * 64)));
            });
        }
        // The GEMM stages whole groups of 64 rows. It takes codes and mins from n on for zero without reading them. Their planes are made zero here, by
        // the tiles of the last 16 rows, each for its own 256 K.
        if (row0 + 16 == n) {
            #pragma unroll 1
            for (int row = n; row < pad; row += 16) {
                if constexpr (!MINS)
                    if (p32) {
                        #pragma unroll 1
                        for (int s = b * 8 * DS; s < (b + 1) * 8 * DS; ++s) es::block_store<float, 16>(scales + size_t(s) * pad + row, F16(0.0f), kAl64);
                    }
                if (!p32) es::block_store<float, 16>(units + block + row, F16(0.0f), kAl64);
                if constexpr (MINS) es::block_store<float, 16>(neg_mins + block + row, F16(0.0f), kAl64);
            }
        }
    }
    // 16 K of 16 rows, four codes to a dword.
    template <int STEP, int IB>
    ESIMD_INLINE static void put(C& c, es::simd<uint32_t, 128>& v) SYCL_ESIMD_FUNCTION {
        c.template sub_scale<STEP>(IB);
        c.template codes<STEP>([&](auto j, U16 four) SYCL_ESIMD_FUNCTION {
            constexpr int AT = (STEP * 4 + decltype(j)::value) * 16;
            v.template select<16, 1>(AT) = four;
        });
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The GEMM, after q8p::Q8TeamKernel: 32 threads for 256 rows x 64 columns of y. The weights of 256 K go from L2 through SLM once per work-group,
// in three buffers with a split barrier; the loading threads rotate. TWO: a scale of W per 16 K.
//
// What a DPAS costs in p32: 4096 products, 16 clocks of XMX, and in mac() 16 FMAs of 16 lanes, 16 clocks of the FP32 pipe. Both would allow 360 TOPS.
// The FMAs are per 32 K, as the scales of W and x are, so more K per step does not save any. `chain` and `mins` have 16 and 24 FMAs per 256 K and
// 8 rows, an eighth and three sixteenths of p32. The loads are the tighter end:
//   Tall   32 rows x 16 columns per thread, v1   a byte of x serves 16 columns: 210 TOPS at the 7 TB/s of L2
//   Wide   16 rows x 32 columns                  32 columns, and whole cache lines of x. The weights are read twice as often, but from SLM
// Both have 2048 threads for 512 rows x 2048 columns and give the same bits. try_launch() takes Wide; Tall is there for the test to compare.
// ---------------------------------------------------------------------------------------------------------------------
template <int MT_, int NT_, int WM_, int XB_>
struct Tile { static constexpr int MT = MT_, NT = NT_, WM = WM_, XB = XB_; };   // 8 MT x 16 NT per thread, WM of them along M, 32 XB K of x per load
using Wide = Tile<2, 2, 16, 2>;
using Tall = Tile<4, 1, 8, 1>;

struct StripArgs {
    const int8_t* w;   // see code_at()
    const float* d;    // [K / 32 or K / 16][npad]. p32 alone
    const int8_t* x;   // [mpad][ldx], at the first K of the strip
    const float* s;    // [K / 32 (p32) or K / 256][mpad], the same
    float* y;          // [M][ldy], at the first column of the strip
    int M, n, K, ldx, ldy, npad, mpad;
    bool more;         // y holds the sum of the K before these
    // chain and mins: units. mins alone: the others.
    const float *units, *neg_mins;   // [K / 256][npad]
    const uint8_t* mins;             // [n][side_pitch(K)]
    const int8_t* sums;              // [mpad][sums_pitch], at the first K of x: 256 K are half a cache line, too little to start a surface at
    int sums_pitch, sums_at;         // sums_at: dwords from there to the first K of the strip
};

// acc += s * (d * dot) for eight rows. dot comes as the FP32 1.5 * 2^23 + dot and off is -1.5 * 2^23 * d, exact since d has at most 17
// significant bits, and a unit of chain_all 22. So the first fma is d * dot, rounded once, and takes the bias out on the way.
ESIMD_INLINE void mac(Acc& acc, const es::simd<int32_t, 128>& bias, const es::simd<int8_t, 512>& w, const es::simd<int8_t, 256>& x, const F16& d,
                      const F16& off, const es::simd<float, 8>& s) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> i = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, w, x);
    auto f = i.template bit_cast_view<float>();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const F16 p = esx::fma<float, 16>(F16(f.template select<16, 1>(r * 16)), d, off);
        acc.template select<16, 1>(r * 16) = esx::fma<float, 16>(p, F16(float(s[r])), F16(acc.template select<16, 1>(r * 16)));
    }
}

using Dots = es::simd<int32_t, 128>;   // [8 rows of x][16 columns of y]

// AHEAD (gemm_v2): sum_256 loads the scales of x and the units before the DPAS, not behind them, where every thread waits for them.
template <class T, bool TWO, Math MATH = Math::p32, bool AHEAD = false>
struct StripQ8pTeamKernel : Props {
    static constexpr bool P32 = MATH == Math::p32, MINS = MATH == Math::mins;
    static_assert((!TWO || P32) && (!AHEAD || MATH == Math::chain));
    static constexpr int MT = T::MT, NT = T::NT, WM = T::WM, XB = T::XB, WN = 2, WG = WM * WN, NB = 3, DS = TWO ? 2 : 1;
    static constexpr int ROWS = 8 * MT * WM, COLS = 16 * NT * WN, CT = NT * WN, KC = 256, KB = KC / 32, UNITS = CT * (KC / 64);
    // A buffer: codes, then the scales of p32, or units, or units, -dmin and mins.
    static constexpr uint32_t DOFF = CT * KB * 512, UOFF = DOFF + (P32 ? CT * KB * DS * 64 : 0), LOFF = UOFF + (P32 ? 0 : CT * 64),
                              COFF = LOFF + (MINS ? CT * 64 : 0), BUF = COFF + (MINS ? CT * 512 : 0), SLM = NB * BUF;
    static_assert(MT * NT == 4 && ROWS == kTeamRows && kTeamCols % COLS == 0 && KB % XB == 0);
    static_assert(UNITS <= WG && WG % UNITS == 0 && 64 % WG == 0 && SLM <= uint32_t(WG) * 2048);   // 64 threads and 128 KiB per core
    StripArgs a;

    ESIMD_INLINE void stage(int n0, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % CT, j = u / CT * 2;   // blocks j and j + 1 of the step: 1 KiB in one piece
            const bool there = n0 + c * 16 < a.n;   // else the codes are zero, and nobody has written them
            const uint32_t* const codes = reinterpret_cast<const uint32_t*>(a.w + code_at(a.K, n0 / 16 + (there ? c : 0), step * KB + j));
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int block = step * KB + j + i;
                const uint32_t o = uint32_t((j + i) * CT + c);
                es::simd<uint32_t, 64> v0 = 0u, v1 = 0u;   // 32 K x 16 columns, VNNI
                if (there) {
                    v0 = es::block_load<uint32_t, 64>(codes + i * 128, kFromL2);
                    v1 = es::block_load<uint32_t, 64>(codes + i * 128 + 64, kFromL2);
                }
                es::slm_block_store<uint32_t, 64>(buf + o * 512u, v0, kAl64);
                es::slm_block_store<uint32_t, 64>(buf + o * 512u + 256u, v1, kAl64);
                if constexpr (P32) {
                    #pragma unroll
                    for (int e = 0; e < DS; ++e)   // up to npad, a multiple of 64: UnpackKernel has written zeros from n on
                        es::slm_block_store<float, 16>(buf + DOFF + (o * DS + e) * 64u,
                                                       F16(es::block_load<float, 16>(a.d + size_t(block * DS + e) * a.npad + n0 + c * 16, kAl64)), kAl64);
                }
            }
            if constexpr (!P32) {
                if (j != 0) continue;   // what there is once per 256 K
                const size_t at = size_t(step) * a.npad + n0 + c * 16;
                es::slm_block_store<float, 16>(buf + UOFF + c * 64u, F16(es::block_load<float, 16>(a.units + at, kAl64)), kAl64);
                if constexpr (MINS) {
                    es::slm_block_store<float, 16>(buf + LOFF + c * 64u, F16(es::block_load<float, 16>(a.neg_mins + at, kAl64)), kAl64);
                    const unsigned side = unsigned(side_pitch(a.K)) - 1u, height = unsigned(a.n) - 1u;   // rows from n on read as zero
                    es::simd<uint32_t, 128> v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        reinterpret_cast<const uint32_t*>(a.mins), side, height, side, step * 8, n0 + c * 16);
                    es::slm_block_store<uint32_t, 64>(buf + COFF + c * 512u, es::simd<uint32_t, 64>(v.template select<64, 1>(0)), kAl64);
                    es::slm_block_store<uint32_t, 64>(buf + COFF + c * 512u + 256u, es::simd<uint32_t, 64>(v.template select<64, 1>(64)), kAl64);
                }
            }
        }
    }
    // Step b of chain and mins, 256 K.
    ESIMD_INLINE void sum_256(Acc (&acc)[NT][MT], uint32_t buf, int b, int ln, int m0) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(a.M) - 1u, pitch = unsigned(a.ldx) - 1u;
        Dots t[NT][MT];
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) t[c][i] = kBias;
        }
        es::simd<float, 8 * MT> s;
        F16 units[NT];
        const auto scales = [&]() SYCL_ESIMD_FUNCTION {
            s = es::block_load<float, 8 * MT>(a.s + size_t(b) * a.mpad + m0, kAl64);
            #pragma unroll
            for (int c = 0; c < NT; ++c) units[c] = es::slm_block_load<float, 16>(buf + UOFF + uint32_t(ln * NT + c) * 64u, kAl64);
        };
        if constexpr (AHEAD) scales();
        #pragma unroll 1
        for (int j = 0; j < KB; j += XB) {
            es::simd<uint32_t, 64 * MT * XB> x = esx::lsc_load_2d<uint32_t, 8, 8 * MT, XB, false, false>(   // rows from M on read as zero
                reinterpret_cast<const uint32_t*>(a.x), width, height, pitch, (b * KB + j) * 8, m0);
            auto xb = x.template bit_cast_view<int8_t>();   // [XB][8 MT rows][32 K]
            #pragma unroll
            for (int h = 0; h < XB; ++h) {
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const uint32_t o = uint32_t((j + h) * CT + ln * NT + c);
                    es::simd<int8_t, 512> w;
                    w.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(buf + o * 512u, kAl64);
                    w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, kAl64);
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        t[c][i] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(t[c][i], w, es::simd<int8_t, 256>(xb.template select<256, 1>((h * MT + i) * 256)));
                }
            }
        }
        // To FP32 as in mac(), exact up to the one rounding of d * dot.
        if constexpr (!AHEAD) s = es::block_load<float, 8 * MT>(a.s + size_t(b) * a.mpad + m0, kAl64);
        es::simd<uint32_t, 64 * MT> side;
        if constexpr (MINS)
            side = esx::lsc_load_2d<uint32_t, 8, 8 * MT, 1, false, false>(
                reinterpret_cast<const uint32_t*>(a.sums), unsigned(a.sums_pitch) - 1u, height, unsigned(a.sums_pitch) - 1u, a.sums_at + b * 8, m0);
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            const uint32_t col = uint32_t(ln * NT + c);
            F16 d;
            if constexpr (AHEAD) d = units[c];
            else d = es::slm_block_load<float, 16>(buf + UOFF + col * 64u, kAl64);
            [[maybe_unused]] const F16 off = d * -kBiasF;
            F16 low;
            es::simd<uint8_t, 512> lw;
            if constexpr (MINS) {
                low = es::slm_block_load<float, 16>(buf + LOFF + col * 64u, kAl64);
                lw.template select<256, 1>(0) = es::slm_block_load<uint8_t, 256>(buf + COFF + col * 512u, kAl64);
                lw.template select<256, 1>(256) = es::slm_block_load<uint8_t, 256>(buf + COFF + col * 512u + 256u, kAl64);
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                Dots ms;
                if constexpr (MINS)
                    ms = xmx::dpas<8, 8, int32_t, uint8_t, int8_t>(lw, es::simd<int8_t, 256>(side.template bit_cast_view<int8_t>().template select<256, 1>(i * 256)));
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    F16 p;
                    if constexpr (MINS) {
                        // Single-rounding dot_f*d + prod2 plus exact residual of ms_f*low so severe cancellation stays < 1 ULP.
                        const F16 dot_f = F16(t[c][i].template bit_cast_view<float>().template select<16, 1>(r * 16)) - kBiasF;
                        const F16 ms_f = F16(es::simd<int32_t, 16>(ms.template select<16, 1>(r * 16)));
                        const F16 prod2 = ms_f * low;
                        const F16 err2 = esx::fma<float, 16>(ms_f, low, -prod2);
                        p = esx::fma<float, 16>(dot_f, d, prod2) + err2;
                    } else {
                        p = esx::fma<float, 16>(F16(t[c][i].template bit_cast_view<float>().template select<16, 1>(r * 16)), d, off);
                    }
                    acc[c][i].template select<16, 1>(r * 16) = esx::fma<float, 16>(p, F16(float(s[i * 8 + r])), F16(acc[c][i].template select<16, 1>(r * 16)));
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(0)), ln = id % WN, M = a.M;
        const int gx_tot = (a.n + COLS - 1) / COLS, gy_tot = (M + ROWS - 1) / ROWS;
        const GroupXY g = panel_swizzle(int(it.get_group(0)), gx_tot, gy_tot);
        const int n0 = g.gx * COLS, m0 = g.gy * ROWS + id / WN * (8 * MT), n1 = n0 + ln * (16 * NT);
        const bool live = m0 < M && n1 < a.n;   // the others still load and meet every barrier
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(M) - 1u, pitch = unsigned(a.ldx) - 1u;
        const es::simd<int32_t, 128> bias = kBias;
        Acc acc[NT][MT];
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[c][i] = 0.0f;
        }
        if (live && a.more) {   // rows from M on and columns from n on read as zero
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    acc[c][i] = esx::lsc_load_2d<float, 16, 8, 1, false, false>(a.y, unsigned(a.n) * 4u - 1u, height, unsigned(a.ldy) * 4u - 1u,
                                                                                 n1 + c * 16, m0 + i * 8);
            }
        }
        es::simd<int8_t, 512> w0 = int8_t(0), w1 = int8_t(0);   // TWO: the second half of w0 and the first of w1 stay zero

        const int steps = a.K / KC;
        stage(n0, id, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < steps; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < steps) stage(n0, id, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(b % NB) * BUF;
            if constexpr (!P32) {
                if (live) sum_256(acc, buf, b, ln, m0);
            } else if (live) {
                #pragma unroll 1
                for (int j = 0; j < KB; j += XB) {
                    es::simd<uint32_t, 64 * MT * XB> x = esx::lsc_load_2d<uint32_t, 8, 8 * MT, XB, false, false>(   // rows from M on read as zero
                        reinterpret_cast<const uint32_t*>(a.x), width, height, pitch, (b * KB + j) * 8, m0);
                    auto xb = x.template bit_cast_view<int8_t>();   // [XB][8 MT rows][32 K]
                    #pragma unroll
                    for (int h = 0; h < XB; ++h) {
                        es::simd<float, 8 * MT> s = es::block_load<float, 8 * MT>(a.s + size_t(b * KB + j + h) * a.mpad + m0, kAl64);
                        #pragma unroll
                        for (int c = 0; c < NT; ++c) {
                            const uint32_t o = uint32_t((j + h) * CT + ln * NT + c);
                            w0.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(buf + o * 512u, kAl64);
                            const F16 d0 = es::slm_block_load<float, 16>(buf + DOFF + o * DS * 64u, kAl64), off0 = d0 * -kBiasF;
                            if constexpr (TWO) {
                                w1.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, kAl64);
                                const F16 d1 = es::slm_block_load<float, 16>(buf + DOFF + (o * DS + 1) * 64u, kAl64), off1 = d1 * -kBiasF;
                                #pragma unroll
                                for (int i = 0; i < MT; ++i)
                                    mac(acc[c][i], bias, w0, xb.template select<256, 1>((h * MT + i) * 256), d0, off0, s.template select<8, 1>(i * 8));
                                #pragma unroll
                                for (int i = 0; i < MT; ++i)
                                    mac(acc[c][i], bias, w1, xb.template select<256, 1>((h * MT + i) * 256), d1, off1, s.template select<8, 1>(i * 8));
                            } else {
                                w0.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, kAl64);
                                #pragma unroll
                                for (int i = 0; i < MT; ++i)
                                    mac(acc[c][i], bias, w0, xb.template select<256, 1>((h * MT + i) * 256), d0, off0, s.template select<8, 1>(i * 8));
                            }
                        }
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            if (n1 + c * 16 >= a.n) continue;
            #pragma unroll
            for (int i = 0; i < MT; ++i) store(m0 + i * 8, n1 + c * 16, acc[c][i]);
        }
    }
    // The columns of the strip are the surface, the pitch is that of y. A cut-off tile goes row by row.
    ESIMD_INLINE void store(int m, int col, Acc v) const SYCL_ESIMD_FUNCTION {
        if (m + 8 <= a.M) {
            esx::lsc_store_2d<float, 16, 8>(a.y, unsigned(a.n) * 4u - 1u, unsigned(a.M) - 1u, unsigned(a.ldy) * 4u - 1u, col, m, v);
            return;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            if (m + r < a.M) es::block_store<float, 16>(a.y + size_t(m + r) * a.ldy + col, F16(v.template select<16, 1>(r * 16)), kAl64);
    }
};
} // namespace dev

template <class F>
inline bool with_type(uint32_t t, F f) {
    if (is_k23(t)) return k23fast::with_type(t, f);
    return iqfast::with_type(t, f);
}

template <class Kernel>
inline sycl::event submit_team(sycl::queue& q, const dev::StripArgs& a) {
    const size_t gx = size_t(a.n + Kernel::COLS - 1) / Kernel::COLS, gy = size_t(a.M + Kernel::ROWS - 1) / Kernel::ROWS;
    return prof_emit(q.parallel_for(sycl::nd_range<1>(gx * gy * Kernel::WG, Kernel::WG), Kernel{{}, a}));
}

enum class Stage { quant, unpack, gemm };
struct NoWatch { void operator()(Stage, const sycl::event&) const noexcept {} };

// LOSSY, y = W x. The grids of `l` are only read for types that have one, but nothing is written over them for any type. The rooms are
// overwritten. false: nothing was launched and nothing written, *kept is as it was, and the caller takes launch_fast_dpas of the type. `watch` is
// handed the event of every launch, for a test that times them.
template <class Tile = dev::Wide, class Watch = NoWatch>
[[nodiscard]] inline bool try_launch(sycl::queue& q, const iqfast::MuseIquantLuts& l, const Request& r, Watch watch = {}) {
    if (!q.is_in_order()) return false;
    // An address of another context says nothing here. Grids of one are refused below.
    const bool ours = l.base && (!l.bound || l.ctx == q.get_context());
    const Plan p = plan(r, ours ? Room{l.base, iqfast::MuseIquantLuts::kBytes} : Room{});
    if (!p) return false;
    const bool has_grid = !is_k23(r.type) && r.type != GGML_Q2_0;
    if (has_grid && (!l.grid(r.type) || (l.bound && (l.ctx != q.get_context() || l.dev != q.get_device())))) return false;

    const int mpad = pad32(r.M), K = r.K, band = K / 256;
    const bool p32 = p.math == Math::p32;
    const ActLayout at = act_layout(r.M, K, p32, p.sums);
    float* const xs = reinterpret_cast<float*>(p.act + at.scales);
    int8_t* const sums = p.sums ? p.act + at.sums : nullptr;
    if (!act_kept(r, p)) {
        if (r.kept) *r.kept = {};   // until all is launched
        if (p32)
            watch(Stage::quant, prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(mpad / 16), size_t(K / 64)}, {1, size_t(dev::QuantKernel::WG)}),
                                                         dev::QuantKernel{{}, r.x, p.act, xs, r.M, K, mpad})));
        else
            watch(Stage::quant, prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(mpad / dev::QuantKernel256::ROWS), size_t(K / 256)}, {size_t(dev::QuantKernel256::WG), 1}),
                                                         dev::QuantKernel256{{}, r.x, p.act, xs, sums, r.M, K, mpad})));
    }
    const uint32_t* const grid = has_grid ? l.grid(r.type) : nullptr;
    // K is the inner loop: the columns of y of a strip stay in L2 from one part of K to the next.
    for (int n0 = 0; n0 < r.N; n0 += p.chunk) {
        const int n = std::min(p.chunk, r.N - n0), npad = pad64(n);
        for (int k0 = 0; k0 < K; k0 += p.part) {
            const int k = std::min(p.part, K - k0);
            const StripLayout to = strip_layout(r.type, n, k, r.use_p32, r.chain_all);
            const auto plane = [&](size_t offset) { return reinterpret_cast<float*>(p.strip + offset); };
            uint8_t* const mins = reinterpret_cast<uint8_t*>(p.strip + to.mins);
            with_type(r.type, [&]<uint32_t T>() {
                using Kernel = dev::UnpackKernel<T>;
                const size_t tiles = size_t(n / 16) * size_t(k / 256), wg = size_t(Kernel::WG);
                const auto* const w = static_cast<const uint32_t*>(r.w) + (size_t(n0 / 16) * band + k0 / 256) * Kernel::TILE;
                watch(Stage::unpack, prof_emit(q.parallel_for(sycl::nd_range<1>((tiles + wg - 1) / wg * wg, wg),
                                                              Kernel{{}, w, grid, p.strip, plane(to.factors), plane(to.units), plane(to.neg_mins), mins,
                                                                     n, k, npad, band, p32})));
            });
            const dev::StripArgs a{p.strip, plane(to.factors), p.act + k0, xs + size_t(k0 / (p32 ? 32 : 256)) * mpad, r.y + n0, r.M, n, k, K, r.N,
                                   npad, mpad, k0 > 0, plane(to.units), plane(to.neg_mins), mins, sums, side_pitch(K), k0 / 256 * 8};
            const bool two = two_scales(r.type);
            const auto gemm = [&]<class Kernel>(std::type_identity<Kernel>) { watch(Stage::gemm, submit_team<Kernel>(q, a)); };
            using dev::StripQ8pTeamKernel;
            switch (p.math) {
                case Math::p32:
                    two ? gemm(std::type_identity<StripQ8pTeamKernel<Tile, true>>{}) : gemm(std::type_identity<StripQ8pTeamKernel<Tile, false>>{});
                    break;
                case Math::chain:
                    r.gemm_v2 ? gemm(std::type_identity<StripQ8pTeamKernel<Tile, false, Math::chain, true>>{})
                              : gemm(std::type_identity<StripQ8pTeamKernel<Tile, false, Math::chain>>{});
                    break;
                case Math::mins: gemm(std::type_identity<StripQ8pTeamKernel<Tile, false, Math::mins>>{}); break;
            }
        }
    }
    if (r.kept && r.act.p) *r.kept = act_key(r, p);
    return true;
}

#elif !defined(B70_SHARED_HOST_ONLY)   // Xe-LPG builds have no kernels

[[nodiscard]] inline bool try_launch(sycl::queue&, const iqfast::MuseIquantLuts&, const Request&) { return false; }

#endif

} // namespace b70::muse::iqstrip
