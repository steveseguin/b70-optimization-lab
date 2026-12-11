#pragma once
// xmx_nvfp4_scale_pack_ext.hpp: Companion SEP_PACK consumers for Round 18 Rank #1 (namespace ink::nvsp), extending
// src/xmx_nvfp4_scale_pack.hpp so packing all 40 NVFP4 expert tensors in place (0 B extra VRAM) covers 100% of
// ink_run's modes (prompt T > 8, plain M = 1 with INK_DOWN_TAIL=1 or orthogonal INK_DOWN_TAIL=0, DSpark M = 2..8,
// and 1xB70 / 2xB70 split).
//
// Consumers:
//   1. UnpackScalesK + XProd2Raw8<SM, SR, KC, MODE> (prompt T > 8 two-stage scratch consumer, Arm::SEP_PACK):
//      Exact bit-for-bit counterpart to pp2::prod2pp<4, 4, 4, 0/1, pp2::PROD> that unpacks SEP_PACK scales into a
//      strictly disjoint 64-byte-aligned scratch buffer (sc_scratch: 42,467,328 B = 10,616,832 uint32_t = raw 8-bit
//      scale size of all 128 experts of a gate|up layer; down is half that). Note: sc_scratch MUST be strictly disjoint
//      from P/Hp/Y/W/g/st/escale/ecount (NOT engine.hpp's xS at T=512, where engine.hpp aliases xS inside xP), enforced
//      by Prod2Raw8Plan::make's strict non-overlap checks:
//      - Stage 1 (UnpackScalesK, grf_size<128>, reqd_sub_group_size(16), 0 SLM, 0 barriers, 0 spills): 1 sub-group per
//        (expert, block), optionally skipping inactive experts via MoeGroups::ecount, reads the block's descriptors
//        once (lane-parallel gp_make + select_from_group), double-buffers group payload loads, expands via expand_words,
//        and writes coalesced 64-byte (16 lanes x uint32_t 4-step packed) stores to sc_scratch.
//      - Stage 2 (XProd2Raw8<SM, SR, KC, MODE>, grf_size<256>, reqd_sub_group_size(16), 0 spills): identical to
//        pp2::XProd2PP<SM, SR, KC, MODE, pp2::PROD>, reading 64-byte-aligned separated codes from W + ONE single
//        coalesced 64-byte uint32_t 4-step scale load per block slot from sc_scratch (zero in-kernel gp_make/gp_rows/
//        gp_words/select_from_group), with matching work-group-uniform ecount[e] <= 0 guard before reading sc_scratch,
//        feeding pp2::put_words<dev::DevOps> (nvd::DecPP), joint_matrix DPAS, c1/c23 segment folds, and epilogues
//        (identical in FMA and -DINK_NO_FMA).
//      Launched exclusively through immutable host-validated Prod2Raw8Plan::make (Arm::SEP_PACK cert_ok, sc_scratch
//      capacity >= ne * nblk * ceil(steps / 4) * 16 uint32_t, 64-byte alignment, full non-overlap with W/P/Hp/Y/g/st/
//      escale/ecount, optional SYCL event deps for out-of-order queue chaining, and fail-closed device guards).
//   2. XProd2S<SM, SR, KC, MODE> (prompt T > 8 in-kernel SEP_PACK consumer, retained for 3-way A/B comparison):
//      Exact bit-for-bit counterpart to pp2::prod2pp<4, 4, 4, 0, pp2::PROD> (MODE 0, gate|up -> Hp) and
//      pp2::prod2pp<4, 4, 4, 1, pp2::PROD> (MODE 1, down -> Y). Producer (Prod2PackStepper): sub-group sgi writes B
//      tiles sgi * NU + i (for <4, 4, 4>: 1 block x 2 adjacent steps, so 1 plan / payload row / expansion per segment);
//      each lane folds its block's group-ln descriptor into a plan dword once per kernel (gp_make: load_row's bounds
//      rule), each segment broadcasts it (select_from_group) and issues group g + 2's payload row one segment ahead of
//      use; the packed chunk bytes come from targeted kk extraction (gp_words: exact, expand_words fallback when the
//      base add could carry) and a branch-free per-chunk byte queue. The exact (code word, uint8_t scale) feeds
//      pp2::put_words<dev::DevOps> (nvd::DecPP) at the exact SLM words, followed by the exact pp2::PROD joint_matrix
//      DPAS, c1/c23 segment folds, and epilogues (identical in FMA and -DINK_NO_FMA).
//      GRF: grf_size<256>, reqd_sub_group_size(16) — matching incumbent xm::XProd2 and pp2::XProd2PP (tot[2][2] + c1[2][2]
//      + c23[2][2] = 96 GRFs alone, + b[2] 16 + a0..a2 12 = 124 GRFs before DecPP/addresses, so 256 GRFs is required for
//      0 spills and matches incumbent occupancy).
//      Launched exclusively through immutable host-validated Prod2Plan::make (Arm::SEP_PACK cert_ok, geometry,
//      capacities, alignment, overflow, and overlap checks; fail-closed uniform work-group and epilogue guards on card).
//   3. XDownOnlyS (plain M = 1 unfused moe_down consumer, Arm::SEP_PACK):
//      Exact bit-for-bit counterpart to xm::full_prod<1, 1, 4, 2, 128, 8, 1> for orthogonal INK_DOWN_TAIL=0 INK_NVSP=1.
//      Reuses plain_body<Arm::SEP_PACK> (grf_size<128>, reqd_sub_group_size(16), 0 SLM, 0 barriers, 0 spills) and stores
//      FP32 results directly to Y[slot * ldy + blk * 16 + ln]. Launched exclusively through immutable host-validated
//      DownOnlyPlan::make (Arm::SEP_PACK cert_ok, full capacity/alignment/overflow/overlap checks; fail-closed guards).
//
// Build switches (zero macro leakage — every internal/owned macro is #undef'd before exit):
//   -DINK_NVSP_EXT_HOST_ONLY : pure host C++20 (no SYCL), for tools/test_nvsp_ext.cpp (ASan/UBSan).
//   -DINK_NVSP_EXT_ISA_ONLY  : minimal SYCL device build without xmx_moe.hpp / pp2::XProd2PP, for tools/isa_nvsp_ext.cpp
//                              (instantiates ONLY UnpackScalesK, XProd2Raw8<4,4,4,0/1>, XDownOnlyS — 0 unrelated kernels).
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(INK_NVSP_EXT_HOST_ONLY) && !defined(INK_NVSP_HOST_ONLY)
#define INK_NVSP_HOST_ONLY 1
#define INK_NVSP_EXT_OWNS_NVSP_HOST 1
#endif
#if defined(INK_NVSP_EXT_ISA_ONLY) && !defined(INK_NVSP_EXT_HOST_ONLY) && !defined(INK_NVSP_ISA_ONLY)
#define INK_NVSP_ISA_ONLY 1
#define INK_NVSP_EXT_OWNS_NVSP_ISA 1
#endif
#if (defined(INK_NVSP_EXT_HOST_ONLY) || defined(INK_NVSP_EXT_ISA_ONLY)) && !defined(INK_PROD2_PPAIR_HOST_ONLY)
#define INK_PROD2_PPAIR_HOST_ONLY 1
#define INK_NVSP_EXT_OWNS_PP2_HOST 1
#endif

#include "xmx_nvfp4_scale_pack.hpp"
#include "xmx_prod2_ppair.hpp"

#ifdef INK_NVSP_EXT_OWNS_NVSP_HOST
#undef INK_NVSP_HOST_ONLY
#undef INK_NVSP_EXT_OWNS_NVSP_HOST
#endif
#ifdef INK_NVSP_EXT_OWNS_NVSP_ISA
#undef INK_NVSP_ISA_ONLY
#undef INK_NVSP_EXT_OWNS_NVSP_ISA
#endif
#ifdef INK_NVSP_EXT_OWNS_PP2_HOST
#undef INK_PROD2_PPAIR_HOST_ONLY
#undef INK_NVSP_EXT_OWNS_PP2_HOST
#endif

#if defined(__clang__)
#define INK_NVSP_EXT_UNROLL _Pragma("unroll")
#else
#define INK_NVSP_EXT_UNROLL
#endif

namespace ink::nvsp {

constexpr int DOWN_ONLY_SRF = 2;     // matches xm::full_prod<1, 1, 4, 2, 128, 8, 1>
constexpr int PROD2_GRF = 256;       // matches xm::XProd2 / pp2::XProd2PP (96 GRFs of tot/c1/c23 accumulators alone)
constexpr int UNPACK_SG_PER_WG = 8;  // 8 sub-groups (128 work-items) per work-group in UnpackScalesK (grf_size<128>)

// Required uint32_t capacity of sc_scratch for a tensor geometry:
//   ne * nblk * ceil(steps / 4) * 16 uint32_t elements (note: Geo guarantees steps % 8 == 0, so ceil(steps / 4) == steps / 4).
// Production sizes (must be a strictly disjoint 64-byte-aligned scratch buffer, NOT engine.hpp's xS when xS aliases xP):
//   gate|up (128 x 144 x 36 x 16) = 10,616,832 uint32_t = 42,467,328 B
//   down    (128 x 144 x 18 x 16) =  5,308,416 uint32_t = 21,233,664 B
// Returns 0 on invalid geometry or arithmetic overflow.
inline size_t sc_scratch_need_u32(const Geo &g) {
    if (g.ne <= 0 || g.nblk <= 0 || g.steps <= 0) return 0u;
    const size_t su = (size_t)g.steps;
    const size_t npass = su / (size_t)TP + (su % (size_t)TP ? 1u : 0u);
    size_t t0 = 0, t1 = 0, t2 = 0;
    if (!dt::mul_ok((size_t)g.ne, (size_t)g.nblk, t0) ||
        !dt::mul_ok(t0, npass, t1) ||
        !dt::mul_ok(t1, 16u, t2))
        return 0u;
    return t2;
}

// ---- Host-safe SEP_PACK chunk reader shared by XProd2S (device) and tools/test_nvsp_ext.cpp (host ASan/UBSan) ----
// Pack the 4 scale bytes for fixed step-in-chunk offset kk (0..3) across the 4 passes p = 0..3 of a 16-step segment
// into a single uint32_t: byte p = (x.w[p] >> (8 * kk)) & 0xFFu.
// MUT (host test only; always 0 on card):
//   1 = wrong step-in-chunk offset ((kk + 1) & 3)
//   2 = duplicates pass 0 into pass 1
template <int MUT = 0>
inline uint32_t pack_chunk_scales4(const Words4 &x, int kk) {
    const int sh = 8 * (MUT == 1 ? ((kk + 1) & 3) : kk);
    const uint32_t b0 = (x.w[0] >> sh) & 0xFFu;
    const uint32_t b1 = ((MUT == 2 ? x.w[0] : x.w[1]) >> sh) & 0xFFu;
    const uint32_t b2 = (x.w[2] >> sh) & 0xFFu;
    const uint32_t b3 = (x.w[3] >> sh) & 0xFFu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// ---- SEP_PACK lane plan: one dword per (block, group), built lane-parallel once per kernel ----
// gp_make(d, ns, cap) folds load_row's whole per-group bounds rule (width, need, cap check, hostile-offset clamp) into
// one dword so each segment needs only a broadcast plus the loads:
//   bits [0, 21)  clamped payload byte offset >> 3 (always 8-aligned; < 2^24 since off16 * 16 < 2^24)
//   bit  21       ok = (w != 0 && cap >= need); !ok rows are all-zero (every scale byte = base)
//   bits [22, 24) kind: 0 lo nibbles only (w 4 or an invalid width), 1 w 5, 2 w 6, 3 w 8
//   bits [24, 32) base
// cap is saturated at 2^25 (> max off16 * 16 + PAY_SLACK, so a saturated cap never clamps, exactly like load_row).
// MUT (host test only; always 0 on card): 1 cap truncated to 32 bits, 2 need of a 16-step row for every ns,
// 3 hostile offsets not clamped (the test only decodes MUT 3 plans; it never reads through them)
constexpr uint32_t GP_OFF_MASK = (1u << 21) - 1u, GP_OK = 1u << 21;
constexpr uint32_t gp_kind_of_w(uint32_t w) { return w == 5 ? 1u : w == 6 ? 2u : w == 8 ? 3u : 0u; }
constexpr uint32_t gp_kind(uint32_t e) { return (e >> 22) & 3u; }
constexpr uint32_t gp_base(uint32_t e) { return e >> 24; }
constexpr bool gp_ok(uint32_t e) { return (e & GP_OK) != 0u; }
constexpr uint32_t gp_off(uint32_t e) { return (e & GP_OFF_MASK) * 8u; }
constexpr uint32_t gp_width(uint32_t e) { return gp_kind(e) == 1u ? 5u : gp_kind(e) == 2u ? 6u : gp_kind(e) == 3u ? 8u : 4u; }
// largest byte a row of this kind can contribute before the base add (lo nibble | hi bits << 4)
constexpr uint32_t gp_maxres(uint32_t e) { return gp_kind(e) == 3u ? 255u : (16u << gp_kind(e)) - 1u; }
// carry-free plan: base + any residual byte <= 255, so the per-step byte extraction equals expand_words' 32-bit add
constexpr bool gp_fast(uint32_t e) { return gp_base(e) + gp_maxres(e) <= 255u; }

template <int MUT = 0>
inline uint32_t gp_make(uint32_t d, int ns, size_t cap) {
    const uint32_t w = desc_w(d), base = desc_base(d), kind = gp_kind_of_w(w);
    const int nse = (MUT == 2 || ns == SEG) ? SEG : (ns == 4 ? 4 : 8);
    const uint32_t need = (uint32_t)nse * 8u + hi_row_bytes(w, nse) * 16u; // <= 256
    const uint32_t cap32 = MUT == 1 ? (uint32_t)cap : cap > ((size_t)1 << 25) ? (1u << 25) : (uint32_t)cap;
    const bool ok = w != 0u && cap32 >= need;
    uint32_t off = 0u;
    if (ok) {
        off = desc_off16(d) * 16u;
        const uint32_t max_off = (cap32 - need) & ~7u;
        if (MUT != 3 && off > max_off) off = max_off;
    }
    return ((off >> 3) & GP_OFF_MASK) | (ok ? GP_OK : 0u) | (kind << 22) | (base << 24);
}

// One lane's group payload words through plan e: exactly load_row(pay, cap, d, ns, ln) for e = gp_make(d, ns, cap),
// ns in {16, 8, 4}. Every condition is sub-group uniform (e is a broadcast), the loads are those of load_row.
inline RowWords gp_rows_ns(const uint8_t *pay, uint32_t e, int ns, int ln) {
    RowWords r{0u, 0u, 0u, 0u};
    if (!gp_ok(e)) return r;
    const int nse = (ns == SEG) ? SEG : (ns == 4 ? 4 : 8);
    const uint8_t *P = pay + gp_off(e);
    if (nse == SEG) {
        const uint64_t v = ldg<uint64_t>(P + 8 * ln);
        r.lo0 = (uint32_t)v;
        r.lo1 = (uint32_t)(v >> 32);
    } else if (nse == 8) {
        r.lo0 = ldg<uint32_t>(P + 4 * ln);
    } else {
        r.lo0 = ldg<uint16_t>(P + 2 * ln);
    }
    const uint32_t kind = gp_kind(e);
    if (kind == 0u) return r;
    const uint8_t *H = P + (size_t)nse * 8u;
    if (nse == 4) {
        if (kind == 2u) r.hi0 = ldg<uint8_t>(H + ln);
        else if (kind == 3u) r.hi0 = ldg<uint16_t>(H + 2 * ln);
        return r;
    }
    const uint32_t hb = (nse == SEG ? 2u : 1u) << (kind - 1u); // hi_row_bytes: w 5 ns / 8, w 6 ns / 4, w 8 ns / 2
    if (hb == 1u) r.hi0 = ldg<uint8_t>(H + ln);
    else if (hb == 2u) r.hi0 = ldg<uint16_t>(H + 2 * ln);
    else if (hb == 4u) r.hi0 = ldg<uint32_t>(H + 4 * ln);
    else {
        const uint64_t v = ldg<uint64_t>(H + 8 * ln);
        r.hi0 = (uint32_t)v;
        r.hi1 = (uint32_t)(v >> 32);
    }
    return r;
}
inline RowWords gp_rows(const uint8_t *pay, uint32_t e, bool full, int ln) {
    return gp_rows_ns(pay, e, full ? SEG : 8, ln);
}

// bit p (p < 4) of x -> bit 8 p
constexpr uint32_t spread_bit4(uint32_t x) {
    x &= 0xFu;
    x = (x | (x << 14)) & 0x00030003u;
    return (x | (x << 7)) & 0x01010101u;
}

// Targeted extraction: the packed chunk word of step offset kk (byte p = scale of step 4 p + kk) straight from the
// row words, without building the 4 pass words. Byte p of the result before the base add is exactly byte kk of
// expand_words_ns's X[p] before its base add (lo nibble | hi bits << 4, for ANY row words), so the result equals
// pack_chunk_scales4(expand_row(...), kk) whenever the base add cannot carry (gp_fast).
// MUT (host test only): 1 wrong step offset ((kk + 1) & 3), 2 pass 0 duplicated into pass 1
template <int MUT = 0>
inline uint32_t gp_word_fast_ns(const RowWords &r, uint32_t e, int ns, int kk) {
    const int k = MUT == 1 ? ((kk + 1) & 3) : kk;
    if (ns == 4) {
        uint32_t R = (r.lo0 >> (4u * (uint32_t)k)) & 0xFu;
        const uint32_t kind = gp_kind(e);
        if (kind == 3u) R |= ((r.hi0 >> (4u * (uint32_t)k)) & 0xFu) << 4;
        else if (kind == 2u) R |= ((r.hi0 >> (2u * (uint32_t)k)) & 0x3u) << 4;
        if constexpr (MUT == 2) R = (R & 0xFFFF00FFu) | ((R & 0xFFu) << 8);
        return R + gp_base(e) * 0x01010101u;
    }
    const bool full = (ns == SEG);
    const uint32_t s = 8u * (uint32_t)k;
    const uint32_t a = ((r.lo0 >> s) & 0xFFu) | (((r.lo1 >> s) & 0xFFu) << 16);
    uint32_t R = (a | (a << 4)) & 0x0F0F0F0Fu; // byte p: lo nibble of step 4 p + kk
    const uint32_t kind = gp_kind(e);
    if (kind == 3u) { // w 8: hi nibbles, same layout as lo (hi0 = passes 0, 1; hi1 = passes 2, 3)
        const uint32_t h = ((r.hi0 >> s) & 0xFFu) | (((r.hi1 >> s) & 0xFFu) << 16);
        R |= ((h | (h << 4)) & 0x0F0F0F0Fu) << 4;
    } else if (kind == 2u) { // w 6: crumb p of byte kk (16 steps) / of nibble kk (8 steps) -> bits 4, 5 of byte p
        const uint32_t f = full ? ((r.hi0 >> s) & 0xFFu) : ((r.hi0 >> (4u * (uint32_t)k)) & 0xFu);
        R |= spread_crumb(f) << 4;
    } else if (kind == 1u) { // w 5: bit p of nibble kk (16 steps) / of crumb kk (8 steps) -> bit 4 of byte p
        const uint32_t f = full ? ((r.hi0 >> (4u * (uint32_t)k)) & 0xFu) : ((r.hi0 >> (2u * (uint32_t)k)) & 0x3u);
        R |= spread_bit4(f) << 4;
    }
    if constexpr (MUT == 2) R = (R & 0xFFFF00FFu) | ((R & 0xFFu) << 8);
    return R + gp_base(e) * 0x01010101u;
}
template <int MUT = 0>
inline uint32_t gp_word_fast(const RowWords &r, uint32_t e, bool full, int kk) {
    return gp_word_fast_ns<MUT>(r, e, full ? SEG : 8, kk);
}
// The N packed words of consecutive step offsets kk0 .. kk0 + N - 1 of one row, exact for every input: the targeted
// path when carry-free (always, for certified tensors), else expand_words_ns with the plan's width + pack_chunk_scales4
// (bit-identical to the original load_row + expand_row + pack_chunk_scales4 sequence). One uniform branch per row.
// MUT (host test only): 1, 2 as gp_word_fast / pack_chunk_scales4, 6 the targeted path even when the base add carries
template <int MUT, int N>
inline void gp_words_ns(const RowWords &r, uint32_t e, int ns, int kk0, uint32_t *w) {
    constexpr int XM = (MUT == 1 || MUT == 2) ? MUT : 0;
    if (MUT == 6 || gp_fast(e)) {
        INK_NVSP_EXT_UNROLL
        for (int k = 0; k < N; ++k) w[k] = gp_word_fast_ns<XM>(r, e, ns, kk0 + k);
    } else {
        Words4 x;
        expand_words_ns(r.lo0, r.lo1, r.hi0, r.hi1, gp_base(e), gp_width(e), ns, x.w);
        INK_NVSP_EXT_UNROLL
        for (int k = 0; k < N; ++k) w[k] = pack_chunk_scales4<XM>(x, kk0 + k);
    }
}
template <int MUT, int N>
inline void gp_words(const RowWords &r, uint32_t e, bool full, int kk0, uint32_t *w) {
    gp_words_ns<MUT, N>(r, e, full ? SEG : 8, kk0, w);
}

// Per-sub-group SEP_PACK producer for XProd2S<SM, SR, KC, MODE>.
// Producer map (B tiles and their SLM words unchanged, so the consumer's DPAS is untouched): sub-group sgi produces
// tiles t = sgi * NU + i (tile index (r * 2 + j) * KC + kk), so its NU units cover NB = max(1, NU / KC) blocks with
// consecutive step offsets. <4, 4, 4>: 1 block x 2 adjacent steps per sub-group (each block shared by 2 sub-groups,
// was 4), i.e. 1 descriptor plan, 1 payload row and 1 row expansion per segment instead of 2.
// Schedule (one barrier per chunk, as before):
//   begin_lanes: chunk 0's code words, then lane g's descriptor of group g -> plan el (gp_make, once per kernel)
//   begin_seg0 : rows of groups 0 and 1 issued back-to-back; segment 0's words; chunk 0's scale bytes
//   seg_top(g) : words of segment g + 1 from the rows (and plan) prefetched one segment earlier; q = the next 4 chunk
//                bytes (cur >> 8 | next << 24); then group g + 2's plan broadcast (1 select_from_group per segment) and
//                its rows issued (consumed one full segment of DPAS later)
//   fetch(c)   : code words of chunk c, scale byte = q & 0xFF, q >>= 8 (branch-free, no segment test)
// KC == TP (4): packed uint32 words per unit; other KC dividing SEG: Words4 per block and pass_byte.
// MUT (host test only; always 0 on card):
//   1 = wrong step offset ((kk + 1) & 3) in the byte extraction
//   2 = pass 0 duplicated into pass 1 in the byte extraction
//   3 = skips q >>= 8 between chunks
//   4 = skips the segment refresh (q not rebuilt from the next segment's word at seg_top)
//   5 = stale prefetch: seg_top(g) reloads group g + 1 instead of g + 2
//   6 = targeted extraction even when the base add carries (non-certified payload only)
//   7 = code words fetched with pp2::Geo::unit's step offset while scales / SLM use the producer map
template <int SM, int SR, int KC, int MODE, int MUT = 0>
struct Prod2PackStepper {
    using G = pp2::Geo<SM, SR, KC>;
    using Unit = typename G::Unit;
    static constexpr int NU = G::NU;
    static constexpr int NB = NU > KC ? NU / KC : 1; // blocks per sub-group
    static constexpr int NUB = NU / NB;              // units (consecutive step offsets) per block
    static constexpr bool PK = KC == TP;
    static constexpr int XM = (MUT == 1 || MUT == 2 || MUT == 6) ? MUT : 0;
    static_assert(SEG == pp2::SEGH, "nvsp::Prod2PackStepper: SEG == pp2::SEGH");
    static_assert(MODE == 0 || MODE == 1, "nvsp::Prod2PackStepper: MODE 0 gate|up or 1 down");
    static_assert(NB * NUB == NU && (NB == 1 ? KC % NU == 0 : NUB == KC), "nvsp::Prod2PackStepper: units tile whole blocks");

    // unit i of sub-group sgi (producer map): tile t = sgi * NU + i
    static constexpr Unit unit(int sgi, int i) {
        const int t = sgi * NU + i;
        return Unit{t % KC, (t / KC) % 2, t / (2 * KC)};
    }
    static constexpr int slot(int i) { return i / NUB; }

    const uint8_t *We;
    size_t pay_off, pay_cap, desc_off;
    int ngroups, steps, nff, rb0, sgi, ln;
    const uint8_t *cb[NB]; // code stream of block slot b
    uint32_t el[NB];       // lane g: plan of group g of block slot b
    RowWords pend[NB];     // rows of the next group (prefetched one segment ahead of use)
    uint32_t epend[NB];    // their plan (broadcast once, when the rows were issued)
    uint32_t cur[NU], q[NU]; // KC == TP: packed word of the current segment, queue of the next chunk bytes
    Words4 x0[NB], x1[NB];   // KC != TP: words of segments gcur and gcur + 1
    int gcur;

    Prod2PackStepper(const uint8_t *We_, size_t pay_off_, size_t pay_cap_, size_t desc_off_, int ngroups_, int steps_,
                     int nff_, int rb0_, int sgi_, int ln_)
        : We(We_), pay_off(pay_off_), pay_cap(pay_cap_), desc_off(desc_off_), ngroups(ngroups_), steps(steps_), nff(nff_),
          rb0(rb0_), sgi(sgi_), ln(ln_), cb{}, el{}, pend{}, epend{}, cur{}, q{}, x0{}, x1{}, gcur(-1) {}

    inline int blk_of_slot(int b) const {
        const Unit u = unit(sgi, b * NUB);
        return G::blk(MODE, nff, rb0 + u.r, u.j);
    }
    inline int nseg() const { return (steps + SEG - 1) / SEG; }
    inline int ns_of(int g) const { return imin(SEG, steps - g * SEG); }
    inline int code_kk(int i) const { return MUT == 7 ? G::unit(sgi, i).kk : unit(sgi, i).kk; }

    // the NUB packed words of block slot b from rows rw under plan e
    inline void words(int b, const RowWords &rw, uint32_t e, int ns, uint32_t *w) const {
        gp_words_ns<XM, NUB>(rw, e, ns, unit(sgi, b * NUB).kk, w);
    }
    inline Words4 xwords(const RowWords &rw, uint32_t e, int ns) const {
        Words4 x;
        expand_words_ns(rw.lo0, rw.lo1, rw.hi0, rw.hi1, gp_base(e), gp_width(e), ns, x.w);
        return x;
    }

    // Lane-parallel, once per kernel: chunk 0's code words first (independent of the descriptor -> payload chain),
    // then lane ln's descriptor of group ln of each block slot, folded into its plan.
    inline void begin_lanes(LRaw *raw) {
        INK_NVSP_EXT_UNROLL
        for (int b = 0; b < NB; ++b) cb[b] = We + (size_t)blk_of_slot(b) * (size_t)steps * CSB;
        INK_NVSP_EXT_UNROLL
        for (int i = 0; i < NU; ++i) raw[i] = LRaw{code_fetch1(cb[slot(i)], code_kk(i), ln), 0u};
        INK_NVSP_EXT_UNROLL
        for (int b = 0; b < NB; ++b) {
            const uint32_t d = ln < ngroups
                                   ? ldg<uint32_t>(We + desc_off + ((size_t)blk_of_slot(b) * (size_t)ngroups + (size_t)ln) * 4u)
                                   : 0u;
            el[b] = gp_make(d, imin(SEG, steps - ln * SEG), pay_cap);
        }
    }

    // Segment 0 (bc(b, g) = lane g's el[b], i.e. select_from_group): groups 0 and 1's rows back-to-back, segment 0's
    // words, chunk 0's scale bytes into raw[i].sc.
    template <class BC>
    inline void begin_seg0(const BC &bc, LRaw *raw) {
        const uint8_t *pay = We + pay_off;
        const int ns0 = ns_of(0), ns1 = ns_of(1);
        uint32_t e0[NB];
        RowWords r0[NB];
        INK_NVSP_EXT_UNROLL
        for (int b = 0; b < NB; ++b) {
            e0[b] = bc(b, 0);
            r0[b] = gp_rows_ns(pay, e0[b], ns0, ln);
        }
        if (SEG < steps) {
            INK_NVSP_EXT_UNROLL
            for (int b = 0; b < NB; ++b) {
                epend[b] = bc(b, 1);
                pend[b] = gp_rows_ns(pay, epend[b], ns1, ln);
            }
        }
        if constexpr (PK) {
            INK_NVSP_EXT_UNROLL
            for (int b = 0; b < NB; ++b) words(b, r0[b], e0[b], ns0, &cur[b * NUB]);
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < NU; ++i) {
                q[i] = cur[i];
                raw[i].sc = q[i] & 0xFFu;
            }
        } else {
            INK_NVSP_EXT_UNROLL
            for (int b = 0; b < NB; ++b) x1[b] = xwords(r0[b], e0[b], ns0);
            gcur = -1;
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < NU; ++i) raw[i].sc = pass_byte(x1[slot(i)], unit(sgi, i).kk);
        }
    }

    // Top of segment g, before its chunk loop (the loop's fetches are chunks of segment g and the first of g + 1).
    template <class BC>
    inline void seg_top(int g, const BC &bc) {
        const int ng = nseg();
        const uint8_t *pay = We + pay_off;
        if constexpr (PK) {
            uint32_t nx[NU];
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < NU; ++i) nx[i] = 0u;
            if (g + 1 < ng) {
                const int ns1 = ns_of(g + 1);
                INK_NVSP_EXT_UNROLL
                for (int b = 0; b < NB; ++b) words(b, pend[b], epend[b], ns1, &nx[b * NUB]);
            }
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < NU; ++i) {
                if constexpr (MUT == 4) {
                    q[i] = cur[i] >> 8;
                } else {
                    q[i] = (cur[i] >> 8) | (nx[i] << 24);
                    cur[i] = nx[i];
                }
            }
        } else {
            INK_NVSP_EXT_UNROLL
            for (int b = 0; b < NB; ++b) x0[b] = x1[b];
            if (g + 1 < ng && MUT != 4) {
                const int ns1 = ns_of(g + 1);
                INK_NVSP_EXT_UNROLL
                for (int b = 0; b < NB; ++b) x1[b] = xwords(pend[b], epend[b], ns1);
            }
            gcur = g;
        }
        const int gp = MUT == 5 ? g + 1 : g + 2;
        if (gp < ng) {
            const int nsp = ns_of(gp);
            INK_NVSP_EXT_UNROLL
            for (int b = 0; b < NB; ++b) {
                epend[b] = bc(b, gp);
                pend[b] = gp_rows_ns(pay, epend[b], nsp, ln);
            }
        }
    }

    // Chunk c >= 1 (code word + exact uint8_t scale) for all NU units into raw[NU].
    inline void fetch(int c, LRaw *raw) {
        INK_NVSP_EXT_UNROLL
        for (int i = 0; i < NU; ++i) raw[i].cw = code_fetch1(cb[slot(i)], c * KC + code_kk(i), ln);
        if constexpr (PK) {
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < NU; ++i) {
                raw[i].sc = q[i] & 0xFFu;
                if constexpr (MUT != 3) q[i] >>= 8;
            }
        } else {
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < NU; ++i) {
                const int k = c * KC + unit(sgi, i).kk, s1 = (gcur + 1) * SEG;
                raw[i].sc = k >= s1 ? pass_byte(x1[slot(i)], k - s1) : pass_byte(x0[slot(i)], k - gcur * SEG);
            }
        }
    }
};

// ---- Host-safe & device-shared UnpackScalesK lane body + XProd2Raw8 chunk fetcher ----
// Unpacks all ngroups of one (expert, blk) for lane ln from SEP_PACK payload into sc_blk[pass * 16 + ln], where
// each uint32_t holds the 4 consecutive step scales s[4p+0] | (s[4p+1] << 8) | (s[4p+2] << 16) | (s[4p+3] << 24)
// (the exact coalesced 64-byte per-pass layout expected by Prod2Raw8Fetcher / fetch4t).
// bc(g) returns lane g's precomputed plan dword el = gp_make(desc[blk * ngroups + ln], imin(SEG, steps - ln * SEG), pay_cap).
// Double-buffers group g + 1's payload loads ahead of group g's expand_words + stores.
// MUT (host test only; always 0 on card):
//   1 = skips storing passes 2..3 of full 16-step groups
//   2 = duplicates pass 0 into pass 1 on 8-step tail groups
//   3 = prefetches group g instead of group g + 1
//   4 = treats 8-step tail group as 16-step (caller must also use gp_make<2> for el to remain memory-safe)
//   5 = swaps passes 0 and 1 in every group
template <int MUT = 0, class BC>
inline void unpack_block_scales_lane(const uint8_t *pay, int steps, int ngroups, int ln,
                                     const BC &bc, uint32_t *sc_blk) {
    if (ngroups <= 0) return;
    uint32_t e_cur = bc(0);
    int ns_cur = imin(SEG, steps);
    int ns_cur_eff = (MUT == 4) ? SEG : ns_cur;
    RowWords rw_cur = gp_rows_ns(pay, e_cur, ns_cur_eff, ln);
    for (int g = 0; g < ngroups; ++g) {
        uint32_t e_nxt = 0u;
        int ns_nxt = 0;
        int ns_nxt_eff = 0;
        RowWords rw_nxt{0u, 0u, 0u, 0u};
        if (g + 1 < ngroups) {
            e_nxt = bc(MUT == 3 ? g : (g + 1));
            ns_nxt = imin(SEG, steps - (g + 1) * SEG);
            ns_nxt_eff = (MUT == 4) ? SEG : ns_nxt;
            rw_nxt = gp_rows_ns(pay, e_nxt, ns_nxt_eff, ln);
        }
        Words4 x;
        expand_words_ns(rw_cur.lo0, rw_cur.lo1, rw_cur.hi0, rw_cur.hi1, gp_base(e_cur), gp_width(e_cur), ns_cur_eff, x.w);
        uint32_t *dst = sc_blk + (size_t)(g * (SEG / TP)) * 16u + (size_t)ln;
        if constexpr (MUT == 5) {
            dst[0 * 16] = x.w[1];
            if (ns_cur >= 8) dst[1 * 16] = x.w[0];
        } else {
            dst[0 * 16] = x.w[0];
            if (ns_cur >= 8) dst[1 * 16] = (MUT == 2 && ns_cur < SEG) ? x.w[0] : x.w[1];
        }
        if (ns_cur == SEG && MUT != 1) {
            dst[2 * 16] = x.w[2];
            dst[3 * 16] = x.w[3];
        }
        e_cur = e_nxt;
        ns_cur = ns_nxt;
        ns_cur_eff = ns_nxt_eff;
        rw_cur = rw_nxt;
    }
}

// Per-sub-group separated-codes + raw-8bit-scratch fetcher for XProd2Raw8<SM, SR, KC, MODE>.
// Uses the contiguous producer map (tile t = sgi * NU + i), so for <4, 4, 4> (NU = 2, NB = 1, NUB = 2, KC = TP = 4)
// each sub-group touches ONE block per chunk and issues ONE single coalesced 64-byte uint32_t scale load from sc_scratch
// plus 2 coalesced 128-byte code loads from W (zero gp_make / gp_rows / gp_words / select_from_group!).
// MUT (host test only; always 0 on card):
//   1 = wrong step-in-pass scale shift ((s + 1) & 3)
//   2 = reads pass (p > 0 ? p - 1 : 0) instead of pass p
//   3 = wrong code-word step offset ((kk + 1) % KC) while scales / SLM use Prod2Raw8Fetcher::unit
template <int SM, int SR, int KC, int MODE, int MUT = 0>
struct Prod2Raw8Fetcher {
    using G = pp2::Geo<SM, SR, KC>;
    using Unit = typename G::Unit;
    static constexpr int NU = G::NU;
    static constexpr int NB = NU > KC ? NU / KC : 1;
    static constexpr int NUB = NU / NB;
    static_assert(SEG == pp2::SEGH, "nvsp::Prod2Raw8Fetcher: SEG == pp2::SEGH");
    static_assert(MODE == 0 || MODE == 1, "nvsp::Prod2Raw8Fetcher: MODE 0 gate|up or 1 down");
    static_assert(NB * NUB == NU && (NB == 1 ? KC % NU == 0 : NUB == KC), "nvsp::Prod2Raw8Fetcher: units tile whole blocks");

    static constexpr Unit unit(int sgi, int i) {
        const int t = sgi * NU + i;
        return Unit{t % KC, (t / KC) % 2, t / (2 * KC)};
    }
    static constexpr int slot(int i) { return i / NUB; }

    const uint8_t *cb[NB];
    const uint32_t *sb[NB];
    int sgi, ln;

    Prod2Raw8Fetcher(const uint8_t *We, const uint32_t *sc_e, int steps, int nff, int rb0, int sgi_, int ln_)
        : cb{}, sb{}, sgi(sgi_), ln(ln_) {
        const int npass = steps / TP;
        INK_NVSP_EXT_UNROLL
        for (int b = 0; b < NB; ++b) {
            const Unit u = unit(sgi, b * NUB);
            const int blk = G::blk(MODE, nff, rb0 + u.r, u.j);
            cb[b] = We + (size_t)blk * (size_t)steps * CSB;
            sb[b] = sc_e + (size_t)blk * (size_t)npass * 16u;
        }
    }

    inline void fetch(int c, LRaw *raw) const {
        if constexpr (KC == TP) {
            INK_NVSP_EXT_UNROLL
            for (int b = 0; b < NB; ++b) {
                const int p = (MUT == 2 && c > 0) ? (c - 1) : c;
                const uint32_t sc4 = ldg<uint32_t>(reinterpret_cast<const uint8_t *>(sb[b] + (size_t)p * 16u + (size_t)ln));
                INK_NVSP_EXT_UNROLL
                for (int u_i = 0; u_i < NUB; ++u_i) {
                    const int i = b * NUB + u_i;
                    const int kk = unit(sgi, i).kk;
                    const int ckk = MUT == 3 ? ((kk + 1) % KC) : kk;
                    const int sh = 8 * (MUT == 1 ? ((kk + 1) & 3) : kk);
                    raw[i] = LRaw{code_fetch1(cb[b], c * KC + ckk, ln), (sc4 >> sh) & 0xFFu};
                }
            }
        } else {
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < NU; ++i) {
                const int b = slot(i);
                const int kk = unit(sgi, i).kk;
                const int ckk = MUT == 3 ? ((kk + 1) % KC) : kk;
                const int k = c * KC + kk;
                const int p = (MUT == 2 && (k >> 2) > 0) ? ((k >> 2) - 1) : (k >> 2);
                const int s = MUT == 1 ? (((k & 3) + 1) & 3) : (k & 3);
                const uint32_t sc4 = ldg<uint32_t>(reinterpret_cast<const uint8_t *>(sb[b] + (size_t)p * 16u + (size_t)ln));
                raw[i] = LRaw{code_fetch1(cb[b], c * KC + ckk, ln), (sc4 >> (8 * s)) & 0xFFu};
            }
        }
    }
};

// ---- Host-safe immutable plans & validators ----
struct ProdTiles {
    const int32_t *tile_exp = nullptr;
    const int32_t *tile_s0 = nullptr;
    const int32_t *tile_n = nullptr;
    const int32_t *slots = nullptr; // required for MODE 1 (down); optional (checked if non-null) for MODE 0
    size_t tiles_cap = 0;
    size_t slots_cap = 0;
};

struct SuperTiles {
    const int32_t *t0 = nullptr;
    const int32_t *n = nullptr;
    const int32_t *count = nullptr;
    int sm = 0;
    size_t cap = 0;
};

template <class CertT>
struct Prod2ArgsBase {
    CertT cert;                   // SEP_PACK tensor: MODE 0 (rows 2*nff, cols), MODE 1 (rows nrb*32, cols == nff)
    int sm = 4, sr = 4, kc = 4;   // super-tile geometry (must match XProd2S<SM, SR, KC, MODE>)
    int mode = 0;                 // 0 = gate|up -> Hp, 1 = down -> Y
    int cols = 0, nff = 0, nrb = 0, stb = 0;
    ProdTiles g;
    SuperTiles st;
    const uint16_t *P = nullptr;
    size_t p_cap = 0;             // capacity in uint16_t halfwords (>= tiles_cap * 3 * 16 * cols)
    // MODE 0 only:
    const float *escale = nullptr;
    size_t escale_cap = 0;        // capacity in floats (>= ne when non-null)
    float beta = 0.0f, lb = 0.0f;
    uint16_t *Hp = nullptr;
    size_t hp_cap = 0;            // capacity in uint16_t halfwords (>= tiles_cap * 3 * 16 * nff)
    // MODE 1 only:
    float *Y = nullptr;
    int ldy = 0, y_rows = 0;
    size_t y_cap = 0;             // capacity in floats (>= y_rows * ldy)
};
using Prod2Args = Prod2ArgsBase<Cert>;
using Prod2ViewArgs = Prod2ArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<Prod2ViewArgs>, "nvsp::Prod2ViewArgs must be trivially copyable");

class Prod2Plan {
  public:
    Prod2Plan() = delete;
    Prod2Plan(const Prod2Plan &) = default;
    Prod2Plan(Prod2Plan &&) = default;
    Prod2Plan &operator=(const Prod2Plan &) = delete;
    Prod2Plan &operator=(Prod2Plan &&) = delete;

    static Prod2Plan make(const Prod2ViewArgs &a) {
        using detail::require;
        require(a.mode == 0 || a.mode == 1, "Prod2Plan: mode must be 0 (gate|up) or 1 (down)");
        require(a.sm > 0 && a.sr > 0 && a.kc > 0 && SEG % a.kc == 0 && (2 * a.kc) % a.sm == 0,
                "Prod2Plan: invalid super-tile geometry (sm, sr, kc)");
        require(a.st.sm == a.sm, "Prod2Plan: SuperTiles::sm differs from plan sm");
        require(a.cols > 0 && a.nff > 0 && a.nrb > 0 && a.stb >= 0, "Prod2Plan: invalid dimensions");
        size_t kc16 = 0;
        require(dt::mul_ok(16u, (size_t)a.kc, kc16) && (size_t)a.cols % kc16 == 0,
                "Prod2Plan: cols must be a positive multiple of 16 * kc");
        require(a.nrb % a.sr == 0, "Prod2Plan: nrb must be a multiple of sr");

        if (a.mode == 0) {
            size_t rows2 = 0, nff_exp = 0;
            require(a.nff % 16 == 0 && dt::mul_ok((size_t)a.nff, 2u, rows2) && rows2 <= (size_t)INT_MAX,
                    "Prod2Plan: gate|up nff must be a positive multiple of 16 (2 * nff in int)");
            require(dt::mul_ok((size_t)a.nrb, 16u, nff_exp) && nff_exp == (size_t)a.nff,
                    "Prod2Plan: gate|up requires nrb == nff / 16");
            detail::cert_view_ok(a.cert, (int)rows2, a.cols);
        } else {
            size_t rows_exp = 0;
            require(a.cols == a.nff, "Prod2Plan: down requires cols == nff");
            require(dt::mul_ok((size_t)a.nrb, 32u, rows_exp) && rows_exp <= (size_t)INT_MAX,
                    "Prod2Plan: down nrb * 32 overflows int");
            detail::cert_view_ok(a.cert, (int)rows_exp, a.cols);
        }
        require(a.cert.arm() == Arm::SEP_PACK, "Prod2Plan: requires Arm::SEP_PACK certified tensor");

        // Group tile arrays
        require(a.g.tiles_cap <= (size_t)INT_MAX && a.g.slots_cap <= (size_t)INT_MAX,
                "Prod2Plan: tile / slot capacities overflow int");
        require(a.g.tile_exp && a.g.tile_s0 && a.g.tile_n, "Prod2Plan: group tile arrays missing");
        require(detail::aligned(a.g.tile_exp, 4) && detail::aligned(a.g.tile_s0, 4) && detail::aligned(a.g.tile_n, 4),
                "Prod2Plan: group tile arrays misaligned");
        size_t tb = 0, slb = 0;
        require(detail::bytes_of<int32_t>(a.g.tiles_cap, tb) && dt::range_ok(a.g.tile_exp, tb) &&
                    dt::range_ok(a.g.tile_s0, tb) && dt::range_ok(a.g.tile_n, tb),
                "Prod2Plan: group tile array ranges overflow");
        if (a.mode == 1) {
            require(a.g.slots && detail::aligned(a.g.slots, 4), "Prod2Plan: down requires 4-byte aligned slots array");
            require(detail::bytes_of<int32_t>(a.g.slots_cap, slb) && dt::range_ok(a.g.slots, slb),
                    "Prod2Plan: slots range overflows");
        } else if (a.g.slots) {
            require(detail::aligned(a.g.slots, 4) && detail::bytes_of<int32_t>(a.g.slots_cap, slb) &&
                        dt::range_ok(a.g.slots, slb),
                    "Prod2Plan: slots misaligned or range overflows");
        }

        // Super-tile arrays
        require((size_t)a.stb <= a.st.cap && a.st.cap <= (size_t)INT_MAX, "Prod2Plan: stb exceeds SuperTiles capacity");
        require(a.st.t0 && a.st.n && a.st.count, "Prod2Plan: SuperTiles arrays missing");
        require(detail::aligned(a.st.t0, 4) && detail::aligned(a.st.n, 4) && detail::aligned(a.st.count, 4),
                "Prod2Plan: SuperTiles arrays misaligned");
        size_t stb_b = 0;
        require(detail::bytes_of<int32_t>(a.st.cap, stb_b) && dt::range_ok(a.st.t0, stb_b) &&
                    dt::range_ok(a.st.n, stb_b) && dt::range_ok(a.st.count, 4),
                "Prod2Plan: SuperTiles ranges overflow");

        // Input P (2D block loads require 64-byte base alignment; cols % 128 == 0 ensures 256-byte row pitch)
        size_t per = 0, tile3 = 0, p_need = 0, pb = 0;
        require(dt::mul_ok(16u, (size_t)a.cols, per) && dt::mul_ok(per, 3u, tile3) &&
                    dt::mul_ok(a.g.tiles_cap, tile3, p_need),
                "Prod2Plan: P size overflow");
        require(a.P && detail::aligned(a.P, 64) && a.p_cap >= p_need,
                "Prod2Plan: P null, not 64-byte aligned, or capacity smaller than tiles_cap * 3 * 16 * cols");
        require(detail::bytes_of<uint16_t>(a.p_cap, pb) && dt::range_ok(a.P, pb), "Prod2Plan: P range overflows");

        auto check_no_read_overlap = [&](const void *dst, size_t dst_b, const char *what) {
            require(!dt::overlap(dst, dst_b, a.cert.W(), a.cert.geo().tensor_bytes) &&
                        !dt::overlap(dst, dst_b, a.P, pb) &&
                        !dt::overlap(dst, dst_b, a.g.tile_exp, tb) &&
                        !dt::overlap(dst, dst_b, a.g.tile_s0, tb) &&
                        !dt::overlap(dst, dst_b, a.g.tile_n, tb) &&
                        !(a.g.slots && dt::overlap(dst, dst_b, a.g.slots, slb)) &&
                        !dt::overlap(dst, dst_b, a.st.t0, stb_b) &&
                        !dt::overlap(dst, dst_b, a.st.n, stb_b) &&
                        !dt::overlap(dst, dst_b, a.st.count, 4),
                    what);
        };

        if (a.mode == 0) {
            require(std::isfinite(a.beta) && a.beta > 0.0f && std::isfinite(a.lb),
                    "Prod2Plan: SITU beta must be finite > 0 and linear beta finite");
            size_t es_b = 0;
            if (a.escale) {
                require(a.escale_cap >= (size_t)a.cert.geo().ne && detail::aligned(a.escale, 4) &&
                            detail::bytes_of<float>(a.escale_cap, es_b) && dt::range_ok(a.escale, es_b),
                        "Prod2Plan: escale capacity / alignment");
            }
            size_t ph = 0, htile3 = 0, hp_need = 0, hpb = 0;
            require(dt::mul_ok(16u, (size_t)a.nff, ph) && dt::mul_ok(ph, 3u, htile3) &&
                        dt::mul_ok(a.g.tiles_cap, htile3, hp_need),
                    "Prod2Plan: Hp size overflow");
            require(a.Hp && detail::aligned(a.Hp, 64) && a.hp_cap >= hp_need,
                    "Prod2Plan: Hp null, not 64-byte aligned, or capacity smaller than tiles_cap * 3 * 16 * nff");
            require(detail::bytes_of<uint16_t>(a.hp_cap, hpb) && dt::range_ok(a.Hp, hpb),
                    "Prod2Plan: Hp range overflows");
            check_no_read_overlap(a.Hp, hpb, "Prod2Plan: Hp overlaps a read range");
            if (a.escale) require(!dt::overlap(a.Hp, hpb, a.escale, es_b), "Prod2Plan: Hp overlaps escale");
        } else {
            const size_t out_cols = (size_t)a.nrb * 32u;
            require(a.ldy >= (int)out_cols && a.y_rows >= 0, "Prod2Plan: down requires ldy >= nrb * 32 and y_rows >= 0");
            size_t y_need = 0, yb = 0;
            require(dt::mul_ok((size_t)a.y_rows, (size_t)a.ldy, y_need) && a.y_cap >= y_need,
                    "Prod2Plan: Y capacity smaller than y_rows * ldy");
            require(a.Y && detail::aligned(a.Y, 4) && detail::bytes_of<float>(a.y_cap, yb) && dt::range_ok(a.Y, yb),
                    "Prod2Plan: Y null, misaligned, or range overflows");
            check_no_read_overlap(a.Y, yb, "Prod2Plan: Y overlaps a read range");
        }

        // Grid bounds check
        size_t g1 = 0, g2 = 0, g3 = 0;
        require(dt::mul_ok((size_t)(a.nrb / a.sr), (size_t)a.sm, g1) && dt::mul_ok(g1, (size_t)a.sr, g2) &&
                    dt::mul_ok(g2, 16u, g3) && g3 <= (size_t)INT_MAX,
                "Prod2Plan: grid dim1 overflows int");
        require((size_t)a.stb <= (size_t)INT_MAX, "Prod2Plan: grid dim0 overflows int");
        return Prod2Plan(a);
    }

    static Prod2Plan make(const Prod2Args &a) {
        return make(Prod2ViewArgs{CertView::from(a.cert), a.sm, a.sr, a.kc, a.mode, a.cols, a.nff, a.nrb, a.stb,
                                  a.g, a.st, a.P, a.p_cap, a.escale, a.escale_cap, a.beta, a.lb, a.Hp, a.hp_cap,
                                  a.Y, a.ldy, a.y_rows, a.y_cap});
    }

    const Prod2ViewArgs &args() const { return a_; }
    Arm arm() const { return a_.cert.arm(); }
    const Geo &geo() const { return a_.cert.geo(); }

  private:
    explicit Prod2Plan(const Prod2ViewArgs &a) : a_(a) {}
    const Prod2ViewArgs a_;
};

// Two-stage prompt T > 8 plan: UnpackScalesK (SEP_PACK -> sc_scratch) + XProd2Raw8 (separated codes + sc_scratch)
template <class ProdArgsT>
struct Prod2Raw8ArgsBase {
    ProdArgsT prod;                  // validated via Prod2Plan::make (Arm::SEP_PACK, geometry, P, Hp/Y, g, st)
    uint32_t *sc_scratch = nullptr;  // strictly disjoint 64-byte aligned raw-8 scale scratch (NOT engine xS at T=512)
    size_t sc_scratch_u32 = 0;       // capacity in uint32_t (>= sc_scratch_need_u32(prod.cert.geo))
    const int32_t *ecount = nullptr; // optional [ne] per-expert slot counts (MoeGroups::ecount) for active-expert skip
    size_t ecount_cap = 0;           // capacity in int32_t (>= ne when ecount != nullptr)
};
using Prod2Raw8Args = Prod2Raw8ArgsBase<Prod2Args>;
using Prod2Raw8ViewArgs = Prod2Raw8ArgsBase<Prod2ViewArgs>;
static_assert(std::is_trivially_copyable_v<Prod2Raw8ViewArgs>, "nvsp::Prod2Raw8ViewArgs must be trivially copyable");

class Prod2Raw8Plan {
  public:
    Prod2Raw8Plan() = delete;
    Prod2Raw8Plan(const Prod2Raw8Plan &) = default;
    Prod2Raw8Plan(Prod2Raw8Plan &&) = default;
    Prod2Raw8Plan &operator=(const Prod2Raw8Plan &) = delete;
    Prod2Raw8Plan &operator=(Prod2Raw8Plan &&) = delete;

    static Prod2Raw8Plan make(const Prod2Raw8ViewArgs &a) {
        using detail::require;
        Prod2Plan p = Prod2Plan::make(a.prod);
        const Prod2ViewArgs &pa = p.args();
        const Geo &geo = pa.cert.geo();
        require(geo.steps % TP == 0, "Prod2Raw8Plan: steps must be a multiple of 4");

        const size_t need_u32 = sc_scratch_need_u32(geo);
        require(need_u32 > 0u && a.sc_scratch_u32 >= need_u32,
                "Prod2Raw8Plan: sc_scratch_u32 smaller than ne * nblk * ((steps + 3) / 4) * 16");
        size_t sc_b = 0;
        require(a.sc_scratch && detail::aligned(a.sc_scratch, 64) &&
                    detail::bytes_of<uint32_t>(a.sc_scratch_u32, sc_b) && dt::range_ok(a.sc_scratch, sc_b),
                "Prod2Raw8Plan: sc_scratch null, not 64-byte aligned, or range overflows");

        size_t pb = 0, tb = 0, slb = 0, stb_b = 0;
        require(detail::bytes_of<uint16_t>(pa.p_cap, pb) && detail::bytes_of<int32_t>(pa.g.tiles_cap, tb) &&
                    detail::bytes_of<int32_t>(pa.st.cap, stb_b),
                "Prod2Raw8Plan: buffer byte-size overflow");
        if (pa.g.slots) require(detail::bytes_of<int32_t>(pa.g.slots_cap, slb), "Prod2Raw8Plan: slots byte-size overflow");

        // sc_scratch must be completely disjoint from all read and output buffers
        require(!dt::overlap(a.sc_scratch, sc_b, pa.cert.W(), geo.tensor_bytes) &&
                    !dt::overlap(a.sc_scratch, sc_b, pa.P, pb) &&
                    !dt::overlap(a.sc_scratch, sc_b, pa.g.tile_exp, tb) &&
                    !dt::overlap(a.sc_scratch, sc_b, pa.g.tile_s0, tb) &&
                    !dt::overlap(a.sc_scratch, sc_b, pa.g.tile_n, tb) &&
                    !(pa.g.slots && dt::overlap(a.sc_scratch, sc_b, pa.g.slots, slb)) &&
                    !dt::overlap(a.sc_scratch, sc_b, pa.st.t0, stb_b) &&
                    !dt::overlap(a.sc_scratch, sc_b, pa.st.n, stb_b) &&
                    !dt::overlap(a.sc_scratch, sc_b, pa.st.count, 4),
                "Prod2Raw8Plan: sc_scratch overlaps W, P, g, or st");

        size_t hpb = 0, yb = 0, es_b = 0;
        if (pa.mode == 0) {
            require(detail::bytes_of<uint16_t>(pa.hp_cap, hpb), "Prod2Raw8Plan: Hp byte-size overflow");
            require(!dt::overlap(a.sc_scratch, sc_b, pa.Hp, hpb), "Prod2Raw8Plan: sc_scratch overlaps Hp");
            if (pa.escale) {
                require(detail::bytes_of<float>(pa.escale_cap, es_b), "Prod2Raw8Plan: escale byte-size overflow");
                require(!dt::overlap(a.sc_scratch, sc_b, pa.escale, es_b), "Prod2Raw8Plan: sc_scratch overlaps escale");
            }
        } else {
            require(detail::bytes_of<float>(pa.y_cap, yb), "Prod2Raw8Plan: Y byte-size overflow");
            require(!dt::overlap(a.sc_scratch, sc_b, pa.Y, yb), "Prod2Raw8Plan: sc_scratch overlaps Y");
        }

        if (a.ecount) {
            size_t ec_b = 0;
            require(a.ecount_cap >= (size_t)geo.ne && detail::aligned(a.ecount, 4) &&
                        detail::bytes_of<int32_t>(a.ecount_cap, ec_b) && dt::range_ok(a.ecount, ec_b),
                    "Prod2Raw8Plan: ecount capacity, alignment, or range invalid");
            require(!dt::overlap(a.sc_scratch, sc_b, a.ecount, ec_b), "Prod2Raw8Plan: sc_scratch overlaps ecount");
            if (pa.mode == 0) require(!dt::overlap(pa.Hp, hpb, a.ecount, ec_b), "Prod2Raw8Plan: Hp overlaps ecount");
            else require(!dt::overlap(pa.Y, yb, a.ecount, ec_b), "Prod2Raw8Plan: Y overlaps ecount");
        }

        // UnpackScalesK grid bounds check
        const int nwg_blk = (geo.nblk + UNPACK_SG_PER_WG - 1) / UNPACK_SG_PER_WG;
        size_t ug1 = 0;
        require(dt::mul_ok((size_t)nwg_blk, (size_t)(UNPACK_SG_PER_WG * 16), ug1) && ug1 <= (size_t)INT_MAX,
                "Prod2Raw8Plan: UnpackScalesK grid dim1 overflows int");
        require((size_t)geo.ne <= (size_t)INT_MAX, "Prod2Raw8Plan: UnpackScalesK grid dim0 overflows int");
        return Prod2Raw8Plan(a, p);
    }

    static Prod2Raw8Plan make(const Prod2Raw8Args &a) {
        const Prod2Args &pa = a.prod;
        const Prod2ViewArgs pva{CertView::from(pa.cert), pa.sm, pa.sr, pa.kc, pa.mode, pa.cols, pa.nff, pa.nrb, pa.stb,
                                pa.g, pa.st, pa.P, pa.p_cap, pa.escale, pa.escale_cap, pa.beta, pa.lb, pa.Hp, pa.hp_cap,
                                pa.Y, pa.ldy, pa.y_rows, pa.y_cap};
        return make(Prod2Raw8ViewArgs{pva, a.sc_scratch, a.sc_scratch_u32, a.ecount, a.ecount_cap});
    }

    const Prod2Raw8ViewArgs &args() const { return a_; }
    const Prod2Plan &prod_plan() const { return p_; }
    Arm arm() const { return p_.arm(); }
    const Geo &geo() const { return p_.geo(); }

  private:
    Prod2Raw8Plan(const Prod2Raw8ViewArgs &a, const Prod2Plan &p) : a_(a), p_(p) {}
    const Prod2Raw8ViewArgs a_;
    const Prod2Plan p_;
};

// Load-time one-shot unpack plan: UnpackScalesK over ALL experts of a certified SEP_PACK tensor into a disjoint
// 64-byte-aligned RAW8 scale sidecar (read by launch_prod2_raw8_only with 0 per-visit unpack overhead).
template <class CertT>
struct UnpackScalesArgsBase {
    CertT cert;                  // Arm::SEP_PACK certified tensor
    uint32_t *sc_raw8 = nullptr; // 64-byte aligned destination (>= sc_scratch_need_u32(cert.geo))
    size_t sc_raw8_u32 = 0;      // capacity in uint32_t
};
using UnpackScalesArgs = UnpackScalesArgsBase<Cert>;
using UnpackScalesViewArgs = UnpackScalesArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<UnpackScalesViewArgs>, "nvsp::UnpackScalesViewArgs must be trivially copyable");

class UnpackScalesPlan {
  public:
    UnpackScalesPlan() = delete;
    UnpackScalesPlan(const UnpackScalesPlan &) = default;
    UnpackScalesPlan(UnpackScalesPlan &&) = default;
    UnpackScalesPlan &operator=(const UnpackScalesPlan &) = delete;
    UnpackScalesPlan &operator=(UnpackScalesPlan &&) = delete;

    static UnpackScalesPlan make(const UnpackScalesViewArgs &a) {
        using detail::require;
        detail::cert_view_ok(a.cert, a.cert.geo().rows, a.cert.geo().cols);
        require(a.cert.arm() == Arm::SEP_PACK, "UnpackScalesPlan: requires Arm::SEP_PACK certified tensor");
        const Geo &geo = a.cert.geo();
        require(geo.steps % TP == 0, "UnpackScalesPlan: steps must be a multiple of 4");
        const size_t need_u32 = sc_scratch_need_u32(geo);
        require(need_u32 > 0u && a.sc_raw8_u32 >= need_u32,
                "UnpackScalesPlan: sc_raw8_u32 smaller than ne * nblk * ((steps + 3) / 4) * 16");
        size_t sc_b = 0;
        require(a.sc_raw8 && detail::aligned(a.sc_raw8, 64) &&
                    detail::bytes_of<uint32_t>(a.sc_raw8_u32, sc_b) && dt::range_ok(a.sc_raw8, sc_b),
                "UnpackScalesPlan: sc_raw8 null, not 64-byte aligned, or range overflows");
        require(!dt::overlap(a.sc_raw8, sc_b, a.cert.W(), geo.tensor_bytes),
                "UnpackScalesPlan: sc_raw8 overlaps W");
        const int nwg_blk = (geo.nblk + UNPACK_SG_PER_WG - 1) / UNPACK_SG_PER_WG;
        size_t ug1 = 0;
        require(dt::mul_ok((size_t)nwg_blk, (size_t)(UNPACK_SG_PER_WG * 16), ug1) && ug1 <= (size_t)INT_MAX,
                "UnpackScalesPlan: UnpackScalesK grid dim1 overflows int");
        require((size_t)geo.ne <= (size_t)INT_MAX, "UnpackScalesPlan: UnpackScalesK grid dim0 overflows int");
        return UnpackScalesPlan(a);
    }

    static UnpackScalesPlan make(const UnpackScalesArgs &a) {
        return make(UnpackScalesViewArgs{CertView::from(a.cert), a.sc_raw8, a.sc_raw8_u32});
    }

    const UnpackScalesViewArgs &args() const { return a_; }
    Arm arm() const { return a_.cert.arm(); }
    const Geo &geo() const { return a_.cert.geo(); }

  private:
    explicit UnpackScalesPlan(const UnpackScalesViewArgs &a) : a_(a) {}
    const UnpackScalesViewArgs a_;
};

// Plain M = 1 unfused moe_down (orthogonal INK_DOWN_TAIL=0 INK_NVSP=1 parity with xm::full_prod<1, 1, 4, 2, 128, 8, 1>)
struct DownTiles {
    const int32_t *ntiles = nullptr;
    const int32_t *tile_exp = nullptr;
    const int32_t *tile_s0 = nullptr;
    const int32_t *tile_n = nullptr;
    const int32_t *slots = nullptr;
    size_t tiles_cap = 0;
    size_t slots_cap = 0;
};

template <class CertT>
struct DownOnlyArgsBase {
    CertT cert;                   // SEP_PACK down tensor (rows E, cols nff)
    int cols = 0, rows = 0, tiles = 0;
    DownTiles g;
    const uint16_t *P = nullptr;
    size_t pp = 0, p_cap = 0;     // P capacity in uint16_t halfwords (>= 2 * pp + p_rows * cols)
    bool one = false;
    int p_rows = 0;
    float *Y = nullptr;
    int ldy = 0, y_rows = 0;
    size_t y_cap = 0;             // Y capacity in floats (>= y_rows * ldy)
};
using DownOnlyArgs = DownOnlyArgsBase<Cert>;
using DownOnlyViewArgs = DownOnlyArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<DownOnlyViewArgs>, "nvsp::DownOnlyViewArgs must be trivially copyable");

class DownOnlyPlan {
  public:
    DownOnlyPlan() = delete;
    DownOnlyPlan(const DownOnlyPlan &) = default;
    DownOnlyPlan(DownOnlyPlan &&) = default;
    DownOnlyPlan &operator=(const DownOnlyPlan &) = delete;
    DownOnlyPlan &operator=(DownOnlyPlan &&) = delete;

    static DownOnlyPlan make(const DownOnlyViewArgs &a) {
        using detail::require;
        require(a.cols > 0 && a.rows > 0 && a.cols % 16 == 0, "DownOnlyPlan: cols and rows must be positive (cols % 16 == 0)");
        const int steps = a.cols / 16;
        require(steps % PLAIN_PF == 0 && SEG % PLAIN_PF == 0 && (steps % SEG) % PLAIN_PF == 0,
                "DownOnlyPlan: steps incompatible with PLAIN_PF");
        require(a.rows % (16 * DOWN_ONLY_SRF) == 0, "DownOnlyPlan: rows must be a positive multiple of 32 (16 * SRF)");
        detail::cert_view_ok(a.cert, a.rows, a.cols);
        require(a.cert.arm() == Arm::SEP_PACK, "DownOnlyPlan: requires Arm::SEP_PACK certified tensor");
        require(a_ok(a.P, a.pp, a.cols), "DownOnlyPlan: P block-read alignment (a_ok)");

        require(a.tiles >= 0 && (size_t)a.tiles <= a.g.tiles_cap && a.g.tiles_cap <= (size_t)INT_MAX &&
                    a.g.slots_cap <= (size_t)INT_MAX,
                "DownOnlyPlan: tiles / capacity invalid or overflows int");
        require(a.g.ntiles && a.g.tile_exp && a.g.tile_s0 && a.g.tile_n && a.g.slots,
                "DownOnlyPlan: group arrays missing");
        require(detail::aligned(a.g.ntiles, 4) && detail::aligned(a.g.tile_exp, 4) &&
                    detail::aligned(a.g.tile_s0, 4) && detail::aligned(a.g.tile_n, 4) && detail::aligned(a.g.slots, 4),
                "DownOnlyPlan: group arrays misaligned");
        size_t tb = 0, slb = 0;
        require(detail::bytes_of<int32_t>(a.g.tiles_cap, tb) && detail::bytes_of<int32_t>(a.g.slots_cap, slb) &&
                    dt::range_ok(a.g.ntiles, 4) && dt::range_ok(a.g.tile_exp, tb) && dt::range_ok(a.g.tile_s0, tb) &&
                    dt::range_ok(a.g.tile_n, tb) && dt::range_ok(a.g.slots, slb),
                "DownOnlyPlan: group array ranges overflow");

        require(a.p_rows >= 1 && (!a.one || a.p_rows == 1), "DownOnlyPlan: p_rows invalid (one requires p_rows == 1)");
        size_t prow = 0, pneed = 0, pb = 0;
        require(dt::mul_ok((size_t)a.p_rows, (size_t)a.cols, prow) && a.pp >= prow,
                "DownOnlyPlan: P part stride smaller than its rows");
        require(dt::mul_ok(a.pp, 2u, pneed) && pneed <= SIZE_MAX - prow && pneed + prow <= a.p_cap,
                "DownOnlyPlan: P capacity");
        require(detail::bytes_of<uint16_t>(a.p_cap, pb) && dt::range_ok(a.P, pb), "DownOnlyPlan: P range overflows");

        require(a.ldy >= a.rows && a.y_rows >= 0, "DownOnlyPlan: ldy >= rows and y_rows >= 0 required");
        size_t y_need = 0, yb = 0;
        require(dt::mul_ok((size_t)a.y_rows, (size_t)a.ldy, y_need) && a.y_cap >= y_need,
                "DownOnlyPlan: Y capacity smaller than y_rows * ldy");
        require(a.Y && detail::aligned(a.Y, 4) && detail::bytes_of<float>(a.y_cap, yb) && dt::range_ok(a.Y, yb),
                "DownOnlyPlan: Y null, misaligned, or range overflows");

        require(!dt::overlap(a.Y, yb, a.cert.W(), a.cert.geo().tensor_bytes) &&
                    !dt::overlap(a.Y, yb, a.P, pb) &&
                    !dt::overlap(a.Y, yb, a.g.ntiles, 4) &&
                    !dt::overlap(a.Y, yb, a.g.tile_exp, tb) &&
                    !dt::overlap(a.Y, yb, a.g.tile_s0, tb) &&
                    !dt::overlap(a.Y, yb, a.g.tile_n, tb) &&
                    !dt::overlap(a.Y, yb, a.g.slots, slb),
                "DownOnlyPlan: Y overlaps a read range");

        const int ngr = a.rows / (16 * DOWN_ONLY_SRF);
        size_t g1 = 0, g2 = 0;
        require(dt::mul_ok((size_t)a.tiles, (size_t)ngr, g1) &&
                    dt::mul_ok(g1, (size_t)(DOWN_ONLY_SRF * 16), g2) && g2 <= (size_t)INT_MAX,
                "DownOnlyPlan: grid overflows int");
        return DownOnlyPlan(a);
    }

    static DownOnlyPlan make(const DownOnlyArgs &a) {
        return make(DownOnlyViewArgs{CertView::from(a.cert), a.cols, a.rows, a.tiles, a.g, a.P, a.pp, a.p_cap,
                                     a.one, a.p_rows, a.Y, a.ldy, a.y_rows, a.y_cap});
    }

    const DownOnlyViewArgs &args() const { return a_; }
    Arm arm() const { return a_.cert.arm(); }
    const Geo &geo() const { return a_.cert.geo(); }

  private:
    explicit DownOnlyPlan(const DownOnlyViewArgs &a) : a_(a) {}
    const DownOnlyViewArgs a_;
};

// SYCL-free host metadata validators (nullptr = valid; otherwise diagnostic string)
inline const char *validate_prod2_meta(const Prod2Plan &p, int32_t st_count, const int32_t *st_t0, const int32_t *st_n,
                                       const int32_t *tile_exp, const int32_t *tile_s0, const int32_t *tile_n,
                                       const int32_t *slots) {
    const Prod2ViewArgs &a = p.args();
    if (st_count < 0 || st_count > a.stb) return "st_count out of [0, stb]";
    if (st_count == 0) return nullptr;
    if (!st_t0 || !st_n || !tile_exp || !tile_s0 || !tile_n || (a.mode == 1 && !slots))
        return "null metadata array";
    const int ne = a.cert.geo().ne;
    const int tcap = (int)a.g.tiles_cap;
    const int scap = (int)a.g.slots_cap;
    std::vector<uint8_t> seen_tile((size_t)tcap, 0u);
    std::vector<uint8_t> seen_slot;
    if (a.mode == 1) seen_slot.assign((size_t)a.y_rows, 0u);
    for (int32_t w = 0; w < st_count; ++w) {
        const int32_t t0 = st_t0[w], ntl = st_n[w];
        if (t0 < 0 || ntl <= 0 || ntl > a.sm || t0 > tcap - ntl) return "super-tile [t0, t0 + ntl) out of bounds";
        const int32_t e = tile_exp[t0];
        if (e < 0 || e >= ne) return "tile_exp[t0] out of [0, ne)";
        for (int32_t m = 0; m < ntl; ++m) {
            const int32_t t = t0 + m;
            if (seen_tile[(size_t)t]) return "overlapping super-tile intervals (duplicate tile index)";
            seen_tile[(size_t)t] = 1u;
            if (tile_exp[t] != e) return "tile_exp mismatch inside super-tile";
            const int32_t cnt = tile_n[t];
            if (cnt < 0 || cnt > 16) return "tile_n out of [0, 16]";
            if (a.mode == 1 && cnt > 0) {
                const int32_t s0 = tile_s0[t];
                if (s0 < 0 || s0 > scap - cnt) return "tile_s0 + cnt out of [0, slots_cap]";
                for (int32_t r = 0; r < cnt; ++r) {
                    const int32_t sl = slots[s0 + r];
                    if (sl < 0 || sl >= a.y_rows) return "slots[s0 + r] out of [0, y_rows)";
                    if (seen_slot[(size_t)sl]) return "duplicate output slot across active tiles";
                    seen_slot[(size_t)sl] = 1u;
                }
            }
        }
    }
    return nullptr;
}

inline const char *validate_prod2_raw8_meta(const Prod2Raw8Plan &p, int32_t st_count, const int32_t *st_t0,
                                            const int32_t *st_n, const int32_t *tile_exp, const int32_t *tile_s0,
                                            const int32_t *tile_n, const int32_t *slots,
                                            const int32_t *ecount = nullptr) {
    if (const char *why = validate_prod2_meta(p.prod_plan(), st_count, st_t0, st_n, tile_exp, tile_s0, tile_n, slots))
        return why;
    if (st_count == 0) return nullptr;
    if (p.args().ecount) {
        if (!ecount) return "ecount host mirror required when plan enables active-expert filtering";
        for (int32_t w = 0; w < st_count; ++w) {
            const int32_t e = tile_exp[st_t0[w]];
            if (ecount[e] <= 0) return "active super-tile expert has ecount <= 0";
        }
    }
    return nullptr;
}

inline const char *validate_down_only_meta(const DownOnlyPlan &p, int32_t ntiles, const int32_t *tile_exp,
                                           const int32_t *tile_s0, const int32_t *tile_n, const int32_t *slots) {
    const DownOnlyViewArgs &a = p.args();
    if (ntiles < 0 || ntiles > a.tiles) return "ntiles out of [0, tiles]";
    if (ntiles == 0) return nullptr;
    if (!tile_exp || !tile_s0 || !tile_n || !slots) return "null metadata array";
    const int ne = a.cert.geo().ne;
    const int scap = (int)a.g.slots_cap;
    std::vector<uint8_t> seen_slot((size_t)a.y_rows, 0u);
    for (int32_t t = 0; t < ntiles; ++t) {
        if (tile_exp[t] < 0 || tile_exp[t] >= ne) return "tile_exp out of [0, ne)";
        if (tile_n[t] != 1) return "XDownOnlyS requires tile_n == 1";
        const int32_t s0 = tile_s0[t];
        if (s0 < 0 || s0 >= scap) return "tile_s0 out of [0, slots_cap)";
        if (!a.one && s0 >= a.p_rows) return "tile_s0 out of [0, p_rows)";
        const int32_t sl = slots[s0];
        if (sl < 0 || sl >= a.y_rows) return "slots[tile_s0] out of [0, y_rows)";
        if (seen_slot[(size_t)sl]) return "duplicate output slot across active tiles";
        seen_slot[(size_t)sl] = 1u;
    }
    return nullptr;
}

} // namespace ink::nvsp

#ifndef INK_NVSP_EXT_HOST_ONLY
namespace ink::nvsp {

struct DevProdGroups {
    const int32_t *tile_exp, *tile_s0, *tile_n, *slots;
};

struct DevSuper {
    const int32_t *t0, *n, *count;
};

struct DevDownGroups {
    const int32_t *ntiles, *tile_exp, *tile_s0, *tile_n, *slots;
};

// ---- 1. UnpackScalesK + XProd2Raw8<SM, SR, KC, MODE>: two-stage scratch SEP_PACK prompt consumer ----
// Stage 1: pure-bandwidth unpacker from SEP_PACK into strictly disjoint sc_scratch (42.47 MB for gate|up).
// 1 sub-group (16 lanes) per (expert, block); grf_size<128>, 0 SLM, 0 barriers, 0 spills.
struct UnpackScalesK {
    static constexpr int GRF = 128, SG_PER_WG = UNPACK_SG_PER_WG;
    const uint8_t *W;
    LayoutDev L;
    int nblk;
    const int32_t *st_count; // optional: skip entire launch if st_count[0] <= 0
    const int32_t *ecount;   // optional: skip inactive expert if ecount[e] <= 0
    uint32_t *sc_scratch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        if (st_count && st_count[0] <= 0) return;
        const int e = (int)it.get_group(0);
        if (e < 0 || e >= L.ne) return;
        if (ecount && ecount[e] <= 0) return;

        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int blk = (int)it.get_group(1) * SG_PER_WG + sgi;
        if (blk >= nblk) return;

        const uint8_t *We = W + (size_t)e * L.estride;
        const uint8_t *pay = We + L.pay_off;
        const uint32_t d_lane = ln < L.ngroups
                                    ? ldg<uint32_t>(We + L.desc_off + ((size_t)blk * (size_t)L.ngroups + (size_t)ln) * 4u)
                                    : 0u;
        const uint32_t el = gp_make(d_lane, imin(SEG, L.steps - ln * SEG), L.pay_cap);
        auto bc = [&](int g) -> uint32_t { return sycl::select_from_group(sg, el, g); };

        const int npass = L.steps / TP;
        uint32_t *sc_blk = sc_scratch + ((size_t)e * (size_t)nblk + (size_t)blk) * (size_t)npass * 16u;
        unpack_block_scales_lane(pay, L.steps, L.ngroups, ln, bc, sc_blk);
    }
};

// Stage 2: XProd2Raw8<SM, SR, KC, MODE> — identical to pp2::XProd2PP<SM, SR, KC, MODE, pp2::PROD>, reading
// 64-byte-aligned separated codes from W + ONE coalesced 64-byte uint32_t 4-step scale load per block slot from
// sc_scratch (zero in-kernel gp_make / gp_rows / gp_words / select_from_group; grf_size<256>, 0 spills).
template <int SM, int SR, int KC, int MODE>
struct XProd2Raw8 {
    static_assert(pp2::SEGH % KC == 0 && (2 * KC) % SM == 0, "nvsp::XProd2Raw8: super-tile geometry");
    static_assert(MODE == 0 || MODE == 1, "nvsp::XProd2Raw8: MODE 0 gate|up or 1 down");
    static constexpr int GRF = PROD2_GRF, NM = 2;
    using G = pp2::Geo<SM, SR, KC>;
    using Fetcher = Prod2Raw8Fetcher<SM, SR, KC, MODE>;

    const uint8_t *W;
    size_t estride;
    int ne, nblk;
    const uint32_t *sc_scratch;
    const int32_t *ecount; // optional: if non-null and ecount[e] <= 0, skip work-group before reading sc_scratch
    int cols, nff, tiles_cap, slots_cap, y_rows;
    DevProdGroups g;
    DevSuper st;
    const uint16_t *P;
    dev::ActOp op;
    uint16_t *Hp;
    float *Y;
    int ldy;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> bs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf = sycl::ext::oneapi::bfloat16;

        const int w = (int)it.get_group(0);
        const int stc = st.count[0];
        if (stc <= 0 || w >= stc) return;
        const int t0 = st.t0[w], ntl = st.n[w];
        // Uniform work-group fail-closed metadata guard (no barrier divergence)
        if (t0 < 0 || ntl <= 0 || ntl > SM || t0 > tiles_cap - ntl) return;

        const int e = clamp_expert(g.tile_exp[t0], ne);
        // Work-group-uniform consistency guard with Stage 1 (UnpackScalesK): never read skipped/stale sc_scratch
        if (ecount && ecount[e] <= 0) return;

        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int mt = sgi % SM, rbi = sgi / SM, rb0 = (int)it.get_group(1) * SR;
        const bool active = mt < ntl;
        const int tile_idx = active ? (t0 + mt) : 0;
        const int raw_cnt = active ? g.tile_n[tile_idx] : 0;
        const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > 16 ? 16 : raw_cnt);
        const int steps = cols / 16, nch = steps / KC, npass = steps / TP;
        const uint8_t *We = W + (size_t)e * estride;
        const uint32_t *sc_e = sc_scratch + (size_t)e * (size_t)nblk * (size_t)npass * 16u;
        uint32_t *bw = reinterpret_cast<uint32_t *>(&bs[0]);

        Fetcher fetcher(We, sc_e, steps, nff, rb0, sgi, ln);
        LRaw raw[G::NU];
        auto put = [&](int buf) {
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < G::NU; ++i) {
                const typename G::Unit u = Fetcher::unit(sgi, i);
                pp2::put_words<dev::DevOps>(raw[i].cw, raw[i].sc, bw + G::word(buf, u.r, u.j, u.kk, 0, ln), 16);
            }
        };
        auto lp = [&](size_t off) {
            return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                reinterpret_cast<bf *>(&bs[0]) + off);
        };
        auto gp = [](const bf *p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };

        const size_t per = (size_t)16 * (size_t)cols;
        const bf *Pt = reinterpret_cast<const bf *>(P) + (size_t)(active ? tile_idx : t0) * 3 * per;
        const int rbk = rb0 + rbi;

        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 8, 16, jm::layout::row_major>;
        using B = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        C c1[2][NM], c23[2][NM], tot[2][NM];
        INK_NVSP_EXT_UNROLL
        for (int j = 0; j < 2; ++j)
            INK_NVSP_EXT_UNROLL
            for (int m = 0; m < NM; ++m) jm::joint_matrix_fill(sg, tot[j][m], 0.0f);

        fetcher.fetch(0, raw);
        put(0);
        sycl::group_barrier(it.get_group());

        int c = 0;
        for (int s0 = 0; s0 < steps; s0 += pp2::SEGH) {
            const int ce = sycl::min(steps, s0 + pp2::SEGH) / KC;
            INK_NVSP_EXT_UNROLL
            for (int j = 0; j < 2; ++j)
                INK_NVSP_EXT_UNROLL
                for (int m = 0; m < NM; ++m) {
                    jm::joint_matrix_fill(sg, c1[j][m], 0.0f);
                    jm::joint_matrix_fill(sg, c23[j][m], 0.0f);
                }
            for (; c < ce; ++c) {
                const int buf = c & 1;
                if (c + 1 < nch) fetcher.fetch(c + 1, raw);
                if (active) {
                    INK_NVSP_EXT_UNROLL
                    for (int kk = 0; kk < KC; ++kk) {
                        const int k = c * KC + kk;
                        B b[2];
                        INK_NVSP_EXT_UNROLL
                        for (int j = 0; j < 2; ++j) jm::joint_matrix_load(sg, b[j], lp(G::jm_off(buf, rbi, j, kk)), 32);
                        INK_NVSP_EXT_UNROLL
                        for (int m = 0; m < NM; ++m) {
                            A a0, a1, a2;
                            const bf *pa = Pt + (size_t)(m * 8) * (size_t)cols + (size_t)k * 16;
                            jm::joint_matrix_load(sg, a0, gp(pa), cols);
                            jm::joint_matrix_load(sg, a1, gp(pa + per), cols);
                            jm::joint_matrix_load(sg, a2, gp(pa + 2 * per), cols);
                            INK_NVSP_EXT_UNROLL
                            for (int j = 0; j < 2; ++j) {
                                jm::joint_matrix_mad(sg, c1[j][m], a0, b[j], c1[j][m]);
                                jm::joint_matrix_mad(sg, c23[j][m], a1, b[j], c23[j][m]);
                                jm::joint_matrix_mad(sg, c23[j][m], a2, b[j], c23[j][m]);
                            }
                        }
                    }
                }
                if (c + 1 < nch) put(buf ^ 1);
                sycl::group_barrier(it.get_group());
            }
            INK_NVSP_EXT_UNROLL
            for (int j = 0; j < 2; ++j)
                INK_NVSP_EXT_UNROLL
                for (int m = 0; m < NM; ++m) {
                    jm::joint_matrix_apply(sg, c1[j][m], c23[j][m], [](float &x, float &y) { x = x + y; });
                    jm::joint_matrix_apply(sg, tot[j][m], c1[j][m], [](float &x, float &y) { x = x + y; });
                }
        }

        if (!active) return;
        float *sp = reinterpret_cast<float *>(&bs[0]) + (size_t)sgi * 256;
        auto lps = [&](int off) {
            return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sp + off);
        };
        if constexpr (MODE == 0) {
            const bool sc = op.escale != nullptr;
            const float sv = sc ? op.escale[e] : 1.0f, beta = op.beta, lb = op.lb;
            INK_NVSP_EXT_UNROLL
            for (int m = 0; m < NM; ++m) {
                jm::joint_matrix_apply(sg, tot[0][m], tot[1][m], [=](float &x, float &y) { x = dev::act(x, y, sv, sc, beta, lb); });
                jm::joint_matrix_store(sg, tot[0][m], lps(pp2::c_slm(m, 0, 0)), 16, jm::layout::row_major);
            }
            sycl::group_barrier(sg);
            const size_t ph = (size_t)16 * (size_t)nff;
            uint16_t *ho = Hp + (size_t)tile_idx * 3 * ph + (size_t)rbk * 16 + ln;
            for (int r = 0; r < 16; ++r) {
                const float v = r < cnt ? sp[r * 16 + ln] : 0.0f;
                uint16_t a_p, b_p, d_p;
                split3(v, a_p, b_p, d_p);
                ho[(size_t)r * (size_t)nff] = a_p;
                ho[ph + (size_t)r * (size_t)nff] = b_p;
                ho[2 * ph + (size_t)r * (size_t)nff] = d_p;
            }
        } else {
            const int s0_slot = g.tile_s0[tile_idx];
            INK_NVSP_EXT_UNROLL
            for (int j = 0; j < 2; ++j) {
                INK_NVSP_EXT_UNROLL
                for (int m = 0; m < NM; ++m) jm::joint_matrix_store(sg, tot[j][m], lps(pp2::c_slm(m, 0, 0)), 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                const int row = G::out_row(MODE, nff, rbk, j, ln);
                if (s0_slot >= 0 && slots_cap > 0) {
                    for (int r = 0; r < cnt; ++r) {
                        if (s0_slot > slots_cap - 1 - r) break;
                        const int slot = g.slots[s0_slot + r];
                        if (slot >= 0 && slot < y_rows) Y[(size_t)slot * (size_t)ldy + row] = sp[r * 16 + ln];
                    }
                }
                sycl::group_barrier(sg);
            }
        }
    }
};

// ---- 2. XProd2S<SM, SR, KC, MODE>: prompt T > 8 in-kernel SEP_PACK consumer (retained for 3-way A/B) ----
// Exact bit-for-bit counterpart to pp2::XProd2PP<SM, SR, KC, MODE, pp2::PROD>.
template <int SM, int SR, int KC, int MODE>
struct XProd2S {
    static_assert(pp2::SEGH % KC == 0 && (2 * KC) % SM == 0, "nvsp::XProd2S: super-tile geometry");
    static_assert(MODE == 0 || MODE == 1, "nvsp::XProd2S: MODE 0 gate|up or 1 down");
    static constexpr int GRF = PROD2_GRF, NM = 2;
    using G = pp2::Geo<SM, SR, KC>;

    const uint8_t *W;
    LayoutDev L;
    int cols, nff, tiles_cap, slots_cap, y_rows;
    DevProdGroups g;
    DevSuper st;
    const uint16_t *P;
    dev::ActOp op;
    uint16_t *Hp;
    float *Y;
    int ldy;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> bs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf = sycl::ext::oneapi::bfloat16;

        const int w = (int)it.get_group(0);
        const int stc = st.count[0];
        if (stc <= 0 || w >= stc) return;
        const int t0 = st.t0[w], ntl = st.n[w];
        // Uniform work-group fail-closed metadata guard (no barrier divergence)
        if (t0 < 0 || ntl <= 0 || ntl > SM || t0 > tiles_cap - ntl) return;

        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int mt = sgi % SM, rbi = sgi / SM, rb0 = (int)it.get_group(1) * SR;
        const int e = clamp_expert(g.tile_exp[t0], L.ne);
        const bool active = mt < ntl;
        // Compute t0 + mt only when active so inactive sub-groups never overflow signed int when t0 is near INT_MAX
        const int tile_idx = active ? (t0 + mt) : 0;
        const int raw_cnt = active ? g.tile_n[tile_idx] : 0;
        const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > 16 ? 16 : raw_cnt);
        const int steps = cols / 16, nch = steps / KC;
        const uint8_t *We = W + (size_t)e * L.estride;
        uint32_t *bw = reinterpret_cast<uint32_t *>(&bs[0]);

        // SEP_PACK producer (Prod2PackStepper): lane-parallel plans once, payload rows one segment ahead, branch-free
        // per-chunk byte queue; the producer map (Stepper::unit) only decides which sub-group writes which B tile.
        using Stepper = Prod2PackStepper<SM, SR, KC, MODE>;
        Stepper stepper(We, L.pay_off, L.pay_cap, L.desc_off, L.ngroups, steps, nff, rb0, sgi, ln);
        auto bc = [&](int b, int gi) -> uint32_t { return sycl::select_from_group(sg, stepper.el[b], gi); };
        LRaw raw[G::NU];
        stepper.begin_lanes(raw); // chunk 0's code words + descriptor loads issued first (longest dependence chain)
        auto put = [&](int buf) {
            INK_NVSP_EXT_UNROLL
            for (int i = 0; i < G::NU; ++i) {
                const typename G::Unit u = Stepper::unit(sgi, i);
                pp2::put_words<dev::DevOps>(raw[i].cw, raw[i].sc, bw + G::word(buf, u.r, u.j, u.kk, 0, ln), 16);
            }
        };
        auto lp = [&](size_t off) {
            return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                reinterpret_cast<bf *>(&bs[0]) + off);
        };
        auto gp = [](const bf *p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };

        const size_t per = (size_t)16 * (size_t)cols;
        const bf *Pt = reinterpret_cast<const bf *>(P) + (size_t)(active ? tile_idx : t0) * 3 * per;
        const int rbk = rb0 + rbi;

        using A = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 8, 16, jm::layout::row_major>;
        using B = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using C = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        C c1[2][NM], c23[2][NM], tot[2][NM];
        INK_NVSP_EXT_UNROLL
        for (int j = 0; j < 2; ++j)
            INK_NVSP_EXT_UNROLL
            for (int m = 0; m < NM; ++m) jm::joint_matrix_fill(sg, tot[j][m], 0.0f);

        stepper.begin_seg0(bc, raw);
        put(0);
        sycl::group_barrier(it.get_group());

        int c = 0;
        for (int g_seg = 0, s0 = 0; s0 < steps; s0 += pp2::SEGH, ++g_seg) {
            const int ce = sycl::min(steps, s0 + pp2::SEGH) / KC;
            stepper.seg_top(g_seg, bc);
            INK_NVSP_EXT_UNROLL
            for (int j = 0; j < 2; ++j)
                INK_NVSP_EXT_UNROLL
                for (int m = 0; m < NM; ++m) {
                    jm::joint_matrix_fill(sg, c1[j][m], 0.0f);
                    jm::joint_matrix_fill(sg, c23[j][m], 0.0f);
                }
            for (; c < ce; ++c) {
                const int buf = c & 1;
                if (c + 1 < nch) stepper.fetch(c + 1, raw);
                if (active) {
                    INK_NVSP_EXT_UNROLL
                    for (int kk = 0; kk < KC; ++kk) {
                        const int k = c * KC + kk;
                        B b[2];
                        INK_NVSP_EXT_UNROLL
                        for (int j = 0; j < 2; ++j) jm::joint_matrix_load(sg, b[j], lp(G::jm_off(buf, rbi, j, kk)), 32);
                        INK_NVSP_EXT_UNROLL
                        for (int m = 0; m < NM; ++m) {
                            A a0, a1, a2;
                            const bf *pa = Pt + (size_t)(m * 8) * (size_t)cols + (size_t)k * 16;
                            jm::joint_matrix_load(sg, a0, gp(pa), cols);
                            jm::joint_matrix_load(sg, a1, gp(pa + per), cols);
                            jm::joint_matrix_load(sg, a2, gp(pa + 2 * per), cols);
                            INK_NVSP_EXT_UNROLL
                            for (int j = 0; j < 2; ++j) {
                                jm::joint_matrix_mad(sg, c1[j][m], a0, b[j], c1[j][m]);
                                jm::joint_matrix_mad(sg, c23[j][m], a1, b[j], c23[j][m]);
                                jm::joint_matrix_mad(sg, c23[j][m], a2, b[j], c23[j][m]);
                            }
                        }
                    }
                }
                if (c + 1 < nch) put(buf ^ 1);
                sycl::group_barrier(it.get_group());
            }
            INK_NVSP_EXT_UNROLL
            for (int j = 0; j < 2; ++j)
                INK_NVSP_EXT_UNROLL
                for (int m = 0; m < NM; ++m) {
                    jm::joint_matrix_apply(sg, c1[j][m], c23[j][m], [](float &x, float &y) { x = x + y; });
                    jm::joint_matrix_apply(sg, tot[j][m], c1[j][m], [](float &x, float &y) { x = x + y; });
                }
        }

        if (!active) return;
        float *sp = reinterpret_cast<float *>(&bs[0]) + (size_t)sgi * 256;
        auto lps = [&](int off) {
            return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sp + off);
        };
        if constexpr (MODE == 0) {
            const bool sc = op.escale != nullptr;
            const float sv = sc ? op.escale[e] : 1.0f, beta = op.beta, lb = op.lb;
            INK_NVSP_EXT_UNROLL
            for (int m = 0; m < NM; ++m) {
                jm::joint_matrix_apply(sg, tot[0][m], tot[1][m], [=](float &x, float &y) { x = dev::act(x, y, sv, sc, beta, lb); });
                jm::joint_matrix_store(sg, tot[0][m], lps(pp2::c_slm(m, 0, 0)), 16, jm::layout::row_major);
            }
            sycl::group_barrier(sg);
            const size_t ph = (size_t)16 * (size_t)nff;
            uint16_t *ho = Hp + (size_t)tile_idx * 3 * ph + (size_t)rbk * 16 + ln;
            for (int r = 0; r < 16; ++r) {
                const float v = r < cnt ? sp[r * 16 + ln] : 0.0f;
                uint16_t a_p, b_p, d_p;
                split3(v, a_p, b_p, d_p);
                ho[(size_t)r * (size_t)nff] = a_p;
                ho[ph + (size_t)r * (size_t)nff] = b_p;
                ho[2 * ph + (size_t)r * (size_t)nff] = d_p;
            }
        } else {
            const int s0_slot = g.tile_s0[tile_idx];
            INK_NVSP_EXT_UNROLL
            for (int j = 0; j < 2; ++j) {
                INK_NVSP_EXT_UNROLL
                for (int m = 0; m < NM; ++m) jm::joint_matrix_store(sg, tot[j][m], lps(pp2::c_slm(m, 0, 0)), 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                const int row = G::out_row(MODE, nff, rbk, j, ln);
                if (s0_slot >= 0 && slots_cap > 0) {
                    for (int r = 0; r < cnt; ++r) {
                        if (s0_slot > slots_cap - 1 - r) break;
                        const int slot = g.slots[s0_slot + r];
                        if (slot >= 0 && slot < y_rows) Y[(size_t)slot * (size_t)ldy + row] = sp[r * 16 + ln];
                    }
                }
                sycl::group_barrier(sg);
            }
        }
    }
};

// ---- 2. XDownOnlyS: plain M = 1 unfused moe_down SEP_PACK consumer ----
// Exact bit-for-bit counterpart to xm::full_prod<1, 1, 4, 2, 128, 8, 1> (0 SLM, 0 barriers, grf_size<128>).
struct XDownOnlyS {
    static constexpr int GRF = 128, SRF = DOWN_ONLY_SRF, MMAX = 1;
    const uint8_t *W;
    LayoutDev L;
    int cols, rows, p_rows, slots_cap, y_rows, ldy;
    DevDownGroups g;
    const uint16_t *P;
    size_t pp;
    bool one;
    float *Y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t], s0 = g.tile_s0[t];
        // Fail-closed metadata guard (MMAX = 1: cnt == 1, s0 and slot strictly in bounds)
        if (cnt != 1 || s0 < 0 || s0 >= slots_cap || (!one && s0 >= p_rows)) return;
        const int slot = g.slots[s0];
        if (slot < 0 || slot >= y_rows) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int gi = (int)it.get_group(1);
        const int blk = gi * SRF + sgi;
        const int e = clamp_expert(g.tile_exp[t], L.ne);
        const uint8_t *We = W + (size_t)e * L.estride;
        const size_t row0 = one ? 0 : (size_t)s0;
        const DevX1 o{sg, ln};
        const float tot = plain_body<Arm::SEP_PACK>(o, We, L, blk, P + row0 * (size_t)cols, pp);
        Y[(size_t)slot * (size_t)ldy + blk * 16 + ln] = tot;
    }
};

// ---- Launchers (template <class = void> so production instantiates only what it calls) ----
template <class = void>
inline sycl::event launch_unpack_scales(sycl::queue &q, const UnpackScalesPlan &p,
                                        const std::vector<sycl::event> &deps = {}) {
    const UnpackScalesViewArgs &a = p.args();
    const Geo &geo = a.cert.geo();
    const LayoutDev L = LayoutDev::of(geo);
    const int nwg_blk = (geo.nblk + UNPACK_SG_PER_WG - 1) / UNPACK_SG_PER_WG;
    return q.submit([&](sycl::handler &h) {
        if (!deps.empty()) h.depends_on(deps);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)geo.ne, (size_t)nwg_blk * UNPACK_SG_PER_WG * 16),
                                         sycl::range<2>(1, UNPACK_SG_PER_WG * 16)),
                       UnpackScalesK{a.cert.W(), L, geo.nblk, nullptr, nullptr, a.sc_raw8});
    });
}

// Stage-2-only prompt launcher against pre-unpacked RAW8 scale sidecar (zero per-visit UnpackScalesK overhead).
template <int SM = 4, int SR = 4, int KC = 4, int MODE = 0, class = void>
inline sycl::event launch_prod2_raw8_only(sycl::queue &q, const Prod2Raw8Plan &p,
                                          const std::vector<sycl::event> &deps = {}) {
    static_assert(MODE == 0 || MODE == 1, "nvsp::launch_prod2_raw8_only: MODE 0 gate|up or 1 down");
    const Prod2Raw8ViewArgs &ra = p.args();
    const Prod2ViewArgs &a = ra.prod;
    if (a.sm != SM || a.sr != SR || a.kc != KC || a.mode != MODE)
        throw std::invalid_argument("ink::nvsp::launch_prod2_raw8_only: plan geometry or mode mismatch");
    if (a.stb == 0) {
        if (deps.empty()) return sycl::event{};
        if (deps.size() == 1) return deps[0];
        return q.ext_oneapi_submit_barrier(deps);
    }
    const Geo &geo = a.cert.geo();
    const DevProdGroups g{a.g.tile_exp, a.g.tile_s0, a.g.tile_n, a.g.slots};
    const DevSuper st{a.st.t0, a.st.n, a.st.count};
    const dev::ActOp op{a.escale, a.beta, a.lb};
    return q.submit([&](sycl::handler &h) {
        static_assert(pp2::Geo<SM, SR, KC>::SLM_BF % 8 == 0,
                      "nvsp::launch_prod2_raw8_only: SLM_BF must be a multiple of 8 halfwords (16 B)");
        if (!deps.empty()) h.depends_on(deps);
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> bs((size_t)pp2::Geo<SM, SR, KC>::SLM_BF / 8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.stb, (size_t)(a.nrb / SR) * SM * SR * 16),
                                         sycl::range<2>(1, SM * SR * 16)),
                       XProd2Raw8<SM, SR, KC, MODE>{a.cert.W(), geo.estride, geo.ne, geo.nblk, ra.sc_scratch, ra.ecount,
                                                    a.cols, a.nff, (int)a.g.tiles_cap, (int)a.g.slots_cap, a.y_rows,
                                                    g, st, a.P, op, a.Hp, a.Y, a.ldy, bs});
    });
}

template <int SM = 4, int SR = 4, int KC = 4, int MODE = 0, class = void>
inline sycl::event launch_prod2_via_scratch(sycl::queue &q, const Prod2Raw8Plan &p,
                                            const std::vector<sycl::event> &deps = {}) {
    static_assert(MODE == 0 || MODE == 1, "nvsp::launch_prod2_via_scratch: MODE 0 gate|up or 1 down");
    const Prod2Raw8ViewArgs &ra = p.args();
    const Prod2ViewArgs &a = ra.prod;
    if (a.sm != SM || a.sr != SR || a.kc != KC || a.mode != MODE)
        throw std::invalid_argument("ink::nvsp::launch_prod2_via_scratch: plan geometry or mode mismatch");
    if (a.stb == 0) {
        if (deps.empty()) return sycl::event{};
        if (deps.size() == 1) return deps[0];
        return q.ext_oneapi_submit_barrier(deps);
    }
    const Geo &geo = a.cert.geo();
    const LayoutDev L = LayoutDev::of(geo);
    const int nwg_blk = (geo.nblk + UNPACK_SG_PER_WG - 1) / UNPACK_SG_PER_WG;
    sycl::event ev_unpack = q.submit([&](sycl::handler &h) {
        if (!deps.empty()) h.depends_on(deps);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)geo.ne, (size_t)nwg_blk * UNPACK_SG_PER_WG * 16),
                                         sycl::range<2>(1, UNPACK_SG_PER_WG * 16)),
                       UnpackScalesK{a.cert.W(), L, geo.nblk, a.st.count, ra.ecount, ra.sc_scratch});
    });
    const DevProdGroups g{a.g.tile_exp, a.g.tile_s0, a.g.tile_n, a.g.slots};
    const DevSuper st{a.st.t0, a.st.n, a.st.count};
    const dev::ActOp op{a.escale, a.beta, a.lb};
    return q.submit([&](sycl::handler &h) {
        static_assert(pp2::Geo<SM, SR, KC>::SLM_BF % 8 == 0,
                      "nvsp::launch_prod2_via_scratch: SLM_BF must be a multiple of 8 halfwords (16 B)");
        h.depends_on(ev_unpack);
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> bs((size_t)pp2::Geo<SM, SR, KC>::SLM_BF / 8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.stb, (size_t)(a.nrb / SR) * SM * SR * 16),
                                         sycl::range<2>(1, SM * SR * 16)),
                       XProd2Raw8<SM, SR, KC, MODE>{a.cert.W(), geo.estride, geo.ne, geo.nblk, ra.sc_scratch, ra.ecount,
                                                    a.cols, a.nff, (int)a.g.tiles_cap, (int)a.g.slots_cap, a.y_rows,
                                                    g, st, a.P, op, a.Hp, a.Y, a.ldy, bs});
    });
}

template <int SM = 4, int SR = 4, int KC = 4, int MODE = 0, class = void>
inline sycl::event launch_prod2_via_scratch(sycl::queue &q, const Prod2Plan &p, uint32_t *sc_scratch,
                                            size_t sc_scratch_u32, const int32_t *ecount = nullptr,
                                            size_t ecount_cap = 0, const std::vector<sycl::event> &deps = {}) {
    const Prod2Raw8Plan rp = Prod2Raw8Plan::make(Prod2Raw8ViewArgs{p.args(), sc_scratch, sc_scratch_u32, ecount, ecount_cap});
    return launch_prod2_via_scratch<SM, SR, KC, MODE>(q, rp, deps);
}

template <int SM = 4, int SR = 4, int KC = 4, int MODE = 0, class = void>
inline sycl::event launch_prod2(sycl::queue &q, const Prod2Plan &p) {
    static_assert(MODE == 0 || MODE == 1, "nvsp::launch_prod2: MODE 0 gate|up or 1 down");
    const Prod2ViewArgs &a = p.args();
    if (a.sm != SM || a.sr != SR || a.kc != KC || a.mode != MODE)
        throw std::invalid_argument("ink::nvsp::launch_prod2: plan geometry or mode mismatch");
    if (a.stb == 0) return sycl::event{};
    const LayoutDev L = LayoutDev::of(a.cert.geo());
    const DevProdGroups g{a.g.tile_exp, a.g.tile_s0, a.g.tile_n, a.g.slots};
    const DevSuper st{a.st.t0, a.st.n, a.st.count};
    const dev::ActOp op{a.escale, a.beta, a.lb};
    return q.submit([&](sycl::handler &h) {
        static_assert(pp2::Geo<SM, SR, KC>::SLM_BF % 8 == 0, "nvsp::launch_prod2: SLM_BF must be a multiple of 8 halfwords (16 B)");
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> bs((size_t)pp2::Geo<SM, SR, KC>::SLM_BF / 8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.stb, (size_t)(a.nrb / SR) * SM * SR * 16),
                                         sycl::range<2>(1, SM * SR * 16)),
                       XProd2S<SM, SR, KC, MODE>{a.cert.W(), L, a.cols, a.nff, (int)a.g.tiles_cap, (int)a.g.slots_cap, a.y_rows,
                                                 g, st, a.P, op, a.Hp, a.Y, a.ldy, bs});
    });
}

template <class = void>
inline sycl::event launch_down_only(sycl::queue &q, const DownOnlyPlan &p) {
    const DownOnlyViewArgs &a = p.args();
    if (a.tiles == 0) return sycl::event{};
    const int ngr = a.rows / (16 * DOWN_ONLY_SRF);
    const LayoutDev L = LayoutDev::of(a.cert.geo());
    const DevDownGroups g{a.g.ntiles, a.g.tile_exp, a.g.tile_s0, a.g.tile_n, a.g.slots};
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.tiles, (size_t)ngr * DOWN_ONLY_SRF * 16),
                                         sycl::range<2>(1, DOWN_ONLY_SRF * 16)),
                       XDownOnlyS{a.cert.W(), L, a.cols, a.rows, a.p_rows, (int)a.g.slots_cap, a.y_rows, a.ldy,
                                  g, a.P, a.pp, a.one, a.Y});
    });
}

} // namespace ink::nvsp
#endif // INK_NVSP_EXT_HOST_ONLY

#undef INK_NVSP_EXT_UNROLL
