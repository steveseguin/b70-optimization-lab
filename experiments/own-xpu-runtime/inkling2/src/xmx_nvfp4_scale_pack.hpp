#pragma once
// xmx_nvfp4_scale_pack.hpp: Round 18 Rank #1 Tier-1 study header (namespace ink::nvsp). Lossless residual packing of
// the NVFP4 experts' UE4M3 scale bytes inside the existing expert stride. Production (engine.hpp, xmx_moe.hpp,
// xmx_nvfp4_dec.hpp, xmx_small3_ppair.hpp) is untouched; tools/{test,bench,isa}_nvfp4_scale_pack.cpp are the harnesses.
//
// Arms (one canonical layout per tensor and arm; every arm keeps estride, the expert base W + e estride, the grid,
// the work-group shapes, the DPAS sequence, both accumulator chains c1 / c23 and every segment fold):
//   INCUMBENT (0)  the incumbent tile layout ([block][pass of 4 steps][4 x 128 code bytes | 64 scale bytes]) and the
//                  incumbent kernels themselves: nvd::gate_up<1, BI, 1> / nvd::down_tail<1, BI, 1> (plain M = 1) and
//                  s3p::small3p<8, MODE, 4, 1, 0x3> (DSpark M = 2..8).
//   SEP_RAW8 (1)   separated streams in the expert's estride bytes: [code stream | 8-bit scale stream]. Code stream:
//                  block b, step k, row n at (b steps + k) 128 + 8 n (one 512-byte pass = 8 whole 64-byte lines).
//                  Scale stream at CB = nblk steps 128: (b steps + (k & ~3)) 16 + 4 n + (k & 3) (the incumbent's
//                  per-pass [row][4 steps] scale line, contiguous). The incumbent schedules unchanged (same template
//                  source for DSpark: s3p::seg_body with a fetch override); only the addresses differ. This arm
//                  isolates layout separation from bit-packing (the kill rule: the layout-only arm must not account
//                  for the gain).
//   SEP_PACK (2)   the same code stream, then a descriptor table and a residual payload, in the same estride bytes:
//                  [code stream | desc (nblk x ngroups u32) | zero pad to 64 | payload | zero slack]. A group is 16
//                  rows (one block) x one segment of SEG = 16 steps (the down tensor's last segment: 8 steps).
//                  Descriptor d = base | w << 8 | off16 << 12: base = the group's minimum scale byte, w in
//                  {0, 4, 5, 6, 8} the least width holding every residual (byte - base), off16 = the group's payload
//                  offset from the payload area in 16-byte units (canonical: the exact prefix sum in (block, group)
//                  order). Payload of a group: 2 ns w bytes (ns = 16 or 8): [lo nibbles: row n at (ns / 2) n |
//                  hi bits: row n at hb n], hb = ns (w - 4) / 8. Each lane (row) reconstructs the ORIGINAL uint8_t
//                  scale bytes of its row exactly (expand_words: 4 pass words byte-identical to fetch4t's `sc`, then
//                  (word >> 8 i) & 0xFF) BEFORE the incumbent decoder nvd::DecPP. Therefore 0x7F vs 0xFF, signed
//                  zeros (code 8, negative code at a zero scale), the three bf16 input parts, c1 / c23, the segment
//                  folds and the -DINK_NO_FMA build are the incumbent's bit for bit: the decoder sees the same
//                  (code word, scale byte) per (block, step, row), and nothing after it changes.
//                  Bit placement (chosen so a pass word costs 1-3 ALU ops; p = pass of 4 steps, i = step in pass,
//                  q = p >> 1, r = p & 1, residual res = lo | hi << 4):
//                    lo   dword q (ns 16: 2 dwords, ns 8: 1): bits 8 i + 4 r + t = bit t of lo(step 4 p + i)
//                    w 8  hi dwords like lo (the high nibbles)
//                    w 6  ns 16: dword, bit 8 i + 2 p + j = bit j of hi;  ns 8: u16, bit 4 i + 2 p + j (spread_nib)
//                    w 5  ns 16: u16, bit 4 i + p;  ns 8: u8, bit 2 i + p (spread_crumb)
//                  Lossless fail-closed certificate: a tensor whose every expert fits its payload area (size) and
//                  reconstructs every (code word, scale byte) operand and every DecPP B word exactly, with canonical
//                  descriptors and zero pad / slack (format), is SEP_PACK; any other tensor keeps (or is restored to)
//                  the incumbent tile layout and runs INCUMBENT. Geo::make accepts only the canonical estride
//                  (= nblk steps 144), steps % 8 == 0 and at most 16 groups per block (one descriptor per lane).
// Plain kernels (SEP arms): XGateS<ARM> = nvd::XFullD<0, 1 (PPAIR), BI, 1> and DownTailS<ARM> = nvd::DownTailD<1, BI, 1>
//   with xfull_sched (RAW8) / xfull_pack (PACK) as the body: PF 4 passes, the code words one pass ahead (across
//   segments), the L1 prefetch of the code pass 8 steps ahead, PACK: the block's descriptors one per lane loaded once,
//   each group's payload words loaded one segment ahead and expanded at the segment start.
// DSpark kernels (SEP arms): XSmall3S<MODE, ARM, IU> = s3p::XSmall3P<8, MODE, 4, 1, 0x3>: RAW8 runs s3p::seg_body itself
//   (DevSGRaw8: only fetch differs); PACK runs s3_pack (PF 1 code words one step ahead; the group's two streams'
//   payloads loaded and expanded once; the step's scale byte from a per-pass queue word). IU 0: the 4-step inner loop
//   rolled (default), IU 1: unrolled (ISA comparison only).
// Every device kernel: grf_size<128>, reqd_sub_group_size(16), no local memory beyond the incumbent's, no barrier beyond
// the incumbent's. Launch only through immutable host-validated plans (GatePlan / DownTailPlan / Small3Plan ::make:
// certificate, geometry, explicit buffer capacities, alignment, overflow and overlap checks). launch_*<ARM> instantiates
// one arm; the generic launchers are template <class = void> so production instantiates only the arm it calls.
//
// Host-safe part first (no SYCL): with -DINK_NVSP_HOST_ONLY tools/test_nvfp4_scale_pack.cpp compiles it with g++ and
// runs the same lane functions, packer, certifier, schedules (over a 16-lane host emulation) and plans. This header
// defines no macro that outlives it (the unroll helpers and the host-only switches it sets for its includes are undefined
// at its end).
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

#if (defined(INK_NVSP_HOST_ONLY) || defined(INK_NVSP_ISA_ONLY)) && !defined(INK_NVFP4_DEC_HOST_ONLY)
#define INK_NVFP4_DEC_HOST_ONLY 1
#define INK_NVSP_OWNS_NVD_HOST_ONLY 1
#endif
#if (defined(INK_NVSP_HOST_ONLY) || defined(INK_NVSP_ISA_ONLY)) && !defined(INK_SMALL3_PPAIR_HOST_ONLY)
#define INK_SMALL3_PPAIR_HOST_ONLY 1
#define INK_NVSP_OWNS_S3P_HOST_ONLY 1
#endif
#if (defined(INK_NVSP_HOST_ONLY) || defined(INK_NVSP_ISA_ONLY)) && !defined(INK_DOWN_TAIL_HOST_ONLY)
#define INK_DOWN_TAIL_HOST_ONLY 1
#define INK_NVSP_OWNS_DT_HOST_ONLY 1
#endif
#include "xmx_nvfp4_dec.hpp"     // nvd::DecPP / HostOps (host); device: DevOps, b_operand, load_a, dpas1, XFullD, gate_up, down_tail
#include "xmx_small3_ppair.hpp"  // s3p::seg_body / place / blkof / colof / shape_ok (host); device: DevSG, XSmall3P, small3p
#include "xmx_moe_down_tail.hpp" // dt::DownJob / TailJob / fused_ok / overlap / range_ok / mul_ok (host); device: fz tail ops
#ifdef INK_NVSP_OWNS_NVD_HOST_ONLY
#undef INK_NVFP4_DEC_HOST_ONLY
#undef INK_NVSP_OWNS_NVD_HOST_ONLY
#endif
#ifdef INK_NVSP_OWNS_S3P_HOST_ONLY
#undef INK_SMALL3_PPAIR_HOST_ONLY
#undef INK_NVSP_OWNS_S3P_HOST_ONLY
#endif
#ifdef INK_NVSP_OWNS_DT_HOST_ONLY
#undef INK_DOWN_TAIL_HOST_ONLY
#undef INK_NVSP_OWNS_DT_HOST_ONLY
#endif

#if defined(__clang__)
#define INK_NVSP_UNROLL _Pragma("unroll")
#define INK_NVSP_NOUNROLL _Pragma("nounroll")
#else
#define INK_NVSP_UNROLL
#define INK_NVSP_NOUNROLL
#endif

namespace ink::nvsp {
enum class Arm : int { INCUMBENT = 0, SEP_RAW8 = 1, SEP_PACK = 2 };
constexpr bool arm_ok(Arm a) { return a == Arm::INCUMBENT || a == Arm::SEP_RAW8 || a == Arm::SEP_PACK; }
constexpr const char *arm_name(Arm a) {
    return a == Arm::INCUMBENT ? "INCUMBENT" : a == Arm::SEP_RAW8 ? "SEP_RAW8" : a == Arm::SEP_PACK ? "SEP_PACK" : "?";
}

constexpr int SEG = 16, TB = 144, TP = 4; // steps per segment (= group), tile bytes per (block, step), steps per pass
constexpr int CSB = 128, SSB = 16;        // code / scale bytes of one (block, step): 16 rows x 8, 16 rows x 1
constexpr int NGMAX = 16;                 // groups per block: one descriptor per lane
constexpr int IU_DEF = 0;                 // XSmall3S SEP_PACK inner 4-step loop: 0 rolled, 1 unrolled
constexpr int S3_ABR = 0x3;               // the engine's XSmall3P A loads (block reads for M = 1, 2)
constexpr int S3_SR = 4, S3_PF = 1, S3_MMAX = 8; // the engine's small3p<SB_MAX = 8, MODE, 4, 1, 0x3>
constexpr int PLAIN_PF = 4, PLAIN_PD = 8; // XFull one-token pass and L1 prefetch distance
constexpr uint32_t OFF16_MAX = (1u << 20) - 1u;
constexpr size_t PAY_ALIGN = 64, PAY_SLACK = 256; // payload area alignment; the largest group payload (w 8, ns 16)
constexpr int NW = 5;                              // width classes {0, 4, 5, 6, 8}

constexpr int imin(int a, int b) { return a < b ? a : b; }
constexpr bool width_ok(uint32_t w) { return w == 0 || w == 4 || w == 5 || w == 6 || w == 8; }
constexpr bool width_ok_ns(uint32_t w, int ns) {
    return ns == 4 ? (w == 0 || w == 4 || w == 6 || w == 8) : width_ok(w);
}
constexpr int width_class(uint32_t w) { return w == 0 ? 0 : w == 4 ? 1 : w == 5 ? 2 : w == 6 ? 3 : w == 8 ? 4 : -1; }
constexpr uint32_t class_width(int c) { return c == 0 ? 0u : c == 1 ? 4u : c == 2 ? 5u : c == 3 ? 6u : 8u; }
// the least width in {0, 4, 5, 6, 8} holding every residual of a group whose largest residual is mx
// (for ns == 4 tail groups, w = 5 promotes to w = 6 so hi_row_bytes is whole 1 B/row and group_bytes is 16B-aligned)
constexpr uint32_t width_for(uint32_t mx) { return mx == 0 ? 0u : mx < 16 ? 4u : mx < 32 ? 5u : mx < 64 ? 6u : 8u; }
constexpr uint32_t width_for_ns(uint32_t mx, int ns) {
    return ns == 4 ? (mx == 0 ? 0u : mx < 16 ? 4u : mx < 64 ? 6u : 8u) : width_for(mx);
}
// per-row bytes of the lo nibbles and of the hi bits; a group's payload bytes (16 rows): 2 ns w
constexpr uint32_t lo_row_bytes(uint32_t w, int ns) { return w ? (uint32_t)ns / 2u : 0u; }
constexpr uint32_t hi_row_bytes(uint32_t w, int ns) {
    return w == 5 ? (ns >= 8 ? (uint32_t)ns / 8u : 0u) : w == 6 ? (uint32_t)ns / 4u : w == 8 ? (uint32_t)ns / 2u : 0u;
}
constexpr uint32_t group_bytes(uint32_t w, int ns) { return 16u * (lo_row_bytes(w, ns) + hi_row_bytes(w, ns)); }
static_assert(group_bytes(4, 16) == 128 && group_bytes(5, 16) == 160 && group_bytes(6, 16) == 192 && group_bytes(8, 16) == 256,
              "nvsp: a 16-step group is 2 x 16 x w bytes");
static_assert(group_bytes(4, 8) == 64 && group_bytes(5, 8) == 80 && group_bytes(6, 8) == 96 && group_bytes(8, 8) == 128 &&
                  group_bytes(0, 16) == 0,
              "nvsp: an 8-step group is 2 x 8 x w bytes");
static_assert(group_bytes(4, 4) == 32 && group_bytes(6, 4) == 48 && group_bytes(8, 4) == 64 && group_bytes(0, 4) == 0,
              "nvsp: a 4-step group is 2 x 4 x w bytes (every width 16-byte aligned for off16)");
static_assert(group_bytes(8, 16) == PAY_SLACK, "nvsp: PAY_SLACK is the largest group payload");
constexpr uint32_t desc_make(uint32_t base, uint32_t w, uint32_t off16) { return (base & 0xFFu) | ((w & 0xFu) << 8) | (off16 << 12); }
constexpr uint32_t desc_base(uint32_t d) { return d & 0xFFu; }
constexpr uint32_t desc_w(uint32_t d) { return (d >> 8) & 0xFu; }
constexpr uint32_t desc_off16(uint32_t d) { return d >> 12; }
constexpr size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// ---- lane-level memory reads, shared by the card and the host emulation ----
// The card: a plain typed load (every address here is aligned to its type by construction; Geo / plans check the
// bases). The host: memcpy with the same alignment rule enforced (a misaligned address traps: the host test would show
// any address the card could not load as typed).
template <class T> inline T ldg(const uint8_t *p) {
#ifdef __SYCL_DEVICE_ONLY__
    return *reinterpret_cast<const T *>(p);
#else
    if (reinterpret_cast<uintptr_t>(p) % sizeof(T)) __builtin_trap();
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
#endif
}
struct LRaw { uint64_t cw; uint32_t sc; }; // one lane's step: 8 code bytes, its scale byte (xm::Raw's fields)
struct Words4 { uint32_t w[4]; };         // one lane's 4 pass words of a group (byte i of w[p] = scale of step 4 p + i)
struct RowWords { uint32_t lo0, lo1, hi0, hi1; }; // one lane's (row's) payload words of a group

// incumbent tile layout, block base wb: xm::fetch16t / xm::fetch4t
inline LRaw inc_fetch1(const uint8_t *wb, int k, int ln) {
    const int s = k & (TP - 1);
    const uint8_t *pb = wb + (size_t)(k - s) * TB;
    return LRaw{ldg<uint64_t>(pb + 128 * s + 8 * ln), ldg<uint8_t>(pb + 512 + 4 * ln + s)};
}
// xm::fetch4t (k % 4 == 0): 4 code loads + one load of the row's 4 scale bytes
inline void inc_fetch4(const uint8_t *wb, int k, int ln, LRaw *r) {
    const uint8_t *pb = wb + (size_t)k * TB;
    const uint32_t sc = ldg<uint32_t>(pb + 512 + 4 * ln);
    INK_NVSP_UNROLL
    for (int i = 0; i < TP; ++i) r[i] = LRaw{ldg<uint64_t>(pb + 128 * i + 8 * ln), (sc >> (8 * i)) & 0xFFu};
}
// SEP code stream, block base cb
inline uint64_t code_fetch1(const uint8_t *cb, int k, int ln) { return ldg<uint64_t>(cb + (size_t)k * CSB + 8 * ln); }
// SEP_RAW8, block bases cb (codes) and sb (scales): the incumbent's bytes at separated addresses
inline LRaw raw8_fetch1(const uint8_t *cb, const uint8_t *sb, int k, int ln) {
    const int s = k & (TP - 1);
    return LRaw{code_fetch1(cb, k, ln), ldg<uint8_t>(sb + (size_t)(k - s) * SSB + 4 * ln + s)};
}
// steps k..k+3 (k % 4 == 0): 4 code loads + one load of the row's 4 scale bytes (fetch4t's shape)
inline void raw8_fetch4(const uint8_t *cb, const uint8_t *sb, int k, int ln, LRaw *r) {
    const uint32_t sc = ldg<uint32_t>(sb + (size_t)k * SSB + 4 * ln);
    INK_NVSP_UNROLL
    for (int i = 0; i < TP; ++i) r[i] = LRaw{code_fetch1(cb, k + i, ln), (sc >> (8 * i)) & 0xFFu};
}

// nibble i (bits 4 i..4 i + 3) of a 16-bit x -> byte i; crumb i (bits 2 i, 2 i + 1) of an 8-bit x -> bits 8 i, 8 i + 1
constexpr uint32_t spread_nib(uint32_t x) {
    x &= 0xFFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
}
constexpr uint32_t spread_crumb(uint32_t x) {
    x &= 0xFFu;
    x = (x | (x << 12)) & 0x000F000Fu;
    return (x | (x << 6)) & 0x03030303u;
}
// one lane's group payload words (descriptor d, ns steps) from the payload area [pay, pay + cap). Fail-closed: the
// read is bounded using the actual group width and step count so a valid group is never clamped backward, while any
// hostile offset is clamped inside [0, cap - need] (aligned down to 8 bytes for typed loads); an invalid width reads
// like w 4 (no hi bits).
template <bool ALLOW_NS4 = true>
inline RowWords load_row(const uint8_t *pay, size_t cap, uint32_t d, int ns, int ln) {
    RowWords r{0u, 0u, 0u, 0u};
    const uint32_t w = desc_w(d);
    if (w == 0) return r;
    int nse = (ns == SEG) ? SEG : 8;
    if constexpr (ALLOW_NS4) {
        if (ns == 4) nse = 4;
    }
    const uint32_t hb = hi_row_bytes(w, nse);
    const size_t lo_bytes = (size_t)nse * 8u;
    const size_t need = lo_bytes + (size_t)hb * 16u;
    if (cap < need) return r;
    size_t off = (size_t)desc_off16(d) * 16u;
    const size_t max_off = (cap - need) & ~(size_t)7u;
    if (off > max_off) off = max_off;
    const uint8_t *P = pay + off;
    if (nse == SEG) {
        const uint64_t v = ldg<uint64_t>(P + 8 * ln);
        r.lo0 = (uint32_t)v;
        r.lo1 = (uint32_t)(v >> 32);
    } else if constexpr (ALLOW_NS4) {
        if (nse == 8) r.lo0 = ldg<uint32_t>(P + 4 * ln);
        else r.lo0 = ldg<uint16_t>(P + 2 * ln);
    } else {
        r.lo0 = ldg<uint32_t>(P + 4 * ln);
    }
    const uint8_t *H = P + lo_bytes;
    if (hb == 1) r.hi0 = ldg<uint8_t>(H + ln);
    else if (hb == 2) r.hi0 = ldg<uint16_t>(H + 2 * ln);
    else if (hb == 4) r.hi0 = ldg<uint32_t>(H + 4 * ln);
    else if (hb == 8) {
        const uint64_t v = ldg<uint64_t>(H + 8 * ln);
        r.hi0 = (uint32_t)v;
        r.hi1 = (uint32_t)(v >> 32);
    }
    return r;
}
// the 4 pass words of a group's row: byte i of X[p] = base + residual(step 4 p + i), exactly the original byte (every
// byte sum <= 255: no carry between bytes). ns in {16, 8, 4}:
//   ns == 16: X[0..3] valid; ns == 8: X[0..1] valid, X[2..3] = base; ns == 4: X[0] valid, X[1..3] = base.
// MUT != 0: deliberate defects for the host test (never instantiated on the card): 1 w 5 hi dropped, 2 w 6 pass 1 hi
// from the wrong crumb, 3 lo pass halves swapped, 4 base OR-ed instead of added, 5 w 8 hi nibble of pass 0 from pass 1,
// 6 the 8-step w 5 crumb spread replaced by the nibble spread
template <int MUT = 0, bool ALLOW_NS4 = true>
inline void expand_words_ns(uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1, uint32_t base, uint32_t w, int ns, uint32_t *X) {
    if constexpr (ALLOW_NS4) {
        if (ns == 4) {
            X[0] = (w == 0u) ? 0u : spread_nib(lo0);
            X[1] = 0u;
            X[2] = 0u;
            X[3] = 0u;
            if (w == 8u) {
                X[0] |= (spread_nib(hi0) << 4) & 0xF0F0F0F0u;
            } else if (w == 6u) {
                X[0] |= (spread_crumb(hi0) << 4) & 0x30303030u;
            }
            const uint32_t b4 = (base & 0xFFu) * 0x01010101u;
            INK_NVSP_UNROLL
            for (int p = 0; p < 4; ++p) X[p] = MUT == 4 ? (X[p] | b4) : X[p] + b4;
            return;
        }
    }
    const bool full = (ns == SEG);
    X[0] = lo0 & 0x0F0F0F0Fu;
    X[1] = (lo0 >> 4) & 0x0F0F0F0Fu;
    X[2] = lo1 & 0x0F0F0F0Fu;
    X[3] = (lo1 >> 4) & 0x0F0F0F0Fu;
    if constexpr (MUT == 3) {
        X[0] = (lo0 >> 4) & 0x0F0F0F0Fu;
        X[1] = lo0 & 0x0F0F0F0Fu;
    }
    if (w == 8) {
        X[0] |= ((MUT == 5 ? hi0 : (hi0 << 4))) & 0xF0F0F0F0u;
        X[1] |= hi0 & 0xF0F0F0F0u;
        X[2] |= (hi1 << 4) & 0xF0F0F0F0u;
        X[3] |= hi1 & 0xF0F0F0F0u;
    } else if (w == 6) {
        const uint32_t F = full ? hi0 : spread_nib(hi0);
        X[0] |= (F << 4) & 0x30303030u;
        X[1] |= (MUT == 2 ? (F << 3) : (F << 2)) & 0x30303030u;
        X[2] |= F & 0x30303030u;
        X[3] |= (F >> 2) & 0x30303030u;
    } else if (w == 5 && MUT != 1) {
        const uint32_t F = full ? spread_nib(hi0) : (MUT == 6 ? spread_nib(hi0) : spread_crumb(hi0));
        X[0] |= (F << 4) & 0x10101010u;
        X[1] |= (F << 3) & 0x10101010u;
        X[2] |= (F << 2) & 0x10101010u;
        X[3] |= (F << 1) & 0x10101010u;
    }
    const uint32_t b4 = (base & 0xFFu) * 0x01010101u;
    INK_NVSP_UNROLL
    for (int p = 0; p < 4; ++p) X[p] = MUT == 4 ? (X[p] | b4) : X[p] + b4;
}
template <int MUT = 0>
inline void expand_words(uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1, uint32_t base, uint32_t w, bool full, uint32_t *X) {
    expand_words_ns<MUT, false>(lo0, lo1, hi0, hi1, base, w, full ? SEG : 8, X);
}
template <int MUT = 0, bool ALLOW_NS4 = true> inline Words4 expand_row(const RowWords &g, uint32_t d, int ns) {
    Words4 x;
    expand_words_ns<MUT, ALLOW_NS4>(g.lo0, g.lo1, g.hi0, g.hi1, desc_base(d), desc_w(d), ns, x.w);
    return x;
}
// the scale byte of step kk (0 <= kk < ns) from a row's pass words without dynamic register indexing (certifier, unpack)
inline uint32_t pass_byte(const Words4 &x, int kk) {
    const int p = kk >> 2, i = kk & 3;
    const uint32_t w = p == 0 ? x.w[0] : p == 1 ? x.w[1] : p == 2 ? x.w[2] : x.w[3];
    return (w >> (8 * i)) & 0xFFu;
}
// the inverse of expand_words_ns for one row: residuals res[0..ns) (each < 2^w) -> payload words (packer side)
// MUT (host test only): 1 hi bit of w 5 placed at the natural order 4 p + i (wrong transpose), 2 lo pass halves swapped
template <int MUT = 0> inline RowWords encode_row(const uint8_t *res, int ns, uint32_t w) {
    RowWords o{0u, 0u, 0u, 0u};
    if (w == 0) return o;
    if (ns == 4) {
        INK_NVSP_UNROLL
        for (int i = 0; i < 4; ++i) {
            const uint32_t r = res[i], lo = r & 0xFu, hi = r >> 4;
            o.lo0 |= lo << (4u * (uint32_t)i);
            if (w == 8u) o.hi0 |= hi << (4u * (uint32_t)i);
            else if (w == 6u) o.hi0 |= (hi & 3u) << (2u * (uint32_t)i);
        }
        return o;
    }
    INK_NVSP_UNROLL
    for (int k = 0; k < SEG; ++k) { // constant trip count and indices (the card's packer keeps res in registers)
        if (k >= ns) continue;
        const uint32_t r = res[k], p = (uint32_t)k >> 2, i = (uint32_t)k & 3u, rr = (p & 1u) ^ (MUT == 2 ? 1u : 0u);
        const uint32_t lo = r & 0xFu, hi = r >> 4, sh = 8u * i + 4u * rr;
        if (p >> 1) o.lo1 |= lo << sh;
        else o.lo0 |= lo << sh;
        if (w == 8) {
            if (p >> 1) o.hi1 |= hi << sh;
            else o.hi0 |= hi << sh;
        } else if (w == 6) o.hi0 |= (hi & 3u) << (ns == SEG ? 8u * i + 2u * p : 4u * i + 2u * p);
        else if (w == 5) o.hi0 |= (hi & 1u) << (MUT == 1 ? 4u * p + i : (ns == SEG ? 4u * i + p : 2u * i + p));
    }
    return o;
}

// host-safe copies of nvd::a_ok / nvd::gate_up_ok (the device part of xmx_nvfp4_dec.hpp): the A sub-group block reads
// need P 4-byte aligned and even cols / part stride; the one-token gate|up the steps rule of XFull PF 4
inline bool a_ok(const uint16_t *P, size_t pp, int cols) {
    return P != nullptr && (reinterpret_cast<uintptr_t>(P) & 3u) == 0 && pp % 2 == 0 && cols > 0 && cols % 2 == 0;
}
inline bool gate_up_shape_ok(int cols, int nff, const uint16_t *P, size_t pp) {
    constexpr int PF = PLAIN_PF;
    if (cols <= 0 || nff <= 0 || cols % 16 || nff % 16) return false;
    const int steps = cols / 16;
    if (steps % PF || SEG % PF || (steps % SEG) % PF) return false;
    return a_ok(P, pp, cols);
}

// ---- tensor geometry and the three layouts' offsets (expert-relative) ----
struct Geo {
    int rows = 0, cols = 0, ne = 0, nblk = 0, steps = 0, ngroups = 0;
    size_t estride = 0, code_bytes = 0, scale_bytes = 0, desc_off = 0, desc_bytes = 0, pay_off = 0, pay_cap = 0, tensor_bytes = 0;
    int ns_of(int g) const { return imin(SEG, steps - g * SEG); }
    uint64_t expected_operands() const {
        if (ne <= 0 || nblk <= 0 || steps <= 0) return 0ull;
        const uint64_t per_e = (uint64_t)nblk * (uint64_t)steps * 16ull;
        if ((uint64_t)ne > std::numeric_limits<uint64_t>::max() / per_e) return 0ull;
        return (uint64_t)ne * per_e;
    }
    bool same(const Geo &o) const {
        return rows == o.rows && cols == o.cols && ne == o.ne && nblk == o.nblk && steps == o.steps && ngroups == o.ngroups &&
               estride == o.estride && code_bytes == o.code_bytes && scale_bytes == o.scale_bytes && desc_off == o.desc_off &&
               desc_bytes == o.desc_bytes && pay_off == o.pay_off && pay_cap == o.pay_cap && tensor_bytes == o.tensor_bytes;
    }
    // nullptr: ok; otherwise the reason (g untouched)
    static const char *make(int rows, int cols, int ne, size_t estride, Geo &g) {
        if (rows < 16 || rows % 16) return "rows must be a positive multiple of 16";
        if (cols < 64 || cols % 64) return "cols must be a positive multiple of 64 (steps % 4 == 0: groups of 16, 8, or 4 steps)";
        const int tail_steps = (cols / 16) % SEG;
        if (tail_steps != 0 && tail_steps != 4 && tail_steps != 8)
            return "cols % 256 must be 0, 64, or 128 (groups of 16, 8, or 4 steps)";
        if (ne < 1) return "n_expert must be positive";
        Geo o;
        o.rows = rows; o.cols = cols; o.ne = ne; o.nblk = rows / 16; o.steps = cols / 16;
        o.ngroups = (o.steps + SEG - 1) / SEG;
        if (o.ngroups > NGMAX) return "more than 16 groups per block (cols > 4096)";
        size_t bs = 0, tile = 0, ng_blk = 0;
        if (!dt::mul_ok((size_t)o.nblk, (size_t)o.steps, bs) || !dt::mul_ok(bs, (size_t)TB, tile)) return "tile bytes overflow";
        if (estride != tile) return "estride must be the canonical tile-layout expert stride nblk x steps x 144";
        if (estride % 64) return "estride must be a multiple of 64";
        if (bs > (size_t)INT_MAX / 16) return "lane count overflows int";
        o.estride = estride;
        o.code_bytes = bs * CSB;
        o.scale_bytes = bs * SSB;
        o.desc_off = o.code_bytes;
        if (!dt::mul_ok((size_t)o.nblk, (size_t)o.ngroups, ng_blk) || !dt::mul_ok(ng_blk, 4u, o.desc_bytes)) return "desc bytes overflow";
        if (o.desc_bytes > o.scale_bytes || o.desc_off > estride - o.desc_bytes) return "descriptors exceed scale area";
        o.pay_off = align_up(o.desc_off + o.desc_bytes, PAY_ALIGN);
        if (o.pay_off < o.desc_off + o.desc_bytes || o.pay_off > estride || estride - o.pay_off < PAY_SLACK)
            return "no room for a payload area of 256 bytes";
        o.pay_cap = estride - o.pay_off;
        if (o.pay_cap > ((size_t)OFF16_MAX + 1u) * 16u) return "payload area beyond the 20-bit 16-byte offset field";
        if (!dt::mul_ok((size_t)ne, estride, o.tensor_bytes)) return "tensor bytes overflow";
        if (o.tensor_bytes < estride * (size_t)ne || o.expected_operands() == 0ull) return "tensor geometry overflow";
        g = o;
        return nullptr;
    }
};

// ---- the packer (host reference; the card's packer below runs the same functions per work-item) ----
// census of one expert in the tile layout: stat[b ngroups + g] = base | w << 8
inline void census_expert(const Geo &g, const uint8_t *tile, uint32_t *stat) {
    for (int b = 0; b < g.nblk; ++b)
        for (int gi = 0; gi < g.ngroups; ++gi) {
            const int k0 = gi * SEG, ns = g.ns_of(gi);
            uint32_t mn = 255, mx = 0;
            for (int n = 0; n < 16; ++n)
                for (int k = k0; k < k0 + ns; ++k) {
                    const uint32_t sc = inc_fetch1(tile + (size_t)b * g.steps * TB, k, n).sc;
                    mn = sc < mn ? sc : mn;
                    mx = sc > mx ? sc : mx;
                }
            stat[(size_t)b * g.ngroups + gi] = mn | (width_for_ns(mx - mn, ns) << 8);
        }
}
// canonical descriptors from a census: offsets are the exact prefix sums in (block, group) order. false: the payload
// does not fit (the size certificate fails); total = the payload bytes either way.
inline bool plan_descs(const Geo &g, const uint32_t *stat, uint32_t *desc, size_t &total) {
    size_t run = 0;
    bool fits = true;
    for (int b = 0; b < g.nblk; ++b)
        for (int gi = 0; gi < g.ngroups; ++gi) {
            const size_t i = (size_t)b * g.ngroups + gi;
            const uint32_t base = stat[i] & 0xFFu, w = (stat[i] >> 8) & 0xFu;
            const int ns = g.ns_of(gi);
            if (!width_ok_ns(w, ns)) fits = false;
            const size_t off16 = run / 16u;
            if (off16 > OFF16_MAX) fits = false;
            desc[i] = desc_make(base, w, (uint32_t)(off16 & OFF16_MAX));
            run += group_bytes(w, ns);
        }
    total = run;
    return fits && run <= g.pay_cap;
}
// one row's group payload bytes into the group's payload at P (lo at (ns / 2) n, hi at 8 ns + hb n), little-endian
inline void put_le(uint8_t *p, uint64_t v, uint32_t nb) {
    for (uint32_t i = 0; i < nb; ++i) p[i] = (uint8_t)(v >> (8 * i));
}
template <int MUT = 0> inline void write_row(uint8_t *P, uint32_t d, int ns, int n, const uint8_t *res) {
    const uint32_t w = desc_w(d);
    if (w == 0) return;
    const RowWords rw = encode_row<MUT>(res, ns, w);
    const uint32_t lb = lo_row_bytes(w, ns), hb = hi_row_bytes(w, ns);
    put_le(P + (size_t)lb * n, (uint64_t)rw.lo0 | ((uint64_t)rw.lo1 << 32), lb);
    if (hb) put_le(P + 8 * (size_t)ns + (size_t)hb * n, (uint64_t)rw.hi0 | ((uint64_t)rw.hi1 << 32), hb);
}
// the residuals of row n of group (b, gi) from the tile layout
inline void row_residuals(const Geo &g, const uint8_t *tile, int b, int gi, int n, uint32_t base, uint8_t *res) {
    const int k0 = gi * SEG, ns = g.ns_of(gi);
    for (int k = 0; k < ns; ++k) res[k] = (uint8_t)(inc_fetch1(tile + (size_t)b * g.steps * TB, k0 + k, n).sc - base);
}
// SEP code stream of one expert from its tile layout
inline void write_codes(const Geo &g, const uint8_t *tile, uint8_t *out) {
    for (int b = 0; b < g.nblk; ++b)
        for (int k = 0; k < g.steps; ++k)
            for (int n = 0; n < 16; ++n) {
                const uint64_t cw = inc_fetch1(tile + (size_t)b * g.steps * TB, k, n).cw;
                put_le(out + ((size_t)b * g.steps + k) * CSB + 8 * n, cw, 8);
            }
}
// SEP_RAW8 of one expert (out: estride bytes)
inline void write_raw8(const Geo &g, const uint8_t *tile, uint8_t *out) {
    write_codes(g, tile, out);
    for (int b = 0; b < g.nblk; ++b)
        for (int k = 0; k < g.steps; ++k)
            for (int n = 0; n < 16; ++n) {
                const int s = k & (TP - 1);
                out[g.code_bytes + ((size_t)b * g.steps + (k - s)) * SSB + 4 * n + s] = (uint8_t)inc_fetch1(tile + (size_t)b * g.steps * TB, k, n).sc;
            }
}
// SEP_PACK of one expert from its census descriptors (out: estride bytes; pad and slack zeroed). MUT (host test):
// 1 every w 5 group written as w 4 (truncated residuals), 2 group 1 of block 0 written 16 bytes late, 3 base + 1,
// 4 rows 0 and 1 of block 0 group 0 swapped, 5..6 encode_row mutants 1..2
template <int MUT = 0> inline void write_pack(const Geo &g, const uint8_t *tile, const uint32_t *desc, uint8_t *out) {
    std::memset(out + g.desc_off, 0, g.estride - g.desc_off);
    write_codes(g, tile, out);
    uint8_t *pay = out + g.pay_off;
    for (int b = 0; b < g.nblk; ++b)
        for (int gi = 0; gi < g.ngroups; ++gi) {
            const size_t i = (size_t)b * g.ngroups + gi;
            uint32_t d = desc[i];
            if constexpr (MUT == 1)
                if (desc_w(d) == 5) d = desc_make(desc_base(d), 4, desc_off16(d));
            put_le(out + g.desc_off + 4 * i, d, 4);
            const int ns = g.ns_of(gi);
            size_t off = (size_t)desc_off16(d) * 16u;
            if constexpr (MUT == 2)
                if (b == 0 && gi == 1) off += 16;
            for (int n = 0; n < 16; ++n) {
                uint8_t res[SEG];
                const uint32_t base = desc_base(d) + (MUT == 3 ? 1u : 0u);
                const int src = MUT == 4 && b == 0 && gi == 0 && n < 2 ? 1 - n : n;
                row_residuals(g, tile, b, gi, src, base, res);
                if constexpr (MUT == 1)
                    for (int k = 0; k < ns; ++k) res[k] &= 0xFu;
                if (off + group_bytes(desc_w(d), ns) <= g.pay_cap)
                    write_row<MUT == 5 ? 1 : MUT == 6 ? 2 : 0>(pay + off, d, ns, n, res);
            }
        }
}
// per-expert outcome of the host packer / certifier
struct ExpertStats {
    size_t payload = 0;            // payload bytes (SEP_PACK)
    uint64_t groups[NW] = {};      // groups by width class {0, 4, 5, 6, 8}
    uint64_t group_bytes_raw[NW] = {}; // the original scale bytes of those groups (16 rows x ns)
};
inline void stats_of(const Geo &g, const uint32_t *desc, ExpertStats &st) {
    st = ExpertStats{};
    for (int b = 0; b < g.nblk; ++b)
        for (int gi = 0; gi < g.ngroups; ++gi) {
            const uint32_t d = desc[(size_t)b * g.ngroups + gi];
            const int c = width_class(desc_w(d));
            if (c < 0) continue;
            ++st.groups[c];
            st.group_bytes_raw[c] += 16u * (uint64_t)g.ns_of(gi);
            st.payload += group_bytes(desc_w(d), g.ns_of(gi));
        }
}
// pack one expert (host). SEP_PACK: false when the payload does not fit (out is then unspecified; the tensor stays
// INCUMBENT). INCUMBENT: a copy.
template <int MUT = 0> inline bool pack_expert(const Geo &g, Arm arm, const uint8_t *tile, uint8_t *out, ExpertStats *st = nullptr) {
    if (arm == Arm::INCUMBENT) {
        std::memcpy(out, tile, g.estride);
        return true;
    }
    if (arm == Arm::SEP_RAW8) {
        write_raw8(g, tile, out);
        return true;
    }
    if (arm != Arm::SEP_PACK) return false;
    std::vector<uint32_t> stat((size_t)g.nblk * g.ngroups), desc(stat.size());
    census_expert(g, tile, stat.data());
    size_t total = 0;
    if (!plan_descs(g, stat.data(), desc.data(), total)) return false;
    write_pack<MUT>(g, tile, desc.data(), out);
    if (st) stats_of(g, desc.data(), *st);
    return true;
}
// lane-level reconstruction of (code word, scale byte) of (block b, step k, row n) from an arm's expert bytes
inline LRaw operand_at(const Geo &g, Arm arm, const uint8_t *e, int b, int k, int n) {
    if (arm == Arm::INCUMBENT) return inc_fetch1(e + (size_t)b * g.steps * TB, k, n);
    const uint8_t *cb = e + (size_t)b * g.steps * CSB;
    if (arm == Arm::SEP_RAW8) return raw8_fetch1(cb, e + g.code_bytes + (size_t)b * g.steps * SSB, k, n);
    const int gi = k / SEG, ns = g.ns_of(gi);
    const uint32_t d = ldg<uint32_t>(e + g.desc_off + ((size_t)b * g.ngroups + gi) * 4u);
    const Words4 x = expand_row(load_row(e + g.pay_off, g.pay_cap, d, ns, n), d, ns);
    return LRaw{code_fetch1(cb, k, n), pass_byte(x, k - gi * SEG)};
}
// back to the tile layout (round trip; the card's fallback runs the same per work-item)
inline void unpack_expert(const Geo &g, Arm arm, const uint8_t *e, uint8_t *tile) {
    for (int b = 0; b < g.nblk; ++b)
        for (int k = 0; k < g.steps; ++k)
            for (int n = 0; n < 16; ++n) {
                const LRaw r = operand_at(g, arm, e, b, k, n);
                const int s = k & (TP - 1);
                uint8_t *pb = tile + ((size_t)b * g.steps + (k - s)) * TB;
                put_le(pb + 128 * s + 8 * n, r.cw, 8);
                pb[512 + 4 * n + s] = (uint8_t)r.sc;
            }
}
// group-wise back to the tile layout (one load_row / expand per (block, group, row)); the bulk round-trip check
inline void unpack_expert_fast(const Geo &g, Arm arm, const uint8_t *e, uint8_t *tile) {
    if (arm == Arm::INCUMBENT) {
        std::memcpy(tile, e, g.estride);
        return;
    }
    for (int b = 0; b < g.nblk; ++b) {
        uint8_t *tb = tile + (size_t)b * g.steps * TB;
        const uint8_t *cb = e + (size_t)b * g.steps * CSB;
        for (int k = 0; k < g.steps; ++k) {
            const int s = k & (TP - 1);
            for (int n = 0; n < 16; ++n) std::memcpy(tb + (size_t)(k - s) * TB + 128 * s + 8 * n, cb + (size_t)k * CSB + 8 * n, 8);
        }
        for (int gi = 0; gi < g.ngroups; ++gi) {
            const int k0 = gi * SEG, ns = g.ns_of(gi);
            uint32_t d = 0;
            if (arm == Arm::SEP_PACK) d = ldg<uint32_t>(e + g.desc_off + ((size_t)b * g.ngroups + gi) * 4u);
            for (int n = 0; n < 16; ++n) {
                Words4 x{};
                if (arm == Arm::SEP_PACK) x = expand_row(load_row(e + g.pay_off, g.pay_cap, d, ns, n), d, ns);
                for (int kk = 0; kk < ns; ++kk) {
                    const int k = k0 + kk, s = k & (TP - 1);
                    const uint32_t sc = arm == Arm::SEP_PACK ? pass_byte(x, kk) : e[g.code_bytes + ((size_t)b * g.steps + (k - s)) * SSB + 4 * n + s];
                    tb[(size_t)(k - s) * TB + 512 + 4 * n + s] = (uint8_t)sc;
                }
            }
        }
    }
}
// GGUF NVFP4 expert bytes (rows x cols, row r = cols / 64 blocks of {d[4] UE4M3, qs[32]}) -> the incumbent tile layout
// (pl::NVFP4P::repack_block then xm::repack_tiles, composed): (block b, step k, row n): code bytes = qs[8 (k % 4) ..] of
// file block k / 4 of row 16 b + n, scale = its d[k % 4]
inline void nvfp4_file_to_tile(const uint8_t *src, int rows, int cols, uint8_t *tile) {
    const size_t rb = (size_t)cols / 64 * 36;
    const int steps = cols / 16;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row = src + (size_t)r * rb;
        const int b = r / 16, n = r % 16;
        for (int k = 0; k < steps; ++k) {
            const uint8_t *fb = row + (size_t)(k / 4) * 36;
            const int s = k & (TP - 1);
            uint8_t *pb = tile + ((size_t)b * steps + (k - s)) * TB;
            std::memcpy(pb + 128 * s + 8 * n, fb + 4 + 8 * (k % 4), 8);
            pb[512 + 4 * n + s] = fb[k % 4];
        }
    }
}
// the format + exactness certificate of one expert: every operand (and its 8 DecPP B words) equals the tile layout's;
// SEP_PACK also: canonical descriptors (valid widths, exact prefix offsets, base + largest residual <= 255 implied by
// exactness), payload inside the area, zero pad and slack.
struct ExpertCert { uint64_t operands = 0, mismatches = 0, word_mismatches = 0, bad_desc = 0, bad_pad = 0; size_t payload = 0; bool ok = false; };
inline ExpertCert certify_expert(const Geo &g, Arm arm, const uint8_t *e, const uint8_t *tile) {
    ExpertCert c;
    if (arm == Arm::SEP_PACK) {
        // the canonical table from the original bytes (minimal widths, group minima, exact prefix offsets): every stored
        // descriptor must be it (the card's certifier compares against the same table)
        const size_t nd = (size_t)g.nblk * g.ngroups;
        std::vector<uint32_t> stat(nd), canon(nd);
        census_expert(g, tile, stat.data());
        size_t total = 0;
        if (!plan_descs(g, stat.data(), canon.data(), total)) ++c.bad_desc;
        size_t run = 0;
        for (int b = 0; b < g.nblk; ++b)
            for (int gi = 0; gi < g.ngroups; ++gi) {
                const size_t di = (size_t)b * g.ngroups + gi;
                const uint32_t d = ldg<uint32_t>(e + g.desc_off + di * 4u);
                const uint32_t w = desc_w(d);
                const int ns = g.ns_of(gi);
                if (!width_ok_ns(w, ns) || (size_t)desc_off16(d) * 16u != run || d != canon[di]) ++c.bad_desc;
                run += width_ok_ns(w, ns) ? group_bytes(w, ns) : PAY_SLACK;
            }
        if (run > g.pay_cap) ++c.bad_desc;
        c.payload = run;
        for (size_t i = g.desc_off + g.desc_bytes; i < g.pay_off; ++i) c.bad_pad += e[i] != 0;
        for (size_t i = g.pay_off + (run < g.pay_cap ? run : g.pay_cap); i < g.estride; ++i) c.bad_pad += e[i] != 0;
    }
    for (int b = 0; b < g.nblk; ++b)
        for (int k = 0; k < g.steps; ++k)
            for (int n = 0; n < 16; ++n) {
                const LRaw r = operand_at(g, arm, e, b, k, n), t = inc_fetch1(tile + (size_t)b * g.steps * TB, k, n);
                ++c.operands;
                c.mismatches += r.cw != t.cw || r.sc != t.sc;
                uint32_t wa[8], wb[8];
                nvd::DecPP<nvd::HostOps>::words(r.cw, r.sc, wa);
                nvd::DecPP<nvd::HostOps>::words(t.cw, t.sc, wb);
                c.word_mismatches += std::memcmp(wa, wb, sizeof wa) != 0;
            }
    c.ok = c.mismatches == 0 && c.word_mismatches == 0 && c.bad_desc == 0 && c.bad_pad == 0;
    return c;
}

namespace detail {
// Unforgeable load-time seal binding a Cert's (arm, W, geo) to the packer/certifier that produced it,
// so copying a valid Cert and swapping W/arm/geo cannot pass CertView::from().
inline uint64_t cert_seal(Arm arm, const uint8_t *W, const Geo &g) noexcept {
    auto mix = [](uint64_t x) noexcept -> uint64_t {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    uint64_t h = mix(0x6e7673705f736561ull ^ (uint64_t)(int)arm);
    h = mix(h ^ (uint64_t)reinterpret_cast<uintptr_t>(W));
    h = mix(h ^ ((uint64_t)(uint32_t)g.rows << 32 | (uint64_t)(uint32_t)g.cols));
    h = mix(h ^ ((uint64_t)(uint32_t)g.ne << 32 | (uint64_t)(uint32_t)g.nblk));
    h = mix(h ^ (uint64_t)g.estride);
    h = mix(h ^ (uint64_t)g.desc_off);
    h = mix(h ^ (uint64_t)g.pay_off);
    h = mix(h ^ (uint64_t)g.tensor_bytes);
    return h ? h : 1ull;
}
} // namespace detail

struct Cert;
class CertView;
inline Cert cert_incumbent(const Geo &g, const uint8_t *W);
inline Cert pack_tensor_host(const Geo &g, Arm arm, const uint8_t *tile, uint8_t *out, const uint8_t *dev_W);
namespace detail {
template <class Q>
inline Cert pack_tensor_impl(Q &q, uint8_t *W, const Geo &g, Arm arm, uint8_t *tmp, size_t tmp_bytes, uint32_t *scratch, size_t scratch_words);
} // namespace detail

// ---- the tensor certificate: what a plan needs to launch an arm on W ----
struct Cert {
    bool ok = false;
    Arm arm = Arm::INCUMBENT;
    const uint8_t *W = nullptr;
    Geo geo{};
    uint64_t experts = 0;                       // experts certified (must be geo.ne)
    uint64_t operands = 0, mismatches = 0, bad = 0; // operands checked, differing operands / B words, format faults
    uint64_t payload_bytes = 0;                 // SEP_PACK: sum of the experts' payload bytes
    uint64_t groups[NW] = {}, group_bytes_raw[NW] = {};
    std::vector<uint32_t> expert_payload;      // SEP_PACK: payload bytes per expert (route-dependent savings)
    std::string why;
    // logical scale-side bytes one expert reads in this layout (scale stream / descriptors + payload)
    uint64_t expert_scale_read(int e) const {
        if (arm != Arm::SEP_PACK) return geo.scale_bytes;
        return geo.desc_bytes + (e >= 0 && (size_t)e < expert_payload.size() ? expert_payload[(size_t)e] : 0u);
    }

  private:
    uint64_t seal_ = 0; // set ONLY by cert_incumbent / pack_tensor_host / detail::pack_tensor_impl when ok == true
    void seal_now() noexcept { seal_ = ok ? detail::cert_seal(arm, W, geo) : 0ull; }
    bool seal_valid() const noexcept { return ok && seal_ != 0ull && seal_ == detail::cert_seal(arm, W, geo); }
    friend Cert cert_incumbent(const Geo &g, const uint8_t *W);
    friend Cert pack_tensor_host(const Geo &g, Arm arm, const uint8_t *tile, uint8_t *out, const uint8_t *dev_W);
    template <class Q>
    friend Cert detail::pack_tensor_impl(Q &q, uint8_t *W, const Geo &g, Arm arm, uint8_t *tmp, size_t tmp_bytes, uint32_t *scratch, size_t scratch_words);
    friend class CertView;
};
inline Cert cert_incumbent(const Geo &g, const uint8_t *W) {
    Cert c;
    c.ok = W != nullptr;
    c.arm = Arm::INCUMBENT;
    c.W = W;
    c.geo = g;
    c.experts = (uint64_t)g.ne;
    if (!c.ok) c.why = "null tensor";
    c.seal_now();
    return c;
}
// host packer of a whole tensor (host memory, ne x estride bytes in the tile layout): out receives the arm's layout or,
// when any expert fails the size or format certificate, the incumbent layout (fail-closed; Cert.ok false, arm INCUMBENT
// in the returned cert's fallback flag). dev_W: the address the plans will see for out on the card (or out itself).
inline Cert pack_tensor_host(const Geo &g, Arm arm, const uint8_t *tile, uint8_t *out, const uint8_t *dev_W) {
    Cert c;
    c.arm = arm;
    c.W = dev_W;
    c.geo = g;
    if (arm == Arm::INCUMBENT) {
        std::memcpy(out, tile, g.tensor_bytes);
        return cert_incumbent(g, dev_W);
    }
    if (arm == Arm::SEP_PACK) c.expert_payload.assign((size_t)g.ne, 0u);
    bool good = true;
    for (int e = 0; e < g.ne && good; ++e) {
        const uint8_t *te = tile + (size_t)e * g.estride;
        uint8_t *oe = out + (size_t)e * g.estride;
        ExpertStats st;
        if (!pack_expert(g, arm, te, oe, &st)) {
            good = false;
            c.why = "size certificate: expert " + std::to_string(e) + " payload exceeds the area";
            break;
        }
        const ExpertCert ec = certify_expert(g, arm, oe, te);
        c.operands += ec.operands;
        c.mismatches += ec.mismatches + ec.word_mismatches;
        c.bad += ec.bad_desc + ec.bad_pad;
        if (!ec.ok) {
            good = false;
            c.why = "format certificate: expert " + std::to_string(e);
            break;
        }
        ++c.experts;
        if (arm == Arm::SEP_PACK) {
            c.expert_payload[(size_t)e] = (uint32_t)st.payload;
            c.payload_bytes += st.payload;
            for (int i = 0; i < NW; ++i) { c.groups[i] += st.groups[i]; c.group_bytes_raw[i] += st.group_bytes_raw[i]; }
        }
    }
    if (!good) {
        std::memcpy(out, tile, g.tensor_bytes); // fail-closed: the whole tensor in the incumbent layout
        c.ok = false;
        return c;
    }
    c.ok = c.experts == (uint64_t)g.ne;
    c.seal_now();
    return c;
}

// ---- the step schedules (host-safe templates over a lane-operations policy O; the card instantiates them per lane) ----
// Plain one-token body (nvd::XFullD<MODE, 1, BI, 1>::body_bi line by line) with the weights from a source S:
//   S::fetch<PF>(o, k, Raw *) the pass at k, S::prefetch(o, kp) the L1 prefetch of the pass at kp.
// O: Raw, C, bop(Raw), load_a(ptr), dpas(A, B, C), zero(), add(C, C) (+ what S calls).
template <class S, class O> inline typename O::C xfull_sched(const O &o, const S &s, int steps, const uint16_t *pa, size_t pp) {
    constexpr int PF = PLAIN_PF;
    using Raw = typename O::Raw;
    using C = typename O::C;
    Raw r[PF];
    s.template fetch<PF>(o, 0, r);
    C tot = o.zero();
    for (int k0 = 0; k0 < steps; k0 += SEG) {
        const int ns = imin(SEG, steps - k0);
        C c1 = o.zero(), c23 = o.zero();
        for (int b = 0; b < ns; b += PF) {
            const int kb = k0 + b, kn = imin(kb + PF, steps - PF);
            Raw n[PF];
            s.template fetch<PF>(o, kn, n);
            s.prefetch(o, imin(kb + PLAIN_PD, steps - PF));
            INK_NVSP_UNROLL
            for (int i = 0; i < PF; ++i) {
                const auto bw = o.bop(r[i]);
                const uint16_t *pk = pa + (size_t)(kb + i) * 16;
                const auto a0 = o.load_a(pk), a1 = o.load_a(pk + pp), a2 = o.load_a(pk + 2 * pp);
                c1 = o.dpas(a0, bw, c1);
                c23 = o.dpas(a1, bw, c23);
                c23 = o.dpas(a2, bw, c23);
            }
            INK_NVSP_UNROLL
            for (int i = 0; i < PF; ++i) r[i] = n[i];
        }
        c1 = o.add(c1, c23);
        tot = o.add(tot, c1);
    }
    return tot;
}
// sources: the incumbent tile layout (block base wb) and SEP_RAW8 (code / scale block bases)
struct SrcInc {
    const uint8_t *wb;
    template <int PF, class O> void fetch(const O &o, int k, typename O::Raw *r) const { o.template inc_fetch<PF>(wb, k, r); }
    template <class O> void prefetch(const O &o, int kp) const { o.prefetch_inc(wb, kp); }
};
struct SrcRaw8 {
    const uint8_t *cb, *sb;
    template <int PF, class O> void fetch(const O &o, int k, typename O::Raw *r) const { o.template raw8_fetch<PF>(cb, sb, k, r); }
    template <class O> void prefetch(const O &o, int kp) const { o.prefetch_sep(cb, sb, kp); }
};
// Plain one-token body over SEP_PACK: the same steps, sums and code-word schedule as xfull_sched; the block's
// descriptors one per lane (loaded once); group g + 1's payload words loaded at segment g's start, one segment
// ahead; at each segment start the group's 4 pass words; step i of a pass takes byte i of word 0; words rotate per pass.
// O additionally: Code, X (Words4-like), G (RowWords-like), DL, codes<PF>(cb, k, Code *), desc_lanes(dp, ng), bcast(DL, g),
// group(pay, cap, d, ns), expand(G, d, ns), raw(Code, X, i), rotate(X &), prefetch_sep(cb, nullptr, kp).
// MUT (host test only): 1 no rotation, 2 group g + 1 loaded with group g's descriptor, 3 byte i + 1 of the pass word,
// 4 the expansion's base dropped (MUT passed to expand), 5 every group read as 16 steps
template <class O, int MUT = 0>
inline typename O::C xfull_pack(const O &o, const uint8_t *cb, const uint8_t *dp, const uint8_t *pay, size_t cap, int steps, int ng,
                                const uint16_t *pa, size_t pp) {
    constexpr int PF = PLAIN_PF;
    using Code = typename O::Code;
    using C = typename O::C;
    Code r[PF];
    o.template codes<PF>(cb, 0, r);
    const auto dl = o.desc_lanes(dp, ng);
    uint32_t dc = o.bcast(dl, 0);
    auto gw = o.group(pay, cap, dc, MUT == 5 ? SEG : imin(SEG, steps));
    C tot = o.zero();
    int g = 0;
    for (int k0 = 0; k0 < steps; k0 += SEG, ++g) {
        const int ns = imin(SEG, steps - k0);
        auto x = o.template expand<MUT == 4 ? 4 : 0>(gw, dc, MUT == 5 ? SEG : ns);
        if (g + 1 < ng) {
            if constexpr (MUT != 2) dc = o.bcast(dl, g + 1);
            gw = o.group(pay, cap, dc, MUT == 5 ? SEG : imin(SEG, steps - k0 - SEG));
        }
        C c1 = o.zero(), c23 = o.zero();
        for (int b = 0; b < ns; b += PF) {
            const int kb = k0 + b, kn = imin(kb + PF, steps - PF);
            Code n[PF];
            o.template codes<PF>(cb, kn, n);
            o.prefetch_sep(cb, nullptr, imin(kb + PLAIN_PD, steps - PF));
            INK_NVSP_UNROLL
            for (int i = 0; i < PF; ++i) {
                const auto bw = o.bop(o.raw(r[i], x, MUT == 3 ? (i + 1) & 3 : i));
                const uint16_t *pk = pa + (size_t)(kb + i) * 16;
                const auto a0 = o.load_a(pk), a1 = o.load_a(pk + pp), a2 = o.load_a(pk + 2 * pp);
                c1 = o.dpas(a0, bw, c1);
                c23 = o.dpas(a1, bw, c23);
                c23 = o.dpas(a2, bw, c23);
            }
            INK_NVSP_UNROLL
            for (int i = 0; i < PF; ++i) r[i] = n[i];
            if constexpr (MUT != 1) o.rotate(x);
        }
        c1 = o.add(c1, c23);
        tot = o.add(tot, c1);
    }
    return tot;
}
// DSpark segment body over SEP_PACK (s3p::seg_body<M, PF 1> with the scales from the two groups' pass words): the code
// words one step ahead (s3p::next_pass), per step and B tile the incumbent's 6 DPAS in its order, the fold c1 + c23 and
// the stores. O (s3p::DevSG's operations plus): Code, X, Q, code1(cb, k), group(pay, cap, d, ns), expand(G, d, ns),
// head(X) (word 0), next(Q) (>> 8), rawq(Code, Q) (byte 0), rotate(X &). IU 0: the 4-step loop rolled, 1 unrolled.
// MUT (host test only): 1 the queue word not shifted, 2 no rotation, 3 stream 1 with stream 0's descriptor,
// 4 the next code word one step late, 5 c1 = c23 + c23 at the fold
template <int M, int IU, int MUT = 0, class O>
inline void s3_pack(const O &o, const uint8_t *c0, const uint8_t *c1, uint32_t d0, uint32_t d1, const uint8_t *pay, size_t cap, int k0, int ns,
                    const uint16_t *pa, size_t pp, int cols, float *so, float *so1) {
    using Code = typename O::Code;
    using A = typename O::template A<M>;
    using C = typename O::template C<M>;
    if constexpr (MUT == 3) d1 = d0;
    Code r0 = o.code1(c0, k0), r1 = o.code1(c1, k0);
    auto x0 = o.expand(o.group(pay, cap, d0, ns), d0, ns);
    auto x1 = o.expand(o.group(pay, cap, d1, ns), d1, ns);
    C c1a = o.template zero<M>(), c23a = o.template zero<M>(), c1b = o.template zero<M>(), c23b = o.template zero<M>();
    for (int b = 0; b < ns; b += TP) {
        auto q0 = o.head(x0), q1 = o.head(x1);
        auto step = [&](int i) {
            const int kk = b + i;
            const int kn = MUT == 4 ? k0 + imin(kk + 2, ns - 1) : s3p::next_pass(k0, kk, ns, 1);
            const Code n0 = o.code1(c0, kn), n1 = o.code1(c1, kn);
            const auto bw0 = o.bop(o.rawq(r0, q0));
            const auto bw1 = o.bop(o.rawq(r1, q1));
            const A x0a = o.template load_a<M>(pa + s3p::a_off(0, pp, 0, cols, kk));
            const A x1a = o.template load_a<M>(pa + s3p::a_off(1, pp, 0, cols, kk));
            const A x2a = o.template load_a<M>(pa + s3p::a_off(2, pp, 0, cols, kk));
            c1a = o.template dpas<M>(x0a, bw0, c1a);
            c23a = o.template dpas<M>(x1a, bw0, c23a);
            c23a = o.template dpas<M>(x2a, bw0, c23a);
            c1b = o.template dpas<M>(x0a, bw1, c1b);
            c23b = o.template dpas<M>(x1a, bw1, c23b);
            c23b = o.template dpas<M>(x2a, bw1, c23b);
            if constexpr (MUT != 1) {
                q0 = o.next(q0);
                q1 = o.next(q1);
            }
            r0 = n0;
            r1 = n1;
        };
        if constexpr (IU != 0) {
            INK_NVSP_UNROLL
            for (int i = 0; i < TP; ++i) step(i);
        } else {
            INK_NVSP_NOUNROLL
            for (int i = 0; i < TP; ++i) step(i);
        }
        if constexpr (MUT != 2) {
            o.rotate(x0);
            o.rotate(x1);
        }
    }
    if constexpr (MUT == 5) {
        o.template store<M>(so, o.template add<M>(c23a, c23a));
        o.template store<M>(so1, o.template add<M>(c23b, c23b));
    } else {
        o.template store<M>(so, o.template add<M>(c1a, c23a));
        o.template store<M>(so1, o.template add<M>(c1b, c23b));
    }
}

// ---- immutable host-validated plans ----
// Trusted-producer metadata contract: device-resident routing/tile arrays (ntiles, tile_exp, tile_s0, tile_n, ids)
// are normally produced on-device by the router / moe_group without a host round-trip. Callers with host-visible
// mirrors may verify them with the SYCL-free validators validate_gate_meta / validate_small3_meta / validate_down_ids
// below; in addition, every device kernel enforces fail-closed bounds guards (tile_n, tile_s0 vs p_rows/hp_rows,
// expert ID clamping before both weight and escale lookups) so even corrupted device metadata cannot access OOB.
namespace detail {
inline void require(bool c, const char *msg) {
    if (!c) throw std::invalid_argument(std::string("ink::nvsp::Plan: ") + msg);
}
inline bool aligned(const void *p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }
// bytes of n elements of T (overflow fails)
template <class T> inline bool bytes_of(size_t n, size_t &b) { return dt::mul_ok(n, sizeof(T), b); }
inline void cert_ok(const Cert &c, int rows, int cols) {
    require(arm_ok(c.arm), "unknown arm");
    require(c.ok, "the tensor's certificate failed (fail-closed: launch INCUMBENT on the original layout)");
    require(c.W != nullptr && aligned(c.W, 64), "tensor null or not 64-byte aligned");
    Geo g;
    require(Geo::make(c.geo.rows, c.geo.cols, c.geo.ne, c.geo.estride, g) == nullptr && g.same(c.geo), "certificate geometry is not canonical");
    size_t min_tb = 0;
    require(dt::mul_ok((size_t)c.geo.ne, c.geo.estride, min_tb) && c.geo.tensor_bytes >= min_tb && c.geo.desc_bytes <= c.geo.scale_bytes,
            "certificate geometry bounds");
    require(c.experts == (uint64_t)c.geo.ne && c.geo.ne > 0, "certificate does not cover every expert");
    if (c.arm == Arm::INCUMBENT) {
        require(c.operands == 0ull && c.payload_bytes == 0ull && c.expert_payload.empty(),
                "INCUMBENT certificate must not carry SEP metadata");
    } else {
        const uint64_t expect_ops = g.expected_operands();
        require(expect_ops > 0ull && c.operands == expect_ops, "SEP certificate did not certify every operand");
        require(c.mismatches == 0 && c.bad == 0, "certificate records differing operands or format faults");
        if (c.arm == Arm::SEP_RAW8) {
            require(c.payload_bytes == 0ull && c.expert_payload.empty(),
                    "SEP_RAW8 certificate must not carry SEP_PACK payload metadata");
            for (int i = 0; i < NW; ++i)
                require(c.groups[i] == 0ull && c.group_bytes_raw[i] == 0ull,
                        "SEP_RAW8 certificate must not carry SEP_PACK group statistics");
        } else {
            require(c.expert_payload.size() == (size_t)c.geo.ne, "SEP_PACK certificate missing per-expert payload sizes");
            uint64_t psum = 0;
            for (uint32_t ep : c.expert_payload) {
                require((size_t)ep <= c.geo.pay_cap, "SEP_PACK expert payload exceeds pay_cap");
                psum += ep;
            }
            require(psum == c.payload_bytes, "SEP_PACK certificate payload_bytes mismatch");
        }
    }
    require(c.geo.rows == rows && c.geo.cols == cols, "tensor shape differs from the job's");
    require(dt::range_ok(c.W, c.geo.tensor_bytes), "tensor address range overflows");
}
// a group-array set (MoeGroups' tile fields): ntiles [1], tile_exp / tile_s0 / tile_n [cap]
struct Tiles { const int32_t *ntiles = nullptr, *tile_exp = nullptr, *tile_s0 = nullptr, *tile_n = nullptr; size_t cap = 0; };
inline void tiles_ok(const Tiles &t, int tiles) {
    require(tiles >= 0 && (size_t)tiles <= t.cap, "tiles beyond the group arrays' capacity");
    require(t.ntiles && t.tile_exp && t.tile_s0 && t.tile_n, "group arrays missing");
    require(aligned(t.ntiles, 4) && aligned(t.tile_exp, 4) && aligned(t.tile_s0, 4) && aligned(t.tile_n, 4), "group arrays misaligned");
    size_t b = 0;
    require(bytes_of<int32_t>(t.cap, b) && dt::range_ok(t.ntiles, 4) && dt::range_ok(t.tile_exp, b) && dt::range_ok(t.tile_s0, b) &&
                dt::range_ok(t.tile_n, b),
            "group array ranges overflow");
}
inline bool tiles_overlap(const Tiles &t, const void *p, size_t n) {
    size_t b = 0;
    if (!bytes_of<int32_t>(t.cap, b)) return true;
    return dt::overlap(p, n, t.ntiles, 4) || dt::overlap(p, n, t.tile_exp, b) || dt::overlap(p, n, t.tile_s0, b) || dt::overlap(p, n, t.tile_n, b);
}
} // namespace detail

// Lightweight, trivially-copyable handle to a load-time validated Cert (0 heap allocations, O(1) runtime checks).
// Cannot be forged with ok() == true: the value constructor is private and only CertView::from(const Cert &) constructs
// a valid handle after running full detail::cert_ok() validation once.
class CertView {
  public:
    CertView() = default;
    static CertView from(const Cert &c) {
        detail::cert_ok(c, c.geo.rows, c.geo.cols);
        detail::require(c.seal_valid(), "Cert seal invalid (mutated W/arm/geo or not created by packer/certifier)");
        return CertView(c.arm, c.W, c.geo);
    }
    bool ok() const { return ok_; }
    Arm arm() const { return arm_; }
    const uint8_t *W() const { return W_; }
    const Geo &geo() const { return geo_; }

  private:
    CertView(Arm arm, const uint8_t *W, const Geo &geo) : arm_(arm), W_(W), geo_(geo), ok_(true) {}
    Arm arm_ = Arm::INCUMBENT;
    const uint8_t *W_ = nullptr;
    Geo geo_{};
    bool ok_ = false;
};
static_assert(std::is_trivially_copyable_v<CertView>, "nvsp::CertView must be trivially copyable (0 heap allocs)");

namespace detail {
inline void cert_view_ok(const CertView &v, int rows, int cols) {
    require(v.ok() && arm_ok(v.arm()), "CertView is empty/unvalidated (construct via CertView::from)");
    require(v.W() != nullptr && aligned(v.W(), 64), "tensor null or not 64-byte aligned");
    require(v.geo().rows == rows && v.geo().cols == cols, "tensor shape differs from the job's");
    require(dt::range_ok(v.W(), v.geo().tensor_bytes), "tensor address range overflows");
}
} // namespace detail

// one-token gate|up (XFull MODE 0, MMAX 1): the engine's x1 groups (tile k = slot k), H in parts to Hp rows s0 + r
template <class CertT>
struct GateArgsBase {
    CertT cert;                   // the gate|up tensor (rows 2 nff, cols)
    int cols = 0, nff = 0, tiles = 0;
    detail::Tiles g;              // contract (as the incumbent's x1): tile_n[t] == 1, tile_s0[t] < hp_rows (and < p_rows unless one), tile_exp[t] < ne
    const uint16_t *P = nullptr; size_t pp = 0, p_cap = 0; bool one = true; int p_rows = 1; // P capacity in halfwords
    const float *escale = nullptr; size_t escale_cap = 0; float beta = 0.0f, lb = 0.0f;
    uint16_t *Hp = nullptr; size_t hpp = 0, hp_cap = 0; int hp_rows = 0; // Hp capacity in halfwords
};
using GateArgs = GateArgsBase<Cert>;
using GateViewArgs = GateArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<GateViewArgs>, "nvsp::GateViewArgs must be trivially copyable");

class GatePlan {
  public:
    GatePlan() = delete;
    GatePlan(const GatePlan &) = default;
    GatePlan(GatePlan &&) = default;
    GatePlan &operator=(const GatePlan &) = delete;
    GatePlan &operator=(GatePlan &&) = delete;
    static GatePlan make(const GateViewArgs &a) {
        using detail::require;
        require(a.nff > 0 && a.nff <= INT_MAX / 2 && a.nff % 16 == 0 && a.cols > 0 && a.cols % 128 == 0,
                "nff must be a positive multiple of 16 (2 * nff in int) and cols a multiple of 128");
        size_t rows2 = 0;
        require(dt::mul_ok((size_t)a.nff, 2u, rows2) && rows2 <= (size_t)INT_MAX, "2 * nff overflows int");
        detail::cert_view_ok(a.cert, (int)rows2, a.cols);
        require(gate_up_shape_ok(a.cols, a.nff, a.P, a.pp), "gate_up shape / P block-read alignment (nvd::gate_up_ok)");
        detail::tiles_ok(a.g, a.tiles);
        require(a.p_rows >= 1 && (!a.one || a.p_rows == 1), "P rows (one: exactly 1)");
        size_t prow = 0, pneed = 0, pb = 0;
        require(dt::mul_ok((size_t)a.p_rows, (size_t)a.cols, prow) && a.pp >= prow, "P part stride smaller than its rows");
        require(dt::mul_ok(a.pp, 2, pneed) && pneed <= SIZE_MAX - prow && pneed + prow <= a.p_cap, "P capacity");
        require(detail::bytes_of<uint16_t>(a.p_cap, pb) && dt::range_ok(a.P, pb), "P range overflows");
        require(a.hp_rows >= 1 && a.Hp && detail::aligned(a.Hp, 2), "Hp missing / rows");
        size_t hrow = 0, hneed = 0, hb = 0;
        require(dt::mul_ok((size_t)a.hp_rows, (size_t)a.nff, hrow) && a.hpp >= hrow, "Hp part stride smaller than its rows");
        require(dt::mul_ok(a.hpp, 2, hneed) && hneed <= SIZE_MAX - hrow && hneed + hrow <= a.hp_cap, "Hp capacity");
        require(detail::bytes_of<uint16_t>(a.hp_cap, hb) && dt::range_ok(a.Hp, hb), "Hp range overflows");
        require(std::isfinite(a.beta) && a.beta > 0.0f && std::isfinite(a.lb), "SITU beta / linear beta");
        size_t eb = 0;
        if (a.escale) require(a.escale_cap >= (size_t)a.cert.geo().ne && detail::aligned(a.escale, 4) && detail::bytes_of<float>(a.escale_cap, eb) &&
                                  dt::range_ok(a.escale, eb),
                              "escale capacity / alignment");
        require(!dt::overlap(a.Hp, hb, a.cert.W(), a.cert.geo().tensor_bytes) && !dt::overlap(a.Hp, hb, a.P, pb) &&
                    !(a.escale && dt::overlap(a.Hp, hb, a.escale, eb)) && !detail::tiles_overlap(a.g, a.Hp, hb),
                "Hp overlaps a read range");
        size_t g1 = 0, g2 = 0;
        require(dt::mul_ok((size_t)a.tiles, (size_t)(a.nff / 16), g1) && dt::mul_ok(g1, 32u, g2) && g2 <= (size_t)INT_MAX, "grid overflows int");
        return GatePlan(a);
    }
    static GatePlan make(const GateArgs &a) {
        return make(GateViewArgs{CertView::from(a.cert), a.cols, a.nff, a.tiles, a.g, a.P, a.pp, a.p_cap, a.one, a.p_rows,
                                 a.escale, a.escale_cap, a.beta, a.lb, a.Hp, a.hpp, a.hp_cap, a.hp_rows});
    }
    const GateViewArgs &args() const { return a_; }
    Arm arm() const { return a_.cert.arm(); }
    const Geo &geo() const { return a_.cert.geo(); }

  private:
    explicit GatePlan(const GateViewArgs &a) : a_(a) {}
    const GateViewArgs a_;
};
// one-token down + FFN tail (dt::DownTail<1, 0, true>)
template <class CertT>
struct DownTailArgsBase {
    CertT cert;                   // the down tensor (rows E, cols nff)
    dt::DownJob d;                // d.W must be cert.W, d.estride cert.geo.estride
    dt::TailJob t;
    size_t hp_cap = 0, ids_cap = 0;       // Hp capacity in halfwords (>= 3 * hpp), ids capacity in int32s (>= 8)
    size_t escale_cap = 0, w_cap = 0;     // escale capacity in floats (>= ne when non-null), w capacity in floats (>= 8)
    size_t st_in_cap = 0, st_out_cap = 0; // st_in / st_out capacity in floats (>= 3 * (off + E))
    size_t cw_cap = 0, fi_cap = 0;        // cw capacity in floats (>= 4 * E), fi capacity in floats (>= E)
    size_t ffn_out_cap = 0, out_cap = 0;  // ffn_out / out capacity in floats (>= E)
    const float *st_tok = nullptr;        // optional companion per-token state buffer (checked for capacity & non-overlap when non-null)
    size_t st_tok_cap = 0;                // st_tok capacity in floats (>= 3 * (off + E) when st_tok != nullptr)
};
using DownTailArgs = DownTailArgsBase<Cert>;
using DownTailViewArgs = DownTailArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<DownTailViewArgs>, "nvsp::DownTailViewArgs must be trivially copyable");

class DownTailPlan {
  public:
    DownTailPlan() = delete;
    DownTailPlan(const DownTailPlan &) = default;
    DownTailPlan(DownTailPlan &&) = default;
    DownTailPlan &operator=(const DownTailPlan &) = delete;
    DownTailPlan &operator=(DownTailPlan &&) = delete;
    static DownTailPlan make(const DownTailViewArgs &a) {
        using detail::require;
        require(a.d.E > 0 && a.d.nff > 0 && a.d.nff % 128 == 0, "positive down dimensions required (nff % 128 == 0)");
        detail::cert_view_ok(a.cert, a.d.E, a.d.nff);
        require(a.d.W == a.cert.W() && a.d.estride == a.cert.geo().estride && a.d.n_expert == a.cert.geo().ne, "down job tensor differs from the certificate");
        require(dt::fused_ok(1, 0, a.d, a.t), "down + tail shapes, pointers, strides or overlapping ranges (dt::fused_ok)");
        require(std::isfinite(a.t.scale), "tail conv scale must be finite");
        require(a_ok(a.d.Hp, a.d.hpp, a.d.nff), "Hp block-read alignment (nvd::a_ok)");
        size_t hneed = 0, hp_b = 0, ids_b = 0, w_b = 0, es_b = 0;
        require(dt::mul_ok(a.d.hpp, 3u, hneed) && hneed <= a.hp_cap && detail::bytes_of<uint16_t>(a.hp_cap, hp_b) && dt::range_ok(a.d.Hp, hp_b),
                "Hp capacity (3 parts of hpp)");
        require(a.ids_cap >= (size_t)dt::NU && detail::aligned(a.d.ids, 4) && detail::bytes_of<int32_t>(a.ids_cap, ids_b) &&
                    dt::range_ok(a.d.ids, ids_b),
                "ids capacity / alignment");
        require(a.w_cap >= (size_t)dt::NU && detail::aligned(a.t.w, 4) && detail::bytes_of<float>(a.w_cap, w_b) && dt::range_ok(a.t.w, w_b),
                "w capacity / alignment");
        if (a.t.escale)
            require(a.escale_cap >= (size_t)a.cert.geo().ne && detail::aligned(a.t.escale, 4) && detail::bytes_of<float>(a.escale_cap, es_b) &&
                        dt::range_ok(a.t.escale, es_b),
                    "escale capacity / alignment");
        size_t st_slots = 0, st_need = 0, stin_b = 0, stout_b = 0, sttok_b = 0;
        require(a.t.off >= 0 && (size_t)a.t.off <= SIZE_MAX - (size_t)a.d.E, "conv state offset overflow");
        st_slots = (size_t)a.t.off + (size_t)a.d.E;
        require(dt::mul_ok(st_slots, 3u, st_need), "conv state elements overflow");
        require(a.st_in_cap >= st_need && detail::aligned(a.t.st_in, 4) && detail::bytes_of<float>(a.st_in_cap, stin_b) &&
                    dt::range_ok(a.t.st_in, stin_b),
                "st_in capacity / alignment");
        require(a.st_out_cap >= st_need && detail::aligned(a.t.st_out, 4) && detail::bytes_of<float>(a.st_out_cap, stout_b) &&
                    dt::range_ok(a.t.st_out, stout_b),
                "st_out capacity / alignment");
        if (a.st_tok)
            require(a.st_tok_cap >= st_need && detail::aligned(a.st_tok, 4) && detail::bytes_of<float>(a.st_tok_cap, sttok_b) &&
                        dt::range_ok(a.st_tok, sttok_b),
                    "st_tok capacity / alignment");
        size_t cw_need = 0, cw_b = 0, fi_b = 0, ffo_b = 0, out_b = 0;
        require(dt::mul_ok((size_t)a.d.E, 4u, cw_need) && a.cw_cap >= cw_need && detail::aligned(a.t.cw, 4) && detail::bytes_of<float>(a.cw_cap, cw_b) &&
                    dt::range_ok(a.t.cw, cw_b),
                "cw capacity / alignment");
        require(a.fi_cap >= (size_t)a.d.E && detail::aligned(a.t.fi, 4) && detail::bytes_of<float>(a.fi_cap, fi_b) && dt::range_ok(a.t.fi, fi_b),
                "fi capacity / alignment");
        require(a.ffn_out_cap >= (size_t)a.d.E && detail::aligned(a.t.ffn_out, 4) && detail::bytes_of<float>(a.ffn_out_cap, ffo_b) &&
                    dt::range_ok(a.t.ffn_out, ffo_b),
                "ffn_out capacity / alignment");
        require(a.out_cap >= (size_t)a.d.E && detail::aligned(a.t.out, 4) && detail::bytes_of<float>(a.out_cap, out_b) && dt::range_ok(a.t.out, out_b),
                "out capacity / alignment");
        // Full declared capacity overlap checks among written outputs and all read/companion buffers
        const void *wr[3] = {a.t.ffn_out, a.t.out, a.t.st_out};
        const size_t wn[3] = {ffo_b, out_b, stout_b};
        const void *rd[7] = {a.cert.W(), a.d.Hp, a.d.ids, a.t.w, a.t.st_in, a.t.cw, a.t.fi};
        const size_t rn[7] = {a.cert.geo().tensor_bytes, hp_b, ids_b, w_b, stin_b, cw_b, fi_b};
        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 3; ++j) require(!dt::overlap(wr[i], wn[i], wr[j], wn[j]), "tail outputs overlap");
            for (int j = 0; j < 7; ++j) require(!dt::overlap(wr[i], wn[i], rd[j], rn[j]), "tail output overlaps a read range");
            if (a.t.escale) require(!dt::overlap(wr[i], wn[i], a.t.escale, es_b), "tail output overlaps escale");
            if (a.st_tok) require(!dt::overlap(wr[i], wn[i], a.st_tok, sttok_b), "tail output overlaps st_tok");
        }
        return DownTailPlan(a);
    }
    static DownTailPlan make(const DownTailArgs &a) {
        return make(DownTailViewArgs{CertView::from(a.cert), a.d, a.t, a.hp_cap, a.ids_cap, a.escale_cap, a.w_cap,
                                     a.st_in_cap, a.st_out_cap, a.cw_cap, a.fi_cap, a.ffn_out_cap, a.out_cap,
                                     a.st_tok, a.st_tok_cap});
    }
    const DownTailViewArgs &args() const { return a_; }
    Arm arm() const { return a_.cert.arm(); }
    const Geo &geo() const { return a_.cert.geo(); }

  private:
    explicit DownTailPlan(const DownTailViewArgs &a) : a_(a) {}
    const DownTailViewArgs a_;
};
// 2..8-token XSmall3 (MMAX 8): MODE 0 gate|up (cols E, ncol 2 nff, nrb nff / 16), MODE 1 down (cols nff, ncol E, nrb E / 32)
template <class CertT>
struct Small3ArgsBase {
    CertT cert;
    int mode = 0, cols = 0, nff = 0, ncol = 0, nrb = 0, tiles = 0;
    detail::Tiles g;              // contract: tile_n[t] in 1..8, tile_s0[t] + s3p::width_of(8, tile_n[t]) <= p_rows (padded rows are read), tile_exp[t] < ne
    const uint16_t *P = nullptr; size_t pp = 0, p_cap = 0; int p_rows = 0; bool one = false;
    float *S = nullptr; size_t s_cap = 0; // S capacity in floats
};
using Small3Args = Small3ArgsBase<Cert>;
using Small3ViewArgs = Small3ArgsBase<CertView>;
static_assert(std::is_trivially_copyable_v<Small3ViewArgs>, "nvsp::Small3ViewArgs must be trivially copyable");

class Small3Plan {
  public:
    Small3Plan() = delete;
    Small3Plan(const Small3Plan &) = default;
    Small3Plan(Small3Plan &&) = default;
    Small3Plan &operator=(const Small3Plan &) = delete;
    Small3Plan &operator=(Small3Plan &&) = delete;
    static Small3Plan make(const Small3ViewArgs &a) {
        using detail::require;
        require(a.mode == 0 || a.mode == 1, "mode 0 gate|up or 1 down");
        require(a.cols > 0 && a.nff > 0 && a.ncol > 0 && a.nrb > 0, "positive Small3 dimensions required");
        if (a.mode == 0) {
            size_t ncol_exp = 0, nff_exp = 0;
            require(dt::mul_ok((size_t)a.nff, 2u, ncol_exp) && ncol_exp <= (size_t)INT_MAX, "2 * nff overflows int");
            require(dt::mul_ok((size_t)a.nrb, 16u, nff_exp) && nff_exp == (size_t)a.nff && (size_t)a.ncol == ncol_exp,
                    "gate|up: ncol 2 nff, nrb nff / 16");
            detail::cert_view_ok(a.cert, (int)ncol_exp, a.cols);
        } else {
            size_t ncol_exp = 0;
            require(dt::mul_ok((size_t)a.nrb, 32u, ncol_exp) && ncol_exp <= (size_t)INT_MAX && ncol_exp == (size_t)a.ncol && a.cols == a.nff,
                    "down: cols nff, nrb ncol / 32");
            detail::cert_view_ok(a.cert, a.ncol, a.cols);
        }
        require(s3p::shape_ok(a.cols, a.nrb, S3_SR, S3_PF), "XSmall3 shape (s3p::shape_ok)");
        require(a_ok(a.P, a.pp, a.cols), "P block-read alignment (nvd::a_ok)");
        detail::tiles_ok(a.g, a.tiles);
        require(a.p_rows >= 1 && (!a.one || a.p_rows >= S3_MMAX), "P rows (one: a tile's 8 rows at row 0)");
        size_t prow = 0, pneed = 0, pb = 0;
        require(dt::mul_ok((size_t)a.p_rows, (size_t)a.cols, prow) && a.pp >= prow, "P part stride smaller than its rows");
        require(dt::mul_ok(a.pp, 2, pneed) && pneed <= SIZE_MAX - prow && pneed + prow <= a.p_cap, "P capacity");
        require(detail::bytes_of<uint16_t>(a.p_cap, pb) && dt::range_ok(a.P, pb), "P range overflows");
        const int steps = a.cols / 16, nseg = (steps + SEG - 1) / SEG;
        size_t total_segs = 0, s2 = 0, sneed = 0, sb = 0;
        require(dt::mul_ok((size_t)a.tiles, (size_t)nseg, total_segs) && total_segs <= (size_t)std::numeric_limits<int>::max(),
                "tiles x nseg overflows int (s3p::s_base)");
        require(dt::mul_ok(total_segs, (size_t)S3_MMAX, s2) && dt::mul_ok(s2, (size_t)a.ncol, sneed) && sneed <= a.s_cap,
                "S capacity (tiles x nseg x 8 x ncol)");
        require(a.S && detail::aligned(a.S, 4) && detail::bytes_of<float>(a.s_cap, sb) && dt::range_ok(a.S, sb), "S missing / misaligned / range");
        require(!dt::overlap(a.S, sb, a.cert.W(), a.cert.geo().tensor_bytes) && !dt::overlap(a.S, sb, a.P, pb) && !detail::tiles_overlap(a.g, a.S, sb),
                "S overlaps a read range");
        size_t g1 = 0, g2 = 0;
        require((size_t)a.tiles <= (size_t)INT_MAX && dt::mul_ok((size_t)(a.nrb / S3_SR), (size_t)nseg, g1) &&
                    dt::mul_ok(g1, (size_t)(S3_SR * 16), g2) && g2 <= (size_t)INT_MAX,
                "grid overflows int");
        return Small3Plan(a);
    }
    static Small3Plan make(const Small3Args &a) {
        return make(Small3ViewArgs{CertView::from(a.cert), a.mode, a.cols, a.nff, a.ncol, a.nrb, a.tiles, a.g,
                                   a.P, a.pp, a.p_cap, a.p_rows, a.one, a.S, a.s_cap});
    }
    const Small3ViewArgs &args() const { return a_; }
    Arm arm() const { return a_.cert.arm(); }
    const Geo &geo() const { return a_.cert.geo(); }

  private:
    explicit Small3Plan(const Small3ViewArgs &a) : a_(a) {}
    const Small3ViewArgs a_;
};

// SYCL-free host metadata validators (nullptr = valid; otherwise diagnostic string)
inline const char *validate_gate_meta(const GatePlan &p, int32_t ntiles, const int32_t *tile_exp, const int32_t *tile_s0, const int32_t *tile_n) {
    const GateViewArgs &a = p.args();
    if (ntiles < 0 || ntiles > a.tiles) return "ntiles out of [0, tiles]";
    if (ntiles > 0 && (!tile_exp || !tile_s0 || !tile_n)) return "null tile metadata array";
    for (int32_t t = 0; t < ntiles; ++t) {
        if (tile_exp[t] < 0 || tile_exp[t] >= a.cert.geo().ne) return "tile_exp out of [0, ne)";
        if (tile_n[t] != 1) return "plain gate|up requires tile_n == 1";
        if (tile_s0[t] < 0 || tile_s0[t] >= a.hp_rows) return "tile_s0 out of [0, hp_rows)";
        if (!a.one && tile_s0[t] >= a.p_rows) return "tile_s0 out of [0, p_rows)";
    }
    return nullptr;
}
inline const char *validate_small3_meta(const Small3Plan &p, int32_t ntiles, const int32_t *tile_exp, const int32_t *tile_s0, const int32_t *tile_n) {
    const Small3ViewArgs &a = p.args();
    if (ntiles < 0 || ntiles > a.tiles) return "ntiles out of [0, tiles]";
    if (ntiles > 0 && (!tile_exp || !tile_s0 || !tile_n)) return "null tile metadata array";
    for (int32_t t = 0; t < ntiles; ++t) {
        if (tile_exp[t] < 0 || tile_exp[t] >= a.cert.geo().ne) return "tile_exp out of [0, ne)";
        if (tile_n[t] < 1 || tile_n[t] > S3_MMAX) return "tile_n out of [1, 8]";
        const int w_rows = s3p::width_of(S3_MMAX, tile_n[t]);
        const int s0 = a.one ? 0 : tile_s0[t];
        if (s0 < 0 || s0 > a.p_rows - w_rows) return "tile_s0 + padded tile width exceeds p_rows";
    }
    return nullptr;
}
inline const char *validate_down_ids(const DownTailPlan &p, const int32_t *ids) {
    if (!ids) return "null ids";
    const int ne = p.geo().ne;
    for (int k = 0; k < dt::NU; ++k)
        if (ids[k] < 0 || ids[k] >= ne) return "expert id out of [0, ne)";
    return nullptr;
}
} // namespace ink::nvsp

#ifndef INK_NVSP_HOST_ONLY
#ifdef INK_NVSP_ISA_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "bfsplit.hpp"

typedef int nvd_int8 __attribute__((ext_vector_type(8)));
typedef short s3p_short2 __attribute__((ext_vector_type(2)));
typedef short s3p_short4 __attribute__((ext_vector_type(4)));
typedef short s3p_short8 __attribute__((ext_vector_type(8)));
typedef float s3p_float2 __attribute__((ext_vector_type(2)));
typedef float s3p_float4 __attribute__((ext_vector_type(4)));
typedef float s3p_float8 __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL float intel_sub_group_bf16_bf16_matrix_mad_k16(short a, nvd_int8 b, float acc);
SYCL_EXTERNAL s3p_float2 intel_sub_group_bf16_bf16_matrix_mad_k16(s3p_short2 a, nvd_int8 b, s3p_float2 acc);
SYCL_EXTERNAL s3p_float4 intel_sub_group_bf16_bf16_matrix_mad_k16(s3p_short4 a, nvd_int8 b, s3p_float4 acc);
SYCL_EXTERNAL s3p_float8 intel_sub_group_bf16_bf16_matrix_mad_k16(s3p_short8 a, nvd_int8 b, s3p_float8 acc);
#endif
#else
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#endif

namespace ink::nvsp {
namespace sx = sycl::ext::oneapi::experimental;

// Device helper bridge: in normal builds, delegates directly to the production headers (xm / fz / nvd / s3p);
// in INK_NVSP_ISA_ONLY builds, supplies only the non-kernel inline helpers so the ISA probe registers ONLY the
// 16 ink::nvsp candidate / packer kernels (zero unrelated transitive kernels).
namespace dev {
#ifdef INK_NVSP_ISA_ONLY
namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;
struct Raw { uint64_t cw; uint32_t sc; };
struct ActOp { const float *escale; float beta, lb; };
inline float act(float g, float u, float s, bool sc, float beta, float lb) {
    if (sc) { g = g * s; u = u * s; }
    const float a = (sycl::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + sycl::exp(-g)));
    if (lb > 0.0f) u = sycl::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}
inline float mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return sycl::fma(a, b, acc);
#endif
}
inline float combine(const float *y, const float *escale, const int32_t *ids, const float *w, int nu, int n, int t, int c) {
    if (nu <= 8) {
        float yv[8], wv[8], ev[8];
        int iv[8];
        INK_NVSP_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int s = t * nu + (k < nu ? k : 0);
            yv[k] = y[(size_t)s * n + c];
            wv[k] = w[s];
            iv[k] = ids[s];
        }
        INK_NVSP_UNROLL
        for (int k = 0; k < 8; ++k) ev[k] = escale ? escale[iv[k]] : 1.0f;
        float acc = 0.0f;
        INK_NVSP_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (k >= nu) break;
            float v = yv[k];
            if (escale) v = v * ev[k];
            v = v * wv[k];
            acc = k == 0 ? v : acc + v;
        }
        return acc;
    }
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        int s = t * nu + k;
        float v = y[(size_t)s * n + c];
        if (escale) v = v * escale[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}
inline float conv_out(const float *win, const float *w, int c, const float *dt, float scale) {
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) s = mac(s, win[i], w[c * 4 + i]);
    if (dt)
        for (int lag = 0; lag < 4; ++lag) s = s + win[3 - lag] * dt[lag];
    return (win[3] + s) * scale;
}
inline void conv_save(float *st, int off, int c, const float *win) {
    for (int k = 0; k < 3; ++k) st[(size_t)(off + c) * 3 + k] = win[1 + k];
}
struct DevOps {
    static uint32_t bits(float f) { return sycl::bit_cast<uint32_t>(f); }
    static float f32(uint32_t u) { return sycl::bit_cast<float>(u); }
    static float h2f(uint16_t h) { return (float)sycl::bit_cast<sycl::half>(h); }
    static uint16_t f2bf(float f) {
#ifdef __SYCL_DEVICE_ONLY__
        return (uint16_t)__spirv_ConvertFToBF16INTEL(f);
#else
        return nvd::HostOps::f2bf(f);
#endif
    }
};
inline nvd_int8 b_operand_pp(const Raw &r) {
    uint32_t o[8];
    nvd::DecPP<DevOps>::words(r.cw, r.sc, o);
    nvd_int8 b;
    INK_NVSP_UNROLL
    for (int j = 0; j < 8; ++j) b[j] = (int)o[j];
    return b;
}
inline short load_a1(sycl::sub_group sg, const uint16_t *p, int ld) {
    (void)ld;
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(p);
    return (short)__spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated());
#else
    (void)sg;
    return (short)p[0];
#endif
}
inline float dpas1(short a, nvd_int8 b, float c) {
#ifdef __SYCL_DEVICE_ONLY__
    return ::intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}
template <int M> struct DT;
template <> struct DT<1> { using A = short; using C = float; };
template <> struct DT<2> { using A = s3p_short2; using C = s3p_float2; };
template <> struct DT<4> { using A = s3p_short4; using C = s3p_float4; };
template <> struct DT<8> { using A = s3p_short8; using C = s3p_float8; };
template <int M> inline typename DT<M>::C dpas_m(typename DT<M>::A a, nvd_int8 b, typename DT<M>::C c) {
#ifdef __SYCL_DEVICE_ONLY__
    return ::intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}
template <int M> inline float lane_el(typename DT<M>::C c, int m) {
    if constexpr (M == 1) { (void)m; return c; }
    else return c[m];
}
template <int M> inline typename DT<M>::A load_rows(sycl::sub_group sg, const uint16_t *p, int cols) {
    if constexpr (M == 1) return load_a1(sg, p, cols);
    else {
        typename DT<M>::A a{};
        INK_NVSP_UNROLL
        for (int r = 0; r < M; ++r) a[r] = load_a1(sg, p + (size_t)r * (size_t)cols, cols);
        return a;
    }
}
template <int M> inline typename DT<M>::A load_jm(sycl::sub_group sg, const uint16_t *p, int cols) {
    using JA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, M, 16, jm::layout::row_major>;
    JA x;
    jm::joint_matrix_load(sg, x,
                          sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                              reinterpret_cast<const bf *>(p)),
                          cols);
    if constexpr (M == 1) {
        short s = 0;
        jm::joint_matrix_apply(sg, x, [&](bf &y) { s = sycl::bit_cast<short>(y); });
        return s;
    } else {
        short t[M] = {};
        int e = 0;
        jm::joint_matrix_apply(sg, x, [&](bf &y) {
            if (e < M) t[e] = sycl::bit_cast<short>(y);
            ++e;
        });
        typename DT<M>::A a{};
        INK_NVSP_UNROLL
        for (int r = 0; r < M; ++r) a[r] = t[r];
        return a;
    }
}
struct DevSG {
    sycl::sub_group sg;
    int ln, cols, ncol;
    using Raw = dev::Raw;
    template <int M> using A = typename DT<M>::A;
    template <int M> using C = typename DT<M>::C;
    nvd_int8 bop(const Raw &r) const { return b_operand_pp(r); }
    template <int M> A<M> load_a(const uint16_t *p) const {
        if constexpr ((S3_ABR >> s3p::wbit(M)) & 1) return load_rows<M>(sg, p, cols);
        else return load_jm<M>(sg, p, cols);
    }
    template <int M> C<M> dpas(A<M> a, nvd_int8 b, C<M> c) const { return dpas_m<M>(a, b, c); }
    template <int M> static C<M> zero() { return C<M>{}; }
    template <int M> static C<M> add(C<M> u, C<M> v) { return u + v; }
    template <int M> void store(float *so, C<M> c) const {
        INK_NVSP_UNROLL
        for (int m = 0; m < M; ++m) so[s3p::s_off(m, ncol, ln)] = lane_el<M>(c, m);
    }
};
#else
using Raw = xm::Raw;
using ActOp = xm::ActOp;
using DevOps = nvd::DevOps;
using DevSG = s3p::DevSG<S3_ABR>;
inline float act(float g, float u, float s, bool sc, float beta, float lb) { return xm::act(g, u, s, sc, beta, lb); }
inline float combine(const float *y, const float *escale, const int32_t *ids, const float *w, int nu, int n, int t, int c) {
    return fz::combine(y, escale, ids, w, nu, n, t, c);
}
inline float conv_out(const float *win, const float *w, int c, const float *dt, float scale) { return fz::conv_out(win, w, c, dt, scale); }
inline void conv_save(float *st, int off, int c, const float *win) { fz::conv_save(st, off, c, win); }
inline nvd_int8 b_operand_pp(const Raw &r) { return nvd::b_operand<nvd::DecPP<nvd::DevOps>>(r); }
inline short load_a1(sycl::sub_group sg, const uint16_t *p, int ld) { return nvd::load_a<1>(sg, p, ld); }
inline float dpas1(short a, nvd_int8 b, float c) { return nvd::dpas1(a, b, c); }
#endif
} // namespace dev

// lightweight tile-metadata view for SEP kernels (only the 4 read-only arrays used)
struct DevGroups {
    const int32_t *ntiles, *tile_exp, *tile_s0, *tile_n;
    static DevGroups of(const detail::Tiles &t) { return DevGroups{t.ntiles, t.tile_exp, t.tile_s0, t.tile_n}; }
};

// the kernels' view of a layout (expert-relative offsets)
struct LayoutDev {
    size_t estride = 0, code_bytes = 0, desc_off = 0, pay_off = 0, pay_cap = 0;
    int steps = 0, ngroups = 0, ne = 0;
    static LayoutDev of(const Geo &g) { return LayoutDev{g.estride, g.code_bytes, g.desc_off, g.pay_off, g.pay_cap, g.steps, g.ngroups, g.ne}; }
};
inline int clamp_expert(int32_t e, int ne) { return e < 0 ? 0 : e >= ne ? ne - 1 : (int)e; } // fail-closed expert index
inline dev::Raw to_raw(const LRaw &l) { return dev::Raw{l.cw, l.sc}; }

// one lane of a one-token XFull sub-group (the policy of xfull_sched / xfull_pack on the card)
template <bool ALLOW_NS4 = true>
struct DevX1T {
    sycl::sub_group sg;
    int ln;
    using Raw = dev::Raw;
    using Code = uint64_t;
    using DL = uint32_t;
    using C = float;
#ifndef INK_NVSP_ISA_ONLY
    template <int PF> void inc_fetch(const uint8_t *wb, int k, Raw *r) const { xm::fetchn<PF>(wb, k, ln, r); }
#endif
    template <int PF> void raw8_fetch(const uint8_t *cb, const uint8_t *sb, int k, Raw *r) const {
        static_assert(PF == TP, "nvsp::DevX1: whole passes");
        LRaw l[TP];
        raw8_fetch4(cb, sb, k, ln, l);
        INK_NVSP_UNROLL
        for (int i = 0; i < TP; ++i) r[i] = to_raw(l[i]);
    }
    // nvd::XFullD::prefetch: one 64-byte L1 prefetch per lane of the pass at kp (incumbent: its 9 lines)
    void prefetch_inc(const uint8_t *wb, int kp) const {
        constexpr int PL = TP * TB / 64;
        const uint8_t *p = wb + (size_t)(kp & ~(TP - 1)) * TB + (size_t)sycl::min(ln, PL - 1) * 64;
        sx::prefetch((void *)p, 64, sx::properties{sx::prefetch_hint_L1});
    }
    // SEP: lanes 0..7 the code pass's 8 lines; lanes 8..15 the RAW8 scale line (sb) or the last code line again (PACK)
    void prefetch_sep(const uint8_t *cb, const uint8_t *sb, int kp) const {
        const uint8_t *cp = cb + (size_t)(kp & ~(TP - 1)) * CSB;
        const uint8_t *p = ln < 8 ? cp + (size_t)ln * 64 : (sb ? sb + (size_t)(kp & ~(TP - 1)) * SSB : cp + 7 * 64);
        sx::prefetch((void *)p, 64, sx::properties{sx::prefetch_hint_L1});
    }
    template <int PF> void codes(const uint8_t *cb, int k, Code *c) const {
        INK_NVSP_UNROLL
        for (int i = 0; i < PF; ++i) c[i] = code_fetch1(cb, k + i, ln);
    }
    DL desc_lanes(const uint8_t *dp, int ng) const { return ln < ng ? ldg<uint32_t>(dp + 4 * ln) : 0u; }
    uint32_t bcast(DL dl, int g) const { return sycl::select_from_group(sg, dl, g); }
    RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int ns) const { return load_row<ALLOW_NS4>(pay, cap, d, ns, ln); }
    template <int MUT = 0> static Words4 expand(const RowWords &g, uint32_t d, int ns) { return expand_row<MUT, ALLOW_NS4>(g, d, ns); }
    static Raw raw(Code c, const Words4 &x, int i) { return Raw{c, (x.w[0] >> (8 * i)) & 0xFFu}; }
    static void rotate(Words4 &x) {
        x.w[0] = x.w[1];
        x.w[1] = x.w[2];
        x.w[2] = x.w[3];
    }
    nvd_int8 bop(const Raw &r) const { return dev::b_operand_pp(r); }
    short load_a(const uint16_t *p) const { return dev::load_a1(sg, p, 0); }
    static float dpas(short a, nvd_int8 b, float c) { return dev::dpas1(a, b, c); }
    static float zero() { return 0.0f; }
    static float add(float u, float v) { return u + v; }
};
using DevX1 = DevX1T<true>;
// the body of one (expert, block) sub-group for a SEP arm: tot (lane ln = row ln of the block)
template <Arm A, bool ALLOW_NS4 = true>
inline float plain_body(const DevX1T<ALLOW_NS4> &o, const uint8_t *We, const LayoutDev &L, int blk, const uint16_t *pa, size_t pp) {
    static_assert(A == Arm::SEP_RAW8 || A == Arm::SEP_PACK, "nvsp::plain_body: SEP arms");
    const uint8_t *cb = We + (size_t)blk * L.steps * CSB;
    if constexpr (A == Arm::SEP_RAW8)
        return xfull_sched(o, SrcRaw8{cb, We + L.code_bytes + (size_t)blk * L.steps * SSB}, L.steps, pa, pp);
    else
        return xfull_pack(o, cb, We + L.desc_off + (size_t)blk * L.ngroups * 4u, We + L.pay_off, L.pay_cap, L.steps, L.ngroups, pa, pp);
}

// = nvd::XFullD<0, 1, BI, 1> (one-token gate|up) with the SEP arm's weights
template <Arm A> struct XGateS {
    static constexpr int GRF = 128, MMAX = 1;
    const uint8_t *W; LayoutDev L; int cols, nff, p_rows, hp_rows;
    DevGroups g; const uint16_t *P; size_t pp; bool one;
    dev::ActOp op; uint16_t *Hp; size_t hpp;
    sycl::local_accessor<float, 1> st;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t], s0 = g.tile_s0[t];
        // Fail-closed metadata guard (uniform across work-group): MMAX=1 requires cnt == 1 and s0 in bounds
        if (cnt != 1 || s0 < 0 || s0 >= hp_rows || (!one && s0 >= p_rows)) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int gi = (int)it.get_group(1);
        const int blk = sgi * (nff / 16) + gi;
        const int e = clamp_expert(g.tile_exp[t], L.ne);
        const uint8_t *We = W + (size_t)e * L.estride;
        const size_t row0 = one ? 0 : (size_t)s0;
        const DevX1T<false> o{sg, ln};
        st[(size_t)sgi * MMAX * 16 + ln] = plain_body<A, false>(o, We, L, blk, P + row0 * cols, pp);
        const float *sp = &st[0];
        sycl::group_barrier(it.get_group());
        const int lid = (int)it.get_local_linear_id();
        const bool sc = op.escale != nullptr;
        const float es = sc ? op.escale[e] : 1.0f;
        // MMAX == 1, cnt == 1: lanes 0..15 read sp[0..15] (gate) and sp[16..31] (up); never reads st[32]
        if (lid < 16)
            split3_store(dev::act(sp[lid], sp[16 + lid], es, sc, op.beta, op.lb), Hp + (size_t)s0 * nff + gi * 16 + lid, hpp);
    }
};
// = nvd::DownTailD<1, BI, 1> (one-token down + FFN tail) with the SEP arm's weights
template <Arm A> struct DownTailS {
    static constexpr int GRF = dt::GRF;
    const uint8_t *W; LayoutDev L; int nff;
    const int32_t *ids; const uint16_t *Hp; size_t hpp;
    dt::TailJob t;
    sycl::local_accessor<float, 1> st;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int nwg = (int)it.get_group_range(0), g = (int)it.get_group(0);
        const int b = dt::strip_of(g, sgi, nwg, 1, 0), k = dt::slot_of(sgi);
        const int e = clamp_expert(ids[k], L.ne);
        const DevX1T<false> o{sg, ln};
        st[(size_t)sgi * 16 + ln] = plain_body<A, false>(o, W + (size_t)e * L.estride, L, b, Hp + (size_t)k * nff, hpp);
        const float *sp = &st[0];
        const int c = b * 16 + ln;
        float win[4] = {0.0f, 0.0f, 0.0f, 0.0f}, fi = 0.0f;
        if (k == 0) {
            INK_NVSP_UNROLL
            for (int i = 0; i < 3; ++i) win[i] = t.st_in[dt::st_index(t.off, c, i)];
            fi = t.fi[c];
        }
        it.barrier(sycl::access::fence_space::local_space); // as nvd::DownTailD (Audit #53: SLM-only work-group barrier)
        if (k != 0) return;
        // Clamp all 8 expert IDs to [0, ne) BEFORE combine indexes t.escale[id]
        int32_t cids[dt::NU];
        INK_NVSP_UNROLL
        for (int j = 0; j < dt::NU; ++j) cids[j] = clamp_expert(ids[j], L.ne);
        win[3] = dev::combine(sp + dt::slm_tail_base(dt::strip_in_wg(sgi)), t.escale, cids, t.w, dt::NU, dt::STRIP, 0, ln);
        const float ov = dev::conv_out(win, t.cw, c, nullptr, t.scale);
        t.ffn_out[c] = ov;
        t.out[c] = fi + ov;
        dev::conv_save(t.st_out, t.off, c, win);
    }
};

// DSpark lane policies over dev::DevSG (A loads, B operand, DPAS, fold and stores unchanged)
struct DevSGRaw8 : dev::DevSG {
    const uint8_t *ce, *se; // the expert's code / scale stream bases: a code block base w maps to scale block se + (w - ce) / 8
    template <int PF> void fetch(const uint8_t *w, int k, dev::Raw *r) const {
        const uint8_t *sb = se + ((size_t)(w - ce) >> 3);
        INK_NVSP_UNROLL
        for (int i = 0; i < PF; ++i) r[i] = to_raw(raw8_fetch1(w, sb, k + i, ln));
    }
};
struct DevSGPack : dev::DevSG {
    using Code = uint64_t;
    Code code1(const uint8_t *cb, int k) const { return code_fetch1(cb, k, ln); }
    RowWords group(const uint8_t *pay, size_t cap, uint32_t d, int ns) const { return load_row(pay, cap, d, ns, ln); }
    static Words4 expand(const RowWords &g, uint32_t d, int ns) { return expand_row(g, d, ns); }
    static uint32_t head(const Words4 &x) { return x.w[0]; }
    static uint32_t next(uint32_t q) { return q >> 8; }
    static dev::Raw rawq(Code c, uint32_t q) { return dev::Raw{c, q & 0xFFu}; }
    static void rotate(Words4 &x) {
        x.w[0] = x.w[1];
        x.w[1] = x.w[2];
        x.w[2] = x.w[3];
    }
};
// = s3p::XSmall3P<8, MODE, 4, 1, 0x3> (FUSE 0, HIN false) with the SEP arm's weights
template <int MODE, Arm A, int IU = IU_DEF> struct XSmall3S {
    static_assert(MODE == 0 || MODE == 1, "nvsp::XSmall3S: MODE 0 gate|up, 1 down");
    static_assert(A == Arm::SEP_RAW8 || A == Arm::SEP_PACK, "nvsp::XSmall3S: SEP arms");
    static constexpr int GRF = 128, MMAX = S3_MMAX, SR = S3_SR;
    const uint8_t *W; LayoutDev L; int cols, nff, ncol, p_rows;
    DevGroups g; const uint16_t *P; size_t pp; bool one; float *S;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    template <int M> void seg(sycl::sub_group sg, int ln, const uint8_t *We, int blk0, int blk1, const s3p::Place &q, const uint16_t *pa,
                              float *so, float *so1) const {
        const uint8_t *c0 = We + (size_t)blk0 * L.steps * CSB, *c1 = We + (size_t)blk1 * L.steps * CSB;
        if constexpr (A == Arm::SEP_RAW8) {
            const DevSGRaw8 o{{sg, ln, cols, ncol}, We, We + L.code_bytes};
            s3p::seg_body<M, S3_PF>(o, c0, c1, q.k0, q.ns, pa, pp, cols, so, so1);
        } else {
            const DevSGPack o{{sg, ln, cols, ncol}};
            const uint32_t d0 = ldg<uint32_t>(We + L.desc_off + ((size_t)blk0 * L.ngroups + q.seg) * 4u);
            const uint32_t d1 = ldg<uint32_t>(We + L.desc_off + ((size_t)blk1 * L.ngroups + q.seg) * 4u);
            s3_pack<M, IU>(o, c0, c1, d0, d1, We + L.pay_off, L.pay_cap, q.k0, q.ns, pa, pp, cols, so, so1);
        }
    }
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        const int nt = g.ntiles[0];
        if (nt <= 0 || t >= nt) return;
        const int cnt = g.tile_n[t];
        if (cnt <= 0 || cnt > MMAX) return;
        const int w_rows = s3p::width_of(MMAX, cnt);
        const int s0 = one ? 0 : g.tile_s0[t];
        // Fail-closed metadata guard: padded tile rows [s0, s0 + w_rows) must lie inside validated p_rows
        if (s0 < 0 || s0 > p_rows - w_rows) return;
        const auto sg = it.get_sub_group();
        const int sgi = (int)sg.get_group_linear_id(), ln = (int)sg.get_local_linear_id();
        const int gi = (int)it.get_group(1);
        const s3p::Place q = s3p::place(cols, gi, sgi, SR);
        const uint8_t *We = W + (size_t)clamp_expert(g.tile_exp[t], L.ne) * L.estride;
        const int blk0 = s3p::blkof<MODE>(nff, q.rbk, 0), blk1 = s3p::blkof<MODE>(nff, q.rbk, 1);
        float *sb = S + s3p::s_base(t, q.nseg, q.seg, MMAX, ncol), *so = sb + s3p::colof<MODE>(nff, q.rbk, 0), *so1 = sb + s3p::colof<MODE>(nff, q.rbk, 1);
        const uint16_t *pa = P + (size_t)s0 * (size_t)cols + (size_t)q.k0 * 16;
        if (cnt <= 1) seg<1>(sg, ln, We, blk0, blk1, q, pa, so, so1);
        else if (cnt <= 2) seg<2>(sg, ln, We, blk0, blk1, q, pa, so, so1);
        else if (cnt <= 4) seg<4>(sg, ln, We, blk0, blk1, q, pa, so, so1);
        else seg<8>(sg, ln, We, blk0, blk1, q, pa, so, so1);
    }
};

// ---- launchers (one arm each; the generic ones only instantiate what they are called with) ----
#ifndef INK_NVSP_ISA_ONLY
inline MoeGroups groups_of(const detail::Tiles &t) {
    MoeGroups g{};
    g.ntiles = const_cast<int32_t *>(t.ntiles);
    g.tile_exp = const_cast<int32_t *>(t.tile_exp);
    g.tile_s0 = const_cast<int32_t *>(t.tile_s0);
    g.tile_n = const_cast<int32_t *>(t.tile_n);
    return g;
}
#endif
template <Arm A> inline sycl::event launch_gate_up(sycl::queue &q, const GatePlan &p) {
    static_assert(arm_ok(A), "nvsp::launch_gate_up: arm");
#ifdef INK_NVSP_ISA_ONLY
    static_assert(A != Arm::INCUMBENT, "nvsp::launch_gate_up: INK_NVSP_ISA_ONLY compiles SEP arms only");
#endif
    if (p.arm() != A) throw std::invalid_argument("ink::nvsp::launch_gate_up: plan arm mismatch");
    const GateViewArgs &a = p.args();
    const dev::ActOp op{a.escale, a.beta, a.lb};
    if constexpr (A == Arm::INCUMBENT) {
#ifndef INK_NVSP_ISA_ONLY
        return nvd::gate_up<1, nvd::BI, 1>(q, a.cert.W(), a.cert.geo().estride, a.cols, a.nff, groups_of(a.g), a.tiles, a.P, a.pp, a.one, op, a.Hp, a.hpp);
#else
        return sycl::event{};
#endif
    } else {
        constexpr int sgw = 2;
        const int ngr = a.nff / 16;
        const LayoutDev L = LayoutDev::of(a.cert.geo());
        const DevGroups g = DevGroups::of(a.g);
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> st((size_t)sgw * 16, h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.tiles, (size_t)ngr * sgw * 16), sycl::range<2>(1, (size_t)sgw * 16)),
                           XGateS<A>{a.cert.W(), L, a.cols, a.nff, a.p_rows, a.hp_rows, g, a.P, a.pp, a.one, op, a.Hp, a.hpp, st});
        });
    }
}
#ifndef INK_NVSP_ISA_ONLY
template <class = void> inline sycl::event launch_gate_up_any(sycl::queue &q, const GatePlan &p) {
    switch (p.arm()) {
    case Arm::INCUMBENT: return launch_gate_up<Arm::INCUMBENT>(q, p);
    case Arm::SEP_RAW8: return launch_gate_up<Arm::SEP_RAW8>(q, p);
    case Arm::SEP_PACK: return launch_gate_up<Arm::SEP_PACK>(q, p);
    }
    throw std::invalid_argument("ink::nvsp::launch_gate_up_any: arm");
}
#endif
template <Arm A> inline sycl::event launch_down_tail(sycl::queue &q, const DownTailPlan &p) {
    static_assert(arm_ok(A), "nvsp::launch_down_tail: arm");
#ifdef INK_NVSP_ISA_ONLY
    static_assert(A != Arm::INCUMBENT, "nvsp::launch_down_tail: INK_NVSP_ISA_ONLY compiles SEP arms only");
#endif
    if (p.arm() != A) throw std::invalid_argument("ink::nvsp::launch_down_tail: plan arm mismatch");
    const DownTailViewArgs &a = p.args();
    if constexpr (A == Arm::INCUMBENT) {
#ifndef INK_NVSP_ISA_ONLY
        return nvd::down_tail<1, nvd::BI, 1>(q, a.d, a.t);
#else
        return sycl::event{};
#endif
    } else {
        const size_t nwg = (size_t)dt::groups(a.d.E, 1), wi = (size_t)dt::wg_items(1);
        const LayoutDev L = LayoutDev::of(a.cert.geo());
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> st((size_t)dt::slm_floats(1), h);
            h.parallel_for(sycl::nd_range<1>(nwg * wi, wi), DownTailS<A>{a.cert.W(), L, a.d.nff, a.d.ids, a.d.Hp, a.d.hpp, a.t, st});
        });
    }
}
#ifndef INK_NVSP_ISA_ONLY
template <class = void> inline sycl::event launch_down_tail_any(sycl::queue &q, const DownTailPlan &p) {
    switch (p.arm()) {
    case Arm::INCUMBENT: return launch_down_tail<Arm::INCUMBENT>(q, p);
    case Arm::SEP_RAW8: return launch_down_tail<Arm::SEP_RAW8>(q, p);
    case Arm::SEP_PACK: return launch_down_tail<Arm::SEP_PACK>(q, p);
    }
    throw std::invalid_argument("ink::nvsp::launch_down_tail_any: arm");
}
#endif
template <Arm A, int MODE, int IU = IU_DEF> inline sycl::event launch_small3(sycl::queue &q, const Small3Plan &p) {
    static_assert(arm_ok(A) && (MODE == 0 || MODE == 1), "nvsp::launch_small3: arm / mode");
#ifdef INK_NVSP_ISA_ONLY
    static_assert(A != Arm::INCUMBENT, "nvsp::launch_small3: INK_NVSP_ISA_ONLY compiles SEP arms only");
#endif
    if (p.arm() != A || p.args().mode != MODE) throw std::invalid_argument("ink::nvsp::launch_small3: plan arm / mode mismatch");
    const Small3ViewArgs &a = p.args();
    if constexpr (A == Arm::INCUMBENT) {
#ifndef INK_NVSP_ISA_ONLY
        return s3p::small3p<S3_MMAX, MODE, S3_SR, S3_PF, S3_ABR>(q, a.cert.W(), a.cert.geo().estride, a.cols, a.nff, a.ncol, a.nrb, groups_of(a.g), a.tiles, a.P,
                                                                 a.pp, a.one, a.S);
#else
        return sycl::event{};
#endif
    } else {
        const int steps = a.cols / 16, nseg = (steps + SEG - 1) / SEG;
        const LayoutDev L = LayoutDev::of(a.cert.geo());
        const DevGroups g = DevGroups::of(a.g);
        return q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)a.tiles, (size_t)(a.nrb / S3_SR) * nseg * S3_SR * 16), sycl::range<2>(1, S3_SR * 16)),
                           XSmall3S<MODE, A, IU>{a.cert.W(), L, a.cols, a.nff, a.ncol, a.p_rows, g, a.P, a.pp, a.one, a.S});
        });
    }
}
#ifndef INK_NVSP_ISA_ONLY
template <class = void> inline sycl::event launch_small3_any(sycl::queue &q, const Small3Plan &p) {
    const int m = p.args().mode;
    switch (p.arm()) {
    case Arm::INCUMBENT: return m ? launch_small3<Arm::INCUMBENT, 1>(q, p) : launch_small3<Arm::INCUMBENT, 0>(q, p);
    case Arm::SEP_RAW8: return m ? launch_small3<Arm::SEP_RAW8, 1>(q, p) : launch_small3<Arm::SEP_RAW8, 0>(q, p);
    case Arm::SEP_PACK: return m ? launch_small3<Arm::SEP_PACK, 1>(q, p) : launch_small3<Arm::SEP_PACK, 0>(q, p);
    }
    throw std::invalid_argument("ink::nvsp::launch_small3_any: arm");
}
#endif

// ---- the card's packer / certifier (the same lane functions per work-item; one expert at a time, in place) ----
namespace pk {
constexpr int WG = 256;
inline size_t round_wg(size_t n) { return (n + WG - 1) / WG * WG; }
using CtrRef = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;
#define INK_NVSP_KPROPS                                                                                                      \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                                                    \
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};                \
    }
// census of every expert: stat[(e nblk + b) ngroups + g] = base | w << 8
struct CensusK {
    const uint8_t *W; size_t estride; int nblk, steps, ng; size_t n; uint32_t *stat;
    INK_NVSP_KPROPS
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const int gi = (int)(i % (size_t)ng), b = (int)((i / (size_t)ng) % (size_t)nblk);
        const size_t e = i / ((size_t)ng * (size_t)nblk);
        const uint8_t *wb = W + e * estride + (size_t)b * steps * TB;
        const int k0 = gi * SEG, ns = imin(SEG, steps - k0);
        uint32_t mn = 255, mx = 0;
        for (int r = 0; r < 16; ++r)
            for (int k = k0; k < k0 + ns; ++k) {
                const uint32_t sc = inc_fetch1(wb, k, r).sc;
                mn = sycl::min(mn, sc);
                mx = sycl::max(mx, sc);
            }
        stat[i] = mn | (width_for_ns(mx - mn, ns) << 8);
    }
};
// SEP code stream (+ RAW8 scale stream) of one expert from its tile copy T into E
struct SepK {
    const uint8_t *T; uint8_t *E; LayoutDev L; int nblk; bool raw8; size_t n;
    INK_NVSP_KPROPS
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const int r = (int)(i % 16), k = (int)((i / 16) % (size_t)L.steps), b = (int)(i / (16 * (size_t)L.steps));
        const LRaw v = inc_fetch1(T + (size_t)b * L.steps * TB, k, r);
        *reinterpret_cast<uint64_t *>(E + ((size_t)b * L.steps + k) * CSB + 8 * r) = v.cw;
        if (raw8) {
            const int s = k & (TP - 1);
            E[L.code_bytes + ((size_t)b * L.steps + (k - s)) * SSB + 4 * r + s] = (uint8_t)v.sc;
        }
    }
};
// SEP_PACK descriptors and payload of one expert: work-item (b, g, row) writes its row's words; row 0 also the descriptor
struct PackK {
    const uint8_t *T; uint8_t *E; LayoutDev L; int nblk; const uint32_t *desc; size_t n;
    INK_NVSP_KPROPS
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const int r = (int)(i % 16), gi = (int)((i / 16) % (size_t)L.ngroups), b = (int)(i / (16 * (size_t)L.ngroups));
        const size_t di = (size_t)b * L.ngroups + gi;
        const uint32_t d = desc[di];
        if (r == 0) *reinterpret_cast<uint32_t *>(E + L.desc_off + 4 * di) = d;
        const int k0 = gi * SEG, ns = imin(SEG, L.steps - k0);
        const size_t off = (size_t)desc_off16(d) * 16u;
        if (!width_ok_ns(desc_w(d), ns) || off + group_bytes(desc_w(d), ns) > L.pay_cap) return; // the certifier then fails
        uint8_t res[SEG];
        INK_NVSP_UNROLL
        for (int k = 0; k < SEG; ++k) res[k] = k < ns ? (uint8_t)(inc_fetch1(T + (size_t)b * L.steps * TB, k0 + k, r).sc - desc_base(d)) : (uint8_t)0;
        write_row(E + L.pay_off + off, d, ns, r, res);
    }
};
// certify one expert E (arm) against its tile copy T: every operand and its DecPP B words; SEP_PACK descriptors against
// the canonical table. ctr[0] operand / word mismatches, ctr[1] descriptor faults
struct CertK {
    const uint8_t *T, *E; LayoutDev L; int nblk; int arm; const uint32_t *desc; size_t n; uint32_t *ctr;
    INK_NVSP_KPROPS
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const int r = (int)(i % 16), k = (int)((i / 16) % (size_t)L.steps), b = (int)(i / (16 * (size_t)L.steps));
        const LRaw t = inc_fetch1(T + (size_t)b * L.steps * TB, k, r);
        const uint8_t *cb = E + (size_t)b * L.steps * CSB;
        LRaw v;
        if (arm == (int)Arm::SEP_RAW8) v = raw8_fetch1(cb, E + L.code_bytes + (size_t)b * L.steps * SSB, k, r);
        else {
            const int gi = k / SEG, ns = imin(SEG, L.steps - gi * SEG);
            const size_t di = (size_t)b * L.ngroups + gi;
            const uint32_t d = ldg<uint32_t>(E + L.desc_off + 4 * di);
            if (r == 0 && (k % SEG) == 0 && (d != desc[di] || !width_ok_ns(desc_w(d), ns))) CtrRef(ctr[1]).fetch_add(1u);
            v = LRaw{code_fetch1(cb, k, r), pass_byte(expand_row(load_row(E + L.pay_off, L.pay_cap, d, ns, r), d, ns), k - gi * SEG)};
        }
        uint32_t wa[8], wb[8];
        nvd::DecPP<dev::DevOps>::words(v.cw, v.sc, wa);
        nvd::DecPP<dev::DevOps>::words(t.cw, t.sc, wb);
        bool bad = v.cw != t.cw || v.sc != t.sc;
        INK_NVSP_UNROLL
        for (int j = 0; j < 8; ++j) bad = bad || wa[j] != wb[j];
        if (bad) CtrRef(ctr[0]).fetch_add(1u);
    }
};
// nonzero bytes of [p, p + n) -> ctr[1]
struct ZeroCheckK {
    const uint8_t *p; size_t n; uint32_t *ctr;
    INK_NVSP_KPROPS
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n && p[i] != 0) CtrRef(ctr[1]).fetch_add(1u);
    }
};
// an arm's expert E back to the tile layout in T (fallback)
struct UnpackK {
    const uint8_t *E; uint8_t *T; LayoutDev L; int nblk; int arm; size_t n;
    INK_NVSP_KPROPS
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const int r = (int)(i % 16), k = (int)((i / 16) % (size_t)L.steps), b = (int)(i / (16 * (size_t)L.steps));
        const uint8_t *cb = E + (size_t)b * L.steps * CSB;
        LRaw v;
        if (arm == (int)Arm::SEP_RAW8) v = raw8_fetch1(cb, E + L.code_bytes + (size_t)b * L.steps * SSB, k, r);
        else {
            const int gi = k / SEG, ns = imin(SEG, L.steps - gi * SEG);
            const uint32_t d = ldg<uint32_t>(E + L.desc_off + 4 * ((size_t)b * L.ngroups + gi));
            v = LRaw{code_fetch1(cb, k, r), pass_byte(expand_row(load_row(E + L.pay_off, L.pay_cap, d, ns, r), d, ns), k - gi * SEG)};
        }
        const int s = k & (TP - 1);
        uint8_t *pb = T + ((size_t)b * L.steps + (k - s)) * TB;
        *reinterpret_cast<uint64_t *>(pb + 128 * s + 8 * r) = v.cw;
        pb[512 + 4 * r + s] = (uint8_t)v.sc;
    }
};
#undef INK_NVSP_KPROPS
template <class K> inline void run(sycl::queue &q, size_t n, const K &k) {
    if (n == 0) return;
    q.parallel_for(sycl::nd_range<1>(round_wg(n), WG), k);
}
} // namespace pk

// Pack one tensor on the card, in place (q must be an in-order queue: every copy / kernel below depends on the previous).
// W: ne x estride bytes in the incumbent tile layout (64-byte aligned). tmp: tmp_bytes >= estride bytes (64-byte aligned,
// disjoint from W); scratch: scratch_words >= ne * nblk * ngroups + 2 words (disjoint from both, overflow-checked).
// Returns the certificate. SEP_PACK: the census of every expert and the size certificate first (the tensor is not
// touched when it fails); then per expert: backup to tmp (verified before mutation), write the arm's layout from tmp,
// certify it against tmp (every operand, every B word, canonical descriptors, zero pad and slack). On ANY failure or
// submission/copy exception during the in-place mutation phase, the current expert is restored from tmp and every earlier
// expert unpacked back (exact: each was certified), restoring the original incumbent tile layout before returning/rethrowing.
namespace detail {
template <class Q>
inline Cert pack_tensor_impl(Q &q, uint8_t *W, const Geo &g, Arm arm, uint8_t *tmp, size_t tmp_bytes, uint32_t *scratch, size_t scratch_words) {
    Cert c;
    c.arm = arm;
    c.W = W;
    c.geo = g;
    Geo chk;
    size_t nd = 0, n_desc = 0, scratch_bytes = 0;
    const bool geo_ok = Geo::make(g.rows, g.cols, g.ne, g.estride, chk) == nullptr && chk.same(g) &&
                        g.pay_off >= g.desc_off + g.desc_bytes && g.desc_bytes <= g.scale_bytes;
    const bool size_ok = geo_ok && dt::mul_ok((size_t)g.nblk, (size_t)g.ngroups, nd) &&
                         dt::mul_ok((size_t)g.ne, nd, n_desc) && n_desc <= SIZE_MAX - 2u &&
                         detail::bytes_of<uint32_t>(scratch_words, scratch_bytes) &&
                         tmp_bytes >= g.estride && scratch_words >= n_desc + 2u;
    if (!arm_ok(arm) || !q.is_in_order() || !size_ok || !W || !tmp || !scratch ||
        !detail::aligned(W, 64) || !detail::aligned(tmp, 64) || !detail::aligned(scratch, 4) ||
        !dt::range_ok(W, g.tensor_bytes) || !dt::range_ok(tmp, tmp_bytes) || !dt::range_ok(scratch, scratch_bytes) ||
        dt::overlap(W, g.tensor_bytes, tmp, tmp_bytes) || dt::overlap(W, g.tensor_bytes, scratch, scratch_bytes) ||
        dt::overlap(tmp, tmp_bytes, scratch, scratch_bytes)) {
        c.why = "pack_tensor: in-order queue, geometry, alignment, capacity, range or overlap";
        return c;
    }
    if (arm == Arm::INCUMBENT) return cert_incumbent(g, W);
    // Drain any prior queue errors before reading or modifying W
    q.wait_and_throw();
    const LayoutDev L = LayoutDev::of(g);
    std::vector<uint32_t> hdesc;
    uint32_t *ddesc = scratch, *ctr = scratch + n_desc;
    if (arm == Arm::SEP_PACK) {
        pk::run(q, n_desc, pk::CensusK{W, g.estride, g.nblk, g.steps, g.ngroups, n_desc, scratch});
        std::vector<uint32_t> stat(n_desc);
        q.memcpy(stat.data(), scratch, n_desc * sizeof(uint32_t));
        q.wait_and_throw(); // drain and check queue exceptions BEFORE consuming stat
        hdesc.assign(n_desc, 0u);
        c.expert_payload.assign((size_t)g.ne, 0u);
        for (int e = 0; e < g.ne; ++e) {
            size_t total = 0;
            if (!plan_descs(g, stat.data() + (size_t)e * nd, hdesc.data() + (size_t)e * nd, total)) {
                c.why = "size certificate: expert " + std::to_string(e) + " payload " + std::to_string(total) + " > area " + std::to_string(g.pay_cap);
                return c; // W untouched
            }
            ExpertStats st;
            stats_of(g, hdesc.data() + (size_t)e * nd, st);
            c.expert_payload[(size_t)e] = (uint32_t)total;
            c.payload_bytes += total;
            for (int i = 0; i < NW; ++i) { c.groups[i] += st.groups[i]; c.group_bytes_raw[i] += st.group_bytes_raw[i]; }
        }
        q.memcpy(ddesc, hdesc.data(), n_desc * sizeof(uint32_t));
        q.wait_and_throw();
    }
    const size_t nl = (size_t)g.nblk * (size_t)g.steps * 16u, nrow = nd * 16u;
    int packed = 0;                   // experts [0, packed) are certified in arm layout
    bool cur_backed_up_dirty = false; // expert `packed` was mutated in place; original bytes remain intact in tmp
    bool in_rollback = false;
    auto rollback = [&]() {
        if (in_rollback) return;
        in_rollback = true;
        try {
            if (cur_backed_up_dirty) {
                uint8_t *Ec = W + (size_t)packed * g.estride;
                q.memcpy(Ec, tmp, g.estride);
                q.wait_and_throw();
                cur_backed_up_dirty = false; // cleared BEFORE tmp is reused by UnpackK
            }
            while (packed > 0) {
                uint8_t *Ep = W + (size_t)(packed - 1) * g.estride;
                pk::run(q, nl, pk::UnpackK{Ep, tmp, L, g.nblk, (int)arm, nl});
                q.memcpy(Ep, tmp, g.estride);
                q.wait_and_throw();
                --packed;
            }
        } catch (const std::exception &re) {
            in_rollback = false;
            throw std::runtime_error(std::string("ink::nvsp::pack_tensor rollback failed: ") + re.what());
        } catch (...) {
            in_rollback = false;
            throw std::runtime_error("ink::nvsp::pack_tensor rollback failed: unknown exception");
        }
        in_rollback = false;
    };
    bool cert_failed = false;
    try {
        for (int e = 0; e < g.ne; ++e) {
            uint8_t *E = W + (size_t)e * g.estride;
            q.memcpy(tmp, E, g.estride);
            q.wait_and_throw(); // ensure backup in tmp completed before mutating E in place
            cur_backed_up_dirty = true;
            q.memset(ctr, 0, 8);
            if (arm == Arm::SEP_PACK) q.memset(E + g.desc_off, 0, g.estride - g.desc_off);
            pk::run(q, nl, pk::SepK{tmp, E, L, g.nblk, arm == Arm::SEP_RAW8, nl});
            if (arm == Arm::SEP_PACK) pk::run(q, nrow, pk::PackK{tmp, E, L, g.nblk, ddesc + (size_t)e * nd, nrow});
            pk::run(q, nl, pk::CertK{tmp, E, L, g.nblk, (int)arm, ddesc + (size_t)e * nd, nl, ctr});
            if (arm == Arm::SEP_PACK) {
                const size_t pad_off = g.desc_off + g.desc_bytes;
                const size_t pad_len = g.pay_off - pad_off;
                const size_t epay = (size_t)c.expert_payload[(size_t)e];
                const size_t pend = g.pay_off + epay;
                const size_t slack_len = g.estride - pend;
                pk::run(q, pad_len, pk::ZeroCheckK{E + pad_off, pad_len, ctr});
                pk::run(q, slack_len, pk::ZeroCheckK{E + pend, slack_len, ctr});
            }
            uint32_t h[2] = {0u, 0u};
            q.memcpy(h, ctr, 8);
            q.wait_and_throw(); // drain and check queue exceptions BEFORE consuming h
            c.operands += nl;
            c.mismatches += h[0];
            c.bad += h[1];
            if (h[0] || h[1]) {
                c.why = "format certificate: expert " + std::to_string(e) + " (" + std::to_string(h[0]) + " operands, " + std::to_string(h[1]) + " format faults)";
                c.ok = false;
                cert_failed = true;
                break; // rollback runs outside mutation try block (non-reentrant, non-swallowing)
            }
            cur_backed_up_dirty = false;
            ++packed;
            ++c.experts;
        }
    } catch (...) {
        rollback(); // propagates rollback failure if it occurs; otherwise rethrows original exception
        throw;
    }
    if (cert_failed) {
        rollback();
        return c;
    }
    c.ok = c.experts == (uint64_t)g.ne;
    c.seal_now();
    return c;
}
} // namespace detail

template <class = void>
inline Cert pack_tensor(sycl::queue &q, uint8_t *W, const Geo &g, Arm arm, uint8_t *tmp, size_t tmp_bytes, uint32_t *scratch, size_t scratch_words) {
    return detail::pack_tensor_impl(q, W, g, arm, tmp, tmp_bytes, scratch, scratch_words);
}
} // namespace ink::nvsp
#endif // INK_NVSP_HOST_ONLY

#undef INK_NVSP_UNROLL
#undef INK_NVSP_NOUNROLL
