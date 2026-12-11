// xmx_q6e_compact.hpp: the Q6_K attention matrices in a compact tile, "Q6C" (Round 18 rank 4, Tier-1 candidate; not
// wired into the engine). Same 16-row x 256-input tile as xd's "Q6E" (xmx_esimd.hpp repack_q6e, 5,120 bytes), 3,360
// bytes: the Q6_K file's own information and nothing else (4,096 six-bit codes, 256 int8 scales, 16 fp16 bases).
//
// What the incumbent computes (engine.hpp load: planarize -> pl::q6ku_from_p -> xd::repack_q6e; xd::XDGroupEJ
// group<EK_Q6>): per tile row n and step s of 16 inputs, codes q - 32 as int8 (q the 6-bit Q6_K code), and ONE fp32
// scale word d * sc (d = the super-block's fp16 base converted to fp32, sc its int8 sub-block scale, one fp32 multiply:
// the product is exact, 11 x 7 significant bits, magnitude 2^-24..2^23, never an fp32 subnormal). Per step a DPAS chain
// from +0 over the input's three bf16 parts, with the B operand "pairs" (dword kk n = bf16(code 2kk, n) | bf16(code
// 2kk + 1, n) << 16, bf16(code) = the high half of float(code)), then g = esx::fma(d * sc, chain, g) from +0 over the 16
// steps (a fused multiply-add in BOTH the FMA and the -DINK_NO_FMA builds: esx::fma is explicit), the groups added in
// order into a total from +0 by thread 0.
// What Q6C computes: in registers, per step, the incumbent's own 64 code dwords (byte for byte the Q6E tile's dwords at
// 256 s) and the incumbent's own 16 scale words (bit for bit), then XDGroupEJ's instructions unchanged: the same
// pairs, the same DPAS chain, the same esx::fma, the same fold and stores. Nothing else changes (Q8E and BFE jobs of a
// mixed launch run xd::XDGroupEJ<...>::group<EK_Q8 / EK_BF> itself).
//
// Layout "Q6C" of a Q6_K matrix [rows][cols] (rows % 16 == 0, cols % 256 == 0): nrb = rows / 16 row blocks, ng = cols
// / 256 groups, nt = nrb * ng tiles; tile u = r16 * ng + g covers rows 16 r16 + n (n < 16) and the inputs of Q6_K
// super-block g of each row. Matrix bytes: nt * 3,360 (Q6E: nt * 5,120), in two regions:
//   body of tile u: BODY = 3,328 bytes (52 lines of 64: every body 64-byte aligned when the matrix is) at BODY * u
//   d of tile u:    DB = 32 bytes at nt * BODY + DB * u: row n's fp16 d (the file's two bytes) at + 2 n
// (a trailer rather than a per-tile 3,360 stride: 3,360 is 52.5 lines, and the model's ng = 9 would leave every other
// row block's bodies 32-byte aligned). Code e(s, kk, n) of input 16 s + kk (step s, 0-15; kk 0-15) of row n is the
// Q6_K code XOR 32 (q - 32 in six-bit two's complement); kq = kk / 4, b = kk % 4:
//   nibbles [0, 2048):    step s at 128 s; dword 16 (kk / 8) + n; byte b: bits 0-3 = e's low nibble for kq even (kk % 8
//                         < 4), bits 4-7 for kq odd
//   crumbs  [2048, 3072): step s at 2048 + 64 s; dword n; byte b: bits 2 kq, 2 kq + 1 = e's bits 4, 5
//   scales  [3072, 3328): sc (the file's int8) of step s, row n at 3072 + 16 s + n
// Every one of the tile's 26,880 bits holds exactly one bit of the source (tools/test_q6e_compact.cpp checks the
// bijection). Decode of step s, lane n (codes4 below, 16 lanes at a time on the card): with N0, N1 the two nibble
// dwords and C the crumb dword, D[kq] = lo | hi | 6 sg, lo = N(kq/2) (>> 4 for kq odd) & 0x0F0F0F0F, cs = C shifted so
// that kq's crumbs sit at bits 4-5, hi = cs & 0x30303030, sg = cs & 0x20202020 (bit 5, the sign: 6 sg = bits 6 and 7):
// byte b of D[kq] is int8(q - 32) of input 4 kq + b, and D[kq] lane n is the Q6E dword at 256 s + 64 kq + 4 n. No
// field crosses a byte (shift results are masked to whole bytes; 0x20 * 6 = 0xC0 stays in its byte).
// Scale word of step s, lane n: f32(d) * f32(sc), d converted by integer operations (h2f_bits: exact IEEE binary16 ->
// binary32 for every pattern, quiet NaNs for signalling ones), never by the card's half-to-float move. The model's
// bases are almost all fp16 subnormals (302,553 of 302,976 super-blocks of the 18 matrices), so a conversion
// subject to a float-control denormal flush would zero them; the integer form cannot. f32(sc): an exact integer
// conversion; the product: one fp32 multiply of the same two words, in the same order, as pl::q6ku_from_p's.
//
// Bytes (the model, Inkling-2-Mini-UD-IQ4_XS: 18 Q6_K attention-input matrices, 2,304 inputs; 18,936 tiles): VRAM
// 96,952,320 (Q6E) -> 63,624,960 (Q6C); per target pass (22 Q6 matrix applications in the 48 "w:attn_in_xe" launches)
// 101,376,000 -> 66,528,000 bytes read, 34,848,000 fewer.
//
// Host-only use (tools/test_q6e_compact.cpp, g++ without SYCL): define INK_Q6C_HOST_ONLY before the include and
// undefine it right after. ISA-only use (tools/isa_q6e_compact.cpp, isolating only the four XQ6C kernels with zero
// baseline-kernel transitive includes): define INK_Q6C_ISA_ONLY before the include and undefine it right after. This
// header defines no macro of its own.
#pragma once
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::q6c {

// ---- geometry ----
inline constexpr int ROWS = 16, COLS = 256, STEPS = 16;
inline constexpr int NIB_OFF = 0, NIB_BYTES = 2048, CR_OFF = 2048, CR_BYTES = 1024, SC_OFF = 3072, SC_BYTES = 256;
inline constexpr int BODY = 3328, DB = 32, TILE = BODY + DB;
inline constexpr int Q6E_TILE = 5120, Q6E_SC = 4096; // xd::TG6 and its scale offset (checked in the device part)
inline constexpr int CF_TILE = 4096, CF_SC = 3072;   // the code-only control: Q6C's code bytes, then Q6E's 1,024 scale bytes
inline constexpr int Q8E_TILE = 4352, BFE_TILE = 8192; // xd::TG and the BFE unit (16 rows x 256 inputs, bf16)
inline constexpr int NG_MAX = 12, COLS_MAX = NG_MAX * COLS, JOBS_MAX = 8, LIM14 = 1 << 14;
inline constexpr int SRC_RAW = 0, SRC_PLANAR = 1; // source rows: the GGUF file's Q6_K blocks / pl::Q6_KP rows
inline constexpr int Q6K_BLOCK = 210;
static_assert(NIB_OFF + NIB_BYTES == CR_OFF && CR_OFF + CR_BYTES == SC_OFF && SC_OFF + SC_BYTES == BODY, "q6c: body regions tile the body");
static_assert(BODY % 64 == 0 && TILE == 3360 && TILE < Q6E_TILE && DB == 2 * ROWS, "q6c: 52 lines + 32 bytes per tile");
static_assert(8 * TILE == ROWS * COLS * 6 + ROWS * STEPS * 8 + ROWS * 16, "q6c: every bit of a tile is a source bit");
static_assert(CF_SC == SC_OFF && CF_TILE == SC_OFF + Q6E_TILE - Q6E_SC, "q6c: the control is Q6C's codes + Q6E's scales");

// a K_Q6 job's weights, chosen per launch: Q6E (the incumbent's bytes, through XDGroupEJ::group<EK_Q6> itself: the
// clone arm), Q6C, or CF (Q6C's codes with Q6E's fp32 scale words: isolates the code unpack)
enum Var : int { V_Q6E = 0, V_Q6C = 1, V_Q6CF = 2 };
enum Kind : int { K_Q8E = 0, K_BFE = 1, K_Q6 = 2 }; // = xd::EK_Q8 / EK_BF / EK_Q6 (checked in the device part)
enum Cvt : int { CVT_INT = 0, CVT_HW = 1 };         // d's conversion: integer (the kernels') / the half move (probe only)

constexpr int unit_bytes(int kind, int var) {
    return kind == K_Q8E ? Q8E_TILE : kind == K_BFE ? BFE_TILE : var == V_Q6E ? Q6E_TILE : var == V_Q6C ? TILE : CF_TILE;
}
// Q6C places (s step, kk input within the step, n row)
constexpr int nib_byte(int s, int kk, int n) { return NIB_OFF + 128 * s + 4 * (16 * (kk >> 3) + n) + (kk & 3); }
constexpr int nib_shift(int kk) { return 4 * ((kk >> 2) & 1); }
constexpr int cr_byte(int s, int kk, int n) { return CR_OFF + 64 * s + 4 * n + (kk & 3); }
constexpr int cr_shift(int kk) { return 2 * (kk >> 2); }
constexpr int sc_byte(int s, int n) { return SC_OFF + 16 * s + n; }
// Q6E places (xmx_esimd.hpp)
constexpr int q6e_code(int s, int kk, int n) { return 256 * s + 64 * (kk >> 2) + 4 * n + (kk & 3); }
constexpr int q6e_scale(int s, int n) { return Q6E_SC + 64 * s + 4 * n; }

// a matrix's tiles; refuses what no layout here holds (and any size that would overflow)
struct Geo {
    int rows = 0, cols = 0, nrb = 0, ng = 0;
    size_t nt = 0;
    static Geo make(int rows, int cols) {
        if (rows <= 0 || rows % ROWS || cols <= 0 || cols % COLS) throw std::invalid_argument("q6c::Geo: rows % 16, cols % 256, both positive");
        Geo g;
        g.rows = rows; g.cols = cols; g.nrb = rows / ROWS; g.ng = cols / COLS;
        g.nt = (size_t)g.nrb * (size_t)g.ng;
        if (g.nt > SIZE_MAX / Q6E_TILE) throw std::invalid_argument("q6c::Geo: size overflow");
        return g;
    }
    size_t bytes(int var = V_Q6C) const { return nt * (size_t)unit_bytes(K_Q6, var); }
    size_t body(size_t u) const { return u * BODY; }
    size_t dpos(size_t u) const { return nt * BODY + u * DB; }
};

// ---- the source: one Q6_K super-block (256 values of one row) ----
struct SBlk { const uint8_t *ql, *qh, *sc, *d; };
// file layout: {ql[128], qh[64], sc[16], d} at row + 210 g
inline SBlk sblk_raw(const uint8_t *row, int g) {
    const uint8_t *b = row + (size_t)Q6K_BLOCK * g;
    return SBlk{b, b + 128, b + 192, b + 208};
}
// pl::Q6_KP: ql[cols/2] | qh[cols/4] | sc[cols/16] | d[cols/256]
inline SBlk sblk_planar(const uint8_t *row, int cols, int g) {
    const size_t c = (size_t)cols;
    return SBlk{row + 128 * (size_t)g, row + c / 2 + 64 * (size_t)g, row + c / 2 + c / 4 + 16 * (size_t)g, row + c / 2 + c / 4 + c / 16 + 2 * (size_t)g};
}
inline SBlk sblk(int src, const uint8_t *row, int cols, int g) { return src == SRC_PLANAR ? sblk_planar(row, cols, g) : sblk_raw(row, g); }
// the 6-bit code q (0-63) of value i (0-255): ggml dequantize_row_q6_K's (formats.hpp F<G_Q6_K>, planar.hpp Q6_KP)
inline int q6_code(const SBlk &b, int i) {
    const int h = i >> 7, w = (i >> 5) & 3, l = i & 31;
    return ((b.ql[64 * h + 32 * (w & 1) + l] >> (4 * (w >> 1))) & 0xF) | (((b.qh[32 * h + l] >> (2 * w)) & 3) << 4);
}

// ---- pack: one row of one tile (host loops and the card's repack run this) ----
// Writes row n's bytes of the tile whose body is at bd and whose d is at dd: 32 nibble bytes (dwords 16 h + n of every
// step), 16 crumb bytes (dword n), 16 scale bytes, 2 d bytes. Rows own disjoint whole bytes: rows can be written in
// parallel, and nothing is read back.
inline void pack_row(const SBlk &b, int n, uint8_t *bd, uint8_t *dd) {
    for (int s = 0; s < STEPS; ++s) {
        uint8_t e[16];
        for (int kk = 0; kk < 16; ++kk) e[kk] = (uint8_t)(q6_code(b, 16 * s + kk) ^ 0x20);
        for (int h = 0; h < 2; ++h)
            for (int bb = 0; bb < 4; ++bb) bd[nib_byte(s, 8 * h + bb, n)] = (uint8_t)((e[8 * h + bb] & 0xF) | ((e[8 * h + 4 + bb] & 0xF) << 4));
        for (int bb = 0; bb < 4; ++bb) {
            unsigned c = 0;
            for (int kq = 0; kq < 4; ++kq) c |= (unsigned)((e[4 * kq + bb] >> 4) & 3) << (2 * kq);
            bd[cr_byte(s, bb, n)] = (uint8_t)c;
        }
        bd[sc_byte(s, n)] = b.sc[s];
    }
    dd[2 * n] = b.d[0];
    dd[2 * n + 1] = b.d[1];
}
// a whole matrix on the host: src rows (row stride srb) in layout src_layout; dst holds geo.bytes() bytes
inline void pack_matrix(const uint8_t *src, size_t srb, int src_layout, int rows, int cols, uint8_t *dst, size_t dst_bytes) {
    const Geo g = Geo::make(rows, cols);
    if (!src || !dst || dst_bytes < g.bytes() || (src_layout != SRC_RAW && src_layout != SRC_PLANAR)) throw std::invalid_argument("q6c::pack_matrix: buffers");
    const size_t need = src_layout == SRC_RAW ? (size_t)g.ng * Q6K_BLOCK : (size_t)cols / 2 + (size_t)cols / 4 + (size_t)cols / 16 + (size_t)cols / 128;
    if (srb < need) throw std::invalid_argument("q6c::pack_matrix: source row stride");
    for (int r16 = 0; r16 < g.nrb; ++r16)
        for (int gi = 0; gi < g.ng; ++gi) {
            const size_t u = (size_t)r16 * g.ng + gi;
            for (int n = 0; n < ROWS; ++n)
                pack_row(sblk(src_layout, src + ((size_t)r16 * ROWS + n) * srb, cols, gi), n, dst + g.body(u), dst + g.dpos(u));
        }
}

// ---- decode, written once for one lane (host: V = uint32_t) and for 16 (card: es::simd<uint32_t, 16>) ----
template <int KQ, class V> inline V lo4(const V &nib) {
    if constexpr (KQ % 2 == 0) return nib & 0x0F0F0F0Fu;
    else return (nib >> 4) & 0x0F0F0F0Fu;
}
template <int KQ, class V> inline V crs(const V &cr) {
    if constexpr (KQ == 0) return cr << 4;
    else if constexpr (KQ == 1) return cr << 2;
    else if constexpr (KQ == 2) return cr;
    else return cr >> 2;
}
// the 4 int8 codes q - 32 of inputs 4 KQ .. 4 KQ + 3 of the lane's row: nib = nibble dword KQ / 2, cr = crumb dword
template <int KQ, class V> inline V codes4(const V &nib, const V &cr) {
    static_assert(KQ >= 0 && KQ < 4, "q6c::codes4: kq 0-3");
    const V lo = lo4<KQ>(nib), cs = crs<KQ>(cr);
    const V hi = cs & 0x30303030u, sg = cs & 0x20202020u;
    return lo | hi | (sg * 6u);
}
// IEEE binary16 bits h (in the low 16 bits) -> binary32 bits, exactly, with integer operations and one exact
// integer-to-float conversion (no floating-point arithmetic: no denormal mode applies). L: U (lane type), sel(mask, a,
// b) (a where mask), itof_bits(m) (the bits of float(m), m < 2^24)
template <class L> inline typename L::U h2f_bits(const typename L::U &h) {
    using U = typename L::U;
    const U s = (h & 0x8000u) << 16;
    const U a = h & 0x7fffu;
    const U e = a >> 10, m = h & 0x3ffu;
    const U nrm = (a << 13) + (112u << 23);                           // e 1-30: exponent + 112, mantissa << 13
    const U top = (a << 13) + (224u << 23);                           // e 31: exponent 255, mantissa << 13
    const U nan = L::sel(m == 0u, top, U(top | 0x00400000u));         // Inf, or the NaN quieted
    const U sub = L::itof_bits(m) - (24u << 23);                      // e 0, m > 0: float(m) * 2^-24, as bits (normal)
    const U low = L::sel(m == 0u, U(0u), sub);                        // +-0 / subnormal
    return L::sel(e == 0u, low, L::sel(e == 31u, nan, nrm)) | s;
}
struct HostLanes {
    using U = uint32_t;
    static U sel(bool c, U a, U b) { return c ? a : b; }
    static U itof_bits(U m) { return std::bit_cast<uint32_t>((float)m); }
};
// host: Q6C's scale word for (d bits, sc): f32(d) * f32(sc), one multiply (exact for every finite pair)
inline float scale_word(uint16_t d, int8_t sc) { return std::bit_cast<float>(h2f_bits<HostLanes>((uint32_t)d)) * (float)sc; }
// host: Q6C's int8 code of (s, kk, n) through codes4 (the card's expression on one lane)
inline int8_t code_q6c(const uint8_t *bd, int s, int kk, int n) {
    uint32_t nb, cr;
    std::memcpy(&nb, bd + NIB_OFF + 128 * s + 4 * (16 * (kk >> 3) + n), 4);
    std::memcpy(&cr, bd + CR_OFF + 64 * s + 4 * n, 4);
    uint32_t d4 = 0;
    switch ((kk >> 2) & 3) {
    case 0: d4 = codes4<0>(nb, cr); break;
    case 1: d4 = codes4<1>(nb, cr); break;
    case 2: d4 = codes4<2>(nb, cr); break;
    default: d4 = codes4<3>(nb, cr); break;
    }
    return (int8_t)(uint8_t)(d4 >> (8 * (kk & 3)));
}
// host: step s's 64 code dwords (dword 16 kq + n), as the card's decode makes them
inline void step_dwords_q6c(const uint8_t *bd, int s, uint32_t *d64) {
    for (int n = 0; n < ROWS; ++n) {
        uint32_t n0, n1, cr;
        std::memcpy(&n0, bd + NIB_OFF + 128 * s + 4 * n, 4);
        std::memcpy(&n1, bd + NIB_OFF + 128 * s + 4 * (16 + n), 4);
        std::memcpy(&cr, bd + CR_OFF + 64 * s + 4 * n, 4);
        d64[n] = codes4<0>(n0, cr);
        d64[16 + n] = codes4<1>(n0, cr);
        d64[32 + n] = codes4<2>(n1, cr);
        d64[48 + n] = codes4<3>(n1, cr);
    }
}
// host: the DPAS weight operand ("pairs") of one step from its 64 code dwords: dword 16 kk + n = bf16(code 2kk, n) |
// bf16(code 2kk + 1, n) << 16, bf16(c) = the high half of float(c) (what XDGroupEJ's pairs leave in bq)
inline void pairs_words(const uint32_t *d64, uint32_t *b128) {
    for (int kk = 0; kk < 8; ++kk)
        for (int n = 0; n < ROWS; ++n) {
            const int k0 = 2 * kk, k1 = 2 * kk + 1;
            const int8_t c0 = (int8_t)(uint8_t)(d64[16 * (k0 >> 2) + n] >> (8 * (k0 & 3)));
            const int8_t c1 = (int8_t)(uint8_t)(d64[16 * (k1 >> 2) + n] >> (8 * (k1 & 3)));
            const uint32_t f0 = std::bit_cast<uint32_t>((float)c0), f1 = std::bit_cast<uint32_t>((float)c1);
            b128[16 * kk + n] = (f1 & 0xffff0000u) | (f0 >> 16);
        }
}
// host: step s's operands of an incumbent Q6E tile (t5120) and of a Q6C tile (body bd, d at dd)
inline void step_q6e(const uint8_t *t5120, int s, uint32_t *b128, uint32_t *sw16) {
    uint32_t d64[64];
    std::memcpy(d64, t5120 + 256 * s, 256);
    pairs_words(d64, b128);
    std::memcpy(sw16, t5120 + q6e_scale(s, 0), 64);
}
inline void step_q6c(const uint8_t *bd, const uint8_t *dd, int s, uint32_t *b128, uint32_t *sw16) {
    uint32_t d64[64];
    step_dwords_q6c(bd, s, d64);
    pairs_words(d64, b128);
    for (int n = 0; n < ROWS; ++n) {
        const uint16_t d = (uint16_t)(dd[2 * n] | (dd[2 * n + 1] << 8));
        sw16[n] = std::bit_cast<uint32_t>(scale_word(d, (int8_t)bd[sc_byte(s, n)]));
    }
}

// ---- unpack and verify against the incumbent's bytes ----
// the incumbent Q6E tile (5,120 bytes) a Q6C tile stands for: its int8 codes and its fp32 scale words
inline void unpack_tile(const uint8_t *bd, const uint8_t *dd, uint8_t *t5120) {
    for (int s = 0; s < STEPS; ++s) {
        uint32_t d64[64];
        step_dwords_q6c(bd, s, d64);
        std::memcpy(t5120 + 256 * s, d64, 256);
        uint32_t sw[16];
        for (int n = 0; n < ROWS; ++n) {
            const uint16_t d = (uint16_t)(dd[2 * n] | (dd[2 * n + 1] << 8));
            sw[n] = std::bit_cast<uint32_t>(scale_word(d, (int8_t)bd[sc_byte(s, n)]));
        }
        std::memcpy(t5120 + q6e_scale(s, 0), sw, 64);
    }
}
inline void unpack_matrix(const uint8_t *q6c, int rows, int cols, uint8_t *q6e, size_t q6e_bytes) {
    const Geo g = Geo::make(rows, cols);
    if (!q6c || !q6e || q6e_bytes < g.bytes(V_Q6E)) throw std::invalid_argument("q6c::unpack_matrix: buffers");
    for (size_t u = 0; u < g.nt; ++u) unpack_tile(q6c + g.body(u), q6c + g.dpos(u), q6e + u * Q6E_TILE);
}
// the code-only control (CF) from a Q6C matrix and the incumbent's Q6E bytes: tile u = Q6C body u's 3,072 code bytes,
// then Q6E tile u's 1,024 scale bytes (4,096 per tile, every tile 64-byte aligned)
inline void make_cf(const uint8_t *q6c, const uint8_t *q6e, int rows, int cols, uint8_t *cf, size_t cf_bytes) {
    const Geo g = Geo::make(rows, cols);
    if (!q6c || !q6e || !cf || cf_bytes < g.bytes(V_Q6CF)) throw std::invalid_argument("q6c::make_cf: buffers");
    for (size_t u = 0; u < g.nt; ++u) {
        std::memcpy(cf + u * CF_TILE, q6c + g.body(u), SC_OFF);
        std::memcpy(cf + u * CF_TILE + CF_SC, q6e + u * Q6E_TILE + Q6E_SC, Q6E_TILE - Q6E_SC);
    }
}
struct Verify {
    size_t tiles = 0, bytes = 0, byte_diff = 0, code_diff = 0, scale_words = 0, scale_diff = 0, b_words = 0, b_diff = 0;
    bool ok() const { return byte_diff == 0 && code_diff == 0 && scale_diff == 0 && b_diff == 0; }
};
// every byte of the Q6E tiles that a Q6C matrix stands for against the incumbent's, and every step's operands: the 128
// B-operand words through the card's decode expression (codes4 + pairs) and the 16 scale words (h2f_bits x sc)
inline Verify verify_matrix(const uint8_t *q6c, const uint8_t *q6e, int rows, int cols) {
    const Geo g = Geo::make(rows, cols);
    if (!q6c || !q6e) throw std::invalid_argument("q6c::verify_matrix: buffers");
    Verify v;
    uint8_t t[Q6E_TILE];
    for (size_t u = 0; u < g.nt; ++u) {
        const uint8_t *bd = q6c + g.body(u), *dd = q6c + g.dpos(u), *ref = q6e + u * Q6E_TILE;
        unpack_tile(bd, dd, t);
        for (int i = 0; i < Q6E_TILE; ++i) {
            const bool df = t[i] != ref[i];
            v.byte_diff += df;
            if (i < Q6E_SC) v.code_diff += df;
        }
        for (int s = 0; s < STEPS; ++s) {
            uint32_t ba[128], bb[128], sa[16], sb[16];
            step_q6e(ref, s, ba, sa);
            step_q6c(bd, dd, s, bb, sb);
            for (int i = 0; i < 128; ++i) v.b_diff += ba[i] != bb[i];
            for (int i = 0; i < 16; ++i) v.scale_diff += sa[i] != sb[i];
            v.b_words += 128;
            v.scale_words += 16;
        }
        v.bytes += Q6E_TILE;
        ++v.tiles;
    }
    return v;
}

// ---- a launch: jobs (xd::EJob's fields and order), validated once on the host ----
struct Job { const uint8_t *W; const uint16_t *P; float *y; int lk; int rb0; };
struct Jobs { Job j[JOBS_MAX]; int nj = 0, nrb = 0; };
// one matrix of a launch: its weights (w, w_bytes: the layout of its kind; K_Q6: the launch's variant), rows, input
// (xs: the fp32 row of cols values; else xd::splite<MR> PE parts: 3 parts x cols x MR halfwords), output y (token t's
// rows at y + t ldy, tokens < mst written)
struct JobSpec {
    const void *w = nullptr; size_t w_bytes = 0;
    int kind = K_Q8E, rows = 0;
    const void *p = nullptr; size_t p_bytes = 0;
    float *y = nullptr; size_t y_bytes = 0; int ldy = 0;
};
namespace detail {
inline bool mul_ok(size_t a, size_t b, size_t &r) { return !__builtin_mul_overflow(a, b, &r); }
inline bool add_ok(size_t a, size_t b, size_t &r) { return !__builtin_add_overflow(a, b, &r); }
inline bool aligned(const void *p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }
struct Range { uintptr_t a = 0, b = 0; }; // [a, b)
inline bool overlap(const Range &x, const Range &y) { return x.a < y.b && y.a < x.b; }
[[noreturn]] inline void refuse(const char *what) { throw std::invalid_argument(std::string("q6c::Plan: ") + what); }
} // namespace detail

// Immutable once made: Plan::make checks everything the kernels assume and builds the job table; the launchers take
// it as it is (and check only that their template arguments are the plan's).
class Plan {
public:
    // var: what K_Q6 jobs hold; mr: the kernel's token rows (1, 2, 4, 8); xs: one token, the fp32 inputs split inside
    // (mr 1 only); cols: 256-3,072, % 256; mst: tokens stored, 1..mr; jobs: 1..8
    static Plan make(int var, int mr, bool xs, int cols, int mst, const JobSpec *js, int nj) {
        using namespace detail;
        if (var != V_Q6E && var != V_Q6C && var != V_Q6CF) refuse("variant");
        if (mr != 1 && mr != 2 && mr != 4 && mr != 8) refuse("token rows (1, 2, 4, 8)");
        if (xs && mr != 1) refuse("split inside: one token row only");
        if (cols < COLS || cols > COLS_MAX || cols % COLS) refuse("inputs (256-3072, a multiple of 256)");
        if (mst < 1 || mst > mr) refuse("tokens stored (1..token rows)");
        if (!js || nj < 1 || nj > JOBS_MAX) refuse("job count (1-8)");
        const size_t ng = (size_t)(cols / COLS);
        Range rw[JOBS_MAX], rp[JOBS_MAX], ry[JOBS_MAX];
        Plan p(var, mr, xs, cols, mst);
        for (int k = 0; k < nj; ++k) {
            const JobSpec &J = js[k];
            if (J.kind != K_Q8E && J.kind != K_BFE && J.kind != K_Q6) refuse("job kind");
            if (J.rows < 1 || J.rows >= LIM14 || J.rows % (J.kind == K_BFE ? 8 : ROWS)) refuse("job rows (Q8E / Q6: % 16, BFE: % 8, below 16,384)");
            if (J.ldy < J.rows || J.ldy >= LIM14 || J.ldy % 4) refuse("job row stride (>= rows, % 4, below 16,384)");
            if (!J.w || !J.p || !J.y) refuse("null pointer");
            const size_t wal = J.kind == K_Q6 && var != V_Q6E ? 64 : 16;
            if (!aligned(J.w, wal)) refuse("weights alignment (Q6C / CF 64 bytes, others 16)");
            if (!aligned(J.p, 16) || !aligned(J.y, 16)) refuse("inputs / outputs alignment (16 bytes)");
            const size_t nrb = (size_t)(J.rows + ROWS - 1) / ROWS;
            size_t wneed = 0, pneed = 0, yneed = 0, t = 0;
            if (!mul_ok(nrb, ng, t) || !mul_ok(t, (size_t)unit_bytes(J.kind, var), wneed)) refuse("weights size overflow");
            if (!mul_ok((size_t)cols, xs ? sizeof(float) : (size_t)3 * mr * sizeof(uint16_t), pneed)) refuse("inputs size overflow");
            if (!mul_ok((size_t)(mst - 1), (size_t)J.ldy, t) || !add_ok(t, (size_t)J.rows, t) || !mul_ok(t, sizeof(float), yneed)) refuse("outputs size overflow");
            if (J.w_bytes < wneed) refuse("weights capacity");
            if (J.p_bytes < pneed) refuse("inputs capacity");
            if (J.y_bytes < yneed) refuse("outputs capacity");
            const uintptr_t wa = reinterpret_cast<uintptr_t>(J.w), pa = reinterpret_cast<uintptr_t>(J.p), ya = reinterpret_cast<uintptr_t>(J.y);
            if (wa > UINTPTR_MAX - wneed || pa > UINTPTR_MAX - pneed || ya > UINTPTR_MAX - yneed) refuse("address range overflow");
            rw[k] = Range{wa, wa + wneed};
            rp[k] = Range{pa, pa + pneed};
            ry[k] = Range{ya, ya + yneed};
            if ((size_t)p.jb_.nrb + nrb > (size_t)(INT_MAX / NG_MAX)) refuse("row blocks overflow");
            p.jb_.j[k] = Job{static_cast<const uint8_t *>(J.w), static_cast<const uint16_t *>(J.p), J.y, J.ldy | J.rows << 14 | J.kind << 28, p.jb_.nrb};
            p.jb_.nrb += (int)nrb;
            p.jb_.nj = k + 1;
        }
        for (int a = 0; a < nj; ++a)
            for (int b = 0; b < nj; ++b) {
                if (overlap(ry[a], rw[b]) || overlap(ry[a], rp[b])) refuse("an output overlaps weights or inputs");
                if (a != b && overlap(ry[a], ry[b])) refuse("two outputs overlap");
            }
        return p;
    }
    Plan(const Plan &) = default;
    Plan &operator=(const Plan &) = delete;
    int var() const { return var_; }
    int mr() const { return mr_; }
    bool xs() const { return xs_; }
    int cols() const { return cols_; }
    int mst() const { return mst_; }
    int ng() const { return cols_ / COLS; }
    const Jobs &jobs() const { return jb_; }
    size_t threads() const { return (size_t)jb_.nrb * (size_t)ng(); } // work-items (one per tile; a work-group per row block)
    int cm() const { return cols_ | mst_ << 16; }

private:
    Plan(int var, int mr, bool xs, int cols, int mst) : var_(var), mr_(mr), cols_(cols), mst_(mst), xs_(xs) {}
    int var_, mr_, cols_, mst_;
    bool xs_;
    Jobs jb_{};
};
static_assert(!std::is_default_constructible_v<Plan> && !std::is_copy_assignable_v<Plan>, "q6c::Plan: made once, never reassigned");
static_assert(sizeof(Job) == 32 && sizeof(Jobs) == 264, "q6c::Jobs: xd::EJobs' layout");

} // namespace ink::q6c

#ifndef INK_Q6C_HOST_ONLY
#ifdef INK_Q6C_ISA_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#else
#include "xmx_esimd.hpp"
#endif

namespace ink::q6c {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
#ifndef INK_Q6C_ISA_ONLY
static_assert(Q6E_TILE == xd::TG6 && Q8E_TILE == xd::TG && JOBS_MAX == xd::EJ_MAX, "q6c: xd's tile sizes and job count");
static_assert((int)K_Q8E == (int)xd::EK_Q8 && (int)K_BFE == (int)xd::EK_BF && (int)K_Q6 == (int)xd::EK_Q6, "q6c: xd's job kinds");
static_assert(sizeof(Jobs) == sizeof(xd::EJobs) && offsetof(Job, lk) == offsetof(xd::EJob, lk) && offsetof(Job, rb0) == offsetof(xd::EJob, rb0),
              "q6c: xd::EJobs' layout");

// the card's repack (one work-item per tile row: pack_row): src rows at stride srb in layout src_layout (SRC_RAW: the
// file's blocks, SRC_PLANAR: pl::Q6_KP), dst of dst_bytes >= Geo::bytes(), 64-byte aligned
template <class = void>
inline sycl::event repack_dev(sycl::queue &q, const uint8_t *src, size_t srb, int src_layout, int rows, int cols, uint8_t *dst, size_t dst_bytes) {
    const Geo g = Geo::make(rows, cols);
    if (!src || !dst || dst_bytes < g.bytes() || reinterpret_cast<uintptr_t>(dst) % 64 || (src_layout != SRC_RAW && src_layout != SRC_PLANAR))
        throw std::invalid_argument("q6c::repack_dev: buffers");
    const size_t need = src_layout == SRC_RAW ? (size_t)g.ng * Q6K_BLOCK : (size_t)cols / 2 + (size_t)cols / 4 + (size_t)cols / 16 + (size_t)cols / 128;
    if (srb < need) throw std::invalid_argument("q6c::repack_dev: source row stride");
    const int ng = g.ng;
    const size_t nt = g.nt;
    return q.parallel_for(sycl::range<2>(nt, (size_t)ROWS), [=](sycl::item<2> it) {
        const size_t u = it[0];
        const int n = (int)it[1], r16 = (int)(u / (size_t)ng), gi = (int)(u % (size_t)ng);
        const uint8_t *row = src + ((size_t)r16 * ROWS + n) * srb;
        pack_row(sblk(src_layout, row, cols, gi), n, dst + u * BODY, dst + nt * BODY + u * DB);
    });
}
#else
namespace detail {
// Minimal verbatim copy of xd::XDGroupEJ::split16 and group<K> (xmx_esimd.hpp:288-413) used ONLY under
// INK_Q6C_ISA_ONLY so tools/isa_q6e_compact.cpp instantiates strictly the four XQ6C kernels without pulling in
// xmx_esimd.hpp's non-template baseline repack kernels.
template <int MR, bool UP, bool XS> struct IsaInc {
    static SYCL_ESIMD_FUNCTION void split16(es::simd<float, 16> x16, es::simd<uint32_t, 16> &a, es::simd<uint32_t, 16> &b, es::simd<uint32_t, 16> &c) {
        es::simd<uint32_t, 16> ux = x16.template bit_cast_view<uint32_t>();
        a = (ux + 0x7fffu + ((ux >> 16) & 1u)) >> 16;
        es::simd<uint32_t, 16> ah = a << 16;
        es::simd<float, 16> r1 = x16 - es::simd<float, 16>(ah.template bit_cast_view<float>());
        es::simd<uint32_t, 16> u1 = r1.template bit_cast_view<uint32_t>();
        b = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16;
        es::simd<uint32_t, 16> bh = b << 16;
        es::simd<float, 16> r2 = r1 - es::simd<float, 16>(bh.template bit_cast_view<float>());
        es::simd<uint32_t, 16> u2 = r2.template bit_cast_view<uint32_t>();
        c = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
    }
    template <int K> SYCL_ESIMD_FUNCTION es::simd<float, MR * 16> group(const uint8_t *wp, const uint16_t *pg, size_t ps, const float *xp) const {
        constexpr bool BF = K == K_BFE, Q6 = K == K_Q6;
        constexpr auto al = es::properties{es::alignment<16>};
        es::simd<uint32_t, (BF ? 16 : 1024)> cw;
        es::simd<uint16_t, (BF || Q6 ? 16 : 128)> sh;
        es::simd<float, (Q6 ? 256 : 16)> s6;
        if constexpr (!BF) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                cw.template select<128, 1>(128 * j) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
            if constexpr (Q6) {
                s6.template select<128, 1>(0) = es::block_load<float, 128>(reinterpret_cast<const float *>(wp + 4096), al);
                s6.template select<128, 1>(128) = es::block_load<float, 128>(reinterpret_cast<const float *>(wp + 4096 + 512), al);
            } else sh = es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp + 4096), al);
        }
        es::simd<uint16_t, (UP && !XS ? 256 * MR : 16)> pall[3];
        es::simd<float, (XS ? 256 : 16)> xv;
        if constexpr (XS) {
            xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
            xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
        } else if constexpr (UP) {
#pragma unroll
            for (int p = 0; p < 3; ++p)
#pragma unroll
                for (int h = 0; h < MR; ++h) pall[p].template select<256, 1>(256 * h) = es::block_load<uint16_t, 256>(pg + p * ps + 256 * h, al);
        }
        auto cb = cw.template bit_cast_view<int8_t>();
        es::simd<float, MR * 16> g = 0.0f;
        const es::simd<float, MR * 16> zero = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            es::simd<uint16_t, MR * 32> pa[3];
            if constexpr (XS) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    es::simd<uint32_t, 16> a, b, c;
                    split16(xv.template select<16, 1>(32 * j + 16 * s), a, b, c);
                    pa[0].template select<16, 1>(16 * s) = a;
                    pa[1].template select<16, 1>(16 * s) = b;
                    pa[2].template select<16, 1>(16 * s) = c;
                }
            } else {
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    if constexpr (UP) pa[p] = pall[p].template select<MR * 32, 1>(j * MR * 32);
                    else pa[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
                }
            }
            es::simd<float, MR * 16> c;
            es::simd<uint32_t, (BF ? 256 : 16)> bw;
            if constexpr (BF) {
                bw.template select<128, 1>(0) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j), al);
                bw.template select<128, 1>(128) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j + 512), al);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                es::simd<bf16, 256> B;
                if constexpr (BF) {
                    es::simd<uint32_t, 128> b2 = bw.template select<128, 1>(128 * s);
                    B = b2.template bit_cast_view<bf16>();
                } else {
                    es::simd<uint32_t, 128> bq;
                    auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const int o = 512 * j + 64 * (4 * s + kk / 2) + 2 * (kk % 2);
                        es::simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
                        es::simd<float, 16> f0 = cb.template select<16, 4>(o);
                        bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
                        auto f0w = f0.template bit_cast_view<uint16_t>();
                        bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
                    }
                    B = bq.template bit_cast_view<bf16>();
                }
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    es::simd<uint16_t, MR * 16> a = pa[p].template select<MR * 16, 1>(s * MR * 16);
                    const es::simd<bf16, MR * 16> ab = a.template bit_cast_view<bf16>();
                    c = ex::dpas<8, MR, float, float>((Q6 || s == 0) && p == 0 ? zero : c, B, ab);
                }
                if constexpr (Q6) {
                    const es::simd<float, 16> ds = s6.template select<16, 1>(16 * (2 * j + s));
#pragma unroll
                    for (int t = 0; t < MR; ++t)
                        g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)), es::simd<float, 16>(g.template select<16, 1>(16 * t)));
                }
            }
            if constexpr (Q6) {
            } else if constexpr (BF) {
#pragma unroll
                for (int t = 0; t < MR; ++t)
                    g.template select<16, 1>(16 * t) = esx::fma(es::simd<float, 16>(1.0f), es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                                es::simd<float, 16>(g.template select<16, 1>(16 * t)));
            } else {
                es::simd<uint16_t, 16> s16 = sh.template select<16, 1>(16 * j);
                const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
                for (int t = 0; t < MR; ++t)
                    g.template select<16, 1>(16 * t) = esx::fma(dj, es::simd<float, 16>(c.template select<16, 1>(16 * t)), es::simd<float, 16>(g.template select<16, 1>(16 * t)));
            }
        }
        return g;
    }
};
} // namespace detail
#endif

// the card's lanes for h2f_bits: 16 at a time
struct DevLanes {
    using U = es::simd<uint32_t, 16>;
    static SYCL_ESIMD_FUNCTION U sel(es::simd_mask<16> c, U a, U b) { return es::merge(a, b, c); }
    static SYCL_ESIMD_FUNCTION U itof_bits(U m) {
        es::simd<float, 16> f = m; // m < 1024: exact
        return f.template bit_cast_view<uint32_t>();
    }
};

// The pieces of the Q6C (and CF) operand path, shared by the kernel and by its probe (XQ6CProbe: the bench compares
// what they make, on the card, with the incumbent's words).
struct Dec {
    static constexpr auto al = es::properties{es::alignment<16>};
    // a tile's 3,072 code bytes: the nibbles (32 dwords per step) and the crumbs (16 dwords per step)
    static SYCL_ESIMD_FUNCTION void load_codes(const uint8_t *wp, es::simd<uint32_t, 512> &nw, es::simd<uint32_t, 256> &cw) {
#pragma unroll
        for (int i = 0; i < 4; ++i) nw.template select<128, 1>(128 * i) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + NIB_OFF + 512 * i), al);
#pragma unroll
        for (int i = 0; i < 2; ++i) cw.template select<128, 1>(128 * i) = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + CR_OFF + 512 * i), al);
    }
    // step S's 64 code dwords (dword 16 kq + n: the Q6E tile's dword 64 S + 16 kq + n)
    static SYCL_ESIMD_FUNCTION es::simd<uint32_t, 64> step_codes(es::simd<uint32_t, 512> &nw, es::simd<uint32_t, 256> &cw, int S) {
        const es::simd<uint32_t, 16> n0 = nw.template select<16, 1>(32 * S), n1 = nw.template select<16, 1>(32 * S + 16);
        const es::simd<uint32_t, 16> c = cw.template select<16, 1>(16 * S);
        es::simd<uint32_t, 64> d;
        d.template select<16, 1>(0) = codes4<0>(n0, c);
        d.template select<16, 1>(16) = codes4<1>(n0, c);
        d.template select<16, 1>(32) = codes4<2>(n1, c);
        d.template select<16, 1>(48) = codes4<3>(n1, c);
        return d;
    }
    // XDGroupEJ's pairs (xmx_esimd.hpp group<K>, the "pairs" branch), on one step's 256 code bytes (its o = 512 j + 64
    // (4 s + kk / 2) + 2 (kk % 2) is 256 (2 j + s) + o here): the same instructions, the same words
    static SYCL_ESIMD_FUNCTION es::simd<uint32_t, 128> pairs(es::simd<uint32_t, 64> &d) {
        auto cb = d.template bit_cast_view<int8_t>();
        es::simd<uint32_t, 128> bq;
        auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int o = 64 * (kk / 2) + 2 * (kk % 2);
            es::simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
            es::simd<float, 16> f0 = cb.template select<16, 4>(o);
            bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
            auto f0w = f0.template bit_cast_view<uint16_t>();
            bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
        }
        return bq;
    }
    // the 16 rows' d as fp32 (CVT_INT: h2f_bits; CVT_HW: the half-to-float move, a probe-only diagnostic)
    template <int CVT> static SYCL_ESIMD_FUNCTION es::simd<float, 16> base(const uint8_t *dp) {
        const es::simd<uint16_t, 16> dh = es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(dp), al);
        if constexpr (CVT == CVT_HW) { // (XDGroupEJ's Q8E scale conversion)
            es::simd<uint16_t, 16> t = dh;
            const es::simd<float, 16> r = es::simd<sycl::half, 16>(t.template bit_cast_view<sycl::half>());
            return r;
        } else {
            es::simd<uint32_t, 16> f = h2f_bits<DevLanes>(es::simd<uint32_t, 16>(dh));
            return f.template bit_cast_view<float>();
        }
    }
    // step S's scale words: df * float(sc) (pl::q6ku_from_p's d * (float)sc, the same order)
    static SYCL_ESIMD_FUNCTION es::simd<float, 16> step_scale(es::simd<uint32_t, 64> &sw, const es::simd<float, 16> &df, int S) {
        auto sb = sw.template bit_cast_view<int8_t>();
        const es::simd<float, 16> scf = sb.template select<16, 1>(16 * S);
        return df * scf;
    }
};

// The Q6C / CF / Q6E-clone launch: xd::XDGroupEJ<MR, GRF, UP, XS>::operator()'s code for a launch without the
// convolution tail (the attention inputs: every Q6 launch), with a K_Q6 job's group from the variant V. Q8E / BFE jobs
// run XDGroupEJ's own group<EK_Q8> / group<EK_BF>; V_Q6E runs its group<EK_Q6> (same kernel shape as the candidate:
// the comparison of the two isolates the layout from the clone's other differences, i.e. no tail branch).
template <int MR, int GRF, bool UP, bool XS, int V> struct XQ6C {
    static_assert(MR == 1 || MR == 2 || MR == 4 || MR == 8, "XQ6C: 1, 2, 4 or 8 token rows");
    static_assert(!XS || (MR == 1 && UP), "XQ6C: the split inside is for one token");
    static_assert(V == V_Q6E || V == V_Q6C || V == V_Q6CF, "XQ6C: variant");
    static_assert(GRF == 128 || GRF == 256, "XQ6C: 128 or 256 registers");
#ifdef INK_Q6C_ISA_ONLY
    using Inc = detail::IsaInc<MR, UP, XS>;
    static constexpr int EK_Q8_ = K_Q8E, EK_BF_ = K_BFE, EK_Q6_ = K_Q6;
#else
    using Inc = xd::XDGroupEJ<MR, GRF, UP, XS>;
    static constexpr int EK_Q8_ = xd::EK_Q8, EK_BF_ = xd::EK_BF, EK_Q6_ = xd::EK_Q6;
#endif
    Jobs jb; int cm;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
    // one group's sum g (MR x 16) of a Q6C / CF tile: XDGroupEJ::group<EK_Q6> with the operands made from the compact
    // bytes (wp: the tile's body; dp: its d, Q6C). Every line not about the operands is group<EK_Q6>'s.
    static SYCL_ESIMD_FUNCTION es::simd<float, MR * 16> group_c(const uint8_t *wp, const uint8_t *dp, const uint16_t *pg, size_t ps, const float *xp) {
        constexpr auto al = es::properties{es::alignment<16>};
        es::simd<uint32_t, 512> nw;
        es::simd<uint32_t, 256> cw;
        es::simd<uint32_t, (V == V_Q6C ? 64 : 16)> sw;
        es::simd<float, (V == V_Q6CF ? 256 : 16)> s6;
        Dec::load_codes(wp, nw, cw);
        if constexpr (V == V_Q6C) sw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + SC_OFF), al);
        else {
            s6.template select<128, 1>(0) = es::block_load<float, 128>(reinterpret_cast<const float *>(wp + CF_SC), al);
            s6.template select<128, 1>(128) = es::block_load<float, 128>(reinterpret_cast<const float *>(wp + CF_SC + 512), al);
        }
        [[maybe_unused]] es::simd<float, 16> df;
        if constexpr (V == V_Q6C) df = Dec::base<CVT_INT>(dp);
        es::simd<uint16_t, (UP && !XS ? 256 * MR : 16)> pall[3];
        es::simd<float, (XS ? 256 : 16)> xv;
        if constexpr (XS) {
            xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
            xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
        } else if constexpr (UP) {
#pragma unroll
            for (int p = 0; p < 3; ++p)
#pragma unroll
                for (int h = 0; h < MR; ++h) pall[p].template select<256, 1>(256 * h) = es::block_load<uint16_t, 256>(pg + p * ps + 256 * h, al);
        }
        es::simd<float, MR * 16> g = 0.0f;
        const es::simd<float, MR * 16> zero = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            es::simd<uint16_t, MR * 32> pa[3];
            if constexpr (XS) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    es::simd<uint32_t, 16> a, b, c;
                    Inc::split16(xv.template select<16, 1>(32 * j + 16 * s), a, b, c);
                    pa[0].template select<16, 1>(16 * s) = a;
                    pa[1].template select<16, 1>(16 * s) = b;
                    pa[2].template select<16, 1>(16 * s) = c;
                }
            } else {
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    if constexpr (UP) pa[p] = pall[p].template select<MR * 32, 1>(j * MR * 32);
                    else pa[p] = es::block_load<uint16_t, MR * 32>(pg + p * ps + (size_t)j * 2 * MR * 16, al);
                }
            }
            es::simd<float, MR * 16> c;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int S = 2 * j + s;
                es::simd<uint32_t, 64> d = Dec::step_codes(nw, cw, S);
                es::simd<uint32_t, 128> bq = Dec::pairs(d);
                es::simd<bf16, 256> B = bq.template bit_cast_view<bf16>();
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    es::simd<uint16_t, MR * 16> a = pa[p].template select<MR * 16, 1>(s * MR * 16);
                    const es::simd<bf16, MR * 16> ab = a.template bit_cast_view<bf16>();
                    c = ex::dpas<8, MR, float, float>(p == 0 ? zero : c, B, ab);
                }
                es::simd<float, 16> ds;
                if constexpr (V == V_Q6C) ds = Dec::step_scale(sw, df, S);
                else ds = s6.template select<16, 1>(16 * S);
#pragma unroll
                for (int t = 0; t < MR; ++t)
                    g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)), es::simd<float, 16>(g.template select<16, 1>(16 * t)));
            }
        }
        return g;
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int NGM = 12;
        es::slm_init<NGM * MR * 16 * 4>();
        const int cols = cm & 0xffff, mst = cm >> 16;
        const int ng = cols / 256, gi = (int)it.get_local_id(0), w = (int)it.get_group(0);
        const uint8_t *jW = jb.j[0].W;
        const uint16_t *jP = jb.j[0].P;
        float *jy = jb.j[0].y;
        int jlk = jb.j[0].lk, jrb0 = jb.j[0].rb0;
#pragma unroll
        for (int k = 1; k < JOBS_MAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jW = jb.j[k].W;
                jP = jb.j[k].P;
                jy = jb.j[k].y;
                jlk = jb.j[k].lk;
                jrb0 = jb.j[k].rb0;
            }
        }
        const int r16 = w - jrb0;
        const int ldy = jlk & 0x3fff, rv = (jlk >> 14) & 0x3fff;
        const int kj = (jlk >> 28) & 3;
        const size_t ps = (size_t)cols * MR;
        const uint16_t *pg = jP + (size_t)gi * 8 * 2 * MR * 16;
        const float *xp = reinterpret_cast<const float *>(jP) + (size_t)gi * 256;
        const size_t u = (size_t)r16 * ng + gi;
        es::simd<float, MR * 16> g;
        if (kj == K_BFE) g = Inc{}.template group<EK_BF_>(jW + u * BFE_TILE, pg, ps, xp);
        else if (kj == K_Q6) {
            if constexpr (V == V_Q6E) g = Inc{}.template group<EK_Q6_>(jW + u * Q6E_TILE, pg, ps, xp);
            else if constexpr (V == V_Q6C) g = group_c(jW + u * BODY, jW + (size_t)(rv >> 4) * ng * BODY + u * DB, pg, ps, xp);
            else g = group_c(jW + u * CF_TILE, nullptr, pg, ps, xp);
        } else g = Inc{}.template group<EK_Q8_>(jW + u * Q8E_TILE, pg, ps, xp);
        es::slm_block_store<float, MR * 16>((uint32_t)(gi * MR * 16 * 4), g);
        es::barrier();
        if (gi == 0) { // XDGroupEJ's fold and stores
            es::simd<float, MR * 16> tot = 0.0f;
            if constexpr (MR == 1) {
                if (ng == NGM) {
                    es::simd<float, NGM * 16> sv;
                    sv.template select<128, 1>(0) = es::slm_block_load<float, 128>(0u);
                    sv.template select<64, 1>(128) = es::slm_block_load<float, 64>(512u);
#pragma unroll
                    for (int q = 0; q < NGM; ++q) tot = tot + sv.template select<16, 1>(16 * q);
                } else if (ng == 9) {
                    es::simd<float, 128> sv0 = es::slm_block_load<float, 128>(0u);
                    es::simd<float, 16> sv1 = es::slm_block_load<float, 16>(512u);
#pragma unroll
                    for (int q = 0; q < 8; ++q) tot = tot + sv0.template select<16, 1>(16 * q);
                    tot = tot + sv1;
                } else {
                    for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, 16>((uint32_t)(q * 64));
                }
            } else
                for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, MR * 16>((uint32_t)(q * MR * 16 * 4));
            const bool half = rv - r16 * 16 < 16; // a bf16 job's last block of 8 rows
#pragma unroll
            for (int t = 0; t < MR; ++t)
                if (t < mst) {
                    if (half) es::block_store<float, 8>(jy + (size_t)t * ldy + r16 * 16, tot.template select<8, 1>(16 * t));
                    else es::block_store<float, 16>(jy + (size_t)t * ldy + r16 * 16, tot.template select<16, 1>(16 * t));
                }
        }
    }
};
static_assert(sizeof(XQ6C<1, 128, true, true, V_Q6C>) == 272 && sizeof(XQ6C<8, 128, false, false, V_Q6C>) == 272, "XQ6C: XDGroupEJ's 272-byte argument block");

// The launch (template arguments as xd::dgroupej's: dgroupej<1, 128, true, true> for one token, dgroupej<MP> for 2-8;
// V the plan's variant)
template <int MR, int GRF = 128, bool UP = (MR == 1), bool XS = false, int V = V_Q6C>
inline sycl::event dgroupej_c(sycl::queue &q, const Plan &p) {
    if (p.mr() != MR || p.xs() != XS || p.var() != V || (XS && !UP)) throw std::invalid_argument("q6c::dgroupej_c: the plan is not this launch's");
    const size_t ng = (size_t)p.ng();
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(p.threads()), sycl::range<1>(ng)), XQ6C<MR, GRF, UP, XS, V>{p.jobs(), p.cm()});
}

#ifndef INK_Q6C_ISA_ONLY
// The operand probe: one thread per tile writes what the kernels' operand path makes of it, step S at out + 2,304 u +
// 144 S: the 128 B-operand words (Dec::pairs), then the 16 scale words. SRC V_Q6E: the incumbent tile (its code
// dwords as group<EK_Q6> loads them, its fp32 words); V_Q6C: Dec::step_codes + Dec::step_scale with base<CVT>.
inline constexpr int PROBE_STEP = 144, PROBE_TILE = STEPS * PROBE_STEP;
template <int SRC, int CVT> struct XQ6CProbe {
    static_assert(SRC == V_Q6E || SRC == V_Q6C, "XQ6CProbe: Q6E or Q6C tiles");
    const uint8_t *W; size_t nt; uint32_t *out;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        const size_t u = it.get_global_id(0);
        if (u >= nt) return;
        uint32_t *o = out + u * PROBE_TILE;
        if constexpr (SRC == V_Q6E) {
            const uint8_t *wp = W + u * Q6E_TILE;
#pragma unroll
            for (int S = 0; S < STEPS; ++S) {
                es::simd<uint32_t, 64> d = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + 256 * S), al);
                es::simd<uint32_t, 128> bq = Dec::pairs(d);
                es::block_store<uint32_t, 128>(o + PROBE_STEP * S, bq);
                es::simd<uint32_t, 16> sv = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(wp + Q6E_SC + 64 * S), al);
                es::block_store<uint32_t, 16>(o + PROBE_STEP * S + 128, sv);
            }
        } else {
            const uint8_t *wp = W + u * BODY;
            es::simd<uint32_t, 512> nw;
            es::simd<uint32_t, 256> cw;
            Dec::load_codes(wp, nw, cw);
            es::simd<uint32_t, 64> sw = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + SC_OFF), al);
            const es::simd<float, 16> df = Dec::base<CVT>(W + nt * BODY + u * DB);
#pragma unroll
            for (int S = 0; S < STEPS; ++S) {
                es::simd<uint32_t, 64> d = Dec::step_codes(nw, cw, S);
                es::simd<uint32_t, 128> bq = Dec::pairs(d);
                es::block_store<uint32_t, 128>(o + PROBE_STEP * S, bq);
                es::simd<float, 16> ds = Dec::step_scale(sw, df, S);
                es::simd<uint32_t, 16> dw = ds.template bit_cast_view<uint32_t>();
                es::block_store<uint32_t, 16>(o + PROBE_STEP * S + 128, dw);
            }
        }
    }
};
// out: nt * PROBE_TILE words, 16-byte aligned; W: the matrix (Q6E: nt * 5,120 bytes; Q6C: nt * 3,360, 64-byte aligned)
template <int SRC, int CVT = CVT_INT>
inline sycl::event probe(sycl::queue &q, const uint8_t *W, size_t w_bytes, int rows, int cols, uint32_t *out, size_t out_words) {
    const Geo g = Geo::make(rows, cols);
    if (!W || !out || w_bytes < g.bytes(SRC) || out_words < g.nt * PROBE_TILE || reinterpret_cast<uintptr_t>(out) % 16 ||
        reinterpret_cast<uintptr_t>(W) % (SRC == V_Q6C ? 64 : 16))
        throw std::invalid_argument("q6c::probe: buffers");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(g.nt), sycl::range<1>(1)), XQ6CProbe<SRC, CVT>{W, g.nt, out});
}
#endif // INK_Q6C_ISA_ONLY
} // namespace ink::q6c
#endif // INK_Q6C_HOST_ONLY
