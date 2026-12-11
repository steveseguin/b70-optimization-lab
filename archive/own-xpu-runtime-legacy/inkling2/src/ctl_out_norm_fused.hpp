#pragma once
// ctl_out_norm_fused.hpp: Mega-Win #60 Track D Lever #2 — Fused CtlOut + RMSNorm [+ PE Split] Kernels.
//
// Fuses loop-control gain|forget PACK16 matvec + CtlOp with the immediately-following single-use RMSNorm
// (and PE bf16-3-part split for Attention):
//   1. CtlOutNormPeTok1K  (nm=3, TOK1): DF2 Attn (M=5..8, mp=8) & Wide Attn TOK1 (W=16..32, mp in {16,32})
//      Replaces Rows64<PACK16> + RmsPeK (DF2) or Rows64WidePack16K + RmsNorm3NoPrivK + xd::splite3<MP> (Wide).
//      Suppresses msg[0..2] (and inp[0..2] on Wide), writing directly to xdPe / xdPw via exact pe_index layout.
//   2. CtlOutNormPeTok2K  (nm=3, TOK2): Wide Attn TOK2 (W=16..32, mp in {16,32})
//      One WG of 256 threads processes a token pair (t0, t1), halving PACK16 weight reads and sharing 1 barrier
//      (128 B SLM) across both tokens. Handles odd nt cleanly with zero OOB reads/writes.
//   3. CtlOutNormFfnTok1K (nm=1, TOK1): Wide FFN (W=16..32)
//      Replaces Rows64WidePack16K + ops::rms_norm, suppressing ctl_y and writing directly to fx (safe for exact
//      in-place y == cur because all cur reads finish before the WG barrier and all y writes occur after).
//
// Resource & Exactness Contract:
//   - Flat scalar/pointer kernel arguments (ZERO C-arrays in kernel functors or hot bodies).
//   - grf_size<128>, sub_group_size<16>, 0 B private stack, 0 B spill, 64 B (TOK1) / 128 B (TOK2) SLM, 1 barrier.
//   - 0 B extra VRAM (reads existing in-place PACK_OFFSET = 294,912 copy from ctl64::repack_ctl64_home).
//   - 100% 0-ULP bit-exact to incumbent 2-kernel and 3-kernel chains in BOTH FMA and -DINK_NO_FMA builds
//     (compiled with -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt).
//
// Host-only mode: define INK_CTLNORM_HOST_ONLY before including this header. Zero macros are defined by this header.

#include "live_plan.hpp"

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

#ifndef INK_CTLNORM_HOST_ONLY
#include "bfsplit.hpp"
#include "cert_layout.hpp"
#include "ctl_out_pack64.hpp"
#include "gemv.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

namespace ink::ctlnorm {

inline constexpr int ROWS = 2304;                                           // n_embd
inline constexpr int COLS = 64;                                             // gate_rank
inline constexpr int WORDS = COLS / 2;                                      // 32 uint32 halfword pairs/row
inline constexpr int VL = 16;                                               // SG16 = packed row group
inline constexpr int NORM_WG = 256;                                         // 256-lane exact RMSNorm reduction slice
inline constexpr int WG_SLICES = 3;                                         // 3 parallel slices per WG (3 rows/thread)
inline constexpr int WG = NORM_WG * WG_SLICES;                              // 768 threads = 48 SG16s per WG
inline constexpr int NSG = NORM_WG / VL;                                    // 16 SGs per 256-lane reduction slice
inline constexpr int MV = ROWS / NORM_WG;                                   // 9 channels per reduction lane
inline constexpr int ROWS_PER_THREAD = MV / WG_SLICES;                      // 3 channels per thread
inline constexpr int NM_ATTN = 3;
inline constexpr int MAX_TOK = 32;
inline constexpr size_t HI16_BYTES = static_cast<size_t>(ROWS) * COLS * 2u; // 294,912
inline constexpr size_t F32_BYTES = static_cast<size_t>(ROWS) * COLS * 4u;  // 589,824
inline constexpr size_t PACK_OFFSET = HI16_BYTES;                           // 294,912
inline constexpr size_t PACK_OFFSET_WORDS = PACK_OFFSET / 4u;               // 73,728
inline constexpr size_t ROW_BLK_WORDS = static_cast<size_t>(NSG) * WORDS * VL; // 8,192 words between u and u+1
inline constexpr size_t W_ALIGN = 64;
inline constexpr size_t X_ALIGN = 16;
inline constexpr size_t PE_ALIGN = 16;

static_assert(ROWS == MV * NORM_WG && MV == WG_SLICES * ROWS_PER_THREAD && ROWS % VL == 0 &&
                  NORM_WG % VL == 0 && WG <= 1024 && PACK_OFFSET % W_ALIGN == 0,
              "ink::ctlnorm geometry mismatch");

constexpr size_t pack_index(int r, int p) noexcept {
    return (static_cast<size_t>(r / VL) * WORDS + static_cast<size_t>(p)) * VL + static_cast<size_t>(r % VL);
}

constexpr size_t pe_plane(int mp) noexcept {
    return static_cast<size_t>(ROWS) * static_cast<size_t>(mp);
}

constexpr size_t pe_span_u16(int mp) noexcept {
    return 3u * pe_plane(mp);
}

constexpr bool mp_valid(int mp) noexcept {
    return mp == 1 || mp == 2 || mp == 4 || mp == 8 || mp == 16 || mp == 32;
}

// ---- validation helpers ----------------------------------------------------------------------------------------

namespace detail {

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(msg);
}

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool add_ok(size_t a, size_t b, size_t &out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline bool no_addr_wrap(const void *p, size_t bytes) noexcept {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return bytes <= std::numeric_limits<uintptr_t>::max() - lo;
}

inline bool spans_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) noexcept {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return (a0 < b1) && (b0 < a1);
}

struct ByteSpan {
    const void *ptr = nullptr;
    size_t bytes = 0;
};

// ---- host scalar arithmetic helpers (exact mirror of device) ---------------------------------------------------

inline float host_add(float a, float b) noexcept { return a + b; }
inline float host_mul(float a, float b) noexcept { return a * b; }
inline float host_mac(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fmaf(a, b, acc);
#endif
}
inline float host_f32_even(uint32_t w) noexcept { return std::bit_cast<float>(w << 16); }
inline float host_f32_odd(uint32_t w) noexcept { return std::bit_cast<float>(w & 0xFFFF0000u); }
inline float host_reduce_2chunks(float c0, float c1) noexcept {
    return host_add(host_add(0.0f, c0), host_add(0.0f, c1));
}
inline float host_accum_4words(float sm, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                               const float *x8) noexcept {
    sm = host_mac(sm, host_f32_even(w0), x8[0]);
    sm = host_mac(sm, host_f32_odd(w0),  x8[1]);
    sm = host_mac(sm, host_f32_even(w1), x8[2]);
    sm = host_mac(sm, host_f32_odd(w1),  x8[3]);
    sm = host_mac(sm, host_f32_even(w2), x8[4]);
    sm = host_mac(sm, host_f32_odd(w2),  x8[5]);
    sm = host_mac(sm, host_f32_even(w3), x8[6]);
    sm = host_mac(sm, host_f32_odd(w3),  x8[7]);
    return sm;
}
inline float host_sg_sum(const std::array<float, VL> &lane_acc) noexcept {
    std::array<float, VL> cur = lane_acc;
    std::array<float, VL> nxt{};
    for (int o = VL / 2; o > 0; o >>= 1) {
        for (int l = 0; l < VL; ++l) nxt[static_cast<size_t>(l)] = cur[static_cast<size_t>(l)] + cur[static_cast<size_t>(l ^ o)];
        cur = nxt;
    }
    return cur[0];
}
inline uint16_t host_bf_rn(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float host_bf_f(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}
inline void host_split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = host_bf_rn(x);
    const float r1 = x - host_bf_f(a);
    b = host_bf_rn(r1);
    c = host_bf_rn(r1 - host_bf_f(b));
}

} // namespace detail

// ---- Immutable Fail-Closed Plans -------------------------------------------------------------------------------

struct ModPeInput {
    const uint8_t *g = nullptr;
    size_t g_bytes = 0;
    const uint8_t *f = nullptr;
    size_t f_bytes = 0;
    const float *x = nullptr;
    int ldx = 0;
    size_t x_floats = 0;
    const float *cur = nullptr;
    size_t cur_floats = 0;
    const float *msg = nullptr;
    size_t msg_floats = 0;
    const float *w = nullptr;
    size_t w_floats = 0;
    uint16_t *pe = nullptr;
    size_t pe_u16 = 0;
    bool packed_verified = false;
};

struct PeSpec {
    ModPeInput m0{};
    ModPeInput m1{};
    ModPeInput m2{};
    int nt = 0;
    int mp = 0;
    float eps = 1e-6f;
};

class PlanPe {
  public:
    PlanPe() = delete;
    PlanPe(const PlanPe &) = default;
    PlanPe(PlanPe &&) = default;
    PlanPe &operator=(const PlanPe &) = delete;
    PlanPe &operator=(PlanPe &&) = delete;

    static PlanPe make(const PeSpec &s) {
        using namespace detail;
        require(s.nt >= 1 && s.nt <= MAX_TOK, "ctlnorm::PlanPe: nt out of range [1, 32]");
        require(mp_valid(s.mp), "ctlnorm::PlanPe: mp must be in {1, 2, 4, 8, 16, 32}");
        require(s.nt <= s.mp, "ctlnorm::PlanPe: nt exceeds mp");
        require(std::isfinite(s.eps) && s.eps >= 0.0f, "ctlnorm::PlanPe: eps must be finite and >= 0");

        const size_t vec_f = static_cast<size_t>(s.nt) * static_cast<size_t>(ROWS);
        const size_t vec_b = vec_f * sizeof(float);
        const size_t w_b = static_cast<size_t>(ROWS) * sizeof(float);
        const size_t pe_need_u16 = pe_span_u16(s.mp);
        const size_t pe_need_b = pe_need_u16 * sizeof(uint16_t);

        const ModPeInput *mods[NM_ATTN] = {&s.m0, &s.m1, &s.m2};
        std::array<ByteSpan, NM_ATTN * 6> rd{};
        std::array<ByteSpan, NM_ATTN> wr{};
        size_t nrd = 0u;

        for (int k = 0; k < NM_ATTN; ++k) {
            const ModPeInput &m = *mods[k];
            require(m.packed_verified, "ctlnorm::PlanPe: PACK16 second half not verified");
            require(aligned_ok(m.g, W_ALIGN) && aligned_ok(m.f, W_ALIGN),
                    "ctlnorm::PlanPe: g/f null or not 64-byte aligned");
            require(m.g_bytes >= F32_BYTES && m.f_bytes >= F32_BYTES,
                    "ctlnorm::PlanPe: g/f capacity < 589,824 bytes");
            require(no_addr_wrap(m.g, m.g_bytes) && no_addr_wrap(m.f, m.f_bytes),
                    "ctlnorm::PlanPe: g/f address wrap");

            require(aligned_ok(m.x, X_ALIGN), "ctlnorm::PlanPe: x null or not 16-byte aligned");
            require(m.ldx >= 0 && m.ldx <= (1 << 26), "ctlnorm::PlanPe: ldx out of range");
            if (s.nt > 1 && m.ldx != 0) {
                require(m.ldx >= COLS && (m.ldx % 4) == 0,
                        "ctlnorm::PlanPe: ldx must be 0 or a multiple of 4 >= 64");
            }
            size_t x_need_f = 0u, x_need_b = 0u, x_cap_b = 0u;
            require(mul_ok(static_cast<size_t>(s.nt - 1), static_cast<size_t>(m.ldx), x_need_f) &&
                        add_ok(x_need_f, static_cast<size_t>(COLS), x_need_f) &&
                        mul_ok(x_need_f, sizeof(float), x_need_b) &&
                        mul_ok(m.x_floats, sizeof(float), x_cap_b),
                    "ctlnorm::PlanPe: x size overflow");
            require(m.x_floats >= x_need_f, "ctlnorm::PlanPe: x_floats too small");
            require(no_addr_wrap(m.x, x_cap_b), "ctlnorm::PlanPe: x address wrap");

            require(aligned_ok(m.cur, alignof(float)) && aligned_ok(m.msg, alignof(float)),
                    "ctlnorm::PlanPe: cur/msg null or misaligned");
            size_t cur_cap_b = 0u, msg_cap_b = 0u;
            require(mul_ok(m.cur_floats, sizeof(float), cur_cap_b) &&
                        mul_ok(m.msg_floats, sizeof(float), msg_cap_b),
                    "ctlnorm::PlanPe: cur/msg size overflow");
            require(m.cur_floats >= vec_f && m.msg_floats >= vec_f,
                    "ctlnorm::PlanPe: cur/msg capacity < nt * 2304 floats");
            require(no_addr_wrap(m.cur, cur_cap_b) && no_addr_wrap(m.msg, msg_cap_b),
                    "ctlnorm::PlanPe: cur/msg address wrap");

            require(aligned_ok(m.w, alignof(float)), "ctlnorm::PlanPe: w null or misaligned");
            size_t w_cap_b = 0u;
            require(mul_ok(m.w_floats, sizeof(float), w_cap_b), "ctlnorm::PlanPe: w size overflow");
            require(m.w_floats >= static_cast<size_t>(ROWS), "ctlnorm::PlanPe: w_floats < 2304");
            require(no_addr_wrap(m.w, w_cap_b), "ctlnorm::PlanPe: w address wrap");

            require(aligned_ok(m.pe, PE_ALIGN), "ctlnorm::PlanPe: pe null or not 16-byte aligned");
            size_t pe_cap_b = 0u;
            require(mul_ok(m.pe_u16, sizeof(uint16_t), pe_cap_b), "ctlnorm::PlanPe: pe size overflow");
            require(m.pe_u16 >= pe_need_u16, "ctlnorm::PlanPe: pe_u16 < 3 * 2304 * mp");
            require(no_addr_wrap(m.pe, pe_cap_b), "ctlnorm::PlanPe: pe address wrap");

            rd[nrd++] = {m.g, F32_BYTES};
            rd[nrd++] = {m.f, F32_BYTES};
            rd[nrd++] = {m.x, x_need_b};
            rd[nrd++] = {m.cur, vec_b};
            rd[nrd++] = {m.msg, vec_b};
            rd[nrd++] = {m.w, w_b};
            wr[static_cast<size_t>(k)] = {m.pe, pe_need_b};
        }

        for (size_t a = 0; a < NM_ATTN; ++a) {
            for (size_t b = 0; b < nrd; ++b) {
                require(!spans_overlap(wr[a].ptr, wr[a].bytes, rd[b].ptr, rd[b].bytes),
                        "ctlnorm::PlanPe: pe output overlaps read buffer");
            }
            for (size_t b = a + 1u; b < NM_ATTN; ++b) {
                require(!spans_overlap(wr[a].ptr, wr[a].bytes, wr[b].ptr, wr[b].bytes),
                        "ctlnorm::PlanPe: two pe outputs overlap");
            }
        }

        return PlanPe(s);
    }

    const PeSpec &spec() const noexcept { return s_; }
    int tok1_groups() const noexcept { return NM_ATTN * s_.nt; }
    int tok2_pairs() const noexcept { return (s_.nt + 1) / 2; }
    int tok2_groups() const noexcept { return NM_ATTN * tok2_pairs(); }
    int tok4_quads() const noexcept { return (s_.nt + 3) / 4; }
    int tok4_groups() const noexcept { return NM_ATTN * tok4_quads(); }

  private:
    explicit PlanPe(const PeSpec &s) noexcept : s_(s) {}
    PeSpec s_;
};

struct FfnSpec {
    const uint8_t *g = nullptr;
    size_t g_bytes = 0;
    const uint8_t *f = nullptr;
    size_t f_bytes = 0;
    const float *x = nullptr;
    int ldx = 0;
    size_t x_floats = 0;
    const float *cur = nullptr;
    size_t cur_floats = 0;
    const float *msg = nullptr;
    size_t msg_floats = 0;
    const float *w = nullptr;
    size_t w_floats = 0;
    float *y = nullptr;
    int ldy = ROWS;
    size_t y_floats = 0;
    bool packed_verified = false;
    int nt = 0;
    float eps = 1e-6f;
};

class PlanFfn {
  public:
    PlanFfn() = delete;
    PlanFfn(const PlanFfn &) = default;
    PlanFfn(PlanFfn &&) = default;
    PlanFfn &operator=(const PlanFfn &) = delete;
    PlanFfn &operator=(PlanFfn &&) = delete;

    static PlanFfn make(const FfnSpec &s) {
        using namespace detail;
        require(s.nt >= 1 && s.nt <= MAX_TOK, "ctlnorm::PlanFfn: nt out of range [1, 32]");
        require(std::isfinite(s.eps) && s.eps >= 0.0f, "ctlnorm::PlanFfn: eps must be finite and >= 0");
        require(s.packed_verified, "ctlnorm::PlanFfn: PACK16 second half not verified");
        require(aligned_ok(s.g, W_ALIGN) && aligned_ok(s.f, W_ALIGN),
                "ctlnorm::PlanFfn: g/f null or not 64-byte aligned");
        require(s.g_bytes >= F32_BYTES && s.f_bytes >= F32_BYTES,
                "ctlnorm::PlanFfn: g/f capacity < 589,824 bytes");
        require(no_addr_wrap(s.g, s.g_bytes) && no_addr_wrap(s.f, s.f_bytes),
                "ctlnorm::PlanFfn: g/f address wrap");

        require(aligned_ok(s.x, X_ALIGN), "ctlnorm::PlanFfn: x null or not 16-byte aligned");
        require(s.ldx >= 0 && s.ldx <= (1 << 26), "ctlnorm::PlanFfn: ldx out of range");
        if (s.nt > 1 && s.ldx != 0) {
            require(s.ldx >= COLS && (s.ldx % 4) == 0,
                    "ctlnorm::PlanFfn: ldx must be 0 or a multiple of 4 >= 64");
        }
        size_t x_need_f = 0u, x_need_b = 0u, x_cap_b = 0u;
        require(mul_ok(static_cast<size_t>(s.nt - 1), static_cast<size_t>(s.ldx), x_need_f) &&
                    add_ok(x_need_f, static_cast<size_t>(COLS), x_need_f) &&
                    mul_ok(x_need_f, sizeof(float), x_need_b) &&
                    mul_ok(s.x_floats, sizeof(float), x_cap_b),
                "ctlnorm::PlanFfn: x size overflow");
        require(s.x_floats >= x_need_f, "ctlnorm::PlanFfn: x_floats too small");
        require(no_addr_wrap(s.x, x_cap_b), "ctlnorm::PlanFfn: x address wrap");

        const size_t vec_f = static_cast<size_t>(s.nt) * static_cast<size_t>(ROWS);
        const size_t vec_b = vec_f * sizeof(float);
        const size_t w_b = static_cast<size_t>(ROWS) * sizeof(float);

        require(aligned_ok(s.cur, alignof(float)) && aligned_ok(s.msg, alignof(float)),
                "ctlnorm::PlanFfn: cur/msg null or misaligned");
        size_t cur_cap_b = 0u, msg_cap_b = 0u;
        require(mul_ok(s.cur_floats, sizeof(float), cur_cap_b) &&
                    mul_ok(s.msg_floats, sizeof(float), msg_cap_b),
                "ctlnorm::PlanFfn: cur/msg size overflow");
        require(s.cur_floats >= vec_f && s.msg_floats >= vec_f,
                "ctlnorm::PlanFfn: cur/msg capacity < nt * 2304 floats");
        require(no_addr_wrap(s.cur, cur_cap_b) && no_addr_wrap(s.msg, msg_cap_b),
                "ctlnorm::PlanFfn: cur/msg address wrap");

        require(aligned_ok(s.w, alignof(float)), "ctlnorm::PlanFfn: w null or misaligned");
        size_t w_cap_b = 0u;
        require(mul_ok(s.w_floats, sizeof(float), w_cap_b), "ctlnorm::PlanFfn: w size overflow");
        require(s.w_floats >= static_cast<size_t>(ROWS), "ctlnorm::PlanFfn: w_floats < 2304");
        require(no_addr_wrap(s.w, w_cap_b), "ctlnorm::PlanFfn: w address wrap");

        require(aligned_ok(s.y, alignof(float)), "ctlnorm::PlanFfn: y null or misaligned");
        require(s.ldy >= ROWS && s.ldy <= (1 << 26), "ctlnorm::PlanFfn: ldy out of range");
        size_t y_need_f = 0u, y_need_b = 0u, y_cap_b = 0u;
        require(mul_ok(static_cast<size_t>(s.nt - 1), static_cast<size_t>(s.ldy), y_need_f) &&
                    add_ok(y_need_f, static_cast<size_t>(ROWS), y_need_f) &&
                    mul_ok(y_need_f, sizeof(float), y_need_b) &&
                    mul_ok(s.y_floats, sizeof(float), y_cap_b),
                "ctlnorm::PlanFfn: y size overflow");
        require(s.y_floats >= y_need_f, "ctlnorm::PlanFfn: y_floats too small");
        require(no_addr_wrap(s.y, y_cap_b), "ctlnorm::PlanFfn: y address wrap");

        // Exact in-place y == cur (with ldy == ROWS) is data-race-free because all cur reads
        // complete before wg_sum_1bar's WG barrier and all y writes occur after. Reject all other overlaps.
        const bool exact_inplace_cur = (static_cast<const void *>(s.y) == static_cast<const void *>(s.cur) &&
                                        s.ldy == ROWS);
        if (!exact_inplace_cur) {
            require(!spans_overlap(s.y, y_need_b, s.cur, vec_b),
                    "ctlnorm::PlanFfn: y partially overlaps cur");
        }
        require(!spans_overlap(s.y, y_need_b, s.g, F32_BYTES), "ctlnorm::PlanFfn: y overlaps g");
        require(!spans_overlap(s.y, y_need_b, s.f, F32_BYTES), "ctlnorm::PlanFfn: y overlaps f");
        require(!spans_overlap(s.y, y_need_b, s.x, x_need_b), "ctlnorm::PlanFfn: y overlaps x");
        require(!spans_overlap(s.y, y_need_b, s.msg, vec_b), "ctlnorm::PlanFfn: y overlaps msg");
        require(!spans_overlap(s.y, y_need_b, s.w, w_b), "ctlnorm::PlanFfn: y overlaps w");

        return PlanFfn(s);
    }

    const FfnSpec &spec() const noexcept { return s_; }
    int groups() const noexcept { return s_.nt; }

  private:
    explicit PlanFfn(const FfnSpec &s) noexcept : s_(s) {}
    FfnSpec s_;
};

static_assert(!std::is_default_constructible_v<PlanPe>, "PlanPe must not be default-constructible");
static_assert(!std::is_copy_assignable_v<PlanPe>, "PlanPe must be immutable");
static_assert(!std::is_default_constructible_v<PlanFfn>, "PlanFfn must not be default-constructible");
static_assert(!std::is_copy_assignable_v<PlanFfn>, "PlanFfn must be immutable");

// ---- Pure-Host Reference ---------------------------------------------------------------------------------------

namespace host_ref {

inline float eval_ctl_elem(const uint32_t *g_pack, const uint32_t *f_pack, const float *xt,
                           const float *cur_t, const float *msg_t, int r) noexcept {
    auto dot = [&](const uint32_t *Wp) -> float {
        const uint32_t *wr = Wp + pack_index(r, 0);
        float c0 = 0.0f, c1 = 0.0f;
        for (int q = 0; q < 4; ++q) {
            const uint32_t *pq = wr + static_cast<size_t>(VL * 4 * q);
            c0 = detail::host_accum_4words(c0, pq[0], pq[VL], pq[2 * VL], pq[3 * VL], xt + static_cast<size_t>(8 * q));
        }
        for (int q = 0; q < 4; ++q) {
            const uint32_t *pq = wr + static_cast<size_t>(VL * (16 + 4 * q));
            c1 = detail::host_accum_4words(c1, pq[0], pq[VL], pq[2 * VL], pq[3 * VL], xt + static_cast<size_t>(32 + 8 * q));
        }
        return detail::host_reduce_2chunks(c0, c1);
    };
    const float gv = dot(g_pack);
    const float fv = dot(f_pack);
    const float fo = std::tanh(fv);
    const float ga = std::tanh(gv);
    const float c = detail::host_add(detail::host_mul(fo, -1.0f), 1.0f);
    return detail::host_add(detail::host_mul(c, cur_t[r]), detail::host_mul(ga, msg_t[r]));
}

inline void eval_pe(const PlanPe &plan) noexcept {
    const PeSpec &s = plan.spec();
    const ModPeInput *mods[NM_ATTN] = {&s.m0, &s.m1, &s.m2};
    const size_t ps = pe_plane(s.mp);

    for (int k = 0; k < NM_ATTN; ++k) {
        const ModPeInput &m = *mods[k];
        const uint32_t *gp = reinterpret_cast<const uint32_t *>(m.g) + PACK_OFFSET_WORDS;
        const uint32_t *fp = reinterpret_cast<const uint32_t *>(m.f) + PACK_OFFSET_WORDS;

        for (int t = 0; t < s.nt; ++t) {
            const float *xt = m.x + static_cast<size_t>(t) * static_cast<size_t>(m.ldx);
            const float *cur_t = m.cur + static_cast<size_t>(t) * static_cast<size_t>(ROWS);
            const float *msg_t = m.msg + static_cast<size_t>(t) * static_cast<size_t>(ROWS);

            std::array<float, ROWS> yv{};
            std::array<float, NSG> sg_tot{};
            for (int sid = 0; sid < NSG; ++sid) {
                std::array<float, VL> lane_s{};
                for (int ln = 0; ln < VL; ++ln) {
                    const int l = sid * VL + ln;
                    float acc = 0.0f;
                    for (int u = 0; u < MV; ++u) {
                        const int r = l + NORM_WG * u;
                        const float v = eval_ctl_elem(gp, fp, xt, cur_t, msg_t, r);
                        yv[static_cast<size_t>(r)] = v;
                        acc = detail::host_mac(acc, v, v);
                    }
                    lane_s[static_cast<size_t>(ln)] = acc;
                }
                sg_tot[static_cast<size_t>(sid)] = detail::host_sg_sum(lane_s);
            }
            float tot = 0.0f;
            for (int sid = 0; sid < NSG; ++sid) tot += sg_tot[static_cast<size_t>(sid)];
            const float scale = 1.0f / std::sqrt(tot / static_cast<float>(ROWS) + s.eps);

            for (int r = 0; r < ROWS; ++r) {
                const float v = (yv[static_cast<size_t>(r)] * scale) * m.w[r];
                uint16_t a, b, c;
                detail::host_split3(v, a, b, c);
                const size_t o = ink::pe_index(s.mp, t, r);
                m.pe[o] = a;
                m.pe[o + ps] = b;
                m.pe[o + 2u * ps] = c;
                if (t == 0 && s.nt < s.mp) {
                    for (int up = s.nt; up < s.mp; ++up) {
                        const size_t z = ink::pe_index(s.mp, up, r);
                        m.pe[z] = 0u;
                        m.pe[z + ps] = 0u;
                        m.pe[z + 2u * ps] = 0u;
                    }
                }
            }
        }
    }
}

inline void eval_ffn(const PlanFfn &plan) noexcept {
    const FfnSpec &s = plan.spec();
    const uint32_t *gp = reinterpret_cast<const uint32_t *>(s.g) + PACK_OFFSET_WORDS;
    const uint32_t *fp = reinterpret_cast<const uint32_t *>(s.f) + PACK_OFFSET_WORDS;

    for (int t = 0; t < s.nt; ++t) {
        const float *xt = s.x + static_cast<size_t>(t) * static_cast<size_t>(s.ldx);
        const float *cur_t = s.cur + static_cast<size_t>(t) * static_cast<size_t>(ROWS);
        const float *msg_t = s.msg + static_cast<size_t>(t) * static_cast<size_t>(ROWS);
        float *y_t = s.y + static_cast<size_t>(t) * static_cast<size_t>(s.ldy);

        std::array<float, ROWS> yv{};
        std::array<float, NSG> sg_tot{};
        for (int sid = 0; sid < NSG; ++sid) {
            std::array<float, VL> lane_s{};
            for (int ln = 0; ln < VL; ++ln) {
                const int l = sid * VL + ln;
                float acc = 0.0f;
                for (int u = 0; u < MV; ++u) {
                    const int r = l + NORM_WG * u;
                    const float v = eval_ctl_elem(gp, fp, xt, cur_t, msg_t, r);
                    yv[static_cast<size_t>(r)] = v;
                    acc = detail::host_mac(acc, v, v);
                }
                lane_s[static_cast<size_t>(ln)] = acc;
            }
            sg_tot[static_cast<size_t>(sid)] = detail::host_sg_sum(lane_s);
        }
        float tot = 0.0f;
        for (int sid = 0; sid < NSG; ++sid) tot += sg_tot[static_cast<size_t>(sid)];
        const float scale = 1.0f / std::sqrt(tot / static_cast<float>(ROWS) + s.eps);

        for (int r = 0; r < ROWS; ++r) {
            y_t[r] = (yv[static_cast<size_t>(r)] * scale) * s.w[r];
        }
    }
}

} // namespace host_ref

// ---- SYCL Device Kernels (0 B priv, 0 B spill, grf_size<128>, 1 barrier) ---------------------------------------

#ifndef INK_CTLNORM_HOST_ONLY

static_assert(PACK_OFFSET == ink::ctl64::PACK_OFFSET && F32_BYTES == ink::ctl64::F32_BYTES,
              "ink::ctlnorm PACK_OFFSET mismatch with ink::ctl64");
static_assert(VL == ink::SG, "ink::ctlnorm VL must equal ink::SG");

namespace detail {

[[gnu::always_inline]] inline float reduce_2chunks_dev(float c0, float c1) noexcept {
    return (0.0f + c0) + (0.0f + c1);
}

[[gnu::always_inline]] inline float accum_4words_dev(
    float sm, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const float *x8) noexcept {
    using V4 = sycl::vec<float, 4>;
    V4 va, vb;
    std::memcpy(&va, x8, sizeof(va));
    std::memcpy(&vb, x8 + 4, sizeof(vb));
    sm = ink::mac(sm, ink::cert::f32_even_from_pair(w0), va[0]);
    sm = ink::mac(sm, ink::cert::f32_odd_from_pair(w0),  va[1]);
    sm = ink::mac(sm, ink::cert::f32_even_from_pair(w1), va[2]);
    sm = ink::mac(sm, ink::cert::f32_odd_from_pair(w1),  va[3]);
    sm = ink::mac(sm, ink::cert::f32_even_from_pair(w2), vb[0]);
    sm = ink::mac(sm, ink::cert::f32_odd_from_pair(w2),  vb[1]);
    sm = ink::mac(sm, ink::cert::f32_even_from_pair(w3), vb[2]);
    sm = ink::mac(sm, ink::cert::f32_odd_from_pair(w3),  vb[3]);
    return sm;
}

// Compute both gain & forget dots for 1 token, sharing 16-byte aligned vec4 xt loads, overlapping cur/msg loads
// with the matvec, and issuing 8 coalesced PACK16 weight loads in flight per q step.
[[gnu::always_inline]] inline float eval_ctl_row_t1(
    const uint32_t *Ap, const uint32_t *Bp, const float *xt,
    const float *cur_t, const float *msg_t, int r) noexcept {
    using V4 = sycl::vec<float, 4>;
    const float cur_v = cur_t[r];
    const float msg_v = msg_t[r];
    float cg0 = 0.0f, cg1 = 0.0f;
    float cf0 = 0.0f, cf1 = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t woff = static_cast<size_t>(VL * 4 * q);
        const uint32_t *pg = Ap + woff;
        const uint32_t *pf = Bp + woff;
        const uint32_t wg0 = pg[0], wg1 = pg[VL], wg2 = pg[2 * VL], wg3 = pg[3 * VL];
        const uint32_t wf0 = pf[0], wf1 = pf[VL], wf2 = pf[2 * VL], wf3 = pf[3 * VL];
        const float *x8 = xt + static_cast<size_t>(8 * q);
        V4 va, vb;
        std::memcpy(&va, x8, sizeof(va));
        std::memcpy(&vb, x8 + 4, sizeof(vb));
        cg0 = ink::mac(cg0, ink::cert::f32_even_from_pair(wg0), va[0]);
        cg0 = ink::mac(cg0, ink::cert::f32_odd_from_pair(wg0),  va[1]);
        cg0 = ink::mac(cg0, ink::cert::f32_even_from_pair(wg1), va[2]);
        cg0 = ink::mac(cg0, ink::cert::f32_odd_from_pair(wg1),  va[3]);
        cg0 = ink::mac(cg0, ink::cert::f32_even_from_pair(wg2), vb[0]);
        cg0 = ink::mac(cg0, ink::cert::f32_odd_from_pair(wg2),  vb[1]);
        cg0 = ink::mac(cg0, ink::cert::f32_even_from_pair(wg3), vb[2]);
        cg0 = ink::mac(cg0, ink::cert::f32_odd_from_pair(wg3),  vb[3]);
        cf0 = ink::mac(cf0, ink::cert::f32_even_from_pair(wf0), va[0]);
        cf0 = ink::mac(cf0, ink::cert::f32_odd_from_pair(wf0),  va[1]);
        cf0 = ink::mac(cf0, ink::cert::f32_even_from_pair(wf1), va[2]);
        cf0 = ink::mac(cf0, ink::cert::f32_odd_from_pair(wf1),  va[3]);
        cf0 = ink::mac(cf0, ink::cert::f32_even_from_pair(wf2), vb[0]);
        cf0 = ink::mac(cf0, ink::cert::f32_odd_from_pair(wf2),  vb[1]);
        cf0 = ink::mac(cf0, ink::cert::f32_even_from_pair(wf3), vb[2]);
        cf0 = ink::mac(cf0, ink::cert::f32_odd_from_pair(wf3),  vb[3]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t woff = static_cast<size_t>(VL * (16 + 4 * q));
        const uint32_t *pg = Ap + woff;
        const uint32_t *pf = Bp + woff;
        const uint32_t wg0 = pg[0], wg1 = pg[VL], wg2 = pg[2 * VL], wg3 = pg[3 * VL];
        const uint32_t wf0 = pf[0], wf1 = pf[VL], wf2 = pf[2 * VL], wf3 = pf[3 * VL];
        const float *x8 = xt + static_cast<size_t>(32 + 8 * q);
        V4 va, vb;
        std::memcpy(&va, x8, sizeof(va));
        std::memcpy(&vb, x8 + 4, sizeof(vb));
        cg1 = ink::mac(cg1, ink::cert::f32_even_from_pair(wg0), va[0]);
        cg1 = ink::mac(cg1, ink::cert::f32_odd_from_pair(wg0),  va[1]);
        cg1 = ink::mac(cg1, ink::cert::f32_even_from_pair(wg1), va[2]);
        cg1 = ink::mac(cg1, ink::cert::f32_odd_from_pair(wg1),  va[3]);
        cg1 = ink::mac(cg1, ink::cert::f32_even_from_pair(wg2), vb[0]);
        cg1 = ink::mac(cg1, ink::cert::f32_odd_from_pair(wg2),  vb[1]);
        cg1 = ink::mac(cg1, ink::cert::f32_even_from_pair(wg3), vb[2]);
        cg1 = ink::mac(cg1, ink::cert::f32_odd_from_pair(wg3),  vb[3]);
        cf1 = ink::mac(cf1, ink::cert::f32_even_from_pair(wf0), va[0]);
        cf1 = ink::mac(cf1, ink::cert::f32_odd_from_pair(wf0),  va[1]);
        cf1 = ink::mac(cf1, ink::cert::f32_even_from_pair(wf1), va[2]);
        cf1 = ink::mac(cf1, ink::cert::f32_odd_from_pair(wf1),  va[3]);
        cf1 = ink::mac(cf1, ink::cert::f32_even_from_pair(wf2), vb[0]);
        cf1 = ink::mac(cf1, ink::cert::f32_odd_from_pair(wf2),  vb[1]);
        cf1 = ink::mac(cf1, ink::cert::f32_even_from_pair(wf3), vb[2]);
        cf1 = ink::mac(cf1, ink::cert::f32_odd_from_pair(wf3),  vb[3]);
    }
    const float gv = reduce_2chunks_dev(cg0, cg1);
    const float fv = reduce_2chunks_dev(cf0, cf1);
    const float fo = sycl::tanh(fv);
    const float ga = sycl::tanh(gv);
    return (fo * -1.0f + 1.0f) * cur_v + ga * msg_v;
}

// Compute 1 matrix dot for 2 tokens (xt0, xt1), reusing every loaded PACK16 weight word twice in registers.
[[gnu::always_inline]] inline void dot_mat_t2(
    const uint32_t *Wp, const float *xt0, const float *xt1,
    float &out0, float &out1) noexcept {
    float c0_0 = 0.0f, c1_0 = 0.0f;
    float c0_1 = 0.0f, c1_1 = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t *pq = Wp + static_cast<size_t>(VL * 4 * q);
        const uint32_t w0 = pq[0];
        const uint32_t w1 = pq[VL];
        const uint32_t w2 = pq[2 * VL];
        const uint32_t w3 = pq[3 * VL];
        const size_t xoff = static_cast<size_t>(8 * q);
        c0_0 = accum_4words_dev(c0_0, w0, w1, w2, w3, xt0 + xoff);
        c0_1 = accum_4words_dev(c0_1, w0, w1, w2, w3, xt1 + xoff);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t *pq = Wp + static_cast<size_t>(VL * (16 + 4 * q));
        const uint32_t w0 = pq[0];
        const uint32_t w1 = pq[VL];
        const uint32_t w2 = pq[2 * VL];
        const uint32_t w3 = pq[3 * VL];
        const size_t xoff = static_cast<size_t>(32 + 8 * q);
        c1_0 = accum_4words_dev(c1_0, w0, w1, w2, w3, xt0 + xoff);
        c1_1 = accum_4words_dev(c1_1, w0, w1, w2, w3, xt1 + xoff);
    }
    out0 = reduce_2chunks_dev(c0_0, c1_0);
    out1 = reduce_2chunks_dev(c0_1, c1_1);
}

[[gnu::always_inline]] inline void eval_ctl_row_t2(
    const uint32_t *Ap, const uint32_t *Bp,
    const float *xt0, const float *xt1,
    const float *cur0, const float *msg0,
    const float *cur1, const float *msg1,
    bool has_t1, int r, float &yv0, float &yv1) noexcept {
    float gv0 = 0.0f, gv1 = 0.0f;
    float fv0 = 0.0f, fv1 = 0.0f;
    dot_mat_t2(Ap, xt0, xt1, gv0, gv1);
    dot_mat_t2(Bp, xt0, xt1, fv0, fv1);
    {
        const float c0 = cur0[r];
        const float m0 = msg0[r];
        const float fo0 = sycl::tanh(fv0);
        const float ga0 = sycl::tanh(gv0);
        yv0 = (fo0 * -1.0f + 1.0f) * c0 + ga0 * m0;
    }
    if (has_t1) {
        const float c1 = cur1[r];
        const float m1 = msg1[r];
        const float fo1 = sycl::tanh(fv1);
        const float ga1 = sycl::tanh(gv1);
        yv1 = (fo1 * -1.0f + 1.0f) * c1 + ga1 * m1;
    } else {
        yv1 = 0.0f;
    }
}

// Compute 1 matrix dot for 4 tokens (xt0..xt3), reusing every loaded PACK16 weight word 4x in registers.
[[gnu::always_inline]] inline void dot_mat_t4(
    const uint32_t *Wp,
    const float *xt0, const float *xt1, const float *xt2, const float *xt3,
    float &out0, float &out1, float &out2, float &out3) noexcept {
    float c0_0 = 0.0f, c1_0 = 0.0f;
    float c0_1 = 0.0f, c1_1 = 0.0f;
    float c0_2 = 0.0f, c1_2 = 0.0f;
    float c0_3 = 0.0f, c1_3 = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t *pq = Wp + static_cast<size_t>(VL * 4 * q);
        const uint32_t w0 = pq[0];
        const uint32_t w1 = pq[VL];
        const uint32_t w2 = pq[2 * VL];
        const uint32_t w3 = pq[3 * VL];
        const size_t xoff = static_cast<size_t>(8 * q);
        c0_0 = accum_4words_dev(c0_0, w0, w1, w2, w3, xt0 + xoff);
        c0_1 = accum_4words_dev(c0_1, w0, w1, w2, w3, xt1 + xoff);
        c0_2 = accum_4words_dev(c0_2, w0, w1, w2, w3, xt2 + xoff);
        c0_3 = accum_4words_dev(c0_3, w0, w1, w2, w3, xt3 + xoff);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t *pq = Wp + static_cast<size_t>(VL * (16 + 4 * q));
        const uint32_t w0 = pq[0];
        const uint32_t w1 = pq[VL];
        const uint32_t w2 = pq[2 * VL];
        const uint32_t w3 = pq[3 * VL];
        const size_t xoff = static_cast<size_t>(32 + 8 * q);
        c1_0 = accum_4words_dev(c1_0, w0, w1, w2, w3, xt0 + xoff);
        c1_1 = accum_4words_dev(c1_1, w0, w1, w2, w3, xt1 + xoff);
        c1_2 = accum_4words_dev(c1_2, w0, w1, w2, w3, xt2 + xoff);
        c1_3 = accum_4words_dev(c1_3, w0, w1, w2, w3, xt3 + xoff);
    }
    out0 = reduce_2chunks_dev(c0_0, c1_0);
    out1 = reduce_2chunks_dev(c0_1, c1_1);
    out2 = reduce_2chunks_dev(c0_2, c1_2);
    out3 = reduce_2chunks_dev(c0_3, c1_3);
}

[[gnu::always_inline]] inline void eval_ctl_row_t4(
    const uint32_t *Ap, const uint32_t *Bp,
    const float *xt0, const float *xt1, const float *xt2, const float *xt3,
    const float *cur0, const float *msg0,
    const float *cur1, const float *msg1,
    const float *cur2, const float *msg2,
    const float *cur3, const float *msg3,
    bool has_t1, bool has_t2, bool has_t3, int r,
    float &yv0, float &yv1, float &yv2, float &yv3) noexcept {
    float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
    float fv0 = 0.0f, fv1 = 0.0f, fv2 = 0.0f, fv3 = 0.0f;
    dot_mat_t4(Ap, xt0, xt1, xt2, xt3, gv0, gv1, gv2, gv3);
    dot_mat_t4(Bp, xt0, xt1, xt2, xt3, fv0, fv1, fv2, fv3);
    {
        const float fo = sycl::tanh(fv0), ga = sycl::tanh(gv0);
        yv0 = (fo * -1.0f + 1.0f) * cur0[r] + ga * msg0[r];
    }
    if (has_t1) {
        const float fo = sycl::tanh(fv1), ga = sycl::tanh(gv1);
        yv1 = (fo * -1.0f + 1.0f) * cur1[r] + ga * msg1[r];
    } else {
        yv1 = 0.0f;
    }
    if (has_t2) {
        const float fo = sycl::tanh(fv2), ga = sycl::tanh(gv2);
        yv2 = (fo * -1.0f + 1.0f) * cur2[r] + ga * msg2[r];
    } else {
        yv2 = 0.0f;
    }
    if (has_t3) {
        const float fo = sycl::tanh(fv3), ga = sycl::tanh(gv3);
        yv3 = (fo * -1.0f + 1.0f) * cur3[r] + ga * msg3[r];
    } else {
        yv3 = 0.0f;
    }
}

[[gnu::always_inline]] inline float wg_sum_1bar(sycl::nd_item<1> it, float s, float *slm) noexcept {
    const auto sg = it.get_sub_group();
    const float sg_tot = ink::sg_sum(sg, s);
    const int sid = static_cast<int>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0u) slm[sid] = sg_tot;
    sycl::group_barrier(it.get_group());
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < NSG; ++i) tot += slm[i];
    return tot;
}

[[gnu::always_inline]] inline void wg_sum_1bar_pair(
    sycl::nd_item<1> it, float s0, float s1, float *slm, float &tot0, float &tot1) noexcept {
    const auto sg = it.get_sub_group();
    const float sg0 = ink::sg_sum(sg, s0);
    const float sg1 = ink::sg_sum(sg, s1);
    const int sid = static_cast<int>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0u) {
        slm[sid] = sg0;
        slm[NSG + sid] = sg1;
    }
    sycl::group_barrier(it.get_group());
    float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
    for (int i = 0; i < NSG; ++i) t0 += slm[i];
#pragma unroll
    for (int i = 0; i < NSG; ++i) t1 += slm[NSG + i];
    tot0 = t0;
    tot1 = t1;
}

[[gnu::always_inline]] inline void pe_put_row(
    uint16_t *pe, int mp, int m, int t, int row_blk, int lane, float v) noexcept {
    const size_t ps = pe_plane(mp);
    const size_t o = (static_cast<size_t>(row_blk) * static_cast<size_t>(mp) + static_cast<size_t>(t)) * 16u +
                     static_cast<size_t>(lane);
    uint16_t a, b, c;
    ink::split3(v, a, b, c);
    pe[o] = a;
    pe[o + ps] = b;
    pe[o + 2u * ps] = c;
    if (t == 0 && m < mp) {
        for (int up = m; up < mp; ++up) {
            const size_t z = (static_cast<size_t>(row_blk) * static_cast<size_t>(mp) + static_cast<size_t>(up)) * 16u +
                             static_cast<size_t>(lane);
            pe[z] = 0u;
            pe[z + ps] = 0u;
            pe[z + 2u * ps] = 0u;
        }
    }
}

} // namespace detail

// ---- Kernel 1: Fused 3-module Attention CtlOut + RMSNorm + PE Split (TOK1, SLICES in {1, 3}) -------------------
//   SLICES=1: WG=256 (16 SG16s), 9 rows/thread rolled via 9.1 KiB SLM, ONLY 1 barrier, fits 4 WGs/Xe2-core.
//   SLICES=3: WG=768 (48 SG16s), 3 rows/thread rolled via 9.1 KiB SLM, 2 barriers, 3x SGs/WG for small grids.

template <int SLICES = 3>
struct CtlOutNormPeTok1K {
    static_assert(SLICES == 1 || SLICES == 3, "ctlnorm: SLICES must be 1 or 3");
    static constexpr int RPT = MV / SLICES; // 9 or 3

    const uint8_t *g0, *g1, *g2;
    const uint8_t *f0, *f1, *f2;
    const float *x0, *x1, *x2;
    const float *cur0, *cur1, *cur2;
    const float *msg0, *msg1, *msg2;
    const float *w0, *w1, *w2;
    uint16_t *pe0, *pe1, *pe2;
    int ldx0, ldx1, ldx2;
    int nt;
    int mp;
    float eps;
    sycl::local_accessor<float, 1> slm; // [ROWS + NSG = 2320] floats = 9,280 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<VL>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int mod = g / nt;
        const int tok = g % nt;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sub = (SLICES == 1) ? 0 : (lid >> 8);
        const int l = lid & 255;
        const int sid = l >> 4;
        const int lane = l & 15;

        const uint8_t *mg = (mod == 0) ? g0 : ((mod == 1) ? g1 : g2);
        const uint8_t *mf = (mod == 0) ? f0 : ((mod == 1) ? f1 : f2);
        const float *mx = (mod == 0) ? x0 : ((mod == 1) ? x1 : x2);
        const float *mcur = (mod == 0) ? cur0 : ((mod == 1) ? cur1 : cur2);
        const float *mmsg = (mod == 0) ? msg0 : ((mod == 1) ? msg1 : msg2);
        const float *mw = (mod == 0) ? w0 : ((mod == 1) ? w1 : w2);
        uint16_t *mpe = (mod == 0) ? pe0 : ((mod == 1) ? pe1 : pe2);
        const int mldx = (mod == 0) ? ldx0 : ((mod == 1) ? ldx1 : ldx2);

        const size_t pbase = PACK_OFFSET_WORDS + static_cast<size_t>(sid) * 512u + static_cast<size_t>(lane);
        const uint32_t *Ap0 = ink::gptr(reinterpret_cast<const uint32_t *>(mg)) + pbase;
        const uint32_t *Bp0 = ink::gptr(reinterpret_cast<const uint32_t *>(mf)) + pbase;
        const float *xt = ink::gptr(mx) + static_cast<size_t>(tok) * static_cast<size_t>(mldx);
        const float *cur_t = ink::gptr(mcur) + static_cast<size_t>(tok) * static_cast<size_t>(ROWS);
        const float *msg_t = ink::gptr(mmsg) + static_cast<size_t>(tok) * static_cast<size_t>(ROWS);
        const float *w = ink::gptr(mw);
        uint16_t *pe = ink::gptr(mpe);

        if constexpr (SLICES == 1) {
            float s = 0.0f;
#pragma clang loop unroll(disable)
            for (int u = 0; u < MV; ++u) {
                const size_t woff = static_cast<size_t>(u) * ROW_BLK_WORDS;
                const int r = l + u * NORM_WG;
                const float yv = detail::eval_ctl_row_t1(Ap0 + woff, Bp0 + woff, xt, cur_t, msg_t, r);
                slm[r] = yv;
                s = ink::mac(s, yv, yv);
            }
            const float tot = detail::wg_sum_1bar(it, s, &slm[ROWS]);
            const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(ROWS) + eps);
#pragma clang loop unroll(disable)
            for (int u = 0; u < MV; ++u) {
                const int r = l + u * NORM_WG;
                const float v = (slm[r] * scale) * w[r];
                detail::pe_put_row(pe, mp, nt, tok, sid + u * NSG, lane, v);
            }
        } else {
            const int u0 = sub * RPT;
#pragma clang loop unroll(disable)
            for (int j = 0; j < RPT; ++j) {
                const int u = u0 + j;
                const size_t woff = static_cast<size_t>(u) * ROW_BLK_WORDS;
                const int r = l + u * NORM_WG;
                slm[r] = detail::eval_ctl_row_t1(Ap0 + woff, Bp0 + woff, xt, cur_t, msg_t, r);
            }
            sycl::group_barrier(it.get_group());

            if (sub == 0) {
                float s = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const float yv = slm[l + u * NORM_WG];
                    s = ink::mac(s, yv, yv);
                }
                const auto sg = it.get_sub_group();
                const float sg_tot = ink::sg_sum(sg, s);
                if (lane == 0) slm[ROWS + sid] = sg_tot;
            }
            sycl::group_barrier(it.get_group());

            const float wu0 = w[l + (u0 + 0) * NORM_WG];
            const float wu1 = w[l + (u0 + 1) * NORM_WG];
            const float wu2 = w[l + (u0 + 2) * NORM_WG];
            float tot = 0.0f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) tot += slm[ROWS + i];
            const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(ROWS) + eps);

            detail::pe_put_row(pe, mp, nt, tok, sid + (u0 + 0) * NSG, lane, (slm[l + (u0 + 0) * NORM_WG] * scale) * wu0);
            detail::pe_put_row(pe, mp, nt, tok, sid + (u0 + 1) * NSG, lane, (slm[l + (u0 + 1) * NORM_WG] * scale) * wu1);
            detail::pe_put_row(pe, mp, nt, tok, sid + (u0 + 2) * NSG, lane, (slm[l + (u0 + 2) * NORM_WG] * scale) * wu2);
        }
    }
};

// ---- Kernel 2: Fused 3-module Attention CtlOut + RMSNorm + PE Split (TOK2, SLICES in {1, 3}) -------------------

template <int SLICES = 3>
struct CtlOutNormPeTok2K {
    static_assert(SLICES == 1 || SLICES == 3, "ctlnorm: SLICES must be 1 or 3");
    static constexpr int RPT = MV / SLICES;

    const uint8_t *g0, *g1, *g2;
    const uint8_t *f0, *f1, *f2;
    const float *x0, *x1, *x2;
    const float *cur0, *cur1, *cur2;
    const float *msg0, *msg1, *msg2;
    const float *w0, *w1, *w2;
    uint16_t *pe0, *pe1, *pe2;
    int ldx0, ldx1, ldx2;
    int nt;
    int mp;
    float eps;
    sycl::local_accessor<float, 1> slm; // [2 * ROWS + 2 * NSG = 4640] floats = 18,560 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<VL>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int npairs = (nt + 1) >> 1;
        const int g = static_cast<int>(it.get_group(0));
        const int mod = g / npairs;
        const int tp = g % npairs;
        const int t0 = tp << 1;
        const int t1 = t0 + 1;
        const bool has_t1 = (t1 < nt);
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sub = (SLICES == 1) ? 0 : (lid >> 8);
        const int l = lid & 255;
        const int sid = l >> 4;
        const int lane = l & 15;

        const uint8_t *mg = (mod == 0) ? g0 : ((mod == 1) ? g1 : g2);
        const uint8_t *mf = (mod == 0) ? f0 : ((mod == 1) ? f1 : f2);
        const float *mx = (mod == 0) ? x0 : ((mod == 1) ? x1 : x2);
        const float *mcur = (mod == 0) ? cur0 : ((mod == 1) ? cur1 : cur2);
        const float *mmsg = (mod == 0) ? msg0 : ((mod == 1) ? msg1 : msg2);
        const float *mw = (mod == 0) ? w0 : ((mod == 1) ? w1 : w2);
        uint16_t *mpe = (mod == 0) ? pe0 : ((mod == 1) ? pe1 : pe2);
        const int mldx = (mod == 0) ? ldx0 : ((mod == 1) ? ldx1 : ldx2);

        const size_t pbase = PACK_OFFSET_WORDS + static_cast<size_t>(sid) * 512u + static_cast<size_t>(lane);
        const uint32_t *Ap0 = ink::gptr(reinterpret_cast<const uint32_t *>(mg)) + pbase;
        const uint32_t *Bp0 = ink::gptr(reinterpret_cast<const uint32_t *>(mf)) + pbase;
        const float *xt_base = ink::gptr(mx);
        const float *xt0 = xt_base + static_cast<size_t>(t0) * static_cast<size_t>(mldx);
        const float *xt1 = has_t1 ? (xt_base + static_cast<size_t>(t1) * static_cast<size_t>(mldx)) : xt0;
        const float *cur_base = ink::gptr(mcur);
        const float *msg_base = ink::gptr(mmsg);
        const float *cur_t0 = cur_base + static_cast<size_t>(t0) * static_cast<size_t>(ROWS);
        const float *msg_t0 = msg_base + static_cast<size_t>(t0) * static_cast<size_t>(ROWS);
        const float *cur_t1 = has_t1 ? (cur_base + static_cast<size_t>(t1) * static_cast<size_t>(ROWS)) : cur_t0;
        const float *msg_t1 = has_t1 ? (msg_base + static_cast<size_t>(t1) * static_cast<size_t>(ROWS)) : msg_t0;
        const float *w = ink::gptr(mw);
        uint16_t *pe = ink::gptr(mpe);

        if constexpr (SLICES == 1) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma clang loop unroll(disable)
            for (int u = 0; u < MV; ++u) {
                const size_t woff = static_cast<size_t>(u) * ROW_BLK_WORDS;
                const int r = l + u * NORM_WG;
                float yv0 = 0.0f, yv1 = 0.0f;
                detail::eval_ctl_row_t2(Ap0 + woff, Bp0 + woff, xt0, xt1, cur_t0, msg_t0, cur_t1, msg_t1, has_t1, r, yv0, yv1);
                slm[r] = yv0;
                slm[ROWS + r] = yv1;
                s0 = ink::mac(s0, yv0, yv0);
                s1 = ink::mac(s1, yv1, yv1);
            }
            float tot0 = 0.0f, tot1 = 0.0f;
            detail::wg_sum_1bar_pair(it, s0, s1, &slm[2 * ROWS], tot0, tot1);
            const float scale0 = 1.0f / sycl::sqrt(tot0 / static_cast<float>(ROWS) + eps);
            const float scale1 = 1.0f / sycl::sqrt(tot1 / static_cast<float>(ROWS) + eps);
#pragma clang loop unroll(disable)
            for (int u = 0; u < MV; ++u) {
                const int r = l + u * NORM_WG;
                const float wu = w[r];
                detail::pe_put_row(pe, mp, nt, t0, sid + u * NSG, lane, (slm[r] * scale0) * wu);
                if (has_t1) detail::pe_put_row(pe, mp, nt, t1, sid + u * NSG, lane, (slm[ROWS + r] * scale1) * wu);
            }
        } else {
            const int u0 = sub * RPT;
#pragma clang loop unroll(disable)
            for (int j = 0; j < RPT; ++j) {
                const int u = u0 + j;
                const size_t woff = static_cast<size_t>(u) * ROW_BLK_WORDS;
                const int r = l + u * NORM_WG;
                float yv0 = 0.0f, yv1 = 0.0f;
                detail::eval_ctl_row_t2(Ap0 + woff, Bp0 + woff, xt0, xt1, cur_t0, msg_t0, cur_t1, msg_t1, has_t1, r, yv0, yv1);
                slm[r] = yv0;
                slm[ROWS + r] = yv1;
            }
            sycl::group_barrier(it.get_group());

            if (sub < 2) {
                const int tok_off = sub * ROWS;
                float s = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const float yv = slm[tok_off + l + u * NORM_WG];
                    s = ink::mac(s, yv, yv);
                }
                const auto sg = it.get_sub_group();
                const float sg_tot = ink::sg_sum(sg, s);
                if (lane == 0) slm[2 * ROWS + sub * NSG + sid] = sg_tot;
            }
            sycl::group_barrier(it.get_group());

            const float wu0 = w[l + (u0 + 0) * NORM_WG];
            const float wu1 = w[l + (u0 + 1) * NORM_WG];
            const float wu2 = w[l + (u0 + 2) * NORM_WG];
            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) tot0 += slm[2 * ROWS + i];
#pragma unroll
            for (int i = 0; i < NSG; ++i) tot1 += slm[2 * ROWS + NSG + i];
            const float scale0 = 1.0f / sycl::sqrt(tot0 / static_cast<float>(ROWS) + eps);
            const float scale1 = 1.0f / sycl::sqrt(tot1 / static_cast<float>(ROWS) + eps);

            {
                const int r = l + (u0 + 0) * NORM_WG;
                detail::pe_put_row(pe, mp, nt, t0, sid + (u0 + 0) * NSG, lane, (slm[r] * scale0) * wu0);
                if (has_t1) detail::pe_put_row(pe, mp, nt, t1, sid + (u0 + 0) * NSG, lane, (slm[ROWS + r] * scale1) * wu0);
            }
            {
                const int r = l + (u0 + 1) * NORM_WG;
                detail::pe_put_row(pe, mp, nt, t0, sid + (u0 + 1) * NSG, lane, (slm[r] * scale0) * wu1);
                if (has_t1) detail::pe_put_row(pe, mp, nt, t1, sid + (u0 + 1) * NSG, lane, (slm[ROWS + r] * scale1) * wu1);
            }
            {
                const int r = l + (u0 + 2) * NORM_WG;
                detail::pe_put_row(pe, mp, nt, t0, sid + (u0 + 2) * NSG, lane, (slm[r] * scale0) * wu2);
                if (has_t1) detail::pe_put_row(pe, mp, nt, t1, sid + (u0 + 2) * NSG, lane, (slm[ROWS + r] * scale1) * wu2);
            }
        }
    }
};

// ---- Kernel 2B: Fused 3-module Attention CtlOut + RMSNorm + PE Split (TOK4: WG=768, 4x weight reuse, 1 wave @ W=32)

struct CtlOutNormPeTok4K {
    static constexpr int RPT = MV / WG_SLICES; // 3

    const uint8_t *g0, *g1, *g2;
    const uint8_t *f0, *f1, *f2;
    const float *x0, *x1, *x2;
    const float *cur0, *cur1, *cur2;
    const float *msg0, *msg1, *msg2;
    const float *w0, *w1, *w2;
    uint16_t *pe0, *pe1, *pe2;
    int ldx0, ldx1, ldx2;
    int nt;
    int mp;
    float eps;
    sycl::local_accessor<float, 1> slm; // [4 * ROWS + 4 * NSG = 9280] floats = 37,120 B (36.25 KiB)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<VL>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int nquads = (nt + 3) >> 2;
        const int g = static_cast<int>(it.get_group(0));
        const int mod = g / nquads;
        const int tq = g % nquads;
        const int t0 = tq << 2;
        const int t1 = t0 + 1;
        const int t2 = t0 + 2;
        const int t3 = t0 + 3;
        const bool has_t1 = (t1 < nt);
        const bool has_t2 = (t2 < nt);
        const bool has_t3 = (t3 < nt);
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sub = lid >> 8; // 0, 1, 2
        const int l = lid & 255;
        const int sid = l >> 4;
        const int lane = l & 15;

        const uint8_t *mg = (mod == 0) ? g0 : ((mod == 1) ? g1 : g2);
        const uint8_t *mf = (mod == 0) ? f0 : ((mod == 1) ? f1 : f2);
        const float *mx = (mod == 0) ? x0 : ((mod == 1) ? x1 : x2);
        const float *mcur = (mod == 0) ? cur0 : ((mod == 1) ? cur1 : cur2);
        const float *mmsg = (mod == 0) ? msg0 : ((mod == 1) ? msg1 : msg2);
        const float *mw = (mod == 0) ? w0 : ((mod == 1) ? w1 : w2);
        uint16_t *mpe = (mod == 0) ? pe0 : ((mod == 1) ? pe1 : pe2);
        const int mldx = (mod == 0) ? ldx0 : ((mod == 1) ? ldx1 : ldx2);

        const size_t pbase = PACK_OFFSET_WORDS + static_cast<size_t>(sid) * 512u + static_cast<size_t>(lane);
        const uint32_t *Ap0 = ink::gptr(reinterpret_cast<const uint32_t *>(mg)) + pbase;
        const uint32_t *Bp0 = ink::gptr(reinterpret_cast<const uint32_t *>(mf)) + pbase;
        const float *xt_base = ink::gptr(mx);
        const float *xt0 = xt_base + static_cast<size_t>(t0) * static_cast<size_t>(mldx);
        const float *xt1 = has_t1 ? (xt_base + static_cast<size_t>(t1) * static_cast<size_t>(mldx)) : xt0;
        const float *xt2 = has_t2 ? (xt_base + static_cast<size_t>(t2) * static_cast<size_t>(mldx)) : xt0;
        const float *xt3 = has_t3 ? (xt_base + static_cast<size_t>(t3) * static_cast<size_t>(mldx)) : xt0;
        const float *cur_base = ink::gptr(mcur);
        const float *msg_base = ink::gptr(mmsg);
        const float *cur0_t = cur_base + static_cast<size_t>(t0) * static_cast<size_t>(ROWS);
        const float *msg0_t = msg_base + static_cast<size_t>(t0) * static_cast<size_t>(ROWS);
        const float *cur1_t = has_t1 ? (cur_base + static_cast<size_t>(t1) * static_cast<size_t>(ROWS)) : cur0_t;
        const float *msg1_t = has_t1 ? (msg_base + static_cast<size_t>(t1) * static_cast<size_t>(ROWS)) : msg0_t;
        const float *cur2_t = has_t2 ? (cur_base + static_cast<size_t>(t2) * static_cast<size_t>(ROWS)) : cur0_t;
        const float *msg2_t = has_t2 ? (msg_base + static_cast<size_t>(t2) * static_cast<size_t>(ROWS)) : msg0_t;
        const float *cur3_t = has_t3 ? (cur_base + static_cast<size_t>(t3) * static_cast<size_t>(ROWS)) : cur0_t;
        const float *msg3_t = has_t3 ? (msg_base + static_cast<size_t>(t3) * static_cast<size_t>(ROWS)) : msg0_t;
        const float *w = ink::gptr(mw);
        uint16_t *pe = ink::gptr(mpe);

        const int u0 = sub * RPT;
#pragma clang loop unroll(disable)
        for (int j = 0; j < RPT; ++j) {
            const int u = u0 + j;
            const size_t woff = static_cast<size_t>(u) * ROW_BLK_WORDS;
            const int r = l + u * NORM_WG;
            float yv0 = 0.0f, yv1 = 0.0f, yv2 = 0.0f, yv3 = 0.0f;
            detail::eval_ctl_row_t4(Ap0 + woff, Bp0 + woff, xt0, xt1, xt2, xt3,
                                    cur0_t, msg0_t, cur1_t, msg1_t, cur2_t, msg2_t, cur3_t, msg3_t,
                                    has_t1, has_t2, has_t3, r, yv0, yv1, yv2, yv3);
            slm[0 * ROWS + r] = yv0;
            slm[1 * ROWS + r] = yv1;
            slm[2 * ROWS + r] = yv2;
            slm[3 * ROWS + r] = yv3;
        }
        sycl::group_barrier(it.get_group());

        // Phase 2: All 3 slices reduce tokens in parallel (sub 0 -> t0 & t3, sub 1 -> t1, sub 2 -> t2)
        {
            const auto sg = it.get_sub_group();
            const int tok_off = sub * ROWS;
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < MV; ++u) {
                const float yv = slm[tok_off + l + u * NORM_WG];
                s = ink::mac(s, yv, yv);
            }
            const float sg_tot = ink::sg_sum(sg, s);
            if (lane == 0) slm[4 * ROWS + sub * NSG + sid] = sg_tot;

            if (sub == 0) {
                float s3 = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const float yv = slm[3 * ROWS + l + u * NORM_WG];
                    s3 = ink::mac(s3, yv, yv);
                }
                const float sg_tot3 = ink::sg_sum(sg, s3);
                if (lane == 0) slm[4 * ROWS + 3 * NSG + sid] = sg_tot3;
            }
        }
        sycl::group_barrier(it.get_group());

        // Phase 3: Preload w[r0..r2] during sqrt/div, then write PE parts for t0..t3
        const float wu0 = w[l + (u0 + 0) * NORM_WG];
        const float wu1 = w[l + (u0 + 1) * NORM_WG];
        const float wu2 = w[l + (u0 + 2) * NORM_WG];
        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
#pragma unroll
        for (int i = 0; i < NSG; ++i) tot0 += slm[4 * ROWS + 0 * NSG + i];
#pragma unroll
        for (int i = 0; i < NSG; ++i) tot1 += slm[4 * ROWS + 1 * NSG + i];
#pragma unroll
        for (int i = 0; i < NSG; ++i) tot2 += slm[4 * ROWS + 2 * NSG + i];
#pragma unroll
        for (int i = 0; i < NSG; ++i) tot3 += slm[4 * ROWS + 3 * NSG + i];
        const float scale0 = 1.0f / sycl::sqrt(tot0 / static_cast<float>(ROWS) + eps);
        const float scale1 = 1.0f / sycl::sqrt(tot1 / static_cast<float>(ROWS) + eps);
        const float scale2 = 1.0f / sycl::sqrt(tot2 / static_cast<float>(ROWS) + eps);
        const float scale3 = 1.0f / sycl::sqrt(tot3 / static_cast<float>(ROWS) + eps);

        {
            const int r = l + (u0 + 0) * NORM_WG;
            const int rb = sid + (u0 + 0) * NSG;
            detail::pe_put_row(pe, mp, nt, t0, rb, lane, (slm[0 * ROWS + r] * scale0) * wu0);
            if (has_t1) detail::pe_put_row(pe, mp, nt, t1, rb, lane, (slm[1 * ROWS + r] * scale1) * wu0);
            if (has_t2) detail::pe_put_row(pe, mp, nt, t2, rb, lane, (slm[2 * ROWS + r] * scale2) * wu0);
            if (has_t3) detail::pe_put_row(pe, mp, nt, t3, rb, lane, (slm[3 * ROWS + r] * scale3) * wu0);
        }
        {
            const int r = l + (u0 + 1) * NORM_WG;
            const int rb = sid + (u0 + 1) * NSG;
            detail::pe_put_row(pe, mp, nt, t0, rb, lane, (slm[0 * ROWS + r] * scale0) * wu1);
            if (has_t1) detail::pe_put_row(pe, mp, nt, t1, rb, lane, (slm[1 * ROWS + r] * scale1) * wu1);
            if (has_t2) detail::pe_put_row(pe, mp, nt, t2, rb, lane, (slm[2 * ROWS + r] * scale2) * wu1);
            if (has_t3) detail::pe_put_row(pe, mp, nt, t3, rb, lane, (slm[3 * ROWS + r] * scale3) * wu1);
        }
        {
            const int r = l + (u0 + 2) * NORM_WG;
            const int rb = sid + (u0 + 2) * NSG;
            detail::pe_put_row(pe, mp, nt, t0, rb, lane, (slm[0 * ROWS + r] * scale0) * wu2);
            if (has_t1) detail::pe_put_row(pe, mp, nt, t1, rb, lane, (slm[1 * ROWS + r] * scale1) * wu2);
            if (has_t2) detail::pe_put_row(pe, mp, nt, t2, rb, lane, (slm[2 * ROWS + r] * scale2) * wu2);
            if (has_t3) detail::pe_put_row(pe, mp, nt, t3, rb, lane, (slm[3 * ROWS + r] * scale3) * wu2);
        }
    }
};

// ---- Kernel 3: Fused 1-module FFN CtlOut + RMSNorm -> FP32 fx (TOK1, SLICES in {1, 3}, safe for y == cur) -----

template <int SLICES = 3>
struct CtlOutNormFfnTok1K {
    static_assert(SLICES == 1 || SLICES == 3, "ctlnorm: SLICES must be 1 or 3");
    static constexpr int RPT = MV / SLICES;

    const uint8_t *g;
    const uint8_t *f;
    const float *x;
    const float *cur;
    const float *msg;
    const float *w;
    float *y;
    int ldx;
    int ldy;
    int nt;
    float eps;
    sycl::local_accessor<float, 1> slm; // [ROWS + NSG = 2320] floats = 9,280 B

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<VL>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int tok = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sub = (SLICES == 1) ? 0 : (lid >> 8);
        const int l = lid & 255;
        const int sid = l >> 4;
        const int lane = l & 15;

        const size_t pbase = PACK_OFFSET_WORDS + static_cast<size_t>(sid) * 512u + static_cast<size_t>(lane);
        const uint32_t *Ap0 = ink::gptr(reinterpret_cast<const uint32_t *>(g)) + pbase;
        const uint32_t *Bp0 = ink::gptr(reinterpret_cast<const uint32_t *>(f)) + pbase;
        const float *xt = ink::gptr(x) + static_cast<size_t>(tok) * static_cast<size_t>(ldx);
        const float *cur_t = ink::gptr(cur) + static_cast<size_t>(tok) * static_cast<size_t>(ROWS);
        const float *msg_t = ink::gptr(msg) + static_cast<size_t>(tok) * static_cast<size_t>(ROWS);
        const float *wg_w = ink::gptr(w);
        float *y_t = ink::gptr(y) + static_cast<size_t>(tok) * static_cast<size_t>(ldy);

        if constexpr (SLICES == 1) {
            float s = 0.0f;
#pragma clang loop unroll(disable)
            for (int u = 0; u < MV; ++u) {
                const size_t woff = static_cast<size_t>(u) * ROW_BLK_WORDS;
                const int r = l + u * NORM_WG;
                const float yv = detail::eval_ctl_row_t1(Ap0 + woff, Bp0 + woff, xt, cur_t, msg_t, r);
                slm[r] = yv;
                s = ink::mac(s, yv, yv);
            }
            const float tot = detail::wg_sum_1bar(it, s, &slm[ROWS]);
            const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(ROWS) + eps);
#pragma clang loop unroll(disable)
            for (int u = 0; u < MV; ++u) {
                const int r = l + u * NORM_WG;
                y_t[r] = (slm[r] * scale) * wg_w[r];
            }
        } else {
            const int u0 = sub * RPT;
#pragma clang loop unroll(disable)
            for (int j = 0; j < RPT; ++j) {
                const int u = u0 + j;
                const size_t woff = static_cast<size_t>(u) * ROW_BLK_WORDS;
                const int r = l + u * NORM_WG;
                slm[r] = detail::eval_ctl_row_t1(Ap0 + woff, Bp0 + woff, xt, cur_t, msg_t, r);
            }
            sycl::group_barrier(it.get_group());

            if (sub == 0) {
                float s = 0.0f;
#pragma unroll
                for (int u = 0; u < MV; ++u) {
                    const float yv = slm[l + u * NORM_WG];
                    s = ink::mac(s, yv, yv);
                }
                const auto sg = it.get_sub_group();
                const float sg_tot = ink::sg_sum(sg, s);
                if (lane == 0) slm[ROWS + sid] = sg_tot;
            }
            sycl::group_barrier(it.get_group());

            const float wu0 = wg_w[l + (u0 + 0) * NORM_WG];
            const float wu1 = wg_w[l + (u0 + 1) * NORM_WG];
            const float wu2 = wg_w[l + (u0 + 2) * NORM_WG];
            float tot = 0.0f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) tot += slm[ROWS + i];
            const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(ROWS) + eps);

            y_t[l + (u0 + 0) * NORM_WG] = (slm[l + (u0 + 0) * NORM_WG] * scale) * wu0;
            y_t[l + (u0 + 1) * NORM_WG] = (slm[l + (u0 + 1) * NORM_WG] * scale) * wu1;
            y_t[l + (u0 + 2) * NORM_WG] = (slm[l + (u0 + 2) * NORM_WG] * scale) * wu2;
        }
    }
};

// ---- Launchers -------------------------------------------------------------------------------------------------

template <int SLICES = 3>
inline sycl::event launch_pe_tok1(sycl::queue &q, const PlanPe &plan, const sycl::event *dep = nullptr) {
    static_assert(SLICES == 1 || SLICES == 3, "ctlnorm: SLICES must be 1 or 3");
    constexpr size_t LWG = static_cast<size_t>(NORM_WG * SLICES);
    const PeSpec &s = plan.spec();
    const sycl::nd_range<1> nr(
        sycl::range<1>(static_cast<size_t>(plan.tok1_groups()) * LWG),
        sycl::range<1>(LWG));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(ROWS + NSG), h);
        h.parallel_for(nr, CtlOutNormPeTok1K<SLICES>{
                               s.m0.g, s.m1.g, s.m2.g,
                               s.m0.f, s.m1.f, s.m2.f,
                               s.m0.x, s.m1.x, s.m2.x,
                               s.m0.cur, s.m1.cur, s.m2.cur,
                               s.m0.msg, s.m1.msg, s.m2.msg,
                               s.m0.w, s.m1.w, s.m2.w,
                               s.m0.pe, s.m1.pe, s.m2.pe,
                               s.m0.ldx, s.m1.ldx, s.m2.ldx,
                               s.nt, s.mp, s.eps, slm});
    });
}

template <int SLICES = 3>
inline sycl::event launch_pe_tok2(sycl::queue &q, const PlanPe &plan, const sycl::event *dep = nullptr) {
    static_assert(SLICES == 1 || SLICES == 3, "ctlnorm: SLICES must be 1 or 3");
    constexpr size_t LWG = static_cast<size_t>(NORM_WG * SLICES);
    const PeSpec &s = plan.spec();
    const sycl::nd_range<1> nr(
        sycl::range<1>(static_cast<size_t>(plan.tok2_groups()) * LWG),
        sycl::range<1>(LWG));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(2 * ROWS + 2 * NSG), h);
        h.parallel_for(nr, CtlOutNormPeTok2K<SLICES>{
                               s.m0.g, s.m1.g, s.m2.g,
                               s.m0.f, s.m1.f, s.m2.f,
                               s.m0.x, s.m1.x, s.m2.x,
                               s.m0.cur, s.m1.cur, s.m2.cur,
                               s.m0.msg, s.m1.msg, s.m2.msg,
                               s.m0.w, s.m1.w, s.m2.w,
                               s.m0.pe, s.m1.pe, s.m2.pe,
                               s.m0.ldx, s.m1.ldx, s.m2.ldx,
                               s.nt, s.mp, s.eps, slm});
    });
}

inline sycl::event launch_pe_tok4(sycl::queue &q, const PlanPe &plan, const sycl::event *dep = nullptr) {
    constexpr size_t LWG = static_cast<size_t>(WG);
    const PeSpec &s = plan.spec();
    const sycl::nd_range<1> nr(
        sycl::range<1>(static_cast<size_t>(plan.tok4_groups()) * LWG),
        sycl::range<1>(LWG));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(4 * ROWS + 4 * NSG), h);
        h.parallel_for(nr, CtlOutNormPeTok4K{
                               s.m0.g, s.m1.g, s.m2.g,
                               s.m0.f, s.m1.f, s.m2.f,
                               s.m0.x, s.m1.x, s.m2.x,
                               s.m0.cur, s.m1.cur, s.m2.cur,
                               s.m0.msg, s.m1.msg, s.m2.msg,
                               s.m0.w, s.m1.w, s.m2.w,
                               s.m0.pe, s.m1.pe, s.m2.pe,
                               s.m0.ldx, s.m1.ldx, s.m2.ldx,
                               s.nt, s.mp, s.eps, slm});
    });
}

template <int SLICES = 3>
inline sycl::event launch_ffn_tok1(sycl::queue &q, const PlanFfn &plan, const sycl::event *dep = nullptr) {
    static_assert(SLICES == 1 || SLICES == 3, "ctlnorm: SLICES must be 1 or 3");
    constexpr size_t LWG = static_cast<size_t>(NORM_WG * SLICES);
    const FfnSpec &s = plan.spec();
    const sycl::nd_range<1> nr(
        sycl::range<1>(static_cast<size_t>(plan.groups()) * LWG),
        sycl::range<1>(LWG));
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<float, 1> slm(static_cast<size_t>(ROWS + NSG), h);
        h.parallel_for(nr, CtlOutNormFfnTok1K<SLICES>{
                               s.g, s.f, s.x, s.cur, s.msg, s.w, s.y,
                               s.ldx, s.ldy, s.nt, s.eps, slm});
    });
}

#endif // INK_CTLNORM_HOST_ONLY

} // namespace ink::ctlnorm
