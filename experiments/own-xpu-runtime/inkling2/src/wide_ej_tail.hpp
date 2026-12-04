#pragma once
// wide_ej_tail.hpp: Production Fused Wide Q8E w:attn_output + Multi-Sequence (SeqRow) attn_tail (Win #42)
// (M = 9..32, cols = 3072, rows = 2304, 0 B extra VRAM, eliminates 48 attn_tail launches & 14 MB ob round-trip,
// ONLY 2 GPU kernels: MP=16 <2,1> and MP=32 <2,2>, 0 spills under grf_size<128> in FMA; disabled under -DINK_NO_FMA).
//
// Tier-1 GPU Gate #19 (card 0): 0 spills, 96/96 FMA exactness checks PASS (0 diffs across M=9..32 x {res,no-res}),
// won 28/28 pairs (+13.8% at M=17, +9.9% at M=24, +9.8% at M=9, +4.4% at M=32, -48 launches/step).
// Under -DINK_NO_FMA, IGC contracts ESIMD residual adds (identical to xmx_esimd_m28.hpp), so device kernels are
// strictly guarded #ifndef INK_NO_FMA (0 kernels instantiated; engine falls back to xdw::wide_ej + fz::attn_tail).
//
// Why incumbent costs 1.923 ms/step (1.636 ms w:attn_output + 0.287 ms attn_tail, 96 launches):
//   - At M = 9..32 (mrows multi-sequence batched decode), XWideEJ<2,2,12> writes M x 2304 FP32 ob (14 MB/step),
//     using only 4 of 24 threads in phase2, then a separate fz::attn_tail launch reads ob back to apply the
//     4-tap post-attention convolution, residual add, and per-sequence SeqRow state update.
//
// Design (namespace ink::xwt):
//   - Dedicated single-job Q8E-only kernel (cols = 3072 -> NG = 12 compile-time constant, zero job-table search,
//     zero BFE/Q6 dead code, STRM_1 rolled j=0..7 streaming = 8 GRFs cw).
//   - Phase 1: bit-exact Q8E DPAS + scale FMA group sums into SLM (identical to WideBody::group<WK_Q8>,
//     12,288 B SLM for MP=16, 24,576 B SLM for MP=32).
//   - Phase 2: ALL TS * 12 threads (12 for MP=16, 24 for MP=32) run parallel per-token SLM fold + attn_tail
//     for independent SeqRow sequences (tk = lid; tk < mst; tk += TS * 12), NEVER writing ob!
//     Uses exact zmask anti-FMA-contraction barrier (from Win #39 xmx_esimd_m28.hpp) so rv + o is 100%
//     bit-exact with fz::attn_tail in FMA builds. Device XWideWoTailK is strictly FMA-only (#ifndef INK_NO_FMA,
//     matching Win #39 xmx_esimd_m28.hpp) and falls back cleanly to xdw::wide_ej + fz::attn_tail under -DINK_NO_FMA.
//
// Host-only mode: define INK_XWT_HOST_ONLY before including this header (zero macros leaked).

#include "xmx_dense_wide_plan.hpp"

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

#ifndef INK_XWT_HOST_ONLY
#include "fused.hpp"
#include "gemv2.hpp"
#include "xmx_esimd.hpp"
#endif

namespace ink::xwt {

inline constexpr int COLS = 3072;                          // n_head * head_dim (24 * 128)
inline constexpr int NG = COLS / 256;                      // 12 groups of 256
inline constexpr int ROWS = 2304;                          // n_embd
inline constexpr int NRB = ROWS / 16;                      // 144 row-blocks of 16
inline constexpr int M_MIN = 9;                            // wide batch lower bound (> SB_MAX)
inline constexpr int M_MAX = 32;
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;
inline constexpr int KIND_Q8_0E = 11;                      // must match ink::K_Q8_0E
inline constexpr int TYPE_Q8_0 = 8;                        // must match ink::G_Q8_0
inline constexpr size_t UNIT_Q8 = xdw::UNIT_Q8;            // 4,352 B per (16-row block, 256-col group)
inline constexpr size_t W_BYTES_Q8 = static_cast<size_t>(NRB) * static_cast<size_t>(NG) * UNIT_Q8; // 7,520,256 B
inline constexpr size_t ALIGN_16 = 16;
inline constexpr size_t ALIGN_4 = 4;
inline constexpr size_t ALIGN_8 = 8;

static_assert(NG == 12 && NRB == 144 && UNIT_Q8 == 4352u, "ink::xwt geometry constants");

constexpr int mp_for(int mst) noexcept { return mst <= 16 ? 16 : 32; }
constexpr size_t pe_need_u16(int mp) noexcept { return 3u * xdw::pe_part(mp, COLS); }

#ifdef INK_XWT_HOST_ONLY
struct SeqRow {
    const float *st_in = nullptr;
    float *st_out = nullptr;
    void *Kc = nullptr;
    void *Vc = nullptr;
    const float *tau = nullptr;
    int pos = 0;
    int pad = 0;
};
#else
using SeqRow = ink::fz::SeqRow;
#endif

struct Spec {
    const uint8_t *W = nullptr;
    size_t w_bytes = 0;
    int rows = 0;                                          // must equal ROWS (2304)
    int cols = 0;                                          // must equal COLS (3072)
    int kind = -1;                                         // must equal KIND_Q8_0E (verified K_Q8_0E view)
    int gtype = -1;                                        // must equal TYPE_Q8_0 (G_Q8_0)
    const uint16_t *P = nullptr;
    size_t p_u16 = 0;
    const float *cw = nullptr;
    size_t cw_floats = 0;
    const SeqRow *mr = nullptr;                            // device SeqRow table [mst]
    const SeqRow *mr_host = nullptr;                       // host mirror of live SeqRow[0..mst-1] for span validation
    size_t mr_count = 0;
    size_t st_slot_floats = 0;                             // owned float capacity of each sequence's st_in / st_out slot
    int off = 0;                                           // channel offset in st_in/st_out (2 * kd = 2048)
    float scale = 0.0f;                                    // fz::conv_scale(false) = 1/sqrt(5)
    float *attn_out = nullptr;
    size_t attn_out_floats = 0;
    const float *inpSA = nullptr;                          // optional (null on res_block start)
    size_t inpSA_floats = 0;
    float *ffn_inp = nullptr;                              // required when inpSA != nullptr
    size_t ffn_inp_floats = 0;
    int mst = 0;                                           // live tokens in [9, 32]
    int mp = 0;                                            // PE part width (16 for mst<=16, 32 for mst<=32)
};

namespace detail {
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::xwt::Plan: ") + msg);
}
inline bool aligned(const void *p, size_t a) noexcept {
    return p && a != 0 && (reinterpret_cast<uintptr_t>(p) % a) == 0;
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline bool range_ok(const void *p, size_t nb) noexcept {
    if (!p) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return nb <= std::numeric_limits<uintptr_t>::max() - lo;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const uintptr_t xa = reinterpret_cast<uintptr_t>(a), xb = reinterpret_cast<uintptr_t>(b);
    if (na > std::numeric_limits<uintptr_t>::max() - xa ||
        nb > std::numeric_limits<uintptr_t>::max() - xb)
        return true;
    return xa < xb + nb && xb < xa + na;
}
} // namespace detail

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan &operator=(const Plan &) = delete;

    static Plan make(const Spec &s) {
        using namespace detail;
        require(s.mst >= M_MIN && s.mst <= M_MAX, "mst must be in [9, 32]");
        require(s.mp == mp_for(s.mst), "mp must match mp_for(mst) (16 for 9..16, 32 for 17..32)");
        require(s.rows == ROWS && s.cols == COLS, "weight shape must be 2304x3072");
        require(s.kind == KIND_Q8_0E && s.gtype == TYPE_Q8_0, "weight must be verified K_Q8_0E (G_Q8_0) view");
        require(s.off >= 0 && s.off <= (1 << 24), "off out of range");
        require(std::isfinite(s.scale) && s.scale > 0.0f, "scale must be finite and positive");
        require(s.W && s.P && s.cw && s.mr && s.mr_host && s.attn_out, "null W/P/cw/mr/mr_host/attn_out");
        require(aligned(s.W, ALIGN_16), "W must be 16-byte aligned");
        require(aligned(s.P, ALIGN_16), "P must be 16-byte aligned");
        require(aligned(s.cw, ALIGN_4), "cw must be 4-byte aligned");
        require(aligned(s.mr, alignof(SeqRow)) && aligned(s.mr_host, alignof(SeqRow)), "mr/mr_host misaligned");
        require(aligned(s.attn_out, ALIGN_16), "attn_out must be 16-byte aligned");

        require(s.w_bytes >= W_BYTES_Q8 && range_ok(s.W, W_BYTES_Q8), "W capacity/range invalid");
        const size_t p_need = pe_need_u16(s.mp);
        size_t p_bytes = 0, cw_bytes = 0, mr_bytes = 0, out_bytes = 0;
        const size_t out_need_f = static_cast<size_t>(s.mst) * static_cast<size_t>(ROWS);
        require(s.p_u16 >= p_need && mul_ok(p_need, sizeof(uint16_t), p_bytes) && range_ok(s.P, p_bytes),
                "P capacity/range invalid");
        require(s.cw_floats >= static_cast<size_t>(ROWS) * CONV_W &&
                    mul_ok(static_cast<size_t>(ROWS) * CONV_W, sizeof(float), cw_bytes) && range_ok(s.cw, cw_bytes),
                "cw capacity/range invalid");
        require(s.mr_count >= static_cast<size_t>(s.mst) &&
                    mul_ok(static_cast<size_t>(s.mst), sizeof(SeqRow), mr_bytes) &&
                    range_ok(s.mr, mr_bytes) && range_ok(s.mr_host, mr_bytes),
                "mr/mr_host capacity/range invalid");
        require(s.attn_out_floats >= out_need_f && mul_ok(out_need_f, sizeof(float), out_bytes) &&
                    range_ok(s.attn_out, out_bytes),
                "attn_out capacity/range invalid");

        // Checked state slot extent through 3 * (off + ROWS) floats (and full owned slot capacity)
        const size_t min_ch = static_cast<size_t>(s.off) + static_cast<size_t>(ROWS);
        size_t min_st_f = 0, st_slot_bytes = 0, slice_off_f = 0, slice_len_bytes = 0;
        require(mul_ok(min_ch, static_cast<size_t>(CONV_ST), min_st_f) &&
                    s.st_slot_floats >= min_st_f &&
                    mul_ok(s.st_slot_floats, sizeof(float), st_slot_bytes),
                "st_slot_floats capacity/overflow invalid");
        require(mul_ok(static_cast<size_t>(s.off), static_cast<size_t>(CONV_ST), slice_off_f) &&
                    mul_ok(static_cast<size_t>(ROWS) * static_cast<size_t>(CONV_ST), sizeof(float), slice_len_bytes),
                "state slice overflow");

        const bool has_res = (s.inpSA != nullptr);
        if (has_res) {
            require(s.ffn_inp != nullptr, "ffn_inp required when inpSA is non-null");
            require(aligned(s.inpSA, ALIGN_16) && aligned(s.ffn_inp, ALIGN_16), "inpSA/ffn_inp must be 16-byte aligned");
            require(s.inpSA_floats >= out_need_f && range_ok(s.inpSA, out_bytes), "inpSA capacity/range invalid");
            require(s.ffn_inp_floats >= out_need_f && range_ok(s.ffn_inp, out_bytes), "ffn_inp capacity/range invalid");
        }

        // Non-overlap: outputs (attn_out, optional ffn_inp) vs all read-only inputs and each other
        auto check_out = [&](const void *o, const char *name) {
            require(!overlap(o, out_bytes, s.W, W_BYTES_Q8), (std::string(name) + " overlaps W").c_str());
            require(!overlap(o, out_bytes, s.P, p_bytes), (std::string(name) + " overlaps P").c_str());
            require(!overlap(o, out_bytes, s.cw, cw_bytes), (std::string(name) + " overlaps cw").c_str());
            require(!overlap(o, out_bytes, s.mr, mr_bytes), (std::string(name) + " overlaps mr").c_str());
            if (has_res) require(!overlap(o, out_bytes, s.inpSA, out_bytes), (std::string(name) + " overlaps inpSA").c_str());
        };
        check_out(s.attn_out, "attn_out");
        if (has_res) {
            check_out(s.ffn_inp, "ffn_inp");
            require(!overlap(s.attn_out, out_bytes, s.ffn_inp, out_bytes), "attn_out overlaps ffn_inp");
        }

        // Validate every live SeqRow state span (alignment, checked slot capacity, distinct slots, read/write non-overlap)
        for (int tk = 0; tk < s.mst; ++tk) {
            const float *si = s.mr_host[tk].st_in;
            float *so = s.mr_host[tk].st_out;
            require(si != nullptr && so != nullptr, "mr_host st_in/st_out must be non-null");
            require(aligned(si, ALIGN_4) && aligned(so, ALIGN_4), "mr_host st_in/st_out must be 4-byte aligned");
            require(range_ok(si, st_slot_bytes) && range_ok(so, st_slot_bytes), "mr_host st_in/st_out range invalid");

            const float *si_slice = si + slice_off_f;
            float *so_slice = so + slice_off_f;
            // Writable state slice must not overlap any read-only input or dense output
            require(!overlap(so_slice, slice_len_bytes, s.W, W_BYTES_Q8), "st_out slice overlaps W");
            require(!overlap(so_slice, slice_len_bytes, s.P, p_bytes), "st_out slice overlaps P");
            require(!overlap(so_slice, slice_len_bytes, s.cw, cw_bytes), "st_out slice overlaps cw");
            require(!overlap(so_slice, slice_len_bytes, s.mr, mr_bytes), "st_out slice overlaps mr");
            require(!overlap(so_slice, slice_len_bytes, s.attn_out, out_bytes), "st_out slice overlaps attn_out");
            if (has_res) {
                require(!overlap(so_slice, slice_len_bytes, s.inpSA, out_bytes), "st_out slice overlaps inpSA");
                require(!overlap(so_slice, slice_len_bytes, s.ffn_inp, out_bytes), "st_out slice overlaps ffn_inp");
            }
            // Dense outputs must not overwrite any live sequence's st_in slice
            require(!overlap(s.attn_out, out_bytes, si_slice, slice_len_bytes), "attn_out overlaps live st_in slice");
            if (has_res)
                require(!overlap(s.ffn_inp, out_bytes, si_slice, slice_len_bytes), "ffn_inp overlaps live st_in slice");

            // Distinct participating slots (both st_in and st_out)
            for (int k = 0; k < tk; ++k) {
                require(!overlap(so, st_slot_bytes, s.mr_host[k].st_out, st_slot_bytes),
                        "mr_host participating st_out slots overlap");
                require(!overlap(si, st_slot_bytes, s.mr_host[k].st_in, st_slot_bytes),
                        "mr_host participating st_in slots overlap");
            }
        }
        // Writable state slice must not overlap ANY live sequence's full st_in slot [st_in, st_in + st_slot_floats)
        // (protects K/V prefix, attention slice, and trailing FFN suffix against shifted-pointer aliasing!)
        for (int tk = 0; tk < s.mst; ++tk) {
            float *so_slice = s.mr_host[tk].st_out + slice_off_f;
            for (int k = 0; k < s.mst; ++k) {
                require(!overlap(so_slice, slice_len_bytes, s.mr_host[k].st_in, st_slot_bytes),
                        "mr_host st_out slice overlaps live st_in slot");
            }
        }
        return Plan(s);
    }

    const Spec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    Spec s_{};
    bool valid_ = false;
    explicit Plan(const Spec &s) noexcept : s_(s), valid_(true) {}
};

// ---- Host Emulation (exact Q8E DPAS + scale FMA + parallel SeqRow attn_tail for ASan/UBSan) --------------------

namespace host {

inline float bf16_to_f32(uint16_t u) noexcept { return std::bit_cast<float>(static_cast<uint32_t>(u) << 16); }

// IEEE 754 FP16 -> FP32 exact decode (matching ESIMD simd<half, 16> conversion)
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        const uint32_t f = sign | 0x7F800000u | (mant << 13);
        return std::bit_cast<float>(f);
    }
    const uint32_t f = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(f);
}

[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}

// Host exact mirror of XWideWoTailK (Q8E phase1 + parallel SeqRow phase2)
// MUT (host test only, always 0 on GPU):
//   1 = skip group q == 11 in phase2 SLM fold
//   2 = drop conv_out residual term x3 in (x3 + s) * scale
//   3 = save wrong conv state (a0 instead of a1)
template <int MUT = 0>
inline void eval_host(const Plan &plan) {
    const Spec &s = plan.spec();
    const int mp = s.mp;
    const int ntl = xdw::tiles_live(s.mst);
    const size_t ps = xdw::pe_part(mp, COLS);

    for (int r16 = 0; r16 < NRB; ++r16) {
        // Phase 1: group sums [NG][4][8][16]
        std::array<std::array<std::array<std::array<float, 16>, 8>, 4>, NG> slm{};
        for (int gi = 0; gi < NG; ++gi) {
            const uint8_t *wp = s.W + xdw::unit_off(xdw::WK_Q8, r16, NG, gi);
            const uint16_t *pg = s.P + xdw::pe_group(mp, gi);
            uint16_t sh[128];
            std::memcpy(sh, wp + xdw::q8_scale(0), sizeof(sh));
            for (int j = 0; j < 8; ++j) {
                int8_t cb[512];
                std::memcpy(cb, wp + xdw::code_block(j), sizeof(cb));
                // Decode Q8E pairs (exact int8 -> float -> bf16):
                // B0[k][r] = code at pair_off(0, k/2) + (k%2) + 4*r
                float b0[16][16], b1[16][16];
                for (int kk = 0; kk < 8; ++kk) {
                    const int o0 = xdw::pair_off(0, kk), o1 = xdw::pair_off(1, kk);
                    for (int r = 0; r < 16; ++r) {
                        b0[2 * kk][r] = static_cast<float>(cb[o0 + 4 * r]);
                        b0[2 * kk + 1][r] = static_cast<float>(cb[o0 + 1 + 4 * r]);
                        b1[2 * kk][r] = static_cast<float>(cb[o1 + 4 * r]);
                        b1[2 * kk + 1][r] = static_cast<float>(cb[o1 + 1 + 4 * r]);
                    }
                }
                float d1[16];
                for (int r = 0; r < 16; ++r) d1[r] = f16_to_f32(sh[16 * j + r]);

                for (int tt = 0; tt < ntl; ++tt) {
                    const uint16_t *pa = pg + xdw::pe_tile(mp, j, 0, tt);
                    const uint16_t *pb = pg + xdw::pe_tile(mp, j, 1, tt);
                    for (int t = 0; t < 8; ++t) {
                        for (int r = 0; r < 16; ++r) {
                            float c = 0.0f;
                            // Step 0: parts 0, 1, 2
                            for (int part = 0; part < 3; ++part) {
                                const uint16_t *ap = pa + static_cast<size_t>(part) * ps + static_cast<size_t>(t) * 16u;
                                for (int k = 0; k < 16; ++k)
                                    c = std::fma(bf16_to_f32(ap[k]), b0[k][r], c); // HW DPAS always FMA
                            }
                            // Step 1: parts 0, 1, 2
                            for (int part = 0; part < 3; ++part) {
                                const uint16_t *bp = pb + static_cast<size_t>(part) * ps + static_cast<size_t>(t) * 16u;
                                for (int k = 0; k < 16; ++k)
                                    c = std::fma(bf16_to_f32(bp[k]), b1[k][r], c);
                            }
                            slm[gi][tt][t][r] = std::fma(d1[r], c, slm[gi][tt][t][r]); // esx::fma in Q8E group
                        }
                    }
                }
            }
        }

        // Phase 2: parallel per-token SLM fold + SeqRow attn_tail
        const int q_lim = (MUT == 1) ? (NG - 1) : NG;
        for (int tk = 0; tk < s.mst; ++tk) {
            const int tt = tk >> 3, t = tk & 7;
            const float *si = s.mr[tk].st_in + static_cast<size_t>(s.off + r16 * 16) * CONV_ST;
            float *so = s.mr[tk].st_out + static_cast<size_t>(s.off + r16 * 16) * CONV_ST;
            for (int r = 0; r < 16; ++r) {
                float x3 = 0.0f;
                for (int q = 0; q < q_lim; ++q) x3 = add_f32(x3, slm[q][tt][t][r]);
                const float a0 = si[r * 3 + 0];
                const float a1 = si[r * 3 + 1];
                const float a2 = si[r * 3 + 2];
                const float *w = s.cw + static_cast<size_t>(r16 * 16 + r) * CONV_W;
                float sm = mac_f32(0.0f, a0, w[0]);
                sm = mac_f32(sm, a1, w[1]);
                sm = mac_f32(sm, a2, w[2]);
                sm = mac_f32(sm, x3, w[3]);
                const float sum = (MUT == 2) ? sm : add_f32(x3, sm);
                const float o = mul_f32(sum, s.scale);
                const size_t idx = static_cast<size_t>(tk) * ROWS + static_cast<size_t>(r16 * 16 + r);
                s.attn_out[idx] = o;
                if (s.inpSA) s.ffn_inp[idx] = add_f32(s.inpSA[idx], o);
                so[r * 3 + 0] = (MUT == 3) ? a0 : a1;
                so[r * 3 + 1] = a2;
                so[r * 3 + 2] = x3;
            }
        }
    }
}

} // namespace host

// ---- SYCL ESIMD Device Kernel (ONLY 2 kernels: MP=16 <2,1> and MP=32 <2,2>, 0 spills; FMA builds only) --------
#if !defined(INK_XWT_HOST_ONLY) && !defined(INK_NO_FMA)

static_assert(KIND_Q8_0E == K_Q8_0E && TYPE_Q8_0 == G_Q8_0, "ink::xwt kind/type mismatch");

inline Spec make_spec(const WView &w, size_t w_bytes,
                      const uint16_t *P, size_t p_u16,
                      const float *cw, size_t cw_floats,
                      const SeqRow *mr, const SeqRow *mr_host, size_t mr_count,
                      size_t st_slot_floats, int off, float scale,
                      float *attn_out, size_t attn_out_floats,
                      const float *inpSA, size_t inpSA_floats,
                      float *ffn_inp, size_t ffn_inp_floats, int mst) {
    detail::require(w.t != nullptr && w.t->n_dims == 2 && w.t->ne.size() == 4 &&
                        w.t->ne[0] == static_cast<int64_t>(COLS) &&
                        w.t->ne[1] == static_cast<int64_t>(ROWS) &&
                        w.t->ne[2] == 1 && w.t->ne[3] == 1 &&
                        w.t->rows() == static_cast<int64_t>(ROWS),
                    "WView must be 2D [3072, 2304, 1, 1]");
    Spec s{};
    s.W = w.p; s.w_bytes = w_bytes;
    s.rows = ROWS; s.cols = COLS;
    s.kind = w.kind; s.gtype = static_cast<int>(w.t->type);
    s.P = P; s.p_u16 = p_u16;
    s.cw = cw; s.cw_floats = cw_floats;
    s.mr = mr; s.mr_host = mr_host; s.mr_count = mr_count;
    s.st_slot_floats = st_slot_floats; s.off = off; s.scale = scale;
    s.attn_out = attn_out; s.attn_out_floats = attn_out_floats;
    s.inpSA = inpSA; s.inpSA_floats = inpSA_floats;
    s.ffn_inp = ffn_inp; s.ffn_inp_floats = ffn_inp_floats;
    s.mst = mst; s.mp = mp_for(mst);
    return s;
}

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;

namespace kdetail {

template <int S>
SYCL_ESIMD_FUNCTION inline es::simd<sycl::ext::oneapi::bfloat16, 256> q8_pairs(es::simd<uint32_t, 128> &cw) {
    auto cb = cw.template bit_cast_view<int8_t>();
    es::simd<uint32_t, 128> bq;
    auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int o = xdw::pair_off(S, kk);
        es::simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
        es::simd<float, 16> f0 = cb.template select<16, 4>(o);
        bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
        auto f0w = f0.template bit_cast_view<uint16_t>();
        bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
    }
    return bq.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> mac16(const es::simd<float, 16> &acc,
                                                     const es::simd<float, 16> &a,
                                                     const es::simd<float, 16> &b) {
#ifdef INK_NO_FMA
    const es::simd<float, 16> p = a * b;
    return es::simd<float, 16>(acc + p);
#else
    return es::simd<float, 16>(esx::fma(a, b, acc));
#endif
}

} // namespace kdetail

template <int NT, int TS>
struct XWideWoTailK {
    static_assert((NT == 2 && TS == 1) || (NT == 2 && TS == 2) || (NT == 4 && TS == 1),
                  "XWideWoTailK: <2,1> (MP=16), <2,2> or <4,1> (MP=32)");
    static constexpr int NTT = NT * TS;
    static constexpr int MP = 8 * NTT;
    static constexpr int AN = 128;

    const uint8_t *W;
    const uint16_t *P;
    const float *cw;
    const SeqRow *mr;
    float *attn_out;
    const float *inpSA;
    float *ffn_inp;
    int off;
    int mst;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using bf16 = sycl::ext::oneapi::bfloat16;
        using half = sycl::half;
        constexpr auto al = es::properties{es::alignment<16>};

        es::slm_init<xdw::slm_bytes(NG, NTT)>();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int r16 = static_cast<int>(it.get_group(0));
        const int gi = lid % NG;
        const int ts = lid / NG;
        const int tb = ts * NT;
        const int ntl = xdw::tiles_live(mst);

        // Phase 1: Q8E single-block streaming (STRM_1: rolled j=0..7, 8 GRFs cw) -> SLM
        if (tb < ntl) {
            const uint8_t *wp = W + xdw::unit_off(xdw::WK_Q8, r16, NG, gi);
            const uint16_t *pg = P + xdw::pe_group(MP, gi);
            constexpr size_t ps = xdw::pe_part(MP, COLS);
            es::simd<float, NT * 128> g = 0.0f;
            const es::simd<float, 128> zero = 0.0f;
            es::simd<uint16_t, 128> sh =
                es::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(wp + xdw::q8_scale(0)), al);

#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                es::simd<uint32_t, 128> wc =
                    es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + xdw::code_block(j)), al);
                const es::simd<bf16, 256> B0 = kdetail::q8_pairs<0>(wc);
                const es::simd<bf16, 256> B1 = kdetail::q8_pairs<1>(wc);
                es::simd<uint16_t, 16> s16 = sh.template select<16, 1>(16 * j);
                const es::simd<float, 16> d1 = es::simd<half, 16>(s16.template bit_cast_view<half>());

#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    if (tb + m < ntl) {
                        const uint16_t *pa = pg + xdw::pe_tile(MP, j, 0, tb + m);
                        const uint16_t *pb = pg + xdw::pe_tile(MP, j, 1, tb + m);
                        es::simd<uint16_t, AN> x0 = es::block_load<uint16_t, AN>(pa, al);
                        es::simd<uint16_t, AN> x1 = es::block_load<uint16_t, AN>(pa + ps, al);
                        es::simd<uint16_t, AN> x2 = es::block_load<uint16_t, AN>(pa + 2u * ps, al);
                        es::simd<float, 128> c = ex::dpas<8, 8, float, float>(zero, B0, es::simd<bf16, AN>(x0.template bit_cast_view<bf16>()));
                        c = ex::dpas<8, 8, float, float>(c, B0, es::simd<bf16, AN>(x1.template bit_cast_view<bf16>()));
                        c = ex::dpas<8, 8, float, float>(c, B0, es::simd<bf16, AN>(x2.template bit_cast_view<bf16>()));
                        es::simd<uint16_t, AN> y0 = es::block_load<uint16_t, AN>(pb, al);
                        es::simd<uint16_t, AN> y1 = es::block_load<uint16_t, AN>(pb + ps, al);
                        es::simd<uint16_t, AN> y2 = es::block_load<uint16_t, AN>(pb + 2u * ps, al);
                        c = ex::dpas<8, 8, float, float>(c, B1, es::simd<bf16, AN>(y0.template bit_cast_view<bf16>()));
                        c = ex::dpas<8, 8, float, float>(c, B1, es::simd<bf16, AN>(y1.template bit_cast_view<bf16>()));
                        c = ex::dpas<8, 8, float, float>(c, B1, es::simd<bf16, AN>(y2.template bit_cast_view<bf16>()));
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                            g.template select<16, 1>(128 * m + 16 * t) =
                                esx::fma(d1, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                         es::simd<float, 16>(g.template select<16, 1>(128 * m + 16 * t)));
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < NT; ++m)
                if (tb + m < ntl)
                    es::slm_block_store<float, 128>(xdw::slm_off(NTT, gi, tb + m), g.template select<128, 1>(128 * m));
        }

        es::barrier();

        // Phase 2: ALL TS * NG threads run parallel per-token SLM fold + SeqRow attn_tail (zero ob traffic!)
        if (lid >= mst) return;

        const es::simd<uint32_t, 16> o3(0u, 12u), o4(0u, 16u);
        const float *tp = cw + static_cast<size_t>(r16) * 64u;
        const es::simd<float, 16> w0 = es::gather<float, 16>(tp, o4);
        const es::simd<float, 16> w1 = es::gather<float, 16>(tp, o4 + 4u);
        const es::simd<float, 16> w2 = es::gather<float, 16>(tp, o4 + 8u);
        const es::simd<float, 16> w3 = es::gather<float, 16>(tp, o4 + 12u);
        const uint32_t zmask = static_cast<uint32_t>(scale < -1e30f); // opaque 0 preventing FMA contraction of rv + o

        for (int tk = lid; tk < mst; tk += TS * NG) {
            const int tt = tk >> 3;
            const int t = tk & 7;
            es::simd<float, 16> x3 = 0.0f;
#pragma unroll
            for (int q = 0; q < NG; ++q)
                x3 = x3 + es::slm_block_load<float, 16>(xdw::slm_off(NTT, q, tt) + static_cast<uint32_t>(t * 64));

            const float *si = mr[tk].st_in + static_cast<size_t>(off + r16 * 16) * CONV_ST;
            const es::simd<float, 16> a0 = es::gather<float, 16>(si, o3);
            const es::simd<float, 16> a1 = es::gather<float, 16>(si, o3 + 4u);
            const es::simd<float, 16> a2 = es::gather<float, 16>(si, o3 + 8u);

            es::simd<float, 16> s = kdetail::mac16(es::simd<float, 16>(0.0f), a0, w0);
            s = kdetail::mac16(s, a1, w1);
            s = kdetail::mac16(s, a2, w2);
            s = kdetail::mac16(s, x3, w3);
            es::simd<float, 16> o = (x3 + s) * scale;

            const size_t yoff = static_cast<size_t>(tk) * ROWS + static_cast<size_t>(r16 * 16);
            es::block_store<float, 16>(attn_out + yoff, o);
            if (inpSA) {
                es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
                const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
                const es::simd<float, 16> rv = es::block_load<float, 16>(inpSA + yoff, al);
                es::block_store<float, 16>(ffn_inp + yoff, rv + o_rnd);
            }
            float *so = mr[tk].st_out + static_cast<size_t>(off + r16 * 16) * CONV_ST;
            es::scatter<float, 16>(so, o3, a1);
            es::scatter<float, 16>(so, o3 + 4u, a2);
            es::scatter<float, 16>(so, o3 + 8u, x3);
        }
    }
};

inline sycl::event launch_wo_tail(sycl::queue &q, const Plan &plan, bool nt4 = true) {
    detail::require(plan.valid(), "launch_wo_tail: invalid plan");
    const Spec &s = plan.spec();
    if (s.mp == 16) {
        constexpr size_t WG = static_cast<size_t>(1 * NG);
        return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(NRB) * WG), sycl::range<1>(WG)),
                              XWideWoTailK<2, 1>{s.W, s.P, s.cw, s.mr, s.attn_out, s.inpSA, s.ffn_inp, s.off, s.mst, s.scale});
    }
    if (nt4) {
        constexpr size_t WG = static_cast<size_t>(1 * NG);
        return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(NRB) * WG), sycl::range<1>(WG)),
                              XWideWoTailK<4, 1>{s.W, s.P, s.cw, s.mr, s.attn_out, s.inpSA, s.ffn_inp, s.off, s.mst, s.scale});
    }
    constexpr size_t WG = static_cast<size_t>(2 * NG);
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(NRB) * WG), sycl::range<1>(WG)),
                          XWideWoTailK<2, 2>{s.W, s.P, s.cw, s.mr, s.attn_out, s.inpSA, s.ffn_inp, s.off, s.mst, s.scale});
}

#endif // !INK_XWT_HOST_ONLY && !INK_NO_FMA

} // namespace ink::xwt
