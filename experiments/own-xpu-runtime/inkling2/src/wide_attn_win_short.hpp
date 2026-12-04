#pragma once
// wide_attn_win_short.hpp: Win 61B — Short-Window Wide SWA Attention + Fused Prep (+ Optional PE Split)
// (namespace ink::awns)
//
// Lever #61B-1: WideAttnWinShortK<WGT, false, false>, WGT in {128, 256, 512}
//   - Sizes WG to smallest WGT >= batch's max live key count nk_max.
//   - Supports BOTH ring9 (1152-slot tight ring) AND power-of-two mask rings (km >= 127).
//   - SLM shrinks 28,440 B (WGT=1024) -> 15,768 B (512) -> 9,432 B (256) -> 6,264 B (128).
//   - 0-ULP bit-exact vs awnw::WideAttnWinNormK in BOTH FMA and -DINK_NO_FMA.
//
// Lever #61B-2: WideAttnWinShortK<WGT, true, false>, WGT in {128, 256, 512, 1024}
//   - Folds WidePrepDirectK (windowed layers, !full) into Phase 0 of each (t, kvh) WG:
//     * SG 0..2: clip 3 Q heads -> SLM qs[3*128] (no global Q write)
//     * SG 3:    K conv + clip -> global Kc[p_slot] + SLM kh[128] + st_out (scalar w[4], 0 priv)
//     * SG 4:    V conv + RMS  -> global Vc[p_slot] + SLM vh[128] + st_out (scalar w[4], 0 priv)
//     * SG 5..7: clip 3 R heads -> SLM rv[3*16] (including exact 7x tot += 0.0f)
//   - Zero global fence / zero global RAW: Phase 2 reads j == p (and inactive lanes) from SLM kh,
//     computes exact 16-step inline relative bias chain from rel_bias & SLM rv; Phase 7 forces the
//     block/16-key chunk containing p through the scalar loop reading SLM vh[lc] at j == p.
//   - Extra SLM: 704 B (kh[128] half + vh[128] half + rv[48] float).
//   - 0-ULP bit-exact vs WidePrepDirectK + WideAttnWinNormK in BOTH FMA and -DINK_NO_FMA.
//
// Optional sub-cell B2-PE: WideAttnWinShortK<WGT, true, true>, WGT in {128, 256, 512, 1024}
//   - Phase 8 also writes the 3 BF16 PE parts (split3, xd::splite<MP> layout, MP=16 or 32)
//     directly to pe_out (with t==0 zeroing padded rows ntok..MP-1), eliminating 40 xw_split launches/step.
//
// All kernels target grf_size<128>, sub_group_size<16>, 0 B private memory, 0 B spill.

#include "live_plan.hpp"
#include "swa_ring_plan.hpp"

#include <algorithm>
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
#include <vector>

#ifndef INK_AWNS_HOST_ONLY
#include "bfsplit.hpp"
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#endif

namespace ink::awns {

inline constexpr int G = 3;
inline constexpr int GH = 3;
inline constexpr int HD = 128;
inline constexpr int SG_SIZE = 16;
inline constexpr int AW = 128;
inline constexpr int PVB = 128;
inline constexpr int CS = 1;
inline constexpr int CH = HD / CS;
inline constexpr int WIN_MAX = 1024;
inline constexpr int M_MIN = 9;
inline constexpr int M_MAX = 32;
inline constexpr int NH_REQ = 24;
inline constexpr int NKVH_REQ = 8;
inline constexpr int KD_REQ = NKVH_REQ * HD; // 1024
inline constexpr int NR_REQ = 16;
inline constexpr int EXT_REQ = 1024;
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;
inline constexpr int NKVH_MAX = 256;
inline constexpr int EXT_MAX = 65536;
inline constexpr int KM_MIN = PVB - 1; // 127
inline constexpr int POS_INT_MARGIN = 2048;
inline constexpr int PROD_E = 2304;
inline constexpr size_t KV_ST_SLICE_F = static_cast<size_t>(2 * KD_REQ) * CONV_ST;              // 6,144 floats
inline constexpr size_t PROD_ST_SLOT_F = static_cast<size_t>(2 * KD_REQ + 2 * PROD_E) * CONV_ST; // 19,968 floats
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_PE = 16;
inline constexpr size_t ALIGN_KV = 32; // 16 x binary16

static_assert(PROD_ST_SLOT_F == 19968u, "ink::awns production state slot extent");

constexpr bool wgt_ok(int wgt) noexcept {
    return wgt == 128 || wgt == 256 || wgt == 512 || wgt == 1024;
}

constexpr int select_wgt(int nk_max) noexcept {
    if (nk_max <= 128) return 128;
    if (nk_max <= 256) return 256;
    if (nk_max <= 512) return 512;
    return 1024;
}

constexpr int safe_pos_max(bool is_ring9) noexcept {
    const int gen_max = std::numeric_limits<int>::max() - POS_INT_MARGIN;
    return is_ring9 ? (swa9::MAX_ATTN_POS < gen_max ? swa9::MAX_ATTN_POS : gen_max) : gen_max;
}

constexpr bool km_mask_ok(int km) noexcept {
    if (km < KM_MIN) return false;
    const uint32_t u = static_cast<uint32_t>(km);
    return (u & (u + 1u)) == 0u;
}

constexpr int wide_pe_mp(int ntok) noexcept {
    return ntok <= 16 ? 16 : 32;
}

template <int WGT, bool FUSE_PREP = false>
constexpr size_t slm_bytes() noexcept {
    static_assert(wgt_ok(WGT), "WGT must be 128, 256, 512, or 1024");
    constexpr int NS = WGT / SG_SIZE;
    constexpr int NB = WGT / PVB + 1;
    const size_t base_f = static_cast<size_t>(GH * HD) +
                          static_cast<size_t>(GH * WGT) +
                          static_cast<size_t>(GH * NB * CH) +
                          static_cast<size_t>(GH * NS) +
                          static_cast<size_t>(2 * GH);
    const size_t extra_b = FUSE_PREP
                               ? (static_cast<size_t>(HD) * 2u + static_cast<size_t>(HD) * 2u +
                                  static_cast<size_t>(GH * NR_REQ) * sizeof(float))
                               : 0u;
    return base_f * sizeof(float) + extra_b;
}

static_assert(slm_bytes<128, false>() == 6264u, "WGT=128 unfused SLM = 6,264 B");
static_assert(slm_bytes<256, false>() == 9432u, "WGT=256 unfused SLM = 9,432 B");
static_assert(slm_bytes<512, false>() == 15768u, "WGT=512 unfused SLM = 15,768 B");
static_assert(slm_bytes<1024, false>() == 28440u, "WGT=1024 unfused SLM = 28,440 B");
static_assert(slm_bytes<128, true>() == 6968u, "WGT=128 fused SLM = 6,968 B");
static_assert(slm_bytes<256, true>() == 10136u, "WGT=256 fused SLM = 10,136 B");
static_assert(slm_bytes<512, true>() == 16472u, "WGT=512 fused SLM = 16,472 B");
static_assert(slm_bytes<1024, true>() == 29144u, "WGT=1024 fused SLM = 29,144 B");

#ifdef INK_AWNS_HOST_ONLY
using Half = uint16_t;
struct SeqRow {
    const float *st_in = nullptr;
    float *st_out = nullptr;
    Half *Kc = nullptr;
    Half *Vc = nullptr;
    const float *tau = nullptr;
    int pos = 0;
    int pad = 0;
};
#else
using Half = sycl::half;
using SeqRow = ink::fz::SeqRow;
#endif

static_assert(sizeof(Half) == 2 && alignof(Half) == 2, "ink::awns::Half must be 2B");

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0 && (reinterpret_cast<uintptr_t>(p) % align) == 0u;
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline bool mul3_ok(size_t a, size_t b, size_t c, size_t &out) noexcept {
    size_t ab = 0;
    return mul_ok(a, b, ab) && mul_ok(ab, c, out);
}
inline bool range_ok(const void *p, size_t nb) noexcept {
    if (!p) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return nb <= std::numeric_limits<uintptr_t>::max() - lo;
}
inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const uintptr_t xa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t xb = reinterpret_cast<uintptr_t>(b);
    if (na > std::numeric_limits<uintptr_t>::max() - xa || nb > std::numeric_limits<uintptr_t>::max() - xb)
        return true;
    return xa < xb + nb && xb < xa + na;
}
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::awns::Plan: ") + msg);
}

} // namespace detail

// ============================================================================
// Lever #61B-1: Unfused Short-Window Wide SWA Attention Plan (WGT in {128,256,512,1024})
// ============================================================================

struct Input {
    const float *Q = nullptr;
    const float *tab = nullptr;
    const float *sink = nullptr;
    const float *gate = nullptr;
    float *out = nullptr;
    const SeqRow *mr = nullptr;
    const SeqRow *mr_host = nullptr;
    int vld = 0;
    int ntok = 0;
    int nh = 0;
    int nkvh = 0;
    int hd = 0;
    int ext = 0;
    int win = 0;
    float scale = 0.0f;
    int km = 0;
    bool is_ring9 = false;
    bool skip = true;
    size_t q_floats = 0;
    size_t tab_floats = 0;
    size_t sink_floats = 0;
    size_t gate_floats = 0;
    size_t out_floats = 0;
    size_t mr_count = 0;
    size_t k_slot_halves = 0;
    size_t v_slot_halves = 0;
    size_t st_slot_floats = 0;
};

template <int WGT>
class ShortPlan {
    static_assert(wgt_ok(WGT), "ShortPlan: WGT must be 128, 256, 512, or 1024");
    static constexpr int NB = WGT / PVB + 1;

public:
    ShortPlan() = delete;
    ShortPlan(const ShortPlan &) = default;
    ShortPlan(ShortPlan &&) = default;
    ShortPlan &operator=(const ShortPlan &) = delete;
    ShortPlan &operator=(ShortPlan &&) = delete;

    static ShortPlan make(const Input &in) {
        using namespace detail;
        require(in.hd == HD, "hd must be 128");
        require(in.nkvh >= 1 && in.nkvh <= NKVH_MAX, "nkvh out of range [1, 256]");
        require(in.nh == in.nkvh * G, "nh must equal nkvh * 3");
        require(in.ntok >= M_MIN && in.ntok <= M_MAX, "ntok must be in [9, 32]");
        require(in.ext >= 1 && in.ext <= EXT_MAX, "ext out of range [1, 65536]");
        require(in.win >= 1 && in.win <= WIN_MAX, "win out of range [1, 1024]");
        require(std::isfinite(in.scale), "scale must be finite");
        if (in.is_ring9) {
            require(in.vld == swa9::RING, "ring9 requires vld == 1152");
            require(in.km == 0, "ring9 requires km == 0");
        } else {
            require(km_mask_ok(in.km), "mask mode requires km = (power-of-two - 1) >= 127");
            const uint64_t ring_pos = static_cast<uint64_t>(static_cast<uint32_t>(in.km)) + 1ull;
            require(static_cast<uint64_t>(in.win) <= ring_pos, "mask ring size (km + 1) must be >= win");
            require(in.vld >= PVB && (in.vld % SG_SIZE) == 0, "vld must be >= 128 and multiple of 16");
        }

        require(in.Q && in.tab && in.sink && in.gate && in.out && in.mr && in.mr_host, "null pointer");
        require(aligned_ok(in.Q, ALIGN_F32) && aligned_ok(in.tab, ALIGN_F32) &&
                    aligned_ok(in.sink, ALIGN_F32) && aligned_ok(in.gate, ALIGN_F32) &&
                    aligned_ok(in.out, ALIGN_F32) &&
                    aligned_ok(in.mr, alignof(SeqRow)) && aligned_ok(in.mr_host, alignof(SeqRow)),
                "misaligned buffer");

        size_t q_need = 0, tab_need = 0, sink_need = 0, mr_bytes = 0;
        require(mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), static_cast<size_t>(HD), q_need),
                "Q element count overflow");
        require(mul3_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), static_cast<size_t>(in.ext), tab_need),
                "tab element count overflow");
        require(mul_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nh), sink_need),
                "sink element count overflow");
        require(in.q_floats >= q_need && in.tab_floats >= tab_need && in.sink_floats >= sink_need &&
                    in.gate_floats >= q_need && in.out_floats >= q_need,
                "dense buffer capacity insufficient");
        require(in.mr_count >= static_cast<size_t>(in.ntok) &&
                    mul_ok(static_cast<size_t>(in.ntok), sizeof(SeqRow), mr_bytes) &&
                    range_ok(in.mr, mr_bytes) && range_ok(in.mr_host, mr_bytes),
                "mr/mr_host capacity/range invalid");

        size_t q_bytes = 0, tab_bytes = 0, sink_bytes = 0;
        require(mul_ok(q_need, sizeof(float), q_bytes) && mul_ok(tab_need, sizeof(float), tab_bytes) &&
                    mul_ok(sink_need, sizeof(float), sink_bytes),
                "byte size overflow");
        require(range_ok(in.Q, q_bytes) && range_ok(in.tab, tab_bytes) && range_ok(in.sink, sink_bytes) &&
                    range_ok(in.gate, q_bytes) && range_ok(in.out, q_bytes),
                "address range overflow");

        require(!ranges_overlap(in.out, q_bytes, in.Q, q_bytes), "out overlaps Q");
        require(!ranges_overlap(in.out, q_bytes, in.tab, tab_bytes), "out overlaps tab");
        require(!ranges_overlap(in.out, q_bytes, in.sink, sink_bytes), "out overlaps sink");
        require(!ranges_overlap(in.out, q_bytes, in.gate, q_bytes), "out overlaps gate");
        require(!ranges_overlap(in.out, q_bytes, in.mr, mr_bytes), "out overlaps mr");

        const int p_max = safe_pos_max(in.is_ring9);
        size_t k_bytes = 0, v_bytes = 0, st_bytes = 0;
        require(mul_ok(in.k_slot_halves, sizeof(Half), k_bytes) && mul_ok(in.v_slot_halves, sizeof(Half), v_bytes),
                "Kc/Vc byte size overflow");
        if (in.st_slot_floats > 0)
            require(mul_ok(in.st_slot_floats, sizeof(float), st_bytes), "st_slot_floats byte size overflow");

        int nk_max = 0;
        size_t v_need_halves = 0;
        require(mul3_ok(static_cast<size_t>(in.nkvh), static_cast<size_t>(HD), static_cast<size_t>(in.vld), v_need_halves),
                "Vc element count overflow");
        require(in.v_slot_halves >= v_need_halves, "v_slot_halves insufficient");

        for (int t = 0; t < in.ntok; ++t) {
            const SeqRow &r = in.mr_host[t];
            const int p = r.pos;
            require(p >= 0 && p <= p_max, "mr_host pos out of safe range");
            const int lo = std::max(0, p - in.win + 1);
            const int nk = p - lo + 1;
            const int nb = p / PVB - lo / PVB + 1;
            require(nk >= 1 && nk <= WGT, "row key count exceeds WGT");
            require(nb >= 1 && nb <= NB, "row PV block count exceeds NB");
            if (nk > nk_max) nk_max = nk;

            size_t row_slots = 0;
            if (in.is_ring9) {
                row_slots = static_cast<size_t>(swa9::RING);
            } else {
                const uint64_t ring_pos = static_cast<uint64_t>(static_cast<uint32_t>(in.km)) + 1ull;
                require(static_cast<uint64_t>(nk) <= ring_pos, "row key count exceeds ring capacity");
                const uint64_t span = static_cast<uint64_t>(p) - static_cast<uint64_t>(lo);
                const uint64_t lo_s = static_cast<uint64_t>(lo & in.km);
                const uint64_t hi_s = static_cast<uint64_t>(p & in.km);
                const uint64_t ms = (span >= static_cast<uint64_t>(in.km) || lo_s > hi_s)
                                        ? static_cast<uint64_t>(in.km)
                                        : hi_s;
                require(ms + 1u <= static_cast<uint64_t>(in.vld), "mask accessed slot exceeds vld");
                row_slots = static_cast<size_t>(ms + 1u);
            }
            size_t k_need_halves = 0;
            require(mul3_ok(row_slots, static_cast<size_t>(in.nkvh), static_cast<size_t>(HD), k_need_halves),
                    "Kc element count overflow");
            require(in.k_slot_halves >= k_need_halves, "k_slot_halves insufficient");

            require(r.Kc && r.Vc, "mr_host null Kc/Vc");
            require(aligned_ok(r.Kc, ALIGN_KV) && aligned_ok(r.Vc, ALIGN_KV), "mr_host Kc/Vc must be 32B aligned");
            require(range_ok(r.Kc, k_bytes) && range_ok(r.Vc, v_bytes), "mr_host Kc/Vc range overflow");
            require(!ranges_overlap(in.out, q_bytes, r.Kc, k_bytes), "out overlaps Kc");
            require(!ranges_overlap(in.out, q_bytes, r.Vc, v_bytes), "out overlaps Vc");
            if (r.st_in || r.st_out) {
                require(in.st_slot_floats >= PROD_ST_SLOT_F, "st_slot_floats insufficient for live st_in/st_out");
                if (r.st_in) {
                    require(range_ok(r.st_in, st_bytes), "st_in range overflow");
                    require(!ranges_overlap(in.out, q_bytes, r.st_in, st_bytes), "out overlaps st_in");
                }
                if (r.st_out) {
                    require(range_ok(r.st_out, st_bytes), "st_out range overflow");
                    require(!ranges_overlap(in.out, q_bytes, r.st_out, st_bytes), "out overlaps st_out");
                }
            }
        }
        return ShortPlan(in, nk_max);
    }

    const Input &in() const noexcept { return in_; }
    int nk_max() const noexcept { return nk_max_; }
    size_t total_wgs() const noexcept { return static_cast<size_t>(in_.ntok) * static_cast<size_t>(in_.nkvh); }
    bool valid() const noexcept { return valid_; }

private:
    Input in_{};
    int nk_max_ = 0;
    bool valid_ = false;
    ShortPlan(const Input &in, int nk_max) noexcept : in_(in), nk_max_(nk_max), valid_(true) {}
};

// ============================================================================
// Lever #61B-2 (+ Optional B2-PE): Fused Prep + Wide SWA Attention Plan
// ============================================================================

struct FusedInput {
    // Geometry & scalars
    int ntok = 0;
    int nh = 0;        // must be 24
    int nkvh = 0;      // must be 8
    int hd = 0;        // must be 128
    int nr = 0;        // must be 16
    int ext = 0;       // must be 1024
    int win = 0;       // [1, 1024]
    int k_cap_pos = 0; // owned position capacity of Kc
    int vld = 0;       // 1152 for ring9, >= km+1 and multiple of 16 for mask
    int km = 0;        // 0 for ring9, pow2-1 >= 127 for mask
    bool is_ring9 = false;
    bool skip = true;

    float scale = 0.0f;
    float qk_clip = 0.0f;
    float rel_clip_thr = 0.0f;
    float eps = 0.0f;
    float kv_scale = 0.0f;

    // Read-only inputs
    const float *Q = nullptr;        // raw unclipped Q [ntok, 24, 128]
    const float *q_clip = nullptr;   // [24, 128]
    const float *Kr = nullptr;       // [ntok, 1024]
    const float *Vr = nullptr;       // [ntok, 1024]
    const float *k_conv = nullptr;   // [1024, 4]
    const float *v_conv = nullptr;   // [1024, 4]
    const float *R = nullptr;        // [ntok, 24, 16]
    const float *rel_clip = nullptr; // [24, 16]
    const float *rel_bias = nullptr; // [1024, 16]
    const float *sink = nullptr;     // [ntok, 24]
    const float *gate = nullptr;     // [ntok, 24, 128]

    // Outputs
    float *out = nullptr;            // [ntok, 24, 128] (required if !FUSE_PE; optional if FUSE_PE)
    uint16_t *pe_out = nullptr;      // [3, 3072 * pe_mp] (required if FUSE_PE, must be null if !FUSE_PE)
    int pe_mp = 0;                   // 16 (ntok <= 16) or 32 (17..32) when FUSE_PE

    // Multi-sequence row table
    const SeqRow *mr = nullptr;
    const SeqRow *mr_host = nullptr;

    // Buffer extents (in elements)
    size_t q_floats = 0;
    size_t q_clip_floats = 0;
    size_t kr_floats = 0;
    size_t vr_floats = 0;
    size_t k_conv_floats = 0;
    size_t v_conv_floats = 0;
    size_t r_floats = 0;
    size_t rel_clip_floats = 0;
    size_t rel_bias_floats = 0;
    size_t sink_floats = 0;
    size_t gate_floats = 0;
    size_t out_floats = 0;
    size_t pe_u16_cap = 0;
    size_t mr_count = 0;
    size_t st_slot_floats = 0;
    size_t k_slot_halves = 0;
    size_t v_slot_halves = 0;
};

template <int WGT, bool FUSE_PE = false>
class FusedPlan {
    static_assert(wgt_ok(WGT), "FusedPlan: WGT must be 128, 256, 512, or 1024");
    static constexpr int NB = WGT / PVB + 1;

public:
    FusedPlan() = delete;
    FusedPlan(const FusedPlan &) = default;
    FusedPlan(FusedPlan &&) = default;
    FusedPlan &operator=(const FusedPlan &) = delete;
    FusedPlan &operator=(FusedPlan &&) = delete;

    static FusedPlan make(const FusedInput &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ntok must be in [9, 32]");
        if constexpr (WGT == 512) {
            require(s.ntok >= 16, "FusedPlan<512>: ntok must be in [16, 32]");
        }
        require(s.nh == NH_REQ && s.nkvh == NKVH_REQ && s.hd == HD && s.nr == NR_REQ && s.ext == EXT_REQ,
                "unsupported geometry (requires nh=24 nkvh=8 hd=128 nr=16 ext=1024)");
        require(s.win >= 1 && s.win <= WIN_MAX, "win out of range [1, 1024]");
        require(std::isfinite(s.scale) &&
                    std::isfinite(s.qk_clip) && s.qk_clip > 0.0f &&
                    std::isfinite(s.rel_clip_thr) && s.rel_clip_thr > 0.0f &&
                    std::isfinite(s.eps) && s.eps >= 0.0f &&
                    std::isfinite(s.kv_scale) && s.kv_scale > 0.0f,
                "invalid scalar hyperparams");

        const bool is_lin = !s.is_ring9 && s.km == std::numeric_limits<int>::max();
        if (s.is_ring9) {
            require(s.k_cap_pos == swa9::RING && s.vld == swa9::RING && s.km == 0,
                    "ring9 requires k_cap_pos == 1152, vld == 1152, km == 0");
        } else if (is_lin) {
            require(s.k_cap_pos >= 1 && s.vld >= PVB && (s.vld % SG_SIZE) == 0,
                    "linear mode requires k_cap_pos >= 1, vld >= 128 and multiple of 16");
        } else {
            require(km_mask_ok(s.km), "mask mode requires km = (power-of-two - 1) >= 127");
            const uint64_t ring_pos = static_cast<uint64_t>(static_cast<uint32_t>(s.km)) + 1ull;
            require(static_cast<uint64_t>(s.win) <= ring_pos, "mask ring size (km + 1) must be >= win");
            require(s.k_cap_pos >= PVB && static_cast<uint64_t>(s.k_cap_pos) >= ring_pos &&
                        s.vld >= PVB && (s.vld % SG_SIZE) == 0 && static_cast<uint64_t>(s.vld) >= ring_pos,
                    "k_cap_pos/vld invalid for mask ring");
        }

        require(s.Q && s.q_clip && s.Kr && s.Vr && s.k_conv && s.v_conv &&
                    s.R && s.rel_clip && s.rel_bias && s.sink && s.gate && s.mr && s.mr_host,
                "null required input pointer");
        if constexpr (FUSE_PE) {
            require(s.pe_out != nullptr, "FUSE_PE requires non-null pe_out");
            require(s.pe_mp == wide_pe_mp(s.ntok), "pe_mp must match wide_pe_mp(ntok) (16 or 32)");
            require(aligned_ok(s.pe_out, ALIGN_PE), "pe_out must be 16B aligned");
        } else {
            require(s.out != nullptr, "out must be non-null");
            require(s.pe_out == nullptr, "pe_out must be null when !FUSE_PE");
        }
        if (s.out) require(aligned_ok(s.out, ALIGN_F32), "out misaligned");

        require(aligned_ok(s.Q, ALIGN_F32) && aligned_ok(s.q_clip, ALIGN_F32) &&
                    aligned_ok(s.Kr, ALIGN_F32) && aligned_ok(s.Vr, ALIGN_F32) &&
                    aligned_ok(s.k_conv, ALIGN_PE) && aligned_ok(s.v_conv, ALIGN_PE) &&
                    aligned_ok(s.R, ALIGN_F32) && aligned_ok(s.rel_clip, ALIGN_F32) &&
                    aligned_ok(s.rel_bias, ALIGN_PE) && aligned_ok(s.sink, ALIGN_F32) &&
                    aligned_ok(s.gate, ALIGN_F32) &&
                    aligned_ok(s.mr, alignof(SeqRow)) && aligned_ok(s.mr_host, alignof(SeqRow)),
                "misaligned buffer");

        const size_t nq = static_cast<size_t>(s.ntok) * NH_REQ;
        const size_t q_need = nq * HD;
        const size_t q_clip_need = static_cast<size_t>(NH_REQ) * HD;
        const size_t kv_need = static_cast<size_t>(s.ntok) * KD_REQ;
        const size_t conv_need = static_cast<size_t>(KD_REQ) * CONV_W;
        const size_t r_need = nq * NR_REQ;
        const size_t rel_clip_need = static_cast<size_t>(NH_REQ) * NR_REQ;
        const size_t rel_bias_need = static_cast<size_t>(EXT_REQ) * NR_REQ;
        const size_t sink_need = nq;
        const size_t pe_need = FUSE_PE ? (3u * static_cast<size_t>(NH_REQ * HD) * static_cast<size_t>(s.pe_mp)) : 0u;

        require(s.q_floats >= q_need && s.q_clip_floats >= q_clip_need &&
                    s.kr_floats >= kv_need && s.vr_floats >= kv_need &&
                    s.k_conv_floats >= conv_need && s.v_conv_floats >= conv_need &&
                    s.r_floats >= r_need && s.rel_clip_floats >= rel_clip_need &&
                    s.rel_bias_floats >= rel_bias_need &&
                    s.sink_floats >= sink_need && s.gate_floats >= q_need,
                "input buffer capacity insufficient");
        if (s.out) require(s.out_floats >= q_need, "out buffer capacity insufficient");
        if constexpr (FUSE_PE) require(s.pe_u16_cap >= pe_need, "pe_out buffer capacity insufficient");

        const size_t q_b = q_need * sizeof(float);
        const size_t qc_b = q_clip_need * sizeof(float);
        const size_t kv_b = kv_need * sizeof(float);
        const size_t cv_b = conv_need * sizeof(float);
        const size_t r_b = r_need * sizeof(float);
        const size_t rc_clip_b = rel_clip_need * sizeof(float);
        const size_t rb_b = rel_bias_need * sizeof(float);
        const size_t sink_b = sink_need * sizeof(float);
        const size_t pe_b = pe_need * sizeof(uint16_t);
        const size_t mr_b = static_cast<size_t>(s.ntok) * sizeof(SeqRow);

        require(s.mr_count >= static_cast<size_t>(s.ntok) && range_ok(s.mr, mr_b) && range_ok(s.mr_host, mr_b),
                "mr/mr_host capacity/range invalid");
        require(range_ok(s.Q, q_b) && range_ok(s.q_clip, qc_b) &&
                    range_ok(s.Kr, kv_b) && range_ok(s.Vr, kv_b) &&
                    range_ok(s.k_conv, cv_b) && range_ok(s.v_conv, cv_b) &&
                    range_ok(s.R, r_b) && range_ok(s.rel_clip, rc_clip_b) &&
                    range_ok(s.rel_bias, rb_b) && range_ok(s.sink, sink_b) &&
                    range_ok(s.gate, q_b),
                "input address range overflow");
        if (s.out) require(range_ok(s.out, q_b), "out range overflow");
        if constexpr (FUSE_PE) require(range_ok(s.pe_out, pe_b), "pe_out range overflow");

        auto check_no_input_overlap = [&](const void *o, size_t ob, const char *name) {
            require(!ranges_overlap(o, ob, s.Q, q_b), (std::string(name) + " overlaps Q").c_str());
            require(!ranges_overlap(o, ob, s.q_clip, qc_b), (std::string(name) + " overlaps q_clip").c_str());
            require(!ranges_overlap(o, ob, s.Kr, kv_b), (std::string(name) + " overlaps Kr").c_str());
            require(!ranges_overlap(o, ob, s.Vr, kv_b), (std::string(name) + " overlaps Vr").c_str());
            require(!ranges_overlap(o, ob, s.k_conv, cv_b), (std::string(name) + " overlaps k_conv").c_str());
            require(!ranges_overlap(o, ob, s.v_conv, cv_b), (std::string(name) + " overlaps v_conv").c_str());
            require(!ranges_overlap(o, ob, s.R, r_b), (std::string(name) + " overlaps R").c_str());
            require(!ranges_overlap(o, ob, s.rel_clip, rc_clip_b), (std::string(name) + " overlaps rel_clip").c_str());
            require(!ranges_overlap(o, ob, s.rel_bias, rb_b), (std::string(name) + " overlaps rel_bias").c_str());
            require(!ranges_overlap(o, ob, s.sink, sink_b), (std::string(name) + " overlaps sink").c_str());
            require(!ranges_overlap(o, ob, s.gate, q_b), (std::string(name) + " overlaps gate").c_str());
            require(!ranges_overlap(o, ob, s.mr, mr_b), (std::string(name) + " overlaps mr").c_str());
        };
        if (s.out) check_no_input_overlap(s.out, q_b, "out");
        if constexpr (FUSE_PE) {
            check_no_input_overlap(s.pe_out, pe_b, "pe_out");
            if (s.out) require(!ranges_overlap(s.out, q_b, s.pe_out, pe_b), "out overlaps pe_out");
        }

        size_t st_slot_b = 0, k_slot_b = 0, v_slot_b = 0, min_k_h = 0, min_v_h = 0;
        require(s.st_slot_floats >= PROD_ST_SLOT_F && mul_ok(s.st_slot_floats, sizeof(float), st_slot_b),
                "st_slot_floats must cover full production conv_n (19,968 floats)");
        require(mul_ok(static_cast<size_t>(s.k_cap_pos), static_cast<size_t>(KD_REQ), min_k_h) &&
                    mul_ok(static_cast<size_t>(s.vld), static_cast<size_t>(KD_REQ), min_v_h),
                "Kc/Vc element count overflow");
        require(s.k_slot_halves >= min_k_h && s.v_slot_halves >= min_v_h &&
                    mul_ok(s.k_slot_halves, sizeof(Half), k_slot_b) &&
                    mul_ok(s.v_slot_halves, sizeof(Half), v_slot_b),
                "Kc/Vc slot capacity/overflow invalid");

        const int p_max = safe_pos_max(s.is_ring9);
        const uint64_t ring_slots = s.is_ring9
                                        ? static_cast<uint64_t>(swa9::RING)
                                        : (static_cast<uint64_t>(static_cast<uint32_t>(s.km)) + 1ull);
        int nk_max = 0;

        for (int t = 0; t < s.ntok; ++t) {
            const SeqRow &r = s.mr_host[t];
            const int p = r.pos;
            require(p >= 0 && p <= p_max, "mr_host pos out of safe range");
            if (is_lin) {
                require(p < s.k_cap_pos && p < s.vld, "linear mode pos exceeds k_cap_pos or vld");
            }
            const int lo = std::max(0, p - s.win + 1);
            const int nk = p - lo + 1;
            const int nb = p / PVB - lo / PVB + 1;
            require(nk >= 1 && nk <= WGT, "row key count exceeds WGT");
            require(nb >= 1 && nb <= NB, "row PV block count exceeds NB");
            // Guarantee slot_of(p) never collides with any older live key j in [lo, p-1]!
            require(static_cast<uint64_t>(nk) <= ring_slots, "row key count exceeds ring capacity (slot collision)");
            if (nk > nk_max) nk_max = nk;

            require(r.st_in && r.st_out && r.Kc && r.Vc, "mr_host null st_in/st_out/Kc/Vc");
            require(aligned_ok(r.st_in, ALIGN_F32) && aligned_ok(r.st_out, ALIGN_F32), "mr_host st_in/st_out misaligned");
            require(aligned_ok(r.Kc, ALIGN_KV) && aligned_ok(r.Vc, ALIGN_KV), "mr_host Kc/Vc must be 32B aligned");
            require(range_ok(r.st_in, st_slot_b) && range_ok(r.st_out, st_slot_b) &&
                        range_ok(r.Kc, k_slot_b) && range_ok(r.Vc, v_slot_b),
                    "mr_host buffer range overflow");

            check_no_input_overlap(r.st_out, st_slot_b, "st_out");
            check_no_input_overlap(r.Kc, k_slot_b, "Kc");
            check_no_input_overlap(r.Vc, v_slot_b, "Vc");
            require(!ranges_overlap(r.Kc, k_slot_b, r.Vc, v_slot_b), "Kc overlaps Vc");

            if (s.out) {
                require(!ranges_overlap(s.out, q_b, r.st_in, st_slot_b) &&
                            !ranges_overlap(s.out, q_b, r.st_out, st_slot_b) &&
                            !ranges_overlap(s.out, q_b, r.Kc, k_slot_b) &&
                            !ranges_overlap(s.out, q_b, r.Vc, v_slot_b),
                        "out overlaps SeqRow buffers");
            }
            if constexpr (FUSE_PE) {
                require(!ranges_overlap(s.pe_out, pe_b, r.st_in, st_slot_b) &&
                            !ranges_overlap(s.pe_out, pe_b, r.st_out, st_slot_b) &&
                            !ranges_overlap(s.pe_out, pe_b, r.Kc, k_slot_b) &&
                            !ranges_overlap(s.pe_out, pe_b, r.Vc, v_slot_b),
                        "pe_out overlaps SeqRow buffers");
            }

            for (int k = 0; k < t; ++k) {
                const SeqRow &o = s.mr_host[k];
                require(!ranges_overlap(r.st_out, st_slot_b, o.st_out, st_slot_b), "participating st_out slots overlap");
                require(!ranges_overlap(r.st_in, st_slot_b, o.st_in, st_slot_b), "participating st_in slots overlap");
                require(!ranges_overlap(r.Kc, k_slot_b, o.Kc, k_slot_b), "participating Kc slots overlap");
                require(!ranges_overlap(r.Vc, v_slot_b, o.Vc, v_slot_b), "participating Vc slots overlap");
                require(!ranges_overlap(r.Kc, k_slot_b, o.Vc, v_slot_b) &&
                            !ranges_overlap(r.Vc, v_slot_b, o.Kc, k_slot_b),
                        "participating Kc/Vc cross-overlap");
            }
        }
        for (int t = 0; t < s.ntok; ++t) {
            const SeqRow &r = s.mr_host[t];
            for (int k = 0; k < s.ntok; ++k) {
                const SeqRow &o = s.mr_host[k];
                require(!ranges_overlap(r.st_out, st_slot_b, o.st_in, st_slot_b), "st_out overlaps live st_in");
                require(!ranges_overlap(r.st_out, st_slot_b, o.Kc, k_slot_b) &&
                            !ranges_overlap(r.st_out, st_slot_b, o.Vc, v_slot_b),
                        "st_out overlaps participating Kc/Vc");
                require(!ranges_overlap(r.Kc, k_slot_b, o.st_in, st_slot_b) &&
                            !ranges_overlap(r.Vc, v_slot_b, o.st_in, st_slot_b),
                        "Kc/Vc overlaps live st_in");
            }
        }
        return FusedPlan(s, nk_max);
    }

    const FusedInput &in() const noexcept { return in_; }
    int nk_max() const noexcept { return nk_max_; }
    size_t total_wgs() const noexcept { return static_cast<size_t>(in_.ntok) * static_cast<size_t>(in_.nkvh); }
    bool valid() const noexcept { return valid_; }

private:
    FusedInput in_{};
    int nk_max_ = 0;
    bool valid_ = false;
    FusedPlan(const FusedInput &in, int nk_max) noexcept : in_(in), nk_max_(nk_max), valid_(true) {}
};

// ============================================================================
// Host Emulation (ASan/UBSan bit-exact mirror, both FMA and -DINK_NO_FMA)
// ============================================================================

namespace host {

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

inline uint16_t bf_rn_host(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf_f_host(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}
inline void split3_host(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = bf_rn_host(x);
    const float r1 = add_f32(x, -bf_f_host(a));
    b = bf_rn_host(r1);
    c = bf_rn_host(add_f32(r1, -bf_f_host(b)));
}

inline float half_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 31u;
    const uint32_t man = h & 1023u;
    if (exp == 0u) {
        if (man == 0u) return std::bit_cast<float>(sign);
        const float v = std::ldexp(static_cast<float>(man), -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        if (man == 0u) return std::bit_cast<float>(sign | 0x7f800000u);
        return std::bit_cast<float>(sign | 0x7fc00000u | (man << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (man << 13));
}

inline uint16_t f32_to_half_bits_rne(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
        uint16_t qnan = static_cast<uint16_t>(0x7e00u | (mant >> 13));
        return static_cast<uint16_t>(sign | qnan);
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t q = m >> shift;
        const uint32_t rem = m & rem_mask;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

inline float sg_sum_host(const float v[SG_SIZE]) noexcept {
    float a[SG_SIZE];
    for (int i = 0; i < SG_SIZE; ++i) a[i] = v[i];
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        float b[SG_SIZE];
        for (int i = 0; i < SG_SIZE; ++i) b[i] = add_f32(a[i], a[i ^ o]);
        for (int i = 0; i < SG_SIZE; ++i) a[i] = b[i];
    }
    return a[0];
}

template <int WGT, bool FUSE_PE>
inline void emulate_fused(const FusedPlan<WGT, FUSE_PE> &plan) {
    const FusedInput &s = plan.in();
    constexpr int NS = WGT / SG_SIZE;
    constexpr int NB = WGT / PVB + 1;
    auto slot_of = [&](int pos) -> int {
        return s.is_ring9 ? swa9::ring_slot_mod9(pos) : (pos & s.km);
    };

    for (int t = 0; t < s.ntok; ++t) {
        const SeqRow &sr = s.mr_host[t];
        const int p = sr.pos;
        const int lo = std::max(0, p - s.win + 1);
        const int nk = p - lo + 1;
        const int p_slot = slot_of(p);
        const int nb = p / PVB - lo / PVB + 1;

        for (int kvh = 0; kvh < s.nkvh; ++kvh) {
            const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(s.nh) + static_cast<size_t>(kvh) * G;
            float qs[GH * HD];
            uint16_t kh[HD], vh[HD];
            float rv[GH * NR_REQ];

            // Phase 0: Q clip (SG 0..2)
            for (int g = 0; g < GH; ++g) {
                const int hh = kvh * G + g;
                const float *qr = s.Q + (row0 + static_cast<size_t>(g)) * HD;
                const float *qc = s.q_clip + static_cast<size_t>(hh) * HD;
                float v[8][SG_SIZE], tot = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    float v2[SG_SIZE];
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        v[k][ln] = mul_f32(qr[ln + SG_SIZE * k], qc[ln + SG_SIZE * k]);
                        v2[ln] = mul_f32(v[k][ln], v[k][ln]);
                    }
                    tot = add_f32(tot, sg_sum_host(v2));
                }
                const float norm = add_f32(mul_f32(std::sqrt(tot), 1.0f), 1e-6f);
                const float f = std::clamp(s.qk_clip / norm, 0.0f, 1.0f);
                for (int k = 0; k < 8; ++k)
                    for (int ln = 0; ln < SG_SIZE; ++ln)
                        qs[g * HD + ln + SG_SIZE * k] = mul_f32(v[k][ln], f);
            }

            // Phase 0: K & V conv + clip/RMS (SG 3, 4)
            for (int isv = 0; isv < 2; ++isv) {
                const float *xr = isv ? s.Vr : s.Kr;
                const float *cv = isv ? s.v_conv : s.k_conv;
                const int off = isv ? KD_REQ : 0;
                float v[8][SG_SIZE], tot = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    float v2[SG_SIZE];
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const int c = kvh * HD + ln + SG_SIZE * k;
                        float w[4];
                        w[0] = sr.st_in[static_cast<size_t>(off + c) * CONV_ST + 0];
                        w[1] = sr.st_in[static_cast<size_t>(off + c) * CONV_ST + 1];
                        w[2] = sr.st_in[static_cast<size_t>(off + c) * CONV_ST + 2];
                        w[3] = xr[static_cast<size_t>(t) * KD_REQ + static_cast<size_t>(c)];
                        float sm = 0.0f;
                        for (int i = 0; i < 4; ++i) sm = mac_f32(sm, w[i], cv[static_cast<size_t>(c) * 4u + static_cast<size_t>(i)]);
                        v[k][ln] = mul_f32(add_f32(w[3], sm), s.kv_scale);
                        v2[ln] = mul_f32(v[k][ln], v[k][ln]);
                        sr.st_out[static_cast<size_t>(off + c) * CONV_ST + 0] = w[1];
                        sr.st_out[static_cast<size_t>(off + c) * CONV_ST + 1] = w[2];
                        sr.st_out[static_cast<size_t>(off + c) * CONV_ST + 2] = w[3];
                    }
                    tot = add_f32(tot, sg_sum_host(v2));
                }
                const float f = !isv ? std::clamp(s.qk_clip / add_f32(mul_f32(std::sqrt(tot), 1.0f), 1e-6f), 0.0f, 1.0f)
                                     : (1.0f / std::sqrt(add_f32(tot / static_cast<float>(HD), s.eps)));
                for (int k = 0; k < 8; ++k) {
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const int cl = ln + SG_SIZE * k;
                        const int c = kvh * HD + cl;
                        const uint16_t xh = f32_to_half_bits_rne(mul_f32(v[k][ln], f));
                        if (isv) {
                            vh[cl] = xh;
                            reinterpret_cast<uint16_t *>(sr.Vc)[static_cast<size_t>(c) * static_cast<size_t>(s.vld) + static_cast<size_t>(p_slot)] = xh;
                        } else {
                            kh[cl] = xh;
                            reinterpret_cast<uint16_t *>(sr.Kc)[static_cast<size_t>(p_slot) * KD_REQ + static_cast<size_t>(c)] = xh;
                        }
                    }
                }
            }

            // Phase 0: R clip (SG 5..7)
            for (int g = 0; g < GH; ++g) {
                const int hh = kvh * G + g;
                const size_t row = row0 + static_cast<size_t>(g);
                float v[SG_SIZE], v2[SG_SIZE];
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    v[ln] = mul_f32(s.R[row * NR_REQ + static_cast<size_t>(ln)],
                                    s.rel_clip[static_cast<size_t>(hh) * NR_REQ + static_cast<size_t>(ln)]);
                    v2[ln] = mul_f32(v[ln], v[ln]);
                }
                float tot = 0.0f;
                tot = add_f32(tot, sg_sum_host(v2));
                for (int k = 1; k < 8; ++k) tot = add_f32(tot, 0.0f);
                const float norm = add_f32(mul_f32(std::sqrt(tot), 1.0f), 1e-6f);
                const float f = std::clamp(s.rel_clip_thr / norm, 0.0f, 1.0f);
                for (int ln = 0; ln < SG_SIZE; ++ln) rv[g * NR_REQ + ln] = mul_f32(v[ln], f);
            }

            // Phase 2: scores + per-SG maxima
            std::array<float, GH * WGT> S{};
            std::array<float, GH * NS> red{};
            for (int sgi = 0; sgi < NS; ++sgi) {
                float sg_max[GH] = {-INFINITY, -INFINITY, -INFINITY};
                for (int ln = 0; ln < SG_SIZE; ++ln) {
                    const int l = sgi * SG_SIZE + ln;
                    const int j = lo + l;
                    const bool ok = l < nk;
                    float sc[GH] = {0.0f, 0.0f, 0.0f};
                    if (ok) {
                        const uint16_t *kr = (j < p)
                                                 ? (reinterpret_cast<const uint16_t *>(sr.Kc) +
                                                    static_cast<size_t>(slot_of(j)) * KD_REQ + static_cast<size_t>(kvh) * HD)
                                                 : kh;
                        for (int d = 0; d < HD; ++d) {
                            const float kf = half_bits_to_f32(kr[d]);
                            for (int g = 0; g < GH; ++g) sc[g] = mac_f32(sc[g], qs[g * HD + d], kf);
                        }
                    }
                    const int dist = p - j;
                    float tb[GH] = {0.0f, 0.0f, 0.0f};
                    if (ok && dist < s.ext) {
                        const float *br = s.rel_bias + static_cast<size_t>(dist) * NR_REQ;
                        for (int i = 0; i < NR_REQ; ++i)
                            for (int g = 0; g < GH; ++g) tb[g] = mac_f32(tb[g], br[i], rv[g * NR_REQ + i]);
                    }
                    for (int g = 0; g < GH; ++g) {
                        float v = mul_f32(sc[g], s.scale);
                        if (ok && dist < s.ext) v = add_f32(v, tb[g]);
                        v = ok ? v : -INFINITY;
                        S[g * WGT + l] = v;
                        sg_max[g] = std::fmax(sg_max[g], v);
                    }
                }
                for (int g = 0; g < GH; ++g) red[g * NS + sgi] = sg_max[g];
            }

            // Phase 3: row maxima
            float st[2 * GH];
            for (int g = 0; g < GH; ++g) {
                float mx = -INFINITY;
                for (int i = 0; i < NS; ++i) mx = std::fmax(mx, red[g * NS + i]);
                st[g] = std::fmax(mx, s.sink[row0 + static_cast<size_t>(g)]);
            }

            // Phase 4 & 5: softmax + reciprocal
            for (int g = 0; g < GH; ++g) {
                const float mx = st[g];
                for (int sg_a = 0; sg_a < AW / SG_SIZE; ++sg_a) {
                    float lane_acc[SG_SIZE];
                    for (int ln = 0; ln < SG_SIZE; ++ln) {
                        const int a = sg_a * SG_SIZE + ln;
                        float acc = 0.0f;
                        for (int i = a; i < nk; i += AW) {
                            const float e = std::exp(S[g * WGT + i] - mx);
                            S[g * WGT + i] = e;
                            acc = add_f32(acc, e);
                        }
                        lane_acc[ln] = acc;
                    }
                    red[g * NS + sg_a] = sg_sum_host(lane_acc);
                }
                float tt = 0.0f;
                for (int i = 0; i < AW / SG_SIZE; ++i) tt = add_f32(tt, red[g * NS + i]);
                st[GH + g] = 1.0f / add_f32(tt, std::exp(s.sink[row0 + static_cast<size_t>(g)] - st[g]));
            }

            // Phase 6: normalize-once
            for (int l = 0; l < nk; ++l)
                for (int g = 0; g < GH; ++g) S[g * WGT + l] = mul_f32(S[g * WGT + l], st[GH + g]);

            // Phase 7 & 8: P.V + fold + gate + optional PE store
            for (int lc = 0; lc < CH; ++lc) {
                float part[GH][NB];
                const uint16_t *vr = reinterpret_cast<const uint16_t *>(sr.Vc) +
                                     static_cast<size_t>(kvh * HD + lc) * static_cast<size_t>(s.vld);
                for (int bi = 0; bi < nb; ++bi) {
                    const int kb = (lo / PVB + bi) * PVB;
                    const int kb_slot = slot_of(kb);
                    const int ja = std::max(lo, kb);
                    const int jb = std::min(p, kb + PVB - 1);
                    float acc[GH] = {0.0f, 0.0f, 0.0f};
                    for (int j = ja; j <= jb; ++j) {
                        const float vf = half_bits_to_f32(j == p ? vh[lc] : vr[kb_slot + (j - kb)]);
                        for (int g = 0; g < GH; ++g) acc[g] = mac_f32(acc[g], S[g * WGT + (j - lo)], vf);
                    }
                    for (int g = 0; g < GH; ++g) part[g][bi] = acc[g];
                }
                for (int g = 0; g < GH; ++g) {
                    float acc = 0.0f;
                    for (int bi = 0; bi < nb; ++bi) acc = add_f32(acc, part[g][bi]);
                    const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(lc);
                    const float v = mul_f32(acc, 1.0f / add_f32(1.0f, std::exp(-s.gate[i])));
                    if (s.out) s.out[i] = v;
                    if constexpr (FUSE_PE) {
                        const int k = (kvh * G + g) * HD + lc;
                        const size_t ps = static_cast<size_t>(NH_REQ * HD) * static_cast<size_t>(s.pe_mp);
                        uint16_t a, b, c;
                        split3_host(v, a, b, c);
                        const size_t o = ink::pe_index(s.pe_mp, t, k);
                        s.pe_out[o] = a;
                        s.pe_out[ps + o] = b;
                        s.pe_out[2 * ps + o] = c;
                        if (t == 0) {
                            for (int u = s.ntok; u < s.pe_mp; ++u) {
                                const size_t oz = ink::pe_index(s.pe_mp, u, k);
                                s.pe_out[oz] = 0;
                                s.pe_out[ps + oz] = 0;
                                s.pe_out[2 * ps + oz] = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace host

// ============================================================================
// SYCL Device Kernels (grf_size<128>, sub_group_size<16>, 0 B priv, 0 B spill)
// ============================================================================

#ifndef INK_AWNS_HOST_ONLY

static_assert(SG_SIZE == ink::SG && AW == ink::ops::ATT_WG && PVB == ink::fz::PVB, "ink::awns constant mismatch");

inline float sg_sum0(sycl::sub_group sg, float v) {
    return sycl::group_broadcast(sg, ink::sg_sum(sg, v), 0);
}

template <int WGT, bool FUSE_PREP, bool FUSE_PE, bool PF_K = false>
struct WideAttnWinShortK {
    static_assert(wgt_ok(WGT), "WideAttnWinShortK: WGT must be 128, 256, 512, or 1024");
    static_assert(!FUSE_PE || FUSE_PREP, "FUSE_PE currently requires FUSE_PREP");
    static constexpr int NS = WGT / SG_SIZE;
    static constexpr int NB = WGT / PVB + 1;
    static constexpr int BI_STRIDE = WGT / CH; // 1, 2, 4, 8
    static constexpr int NK = HD / SG_SIZE;    // 8

    // Common attention args
    const float *Q;
    const float *tab; // used only when !FUSE_PREP
    const float *sink;
    const float *gate;
    float *out;
    const SeqRow *mr;
    int vld;
    int ntok;
    int nh;
    int nkvh;
    int ext;
    int win;
    int km;
    float scale;
    bool is_ring9;
    bool skip;

    // Fused prep args (unused when !FUSE_PREP)
    const float *q_clip;
    const float *Kr;
    const float *Vr;
    const float *k_conv;
    const float *v_conv;
    const float *R;
    const float *rel_clip;
    const float *rel_bias;
    float qk_clip;
    float rel_clip_thr;
    float eps;
    float kv_scale;

    // Optional PE split args (unused when !FUSE_PE)
    uint16_t *pe_out;
    int pe_mp;

    // SLM accessors
    sycl::local_accessor<float, 1> qs;
    sycl::local_accessor<float, 1> S;
    sycl::local_accessor<float, 1> part;
    sycl::local_accessor<float, 1> red;
    sycl::local_accessor<float, 1> st;
    // Extra SLM for FUSE_PREP (allocated size 1 when !FUSE_PREP so 0 overhead)
    sycl::local_accessor<sycl::half, 1> kh;
    sycl::local_accessor<sycl::half, 1> vh;
    sycl::local_accessor<float, 1> rv;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using HV16 = sycl::vec<sycl::half, 16>;
        auto sg = it.get_sub_group();
        const int grp = static_cast<int>(it.get_group(0));
        const int t = grp / nkvh;
        const int kvh = grp % nkvh;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int l = sgi * SG_SIZE + lane;

        const SeqRow sr = gptr(mr)[t];
        const int p = sr.pos;
        sycl::half *Kbw = gptr(sr.Kc);
        sycl::half *Vbw = gptr(sr.Vc);
        const sycl::half *Kb = Kbw;
        const sycl::half *Vb = Vbw;
        const int lo = sycl::max(0, p - win + 1);
        const int nk = p - lo + 1;
        const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(kvh) * G;

        const float *Qg = gptr(Q);
        const float *sinkg = gptr(sink);
        const float *gateg = gptr(gate);

        auto slot_of = [&](int pos) -> int {
            return is_ring9 ? swa9::ring_slot_mod9(pos) : (pos & km);
        };

        // Win #62B-3: K-ONLY entry L3 prefetch (4 cache lines = 256 B per live key j_pf = lo + l)
        if constexpr (PF_K) {
            const int j_pf = lo + l;
            if (l < nk && (!FUSE_PREP || j_pf < p)) {
                const uint8_t *kp = reinterpret_cast<const uint8_t *>(
                    Kb + static_cast<size_t>(slot_of(j_pf)) * static_cast<size_t>(nkvh) * HD +
                    static_cast<size_t>(kvh) * HD);
                namespace sx = sycl::ext::oneapi::experimental;
#pragma unroll
                for (int cl = 0; cl < 4; ++cl) {
                    sx::prefetch(const_cast<uint8_t *>(kp + cl * 64), 64, sx::properties{sx::prefetch_hint_L3});
                }
            }
        }

        // ---- Phase 0 (Fused Prep) OR Phase 1 (Load Q -> SLM) ----
        if constexpr (FUSE_PREP) {
            const int kd = nkvh * HD;
            if (sgi < GH) {
                // SG 0..2: clip 3 Q heads -> SLM qs[g * 128 + c] (no global Q write)
                const int g = sgi;
                const int hh = kvh * G + g;
                const float *qr = Qg + (row0 + static_cast<size_t>(g)) * HD;
                const float *qc = gptr(q_clip) + static_cast<size_t>(hh) * HD;
                float v[NK];
                float tot = 0.0f;
#pragma unroll
                for (int k = 0; k < NK; ++k) v[k] = qr[lane + SG_SIZE * k] * qc[lane + SG_SIZE * k];
#pragma unroll
                for (int k = 0; k < NK; ++k) tot += sg_sum0(sg, v[k] * v[k]);
                const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                const float f = sycl::clamp(qk_clip / norm, 0.0f, 1.0f);
#pragma unroll
                for (int k = 0; k < NK; ++k) qs[g * HD + lane + SG_SIZE * k] = v[k] * f;
            } else if (sgi == 3) {
                // SG 3: K conv + clip -> Kc[p_slot] + SLM kh + st_out (scalar w[4], 0 priv)
                const float *xr = gptr(Kr) + static_cast<size_t>(t) * static_cast<size_t>(kd);
                const float *cv = gptr(k_conv);
                const float *st_in = gptr(sr.st_in);
                float *st_out = gptr(sr.st_out);
                float v[NK];
                float tot = 0.0f;
#pragma unroll
                for (int k = 0; k < NK; ++k) {
                    const int c = kvh * HD + lane + SG_SIZE * k;
                    const size_t cs = static_cast<size_t>(c);
                    const float w0 = st_in[cs * 3u + 0u];
                    const float w1 = st_in[cs * 3u + 1u];
                    const float w2 = st_in[cs * 3u + 2u];
                    const float w3 = xr[cs];
                    sycl::vec<float, 4> cw{};
                    std::memcpy(&cw, __builtin_assume_aligned(cv + cs * 4u, ALIGN_PE), sizeof(cw));
                    float sm = 0.0f;
                    sm = mac(sm, w0, cw[0]);
                    sm = mac(sm, w1, cw[1]);
                    sm = mac(sm, w2, cw[2]);
                    sm = mac(sm, w3, cw[3]);
                    v[k] = (w3 + sm) * kv_scale;
                    st_out[cs * 3u + 0u] = w1;
                    st_out[cs * 3u + 1u] = w2;
                    st_out[cs * 3u + 2u] = w3;
                }
#pragma unroll
                for (int k = 0; k < NK; ++k) tot += sg_sum0(sg, v[k] * v[k]);
                const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                const float f = sycl::clamp(qk_clip / norm, 0.0f, 1.0f);
                const int p_slot = slot_of(p);
#pragma unroll
                for (int k = 0; k < NK; ++k) {
                    const int cl = lane + SG_SIZE * k;
                    const int c = kvh * HD + cl;
                    const sycl::half xh = sycl::half(v[k] * f);
                    Kbw[static_cast<size_t>(p_slot) * static_cast<size_t>(kd) + static_cast<size_t>(c)] = xh;
                    kh[cl] = xh;
                }
            } else if (sgi == 4) {
                // SG 4: V conv + RMS -> Vc[p_slot] + SLM vh + st_out (scalar w[4], 0 priv)
                const float *xr = gptr(Vr) + static_cast<size_t>(t) * static_cast<size_t>(kd);
                const float *cv = gptr(v_conv);
                const float *st_in = gptr(sr.st_in);
                float *st_out = gptr(sr.st_out);
                float v[NK];
                float tot = 0.0f;
#pragma unroll
                for (int k = 0; k < NK; ++k) {
                    const int c = kvh * HD + lane + SG_SIZE * k;
                    const size_t cs = static_cast<size_t>(c);
                    const size_t os = static_cast<size_t>(kd + c);
                    const float w0 = st_in[os * 3u + 0u];
                    const float w1 = st_in[os * 3u + 1u];
                    const float w2 = st_in[os * 3u + 2u];
                    const float w3 = xr[cs];
                    sycl::vec<float, 4> cw{};
                    std::memcpy(&cw, __builtin_assume_aligned(cv + cs * 4u, ALIGN_PE), sizeof(cw));
                    float sm = 0.0f;
                    sm = mac(sm, w0, cw[0]);
                    sm = mac(sm, w1, cw[1]);
                    sm = mac(sm, w2, cw[2]);
                    sm = mac(sm, w3, cw[3]);
                    v[k] = (w3 + sm) * kv_scale;
                    st_out[os * 3u + 0u] = w1;
                    st_out[os * 3u + 1u] = w2;
                    st_out[os * 3u + 2u] = w3;
                }
#pragma unroll
                for (int k = 0; k < NK; ++k) tot += sg_sum0(sg, v[k] * v[k]);
                const float f = 1.0f / sycl::sqrt(tot / static_cast<float>(HD) + eps);
                const int p_slot = slot_of(p);
#pragma unroll
                for (int k = 0; k < NK; ++k) {
                    const int cl = lane + SG_SIZE * k;
                    const int c = kvh * HD + cl;
                    const sycl::half xh = sycl::half(v[k] * f);
                    Vbw[static_cast<size_t>(c) * static_cast<size_t>(vld) + static_cast<size_t>(p_slot)] = xh;
                    vh[cl] = xh;
                }
            } else if (sgi < 8) {
                // SG 5..7: R clip for head g = sgi - 5 -> SLM rv[g * 16 + lane]
                const int g = sgi - 5;
                const int hh = kvh * G + g;
                const size_t row = row0 + static_cast<size_t>(g);
                const float v = gptr(R)[row * NR_REQ + static_cast<size_t>(lane)] *
                                gptr(rel_clip)[static_cast<size_t>(hh) * NR_REQ + static_cast<size_t>(lane)];
                float tot = 0.0f;
                tot += sg_sum0(sg, v * v);
#pragma unroll
                for (int k = 1; k < 8; ++k) tot += 0.0f;
                const float norm = sycl::sqrt(tot) * 1.0f + 1e-6f;
                const float f = sycl::clamp(rel_clip_thr / norm, 0.0f, 1.0f);
                rv[g * NR_REQ + lane] = v * f;
            }
        } else {
            // Phase 1: Q -> SLM qs[GH * HD]
#pragma unroll
            for (int i = l; i < GH * HD; i += WGT) qs[i] = Qg[row0 * HD + static_cast<size_t>(i)];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 2: scores (thread l = key lo + l) + per-SG maxima ----
        {
            const int j = lo + l;
            const bool ok = l < nk;
            float sc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) sc[g] = 0.0f;
            if (!skip || sycl::any_of_group(sg, ok)) {
                const bool use_global_k = FUSE_PREP ? (ok && j < p) : true;
                const int k_pos = FUSE_PREP ? (use_global_k ? j : lo) : (ok ? j : p);
                const sycl::half *kr = Kb + static_cast<size_t>(slot_of(k_pos)) * static_cast<size_t>(nkvh) * HD +
                                       static_cast<size_t>(kvh) * HD;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG_SIZE) {
                    HV16 kk{};
                    if constexpr (FUSE_PREP) {
                        if (use_global_k) {
                            std::memcpy(&kk, __builtin_assume_aligned(kr + d0, ALIGN_KV), sizeof(kk));
                        } else {
#pragma unroll
                            for (int u = 0; u < SG_SIZE; ++u) kk[u] = kh[d0 + u];
                        }
                    } else {
                        std::memcpy(&kk, __builtin_assume_aligned(kr + d0, ALIGN_KV), sizeof(kk));
                    }
                    float qv[GH];
#pragma unroll
                    for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                    for (int u = 0; u < SG_SIZE; ++u) {
                        const float kf = static_cast<float>(kk[u]);
#pragma unroll
                        for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                    }
                }
            }
            const int dist = p - j;
            if constexpr (FUSE_PREP) {
                float tb[GH];
#pragma unroll
                for (int g = 0; g < GH; ++g) tb[g] = 0.0f;
                const bool rel = ok && dist < ext;
                if (rel) {
                    const float *br = gptr(rel_bias) + static_cast<size_t>(dist) * NR_REQ;
#pragma unroll
                    for (int i0 = 0; i0 < NR_REQ; i0 += 4) {
                        sycl::vec<float, 4> bv{};
                        std::memcpy(&bv, __builtin_assume_aligned(br + i0, ALIGN_PE), sizeof(bv));
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float bi = bv[k];
#pragma unroll
                            for (int g = 0; g < GH; ++g) tb[g] = mac(tb[g], bi, rv[g * NR_REQ + i0 + k]);
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * scale;
                    if (rel) v = v + tb[g];
                    v = ok ? v : -INFINITY;
                    S[g * WGT + l] = v;
                    const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    if (lane == 0) red[g * NS + sgi] = m;
                }
            } else {
                const float *tabg = gptr(tab);
#pragma unroll
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * scale;
                    if (ok && dist < ext)
                        v = v + tabg[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(ext) + static_cast<size_t>(dist)];
                    v = ok ? v : -INFINITY;
                    S[g * WGT + l] = v;
                    const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    if (lane == 0) red[g * NS + sgi] = m;
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 3: row maxima across NS sub-groups + sink ----
        if (l < GH) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, sinkg[row0 + static_cast<size_t>(l)]);
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 4: softmax exponentials + 128 lane-strided sums + SG16 butterfly ----
#pragma unroll
        for (int job = l; job < GH * AW; job += WGT) {
            const int g = job / AW;
            const int a = job % AW;
            const float mx = st[g];
            float acc = 0.0f;
            if constexpr (WGT == 128) {
                if (a < nk) {
                    const float e = sycl::exp(S[g * WGT + a] - mx);
                    S[g * WGT + a] = e;
                    acc += e;
                }
            } else {
                for (int i = a; i < nk; i += AW) {
                    const float e = sycl::exp(S[g * WGT + i] - mx);
                    S[g * WGT + i] = e;
                    acc += e;
                }
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) red[g * NS + a / SG_SIZE] = acc;
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 5: ascending 8-part fold + sink exp + exact FP32 reciprocal ----
        if (l < GH) {
            float tt = 0.0f;
            for (int i = 0; i < AW / SG_SIZE; ++i) tt += red[l * NS + i];
            st[GH + l] = 1.0f / (tt + sycl::exp(sinkg[row0 + static_cast<size_t>(l)] - st[l]));
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 6: normalize each live head/key probability ONCE in-place in SLM S ----
        if (l < nk) {
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
#pragma unroll
            for (int g = 0; g < GH; ++g) S[g * WGT + l] = S[g * WGT + l] * iv[g];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 7: P.V reading pre-normalized S directly with hoisted kb_slot ----
        const int nb = p / PVB - lo / PVB + 1;
        const int lc_pv = l % CH;
        const sycl::half *vr_pv = Vb + static_cast<size_t>(kvh * HD + lc_pv) * static_cast<size_t>(vld);
        for (int bi = l / CH; bi < nb; bi += BI_STRIDE) {
            const int kb = (lo / PVB + bi) * PVB;
            const int kb_slot = slot_of(kb);
            const int ja = sycl::max(lo, kb);
            const int jb = sycl::min(p, kb + PVB - 1);
            const bool block_has_p = FUSE_PREP && (jb == p);
            float acc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) acc[g] = 0.0f;
            if (!block_has_p && ja == kb && jb == kb + PVB - 1) {
#pragma unroll
                for (int j0 = 0; j0 < PVB; j0 += SG_SIZE) {
                    HV16 vv{};
                    std::memcpy(&vv, __builtin_assume_aligned(vr_pv + (kb_slot + j0), ALIGN_KV), sizeof(vv));
                    const int rel = (kb - lo) + j0 + lane;
                    float pv[GH];
#pragma unroll
                    for (int g = 0; g < GH; ++g) pv[g] = S[g * WGT + rel];
#pragma unroll
                    for (int u = 0; u < SG_SIZE; ++u) {
                        const float vf = static_cast<float>(vv[u]);
#pragma unroll
                        for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                    }
                }
            } else if (ja <= jb) {
                for (int j0 = (ja - kb) & ~(SG_SIZE - 1); kb + j0 <= jb; j0 += SG_SIZE) {
                    const int g0 = kb + j0;
                    const bool chunk_has_p = FUSE_PREP && (g0 + SG_SIZE - 1 >= p);
                    if (!chunk_has_p && g0 >= ja && g0 + SG_SIZE - 1 <= jb) {
                        HV16 vv{};
                    std::memcpy(&vv, __builtin_assume_aligned(vr_pv + (kb_slot + j0), ALIGN_KV), sizeof(vv));
                        const int rel = (g0 - lo) + lane;
                        float pv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WGT + rel];
#pragma unroll
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float vf = static_cast<float>(vv[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                        }
                    } else {
                        for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG_SIZE - 1); ++j) {
                            const float vf = (FUSE_PREP && j == p)
                                                 ? static_cast<float>(vh[lc_pv])
                                                 : static_cast<float>(vr_pv[kb_slot + (j - kb)]);
                            const int rel = j - lo;
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], S[g * WGT + rel], vf);
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GH; ++g) part[(g * NB + bi) * CH + lc_pv] = acc[g];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 8: ascending block fold + sigmoid gate + out store (+ optional PE split3) ----
#pragma unroll
        for (int job = l; job < GH * CH; job += WGT) {
            const int g = job / CH;
            const int lc = job % CH;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + lc];
            const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(lc);
            const float v = acc * (1.0f / (1.0f + sycl::exp(-gateg[i])));
            if constexpr (!FUSE_PE) {
                gptr(out)[i] = v;
            } else {
                if (out) gptr(out)[i] = v;
                const int k = (kvh * G + g) * HD + lc;
                const size_t ps = static_cast<size_t>(nh * HD) * static_cast<size_t>(pe_mp);
                uint16_t *peg = gptr(pe_out);
                ink::split3_store(v, peg + ink::pe_index(pe_mp, t, k), ps);
                if (t == 0) {
                    for (int u = ntok; u < pe_mp; ++u) {
                        uint16_t *pz = peg + ink::pe_index(pe_mp, u, k);
                        pz[0] = 0;
                        pz[ps] = 0;
                        pz[2 * ps] = 0;
                    }
                }
            }
        }
    }
};

template <int WGT>
inline sycl::event launch_short(sycl::queue &q, const ShortPlan<WGT> &plan) {
    detail::require(plan.valid(), "launch_short: invalid plan");
    const Input &in = plan.in();
    constexpr int NS = WGT / SG_SIZE;
    constexpr int NB = WGT / PVB + 1;
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WGT)),
                               sycl::range<1>(static_cast<size_t>(WGT)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(static_cast<size_t>(GH * HD), h);
        sycl::local_accessor<float, 1> S(static_cast<size_t>(GH * WGT), h);
        sycl::local_accessor<float, 1> part(static_cast<size_t>(GH * NB * CH), h);
        sycl::local_accessor<float, 1> red(static_cast<size_t>(GH * NS), h);
        sycl::local_accessor<float, 1> st(static_cast<size_t>(2 * GH), h);
        sycl::local_accessor<sycl::half, 1> kh(1u, h);
        sycl::local_accessor<sycl::half, 1> vh(1u, h);
        sycl::local_accessor<float, 1> rv(1u, h);
        h.parallel_for(nr, WideAttnWinShortK<WGT, false, false>{
                               in.Q, in.tab, in.sink, in.gate, in.out, in.mr,
                               in.vld, in.ntok, in.nh, in.nkvh, in.ext, in.win, in.km,
                               in.scale, in.is_ring9, in.skip,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                               0.0f, 0.0f, 0.0f, 0.0f,
                               nullptr, 0,
                               qs, S, part, red, st, kh, vh, rv});
    });
}

template <int WGT, bool FUSE_PE = false, bool PF_K = false>
inline sycl::event launch_fused(sycl::queue &q, const FusedPlan<WGT, FUSE_PE> &plan) {
    detail::require(plan.valid(), "launch_fused: invalid plan");
    const FusedInput &s = plan.in();
    constexpr int NS = WGT / SG_SIZE;
    constexpr int NB = WGT / PVB + 1;
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WGT)),
                               sycl::range<1>(static_cast<size_t>(WGT)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(static_cast<size_t>(GH * HD), h);
        sycl::local_accessor<float, 1> S(static_cast<size_t>(GH * WGT), h);
        sycl::local_accessor<float, 1> part(static_cast<size_t>(GH * NB * CH), h);
        sycl::local_accessor<float, 1> red(static_cast<size_t>(GH * NS), h);
        sycl::local_accessor<float, 1> st(static_cast<size_t>(2 * GH), h);
        sycl::local_accessor<sycl::half, 1> kh(static_cast<size_t>(HD), h);
        sycl::local_accessor<sycl::half, 1> vh(static_cast<size_t>(HD), h);
        sycl::local_accessor<float, 1> rv(static_cast<size_t>(GH * NR_REQ), h);
        h.parallel_for(nr, WideAttnWinShortK<WGT, true, FUSE_PE, PF_K>{
                               s.Q, nullptr, s.sink, s.gate, s.out, s.mr,
                               s.vld, s.ntok, s.nh, s.nkvh, s.ext, s.win, s.km,
                               s.scale, s.is_ring9, s.skip,
                               s.q_clip, s.Kr, s.Vr, s.k_conv, s.v_conv, s.R, s.rel_clip, s.rel_bias,
                               s.qk_clip, s.rel_clip_thr, s.eps, s.kv_scale,
                               s.pe_out, s.pe_mp,
                               qs, S, part, red, st, kh, vh, rv});
    });
}

#endif // INK_AWNS_HOST_ONLY

} // namespace ink::awns
