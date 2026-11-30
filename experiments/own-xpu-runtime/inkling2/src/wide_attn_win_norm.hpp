#pragma once
// wide_attn_win_norm.hpp: Round 24-B Part A — Wide (M = 9..32) Multi-Sequence (SeqRow) Normalize-Once
// Fused Windowed Attention (namespace ink::awnw) for ink_run_multi (0 B extra VRAM, 0 extra SLM, 1 GPU kernel).
//
// Why incumbent costs 2.10 ms/step across 40 SWA applications at c=32:
//   - At ntok >= 9, engine.hpp dispatches fz::attn_win_fused<3, 3, 1> (mask ring) or
//     fz::attn_win_fused_ring9<3, 3, 1> (INK_RING9=1 tight 1,152-slot ring).
//   - Both store unnormalized exp(score - mx) in SLM S[g * 1024 + key] and multiply S * iv[g] 8x redundantly
//     per key across the 8 channel subgroups of CS=1 (keeping 3 extra live iv[GH] registers in P.V), without
//     explicit grf_size<128>. In RING9 mode, they also recompute ring_slot_mod9(kb + j0) (% 9 division) 8x per
//     128-key block inside the unrolled P.V inner loop.
//
// Design (ONLY 1 GPU kernel: WideAttnWinNormK, WG = 1024, CS = 1, 28,440 B SLM, targets 0 spills under grf_size<128>):
//   - Extends Win #34's normalize-once mechanism (attn_win_norm_once.hpp LONG_NORM) to multi-sequence SeqRow
//     batches (M = 9..32) and unifies BOTH power-of-two mask rings (pos & km, km >= 127) AND tight RING9 rings
//     (swa9::ring_slot_mod9(pos), vld == 1152) behind one launch-uniform boolean is_ring9.
//   - Hoists block-base ring address kb_slot = slot_of(kb) ONCE per 128-key block before P.V's inner j0 loop:
//     since both RING=1152 and any power-of-two mask ring >= 128 are multiples of PVB=128, slot_of(j) ==
//     kb_slot + (j - kb) is an exact algebraic identity for every key j in [kb, kb + 127] (8x fewer % 9 ops in RING9!).
//
// Exactness (100% bit-for-bit identical to fz::attn_win_fused<3,3,1> and fz::attn_win_fused_ring9<3,3,1>
// in BOTH FMA and -DINK_NO_FMA under -fp-model=precise -ffp-contract=off).
//
// Host-only mode: define INK_AWNW_HOST_ONLY before including this header (zero macros leaked).

#if defined(INK_WIDE_MULTI) || defined(INK_AWNW_HOST_ONLY)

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

#ifndef INK_AWNW_HOST_ONLY
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::awnw {

inline constexpr int G = 3;
inline constexpr int GH = 3;
inline constexpr int HD = 128;
inline constexpr int SG_SIZE = 16;
inline constexpr int AW = 128;       // ops::ATT_WG
inline constexpr int PVB = 128;      // fz::PVB
inline constexpr int WG = 1024;      // saturated/general window work-group size
inline constexpr int CS = 1;         // wide CS=1 (128 channels/WG, matching wide_cfg.swa_cs1)
inline constexpr int CH = HD / CS;   // 128
inline constexpr int NB = WG / PVB + 1; // 9 P.V blocks max across a 1024-key window
inline constexpr int NS = WG / SG_SIZE; // 64 sub-groups per WG
inline constexpr int WIN_MAX = 1024;
inline constexpr int M_MIN_RING9 = 9;
inline constexpr int M_MIN_MASK = 16;
inline constexpr int M_MIN = M_MIN_RING9;
inline constexpr int M_MAX = 32;
inline constexpr int NKVH_MAX = 256;
inline constexpr int EXT_MAX = 65536;
inline constexpr int KM_MIN = PVB - 1; // 127: guarantees ring size >= 128 so (kb + off) & km == (kb & km) + off
inline constexpr int POS_INT_MARGIN = (GH - 1) * WG > (WG + PVB) ? (GH - 1) * WG : (WG + PVB);
inline constexpr int PROD_NKVH = 8;
inline constexpr int PROD_E = 2304;
inline constexpr size_t PROD_ST_SLOT_F = static_cast<size_t>(2 * PROD_NKVH * HD + 2 * PROD_E) * 3u; // 19,968 floats (production conv_n)
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_HV16 = 32; // 16 x binary16 (sycl::vec<sycl::half, 16>)
static_assert(PROD_ST_SLOT_F == 19968u, "ink::awnw production state slot extent");

constexpr int safe_pos_max(bool is_ring9) noexcept {
    const int gen_max = std::numeric_limits<int>::max() - POS_INT_MARGIN;
    return is_ring9 ? (swa9::MAX_ATTN_POS < gen_max ? swa9::MAX_ATTN_POS : gen_max) : gen_max;
}

constexpr size_t slm_floats() noexcept {
    return static_cast<size_t>(GH * HD) +
           static_cast<size_t>(GH * WG) +
           static_cast<size_t>(GH * NB * CH) +
           static_cast<size_t>(GH * NS) +
           static_cast<size_t>(2 * GH);
}
constexpr size_t slm_bytes() noexcept { return slm_floats() * sizeof(float); }
static_assert(slm_bytes() == 28440u, "ink::awnw SLM budget must match incumbent CS=1 (28,440 B)");

constexpr bool km_mask_ok(int km) noexcept {
    if (km < KM_MIN) return false;
    const uint32_t u = static_cast<uint32_t>(km);
    return (u & (u + 1u)) == 0u;
}

#ifdef INK_AWNW_HOST_ONLY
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

static_assert(sizeof(Half) == 2 && alignof(Half) == 2, "ink::awnw::Half must be 2B");

inline float mac_f32(float acc, float a, float b) noexcept {
#ifndef INK_AWNW_HOST_ONLY
    return ink::mac(acc, a, b);
#elif defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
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

// ---- host validation & immutable Plan --------------------------------------------------------------------------

struct Input {
    const float *Q = nullptr;
    const float *tab = nullptr;
    const float *sink = nullptr;
    const float *gate = nullptr;
    float *out = nullptr;
    const SeqRow *mr = nullptr;      // device SeqRow table [ntok]
    const SeqRow *mr_host = nullptr; // host mirror of mr[0..ntok-1] for span validation
    int vld = 0;                     // transposed V stride (RING=1152 for ring9, >= max accessed slot+1 for mask)
    int ntok = 0;                    // live sequences in [9, 32]
    int nh = 0;                      // nkvh * 3
    int nkvh = 0;
    int hd = 0;                      // must be 128
    int ext = 0;                     // relative bias extent
    int win = 0;                     // sliding window in [1, 1024]
    float scale = 0.0f;
    int km = 0;                      // mask (power-of-two - 1 >= 127) when !is_ring9; must be 0 when is_ring9
    bool is_ring9 = false;
    bool skip = true;
    size_t q_floats = 0;
    size_t tab_floats = 0;
    size_t sink_floats = 0;
    size_t gate_floats = 0;
    size_t out_floats = 0;
    size_t mr_count = 0;
    size_t k_slot_halves = 0;        // owned FP16 capacity of each sequence's Kc buffer
    size_t v_slot_halves = 0;        // owned FP16 capacity of each sequence's Vc buffer
    size_t st_slot_floats = 0;       // owned FP32 capacity of each sequence's live st_in/st_out slot (required when st_in/st_out non-null)
};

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
    if (!cond) throw std::invalid_argument(std::string("ink::awnw::Plan: ") + msg);
}

} // namespace detail

class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Input &in) {
        using namespace detail;
        require(in.hd == HD, "hd must be 128");
        require(in.nkvh >= 1 && in.nkvh <= NKVH_MAX, "nkvh out of range [1, 256]");
        require(in.nh == in.nkvh * G, "nh must equal nkvh * 3");
        const int m_min = in.is_ring9 ? M_MIN_RING9 : M_MIN_MASK;
        require(in.ntok >= m_min && in.ntok <= M_MAX,
                in.is_ring9 ? "ring9 ntok must be in [9, 32]" : "mask ntok must be in [16, 32]");
        require(in.ext >= 1 && in.ext <= EXT_MAX, "ext out of range [1, 65536]");
        require(in.win >= 1 && in.win <= WIN_MAX, "win out of range [1, 1024]");
        require(std::isfinite(in.scale), "scale must be finite");
        if (in.is_ring9) {
            require(in.vld == swa9::RING, "ring9 requires vld == 1152");
            require(in.km == 0, "ring9 requires km == 0");
        } else {
            require(km_mask_ok(in.km), "mask mode requires km = (power-of-two - 1) >= 127");
            require(in.vld >= PVB && (in.vld % SG_SIZE) == 0, "vld must be >= 128 and multiple of 16");
        }

        require(in.Q && in.tab && in.sink && in.gate && in.out && in.mr && in.mr_host, "null pointer");
        require(aligned_ok(in.Q, ALIGN_F32), "Q misaligned");
        require(aligned_ok(in.tab, ALIGN_F32), "tab misaligned");
        require(aligned_ok(in.sink, ALIGN_F32), "sink misaligned");
        require(aligned_ok(in.gate, ALIGN_F32), "gate misaligned");
        require(aligned_ok(in.out, ALIGN_F32), "out misaligned");
        require(aligned_ok(in.mr, alignof(SeqRow)) && aligned_ok(in.mr_host, alignof(SeqRow)), "mr/mr_host misaligned");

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

        // Validate every live sequence row's position, ring bounds, 32B KV alignment, capacity, pairwise disjointness,
        // and non-overlap of out with live Kc/Vc and full live st_in/st_out slots (blocks shifted-pointer FFN suffix writes)
        const int p_max = safe_pos_max(in.is_ring9);
        size_t max_need_slots = 0;
        size_t k_bytes = 0, v_bytes = 0, st_bytes = 0;
        require(mul_ok(in.k_slot_halves, sizeof(Half), k_bytes) && mul_ok(in.v_slot_halves, sizeof(Half), v_bytes),
                "Kc/Vc byte size overflow");
        if (in.st_slot_floats > 0)
            require(mul_ok(in.st_slot_floats, sizeof(float), st_bytes), "st_slot_floats byte size overflow");

        for (int t = 0; t < in.ntok; ++t) {
            const int p = in.mr_host[t].pos;
            require(p >= 0 && p <= p_max, "mr_host pos out of safe range");
            const int lo = std::max(0, p - in.win + 1);
            const int nk = p - lo + 1;
            const int nb = p / PVB - lo / PVB + 1;
            require(nk >= 1 && nk <= WG, "row window exceeds WG=1024");
            require(nb >= 1 && nb <= NB, "row PV block count exceeds NB=9");

            size_t row_slots = 0;
            if (in.is_ring9) {
                row_slots = static_cast<size_t>(swa9::RING);
            } else {
                const uint64_t span = static_cast<uint64_t>(p) - static_cast<uint64_t>(lo);
                const uint64_t lo_s = static_cast<uint64_t>(lo & in.km);
                const uint64_t hi_s = static_cast<uint64_t>(p & in.km);
                const uint64_t ms = (span >= static_cast<uint64_t>(in.km) || lo_s > hi_s)
                                        ? static_cast<uint64_t>(in.km)
                                        : hi_s;
                require(ms + 1u <= static_cast<uint64_t>(in.vld), "vld smaller than accessed mask slot extent");
                row_slots = static_cast<size_t>(ms + 1u);
            }
            if (row_slots > max_need_slots) max_need_slots = row_slots;

            const Half *kc = in.mr_host[t].Kc;
            const Half *vc = in.mr_host[t].Vc;
            require(kc != nullptr && vc != nullptr, "mr_host Kc/Vc null");
            require(aligned_ok(kc, ALIGN_HV16) && aligned_ok(vc, ALIGN_HV16), "mr_host Kc/Vc must be 32B aligned");

            size_t k_need = 0, v_need = 0;
            require(mul3_ok(row_slots, static_cast<size_t>(in.nkvh), static_cast<size_t>(HD), k_need),
                    "Kc element count overflow");
            require(mul3_ok(static_cast<size_t>(in.nkvh), static_cast<size_t>(HD), static_cast<size_t>(in.vld), v_need),
                    "Vc element count overflow");
            require(in.k_slot_halves >= k_need && in.v_slot_halves >= v_need, "Kc/Vc slot capacity insufficient");
            require(range_ok(kc, k_bytes) && range_ok(vc, v_bytes), "Kc/Vc address range overflow");
            require(!ranges_overlap(kc, k_bytes, vc, v_bytes), "row Kc overlaps row Vc");
            require(!ranges_overlap(in.out, q_bytes, kc, k_bytes), "out overlaps live Kc");
            require(!ranges_overlap(in.out, q_bytes, vc, v_bytes), "out overlaps live Vc");

            // Guard full live state slots (incl. trailing FFN suffix) against shifted-pointer output writes
            const float *si = in.mr_host[t].st_in;
            const float *so = in.mr_host[t].st_out;
            if (si != nullptr || so != nullptr) {
                require(in.st_slot_floats >= PROD_ST_SLOT_F, "st_slot_floats smaller than full production state slot (19,968 floats)");
                if (si != nullptr) {
                    require(aligned_ok(si, ALIGN_F32) && range_ok(si, st_bytes), "mr_host st_in invalid");
                    require(!ranges_overlap(in.out, q_bytes, si, st_bytes), "out overlaps live full st_in slot");
                }
                if (so != nullptr) {
                    require(aligned_ok(so, ALIGN_F32) && range_ok(so, st_bytes), "mr_host st_out invalid");
                    require(!ranges_overlap(in.out, q_bytes, so, st_bytes), "out overlaps live full st_out slot");
                }
            }

            // Pairwise disjointness across participating sequence K/V caches
            for (int k = 0; k < t; ++k) {
                const Half *okc = in.mr_host[k].Kc;
                const Half *ovc = in.mr_host[k].Vc;
                require(!ranges_overlap(kc, k_bytes, okc, k_bytes), "participating Kc slots overlap");
                require(!ranges_overlap(vc, v_bytes, ovc, v_bytes), "participating Vc slots overlap");
                require(!ranges_overlap(kc, k_bytes, ovc, v_bytes) && !ranges_overlap(vc, v_bytes, okc, k_bytes),
                        "participating Kc/Vc cross-overlap");
            }
        }

        size_t total_wgs = 0, total_items = 0;
        require(mul_ok(static_cast<size_t>(in.ntok), static_cast<size_t>(in.nkvh), total_wgs), "WG count overflow");
        require(total_wgs <= static_cast<size_t>(std::numeric_limits<int>::max()), "WG count exceeds INT_MAX");
        require(mul_ok(total_wgs, static_cast<size_t>(WG), total_items), "nd_range global size overflow");

        return Plan(in, max_need_slots, total_wgs);
    }

    const Input &in() const noexcept { return in_; }
    size_t max_need_slots() const noexcept { return max_need_slots_; }
    size_t total_wgs() const noexcept { return total_wgs_; }
    bool valid() const noexcept { return valid_; }

private:
    Input in_{};
    size_t max_need_slots_ = 0;
    size_t total_wgs_ = 0;
    bool valid_ = false;
    Plan(const Input &in, size_t max_need_slots, size_t total_wgs) noexcept
        : in_(in), max_need_slots_(max_need_slots), total_wgs_(total_wgs), valid_(true) {}
};

// ---- Host-executable kernel model (ASan/UBSan verification of BOTH mask and RING9 + hoisted kb_slot) -----------

#ifdef INK_AWNW_HOST_ONLY

namespace host {

inline void sg_xor_sum_host(float v[SG_SIZE]) noexcept {
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        float prev[SG_SIZE];
        for (int lane = 0; lane < SG_SIZE; ++lane) prev[lane] = v[lane];
        for (int lane = 0; lane < SG_SIZE; ++lane) v[lane] = prev[lane] + prev[lane ^ o];
    }
}

// MUT (host test only, always 0 on GPU):
//   1 = skip Phase 6 normalize-once step
//   2 = drop relative bias addition
//   3 = use wrong ring slot (pos & 127)
template <int MUT = 0>
inline void eval_host(const Plan &plan) {
    detail::require(plan.valid(), "eval_host: invalid plan");
    const Input &in = plan.in();
    const float slm_poison = std::bit_cast<float>(0x7fc0deadu);

    auto slot_of = [&](int pos) -> int {
        if constexpr (MUT == 3) return pos & 127;
        return in.is_ring9 ? swa9::ring_slot_mod9(pos) : (pos & in.km);
    };

    std::vector<float> qs(static_cast<size_t>(GH * HD));
    std::vector<float> S(static_cast<size_t>(GH * WG));
    std::vector<float> part(static_cast<size_t>(GH * NB * CH));
    std::vector<float> red(static_cast<size_t>(GH * NS));
    std::array<float, 2 * GH> st{};

    for (size_t grp = 0; grp < plan.total_wgs(); ++grp) {
        const int t = static_cast<int>(grp) / in.nkvh;
        const int kvh = static_cast<int>(grp) % in.nkvh;
        const int p = in.mr_host[t].pos;
        const Half *Kb = in.mr_host[t].Kc;
        const Half *Vb = in.mr_host[t].Vc;
        const int lo = std::max(0, p - in.win + 1);
        const int nk = p - lo + 1;
        const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(in.nh) + static_cast<size_t>(kvh) * G;

        std::fill(qs.begin(), qs.end(), slm_poison);
        std::fill(S.begin(), S.end(), slm_poison);
        std::fill(part.begin(), part.end(), slm_poison);
        std::fill(red.begin(), red.end(), slm_poison);
        st.fill(slm_poison);

        // Phase 1: Q -> qs[GH * HD]
        for (int l = 0; l < GH * HD; ++l) qs[static_cast<size_t>(l)] = in.Q[row0 * HD + static_cast<size_t>(l)];

        // Phase 2: scores + per-SG maxima
        for (int sgi = 0; sgi < NS; ++sgi) {
            bool any_in = false;
            for (int lane = 0; lane < SG_SIZE; ++lane)
                if (sgi * SG_SIZE + lane < nk) any_in = true;
            float sg_max[GH] = {-INFINITY, -INFINITY, -INFINITY};
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int l = sgi * SG_SIZE + lane;
                const int j = lo + l;
                const bool ok = l < nk;
                float sc[GH] = {0.0f, 0.0f, 0.0f};
                if (!in.skip || any_in) {
                    const uint16_t *kr = Kb + static_cast<size_t>(slot_of(ok ? j : p)) * static_cast<size_t>(in.nkvh) * HD +
                                         static_cast<size_t>(kvh) * HD;
                    for (int d0 = 0; d0 < HD; d0 += SG_SIZE) {
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float kf = half_bits_to_f32(kr[d0 + u]);
                            for (int g = 0; g < GH; ++g)
                                sc[g] = mac_f32(sc[g], qs[static_cast<size_t>(g * HD + d0 + u)], kf);
                        }
                    }
                }
                const int dist = p - j;
                for (int g = 0; g < GH; ++g) {
                    float v = sc[g] * in.scale;
                    if constexpr (MUT != 2) {
                        if (ok && dist < in.ext)
                            v = v + in.tab[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(in.ext) +
                                           static_cast<size_t>(dist)];
                    }
                    v = ok ? v : -INFINITY;
                    S[static_cast<size_t>(g * WG + l)] = v;
                    sg_max[g] = (lane == 0) ? v : std::fmax(sg_max[g], v);
                }
            }
            for (int g = 0; g < GH; ++g) red[static_cast<size_t>(g * NS + sgi)] = sg_max[g];
        }

        // Phase 3: row maxima + sink
        for (int g = 0; g < GH; ++g) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = std::fmax(mx, red[static_cast<size_t>(g * NS + i)]);
            st[static_cast<size_t>(g)] = std::fmax(mx, in.sink[row0 + static_cast<size_t>(g)]);
        }

        // Phase 4: softmax exp + 128 lane-strided sums + SG16 xor butterfly
        for (int g = 0; g < GH; ++g) {
            const float mx = st[static_cast<size_t>(g)];
            for (int s = 0; s < AW / SG_SIZE; ++s) {
                float sgv[SG_SIZE];
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int a = s * SG_SIZE + lane;
                    float acc = 0.0f;
                    for (int i = a; i < nk; i += AW) {
                        const float e = std::exp(S[static_cast<size_t>(g * WG + i)] - mx);
                        S[static_cast<size_t>(g * WG + i)] = e;
                        acc += e;
                    }
                    sgv[lane] = acc;
                }
                sg_xor_sum_host(sgv);
                red[static_cast<size_t>(g * NS + s)] = sgv[0];
            }
        }

        // Phase 5: ascending 8-part fold + sink exp + FP32 reciprocal
        for (int g = 0; g < GH; ++g) {
            float tt = 0.0f;
            for (int i = 0; i < AW / SG_SIZE; ++i) tt += red[static_cast<size_t>(g * NS + i)];
            st[static_cast<size_t>(GH + g)] =
                1.0f / (tt + std::exp(in.sink[row0 + static_cast<size_t>(g)] - st[static_cast<size_t>(g)]));
        }

        // Phase 6: normalize each live head/key probability ONCE in-place in SLM S
        if constexpr (MUT != 1) {
            for (int l = 0; l < nk; ++l) {
                float iv[GH];
                for (int g = 0; g < GH; ++g) iv[g] = st[static_cast<size_t>(GH + g)];
                for (int g = 0; g < GH; ++g) S[static_cast<size_t>(g * WG + l)] *= iv[g];
            }
        }

        // Phase 7: P.V reading pre-normalized S directly with hoisted kb_slot per 128-key block
        const int nb = p / PVB - lo / PVB + 1;
        auto run_block = [&](int bi, int lc) {
            const int kb = (lo / PVB + bi) * PVB;
            const int kb_slot = slot_of(kb);
            const int ja = std::max(lo, kb);
            const int jb = std::min(p, kb + PVB - 1);
            const uint16_t *vr = Vb + static_cast<size_t>(kvh * HD + lc) * static_cast<size_t>(in.vld);
            float acc[GH] = {0.0f, 0.0f, 0.0f};
            if (ja == kb && jb == kb + PVB - 1) {
                for (int j0 = 0; j0 < PVB; j0 += SG_SIZE) {
                    const uint16_t *vp = vr + (kb_slot + j0);
                    const int rel0 = (kb - lo) + j0;
                    float pv[GH][SG_SIZE];
                    for (int g = 0; g < GH; ++g)
                        for (int lane = 0; lane < SG_SIZE; ++lane)
                            pv[g][lane] = S[static_cast<size_t>(g * WG + (rel0 + lane))];
                    for (int u = 0; u < SG_SIZE; ++u) {
                        const float vf = half_bits_to_f32(vp[u]);
                        for (int g = 0; g < GH; ++g) acc[g] = mac_f32(acc[g], pv[g][u], vf);
                    }
                }
            } else if (ja <= jb) {
                for (int j0 = (ja - kb) & ~(SG_SIZE - 1); kb + j0 <= jb; j0 += SG_SIZE) {
                    const int g0 = kb + j0;
                    if (g0 >= ja && g0 + SG_SIZE - 1 <= jb) {
                        const uint16_t *vp = vr + (kb_slot + j0);
                        const int rel0 = g0 - lo;
                        float pv[GH][SG_SIZE];
                        for (int g = 0; g < GH; ++g)
                            for (int lane = 0; lane < SG_SIZE; ++lane)
                                pv[g][lane] = S[static_cast<size_t>(g * WG + (rel0 + lane))];
                        for (int u = 0; u < SG_SIZE; ++u) {
                            const float vf = half_bits_to_f32(vp[u]);
                            for (int g = 0; g < GH; ++g) acc[g] = mac_f32(acc[g], pv[g][u], vf);
                        }
                    } else {
                        for (int j = std::max(ja, g0); j <= std::min(jb, g0 + SG_SIZE - 1); ++j) {
                            const float vf = half_bits_to_f32(vr[kb_slot + (j - kb)]);
                            const int rel = j - lo;
                            for (int g = 0; g < GH; ++g)
                                acc[g] = mac_f32(acc[g], S[static_cast<size_t>(g * WG + rel)], vf);
                        }
                    }
                }
            }
            for (int g = 0; g < GH; ++g) part[static_cast<size_t>((g * NB + bi) * CH + lc)] = acc[g];
        };
        const int active_pv = std::min(nb, NB - 1) * CH;
        for (int l = 0; l < active_pv; ++l) {
            const int bi = l / CH;
            const int lc = l % CH;
            run_block(bi, lc);
            if (nb == NB && bi == 0) run_block(NB - 1, lc);
        }

        // Phase 8: ascending block fold + sigmoid gate + out store
        for (int l = 0; l < GH * CH; ++l) {
            const int g = l / CH;
            const int lc = l % CH;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[static_cast<size_t>((g * NB + bi) * CH + lc)];
            const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(lc);
            in.out[i] = acc * (1.0f / (1.0f + std::exp(-in.gate[i])));
        }
    }
}

} // namespace host

#else // ---- SYCL Device Kernel (ONLY 1 kernel: WideAttnWinNormK, WG=1024, CS=1, grf_size<128>, sub_group_size<16>)

static_assert(SG_SIZE == SG && AW == ops::ATT_WG && PVB == fz::PVB, "ink::awnw constant mismatch");

struct WideAttnWinNormK {
    const float *Q;
    const float *tab;
    const float *sink;
    const float *gate;
    float *out;
    const SeqRow *mr;
    int vld;
    int nh;
    int nkvh;
    int ext;
    int win;
    int km;
    float scale;
    bool is_ring9;
    bool skip;
    sycl::local_accessor<float, 1> qs;
    sycl::local_accessor<float, 1> S;
    sycl::local_accessor<float, 1> part;
    sycl::local_accessor<float, 1> red;
    sycl::local_accessor<float, 1> st;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using HV16 = sycl::vec<sycl::half, 16>;
        auto sg = it.get_sub_group();
        const int grp = static_cast<int>(it.get_group(0));
        const int t = grp / nkvh;
        const int kvh = grp % nkvh;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int l = sgi * SG + lane;

        const SeqRow sr = gptr(mr)[t];
        const int p = sr.pos;
        const sycl::half *Kb = gptr(sr.Kc);
        const sycl::half *Vb = gptr(sr.Vc);
        const int lo = sycl::max(0, p - win + 1);
        const int nk = p - lo + 1;
        const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(nh) + static_cast<size_t>(kvh) * G;

        const float *Qg = gptr(Q);
        const float *tabg = gptr(tab);
        const float *sinkg = gptr(sink);
        const float *gateg = gptr(gate);
        float *outg = gptr(out);

        auto slot_of = [&](int pos) -> int {
            return is_ring9 ? swa9::ring_slot_mod9(pos) : (pos & km);
        };

        // Phase 1: Q -> SLM qs[GH * HD]
        if (l < GH * HD) qs[l] = Qg[row0 * HD + static_cast<size_t>(l)];
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 2: scores (thread l = key lo + l) + per-SG maxima
        {
            const int j = lo + l;
            const bool ok = l < nk;
            float sc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) sc[g] = 0.0f;
            if (!skip || sycl::any_of_group(sg, ok)) {
                const sycl::half *kr = Kb + static_cast<size_t>(slot_of(ok ? j : p)) * static_cast<size_t>(nkvh) * HD +
                                       static_cast<size_t>(kvh) * HD;
#pragma unroll
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    const HV16 kk = *reinterpret_cast<const HV16 *>(kr + d0);
                    float qv[GH];
#pragma unroll
                    for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float kf = static_cast<float>(kk[u]);
#pragma unroll
                        for (int g = 0; g < GH; ++g) sc[g] = mac(sc[g], sycl::select_from_group(sg, qv[g], u), kf);
                    }
                }
            }
            const int dist = p - j;
#pragma unroll
            for (int g = 0; g < GH; ++g) {
                float v = sc[g] * scale;
                if (ok && dist < ext)
                    v = v + tabg[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(ext) + static_cast<size_t>(dist)];
                v = ok ? v : -INFINITY;
                S[g * WG + l] = v;
                const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                if (lane == 0) red[g * NS + sgi] = m;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 3: row maxima across NS sub-groups + sink
        if (l < GH) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, sinkg[row0 + static_cast<size_t>(l)]);
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 4: softmax exponentials + 128 lane-strided sums + SG16 xor butterfly
        if (l < GH * AW) {
            const int g = l / AW;
            const int a = l % AW;
            const float mx = st[g];
            float acc = 0.0f;
            for (int i = a; i < nk; i += AW) {
                const float e = sycl::exp(S[g * WG + i] - mx);
                S[g * WG + i] = e;
                acc += e;
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) red[g * NS + a / SG] = acc;
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 5: ascending 8-part fold + sink exp + exact FP32 reciprocal
        if (l < GH) {
            float tt = 0.0f;
            for (int i = 0; i < AW / SG; ++i) tt += red[l * NS + i];
            st[GH + l] = 1.0f / (tt + sycl::exp(sinkg[row0 + static_cast<size_t>(l)] - st[l]));
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 6: normalize each live head/key probability ONCE in-place in existing SLM S
        if (l < nk) {
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
#pragma unroll
            for (int g = 0; g < GH; ++g) S[g * WG + l] = S[g * WG + l] * iv[g];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 7: P.V reading pre-normalized S directly with hoisted kb_slot per 128-key block
        const int nb = p / PVB - lo / PVB + 1;
        auto block = [&](int bi, int lc) {
            const int kb = (lo / PVB + bi) * PVB;
            const int kb_slot = slot_of(kb);
            const int ja = sycl::max(lo, kb);
            const int jb = sycl::min(p, kb + PVB - 1);
            const sycl::half *vr = Vb + static_cast<size_t>(kvh * HD + lc) * static_cast<size_t>(vld);
            float acc[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) acc[g] = 0.0f;
            if (ja == kb && jb == kb + PVB - 1) {
#pragma unroll
                for (int j0 = 0; j0 < PVB; j0 += SG) {
                    const HV16 vv = *reinterpret_cast<const HV16 *>(vr + (kb_slot + j0));
                    const int rel = (kb - lo) + j0 + lane;
                    float pv[GH];
#pragma unroll
                    for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + rel];
#pragma unroll
                    for (int u = 0; u < SG; ++u) {
                        const float vf = static_cast<float>(vv[u]);
#pragma unroll
                        for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                    }
                }
            } else if (ja <= jb) {
                for (int j0 = (ja - kb) & ~(SG - 1); kb + j0 <= jb; j0 += SG) {
                    const int g0 = kb + j0;
                    if (g0 >= ja && g0 + SG - 1 <= jb) {
                        const HV16 vv = *reinterpret_cast<const HV16 *>(vr + (kb_slot + j0));
                        const int rel = (g0 - lo) + lane;
                        float pv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WG + rel];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float vf = static_cast<float>(vv[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], sycl::select_from_group(sg, pv[g], u), vf);
                        }
                    } else {
                        for (int j = sycl::max(ja, g0); j <= sycl::min(jb, g0 + SG - 1); ++j) {
                            const float vf = static_cast<float>(vr[kb_slot + (j - kb)]);
                            const int rel = j - lo;
#pragma unroll
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], S[g * WG + rel], vf);
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GH; ++g) part[(g * NB + bi) * CH + lc] = acc[g];
        };
        if (l < sycl::min(nb, NB - 1) * CH) {
            const int bi = l / CH;
            const int lc = l % CH;
            block(bi, lc);
            if (nb == NB && bi == 0) block(NB - 1, lc);
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 8: ascending block fold + sigmoid gate + out store
        if (l < GH * CH) {
            const int g = l / CH;
            const int lc = l % CH;
            float acc = 0.0f;
            for (int bi = 0; bi < nb; ++bi) acc += part[(g * NB + bi) * CH + lc];
            const size_t i = (row0 + static_cast<size_t>(g)) * HD + static_cast<size_t>(lc);
            outg[i] = acc * (1.0f / (1.0f + sycl::exp(-gateg[i])));
        }
    }
};

inline sycl::event launch_wide_attn_win_norm(sycl::queue &q, const Plan &plan) {
    detail::require(plan.valid(), "launch_wide_attn_win_norm: invalid plan");
    const Input &in = plan.in();
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WG)),
                               sycl::range<1>(static_cast<size_t>(WG)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(static_cast<size_t>(GH * HD), h);
        sycl::local_accessor<float, 1> S(static_cast<size_t>(GH * WG), h);
        sycl::local_accessor<float, 1> part(static_cast<size_t>(GH * NB * CH), h);
        sycl::local_accessor<float, 1> red(static_cast<size_t>(GH * NS), h);
        sycl::local_accessor<float, 1> st(static_cast<size_t>(2 * GH), h);
        h.parallel_for(nr, WideAttnWinNormK{
                               in.Q, in.tab, in.sink, in.gate, in.out, in.mr,
                               in.vld, in.nh, in.nkvh, in.ext, in.win, in.km,
                               in.scale, in.is_ring9, in.skip, qs, S, part, red, st});
    });
}

#endif // INK_AWNW_HOST_ONLY

} // namespace ink::awnw

#endif // defined(INK_WIDE_MULTI) || defined(INK_AWNW_HOST_ONLY)
