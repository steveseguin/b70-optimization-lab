#pragma once
// wide_attn_win_2wg.hpp: Mega-Win #60 Track B Lever #1 (#60B-1) — Wide 512-thread (2 WGs/Xe2-core)
// Multi-Sequence (SeqRow) Normalize-Once Fused Windowed Attention (namespace ink::awnw2).
//
// Why incumbent WideAttnWinNormK (wide_attn_win_norm.hpp) runs at ~77% DRAM BW on Wide W=32:
//   - WG = 1024 (64 SGs) saturates an entire Xe2-core's 64 thread slots (at grf_size<128>),
//     forcing exactly 1 WG/core (256 WGs = 8 waves on 32 cores).
//   - While that 1 WG sits in softmax barriers/reductions (Phases 3-6, 4 barriers between K and V),
//     the core has no second resident WG to issue K/V memory loads.
//
// Design (ONLY 1 GPU kernel: WideAttnWin2WGK, WG = 512 = 32 SGs, CS = 1, 28,056 B SLM -> 2 WGs/core in 64 KiB):
//   - Same 256 WGs (ntok * nkvh) for W=32, 8 KV heads; half the threads per WG (512 vs 1024).
//   - Phase 1: Q -> SLM qs[GH * HD] (384 <= 512 threads, single pass).
//   - Phase 2: Each thread l in [0, 512) scores 2 keys: k0 = l and k1 = l + 512, sharing the SLM Q
//     broadcast qv[0..2] across both keys when any lane in the SG has k1 < nk (and skipping k1
//     completely when nk <= 512). Each key preserves the exact ascending d=0..127 mac() chain.
//   - Phase 3: Fold NS = 32 per-SG maxima + sink (max is associative/commutative -> bit-exact).
//   - Phase 4: UNCHANGED 1-pass 384-thread softmax (GH * AW = 384 <= 512 threads!) preserving the
//     exact 128 lane-strided sums and SG16 XOR butterfly order.
//   - Phase 5: UNCHANGED ascending 8-part fold + sink exp + exact FP32 reciprocal.
//   - Phase 6: Normalize live probabilities ONCE in-place in SLM S for keys l and l + 512.
//   - Phase 7: 4 thread rows (bi0 = l / 128 in 0..3, lc = l % 128) run single loop bi = bi0; bi < nb; bi += 4.
//     When nb == 9, row 0 handles {0, 4, 8} where blocks 0 & 8 sum to 128 keys -> exact 2 full blocks/row.
//   - Phase 8: UNCHANGED ascending block fold bi = 0..nb-1 + sigmoid gate + out store.
//
// Exactness: 0-ULP bit-for-bit identical to WideAttnWinNormK and fz::attn_win_fused(_ring9)<3,3,1>
// in BOTH FMA and -DINK_NO_FMA under -fp-model=precise -ffp-contract=off.
// Resources: grf_size<128>, sub_group_size<16>, 28,056 B SLM (<= 32 KiB -> 2 WGs/Xe2-core), 0 B priv, 0 B spill.
//
// Host-only mode: define INK_AWNW2_HOST_ONLY before including this header.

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

#ifndef INK_AWNW2_HOST_ONLY
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::awnw2 {

inline constexpr int G = 3;
inline constexpr int GH = 3;
inline constexpr int HD = 128;
inline constexpr int SG_SIZE = 16;
inline constexpr int AW = 128;              // ops::ATT_WG
inline constexpr int PVB = 128;             // fz::PVB
inline constexpr int WIN_MAX = 1024;
inline constexpr int WG = 512;              // 2 WGs per Xe2-core (32 SGs/WG at grf_size<128>)
inline constexpr int CS = 1;                // wide CS=1 (128 channels/WG)
inline constexpr int CH = HD / CS;          // 128
inline constexpr int NB = WIN_MAX / PVB + 1; // 9 P.V blocks max across a 1024-key window
inline constexpr int NS = WG / SG_SIZE;     // 32 sub-groups per WG
inline constexpr int PV_ROWS = WG / CH;     // 4 block rows per WG
inline constexpr int M_MIN = 1;
inline constexpr int M_MAX = 32;
inline constexpr int NKVH_MAX = 256;
inline constexpr int EXT_MAX = 65536;
inline constexpr int KM_MIN = PVB - 1;      // 127: guarantees ring size >= 128
inline constexpr int POS_INT_MARGIN = (GH - 1) * WIN_MAX > (WIN_MAX + PVB) ? (GH - 1) * WIN_MAX : (WIN_MAX + PVB);
inline constexpr int PROD_NKVH = 8;
inline constexpr int PROD_E = 2304;
inline constexpr size_t PROD_ST_SLOT_F = static_cast<size_t>(2 * PROD_NKVH * HD + 2 * PROD_E) * 3u; // 19,968 floats
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_HV16 = 32;    // 16 x binary16 (sycl::vec<sycl::half, 16>)

static_assert(WG == 512 && NS == 32 && PV_ROWS == 4 && GH * AW <= WG && GH * HD <= WG && GH * CH <= WG,
              "ink::awnw2: WG=512 must fit 1-pass Q load, 384-thread softmax, and 384-thread output fold");
static_assert(AW / SG_SIZE <= NS, "ink::awnw2: red stride NS must fit AW/SG_SIZE=8 softmax partials");

constexpr int safe_pos_max(bool is_ring9) noexcept {
    const int gen_max = std::numeric_limits<int>::max() - POS_INT_MARGIN;
    return is_ring9 ? (swa9::MAX_ATTN_POS < gen_max ? swa9::MAX_ATTN_POS : gen_max) : gen_max;
}

constexpr size_t slm_floats() noexcept {
    return static_cast<size_t>(GH * HD) +
           static_cast<size_t>(GH * WIN_MAX) +
           static_cast<size_t>(GH * NB * CH) +
           static_cast<size_t>(GH * NS) +
           static_cast<size_t>(2 * GH);
}
constexpr size_t slm_bytes() noexcept { return slm_floats() * sizeof(float); }
static_assert(slm_bytes() == 28056u && slm_bytes() <= 32768u,
              "ink::awnw2 SLM must be 28,056 B (<= 32 KiB so 2 WGs fit in 64 KiB Xe2 SLM)");

constexpr bool km_mask_ok(int km) noexcept {
    if (km < KM_MIN) return false;
    const uint32_t u = static_cast<uint32_t>(km);
    return (u & (u + 1u)) == 0u;
}

#ifdef INK_AWNW2_HOST_ONLY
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

static_assert(sizeof(Half) == 2 && alignof(Half) == 2, "ink::awnw2::Half must be 2B");

inline float mac_f32(float acc, float a, float b) noexcept {
#ifndef INK_AWNW2_HOST_ONLY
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
    int ntok = 0;                    // live sequences in [1, 32]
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
    size_t k_slot_halves = 0;
    size_t v_slot_halves = 0;
    size_t st_slot_floats = 0;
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
    if (!cond) throw std::invalid_argument(std::string("ink::awnw2::Plan: ") + msg);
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
        require(in.ntok >= M_MIN && in.ntok <= M_MAX, "ntok must be in [1, 32]");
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
            require(nk >= 1 && nk <= WIN_MAX, "row window exceeds WIN_MAX=1024");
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

            const float *si = in.mr_host[t].st_in;
            const float *so = in.mr_host[t].st_out;
            if (si != nullptr || so != nullptr) {
                require(in.st_slot_floats >= PROD_ST_SLOT_F, "st_slot_floats smaller than production state slot (19,968 floats)");
                if (si != nullptr) {
                    require(aligned_ok(si, ALIGN_F32) && range_ok(si, st_bytes), "mr_host st_in invalid");
                    require(!ranges_overlap(in.out, q_bytes, si, st_bytes), "out overlaps live full st_in slot");
                }
                if (so != nullptr) {
                    require(aligned_ok(so, ALIGN_F32) && range_ok(so, st_bytes), "mr_host st_out invalid");
                    require(!ranges_overlap(in.out, q_bytes, so, st_bytes), "out overlaps live full st_out slot");
                }
            }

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

// ---- Host-executable kernel model (ASan/UBSan verification) ----------------------------------------------------

#ifdef INK_AWNW2_HOST_ONLY

namespace host {

inline void sg_xor_sum_host(float v[SG_SIZE]) noexcept {
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        float prev[SG_SIZE];
        for (int lane = 0; lane < SG_SIZE; ++lane) prev[lane] = v[lane];
        for (int lane = 0; lane < SG_SIZE; ++lane) v[lane] = prev[lane] + prev[lane ^ o];
    }
}

inline void eval_host(const Plan &plan) {
    detail::require(plan.valid(), "eval_host: invalid plan");
    const Input &in = plan.in();
    const float slm_poison = std::bit_cast<float>(0x7fc0deadu);

    auto slot_of = [&](int pos) -> int {
        return in.is_ring9 ? swa9::ring_slot_mod9(pos) : (pos & in.km);
    };

    std::vector<float> qs(static_cast<size_t>(GH * HD));
    std::vector<float> S(static_cast<size_t>(GH * WIN_MAX));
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

        // Phase 2: scores (2 keys per thread: l and l + 512) + per-SG maxima across 32 SGs
        for (int sgi = 0; sgi < NS; ++sgi) {
            bool any0 = false, any1 = false;
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int l = sgi * SG_SIZE + lane;
                if (l < nk) any0 = true;
                if (l + WG < nk) any1 = true;
            }
            float sg_max[GH] = {-INFINITY, -INFINITY, -INFINITY};
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int l = sgi * SG_SIZE + lane;
                const int k0 = l, k1 = l + WG;
                const int j0 = lo + k0, j1 = lo + k1;
                const bool ok0 = k0 < nk, ok1 = k1 < nk;
                float sc0[GH] = {0.0f, 0.0f, 0.0f};
                float sc1[GH] = {0.0f, 0.0f, 0.0f};
                if (!in.skip || any0) {
                    const uint16_t *kr0 = Kb + static_cast<size_t>(slot_of(ok0 ? j0 : p)) * static_cast<size_t>(in.nkvh) * HD +
                                          static_cast<size_t>(kvh) * HD;
                    if (!in.skip || any1) {
                        const uint16_t *kr1 = Kb + static_cast<size_t>(slot_of(ok1 ? j1 : p)) * static_cast<size_t>(in.nkvh) * HD +
                                              static_cast<size_t>(kvh) * HD;
                        for (int d0 = 0; d0 < HD; d0 += SG_SIZE) {
                            for (int u = 0; u < SG_SIZE; ++u) {
                                const float kf = half_bits_to_f32(kr0[d0 + u]);
                                for (int g = 0; g < GH; ++g)
                                    sc0[g] = mac_f32(sc0[g], qs[static_cast<size_t>(g * HD + d0 + u)], kf);
                            }
                            for (int u = 0; u < SG_SIZE; ++u) {
                                const float kf = half_bits_to_f32(kr1[d0 + u]);
                                for (int g = 0; g < GH; ++g)
                                    sc1[g] = mac_f32(sc1[g], qs[static_cast<size_t>(g * HD + d0 + u)], kf);
                            }
                        }
                    } else {
                        for (int d0 = 0; d0 < HD; d0 += SG_SIZE) {
                            for (int u = 0; u < SG_SIZE; ++u) {
                                const float kf = half_bits_to_f32(kr0[d0 + u]);
                                for (int g = 0; g < GH; ++g)
                                    sc0[g] = mac_f32(sc0[g], qs[static_cast<size_t>(g * HD + d0 + u)], kf);
                            }
                        }
                    }
                }
                const int dist0 = p - j0;
                const int dist1 = p - j1;
                for (int g = 0; g < GH; ++g) {
                    float v0 = sc0[g] * in.scale;
                    if (ok0 && dist0 < in.ext)
                        v0 = v0 + in.tab[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(in.ext) + static_cast<size_t>(dist0)];
                    v0 = ok0 ? v0 : -INFINITY;
                    S[static_cast<size_t>(g * WIN_MAX + k0)] = v0;

                    float v1 = sc1[g] * in.scale;
                    if (ok1 && dist1 < in.ext)
                        v1 = v1 + in.tab[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(in.ext) + static_cast<size_t>(dist1)];
                    v1 = ok1 ? v1 : -INFINITY;
                    S[static_cast<size_t>(g * WIN_MAX + k1)] = v1;

                    const float vp = std::fmax(v0, v1);
                    sg_max[g] = (lane == 0) ? vp : std::fmax(sg_max[g], vp);
                }
            }
            for (int g = 0; g < GH; ++g) red[static_cast<size_t>(g * NS + sgi)] = sg_max[g];
        }

        // Phase 3: row maxima across NS=32 SGs + sink
        for (int g = 0; g < GH; ++g) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = std::fmax(mx, red[static_cast<size_t>(g * NS + i)]);
            st[static_cast<size_t>(g)] = std::fmax(mx, in.sink[row0 + static_cast<size_t>(g)]);
        }

        // Phase 4: unchanged 1-pass 384-thread softmax exp + 128 lane-strided sums + SG16 xor butterfly
        for (int g = 0; g < GH; ++g) {
            const float mx = st[static_cast<size_t>(g)];
            for (int s = 0; s < AW / SG_SIZE; ++s) {
                float sgv[SG_SIZE];
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int a = s * SG_SIZE + lane;
                    float acc = 0.0f;
                    for (int i = a; i < nk; i += AW) {
                        const float e = std::exp(S[static_cast<size_t>(g * WIN_MAX + i)] - mx);
                        S[static_cast<size_t>(g * WIN_MAX + i)] = e;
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

        // Phase 6: normalize live probabilities once (l and l + 512)
        for (int l = 0; l < WG; ++l) {
            if (l < nk) {
                float iv[GH];
                for (int g = 0; g < GH; ++g) iv[g] = st[static_cast<size_t>(GH + g)];
                for (int g = 0; g < GH; ++g) S[static_cast<size_t>(g * WIN_MAX + l)] *= iv[g];
                if (l + WG < nk) {
                    for (int g = 0; g < GH; ++g) S[static_cast<size_t>(g * WIN_MAX + (l + WG))] *= iv[g];
                }
            }
        }

        // Phase 7: 4 thread rows stepping by 4 across nb blocks
        const int nb = p / PVB - lo / PVB + 1;
        for (int l = 0; l < WG; ++l) {
            const int bi0 = l / CH;
            const int lc = l % CH;
            const uint16_t *vr = Vb + static_cast<size_t>(kvh * HD + lc) * static_cast<size_t>(in.vld);
            for (int bi = bi0; bi < nb; bi += PV_ROWS) {
                const int kb = (lo / PVB + bi) * PVB;
                const int kb_slot = slot_of(kb);
                const int ja = std::max(lo, kb);
                const int jb = std::min(p, kb + PVB - 1);
                float acc[GH] = {0.0f, 0.0f, 0.0f};
                if (ja == kb && jb == kb + PVB - 1) {
                    for (int j0 = 0; j0 < PVB; j0 += SG_SIZE) {
                        const uint16_t *vp = vr + (kb_slot + j0);
                        const int rel0 = (kb - lo) + j0;
                        float pv[GH][SG_SIZE];
                        for (int g = 0; g < GH; ++g)
                            for (int lane = 0; lane < SG_SIZE; ++lane)
                                pv[g][lane] = S[static_cast<size_t>(g * WIN_MAX + (rel0 + lane))];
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
                                    pv[g][lane] = S[static_cast<size_t>(g * WIN_MAX + (rel0 + lane))];
                            for (int u = 0; u < SG_SIZE; ++u) {
                                const float vf = half_bits_to_f32(vp[u]);
                                for (int g = 0; g < GH; ++g) acc[g] = mac_f32(acc[g], pv[g][u], vf);
                            }
                        } else {
                            for (int j = std::max(ja, g0); j <= std::min(jb, g0 + SG_SIZE - 1); ++j) {
                                const float vf = half_bits_to_f32(vr[kb_slot + (j - kb)]);
                                const int rel = j - lo;
                                for (int g = 0; g < GH; ++g)
                                    acc[g] = mac_f32(acc[g], S[static_cast<size_t>(g * WIN_MAX + rel)], vf);
                            }
                        }
                    }
                }
                for (int g = 0; g < GH; ++g) part[static_cast<size_t>((g * NB + bi) * CH + lc)] = acc[g];
            }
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

#else // ---- SYCL Device Kernel (WideAttnWin2WGK, WG=512, CS=1, grf_size<128>, sub_group_size<16>) ------------

static_assert(SG_SIZE == SG && AW == ops::ATT_WG && PVB == fz::PVB, "ink::awnw2 constant mismatch");

struct WideAttnWin2WGK {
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
        const int l = sgi * SG + lane; // 0..511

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

        // Phase 1: Q -> SLM qs[GH * HD] (384 <= 512)
        if (l < GH * HD) qs[l] = Qg[row0 * HD + static_cast<size_t>(l)];
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 2: scores for 2 keys per lane (k0 = l, k1 = l + 512) + per-SG maxima across 32 SGs
        {
            const int k0 = l;
            const int k1 = l + WG;
            const int j0 = lo + k0;
            const int j1 = lo + k1;
            const bool ok0 = k0 < nk;
            const bool ok1 = k1 < nk;
            float sc0[GH];
            float sc1[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) {
                sc0[g] = 0.0f;
                sc1[g] = 0.0f;
            }
            const bool any0 = !skip || sycl::any_of_group(sg, ok0);
            const bool any1 = !skip || sycl::any_of_group(sg, ok1);
            if (any0) {
                const sycl::half *kr0 = Kb + static_cast<size_t>(slot_of(ok0 ? j0 : p)) * static_cast<size_t>(nkvh) * HD +
                                        static_cast<size_t>(kvh) * HD;
                if (any1) {
                    const sycl::half *kr1 = Kb + static_cast<size_t>(slot_of(ok1 ? j1 : p)) * static_cast<size_t>(nkvh) * HD +
                                            static_cast<size_t>(kvh) * HD;
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG) {
                        const HV16 kk0 = *reinterpret_cast<const HV16 *>(kr0 + d0);
                        const HV16 kk1 = *reinterpret_cast<const HV16 *>(kr1 + d0);
                        float qv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float kf0 = static_cast<float>(kk0[u]);
                            const float kf1 = static_cast<float>(kk1[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g) {
                                const float q = sycl::select_from_group(sg, qv[g], u);
                                sc0[g] = mac(sc0[g], q, kf0);
                                sc1[g] = mac(sc1[g], q, kf1);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int d0 = 0; d0 < HD; d0 += SG) {
                        const HV16 kk0 = *reinterpret_cast<const HV16 *>(kr0 + d0);
                        float qv[GH];
#pragma unroll
                        for (int g = 0; g < GH; ++g) qv[g] = qs[g * HD + d0 + lane];
#pragma unroll
                        for (int u = 0; u < SG; ++u) {
                            const float kf = static_cast<float>(kk0[u]);
#pragma unroll
                            for (int g = 0; g < GH; ++g)
                                sc0[g] = mac(sc0[g], sycl::select_from_group(sg, qv[g], u), kf);
                        }
                    }
                }
            }
            const int dist0 = p - j0;
            const int dist1 = p - j1;
#pragma unroll
            for (int g = 0; g < GH; ++g) {
                float v0 = sc0[g] * scale;
                if (ok0 && dist0 < ext)
                    v0 = v0 + tabg[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(ext) + static_cast<size_t>(dist0)];
                v0 = ok0 ? v0 : -INFINITY;
                S[g * WIN_MAX + k0] = v0;

                float v1 = sc1[g] * scale;
                if (ok1 && dist1 < ext)
                    v1 = v1 + tabg[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(ext) + static_cast<size_t>(dist1)];
                v1 = ok1 ? v1 : -INFINITY;
                S[g * WIN_MAX + k1] = v1;

                const float m = sycl::reduce_over_group(sg, sycl::fmax(v0, v1), sycl::maximum<float>());
                if (lane == 0) red[g * NS + sgi] = m;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 3: row maxima across NS=32 sub-groups + sink
        if (l < GH) {
            float mx = -INFINITY;
            for (int i = 0; i < NS; ++i) mx = sycl::fmax(mx, red[l * NS + i]);
            st[l] = sycl::fmax(mx, sinkg[row0 + static_cast<size_t>(l)]);
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 4: UNCHANGED 1-pass 384-thread softmax exp + 128 lane-strided sums + SG16 xor butterfly
        if (l < GH * AW) {
            const int g = l / AW;
            const int a = l % AW;
            const float mx = st[g];
            float acc = 0.0f;
            for (int i = a; i < nk; i += AW) {
                const float e = sycl::exp(S[g * WIN_MAX + i] - mx);
                S[g * WIN_MAX + i] = e;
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

        // Phase 6: normalize live probabilities ONCE in-place in SLM S (l and l + 512)
        if (l < nk) {
            float iv[GH];
#pragma unroll
            for (int g = 0; g < GH; ++g) iv[g] = st[GH + g];
#pragma unroll
            for (int g = 0; g < GH; ++g) S[g * WIN_MAX + l] = S[g * WIN_MAX + l] * iv[g];
            if (l + WG < nk) {
#pragma unroll
                for (int g = 0; g < GH; ++g) S[g * WIN_MAX + (l + WG)] = S[g * WIN_MAX + (l + WG)] * iv[g];
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 7: P.V across 4 thread rows (bi = bi0, bi0 + 4, [bi0 + 8]) with hoisted kb_slot
        const int nb = p / PVB - lo / PVB + 1;
        const int bi0 = l / CH; // 0..3
        const int lc = l % CH;  // 0..127
        const sycl::half *vr = Vb + static_cast<size_t>(kvh * HD + lc) * static_cast<size_t>(vld);
        for (int bi = bi0; bi < nb; bi += PV_ROWS) {
            const int kb = (lo / PVB + bi) * PVB;
            const int kb_slot = slot_of(kb);
            const int ja = sycl::max(lo, kb);
            const int jb = sycl::min(p, kb + PVB - 1);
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
                    for (int g = 0; g < GH; ++g) pv[g] = S[g * WIN_MAX + rel];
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
                        for (int g = 0; g < GH; ++g) pv[g] = S[g * WIN_MAX + rel];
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
                            for (int g = 0; g < GH; ++g) acc[g] = mac(acc[g], S[g * WIN_MAX + rel], vf);
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GH; ++g) part[(g * NB + bi) * CH + lc] = acc[g];
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 8: ascending block fold + sigmoid gate + out store (384 <= 512)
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

inline sycl::event launch_wide_attn_win_2wg(sycl::queue &q, const Plan &plan) {
    detail::require(plan.valid(), "launch_wide_attn_win_2wg: invalid plan");
    const Input &in = plan.in();
    const sycl::nd_range<1> nr(sycl::range<1>(plan.total_wgs() * static_cast<size_t>(WG)),
                               sycl::range<1>(static_cast<size_t>(WG)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(static_cast<size_t>(GH * HD), h);
        sycl::local_accessor<float, 1> S(static_cast<size_t>(GH * WIN_MAX), h);
        sycl::local_accessor<float, 1> part(static_cast<size_t>(GH * NB * CH), h);
        sycl::local_accessor<float, 1> red(static_cast<size_t>(GH * NS), h);
        sycl::local_accessor<float, 1> st(static_cast<size_t>(2 * GH), h);
        h.parallel_for(nr, WideAttnWin2WGK{in.Q, in.tab, in.sink, in.gate, in.out, in.mr, in.vld, in.nh, in.nkvh,
                                           in.ext, in.win, in.km, in.scale, in.is_ring9, in.skip, qs, S, part, red, st});
    });
}

#endif // INK_AWNW2_HOST_ONLY

} // namespace ink::awnw2
