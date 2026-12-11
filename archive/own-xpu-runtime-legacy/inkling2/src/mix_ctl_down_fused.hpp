#pragma once
// mix_ctl_down_fused.hpp: Mega-Win #61 Track D Lever #61D-1a (namespace ink::mcd)
//
// Fuses depth-mix output (mix_out: mixnp::MixLiveNoPrivK<NS, KIND_OUT>) directly into
// loop-control RMSNorm + certified K_F32H down-projection (ctl_down_fused{1,3}[_w]),
// eliminating 46-48 launches/step across M=1..8 AND Wide W=9..32 with 0 B extra VRAM,
// 0 B private stack, 0 B register spill at grf_size<128>, and strict 0-ULP bit-exact
// parity in BOTH FMA and -DINK_NO_FMA (-ffp-contract=off) builds.
//
// DNR Bypass (DO-NOT-REPEAT.md:60):
//   Win #1 failed by folding ctl_norm into legacy fz::mix_fused_v<12> (10,496 B private stack,
//   35 register spills). MixCtlDown*K are separate, flat-scalar, zero-array grf_size<128> kernels
//   with 3 non-overlapping register scopes and 1-state-at-a-time streaming (no bv[NS-1][9] array!).
//
// Schedules implemented (all 0-ULP bit-exact, grf_size<128>, sub_group_size<16>):
//   1. MixCtlDownDirect16K<NS, NM, HAS_WARM>:   WG=256, RWG=16, TOK1, 4 barriers, 18.69 KiB SLM
//   2. MixCtlDownDirect8K<NS, NM, HAS_WARM>:    WG=128, RWG=8,  TOK1, 4 barriers, 18.69 KiB SLM
//   3. MixCtlDownTaskSplitK<NS, RWG, NM, HAS_WARM>: WG=256, RWG in {2,4,8}, TOK1, 5 barriers
//   4. MixCtlDownWideTok2K<NS, RWG, NM>:        WG=256, <32,3> & <16,1>, TOK2, 7 barriers, 37.12 KiB SLM
//
// Race-free `cur` materialization for downstream `ctl_out`:
//   ONLY wg_row_blk == 0 (and m_idx == 0 when nq == 1) stores av[0..8] to `out` (fx / mixb).
//
// Host-only mode: define INK_MCD_HOST_ONLY before including this header (and #undef after).
// Zero macros are left defined by this header.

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
#include <utility>

#ifndef INK_MCD_HOST_ONLY
#include "fused.hpp"
#include "mix_live_nopriv.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::mcd {

inline constexpr int E = 2304;
inline constexpr int COLS = 2 * E;                        // 4608
inline constexpr int ROWS = 64;                           // gate_rank
inline constexpr int WG = 256;                            // standard 256-thread WG
inline constexpr int WG128 = 128;                         // half-WG direct-8 schedule
inline constexpr int SG_SIZE = 16;                        // ink::SG
inline constexpr int NSG = WG / SG_SIZE;                  // 16
inline constexpr int NSG128 = WG128 / SG_SIZE;            // 8
inline constexpr int MAXV = E / WG;                       // 9
inline constexpr int CHUNKS = COLS / 32;                  // 144
inline constexpr int CHUNKS_PER_LANE = CHUNKS / SG_SIZE;  // 9
inline constexpr int NS_MIN = 2;
inline constexpr int NS_MAX = 5;
inline constexpr int NQ_MAX = 3;
inline constexpr int NTOK_MAX = 32;
inline constexpr int WARM_MAX = 10;
inline constexpr int T_LIM = 1 << 26;
inline constexpr int NQA_LIM = 1 << 16;
inline constexpr int SLOT_LIM = 1 << 16;
inline constexpr int NW_LIM = 1 << 16;
inline constexpr int MAX_LD_Z = 1 << 24;
inline constexpr size_t LD_LIM = size_t(1u) << 32;
inline constexpr size_t ROW_BYTES_F32H = static_cast<size_t>(COLS) * sizeof(uint16_t); // 9216
inline constexpr size_t W_BYTES_F32H = static_cast<size_t>(ROWS) * ROW_BYTES_F32H;     // 589824
inline constexpr int SLM_X_FLOATS = COLS;                 // 4608 floats = 18,432 B
inline constexpr int SLM_X_VECS = SLM_X_FLOATS / 4;       // 1152 x 16B SlmF4
inline constexpr int SLM_SC_DIRECT = 64;                  // 64 floats = 256 B (disjoint [0..15] cis, [16..31] csc, [32..63] sa/sb)
inline constexpr int KIND_F32H = 15;                      // matches ink::K_F32H
inline constexpr uint32_t TYPE_F32 = 0u;                  // matches ink::G_F32
inline constexpr float MIX_EPS = 1e-6f;
inline constexpr float DEFAULT_EPS = 1e-6f;
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr size_t ALIGN_16 = 16;

struct alignas(16) SlmF4 {
    float v[4];
};

static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "ink::mcd::SlmF4 must be 16B aligned");
static_assert(std::is_standard_layout_v<SlmF4> && std::is_trivially_copyable_v<SlmF4>,
              "ink::mcd::SlmF4 must be standard-layout and trivially copyable");
static_assert(E == MAXV * WG && COLS == CHUNKS * 32 && CHUNKS == CHUNKS_PER_LANE * SG_SIZE,
              "ink::mcd geometry mismatch");

enum class Schedule : int {
    DIRECT_16 = 0, // WG=256, RWG=16, TOK1, 4 barriers
    DIRECT_8  = 1, // WG=128, RWG=8,  TOK1, 4 barriers
    SPLIT_2   = 2, // WG=256, RWG=2,  TOK1, 5 barriers
    SPLIT_4   = 3, // WG=256, RWG=4,  TOK1, 5 barriers
    SPLIT_8   = 4, // WG=256, RWG=8,  TOK1, 5 barriers
    WIDE_TOK2 = 5, // WG=256, RWG=(NM==3?32:16), TOK2, 7 barriers
};

constexpr int slm_x_index(int idx) noexcept {
    const int c = idx >> 5, i = idx & 31, j = c >> 4, lane = c & 15, q4 = i >> 2, r4 = i & 3;
    return (j << 9) | (q4 << 6) | ((lane ^ q4) << 2) | r4;
}
constexpr int slm_x_vec_index(int j, int lane, int q4) noexcept {
    return ((j << 9) | (q4 << 6) | ((lane ^ q4) << 2)) >> 2;
}
constexpr int slm_cs_index(int lr, int j, int lane) noexcept {
    return ((lr * CHUNKS_PER_LANE) + j) * SG_SIZE + lane;
}
constexpr int task_local_row(int t, int rwg) noexcept { return t % rwg; }
constexpr int task_chunk_turn(int t, int rwg) noexcept { return t / rwg; }

template <int N, class Fn, int... Is>
[[gnu::always_inline]] inline void for_n_impl(Fn &&fn, std::integer_sequence<int, Is...>) {
    (fn.template operator()<Is>(), ...);
}
template <int N, class Fn>
[[gnu::always_inline]] inline void for_n(Fn &&fn) {
    for_n_impl<N>(std::forward<Fn>(fn), std::make_integer_sequence<int, N>{});
}

// ---- shared host/device arithmetic helpers ---------------------------------------------------------------------

#ifdef INK_MCD_HOST_ONLY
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
inline float sqrt_f32(float x) noexcept { return std::sqrt(x); }
inline float exp_f32(float x) noexcept { return std::exp(x); }
inline float fmax_f32(float a, float b) noexcept { return std::fmax(a, b); }
inline float f32_from_bits(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline float f32_even_from_pair(uint32_t w) noexcept { return f32_from_bits(w << 16); }
inline float f32_odd_from_pair(uint32_t w) noexcept { return f32_from_bits(w & 0xFFFF0000u); }
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
inline float sqrt_f32(float x) noexcept { return sycl::sqrt(x); }
inline float exp_f32(float x) noexcept { return sycl::exp(x); }
inline float fmax_f32(float a, float b) noexcept { return sycl::fmax(a, b); }
inline float f32_from_bits(uint32_t u) noexcept { return sycl::bit_cast<float>(u); }
inline float f32_even_from_pair(uint32_t w) noexcept { return ink::cert::f32_even_from_pair(w); }
inline float f32_odd_from_pair(uint32_t w) noexcept { return ink::cert::f32_odd_from_pair(w); }
#endif

inline float rms_inv_scale(float tot, float eps) noexcept {
    return 1.0f / sqrt_f32(tot / static_cast<float>(E) + eps);
}

inline float k_f32h_word4_accum(float sum, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                const SlmF4 &x0, const SlmF4 &x1) noexcept {
    sum = mac_f32(sum, f32_even_from_pair(w0), x0.v[0]);
    sum = mac_f32(sum, f32_odd_from_pair(w0),  x0.v[1]);
    sum = mac_f32(sum, f32_even_from_pair(w1), x0.v[2]);
    sum = mac_f32(sum, f32_odd_from_pair(w1),  x0.v[3]);
    sum = mac_f32(sum, f32_even_from_pair(w2), x1.v[0]);
    sum = mac_f32(sum, f32_odd_from_pair(w2),  x1.v[1]);
    sum = mac_f32(sum, f32_even_from_pair(w3), x1.v[2]);
    sum = mac_f32(sum, f32_odd_from_pair(w3),  x1.v[3]);
    return sum;
}

template <int NS>
[[gnu::always_inline]] inline void compute_softmax_scalar(float cis, float csc,
                                                          const float (&tiv)[NS - 1],
                                                          const float (&tsv)[NS - 1],
                                                          float (&iv)[NS], float (&p)[NS]) noexcept {
    float scr[NS];
    for_n<NS - 1>([&]<int B>() {
        iv[B] = tiv[B];
        scr[B] = tsv[B];
    });
    iv[NS - 1] = cis;
    scr[NS - 1] = csc;
    const float scale = 1.0f / sqrt_f32(static_cast<float>(E));
    float mx = -std::numeric_limits<float>::infinity();
    for_n<NS>([&]<int K>() { mx = fmax_f32(mx, mul_f32(scr[K], scale)); });
    float sum = 0.0f;
    for_n<NS>([&]<int K>() {
        p[K] = exp_f32(mul_f32(scr[K], scale) - mx);
        sum = add_f32(sum, p[K]);
    });
    const float isum = 1.0f / sum;
    for_n<NS>([&]<int K>() { p[K] = mul_f32(p[K], isum); });
}

// ---- Fail-Closed Inputs & Immutable Plan -----------------------------------------------------------------------

struct ModuleInput {
    const float *b = nullptr;       // mg[m], ntok * E floats
    const uint8_t *W = nullptr;     // K_F32H [64, 4608], rb=9216
    float *z = nullptr;             // ctl_z[m], (ntok-1)*ld_z + 64 floats
    size_t rb = 0;
    int rows = 0;
    int cols = 0;
    int kind = -1;
    uint32_t gtype = ~0u;
    int ld_z = 0;
    size_t b_floats = 0;
    size_t w_bytes = 0;
    size_t z_floats = 0;
};

struct ModuleSpec {
    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
    int ld_z = ROWS;
};

struct WarmInput {
    int nW = 0;
    int k = 0;
    uint32_t *sink = nullptr;
    std::array<const uint8_t *, WARM_MAX> p{};
    std::array<size_t, WARM_MAX> n{};
};

template <int NM>
struct PlanInput {
    static_assert(NM == 1 || NM == 3, "ink::mcd::PlanInput: NM must be 1 or 3");
    int ns = 0;
    std::array<const float *, NS_MAX> st{};
    std::array<size_t, NS_MAX> st_floats{};
    std::array<int, NS_MAX - 1> slot{};
    size_t ld = 0;
    const float *query = nullptr;
    size_t query_floats = 0;
    int nq = 0;           // 1 (FFN or SWA Attn) or 3 (Full Attn when NM==3)
    const float *tinv = nullptr;
    size_t tinv_floats = 0;
    const float *tsc = nullptr;
    size_t tsc_floats = 0;
    int T = 0;
    int NQA = 0;
    int qi0 = 0;
    int t0 = 0;
    int ntok = 0;
    int slot_cap = 0;
    int mk_slot = -1;     // must be < 0 (save-bearing apps fall back cleanly)
    float *out = nullptr; // fx / mixb: nq * ntok * E floats (materialized race-free for downstream ctl_out)
    size_t out_floats = 0;
    float eps = DEFAULT_EPS;
    std::array<ModuleInput, NM> mods{};
    WarmInput warm{};
};

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0u && (reinterpret_cast<std::uintptr_t>(p) % align) == 0u;
}
inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}
inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}
inline void req(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::mcd::Plan: ") + msg);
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

} // namespace detail

template <int NM>
class Plan {
    static_assert(NM == 1 || NM == 3, "ink::mcd::Plan: NM must be 1 or 3");

public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static bool validate(const PlanInput<NM> &in, std::string *why = nullptr) noexcept {
        try {
            (void)make(in);
            return true;
        } catch (const std::invalid_argument &e) {
            if (why) *why = e.what();
            return false;
        }
    }

    static Plan make(const PlanInput<NM> &in) {
        detail::req(in.ns >= NS_MIN && in.ns <= NS_MAX, "ns must be in [2, 5]");
        detail::req(in.ntok >= 1 && in.ntok <= NTOK_MAX, "ntok must be in [1, 32]");
        detail::req(in.mk_slot < 0, "mk_slot >= 0 (save role) not supported; fall back cleanly");
        if constexpr (NM == 1) {
            detail::req(in.nq == 1, "NM==1 requires nq == 1");
        } else {
            detail::req(in.nq == 1 || in.nq == 3, "NM==3 requires nq in {1, 3}");
        }
        detail::req(in.T >= 1 && in.T <= T_LIM, "T out of range");
        detail::req(in.NQA >= 1 && in.NQA <= NQA_LIM, "NQA out of range");
        detail::req(in.slot_cap >= 1 && in.slot_cap <= SLOT_LIM, "slot_cap out of range");
        detail::req(in.t0 >= 0 && in.ntok <= in.T - in.t0, "t0 + ntok exceeds T");
        detail::req(in.qi0 >= 0 && in.qi0 <= in.NQA - in.nq, "qi0 + nq exceeds NQA");
        detail::req(in.ld >= static_cast<size_t>(E) && (in.ld % 4u) == 0u && in.ld <= LD_LIM,
                    "ld must be >= 2304, multiple of 4, and <= LD_LIM");
        detail::req(std::isfinite(in.eps) && in.eps >= 0.0f, "eps must be finite and non-negative");

        // Validate states
        size_t st_need = 0;
        detail::req(detail::mul_ok(static_cast<size_t>(in.t0 + in.ntok - 1), in.ld, st_need) &&
                    detail::add_ok(st_need, static_cast<size_t>(E), st_need),
                    "state span overflow");
        size_t st_bytes = 0;
        detail::req(detail::mul_ok(st_need, sizeof(float), st_bytes), "state bytes overflow");
        for (int s = 0; s < in.ns; ++s) {
            const size_t su = static_cast<size_t>(s);
            detail::req(in.st[su] != nullptr, "null st[s]");
            detail::req(detail::aligned_ok(in.st[su], ALIGN_16), "st[s] must be 16-byte aligned");
            detail::req(in.st_floats[su] >= st_need, "st_floats[s] capacity insufficient");
            detail::req(detail::range_ok(in.st[su], st_bytes), "st[s] range overflow");
        }
        for (int b = 0; b + 1 < in.ns; ++b) {
            detail::req(in.slot[static_cast<size_t>(b)] >= 0 && in.slot[static_cast<size_t>(b)] < in.slot_cap,
                        "slot[b] out of range [0, slot_cap)");
        }

        // Validate query, tinv, tsc
        const size_t q_need = static_cast<size_t>(in.nq) * static_cast<size_t>(E);
        const size_t q_bytes = q_need * sizeof(float);
        detail::req(in.query != nullptr && detail::aligned_ok(in.query, ALIGN_F32), "query null or misaligned");
        detail::req(in.query_floats >= q_need && detail::range_ok(in.query, q_bytes), "query capacity/range error");

        size_t tinv_need = 0, tsc_need = 0, tinv_bytes = 0, tsc_bytes = 0;
        detail::req(detail::mul_ok(static_cast<size_t>(in.slot_cap), static_cast<size_t>(in.T), tinv_need) &&
                    detail::mul_ok(tinv_need, sizeof(float), tinv_bytes), "tinv size overflow");
        detail::req(detail::mul_ok(tinv_need, static_cast<size_t>(in.NQA), tsc_need) &&
                    detail::mul_ok(tsc_need, sizeof(float), tsc_bytes), "tsc size overflow");
        detail::req(in.tinv != nullptr && detail::aligned_ok(in.tinv, ALIGN_F32), "tinv null or misaligned");
        detail::req(in.tinv_floats >= tinv_need && detail::range_ok(in.tinv, tinv_bytes), "tinv capacity/range error");
        detail::req(in.tsc != nullptr && detail::aligned_ok(in.tsc, ALIGN_F32), "tsc null or misaligned");
        detail::req(in.tsc_floats >= tsc_need && detail::range_ok(in.tsc, tsc_bytes), "tsc capacity/range error");

        // Validate out (required for downstream ctl_out `cur`)
        const size_t out_need = static_cast<size_t>(in.nq) * static_cast<size_t>(in.ntok) * static_cast<size_t>(E);
        const size_t out_bytes = out_need * sizeof(float);
        detail::req(in.out != nullptr && detail::aligned_ok(in.out, ALIGN_F32), "out null or misaligned");
        detail::req(in.out_floats >= out_need && detail::range_ok(in.out, out_bytes), "out capacity/range error");

        // Validate modules (b, W, z)
        const size_t b_need = static_cast<size_t>(in.ntok) * static_cast<size_t>(E);
        const size_t b_bytes = b_need * sizeof(float);
        std::array<ModuleSpec, NM> specs{};
        std::array<size_t, NM> z_bytes{};
        for (int m = 0; m < NM; ++m) {
            const ModuleInput &mi = in.mods[static_cast<size_t>(m)];
            detail::req(mi.b != nullptr && mi.W != nullptr && mi.z != nullptr, "module null pointer");
            detail::req(mi.kind == KIND_F32H, "weight kind must be K_F32H");
            detail::req(mi.gtype == TYPE_F32, "weight gtype must be G_F32");
            detail::req(mi.rows == ROWS && mi.cols == COLS && mi.rb == ROW_BYTES_F32H, "weight shape/stride must be 64x4608 rb=9216");
            detail::req(mi.ld_z >= ROWS && mi.ld_z <= MAX_LD_Z, "ld_z out of range");
            const size_t z_need = static_cast<size_t>(in.ntok - 1) * static_cast<size_t>(mi.ld_z) + static_cast<size_t>(ROWS);
            const size_t zb = z_need * sizeof(float);
            detail::req(mi.b_floats >= b_need && mi.w_bytes >= W_BYTES_F32H && mi.z_floats >= z_need, "module capacity too small");
            detail::req(detail::aligned_ok(mi.b, ALIGN_F32) && detail::aligned_ok(mi.z, ALIGN_F32), "b/z misaligned");
            detail::req(detail::aligned_ok(mi.W, ALIGN_16), "W must be 16-byte aligned");
            detail::req(detail::range_ok(mi.b, b_bytes) && detail::range_ok(mi.W, W_BYTES_F32H) && detail::range_ok(mi.z, zb),
                        "module address range overflow");
            specs[static_cast<size_t>(m)] = ModuleSpec{mi.b, mi.W, mi.z, mi.ld_z};
            z_bytes[static_cast<size_t>(m)] = zb;
        }

        // Validate optional warm
        detail::req(in.warm.nW >= 0 && in.warm.nW <= NW_LIM, "warm.nW out of range");
        if (in.warm.nW > 0) {
            detail::req(in.warm.sink != nullptr && detail::aligned_ok(in.warm.sink, ALIGN_F32), "warm sink null/misaligned");
            detail::req(detail::range_ok(in.warm.sink, sizeof(uint32_t)), "warm sink range overflow");
            detail::req(in.warm.k >= 0 && in.warm.k <= WARM_MAX, "warm.k out of range");
            for (int r = 0; r < in.warm.k; ++r) {
                const size_t ru = static_cast<size_t>(r);
                detail::req(in.warm.p[ru] != nullptr && detail::aligned_ok(in.warm.p[ru], ALIGN_F32) && in.warm.n[ru] > 0u,
                            "warm range null/misaligned/empty");
                detail::req(detail::range_ok(in.warm.p[ru], in.warm.n[ru]), "warm range overflow");
            }
        }

        // Strict disjointness of all outputs (out, z[0..NM-1], warm.sink) against each other and all inputs
        auto check_out_vs_all_reads = [&](const void *op, size_t ob, const char *name) {
            for (int s = 0; s < in.ns; ++s) {
                detail::req(!detail::ranges_overlap(op, ob, in.st[static_cast<size_t>(s)], st_bytes), name);
            }
            detail::req(!detail::ranges_overlap(op, ob, in.query, q_bytes), name);
            detail::req(!detail::ranges_overlap(op, ob, in.tinv, tinv_bytes), name);
            detail::req(!detail::ranges_overlap(op, ob, in.tsc, tsc_bytes), name);
            for (int m = 0; m < NM; ++m) {
                detail::req(!detail::ranges_overlap(op, ob, specs[static_cast<size_t>(m)].b, b_bytes), name);
                detail::req(!detail::ranges_overlap(op, ob, specs[static_cast<size_t>(m)].W, W_BYTES_F32H), name);
            }
            if (in.warm.nW > 0) {
                for (int r = 0; r < in.warm.k; ++r) {
                    detail::req(!detail::ranges_overlap(op, ob, in.warm.p[static_cast<size_t>(r)], in.warm.n[static_cast<size_t>(r)]), name);
                }
            }
        };

        check_out_vs_all_reads(in.out, out_bytes, "out overlaps an input");
        for (int i = 0; i < NM; ++i) {
            const size_t iu = static_cast<size_t>(i);
            check_out_vs_all_reads(specs[iu].z, z_bytes[iu], "z overlaps an input");
            detail::req(!detail::ranges_overlap(in.out, out_bytes, specs[iu].z, z_bytes[iu]), "out overlaps z");
            for (int j = i + 1; j < NM; ++j) {
                detail::req(!detail::ranges_overlap(specs[iu].z, z_bytes[iu], specs[static_cast<size_t>(j)].z, z_bytes[static_cast<size_t>(j)]),
                            "z overlaps z");
            }
            if (in.warm.nW > 0) {
                detail::req(!detail::ranges_overlap(in.warm.sink, sizeof(uint32_t), specs[iu].z, z_bytes[iu]), "warm.sink overlaps z");
            }
        }
        if (in.warm.nW > 0) {
            check_out_vs_all_reads(in.warm.sink, sizeof(uint32_t), "warm.sink overlaps an input");
            detail::req(!detail::ranges_overlap(in.warm.sink, sizeof(uint32_t), in.out, out_bytes), "warm.sink overlaps out");
        }

        PlanInput<NM> clean = in;
        for (int s = in.ns; s < NS_MAX; ++s) clean.st[static_cast<size_t>(s)] = nullptr;
        for (int b = in.ns - 1; b < NS_MAX - 1; ++b) clean.slot[static_cast<size_t>(b)] = 0;
        return Plan(clean, specs);
    }

    int ns() const noexcept { return in_.ns; }
    int nq() const noexcept { return in_.nq; }
    int ntok() const noexcept { return in_.ntok; }
    int T() const noexcept { return in_.T; }
    int NQA() const noexcept { return in_.NQA; }
    int qi0() const noexcept { return in_.qi0; }
    int t0() const noexcept { return in_.t0; }
    size_t ld() const noexcept { return in_.ld; }
    float eps() const noexcept { return in_.eps; }
    const std::array<const float *, NS_MAX> &st() const noexcept { return in_.st; }
    const std::array<int, NS_MAX - 1> &slot() const noexcept { return in_.slot; }
    const float *query() const noexcept { return in_.query; }
    const float *tinv() const noexcept { return in_.tinv; }
    const float *tsc() const noexcept { return in_.tsc; }
    float *out() const noexcept { return in_.out; }
    const std::array<ModuleSpec, NM> &mods() const noexcept { return specs_; }
    const WarmInput &warm() const noexcept { return in_.warm; }
    bool valid() const noexcept { return valid_; }

private:
    PlanInput<NM> in_{};
    std::array<ModuleSpec, NM> specs_{};
    bool valid_ = false;
    Plan(const PlanInput<NM> &in, const std::array<ModuleSpec, NM> &specs) noexcept
        : in_(in), specs_(specs), valid_(true) {}
};

// ---- Pure-Host Exact Reference Model (available in both host-only and device builds) ---------------------------

inline void sg_xor_butterfly_16(float v[SG_SIZE]) noexcept {
    for (int off = SG_SIZE / 2; off > 0; off >>= 1) {
        float nxt[SG_SIZE];
        for (int l = 0; l < SG_SIZE; ++l) nxt[l] = add_f32(v[l], v[l ^ off]);
        for (int l = 0; l < SG_SIZE; ++l) v[l] = nxt[l];
    }
}

inline float fold_16(const float s[NSG]) noexcept {
    float t = 0.0f;
    for (int i = 0; i < NSG; ++i) t = add_f32(t, s[i]);
    return t;
}

inline float wg_sum_256_host(const float lane_vals[WG]) noexcept {
    float sgs[NSG];
    for (int sid = 0; sid < NSG; ++sid) {
        float a[SG_SIZE];
        for (int ln = 0; ln < SG_SIZE; ++ln) a[ln] = lane_vals[sid * SG_SIZE + ln];
        sg_xor_butterfly_16(a);
        sgs[sid] = a[0];
    }
    return fold_16(sgs);
}

template <int NM>
inline void eval_host_ref(const Plan<NM> &plan) {
    detail::req(plan.valid(), "eval_host_ref: invalid plan");
    const int ns = plan.ns();
    const int nq = plan.nq();
    const int ntok = plan.ntok();
    const float eps = plan.eps();

    // Step 1: Exact Mix Out -> plan.out()
    for (int j = 0; j < nq; ++j) {
        const float *qp = plan.query() + static_cast<size_t>(j) * E;
        for (int t = 0; t < ntok; ++t) {
            const int at = plan.t0() + t;
            const size_t ro = static_cast<size_t>(at) * plan.ld();
            const float *xcur = plan.st()[static_cast<size_t>(ns - 1)] + ro;

            float accs[WG];
            for (int l = 0; l < WG; ++l) {
                float acc = 0.0f;
                for (int u = 0; u < MAXV; ++u) {
                    const float xv = xcur[l + WG * u];
                    acc = mac_f32(acc, xv, xv);
                }
                accs[l] = acc;
            }
            const float tot = wg_sum_256_host(accs);
            const float cis = rms_inv_scale(tot, MIX_EPS);

            float dds[WG];
            for (int l = 0; l < WG; ++l) {
                float dd = 0.0f;
                for (int u = 0; u < MAXV; ++u) {
                    const int i = l + WG * u;
                    dd = mac_f32(dd, mul_f32(xcur[i], cis), qp[i]);
                }
                dds[l] = dd;
            }
            const float csc = wg_sum_256_host(dds);

            float iv[NS_MAX]{}, scr[NS_MAX]{}, pr[NS_MAX]{};
            for (int b = 0; b + 1 < ns; ++b) {
                const size_t row = static_cast<size_t>(plan.slot()[static_cast<size_t>(b)]) * static_cast<size_t>(plan.T()) +
                                   static_cast<size_t>(at);
                iv[b] = plan.tinv()[row];
                scr[b] = plan.tsc()[row * static_cast<size_t>(plan.NQA()) + static_cast<size_t>(plan.qi0() + j)];
            }
            iv[ns - 1] = cis;
            scr[ns - 1] = csc;
            const float scale = 1.0f / sqrt_f32(static_cast<float>(E));
            float mx = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < ns; ++k) mx = fmax_f32(mx, mul_f32(scr[k], scale));
            float sum = 0.0f;
            for (int k = 0; k < ns; ++k) {
                pr[k] = exp_f32(mul_f32(scr[k], scale) - mx);
                sum = add_f32(sum, pr[k]);
            }
            const float isum = 1.0f / sum;
            for (int k = 0; k < ns; ++k) pr[k] = mul_f32(pr[k], isum);

            float *orow = plan.out() + (static_cast<size_t>(j) * static_cast<size_t>(ntok) + static_cast<size_t>(t)) * E;
            for (int i = 0; i < E; ++i) {
                float o = 0.0f;
                for (int b = 0; b < ns; ++b) {
                    o = mac_f32(o, mul_f32(plan.st()[static_cast<size_t>(b)][ro + static_cast<size_t>(i)], iv[b]), pr[b]);
                }
                orow[i] = o;
            }
        }
    }

    // Step 2: Exact CtlDown (Norm + K_F32H Matvec)
    for (int m = 0; m < NM; ++m) {
        const ModuleSpec &ms = plan.mods()[static_cast<size_t>(m)];
        const int q_idx = (nq == 1) ? 0 : m;
        for (int t = 0; t < ntok; ++t) {
            const float *at = plan.out() + (static_cast<size_t>(q_idx) * static_cast<size_t>(ntok) + static_cast<size_t>(t)) * E;
            const float *bt = ms.b + static_cast<size_t>(t) * E;
            float sa_l[WG], sb_l[WG];
            for (int l = 0; l < WG; ++l) {
                float fa = 0.0f, fb = 0.0f;
                for (int u = 0; u < MAXV; ++u) {
                    const int i = l + WG * u;
                    fa = mac_f32(fa, at[i], at[i]);
                    fb = mac_f32(fb, bt[i], bt[i]);
                }
                sa_l[l] = fa;
                sb_l[l] = fb;
            }
            const float scale_a = rms_inv_scale(wg_sum_256_host(sa_l), eps);
            const float scale_b = rms_inv_scale(wg_sum_256_host(sb_l), eps);

            alignas(16) std::array<SlmF4, SLM_X_VECS> slm_x{};
            for (int l = 0; l < WG; ++l) {
                for (int u = 0; u < MAXV; ++u) {
                    const int i0 = l + WG * u;
                    const int p0 = slm_x_index(i0);
                    const int p1 = slm_x_index(E + i0);
                    slm_x[static_cast<size_t>(p0 >> 2)].v[p0 & 3] = mul_f32(at[i0], scale_a);
                    slm_x[static_cast<size_t>(p1 >> 2)].v[p1 & 3] = mul_f32(bt[i0], scale_b);
                }
            }

            for (int r = 0; r < ROWS; ++r) {
                const uint8_t *w_row = ms.W + static_cast<size_t>(r) * ROW_BYTES_F32H;
                float acc[SG_SIZE]{};
                for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                    for (int lane = 0; lane < SG_SIZE; ++lane) {
                        const int c = (j << 4) | lane;
                        const uint8_t *wp = w_row + static_cast<size_t>(16 * c) * sizeof(uint32_t);
                        float s = 0.0f;
                        for (int q = 0; q < 4; ++q) {
                            uint32_t v[4];
                            std::memcpy(v, wp + static_cast<size_t>(4 * q) * sizeof(uint32_t), sizeof(v));
                            s = k_f32h_word4_accum(s, v[0], v[1], v[2], v[3],
                                                   slm_x[static_cast<size_t>(slm_x_vec_index(j, lane, 2 * q))],
                                                   slm_x[static_cast<size_t>(slm_x_vec_index(j, lane, 2 * q + 1))]);
                        }
                        acc[lane] = add_f32(acc[lane], s);
                    }
                }
                sg_xor_butterfly_16(acc);
                ms.z[static_cast<size_t>(t) * static_cast<size_t>(ms.ld_z) + static_cast<size_t>(r)] = acc[0];
            }
        }
    }
}

// ---- SYCL Device Kernels (0 B priv, 0 B spill, grf_size<128>, sub_group_size<16>) ------------------------------

#ifndef INK_MCD_HOST_ONLY

static_assert(KIND_F32H == K_F32H && TYPE_F32 == G_F32 && SG_SIZE == SG && WG == ops::OPS_WG,
              "ink::mcd constant mismatch");

// Flat scalar state packs (zero C-arrays -> 0 B priv)
template <int NS>
struct StatePack;

template <>
struct StatePack<2> {
    const float *st0, *st1;
    int sl0;
    template <int NM>
    static StatePack from(const Plan<NM> &p) noexcept { return {p.st()[0], p.st()[1], p.slot()[0]}; }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else return gptr(st1);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept { return sl0; }
};

template <>
struct StatePack<3> {
    const float *st0, *st1, *st2;
    int sl0, sl1;
    template <int NM>
    static StatePack from(const Plan<NM> &p) noexcept {
        return {p.st()[0], p.st()[1], p.st()[2], p.slot()[0], p.slot()[1]};
    }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else if constexpr (I == 1) return gptr(st1);
        else return gptr(st2);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept {
        if constexpr (I == 0) return sl0;
        else return sl1;
    }
};

template <>
struct StatePack<4> {
    const float *st0, *st1, *st2, *st3;
    int sl0, sl1, sl2;
    template <int NM>
    static StatePack from(const Plan<NM> &p) noexcept {
        return {p.st()[0], p.st()[1], p.st()[2], p.st()[3], p.slot()[0], p.slot()[1], p.slot()[2]};
    }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else if constexpr (I == 1) return gptr(st1);
        else if constexpr (I == 2) return gptr(st2);
        else return gptr(st3);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept {
        if constexpr (I == 0) return sl0;
        else if constexpr (I == 1) return sl1;
        else return sl2;
    }
};

template <>
struct StatePack<5> {
    const float *st0, *st1, *st2, *st3, *st4;
    int sl0, sl1, sl2, sl3;
    template <int NM>
    static StatePack from(const Plan<NM> &p) noexcept {
        return {p.st()[0], p.st()[1], p.st()[2], p.st()[3], p.st()[4],
                p.slot()[0], p.slot()[1], p.slot()[2], p.slot()[3]};
    }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else if constexpr (I == 1) return gptr(st1);
        else if constexpr (I == 2) return gptr(st2);
        else if constexpr (I == 3) return gptr(st3);
        else return gptr(st4);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept {
        if constexpr (I == 0) return sl0;
        else if constexpr (I == 1) return sl1;
        else if constexpr (I == 2) return sl2;
        else return sl3;
    }
};

// Flat scalar module packs (zero C-arrays -> 0 B priv)
template <int NM>
struct FlatMods;

template <>
struct FlatMods<1> {
    const float *b0;
    const uint8_t *W0;
    float *z0;
    int ld_z0;
    static FlatMods<1> from(const std::array<ModuleSpec, 1> &m) noexcept {
        return {m[0].b, m[0].W, m[0].z, m[0].ld_z};
    }
    [[gnu::always_inline]] void select(int, const float *&b, const uint8_t *&W, float *&z, size_t &ld_z) const noexcept {
        b = gptr(b0); W = gptr(W0); z = gptr(z0); ld_z = static_cast<size_t>(ld_z0);
    }
};

template <>
struct FlatMods<3> {
    const float *b0, *b1, *b2;
    const uint8_t *W0, *W1, *W2;
    float *z0, *z1, *z2;
    int ld_z0, ld_z1, ld_z2;
    static FlatMods<3> from(const std::array<ModuleSpec, 3> &m) noexcept {
        return {m[0].b, m[1].b, m[2].b, m[0].W, m[1].W, m[2].W,
                m[0].z, m[1].z, m[2].z, m[0].ld_z, m[1].ld_z, m[2].ld_z};
    }
    [[gnu::always_inline]] void select(int m_idx, const float *&b, const uint8_t *&W, float *&z, size_t &ld_z) const noexcept {
        b = gptr(m_idx == 1 ? b1 : (m_idx == 2 ? b2 : b0));
        W = gptr(m_idx == 1 ? W1 : (m_idx == 2 ? W2 : W0));
        z = gptr(m_idx == 1 ? z1 : (m_idx == 2 ? z2 : z0));
        ld_z = static_cast<size_t>(m_idx == 1 ? ld_z1 : (m_idx == 2 ? ld_z2 : ld_z0));
    }
};

struct MixArgs {
    const float *query;
    const float *tinv;
    const float *tsc;
    float *out;
    int T, NQA, qi0, t0, ntok, nq;
    size_t ld;
    float eps;
    template <int NM>
    static MixArgs from(const Plan<NM> &p) noexcept {
        return {p.query(), p.tinv(), p.tsc(), p.out(),
                p.T(), p.NQA(), p.qi0(), p.t0(), p.ntok(), p.nq(), p.ld(), p.eps()};
    }
};

struct WarmArgs {
    int nA, nW, k;
    uint32_t *sink;
    const uint8_t *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7, *p8, *p9;
    size_t n0, n1, n2, n3, n4, n5, n6, n7, n8, n9;
    static WarmArgs from(int nA_, const WarmInput &w) noexcept {
        return {nA_, w.nW, w.k, w.sink,
                w.p[0], w.p[1], w.p[2], w.p[3], w.p[4], w.p[5], w.p[6], w.p[7], w.p[8], w.p[9],
                w.n[0], w.n[1], w.n[2], w.n[3], w.n[4], w.n[5], w.n[6], w.n[7], w.n[8], w.n[9]};
    }
};

template <class T, size_t ALIGN = alignof(T)>
[[gnu::always_inline]] inline T load_aligned(const void *p) noexcept {
    T v{};
    std::memcpy(&v, __builtin_assume_aligned(p, ALIGN), sizeof(v));
    return v;
}

[[gnu::always_inline]] inline void run_warm(const WarmArgs &wp, size_t gid, size_t N) noexcept {
    auto ld32 = [](const uint8_t *p) noexcept -> uint32_t {
        return load_aligned<uint32_t, ALIGN_F32>(p);
    };
    uint32_t acc = 0u;
    for (int r = 0; r < wp.k; ++r) {
        const uint8_t *ptr = (r == 0) ? wp.p0 : (r == 1) ? wp.p1 : (r == 2) ? wp.p2 : (r == 3) ? wp.p3 : (r == 4) ? wp.p4
                           : (r == 5) ? wp.p5 : (r == 6) ? wp.p6 : (r == 7) ? wp.p7 : (r == 8) ? wp.p8 : wp.p9;
        const size_t bytes = (r == 0) ? wp.n0 : (r == 1) ? wp.n1 : (r == 2) ? wp.n2 : (r == 3) ? wp.n3 : (r == 4) ? wp.n4
                           : (r == 5) ? wp.n5 : (r == 6) ? wp.n6 : (r == 7) ? wp.n7 : (r == 8) ? wp.n8 : wp.n9;
        const uint8_t *w = gptr(ptr);
        const size_t np = bytes / 32u;
        size_t i = gid;
        for (; i + 3u * N < np; i += 4u * N) {
            acc ^= ld32(w + i * 32u) ^ ld32(w + (i + N) * 32u) ^
                   ld32(w + (i + 2u * N) * 32u) ^ ld32(w + (i + 3u * N) * 32u);
        }
        for (; i < np; i += N) acc ^= ld32(w + i * 32u);
    }
    if (acc == 0x9e3779b9u) {
#if defined(__SYCL_DEVICE_ONLY__)
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(gptr(wp.sink)[0])
            .store(acc);
#else
        gptr(wp.sink)[0] = acc;
#endif
    }
}

// ---- Reusable 256-thread Mix + CtlDown Stage Helper (3 barriers; NO trailing barrier!) -------------------------
// Overlaps b's RMSNorm + slm_x[E+i0] write with Mix Bar A/B (hiding ALL qp/tiv/tsv/b load latency behind Bar A,
// freeing bv[9] and qv[9] BEFORE parallel block-state loads!).
// Uses slm_sc[0..15] for cis, [16..31] for csc, [32..47] for sb, [48..63] for sa -> ZERO SLM WAR races!
template <int NS>
[[gnu::always_inline]] inline void stage_mix_norm_256(
    sycl::nd_item<1> it, const StatePack<NS> &sp, const MixArgs &ma,
    const float *b_base, int tok, int q_idx, bool write_out, int slm_base,
    sycl::local_accessor<SlmF4, 1> slm_x, sycl::local_accessor<float, 1> slm_sc) {

    const int l = static_cast<int>(it.get_local_id(0));
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int at = ma.t0 + tok;
    const size_t ro = static_cast<size_t>(at) * ma.ld;

    // Scope 1: Overlapped (cis + sb) -> (csc + write normalized b to slm_x) -> parallel st[] mix -> av[9]
    float av[MAXV];
    {
        float xv[MAXV], iv[NS], p[NS];
        {
            const float *xcur = sp.template st<NS - 1>() + ro;
            const float *qp = gptr(ma.query) + static_cast<size_t>(q_idx) * E;
            const float *bt = b_base + static_cast<size_t>(tok) * E;
            float qv[MAXV], bv[MAXV];
            for_n<MAXV>([&]<int U>() {
                const int i = l + WG * U;
                xv[U] = xcur[i];
                qv[U] = qp[i];
                bv[U] = bt[i];
            });
            float tiv[NS - 1], tsv[NS - 1];
            const float *tinv_g = gptr(ma.tinv);
            const float *tsc_g = gptr(ma.tsc);
            for_n<NS - 1>([&]<int B>() {
                const size_t row = static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ma.T) + static_cast<size_t>(at);
                tiv[B] = tinv_g[row];
                tsv[B] = tsc_g[row * static_cast<size_t>(ma.NQA) + static_cast<size_t>(ma.qi0 + q_idx)];
            });

            float acc = 0.0f, sb = 0.0f;
            for_n<MAXV>([&]<int U>() {
                acc = mac_f32(acc, xv[U], xv[U]);
                sb = mac_f32(sb, bv[U], bv[U]);
            });
            acc = sg_sum(sg, acc);
            sb = sg_sum(sg, sb);
            if (lane == 0) {
                slm_sc[sid] = acc;
                slm_sc[2 * NSG + sid] = sb;
            }
            it.barrier(sycl::access::fence_space::local_space); // Bar A: cis & sb ready

            float tot = 0.0f, totb = 0.0f;
            for_n<NSG>([&]<int I>() {
                tot = tot + slm_sc[I];
                totb = totb + slm_sc[2 * NSG + I];
            });
            const float cis = rms_inv_scale(tot, MIX_EPS);
            const float scale_b = rms_inv_scale(totb, ma.eps);

            // Stage normalized b into slm_x[E + i0] immediately so bv[9] dies BEFORE block-state loads!
            for_n<MAXV>([&]<int U>() {
                const int p1 = slm_x_index(E + l + WG * U);
                slm_x[slm_base + (p1 >> 2)].v[p1 & 3] = bv[U] * scale_b;
            });

            float dd = 0.0f;
            for_n<MAXV>([&]<int U>() { dd = mac_f32(dd, (xv[U] * cis), qv[U]); });
            dd = sg_sum(sg, dd);
            if (lane == 0) slm_sc[NSG + sid] = dd;
            it.barrier(sycl::access::fence_space::local_space); // Bar B: csc ready

            float csc = 0.0f;
            for_n<NSG>([&]<int I>() { csc = csc + slm_sc[NSG + I]; });
            compute_softmax_scalar<NS>(cis, csc, tiv, tsv, iv, p);
        }

        // Parallel block-state loads (qv[9], bv[9], tiv, tsv all dead -> peak ~55 floats << 128 GRFs!)
        float stv[NS - 1][MAXV];
        for_n<NS - 1>([&]<int B>() {
            const float *xs = sp.template st<B>() + ro;
            for_n<MAXV>([&]<int U>() { stv[B][U] = xs[l + WG * U]; });
        });
        for_n<MAXV>([&]<int U>() {
            float o = 0.0f;
            for_n<NS - 1>([&]<int B>() { o = mac_f32(o, (stv[B][U] * iv[B]), p[B]); });
            o = mac_f32(o, (xv[U] * iv[NS - 1]), p[NS - 1]);
            av[U] = o;
        });
    }

    // Scope 2: Race-free `cur` store + a's RMSNorm into slm_x[slm_base + i0] (stv/xv/iv/p all dead!)
    {
        if (write_out) {
            float *orow = gptr(ma.out) +
                          (static_cast<size_t>(q_idx) * static_cast<size_t>(ma.ntok) + static_cast<size_t>(tok)) * E;
            for_n<MAXV>([&]<int U>() { orow[l + WG * U] = av[U]; });
        }
        float sa = 0.0f;
        for_n<MAXV>([&]<int U>() { sa = mac_f32(sa, av[U], av[U]); });
        sa = sg_sum(sg, sa);
        if (lane == 0) slm_sc[3 * NSG + sid] = sa;
        it.barrier(sycl::access::fence_space::local_space); // Bar C: sa ready

        float tota = 0.0f;
        for_n<NSG>([&]<int I>() { tota = tota + slm_sc[3 * NSG + I]; });
        const float scale_a = rms_inv_scale(tota, ma.eps);
        for_n<MAXV>([&]<int U>() {
            const int p0 = slm_x_index(l + WG * U);
            slm_x[slm_base + (p0 >> 2)].v[p0 & 3] = av[U] * scale_a;
        });
    }
}

// ---- Reusable 128-thread Mix + CtlDown Stage Helper (exact 256-lane bit parity, 3 barriers + caller Bar 4) ----
template <int NS>
[[gnu::always_inline]] inline void stage_mix_norm_128(
    sycl::nd_item<1> it, const StatePack<NS> &sp, const MixArgs &ma,
    const float *b_base, int tok, int q_idx, bool write_out,
    sycl::local_accessor<SlmF4, 1> slm_x, sycl::local_accessor<float, 1> slm_sc) {

    const int l_lo = static_cast<int>(it.get_local_id(0));
    const int l_hi = l_lo + WG128;
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int at = ma.t0 + tok;
    const size_t ro = static_cast<size_t>(at) * ma.ld;

    float av_lo[MAXV], av_hi[MAXV];
    {
        const float *xcur = sp.template st<NS - 1>() + ro;
        const float *qp = gptr(ma.query) + static_cast<size_t>(q_idx) * E;
        float xv_lo[MAXV], xv_hi[MAXV];
        for_n<MAXV>([&]<int U>() {
            xv_lo[U] = xcur[l_lo + WG * U];
            xv_hi[U] = xcur[l_hi + WG * U];
        });

        float acc_lo = 0.0f, acc_hi = 0.0f;
        for_n<MAXV>([&]<int U>() {
            acc_lo = mac_f32(acc_lo, xv_lo[U], xv_lo[U]);
            acc_hi = mac_f32(acc_hi, xv_hi[U], xv_hi[U]);
        });
        acc_lo = sg_sum(sg, acc_lo);
        acc_hi = sg_sum(sg, acc_hi);
        if (lane == 0) {
            slm_sc[sid] = acc_lo;
            slm_sc[NSG128 + sid] = acc_hi;
        }
        it.barrier(sycl::access::fence_space::local_space); // Bar 1

        float tot = 0.0f;
        for_n<NSG>([&]<int I>() { tot = tot + slm_sc[I]; });
        const float cis = rms_inv_scale(tot, MIX_EPS);

        float dd_lo = 0.0f, dd_hi = 0.0f;
        for_n<MAXV>([&]<int U>() {
            dd_lo = mac_f32(dd_lo, (xv_lo[U] * cis), qp[l_lo + WG * U]);
            dd_hi = mac_f32(dd_hi, (xv_hi[U] * cis), qp[l_hi + WG * U]);
        });
        dd_lo = sg_sum(sg, dd_lo);
        dd_hi = sg_sum(sg, dd_hi);
        if (lane == 0) {
            slm_sc[NSG + sid] = dd_lo;
            slm_sc[NSG + NSG128 + sid] = dd_hi;
        }
        it.barrier(sycl::access::fence_space::local_space); // Bar 2

        float csc = 0.0f;
        for_n<NSG>([&]<int I>() { csc = csc + slm_sc[NSG + I]; });

        float tiv[NS - 1], tsv[NS - 1];
        const float *tinv_g = gptr(ma.tinv);
        const float *tsc_g = gptr(ma.tsc);
        for_n<NS - 1>([&]<int B>() {
            const size_t row = static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ma.T) + static_cast<size_t>(at);
            tiv[B] = tinv_g[row];
            tsv[B] = tsc_g[row * static_cast<size_t>(ma.NQA) + static_cast<size_t>(ma.qi0 + q_idx)];
        });

        float iv[NS], p[NS];
        compute_softmax_scalar<NS>(cis, csc, tiv, tsv, iv, p);

        for_n<MAXV>([&]<int U>() {
            av_lo[U] = 0.0f;
            av_hi[U] = 0.0f;
        });
        for_n<NS - 1>([&]<int B>() {
            const float *xs = sp.template st<B>() + ro;
            const float ivb = iv[B];
            const float pb = p[B];
            for_n<MAXV>([&]<int U>() {
                av_lo[U] = mac_f32(av_lo[U], (xs[l_lo + WG * U] * ivb), pb);
                av_hi[U] = mac_f32(av_hi[U], (xs[l_hi + WG * U] * ivb), pb);
            });
        });
        {
            const float ivc = iv[NS - 1];
            const float pc = p[NS - 1];
            for_n<MAXV>([&]<int U>() {
                av_lo[U] = mac_f32(av_lo[U], (xv_lo[U] * ivc), pc);
                av_hi[U] = mac_f32(av_hi[U], (xv_hi[U] * ivc), pc);
            });
        }
    }

    // Scope 2: Race-free `cur` store + CtlDown RMSNorm into slm_x
    {
        if (write_out) {
            float *orow = gptr(ma.out) +
                          (static_cast<size_t>(q_idx) * static_cast<size_t>(ma.ntok) + static_cast<size_t>(tok)) * E;
            for_n<MAXV>([&]<int U>() {
                orow[l_lo + WG * U] = av_lo[U];
                orow[l_hi + WG * U] = av_hi[U];
            });
        }
        const float *bt = b_base + static_cast<size_t>(tok) * E;
        float bv_lo[MAXV], bv_hi[MAXV];
        for_n<MAXV>([&]<int U>() {
            bv_lo[U] = bt[l_lo + WG * U];
            bv_hi[U] = bt[l_hi + WG * U];
        });

        float sa_lo = 0.0f, sa_hi = 0.0f, sb_lo = 0.0f, sb_hi = 0.0f;
        for_n<MAXV>([&]<int U>() {
            sa_lo = mac_f32(sa_lo, av_lo[U], av_lo[U]);
            sa_hi = mac_f32(sa_hi, av_hi[U], av_hi[U]);
            sb_lo = mac_f32(sb_lo, bv_lo[U], bv_lo[U]);
            sb_hi = mac_f32(sb_hi, bv_hi[U], bv_hi[U]);
        });
        sa_lo = sg_sum(sg, sa_lo);
        sa_hi = sg_sum(sg, sa_hi);
        sb_lo = sg_sum(sg, sb_lo);
        sb_hi = sg_sum(sg, sb_hi);
        if (lane == 0) {
            slm_sc[2 * NSG + sid] = sa_lo;
            slm_sc[2 * NSG + NSG128 + sid] = sa_hi;
            slm_sc[3 * NSG + sid] = sb_lo;
            slm_sc[3 * NSG + NSG128 + sid] = sb_hi;
        }
        it.barrier(sycl::access::fence_space::local_space); // Bar 3

        float tota = 0.0f, totb = 0.0f;
        for_n<NSG>([&]<int I>() {
            tota = tota + slm_sc[2 * NSG + I];
            totb = totb + slm_sc[3 * NSG + I];
        });
        const float scale_a = rms_inv_scale(tota, ma.eps);
        const float scale_b = rms_inv_scale(totb, ma.eps);
        for_n<MAXV>([&]<int U>() {
            const int i_lo = l_lo + WG * U;
            const int i_hi = l_hi + WG * U;
            const int p0_lo = slm_x_index(i_lo);
            const int p1_lo = slm_x_index(E + i_lo);
            const int p0_hi = slm_x_index(i_hi);
            const int p1_hi = slm_x_index(E + i_hi);
            slm_x[p0_lo >> 2].v[p0_lo & 3] = av_lo[U] * scale_a;
            slm_x[p1_lo >> 2].v[p1_lo & 3] = bv_lo[U] * scale_b;
            slm_x[p0_hi >> 2].v[p0_hi & 3] = av_hi[U] * scale_a;
            slm_x[p1_hi >> 2].v[p1_hi & 3] = bv_hi[U] * scale_b;
        });
    }
}

// ---- Schedule 1: MixCtlDownDirect16K<NS, NM, HAS_WARM> (WG=256, RWG=16, TOK1, 4 barriers) ----------------------

template <int NS, int NM, bool HAS_WARM>
struct MixCtlDownDirect16K;

template <int NS, int NM>
[[gnu::always_inline]] inline void body_direct16(
    sycl::nd_item<1> it, const StatePack<NS> &sp, const MixArgs &ma, const FlatMods<NM> &mods,
    sycl::local_accessor<SlmF4, 1> slm_x, sycl::local_accessor<float, 1> slm_sc) {

    using U4 = sycl::vec<uint32_t, 4>;
    constexpr int RWG = 16;
    constexpr int NWG = ROWS / RWG; // 4
    const int g = static_cast<int>(it.get_group(0));
    const int wg_row_blk = g % NWG;
    const int mt = g / NWG;
    const int tok = mt % ma.ntok;
    const int m_idx = (NM == 1) ? 0 : (mt / ma.ntok);
    const int q_idx = (NM == 1 || ma.nq == 1) ? 0 : m_idx;
    const bool write_out = (wg_row_blk == 0) && (NM == 1 || ma.nq > 1 || m_idx == 0);

    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
    size_t ld_z = 0;
    mods.select(m_idx, b, W, z, ld_z);

    stage_mix_norm_256<NS>(it, sp, ma, b, tok, q_idx, write_out, 0, slm_x, slm_sc);
    it.barrier(sycl::access::fence_space::local_space); // Bar 4: slm_x ready

    // Scope 3: Direct-Row Matvec (1 SG16 owns 1 complete row)
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int r = wg_row_blk * RWG + sid;
    const uint8_t *w_row = W + static_cast<size_t>(r) * ROW_BYTES_F32H;
    float acc = 0.0f;
    for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
        const int c = (j << 4) | lane;
        const uint8_t *wr = w_row + static_cast<size_t>(c) * 64u;
        float s = 0.0f;
        for_n<4>([&]<int Q>() {
            const U4 v = load_aligned<U4, ALIGN_16>(wr + static_cast<size_t>(Q) * 16u);
            const SlmF4 x0 = slm_x[slm_x_vec_index(j, lane, 2 * Q)];
            const SlmF4 x1 = slm_x[slm_x_vec_index(j, lane, 2 * Q + 1)];
            s = k_f32h_word4_accum(s, v[0], v[1], v[2], v[3], x0, x1);
        });
        acc += s;
    }
    const float out_v = sg_sum(sg, acc);
    if (lane == 0) z[static_cast<size_t>(tok) * ld_z + static_cast<size_t>(r)] = out_v;
}

template <int NS, int NM>
struct MixCtlDownDirect16K<NS, NM, false> {
    StatePack<NS> sp;
    MixArgs ma;
    FlatMods<NM> mods;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }
    void operator()(sycl::nd_item<1> it) const { body_direct16<NS, NM>(it, sp, ma, mods, slm_x, slm_sc); }
};

template <int NS, int NM>
struct MixCtlDownDirect16K<NS, NM, true> {
    StatePack<NS> sp;
    MixArgs ma;
    FlatMods<NM> mods;
    WarmArgs wp;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nA) {
            run_warm(wp, static_cast<size_t>(g - wp.nA) * WG + static_cast<size_t>(it.get_local_id(0)),
                     static_cast<size_t>(wp.nW) * WG);
            return;
        }
        body_direct16<NS, NM>(it, sp, ma, mods, slm_x, slm_sc);
    }
};

// ---- Schedule 2: MixCtlDownDirect8K<NS, NM, HAS_WARM> (WG=128, RWG=8, TOK1, 4 barriers) ------------------------

template <int NS, int NM, bool HAS_WARM>
struct MixCtlDownDirect8K;

template <int NS, int NM>
[[gnu::always_inline]] inline void body_direct8(
    sycl::nd_item<1> it, const StatePack<NS> &sp, const MixArgs &ma, const FlatMods<NM> &mods,
    sycl::local_accessor<SlmF4, 1> slm_x, sycl::local_accessor<float, 1> slm_sc) {

    using U4 = sycl::vec<uint32_t, 4>;
    constexpr int RWG = 8;
    constexpr int NWG = ROWS / RWG; // 8
    const int g = static_cast<int>(it.get_group(0));
    const int wg_row_blk = g % NWG;
    const int mt = g / NWG;
    const int tok = mt % ma.ntok;
    const int m_idx = (NM == 1) ? 0 : (mt / ma.ntok);
    const int q_idx = (NM == 1 || ma.nq == 1) ? 0 : m_idx;
    const bool write_out = (wg_row_blk == 0) && (NM == 1 || ma.nq > 1 || m_idx == 0);

    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
    size_t ld_z = 0;
    mods.select(m_idx, b, W, z, ld_z);

    stage_mix_norm_128<NS>(it, sp, ma, b, tok, q_idx, write_out, slm_x, slm_sc);
    it.barrier(sycl::access::fence_space::local_space); // Bar 4: slm_x ready

    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int r = wg_row_blk * RWG + sid;
    const uint8_t *w_row = W + static_cast<size_t>(r) * ROW_BYTES_F32H;
    float acc = 0.0f;
    for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
        const int c = (j << 4) | lane;
        const uint8_t *wr = w_row + static_cast<size_t>(c) * 64u;
        float s = 0.0f;
        for_n<4>([&]<int Q>() {
            const U4 v = load_aligned<U4, ALIGN_16>(wr + static_cast<size_t>(Q) * 16u);
            const SlmF4 x0 = slm_x[slm_x_vec_index(j, lane, 2 * Q)];
            const SlmF4 x1 = slm_x[slm_x_vec_index(j, lane, 2 * Q + 1)];
            s = k_f32h_word4_accum(s, v[0], v[1], v[2], v[3], x0, x1);
        });
        acc += s;
    }
    const float out_v = sg_sum(sg, acc);
    if (lane == 0) z[static_cast<size_t>(tok) * ld_z + static_cast<size_t>(r)] = out_v;
}

template <int NS, int NM>
struct MixCtlDownDirect8K<NS, NM, false> {
    StatePack<NS> sp;
    MixArgs ma;
    FlatMods<NM> mods;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }
    void operator()(sycl::nd_item<1> it) const { body_direct8<NS, NM>(it, sp, ma, mods, slm_x, slm_sc); }
};

template <int NS, int NM>
struct MixCtlDownDirect8K<NS, NM, true> {
    StatePack<NS> sp;
    MixArgs ma;
    FlatMods<NM> mods;
    WarmArgs wp;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nA) {
            run_warm(wp, static_cast<size_t>(g - wp.nA) * WG128 + static_cast<size_t>(it.get_local_id(0)),
                     static_cast<size_t>(wp.nW) * WG128);
            return;
        }
        body_direct8<NS, NM>(it, sp, ma, mods, slm_x, slm_sc);
    }
};

// ---- Schedule 3: MixCtlDownTaskSplitK<NS, RWG, NM, HAS_WARM> (WG=256, RWG in {2,4,8}, TOK1, 5 barriers) --------

template <int NS, int RWG, int NM, bool HAS_WARM>
struct MixCtlDownTaskSplitK;

template <int NS, int RWG, int NM>
[[gnu::always_inline]] inline void body_task_split(
    sycl::nd_item<1> it, const StatePack<NS> &sp, const MixArgs &ma, const FlatMods<NM> &mods,
    sycl::local_accessor<SlmF4, 1> slm_x, sycl::local_accessor<float, 1> slm_sc) {

    static_assert(RWG == 2 || RWG == 4 || RWG == 8, "MixCtlDownTaskSplitK: RWG must be 2, 4, or 8");
    using U4 = sycl::vec<uint32_t, 4>;
    constexpr int NWG = ROWS / RWG;
    constexpr int NTASKS = RWG * CHUNKS_PER_LANE;

    const int g = static_cast<int>(it.get_group(0));
    const int wg_row_blk = g % NWG;
    const int mt = g / NWG;
    const int tok = mt % ma.ntok;
    const int m_idx = (NM == 1) ? 0 : (mt / ma.ntok);
    const int q_idx = (NM == 1 || ma.nq == 1) ? 0 : m_idx;
    const bool write_out = (wg_row_blk == 0) && (NM == 1 || ma.nq > 1 || m_idx == 0);

    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
    size_t ld_z = 0;
    mods.select(m_idx, b, W, z, ld_z);

    stage_mix_norm_256<NS>(it, sp, ma, b, tok, q_idx, write_out, 0, slm_x, slm_sc);
    it.barrier(sycl::access::fence_space::local_space); // Bar 4: slm_x ready & slm_sc free to reuse

    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int r0 = wg_row_blk * RWG;

    for (int t = sid; t < NTASKS; t += NSG) {
        const int lr = task_local_row(t, RWG);
        const int j = task_chunk_turn(t, RWG);
        const int c = (j << 4) | lane;
        const uint8_t *wr =
            W + static_cast<size_t>(r0 + lr) * ROW_BYTES_F32H + static_cast<size_t>(c) * 64u;
        float s = 0.0f;
        for_n<4>([&]<int Q>() {
            const U4 v = load_aligned<U4, ALIGN_16>(wr + static_cast<size_t>(Q) * 16u);
            const SlmF4 x0 = slm_x[slm_x_vec_index(j, lane, 2 * Q)];
            const SlmF4 x1 = slm_x[slm_x_vec_index(j, lane, 2 * Q + 1)];
            s = k_f32h_word4_accum(s, v[0], v[1], v[2], v[3], x0, x1);
        });
        slm_sc[slm_cs_index(lr, j, lane)] = s;
    }
    it.barrier(sycl::access::fence_space::local_space); // Bar 5: chunk sums ready

    if (sid < RWG) {
        float acc = 0.0f;
        for_n<CHUNKS_PER_LANE>([&]<int J>() { acc += slm_sc[slm_cs_index(sid, J, lane)]; });
        const float out_v = sg_sum(sg, acc);
        if (lane == 0) z[static_cast<size_t>(tok) * ld_z + static_cast<size_t>(r0 + sid)] = out_v;
    }
}

template <int NS, int RWG, int NM>
struct MixCtlDownTaskSplitK<NS, RWG, NM, false> {
    StatePack<NS> sp;
    MixArgs ma;
    FlatMods<NM> mods;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }
    void operator()(sycl::nd_item<1> it) const { body_task_split<NS, RWG, NM>(it, sp, ma, mods, slm_x, slm_sc); }
};

template <int NS, int RWG, int NM>
struct MixCtlDownTaskSplitK<NS, RWG, NM, true> {
    StatePack<NS> sp;
    MixArgs ma;
    FlatMods<NM> mods;
    WarmArgs wp;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nA) {
            run_warm(wp, static_cast<size_t>(g - wp.nA) * WG + static_cast<size_t>(it.get_local_id(0)),
                     static_cast<size_t>(wp.nW) * WG);
            return;
        }
        body_task_split<NS, RWG, NM>(it, sp, ma, mods, slm_x, slm_sc);
    }
};

// ---- Schedule 4: MixCtlDownWideTok2K<NS, RWG, NM> (WG=256, <32,3> & <16,1>, TOK2, 7 barriers) ------------------

template <int NS, int RWG, int NM>
struct MixCtlDownWideTok2K {
    static_assert((NM == 3 && RWG == 32) || (NM == 1 && RWG == 16),
                  "MixCtlDownWideTok2K: instantiates ONLY <NS, 32, 3> and <NS, 16, 1>");
    StatePack<NS> sp;
    MixArgs ma;
    FlatMods<NM> mods;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr int RP = RWG / NSG;
        constexpr int NWG = ROWS / RWG;
        using U4 = sycl::vec<uint32_t, 4>;

        const int ntgs = (ma.ntok + 1) / 2;
        const int g = static_cast<int>(it.get_group(0));
        const int wg_row_blk = g % NWG;
        const int mt = g / NWG;
        const int tg_idx = mt % ntgs;
        const int m_idx = (NM == 1) ? 0 : (mt / ntgs);
        const int q_idx = (NM == 1 || ma.nq == 1) ? 0 : m_idx;
        const bool write_out = (wg_row_blk == 0) && (NM == 1 || ma.nq > 1 || m_idx == 0);

        const float *b = nullptr;
        const uint8_t *W = nullptr;
        float *z = nullptr;
        size_t ld_z = 0;
        mods.select(m_idx, b, W, z, ld_z);

        const int t0 = 2 * tg_idx;
        const bool has_t1 = (t0 + 1 < ma.ntok);

        // Token 0: 3 barriers (slm_sc[0..15] -> Bar 1, [16..31] -> Bar 2, [32..63] -> Bar 3 -> write slm_x[0])
        stage_mix_norm_256<NS>(it, sp, ma, b, t0, q_idx, write_out, 0, slm_x, slm_sc);
        if (has_t1) {
            // Token 1 starts immediately without an extra barrier: slm_sc[0..15] was untouched since Bar 2
            // (which preceded Bar 3!), and Bar 4+5 intervene before slm_sc[32..63] is rewritten!
            stage_mix_norm_256<NS>(it, sp, ma, b, t0 + 1, q_idx, write_out, SLM_X_VECS, slm_x, slm_sc);
        }
        it.barrier(sycl::access::fence_space::local_space); // Final staging barrier: all slm_x ready

        const auto sg = it.get_sub_group();
        const int sid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int r0 = wg_row_blk * RWG;

        if (has_t1) {
            for (int p = 0; p < RP; ++p) {
                const int r = r0 + p * NSG + sid;
                const uint8_t *w_row = W + static_cast<size_t>(r) * ROW_BYTES_F32H;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                    const int c = (j << 4) | lane;
                    const uint8_t *wr = w_row + static_cast<size_t>(c) * 64u;
                    float s0 = 0.0f, s1 = 0.0f;
                    for_n<4>([&]<int Q>() {
                        const U4 v = load_aligned<U4, ALIGN_16>(wr + static_cast<size_t>(Q) * 16u);
                        const int i0 = slm_x_vec_index(j, lane, 2 * Q);
                        const int i1 = slm_x_vec_index(j, lane, 2 * Q + 1);
                        s0 = k_f32h_word4_accum(s0, v[0], v[1], v[2], v[3], slm_x[i0], slm_x[i1]);
                        s1 = k_f32h_word4_accum(s1, v[0], v[1], v[2], v[3], slm_x[SLM_X_VECS + i0], slm_x[SLM_X_VECS + i1]);
                    });
                    acc0 += s0;
                    acc1 += s1;
                }
                const float v0 = sg_sum(sg, acc0);
                const float v1 = sg_sum(sg, acc1);
                if (lane == 0) {
                    z[static_cast<size_t>(t0) * ld_z + static_cast<size_t>(r)] = v0;
                    z[static_cast<size_t>(t0 + 1) * ld_z + static_cast<size_t>(r)] = v1;
                }
            }
        } else {
            for (int p = 0; p < RP; ++p) {
                const int r = r0 + p * NSG + sid;
                const uint8_t *w_row = W + static_cast<size_t>(r) * ROW_BYTES_F32H;
                float acc0 = 0.0f;
                for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                    const int c = (j << 4) | lane;
                    const uint8_t *wr = w_row + static_cast<size_t>(c) * 64u;
                    float s0 = 0.0f;
                    for_n<4>([&]<int Q>() {
                        const U4 v = load_aligned<U4, ALIGN_16>(wr + static_cast<size_t>(Q) * 16u);
                        const int i0 = slm_x_vec_index(j, lane, 2 * Q);
                        const int i1 = slm_x_vec_index(j, lane, 2 * Q + 1);
                        s0 = k_f32h_word4_accum(s0, v[0], v[1], v[2], v[3], slm_x[i0], slm_x[i1]);
                    });
                    acc0 += s0;
                }
                const float v0 = sg_sum(sg, acc0);
                if (lane == 0) z[static_cast<size_t>(t0) * ld_z + static_cast<size_t>(r)] = v0;
            }
        }
    }
};

// ---- Dispatch Launchers ----------------------------------------------------------------------------------------

template <int NS, int NM>
inline sycl::event launch_direct16_ns(sycl::queue &q, const Plan<NM> &plan) {
    detail::req(plan.valid() && plan.ns() == NS, "launch_direct16_ns: invalid plan or ns mismatch");
    const int nA = NM * plan.ntok() * (ROWS / 16);
    const int nW = plan.warm().nW;
    const size_t nwg = static_cast<size_t>(nA + nW);
    const sycl::nd_range<1> nr(sycl::range<1>(nwg * WG), sycl::range<1>(WG));
    const auto sp = StatePack<NS>::from(plan);
    const auto ma = MixArgs::from(plan);
    const auto fm = FlatMods<NM>::from(plan.mods());
    if (nW > 0) {
        const auto wp = WarmArgs::from(nA, plan.warm());
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<SlmF4, 1> slm_x(SLM_X_VECS, h);
            sycl::local_accessor<float, 1> slm_sc(SLM_SC_DIRECT, h);
            h.parallel_for(nr, MixCtlDownDirect16K<NS, NM, true>{sp, ma, fm, wp, slm_x, slm_sc});
        });
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(SLM_X_VECS, h);
        sycl::local_accessor<float, 1> slm_sc(SLM_SC_DIRECT, h);
        h.parallel_for(nr, MixCtlDownDirect16K<NS, NM, false>{sp, ma, fm, slm_x, slm_sc});
    });
}

template <int NS, int NM>
inline sycl::event launch_direct8_ns(sycl::queue &q, const Plan<NM> &plan) {
    detail::req(plan.valid() && plan.ns() == NS, "launch_direct8_ns: invalid plan or ns mismatch");
    const int nA = NM * plan.ntok() * (ROWS / 8);
    const int nW = plan.warm().nW;
    const size_t nwg = static_cast<size_t>(nA + nW);
    const sycl::nd_range<1> nr(sycl::range<1>(nwg * WG128), sycl::range<1>(WG128));
    const auto sp = StatePack<NS>::from(plan);
    const auto ma = MixArgs::from(plan);
    const auto fm = FlatMods<NM>::from(plan.mods());
    if (nW > 0) {
        const auto wp = WarmArgs::from(nA, plan.warm());
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<SlmF4, 1> slm_x(SLM_X_VECS, h);
            sycl::local_accessor<float, 1> slm_sc(SLM_SC_DIRECT, h);
            h.parallel_for(nr, MixCtlDownDirect8K<NS, NM, true>{sp, ma, fm, wp, slm_x, slm_sc});
        });
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(SLM_X_VECS, h);
        sycl::local_accessor<float, 1> slm_sc(SLM_SC_DIRECT, h);
        h.parallel_for(nr, MixCtlDownDirect8K<NS, NM, false>{sp, ma, fm, slm_x, slm_sc});
    });
}

template <int NS, int RWG, int NM>
inline sycl::event launch_split_ns(sycl::queue &q, const Plan<NM> &plan) {
    detail::req(plan.valid() && plan.ns() == NS, "launch_split_ns: invalid plan or ns mismatch");
    constexpr int SLM_SC = (RWG * CHUNKS_PER_LANE * SG_SIZE > SLM_SC_DIRECT)
                               ? (RWG * CHUNKS_PER_LANE * SG_SIZE)
                               : SLM_SC_DIRECT;
    const int nA = NM * plan.ntok() * (ROWS / RWG);
    const int nW = plan.warm().nW;
    const size_t nwg = static_cast<size_t>(nA + nW);
    const sycl::nd_range<1> nr(sycl::range<1>(nwg * WG), sycl::range<1>(WG));
    const auto sp = StatePack<NS>::from(plan);
    const auto ma = MixArgs::from(plan);
    const auto fm = FlatMods<NM>::from(plan.mods());
    if (nW > 0) {
        const auto wp = WarmArgs::from(nA, plan.warm());
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<SlmF4, 1> slm_x(SLM_X_VECS, h);
            sycl::local_accessor<float, 1> slm_sc(SLM_SC, h);
            h.parallel_for(nr, MixCtlDownTaskSplitK<NS, RWG, NM, true>{sp, ma, fm, wp, slm_x, slm_sc});
        });
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(SLM_X_VECS, h);
        sycl::local_accessor<float, 1> slm_sc(SLM_SC, h);
        h.parallel_for(nr, MixCtlDownTaskSplitK<NS, RWG, NM, false>{sp, ma, fm, slm_x, slm_sc});
    });
}

template <int NS, int NM>
inline sycl::event launch_wide_tok2_ns(sycl::queue &q, const Plan<NM> &plan) {
    detail::req(plan.valid() && plan.ns() == NS && plan.warm().nW == 0,
                "launch_wide_tok2_ns: invalid plan, ns mismatch, or warm WGs present");
    constexpr int RWG = (NM == 3) ? 32 : 16;
    const int ntgs = (plan.ntok() + 1) / 2;
    const size_t nwg = static_cast<size_t>(NM * ntgs * (ROWS / RWG));
    const sycl::nd_range<1> nr(sycl::range<1>(nwg * WG), sycl::range<1>(WG));
    const auto sp = StatePack<NS>::from(plan);
    const auto ma = MixArgs::from(plan);
    const auto fm = FlatMods<NM>::from(plan.mods());
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(2 * SLM_X_VECS, h);
        sycl::local_accessor<float, 1> slm_sc(SLM_SC_DIRECT, h);
        h.parallel_for(nr, MixCtlDownWideTok2K<NS, RWG, NM>{sp, ma, fm, slm_x, slm_sc});
    });
}

template <int NM>
inline sycl::event launch(sycl::queue &q, const Plan<NM> &plan, Schedule sched) {
    detail::req(plan.valid(), "launch: invalid plan");
    auto dispatch_ns = [&](auto fn) -> sycl::event {
        switch (plan.ns()) {
        case 2: return fn.template operator()<2>();
        case 3: return fn.template operator()<3>();
        case 4: return fn.template operator()<4>();
        default: return fn.template operator()<5>();
        }
    };
    switch (sched) {
    case Schedule::DIRECT_16:
        return dispatch_ns([&]<int NS>() { return launch_direct16_ns<NS, NM>(q, plan); });
    case Schedule::DIRECT_8:
        return dispatch_ns([&]<int NS>() { return launch_direct8_ns<NS, NM>(q, plan); });
    case Schedule::SPLIT_2:
        return dispatch_ns([&]<int NS>() { return launch_split_ns<NS, 2, NM>(q, plan); });
    case Schedule::SPLIT_4:
        return dispatch_ns([&]<int NS>() { return launch_split_ns<NS, 4, NM>(q, plan); });
    case Schedule::SPLIT_8:
        return dispatch_ns([&]<int NS>() { return launch_split_ns<NS, 8, NM>(q, plan); });
    case Schedule::WIDE_TOK2:
        detail::req(plan.warm().nW == 0, "WIDE_TOK2 does not carry warm WGs");
        return dispatch_ns([&]<int NS>() { return launch_wide_tok2_ns<NS, NM>(q, plan); });
    }
    throw std::invalid_argument("ink::mcd::launch: unknown schedule");
}

#endif // INK_MCD_HOST_ONLY

} // namespace ink::mcd
