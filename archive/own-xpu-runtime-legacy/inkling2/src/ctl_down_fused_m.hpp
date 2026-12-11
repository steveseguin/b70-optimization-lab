#pragma once
// ctl_down_fused_m.hpp: Multi-row (M = 2..8) fused loop-control RMS norm + certified K_F32H down projection
// for DSpark (src/ctl_down_fused_m.hpp).
//
// Replaces (for n = M in [2, 8]):
//   - 1-module MLP control (nm = 1): fz::rms_norm_multi(2 jobs, E=2304, nrows=M, eps=1e-6f)
//                                  + gemv_multi_m(1 x 64 x 4608, M, false, 2)
//   - 3-module Attn control (nm = 3): fz::rms_norm_multi(6 jobs, E=2304, nrows=M, eps=1e-6f)
//                                   + gemv_multi_m(3 x 64 x 4608, M, false, 2)
//
// Two candidate arms (ALL grf_size<128>, targeting 0 spills to be confirmed via emitted ISA, 0 extra VRAM):
//   - Arm::TOK1 (1 token per WG):
//       grid = (NM, M, (64 / RWG) * 256), RWG in {2, 4, 8}
//       SLM  = 18,432 + 576 * RWG B (19.1 / 20.25 / 22.5 KiB)
//   - Arm::TOK2 (2 tokens per WG sharing every 16-byte K_F32H U4 weight load):
//       grid = (NM, (M + 1) / 2, (64 / RWG) * 256), RWG in {2, 4, 8}
//       SLM  = 36,864 + 1,152 * RWG B (38.25 / 40.5 / 45.0 KiB)
//       Normalizes token t0 into slm_x[0..1151], barrier, then (if t0 + 1 < M) normalizes token t1 sequentially
//       into slm_x[1152..2303] (reusing av[9]/bv[9] and slm_sc[0..31]), barrier; Phase 2 loads every 16B U4
//       weight word ONCE and accumulates sum0 (and sum1 when has_t1); Phase 3 reduces t0 on SGs [0, RWG) and
//       (when has_t1) t1 in parallel on SGs [RWG, 2 * RWG).
//
// Bit-exactness contract (BOTH FMA and -DINK_NO_FMA builds, 0 differing uint32_t words including +-0, subnormals,
// cancellation, +-Inf, and NaN payloads):
//   - Token t in [0, M) reads a[t] = a + t * E, b[t] = b + t * E (stride E = 2304) and writes z[t * ld_z + r]
//     (r = 0..63, explicit ld_z >= 64).
//   - Phase 1 matches fz::rms_norm_multi (src/fused.hpp:1971) op-for-op: l + 256*u (u = 0..8), ink::mac, SG16 XOR
//     butterfly (8, 4, 2, 1), ascending 16-SG fold from +0.0f, scale = 1.0f / sqrt(tot / 2304.0f + eps), FP32-rounded
//     staged values in 16-byte-aligned SlmF4 SLM via bank-conflict-free bijection slm_x_index.
//   - Phase 2/3 match gemvM_rows<pl::F32H, 1, M, false> (src/multi.hpp:74) op-for-op: c = (j << 4) | lane, 32 ordered
//     ink::mac(sum, w, x) via shared k_f32h_word4_accum, ascending j = 0..8 fold from +0.0f, SG16 XOR butterfly (8,4,2,1).
//
// Host-only mode: define INK_CDFM_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are defined by this header.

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

#ifndef INK_CDFM_HOST_ONLY
#include "fused.hpp"
#include "multi.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::cdfm {

inline constexpr int E = 2304;
inline constexpr int COLS = 2 * E;                        // 4608
inline constexpr int ROWS = 64;                           // gate_rank
inline constexpr int M_MIN = 2;                           // multi-row DSpark lower bound
inline constexpr int M_MAX = 8;                           // multi-row DSpark upper bound (SB_MAX)
inline constexpr int WG_THREADS = 256;                    // ops::OPS_WG
inline constexpr int SG_SIZE = 16;                        // ink::SG
inline constexpr int NSG = WG_THREADS / SG_SIZE;          // 16
inline constexpr int NORM_MV = E / WG_THREADS;            // 9
inline constexpr int CHUNKS = COLS / 32;                  // 144
inline constexpr int CHUNKS_PER_LANE = CHUNKS / SG_SIZE;  // 9
inline constexpr size_t ROW_BYTES_F32H = static_cast<size_t>(COLS) * sizeof(uint16_t); // 9216
inline constexpr size_t W_BYTES_F32H = static_cast<size_t>(ROWS) * ROW_BYTES_F32H;     // 589824
inline constexpr int SLM_X_FLOATS = COLS;                 // 4608 floats = 18,432 B per staged token
inline constexpr int SLM_X_VECS = SLM_X_FLOATS / 4;       // 1152 x 16-byte aligned SlmF4 per staged token
inline constexpr int KIND_F32H = 15;                      // matches ink::K_F32H
inline constexpr uint32_t TYPE_F32 = 0u;                  // matches ink::G_F32
inline constexpr float DEFAULT_EPS = 1e-6f;
inline constexpr size_t ALIGN_FLOAT = alignof(float);
inline constexpr size_t ALIGN_W_F32H = 16;                // 16-byte U4 loads on K_F32H rows
inline constexpr int MAX_LD_Z = 1 << 24;

enum class Arm : int {
    TOK1 = 1,
    TOK2 = 2,
};

// 16-byte-aligned 4-float SLM element: guarantees 16-byte SLM base alignment for local_accessor<SlmF4, 1>
// while allowing race-free independent 32-bit scalar writes (.v[r4]) in Phase 1 and aligned 16-byte loads in Phase 2.
struct alignas(16) SlmF4 {
    float v[4];
};

static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "ink::cdfm::SlmF4 must be 16-byte sized and aligned");
static_assert(std::is_standard_layout_v<SlmF4> && std::is_trivially_copyable_v<SlmF4>,
              "ink::cdfm::SlmF4 must be standard-layout and trivially copyable");
static_assert(E == NORM_MV * WG_THREADS, "ink::cdfm: E must equal 9 * 256");
static_assert(COLS == CHUNKS * 32 && CHUNKS == CHUNKS_PER_LANE * SG_SIZE, "ink::cdfm: chunk geometry mismatch");
static_assert(SLM_X_FLOATS == SLM_X_VECS * 4 && (SLM_X_FLOATS % 32) == 0,
              "ink::cdfm: SLM_X_FLOATS must be divisible by 32 (preserves bank layout for TOK2 token 1)");
static_assert(ROW_BYTES_F32H == 9216 && ROW_BYTES_F32H % ALIGN_W_F32H == 0, "ink::cdfm: K_F32H row stride mismatch");

// ---- pure layout & indexing helpers (shared by host tests and device kernels) ----------------------------------

constexpr bool arm_ok(Arm arm) noexcept { return arm == Arm::TOK1 || arm == Arm::TOK2; }
constexpr int arm_toks(Arm arm) noexcept { return arm == Arm::TOK2 ? 2 : 1; }
inline const char *arm_name(Arm arm) noexcept {
    return arm == Arm::TOK1 ? "TOK1" : (arm == Arm::TOK2 ? "TOK2" : "?");
}

constexpr bool rwg_ok(int rwg) noexcept { return rwg == 2 || rwg == 4 || rwg == 8; }
constexpr int rwg_shift(int rwg) noexcept { return rwg == 2 ? 1 : (rwg == 4 ? 2 : 3); }
constexpr bool ntok_ok(int ntok) noexcept { return ntok >= M_MIN && ntok <= M_MAX; }
constexpr int tok_groups(int ntok, Arm arm) noexcept { return arm == Arm::TOK2 ? (ntok + 1) / 2 : ntok; }
constexpr int wgs_per_mod_tok(int rwg) noexcept { return ROWS / rwg; }
constexpr int total_wgs(int nm, int ntok, int rwg, Arm arm) noexcept {
    return nm * tok_groups(ntok, arm) * wgs_per_mod_tok(rwg);
}
constexpr int tasks_per_wg(int rwg) noexcept { return rwg * CHUNKS_PER_LANE; }
constexpr int task_local_row(int t, int rwg) noexcept { return t & (rwg - 1); }
constexpr int task_chunk_turn(int t, int rwg) noexcept { return t >> rwg_shift(rwg); }
constexpr int slm_x_vecs(Arm arm) noexcept { return arm_toks(arm) * SLM_X_VECS; }
constexpr int slm_cs_stride(int rwg) noexcept { return rwg * CHUNKS_PER_LANE * SG_SIZE; }
constexpr int slm_scratch_floats(int rwg, Arm arm) noexcept { return arm_toks(arm) * slm_cs_stride(rwg); }
constexpr int slm_total_bytes(int rwg, Arm arm) noexcept {
    return slm_x_vecs(arm) * static_cast<int>(sizeof(SlmF4)) + slm_scratch_floats(rwg, arm) * static_cast<int>(sizeof(float));
}

// Bank-conflict-free bijection on [0, 4608):
//   idx = ((j * 16 + lane) * 32) + (q4 * 4 + r4)
//   slm_x_index(idx) = (j << 9) | (q4 << 6) | ((lane ^ q4) << 2) | r4
// Because SLM_X_FLOATS = 4608 = 144 * 32, shifting token 1 by SLM_X_VECS preserves exact 16B alignment & 32-bank cycle.
constexpr int slm_x_index(int idx) noexcept {
    const int c = idx >> 5;
    const int i = idx & 31;
    const int j = c >> 4;
    const int lane = c & 15;
    const int q4 = i >> 2;
    const int r4 = i & 3;
    return (j << 9) | (q4 << 6) | ((lane ^ q4) << 2) | r4;
}

constexpr int slm_x_vec4_offset(int j, int lane, int q4) noexcept {
    return (j << 9) | (q4 << 6) | ((lane ^ q4) << 2);
}

constexpr int slm_x_vec_index(int j, int lane, int q4) noexcept {
    return slm_x_vec4_offset(j, lane, q4) >> 2;
}

constexpr int slm_cs_index(int tk, int lr, int j, int lane, int rwg) noexcept {
    return tk * slm_cs_stride(rwg) + (lr * CHUNKS_PER_LANE + j) * SG_SIZE + lane;
}

// ---- shared host/device scalar arithmetic helpers --------------------------------------------------------------
// Under INK_CDFM_HOST_ONLY, native IEEE-754 add/mul/mac are marked noinline so GCC -O2 cannot commute x86-64
// addss/mulss/fmaf register operands differently between the candidate and an independent oracle when two NaNs meet
// (same host-test invariant as src/ctl_out_pack64.hpp). Device builds remain plain inline operators / ink::mac.

#ifdef INK_CDFM_HOST_ONLY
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
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
#endif

inline float sqrt_f32(float x) noexcept {
#ifndef INK_CDFM_HOST_ONLY
    return sycl::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

inline float f32_from_bits(uint32_t u) noexcept {
#ifndef INK_CDFM_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

inline float f32_even_from_pair(uint32_t w) noexcept {
#ifndef INK_CDFM_HOST_ONLY
    return ink::cert::f32_even_from_pair(w);
#else
    return f32_from_bits(w << 16);
#endif
}

inline float f32_odd_from_pair(uint32_t w) noexcept {
#ifndef INK_CDFM_HOST_ONLY
    return ink::cert::f32_odd_from_pair(w);
#else
    return f32_from_bits(w & 0xFFFF0000u);
#endif
}

inline float rms_inv_scale(float tot, float eps) noexcept {
    return 1.0f / sqrt_f32(tot / static_cast<float>(E) + eps);
}

// Shared ordered 8-MAC K_F32H accumulator used by BOTH the host reference model and CtlDownFusedMK on device.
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

inline float fold_9(const float s[CHUNKS_PER_LANE]) noexcept {
    float acc = 0.0f;
    for (int j = 0; j < CHUNKS_PER_LANE; ++j) acc = add_f32(acc, s[j]);
    return acc;
}

// ---- host validation & immutable Plan --------------------------------------------------------------------------

struct ModuleSpec {
    const float *a = nullptr;
    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
    int ld_z = ROWS;
};

// Capacities and ld_z default to 0 (never silently valid): callers must always provide explicit extents and stride.
struct ModuleInput {
    const float *a = nullptr;
    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
    size_t rb = 0;
    int rows = 0;
    int cols = 0;
    int kind = -1;
    uint32_t gtype = ~0u;
    int ld_z = 0;
    size_t a_floats = 0;
    size_t b_floats = 0;
    size_t w_bytes = 0;
    size_t z_floats = 0;
};

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    if (!p || align == 0) return false;
    return (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
}

inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}

inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa || nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::cdfm::Plan: ") + msg);
}

inline size_t z_span_floats(int ntok, int ld_z) noexcept {
    return static_cast<size_t>(ntok - 1) * static_cast<size_t>(ld_z) + static_cast<size_t>(ROWS);
}

} // namespace detail

template <int NM>
class Plan {
    static_assert(NM == 1 || NM == 3, "ink::cdfm::Plan: NM must be 1 or 3");

public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const std::array<ModuleInput, NM> &in, int ntok, int rwg, Arm arm, float eps = DEFAULT_EPS) {
        detail::require(ntok_ok(ntok), "ntok must be in [2, 8]");
        detail::require(rwg_ok(rwg), "rwg must be 2, 4, or 8");
        detail::require(arm_ok(arm), "arm must be Arm::TOK1 or Arm::TOK2");
        detail::require(std::isfinite(eps) && eps >= 0.0f, "eps must be finite and non-negative");

        const size_t ab_need_floats = static_cast<size_t>(ntok) * static_cast<size_t>(E);
        const size_t ab_bytes = ab_need_floats * sizeof(float);
        constexpr size_t w_need = W_BYTES_F32H;

        std::array<ModuleSpec, NM> specs{};
        std::array<size_t, NM> z_bytes{};
        for (int m = 0; m < NM; ++m) {
            const ModuleInput &x = in[m];
            detail::require(x.a != nullptr, "null input a");
            detail::require(x.b != nullptr, "null input b");
            detail::require(x.W != nullptr, "null weight W");
            detail::require(x.z != nullptr, "null output z");
            detail::require(x.kind == KIND_F32H, "weight kind must be K_F32H");
            detail::require(x.gtype == TYPE_F32, "weight tensor type must be G_F32");
            detail::require(x.rows == ROWS, "rows must be 64");
            detail::require(x.cols == COLS, "cols must be 4608");
            detail::require(x.rb == ROW_BYTES_F32H, "row stride rb must be 9216 bytes");
            detail::require(x.ld_z >= ROWS && x.ld_z <= MAX_LD_Z, "ld_z must be in [64, 2^24]");
            const size_t z_need_floats = detail::z_span_floats(ntok, x.ld_z);
            const size_t zb = z_need_floats * sizeof(float);
            detail::require(x.a_floats >= ab_need_floats, "input a capacity < M * 2304 floats");
            detail::require(x.b_floats >= ab_need_floats, "input b capacity < M * 2304 floats");
            detail::require(x.w_bytes >= w_need, "weight W capacity < 589824 bytes");
            detail::require(x.z_floats >= z_need_floats, "output z capacity < (M - 1) * ld_z + 64 floats");
            detail::require(detail::aligned_ok(x.a, ALIGN_FLOAT), "input a misaligned");
            detail::require(detail::aligned_ok(x.b, ALIGN_FLOAT), "input b misaligned");
            detail::require(detail::aligned_ok(x.z, ALIGN_FLOAT), "output z misaligned");
            detail::require(detail::aligned_ok(x.W, ALIGN_W_F32H), "weight W must be 16-byte aligned");
            detail::require(detail::range_ok(x.a, ab_bytes), "input a address range overflows");
            detail::require(detail::range_ok(x.b, ab_bytes), "input b address range overflows");
            detail::require(detail::range_ok(x.W, w_need), "weight W address range overflows");
            detail::require(detail::range_ok(x.z, zb), "output z address range overflows");
            specs[m] = ModuleSpec{x.a, x.b, x.W, x.z, x.ld_z};
            z_bytes[m] = zb;
        }

        // Strict output disjointness: every output z[i] must be disjoint from every other output z[j]
        // and from every read-only input a[j], b[j], W[j]. Read-only inputs may alias freely (e.g. SWA shared a[0..2]).
        for (int i = 0; i < NM; ++i) {
            for (int j = i + 1; j < NM; ++j) {
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes[i], specs[j].z, z_bytes[j]),
                                "output z overlaps another output z");
            }
            for (int j = 0; j < NM; ++j) {
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes[i], specs[j].a, ab_bytes),
                                "output z overlaps input a");
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes[i], specs[j].b, ab_bytes),
                                "output z overlaps input b");
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes[i], specs[j].W, w_need),
                                "output z overlaps weight W");
            }
        }
        return Plan(specs, ntok, rwg, arm, eps);
    }

    int nm() const noexcept { return NM; }
    int ntok() const noexcept { return ntok_; }
    int rwg() const noexcept { return rwg_; }
    Arm arm() const noexcept { return arm_; }
    int tok_groups() const noexcept { return ink::cdfm::tok_groups(ntok_, arm_); }
    int wgs_per_mod_tok() const noexcept { return ink::cdfm::wgs_per_mod_tok(rwg_); }
    int total_wgs() const noexcept { return ink::cdfm::total_wgs(NM, ntok_, rwg_, arm_); }
    float eps() const noexcept { return eps_; }
    const ModuleSpec &mod(int m) const noexcept { return mods_[m]; }
    const std::array<ModuleSpec, NM> &mods() const noexcept { return mods_; }
    bool valid() const noexcept { return valid_; }

private:
    std::array<ModuleSpec, NM> mods_{};
    int ntok_ = 0;
    int rwg_ = 0;
    Arm arm_ = Arm::TOK1;
    float eps_ = DEFAULT_EPS;
    bool valid_ = false;

    Plan(const std::array<ModuleSpec, NM> &m, int ntok, int rwg, Arm arm, float eps) noexcept
        : mods_(m), ntok_(ntok), rwg_(rwg), arm_(arm), eps_(eps), valid_(true) {}
};

// ---- host-executable production kernel model (exact 16B-aligned SLM staging, TOK1/TOK2, and arithmetic) --------

inline void stage_token_host(const float *a_tok, const float *b_tok, float eps,
                             SlmF4 *slm_x_dst, float *slm_sc) noexcept {
    float av[WG_THREADS][NORM_MV];
    float bv[WG_THREADS][NORM_MV];
    for (int sid = 0; sid < NSG; ++sid) {
        float sa[SG_SIZE], sb[SG_SIZE];
        for (int lane = 0; lane < SG_SIZE; ++lane) {
            const int l = sid * SG_SIZE + lane;
            float fa = 0.0f, fb = 0.0f;
            for (int u = 0; u < NORM_MV; ++u) {
                const int idx = l + WG_THREADS * u;
                av[l][u] = a_tok[idx];
                bv[l][u] = b_tok[idx];
                fa = mac_f32(fa, av[l][u], av[l][u]);
                fb = mac_f32(fb, bv[l][u], bv[l][u]);
            }
            sa[lane] = fa;
            sb[lane] = fb;
        }
        sg_xor_butterfly_16(sa);
        sg_xor_butterfly_16(sb);
        slm_sc[sid] = sa[0];
        slm_sc[NSG + sid] = sb[0];
    }
    // Barrier: ascending 16-SG fold, scale, and stage FP32-rounded values into 16B-aligned SLM.
    const float tota = fold_16(&slm_sc[0]);
    const float totb = fold_16(&slm_sc[NSG]);
    const float scale_a = rms_inv_scale(tota, eps);
    const float scale_b = rms_inv_scale(totb, eps);
    for (int l = 0; l < WG_THREADS; ++l) {
        for (int u = 0; u < NORM_MV; ++u) {
            const int i0 = l + WG_THREADS * u;
            const int p0 = slm_x_index(i0);
            const int p1 = slm_x_index(E + i0);
            slm_x_dst[p0 >> 2].v[p0 & 3] = mul_f32(av[l][u], scale_a);
            slm_x_dst[p1 >> 2].v[p1 & 3] = mul_f32(bv[l][u], scale_b);
        }
    }
}

inline float chunk_dot_f32h_host_1(const uint8_t *w_row, int j, int lane, const SlmF4 *slm_x) noexcept {
    const int c = (j << 4) | lane;
    const uint8_t *wp = w_row + static_cast<size_t>(16 * c) * sizeof(uint32_t);
    float sum = 0.0f;
    for (int q = 0; q < 4; ++q) {
        uint32_t v[4];
        std::memcpy(v, wp + static_cast<size_t>(4 * q) * sizeof(uint32_t), sizeof(v));
        const SlmF4 &x0 = slm_x[slm_x_vec_index(j, lane, 2 * q)];
        const SlmF4 &x1 = slm_x[slm_x_vec_index(j, lane, 2 * q + 1)];
        sum = k_f32h_word4_accum(sum, v[0], v[1], v[2], v[3], x0, x1);
    }
    return sum;
}

inline void chunk_dot_f32h_host_2(const uint8_t *w_row, int j, int lane, const SlmF4 *slm_x,
                                  float &sum0_out, float &sum1_out) noexcept {
    const int c = (j << 4) | lane;
    const uint8_t *wp = w_row + static_cast<size_t>(16 * c) * sizeof(uint32_t);
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int q = 0; q < 4; ++q) {
        uint32_t v[4];
        std::memcpy(v, wp + static_cast<size_t>(4 * q) * sizeof(uint32_t), sizeof(v));
        const int i0 = slm_x_vec_index(j, lane, 2 * q);
        const int i1 = slm_x_vec_index(j, lane, 2 * q + 1);
        sum0 = k_f32h_word4_accum(sum0, v[0], v[1], v[2], v[3], slm_x[i0], slm_x[i1]);
        sum1 = k_f32h_word4_accum(sum1, v[0], v[1], v[2], v[3], slm_x[SLM_X_VECS + i0], slm_x[SLM_X_VECS + i1]);
    }
    sum0_out = sum0;
    sum1_out = sum1;
}

template <int NM>
inline void eval_fused_host(const Plan<NM> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::cdfm::eval_fused_host: invalid plan");
    const int ntok = plan.ntok();
    const int rwg = plan.rwg();
    const Arm arm = plan.arm();
    const bool is_tok2 = (arm == Arm::TOK2);
    const int ntgs = plan.tok_groups();
    const int nwg = plan.wgs_per_mod_tok();
    const int ntasks = tasks_per_wg(rwg);
    const float eps = plan.eps();
    const float slm_poison = f32_from_bits(0x7fc0deadU);
    const SlmF4 slm_vec_poison{{slm_poison, slm_poison, slm_poison, slm_poison}};

    for (int m = 0; m < NM; ++m) {
        const ModuleSpec &ms = plan.mod(m);
        for (int tg = 0; tg < ntgs; ++tg) {
            const int t0 = is_tok2 ? (2 * tg) : tg;
            const int t1 = t0 + 1;
            const bool has_t1 = is_tok2 && (t1 < ntok);

            for (int g = 0; g < nwg; ++g) {
                const int r0 = g * rwg;
                alignas(16) std::array<SlmF4, 2 * SLM_X_VECS> slm_x{};
                slm_x.fill(slm_vec_poison);
                std::array<float, 2 * 8 * CHUNKS_PER_LANE * SG_SIZE> slm_sc{};
                slm_sc.fill(slm_poison);

                // Phase 1: stage token t0 into slm_x[0..1151], then (if has_t1) stage t1 into slm_x[1152..2303].
                stage_token_host(ms.a + static_cast<size_t>(t0) * E, ms.b + static_cast<size_t>(t0) * E,
                                 eps, slm_x.data(), slm_sc.data());
                if (has_t1) {
                    stage_token_host(ms.a + static_cast<size_t>(t1) * E, ms.b + static_cast<size_t>(t1) * E,
                                     eps, slm_x.data() + SLM_X_VECS, slm_sc.data());
                }

                // Phase 2: all 16 SGs execute RWG * 9 chunk-turns (sharing W loads across t0 & t1 when has_t1).
                for (int sid = 0; sid < NSG; ++sid) {
                    for (int t = sid; t < ntasks; t += NSG) {
                        const int lr = task_local_row(t, rwg);
                        const int j = task_chunk_turn(t, rwg);
                        const uint8_t *w_row = ms.W + static_cast<size_t>(r0 + lr) * ROW_BYTES_F32H;
                        for (int lane = 0; lane < SG_SIZE; ++lane) {
                            if (has_t1) {
                                float s0 = 0.0f, s1 = 0.0f;
                                chunk_dot_f32h_host_2(w_row, j, lane, slm_x.data(), s0, s1);
                                slm_sc[slm_cs_index(0, lr, j, lane, rwg)] = s0;
                                slm_sc[slm_cs_index(1, lr, j, lane, rwg)] = s1;
                            } else {
                                slm_sc[slm_cs_index(0, lr, j, lane, rwg)] =
                                    chunk_dot_f32h_host_1(w_row, j, lane, slm_x.data());
                            }
                        }
                    }
                }

                // Phase 3: SG sid in [0, RWG) reduces t0; when has_t1, SG sid in [RWG, 2*RWG) reduces t1 in parallel.
                for (int sid = 0; sid < rwg; ++sid) {
                    float acc[SG_SIZE];
                    for (int lane = 0; lane < SG_SIZE; ++lane) {
                        float cs[CHUNKS_PER_LANE];
                        for (int j = 0; j < CHUNKS_PER_LANE; ++j) cs[j] = slm_sc[slm_cs_index(0, sid, j, lane, rwg)];
                        acc[lane] = fold_9(cs);
                    }
                    sg_xor_butterfly_16(acc);
                    ms.z[static_cast<size_t>(t0) * static_cast<size_t>(ms.ld_z) + static_cast<size_t>(r0 + sid)] = acc[0];
                }
                if (has_t1) {
                    for (int sid = rwg; sid < 2 * rwg; ++sid) {
                        const int lr = sid - rwg;
                        float acc[SG_SIZE];
                        for (int lane = 0; lane < SG_SIZE; ++lane) {
                            float cs[CHUNKS_PER_LANE];
                            for (int j = 0; j < CHUNKS_PER_LANE; ++j) cs[j] = slm_sc[slm_cs_index(1, lr, j, lane, rwg)];
                            acc[lane] = fold_9(cs);
                        }
                        sg_xor_butterfly_16(acc);
                        ms.z[static_cast<size_t>(t1) * static_cast<size_t>(ms.ld_z) + static_cast<size_t>(r0 + lr)] = acc[0];
                    }
                }
            }
        }
    }
}

#ifndef INK_CDFM_HOST_ONLY

static_assert(KIND_F32H == K_F32H, "ink::cdfm: KIND_F32H disagrees with ink::K_F32H");
static_assert(TYPE_F32 == G_F32, "ink::cdfm: TYPE_F32 disagrees with ink::G_F32");
static_assert(SG_SIZE == SG, "ink::cdfm: SG_SIZE disagrees with ink::SG");
static_assert(WG_THREADS == ops::OPS_WG, "ink::cdfm: WG_THREADS disagrees with ops::OPS_WG");

// Explicit non-defaulted capacities and ld_z; 64-bit tensor extents checked before narrowing to int.
inline ModuleInput from_wview(const WView &w,
                              const float *a, size_t a_floats,
                              const float *b, size_t b_floats,
                              size_t w_bytes,
                              float *z, size_t z_floats,
                              int ld_z) {
    detail::require(w.t != nullptr, "WView has null tensor descriptor");
    detail::require(w.t->n_dims == 2 && w.t->ne.size() == 4 &&
                    w.t->ne[0] == static_cast<int64_t>(COLS) &&
                    w.t->ne[1] == static_cast<int64_t>(ROWS) &&
                    w.t->ne[2] == 1 && w.t->ne[3] == 1 &&
                    w.t->rows() == static_cast<int64_t>(ROWS),
                    "WView tensor must be 2D [4608, 64, 1, 1]");
    detail::require(w.t->bytes == static_cast<uint64_t>(ROWS) * static_cast<uint64_t>(COLS) * sizeof(float),
                    "WView source F32 byte size mismatch");
    ModuleInput mi{};
    mi.a = a;
    mi.b = b;
    mi.W = w.p;
    mi.z = z;
    mi.rb = w.rb;
    mi.rows = static_cast<int>(w.t->rows());
    mi.cols = static_cast<int>(w.t->ne[0]);
    mi.kind = w.kind;
    mi.gtype = w.t->type;
    mi.ld_z = ld_z;
    mi.a_floats = a_floats;
    mi.b_floats = b_floats;
    mi.w_bytes = w_bytes;
    mi.z_floats = z_floats;
    return mi;
}

template <int RWG, int NM, Arm ARM>
struct CtlDownFusedMK {
    static_assert(rwg_ok(RWG), "CtlDownFusedMK: RWG must be 2, 4, or 8");
    static_assert(NM == 1 || NM == 3, "CtlDownFusedMK: NM must be 1 or 3");
    static_assert(arm_ok(ARM), "CtlDownFusedMK: ARM must be TOK1 or TOK2");

    std::array<ModuleSpec, NM> mods;
    int ntok;
    float eps;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        constexpr bool IS_TOK2 = (ARM == Arm::TOK2);

        const int m_idx = static_cast<int>(it.get_group(0));
        const int tg_idx = static_cast<int>(it.get_group(1));
        const int wg_row_blk = static_cast<int>(it.get_group(2));
        const int l = static_cast<int>(it.get_local_id(2));
        auto sg = it.get_sub_group();
        const int sid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        // Constant-index select + gptr so IGC preserves global address space on NM == 3.
        ModuleSpec ms = mods[0];
        if constexpr (NM > 1) {
#pragma unroll
            for (int m = 1; m < NM; ++m) {
                if (m == m_idx) ms = mods[m];
            }
        }
        const float *a = gptr(ms.a);
        const float *b = gptr(ms.b);
        const uint8_t *W = gptr(ms.W);
        float *z = gptr(ms.z);
        const size_t ld_z = static_cast<size_t>(ms.ld_z);

        const int t0 = IS_TOK2 ? (2 * tg_idx) : tg_idx;
        const int t1 = t0 + 1;
        const bool has_t1 = IS_TOK2 && (t1 < ntok);

        // Phase 1: exact 9-value-per-lane RMS norm for token t0 into slm_x[0..1151].
        {
            const float *at0 = a + static_cast<size_t>(t0) * static_cast<size_t>(E);
            const float *bt0 = b + static_cast<size_t>(t0) * static_cast<size_t>(E);
            float av[NORM_MV], bv[NORM_MV];
#pragma unroll
            for (int u = 0; u < NORM_MV; ++u) {
                const int i0 = l + WG_THREADS * u;
                av[u] = at0[i0];
                bv[u] = bt0[i0];
            }
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int u = 0; u < NORM_MV; ++u) {
                sa = mac_f32(sa, av[u], av[u]);
                sb = mac_f32(sb, bv[u], bv[u]);
            }
            sa = sg_sum(sg, sa);
            sb = sg_sum(sg, sb);
            if (lane == 0) {
                slm_sc[sid] = sa;
                slm_sc[NSG + sid] = sb;
            }
            it.barrier(sycl::access::fence_space::local_space);

            float tota = 0.0f, totb = 0.0f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) {
                tota += slm_sc[i];
                totb += slm_sc[NSG + i];
            }
            const float scale_a = rms_inv_scale(tota, eps);
            const float scale_b = rms_inv_scale(totb, eps);
#pragma unroll
            for (int u = 0; u < NORM_MV; ++u) {
                const int i0 = l + WG_THREADS * u;
                const int p0 = slm_x_index(i0);
                const int p1 = slm_x_index(E + i0);
                slm_x[p0 >> 2].v[p0 & 3] = av[u] * scale_a;
                slm_x[p1 >> 2].v[p1 & 3] = bv[u] * scale_b;
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        // For TOK2: sequentially normalize token t1 (WG-uniform has_t1) into slm_x[1152..2303], reusing av/bv & slm_sc.
        if constexpr (IS_TOK2) {
            if (has_t1) {
                const float *at1 = a + static_cast<size_t>(t1) * static_cast<size_t>(E);
                const float *bt1 = b + static_cast<size_t>(t1) * static_cast<size_t>(E);
                float av[NORM_MV], bv[NORM_MV];
#pragma unroll
                for (int u = 0; u < NORM_MV; ++u) {
                    const int i0 = l + WG_THREADS * u;
                    av[u] = at1[i0];
                    bv[u] = bt1[i0];
                }
                float sa = 0.0f, sb = 0.0f;
#pragma unroll
                for (int u = 0; u < NORM_MV; ++u) {
                    sa = mac_f32(sa, av[u], av[u]);
                    sb = mac_f32(sb, bv[u], bv[u]);
                }
                sa = sg_sum(sg, sa);
                sb = sg_sum(sg, sb);
                if (lane == 0) {
                    slm_sc[sid] = sa;
                    slm_sc[NSG + sid] = sb;
                }
                it.barrier(sycl::access::fence_space::local_space);

                float tota = 0.0f, totb = 0.0f;
#pragma unroll
                for (int i = 0; i < NSG; ++i) {
                    tota += slm_sc[i];
                    totb += slm_sc[NSG + i];
                }
                const float scale_a = rms_inv_scale(tota, eps);
                const float scale_b = rms_inv_scale(totb, eps);
#pragma unroll
                for (int u = 0; u < NORM_MV; ++u) {
                    const int i0 = l + WG_THREADS * u;
                    const int p0 = slm_x_index(i0);
                    const int p1 = slm_x_index(E + i0);
                    slm_x[SLM_X_VECS + (p0 >> 2)].v[p0 & 3] = av[u] * scale_a;
                    slm_x[SLM_X_VECS + (p1 >> 2)].v[p1 & 3] = bv[u] * scale_b;
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
        }

        // Phase 2: all 16 SG16s cooperatively evaluate RWG * 9 chunk-turns (16B U4 weight loads shared across t0 & t1 in TOK2).
        const int r0 = wg_row_blk * RWG;
        constexpr int NTASKS = tasks_per_wg(RWG);
        using U4 = sycl::vec<uint32_t, 4>;

        if constexpr (IS_TOK2) {
            if (has_t1) {
                for (int t = sid; t < NTASKS; t += NSG) {
                    const int lr = task_local_row(t, RWG);
                    const int j = task_chunk_turn(t, RWG);
                    const int c = (j << 4) | lane;
                    const uint32_t *wr = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r0 + lr) * ROW_BYTES_F32H) + 16 * c;
                    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const U4 v = *reinterpret_cast<const U4 *>(wr + 4 * q);
                        const int i0 = slm_x_vec_index(j, lane, 2 * q);
                        const int i1 = slm_x_vec_index(j, lane, 2 * q + 1);
                        const SlmF4 a0 = slm_x[i0];
                        const SlmF4 a1 = slm_x[i1];
                        sum0 = k_f32h_word4_accum(sum0, v[0], v[1], v[2], v[3], a0, a1);
                        const SlmF4 b0 = slm_x[SLM_X_VECS + i0];
                        const SlmF4 b1 = slm_x[SLM_X_VECS + i1];
                        sum1 = k_f32h_word4_accum(sum1, v[0], v[1], v[2], v[3], b0, b1);
                    }
                    slm_sc[slm_cs_index(0, lr, j, lane, RWG)] = sum0;
                    slm_sc[slm_cs_index(1, lr, j, lane, RWG)] = sum1;
                }
            } else {
                for (int t = sid; t < NTASKS; t += NSG) {
                    const int lr = task_local_row(t, RWG);
                    const int j = task_chunk_turn(t, RWG);
                    const int c = (j << 4) | lane;
                    const uint32_t *wr = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r0 + lr) * ROW_BYTES_F32H) + 16 * c;
                    float sum0 = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const U4 v = *reinterpret_cast<const U4 *>(wr + 4 * q);
                        const SlmF4 a0 = slm_x[slm_x_vec_index(j, lane, 2 * q)];
                        const SlmF4 a1 = slm_x[slm_x_vec_index(j, lane, 2 * q + 1)];
                        sum0 = k_f32h_word4_accum(sum0, v[0], v[1], v[2], v[3], a0, a1);
                    }
                    slm_sc[slm_cs_index(0, lr, j, lane, RWG)] = sum0;
                }
            }
        } else {
            for (int t = sid; t < NTASKS; t += NSG) {
                const int lr = task_local_row(t, RWG);
                const int j = task_chunk_turn(t, RWG);
                const int c = (j << 4) | lane;
                const uint32_t *wr = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r0 + lr) * ROW_BYTES_F32H) + 16 * c;
                float sum0 = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const U4 v = *reinterpret_cast<const U4 *>(wr + 4 * q);
                    const SlmF4 a0 = slm_x[slm_x_vec_index(j, lane, 2 * q)];
                    const SlmF4 a1 = slm_x[slm_x_vec_index(j, lane, 2 * q + 1)];
                    sum0 = k_f32h_word4_accum(sum0, v[0], v[1], v[2], v[3], a0, a1);
                }
                slm_sc[slm_cs_index(0, lr, j, lane, RWG)] = sum0;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 3: SG sid in [0, RWG) folds 9 chunk sums for t0; in TOK2, SG sid in [RWG, 2*RWG) folds t1 in parallel.
        if (sid < RWG) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                acc += slm_sc[slm_cs_index(0, sid, j, lane, RWG)];
            }
            const float v = sg_sum(sg, acc);
            if (lane == 0) z[static_cast<size_t>(t0) * ld_z + static_cast<size_t>(r0 + sid)] = v;
        } else if constexpr (IS_TOK2) {
            if (has_t1 && sid < 2 * RWG) {
                const int lr = sid - RWG;
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                    acc += slm_sc[slm_cs_index(1, lr, j, lane, RWG)];
                }
                const float v = sg_sum(sg, acc);
                if (lane == 0) z[static_cast<size_t>(t1) * ld_z + static_cast<size_t>(r0 + lr)] = v;
            }
        }
    }
};

template <int RWG, int NM, Arm ARM>
inline sycl::event launch_cfg(sycl::queue &q, const Plan<NM> &plan) {
    static_assert(rwg_ok(RWG), "ink::cdfm::launch_cfg: RWG must be 2, 4, or 8");
    static_assert(NM == 1 || NM == 3, "ink::cdfm::launch_cfg: NM must be 1 or 3");
    static_assert(arm_ok(ARM), "ink::cdfm::launch_cfg: ARM must be TOK1 or TOK2");
    detail::require(plan.valid(), "launch_cfg: invalid plan");
    detail::require(plan.rwg() == RWG, "launch_cfg: plan.rwg() disagrees with template RWG");
    detail::require(plan.arm() == ARM, "launch_cfg: plan.arm() disagrees with template ARM");

    const std::array<ModuleSpec, NM> mods = plan.mods();
    const int ntok = plan.ntok();
    const float eps = plan.eps();
    const size_t ntgs = static_cast<size_t>(plan.tok_groups());
    constexpr size_t nwgm = static_cast<size_t>(wgs_per_mod_tok(RWG));
    const sycl::nd_range<3> nr(
        sycl::range<3>(static_cast<size_t>(NM), ntgs, nwgm * static_cast<size_t>(WG_THREADS)),
        sycl::range<3>(1, 1, static_cast<size_t>(WG_THREADS)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(static_cast<size_t>(slm_x_vecs(ARM)), h);
        sycl::local_accessor<float, 1> slm_sc(static_cast<size_t>(slm_scratch_floats(RWG, ARM)), h);
        h.parallel_for(nr, CtlDownFusedMK<RWG, NM, ARM>{mods, ntok, eps, slm_x, slm_sc});
    });
}

template <int NM>
inline sycl::event launch(sycl::queue &q, const Plan<NM> &plan) {
    detail::require(plan.valid(), "launch: invalid plan");
    if (plan.arm() == Arm::TOK1) {
        switch (plan.rwg()) {
        case 2: return launch_cfg<2, NM, Arm::TOK1>(q, plan);
        case 4: return launch_cfg<4, NM, Arm::TOK1>(q, plan);
        case 8: return launch_cfg<8, NM, Arm::TOK1>(q, plan);
        default: throw std::invalid_argument("ink::cdfm::launch: unsupported rwg");
        }
    }
    if (plan.arm() == Arm::TOK2) {
        switch (plan.rwg()) {
        case 2: return launch_cfg<2, NM, Arm::TOK2>(q, plan);
        case 4: return launch_cfg<4, NM, Arm::TOK2>(q, plan);
        case 8: return launch_cfg<8, NM, Arm::TOK2>(q, plan);
        default: throw std::invalid_argument("ink::cdfm::launch: unsupported rwg");
        }
    }
    throw std::invalid_argument("ink::cdfm::launch: unsupported arm");
}

#endif // INK_CDFM_HOST_ONLY

} // namespace ink::cdfm
