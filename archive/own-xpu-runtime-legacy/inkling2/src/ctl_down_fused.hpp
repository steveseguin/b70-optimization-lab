#pragma once
// ctl_down_fused.hpp: Fused 1-row loop-control RMS norm + certified K_F32H down projection (src/ctl_down_fused.hpp).
//
// Replaces:
//   - 1-module MLP control (nm = 1): fz::rms_norm_multi(2 jobs, E=2304, n=1, eps=1e-6f) + gemv_split_t<true>(64 x 4608)
//   - 3-module Attn control (nm = 3): fz::rms_norm_multi(6 jobs, E=2304, n=1, eps=1e-6f) + gemv_multi(3 x 64 x 4608)
//
// Bit-exactness contract (BOTH FMA and -DINK_NO_FMA builds, 0 differing uint32_t words including +-0, subnormals,
// cancellation, +-Inf, and NaN payloads; 0 extra VRAM; 0 spills at numGRF=128):
//   1. RMS norm (Phase 1): 256-thread WG (16 SG16s). Thread l in [0, 256) owns elements l + 256*u (u = 0..8) of both
//      a[0..2303] and b[0..2303], accumulating sa, sb via ink::mac(acc, v, v) in ascending u, reducing each SG16 via
//      xor butterfly (offsets 8, 4, 2, 1; v += peer), folding the 16 SG totals in ascending sid order from +0.0f,
//      computing scale = 1.0f / sqrt(tot / 2304.0f + eps), and staging individually FP32-rounded (av[u] * scale_a) and
//      (bv[u] * scale_b) into 18 KiB 16-byte-aligned SLM (1,152 SlmF4 structs = 4,608 floats = 18,432 B) using a
//      bank-conflict-free bijection slm_x_index(idx). Disjoint scalar float subobject writes avoid any RMW race.
//   2. Down projection (Phase 2 + Phase 3): Each WG computes RWG in {2, 4, 8} rows of the 64 x 4608 K_F32H matrix
//      (32, 16, or 8 WGs per module). All 16 SG16s cooperatively execute the RWG * 9 chunk-turns (lr = t & (RWG-1),
//      j = t >> shift, chunk c = lane + 16*j). Each chunk streams 4 x (16 B weight U4 load + 2 x 16 B aligned SlmF4
//      loads) through the shared k_f32h_word4_accum helper in exact index order i = 0..31, storing chunk sums to SLM.
//      After a local-space barrier, SG sid in [0, RWG) folds its row's 9 chunk sums in ascending j = 0..8 order from
//      +0.0f, runs the exact SG16 xor butterfly (offsets 8, 4, 2, 1), and lane 0 stores z[r0 + sid].
//
// Host-only mode: define INK_CDF_HOST_ONLY before including this header (and #undef it immediately after).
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

#ifndef INK_CDF_HOST_ONLY
#include "fused.hpp"
#include "multi.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::cdf {

inline constexpr int E = 2304;
inline constexpr int COLS = 2 * E;                 // 4608
inline constexpr int ROWS = 64;                    // gate_rank
inline constexpr int WG_THREADS = 256;             // ops::OPS_WG
inline constexpr int SG_SIZE = 16;                 // ink::SG
inline constexpr int NSG = WG_THREADS / SG_SIZE;   // 16
inline constexpr int NORM_MV = E / WG_THREADS;     // 9
inline constexpr int CHUNKS = COLS / 32;           // 144
inline constexpr int CHUNKS_PER_LANE = CHUNKS / SG_SIZE; // 9
inline constexpr size_t ROW_BYTES_F32H = (size_t)COLS * sizeof(uint16_t); // 9216
inline constexpr size_t W_BYTES_F32H = (size_t)ROWS * ROW_BYTES_F32H;     // 589824
inline constexpr int SLM_X_FLOATS = COLS;          // 4608 floats = 18,432 B (18 KiB)
inline constexpr int SLM_X_VECS = SLM_X_FLOATS / 4; // 1152 x 16-byte aligned SlmF4
inline constexpr int KIND_F32H = 15;               // matches ink::K_F32H
inline constexpr uint32_t TYPE_F32 = 0u;           // matches ink::G_F32
inline constexpr float DEFAULT_EPS = 1e-6f;
inline constexpr size_t ALIGN_FLOAT = alignof(float);
inline constexpr size_t ALIGN_W_F32H = 16;         // 16-byte U4 loads on K_F32H rows

// 16-byte-aligned 4-float SLM element: guarantees 16-byte SLM base alignment for local_accessor<SlmF4, 1>
// while allowing race-free independent 32-bit scalar writes (.v[lane_sub]) in Phase 1 and aligned 16-byte loads in Phase 2.
struct alignas(16) SlmF4 {
    float v[4];
};

static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "ink::cdf::SlmF4 must be 16-byte sized and aligned");
static_assert(std::is_standard_layout_v<SlmF4> && std::is_trivially_copyable_v<SlmF4>, "ink::cdf::SlmF4 must be standard-layout and trivially copyable");
static_assert(E == NORM_MV * WG_THREADS, "ink::cdf: E must equal 9 * 256");
static_assert(COLS == CHUNKS * 32 && CHUNKS == CHUNKS_PER_LANE * SG_SIZE, "ink::cdf: chunk geometry mismatch");
static_assert(SLM_X_FLOATS == SLM_X_VECS * 4, "ink::cdf: SLM_X_FLOATS must be divisible by 4");
static_assert(ROW_BYTES_F32H == 9216 && ROW_BYTES_F32H % ALIGN_W_F32H == 0, "ink::cdf: K_F32H row stride mismatch");

// ---- pure layout & indexing helpers (shared by host tests and device kernels) ----------------------------------

constexpr bool rwg_ok(int rwg) noexcept { return rwg == 2 || rwg == 4 || rwg == 8; }
constexpr int rwg_shift(int rwg) noexcept { return rwg == 2 ? 1 : (rwg == 4 ? 2 : 3); }
constexpr int wgs_per_mod(int rwg) noexcept { return ROWS / rwg; }
constexpr int tasks_per_wg(int rwg) noexcept { return rwg * CHUNKS_PER_LANE; }
constexpr int task_local_row(int t, int rwg) noexcept { return t & (rwg - 1); }
constexpr int task_chunk_turn(int t, int rwg) noexcept { return t >> rwg_shift(rwg); }
constexpr int slm_scratch_floats(int rwg) noexcept { return rwg * CHUNKS_PER_LANE * SG_SIZE; }
constexpr int slm_total_bytes(int rwg) noexcept { return (SLM_X_FLOATS + slm_scratch_floats(rwg)) * (int)sizeof(float); }

// Bank-conflict-free bijection on [0, 4608):
//   idx = ((j * 16 + lane) * 32) + (q4 * 4 + r4)
//   slm_x_index(idx) = (j << 9) | (q4 << 6) | ((lane ^ q4) << 2) | r4
// Phase 1 stores (fixed chunk c, lane_t = 0..15 -> 4 distinct q4 values) hit 16 distinct SLM banks.
// Phase 2 loads (fixed j, fixed q4, lane = 0..15 reading SlmF4 at slm_x_vec_index) are 16-byte aligned and conflict-free.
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

constexpr int slm_cs_index(int lr, int j, int lane) noexcept {
    return (lr * CHUNKS_PER_LANE + j) * SG_SIZE + lane;
}

// ---- shared host/device scalar arithmetic helpers --------------------------------------------------------------

inline float mac_f32(float acc, float a, float b) noexcept {
#ifndef INK_CDF_HOST_ONLY
    return ink::mac(acc, a, b);
#elif defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

inline float sqrt_f32(float x) noexcept {
#ifndef INK_CDF_HOST_ONLY
    return sycl::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

inline float f32_from_bits(uint32_t u) noexcept {
#ifndef INK_CDF_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

inline float f32_even_from_pair(uint32_t w) noexcept {
#ifndef INK_CDF_HOST_ONLY
    return ink::cert::f32_even_from_pair(w);
#else
    return f32_from_bits(w << 16);
#endif
}

inline float f32_odd_from_pair(uint32_t w) noexcept {
#ifndef INK_CDF_HOST_ONLY
    return ink::cert::f32_odd_from_pair(w);
#else
    return f32_from_bits(w & 0xFFFF0000u);
#endif
}

inline float rms_inv_scale(float tot, float eps) noexcept {
    return 1.0f / sqrt_f32(tot / static_cast<float>(E) + eps);
}

// Shared ordered 8-MAC K_F32H accumulator used by BOTH the host reference model and CtlDownFusedK on device.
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
        for (int l = 0; l < SG_SIZE; ++l) nxt[l] = v[l] + v[l ^ off];
        for (int l = 0; l < SG_SIZE; ++l) v[l] = nxt[l];
    }
}

inline float fold_16(const float s[NSG]) noexcept {
    float t = 0.0f;
    for (int i = 0; i < NSG; ++i) t += s[i];
    return t;
}

inline float fold_9(const float s[CHUNKS_PER_LANE]) noexcept {
    float acc = 0.0f;
    for (int j = 0; j < CHUNKS_PER_LANE; ++j) acc += s[j];
    return acc;
}

// ---- host validation & immutable Plan --------------------------------------------------------------------------

struct ModuleSpec {
    const float *a = nullptr;
    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
};

// Capacities default to 0 (never silently valid): callers must always provide explicit buffer extents.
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
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa || nb > std::numeric_limits<std::uintptr_t>::max() - xb) return true;
    return xa < xb + nb && xb < xa + na;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::cdf::Plan: ") + msg);
}

} // namespace detail

template <int NM>
class Plan {
    static_assert(NM == 1 || NM == 3, "ink::cdf::Plan: NM must be 1 or 3");

public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const std::array<ModuleInput, NM> &in, int rwg, float eps = DEFAULT_EPS, int ntok = 1) {
        detail::require(ntok == 1, "ntok must be 1");
        detail::require(rwg_ok(rwg), "rwg must be 2, 4, or 8");
        detail::require(std::isfinite(eps) && eps >= 0.0f, "eps must be finite and non-negative");

        constexpr size_t ab_bytes = static_cast<size_t>(E) * sizeof(float);
        constexpr size_t z_bytes = static_cast<size_t>(ROWS) * sizeof(float);
        constexpr size_t w_need = W_BYTES_F32H;

        std::array<ModuleSpec, NM> specs{};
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
            detail::require(x.a_floats >= static_cast<size_t>(E), "input a capacity < 2304 floats");
            detail::require(x.b_floats >= static_cast<size_t>(E), "input b capacity < 2304 floats");
            detail::require(x.w_bytes >= w_need, "weight W capacity < 589824 bytes");
            detail::require(x.z_floats >= static_cast<size_t>(ROWS), "output z capacity < 64 floats");
            detail::require(detail::aligned_ok(x.a, ALIGN_FLOAT), "input a misaligned");
            detail::require(detail::aligned_ok(x.b, ALIGN_FLOAT), "input b misaligned");
            detail::require(detail::aligned_ok(x.z, ALIGN_FLOAT), "output z misaligned");
            detail::require(detail::aligned_ok(x.W, ALIGN_W_F32H), "weight W must be 16-byte aligned");
            detail::require(detail::range_ok(x.a, ab_bytes), "input a address range overflows");
            detail::require(detail::range_ok(x.b, ab_bytes), "input b address range overflows");
            detail::require(detail::range_ok(x.W, w_need), "weight W address range overflows");
            detail::require(detail::range_ok(x.z, z_bytes), "output z address range overflows");
            specs[m] = ModuleSpec{x.a, x.b, x.W, x.z};
        }

        // Strict output disjointness: every output z[i] must be disjoint from every other output z[j]
        // and from every read-only input a[j], b[j], W[j]. Read-only inputs may alias freely (e.g. SWA shared a).
        for (int i = 0; i < NM; ++i) {
            for (int j = i + 1; j < NM; ++j) {
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes, specs[j].z, z_bytes),
                                "output z overlaps another output z");
            }
            for (int j = 0; j < NM; ++j) {
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes, specs[j].a, ab_bytes),
                                "output z overlaps input a");
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes, specs[j].b, ab_bytes),
                                "output z overlaps input b");
                detail::require(!detail::ranges_overlap(specs[i].z, z_bytes, specs[j].W, w_need),
                                "output z overlaps weight W");
            }
        }
        return Plan(specs, rwg, eps);
    }

    int nm() const noexcept { return NM; }
    int rwg() const noexcept { return rwg_; }
    int wgs_per_mod() const noexcept { return ink::cdf::wgs_per_mod(rwg_); }
    int total_wgs() const noexcept { return NM * wgs_per_mod(); }
    float eps() const noexcept { return eps_; }
    const ModuleSpec &mod(int m) const noexcept { return mods_[m]; }
    const std::array<ModuleSpec, NM> &mods() const noexcept { return mods_; }
    bool valid() const noexcept { return valid_; }

private:
    std::array<ModuleSpec, NM> mods_{};
    int rwg_ = 0;
    float eps_ = DEFAULT_EPS;
    bool valid_ = false;

    Plan(const std::array<ModuleSpec, NM> &m, int rwg, float eps) noexcept
        : mods_(m), rwg_(rwg), eps_(eps), valid_(true) {}
};

// ---- host-executable production kernel model (exact 16B-aligned SLM staging, task split, and arithmetic) -------

inline float chunk_dot_f32h_host(const uint8_t *w_row, int j, int lane, const SlmF4 *slm_x) noexcept {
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

template <int NM>
inline void eval_fused_host(const Plan<NM> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::cdf::eval_fused_host: invalid plan");
    const int rwg = plan.rwg();
    const int nwg = plan.wgs_per_mod();
    const int ntasks = tasks_per_wg(rwg);
    const float eps = plan.eps();
    const float slm_poison = f32_from_bits(0x7fc0deadU);
    const SlmF4 slm_vec_poison{{slm_poison, slm_poison, slm_poison, slm_poison}};

    for (int m = 0; m < NM; ++m) {
        const ModuleSpec &ms = plan.mod(m);
        for (int g = 0; g < nwg; ++g) {
            const int r0 = g * rwg;
            alignas(16) std::array<SlmF4, SLM_X_VECS> slm_x{};
            slm_x.fill(slm_vec_poison);
            std::array<float, 8 * CHUNKS_PER_LANE * SG_SIZE> slm_sc{};
            slm_sc.fill(slm_poison);

            // Phase 1a: 256 threads load av[9], bv[9] and compute SG16 RMS partial sums.
            float av[WG_THREADS][NORM_MV];
            float bv[WG_THREADS][NORM_MV];
            for (int sid = 0; sid < NSG; ++sid) {
                float sa[SG_SIZE], sb[SG_SIZE];
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int l = sid * SG_SIZE + lane;
                    float fa = 0.0f, fb = 0.0f;
                    for (int u = 0; u < NORM_MV; ++u) {
                        const int idx = l + WG_THREADS * u;
                        av[l][u] = ms.a[idx];
                        bv[l][u] = ms.b[idx];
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

            // Barrier #1 -> Phase 1b: ascending 16-SG fold, scale, and stage FP32-rounded values into 16B-aligned SLM.
            const float tota = fold_16(&slm_sc[0]);
            const float totb = fold_16(&slm_sc[NSG]);
            const float scale_a = rms_inv_scale(tota, eps);
            const float scale_b = rms_inv_scale(totb, eps);
            for (int l = 0; l < WG_THREADS; ++l) {
                for (int u = 0; u < NORM_MV; ++u) {
                    const int i0 = l + WG_THREADS * u;
                    const int p0 = slm_x_index(i0);
                    const int p1 = slm_x_index(E + i0);
                    slm_x[p0 >> 2].v[p0 & 3] = av[l][u] * scale_a;
                    slm_x[p1 >> 2].v[p1 & 3] = bv[l][u] * scale_b;
                }
            }

            // Barrier #2 -> Phase 2: all 16 SGs execute RWG * 9 chunk-turns.
            for (int sid = 0; sid < NSG; ++sid) {
                for (int t = sid; t < ntasks; t += NSG) {
                    const int lr = task_local_row(t, rwg);
                    const int j = task_chunk_turn(t, rwg);
                    const uint8_t *w_row = ms.W + static_cast<size_t>(r0 + lr) * ROW_BYTES_F32H;
                    for (int lane = 0; lane < SG_SIZE; ++lane) {
                        slm_sc[slm_cs_index(lr, j, lane)] = chunk_dot_f32h_host(w_row, j, lane, slm_x.data());
                    }
                }
            }

            // Barrier #3 -> Phase 3: SG sid in [0, RWG) folds 9 chunk sums per lane + SG16 xor butterfly.
            for (int sid = 0; sid < rwg; ++sid) {
                float acc[SG_SIZE];
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    float cs[CHUNKS_PER_LANE];
                    for (int j = 0; j < CHUNKS_PER_LANE; ++j) cs[j] = slm_sc[slm_cs_index(sid, j, lane)];
                    acc[lane] = fold_9(cs);
                }
                sg_xor_butterfly_16(acc);
                ms.z[r0 + sid] = acc[0];
            }
        }
    }
}

#ifndef INK_CDF_HOST_ONLY

static_assert(KIND_F32H == K_F32H, "ink::cdf: KIND_F32H disagrees with ink::K_F32H");
static_assert(TYPE_F32 == G_F32, "ink::cdf: TYPE_F32 disagrees with ink::G_F32");
static_assert(SG_SIZE == SG, "ink::cdf: SG_SIZE disagrees with ink::SG");
static_assert(WG_THREADS == ops::OPS_WG, "ink::cdf: WG_THREADS disagrees with ops::OPS_WG");

// Explicit capacities required (no silent defaults); 64-bit tensor extents checked before narrowing to int.
inline ModuleInput from_wview(const WView &w,
                              const float *a, size_t a_floats,
                              const float *b, size_t b_floats,
                              size_t w_bytes,
                              float *z, size_t z_floats) {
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
    mi.a_floats = a_floats;
    mi.b_floats = b_floats;
    mi.w_bytes = w_bytes;
    mi.z_floats = z_floats;
    return mi;
}

template <int RWG, int NM>
struct CtlDownFusedK {
    static_assert(rwg_ok(RWG), "CtlDownFusedK: RWG must be 2, 4, or 8");
    static_assert(NM == 1 || NM == 3, "CtlDownFusedK: NM must be 1 or 3");

    std::array<ModuleSpec, NM> mods;
    float eps;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<2> it) const {
        const int m_idx = static_cast<int>(it.get_group(0));
        const int wg_row_blk = static_cast<int>(it.get_group(1));
        const int l = static_cast<int>(it.get_local_id(1));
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

        // Phase 1a: exact 9-value-per-lane RMS sum-of-squares for a and b.
        float av[NORM_MV], bv[NORM_MV];
#pragma unroll
        for (int u = 0; u < NORM_MV; ++u) {
            const int i0 = l + WG_THREADS * u;
            av[u] = a[i0];
            bv[u] = b[i0];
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

        // Phase 1b: ascending 16-SG fold, 1.0f / sycl::sqrt(tot / 2304.0f + eps), stage FP32-rounded values into 16B-aligned SLM.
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

        // Phase 2: all 16 SG16s cooperatively evaluate RWG * 9 chunk-turns (16B U4 global load + 2 x 16B aligned SlmF4 loads).
        const int r0 = wg_row_blk * RWG;
        constexpr int NTASKS = tasks_per_wg(RWG);
        using U4 = sycl::vec<uint32_t, 4>;

        for (int t = sid; t < NTASKS; t += NSG) {
            const int lr = task_local_row(t, RWG);
            const int j = task_chunk_turn(t, RWG);
            const int c = (j << 4) | lane;
            const uint32_t *wr = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r0 + lr) * ROW_BYTES_F32H) + 16 * c;
            float sum = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const U4 v = *reinterpret_cast<const U4 *>(wr + 4 * q);
                const SlmF4 x0 = slm_x[slm_x_vec_index(j, lane, 2 * q)];
                const SlmF4 x1 = slm_x[slm_x_vec_index(j, lane, 2 * q + 1)];
                sum = k_f32h_word4_accum(sum, v[0], v[1], v[2], v[3], x0, x1);
            }
            slm_sc[slm_cs_index(lr, j, lane)] = sum;
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 3: SG sid in [0, RWG) folds 9 chunk sums in ascending j order + exact SG16 xor butterfly.
        if (sid < RWG) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                acc += slm_sc[slm_cs_index(sid, j, lane)];
            }
            const float v = sg_sum(sg, acc);
            if (lane == 0) z[r0 + sid] = v;
        }
    }
};

template <int RWG, int NM>
inline sycl::event launch_rwg(sycl::queue &q, const Plan<NM> &plan) {
    static_assert(rwg_ok(RWG), "ink::cdf::launch_rwg: RWG must be 2, 4, or 8");
    static_assert(NM == 1 || NM == 3, "ink::cdf::launch_rwg: NM must be 1 or 3");
    detail::require(plan.valid(), "launch_rwg: invalid plan");
    detail::require(plan.rwg() == RWG, "launch_rwg: plan.rwg() disagrees with template RWG");

    const std::array<ModuleSpec, NM> mods = plan.mods();
    const float eps = plan.eps();
    constexpr size_t nwgm = static_cast<size_t>(wgs_per_mod(RWG));
    const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(NM), nwgm * static_cast<size_t>(WG_THREADS)),
                               sycl::range<2>(1, static_cast<size_t>(WG_THREADS)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(static_cast<size_t>(SLM_X_VECS), h);
        sycl::local_accessor<float, 1> slm_sc(static_cast<size_t>(slm_scratch_floats(RWG)), h);
        h.parallel_for(nr, CtlDownFusedK<RWG, NM>{mods, eps, slm_x, slm_sc});
    });
}

template <int NM>
inline sycl::event launch(sycl::queue &q, const Plan<NM> &plan) {
    detail::require(plan.valid(), "launch: invalid plan");
    switch (plan.rwg()) {
    case 2: return launch_rwg<2, NM>(q, plan);
    case 4: return launch_rwg<4, NM>(q, plan);
    case 8: return launch_rwg<8, NM>(q, plan);
    default: throw std::invalid_argument("ink::cdf::launch: unsupported rwg");
    }
}

#endif // INK_CDF_HOST_ONLY

} // namespace ink::cdf
