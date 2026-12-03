#pragma once
// ctl_down_direct_m.hpp: Mega-Win #60 Track D Lever #1 (ink::cdfd)
//
// Two zero-spill, grf_size<128>, 0-extra-VRAM, 0-ULP fused loop-control down-projection kernels:
//   1. CtlDownFusedMDirectK<RWG, NM> (RWG=16, NM in {1, 3}, TOK1, M in [2, 8]):
//        - Backports 1-SG16-per-row direct register fold into DF2 TOK1.
//        - Eliminates Barrier #3 (3 -> 2 barriers) and eliminates Phase-2->3 slm_sc chunk staging
//          (total SLM drops 22.5 KiB -> 18.125 KiB = 18,560 B).
//        - Cuts redundant Phase-1 RMSNorms 2x on NM=3 (8 -> 4 WGs/mod/tok) and 4x on NM=1 (16 -> 4 WGs/mod/tok).
//   2. CtlDownWideTok2DirectK<RWG, NM> (<32, 3> and <16, 1>, TOK2, W in [9, 32]):
//        - Uses disjoint slm_sc[0..31] (t0) and slm_sc[32..63] (t1) (SLM_SC_TOK2_FLOATS = 64, total SLM = 37,120 B).
//        - Eliminates 1 full work-group barrier (4 -> 3 barriers on 2-token pairs; 2 barriers on odd tail token).
//        - Overlaps t0 SLM writes directly with t1 global loads in-place using the same 18 av/bv registers (0 extra GRFs).
//
// Bit-exactness contract (BOTH FMA and -DINK_NO_FMA builds, 0 differing uint32_t words including +-0, subnormals,
// cancellation, +-Inf, and NaN payloads):
//   - Matches fz::rms_norm_multi + gemvM_rows<pl::F32H> (and incumbent cdfm::CtlDownFusedMK / cdfw::CtlDownWideTok2K)
//     op-for-op in Phase 1 (l + 256*u, ink::mac, sg_sum XOR butterfly, ascending 16-SG fold, rms_inv_scale) and
//     Phase 2/3 (k_f32h_word4_accum, ascending j = 0..8 add, sg_sum XOR butterfly).
//
// Host-only mode: define INK_CDFD_HOST_ONLY before including this header (and #undef it immediately after).
// Zero #define directives exist in this header.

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

#ifndef INK_CDFD_HOST_ONLY
#include "fused.hpp"
#include "multi.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::cdfd {

inline constexpr int E = 2304;
inline constexpr int COLS = 2 * E;                        // 4608
inline constexpr int ROWS = 64;                           // gate_rank
inline constexpr int M_MIN = 2;                           // DF2 multi-row lower bound
inline constexpr int M_MAX = 8;                           // DF2 multi-row upper bound
inline constexpr int W_MIN = 9;                           // Wide batch lower bound
inline constexpr int W_MAX = 32;                          // Wide batch upper bound
inline constexpr int WG_THREADS = 256;                    // ops::OPS_WG
inline constexpr int SG_SIZE = 16;                        // ink::SG
inline constexpr int NSG = WG_THREADS / SG_SIZE;          // 16
inline constexpr int NORM_MV = E / WG_THREADS;            // 9
inline constexpr int CHUNKS = COLS / 32;                  // 144
inline constexpr int CHUNKS_PER_LANE = CHUNKS / SG_SIZE;  // 9
inline constexpr int TOK_PER_WG_WIDE = 2;                 // TOK2
inline constexpr size_t ROW_BYTES_F32H = static_cast<size_t>(COLS) * sizeof(uint16_t); // 9216
inline constexpr size_t W_BYTES_F32H = static_cast<size_t>(ROWS) * ROW_BYTES_F32H;     // 589824
inline constexpr int SLM_X_FLOATS = COLS;                 // 4608 floats = 18,432 B per staged token
inline constexpr int SLM_X_VECS = SLM_X_FLOATS / 4;       // 1152 x 16B SlmF4 per staged token
inline constexpr int SLM_SC_TOK1_FLOATS = 2 * NSG;        // 32 floats = 128 B (Phase 1 norm ONLY)
inline constexpr int SLM_SC_TOK2_FLOATS = 4 * NSG;        // 64 floats = 256 B (disjoint t0 [0..31] & t1 [32..63])
inline constexpr int KIND_F32H = 15;                      // matches ink::K_F32H
inline constexpr uint32_t TYPE_F32 = 0u;                  // matches ink::G_F32
inline constexpr float DEFAULT_EPS = 1e-6f;
inline constexpr size_t ALIGN_FLOAT = alignof(float);
inline constexpr size_t ALIGN_W_F32H = 16;
inline constexpr int MAX_LD_Z = 1 << 24;

struct alignas(16) SlmF4 {
    float v[4];
};

static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "ink::cdfd::SlmF4 must be 16B aligned");
static_assert(std::is_standard_layout_v<SlmF4> && std::is_trivially_copyable_v<SlmF4>,
              "ink::cdfd::SlmF4 must be standard-layout and trivially copyable");
static_assert(E == NORM_MV * WG_THREADS && COLS == CHUNKS * 32 && CHUNKS == CHUNKS_PER_LANE * SG_SIZE,
              "ink::cdfd geometry mismatch");
static_assert(SLM_X_FLOATS == SLM_X_VECS * 4 && (SLM_X_FLOATS % 32) == 0,
              "ink::cdfd: SLM_X_FLOATS must preserve 32-bank layout across token slots");
static_assert(ROW_BYTES_F32H == 9216 && ROW_BYTES_F32H % ALIGN_W_F32H == 0,
              "ink::cdfd: K_F32H row stride mismatch");

// ---- pure layout & indexing helpers ----------------------------------------------------------------------------

constexpr bool direct_rwg_ok(int rwg) noexcept { return rwg == 16 || rwg == 32; }
template <int NM> constexpr int wide_rwg() noexcept { return NM == 3 ? 32 : 16; }
constexpr bool m_ntok_ok(int ntok) noexcept { return ntok >= M_MIN && ntok <= M_MAX; }
constexpr bool w_ntok_ok(int ntok) noexcept { return ntok >= W_MIN && ntok <= W_MAX; }
constexpr int wide_tok_groups(int ntok) noexcept { return (ntok + TOK_PER_WG_WIDE - 1) / TOK_PER_WG_WIDE; }
constexpr int wgs_per_mod_tok(int rwg) noexcept { return ROWS / rwg; }

constexpr int slm_tok1_bytes() noexcept {
    return SLM_X_VECS * static_cast<int>(sizeof(SlmF4)) + SLM_SC_TOK1_FLOATS * static_cast<int>(sizeof(float));
}
constexpr int slm_tok2_bytes() noexcept {
    return TOK_PER_WG_WIDE * SLM_X_VECS * static_cast<int>(sizeof(SlmF4)) +
           SLM_SC_TOK2_FLOATS * static_cast<int>(sizeof(float));
}
static_assert(slm_tok1_bytes() == 18560, "ink::cdfd TOK1 SLM must be 18,560 B (18.125 KiB)");
static_assert(slm_tok2_bytes() == 37120, "ink::cdfd TOK2 SLM must be 37,120 B (36.25 KiB)");

constexpr int slm_x_index(int idx) noexcept {
    const int c = idx >> 5, i = idx & 31, j = c >> 4, lane = c & 15, q4 = i >> 2, r4 = i & 3;
    return (j << 9) | (q4 << 6) | ((lane ^ q4) << 2) | r4;
}
constexpr int slm_x_vec_index(int j, int lane, int q4) noexcept {
    return ((j << 9) | (q4 << 6) | ((lane ^ q4) << 2)) >> 2;
}

// ---- shared host/device scalar arithmetic helpers --------------------------------------------------------------

#ifdef INK_CDFD_HOST_ONLY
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
inline float f32_from_bits(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline float f32_even_from_pair(uint32_t w) noexcept { return f32_from_bits(w << 16); }
inline float f32_odd_from_pair(uint32_t w) noexcept { return f32_from_bits(w & 0xFFFF0000u); }
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
inline float sqrt_f32(float x) noexcept { return sycl::sqrt(x); }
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

// ---- validation & immutable Plans ------------------------------------------------------------------------------

struct ModuleSpec {
    const float *a = nullptr;
    const float *b = nullptr;
    const uint8_t *W = nullptr;
    float *z = nullptr;
    int ld_z = ROWS;
};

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
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::cdfd::Plan: ") + msg);
}
inline size_t z_span_floats(int ntok, int ld_z) noexcept {
    return static_cast<size_t>(ntok - 1) * static_cast<size_t>(ld_z) + static_cast<size_t>(ROWS);
}

template <int NM>
inline std::array<ModuleSpec, NM> validate_modules(const std::array<ModuleInput, NM> &in, int ntok, float eps) {
    require(std::isfinite(eps) && eps >= 0.0f, "eps must be finite and non-negative");
    const size_t ab_need_floats = static_cast<size_t>(ntok) * static_cast<size_t>(E);
    const size_t ab_bytes = ab_need_floats * sizeof(float);
    constexpr size_t w_need = W_BYTES_F32H;

    std::array<ModuleSpec, NM> specs{};
    std::array<size_t, NM> z_bytes{};
    for (int m = 0; m < NM; ++m) {
        const ModuleInput &x = in[m];
        require(x.a != nullptr && x.b != nullptr && x.W != nullptr && x.z != nullptr, "null pointer");
        require(x.kind == KIND_F32H, "weight kind must be K_F32H");
        require(x.gtype == TYPE_F32, "weight tensor type must be G_F32");
        require(x.rows == ROWS && x.cols == COLS && x.rb == ROW_BYTES_F32H, "shape/stride must be 64x4608 rb=9216");
        require(x.ld_z >= ROWS && x.ld_z <= MAX_LD_Z, "ld_z out of range");
        const size_t z_need_floats = z_span_floats(ntok, x.ld_z);
        const size_t zb = z_need_floats * sizeof(float);
        require(x.a_floats >= ab_need_floats && x.b_floats >= ab_need_floats, "a/b capacity too small");
        require(x.w_bytes >= w_need, "W capacity too small");
        require(x.z_floats >= z_need_floats, "z capacity too small");
        require(aligned_ok(x.a, ALIGN_FLOAT) && aligned_ok(x.b, ALIGN_FLOAT) && aligned_ok(x.z, ALIGN_FLOAT),
                "a/b/z misaligned");
        require(aligned_ok(x.W, ALIGN_W_F32H), "W must be 16-byte aligned");
        require(range_ok(x.a, ab_bytes) && range_ok(x.b, ab_bytes) && range_ok(x.W, w_need) && range_ok(x.z, zb),
                "address range overflow");
        specs[m] = ModuleSpec{x.a, x.b, x.W, x.z, x.ld_z};
        z_bytes[m] = zb;
    }
    for (int i = 0; i < NM; ++i) {
        for (int j = i + 1; j < NM; ++j) {
            require(!ranges_overlap(specs[i].z, z_bytes[i], specs[j].z, z_bytes[j]), "z overlaps z");
        }
        for (int j = 0; j < NM; ++j) {
            require(!ranges_overlap(specs[i].z, z_bytes[i], specs[j].a, ab_bytes), "z overlaps a");
            require(!ranges_overlap(specs[i].z, z_bytes[i], specs[j].b, ab_bytes), "z overlaps b");
            require(!ranges_overlap(specs[i].z, z_bytes[i], specs[j].W, w_need), "z overlaps W");
        }
    }
    return specs;
}

} // namespace detail

// Plan for DF2 Direct-Row TOK1 (M in [2, 8], RWG in {16, 32})
template <int NM>
class DirectMPlan {
    static_assert(NM == 1 || NM == 3, "ink::cdfd::DirectMPlan: NM must be 1 or 3");

public:
    DirectMPlan() = delete;
    DirectMPlan(const DirectMPlan &) = default;
    DirectMPlan(DirectMPlan &&) = default;
    DirectMPlan &operator=(const DirectMPlan &) = delete;
    DirectMPlan &operator=(DirectMPlan &&) = delete;

    static DirectMPlan make(const std::array<ModuleInput, NM> &in, int ntok, int rwg = 16, float eps = DEFAULT_EPS) {
        detail::require(m_ntok_ok(ntok), "DirectMPlan: ntok must be in [2, 8]");
        detail::require(direct_rwg_ok(rwg), "DirectMPlan: rwg must be 16 or 32");
        auto specs = detail::validate_modules<NM>(in, ntok, eps);
        return DirectMPlan(specs, ntok, rwg, eps);
    }

    int nm() const noexcept { return NM; }
    int ntok() const noexcept { return ntok_; }
    int rwg() const noexcept { return rwg_; }
    float eps() const noexcept { return eps_; }
    const ModuleSpec &mod(int m) const noexcept { return mods_[m]; }
    const std::array<ModuleSpec, NM> &mods() const noexcept { return mods_; }
    bool valid() const noexcept { return valid_; }

private:
    std::array<ModuleSpec, NM> mods_{};
    int ntok_ = 0;
    int rwg_ = 16;
    float eps_ = DEFAULT_EPS;
    bool valid_ = false;
    DirectMPlan(const std::array<ModuleSpec, NM> &m, int ntok, int rwg, float eps) noexcept
        : mods_(m), ntok_(ntok), rwg_(rwg), eps_(eps), valid_(true) {}
};

// Plan for Wide 3-Barrier TOK2 (W in [9, 32], RWG = 32 for NM=3, RWG = 16 for NM=1)
template <int NM>
class WidePlan {
    static_assert(NM == 1 || NM == 3, "ink::cdfd::WidePlan: NM must be 1 or 3");

public:
    static constexpr int RWG = wide_rwg<NM>();

    WidePlan() = delete;
    WidePlan(const WidePlan &) = default;
    WidePlan(WidePlan &&) = default;
    WidePlan &operator=(const WidePlan &) = delete;
    WidePlan &operator=(WidePlan &&) = delete;

    static WidePlan make(const std::array<ModuleInput, NM> &in, int ntok, float eps = DEFAULT_EPS) {
        detail::require(w_ntok_ok(ntok), "WidePlan: ntok must be in [9, 32]");
        auto specs = detail::validate_modules<NM>(in, ntok, eps);
        return WidePlan(specs, ntok, eps);
    }

    int nm() const noexcept { return NM; }
    int ntok() const noexcept { return ntok_; }
    int tok_groups() const noexcept { return wide_tok_groups(ntok_); }
    float eps() const noexcept { return eps_; }
    const ModuleSpec &mod(int m) const noexcept { return mods_[m]; }
    const std::array<ModuleSpec, NM> &mods() const noexcept { return mods_; }
    bool valid() const noexcept { return valid_; }

private:
    std::array<ModuleSpec, NM> mods_{};
    int ntok_ = 0;
    float eps_ = DEFAULT_EPS;
    bool valid_ = false;
    WidePlan(const std::array<ModuleSpec, NM> &m, int ntok, float eps) noexcept
        : mods_(m), ntok_(ntok), eps_(eps), valid_(true) {}
};

// ---- host-executable reference models --------------------------------------------------------------------------

inline void stage_token_host(const float *a_tok, const float *b_tok, float eps,
                             SlmF4 *slm_x_dst, float *slm_sc_dst) noexcept {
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
        slm_sc_dst[sid] = sa[0];
        slm_sc_dst[NSG + sid] = sb[0];
    }
    const float scale_a = rms_inv_scale(fold_16(&slm_sc_dst[0]), eps);
    const float scale_b = rms_inv_scale(fold_16(&slm_sc_dst[NSG]), eps);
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

template <int NM>
inline void eval_direct_m_host(const DirectMPlan<NM> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::cdfd::eval_direct_m_host: invalid plan");
    const int ntok = plan.ntok();
    const int rwg = plan.rwg();
    const int rp = rwg / NSG;
    const int nwg = wgs_per_mod_tok(rwg);
    const float eps = plan.eps();
    const float poison = f32_from_bits(0x7fc0deadU);
    const SlmF4 vpoison{{poison, poison, poison, poison}};

    for (int m = 0; m < NM; ++m) {
        const ModuleSpec &ms = plan.mod(m);
        for (int t0 = 0; t0 < ntok; ++t0) {
            for (int g = 0; g < nwg; ++g) {
                const int r0 = g * rwg;
                alignas(16) std::array<SlmF4, SLM_X_VECS> slm_x{};
                slm_x.fill(vpoison);
                std::array<float, SLM_SC_TOK1_FLOATS> slm_sc{};
                slm_sc.fill(poison);

                stage_token_host(ms.a + static_cast<size_t>(t0) * E, ms.b + static_cast<size_t>(t0) * E,
                                 eps, slm_x.data(), slm_sc.data());

                for (int sid = 0; sid < NSG; ++sid) {
                    for (int p = 0; p < rp; ++p) {
                        const int r = r0 + p * NSG + sid;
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
                                                           slm_x[slm_x_vec_index(j, lane, 2 * q)],
                                                           slm_x[slm_x_vec_index(j, lane, 2 * q + 1)]);
                                }
                                acc[lane] = add_f32(acc[lane], s);
                            }
                        }
                        sg_xor_butterfly_16(acc);
                        ms.z[static_cast<size_t>(t0) * static_cast<size_t>(ms.ld_z) + static_cast<size_t>(r)] = acc[0];
                    }
                }
            }
        }
    }
}

template <int NM>
inline void eval_wide_host(const WidePlan<NM> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::cdfd::eval_wide_host: invalid plan");
    constexpr int RWG = WidePlan<NM>::RWG;
    constexpr int RP = RWG / NSG;
    const int ntok = plan.ntok();
    const int ntgs = plan.tok_groups();
    constexpr int nwg = wgs_per_mod_tok(RWG);
    const float eps = plan.eps();
    const float poison = f32_from_bits(0x7fc0deadU);
    const SlmF4 vpoison{{poison, poison, poison, poison}};

    for (int m = 0; m < NM; ++m) {
        const ModuleSpec &ms = plan.mod(m);
        for (int tg = 0; tg < ntgs; ++tg) {
            const int t0 = 2 * tg;
            const int live = (ntok - t0 < 2) ? 1 : 2;
            for (int g = 0; g < nwg; ++g) {
                const int r0 = g * RWG;
                alignas(16) std::array<SlmF4, 2 * SLM_X_VECS> slm_x{};
                slm_x.fill(vpoison);
                std::array<float, SLM_SC_TOK2_FLOATS> slm_sc{};
                slm_sc.fill(poison);

                for (int tk = 0; tk < live; ++tk) {
                    stage_token_host(ms.a + static_cast<size_t>(t0 + tk) * E,
                                     ms.b + static_cast<size_t>(t0 + tk) * E,
                                     eps, slm_x.data() + tk * SLM_X_VECS,
                                     slm_sc.data() + tk * (2 * NSG));
                }

                for (int sid = 0; sid < NSG; ++sid) {
                    for (int p = 0; p < RP; ++p) {
                        const int r = r0 + p * NSG + sid;
                        const uint8_t *w_row = ms.W + static_cast<size_t>(r) * ROW_BYTES_F32H;
                        float acc[2][SG_SIZE]{};
                        for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                            for (int lane = 0; lane < SG_SIZE; ++lane) {
                                const int c = (j << 4) | lane;
                                const uint8_t *wp = w_row + static_cast<size_t>(16 * c) * sizeof(uint32_t);
                                float s[2] = {0.0f, 0.0f};
                                for (int q = 0; q < 4; ++q) {
                                    uint32_t v[4];
                                    std::memcpy(v, wp + static_cast<size_t>(4 * q) * sizeof(uint32_t), sizeof(v));
                                    const int i0 = slm_x_vec_index(j, lane, 2 * q);
                                    const int i1 = slm_x_vec_index(j, lane, 2 * q + 1);
                                    for (int tk = 0; tk < live; ++tk) {
                                        s[tk] = k_f32h_word4_accum(s[tk], v[0], v[1], v[2], v[3],
                                                                   slm_x[tk * SLM_X_VECS + i0],
                                                                   slm_x[tk * SLM_X_VECS + i1]);
                                    }
                                }
                                for (int tk = 0; tk < live; ++tk) acc[tk][lane] = add_f32(acc[tk][lane], s[tk]);
                            }
                        }
                        for (int tk = 0; tk < live; ++tk) {
                            sg_xor_butterfly_16(acc[tk]);
                            ms.z[static_cast<size_t>(t0 + tk) * static_cast<size_t>(ms.ld_z) + static_cast<size_t>(r)] =
                                acc[tk][0];
                        }
                    }
                }
            }
        }
    }
}

// ---- SYCL device kernels ---------------------------------------------------------------------------------------
#ifndef INK_CDFD_HOST_ONLY

static_assert(KIND_F32H == K_F32H && TYPE_F32 == G_F32 && SG_SIZE == SG && WG_THREADS == ops::OPS_WG,
              "ink::cdfd constant mismatch");

inline ModuleInput from_wview(const WView &w,
                              const float *a, size_t a_floats,
                              const float *b, size_t b_floats,
                              size_t w_bytes,
                              float *z, size_t z_floats,
                              int ld_z) {
    detail::require(w.t != nullptr, "WView has null tensor");
    detail::require(w.t->n_dims == 2 && w.t->ne.size() == 4 &&
                    w.t->ne[0] == static_cast<int64_t>(COLS) &&
                    w.t->ne[1] == static_cast<int64_t>(ROWS) &&
                    w.t->ne[2] == 1 && w.t->ne[3] == 1 &&
                    w.t->rows() == static_cast<int64_t>(ROWS) &&
                    w.t->bytes == static_cast<uint64_t>(ROWS) * static_cast<uint64_t>(COLS) * sizeof(float),
                    "WView must be 2D F32 [4608, 64, 1, 1]");
    ModuleInput mi{};
    mi.a = a; mi.b = b; mi.W = w.p; mi.z = z;
    mi.rb = w.rb; mi.rows = ROWS; mi.cols = COLS;
    mi.kind = w.kind; mi.gtype = w.t->type; mi.ld_z = ld_z;
    mi.a_floats = a_floats; mi.b_floats = b_floats; mi.w_bytes = w_bytes; mi.z_floats = z_floats;
    return mi;
}

// Flat scalar module holder (zero C-array / std::array indexing on device -> 0 B priv, minimal indirect_stateless).
template <int NM>
struct FlatMods;

template <>
struct FlatMods<1> {
    const float *a0;
    const float *b0;
    const uint8_t *W0;
    float *z0;
    int ld_z0;

    static FlatMods<1> from(const std::array<ModuleSpec, 1> &m) noexcept {
        return FlatMods<1>{m[0].a, m[0].b, m[0].W, m[0].z, m[0].ld_z};
    }

    void select(int, const float *&a, const float *&b, const uint8_t *&W, float *&z, size_t &ld_z) const noexcept {
        a = gptr(a0);
        b = gptr(b0);
        W = gptr(W0);
        z = gptr(z0);
        ld_z = static_cast<size_t>(ld_z0);
    }
};

template <>
struct FlatMods<3> {
    const float *a0, *a1, *a2;
    const float *b0, *b1, *b2;
    const uint8_t *W0, *W1, *W2;
    float *z0, *z1, *z2;
    int ld_z0, ld_z1, ld_z2;

    static FlatMods<3> from(const std::array<ModuleSpec, 3> &m) noexcept {
        return FlatMods<3>{m[0].a, m[1].a, m[2].a,
                           m[0].b, m[1].b, m[2].b,
                           m[0].W, m[1].W, m[2].W,
                           m[0].z, m[1].z, m[2].z,
                           m[0].ld_z, m[1].ld_z, m[2].ld_z};
    }

    void select(int m_idx, const float *&a, const float *&b, const uint8_t *&W, float *&z, size_t &ld_z) const noexcept {
        a = gptr(m_idx == 1 ? a1 : (m_idx == 2 ? a2 : a0));
        b = gptr(m_idx == 1 ? b1 : (m_idx == 2 ? b2 : b0));
        W = gptr(m_idx == 1 ? W1 : (m_idx == 2 ? W2 : W0));
        z = gptr(m_idx == 1 ? z1 : (m_idx == 2 ? z2 : z0));
        ld_z = static_cast<size_t>(m_idx == 1 ? ld_z1 : (m_idx == 2 ? ld_z2 : ld_z0));
    }
};

// 1) DF2 Direct-Row 2-Barrier TOK1 Kernel: CtlDownFusedMDirectK<RWG, NM> (<16, 3> and <16, 1>)
template <int RWG, int NM>
struct CtlDownFusedMDirectK {
    static_assert(direct_rwg_ok(RWG), "CtlDownFusedMDirectK: RWG must be 16 or 32");
    static_assert(NM == 1 || NM == 3, "CtlDownFusedMDirectK: NM must be 1 or 3");

    FlatMods<NM> mods;
    float eps;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        constexpr int RP = RWG / NSG;
        using U4 = sycl::vec<uint32_t, 4>;

        const int m_idx = static_cast<int>(it.get_group(0));
        const int t0 = static_cast<int>(it.get_group(1));
        const int wg_row_blk = static_cast<int>(it.get_group(2));
        const int l = static_cast<int>(it.get_local_id(2));
        auto sg = it.get_sub_group();
        const int sid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float *a = nullptr;
        const float *b = nullptr;
        const uint8_t *W = nullptr;
        float *z = nullptr;
        size_t ld_z = 0;
        mods.select(m_idx, a, b, W, z, ld_z);

        // Phase 1: exact 9-value-per-lane RMS norm into slm_x[0..1151] (2 barriers total).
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
            it.barrier(sycl::access::fence_space::local_space); // Barrier #1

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
            it.barrier(sycl::access::fence_space::local_space); // Barrier #2
        }

        // Phase 2/3 fused: 1 SG16 owns 1 complete row (or RP rows), direct register fold, ZERO slm_sc, ZERO Barrier #3.
        const int r0 = wg_row_blk * RWG;
        for (int p = 0; p < RP; ++p) {
            const int r = r0 + p * NSG + sid;
            const uint32_t *w_row = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r) * ROW_BYTES_F32H);
            float acc = 0.0f;
            for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                const int c = (j << 4) | lane;
                const uint32_t *wr = w_row + 16 * c;
                float s = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    U4 v;
                    std::memcpy(&v, wr + 4 * q, sizeof(v));
                    const SlmF4 x0 = slm_x[slm_x_vec_index(j, lane, 2 * q)];
                    const SlmF4 x1 = slm_x[slm_x_vec_index(j, lane, 2 * q + 1)];
                    s = k_f32h_word4_accum(s, v[0], v[1], v[2], v[3], x0, x1);
                }
                acc += s;
            }
            const float out_v = sg_sum(sg, acc);
            if (lane == 0) z[static_cast<size_t>(t0) * ld_z + static_cast<size_t>(r)] = out_v;
        }
    }
};

// 2) Wide 3-Barrier TOK2 Kernel: CtlDownWideTok2DirectK<RWG, NM> (<32, 3> and <16, 1>)
//    Overlaps t0 SLM writes with t1 global loads in-place (reusing av[9]/bv[9], disjoint slm_sc[0..31] vs [32..63]).
template <int RWG, int NM>
struct CtlDownWideTok2DirectK {
    static_assert((NM == 3 && RWG == 32) || (NM == 1 && RWG == 16),
                  "CtlDownWideTok2DirectK: instantiates ONLY <32, 3> and <16, 1>");

    FlatMods<NM> mods;
    int ntok;
    float eps;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        constexpr int RP = RWG / NSG;
        using U4 = sycl::vec<uint32_t, 4>;

        const int m_idx = static_cast<int>(it.get_group(0));
        const int tg_idx = static_cast<int>(it.get_group(1));
        const int wg_row_blk = static_cast<int>(it.get_group(2));
        const int l = static_cast<int>(it.get_local_id(2));
        auto sg = it.get_sub_group();
        const int sid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float *a = nullptr;
        const float *b = nullptr;
        const uint8_t *W = nullptr;
        float *z = nullptr;
        size_t ld_z = 0;
        mods.select(m_idx, a, b, W, z, ld_z);

        const int t0 = 2 * tg_idx;
        const bool has_t1 = (t0 + 1 < ntok); // WG-uniform

        // Phase 1 (3 barriers when has_t1, 2 barriers on odd tail token):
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
            float sa0 = 0.0f, sb0 = 0.0f;
#pragma unroll
            for (int u = 0; u < NORM_MV; ++u) {
                sa0 = mac_f32(sa0, av[u], av[u]);
                sb0 = mac_f32(sb0, bv[u], bv[u]);
            }
            sa0 = sg_sum(sg, sa0);
            sb0 = sg_sum(sg, sb0);
            if (lane == 0) {
                slm_sc[sid] = sa0;
                slm_sc[NSG + sid] = sb0;
            }
            it.barrier(sycl::access::fence_space::local_space); // Barrier #1: slm_sc[0..31] ready

            float tota0 = 0.0f, totb0 = 0.0f;
#pragma unroll
            for (int i = 0; i < NSG; ++i) {
                tota0 += slm_sc[i];
                totb0 += slm_sc[NSG + i];
            }
            const float scale_a0 = rms_inv_scale(tota0, eps);
            const float scale_b0 = rms_inv_scale(totb0, eps);

            if (has_t1) {
                const float *at1 = a + static_cast<size_t>(t0 + 1) * static_cast<size_t>(E);
                const float *bt1 = b + static_cast<size_t>(t0 + 1) * static_cast<size_t>(E);
                // Interleave t0 SLM writes with t1 global loads in-place (reuses av[u], bv[u]: 0 extra GRFs).
#pragma unroll
                for (int u = 0; u < NORM_MV; ++u) {
                    const int i0 = l + WG_THREADS * u;
                    const int p0 = slm_x_index(i0);
                    const int p1 = slm_x_index(E + i0);
                    slm_x[p0 >> 2].v[p0 & 3] = av[u] * scale_a0;
                    slm_x[p1 >> 2].v[p1 & 3] = bv[u] * scale_b0;
                    av[u] = at1[i0];
                    bv[u] = bt1[i0];
                }
                float sa1 = 0.0f, sb1 = 0.0f;
#pragma unroll
                for (int u = 0; u < NORM_MV; ++u) {
                    sa1 = mac_f32(sa1, av[u], av[u]);
                    sb1 = mac_f32(sb1, bv[u], bv[u]);
                }
                sa1 = sg_sum(sg, sa1);
                sb1 = sg_sum(sg, sb1);
                if (lane == 0) {
                    slm_sc[2 * NSG + sid] = sa1;
                    slm_sc[3 * NSG + sid] = sb1;
                }
                it.barrier(sycl::access::fence_space::local_space); // Barrier #2: slm_sc[32..63] & slm_x[0..1151] ready

                float tota1 = 0.0f, totb1 = 0.0f;
#pragma unroll
                for (int i = 0; i < NSG; ++i) {
                    tota1 += slm_sc[2 * NSG + i];
                    totb1 += slm_sc[3 * NSG + i];
                }
                const float scale_a1 = rms_inv_scale(tota1, eps);
                const float scale_b1 = rms_inv_scale(totb1, eps);
#pragma unroll
                for (int u = 0; u < NORM_MV; ++u) {
                    const int i0 = l + WG_THREADS * u;
                    const int p0 = slm_x_index(i0);
                    const int p1 = slm_x_index(E + i0);
                    slm_x[SLM_X_VECS + (p0 >> 2)].v[p0 & 3] = av[u] * scale_a1;
                    slm_x[SLM_X_VECS + (p1 >> 2)].v[p1 & 3] = bv[u] * scale_b1;
                }
                it.barrier(sycl::access::fence_space::local_space); // Barrier #3: slm_x[1152..2303] ready
            } else {
#pragma unroll
                for (int u = 0; u < NORM_MV; ++u) {
                    const int i0 = l + WG_THREADS * u;
                    const int p0 = slm_x_index(i0);
                    const int p1 = slm_x_index(E + i0);
                    slm_x[p0 >> 2].v[p0 & 3] = av[u] * scale_a0;
                    slm_x[p1 >> 2].v[p1 & 3] = bv[u] * scale_b0;
                }
                it.barrier(sycl::access::fence_space::local_space); // Barrier #2: slm_x[0..1151] ready
            }
        }

        const int r0 = wg_row_blk * RWG;
        auto run_rows = [&]<int LIVE>() {
#pragma unroll 1
            for (int p = 0; p < RP; ++p) {
                const int r = r0 + p * NSG + sid;
                const uint32_t *w_row = reinterpret_cast<const uint32_t *>(W + static_cast<size_t>(r) * ROW_BYTES_F32H);
                float acc[LIVE];
#pragma unroll
                for (int tk = 0; tk < LIVE; ++tk) acc[tk] = 0.0f;
                for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                    const int c = (j << 4) | lane;
                    const uint32_t *wr = w_row + 16 * c;
                    float s[LIVE];
#pragma unroll
                    for (int tk = 0; tk < LIVE; ++tk) s[tk] = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        U4 v;
                    std::memcpy(&v, wr + 4 * q, sizeof(v));
                        const int i0 = slm_x_vec_index(j, lane, 2 * q);
                        const int i1 = slm_x_vec_index(j, lane, 2 * q + 1);
#pragma unroll
                        for (int tk = 0; tk < LIVE; ++tk) {
                            const SlmF4 x0 = slm_x[tk * SLM_X_VECS + i0];
                            const SlmF4 x1 = slm_x[tk * SLM_X_VECS + i1];
                            s[tk] = k_f32h_word4_accum(s[tk], v[0], v[1], v[2], v[3], x0, x1);
                        }
                    }
#pragma unroll
                    for (int tk = 0; tk < LIVE; ++tk) acc[tk] += s[tk];
                }
#pragma unroll
                for (int tk = 0; tk < LIVE; ++tk) {
                    const float out_v = sg_sum(sg, acc[tk]);
                    if (lane == 0) z[static_cast<size_t>(t0 + tk) * ld_z + static_cast<size_t>(r)] = out_v;
                }
            }
        };

        if (has_t1) run_rows.template operator()<2>();
        else run_rows.template operator()<1>();
    }
};

template <int RWG, int NM>
inline sycl::event launch_direct_m(sycl::queue &q, const DirectMPlan<NM> &plan) {
    static_assert(direct_rwg_ok(RWG), "cdfd::launch_direct_m: RWG must be 16 or 32");
    static_assert(NM == 1 || NM == 3, "cdfd::launch_direct_m: NM must be 1 or 3");
    detail::require(plan.valid(), "launch_direct_m: invalid plan");
    detail::require(plan.rwg() == RWG, "launch_direct_m: plan.rwg() disagrees with template RWG");

    const size_t ntok_u = static_cast<size_t>(plan.ntok());
    constexpr size_t nwgm = static_cast<size_t>(wgs_per_mod_tok(RWG));
    const sycl::nd_range<3> nr(
        sycl::range<3>(static_cast<size_t>(NM), ntok_u, nwgm * static_cast<size_t>(WG_THREADS)),
        sycl::range<3>(1, 1, static_cast<size_t>(WG_THREADS)));
    const FlatMods<NM> fm = FlatMods<NM>::from(plan.mods());
    const float eps = plan.eps();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(static_cast<size_t>(SLM_X_VECS), h);
        sycl::local_accessor<float, 1> slm_sc(static_cast<size_t>(SLM_SC_TOK1_FLOATS), h);
        h.parallel_for(nr, CtlDownFusedMDirectK<RWG, NM>{fm, eps, slm_x, slm_sc});
    });
}

template <int NM>
inline sycl::event launch_wide_tok2_3bar(sycl::queue &q, const WidePlan<NM> &plan) {
    static_assert(NM == 1 || NM == 3, "cdfd::launch_wide_tok2_3bar: NM must be 1 or 3");
    detail::require(plan.valid(), "launch_wide_tok2_3bar: invalid plan");

    constexpr int RWG = WidePlan<NM>::RWG;
    const size_t ntgs = static_cast<size_t>(plan.tok_groups());
    constexpr size_t nwgm = static_cast<size_t>(wgs_per_mod_tok(RWG));
    const sycl::nd_range<3> nr(
        sycl::range<3>(static_cast<size_t>(NM), ntgs, nwgm * static_cast<size_t>(WG_THREADS)),
        sycl::range<3>(1, 1, static_cast<size_t>(WG_THREADS)));
    const FlatMods<NM> fm = FlatMods<NM>::from(plan.mods());
    const int ntok = plan.ntok();
    const float eps = plan.eps();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(static_cast<size_t>(TOK_PER_WG_WIDE * SLM_X_VECS), h);
        sycl::local_accessor<float, 1> slm_sc(static_cast<size_t>(SLM_SC_TOK2_FLOATS), h);
        h.parallel_for(nr, CtlDownWideTok2DirectK<RWG, NM>{fm, ntok, eps, slm_x, slm_sc});
    });
}

#endif // INK_CDFD_HOST_ONLY

} // namespace ink::cdfd
