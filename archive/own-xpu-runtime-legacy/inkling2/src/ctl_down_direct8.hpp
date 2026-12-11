#pragma once
// ctl_down_direct8.hpp: Mega-Win #61 Track D Lever #61D-2a (ink::cdfd8)
//
// Zero-spill, grf_size<128>, 0-extra-VRAM, 0-ULP 2-barrier direct-row fused loop-control down-projection kernels:
//   - CtlDownDirect8K<RWG, NM, RELOAD_L1>:
//       * RWG = 8 (WG = 128, 8 SG16s/WG, 2 virtual RMS SGs/SG, 8*M WGs for NM=1, 24*M WGs for NM=3)
//         - 2 barriers total (eliminates Barrier #3 & Phase-2->3 slm_sc staging; 18,560 B = 18.125 KiB SLM).
//         - NM=1 (ctl_down_fused1, M=2..8): 16..64 WGs (2x WGs of killed <16,1>, 100% 32-core fill at M>=4).
//         - NM=3 (ctl_down_fused3, M=2..4): 48..96 WGs (same WG count as cdfm<8,3>, 3->2 barriers, 0 slm_sc staging).
//       * RWG = 4 (WG = 64, 4 SG16s/WG, 4 virtual RMS SGs/SG, 16*M WGs for NM=1):
//         - RELOAD_L1=false: holds 4x9 av/bv in regs across Barrier #1 (test .ze_info for 0 B spill).
//         - RELOAD_L1=true:  streams 1 virtual SG at a time in Phase 1a (18 floats live), reloads L1-hot a/b in Phase 1b.
//
// Bit-exactness contract (BOTH FMA and -DINK_NO_FMA, 0 differing uint32_t words including -0.0f, subnormals, cancellation):
//   - Virtual RMS subgroups vsid = sid + v * NSG_WG (v = 0..V-1) execute bit-identical l_v = vsid*16 + lane strided
//     mac(sa, av[u], av[u]), SG16 XOR butterfly sg_sum, ascending i = 0..15 slm_sc fold, rms_inv_scale, and SlmF4 staging.
//   - Phase 2/3 executes bit-identical 1-SG16-per-row k_f32h_word4_accum, ascending j = 0..8 add, and sg_sum.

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

#ifndef INK_CDFD8_HOST_ONLY
#include "fused.hpp"
#include "multi.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::cdfd8 {

inline constexpr int E = 2304;
inline constexpr int COLS = 2 * E;                        // 4608
inline constexpr int ROWS = 64;                           // gate_rank
inline constexpr int M_MIN = 1;                           // allow M=1..8 for full sweep
inline constexpr int M_MAX = 8;
inline constexpr int NORM_WG = 256;                       // ops::OPS_WG logical RMS lanes
inline constexpr int SG_SIZE = 16;                        // ink::SG
inline constexpr int NORM_NSG = NORM_WG / SG_SIZE;        // 16 virtual RMS subgroups
inline constexpr int NORM_MV = E / NORM_WG;               // 9
inline constexpr int CHUNKS = COLS / 32;                  // 144
inline constexpr int CHUNKS_PER_LANE = CHUNKS / SG_SIZE;  // 9
inline constexpr size_t ROW_BYTES_F32H = static_cast<size_t>(COLS) * sizeof(uint16_t); // 9216
inline constexpr size_t W_BYTES_F32H = static_cast<size_t>(ROWS) * ROW_BYTES_F32H;     // 589824
inline constexpr int SLM_X_FLOATS = COLS;                 // 4608 floats = 18,432 B
inline constexpr int SLM_X_VECS = SLM_X_FLOATS / 4;       // 1152 x 16B SlmF4
inline constexpr int SLM_SC_FLOATS = 2 * NORM_NSG;        // 32 floats = 128 B
inline constexpr int KIND_F32H = 15;                      // matches ink::K_F32H
inline constexpr uint32_t TYPE_F32 = 0u;                  // matches ink::G_F32
inline constexpr float DEFAULT_EPS = 1e-6f;
inline constexpr size_t ALIGN_FLOAT = alignof(float);
inline constexpr size_t ALIGN_W_F32H = 16;
inline constexpr int MAX_LD_Z = 1 << 24;

struct alignas(16) SlmF4 {
    float v[4];
};

static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "ink::cdfd8::SlmF4 must be 16B aligned");
static_assert(std::is_standard_layout_v<SlmF4> && std::is_trivially_copyable_v<SlmF4>,
              "ink::cdfd8::SlmF4 must be standard-layout and trivially copyable");
static_assert(E == NORM_MV * NORM_WG && COLS == CHUNKS * 32 && CHUNKS == CHUNKS_PER_LANE * SG_SIZE,
              "ink::cdfd8 geometry mismatch");
static_assert(SLM_X_FLOATS == SLM_X_VECS * 4 && (SLM_X_FLOATS % 32) == 0,
              "ink::cdfd8 SLM_X_FLOATS alignment mismatch");

constexpr bool rwg_ok(int rwg) noexcept { return rwg == 4 || rwg == 8; }
constexpr bool ntok_ok(int ntok) noexcept { return ntok >= M_MIN && ntok <= M_MAX; }
constexpr int wg_threads(int rwg) noexcept { return rwg * SG_SIZE; }
constexpr int wgs_per_mod_tok(int rwg) noexcept { return ROWS / rwg; }
constexpr int slm_bytes() noexcept {
    return SLM_X_VECS * static_cast<int>(sizeof(SlmF4)) + SLM_SC_FLOATS * static_cast<int>(sizeof(float));
}
static_assert(slm_bytes() == 18560, "ink::cdfd8 SLM must be 18,560 B (18.125 KiB)");

constexpr int slm_x_index(int idx) noexcept {
    const int c = idx >> 5, i = idx & 31, j = c >> 4, lane = c & 15, q4 = i >> 2, r4 = i & 3;
    return (j << 9) | (q4 << 6) | ((lane ^ q4) << 2) | r4;
}
constexpr int slm_x_vec_index(int j, int lane, int q4) noexcept {
    return ((j << 9) | (q4 << 6) | ((lane ^ q4) << 2)) >> 2;
}

#ifdef INK_CDFD8_HOST_ONLY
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

inline float fold_16(const float s[NORM_NSG]) noexcept {
    float t = 0.0f;
    for (int i = 0; i < NORM_NSG; ++i) t = add_f32(t, s[i]);
    return t;
}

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
    if (!cond) throw std::invalid_argument(std::string("ink::cdfd8::Plan: ") + msg);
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

template <int NM>
class Direct8Plan {
    static_assert(NM == 1 || NM == 3, "ink::cdfd8::Direct8Plan: NM must be 1 or 3");

public:
    Direct8Plan() = delete;
    Direct8Plan(const Direct8Plan &) = default;
    Direct8Plan(Direct8Plan &&) = default;
    Direct8Plan &operator=(const Direct8Plan &) = delete;
    Direct8Plan &operator=(Direct8Plan &&) = delete;

    static Direct8Plan make(const std::array<ModuleInput, NM> &in, int ntok, int rwg = 8, float eps = DEFAULT_EPS) {
        detail::require(ntok_ok(ntok), "Direct8Plan: ntok must be in [1, 8]");
        detail::require(rwg_ok(rwg), "Direct8Plan: rwg must be 4 or 8");
        auto specs = detail::validate_modules<NM>(in, ntok, eps);
        return Direct8Plan(specs, ntok, rwg, eps);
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
    int rwg_ = 8;
    float eps_ = DEFAULT_EPS;
    bool valid_ = false;
    Direct8Plan(const std::array<ModuleSpec, NM> &m, int ntok, int rwg, float eps) noexcept
        : mods_(m), ntok_(ntok), rwg_(rwg), eps_(eps), valid_(true) {}
};

// ---- host reference model --------------------------------------------------------------------------------------

inline void stage_token_host_virtual(const float *a_tok, const float *b_tok, int rwg, float eps,
                                     SlmF4 *slm_x_dst, float *slm_sc_dst) noexcept {
    const int nsg_wg = rwg;
    const int vcount = NORM_NSG / nsg_wg;
    float av[NORM_WG][NORM_MV];
    float bv[NORM_WG][NORM_MV];
    for (int sid = 0; sid < nsg_wg; ++sid) {
        for (int v = 0; v < vcount; ++v) {
            const int vsid = sid + v * nsg_wg;
            float sa[SG_SIZE], sb[SG_SIZE];
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int lv = vsid * SG_SIZE + lane;
                float fa = 0.0f, fb = 0.0f;
                for (int u = 0; u < NORM_MV; ++u) {
                    const int idx = lv + NORM_WG * u;
                    av[lv][u] = a_tok[idx];
                    bv[lv][u] = b_tok[idx];
                    fa = mac_f32(fa, av[lv][u], av[lv][u]);
                    fb = mac_f32(fb, bv[lv][u], bv[lv][u]);
                }
                sa[lane] = fa;
                sb[lane] = fb;
            }
            sg_xor_butterfly_16(sa);
            sg_xor_butterfly_16(sb);
            slm_sc_dst[vsid] = sa[0];
            slm_sc_dst[NORM_NSG + vsid] = sb[0];
        }
    }
    const float scale_a = rms_inv_scale(fold_16(&slm_sc_dst[0]), eps);
    const float scale_b = rms_inv_scale(fold_16(&slm_sc_dst[NORM_NSG]), eps);
    for (int sid = 0; sid < nsg_wg; ++sid) {
        for (int v = 0; v < vcount; ++v) {
            const int vsid = sid + v * nsg_wg;
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int lv = vsid * SG_SIZE + lane;
                for (int u = 0; u < NORM_MV; ++u) {
                    const int i0 = lv + NORM_WG * u;
                    const int p0 = slm_x_index(i0);
                    const int p1 = slm_x_index(E + i0);
                    slm_x_dst[p0 >> 2].v[p0 & 3] = mul_f32(av[lv][u], scale_a);
                    slm_x_dst[p1 >> 2].v[p1 & 3] = mul_f32(bv[lv][u], scale_b);
                }
            }
        }
    }
}

template <int NM>
inline void eval_direct8_host(const Direct8Plan<NM> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::cdfd8::eval_direct8_host: invalid plan");
    const int ntok = plan.ntok();
    const int rwg = plan.rwg();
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
                std::array<float, SLM_SC_FLOATS> slm_sc{};
                slm_sc.fill(poison);

                stage_token_host_virtual(ms.a + static_cast<size_t>(t0) * E,
                                         ms.b + static_cast<size_t>(t0) * E,
                                         rwg, eps, slm_x.data(), slm_sc.data());

                for (int sid = 0; sid < rwg; ++sid) {
                    const int r = r0 + sid;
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

// ---- SYCL device kernels ---------------------------------------------------------------------------------------
#ifndef INK_CDFD8_HOST_ONLY

static_assert(KIND_F32H == K_F32H && TYPE_F32 == G_F32 && SG_SIZE == SG && NORM_WG == ops::OPS_WG,
              "ink::cdfd8 constant mismatch");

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
        a = gptr(a0); b = gptr(b0); W = gptr(W0); z = gptr(z0); ld_z = static_cast<size_t>(ld_z0);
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

template <int RWG, int NM, bool RELOAD_L1 = false>
struct CtlDownDirect8K {
    static_assert(rwg_ok(RWG), "CtlDownDirect8K: RWG must be 4 or 8");
    static_assert(NM == 1 || NM == 3, "CtlDownDirect8K: NM must be 1 or 3");

    FlatMods<NM> mods;
    float eps;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        constexpr int NSG_WG = RWG;                  // 8 (WG=128) or 4 (WG=64)
        constexpr int VCOUNT = NORM_NSG / NSG_WG;    // 2 (WG=128) or 4 (WG=64)
        using U4 = sycl::vec<uint32_t, 4>;

        const int m_idx = static_cast<int>(it.get_group(0));
        const int t0 = static_cast<int>(it.get_group(1));
        const int wg_row_blk = static_cast<int>(it.get_group(2));
        auto sg = it.get_sub_group();
        const int sid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const float *a = nullptr;
        const float *b = nullptr;
        const uint8_t *W = nullptr;
        float *z = nullptr;
        size_t ld_z = 0;
        mods.select(m_idx, a, b, W, z, ld_z);

        // Phase 1: exact 256-lane RMS norm mapped across NSG_WG SGs (VCOUNT virtual RMS SGs per SG), 2 barriers total.
        {
            const float *at0 = a + static_cast<size_t>(t0) * static_cast<size_t>(E);
            const float *bt0 = b + static_cast<size_t>(t0) * static_cast<size_t>(E);

            if constexpr (!RELOAD_L1) {
                float av[VCOUNT][NORM_MV];
                float bv[VCOUNT][NORM_MV];
#pragma unroll
                for (int v = 0; v < VCOUNT; ++v) {
                    const int vsid = sid + v * NSG_WG;
                    const int lv = vsid * SG_SIZE + lane;
                    float sa = 0.0f, sb = 0.0f;
#pragma unroll
                    for (int u = 0; u < NORM_MV; ++u) {
                        const int i0 = lv + NORM_WG * u;
                        const float fa = at0[i0];
                        const float fb = bt0[i0];
                        av[v][u] = fa;
                        bv[v][u] = fb;
                        sa = mac_f32(sa, fa, fa);
                        sb = mac_f32(sb, fb, fb);
                    }
                    sa = sg_sum(sg, sa);
                    sb = sg_sum(sg, sb);
                    if (lane == 0) {
                        slm_sc[vsid] = sa;
                        slm_sc[NORM_NSG + vsid] = sb;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space); // Barrier #1

                float tota = 0.0f, totb = 0.0f;
#pragma unroll
                for (int i = 0; i < NORM_NSG; ++i) {
                    tota += slm_sc[i];
                    totb += slm_sc[NORM_NSG + i];
                }
                const float scale_a = rms_inv_scale(tota, eps);
                const float scale_b = rms_inv_scale(totb, eps);
#pragma unroll
                for (int v = 0; v < VCOUNT; ++v) {
                    const int vsid = sid + v * NSG_WG;
                    const int lv = vsid * SG_SIZE + lane;
#pragma unroll
                    for (int u = 0; u < NORM_MV; ++u) {
                        const int i0 = lv + NORM_WG * u;
                        const int p0 = slm_x_index(i0);
                        const int p1 = slm_x_index(E + i0);
                        slm_x[p0 >> 2].v[p0 & 3] = av[v][u] * scale_a;
                        slm_x[p1 >> 2].v[p1 & 3] = bv[v][u] * scale_b;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space); // Barrier #2
            } else {
#pragma unroll
                for (int v = 0; v < VCOUNT; ++v) {
                    const int vsid = sid + v * NSG_WG;
                    const int lv = vsid * SG_SIZE + lane;
                    float sa = 0.0f, sb = 0.0f;
#pragma unroll
                    for (int u = 0; u < NORM_MV; ++u) {
                        const int i0 = lv + NORM_WG * u;
                        const float fa = at0[i0];
                        const float fb = bt0[i0];
                        sa = mac_f32(sa, fa, fa);
                        sb = mac_f32(sb, fb, fb);
                    }
                    sa = sg_sum(sg, sa);
                    sb = sg_sum(sg, sb);
                    if (lane == 0) {
                        slm_sc[vsid] = sa;
                        slm_sc[NORM_NSG + vsid] = sb;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space); // Barrier #1

                float tota = 0.0f, totb = 0.0f;
#pragma unroll
                for (int i = 0; i < NORM_NSG; ++i) {
                    tota += slm_sc[i];
                    totb += slm_sc[NORM_NSG + i];
                }
                const float scale_a = rms_inv_scale(tota, eps);
                const float scale_b = rms_inv_scale(totb, eps);
#pragma unroll
                for (int v = 0; v < VCOUNT; ++v) {
                    const int vsid = sid + v * NSG_WG;
                    const int lv = vsid * SG_SIZE + lane;
#pragma unroll
                    for (int u = 0; u < NORM_MV; ++u) {
                        const int i0 = lv + NORM_WG * u;
                        const int p0 = slm_x_index(i0);
                        const int p1 = slm_x_index(E + i0);
                        slm_x[p0 >> 2].v[p0 & 3] = at0[i0] * scale_a;
                        slm_x[p1 >> 2].v[p1 & 3] = bt0[i0] * scale_b;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space); // Barrier #2
            }
        }

        // Phase 2/3 fused: each of the NSG_WG SGs owns 1 complete row (RP = 1), direct register fold, ZERO Barrier #3.
        const int r = wg_row_blk * RWG + sid;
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
};

template <int RWG, int NM, bool RELOAD_L1 = false>
inline sycl::event launch_direct8(sycl::queue &q, const Direct8Plan<NM> &plan) {
    static_assert(rwg_ok(RWG), "cdfd8::launch_direct8: RWG must be 4 or 8");
    static_assert(NM == 1 || NM == 3, "cdfd8::launch_direct8: NM must be 1 or 3");
    detail::require(plan.valid(), "launch_direct8: invalid plan");
    detail::require(plan.rwg() == RWG, "launch_direct8: plan.rwg() disagrees with template RWG");

    const size_t ntok_u = static_cast<size_t>(plan.ntok());
    constexpr size_t nwgm = static_cast<size_t>(wgs_per_mod_tok(RWG));
    constexpr size_t wgt = static_cast<size_t>(wg_threads(RWG));
    const sycl::nd_range<3> nr(
        sycl::range<3>(static_cast<size_t>(NM), ntok_u, nwgm * wgt),
        sycl::range<3>(1, 1, wgt));
    const FlatMods<NM> fm = FlatMods<NM>::from(plan.mods());
    const float eps = plan.eps();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(static_cast<size_t>(SLM_X_VECS), h);
        sycl::local_accessor<float, 1> slm_sc(static_cast<size_t>(SLM_SC_FLOATS), h);
        h.parallel_for(nr, CtlDownDirect8K<RWG, NM, RELOAD_L1>{fm, eps, slm_x, slm_sc});
    });
}

#endif // INK_CDFD8_HOST_ONLY

} // namespace ink::cdfd8
