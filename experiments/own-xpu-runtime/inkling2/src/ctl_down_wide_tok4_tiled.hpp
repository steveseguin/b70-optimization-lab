#pragma once
// ctl_down_wide_tok4_tiled.hpp: Mega-Win #61 Track D Lever #61D-2b (ink::cdfwt4)
//
// Zero-spill, grf_size<128>, 0-extra-VRAM, 0-ULP 3-tile j-tiled TOK4 Wide loop-control down-projection kernel:
//   - CtlDownWideTok4TiledK<RWG, NM, DOUBLE_BUF>:
//       * Processes up to 4 tokens per WG (TOK4), halving Wide W weight L2 traffic vs TOK2:
//           - NM=3, RWG=32, W=32: 48 WGs, W reads 28.3 -> 14.16 MB, total L2 31.8 -> 21.07 MB (-33.7%).
//           - NM=3, RWG=16, W=16/32: 48/96 WGs (fills 32 cores at W=16 too!).
//           - NM=1, RWG=16, W=16/32: 16/32 WGs, total L2 11.79 -> 9.33 MB (-20.9%).
//       * Phase 1 (1 barrier, 512 B slm_sc): computes exact scale_a[0..3], scale_b[0..3] in 8 scalar regs.
//       * Phase 2 (3 j-tiles: j in {0..2}, {3..5}, {6..8}, 3 * 512 = 1536 floats/tok/tile):
//           - DOUBLE_BUF=false: 1536 SlmF4 (24 KiB) + 512 B slm_sc = 24.5 KiB SLM, 6 barriers total.
//           - DOUBLE_BUF=true:  3072 SlmF4 (48 KiB) + 512 B slm_sc = 48.5 KiB SLM, 4 barriers total (fits 2 WGs/core!).
//       * Zero branches on a vs b split: 2304 = 9 * 256 lands cleanly between k=2 and k=3 of Tile 1!
//       * FlatMods<NM>: zero C-array/std::array indexing on device -> 0 B priv / 0 B spill.
//
// Bit-exactness contract (BOTH FMA and -DINK_NO_FMA, 0 differing uint32_t words):
//   - Phase 1 computes exact ops::OPS_WG=256 l + 256*u mac_f32 + sg_sum + ascending i=0..15 fold + rms_inv_scale.
//   - Phase 2 stages exact a[idx]*scale_a[tk] / b[idx-E]*scale_b[tk] and evaluates j = 0,1,...,8 in exact ascending
//     order via k_f32h_word4_accum + acc += s + sg_sum, matching incumbent cdfw::CtlDownWideTok2K bit-for-bit.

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

#ifndef INK_CDFWT4_HOST_ONLY
#include "fused.hpp"
#include "multi.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::cdfwt4 {

inline constexpr int E = 2304;
inline constexpr int COLS = 2 * E;                        // 4608
inline constexpr int ROWS = 64;                           // gate_rank
inline constexpr int W_MIN = 9;
inline constexpr int W_MAX = 32;
inline constexpr int WG_THREADS = 256;
inline constexpr int SG_SIZE = 16;
inline constexpr int NSG = WG_THREADS / SG_SIZE;          // 16
inline constexpr int NORM_MV = E / WG_THREADS;            // 9
inline constexpr int CHUNKS = COLS / 32;                  // 144
inline constexpr int CHUNKS_PER_LANE = CHUNKS / SG_SIZE;  // 9
inline constexpr int TOK_PER_WG = 4;                      // TOK4
inline constexpr int NUM_TILES = 3;                       // 3 tiles x 3 chunk-turns = 9
inline constexpr int J_PER_TILE = CHUNKS_PER_LANE / NUM_TILES; // 3
inline constexpr int TILE_FLOATS = J_PER_TILE * SG_SIZE * 32;  // 1536 floats/tok/tile
inline constexpr int TILE_VECS = TILE_FLOATS / 4;              // 384 SlmF4/tok/tile
inline constexpr int K_PER_TILE = TILE_FLOATS / WG_THREADS;    // 6 floats/thread/tok/tile
inline constexpr int SLM_X_VECS_SINGLE = TOK_PER_WG * TILE_VECS;      // 1536 SlmF4 = 24,576 B (24 KiB)
inline constexpr int SLM_X_VECS_DOUBLE = 2 * SLM_X_VECS_SINGLE;       // 3072 SlmF4 = 49,152 B (48 KiB)
inline constexpr int SLM_SC_FLOATS = TOK_PER_WG * 2 * NSG;            // 128 floats = 512 B
inline constexpr size_t ROW_BYTES_F32H = static_cast<size_t>(COLS) * sizeof(uint16_t); // 9216
inline constexpr size_t W_BYTES_F32H = static_cast<size_t>(ROWS) * ROW_BYTES_F32H;     // 589824
inline constexpr int KIND_F32H = 15;
inline constexpr uint32_t TYPE_F32 = 0u;
inline constexpr float DEFAULT_EPS = 1e-6f;
inline constexpr size_t ALIGN_FLOAT = alignof(float);
inline constexpr size_t ALIGN_W_F32H = 16;
inline constexpr int MAX_LD_Z = 1 << 24;

struct alignas(16) SlmF4 {
    float v[4];
};

static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "ink::cdfwt4::SlmF4 must be 16B aligned");
static_assert(std::is_standard_layout_v<SlmF4> && std::is_trivially_copyable_v<SlmF4>,
              "ink::cdfwt4::SlmF4 must be standard-layout and trivially copyable");
static_assert(TILE_FLOATS == 1536 && TILE_VECS == 384 && K_PER_TILE == 6 && (TILE_FLOATS % 32) == 0,
              "ink::cdfwt4 tile geometry mismatch");
static_assert(SLM_X_VECS_SINGLE * 16 + SLM_SC_FLOATS * 4 == 25088, "single-buf SLM must be 25,088 B (24.5 KiB)");
static_assert(SLM_X_VECS_DOUBLE * 16 + SLM_SC_FLOATS * 4 == 49664, "double-buf SLM must be 49,664 B (48.5 KiB)");

constexpr bool rwg_ok(int nm, int rwg) noexcept {
    return (nm == 3 && (rwg == 32 || rwg == 16)) || (nm == 1 && rwg == 16);
}
constexpr bool w_ntok_ok(int ntok) noexcept { return ntok >= W_MIN && ntok <= W_MAX; }
constexpr int tok_groups(int ntok) noexcept { return (ntok + TOK_PER_WG - 1) / TOK_PER_WG; }
constexpr int wgs_per_mod_tok(int rwg) noexcept { return ROWS / rwg; }

// Swizzled index within a single 3-chunk-turn tile (idx_in_tile in [0, 1536)):
//   c_local = idx_in_tile >> 5 (0..47), i = idx_in_tile & 31 (0..31)
//   jl = c_local >> 4 (0..2), lane = c_local & 15 (0..15), q4 = i >> 2 (0..7), r4 = i & 3 (0..3)
constexpr int slm_tile_index(int idx_in_tile) noexcept {
    const int c = idx_in_tile >> 5, i = idx_in_tile & 31, jl = c >> 4, lane = c & 15, q4 = i >> 2, r4 = i & 3;
    return (jl << 9) | (q4 << 6) | ((lane ^ q4) << 2) | r4;
}
constexpr int slm_tile_vec_index(int jl, int lane, int q4) noexcept {
    return ((jl << 9) | (q4 << 6) | ((lane ^ q4) << 2)) >> 2;
}

#ifdef INK_CDFWT4_HOST_ONLY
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
    if (!cond) throw std::invalid_argument(std::string("ink::cdfwt4::Plan: ") + msg);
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
class WideTok4Plan {
    static_assert(NM == 1 || NM == 3, "ink::cdfwt4::WideTok4Plan: NM must be 1 or 3");

public:
    WideTok4Plan() = delete;
    WideTok4Plan(const WideTok4Plan &) = default;
    WideTok4Plan(WideTok4Plan &&) = default;
    WideTok4Plan &operator=(const WideTok4Plan &) = delete;
    WideTok4Plan &operator=(WideTok4Plan &&) = delete;

    static WideTok4Plan make(const std::array<ModuleInput, NM> &in, int ntok,
                             int rwg = (NM == 3 ? 32 : 16), float eps = DEFAULT_EPS) {
        detail::require(w_ntok_ok(ntok), "WideTok4Plan: ntok must be in [9, 32]");
        detail::require(rwg_ok(NM, rwg), "WideTok4Plan: unsupported rwg for NM");
        auto specs = detail::validate_modules<NM>(in, ntok, eps);
        return WideTok4Plan(specs, ntok, rwg, eps);
    }

    int nm() const noexcept { return NM; }
    int ntok() const noexcept { return ntok_; }
    int rwg() const noexcept { return rwg_; }
    int num_tok_groups() const noexcept { return tok_groups(ntok_); }
    float eps() const noexcept { return eps_; }
    const ModuleSpec &mod(int m) const noexcept { return mods_[m]; }
    const std::array<ModuleSpec, NM> &mods() const noexcept { return mods_; }
    bool valid() const noexcept { return valid_; }

private:
    std::array<ModuleSpec, NM> mods_{};
    int ntok_ = 0;
    int rwg_ = (NM == 3 ? 32 : 16);
    float eps_ = DEFAULT_EPS;
    bool valid_ = false;
    WideTok4Plan(const std::array<ModuleSpec, NM> &m, int ntok, int rwg, float eps) noexcept
        : mods_(m), ntok_(ntok), rwg_(rwg), eps_(eps), valid_(true) {}
};

// ---- host reference model --------------------------------------------------------------------------------------

template <int NM>
inline void eval_wide_tok4_host(const WideTok4Plan<NM> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ink::cdfwt4::eval_wide_tok4_host: invalid plan");
    const int ntok = plan.ntok();
    const int rwg = plan.rwg();
    const int rp = rwg / NSG;
    const int ntgs = plan.num_tok_groups();
    const int nwg = wgs_per_mod_tok(rwg);
    const float eps = plan.eps();
    const float poison = f32_from_bits(0x7fc0deadU);
    const SlmF4 vpoison{{poison, poison, poison, poison}};

    for (int m = 0; m < NM; ++m) {
        const ModuleSpec &ms = plan.mod(m);
        for (int tg = 0; tg < ntgs; ++tg) {
            const int t0 = TOK_PER_WG * tg;
            const int live = (ntok - t0 < TOK_PER_WG) ? (ntok - t0) : TOK_PER_WG;
            for (int g = 0; g < nwg; ++g) {
                const int r0 = g * rwg;
                std::array<float, SLM_SC_FLOATS> slm_sc{};
                slm_sc.fill(poison);
                float scale_a[TOK_PER_WG]{}, scale_b[TOK_PER_WG]{};

                // Phase 1: scales for live tokens
                for (int tk = 0; tk < live; ++tk) {
                    const float *at = ms.a + static_cast<size_t>(t0 + tk) * E;
                    const float *bt = ms.b + static_cast<size_t>(t0 + tk) * E;
                    for (int sid = 0; sid < NSG; ++sid) {
                        float sa[SG_SIZE], sb[SG_SIZE];
                        for (int lane = 0; lane < SG_SIZE; ++lane) {
                            const int l = sid * SG_SIZE + lane;
                            float fa = 0.0f, fb = 0.0f;
                            for (int u = 0; u < NORM_MV; ++u) {
                                const int idx = l + WG_THREADS * u;
                                fa = mac_f32(fa, at[idx], at[idx]);
                                fb = mac_f32(fb, bt[idx], bt[idx]);
                            }
                            sa[lane] = fa;
                            sb[lane] = fb;
                        }
                        sg_xor_butterfly_16(sa);
                        sg_xor_butterfly_16(sb);
                        slm_sc[tk * 2 * NSG + sid] = sa[0];
                        slm_sc[tk * 2 * NSG + NSG + sid] = sb[0];
                    }
                    scale_a[tk] = rms_inv_scale(fold_16(&slm_sc[tk * 2 * NSG]), eps);
                    scale_b[tk] = rms_inv_scale(fold_16(&slm_sc[tk * 2 * NSG + NSG]), eps);
                }

                // Phase 2: 3 tiled j-passes
                alignas(16) std::array<SlmF4, SLM_X_VECS_SINGLE> slm_x{};
                float acc[2][NSG][TOK_PER_WG][SG_SIZE]{};

                for (int tile = 0; tile < NUM_TILES; ++tile) {
                    slm_x.fill(vpoison);
                    for (int tk = 0; tk < live; ++tk) {
                        const float *at = ms.a + static_cast<size_t>(t0 + tk) * E;
                        const float *bt = ms.b + static_cast<size_t>(t0 + tk) * E;
                        for (int k = 0; k < K_PER_TILE; ++k) {
                            const int base_idx = tile * TILE_FLOATS + k * WG_THREADS;
                            const bool is_a = (base_idx < E);
                            for (int l = 0; l < WG_THREADS; ++l) {
                                const int idx_in_tile = k * WG_THREADS + l;
                                const int p = slm_tile_index(idx_in_tile);
                                const float val = is_a ? mul_f32(at[base_idx + l], scale_a[tk])
                                                       : mul_f32(bt[base_idx - E + l], scale_b[tk]);
                                slm_x[tk * TILE_VECS + (p >> 2)].v[p & 3] = val;
                            }
                        }
                    }

                    for (int sid = 0; sid < NSG; ++sid) {
                        for (int p = 0; p < rp; ++p) {
                            const int r = r0 + p * NSG + sid;
                            const uint8_t *w_row = ms.W + static_cast<size_t>(r) * ROW_BYTES_F32H;
                            for (int jl = 0; jl < J_PER_TILE; ++jl) {
                                const int j = tile * J_PER_TILE + jl;
                                for (int lane = 0; lane < SG_SIZE; ++lane) {
                                    const int c = (j << 4) | lane;
                                    const uint8_t *wp = w_row + static_cast<size_t>(16 * c) * sizeof(uint32_t);
                                    float s[TOK_PER_WG]{};
                                    for (int q = 0; q < 4; ++q) {
                                        uint32_t v[4];
                                        std::memcpy(v, wp + static_cast<size_t>(4 * q) * sizeof(uint32_t), sizeof(v));
                                        const int i0 = slm_tile_vec_index(jl, lane, 2 * q);
                                        const int i1 = slm_tile_vec_index(jl, lane, 2 * q + 1);
                                        for (int tk = 0; tk < live; ++tk) {
                                            s[tk] = k_f32h_word4_accum(s[tk], v[0], v[1], v[2], v[3],
                                                                       slm_x[tk * TILE_VECS + i0],
                                                                       slm_x[tk * TILE_VECS + i1]);
                                        }
                                    }
                                    for (int tk = 0; tk < live; ++tk) {
                                        acc[p][sid][tk][lane] = add_f32(acc[p][sid][tk][lane], s[tk]);
                                    }
                                }
                            }
                        }
                    }
                }

                for (int sid = 0; sid < NSG; ++sid) {
                    for (int p = 0; p < rp; ++p) {
                        const int r = r0 + p * NSG + sid;
                        for (int tk = 0; tk < live; ++tk) {
                            sg_xor_butterfly_16(acc[p][sid][tk]);
                            ms.z[static_cast<size_t>(t0 + tk) * static_cast<size_t>(ms.ld_z) + static_cast<size_t>(r)] =
                                acc[p][sid][tk][0];
                        }
                    }
                }
            }
        }
    }
}

// ---- SYCL device kernels ---------------------------------------------------------------------------------------
#ifndef INK_CDFWT4_HOST_ONLY

static_assert(KIND_F32H == K_F32H && TYPE_F32 == G_F32 && SG_SIZE == SG && WG_THREADS == ops::OPS_WG,
              "ink::cdfwt4 constant mismatch");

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

template <int N, class Fn>
[[gnu::always_inline]] inline void for_n(Fn &&fn) {
    [&]<int... I>(std::integer_sequence<int, I...>) {
        (fn.template operator()<I>(), ...);
    }(std::make_integer_sequence<int, N>{});
}

template <int RWG, int NM, bool DOUBLE_BUF = false>
struct CtlDownWideTok4TiledK {
    static_assert(rwg_ok(NM, RWG), "CtlDownWideTok4TiledK: unsupported (RWG, NM)");

    FlatMods<NM> mods;
    int ntok;
    float eps;
    sycl::local_accessor<SlmF4, 1> slm_x;
    sycl::local_accessor<float, 1> slm_sc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        constexpr int RP = RWG / NSG; // 2 for <32,3>, 1 for <16,3> and <16,1>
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

        const int t0 = TOK_PER_WG * tg_idx;
        const int rem = ntok - t0;
        const int live = (rem < TOK_PER_WG) ? rem : TOK_PER_WG; // WG-uniform in [1, 4]

        // Phase 1 (1 barrier, 512 B slm_sc): compute exact scale_a[0..3] & scale_b[0..3] in 8 scalar regs.
        float scale_a0 = 0.0f, scale_a1 = 0.0f, scale_a2 = 0.0f, scale_a3 = 0.0f;
        float scale_b0 = 0.0f, scale_b1 = 0.0f, scale_b2 = 0.0f, scale_b3 = 0.0f;
        {
            for_n<TOK_PER_WG>([&]<int TK>() {
                if (TK < live) {
                    const float *at = a + static_cast<size_t>(t0 + TK) * static_cast<size_t>(E);
                    const float *bt = b + static_cast<size_t>(t0 + TK) * static_cast<size_t>(E);
                    float sa = 0.0f, sb = 0.0f;
#pragma unroll
                    for (int u = 0; u < NORM_MV; ++u) {
                        const int i0 = l + WG_THREADS * u;
                        const float fa = at[i0];
                        const float fb = bt[i0];
                        sa = mac_f32(sa, fa, fa);
                        sb = mac_f32(sb, fb, fb);
                    }
                    sa = sg_sum(sg, sa);
                    sb = sg_sum(sg, sb);
                    if (lane == 0) {
                        slm_sc[TK * 2 * NSG + sid] = sa;
                        slm_sc[TK * 2 * NSG + NSG + sid] = sb;
                    }
                }
            });
            it.barrier(sycl::access::fence_space::local_space); // Barrier #1

            auto compute_scale = [&](int tk, float &sa_out, float &sb_out) {
                float tota = 0.0f, totb = 0.0f;
#pragma unroll
                for (int i = 0; i < NSG; ++i) {
                    tota += slm_sc[tk * 2 * NSG + i];
                    totb += slm_sc[tk * 2 * NSG + NSG + i];
                }
                sa_out = rms_inv_scale(tota, eps);
                sb_out = rms_inv_scale(totb, eps);
            };
            compute_scale(0, scale_a0, scale_b0);
            if (live > 1) compute_scale(1, scale_a1, scale_b1);
            if (live > 2) compute_scale(2, scale_a2, scale_b2);
            if (live > 3) compute_scale(3, scale_a3, scale_b3);
        }

        const int r0 = wg_row_blk * RWG;

        auto get_sa = [&]<int TK>() noexcept -> float {
            if constexpr (TK == 0) return scale_a0;
            else if constexpr (TK == 1) return scale_a1;
            else if constexpr (TK == 2) return scale_a2;
            else return scale_a3;
        };
        auto get_sb = [&]<int TK>() noexcept -> float {
            if constexpr (TK == 0) return scale_b0;
            else if constexpr (TK == 1) return scale_b1;
            else if constexpr (TK == 2) return scale_b2;
            else return scale_b3;
        };

        auto run_live = [&]<int LIVE>() {
            // Flat scalar accumulators per row p in [0, RP) and token tk in [0, LIVE) -> zero private mem!
            float acc0[LIVE];
            float acc1[LIVE];
            for_n<LIVE>([&]<int TK>() {
                acc0[TK] = 0.0f;
                if constexpr (RP == 2) acc1[TK] = 0.0f;
            });

            auto load_tile = [&]<int TILE>(int buf) {
                const int buf_base = buf * SLM_X_VECS_SINGLE;
                for_n<LIVE>([&]<int TK>() {
                    const float *at = a + static_cast<size_t>(t0 + TK) * static_cast<size_t>(E);
                    const float *bt = b + static_cast<size_t>(t0 + TK) * static_cast<size_t>(E);
                    const float sa = get_sa.template operator()<TK>();
                    const float sb = get_sb.template operator()<TK>();
                    const int tok_base = buf_base + TK * TILE_VECS;
                    for_n<K_PER_TILE>([&]<int K>() {
                        constexpr int base_idx = TILE * TILE_FLOATS + K * WG_THREADS;
                        const int idx_in_tile = K * WG_THREADS + l;
                        const int p = slm_tile_index(idx_in_tile);
                        float val;
                        if constexpr (base_idx < E) {
                            val = at[base_idx + l] * sa;
                        } else {
                            val = bt[(base_idx - E) + l] * sb;
                        }
                        slm_x[tok_base + (p >> 2)].v[p & 3] = val;
                    });
                });
            };

            auto eval_row = [&](int r, int tile, int buf, float (&acc_r)[LIVE]) {
                const int buf_base = buf * SLM_X_VECS_SINGLE;
                const uint8_t *w_row = W + static_cast<size_t>(r) * ROW_BYTES_F32H;
                const int j0 = tile * J_PER_TILE;
#pragma clang loop unroll(disable)
                for (int jl = 0; jl < J_PER_TILE; ++jl) {
                    const int j = j0 + jl;
                    const int c = (j << 4) | lane;
                    const uint8_t *wr = w_row + static_cast<size_t>(c) * 64u;
                    float s[LIVE];
                    for_n<LIVE>([&]<int TK>() { s[TK] = 0.0f; });
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        U4 v{};
                        std::memcpy(&v, __builtin_assume_aligned(wr + static_cast<size_t>(q) * 16u, ALIGN_W_F32H), sizeof(v));
                        const int i0 = slm_tile_vec_index(jl, lane, 2 * q);
                        const int i1 = slm_tile_vec_index(jl, lane, 2 * q + 1);
                        for_n<LIVE>([&]<int TK>() {
                            const SlmF4 x0 = slm_x[buf_base + TK * TILE_VECS + i0];
                            const SlmF4 x1 = slm_x[buf_base + TK * TILE_VECS + i1];
                            s[TK] = k_f32h_word4_accum(s[TK], v[0], v[1], v[2], v[3], x0, x1);
                        });
                    }
                    for_n<LIVE>([&]<int TK>() { acc_r[TK] += s[TK]; });
                }
            };

            auto eval_tile = [&](int tile, int buf) {
                eval_row(r0 + sid, tile, buf, acc0);
                if constexpr (RP == 2) eval_row(r0 + NSG + sid, tile, buf, acc1);
            };

            if constexpr (!DOUBLE_BUF) {
                // Single-buffer (24.5 KiB SLM, 6 barriers total):
                load_tile.template operator()<0>(0);
                it.barrier(sycl::access::fence_space::local_space);
                eval_tile(0, 0);
                it.barrier(sycl::access::fence_space::local_space);

                load_tile.template operator()<1>(0);
                it.barrier(sycl::access::fence_space::local_space);
                eval_tile(1, 0);
                it.barrier(sycl::access::fence_space::local_space);

                load_tile.template operator()<2>(0);
                it.barrier(sycl::access::fence_space::local_space);
                eval_tile(2, 0);
            } else {
                // Double-buffer (48.5 KiB SLM, 4 barriers total):
                load_tile.template operator()<0>(0);
                it.barrier(sycl::access::fence_space::local_space); // Barrier #2: buf 0 (Tile 0) ready
                eval_tile(0, 0);
                load_tile.template operator()<1>(1);
                it.barrier(sycl::access::fence_space::local_space); // Barrier #3: buf 1 (Tile 1) ready & buf 0 free
                eval_tile(1, 1);
                load_tile.template operator()<2>(0);
                it.barrier(sycl::access::fence_space::local_space); // Barrier #4: buf 0 (Tile 2) ready
                eval_tile(2, 0);
            }

            for_n<LIVE>([&]<int TK>() {
                const float out0 = sg_sum(sg, acc0[TK]);
                if (lane == 0) z[static_cast<size_t>(t0 + TK) * ld_z + static_cast<size_t>(r0 + sid)] = out0;
            });
            if constexpr (RP == 2) {
                for_n<LIVE>([&]<int TK>() {
                    const float out1 = sg_sum(sg, acc1[TK]);
                    if (lane == 0) z[static_cast<size_t>(t0 + TK) * ld_z + static_cast<size_t>(r0 + NSG + sid)] = out1;
                });
            }
        };

        if (live == 4) run_live.template operator()<4>();
        else if (live == 3) run_live.template operator()<3>();
        else if (live == 2) run_live.template operator()<2>();
        else run_live.template operator()<1>();
    }
};

template <int RWG, int NM, bool DOUBLE_BUF = false>
inline sycl::event launch_wide_tok4_tiled(sycl::queue &q, const WideTok4Plan<NM> &plan) {
    static_assert(rwg_ok(NM, RWG), "cdfwt4::launch_wide_tok4_tiled: unsupported (RWG, NM)");
    detail::require(plan.valid(), "launch_wide_tok4_tiled: invalid plan");
    detail::require(plan.rwg() == RWG, "launch_wide_tok4_tiled: plan.rwg() disagrees with template RWG");

    const size_t ntgs = static_cast<size_t>(plan.num_tok_groups());
    constexpr size_t nwgm = static_cast<size_t>(wgs_per_mod_tok(RWG));
    const sycl::nd_range<3> nr(
        sycl::range<3>(static_cast<size_t>(NM), ntgs, nwgm * static_cast<size_t>(WG_THREADS)),
        sycl::range<3>(1, 1, static_cast<size_t>(WG_THREADS)));
    const FlatMods<NM> fm = FlatMods<NM>::from(plan.mods());
    const int ntok = plan.ntok();
    const float eps = plan.eps();
    constexpr size_t x_vecs = static_cast<size_t>(DOUBLE_BUF ? SLM_X_VECS_DOUBLE : SLM_X_VECS_SINGLE);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(x_vecs, h);
        sycl::local_accessor<float, 1> slm_sc(static_cast<size_t>(SLM_SC_FLOATS), h);
        h.parallel_for(nr, CtlDownWideTok4TiledK<RWG, NM, DOUBLE_BUF>{fm, ntok, eps, slm_x, slm_sc});
    });
}

#endif // INK_CDFWT4_HOST_ONLY

} // namespace ink::cdfwt4
