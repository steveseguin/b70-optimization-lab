#pragma once
// wide_router_f32h.hpp: Production wide (M = 9..32) SLM-Resident Certified K_F32H Router Projection (Win #42)
// (w:ffn_gate_inp, 128 x 2304, 0 B extra VRAM, single launch for all M = 9..32, 0 spills in FMA & -DINK_NO_FMA).
//
// Instantiates ONLY ONE GPU kernel: WideRouterF32hK<2, 16> (Arm::TOK2_R16, TB=2 tokens, RWG=16 rows, 18.0 KiB
// bank-conflict-free XOR-swizzled SLM, grf_size<128>, sub_group_size<16>, 1 row/SG -> 128 WGs / 2,048 SGs at M=32).
// Tier-1 GPU Gate #19 (card 0): 0 spills, 288/288 exactness checks PASS (0 diffs in FMA & -DINK_NO_FMA), won 64/64
// pairs across M=9..32 (+32.8% at M=32, +51.3% at M=31, +47.1% at M=15, -48 launches on M%4!=0).
//
// Exactness (100% bit-for-bit identical to gemv_v(K_F32H) in BOTH FMA and -DINK_NO_FMA):
//   - 2,304 cols = 72 chunks of 32 values distributed across 16 virtual lanes c = 16 * j + lane (< 72).
//   - Lanes 0..7 process 5 chunks (j = 0..4), lanes 8..15 process 4 chunks (j = 0..3).
//   - Inside each chunk: s = 0.0f; 32 ascending ink::mac(s, f32_hi16, x); acc += s; then SG16 XOR-butterfly
//     sg_sum (offsets 8, 4, 2, 1), lane 0 stores y[(t0 + tk) * ldy + r].
//
// Host-only mode: define INK_WRF_HOST_ONLY before including this header (zero macros leaked).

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

#ifndef INK_WRF_HOST_ONLY
#include "gemv.hpp"
#include "multi.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::wrf {

inline constexpr int COLS = 2304;                                 // n_embd
inline constexpr int ROWS = 128;                                  // n_expert
inline constexpr int M_MIN = 9;                                   // wide batch lower bound (> SB_MAX)
inline constexpr int M_MAX = 32;
inline constexpr int WG_THREADS = 256;                            // 16 SG16s
inline constexpr int SG_SIZE = 16;
inline constexpr int NSG = WG_THREADS / SG_SIZE;                  // 16
inline constexpr int LOAD_ITERS = COLS / WG_THREADS;              // 9 floats/thread/token
inline constexpr int CHUNKS = COLS / 32;                          // 72 chunks of 32
inline constexpr int FULL_BANDS = CHUNKS / SG_SIZE;               // 4 full 16-lane bands (64 chunks)
inline constexpr int TAIL_LANES = CHUNKS % SG_SIZE;               // 8 tail chunks (lanes 0..7 at j = 4)
inline constexpr int SLM_X_FLOATS = COLS;                         // 2304 floats = 9,216 B/token
inline constexpr int SLM_X_VECS = SLM_X_FLOATS / 4;               // 576 SlmF4/token
inline constexpr size_t ROW_BYTES_F32H = static_cast<size_t>(COLS) * sizeof(uint16_t); // 4608 B
inline constexpr size_t W_BYTES_F32H = static_cast<size_t>(ROWS) * ROW_BYTES_F32H;     // 589,824 B
inline constexpr int KIND_F32H = 15;                              // ink::K_F32H
inline constexpr uint32_t TYPE_F32 = 0u;                          // ink::G_F32
inline constexpr size_t ALIGN_W = 16;
inline constexpr size_t ALIGN_F32 = alignof(float);
inline constexpr int MAX_LD = 1 << 24;

struct alignas(16) SlmF4 {
    float v[4];
};

static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "ink::wrf::SlmF4 must be 16B aligned");
static_assert(std::is_standard_layout_v<SlmF4> && std::is_trivially_copyable_v<SlmF4>, "SlmF4 layout");
static_assert(COLS == LOAD_ITERS * WG_THREADS && CHUNKS == FULL_BANDS * SG_SIZE + TAIL_LANES && TAIL_LANES == 8,
              "ink::wrf geometry constants");
static_assert(SLM_X_VECS == FULL_BANDS * 128 + 64 && SLM_X_VECS == 576, "ink::wrf exact SLM vec count");

enum class Arm : int {
    TOK2_R16 = 1,
};

constexpr bool arm_ok(Arm a) noexcept { return a == Arm::TOK2_R16; }
inline const char *arm_name(Arm a) noexcept {
    return a == Arm::TOK2_R16 ? "TOK2_R16" : "?";
}
constexpr int arm_tb(Arm) noexcept { return 2; }
constexpr int arm_rwg(Arm) noexcept { return 16; }
constexpr size_t arm_slm_bytes(Arm a) noexcept {
    return static_cast<size_t>(arm_tb(a)) * static_cast<size_t>(SLM_X_VECS) * sizeof(SlmF4);
}
static_assert(arm_slm_bytes(Arm::TOK2_R16) == 18432u, "ink::wrf SLM budget");

constexpr bool tensor_2d_ok(int n_dims, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) noexcept {
    return n_dims == 2 && ne0 == static_cast<int64_t>(COLS) && ne1 == static_cast<int64_t>(ROWS) &&
           ne2 == 1 && ne3 == 1;
}

// Bijective XOR-swizzled bank-conflict-free SLM map for idx in [0, 2304):
//   - j in [0, 4) (chunks 0..63, lanes 0..15, q4 in 0..7): vec = j * 128 + q4 * 16 + (lane ^ q4)  in [0, 512)
//   - j == 4      (chunks 64..71, lanes 0..7, q4 in 0..7): vec = 512 + q4 * 8 + (lane ^ q4)       in [512, 576)
// Every active lane accesses a distinct 16B SlmF4 bank group with ZERO bank conflicts and ZERO wasted SLM!
constexpr int slm_x_vec_index(int j, int lane, int q4) noexcept {
    return (j < FULL_BANDS) ? ((j << 7) | (q4 << 4) | (lane ^ q4))
                            : (512 + ((q4 << 3) | (lane ^ q4)));
}
constexpr int slm_x_float_index(int idx) noexcept {
    const int c = idx >> 5;
    const int i = idx & 31;
    const int j = c >> 4;
    const int lane = c & 15;
    const int q4 = i >> 2;
    const int r4 = i & 3;
    return (slm_x_vec_index(j, lane, q4) << 2) | r4;
}

// ---- shared host/device arithmetic helpers ---------------------------------------------------------------------

#ifdef INK_WRF_HOST_ONLY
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
inline float f32_from_bits(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline float f32_even_from_pair(uint32_t w) noexcept { return f32_from_bits(w << 16); }
inline float f32_odd_from_pair(uint32_t w) noexcept { return f32_from_bits(w & 0xFFFF0000u); }
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
inline float f32_even_from_pair(uint32_t w) noexcept { return ink::cert::f32_even_from_pair(w); }
inline float f32_odd_from_pair(uint32_t w) noexcept { return ink::cert::f32_odd_from_pair(w); }
#endif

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

// ---- validation & immutable Plan -------------------------------------------------------------------------------

struct Spec {
    const uint8_t *W = nullptr;
    size_t rb = 0;
    size_t w_bytes = 0;
    int rows = 0;
    int cols = 0;
    int kind = -1;
    uint32_t gtype = ~0u;
    const float *x = nullptr;
    int ldx = 0;
    size_t x_floats = 0;
    float *y = nullptr;
    int ldy = 0;
    size_t y_floats = 0;
    int ntok = 0;
};

namespace detail {
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::wrf::Plan: ") + msg);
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

    static Plan make(const Spec &s, Arm arm) {
        using namespace detail;
        require(arm_ok(arm), "unknown arm");
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ntok must be in [9, 32]");
        require(s.rows == ROWS && s.cols == COLS && s.rb == ROW_BYTES_F32H, "shape/stride must be 128x2304 rb=4608");
        require(s.kind == KIND_F32H && s.gtype == TYPE_F32, "weight must be certified K_F32H G_F32");
        require(s.ldx >= COLS && s.ldx <= MAX_LD, "ldx out of range");
        require(s.ldy >= ROWS && s.ldy <= MAX_LD, "ldy out of range");
        require(s.W && s.x && s.y, "null W/x/y pointer");
        require(aligned(s.W, ALIGN_W), "W must be 16-byte aligned");
        require(aligned(s.x, ALIGN_F32) && aligned(s.y, ALIGN_F32), "x/y must be 4-byte aligned");
        require(s.w_bytes >= W_BYTES_F32H && range_ok(s.W, W_BYTES_F32H), "W capacity/range invalid");

        const size_t x_need_f = static_cast<size_t>(s.ntok - 1) * static_cast<size_t>(s.ldx) + static_cast<size_t>(COLS);
        const size_t y_need_f = static_cast<size_t>(s.ntok - 1) * static_cast<size_t>(s.ldy) + static_cast<size_t>(ROWS);
        size_t x_bytes = 0, y_bytes = 0;
        require(s.x_floats >= x_need_f && mul_ok(x_need_f, sizeof(float), x_bytes) && range_ok(s.x, x_bytes),
                "x capacity/range invalid");
        require(s.y_floats >= y_need_f && mul_ok(y_need_f, sizeof(float), y_bytes) && range_ok(s.y, y_bytes),
                "y capacity/range invalid");
        require(!overlap(s.y, y_bytes, s.W, W_BYTES_F32H), "y overlaps W");
        require(!overlap(s.y, y_bytes, s.x, x_bytes), "y overlaps x");
        return Plan(s, arm);
    }

    const Spec &spec() const noexcept { return s_; }
    Arm arm() const noexcept { return arm_; }
    bool valid() const noexcept { return valid_; }

private:
    Spec s_{};
    Arm arm_ = Arm::TOK2_R16;
    bool valid_ = false;
    Plan(const Spec &s, Arm arm) noexcept : s_(s), arm_(arm), valid_(true) {}
};

// ---- Host emulation (exact WG/SG/SLM mirror for ASan/UBSan bit-exactness verification) -------------------------

namespace host {

// MUT (host test only, always 0 on GPU):
//   1 = skip tail chunk band j == 4
//   2 = drop even/odd pair swap in word4
template <int MUT = 0>
inline void eval_host(const Plan &plan) {
    const Spec &s = plan.spec();
    const int tb = arm_tb(plan.arm());
    const int rwg = arm_rwg(plan.arm());
    const int ntgs = (s.ntok + tb - 1) / tb;
    const int nwgr = ROWS / rwg;
    const int rpsg = rwg / NSG;

    std::array<SlmF4, 2 * SLM_X_VECS> slm{};
    for (int tg = 0; tg < ntgs; ++tg) {
        const int t0 = tg * tb;
        const int live = (s.ntok - t0 < tb) ? (s.ntok - t0) : tb;
        // Phase 1: load live tokens into XOR-swizzled SLM (direct SlmF4 element stores, no pointer flattening)
        for (int tk = 0; tk < live; ++tk) {
            const float *xt = s.x + static_cast<size_t>(t0 + tk) * static_cast<size_t>(s.ldx);
            const size_t slm_tok_base = static_cast<size_t>(tk) * SLM_X_VECS;
            for (int idx = 0; idx < COLS; ++idx) {
                const int dst = slm_x_float_index(idx);
                slm[slm_tok_base + static_cast<size_t>(dst >> 2)].v[dst & 3] = xt[idx];
            }
        }
        // Phase 2: row-group SGs
        for (int rg = 0; rg < nwgr; ++rg) {
            for (int sgi = 0; sgi < NSG; ++sgi) {
                const int r_base = rg * rwg + sgi * rpsg;
                for (int ri = 0; ri < rpsg; ++ri) {
                    const int r = r_base + ri;
                    const uint8_t *rp = s.W + static_cast<size_t>(r) * ROW_BYTES_F32H;
                    float lane_acc[4][SG_SIZE]{};
                    for (int lane = 0; lane < SG_SIZE; ++lane) {
                        const int j_lim = (MUT == 1) ? FULL_BANDS : (lane < TAIL_LANES ? (FULL_BANDS + 1) : FULL_BANDS);
                        for (int j = 0; j < j_lim; ++j) {
                            const int c = (j << 4) | lane;
                            const uint8_t *cp = rp + static_cast<size_t>(c) * 64u;
                            float sum[4]{};
                            for (int q = 0; q < 4; ++q) {
                                uint32_t w4[4];
                                std::memcpy(w4, cp + static_cast<size_t>(q) * 16u, 16u);
                                if constexpr (MUT == 2) std::swap(w4[0], w4[1]);
                                const int i0 = slm_x_vec_index(j, lane, 2 * q);
                                const int i1 = slm_x_vec_index(j, lane, 2 * q + 1);
                                for (int tk = 0; tk < live; ++tk) {
                                    const SlmF4 &x0 = slm[static_cast<size_t>(tk) * SLM_X_VECS + i0];
                                    const SlmF4 &x1 = slm[static_cast<size_t>(tk) * SLM_X_VECS + i1];
                                    sum[tk] = k_f32h_word4_accum(sum[tk], w4[0], w4[1], w4[2], w4[3], x0, x1);
                                }
                            }
                            for (int tk = 0; tk < live; ++tk)
                                lane_acc[tk][lane] = add_f32(lane_acc[tk][lane], sum[tk]);
                        }
                    }
                    for (int tk = 0; tk < live; ++tk) {
                        sg_xor_butterfly_16(lane_acc[tk]);
                        s.y[static_cast<size_t>(t0 + tk) * static_cast<size_t>(s.ldy) + static_cast<size_t>(r)] =
                            lane_acc[tk][0];
                    }
                }
            }
        }
    }
}

} // namespace host

// ---- SYCL Device Kernels (grf_size<128>, 1 local_space barrier, 0 B extra VRAM) --------------------------------
#ifndef INK_WRF_HOST_ONLY

static_assert(KIND_F32H == K_F32H && TYPE_F32 == G_F32 && SG_SIZE == SG, "wrf constant mismatch");

inline Spec make_spec(const WView &w, size_t w_bytes,
                      const float *x, int ldx, size_t x_floats,
                      float *y, int ldy, size_t y_floats, int ntok) {
    detail::require(w.t != nullptr && w.t->ne.size() == 4 &&
                        tensor_2d_ok(w.t->n_dims, w.t->ne[0], w.t->ne[1], w.t->ne[2], w.t->ne[3]) &&
                        w.t->rows() == static_cast<int64_t>(ROWS),
                    "WView must be 2D [2304, 128, 1, 1]");
    Spec s{};
    s.W = w.p; s.rb = w.rb; s.w_bytes = w_bytes;
    s.rows = ROWS; s.cols = COLS;
    s.kind = w.kind; s.gtype = w.t->type;
    s.x = x; s.ldx = ldx; s.x_floats = x_floats;
    s.y = y; s.ldy = ldy; s.y_floats = y_floats;
    s.ntok = ntok;
    return s;
}

template <int TB, int RWG>
struct WideRouterF32hK {
    static_assert(TB == 2 && RWG == 16, "WideRouterF32hK: production kernel is strictly TOK2_R16 (<2, 16>)");
    static constexpr int RPSG = RWG / NSG;

    const uint8_t *W;
    const float *x;
    float *y;
    int ldx, ldy, ntok;
    sycl::local_accessor<SlmF4, 1> slm_x;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int tg = static_cast<int>(it.get_group(0));
        const int rg = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const int t0 = tg * TB;
        const int live = sycl::min(TB, ntok - t0);
        if (live <= 0) return;

        const float *xp = gptr(x);

        // Phase 1: coalesced load of live tokens into XOR-swizzled SLM (direct SlmF4 element stores, no pointer flattening)
        for (int tk = 0; tk < live; ++tk) {
            const float *xt = xp + static_cast<size_t>(t0 + tk) * static_cast<size_t>(ldx);
            const size_t slm_tok_base = static_cast<size_t>(tk) * SLM_X_VECS;
#pragma unroll
            for (int u = 0; u < LOAD_ITERS; ++u) {
                const int idx = u * WG_THREADS + lid;
                const int dst = slm_x_float_index(idx);
                slm_x[slm_tok_base + static_cast<size_t>(dst >> 2)].v[dst & 3] = xt[idx];
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        // Phase 2: 16 SG16s compute RWG rows across all live tokens
        auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t *Wp = gptr(W);
        float *yp = gptr(y);
        const int r_base = rg * RWG + sgi * RPSG;

        auto run_live = [&]<int LIVE>() {
            for (int ri = 0; ri < RPSG; ++ri) {
                const int r = r_base + ri;
                const uint8_t *rp = Wp + static_cast<size_t>(r) * ROW_BYTES_F32H;
                float acc[LIVE];
#pragma unroll
                for (int tk = 0; tk < LIVE; ++tk) acc[tk] = 0.0f;

                const int j_lim = lane < TAIL_LANES ? (FULL_BANDS + 1) : FULL_BANDS;
                for (int j = 0; j < j_lim; ++j) {
                    const int c = (j << 4) | lane;
                    const uint8_t *cp = rp + static_cast<size_t>(c) * 64u;
                    float s[LIVE];
#pragma unroll
                    for (int tk = 0; tk < LIVE; ++tk) s[tk] = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const sycl::vec<uint32_t, 4> v =
                            *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(cp + static_cast<size_t>(q) * 16u);
                        const int i0 = slm_x_vec_index(j, lane, 2 * q);
                        const int i1 = slm_x_vec_index(j, lane, 2 * q + 1);
#pragma unroll
                        for (int tk = 0; tk < LIVE; ++tk) {
                            const SlmF4 x0 = slm_x[static_cast<size_t>(tk) * SLM_X_VECS + i0];
                            const SlmF4 x1 = slm_x[static_cast<size_t>(tk) * SLM_X_VECS + i1];
                            s[tk] = k_f32h_word4_accum(s[tk], v[0], v[1], v[2], v[3], x0, x1);
                        }
                    }
#pragma unroll
                    for (int tk = 0; tk < LIVE; ++tk) acc[tk] += s[tk];
                }
#pragma unroll
                for (int tk = 0; tk < LIVE; ++tk) {
                    const float res = sg_sum(sg, acc[tk]);
                    if (lane == 0) yp[static_cast<size_t>(t0 + tk) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] = res;
                }
            }
        };

        if (live == 2) run_live.template operator()<2>();
        else run_live.template operator()<1>();
    }
};

template <Arm A>
inline sycl::event launch(sycl::queue &q, const Plan &plan) {
    static_assert(arm_ok(A), "wrf::launch: invalid arm");
    detail::require(plan.valid() && plan.arm() == A, "wrf::launch: invalid plan or arm mismatch");
    const Spec &s = plan.spec();
    constexpr int TB = arm_tb(A);
    constexpr int RWG = arm_rwg(A);
    const size_t ntgs = static_cast<size_t>((s.ntok + TB - 1) / TB);
    constexpr size_t nwgr = static_cast<size_t>(ROWS / RWG);
    const sycl::nd_range<2> nr(sycl::range<2>(ntgs, nwgr * static_cast<size_t>(WG_THREADS)),
                               sycl::range<2>(1, static_cast<size_t>(WG_THREADS)));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<SlmF4, 1> slm_x(static_cast<size_t>(TB) * static_cast<size_t>(SLM_X_VECS), h);
        h.parallel_for(nr, WideRouterF32hK<TB, RWG>{s.W, s.x, s.y, s.ldx, s.ldy, s.ntok, slm_x});
    });
}

#endif // INK_WRF_HOST_ONLY

} // namespace ink::wrf
