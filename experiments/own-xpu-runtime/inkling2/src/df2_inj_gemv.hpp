// df2_inj_gemv.hpp: Mega-Win #56A — Zero-spill register-only Q8_0P multi-vector GEMV kernels (M=1..8) for
// DFlash2 context injection (1x 9216->2304 FC + 10x 2304->1024 K/V projections).
//
// Root cause solved:
//   Incumbent GemvMR<Q8_0P, 2, 8, false, false> (src/gemv2.hpp:140-194) holds `float acc[2][8]` indexed by runtime
//   loops alongside `float o[2][32]` and `float xs[32]`, forcing LLVM/IGC to allocate `acc[2][8]` in private memory
//   (64 B/lane = 1,024 B/SIMD16 thread -> 102.50 MB logical private-stack traffic per M=8 injection, 89.65 MB inside
//   the inner K-loop).
//
// Design:
//   - Zero C-array accumulators: named scalar SSA register packs (`RegVec<M>`) + compile-time `std::integer_sequence`
//     unrolling across M=1..8 and Q=0..7 so LLVM/IGC never emits a private-memory alloca.
//   - Streaming 16-byte `sycl::vec<float, 4>` activation loads (4 GRFs live instead of `float xs[32]` = 32 GRFs).
//   - Four orthogonal zero-spill arms for empirical Card-0 ABBA selection:
//       * R1_SEQ_G128 : R=1, grf_size<128>, sgw=4, decode 32 weights once into 8x vec4, stream contiguous x[m] (~45 GRF)
//       * R2_IL4_G128 : R=2, grf_size<128>, sgw=2, decode 4 weights/row once per Q, share xv4 across R=2 (~62 GRF)
//       * R2_SEQ_G128 : R=2, grf_size<128>, sgw=2, raw Q8_0P in regs, contiguous x[m] shared across R=2 (~44 GRF)
//       * R2_SEQ_G256 : R=2, grf_size<256>, sgw=2, decode 32 weights/row once, contiguous x[m] shared across R=2 (~86 GRF)
//   - 100% 0-ULP bit-exact to GemvMR<Q8_0P, 2, M, false, false> in BOTH FMA and -DINK_NO_FMA:
//     exact same lane-to-chunk mapping (c = lane, lane+16, ...), exact same Q8_0P decode `(int8_t)q * h2f(d)`,
//     exact same 32-term `mac(s, o[i], x[i])` index order, `acc += s` chunk order, and `sg_sum` xor butterfly (8,4,2,1).
//
// Define INK_DF2INJ_HOST_ONLY before including to use Plan validation and the pure-host reference without SYCL.
#pragma once

#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#ifndef INK_DF2INJ_HOST_ONLY
#include "gemv.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

namespace ink::df2inj {

inline constexpr int SG_SIZE = 16;
inline constexpr int M_MIN = 1;
inline constexpr int M_MAX = 8;
inline constexpr int CHUNK_EL = 32;
inline constexpr size_t Q8P_BLK_BYTES = 34u; // 32 int8 quants + 2B fp16 scale per 32-element chunk
inline constexpr size_t W_ALIGN = 16u;       // 16B aligned Q8_0P rows & pointers (vec<uint32_t, 4> loads)
inline constexpr size_t X_ALIGN = 16u;       // 16B aligned F32 activation vectors (vec<float, 4> loads)
inline constexpr int NUM_ARMS = 4;

enum class Arm : int {
    R1_SEQ_G128 = 0, // R=1, grf_size<128>, default sgw=4: pre-decoded 32w + contiguous x[m]
    R2_IL4_G128 = 1, // R=2, grf_size<128>, default sgw=2: 4-wide decode + shared xv4 across R=2
    R2_SEQ_G128 = 2, // R=2, grf_size<128>, default sgw=2: raw Q8_0P + contiguous shared x[m] across R=2
    R2_SEQ_G256 = 3, // R=2, grf_size<256>, default sgw=2: pre-decoded 2x32w + contiguous shared x[m] across R=2
};

inline constexpr bool arm_valid(Arm a) noexcept {
    const int v = static_cast<int>(a);
    return v >= 0 && v < NUM_ARMS;
}

inline constexpr const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::R1_SEQ_G128: return "R1_SEQ_G128";
    case Arm::R2_IL4_G128: return "R2_IL4_G128";
    case Arm::R2_SEQ_G128: return "R2_SEQ_G128";
    case Arm::R2_SEQ_G256: return "R2_SEQ_G256";
    }
    return "UNKNOWN";
}

inline constexpr int arm_rows_per_sg(Arm a) noexcept {
    return (a == Arm::R1_SEQ_G128) ? 1 : 2;
}

inline constexpr int arm_default_sgw(Arm a) noexcept {
    return (a == Arm::R1_SEQ_G128) ? 4 : 2;
}

inline constexpr int arm_grf_size(Arm a) noexcept {
    return (a == Arm::R2_SEQ_G256) ? 256 : 128;
}

namespace detail {

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(msg);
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

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline bool no_addr_wrap(const void *p, size_t bytes) noexcept {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return bytes <= std::numeric_limits<uintptr_t>::max() - lo;
}

inline bool spans_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) noexcept {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return (a0 < b1) && (b0 < a1);
}

inline constexpr bool sgw_valid(int sgw) noexcept {
    return sgw == 1 || sgw == 2 || sgw == 4 || sgw == 8;
}

// Compile-time unroller: expands f.operator()<0>(), ..., f.operator()<N-1>() with zero dynamic indices.
template <int N, class F, int... Is>
inline void unroll_impl(F &&f, std::integer_sequence<int, Is...>) {
    (f.template operator()<Is>(), ...);
}

template <int N, class F>
inline void unroll(F &&f) {
    unroll_impl<N>(std::forward<F>(f), std::make_integer_sequence<int, N>{});
}

// Pure-register scalar pack (ZERO C-array -> impossible for LLVM/IGC to emit a private-memory alloca).
template <int M>
struct RegVec {
    static_assert(M >= M_MIN && M <= M_MAX, "RegVec: M must be in [1, 8]");
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;

    template <int I>
    float &at() noexcept {
        static_assert(I >= 0 && I < M, "RegVec::at index out of range");
        if constexpr (I == 0) return v0;
        else if constexpr (I == 1) return v1;
        else if constexpr (I == 2) return v2;
        else if constexpr (I == 3) return v3;
        else if constexpr (I == 4) return v4;
        else if constexpr (I == 5) return v5;
        else if constexpr (I == 6) return v6;
        else return v7;
    }

    template <int I>
    float get() const noexcept {
        static_assert(I >= 0 && I < M, "RegVec::get index out of range");
        if constexpr (I == 0) return v0;
        else if constexpr (I == 1) return v1;
        else if constexpr (I == 2) return v2;
        else if constexpr (I == 3) return v3;
        else if constexpr (I == 4) return v4;
        else if constexpr (I == 5) return v5;
        else if constexpr (I == 6) return v6;
        else return v7;
    }
};

// IEEE-754 binary16 -> binary32 conversion (exact for all 65,536 bit patterns: +-0, subnormals, normals, +-Inf, NaN).
inline float host_h2f_u16(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((bits >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(bits & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        const float mag = static_cast<float>(mant) * (1.0f / 16777216.0f); // mant * 2^-24 (exact)
        return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(mag));
    }
    if (exp == 31u) {
        if (mant == 0u) return std::bit_cast<float>(sign | 0x7F800000u);
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float host_mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fmaf(a, b, acc);
#endif
}

// Exact mirror of ink::sg_sum xor butterfly (o = 8, 4, 2, 1) on a 16-lane sub-group, returning lane 0's value.
inline float host_sg_sum(const std::array<float, SG_SIZE> &lane_acc) noexcept {
    std::array<float, SG_SIZE> cur = lane_acc;
    std::array<float, SG_SIZE> nxt{};
    for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
        for (int l = 0; l < SG_SIZE; ++l) nxt[(size_t)l] = cur[(size_t)l] + cur[(size_t)(l ^ o)];
        cur = nxt;
    }
    return cur[0];
}

#ifndef INK_DF2INJ_HOST_ONLY
inline float dev_h2f_u16(uint16_t bits) noexcept {
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}

struct RawQ8P {
    sycl::vec<uint32_t, 4> wa{0u, 0u, 0u, 0u};
    sycl::vec<uint32_t, 4> wb{0u, 0u, 0u, 0u};
    float d = 0.0f;

    template <int Q>
    uint32_t word() const noexcept {
        static_assert(Q >= 0 && Q < 8);
        if constexpr (Q < 4) return wa[Q];
        else return wb[Q - 4];
    }
};

template <class T, size_t ALIGN = alignof(T)>
[[gnu::always_inline]] inline T load_aligned(const void *p) noexcept {
    T v{};
    std::memcpy(&v, __builtin_assume_aligned(p, ALIGN), sizeof(v));
    return v;
}

inline RawQ8P load_q8p_raw(const uint8_t *row, size_t cols, size_t c) noexcept {
    RawQ8P r{};
    r.wa = load_aligned<sycl::vec<uint32_t, 4>, W_ALIGN>(row + c * 32u);
    r.wb = load_aligned<sycl::vec<uint32_t, 4>, W_ALIGN>(row + c * 32u + 16u);
    const uint16_t dh = load_aligned<uint16_t, 2u>(row + cols + c * 2u);
    r.d = dev_h2f_u16(dh);
    return r;
}

inline sycl::vec<float, 4> decode_word4(uint32_t w, float d) noexcept {
    return sycl::vec<float, 4>{
        static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w))) * d,
        static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w >> 8))) * d,
        static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w >> 16))) * d,
        static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w >> 24))) * d};
}

struct Dec32 {
    sycl::vec<float, 4> q0, q1, q2, q3, q4, q5, q6, q7;

    template <int Q>
    const sycl::vec<float, 4> &at() const noexcept {
        static_assert(Q >= 0 && Q < 8);
        if constexpr (Q == 0) return q0;
        else if constexpr (Q == 1) return q1;
        else if constexpr (Q == 2) return q2;
        else if constexpr (Q == 3) return q3;
        else if constexpr (Q == 4) return q4;
        else if constexpr (Q == 5) return q5;
        else if constexpr (Q == 6) return q6;
        else return q7;
    }
};

inline Dec32 decode_q8p_32(const uint8_t *row, size_t cols, size_t c) noexcept {
    const RawQ8P r = load_q8p_raw(row, cols, c);
    return Dec32{
        decode_word4(r.wa[0], r.d), decode_word4(r.wa[1], r.d),
        decode_word4(r.wa[2], r.d), decode_word4(r.wa[3], r.d),
        decode_word4(r.wb[0], r.d), decode_word4(r.wb[1], r.d),
        decode_word4(r.wb[2], r.d), decode_word4(r.wb[3], r.d)};
}

inline float mac4(float s, const sycl::vec<float, 4> &o, const sycl::vec<float, 4> &xv) noexcept {
    s = ink::mac(s, o[0], xv[0]);
    s = ink::mac(s, o[1], xv[1]);
    s = ink::mac(s, o[2], xv[2]);
    s = ink::mac(s, o[3], xv[3]);
    return s;
}
#endif

} // namespace detail

// ---- Immutable Fail-Closed Plan --------------------------------------------------------------------------------

struct Spec {
    const uint8_t *W = nullptr; // Q8_0P planar weights: [rows][rb], 16B aligned
    size_t rb = 0;              // row stride in bytes (>= (cols/32)*34, 16B aligned)
    size_t w_bytes = 0;         // verified capacity of W in bytes (>= rows * rb)
    int rows = 0;               // output rows (> 0)
    int cols = 0;               // input cols (> 0, multiple of 32)
    int M = 0;                  // vector count in [1, 8]
    const float *x = nullptr;   // input activations: [M][ldx], 16B aligned
    int ldx = 0;                // input row stride in floats (>= cols, multiple of 4)
    size_t x_cap = 0;           // verified capacity of x in floats (>= (M-1)*ldx + cols)
    float *y = nullptr;         // output activations: [M][ldy], 4B aligned
    int ldy = 0;                // output row stride in floats (>= rows)
    size_t y_cap = 0;           // verified capacity of y in floats (>= (M-1)*ldy + rows)
    int sgw = 0;                // sub-groups per work-group (0 = arm default; else 1, 2, 4, or 8)
};

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Spec &s, Arm arm = Arm::R2_SEQ_G128) {
        using namespace detail;
        require(arm_valid(arm), "df2inj::Plan: invalid Arm");
        require(s.M >= M_MIN && s.M <= M_MAX, "df2inj::Plan: M must be in [1, 8]");
        require(s.rows > 0 && s.rows <= INT_MAX - 16, "df2inj::Plan: rows out of range");
        require(s.cols > 0 && (s.cols % CHUNK_EL) == 0, "df2inj::Plan: cols must be positive multiple of 32");

        const int sgw = (s.sgw == 0) ? arm_default_sgw(arm) : s.sgw;
        require(sgw_valid(sgw), "df2inj::Plan: sgw must be 0 (default) or in {1, 2, 4, 8}");

        size_t min_rb = 0u;
        require(mul_ok(static_cast<size_t>(s.cols / CHUNK_EL), Q8P_BLK_BYTES, min_rb),
                "df2inj::Plan: min_rb overflow");
        require(s.rb >= min_rb && (s.rb % W_ALIGN) == 0u,
                "df2inj::Plan: rb must be >= (cols/32)*34 and 16-byte aligned");
        require(s.ldx >= s.cols && (s.ldx % 4) == 0,
                "df2inj::Plan: ldx must be >= cols and multiple of 4 (16B aligned)");
        require(s.ldy >= s.rows, "df2inj::Plan: ldy must be >= rows");

        require(s.W != nullptr && aligned_ok(s.W, W_ALIGN), "df2inj::Plan: W must be non-null and 16B aligned");
        require(s.x != nullptr && aligned_ok(s.x, X_ALIGN), "df2inj::Plan: x must be non-null and 16B aligned");
        require(s.y != nullptr && aligned_ok(s.y, alignof(float)), "df2inj::Plan: y must be non-null and 4B aligned");

        // 64-bit overflow-checked byte extents & capacities
        size_t w_need = 0u;
        require(mul_ok(static_cast<size_t>(s.rows), s.rb, w_need), "df2inj::Plan: W size overflow");
        require(s.w_bytes >= w_need, "df2inj::Plan: w_bytes < rows * rb");
        require(no_addr_wrap(s.W, s.w_bytes), "df2inj::Plan: W address wrap");

        size_t x_span_rows = 0u, x_need = 0u, x_full = 0u, x_cap_bytes = 0u, x_need_bytes = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldx), x_span_rows) &&
                    add_ok(x_span_rows, static_cast<size_t>(s.cols), x_need) &&
                    mul_ok(static_cast<size_t>(s.M), static_cast<size_t>(s.ldx), x_full) &&
                    mul_ok(s.x_cap, sizeof(float), x_cap_bytes) &&
                    mul_ok(x_need, sizeof(float), x_need_bytes),
                "df2inj::Plan: x size overflow");
        require(s.x_cap >= x_need, "df2inj::Plan: x_cap < (M-1)*ldx + cols");
        require(no_addr_wrap(s.x, x_cap_bytes), "df2inj::Plan: x address wrap");

        size_t y_span_rows = 0u, y_need = 0u, y_full = 0u, y_cap_bytes = 0u, y_need_bytes = 0u;
        require(mul_ok(static_cast<size_t>(s.M - 1), static_cast<size_t>(s.ldy), y_span_rows) &&
                    add_ok(y_span_rows, static_cast<size_t>(s.rows), y_need) &&
                    mul_ok(static_cast<size_t>(s.M), static_cast<size_t>(s.ldy), y_full) &&
                    mul_ok(s.y_cap, sizeof(float), y_cap_bytes) &&
                    mul_ok(y_need, sizeof(float), y_need_bytes),
                "df2inj::Plan: y size overflow");
        require(s.y_cap >= y_need, "df2inj::Plan: y_cap < (M-1)*ldy + rows");
        require(no_addr_wrap(s.y, y_cap_bytes), "df2inj::Plan: y address wrap");

        // Strict non-overlap between output y and inputs W, x
        require(!spans_overlap(s.y, y_need_bytes, s.W, w_need), "df2inj::Plan: y overlaps W");
        require(!spans_overlap(s.y, y_need_bytes, s.x, x_need_bytes), "df2inj::Plan: y overlaps x");

        // Launch grid bounds check (no int overflow in r0 or nd_range)
        const int R = arm_rows_per_sg(arm);
        const size_t nsg = (static_cast<size_t>(s.rows) + static_cast<size_t>(R) - 1u) / static_cast<size_t>(R);
        const size_t ngr = (nsg + static_cast<size_t>(sgw) - 1u) / static_cast<size_t>(sgw);
        size_t total_sg = 0u, total_wi = 0u, max_r0 = 0u;
        require(mul_ok(ngr, static_cast<size_t>(sgw), total_sg) &&
                    mul_ok(total_sg, static_cast<size_t>(SG_SIZE), total_wi) &&
                    mul_ok(total_sg, static_cast<size_t>(R), max_r0) &&
                    total_wi <= static_cast<size_t>(INT_MAX) &&
                    max_r0 <= static_cast<size_t>(INT_MAX),
                "df2inj::Plan: launch grid overflow");

        Spec norm = s;
        norm.sgw = sgw;
        return Plan(norm, arm, ngr, total_wi);
    }

    const Spec &spec() const noexcept { return s_; }
    Arm arm() const noexcept { return arm_; }
    int sgw() const noexcept { return s_.sgw; }
    int rows_per_sg() const noexcept { return arm_rows_per_sg(arm_); }
    size_t ngr() const noexcept { return ngr_; }
    size_t global_wi() const noexcept { return global_wi_; }
    size_t local_wi() const noexcept { return static_cast<size_t>(s_.sgw) * static_cast<size_t>(SG_SIZE); }

  private:
    Plan(const Spec &s, Arm arm, size_t ngr, size_t global_wi) noexcept
        : s_(s), arm_(arm), ngr_(ngr), global_wi_(global_wi) {}

    Spec s_;
    Arm arm_;
    size_t ngr_;
    size_t global_wi_;
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable");
static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ---- Pure-Host Bit-Exact Reference (mirrors GemvMR<Q8_0P, 2, M, false, false> & all 4 arms) --------------------

namespace host_ref {

// Pure-host mirror of incumbent GemvMR<Q8_0P, 2, M, false, false>: exact lane-to-chunk order, Q8_0P decode,
// 32-term mac chain, chunk accumulation, and 16-lane xor butterfly sg_sum.
inline void eval_incumbent_gemvmr(const Plan &p) noexcept {
    const Spec &s = p.spec();
    const int nc = s.cols / CHUNK_EL;
    for (int r = 0; r < s.rows; ++r) {
        const uint8_t *row = s.W + static_cast<size_t>(r) * s.rb;
        std::array<std::array<float, SG_SIZE>, M_MAX> acc{};
        for (int m = 0; m < s.M; ++m) acc[(size_t)m].fill(0.0f);

        for (int lane = 0; lane < SG_SIZE; ++lane) {
            for (int c = lane; c < nc; c += SG_SIZE) {
                uint16_t dh = 0u;
                std::memcpy(&dh, row + static_cast<size_t>(s.cols) + static_cast<size_t>(c) * 2u, 2u);
                const float d = detail::host_h2f_u16(dh);
                float o[CHUNK_EL];
                for (int i = 0; i < CHUNK_EL; ++i) {
                    o[i] = static_cast<float>(static_cast<int8_t>(row[static_cast<size_t>(c) * 32u + (size_t)i])) * d;
                }
                for (int m = 0; m < s.M; ++m) {
                    const float *xv = s.x + static_cast<size_t>(m) * static_cast<size_t>(s.ldx) +
                                      static_cast<size_t>(c) * 32u;
                    float cs = 0.0f;
                    for (int i = 0; i < CHUNK_EL; ++i) cs = detail::host_mac_f32(cs, o[i], xv[i]);
                    acc[(size_t)m][(size_t)lane] += cs;
                }
            }
        }
        for (int m = 0; m < s.M; ++m) {
            s.y[static_cast<size_t>(m) * static_cast<size_t>(s.ldy) + static_cast<size_t>(r)] =
                detail::host_sg_sum(acc[(size_t)m]);
        }
    }
}

// Pure-host mirror of each candidate Arm (verifying 0-ULP equivalence of R1_SEQ, R2_IL4, R2_SEQ, R2_SEQ_G256
// including odd-row boundary handling, packed 32-bit word extraction, and interleaved Q=0..7 ordering).
template <int M>
inline void eval_arm_m(const Plan &p) noexcept {
    const Spec &s = p.spec();
    const Arm arm = p.arm();
    const int nc = s.cols / CHUNK_EL;
    const size_t cols_sz = static_cast<size_t>(s.cols);
    const size_t ldx_sz = static_cast<size_t>(s.ldx);
    const size_t ldy_sz = static_cast<size_t>(s.ldy);

    auto load_words = [&](const uint8_t *row, size_t c_sz, uint32_t w[8], float &d) noexcept {
        std::memcpy(w, row + c_sz * 32u, 32u);
        uint16_t dh = 0u;
        std::memcpy(&dh, row + cols_sz + c_sz * 2u, 2u);
        d = detail::host_h2f_u16(dh);
    };
    auto dec4 = [](uint32_t w, float d, float o[4]) noexcept {
        o[0] = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w))) * d;
        o[1] = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w >> 8))) * d;
        o[2] = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w >> 16))) * d;
        o[3] = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w >> 24))) * d;
    };

    if (arm == Arm::R1_SEQ_G128) {
        for (int r0 = 0; r0 < s.rows; ++r0) {
            const uint8_t *row0 = s.W + static_cast<size_t>(r0) * s.rb;
            std::array<detail::RegVec<M>, SG_SIZE> lane_acc{};
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                detail::RegVec<M> acc{};
                for (int c = lane; c < nc; c += SG_SIZE) {
                    uint32_t w[8];
                    float d = 0.0f;
                    load_words(row0, static_cast<size_t>(c), w, d);
                    float o[8][4];
                    for (int q = 0; q < 8; ++q) dec4(w[q], d, o[q]);
                    detail::unroll<M>([&]<int Im>() {
                        float cs = 0.0f;
                        const float *xv = s.x + static_cast<size_t>(Im) * ldx_sz + static_cast<size_t>(c) * 32u;
                        detail::unroll<8>([&]<int Q>() {
                            cs = detail::host_mac_f32(cs, o[Q][0], xv[Q * 4 + 0]);
                            cs = detail::host_mac_f32(cs, o[Q][1], xv[Q * 4 + 1]);
                            cs = detail::host_mac_f32(cs, o[Q][2], xv[Q * 4 + 2]);
                            cs = detail::host_mac_f32(cs, o[Q][3], xv[Q * 4 + 3]);
                        });
                        acc.template at<Im>() += cs;
                    });
                }
                lane_acc[(size_t)lane] = acc;
            }
            detail::unroll<M>([&]<int Im>() {
                std::array<float, SG_SIZE> vals{};
                for (int l = 0; l < SG_SIZE; ++l) vals[(size_t)l] = lane_acc[(size_t)l].template get<Im>();
                s.y[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = detail::host_sg_sum(vals);
            });
        }
        return;
    }

    // R=2 arms: R2_IL4_G128, R2_SEQ_G128, R2_SEQ_G256
    for (int r0 = 0; r0 < s.rows; r0 += 2) {
        const bool has1 = (r0 + 1 < s.rows);
        const uint8_t *row0 = s.W + static_cast<size_t>(r0) * s.rb;
        const uint8_t *row1 = has1 ? (s.W + static_cast<size_t>(r0 + 1) * s.rb) : nullptr;
        std::array<detail::RegVec<M>, SG_SIZE> lane_acc0{}, lane_acc1{};
        for (int lane = 0; lane < SG_SIZE; ++lane) {
            detail::RegVec<M> acc0{}, acc1{};
            for (int c = lane; c < nc; c += SG_SIZE) {
                uint32_t w0[8]{}, w1[8]{};
                float d0 = 0.0f, d1 = 0.0f;
                load_words(row0, static_cast<size_t>(c), w0, d0);
                if (has1) load_words(row1, static_cast<size_t>(c), w1, d1);

                if (arm == Arm::R2_IL4_G128) {
                    detail::RegVec<M> s0{}, s1{};
                    detail::unroll<8>([&]<int Q>() {
                        float o0[4], o1[4]{};
                        dec4(w0[Q], d0, o0);
                        if (has1) dec4(w1[Q], d1, o1);
                        detail::unroll<M>([&]<int Im>() {
                            const float *xv = s.x + static_cast<size_t>(Im) * ldx_sz +
                                              static_cast<size_t>(c) * 32u + static_cast<size_t>(Q) * 4u;
                            float v0 = s0.template get<Im>();
                            v0 = detail::host_mac_f32(v0, o0[0], xv[0]);
                            v0 = detail::host_mac_f32(v0, o0[1], xv[1]);
                            v0 = detail::host_mac_f32(v0, o0[2], xv[2]);
                            v0 = detail::host_mac_f32(v0, o0[3], xv[3]);
                            s0.template at<Im>() = v0;
                            if (has1) {
                                float v1 = s1.template get<Im>();
                                v1 = detail::host_mac_f32(v1, o1[0], xv[0]);
                                v1 = detail::host_mac_f32(v1, o1[1], xv[1]);
                                v1 = detail::host_mac_f32(v1, o1[2], xv[2]);
                                v1 = detail::host_mac_f32(v1, o1[3], xv[3]);
                                s1.template at<Im>() = v1;
                            }
                        });
                    });
                    detail::unroll<M>([&]<int Im>() {
                        acc0.template at<Im>() += s0.template get<Im>();
                        if (has1) acc1.template at<Im>() += s1.template get<Im>();
                    });
                } else {
                    // R2_SEQ_G128 / R2_SEQ_G256
                    float o0[8][4], o1[8][4]{};
                    for (int q = 0; q < 8; ++q) {
                        dec4(w0[q], d0, o0[q]);
                        if (has1) dec4(w1[q], d1, o1[q]);
                    }
                    detail::unroll<M>([&]<int Im>() {
                        float cs0 = 0.0f, cs1 = 0.0f;
                        const float *xv = s.x + static_cast<size_t>(Im) * ldx_sz + static_cast<size_t>(c) * 32u;
                        detail::unroll<8>([&]<int Q>() {
                            cs0 = detail::host_mac_f32(cs0, o0[Q][0], xv[Q * 4 + 0]);
                            cs0 = detail::host_mac_f32(cs0, o0[Q][1], xv[Q * 4 + 1]);
                            cs0 = detail::host_mac_f32(cs0, o0[Q][2], xv[Q * 4 + 2]);
                            cs0 = detail::host_mac_f32(cs0, o0[Q][3], xv[Q * 4 + 3]);
                            if (has1) {
                                cs1 = detail::host_mac_f32(cs1, o1[Q][0], xv[Q * 4 + 0]);
                                cs1 = detail::host_mac_f32(cs1, o1[Q][1], xv[Q * 4 + 1]);
                                cs1 = detail::host_mac_f32(cs1, o1[Q][2], xv[Q * 4 + 2]);
                                cs1 = detail::host_mac_f32(cs1, o1[Q][3], xv[Q * 4 + 3]);
                            }
                        });
                        acc0.template at<Im>() += cs0;
                        if (has1) acc1.template at<Im>() += cs1;
                    });
                }
            }
            lane_acc0[(size_t)lane] = acc0;
            if (has1) lane_acc1[(size_t)lane] = acc1;
        }
        detail::unroll<M>([&]<int Im>() {
            std::array<float, SG_SIZE> vals{};
            for (int l = 0; l < SG_SIZE; ++l) vals[(size_t)l] = lane_acc0[(size_t)l].template get<Im>();
            s.y[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = detail::host_sg_sum(vals);
        });
        if (has1) {
            detail::unroll<M>([&]<int Im>() {
                std::array<float, SG_SIZE> vals{};
                for (int l = 0; l < SG_SIZE; ++l) vals[(size_t)l] = lane_acc1[(size_t)l].template get<Im>();
                s.y[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0 + 1)] = detail::host_sg_sum(vals);
            });
        }
    }
}

inline void eval_arm(const Plan &p) {
    switch (p.spec().M) {
    case 1: eval_arm_m<1>(p); return;
    case 2: eval_arm_m<2>(p); return;
    case 3: eval_arm_m<3>(p); return;
    case 4: eval_arm_m<4>(p); return;
    case 5: eval_arm_m<5>(p); return;
    case 6: eval_arm_m<6>(p); return;
    case 7: eval_arm_m<7>(p); return;
    case 8: eval_arm_m<8>(p); return;
    default: throw std::invalid_argument("df2inj::host_ref::eval_arm: invalid M");
    }
}

} // namespace host_ref

// ---- Device Kernels (ZERO C-array accumulators, ZERO private memory, ZERO spill) -------------------------------

#ifndef INK_DF2INJ_HOST_ONLY

// Arm 0: R=1, grf_size<128>, decode 32 weights once into 8x vec4, stream contiguous 128B x[m] per vector.
template <int M>
struct Q8PR1SeqK {
    static constexpr int GRF_N = 128;
    const uint8_t *W;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int sgw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_N>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r0 = static_cast<int>(it.get_group(0)) * sgw + static_cast<int>(sg.get_group_linear_id());
        if (r0 >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const uint8_t *Wg = ink::gptr(W);
        const float *xg = ink::gptr(x);
        float *yg = ink::gptr(y);

        const uint8_t *row0 = Wg + static_cast<size_t>(r0) * rb;
        const size_t cols_sz = static_cast<size_t>(cols);
        const size_t ldx_sz = static_cast<size_t>(ldx);
        const size_t ldy_sz = static_cast<size_t>(ldy);
        const int nc = cols / CHUNK_EL;

        detail::RegVec<M> acc{};
        for (int c = lane; c < nc; c += SG_SIZE) {
            const size_t c_sz = static_cast<size_t>(c);
            const detail::Dec32 o = detail::decode_q8p_32(row0, cols_sz, c_sz);
            detail::unroll<M>([&]<int Im>() {
                const float *xm = xg + static_cast<size_t>(Im) * ldx_sz + c_sz * 32u;
                float s = 0.0f;
                detail::unroll<8>([&]<int Q>() {
                    const auto xv = detail::load_aligned<sycl::vec<float, 4>, X_ALIGN>(xm + static_cast<size_t>(Q) * 4u);
                    s = detail::mac4(s, o.template at<Q>(), xv);
                });
                acc.template at<Im>() += s;
            });
        }
        detail::unroll<M>([&]<int Im>() {
            const float v = ink::sg_sum(sg, acc.template get<Im>());
            if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = v;
        });
    }
};

// Arm 1: R=2, grf_size<128>, decode 4 weights/row once per Q=0..7, share xv4 across both rows.
template <int M>
struct Q8PR2Il4K {
    static constexpr int GRF_N = 128;
    const uint8_t *W;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int sgw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_N>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r0 = (static_cast<int>(it.get_group(0)) * sgw + static_cast<int>(sg.get_group_linear_id())) * 2;
        if (r0 >= rows) return;
        const bool has1 = (r0 + 1 < rows);
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const uint8_t *Wg = ink::gptr(W);
        const float *xg = ink::gptr(x);
        float *yg = ink::gptr(y);

        const uint8_t *row0 = Wg + static_cast<size_t>(r0) * rb;
        const uint8_t *row1 = has1 ? (Wg + static_cast<size_t>(r0 + 1) * rb) : nullptr;
        const size_t cols_sz = static_cast<size_t>(cols);
        const size_t ldx_sz = static_cast<size_t>(ldx);
        const size_t ldy_sz = static_cast<size_t>(ldy);
        const int nc = cols / CHUNK_EL;

        detail::RegVec<M> acc0{}, acc1{};
        for (int c = lane; c < nc; c += SG_SIZE) {
            const size_t c_sz = static_cast<size_t>(c);
            const detail::RawQ8P r0_raw = detail::load_q8p_raw(row0, cols_sz, c_sz);
            const detail::RawQ8P r1_raw = has1 ? detail::load_q8p_raw(row1, cols_sz, c_sz) : detail::RawQ8P{};
            detail::RegVec<M> s0{}, s1{};
            detail::unroll<8>([&]<int Q>() {
                const auto o0 = detail::decode_word4(r0_raw.template word<Q>(), r0_raw.d);
                const auto o1 = has1 ? detail::decode_word4(r1_raw.template word<Q>(), r1_raw.d)
                                     : sycl::vec<float, 4>{0.0f, 0.0f, 0.0f, 0.0f};
                const size_t x_off = c_sz * 32u + static_cast<size_t>(Q) * 4u;
                detail::unroll<M>([&]<int Im>() {
                    const auto xv = detail::load_aligned<sycl::vec<float, 4>, X_ALIGN>(
                        xg + static_cast<size_t>(Im) * ldx_sz + x_off);
                    s0.template at<Im>() = detail::mac4(s0.template get<Im>(), o0, xv);
                    if (has1) s1.template at<Im>() = detail::mac4(s1.template get<Im>(), o1, xv);
                });
            });
            detail::unroll<M>([&]<int Im>() {
                acc0.template at<Im>() += s0.template get<Im>();
                if (has1) acc1.template at<Im>() += s1.template get<Im>();
            });
        }
        detail::unroll<M>([&]<int Im>() {
            const float v0 = ink::sg_sum(sg, acc0.template get<Im>());
            if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = v0;
        });
        if (has1) {
            detail::unroll<M>([&]<int Im>() {
                const float v1 = ink::sg_sum(sg, acc1.template get<Im>());
                if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0 + 1)] = v1;
            });
        }
    }
};

// Arm 2: R=2, grf_size<128>, keep packed RawQ8P in registers (~44 GRF), stream contiguous 128B x[m] shared across R=2.
template <int M>
struct Q8PR2Seq128K {
    static constexpr int GRF_N = 128;
    const uint8_t *W;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int sgw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_N>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r0 = (static_cast<int>(it.get_group(0)) * sgw + static_cast<int>(sg.get_group_linear_id())) * 2;
        if (r0 >= rows) return;
        const bool has1 = (r0 + 1 < rows);
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const uint8_t *Wg = ink::gptr(W);
        const float *xg = ink::gptr(x);
        float *yg = ink::gptr(y);

        const uint8_t *row0 = Wg + static_cast<size_t>(r0) * rb;
        const uint8_t *row1 = has1 ? (Wg + static_cast<size_t>(r0 + 1) * rb) : nullptr;
        const size_t cols_sz = static_cast<size_t>(cols);
        const size_t ldx_sz = static_cast<size_t>(ldx);
        const size_t ldy_sz = static_cast<size_t>(ldy);
        const int nc = cols / CHUNK_EL;

        detail::RegVec<M> acc0{}, acc1{};
        for (int c = lane; c < nc; c += SG_SIZE) {
            const size_t c_sz = static_cast<size_t>(c);
            const detail::RawQ8P r0_raw = detail::load_q8p_raw(row0, cols_sz, c_sz);
            const detail::RawQ8P r1_raw = has1 ? detail::load_q8p_raw(row1, cols_sz, c_sz) : detail::RawQ8P{};
            detail::unroll<M>([&]<int Im>() {
                const float *xm = xg + static_cast<size_t>(Im) * ldx_sz + c_sz * 32u;
                float s0 = 0.0f, s1 = 0.0f;
                detail::unroll<8>([&]<int Q>() {
                    const auto xv = detail::load_aligned<sycl::vec<float, 4>, X_ALIGN>(xm + static_cast<size_t>(Q) * 4u);
                    const auto o0 = detail::decode_word4(r0_raw.template word<Q>(), r0_raw.d);
                    s0 = detail::mac4(s0, o0, xv);
                    if (has1) {
                        const auto o1 = detail::decode_word4(r1_raw.template word<Q>(), r1_raw.d);
                        s1 = detail::mac4(s1, o1, xv);
                    }
                });
                acc0.template at<Im>() += s0;
                if (has1) acc1.template at<Im>() += s1;
            });
        }
        detail::unroll<M>([&]<int Im>() {
            const float v0 = ink::sg_sum(sg, acc0.template get<Im>());
            if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = v0;
        });
        if (has1) {
            detail::unroll<M>([&]<int Im>() {
                const float v1 = ink::sg_sum(sg, acc1.template get<Im>());
                if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0 + 1)] = v1;
            });
        }
    }
};

// Arm 3: R=2, grf_size<256>, decode both 32-element rows once (~86 GRF), stream contiguous 128B x[m] shared across R=2.
template <int M>
struct Q8PR2Seq256K {
    static constexpr int GRF_N = 256;
    const uint8_t *W;
    size_t rb;
    int rows, cols;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    int sgw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF_N>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int r0 = (static_cast<int>(it.get_group(0)) * sgw + static_cast<int>(sg.get_group_linear_id())) * 2;
        if (r0 >= rows) return;
        const bool has1 = (r0 + 1 < rows);
        const int lane = static_cast<int>(sg.get_local_linear_id());

        const uint8_t *Wg = ink::gptr(W);
        const float *xg = ink::gptr(x);
        float *yg = ink::gptr(y);

        const uint8_t *row0 = Wg + static_cast<size_t>(r0) * rb;
        const uint8_t *row1 = has1 ? (Wg + static_cast<size_t>(r0 + 1) * rb) : nullptr;
        const size_t cols_sz = static_cast<size_t>(cols);
        const size_t ldx_sz = static_cast<size_t>(ldx);
        const size_t ldy_sz = static_cast<size_t>(ldy);
        const int nc = cols / CHUNK_EL;

        detail::RegVec<M> acc0{}, acc1{};
        for (int c = lane; c < nc; c += SG_SIZE) {
            const size_t c_sz = static_cast<size_t>(c);
            const detail::Dec32 o0 = detail::decode_q8p_32(row0, cols_sz, c_sz);
            const detail::Dec32 o1 = has1 ? detail::decode_q8p_32(row1, cols_sz, c_sz) : detail::Dec32{};
            detail::unroll<M>([&]<int Im>() {
                const float *xm = xg + static_cast<size_t>(Im) * ldx_sz + c_sz * 32u;
                float s0 = 0.0f, s1 = 0.0f;
                detail::unroll<8>([&]<int Q>() {
                    const auto xv = detail::load_aligned<sycl::vec<float, 4>, X_ALIGN>(xm + static_cast<size_t>(Q) * 4u);
                    s0 = detail::mac4(s0, o0.template at<Q>(), xv);
                    if (has1) s1 = detail::mac4(s1, o1.template at<Q>(), xv);
                });
                acc0.template at<Im>() += s0;
                if (has1) acc1.template at<Im>() += s1;
            });
        }
        detail::unroll<M>([&]<int Im>() {
            const float v0 = ink::sg_sum(sg, acc0.template get<Im>());
            if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0)] = v0;
        });
        if (has1) {
            detail::unroll<M>([&]<int Im>() {
                const float v1 = ink::sg_sum(sg, acc1.template get<Im>());
                if (lane == 0) yg[static_cast<size_t>(Im) * ldy_sz + static_cast<size_t>(r0 + 1)] = v1;
            });
        }
    }
};

namespace detail {

template <template <int> class KernelT>
inline sycl::event launch_by_m(sycl::queue &q, const Plan &p) {
    const Spec &s = p.spec();
    const sycl::nd_range<1> nr(sycl::range<1>(p.global_wi()), sycl::range<1>(p.local_wi()));
    auto go = [&]<int Im>() {
        return q.parallel_for(nr, KernelT<Im>{s.W, s.rb, s.rows, s.cols, s.x, s.ldx, s.y, s.ldy, s.sgw});
    };
    switch (s.M) {
    case 1: return go.template operator()<1>();
    case 2: return go.template operator()<2>();
    case 3: return go.template operator()<3>();
    case 4: return go.template operator()<4>();
    case 5: return go.template operator()<5>();
    case 6: return go.template operator()<6>();
    case 7: return go.template operator()<7>();
    case 8: return go.template operator()<8>();
    default: throw std::invalid_argument("df2inj::launch: invalid M");
    }
}

} // namespace detail

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &p) {
    switch (p.arm()) {
    case Arm::R1_SEQ_G128: return detail::launch_by_m<Q8PR1SeqK>(q, p);
    case Arm::R2_IL4_G128: return detail::launch_by_m<Q8PR2Il4K>(q, p);
    case Arm::R2_SEQ_G128: return detail::launch_by_m<Q8PR2Seq128K>(q, p);
    case Arm::R2_SEQ_G256: return detail::launch_by_m<Q8PR2Seq256K>(q, p);
    }
    throw std::invalid_argument("df2inj::launch: invalid Arm");
}

// Production-focused launcher instantiating ONLY the winning R2_IL4_G128 arm for M in [4, 8] (5 kernels, 0 B priv/spill).
inline sycl::event launch_r2_il4_m48(sycl::queue &q, const Plan &p) {
    if (p.arm() != Arm::R2_IL4_G128) throw std::invalid_argument("df2inj::launch_r2_il4_m48: arm must be R2_IL4_G128");
    const Spec &s = p.spec();
    const sycl::nd_range<1> nr(sycl::range<1>(p.global_wi()), sycl::range<1>(p.local_wi()));
    auto go = [&]<int Im>() {
        return q.parallel_for(nr, Q8PR2Il4K<Im>{s.W, s.rb, s.rows, s.cols, s.x, s.ldx, s.y, s.ldy, s.sgw});
    };
    switch (s.M) {
    case 4: return go.template operator()<4>();
    case 5: return go.template operator()<5>();
    case 6: return go.template operator()<6>();
    case 7: return go.template operator()<7>();
    case 8: return go.template operator()<8>();
    default: throw std::invalid_argument("df2inj::launch_r2_il4_m48: M must be in [4, 8]");
    }
}

// Win #61C-1 launcher instantiating R2_IL4_G128 across M in [1, 8] (including accepted prefixes M=1..3, 0 B priv/spill).
inline sycl::event launch_r2_il4_m18(sycl::queue &q, const Plan &p) {
    if (p.arm() != Arm::R2_IL4_G128) throw std::invalid_argument("df2inj::launch_r2_il4_m18: arm must be R2_IL4_G128");
    const Spec &s = p.spec();
    const sycl::nd_range<1> nr(sycl::range<1>(p.global_wi()), sycl::range<1>(p.local_wi()));
    auto go = [&]<int Im>() {
        return q.parallel_for(nr, Q8PR2Il4K<Im>{s.W, s.rb, s.rows, s.cols, s.x, s.ldx, s.y, s.ldy, s.sgw});
    };
    switch (s.M) {
    case 1: return go.template operator()<1>();
    case 2: return go.template operator()<2>();
    case 3: return go.template operator()<3>();
    case 4: return go.template operator()<4>();
    case 5: return go.template operator()<5>();
    case 6: return go.template operator()<6>();
    case 7: return go.template operator()<7>();
    case 8: return go.template operator()<8>();
    default: throw std::invalid_argument("df2inj::launch_r2_il4_m18: M must be in [1, 8]");
    }
}

#endif // INK_DF2INJ_HOST_ONLY

} // namespace ink::df2inj
