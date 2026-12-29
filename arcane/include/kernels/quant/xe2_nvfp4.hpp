#pragma once
// shared/xe2_nvfp4.hpp — NVFP4 (ggml NVFP4: 64-value blocks, 4 UE4M3 scales + 32 E2M1 code bytes) dense GEMM and MoE
// expert kernels for Xe2 (Arc Pro B70) on the matrix engines. Namespace b70::nvfp4.
//
// Exactness contract (identical to the Inkling-2 Mega-Win #62 expert arithmetic, bit for bit, for every step size):
//   * input x (fp32) -> three bf16 parts x1 = bf16_rne(x), x2 = bf16_rne(x - x1), x3 = bf16_rne(x - x1 - x2)
//     (x = x1 + x2 + x3 exactly);
//   * weight = E2M1 x UE4M3 scale: at most 6 significant bits, so it IS a bf16 (exact; the sign of zero follows the code's
//     sign bit, UE4M3 0x7F -> +0, bit 7 of the scale byte ignored);
//   * one output (row of the token tile, weight row n) runs over segments of SEG = 16 steps of 16 inputs:
//       c1 = c23 = +0; per step c1 = DPAS(c1, x1, w); c23 = DPAS(c23, x2, w); c23 = DPAS(c23, x3, w);
//       segment partial = c1 + c23; total = +0, then total = total + partial for segments in ascending order;
//     DPAS rows are independent, so the bits of a row do not depend on the repeat count (1/2/4/8) or the other rows.
//   * MoE gate|up: H = act(total_gate, total_up) with the per-expert F32 scale s applied first (g * s, u * s);
//       SITU   a = (tanh(g * (1/beta)) * beta) * (1 / (1 + exp(-g))); u = lb > 0 ? tanh(u * (1/lb)) * lb : u; H = a * u
//       SWIGLU a = g / (1 + exp(-g)); H = a * u          GEGLU (tanh form, as shared/xe2_gemv.hpp) H = a * u
//   * MoE down: y[slot][row] = total over the slot's H (split into parts the same way); down_reduce:
//       out[t][c] = sum over k = 0..top_k-1 ascending of (y * escale[e]) * w[t][k], the first term taken as is
//       (acc = v0; acc = acc + vk), out-of-shard experts (exp_lo..exp_hi) skipped before anything of theirs is read.
// The segment parallelism below (one sub-group per segment, partials folded in order from SLM) preserves every one of
// these operations and their order; it only changes which hardware thread runs them.
//
// Weight layout ("NVT tiles", one matrix of rows x K, rows % 16 == 0, K % 64 == 0; experts back to back, stride
// tile_words(rows, K)): 16-row blocks; within a block 4-step passes (a pass = 64 inputs = one ggml block): 576 bytes =
// 4 x [16 rows x 8 code bytes] then [16 rows x 4 scale bytes], i.e. as uint32 words relative to the pass:
//   code words of step i, row n: 32 i + n (low 4 bytes), 32 i + 16 + n (high 4 bytes); scale word of row n: 128 + n
//   (byte i = step i's UE4M3). Same size as the ggml tensor (36 bytes per 64 values). pack_tiles_host() builds it.
//   (A pass is two sub-group block reads: lane n gets word 16 m + n, m = 0..7, = step m / 2's low (m even) / high
//   (m odd) code word of row n, then the scale word 128 + n.)
//
// Paths (all the same bits): M <= 8 (decode / verify): "leader" grouping inside the kernel (the work-group of a slot
// whose expert appears first at that slot gathers every slot of that expert: <= M rows, one DPAS tile of RC = 1/2/4/8
// rows), input split on the fly. M > 8 (prefill): a one-work-group grouping kernel (deterministic: slots in ascending
// order per expert, tiles of 16 rows), a gather-split kernel (parts in DPAS-A order, [tile][step][part][16 rows][16]),
// product kernels with two RC = 8 tiles per B operand, and (down) the ordered combine.
//
// Kernel rules: grf_size<128>, SG16, 0 B spill / private / scratch (audited), no depends_on (launchers assume an in-order
// queue), no reinterpret_cast type punning (weights are uint32 words, vector loads via sycl::vec::load on decorated
// global multi_ptrs), nullable pointers are only offset on the paths that use them.

#include "prof_hook.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

// Host pass only: the DPAS operand ext_vectors (32 bytes) are passed by value between the device helpers, which clang
// flags as an AVX ABI change when it compiles the kernels for the host; those functions never run on the host.
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif

typedef int b70nv_int8 __attribute__((ext_vector_type(8)));
typedef short b70nv_short2 __attribute__((ext_vector_type(2)));
typedef short b70nv_short4 __attribute__((ext_vector_type(4)));
typedef short b70nv_short8 __attribute__((ext_vector_type(8)));
typedef unsigned short b70nv_ushort8 __attribute__((ext_vector_type(8)));
typedef unsigned int b70nv_uint8 __attribute__((ext_vector_type(8)));
typedef float b70nv_float2 __attribute__((ext_vector_type(2)));
typedef float b70nv_float4 __attribute__((ext_vector_type(4)));
typedef float b70nv_float8 __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
// cl_intel_subgroup_matrix_multiply_accumulate, sub-group size 16, bf16 x bf16 -> f32, K = 16, M = 1 / 2 / 4 / 8
SYCL_EXTERNAL float intel_sub_group_bf16_bf16_matrix_mad_k16(short a, b70nv_int8 b, float acc);
SYCL_EXTERNAL b70nv_float2 intel_sub_group_bf16_bf16_matrix_mad_k16(b70nv_short2 a, b70nv_int8 b, b70nv_float2 acc);
SYCL_EXTERNAL b70nv_float4 intel_sub_group_bf16_bf16_matrix_mad_k16(b70nv_short4 a, b70nv_int8 b, b70nv_float4 acc);
SYCL_EXTERNAL b70nv_float8 intel_sub_group_bf16_bf16_matrix_mad_k16(b70nv_short8 a, b70nv_int8 b, b70nv_float8 acc);
#endif

namespace b70::nvfp4 {

constexpr int SG = 16;           // sub-group size
constexpr int SEG = 16;          // steps per segment
constexpr int PASS_WORDS = 144;  // uint32 words of one 4-step pass of one 16-row block (576 bytes)
constexpr int STEP_WORDS = 36;   // PASS_WORDS / 4
constexpr int TS = 16;           // prefill tile rows (two RC = 8 DPAS tiles)
constexpr int MAX_SEG_WORKERS = 16;
constexpr int SMALL_SLOTS = 64;  // the M <= 8 paths: at most 64 slots (M x top_k)

enum class Act : int { SITU = 0, SWIGLU = 1, GEGLU = 2 };
struct ActParams {
    Act act = Act::SITU;
    float beta = 4.0f;          // SITU
    float linear_beta = 25.0f;  // SITU (<= 0: no clamp of the up value)
};

// ---------------------------------------------------------------------------------------------------------------------
// Host: layout
inline size_t tile_words(int rows, int K) { return (size_t)rows * ((size_t)K / 64u) * 9u; }
inline bool shape_ok(int rows, int K) { return rows > 0 && K > 0 && rows % 16 == 0 && K % 64 == 0; }

// one matrix of ggml NVFP4 rows (rows x K, row r at src + r * (K / 64) * 36) -> NVT tiles (tile_words(rows, K) words)
inline void pack_tiles_host(const uint8_t *src, int rows, int K, uint32_t *dst) {
    if (!shape_ok(rows, K)) throw std::runtime_error("nvfp4::pack_tiles_host: rows % 16 and K % 64 required");
    const int steps = K / 16, nb = K / 64;
    const size_t rb = (size_t)nb * 36;
    for (int r = 0; r < rows; ++r) {
        const int b = r / 16, n = r % 16;
        const uint8_t *row = src + (size_t)r * rb;
        for (int j = 0; j < nb; ++j) { // ggml block j = pass j
            const uint8_t *blk = row + (size_t)j * 36;
            uint32_t *pw = dst + ((size_t)b * steps + (size_t)j * 4) * STEP_WORDS;
            uint32_t sc = 0;
            for (int i = 0; i < 4; ++i) {
                uint32_t lo, hi;
                std::memcpy(&lo, blk + 4 + 8 * i, 4);
                std::memcpy(&hi, blk + 4 + 8 * i + 4, 4);
                pw[32 * i + n] = lo;
                pw[32 * i + 16 + n] = hi;
                sc |= (uint32_t)blk[i] << (8 * i);
            }
            pw[128 + n] = sc;
        }
    }
}

// Decode-only compact layout. The allocation and expert stride are unchanged; code steps are contiguous and the scale
// area holds descriptors plus a lossless base/residual payload. Prefill continues to use NVT.
enum class WeightFormat : int { NVT = 0, COMPACT = 1 };
struct CompactStats {
    size_t payload_bytes = 0, raw_scale_bytes = 0;
    uint64_t groups[5] = {}; // widths 0, 4, 5, 6, 8
};

namespace detail {
constexpr uint32_t cd_base(uint32_t d) { return d & 0xFFu; }
constexpr uint32_t cd_width(uint32_t d) { return (d >> 8) & 0xFu; }
constexpr uint32_t cd_off16(uint32_t d) { return d >> 12; }
constexpr uint32_t cd_make(uint32_t base, uint32_t w, uint32_t off16) { return base | (w << 8) | (off16 << 12); }
constexpr int cd_low_words(int ns) { return ns > 8 ? 2 : 1; }
constexpr int cd_hi_steps(int ns) { return ns > 8 ? 16 : ns; }
constexpr size_t cd_group_bytes(uint32_t w, int ns) {
    if (!w) return 0;
    const size_t raw = (size_t)16 * (size_t)cd_low_words(ns) * 4u + (size_t)2 * (size_t)cd_hi_steps(ns) * (w - 4u);
    return (raw + 15u) & ~(size_t)15u;
}
struct CompactRow { uint32_t lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0; };
constexpr uint32_t cd_spread_nib(uint32_t x) {
    x &= 0xFFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
}
constexpr uint32_t cd_spread_crumb(uint32_t x) {
    x &= 0xFFu;
    x = (x | (x << 12)) & 0x000F000Fu;
    return (x | (x << 6)) & 0x03030303u;
}
inline CompactRow cd_encode_row(const uint8_t *res, int ns, uint32_t w) {
    CompactRow o;
    for (int k = 0; k < ns; ++k) {
        const uint32_t r = res[k], p = (uint32_t)k >> 2, i = (uint32_t)k & 3u;
        const uint32_t lo = r & 0xFu, hi = r >> 4, sh = 8u * i + 4u * (p & 1u);
        if (ns == 4) o.lo0 |= lo << (4u * i);
        else if (p >> 1) o.lo1 |= lo << sh;
        else o.lo0 |= lo << sh;
        if (w == 8) {
            if (ns == 4) o.hi0 |= hi << (4u * i);
            else if (p >> 1) o.hi1 |= hi << sh;
            else o.hi0 |= hi << sh;
        } else if (w == 6) {
            const uint32_t hsh = ns == 4 ? 2u * i : ns == 8 ? 4u * i + 2u * p : 8u * i + 2u * p;
            o.hi0 |= (hi & 3u) << hsh;
        } else if (w == 5) {
            const uint32_t hsh = ns == 8 ? 2u * i + p : 4u * i + p;
            o.hi0 |= (hi & 1u) << hsh;
        }
    }
    return o;
}
inline CompactRow cd_load_row(const uint32_t *pay, uint32_t d, int ns, int ln) {
    CompactRow r;
    const uint32_t w = cd_width(d);
    if (!w) return r;
    const int lw = cd_low_words(ns);
    if (lw == 2) {
#ifdef __SYCL_DEVICE_ONLY__
        sycl::vec<uint32_t, 2> v;
        v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(pay + ln * 2));
        r.lo0 = v[0]; r.lo1 = v[1];
#else
        r.lo0 = pay[2 * ln]; r.lo1 = pay[2 * ln + 1];
#endif
    } else {
        r.lo0 = pay[ln];
    }
    const uint32_t *hp = pay + 16 * lw;
    const uint32_t hbits = (uint32_t)cd_hi_steps(ns) * (w - 4u);
    if (!hbits) return r;
    // Full and eight-step segments have naturally aligned 8/16/32/64-bit rows. Avoid synthesizing a 64-bit
    // sliding window when the payload row is already one scalar (or two for 64 bits).
    if (hbits == 64u) { r.hi0 = hp[2 * ln]; r.hi1 = hp[2 * ln + 1]; return r; }
    if (hbits == 32u) { r.hi0 = hp[ln]; return r; }
    if (hbits == 16u) { r.hi0 = hp[ln >> 1] >> (16 * (ln & 1)); return r; }
    if (hbits == 8u) { r.hi0 = hp[ln >> 2] >> (8 * (ln & 3)); return r; }
    if (hbits == 4u) { r.hi0 = hp[ln >> 3] >> (4 * (ln & 7)); return r; }
    const uint32_t bit = (uint32_t)ln * hbits, sh = bit & 31u, wi = bit >> 5;
    const uint32_t h0 = hp[wi], h1 = sh + hbits > 32u ? hp[wi + 1] : 0u;
    const uint64_t hv = ((uint64_t)h0 | ((uint64_t)h1 << 32)) >> sh;
    r.hi0 = (uint32_t)hv;
    r.hi1 = (uint32_t)(hv >> 32);
    return r;
}
inline void cd_expand_row(const CompactRow &r, uint32_t d, int ns, uint32_t *x) {
    const uint32_t w = cd_width(d);
    if (ns == 4) {
        x[0] = w ? cd_spread_nib(r.lo0) : 0u;
        x[1] = x[2] = x[3] = 0u;
        if (w == 8) x[0] |= (cd_spread_nib(r.hi0) << 4) & 0xF0F0F0F0u;
        else if (w == 6) x[0] |= (cd_spread_crumb(r.hi0) << 4) & 0x30303030u;
    } else {
        x[0] = r.lo0 & 0x0F0F0F0Fu;
        x[1] = (r.lo0 >> 4) & 0x0F0F0F0Fu;
        x[2] = r.lo1 & 0x0F0F0F0Fu;
        x[3] = (r.lo1 >> 4) & 0x0F0F0F0Fu;
        if (w == 8) {
            x[0] |= (r.hi0 << 4) & 0xF0F0F0F0u; x[1] |= r.hi0 & 0xF0F0F0F0u;
            x[2] |= (r.hi1 << 4) & 0xF0F0F0F0u; x[3] |= r.hi1 & 0xF0F0F0F0u;
        } else if (w == 6) {
            const uint32_t f = ns >= 12 ? r.hi0 : cd_spread_nib(r.hi0);
            x[0] |= (f << 4) & 0x30303030u; x[1] |= (f << 2) & 0x30303030u;
            x[2] |= f & 0x30303030u; x[3] |= (f >> 2) & 0x30303030u;
        } else if (w == 5) {
            const uint32_t f = ns >= 12 ? cd_spread_nib(r.hi0) : cd_spread_crumb(r.hi0);
            x[0] |= (f << 4) & 0x10101010u; x[1] |= (f << 3) & 0x10101010u;
            x[2] |= (f << 2) & 0x10101010u; x[3] |= (f << 1) & 0x10101010u;
        }
    }
    const uint32_t b4 = cd_base(d) * 0x01010101u;
    for (int p = 0; p < 4; ++p) x[p] += b4;
}
} // namespace detail

// Packs and certifies one matrix. Every reconstructed scale byte is compared with the source before this returns.
inline void pack_tiles_compact_host(const uint8_t *src, int rows, int K, uint32_t *dst, CompactStats *stats = nullptr) {
    using namespace detail;
    if (!shape_ok(rows, K)) throw std::runtime_error("nvfp4::pack_tiles_compact_host: rows % 16 and K % 64 required");
    const int steps = K / 16, nb = K / 64, nblk = rows / 16, nseg = (steps + SEG - 1) / SEG;
    const size_t rb = (size_t)nb * 36, words = tile_words(rows, K), code_words = (size_t)nblk * steps * 32u;
    const size_t desc_words = (size_t)nblk * nseg, pay_off = (code_words + desc_words + 15u) & ~(size_t)15u;
    if (pay_off > words) throw std::runtime_error("nvfp4 compact: no payload area");
    {
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(src), s1 = s0 + (size_t)rows * rb;
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst), d1 = d0 + words * 4u;
        if (s0 < d1 && d0 < s1) throw std::runtime_error("nvfp4 compact: overlapping src and dst buffers");
    }
    CompactStats local_stats{};
    std::memset(dst, 0, words * 4u);
    for (int r = 0; r < rows; ++r) {
        const int b = r / 16, n = r % 16;
        const uint8_t *row = src + (size_t)r * rb;
        for (int j = 0; j < nb; ++j) {
            const uint8_t *blk = row + (size_t)j * 36;
            for (int i = 0; i < 4; ++i) {
                uint32_t lo, hi;
                std::memcpy(&lo, blk + 4 + 8 * i, 4); std::memcpy(&hi, blk + 4 + 8 * i + 4, 4);
                uint32_t *cw = dst + ((size_t)b * steps + (size_t)j * 4 + i) * 32u + 2 * n;
                cw[0] = lo; cw[1] = hi;
            }
        }
    }
    auto source_scale = [&](int b, int n, int k) {
        return (uint32_t)src[((size_t)(16 * b + n) * nb + k / 4) * 36u + (k & 3)];
    };
    size_t run = 0;
    for (int b = 0; b < nblk; ++b)
        for (int g = 0; g < nseg; ++g) {
            const int ns = std::min(SEG, steps - g * SEG);
            uint32_t mn = 255, mx = 0;
            for (int n = 0; n < 16; ++n)
                for (int k = 0; k < ns; ++k) {
                    const uint32_t s = source_scale(b, n, g * SEG + k); mn = std::min(mn, s); mx = std::max(mx, s);
                }
            uint32_t w = mx == mn ? 0u : mx - mn < 16 ? 4u : mx - mn < 32 ? 5u : mx - mn < 64 ? 6u : 8u;
            if (ns == 4 && w == 5) w = 6;
            if (run / 16u > 0xFFFFFu || pay_off * 4u + cd_group_bytes(w, ns) + run > words * 4u)
                throw std::runtime_error("nvfp4 compact: residual payload exceeds the NVT allocation");
            dst[code_words + (size_t)b * nseg + g] = cd_make(mn, w, (uint32_t)(run / 16u));
            run += cd_group_bytes(w, ns);
            ++local_stats.groups[w == 0 ? 0 : w == 4 ? 1 : w == 5 ? 2 : w == 6 ? 3 : 4];
            local_stats.raw_scale_bytes += (size_t)16 * ns;
        }
    for (int b = 0; b < nblk; ++b)
        for (int g = 0; g < nseg; ++g) {
            const int ns = std::min(SEG, steps - g * SEG);
            const uint32_t d = dst[code_words + (size_t)b * nseg + g], w = cd_width(d);
            if (!w) continue;
            uint32_t *pg = dst + pay_off + cd_off16(d) * 4u;
            const int lw = cd_low_words(ns);
            uint32_t *hp = pg + 16 * lw;
            for (int n = 0; n < 16; ++n) {
                uint8_t res[SEG];
                for (int k = 0; k < ns; ++k) res[k] = (uint8_t)(source_scale(b, n, g * SEG + k) - cd_base(d));
                const CompactRow cr = cd_encode_row(res, ns, w);
                pg[n * lw] = cr.lo0;
                if (lw == 2) pg[n * 2 + 1] = cr.lo1;
                const uint32_t hbits = (uint32_t)cd_hi_steps(ns) * (w - 4u);
                if (!hbits) continue;
                const uint32_t bit = (uint32_t)n * hbits, sh = bit & 31u, wi = bit >> 5;
                const uint64_t hv = (uint64_t)cr.hi0 | ((uint64_t)cr.hi1 << 32);
                if (hbits == 64u) { hp[wi] = cr.hi0; hp[wi + 1] = cr.hi1; }
                else {
                    hp[wi] |= (uint32_t)(hv << sh);
                    if (sh + hbits > 32u) hp[wi + 1] |= (uint32_t)(hv >> (32u - sh));
                }
            }
        }
    for (int b = 0; b < nblk; ++b)
        for (int g = 0; g < nseg; ++g) {
            const int ns = std::min(SEG, steps - g * SEG);
            const uint32_t d = dst[code_words + (size_t)b * nseg + g];
            const uint32_t *pg = dst + pay_off + cd_off16(d) * 4u;
            for (int n = 0; n < 16; ++n) {
                uint32_t x[4];
                cd_expand_row(cd_load_row(pg, d, ns, n), d, ns, x);
                for (int k = 0; k < ns; ++k)
                    if (((x[k / 4] >> (8 * (k & 3))) & 0xFFu) != source_scale(b, n, g * SEG + k))
                        throw std::runtime_error("nvfp4 compact: internal lossless certificate failed");
            }
        }
    if (stats) {
        for (int i = 0; i < 5; ++i) stats->groups[i] += local_stats.groups[i];
        stats->raw_scale_bytes += local_stats.raw_scale_bytes;
        stats->payload_bytes += run;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers
namespace detail {

template <int RC> struct DV;
template <> struct DV<1> { using A = short; using C = float; };
template <> struct DV<2> { using A = b70nv_short2; using C = b70nv_float2; };
template <> struct DV<4> { using A = b70nv_short4; using C = b70nv_float4; };
template <> struct DV<8> { using A = b70nv_short8; using C = b70nv_float8; };

template <int RC> inline typename DV<RC>::C dpas(typename DV<RC>::A a, b70nv_int8 b, typename DV<RC>::C c) {
#ifdef __SYCL_DEVICE_ONLY__
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}
template <int RC> inline void a_set(typename DV<RC>::A &a, int i, short v) {
    if constexpr (RC == 1) { (void)i; a = v; }
    else a[i] = v;
}
template <int RC> inline float c_get(const typename DV<RC>::C &c, int i) {
    if constexpr (RC == 1) { (void)i; return c; }
    else return c[i];
}
template <int RC> inline typename DV<RC>::C c_zero() {
    if constexpr (RC == 1) return 0.0f;
    else return typename DV<RC>::C(0.0f);
}

inline uint16_t bf_rn(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf_f(uint16_t b) { return sycl::bit_cast<float>((uint32_t)b << 16); }
inline void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}

// UE4M3 scale x 2^15 (the code halves below carry 2^-15): half bits (sc << 7) & 0x3F80 = ue4m3 x 2^-7 exactly, x 2^22
inline float scale_of(uint32_t sc) {
    const uint32_t hb = (sc << 7) & 0x3F80u;
    const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)hb) * 0x1p22f;
    return (sc & 0xFFu) == 0x7Fu ? 0.0f : d;
}
// two codes (bits 9-SH.. and 25-SH..) as two halves, each kv(code) x 2^-15 with the code's sign
template <int SH> inline uint32_t hpair(uint32_t w) {
    const uint32_t m = SH >= 0 ? (w << (SH >= 0 ? SH : 0)) : (w >> (SH < 0 ? -SH : 0));
    constexpr int S3 = SH + 3;
    const uint32_t s = S3 >= 0 ? (w << (S3 >= 0 ? S3 : 0)) : (w >> (S3 < 0 ? -S3 : 0));
    return (m & 0x0E000E00u) | (s & 0x80008000u);
}
inline float h2f(uint32_t h16) { return (float)sycl::bit_cast<sycl::half>((uint16_t)(h16 & 0xFFFFu)); }
// bf16 pair word of two exact products (the low 16 bits of each float are zero)
inline uint32_t pw(uint32_t ha, uint32_t hb, float d) {
    return (sycl::bit_cast<uint32_t>(h2f(ha) * d) >> 16) | sycl::bit_cast<uint32_t>(h2f(hb) * d);
}
// the B operand of one step for this lane's row: word j = bf16(value 2j) | bf16(value 2j + 1) << 16; value i < 8 = low
// nibble of code byte i, 8 + i = its high nibble
inline b70nv_int8 decode_b(uint32_t lo, uint32_t hi, uint32_t sc) {
    const float d = scale_of(sc);
    b70nv_int8 b;
    {
        const uint32_t p9 = hpair<9>(lo), p1 = hpair<1>(lo), p5 = hpair<5>(lo), pm = hpair<-3>(lo);
        b[0] = (int)pw(p9, p1, d);
        b[1] = (int)pw(p9 >> 16, p1 >> 16, d);
        b[4] = (int)pw(p5, pm, d);
        b[5] = (int)pw(p5 >> 16, pm >> 16, d);
    }
    {
        const uint32_t p9 = hpair<9>(hi), p1 = hpair<1>(hi), p5 = hpair<5>(hi), pm = hpair<-3>(hi);
        b[2] = (int)pw(p9, p1, d);
        b[3] = (int)pw(p9 >> 16, p1 >> 16, d);
        b[6] = (int)pw(p5, pm, d);
        b[7] = (int)pw(p5 >> 16, pm >> 16, d);
    }
    return b;
}

inline float act_eval(int act, float g, float u, float s, bool sc, float beta, float lb) {
    if (sc) { g = g * s; u = u * s; }
    if (act == (int)Act::SITU) {
        const float a = (sycl::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + sycl::exp(-g)));
        if (lb > 0.0f) u = sycl::tanh(u * (1.0f / lb)) * lb;
        return a * u;
    }
    if (act == (int)Act::GEGLU) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float a = 0.5f * g * (1.0f + sycl::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g)));
        return a * u;
    }
    const float a = g / (1.0f + sycl::exp(-g));
    return a * u;
}

template <class T> inline auto gptr(T *p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}
// one pass of one 16-row block (wp 16-byte aligned: tile bases are, passes are 576 bytes): two sub-group block reads
inline void load_pass(const uint32_t *wp, int ln, uint32_t (&cw)[8], uint32_t &sc) {
#ifdef __SYCL_DEVICE_ONLY__
    (void)ln;
    const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(wp);
    const b70nv_uint8 v = __spirv_SubgroupBlockReadINTEL<b70nv_uint8>(mp.get_decorated());
#pragma unroll
    for (int m = 0; m < 8; ++m) cw[m] = v[m];
    const auto ms = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(wp + 128);
    sc = __spirv_SubgroupBlockReadINTEL<uint32_t>(ms.get_decorated());
#else
    for (int m = 0; m < 8; ++m) cw[m] = wp[16 * m + ln];
    sc = wp[128 + ln];
#endif
}
inline void load_code_step(const uint32_t *wp, int ln, uint32_t (&cw)[2]) {
    sycl::vec<uint32_t, 2> v;
    v.load(0, gptr(wp + 2 * ln));
    cw[0] = v[0]; cw[1] = v[1];
}
inline uint16_t block_read1(const uint16_t *p, int ln) {
#ifdef __SYCL_DEVICE_ONLY__
    (void)ln;
    const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated());
#else
    return p[ln];
#endif
}
inline b70nv_ushort8 block_read8(const uint16_t *p, int ln) {
#ifdef __SYCL_DEVICE_ONLY__
    (void)ln;
    const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<b70nv_ushort8>(mp.get_decorated());
#else
    b70nv_ushort8 r;
    for (int i = 0; i < 8; ++i) r[i] = p[i * SG + ln];
    return r;
#endif
}

#define B70_NVFP4_PROPS                                                                     \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                       \
        return sycl::ext::oneapi::experimental::properties{                                 \
            sycl::ext::intel::experimental::grf_size<128>,                                   \
            sycl::ext::oneapi::experimental::sub_group_size<SG>};                           \
    }

enum : int { KIND_PLAIN = 0, KIND_GATEUP = 1 };
// row sources: DENSE token tiles; LEADER (M <= 8, no list): the work-group of a slot whose expert appears there first
// takes the step's token rows (row t = token t); TILES (prefill): grouped 16-row tiles; LIST (M = 2..8 with a
// workspace): one work-group row per entry of the leader list, its expert's n tokens as rows 0..n-1 of an RC = 1/2/4/8
// tile chosen per expert (rc_for(n))
enum : int { ROWS_DENSE = 0, ROWS_LEADER = 1, ROWS_TILES = 2, ROWS_LIST = 3 };
// inputs: AIN 0 fp32 rows split on the fly (roff = fp32 row offsets); AIN 1 bf16 parts, rows contiguous in the tile
// (prefill tiles, the down kernel's H parts); AIN 2 bf16 parts, rows gathered (roff = row offsets in a part block)
constexpr int LEAD_W = 6;  // leader list entry: expert, n, tokens (4 + 4 bytes), k (4 + 4 bytes)

inline int rc_for(int m) { return m <= 1 ? 1 : m <= 2 ? 2 : m <= 4 ? 4 : 8; }

// The product kernel. Work-group = one source of rows (dim 0) x G 16-row weight blocks (dim 1: G = 2 for gate|up: the
// gate block and the up block of the same 16 output features; G = BS for plain). BS = 1: the G blocks go to G groups of
// NW segment-worker sub-groups; BS = 2: every sub-group runs both blocks of its segments on the same A operands. Each
// sub-group computes the segment partials (c1 + c23) of its segments for the tile's rows into SLM; after one barrier
// the sub-groups fold them in segment order and run the epilogue. RC = the tile's DPAS rows (ROWS_LIST: the largest;
// the expert's own tile size is picked at run time, uniform over the work-group).
template <int RC, int NT, int KIND, int ROWS, int AIN, int BS = 1, int PF = -1, bool CMP = false,
          bool DYNAMIC_TILE = false>
struct ProdK {
    static_assert(BS == 1 || BS == 2, "BS: 1 or 2 blocks per sub-group");
    static_assert(KIND == KIND_GATEUP || BS == 1 || NT == 1, "plain BS = 2: one tile");
    static_assert(ROWS != ROWS_LIST || (RC == 8 && NT == 1), "list: RC 8 tile, rows picked per expert");
    static_assert(!DYNAMIC_TILE || (ROWS == ROWS_TILES && RC == 8 && NT == 2 && AIN == 1),
                  "dynamic tiles: two RC8 slots in a 16-row part tile");
    static constexpr int R = RC * NT;                       // rows of the tile (and the parts' row pitch)
    // 16-row blocks per work-group (gate|up: G / 2 pairs of a gate and an up block of the same 16 features)
    static constexpr int G = KIND == KIND_GATEUP ? 2 : BS;
    static constexpr int GS = BS >= 2 ? 1 : G;  // sub-group groups (BS 1: the blocks split across sub-groups)
    static constexpr int NBS = BS >= 2 ? BS : 1; // blocks per sub-group
    static constexpr int FPW = KIND == KIND_GATEUP ? G / 2 : G; // 16-feature output blocks per work-group
    // seg(): the next pass loaded one pass ahead, except with RC 8 single tiles (fp32 rows: no room; parts with two
    // blocks: measured slower)
    template <int RCX> static constexpr int pfe() { return PF >= 0 ? PF : (RCX == 8 && NT == 1) ? 0 : 1; }
    const uint32_t *W = nullptr;  // NVT tiles (expert e_local at W + e_local * estride)
    size_t estride = 0;           // words per expert (0 for dense)
    const uint32_t *raw = nullptr; // COMPACT list kernels: [local expert][block][four-step pass][lane]
    size_t raw_estride = 0;        // RAW8 words per local expert
    int K = 0, steps = 0, nseg = 0, nw = 0;
    int nout = 0;                 // output features: N (plain) or FF (gate|up)
    // inputs
    const float *X = nullptr; size_t ldx = 0;  // AIN 0: dense token rows; gate|up token rows; down slot rows
    const uint16_t *P = nullptr;                // AIN 1: [tile][steps][3][R][16]; AIN 2: [steps][3][apitch][16]
    int apitch = 8;                             // AIN 2: rows per part block
    int M = 0;                                  // tokens of the step
    const int32_t *ids = nullptr; int top_k = 1, nslots = 0, exp_lo = 0, exp_hi = 0;
    const int32_t *ntiles = nullptr, *tile_exp = nullptr, *tile_n = nullptr, *tile_slot = nullptr;
    const uint32_t *lead = nullptr;  // ROWS_LIST: [0] count, then LEAD_W words per entry (SplitRowsK)
    // outputs
    float *Y = nullptr; size_t ldy = 0;
    uint16_t *Hp = nullptr;       // LEADER / LIST gate|up (nullable): H parts of the tile, [src][FF/16][3][R][16]
    const float *bias = nullptr;  // dense only (nullable)
    const float *escale = nullptr; int act = 0; float beta = 4.0f, lb = 25.0f;
    sycl::local_accessor<float, 1> part;   // [nseg][G][R][16]
    B70_NVFP4_PROPS

    // AIN 0 row r (r < RC, NT == 1): its input row index, or -1 (a zero row). ROWS_DENSE: token src * R + r;
    // ROWS_LEADER: token r, when it routes to the work-group's expert (kp byte r = its first such k, 0xFF none):
    // gate|up reads the token's row, down reads the slot's row.
    int row_of(int src, int r, uint64_t kp) const {
        if constexpr (ROWS == ROWS_DENSE) {
            const int t = src * R + r;
            return t < M ? t : -1;
        } else {
            const int k = (int)((kp >> (8 * r)) & 0xFFu);
            if (r >= M || k == 0xFF) return -1;
            return KIND == KIND_GATEUP ? r : r * top_k + k;
        }
    }
    // the weight block of block b of the work-group
    int block_of(int fb, int b) const {
        if constexpr (KIND == KIND_GATEUP) return (b & 1) ? nout / 16 + fb * FPW + b / 2 : fb * FPW + b / 2;
        else return G * fb + b;
    }

    // segment partials (c1 + c23) of one segment for this sub-group's BS weight blocks (wb[b] at step 0), RCX rows
    // ro[r] (AIN 0 / 2): row r's offset (fp32 row x ldx / row x 16 in a part block), -1 a zero row
    // NTX is the number of adjacent DPAS tiles computed by this call. R remains the storage pitch, so a dynamic
    // 16-row tile can compute only its live RCX rows (NTX=1) without changing the packed A or partial layouts.
    template <int RCX, int NB, int NTX = NT, int FIXED_STEPS = 0>
    void seg(const uint32_t *we, const int (&bi)[NB], int ln, const uint32_t *const (&wb)[NB], int sgm,
             const uint16_t *ptile, const int (&ro)[RCX], typename DV<RCX>::C (&out)[NB][NTX],
             const uint32_t *pre = nullptr, int el = -1) const {
        using A = typename DV<RCX>::A;
        using C = typename DV<RCX>::C;
        const int nsteps = FIXED_STEPS ? FIXED_STEPS : steps;
        // The 72-step down projection has only eight steps in its fifth segment.
        const int k0 = sgm * SEG;
        const int ns = FIXED_STEPS && FIXED_STEPS % SEG == 0 ? SEG : sycl::min(SEG, nsteps - k0);
        C c1[NB][NTX], c23[NB][NTX];
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
            for (int j = 0; j < NTX; ++j) { c1[b][j] = c_zero<RCX>(); c23[b][j] = c_zero<RCX>(); }
        // the A operands of step k, tile j
        auto load_a = [&](int k, int j, A &a0, A &a1, A &a2) {
            if constexpr (AIN == 0) {
                static_assert(NTX == 1, "fp32 input: one tile");
                (void)j;
#pragma unroll
                for (int r = 0; r < RCX; ++r) {
                    uint16_t h0 = 0, h1 = 0, h2 = 0;
                    if (ro[r] >= 0) split3(X[(uint32_t)ro[r] + (uint32_t)k * 16 + (uint32_t)ln], h0, h1, h2);
                    a_set<RCX>(a0, r, (short)h0);
                    a_set<RCX>(a1, r, (short)h1);
                    a_set<RCX>(a2, r, (short)h2);
                }
            } else if constexpr (AIN == 1) {
                const uint16_t *pk = ptile + (size_t)k * (3 * R * 16) + (size_t)j * RCX * 16;
                if constexpr (RCX == 8) {
                    a0 = sycl::bit_cast<b70nv_short8>(block_read8(pk, ln));
                    a1 = sycl::bit_cast<b70nv_short8>(block_read8(pk + R * 16, ln));
                    a2 = sycl::bit_cast<b70nv_short8>(block_read8(pk + 2 * R * 16, ln));
                } else {
#pragma unroll
                    for (int r = 0; r < RCX; ++r) {
                        a_set<RCX>(a0, r, (short)(CMP ? block_read1(pk + r * 16, ln) : pk[r * 16 + ln]));
                        a_set<RCX>(a1, r, (short)(CMP ? block_read1(pk + R * 16 + r * 16, ln) : pk[R * 16 + r * 16 + ln]));
                        a_set<RCX>(a2, r, (short)(CMP ? block_read1(pk + 2 * R * 16 + r * 16, ln) : pk[2 * R * 16 + r * 16 + ln]));
                    }
                }
            } else {
                static_assert(NTX == 1, "gathered parts: one tile");
                (void)j;
                const uint16_t *pk = ptile + (size_t)k * (3 * apitch * 16);
#pragma unroll
                for (int r = 0; r < RCX; ++r) {
                    a_set<RCX>(a0, r, (short)(ro[r] >= 0 ? (CMP ? block_read1(pk + ro[r], ln) : pk[ro[r] + ln]) : 0));
                    a_set<RCX>(a1, r, (short)(ro[r] >= 0 ? (CMP ? block_read1(pk + apitch * 16 + ro[r], ln) : pk[apitch * 16 + ro[r] + ln]) : 0));
                    a_set<RCX>(a2, r, (short)(ro[r] >= 0 ? (CMP ? block_read1(pk + 2 * apitch * 16 + ro[r], ln) : pk[2 * apitch * 16 + ro[r] + ln]) : 0));
                }
            }
        };
        // the four steps of the pass at step kp from its words
        auto run_pass = [&](int kp, const uint32_t (&pcw)[NB][8], const uint32_t (&psc)[NB]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = kp + i;
#pragma unroll
                for (int j = 0; j < NTX; ++j) {
                    A a0, a1, a2;
                    load_a(k, j, a0, a1, a2);
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const b70nv_int8 w = decode_b(pcw[b][2 * i], pcw[b][2 * i + 1], (psc[b] >> (8 * i)) & 0xFFu);
                        c1[b][j] = dpas<RCX>(a0, w, c1[b][j]);
                        c23[b][j] = dpas<RCX>(a1, w, c23[b][j]);
                        c23[b][j] = dpas<RCX>(a2, w, c23[b][j]);
                    }
                }
            }
        };
        if constexpr (CMP) {
            const bool use_raw = (ROWS == ROWS_LIST) && (raw != nullptr) && (el >= 0);
            uint32_t sw[NB][4];
            if constexpr (ROWS == ROWS_LIST) {
                (void)pre;
                if (use_raw) {
                    const int passes = nsteps / 4;
                    const int start = sgm * (SEG / 4);
                    const uint32_t *re = raw + (size_t)el * raw_estride;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const uint32_t *rs = re + ((size_t)bi[b] * passes + start) * SG + ln;
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            sw[b][i] = start + i < passes ? rs[i * SG] : 0u;
                    }
                } else {
                    const int nblk = KIND == KIND_GATEUP ? 2 * (nout / 16) : nout / 16;
                    const size_t code_words = (size_t)nblk * nsteps * 32u;
                    const uint32_t *desc = we + code_words;
                    const uint32_t *pay = we + ((code_words + (size_t)nblk * nseg + 15u) & ~(size_t)15u);
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const uint32_t d = desc[(size_t)bi[b] * nseg + sgm];
                        cd_expand_row(cd_load_row(pay + cd_off16(d) * 4u, d, ns, ln), d, ns, sw[b]);
                    }
                }
            } else {
                (void)el;
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (pre) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) sw[b][i] = pre[4 * b + i];
                    } else {
                        const int nblk = KIND == KIND_GATEUP ? 2 * (nout / 16) : nout / 16;
                        const size_t code_words = (size_t)nblk * nsteps * 32u;
                        const uint32_t *desc = we + code_words;
                        const uint32_t *pay = we + ((code_words + (size_t)nblk * nseg + 15u) & ~(size_t)15u);
                        const uint32_t d = desc[(size_t)bi[b] * nseg + sgm];
                        cd_expand_row(cd_load_row(pay + cd_off16(d) * 4u, d, ns, ln), d, ns, sw[b]);
                    }
                }
            }
            uint32_t cw[NB][2], sq[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                load_code_step(wb[b] + (size_t)k0 * 32u, ln, cw[b]);
                sq[b] = sw[b][0];
            }
            for (int pb = 0; pb < ns; pb += 4) {
#pragma unroll
                for (int b = 0; b < NB; ++b) sq[b] = sw[b][0];
                auto step = [&](int i) {
                    const int kk = pb + i;
                    uint32_t ncw[NB][2];
                    const int kn = kk + 1 < ns ? k0 + kk + 1 : k0 + kk;
#pragma unroll
                    for (int b = 0; b < NB; ++b) load_code_step(wb[b] + (size_t)kn * 32u, ln, ncw[b]);
                    b70nv_int8 bw[NB];
#pragma unroll
                    for (int b = 0; b < NB; ++b) bw[b] = decode_b(cw[b][0], cw[b][1], sq[b] & 0xFFu);
#pragma unroll
                    for (int j = 0; j < NTX; ++j) {
                        A a0, a1, a2;
                        load_a(k0 + kk, j, a0, a1, a2);
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            c1[b][j] = dpas<RCX>(a0, bw[b], c1[b][j]);
                            c23[b][j] = dpas<RCX>(a1, bw[b], c23[b][j]);
                            c23[b][j] = dpas<RCX>(a2, bw[b], c23[b][j]);
                        }
                    }
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        cw[b][0] = ncw[b][0]; cw[b][1] = ncw[b][1];
                        sq[b] >>= 8;
                    }
                };
                if constexpr (ROWS == ROWS_LIST && RCX <= 4) {
                    if (use_raw) {
                        // Each lane reads its adjacent pair at step * 32 + 2 * ln.
                        // Keep the single-step lookahead while unrolling the RAW8 pass for RCX <= 4 (fits 128-GRF with 0 spills).
#pragma unroll
                        for (int i = 0; i < 4; ++i) step(i);
                    } else {
#pragma nounroll
                        for (int i = 0; i < 4; ++i) step(i);
                    }
                } else {
#pragma nounroll
                    for (int i = 0; i < 4; ++i) step(i);
                }
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    sw[b][0] = sw[b][1]; sw[b][1] = sw[b][2]; sw[b][2] = sw[b][3];
                }
            }
        } else {
            (void)we; (void)bi; (void)pre; (void)el;
            uint32_t cw[NB][8], sc[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) load_pass(wb[b] + (size_t)k0 * STEP_WORDS, ln, cw[b], sc[b]);
            for (int p = 0; p < ns; p += 4) {
                if constexpr (pfe<RCX>() >= 1) {
                    uint32_t ncw[NB][8], nsc[NB];
                    const int kn = (p + 4 < ns) ? k0 + p + 4 : k0 + p;
#pragma unroll
                    for (int b = 0; b < NB; ++b) load_pass(wb[b] + (size_t)kn * STEP_WORDS, ln, ncw[b], nsc[b]);
                    run_pass(k0 + p, cw, sc);
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) cw[b][i] = ncw[b][i];
                        sc[b] = nsc[b];
                    }
                } else {
                    run_pass(k0 + p, cw, sc);
                    if (p + 4 < ns) {
#pragma unroll
                        for (int b = 0; b < NB; ++b) load_pass(wb[b] + (size_t)(k0 + p + 4) * STEP_WORDS, ln, cw[b], sc[b]);
                    }
                }
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
            for (int j = 0; j < NTX; ++j) out[b][j] = c1[b][j] + c23[b][j];
    }

    template <int RCX, int NB, int NTX = NT, int FIXED_STEPS = 0>
    void list_seg(int el, const uint32_t *we, const int (&bi)[NB], int ln, const uint32_t *const (&wb)[NB],
                  int sgm, const uint16_t *ptile, const int (&ro)[RCX], typename DV<RCX>::C (&out)[NB][NTX]) const {
        seg<RCX, NB, NTX, FIXED_STEPS>(we, bi, ln, wb, sgm, ptile, ro, out, nullptr, el);
    }

    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int ln = (int)sg.get_local_linear_id(), sgi = (int)sg.get_group_linear_id();
        const int src = (int)it.get_group(0), fb = (int)it.get_group(1);
        const int nsg = GS * nw;
        // ---- the row source: local expert, rows
        int el = 0, nr = 0, rcn = RC, n = 0;
        uint64_t kp = ~0ull;            // ROWS_LEADER: byte t = token t's first slot k on this expert (0xFF: none)
        uint64_t toks = 0, ksl = 0;     // ROWS_LIST: byte j = row j's token / its k
        if constexpr (ROWS == ROWS_DENSE) {
            nr = sycl::min(R, M - src * R);
        } else if constexpr (ROWS == ROWS_LEADER) {
            const int e = ids[src];
            if (e < exp_lo || e >= exp_hi) return;
            uint64_t mask = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s = 16 * j + ln;
                const uint32_t bit = (s < nslots && ids[s] == e) ? (1u << ln) : 0u;
                mask |= (uint64_t)sycl::reduce_over_group(sg, bit, sycl::bit_or<uint32_t>()) << (16 * j);
            }
            if ((int)sycl::ctz(mask) != src) return; // not the expert's first slot: its leader does it
            const uint64_t km = top_k >= 64 ? ~0ull : ((1ull << top_k) - 1ull);
#pragma unroll
            for (int r = 0; r < RC; ++r) {
                const uint64_t mt = r < M ? ((mask >> (r * top_k)) & km) : 0ull;
                const uint64_t k = mt ? (uint64_t)sycl::ctz(mt) : 0xFFull;
                kp = (kp & ~(0xFFull << (8 * r))) | (k << (8 * r));
            }
            nr = RC; // every row of the tile (the H parts of rows not on this expert are written too, never stored as H)
            el = e - exp_lo;
        } else if constexpr (ROWS == ROWS_TILES) {
            if (src >= ntiles[0]) return;
            el = tile_exp[src] - exp_lo;
            nr = tile_n[src];
            if constexpr (DYNAMIC_TILE) rcn = nr > 8 ? 8 : rc_for(nr);
        } else {
            const int cnt = (int)lead[0];
            if (src >= cnt) return;
            const uint32_t *L = lead + 1 + (size_t)LEAD_W * src;
            const uint32_t l0 = L[0], l1 = L[1], l2 = L[2], l3 = L[3], l4 = L[4], l5 = L[5];
            el = (int)l0 - exp_lo;
            n = (int)l1;
            toks = (uint64_t)l2 | ((uint64_t)l3 << 32);
            ksl = (uint64_t)l4 | ((uint64_t)l5 << 32);
            rcn = rc_for(n);
            nr = rcn;
        }
        const int g = BS >= 2 ? 0 : sgi / nw, w = sgi % nw;
        const uint32_t *we = W + (size_t)el * estride;
        const uint32_t *wb[NBS];
        int bi[NBS];
#pragma unroll
        for (int b = 0; b < NBS; ++b) {
            bi[b] = block_of(fb, BS >= 2 ? b : g);
            wb[b] = we + (size_t)bi[b] * (size_t)steps * (CMP ? 32u : (unsigned)STEP_WORDS);
        }
        const uint16_t *ptile = nullptr;
        if constexpr (AIN != 0) {
            const int tile = (AIN == 2 || (AIN == 1 && ROWS == ROWS_LEADER && KIND == KIND_GATEUP)) ? 0 : src;
            ptile = P + (size_t)tile * (size_t)steps * (3 * R * 16);
        }
        auto run = [&](auto tag, auto ntt) {
            constexpr int RCX = decltype(tag)::value;
            constexpr int NTX = decltype(ntt)::value;
            // the rows' input offsets (registers; every input index of an fp32-input step fits 32 bits: launchers
            // check rows x ldx < 2^31)
            int ro[RCX];
#pragma unroll
            for (int r = 0; r < RCX; ++r) {
                if constexpr (AIN == 0) {
                    const int row = row_of(src, r, kp);
                    ro[r] = row >= 0 ? row * (int)ldx : -1;
                } else if constexpr (AIN == 2) {
                    ro[r] = r < n ? (int)((toks >> (8 * r)) & 0xFFu) * 16 : -1;
                } else {
                    ro[r] = 0;
                }
            }
            // this sub-group's blocks [b0, b0 + NB) of segment sgm
            auto one = [&](auto nbt, int sgm, int b0, const uint32_t *const (&wbs)[decltype(nbt)::value]) {
                constexpr int NB = decltype(nbt)::value;
                typename DV<RCX>::C o[NB][NTX];
                if constexpr (CMP && ROWS == ROWS_LIST)
                    list_seg<RCX, NB, NTX>(el, we, bi, ln, wbs, sgm, ptile, ro, o);
                else
                    seg<RCX, NB, NTX>(we, bi, ln, wbs, sgm, ptile, ro, o);
#pragma unroll
                for (int b = 0; b < NB; ++b)
#pragma unroll
                    for (int j = 0; j < NTX; ++j)
#pragma unroll
                        for (int r = 0; r < RCX; ++r)
                            part[(((size_t)sgm * G + (BS >= 2 ? b0 + b : g)) * R + j * RCX + r) * 16 + ln] = c_get<RCX>(o[b][j], r);
            };
            for (int sgm = w; sgm < nseg; sgm += nw) one(std::integral_constant<int, NBS>{}, sgm, 0, wb);
        };
        if constexpr (ROWS == ROWS_LIST) {
            if (rcn == 1) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            else if (rcn == 2) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            else if (rcn == 4) run(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
            else run(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        } else if constexpr (DYNAMIC_TILE) {
            if (nr > 8) run(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
            else if (rcn == 1) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            else if (rcn == 2) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            else if (rcn == 4) run(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
            else run(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        } else {
            run(std::integral_constant<int, RC>{}, std::integral_constant<int, NT>{});
        }
        sycl::group_barrier(it.get_group());
        // ---- epilogue: fold the segments in order, then the output
        const bool scd = escale != nullptr;
        const float sv = scd ? escale[el] : 1.0f;
        constexpr int NOUT = FPW;  // outputs per row
        for (int q = sgi; q < nr * NOUT; q += nsg) {
            const int r = q / NOUT, b = q % NOUT;
            const int f = KIND == KIND_GATEUP ? fb * FPW + b : block_of(fb, b);  // output feature block
            const int col = f * 16 + ln;
            const int bg = KIND == KIND_GATEUP ? 2 * b : b;                      // its (gate) block in part
            float t0 = 0.0f, t1 = 0.0f;
            for (int s = 0; s < nseg; ++s) t0 = t0 + part[(((size_t)s * G + bg) * R + r) * 16 + ln];
            if constexpr (KIND == KIND_GATEUP)
                for (int s = 0; s < nseg; ++s) t1 = t1 + part[(((size_t)s * G + bg + 1) * R + r) * 16 + ln];
            float v = t0;
            if constexpr (KIND == KIND_GATEUP) v = act_eval(act, t0, t1, sv, scd, beta, lb);
            else if (bias) v = t0 + bias[col];
            if constexpr (KIND == KIND_GATEUP) {
                if (Hp) { // the down kernel's A rows of this tile: step f, row r
                    uint16_t h0, h1, h2;
                    split3(v, h0, h1, h2);
                    uint16_t *o = Hp + ((size_t)src * (size_t)(nout / 16) + (size_t)f) * (3 * R * 16) + (size_t)r * 16 + ln;
                    o[0] = h0;
                    o[R * 16] = h1;
                    o[2 * R * 16] = h2;
                }
            }
            if constexpr (ROWS == ROWS_DENSE) {
                Y[(size_t)(src * R + r) * ldy + col] = v;
            } else if constexpr (ROWS == ROWS_TILES) {
                if (Y) Y[(size_t)tile_slot[(size_t)src * TS + r] * ldy + col] = v;
            } else {
                if constexpr (ROWS == ROWS_LEADER) {
                    // token r: every slot of it on this expert (one, for distinct top-k ids)
                    if (r < M)
                        for (int k = 0; k < top_k; ++k) {
                            const int s = r * top_k + k;
                            if (ids[s] == el + exp_lo) Y[(size_t)s * ldy + col] = v;
                        }
                } else {
                    if (Y && r < n) {
                        const int t = (int)((toks >> (8 * r)) & 0xFFu), k = (int)((ksl >> (8 * r)) & 0xFFu);
                        Y[(size_t)(t * top_k + k) * ldy + col] = v;
                    }
                }
            }
        }
        if constexpr (KIND == KIND_GATEUP && DYNAMIC_TILE) {
            const int pad_end = nr > 8 ? 16 : rcn;
            if (Hp && pad_end > nr) {
                const int pad_rows = pad_end - nr;
                for (int q = sgi; q < pad_rows * NOUT; q += nsg) {
                    const int r = nr + q / NOUT, b = q % NOUT;
                    const int f = fb * FPW + b;
                    uint16_t *o = Hp + ((size_t)src * (size_t)(nout / 16) + (size_t)f) * (3 * R * 16) + (size_t)r * 16 + ln;
                    o[0] = 0;
                    o[R * 16] = 0;
                    o[2 * R * 16] = 0;
                }
            }
        }
    }
};

// the step's token rows as bf16 parts for the list gate|up (AIN 2): P[step][3][rc][16], rows >= M zero; and (the first
// sub-group) the leader list: the in-shard slots whose expert appears there first, ascending; entry u at
// lead[1 + LEAD_W u]: expert (global id), n (tokens on the expert), tokens t_0 < .. < t_{n-1} (bytes, 2 words), their k (bytes,
// 2 words); lead[0] = count. Distinct top-k ids per token (one k per token and expert).
struct SplitRowsK {
    const float *X = nullptr; size_t ldx = 0; int M = 0, rc = 8, steps = 0;
    uint16_t *P = nullptr;
    const int32_t *ids = nullptr; int top_k = 1, nslots = 0, exp_lo = 0, exp_hi = 0;
    uint32_t *lead = nullptr;
    B70_NVFP4_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int gid = (int)it.get_global_id(0), k = gid / SG, ln = gid % SG;
        if (gid < SG && M > 1) { // sub-group 0: the leader list (not needed by the staged M=1 gate|up)
            const auto sg = it.get_sub_group();
            constexpr int NJ = SMALL_SLOTS / SG;
            int e[NJ];
            uint32_t mlo[NJ], mhi[NJ]; // bit t: slot t is on the same expert as slot 16 j + ln
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int s = SG * j + ln;
                e[j] = s < nslots ? ids[s] : -1;
                mlo[j] = 0; mhi[j] = 0;
            }
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj)
#pragma unroll
                for (int l = 0; l < SG; ++l) {
                    const int et = sycl::select_from_group(sg, e[jj], l);
                    const int t = SG * jj + l;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const uint32_t hit = et == e[j] ? 1u : 0u;
                        if (t < 32) mlo[j] |= hit << (t & 31);
                        else mhi[j] |= hit << (t & 31);
                    }
                }
            int base = 0;
            const uint64_t km = top_k >= 64 ? ~0ull : ((1ull << top_k) - 1ull);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int s = SG * j + ln;
                const uint64_t m = (uint64_t)mlo[j] | ((uint64_t)mhi[j] << 32);
                const bool first = s < nslots && e[j] >= exp_lo && e[j] < exp_hi && (int)sycl::ctz(m) == s;
                const uint32_t bits = sycl::reduce_over_group(sg, first ? (1u << ln) : 0u, sycl::bit_or<uint32_t>());
                if (first) {
                    const int u = base + (int)sycl::popcount(bits & ((1u << ln) - 1u));
                    uint32_t tw[2] = {0, 0}, kw[2] = {0, 0};
                    int n = 0;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint64_t mt = r < M ? ((m >> (r * top_k)) & km) : 0ull;
                        if (mt) {
                            const uint32_t sh = 8u * (uint32_t)(n & 3);
                            if (n < 4) { tw[0] |= (uint32_t)r << sh; kw[0] |= (uint32_t)sycl::ctz(mt) << sh; }
                            else { tw[1] |= (uint32_t)r << sh; kw[1] |= (uint32_t)sycl::ctz(mt) << sh; }
                            ++n;
                        }
                    }
                    uint32_t *L = lead + 1 + (size_t)LEAD_W * u;
                    L[0] = (uint32_t)e[j];
                    L[1] = (uint32_t)n;
                    L[2] = tw[0];
                    L[3] = tw[1];
                    L[4] = kw[0];
                    L[5] = kw[1];
                }
                base += (int)sycl::popcount(bits);
            }
            if (ln == 0) lead[0] = (uint32_t)base;
        }
        if (k >= steps) return;
        uint16_t *o = P + (size_t)k * (3 * rc * 16) + ln;
        for (int r = 0; r < rc; ++r) {
            uint16_t h0 = 0, h1 = 0, h2 = 0;
            if (r < M) split3(X[(size_t)r * ldx + (size_t)k * 16 + ln], h0, h1, h2);
            o[r * 16] = h0;
            o[rc * 16 + r * 16] = h1;
            o[2 * rc * 16 + r * 16] = h2;
        }
    }
};

// Deterministic grouping for the prefill path (one work-group of 1024): per in-shard expert the slots in ascending
// order, tiles of TS rows in ascending expert order. counts / cursor in SLM; sub-group 0 places the slots in order.
struct GroupK {
    const int32_t *ids = nullptr; int nslots = 0, exp_lo = 0, nexp = 0;
    int32_t *ntiles = nullptr, *tile_exp = nullptr, *tile_n = nullptr, *tile_slot = nullptr;
    int max_tiles = 0;
    sycl::local_accessor<int32_t, 1> cnt;  // [nexp] counts, then [nexp] tile offsets, then [nexp] cursors
    B70_NVFP4_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0), nl = (int)it.get_local_range(0);
        const auto grp = it.get_group();
        int32_t *c = &cnt[0];
        for (int e = lid; e < 3 * nexp; e += nl) c[e] = 0;
        sycl::group_barrier(grp);
        for (int s = lid; s < nslots; s += nl) {
            const int raw_id = ids[s];
            if (raw_id >= exp_lo && raw_id < exp_lo + nexp) {
                const int e = raw_id - exp_lo;
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> a(c[e]);
                a.fetch_add(1);
            }
        }
        sycl::group_barrier(grp);
        if (lid == 0) {
            int t = 0;
            for (int e = 0; e < nexp; ++e) {
                c[nexp + e] = t;
                t += (c[e] + TS - 1) / TS;
            }
            ntiles[0] = t < max_tiles ? t : max_tiles;
        }
        sycl::group_barrier(grp);
        for (int e = lid; e < nexp; e += nl) {
            const int n = c[e], t0 = c[nexp + e];
            for (int j = 0; j * TS < n; ++j) {
                if (t0 + j >= max_tiles) break;
                tile_exp[t0 + j] = e + exp_lo;
                tile_n[t0 + j] = sycl::min(TS, n - j * TS);
            }
        }
        // ordered placement: sub-group 0 walks the slots 16 at a time; a lane's rank among earlier lanes of its expert
        const auto sg = it.get_sub_group();
        if (sg.get_group_linear_id() == 0) {
            const int ln = (int)sg.get_local_linear_id();
            for (int b = 0; b < nslots; b += SG) {
                const int s = b + ln;
                int e = -1;
                if (s < nslots) {
                    const int raw_id = ids[s];
                    if (raw_id >= exp_lo && raw_id < exp_lo + nexp) e = raw_id - exp_lo;
                }
                int rank = 0, total = 0;
                for (int q = 0; q < SG; ++q) {
                    const int eq = sycl::select_from_group(sg, e, q);
                    if (eq == e) { total += 1; if (q < ln) rank += 1; }
                }
                if (e >= 0) {
                    const int pos = c[2 * nexp + e] + rank, t = c[nexp + e] + pos / TS;
                    if (t < max_tiles) tile_slot[(size_t)t * TS + pos % TS] = s;
                }
                sycl::group_barrier(sg);
                if (e >= 0 && rank == total - 1) c[2 * nexp + e] += total;
                sycl::group_barrier(sg);
            }
        }
    }
};

// gather-split: P[tile][step][part][TS][16] from X rows (ROWS_TILES: slot s -> row s / xdiv; ROWS_DENSE: token tile)
template <int ROWS>
struct SplitK {
    const float *X = nullptr; size_t ldx = 0; int xdiv = 1, M = 0, steps = 0;
    const int32_t *ntiles = nullptr, *tile_n = nullptr, *tile_slot = nullptr;
    uint16_t *P = nullptr;
    B70_NVFP4_PROPS
    void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_group(0);
        const int gid = (int)it.get_global_id(1), k = gid / SG, ln = gid % SG;
        if (k >= steps) return;
        int nr;
        if constexpr (ROWS == ROWS_TILES) {
            if (t >= ntiles[0]) return;
            nr = tile_n[t];
        } else nr = sycl::min(TS, M - t * TS);
        uint16_t *o = P + ((size_t)t * steps + k) * (3 * TS * 16) + ln;
#pragma unroll
        for (int r = 0; r < TS; ++r) {
            uint16_t h0 = 0, h1 = 0, h2 = 0;
            if (r < nr) {
                const int row = ROWS == ROWS_TILES ? tile_slot[(size_t)t * TS + r] / xdiv : t * TS + r;
                split3(X[(size_t)row * ldx + (size_t)k * 16 + ln], h0, h1, h2);
            }
            o[r * 16] = h0;
            o[TS * 16 + r * 16] = h1;
            o[2 * TS * 16 + r * 16] = h2;
        }
    }
};

// M=2..8 gate|up with the 4,608 B dual-branch SLM schedule. Tiles of <=4 rows need one barrier; larger tiles retain
// their up partial in registers while the same SLM is folded for gate, then reused for up (three barriers total).
template <bool CMP, bool INK9 = false, bool SMALL_ONLY = false>
struct GuListK : ProdK<8, 1, KIND_GATEUP, ROWS_LIST, 2, 2, -1, CMP> {
    using Base = ProdK<8, 1, KIND_GATEUP, ROWS_LIST, 2, 2, -1, CMP>;
    static constexpr int R = 4; // launch_prod's SLM allocation; Base::R remains 8 for H-part addressing
    B70_NVFP4_PROPS
    void operator()(sycl::nd_item<2> it) const {
        const int src = (int)it.get_group(0), fb = (int)it.get_group(1);
        if (src >= (int)this->lead[0]) return;
        const uint32_t *L = this->lead + 1 + (size_t)LEAD_W * src;
        const int el = (int)L[0] - this->exp_lo, n = (int)L[1];
        const uint64_t toks = (uint64_t)L[2] | ((uint64_t)L[3] << 32), ksl = (uint64_t)L[4] | ((uint64_t)L[5] << 32);
        const int sgi = (int)it.get_sub_group().get_group_linear_id(), ln = (int)it.get_sub_group().get_local_linear_id();
        const uint32_t *we = this->W + (size_t)el * this->estride;
        const uint32_t *wb[2];
        int bi[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            bi[b] = this->block_of(fb, b);
            wb[b] = we + (size_t)bi[b] * this->steps * (CMP ? 32u : (unsigned)STEP_WORDS);
        }
        const bool split = !SMALL_ONLY && n > 4;
        float up[8] = {};
        auto compute = [&](auto tag, float (&ub)[8]) {
            constexpr int RCX = decltype(tag)::value;
            int ro[RCX];
#pragma unroll
            for (int r = 0; r < RCX; ++r) ro[r] = r < n ? (int)((toks >> (8 * r)) & 0xFFu) * 16 : -1;
            typename DV<RCX>::C o[2][1];
            if constexpr (INK9) this->template list_seg<RCX, 2, 1, 144>(el, we, bi, ln, wb, sgi, this->P, ro, o);
            else this->template list_seg<RCX, 2>(el, we, bi, ln, wb, sgi, this->P, ro, o);
#pragma unroll
            for (int r = 0; r < RCX; ++r) {
                if (split && r < n) {
                    this->part[(size_t)sgi * 128 + r * 16 + ln] = c_get<RCX>(o[0][0], r);
                    ub[r] = c_get<RCX>(o[1][0], r);
                } else if (r < n) {
                    this->part[(size_t)sgi * 128 + r * 32 + ln] = c_get<RCX>(o[0][0], r);
                    this->part[(size_t)sgi * 128 + r * 32 + 16 + ln] = c_get<RCX>(o[1][0], r);
                }
            }
        };
        if (split) compute(std::integral_constant<int, 8>{}, up);
        else {
            const int rc = rc_for(n);
            if (rc == 1) compute(std::integral_constant<int, 1>{}, up);
            else if (rc == 2) compute(std::integral_constant<int, 2>{}, up);
            else compute(std::integral_constant<int, 4>{}, up);
        }
        it.barrier(sycl::access::fence_space::local_space);
        const int fold_nseg = INK9 ? 9 : this->nseg;
        float tg = 0.0f;
        if (split && sgi < n)
            #pragma unroll
            for (int s = 0; s < fold_nseg; ++s) tg = tg + this->part[(size_t)s * 128 + sgi * 16 + ln];
        if (split) {
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
            for (int r = 0; r < 8; ++r)
                if (r < n) this->part[(size_t)sgi * 128 + r * 16 + ln] = up[r];
            it.barrier(sycl::access::fence_space::local_space);
        }
        if (sgi >= n) return;
        float t0 = 0.0f, t1 = 0.0f;
        if (split) {
            t0 = tg;
            #pragma unroll
            for (int s = 0; s < fold_nseg; ++s) t1 = t1 + this->part[(size_t)s * 128 + sgi * 16 + ln];
        } else {
            #pragma unroll
            for (int s = 0; s < fold_nseg; ++s) {
                t0 = t0 + this->part[(size_t)s * 128 + sgi * 32 + ln];
                t1 = t1 + this->part[(size_t)s * 128 + sgi * 32 + 16 + ln];
            }
        }
        const bool scd = this->escale != nullptr;
        const float sv = scd ? this->escale[el] : 1.0f;
        const float v = act_eval(this->act, t0, t1, sv, scd, this->beta, this->lb);
        const int t = (int)((toks >> (8 * sgi)) & 0xFFu), k = (int)((ksl >> (8 * sgi)) & 0xFFu);
        if (this->Y) this->Y[(size_t)(t * this->top_k + k) * this->ldy + fb * 16 + ln] = v;
        if (this->Hp) {
            uint16_t h0, h1, h2;
            split3(v, h0, h1, h2);
            uint16_t *o = this->Hp + ((size_t)src * (this->nout / 16) + fb) * (3 * Base::R * 16) + sgi * 16 + ln;
            o[0] = h0; o[Base::R * 16] = h1; o[2 * Base::R * 16] = h2;
        }
    }
};

// Exact five-segment list down: live rows only in SLM and a compile-time ascending fold (the M=2..8 Inkling shape).
template <bool CMP, bool INK5 = false>
struct DnListK : ProdK<8, 1, KIND_PLAIN, ROWS_LIST, 1, 2, -1, CMP> {
    using Base = ProdK<8, 1, KIND_PLAIN, ROWS_LIST, 1, 2, -1, CMP>;
    B70_NVFP4_PROPS
    void operator()(sycl::nd_item<2> it) const {
        const int src = (int)it.get_group(0), fb = (int)it.get_group(1);
        if (src >= (int)this->lead[0]) return;
        const uint32_t *L = this->lead + 1 + (size_t)LEAD_W * src;
        const int el = (int)L[0] - this->exp_lo, n = (int)L[1];
        const uint64_t toks = (uint64_t)L[2] | ((uint64_t)L[3] << 32), ksl = (uint64_t)L[4] | ((uint64_t)L[5] << 32);
        const int sgi = (int)it.get_sub_group().get_group_linear_id(), ln = (int)it.get_sub_group().get_local_linear_id();
        const uint32_t *we = this->W + (size_t)el * this->estride;
        const uint32_t *wb[2];
        int bi[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            bi[b] = 2 * fb + b;
            wb[b] = we + (size_t)bi[b] * this->steps * (CMP ? 32u : (unsigned)STEP_WORDS);
        }
        const uint16_t *ptile = this->P + (size_t)src * this->steps * (3 * Base::R * 16);
        auto compute = [&](auto tag) {
            constexpr int RCX = decltype(tag)::value;
            const int ro[RCX] = {};
            typename DV<RCX>::C o[2][1];
            if constexpr (INK5) this->template list_seg<RCX, 2, 1, 72>(el, we, bi, ln, wb, sgi, ptile, ro, o);
            else this->template list_seg<RCX, 2>(el, we, bi, ln, wb, sgi, ptile, ro, o);
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int r = 0; r < RCX; ++r)
                    if (r < n) this->part[(size_t)sgi * 256 + r * 32 + b * 16 + ln] = c_get<RCX>(o[b][0], r);
        };
        const int rc = rc_for(n);
        if (rc == 1) compute(std::integral_constant<int, 1>{});
        else if (rc == 2) compute(std::integral_constant<int, 2>{});
        else if (rc == 4) compute(std::integral_constant<int, 4>{});
        else compute(std::integral_constant<int, 8>{});
        it.barrier(sycl::access::fence_space::local_space);
        for (int r = sgi; r < n; r += 5) {
            float y0 = 0.0f, y1 = 0.0f;
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                y0 = y0 + this->part[(size_t)s * 256 + r * 32 + ln];
                y1 = y1 + this->part[(size_t)s * 256 + r * 32 + 16 + ln];
            }
            const int t = (int)((toks >> (8 * r)) & 0xFFu), k = (int)((ksl >> (8 * r)) & 0xFFu);
            float *yo = this->Y + (size_t)(t * this->top_k + k) * this->ldy + 2 * fb * 16 + ln;
            yo[0] = y0; yo[16] = y1;
        }
    }
};

// Wide COMPACT-code + RAW8-scale full-input schedule: one SG per (eight-row half-tile, weight unit), four units per WG.
// It uses bounded one-step code loads and packed four-step scale reads, no SLM, no barriers, and no compact residual
// payload. Each segment retains c1/c23 and the ascending segment fold exactly.
template <int KIND>
struct WideFullRawK {
    const uint32_t* W = nullptr;
    const uint32_t* raw = nullptr;   // packed four RAW8 scales per lane, [expert][block][pass][lane]
    size_t estride = 0, raw_estride = 0;
    int steps = 0, nout = 0;
    const int32_t* ntiles = nullptr;
    const int32_t* tile_exp = nullptr;
    const int32_t* tile_n = nullptr;
    const int32_t* tile_slot = nullptr;
    const uint16_t* P = nullptr;
    uint16_t* Hp = nullptr;
    float* Y = nullptr;
    const float* escale = nullptr;
    float beta = 4.0f, lb = 25.0f;
    B70_NVFP4_PROPS

    template <int RCX>
    void run(int tile, int first, int nr, int u, int ln) const {
        using A = typename DV<RCX>::A;
        using C = typename DV<RCX>::C;
        const int e = tile_exp[tile];
        const uint32_t* we = W + static_cast<size_t>(e) * estride;
        int bi[2];
        if constexpr (KIND == KIND_GATEUP) { bi[0] = u; bi[1] = nout / 16 + u; }
        else { bi[0] = 2 * u; bi[1] = 2 * u + 1; }
        const uint32_t* re = raw + static_cast<size_t>(e) * raw_estride;
        const uint32_t* wb[2];
        const uint32_t* rs[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            wb[b] = we + static_cast<size_t>(bi[b]) * steps * 32u;
            rs[b] = re + static_cast<size_t>(bi[b]) * (steps / 4) * 16u;
        }
        const uint16_t* pt = P + static_cast<size_t>(tile) * steps * (3 * 16 * 16) + first * 16;
        C total[2] = {c_zero<RCX>(), c_zero<RCX>()};
        for (int k0 = 0; k0 < steps; k0 += SEG) {
            const int ns = sycl::min(SEG, steps - k0);
            C c1[2] = {c_zero<RCX>(), c_zero<RCX>()}, c23[2] = {c_zero<RCX>(), c_zero<RCX>()};
            uint32_t cw[2][2], sc[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                load_code_step(wb[b] + static_cast<size_t>(k0) * 32u, ln, cw[b]);
                sc[b] = rs[b][static_cast<size_t>(k0 / 4) * 16 + ln];
            }
            for (int k = 0; k < ns; ++k) {
                uint32_t next[2][2];
                const int kn = k0 + (k + 1 < ns ? k + 1 : k);
#pragma unroll
                for (int b = 0; b < 2; ++b) load_code_step(wb[b] + static_cast<size_t>(kn) * 32u, ln, next[b]);
                A a0{}, a1{}, a2{};
                const uint16_t* pk = pt + static_cast<size_t>(k0 + k) * (3 * 16 * 16);
                if constexpr (RCX == 8) {
                    a0 = sycl::bit_cast<b70nv_short8>(block_read8(pk, ln));
                    a1 = sycl::bit_cast<b70nv_short8>(block_read8(pk + 16 * 16, ln));
                    a2 = sycl::bit_cast<b70nv_short8>(block_read8(pk + 2 * 16 * 16, ln));
                } else {
#pragma unroll
                    for (int r = 0; r < RCX; ++r) {
                        a_set<RCX>(a0, r, static_cast<short>(pk[r * 16 + ln]));
                        a_set<RCX>(a1, r, static_cast<short>(pk[16 * 16 + r * 16 + ln]));
                        a_set<RCX>(a2, r, static_cast<short>(pk[2 * 16 * 16 + r * 16 + ln]));
                    }
                }
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const b70nv_int8 bw = decode_b(cw[b][0], cw[b][1], (sc[b] >> (8 * (k & 3))) & 255u);
                    c1[b] = dpas<RCX>(a0, bw, c1[b]);
                    c23[b] = dpas<RCX>(a1, bw, c23[b]);
                    c23[b] = dpas<RCX>(a2, bw, c23[b]);
                    cw[b][0] = next[b][0]; cw[b][1] = next[b][1];
                }
                if ((k & 3) == 3 && k + 1 < ns) {
#pragma unroll
                    for (int b = 0; b < 2; ++b) sc[b] = rs[b][static_cast<size_t>((k0 + k + 1) / 4) * 16 + ln];
                }
            }
#pragma unroll
            for (int b = 0; b < 2; ++b) total[b] = total[b] + (c1[b] + c23[b]);
        }
        if constexpr (KIND == KIND_GATEUP) {
            const float sv = escale ? escale[e] : 1.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = 0.0f;
                if (r < nr) v = act_eval(static_cast<int>(Act::SITU), c_get<RCX>(total[0], r),
                                         c_get<RCX>(total[1], r), sv, escale != nullptr, beta, lb);
                uint16_t h0, h1, h2;
                split3(v, h0, h1, h2);
                uint16_t* o = Hp + ((static_cast<size_t>(tile) * (nout / 16) + u) * (3 * 16) + first + r) * 16 + ln;
                o[0] = h0; o[16 * 16] = h1; o[2 * 16 * 16] = h2;
            }
        } else {
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int r = 0; r < RCX; ++r) if (r < nr) {
                    const int slot = tile_slot[static_cast<size_t>(tile) * TS + first + r];
                    Y[static_cast<size_t>(slot) * nout + (2 * u + b) * 16 + ln] = c_get<RCX>(total[b], r);
                }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int task = static_cast<int>(it.get_group(0));
        const int tile = task >> 1, first = (task & 1) * 8;
        if (tile >= ntiles[0]) return;
        const int nr = sycl::min(8, tile_n[tile] - first);
        const int sgi = static_cast<int>(it.get_sub_group().get_group_linear_id());
        const int ln = static_cast<int>(it.get_sub_group().get_local_linear_id());
        const int u = static_cast<int>(it.get_group(1)) * 4 + sgi;
        if (nr <= 0) {
            // Wave-9P: down skips any empty second half (nr <= 0) before reading Hp, so zero-filling it is dead work
            // (Card-5 cold-DRAM ABBA: WideFullRawK gate_up +2.7% at M=16, +2.8-4.0% at M=32, 0 raw-bit diffs).
            return;
        }
        if (nr == 1) run<1>(tile, first, nr, u, ln);
        else if (nr == 2) run<2>(tile, first, nr, u, ln);
        else if (nr <= 4) run<4>(tile, first, nr, u, ln);
        else run<8>(tile, first, nr, u, ln);
    }
};

// M=1 down and ordered combine in one launch. One sub-group owns a routed slot and all its segments; the SLM copy feeds
// the ascending-k combine directly. The optional write_y mode stores per-slot products; the fused fast path does no Y I/O.
template <int AIN, bool CMP>
struct Down1K {
    using Base = ProdK<1, 1, KIND_PLAIN, ROWS_LEADER, AIN, 1, 1, CMP>;
    Base p;
    const float *wts = nullptr, *escale = nullptr;
    float *out = nullptr;
    int E = 0;
    bool add = false, full = false, store_y = false;
    B70_NVFP4_PROPS
    void operator()(sycl::nd_item<2> it) const {
        const int k = (int)it.get_sub_group().get_group_linear_id(), ln = (int)it.get_sub_group().get_local_linear_id();
        const int fb = (int)it.get_group(1), col = fb * 16 + ln;
        const int e = p.ids[k];
        const bool live = e >= p.exp_lo && e < p.exp_hi;
        float total = 0.0f;
        if (live) {
            const int el = e - p.exp_lo;
            const uint32_t *we = p.W + (size_t)el * p.estride;
            const uint32_t *wb[1] = {we + (size_t)fb * p.steps * (CMP ? 32u : (unsigned)STEP_WORDS)};
            const int bi[1] = {fb};
            int ld = k;
            if constexpr (AIN == 1) {
                for (int j = 0; j < k; ++j) if (p.ids[j] == e) { ld = j; break; }
            }
            const uint16_t *ptile = AIN == 1 ? p.P + (size_t)ld * p.steps * (3 * 16) : nullptr;
            const int ro[1] = {AIN == 0 ? k * (int)p.ldx : 0};
            if constexpr (CMP) {
                const size_t code_words = (size_t)(p.nout / 16) * p.steps * 32u;
                const uint32_t *desc = we + code_words;
                const uint32_t *pay = we + ((code_words + (size_t)(p.nout / 16) * p.nseg + 15u) & ~(size_t)15u);
                auto load_sw = [&](int s, uint32_t (&sw)[4]) {
                    const uint32_t d = desc[(size_t)fb * p.nseg + s];
                    const int ns = sycl::min(SEG, p.steps - s * SEG);
                    cd_expand_row(cd_load_row(pay + cd_off16(d) * 4u, d, ns, ln), d, ns, sw);
                };
                uint32_t cur[4], nxt[4];
                load_sw(0, cur);
                for (int s = 0; s < p.nseg; ++s) {
                    if (s + 1 < p.nseg) load_sw(s + 1, nxt);
                    typename DV<1>::C o[1][1];
                    p.template seg<1, 1>(we, bi, ln, wb, s, ptile, ro, o, cur);
                    total = total + o[0][0];
                    if (s + 1 < p.nseg)
#pragma unroll
                        for (int i = 0; i < 4; ++i) cur[i] = nxt[i];
                }
            } else {
                for (int s = 0; s < p.nseg; ++s) {
                    typename DV<1>::C o[1][1];
                    p.template seg<1, 1>(we, bi, ln, wb, s, ptile, ro, o);
                    total = total + o[0][0];
                }
            }
            if (store_y) p.Y[(size_t)k * p.ldy + col] = total;
        }
        p.part[k * 16 + ln] = total;
        sycl::group_barrier(it.get_group());
        if (k != 0) return;
        if (full && p.top_k == 8) {
            float acc = 0.0f;
            bool first = true;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ej = p.ids[j];
                if (ej < p.exp_lo || ej >= p.exp_hi) continue;
                float v = p.part[j * 16 + ln];
                if (escale) v = v * escale[ej - p.exp_lo];
                v = v * wts[j];
                acc = first ? v : acc + v;
                first = false;
            }
            out[col] = add ? out[col] + acc : acc;
            return;
        }
        float acc = 0.0f;
        bool first = true;
        for (int j = 0; j < p.top_k; ++j) {
            const int ej = p.ids[j];
            if (ej < p.exp_lo || ej >= p.exp_hi) continue;
            float v = p.part[j * 16 + ln];
            if (escale) v = v * escale[ej - p.exp_lo];
            v = v * wts[j];
            acc = first ? v : acc + v;
            first = false;
        }
        out[col] = add ? out[col] + acc : acc;
    }
};

// out[t][c] = ordered weighted sum of the in-shard slots' y (down_reduce's combine)
struct CombineK {
    const float *Y = nullptr; const int32_t *ids = nullptr; const float *wts = nullptr; const float *escale = nullptr;
    float *out = nullptr; int M = 0, top_k = 0, E = 0, exp_lo = 0, exp_hi = 0; bool add = false, full = false;
    float sum8(int t, int c) const {
        float acc = 0.0f;
        bool first = true;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int s = t * 8 + k, e = ids[s];
            if (e < exp_lo || e >= exp_hi) continue;
            float v = Y[(size_t)s * E + c];
            if (escale) v = v * escale[e - exp_lo];
            v = v * wts[s];
            acc = first ? v : acc + v;
            first = false;
        }
        return acc;
    }
    B70_NVFP4_PROPS
    void operator()(sycl::nd_item<2> it) const {
        const int t = (int)it.get_global_id(0), c = (int)it.get_global_id(1);
        if (t >= M || c >= E) return;
        if (full && top_k == 8) {
            const float acc = sum8(t, c);
            const size_t o = (size_t)t * E + c;
            out[o] = add ? out[o] + acc : acc;
            return;
        }
        float acc = 0.0f;
        bool first = true;
        for (int k = 0; k < top_k; ++k) {
            const int s = t * top_k + k, e = ids[s];
            if (e < exp_lo || e >= exp_hi) continue;
            float v = Y[(size_t)s * E + c];
            if (escale) v = v * escale[e - exp_lo];
            v = v * wts[s];
            acc = first ? v : acc + v;
            first = false;
        }
        const size_t o = (size_t)t * E + c;
        out[o] = add ? out[o] + acc : acc;
    }
};
#undef B70_NVFP4_PROPS

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Workspace (device scratch of the prefill and down paths). alloc_workspace sizes every buffer for up to max_tokens
// tokens; one workspace per queue (launches on it must stay in order).
struct Workspace {
    int max_tokens = 0, top_k = 0, n_exp = 0, max_k = 0, max_n = 0, max_tiles = 0;
    int32_t *ntiles = nullptr, *tile_exp = nullptr, *tile_n = nullptr, *tile_slot = nullptr;
    uint16_t *parts = nullptr;   // [max_tiles][max_k / 16][3][TS][16] (64B-aligned)
    uint16_t *xparts = nullptr;  // M <= 8 gate|up: the step's token rows, [max_k / 16][3][8][16]
    uint16_t *hparts = nullptr;  // M <= 8: gate|up's H parts per leader, [SMALL_SLOTS][max_k / 16][3][8][16]
    uint32_t *lead = nullptr;    // M = 2..8: the leader list (SplitRowsK), 1 + LEAD_W x SMALL_SLOTS words
    float *y = nullptr;          // [max_tokens * top_k][max_n]
    // Tracked producer state so paired down / reuse_grouping never consume stale or cross-shard scratch.
    bool has_small_lead = false, has_small_hparts = false, has_prefill_group = false;
    int gu_M = 0, gu_top_k = 0, gu_FF = 0, gu_exp_lo = 0, gu_exp_hi = 0;
    const int32_t *gu_ids = nullptr;

    Workspace() = default;
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
    Workspace(Workspace &&o) noexcept { *this = std::move(o); }
    Workspace &operator=(Workspace &&o) noexcept {
        if (this != &o) {
            max_tokens = o.max_tokens; top_k = o.top_k; n_exp = o.n_exp;
            max_k = o.max_k; max_n = o.max_n; max_tiles = o.max_tiles;
            ntiles = o.ntiles; tile_exp = o.tile_exp; tile_n = o.tile_n; tile_slot = o.tile_slot;
            parts = o.parts; xparts = o.xparts; hparts = o.hparts; lead = o.lead; y = o.y;
            has_small_lead = o.has_small_lead; has_small_hparts = o.has_small_hparts;
            has_prefill_group = o.has_prefill_group;
            gu_M = o.gu_M; gu_top_k = o.gu_top_k; gu_FF = o.gu_FF;
            gu_exp_lo = o.gu_exp_lo; gu_exp_hi = o.gu_exp_hi; gu_ids = o.gu_ids;
            o.ntiles = o.tile_exp = o.tile_n = o.tile_slot = nullptr;
            o.parts = o.xparts = o.hparts = nullptr; o.lead = nullptr; o.y = nullptr;
            o.max_tokens = o.top_k = o.n_exp = o.max_k = o.max_n = o.max_tiles = 0;
            o.has_small_lead = o.has_small_hparts = o.has_prefill_group = false;
            o.gu_ids = nullptr;
        }
        return *this;
    }
};
namespace detail {
// The shape rule of launch_wide_full_raw (empty when admitted): positive dimensions, cols a multiple of 64 (four
// 16-input steps per packed RAW8 scale word), and exactly whole four-unit groups of outputs (gate / up: rows a
// multiple of 64, 16 outputs per unit; down: a multiple of 128, 32 per unit), with 2 x rows representable.
template <int KIND> inline const char* wide_full_raw_shape_error(int rows, int cols) {
    if (rows <= 0 || cols <= 0) return "nvfp4 wide RAW8: rows and cols must be positive";
    if (cols % 64) return "nvfp4 wide RAW8: cols must be a multiple of 64";
    if (rows % (KIND == KIND_GATEUP ? 64 : 128))
        return KIND == KIND_GATEUP ? "nvfp4 wide RAW8: gate / up rows must be a multiple of 64"
                                   : "nvfp4 wide RAW8: down rows must be a multiple of 128";
    if (KIND == KIND_GATEUP && rows > std::numeric_limits<int>::max() / 2) return "nvfp4 wide RAW8: rows too large";
    return nullptr;
}
// tile_bound: tiles this step can hold (max_tiles_for(m, ...); <= 0 or above the workspace: ws.max_tiles). Tiles past
// *ntiles return at once, so the bound only trims empty work-groups.
template <int KIND>
inline void launch_wide_full_raw(sycl::queue& q, const Workspace& ws, const uint32_t* W, const uint32_t* raw,
                                 int rows, int cols, const uint16_t* P, uint16_t* Hp, float* Y, const float* escale,
                                 int tile_bound = 0, float beta = 4.0f, float lb = 25.0f,
                                 ProfEmitFn emit = nullptr) {
    if (const char* err = wide_full_raw_shape_error<KIND>(rows, cols)) throw std::invalid_argument(err);
    const size_t out_rows = KIND == KIND_GATEUP ? size_t(2) * size_t(rows) : size_t(rows);
    WideFullRawK<KIND> k;
    k.W = W; k.raw = raw; k.estride = tile_words(static_cast<int>(out_rows), cols);
    k.raw_estride = out_rows * static_cast<size_t>(cols) / 64u;
    k.steps = cols / 16; k.nout = rows;
    k.ntiles = ws.ntiles; k.tile_exp = ws.tile_exp; k.tile_n = ws.tile_n; k.tile_slot = ws.tile_slot;
    k.P = P; k.Hp = Hp; k.Y = Y; k.escale = escale; k.beta = beta; k.lb = lb;
    const int units = KIND == KIND_GATEUP ? rows / 16 : rows / 32;
    const int tiles = tile_bound > 0 && tile_bound < ws.max_tiles ? tile_bound : ws.max_tiles;
    const sycl::event ev = q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(tiles) * 2,
                                                             static_cast<size_t>(units / 4) * 64}, {1, 64}), k);
    (void)(emit ? emit(ev) : ev);
}
} // namespace detail
inline int max_tiles_for(int max_tokens, int top_k, int n_exp) {
    const size_t nslots = (size_t)max_tokens * (size_t)top_k;
    const size_t dense = ((size_t)max_tokens + (size_t)TS - 1u) / (size_t)TS;
    const size_t moe = nslots / (size_t)TS + std::min((size_t)n_exp, nslots) + 1u;
    const size_t mt = std::max(dense, moe);
    if (mt > (size_t)std::numeric_limits<int>::max())
        throw std::runtime_error("nvfp4: max_tiles overflow");
    return (int)mt;
}
inline void free_workspace(sycl::queue &q, Workspace &w) {
    q.wait();
    auto release = [&](auto *&p) {
        if (p) {
            auto *tmp = p;
            p = nullptr;
            sycl::free(tmp, q);
        }
    };
    release(w.ntiles); release(w.tile_exp); release(w.tile_n); release(w.tile_slot);
    release(w.parts); release(w.xparts); release(w.hparts); release(w.lead); release(w.y);
    w = Workspace{};
}
// max_k: the largest K of the products run on it (gate|up K and down FF); max_n: the largest N (down E)
inline Workspace alloc_workspace(sycl::queue &q, int max_tokens, int top_k, int n_exp, int max_k, int max_n) {
    if (max_tokens <= 0 || top_k <= 0 || n_exp <= 0 || max_k <= 0 || max_k % 64 || max_n <= 0)
        throw std::runtime_error("nvfp4::alloc_workspace: bad sizes");
    if ((size_t)max_tokens > (size_t)std::numeric_limits<int>::max() / (size_t)top_k)
        throw std::runtime_error("nvfp4::alloc_workspace: nslots overflow");
    Workspace w;
    w.max_tokens = max_tokens; w.top_k = top_k; w.n_exp = n_exp; w.max_k = max_k; w.max_n = max_n;
    w.max_tiles = max_tiles_for(max_tokens, top_k, n_exp);
    const size_t steps = (size_t)(max_k / 16), small = steps * 3u * 8u * 16u;
    try {
        w.ntiles = sycl::malloc_device<int32_t>(1, q);
        w.tile_exp = sycl::malloc_device<int32_t>((size_t)w.max_tiles, q);
        w.tile_n = sycl::malloc_device<int32_t>((size_t)w.max_tiles, q);
        w.tile_slot = sycl::malloc_device<int32_t>((size_t)w.max_tiles * (size_t)TS, q);
        w.parts = sycl::aligned_alloc_device<uint16_t>(64, (size_t)w.max_tiles * steps * 3u * (size_t)TS * 16u, q);
        w.xparts = sycl::aligned_alloc_device<uint16_t>(64, small, q);
        w.hparts = sycl::aligned_alloc_device<uint16_t>(64, (size_t)SMALL_SLOTS * small, q);
        w.lead = sycl::malloc_device<uint32_t>(1u + (size_t)detail::LEAD_W * (size_t)SMALL_SLOTS, q);
        w.y = sycl::malloc_device<float>((size_t)max_tokens * (size_t)top_k * (size_t)max_n, q);
        if (!w.ntiles || !w.tile_exp || !w.tile_n || !w.tile_slot || !w.parts || !w.xparts || !w.hparts || !w.lead || !w.y)
            throw std::runtime_error("nvfp4::alloc_workspace: out of device memory");
    } catch (...) {
        free_workspace(q, w);
        throw;
    }
    return w;
}

namespace detail {

inline int seg_workers(int nseg, int GS) {
    int nw = std::min(nseg, MAX_SEG_WORKERS);
    while (GS * nw > 32) --nw;
    return nw;
}
// M = 1 gate|up (one row per tile): the largest divisor of nseg that is at most nseg / 3 (every sub-group runs the same
// number of >= 3 segments). Measured on Inkling-2-Mini shapes (card 5, 2026-12-06): K 2304 (9 segments) 3 workers without
// register prefetch was the best gate|up + down pair on the real p0..p3 weights (88.3 us vs 90.3 for 9 workers with it);
// unbalanced counts (2, 4) were 30-45 % slower. (Down at M = 1 keeps seg_workers: 1 worker was faster alone but 2-4 us
// slower right after the gate|up.)
inline int seg_workers_m1(int nseg) {
    for (int d = std::min(nseg / 3, 32); d > 1; --d)
        if (nseg % d == 0) return d;
    return 1;
}

template <class K>
inline void launch_prod(sycl::queue &q, const K &k0, int nsrc, int nfb,
                        ProfEmitFn emit = nullptr) {
    const size_t lanes = (size_t)K::GS * (size_t)k0.nw * (size_t)SG;
    const size_t slm = (size_t)k0.nseg * (size_t)K::G * (size_t)K::R * 16u;
    if (lanes > 1024u || slm * sizeof(float) > 131072u)
        throw std::runtime_error("nvfp4::launch_prod: shape exceeds Xe2 WG/SLM limits");
    const sycl::event ev = q.submit([&](sycl::handler &h) {
        K k = k0;
        k.part = sycl::local_accessor<float, 1>(sycl::range<1>(slm), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)nsrc, (size_t)nfb * lanes), sycl::range<2>(1, lanes)), k);
    });
    (void)(emit ? emit(ev) : ev);
}

template <int AIN, bool CMP>
inline void launch_down1(sycl::queue &q, const typename Down1K<AIN, CMP>::Base &base, const float *wts,
                         const float *escale, float *out, int E, bool add, bool full, bool write_y,
                         ProfEmitFn emit = nullptr) {
    Down1K<AIN, CMP> k;
    k.p = base; k.wts = wts; k.escale = escale; k.out = out; k.E = E; k.add = add; k.full = full; k.store_y = write_y;
    const size_t lanes = (size_t)base.top_k * SG, slm = (size_t)base.top_k * 16u;
    if (lanes > 1024u) throw std::runtime_error("nvfp4::launch_down1: top_k exceeds the work-group limit");
    const sycl::event ev = q.submit([&](sycl::handler &h) {
        k.p.part = sycl::local_accessor<float, 1>(sycl::range<1>(slm), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(1, (size_t)(E / 16) * lanes), sycl::range<2>(1, lanes)), k);
    });
    (void)(emit ? emit(ev) : ev);
}

inline void launch_group(sycl::queue &q, Workspace &ws, const int32_t *ids, int nslots, int exp_lo, int nexp,
                         ProfEmitFn emit = nullptr) {
    if (nexp <= 0 || nexp > 4096) throw std::runtime_error("nvfp4: grouping supports 1..4096 local experts");
    const sycl::event ev = q.submit([&](sycl::handler &h) {
        GroupK k;
        k.ids = ids; k.nslots = nslots; k.exp_lo = exp_lo; k.nexp = nexp;
        k.ntiles = ws.ntiles; k.tile_exp = ws.tile_exp; k.tile_n = ws.tile_n; k.tile_slot = ws.tile_slot;
        k.max_tiles = ws.max_tiles;
        k.cnt = sycl::local_accessor<int32_t, 1>(sycl::range<1>((size_t)3 * nexp), h);
        h.parallel_for(sycl::nd_range<1>(1024, 1024), k);
    });
    (void)(emit ? emit(ev) : ev);
}

template <int ROWS>
inline void launch_split(sycl::queue &q, Workspace &ws, const float *X, size_t ldx, int xdiv, int M, int K, int ntiles_host,
                         ProfEmitFn emit = nullptr) {
    SplitK<ROWS> k;
    k.X = X; k.ldx = ldx; k.xdiv = xdiv; k.M = M; k.steps = K / 16;
    k.ntiles = ws.ntiles; k.tile_n = ws.tile_n; k.tile_slot = ws.tile_slot; k.P = ws.parts;
    const size_t lanes = (size_t)k.steps * SG, wg = 256;
    const sycl::event ev = q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)ntiles_host, (lanes + wg - 1) / wg * wg), sycl::range<2>(1, wg)), k);
    (void)(emit ? emit(ev) : ev);
}

inline void launch_split_rows(sycl::queue &q, Workspace &ws, const float *X, size_t ldx, int M, int K, const int32_t *ids,
                              int top_k, int exp_lo, int exp_hi,
                              ProfEmitFn emit = nullptr) {
    SplitRowsK k;
    k.X = X; k.ldx = ldx; k.M = M; k.rc = rc_for(M); k.steps = K / 16; k.P = ws.xparts;
    k.ids = ids; k.top_k = top_k; k.nslots = M * top_k; k.exp_lo = exp_lo; k.exp_hi = exp_hi; k.lead = ws.lead;
    const size_t lanes = (size_t)k.steps * SG, wg = 256;
    const sycl::event ev = q.parallel_for(sycl::nd_range<1>((lanes + wg - 1) / wg * wg, wg), k);
    (void)(emit ? emit(ev) : ev);
}

inline void check_act(const ActParams &ap) {
    if (ap.act != Act::SITU && ap.act != Act::SWIGLU && ap.act != Act::GEGLU)
        throw std::runtime_error("nvfp4 moe: unsupported activation");
    if (ap.act == Act::SITU && (!std::isfinite(ap.beta) || ap.beta <= 0.0f || !std::isfinite(ap.linear_beta)))
        throw std::runtime_error("nvfp4 moe: bad SiTU parameters");
}

inline void check_moe(const Workspace *ws, int M, int top_k, int FF, int K, int exp_lo, int exp_hi, bool prefill) {
    if (M <= 0 || top_k <= 0 || !shape_ok(16, K) || FF % 16 || FF <= 0 || exp_lo < 0 || exp_hi <= exp_lo)
        throw std::runtime_error("nvfp4 moe: bad shape (K % 64, FF % 16, exp_lo < exp_hi)");
    if ((size_t)M > (size_t)std::numeric_limits<int>::max() / (size_t)top_k ||
        (size_t)FF > (size_t)std::numeric_limits<int>::max() / 2u)
        throw std::runtime_error("nvfp4 moe: dimension overflow");
    if (prefill) {
        if (!ws || M > ws->max_tokens || top_k != ws->top_k || K > ws->max_k)
            throw std::runtime_error("nvfp4 moe: workspace too small for this step");
    }
}

// run f(integral_constant<RC>) for RC = rc_for(M)
template <class F> inline void with_rc(int M, F &&f) {
    const int rc = rc_for(M);
    if (rc == 1) f(std::integral_constant<int, 1>{});
    else if (rc == 2) f(std::integral_constant<int, 2>{});
    else if (rc == 4) f(std::integral_constant<int, 4>{});
    else f(std::integral_constant<int, 8>{});
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Public launchers (in-order queue; no events returned, no depends_on)

// Dense: Y[m][n] = sum_k X[m][k] W[n][k] (+ bias[n]); W = NVT tiles of N x K. M <= 8: no workspace needed (ws may be
// null); M > 8: ws with max_tokens >= M and max_k >= K.
inline void launch_nvfp4_gemm(sycl::queue &q, Workspace *ws, const uint32_t *Wt, const float *X, float *Y, int N, int K,
                              int M, const float *bias = nullptr,
                              ProfEmitFn emit = nullptr) {
    using namespace detail;
    if (!shape_ok(N, K) || M <= 0) throw std::runtime_error("nvfp4 gemm: N % 16, K % 64, M > 0 required");
    const int steps = K / 16, nseg = (steps + SEG - 1) / SEG;
    auto fill = [&](auto &k) {
        k.W = Wt; k.estride = 0; k.K = K; k.steps = steps; k.nseg = nseg;
        k.nw = seg_workers(nseg, std::remove_reference_t<decltype(k)>::GS); k.nout = N;
        k.X = X; k.ldx = (size_t)K; k.M = M; k.Y = Y; k.ldy = (size_t)N; k.bias = bias;
    };
    if (M <= 8) {
        with_rc(M, [&](auto tag) {
            constexpr int RC = decltype(tag)::value;
            if constexpr (RC < 8) { // (RC 8 fp32 rows: one block per sub-group, no room for two)
                if (N % 32 == 0) {
                    ProdK<RC, 1, KIND_PLAIN, ROWS_DENSE, 0, 2> k;
                    fill(k);
                    launch_prod(q, k, 1, N / 32, emit);
                    return;
                }
            }
            {
                ProdK<RC, 1, KIND_PLAIN, ROWS_DENSE, 0, 1> k;
                fill(k);
                launch_prod(q, k, 1, N / 16, emit);
            }
        });
        return;
    }
    if (!ws || M > ws->max_tiles * TS || K > ws->max_k) throw std::runtime_error("nvfp4 gemm: workspace too small");
    const int nt = (M + TS - 1) / TS;
    launch_split<ROWS_DENSE>(q, *ws, X, (size_t)K, 1, M, K, nt, emit);
    ProdK<8, 2, KIND_PLAIN, ROWS_DENSE, 1> k;
    fill(k);
    k.P = ws->parts;
    launch_prod(q, k, nt, N / 16, emit);
}

// MoE gate|up + activation. Wt: NVT tiles of the shard's experts (expert e at Wt + (e - exp_lo) * tile_words(2 FF, K);
// rows 0..FF-1 gate, FF..2FF-1 up). X [M][K]; exp_ids [M][top_k] (global ids); escale (nullable) per local expert;
// H [M * top_k][FF] (slot = t * top_k + k; out-of-shard slots untouched). M <= 8 runs without a workspace (ws null);
// with one it also leaves H's bf16 parts in ws for a following down_reduce(..., from_gate_up = true).
// skip_h_write is only for COMPACT lists paired with that same down_reduce. The FP32 H buffer stays untouched.
// reuse_grouping (M > 8): ws already holds the grouping of these ids (an earlier gate_up of the same ids).
inline void launch_nvfp4_moe_gate_up_act(sycl::queue &q, Workspace *ws, const uint32_t *Wt, const float *X,
                                         const int32_t *exp_ids, const float *escale, float *H, int M, int top_k, int FF,
                                         int K, ActParams ap = {}, int exp_lo = 0, int exp_hi = 1 << 30,
                                         bool reuse_grouping = false, WeightFormat format = WeightFormat::NVT,
                                         const uint32_t *raw_gu = nullptr, bool skip_h_write = false,
                                         ProfEmitFn emit = nullptr) {
    using namespace detail;
    check_act(ap);
    const bool pre = (M > 8) || (M > 0 && top_k > 0 && (size_t)M * (size_t)top_k > (size_t)SMALL_SLOTS);
    if (pre && format != WeightFormat::NVT) throw std::runtime_error("nvfp4 compact: prefill requires the NVT layout");
    if (skip_h_write && (pre || M == 1 || format != WeightFormat::COMPACT))
        throw std::invalid_argument("nvfp4 skip_h_write requires COMPACT M=2..8");
    const int eff_exp_hi = ws ? std::min(exp_hi, ws->n_exp) : exp_hi;
    check_moe(ws, M, top_k, FF, K, exp_lo, eff_exp_hi, pre);
    const int nslots = M * top_k;
    const int steps = K / 16, nseg = (steps + SEG - 1) / SEG;
    auto fill = [&](auto &k) {
        k.W = Wt; k.estride = tile_words(2 * FF, K); k.K = K; k.steps = steps; k.nseg = nseg;
        k.nw = seg_workers(nseg, std::remove_reference_t<decltype(k)>::GS);
        k.nout = FF; k.X = X; k.ldx = (size_t)K; k.top_k = top_k; k.M = M; k.ids = exp_ids; k.nslots = nslots;
        k.exp_lo = exp_lo; k.exp_hi = eff_exp_hi; k.Y = H; k.ldy = (size_t)FF; k.escale = escale; k.act = (int)ap.act;
        k.beta = ap.beta; k.lb = ap.linear_beta;
    };
    if (!pre) {
        const bool wsok = ws && K <= ws->max_k && FF <= ws->max_k;
        if (ws) {
            ws->has_small_lead = false;
            ws->has_small_hparts = false;
            ws->has_prefill_group = false;
            ws->gu_M = M; ws->gu_top_k = top_k; ws->gu_FF = FF;
            ws->gu_exp_lo = exp_lo; ws->gu_exp_hi = eff_exp_hi; ws->gu_ids = exp_ids;
        }
        if (format == WeightFormat::COMPACT) {
            if (M == 1) {
                const int nw_c = std::min(nseg, 32);
                if (wsok) {
                    launch_split_rows(q, *ws, X, (size_t)K, M, K, exp_ids, top_k, exp_lo, eff_exp_hi, emit);
                    ProdK<1, 1, KIND_GATEUP, ROWS_LEADER, 1, 2, 1, true> k;
                    fill(k); k.nw = nw_c; k.P = ws->xparts; k.Hp = ws->hparts;
                    launch_prod(q, k, nslots, FF / 16, emit);
                    ws->has_small_hparts = true;
                } else {
                    ProdK<1, 1, KIND_GATEUP, ROWS_LEADER, 0, 2, 1, true> k;
                    fill(k); k.nw = nw_c;
                    launch_prod(q, k, nslots, FF / 16, emit);
                }
            } else {
                if (!wsok) throw std::runtime_error("nvfp4 compact: M=2..8 requires a workspace");
                if (!q.is_in_order()) throw std::invalid_argument("nvfp4 compact list requires an in-order queue");
                launch_split_rows(q, *ws, X, (size_t)K, M, K, exp_ids, top_k, exp_lo, eff_exp_hi, emit);
                const int leaders = std::min(nslots, eff_exp_hi - exp_lo);
                const int nw_list = seg_workers(nseg, GuListK<true>::GS);
                if (nw_list == nseg && nw_list >= M) {
                    auto run = [&]<bool FIXED9, bool SMALL>() {
                        GuListK<true, FIXED9, SMALL> k;
                        fill(k); k.P = ws->xparts; k.apitch = rc_for(M); k.Hp = ws->hparts; k.lead = ws->lead;
                        if (skip_h_write) k.Y = nullptr;
                        k.raw = raw_gu; k.raw_estride = (size_t)(2 * FF) * (K / 64);
                        launch_prod(q, k, leaders, FF / 16, emit);
                    };
                    // K = 2304: compile-time 144 steps and nine full segments. M <= 4 also removes the unreachable
                    // high-overlap path. Larger tiles still share SLM between gate and up for n > 4.
                    if (steps == 144 && M <= 4) run.template operator()<true, true>();
                    else if (steps == 144) run.template operator()<true, false>();
                    else run.template operator()<false, false>();
                } else {
                    ProdK<8, 1, KIND_GATEUP, ROWS_LIST, 2, 1, -1, true> k;
                    fill(k); k.P = ws->xparts; k.apitch = rc_for(M); k.Hp = ws->hparts; k.lead = ws->lead;
                    if (skip_h_write) k.Y = nullptr;
                    k.raw = raw_gu; k.raw_estride = (size_t)(2 * FF) * (K / 64);
                    launch_prod(q, k, leaders, FF / 16, emit);
                }
                ws->has_small_lead = true; ws->has_small_hparts = true;
            }
            return;
        }
        // gate and up blocks in separate sub-groups (BS 1: measured faster than both in one, 2026-12-06)
        auto gu = [&](auto bs) {
            constexpr int BS = decltype(bs)::value;
            const int nfb = FF / 16;
            if (M == 1) { // one row: split on the fly (no extra launch); with a workspace it also leaves H's parts
                // (no register prefetch, seg_workers_m1: the best measured M = 1 pair on real weights)
                ProdK<1, 1, KIND_GATEUP, ROWS_LEADER, 0, BS, 0> k;
                fill(k);
                k.nw = seg_workers_m1(nseg);
                if (wsok) k.Hp = ws->hparts;
                launch_prod(q, k, nslots, nfb, emit);
                if (wsok) ws->has_small_hparts = true;
            } else { // the rows split once and the leader list built once (SplitRowsK); per-expert tiles
                launch_split_rows(q, *ws, X, (size_t)K, M, K, exp_ids, top_k, exp_lo, eff_exp_hi, emit);
                ProdK<8, 1, KIND_GATEUP, ROWS_LIST, 2, BS> k;
                fill(k);
                k.P = ws->xparts; k.apitch = rc_for(M); k.Hp = ws->hparts; k.lead = ws->lead;
                launch_prod(q, k, nslots, nfb, emit);
                ws->has_small_lead = true;
                ws->has_small_hparts = true;
            }
        };
        if (M == 1 || wsok) {
            gu(std::integral_constant<int, 1>{});
        } else { // no workspace: the token rows split on the fly (RC 8 with one block per sub-group: no room for two)
            with_rc(M, [&](auto tag) {
                constexpr int RC = decltype(tag)::value;
                ProdK<RC, 1, KIND_GATEUP, ROWS_LEADER, 0, RC == 8 ? 1 : 2> k;
                fill(k);
                launch_prod(q, k, nslots, FF / 16, emit);
            });
        }
        return;
    }
    const int nexp = eff_exp_hi - exp_lo;
    const bool can_reuse = reuse_grouping && ws->has_prefill_group &&
                           ws->gu_ids == exp_ids && ws->gu_M == M && ws->gu_top_k == top_k &&
                           ws->gu_exp_lo == exp_lo && ws->gu_exp_hi == eff_exp_hi;
    if (!can_reuse) {
        launch_group(q, *ws, exp_ids, nslots, exp_lo, nexp, emit);
        ws->has_small_lead = false;
        ws->has_small_hparts = false;
        ws->has_prefill_group = true;
        ws->gu_M = M; ws->gu_top_k = top_k; ws->gu_FF = FF;
        ws->gu_exp_lo = exp_lo; ws->gu_exp_hi = eff_exp_hi; ws->gu_ids = exp_ids;
    }
    const int mt = std::min(ws->max_tiles, max_tiles_for(M, top_k, nexp));
    launch_split<ROWS_TILES>(q, *ws, X, (size_t)K, top_k, M, K, mt, emit);
    ProdK<8, 2, KIND_GATEUP, ROWS_TILES, 1> k;
    fill(k);
    k.P = ws->parts; k.ntiles = ws->ntiles; k.tile_exp = ws->tile_exp; k.tile_n = ws->tile_n; k.tile_slot = ws->tile_slot;
    launch_prod(q, k, mt, FF / 16, emit);
}

// MoE down + ordered weighted reduce. Wt: NVT tiles of the shard's experts (E x FF each); H [M * top_k][FF];
// exp_wts [M][top_k]; escale (nullable) per local expert; out [M][E] (= the combine, or out + combine when add_to_out).
// Always needs ws: max_tokens >= M, max_n >= E, max_k >= FF. M=1 fuses the ordered combine;
// write_y controls whether that kernel also stores per-slot products in ws->y (the other paths always store them).
// skip_combine lets exact TP or the verify convolution consume the list's slot rows directly.
// from_gate_up: H is exactly what the preceding gate_up call on this ws wrote (same exp_ids, M, top_k, shard, with a
// workspace): its grouping (M > 8) and its bf16 parts of H (M <= 8) are reused instead of recomputed from H.
inline void launch_nvfp4_moe_down_reduce(sycl::queue &q, Workspace *ws, const uint32_t *Wt, const float *H,
                                         const int32_t *exp_ids, const float *exp_wts, const float *escale, float *out,
                                         int M, int top_k, int E, int FF, bool add_to_out = false, int exp_lo = 0,
                                         int exp_hi = 1 << 30, bool from_gate_up = false,
                                         WeightFormat format = WeightFormat::NVT, bool write_y = false,
                                         const uint32_t *raw_dn = nullptr, bool skip_combine = false,
                                         ProfEmitFn emit = nullptr) {
    using namespace detail;
    const bool pre = (M > 8) || (M > 0 && top_k > 0 && (size_t)M * (size_t)top_k > (size_t)SMALL_SLOTS);
    if (pre && format != WeightFormat::NVT) throw std::runtime_error("nvfp4 compact: prefill requires the NVT layout");
    if (!ws || M > ws->max_tokens || top_k != ws->top_k || E > ws->max_n || FF > ws->max_k)
        throw std::runtime_error("nvfp4 down: workspace too small");
    const int eff_exp_hi = std::min(exp_hi, ws->n_exp);
    check_moe(ws, M, top_k, E, FF, exp_lo, eff_exp_hi, pre);
    const int nslots = M * top_k;
    const bool gu_match = from_gate_up && ws->gu_ids == exp_ids && ws->gu_M == M &&
                          ws->gu_top_k == top_k && ws->gu_FF == FF &&
                          ws->gu_exp_lo == exp_lo && ws->gu_exp_hi == eff_exp_hi;
    const int steps = FF / 16, nseg = (steps + SEG - 1) / SEG;
    auto fill = [&](auto &k) {
        k.W = Wt; k.estride = tile_words(E, FF); k.K = FF; k.steps = steps; k.nseg = nseg;
        k.nw = seg_workers(nseg, std::remove_reference_t<decltype(k)>::GS);
        k.nout = E; k.X = H; k.ldx = (size_t)FF; k.top_k = top_k; k.M = M; k.ids = exp_ids; k.nslots = nslots;
        k.exp_lo = exp_lo; k.exp_hi = eff_exp_hi; k.Y = ws->y; k.ldy = (size_t)E;
    };
    if (!pre) {
        const bool use_m1_hp = gu_match && M == 1 && ws->has_small_hparts;
        const bool use_list_hp = gu_match && M > 1 && ws->has_small_lead && ws->has_small_hparts;
        const auto h_overlaps_out = [&]() -> bool {
            const uintptr_t h0 = reinterpret_cast<uintptr_t>(H), h1 = h0 + (size_t)nslots * (size_t)FF * sizeof(float);
            const uintptr_t o0 = reinterpret_cast<uintptr_t>(out), o1 = o0 + (size_t)M * (size_t)E * sizeof(float);
            return h0 < o1 && o0 < h1;
        };
        if (M == 1 && (use_m1_hp || !h_overlaps_out())) {
            if (format == WeightFormat::COMPACT) {
                if (use_m1_hp) {
                    ProdK<1, 1, KIND_PLAIN, ROWS_LEADER, 1, 1, 1, true> k;
                    fill(k); k.P = ws->hparts;
                    launch_down1<1, true>(q, k, exp_wts, escale, out, E, add_to_out, exp_lo == 0 && eff_exp_hi == ws->n_exp, write_y, emit);
                } else {
                    ProdK<1, 1, KIND_PLAIN, ROWS_LEADER, 0, 1, 1, true> k;
                    fill(k);
                    launch_down1<0, true>(q, k, exp_wts, escale, out, E, add_to_out, exp_lo == 0 && eff_exp_hi == ws->n_exp, write_y, emit);
                }
            } else {
                if (use_m1_hp) {
                    ProdK<1, 1, KIND_PLAIN, ROWS_LEADER, 1, 1, 1, false> k;
                    fill(k); k.P = ws->hparts;
                    launch_down1<1, false>(q, k, exp_wts, escale, out, E, add_to_out, exp_lo == 0 && eff_exp_hi == ws->n_exp, write_y, emit);
                } else {
                    ProdK<1, 1, KIND_PLAIN, ROWS_LEADER, 0, 1, 1, false> k;
                    fill(k);
                    launch_down1<0, false>(q, k, exp_wts, escale, out, E, add_to_out, exp_lo == 0 && eff_exp_hi == ws->n_exp, write_y, emit);
                }
            }
            return;
        }
        auto go = [&](auto bs) {
            constexpr int BS = decltype(bs)::value;
            const int nfb = E / (16 * BS);
            if (use_list_hp) { // gate|up's H parts and leader list, per-expert tiles
                if (format == WeightFormat::COMPACT) {
                    const int leaders = std::min(nslots, eff_exp_hi - exp_lo);
                    if (!q.is_in_order()) throw std::invalid_argument("nvfp4 down list requires an in-order queue");
                    auto run = [&](auto k) {
                        fill(k); k.P = ws->hparts; k.lead = ws->lead;
                        k.raw = raw_dn; k.raw_estride = (size_t)E * (FF / 64);
                        launch_prod(q, k, leaders, nfb, emit);
                    };
                    if (BS == 2 && steps == 72 && nseg == 5) run(DnListK<true, true>{});
                    else if (BS == 2 && nseg == 5) run(DnListK<true>{});
                    else run(ProdK<8, 1, KIND_PLAIN, ROWS_LIST, 1, BS, -1, true>{});
                } else {
                    ProdK<8, 1, KIND_PLAIN, ROWS_LIST, 1, BS> k;
                    fill(k); k.P = ws->hparts; k.lead = ws->lead;
                    launch_prod(q, k, nslots, nfb, emit);
                }
            } else if constexpr (BS <= 2) { // H split on the fly (RC 8: one block per sub-group, no room for two)
                with_rc(M, [&](auto tag) {
                    constexpr int RC = decltype(tag)::value;
                    constexpr int BSX = RC == 8 ? 1 : BS;
                    if (format == WeightFormat::COMPACT) {
                        ProdK<RC, 1, KIND_PLAIN, ROWS_LEADER, 0, BSX, -1, true> k;
                        fill(k);
                        launch_prod(q, k, nslots, E / (16 * BSX), emit);
                    } else {
                        ProdK<RC, 1, KIND_PLAIN, ROWS_LEADER, 0, BSX> k;
                        fill(k);
                        launch_prod(q, k, nslots, E / (16 * BSX), emit);
                    }
                });
            }
        };
        // two 16-row blocks per sub-group for M >= 2 (measured faster; M = 1: one)
        if (M >= 2 && E % 32 == 0) go(std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, 1>{});
        // Both list layouts have written every live slot for a separate exact finalizer.
        if (skip_combine && write_y && !add_to_out && use_list_hp) return;
    } else {
        const int nexp = eff_exp_hi - exp_lo;
        const bool reuse_grp = gu_match && ws->has_prefill_group;
        if (!reuse_grp) {
            launch_group(q, *ws, exp_ids, nslots, exp_lo, nexp, emit);
            ws->has_small_lead = false;
            ws->has_small_hparts = false;
            ws->has_prefill_group = true;
            ws->gu_M = M; ws->gu_top_k = top_k; ws->gu_FF = FF;
            ws->gu_exp_lo = exp_lo; ws->gu_exp_hi = eff_exp_hi; ws->gu_ids = exp_ids;
        }
        const int mt = std::min(ws->max_tiles, max_tiles_for(M, top_k, nexp));
        launch_split<ROWS_TILES>(q, *ws, H, (size_t)FF, 1, M, FF, mt, emit);
        ProdK<8, 2, KIND_PLAIN, ROWS_TILES, 1> k;
        fill(k);
        k.P = ws->parts; k.ntiles = ws->ntiles; k.tile_exp = ws->tile_exp; k.tile_n = ws->tile_n; k.tile_slot = ws->tile_slot;
        launch_prod(q, k, mt, E / 16, emit);
    }
    CombineK c;
    c.Y = ws->y; c.ids = exp_ids; c.wts = exp_wts; c.escale = escale; c.out = out; c.M = M; c.top_k = top_k; c.E = E;
    c.exp_lo = exp_lo; c.exp_hi = eff_exp_hi; c.add = add_to_out; c.full = exp_lo == 0 && eff_exp_hi == ws->n_exp;
    const size_t wg = 256;
    const sycl::event ev = q.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)M, ((size_t)E + wg - 1) / wg * wg), sycl::range<2>(1, wg)), c);
    (void)(emit ? emit(ev) : ev);
}

} // namespace b70::nvfp4

#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif
