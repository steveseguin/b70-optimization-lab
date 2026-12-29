// Wave-2AO Track B: decoupled FP4 Global KV oracle + GPU gate for Lever #2.
// Formats (per 32-dim group, 4 groups per 128-dim KV head):
//   FP4-G32-F16  : 16 B E2M1 nibbles + 1x FP16 scale  = 18 B/32  (72 B/KV-head -> 288 B/token/layer K+V -> 1.89x vs q8_0)
//   FP4-G32-E8M0 : 16 B E2M1 nibbles + 1x E8M0-half B = 17 B/32  (68 B/KV-head -> 272 B/token/layer K+V -> 2.00x vs q8_0)
// E2M1/scale semantics match xe2_dsv41_kv_fp4.hpp (e2m1_encode / e2m1_value / e8m0_encode_floor / e8m0_to_float):
//   E2M1x2 int units {0,1,2,3,4,6,8,12} feed s8 DPAS losslessly; e2m1_value(c) = 2 * standard_E2M1(c).
//   E8M0 uses the exact quant_idx_block_values convention: sc = e8m0_encode_floor(amax/6), encode unit scale d = 2*e8m0(sc),
//   dequant y = e2m1_value(code) * e8m0(sc) == E2M1_std(code) * d.
//   F16 uses unit scale s = fp16_rne(amax/6), code = e2m1_encode(x, s), dequant y = E2M1_std(code) * float(s).
//
// Canonical AOT build (after Track A's muse_glimmer_fp4_kv.hpp is present):
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Wno-unknown-pragmas -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31 -Iarcane/include -Iarcane/include/kernels/quant -Iarcane/include/kernels/attention arcane/tests/test_muse_2ao_fp4_kv_gpu.cpp -o /tmp/test_muse_2ao_fp4_kv_gpu
// Pure CPU oracle-only verification (plain g++, zero SYCL / zero GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -DB70_SHARED_HOST_ONLY -Iarcane/include/kernels/quant arcane/tests/test_muse_2ao_fp4_kv_gpu.cpp -o /tmp/test_fp4_cpu && /tmp/test_fp4_cpu

#include "xe2_dsv41_kv_fp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#define B70_W2AO_FP4KV_GPU 1
#if __has_include("../src/models/muse_glimmer_fp4_kv.hpp")
#include "../src/models/muse_glimmer_fp4_kv.hpp"
#define B70_W2AO_FP4KV_HDR 1
#else
#define B70_W2AO_FP4KV_HDR 0
#endif
#ifndef B70_W2AO_FP4KV_READY
#define B70_W2AO_FP4KV_READY B70_W2AO_FP4KV_HDR
#endif
#else
#define B70_W2AO_FP4KV_GPU 0
#endif

#if B70_W2AO_FP4KV_GPU
#include "../src/models/muse_glimmer_fa2_128.hpp"
namespace mu = b70::muse;
#endif

namespace dsv = b70::dsv41_kv_fp4;

namespace {

uint64_t checks = 0, failures = 0, skipped = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 80) std::printf("FAIL %s\n", what.c_str());
}

template <class F>
void parallel(size_t n, F f) {
    if (!n) return;
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) pool.emplace_back([=] { for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) f(i); });
    for (auto& t : pool) t.join();
}

uint32_t mix32(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform_signed(uint32_t v) {
    return ((float(mix32(v) >> 8) * 0x1p-24f) * 2.0f) - 1.0f;
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (pure bit math; device + host).
inline uint16_t float_to_half_rne(float x) {
#if defined(__SYCL_DEVICE_ONLY__)
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
#endif
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const uint32_t ax = u & 0x7fffffffu;
    if (ax > 0x7f800000u) {
        uint16_t m = uint16_t((ax >> 13) & 0x03ffu);
        if (!m) m = 1;
        return uint16_t(sign | 0x7c00u | m | 0x0200u);
    }
    if (ax >= 0x7f800000u) return uint16_t(sign | 0x7c00u);
    const int exp = int((ax >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = ax & 0x007fffffu;
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        uint32_t hm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfw = 1u << (shift - 1);
        if (rem > halfw || (rem == halfw && (hm & 1u))) ++hm;
        return uint16_t(sign | uint16_t(hm));
    }
    uint16_t h = uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
}

enum FmtId { FMT_F16 = 0, FMT_E8M0 = 1 };
const char* fmt_name(int fmt) { return fmt == FMT_F16 ? "FP4-G32-F16" : "FP4-G32-E8M0"; }
constexpr size_t blk_bytes_host(int fmt) { return fmt == FMT_F16 ? 18u : 17u; }

inline float e2m1_std(uint32_t code) { return dsv::e2m1_value(code) * 0.5f; }

// Host + device scalar pack of one 32-value group into interleaved 18B (F16) or 17B (E8M0) block bytes.
inline void pack_group_scalar(int fmt, const float* x, uint8_t* blk) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = dsv::block_amax(x[i], amax);
    if (fmt == FMT_F16) {
        const uint16_t sb = float_to_half_rne(amax / 6.0f);
        const float d = dsv::half_to_float(sb);
        for (int j = 0; j < 16; ++j) {
            const uint8_t c0 = dsv::e2m1_encode(x[2 * j], d);
            const uint8_t c1 = dsv::e2m1_encode(x[2 * j + 1], d);
            blk[j] = uint8_t(c0 | (uint8_t(c1) << 4));
        }
        blk[16] = uint8_t(sb & 0xffu);
        blk[17] = uint8_t((sb >> 8) & 0xffu);
    } else {
        const uint8_t sc = dsv::e8m0_encode_floor(amax / 6.0f);
        const float d = 2.0f * dsv::e8m0_to_float(sc);
        for (int j = 0; j < 16; ++j) {
            const uint8_t c0 = dsv::e2m1_encode(x[2 * j], d);
            const uint8_t c1 = dsv::e2m1_encode(x[2 * j + 1], d);
            blk[j] = uint8_t(c0 | (uint8_t(c1) << 4));
        }
        blk[16] = sc;
    }
}

inline void dequant_group_scalar(int fmt, const uint8_t* blk, float* y) {
    if (fmt == FMT_F16) {
        const uint16_t sb = uint16_t(uint16_t(blk[16]) | (uint16_t(blk[17]) << 8));
        const float d = dsv::half_to_float(sb);
        for (int i = 0; i < 32; ++i) {
            const uint32_t code = (blk[i >> 1] >> (4 * (i & 1))) & 15u;
            y[i] = e2m1_std(code) * d;
        }
    } else {
        const float d = dsv::e8m0_to_float(blk[16]);
        for (int i = 0; i < 32; ++i) {
            const uint32_t code = (blk[i >> 1] >> (4 * (i & 1))) & 15u;
            y[i] = dsv::e2m1_value(code) * d;  // exact dequant_idx_block_values formula
        }
    }
}

#if B70_W2AO_FP4KV_GPU
// Q8_0 reference pack/dequant for side-by-side error context.
struct HostQ8 {
    std::vector<int8_t> k, v;
    std::vector<uint16_t> ks, vs;  // FP16 scale bits
};
void q8_quant_block(const float* x, int8_t* q, uint16_t* sbits) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float ax = std::fabs(x[i]);
        if (std::isfinite(ax) && ax > amax) amax = ax;
    }
    const uint16_t sb = float_to_half_rne(amax / 127.0f);
    *sbits = sb;
    const float d = dsv::half_to_float(sb);
    for (int i = 0; i < 32; ++i) {
        float v = d > 0.0f ? x[i] / d : 0.0f;
        if (!std::isfinite(v)) v = 0.0f;
        const int qi = int(std::nearbyint(v));
        q[i] = int8_t(std::clamp(qi, -127, 127));
    }
}

// SoA device/host planes for attention kernels:
// codes: [rows, kvh, 4 groups, 16 B] = [rows, 2, 64] uint8 per K and per V;
// scales: [rows, kvh, 4] where each element is 2 B (F16 scale bits) or 1 B (E8M0 code) depending on fmt.
struct Fp4PlanesHost {
    std::vector<uint8_t> k_codes, v_codes, k_sc, v_sc;
    size_t scale_elem_bytes(int fmt) const { return fmt == FMT_F16 ? 2u : 1u; }
};

Fp4PlanesHost pack_planes_host(int fmt, const std::vector<float>& kf, const std::vector<float>& vf, int rows, int kv_heads) {
    Fp4PlanesHost p;
    const size_t sb = p.scale_elem_bytes(fmt);
    p.k_codes.resize(size_t(rows) * kv_heads * 64);
    p.v_codes.resize(size_t(rows) * kv_heads * 64);
    p.k_sc.resize(size_t(rows) * kv_heads * 4 * sb);
    p.v_sc.resize(size_t(rows) * kv_heads * 4 * sb);
#if B70_W2AO_FP4KV_READY
    const auto f = (fmt == FMT_F16) ? b70::muse::fp4kv::Fp4ScaleFmt::F16 : b70::muse::fp4kv::Fp4ScaleFmt::E8M0;
    const int kv_dim = kv_heads * 128;
    parallel(size_t(rows), [&](size_t r) {
        b70::muse::fp4kv::pack_fp4_row_cpu(kf.data() + r * kv_dim, kv_dim,
                                           p.k_codes.data() + r * kv_heads * 64,
                                           p.k_sc.data() + r * kv_heads * 4 * sb, f);
        b70::muse::fp4kv::pack_fp4_row_cpu(vf.data() + r * kv_dim, kv_dim,
                                           p.v_codes.data() + r * kv_heads * 64,
                                           p.v_sc.data() + r * kv_heads * 4 * sb, f);
    });
#else
    parallel(size_t(rows) * kv_heads, [&](size_t row_kh) {
        const int r = int(row_kh / size_t(kv_heads)), kvh = int(row_kh % size_t(kv_heads));
        for (int side = 0; side < 2; ++side) {
            const std::vector<float>& src = side == 0 ? kf : vf;
            std::vector<uint8_t>& codes = side == 0 ? p.k_codes : p.v_codes;
            std::vector<uint8_t>& sc = side == 0 ? p.k_sc : p.v_sc;
            uint8_t blk[18];
            for (int g = 0; g < 4; ++g) {
                float grp[32];
                for (int i = 0; i < 32; ++i)
                    grp[i] = src[(size_t(r) * kv_heads + kvh) * 128 + g * 32 + i];
                pack_group_scalar(fmt, grp, blk);
                uint8_t* dst_codes = codes.data() + (size_t(r) * kv_heads + kvh) * 64 + g * 16;
                std::memcpy(dst_codes, blk, 16);
                uint8_t* dst_sc = sc.data() + ((size_t(r) * kv_heads + kvh) * 4 + g) * sb;
                std::memcpy(dst_sc, blk + 16, sb);
            }
        }
    });
#endif
    return p;
}

// Dequantize packed SoA planes back to FP32 [rows, kv_heads, 128] for exact "what the codes represent" reference.
void dequant_planes_host(int fmt, const Fp4PlanesHost& p, int rows, int kv_heads,
                         std::vector<float>& k_out, std::vector<float>& v_out) {
    const size_t sb = p.scale_elem_bytes(fmt);
    k_out.resize(size_t(rows) * kv_heads * 128);
    v_out.resize(size_t(rows) * kv_heads * 128);
#if B70_W2AO_FP4KV_READY
    const auto f = (fmt == FMT_F16) ? b70::muse::fp4kv::Fp4ScaleFmt::F16 : b70::muse::fp4kv::Fp4ScaleFmt::E8M0;
    const int kv_dim = kv_heads * 128;
    parallel(size_t(rows), [&](size_t r) {
        b70::muse::fp4kv::unpack_fp4_row_cpu(p.k_codes.data() + r * kv_heads * 64,
                                             p.k_sc.data() + r * kv_heads * 4 * sb, kv_dim, f,
                                             k_out.data() + r * kv_dim);
        b70::muse::fp4kv::unpack_fp4_row_cpu(p.v_codes.data() + r * kv_heads * 64,
                                             p.v_sc.data() + r * kv_heads * 4 * sb, kv_dim, f,
                                             v_out.data() + r * kv_dim);
    });
#else
    parallel(size_t(rows) * kv_heads, [&](size_t row_kh) {
        uint8_t blk[18];
        for (int side = 0; side < 2; ++side) {
            const std::vector<uint8_t>& codes = side == 0 ? p.k_codes : p.v_codes;
            const std::vector<uint8_t>& sc = side == 0 ? p.k_sc : p.v_sc;
            std::vector<float>& dst = side == 0 ? k_out : v_out;
            for (int g = 0; g < 4; ++g) {
                std::memcpy(blk, codes.data() + row_kh * 64 + g * 16, 16);
                std::memcpy(blk + 16, sc.data() + (row_kh * 4 + g) * sb, sb);
                float y[32];
                dequant_group_scalar(fmt, blk, y);
                for (int i = 0; i < 32; ++i) dst[row_kh * 128 + g * 32 + i] = y[i];
            }
        }
    });
#endif
}

// Q8_0 SoA packing of FP32 K/V (codes [rows, 2, 128] int8, scales FP16 bits [rows, 2, 4]).
void pack_q8_host(const std::vector<float>& kf, const std::vector<float>& vf, int rows, int kv_heads,
                  std::vector<int8_t>& kq, std::vector<int8_t>& vq,
                  std::vector<uint16_t>& ks, std::vector<uint16_t>& vs) {
    const size_t elems = size_t(rows) * kv_heads * 128;
    kq.resize(elems); vq.resize(elems);
    ks.resize(elems / 32); vs.resize(elems / 32);
    parallel(elems / 32, [&](size_t blk_idx) {
        const size_t base = blk_idx * 32;
        uint16_t sb = 0;
        q8_quant_block(kf.data() + base, kq.data() + base, &sb);
        ks[blk_idx] = sb;
        q8_quant_block(vf.data() + base, vq.data() + base, &sb);
        vs[blk_idx] = sb;
    });
}

// FP64 two-pass softmax for a subset of query rows at positions m (linear causal call starting at pos0, M rows).
// k_deq, v_deq are [pos0 + M, kvh, 128] dequantized float values (or original FP32 K/V for end-to-end reference).
std::vector<float> ref_attention_f64_subset(const std::vector<float>& q, const std::vector<float>& k_deq,
                                            const std::vector<float>& v_deq, int M, int pos0, int n_heads, int n_kv_heads,
                                            int swa_window, float scale, const std::vector<int>& m_rows) {
    const int ratio = n_heads / n_kv_heads;
    std::vector<float> out(m_rows.size() * size_t(n_heads) * 128, 0.0f);
    parallel(m_rows.size() * size_t(n_heads), [&](size_t job) {
        const size_t ri = job / size_t(n_heads);
        const int m = m_rows[ri], head = int(job % size_t(n_heads)), kvh = head / ratio;
        const float* qh = q.data() + (size_t(m) * n_heads + head) * 128;
        float* oh = out.data() + (ri * size_t(n_heads) + size_t(head)) * 128;
        const int hi = pos0 + m, lo = swa_window > 0 ? std::max(0, hi + 1 - swa_window) : 0;
        const size_t nkeys = size_t(hi - lo + 1);
        std::vector<double> scores(nkeys);
        double top = -std::numeric_limits<double>::infinity();
        bool any_nan = false;
        for (size_t t = 0; t < nkeys; ++t) {
            const size_t row = size_t(lo) + t;
            const size_t base = (row * size_t(n_kv_heads) + size_t(kvh)) * 128;
            double dot = 0.0;
            for (int d = 0; d < 128; ++d) dot += double(qh[d]) * double(k_deq[base + size_t(d)]);
            const double s = dot * double(scale);
            scores[t] = s;
            if (std::isnan(s)) any_nan = true;
            else if (s > top) top = s;
        }
        if (any_nan || nkeys == 0) {
            std::fill(oh, oh + 128, std::numeric_limits<float>::quiet_NaN());
            return;
        }
        double sum = 0.0;
        double acc[128]{};
        for (size_t t = 0; t < nkeys; ++t) {
            const size_t row = size_t(lo) + t;
            const size_t base = (row * size_t(n_kv_heads) + size_t(kvh)) * 128;
            const double w = std::exp(scores[t] - top);
            sum += w;
            for (int d = 0; d < 128; ++d) acc[d] += w * double(v_deq[base + size_t(d)]);
        }
        for (int d = 0; d < 128; ++d) oh[d] = float(sum != 0.0 ? acc[d] / sum : std::numeric_limits<double>::quiet_NaN());
    });
    return out;
}

// Extract subset rows from a [M, n_heads, 128] tensor into m_rows order.
std::vector<float> gather_rows(const std::vector<float>& full, int n_heads, const std::vector<int>& m_rows) {
    std::vector<float> out(m_rows.size() * size_t(n_heads) * 128);
    for (size_t r = 0; r < m_rows.size(); ++r)
        std::memcpy(out.data() + r * size_t(n_heads) * 128,
                    full.data() + size_t(m_rows[r]) * size_t(n_heads) * 128, size_t(n_heads) * 128 * sizeof(float));
    return out;
}

std::vector<float> make_kv_random(int rows, int kv_heads, uint32_t seed, bool outliers) {
    std::vector<float> out(size_t(rows) * kv_heads * 128);
    parallel(size_t(rows) * kv_heads, [&](size_t row_kh) {
        const size_t base = row_kh * 128;
        for (int d = 0; d < 128; ++d) {
            // Sum of uniforms approximates a Gaussian without trig cost; heavy outlier channels at fixed dims.
            uint32_t u = mix32(uint32_t((row_kh * 131 + size_t(d)) * 3u) ^ seed);
            float v = uniform_signed(int(u)) + 0.5f * uniform_signed(u + 17u) + 0.25f * uniform_signed(u + 91u);
            if (outliers && (d % 32 == 3 || d % 32 == 17)) v *= 24.0f;  // 2 heavy outlier dims per 32-group
            out[base + size_t(d)] = v * 0.35f;
        }
    });
    return out;
}

std::vector<float> make_q_random(int M, int n_heads, uint32_t seed) {
    std::vector<float> q(size_t(M) * n_heads * 128);
    parallel(q.size() / 4, [&](size_t i) {
        const float v = 0.5f * (uniform_signed(uint32_t(i) * 3u + seed) + uniform_signed(uint32_t(i) * 3u + seed + 5u));
        for (int k = 0; k < 4; ++k) q[i * 4 + size_t(k)] = v;
    });
    return q;
}
#endif  // B70_W2AO_FP4KV_GPU

struct Cmp { double rel_l2 = 0, max_abs = 0; size_t nonfinite_got = 0, nonfinite_ref = 0, mismatches = 0; };
Cmp cmp_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    Cmp c{};
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        const bool rf = std::isfinite(ref[i]), gf = std::isfinite(got[i]);
        c.nonfinite_ref += rf ? 0 : 1;
        c.nonfinite_got += gf ? 0 : 1;
        if (rf != gf) { ++c.mismatches; continue; }
        if (!rf) continue;
        const double e = std::abs(double(got[i]) - double(ref[i]));
        num += e * e;
        den += double(ref[i]) * double(ref[i]);
        if (e > mx) mx = e;
    }
    c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1e30 : 0.0);
    c.max_abs = mx;
    return c;
}

// ------------------------- Pure CPU oracle tests (run in both host-only and GPU builds) -------------------------

void test_half_roundtrip() {
    size_t bad = 0, nan_bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t u = uint16_t(h);
        const float f = dsv::half_to_float(u);
        const uint16_t back = float_to_half_rne(f);
        if ((u & 0x7fffu) > 0x7c00u) {
            if ((back & 0x7fffu) <= 0x7c00u) ++nan_bad;
        } else if (back != u) {
            ++bad;
        }
    }
    check(bad == 0 && nan_bad == 0, "float_to_half_rne exact RNE round-trip over all 65536 half patterns");

    // Independent ground-truth RNE check via binary search on the exact sorted FP16 value table (including ties-to-even).
    std::vector<float> htab(0x7c01);
    for (uint32_t h = 0; h <= 0x7c00u; ++h) htab[h] = dsv::half_to_float(uint16_t(h));
    auto oracle_half = [&](float f) -> uint16_t {
        uint32_t fb = 0;
        std::memcpy(&fb, &f, 4);
        const uint16_t sign = uint16_t((fb >> 16) & 0x8000u);
        const uint32_t ax = fb & 0x7fffffffu;
        if (ax >= 0x7f800000u) return uint16_t(sign | 0x7c00u);
        if (ax >= 0x477ff000u) return uint16_t(sign | 0x7c00u);  // >= 65520.0f -> RNE overflow to Inf
        const float x = f >= 0.0f ? f : -f;
        int lo = 0, hi = 0x7bff;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (htab[size_t(mid)] <= x) lo = mid; else hi = mid - 1;
        }
        if (lo >= 0x7bff) return uint16_t(sign | 0x7bffu);
        const int upper = lo + 1;
        const float dlo = x - htab[size_t(lo)], dhi = htab[size_t(upper)] - x;
        uint16_t best = static_cast<uint16_t>((dlo < dhi || (dlo == dhi && (lo & 1) == 0)) ? lo : upper);
        return uint16_t(sign | best);
    };
    size_t rne_bad = 0;
    for (uint32_t i = 0; i < 200000u; ++i) {
        uint32_t bits = mix32(i * 2654435761u + 7u);
        // Include dense coverage near subnormal/normal boundaries and small exponents as well as full range.
        if (i % 2 == 0) bits = (bits & 0x807fffffu) | ((bits % 50u) << 23);
        if ((bits & 0x7fffffffu) > 0x7f800000u) continue;  // NaN payload propagation tested separately
        float f = 0;
        std::memcpy(&f, &bits, 4);
        const uint16_t got = float_to_half_rne(f), want = oracle_half(f);
        if (got != want) ++rne_bad;
    }
    check(rne_bad == 0, "float_to_half_rne matches independent binary-search RNE oracle on 200000 floats");

    const float specials[] = {0.0f, -0.0f, 1e-45f, -1e-45f, 1e-40f, 5.9604645e-8f, 2.98023223876953125e-8f,
                              6.0e-5f, 65504.0f, 65520.0f, 70000.0f, std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    for (float f : specials) {
        const uint16_t hb = float_to_half_rne(f);
        const float back = dsv::half_to_float(hb);
        if (std::isnan(f)) check(std::isnan(back), "float->half NaN stays NaN");
        else check(hb == oracle_half(f), "float->half special matches RNE oracle");
        if (f == 0.0f || f == -0.0f) check(std::signbit(back) == std::signbit(f), "float->half +-0 sign preserved");
    }
}

void test_fp4_cpu_oracle() {
    test_half_roundtrip();

    // Block byte sizes and per-layer token byte math.
    check(blk_bytes_host(FMT_F16) == 18 && blk_bytes_host(FMT_E8M0) == 17, "18 B/32 and 17 B/32 group sizes");
    const size_t layer_b_f16 = size_t(2 * 2 * 4) * blk_bytes_host(FMT_F16);   // 2 KV heads x 2 (K,V) x 4 groups
    const size_t layer_b_e8m0 = size_t(2 * 2 * 4) * blk_bytes_host(FMT_E8M0);
    const size_t layer_b_q8 = size_t(2 * 2) * (128 + 8);
    check(layer_b_f16 == 288 && layer_b_e8m0 == 272 && layer_b_q8 == 544, "K+V bytes per token per global layer");
    check(std::fabs(double(layer_b_q8) / double(layer_b_f16) - 17.0 / 9.0) < 1e-12, "F16-scale ratio 17/9 (1.89x)");
    check(layer_b_q8 == 2 * layer_b_e8m0, "E8M0 ratio exact 2.00x vs q8_0");

    // Signed zero group: amax == 0 -> scale 0, codes keep sign nibble, dequant preserves +-0 signbit.
    for (int fmt : {FMT_F16, FMT_E8M0}) {
        float z[32];
        for (int i = 0; i < 32; ++i) z[i] = (i & 1) ? -0.0f : 0.0f;
        uint8_t blk[18]{};
        float y[32]{};
        pack_group_scalar(fmt, z, blk);
        dequant_group_scalar(fmt, blk, y);
        bool sok = true;
        for (int i = 0; i < 32; ++i) if (y[i] != 0.0f || std::signbit(y[i]) != ((i & 1) != 0)) sok = false;
        check(sok, std::string("+-0 sign round-trip ") + fmt_name(fmt));

        // Mixed zeros with nonzero values keep -0 sign in codes too.
        for (int i = 0; i < 32; ++i) z[i] = (i % 3 == 0) ? -0.0f : (i & 2 ? 2.5f : -1.25f);
        pack_group_scalar(fmt, z, blk);
        dequant_group_scalar(fmt, blk, y);
        sok = true;
        for (int i = 0; i < 32; ++i)
            if (z[i] == 0.0f && (y[i] != 0.0f || std::signbit(y[i]) != std::signbit(z[i]))) sok = false;
        check(sok, std::string("mixed signed-zero round-trip ") + fmt_name(fmt));
    }

    // Special values: subnormals, +-Inf, NaN. Verify oracle safety invariants and cross-check against dsv helpers.
    const uint32_t bit_patterns[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x00800000u,  // zero and subnormals
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f7fffffu, 0xff7fffffu,  // Inf, NaN, max finite
        0x2f800000u, 0x33000000u, 0x3f800000u, 0xbf800000u,                            // tiny and normal
    };
    for (int fmt : {FMT_F16, FMT_E8M0}) {
        for (size_t trial = 0; trial < 64; ++trial) {
            float x[32], y[32];
            for (int i = 0; i < 32; ++i)
                x[i] = dsv::f32_from_bits(bit_patterns[(trial * 7 + size_t(i)) % (sizeof(bit_patterns) / 4)]);
            uint8_t blk[18];
            std::memset(blk, 0xcc, sizeof blk);
            pack_group_scalar(fmt, x, blk);
            dequant_group_scalar(fmt, blk, y);
            for (int i = 0; i < 32; ++i) {
                const uint32_t code = (blk[i >> 1] >> (4 * (i & 1))) & 15u;
                check(code < 16u, "E2M1 code nibble < 16");
            }
            if (fmt == FMT_E8M0) {
                check(blk[16] != 0xffu, "E8M0 scale never emits 0xFF NaN code");
                const float d_e8 = dsv::e8m0_to_float(blk[16]);
                bool match = true;
                for (int i = 0; i < 32; ++i) {
                    const uint32_t code = (blk[i >> 1] >> (4 * (i & 1))) & 15u;
                    const float expect = dsv::e2m1_value(code) * d_e8;
                    if (!(y[i] == expect || (std::isnan(y[i]) && std::isnan(expect)) ||
                          (y[i] == 0.0f && expect == 0.0f && std::signbit(y[i]) == std::signbit(expect))))
                        match = false;
                }
                check(match, "E8M0 dequant matches xe2_dsv41_kv_fp4 dequant_idx_block_values formula");
            }
        }

        // Broad random finite sweep + heavy outlier channels: compare F16 vs E8M0 quant/dequant relL2 & max_abs.
        const int n_groups = 2048;
        std::vector<float> src(size_t(n_groups) * 32), dq_f16(src.size()), dq_e8(src.size());
        for (int g = 0; g < n_groups; ++g) {
            for (int i = 0; i < 32; ++i) {
                const uint32_t h = mix32(uint32_t(g * 32 + i) + 1234u);
                const float ex = float((h >> 8) % 21u) - 10.0f;  // 2^-10 .. 2^10 exponent range
                float v = uniform_signed(uint32_t(g * 32 + i) ^ 0x55aa55u) * std::pow(2.0f, ex);
                if (i == 3 || i == 19) v *= 48.0f;               // heavy outlier channels inside each group
                src[size_t(g) * 32 + size_t(i)] = v;
            }
        }
        std::vector<uint8_t> packed_f16(size_t(n_groups) * 18), packed_e8(size_t(n_groups) * 17);
        for (int g = 0; g < n_groups; ++g) {
            pack_group_scalar(FMT_F16, src.data() + size_t(g) * 32, packed_f16.data() + size_t(g) * 18);
            dequant_group_scalar(FMT_F16, packed_f16.data() + size_t(g) * 18, dq_f16.data() + size_t(g) * 32);
            pack_group_scalar(FMT_E8M0, src.data() + size_t(g) * 32, packed_e8.data() + size_t(g) * 17);
            dequant_group_scalar(FMT_E8M0, packed_e8.data() + size_t(g) * 17, dq_e8.data() + size_t(g) * 32);
        }
        // Compare against FP64 reference of the original values and print side-by-side error metrics.
        const Cmp cf = cmp_vec(dq_f16, src);
        const Cmp ce = cmp_vec(dq_e8, src);
        check(cf.nonfinite_got == 0 && ce.nonfinite_got == 0 && cf.mismatches == 0, "random outlier FP4 round-trip finite");
        // E8M0 power-of-2 scale with floor() + 48x outlier per group has larger block error by format design; F16 wins there.
        check(cf.rel_l2 < 0.06 && ce.rel_l2 < 0.15, "random outlier FP4 quant relL2 budgets (F16 < 0.06, E8M0 < 0.15)");
        std::printf("FP4_ORACLE_ROUNDTRIP outlier=1 relL2_f16=%.6e max_abs_f16=%.6e relL2_e8m0=%.6e max_abs_e8m0=%.6e "
                    "relL2_ratio_f16_over_e8m0=%.4f\n",
                    cf.rel_l2, cf.max_abs, ce.rel_l2, ce.max_abs, cf.rel_l2 / ce.rel_l2);
    }
}

// ------------------------- GPU kernels & tests -------------------------

#if B70_W2AO_FP4KV_GPU

// Self-contained GPU group pack+dequant kernel (1 thread per 32-value group; no SLM, no barriers).
// Validates that device-side E2M1 + scale packing produces byte-identical 18B/17B blocks to the CPU oracle and
// dequantizes to the exact same floats. Also leaves packed blocks on device for host memcmp verification.
template <int FMT>
struct GroupRoundtripKernel {
    const float* in;
    uint8_t* out_blk;
    float* out_dq;
    int n_groups;

    void operator()(sycl::nd_item<1> it) const {
        const int gid = int(it.get_global_id(0));
        if (gid >= n_groups) return;
        float x[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) x[i] = in[gid * 32 + i];
        uint8_t blk[FMT == FMT_F16 ? 18 : 17];
        pack_group_scalar(FMT, x, blk);
        const int nb = FMT == FMT_F16 ? 18 : 17;
        for (int b = 0; b < nb; ++b) out_blk[size_t(gid) * size_t(nb) + b] = blk[b];
        float y[32];
        dequant_group_scalar(FMT, blk, y);
#pragma unroll
        for (int i = 0; i < 32; ++i) out_dq[gid * 32 + i] = y[i];
    }
};

template <class T>
struct GBuf {
    sycl::queue& q;
    T* p;
    size_t n;
    explicit GBuf(sycl::queue& q, size_t n)
        : q(q), p(sycl::aligned_alloc_device<T>(64, std::max<size_t>(n, 64), q)), n(n) {
        if (!p) throw std::runtime_error("device alloc failed");
    }
    GBuf(const GBuf&) = delete;
    ~GBuf() { q.wait(); sycl::free(p, q); }
    void put(const T* s, size_t c) { if (c) q.memcpy(p, s, c * sizeof(T)).wait_and_throw(); }
    void put(const std::vector<T>& v) { put(v.data(), v.size()); }
    std::vector<T> get(size_t c) const { std::vector<T> v(c); if (c) q.memcpy(v.data(), p, c * sizeof(T)).wait_and_throw(); return v; }
};

void gpu_roundtrip_test(sycl::queue& q) {
    const int n_groups = 4096;
    std::vector<float> src(size_t(n_groups) * 32);
    parallel(size_t(n_groups), [&](size_t g) {
        for (int i = 0; i < 32; ++i) {
            const uint32_t r = mix32(uint32_t(g * 32 + i) ^ 0xabcdefu);
            float v = uniform_signed(uint32_t(g * 32 + i)) * std::pow(2.0f, float(int(r % 17u) - 8));
            if (i == 7 || i == 23) v *= 32.0f;
            if (g % 64 == 0 && i == 0) v = (g & 128) ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
            if (g % 64 == 1) v = (i & 1) ? -0.0f : 0.0f;
            if (g % 64 == 2) v *= 1e-8f;  // subnormal FP16 scale region
            src[g * 32 + size_t(i)] = v;
        }
    });
    GBuf<float> din(q, src.size()), ddq(q, src.size());
    din.put(src);
    for (int fmt : {FMT_F16, FMT_E8M0}) {
        const size_t nb = blk_bytes_host(fmt);
        GBuf<uint8_t> dblk(q, size_t(n_groups) * nb);
        if (fmt == FMT_F16) {
            q.parallel_for(sycl::nd_range<1>(size_t(n_groups), 64), GroupRoundtripKernel<FMT_F16>{din.p, dblk.p, ddq.p, n_groups});
        } else {
            q.parallel_for(sycl::nd_range<1>(size_t(n_groups), 64), GroupRoundtripKernel<FMT_E8M0>{din.p, dblk.p, ddq.p, n_groups});
        }
        q.wait_and_throw();
        const auto got_blk = dblk.get(size_t(n_groups) * nb);
        const auto got_dq = ddq.get(src.size());
        size_t byte_diff = 0, dq_bits_diff = 0;
        std::vector<uint8_t> exp_blk(size_t(n_groups) * nb);
        std::vector<float> exp_dq(src.size());
        for (int g = 0; g < n_groups; ++g) {
            uint8_t b[18];
            pack_group_scalar(fmt, src.data() + size_t(g) * 32, b);
            std::memcpy(exp_blk.data() + size_t(g) * nb, b, nb);
            dequant_group_scalar(fmt, b, exp_dq.data() + size_t(g) * 32);
            for (size_t j = 0; j < nb; ++j)
                if (got_blk[size_t(g) * nb + j] != exp_blk[size_t(g) * nb + j]) ++byte_diff;
            for (int i = 0; i < 32; ++i) {
                uint32_t a = 0, c = 0;
                std::memcpy(&a, &got_dq[size_t(g) * 32 + i], 4);
                std::memcpy(&c, &exp_dq[size_t(g) * 32 + i], 4);
                const bool both_nan = std::isnan(got_dq[size_t(g) * 32 + i]) && std::isnan(exp_dq[size_t(g) * 32 + i]);
                if (a != c && !both_nan) ++dq_bits_diff;
            }
        }
        check(byte_diff == 0 && dq_bits_diff == 0, std::string("GPU vs CPU oracle pack/dequant exact ") + fmt_name(fmt));
        std::printf("FP4_GPU_ROUNDTRIP fmt=%s groups=%d byte_diff=%zu dq_bits_diff=%zu ok=%d\n",
                    fmt_name(fmt), n_groups, byte_diff, dq_bits_diff, (byte_diff == 0 && dq_bits_diff == 0) ? 1 : 0);
    }
}

// -------------------------------------------------------------------------------------------------------------
// Adapter glue to Track A's b70::muse::fp4kv (muse_glimmer_fp4_kv.hpp).
// Every call site to Opus's new symbols is isolated in one short function below with a // TODO(w2ao-wire): marker.
// SoA plane layout passed to these adapters (align in ONE place if Opus chose interleaved 72B/68B rows):
//   codes   : uint8_t [row][kvh][4 groups][16 B]     (row stride = kvh * 64 B = 128 B for kvh=2)
//   scales  : F16 -> uint16_t/half FP16 scale bits [row][kvh][4]; E8M0 -> uint8_t scale code [row][kvh][4]
//             where dequant value = E2M1_std(code) * scale (for F16: scale = fp16(amax/6), so s8-DPAS int-unit
//             multiplier is 0.5*float(scale); for E8M0: y = e2m1_value(code)*e8m0(sc) = e2m1_std(code)*(2*e8m0(sc))).

struct Fp4DeviceKv {
    GBuf<uint8_t> kc, vc, ks, vs;
    Fp4DeviceKv(sycl::queue& q, const Fp4PlanesHost& h, int fmt)
        : kc(q, h.k_codes.size()), vc(q, h.v_codes.size()), ks(q, h.k_sc.size()), vs(q, h.v_sc.size()) {
        (void)fmt;
        kc.put(h.k_codes); vc.put(h.v_codes); ks.put(h.k_sc); vs.put(h.v_sc);
    }
};

#if B70_W2AO_FP4KV_READY
namespace fp4 = b70::muse::fp4kv;

static fp4::Fp4ScaleFmt to_fp4_fmt(int fmt) {
    return fmt == FMT_F16 ? fp4::Fp4ScaleFmt::F16 : fp4::Fp4ScaleFmt::E8M0;
}

static bool opus_fa2_fp4_launch(sycl::queue& q, int fmt, const Fp4DeviceKv& kv, const float* Q, float* out,
                                int M, int pos0, int n_heads, int n_kv_heads, int swa_window, float scale) {
    fp4::Fa2Fp4Args args{};
    args.Q = Q;
    args.kv = {kv.kc.p, kv.ks.p, kv.vc.p, kv.vs.p};
    args.out = out;
    args.M = M;
    args.pos0 = pos0;
    args.n_heads = n_heads;
    args.n_kv_heads = n_kv_heads;
    args.swa_window = swa_window;
    args.scale = scale;
    return fp4::try_launch_fa2_128_fp4_s8(q, args, to_fp4_fmt(fmt), 128);
}

static bool opus_m1_fp4_launch(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, int fmt, const Fp4DeviceKv& kv, const float* Q, float* out,
                               int kv_pos, int n_heads, int n_kv_heads, int swa_window, float scale, int splits) {
    const fp4::Fp4Cache cache{kv.kc.p, kv.ks.p, kv.vc.p, kv.vs.p};
    return fp4::try_launch_gqa16_m1_fp4_s8(q, splitk_ws, Q, cache, to_fp4_fmt(fmt), out,
                                           kv_pos, n_heads, n_kv_heads, 128, scale, swa_window, splits);
}

using Fp4CompactLayerDescHost = fp4::MuseLayerFp4KvDesc;

static void opus_compact_fp4_launch(sycl::queue& q, int fmt, const std::vector<Fp4CompactLayerDescHost>& descs_host,
                                    int n_layers, int kv_heads, int pos, int /*ring_pos*/, int /*cap*/,
                                    const std::vector<int>& path_rows) {
    GBuf<Fp4CompactLayerDescHost> d_descs(q, descs_host.size());
    d_descs.put(descs_host.data(), descs_host.size());
    q.wait_and_throw();
    fp4::launch_compact_muse_kv_path_fp4(q, to_fp4_fmt(fmt), d_descs.p, n_layers, kv_heads, pos,
                                         path_rows.data(), int(path_rows.size()));
}
#endif  // B70_W2AO_FP4KV_READY

void gpu_attention_and_compact_tests(sycl::queue& q) {
#if B70_W2AO_FP4KV_READY
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
#endif
    constexpr int kH = 32, kKV = 2, kHD = 128;
    constexpr float kScale = 0.08838834764831845f;

    // ---------- 1) FA2-128 FP4 at M=512 ----------
    const std::vector<int> m_rows = {0, 1, 7, 15, 31, 63, 127, 128, 255, 256, 383, 511};
    for (int pos0 : {0, 4096}) {
        const int M = 512, swa = 0;
        const int rows = pos0 + M + 8;
        const auto kf = make_kv_random(rows, kKV, 0x1000u + uint32_t(pos0), true);
        const auto vf = make_kv_random(rows, kKV, 0x2000u + uint32_t(pos0), true);
        const auto qv = make_q_random(M, kH, 0x3000u + uint32_t(pos0));

        // Side-by-side references on original FP32 K/V (subset rows) and Q8_0 dequant K/V.
        const auto ref_orig = ref_attention_f64_subset(qv, kf, vf, M, pos0, kH, kKV, swa, kScale, m_rows);
        std::vector<int8_t> kq, vq;
        std::vector<uint16_t> ks, vs;
        pack_q8_host(kf, vf, rows, kKV, kq, vq, ks, vs);
        GBuf<int8_t> dk8(q, kq.size()), dv8(q, vq.size());
        GBuf<sycl::half> dks8(q, ks.size()), dvs8(q, vs.size());
        dk8.put(kq); dv8.put(vq);
        q.memcpy(dks8.p, ks.data(), ks.size() * sizeof(uint16_t)).wait_and_throw();
        q.memcpy(dvs8.p, vs.data(), vs.size() * sizeof(uint16_t)).wait_and_throw();

        GBuf<float> dq(q, qv.size()), dout(q, qv.size());
        dq.put(qv);
        mu::Fa2Q8Args fa{};
        fa.Q = dq.p; fa.K = dk8.p; fa.V = dv8.p; fa.Ksc = dks8.p; fa.Vsc = dvs8.p; fa.out = dout.p;
        fa.M = M; fa.pos0 = pos0; fa.n_heads = kH; fa.n_kv_heads = kKV; fa.swa_window = swa; fa.scale = kScale;
        const bool q8_ok = mu::try_launch_fa2_128_q8_s8(q, fa, 128, true, true, false);
        q.wait_and_throw();
        check(q8_ok, "FA2-128 Q8 S8 V3 baseline launched at M=512");
        std::vector<float> q8_full(qv.size(), 0.0f);
        if (q8_ok) q8_full = dout.get(qv.size());
        const Cmp c_q8 = cmp_vec(gather_rows(q8_full, kH, m_rows), ref_orig);

        // Q8 dequant K/V -> CPU FP64 reference for dequant-space kernel error of Q8 baseline.
        std::vector<float> kq_deq(kf.size()), vq_deq(vf.size());
        for (size_t b = 0; b < ks.size(); ++b) {
            const float sk = dsv::half_to_float(ks[b]), sv = dsv::half_to_float(vs[b]);
            for (int i = 0; i < 32; ++i) {
                kq_deq[b * 32 + size_t(i)] = float(kq[b * 32 + size_t(i)]) * sk;
                vq_deq[b * 32 + size_t(i)] = float(vq[b * 32 + size_t(i)]) * sv;
            }
        }

        std::vector<double> rel_f16_orig, rel_e8_orig;
        for (int fmt : {FMT_F16, FMT_E8M0}) {
            const auto hp = pack_planes_host(fmt, kf, vf, rows, kKV);
            Fp4DeviceKv dkv(q, hp, fmt);
            std::vector<float> kf_deq, vf_deq;
            dequant_planes_host(fmt, hp, rows, kKV, kf_deq, vf_deq);
            const auto ref_deq = ref_attention_f64_subset(qv, kf_deq, vf_deq, M, pos0, kH, kKV, swa, kScale, m_rows);
#if B70_W2AO_FP4KV_READY
            std::vector<float> out_full(qv.size(), 0.0f);
            q.memset(dout.p, 0, qv.size() * sizeof(float)).wait_and_throw();
            const bool launched = opus_fa2_fp4_launch(q, fmt, dkv, dq.p, dout.p, M, pos0, kH, kKV, swa, kScale);
            q.wait_and_throw();
            out_full = dout.get(qv.size());
            check(launched, std::string("FA2-128 FP4 launched ") + fmt_name(fmt));
            const auto got_rows = gather_rows(out_full, kH, m_rows);
            const Cmp c_orig = cmp_vec(got_rows, ref_orig);
            const Cmp c_deq = cmp_vec(got_rows, ref_deq);
            check(c_orig.mismatches == 0 && c_deq.mismatches == 0, std::string("FA2 FP4 finite ") + fmt_name(fmt));
            // Kernel error against exact attention on dequantized FP4 codes: s8 DPAS + P rounding budget 2.5%.
            check(c_deq.rel_l2 <= 0.025, std::string("FA2 FP4 kernel relL2 vs dequant-FP64 ") + fmt_name(fmt));
            if (fmt == FMT_F16) rel_f16_orig.push_back(c_orig.rel_l2); else rel_e8_orig.push_back(c_orig.rel_l2);
            std::printf("FA2_FP4 fmt=%s M=%d pos0=%d swa=%d vs_fp64_orig(relL2=%.6e,max_abs=%.6e) "
                        "vs_fp64_fp4deq(relL2=%.6e,max_abs=%.6e) q8_s8_v3_vs_fp64_orig(relL2=%.6e,max_abs=%.6e) launched=%d\n",
                        fmt_name(fmt), M, pos0, swa, c_orig.rel_l2, c_orig.max_abs, c_deq.rel_l2, c_deq.max_abs,
                        c_q8.rel_l2, c_q8.max_abs, launched ? 1 : 0);
#else
            (void)ref_deq;
            std::printf("SKIPPED FA2_FP4 fmt=%s (B70_W2AO_FP4KV_READY=0) q8_s8_v3_relL2=%.6e max_abs=%.6e\n",
                        fmt_name(fmt), c_q8.rel_l2, c_q8.max_abs);
            ++skipped;
#endif
        }
        (void)rel_f16_orig; (void)rel_e8_orig;
    }

    // ---------- 2) M=1 FP4 at pos = 127, 65535, 131072 ----------
    for (int kv_pos : {127, 65535, 131072}) {
        const int rows = kv_pos + 2, swa = 0, M = 1;
        const auto kf = make_kv_random(rows, kKV, 0x4000u + uint32_t(kv_pos), true);
        const auto vf = make_kv_random(rows, kKV, 0x5000u + uint32_t(kv_pos), true);
        const auto qv = make_q_random(1, kH, 0x6000u + uint32_t(kv_pos));
        const auto ref_orig = ref_attention_f64_subset(qv, kf, vf, M, kv_pos, kH, kKV, swa, kScale, {0});

        // Q8_0 dequant CPU error context on the same data (exact Q8 codes -> FP64 attention).
        std::vector<int8_t> kq, vq;
        std::vector<uint16_t> ks, vs;
        pack_q8_host(kf, vf, rows, kKV, kq, vq, ks, vs);
        std::vector<float> kq_deq(kf.size()), vq_deq(vf.size());
        for (size_t b = 0; b < ks.size(); ++b) {
            const float sk = dsv::half_to_float(ks[b]), sv = dsv::half_to_float(vs[b]);
            for (int i = 0; i < 32; ++i) {
                kq_deq[b * 32 + size_t(i)] = float(kq[b * 32 + size_t(i)]) * sk;
                vq_deq[b * 32 + size_t(i)] = float(vq[b * 32 + size_t(i)]) * sv;
            }
        }
        const auto q8_ref_deq = ref_attention_f64_subset(qv, kq_deq, vq_deq, M, kv_pos, kH, kKV, swa, kScale, {0});
        const Cmp c_q8_sim = cmp_vec(q8_ref_deq, ref_orig);  // quant-only error floor of Q8_0 on this data

        GBuf<float> dq(q, qv.size()), dout(q, qv.size());
        dq.put(qv);
        for (int fmt : {FMT_F16, FMT_E8M0}) {
            const auto hp = pack_planes_host(fmt, kf, vf, rows, kKV);
            Fp4DeviceKv dkv(q, hp, fmt);
            std::vector<float> kf_deq, vf_deq;
            dequant_planes_host(fmt, hp, rows, kKV, kf_deq, vf_deq);
            const auto ref_deq = ref_attention_f64_subset(qv, kf_deq, vf_deq, M, kv_pos, kH, kKV, swa, kScale, {0});
#if B70_W2AO_FP4KV_READY
            for (int splits : {64, 128, 256}) {
                q.memset(dout.p, 0, qv.size() * sizeof(float)).wait_and_throw();
                const bool launched = opus_m1_fp4_launch(q, splitk_ws, fmt, dkv, dq.p, dout.p, kv_pos, kH, kKV, swa, kScale, splits);
                q.wait_and_throw();
                const auto out_full = dout.get(qv.size());
                const Cmp c_orig = cmp_vec(out_full, ref_orig);
                const Cmp c_deq = cmp_vec(out_full, ref_deq);
                check(launched, std::string("M=1 FP4 launched ") + fmt_name(fmt));
                check(c_orig.mismatches == 0 && c_deq.mismatches == 0, std::string("M=1 FP4 finite ") + fmt_name(fmt));
                check(c_deq.rel_l2 <= 0.03, std::string("M=1 FP4 kernel relL2 vs dequant-FP64 ") + fmt_name(fmt));
                std::printf("M1_FP4 fmt=%s kv_pos=%d splits=%d vs_fp64_orig(relL2=%.6e,max_abs=%.6e) "
                            "vs_fp64_fp4deq(relL2=%.6e,max_abs=%.6e) q8_quant_floor_vs_fp64_orig(relL2=%.6e,max_abs=%.6e) launched=%d\n",
                            fmt_name(fmt), kv_pos, splits, c_orig.rel_l2, c_orig.max_abs,
                            c_deq.rel_l2, c_deq.max_abs, c_q8_sim.rel_l2, c_q8_sim.max_abs, launched ? 1 : 0);
            }
#else
            (void)ref_deq; (void)dout;
            std::printf("SKIPPED M1_FP4 fmt=%s kv_pos=%d (B70_W2AO_FP4KV_READY=0) q8_quant_floor_relL2=%.6e\n",
                        fmt_name(fmt), kv_pos, c_q8_sim.rel_l2);
            ++skipped;
#endif
        }
    }

    // ---------- 3) compact_kv_path_fp4 byte-exact compaction ----------
    {
        const int n_layers = 4, kv_heads = 2, pos = 256, ring_pos = 0, cap = 0;
        const std::vector<int> path = {0, 3, 5, 9, 17, 29};  // rows[0]==0, strictly increasing, all < 32
        for (int fmt : {FMT_F16, FMT_E8M0}) {
#if B70_W2AO_FP4KV_READY
            const size_t sb = fmt == FMT_F16 ? 2u : 1u;
            const size_t row_code_bytes = size_t(kv_heads) * 64, row_sc_bytes = size_t(kv_heads) * 4 * sb;
            const int total_rows = pos + 64;
            std::vector<std::vector<uint8_t>> exp_kc(n_layers), exp_vc(n_layers), exp_ks(n_layers), exp_vs(n_layers);
            std::vector<Fp4CompactLayerDescHost> descs(n_layers);
            // Keep device allocations alive in local scope until after compaction + readback complete.
            std::vector<std::unique_ptr<GBuf<uint8_t>>> owners;
            owners.reserve(n_layers * 4);
            for (int l = 0; l < n_layers; ++l) {
                auto kc = std::make_unique<GBuf<uint8_t>>(q, total_rows * row_code_bytes);
                auto vc = std::make_unique<GBuf<uint8_t>>(q, total_rows * row_code_bytes);
                auto ks = std::make_unique<GBuf<uint8_t>>(q, total_rows * row_sc_bytes);
                auto vs = std::make_unique<GBuf<uint8_t>>(q, total_rows * row_sc_bytes);
                // Distinct per-row signature bytes -> exact source-row tracking.
                std::vector<uint8_t> hkc(total_rows * row_code_bytes), hvc(total_rows * row_code_bytes),
                    hks(total_rows * row_sc_bytes), hvs(total_rows * row_sc_bytes);
                for (int r = 0; r < total_rows; ++r) {
                    for (size_t b = 0; b < row_code_bytes; ++b) {
                        hkc[size_t(r) * row_code_bytes + b] = uint8_t(mix32(uint32_t(l * 1000003 + r * 97) ^ uint32_t(b)) & 255u);
                        hvc[size_t(r) * row_code_bytes + b] = uint8_t(mix32(uint32_t(l * 1000003 + r * 97 + 7) ^ uint32_t(b + 51)) & 255u);
                    }
                    for (size_t b = 0; b < row_sc_bytes; ++b) {
                        hks[size_t(r) * row_sc_bytes + b] = uint8_t(mix32(uint32_t(l * 917 + r * 31 + 3) ^ uint32_t(b + 11)) & 255u);
                        hvs[size_t(r) * row_sc_bytes + b] = uint8_t(mix32(uint32_t(l * 919 + r * 37 + 5) ^ uint32_t(b + 13)) & 255u);
                    }
                }
                kc->put(hkc); vc->put(hvc); ks->put(hks); vs->put(hvs);
                exp_kc[l] = hkc; exp_vc[l] = hvc; exp_ks[l] = hks; exp_vs[l] = hvs;

                // CPU ascending-copy model identical to CompactMuseKvPathKernel (global window=0, base=pos).
                const size_t base = size_t(pos);
                for (int j = 1; j < int(path.size()); ++j) {
                    const size_t src_row = base + size_t(path[size_t(j)]);
                    const size_t dst_row = base + size_t(j);
                    std::memcpy(exp_kc[l].data() + dst_row * row_code_bytes,
                                exp_kc[l].data() + src_row * row_code_bytes, row_code_bytes);
                    std::memcpy(exp_vc[l].data() + dst_row * row_code_bytes,
                                exp_vc[l].data() + src_row * row_code_bytes, row_code_bytes);
                    std::memcpy(exp_ks[l].data() + dst_row * row_sc_bytes,
                                exp_ks[l].data() + src_row * row_sc_bytes, row_sc_bytes);
                    std::memcpy(exp_vs[l].data() + dst_row * row_sc_bytes,
                                exp_vs[l].data() + src_row * row_sc_bytes, row_sc_bytes);
                }
                descs[l] = {kc->p, ks->p, vc->p, vs->p};
                owners.push_back(std::move(kc)); owners.push_back(std::move(vc));
                owners.push_back(std::move(ks)); owners.push_back(std::move(vs));
            }
            q.wait_and_throw();
            opus_compact_fp4_launch(q, fmt, descs, n_layers, kv_heads, pos, ring_pos, cap, path);
            q.wait_and_throw();
            size_t byte_diffs = 0;
            for (int l = 0; l < n_layers; ++l) {
                const auto gkc = owners[size_t(l) * 4]->get(total_rows * row_code_bytes);
                const auto gvc = owners[size_t(l) * 4 + 1]->get(total_rows * row_code_bytes);
                const auto gks = owners[size_t(l) * 4 + 2]->get(total_rows * row_sc_bytes);
                const auto gvs = owners[size_t(l) * 4 + 3]->get(total_rows * row_sc_bytes);
                auto count_diff = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
                    size_t n = 0;
                    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++n;
                    return n;
                };
                byte_diffs += count_diff(gkc, exp_kc[l]) + count_diff(gvc, exp_vc[l]) +
                              count_diff(gks, exp_ks[l]) + count_diff(gvs, exp_vs[l]);
            }
            const bool all_exact = (byte_diffs == 0);
            check(all_exact, std::string("compact_kv_path_fp4 full-buffer byte exact ") + fmt_name(fmt));
            std::printf("FP4_COMPACT fmt=%s layers=%d path_count=%zu byte_diffs=%zu ok=%d\n",
                        fmt_name(fmt), n_layers, path.size(), byte_diffs, all_exact ? 1 : 0);
#else
            std::printf("SKIPPED FP4_COMPACT fmt=%s (B70_W2AO_FP4KV_READY=0)\n", fmt_name(fmt));
            ++skipped;
#endif
        }
    }
#if B70_W2AO_FP4KV_READY
    // Verify production QkPrepFp4Kernel round-trip + MuseGqa16Fp4VerifyKernel (M=1/8 linear) parity.
    for (int fmt : {FMT_F16, FMT_E8M0}) {
        const auto f = to_fp4_fmt(fmt);
        const int M = 8, rows = M + 4, n_h = 32, n_kv = 2, hd = 128;
        const auto q_in = make_q_random(M, n_h, 0x7100u + uint32_t(fmt));
        const auto k_in = make_kv_random(rows, n_kv, 0x7200u + uint32_t(fmt), true);
        const auto v_in = make_kv_random(rows, n_kv, 0x7300u + uint32_t(fmt), true);
        const std::vector<float> qn(hd, 1.0f), kn(hd, 1.0f);
        GBuf<float> dq(q, q_in.size()), dk(q, k_in.size()), dv(q, v_in.size()), dqn(q, hd), dkn(q, hd), dout(q, q_in.size());
        dq.put(q_in); dk.put(k_in); dv.put(v_in); dqn.put(qn); dkn.put(kn);
        const size_t sb = (fmt == FMT_F16) ? 2u : 1u;
        GBuf<uint8_t> kc(q, size_t(rows) * n_kv * 64), vc(q, size_t(rows) * n_kv * 64);
        GBuf<uint8_t> ks(q, size_t(rows) * n_kv * 4 * sb), vs(q, size_t(rows) * n_kv * 4 * sb);
        q.memset(kc.p, 0, kc.n); q.memset(vc.p, 0, vc.n); q.memset(ks.p, 0, ks.n); q.memset(vs.p, 0, vs.n);
        const fp4::Fp4Cache cache{kc.p, ks.p, vc.p, vs.p};
        fp4::launch_qk_prep_fp4(q, f, dq.p, dk.p, dv.p, dqn.p, dkn.p, cache, M, n_h, n_kv, hd, 1e-5f, false, 0, 10000.0f, 0);
        q.wait_and_throw();
        const auto hkc = kc.get(size_t(M) * n_kv * 64), hvc = vc.get(size_t(M) * n_kv * 64);
        const auto hks = ks.get(size_t(M) * n_kv * 4 * sb), hvs = vs.get(size_t(M) * n_kv * 4 * sb);
        // Check QkPrepFp4Kernel wrote finite non-zero packed bytes matching unpacked values vs normalized input.
        std::vector<float> k_unp(size_t(M) * n_kv * hd), v_unp(size_t(M) * n_kv * hd);
        for (int r = 0; r < M; ++r) {
            fp4::unpack_fp4_row_cpu(hkc.data() + size_t(r) * n_kv * 64, hks.data() + size_t(r) * n_kv * 4 * sb, n_kv * hd, f, k_unp.data() + size_t(r) * n_kv * hd);
            fp4::unpack_fp4_row_cpu(hvc.data() + size_t(r) * n_kv * 64, hvs.data() + size_t(r) * n_kv * 4 * sb, n_kv * hd, f, v_unp.data() + size_t(r) * n_kv * hd);
        }
        bool all_fin = true;
        for (float x : k_unp) all_fin = all_fin && std::isfinite(x);
        for (float x : v_unp) all_fin = all_fin && std::isfinite(x);
        check(all_fin, std::string("QkPrepFp4Kernel finite unpacked KV ") + fmt_name(fmt));
        const Cmp cv_rt = cmp_vec(v_unp, std::vector<float>(v_in.begin(), v_in.begin() + M * n_kv * hd));
        check(cv_rt.rel_l2 <= 0.25, std::string("QkPrepFp4Kernel V round-trip relL2 ") + fmt_name(fmt));
        // MuseGqa16Fp4VerifyKernel linear smoke (M=8, kv_pos=0, null tree meta).
        q.memset(dout.p, 0, q_in.size() * sizeof(float)).wait_and_throw();
        const bool vok = fp4::try_launch_muse_gqa16_fp4_verify(q, splitk_ws, dq.p, cache, f, dout.p, M, 0, n_h, n_kv, hd, 0.08838834764831845f, 0, nullptr);
        q.wait_and_throw();
        check(vok, std::string("MuseGqa16Fp4VerifyKernel launched ") + fmt_name(fmt));
        const auto vout = dout.get(q_in.size());
        bool vfin = true;
        for (float x : vout) vfin = vfin && std::isfinite(x);
        check(vfin, std::string("MuseGqa16Fp4VerifyKernel finite output ") + fmt_name(fmt));
        std::printf("FP4_PROD_SMOKE fmt=%s qkprep_v_relL2=%.4f verify_launched=%d finite=%d\n", fmt_name(fmt), cv_rt.rel_l2, vok ? 1 : 0, vfin ? 1 : 0);
    }
#endif
}

#endif  // B70_W2AO_FP4KV_GPU

}  // namespace

int main() {
    test_fp4_cpu_oracle();
#if B70_W2AO_FP4KV_GPU
    if (!B70_W2AO_FP4KV_READY) {
        std::printf("SKIPPED GPU FP4 adapter arms: muse_glimmer_fp4_kv.hpp not found at compile time "
                    "(self-contained GPU round-trip still runs). Align // TODO(w2ao-wire): blocks after Track A lands.\n");
        try {
            sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
            gpu_roundtrip_test(q);
            gpu_attention_and_compact_tests(q);  // Q8 baseline + SKIPPED lines run cleanly.
            q.wait_and_throw();
        } catch (const std::exception& e) {
            std::printf("FP4 GPU EXCEPTION %s\n", e.what());
            return 1;
        }
        std::printf("GPU_MUSE_2AO_FP4_KV FAIL checks=%llu failures=%llu skipped=%llu (w2ao-wire pending)\n",
                    (unsigned long long)checks, (unsigned long long)failures, (unsigned long long)skipped);
        return 3;
    }
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        gpu_roundtrip_test(q);
        gpu_attention_and_compact_tests(q);
        q.wait_and_throw();
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2AO_FP4_KV EXCEPTION %s\n", e.what());
        return 1;
    }
#else
    std::printf("HOST_ONLY: GPU sections compiled out (B70_SHARED_HOST_ONLY).\n");
#endif
    const bool ok = failures == 0;
    std::printf("GPU_MUSE_2AO_FP4_KV %s checks=%llu failures=%llu skipped=%llu\n",
                ok ? "PASS" : "FAIL", (unsigned long long)checks, (unsigned long long)failures, (unsigned long long)skipped);
    return ok ? 0 : 1;
}
