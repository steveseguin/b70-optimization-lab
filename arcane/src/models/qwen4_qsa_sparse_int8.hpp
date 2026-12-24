#pragma once
// Wave-26P: INT8 XMX version of the Wave-26E sparse prefill attention (qwen4_qsa_sparse_q8.hpp) for the Q8_0 KV cache.
//
// Same work split: a work-group owns one (row, KV head), 4 threads x 64 dims, online softmax over 32-key chunks. The
// int8 K/V codes go straight into s8 DPAS (32 dims, or 32 keys, per systolic pass) with no int8 -> FP16 unpacking:
//   1. Q x K: each query slice is a 16-bit code (scale = slice maximum), high bytes in DPAS lanes 0-7, low bytes in the
//      otherwise idle lanes 8-15. Key scales are applied to the FP32 partial scores.
//   2. P x V: softmax weight * value scale is a 16-bit code split into a signed high and an unsigned low byte, two
//      chained DPAS with an exact s32 result. The 2D load does the VNNI packing (4 keys of a pool block = 1 dword).
// Two barriers per chunk instead of three: a thread normalizes its keys to its own maximum and publishes that maximum
// with the weights. Pool block rows and valid masks are computed once per chunk.
// Lossy vs Wave-26E at the 1e-4 level (16-bit codes). A head whose query holds NaN/Inf returns zeros, as Wave-26E does.
// B70_QSA_SPARSE_Q8_INT8=0 selects Wave-26E when B70_QSA_SPARSE_Q8_FAST is enabled. Never used in Lossless, tree, wide or FP16 KV.
#include "device.hpp"
#include "platform.hpp"
#include <cstdint>
#include <limits>
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::qwen4_qsa_int8 {

inline constexpr int kHD = 256;
inline constexpr int kGQA = 8;
inline constexpr int kPool = 4;
inline constexpr int kMaxTokens = 1 << 24;   // 2D block load surface height limit

struct Args {
    const float* Q;                // [M][n_heads][256]
    const int8_t* k;
    const sycl::half* k_sc;
    const int8_t* v;
    const sycl::half* v_sc;
    const int32_t* top_blocks;     // [M][n_top_pool]
    float* out;                    // [M][n_heads][256]
    int M, pos0, n_top_pool, n_heads, n_kv_heads;
    float scale;
};

#ifndef B70_XE_LPG
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

struct Kernel {
    static constexpr int kThreads = 4;
    static constexpr int kDims = kHD / kThreads;       // 64 per thread
    static constexpr int kChunk = 32;                  // keys
    static constexpr int kOwn = kChunk / kThreads;     // softmax keys per thread
    // SLM: partial scores [thread][key][head] FP32. A thread never publishes the partials of its own keys; that hole
    // holds its softmax weights [head][key] FP16, then its maxima and weight sums [head].
    static constexpr uint32_t kPart = kChunk * kGQA * 4;
    static constexpr uint32_t kHole = kPart + kOwn * kGQA * 4;     // hole(t) = t * kHole
    static constexpr uint32_t kMaxOff = kOwn * kGQA * 2;
    static constexpr uint32_t kSlm = kThreads * kPart;
    static constexpr float kQ15 = 32512.0f;            // 127 * 256: codes split into a signed high and a low byte
    static constexpr float kMagic = 12582912.0f;       // 1.5 * 2^23: the low mantissa bits hold the rounded integer
    static constexpr float kLow = -std::numeric_limits<float>::max();
    using hf = sycl::half;

    Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    struct Tile {
        es::simd<int32_t, 8> y;                 // first cache row of each pool block
        uint32_t valid;                         // bit j set iff key j is attended
    };

    ESIMD_INLINE void open(const int32_t* tb, int first, int n_sel, int nv, int tail, Tile& t) const SYCL_ESIMD_FUNCTION {
        const es::simd<int32_t, 8> pos(first, 1);
        es::simd<int32_t, 8> blk = pos;
        const es::simd_mask<8> sel = pos < n_sel;
        if (tb) {
            const es::simd<uint32_t, 8> off = es::merge(pos, es::simd<int32_t, 8>(0), sel) * 4;
            blk = es::gather<int32_t, 8>(tb, off, sel, es::simd<int32_t, 8>(nv));
        }
        const es::simd_mask<8> full = sel & (blk >= 0) & (blk < nv);
        uint32_t f = es::pack_mask(full);            // one bit per block -> four bits per block
        f = (f | (f << 12)) & 0x000F000Fu;
        f = (f | (f << 6)) & 0x03030303u;
        f = (f | (f << 3)) & 0x11111111u;
        t.valid = f * 0xFu;
        const int ti = n_sel - first;
        es::simd_mask<8> live = full;
        if (tail > 0 && ti >= 0 && ti < 8) {
            t.valid |= ((1u << tail) - 1u) << (ti * 4);
            live |= (pos == n_sel);
            blk.merge(nv, pos == n_sel);
        }
        const int end = (a.pos0 + a.M + kPool - 1) / kPool;
        blk.merge(end, !live);                       // past the surface: the 2D loads return zeros
        t.y = blk * kPool;
    }

    ESIMD_INLINE es::simd<hf, 64> scales(const hf* sc, const Tile& t, int kvh, int slice) const SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 32> tok;
#pragma unroll
        for (int i = 0; i < 4; ++i) tok.template select<8, 4>(i) = t.y + i;
        const uint32_t row = uint32_t(a.n_kv_heads) * (kHD / 32);
        const es::simd<uint32_t, 32> off = (tok * row + uint32_t(kvh * 8 + slice * 2)) * uint32_t(sizeof(hf));
        es::simd<uint32_t, 32> s = es::gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(sc), off,
                                                            tok < uint32_t(a.pos0 + a.M), es::simd<uint32_t, 32>(0u));
        return s.template bit_cast_view<hf>();
    }

    static constexpr auto kHint = esx::cache_hint::cached;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int slice = int(it.get_local_id(0));
        const int g = int(it.get_group(0));
        const int m = g / a.n_kv_heads, kvh = g % a.n_kv_heads;
        const int seq = a.pos0 + m + 1;
        const int nv = seq / kPool, tail = seq % kPool;
        const bool sparse = nv > a.n_top_pool;
        const int n_sel = sparse ? a.n_top_pool : nv;           // full blocks; the partial block nv follows them
        const int n_blk = n_sel + (tail ? 1 : 0);
        const int32_t* tb = sparse ? a.top_blocks + size_t(m) * a.n_top_pool : nullptr;
        const size_t head0 = (size_t(m) * a.n_heads + size_t(kvh) * kGQA) * kHD + size_t(slice) * kDims;
        const uint32_t pitch = uint32_t(a.n_kv_heads) * kHD - 1;
        const uint32_t height = uint32_t(a.pos0 + a.M) - 1;
        const int x0 = kvh * kHD + slice * kDims;

        // Query as two VNNI tiles of 32 dims [dim quad][lane]: 16-bit codes, high bytes in lanes 0-7, low in 8-15.
        es::simd<uint32_t, 256> qb;
        es::simd<float, 8> qs;
#pragma unroll
        for (int h = 0; h < kGQA; ++h) {
            const es::simd<float, kDims> v = es::block_load<float, kDims>(a.Q + head0 + size_t(h) * kHD,
                                                                          es::properties{es::alignment<4>});
            const es::simd<float, kDims> av = es::abs(v);
            const es::simd_mask<kDims> finite = av <= std::numeric_limits<float>::max();
            const bool ok = finite.all();
            const float mx = ok ? es::hmax<float>(av) : 0.0f;
            const bool live = mx > 1e-30f;
            // A NaN scale makes every score of the head NaN, so its weight sum fails the final `sum > 0` test.
            qs[h] = ok ? (live ? mx * (a.scale / kQ15) : 0.0f) : std::numeric_limits<float>::quiet_NaN();
            const es::simd<int32_t, kDims> c = es::rnde<float>(es::simd<float, kDims>(live ? es::simd<float, kDims>(v * (kQ15 / mx)) : es::simd<float, kDims>(0.0f)));
            const es::simd<int32_t, kDims> hi = (c + 128) >> 8;
            es::simd<int8_t, kDims> hb = hi;
            es::simd<int8_t, kDims> lb = c - (hi << 8);
            qb.template select<16, 16>(h) = hb.template bit_cast_view<uint32_t>();
            qb.template select<16, 16>(h + 8) = lb.template bit_cast_view<uint32_t>();
        }

        es::simd<float, 128> acc[4];                            // [16 dims][head][dim]
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] = 0.0f;
        es::simd<float, 8> top = kLow, sum = 0.0f;

        for (int c = 0; c < n_blk; c += kChunk / kPool) {
            Tile t;
            open(tb, c, n_sel, nv, tail, t);
            es::simd<float, kOwn * 8> x;                        // this thread's softmax keys [key][head]
            {
                es::simd<hf, 64> s = scales(a.k_sc, t, kvh, slice);
#pragma unroll
                for (int r = 0; r < kThreads; ++r) {                // the 8 keys whose softmax thread r computes
                    es::simd<float, 128> p = 0.0f;                  // [key][lane]
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        es::simd<int8_t, 256> kk = esx::lsc_load_2d<int8_t, 32, 4, 2, false, false, kHint, kHint>(
                            a.k, pitch, height, pitch, x0, int(t.y[r * 2 + i]));
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            es::simd<int32_t, 64> z = es::xmx::dpas<8, 4, int32_t>(es::simd<int32_t, 64>(0),
                                es::simd<int8_t, 512>(qb.template select<128, 1>(b * 128).template bit_cast_view<int8_t>()),
                                es::simd<int8_t, 128>(kk.template select<128, 1>(b * 128)));
                            es::simd<float, 64> zf = z;
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                p.template select<16, 1>((i * 4 + j) * 16) +=
                                    zf.template select<16, 1>(j * 16) * float(hf(s[((r * 2 + i) * 4 + j) * 2 + b]));
                        }
                    }
                    es::simd<float, 64> y;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        y.template select<8, 1>(j * 8) =
                            (p.template select<8, 1>(j * 16) * 256.0f + p.template select<8, 1>(j * 16 + 8)) * qs;
                    if (r == slice) x = y;
                    else es::slm_block_store<float, 64>(uint32_t(slice) * kPart + uint32_t(r) * 256u, y);
                }
            }
            es::barrier();

            // Softmax of this thread's keys, normalized to their own maximum.
            const uint32_t hole = uint32_t(slice) * kHole;
            {
#pragma unroll
                for (int o = 1; o < kThreads; ++o) {
                    x += es::slm_block_load<float, 64>(uint32_t((slice + o) & 3) * kPart + uint32_t(slice) * 256u);
                }
                const uint32_t ok = (t.valid >> (slice * kOwn)) & ((1u << kOwn) - 1u);
                if (ok != (1u << kOwn) - 1u) {
                    es::simd<uint32_t, kOwn> bit = (es::simd<uint32_t, kOwn>(ok) >> es::simd<uint32_t, kOwn>(0u, 1u)) & 1u;
#pragma unroll
                    for (int h = 0; h < 8; ++h) x.template select<kOwn, 8>(h).merge(-std::numeric_limits<float>::infinity(), bit == 0u);
                }
                es::simd<float, 16> m2 = kLow;
#pragma unroll
                for (int j = 0; j < kOwn / 2; ++j) m2 = es::max(m2, es::simd<float, 16>(x.template select<16, 1>(j * 16)));
                es::simd<float, 8> mx = es::max(es::simd<float, 8>(m2.template select<8, 1>(0)), es::simd<float, 8>(m2.template select<8, 1>(8)));
                es::simd<float, 16> mm;
                mm.template select<8, 1>(0) = mx;
                mm.template select<8, 1>(8) = mx;
                es::simd<float, 16> s2 = 0.0f;
                es::simd<hf, kOwn * 8> w;
#pragma unroll
                for (int j = 0; j < kOwn / 2; ++j) {
                    es::simd<float, 16> e = es::exp(es::simd<float, 16>(x.template select<16, 1>(j * 16) - mm));
                    s2 += e;
                    es::simd<hf, 16> eh = e;
                    w.template select<8, kOwn>(j * 2) = eh.template select<8, 1>(0);
                    w.template select<8, kOwn>(j * 2 + 1) = eh.template select<8, 1>(8);
                }
                es::simd<float, 16> ms;
                ms.template select<8, 1>(0) = mx;
                ms.template select<8, 1>(8) = s2.template select<8, 1>(0) + s2.template select<8, 1>(8);
                es::slm_block_store<float, kOwn * 4>(hole, w.template bit_cast_view<float>());
                es::slm_block_store<float, 16>(hole + kMaxOff, ms);
            }
            es::barrier();

            es::simd<float, 16> ms[4];
#pragma unroll
            for (int o = 0; o < 4; ++o) ms[o] = es::slm_block_load<float, 16>(uint32_t(o) * kHole + kMaxOff);
            es::simd<float, 8> next = top;
#pragma unroll
            for (int o = 0; o < 4; ++o) next = es::max(next, es::simd<float, 8>(ms[o].template select<8, 1>(0)));
            const es::simd<float, 8> keep = es::exp(es::simd<float, 8>(top - next));
            top = next;
            sum *= keep;
            es::simd<float, 8> f[4];                            // owner maximum relative to the running maximum
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                f[o] = es::exp(es::simd<float, 8>(ms[o].template select<8, 1>(0) - next));
                sum += f[o] * ms[o].template select<8, 1>(8);
            }
#pragma unroll
            for (int d = 0; d < 4; ++d)
#pragma unroll
                for (int h = 0; h < 8; ++h) acc[d].template select<16, 1>(h * 16) *= float(keep[h]);

            {
                es::simd<int8_t, 256> ph[2];                    // [head][key] high and low bytes, per 32-dim block
                es::simd<uint8_t, 256> pl[2];
                float us[2];
                {
                    es::simd<hf, 64> s = scales(a.v_sc, t, kvh, slice);
                    es::simd<float, 256> w;                         // [head][key]
#pragma unroll
                    for (int o = 0; o < kThreads; ++o) {
                        es::simd<float, kOwn * 4> wf = es::slm_block_load<float, kOwn * 4>(uint32_t(o) * kHole);
                        es::simd<hf, kOwn * 8> wh = wf.template bit_cast_view<hf>();
#pragma unroll
                        for (int h = 0; h < 8; ++h)
                            w.template select<kOwn, 1>(h * 32 + o * kOwn) =
                                es::simd<float, kOwn>(wh.template select<kOwn, 1>(h * kOwn)) * float(f[o][h]);
                    }
                    const es::simd<uint32_t, 32> valid_bit =
                        (es::simd<uint32_t, 32>(1u) << es::simd<uint32_t, 32>(0u, 1u)) & t.valid;
                    const es::simd_mask<32> key_ok = valid_bit != 0u;
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        es::simd<float, 32> sf = s.template select<32, 2>(b);
                        const es::simd_mask<32> sf_ok = key_ok & (es::abs(sf) <= 65504.0f);
                        sf = es::merge(sf, es::simd<float, 32>(0.0f), sf_ok);
                        const float smax = es::hmax<float>(es::abs(sf));
                        sf *= smax > 0.0f ? kQ15 / smax : 0.0f;
                        us[b] = smax * (1.0f / kQ15);
#pragma unroll
                        for (int h = 0; h < 8; ++h) {
                            es::simd<float, 32> p = w.template select<32, 1>(h * 32) * sf + kMagic;
                            es::simd<uint16_t, 32> pw = p.template bit_cast_view<uint16_t>().template select<32, 2>(0);
                            pl[b].template select<32, 1>(h * 32) = pw.template bit_cast_view<uint8_t>().template select<32, 2>(0);
                            ph[b].template select<32, 1>(h * 32) = pw.template bit_cast_view<int8_t>().template select<32, 2>(1);
                        }
                    }
                }
                // V is loaded after the weights are packed: loading it first exceeds 128 GRF and spills.
                es::simd<int8_t, 2048> vb;                      // [16 dims][pool block][dim][key]
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    es::simd<int8_t, 256> vv = esx::lsc_load_2d<int8_t, 16, 4, 4, false, true, kHint, kHint>(
                        a.v, pitch, height, pitch, x0, int(t.y[i]));
#pragma unroll
                    for (int d = 0; d < 4; ++d)
                        vb.template select<64, 1>(d * 512 + i * 64) = vv.template select<64, 1>(d * 64);
                }
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    es::simd<int8_t, 512> vt = vb.template select<512, 1>(d * 512);
                    es::simd<int32_t, 128> z = es::xmx::dpas<8, 8, int32_t>(es::simd<int32_t, 128>(0), vt, ph[d >> 1]);
                    z <<= 8;
                    z = es::xmx::dpas<8, 8, int32_t>(z, vt, pl[d >> 1]);
                    acc[d] += es::simd<float, 128>(z) * us[d >> 1];
                }
            }
        }

        const es::simd<float, 8> inv = es::merge(es::simd<float, 8>(1.0f / sum), es::simd<float, 8>(0.0f), sum > 0.0f);
#pragma unroll
        for (int h = 0; h < kGQA; ++h) {
            es::simd<float, kDims> o;
            const bool live = float(sum[h]) > 0.0f;
            const float inv_h = float(inv[h]);
#pragma unroll
            for (int d = 0; d < 4; ++d)
                o.template select<16, 1>(d * 16) = live
                    ? es::simd<float, 16>(acc[d].template select<16, 1>(h * 16) * inv_h)
                    : es::simd<float, 16>(0.0f);
            es::block_store<float, kDims>(a.out + head0 + size_t(h) * kHD, o, es::properties{es::alignment<4>});
        }
    }
};

inline void launch(sycl::queue& q, const Args& a) {
    const size_t threads = size_t(a.M) * size_t(a.n_kv_heads) * Kernel::kThreads;
    prof_emit(q.parallel_for(sycl::nd_range<1>(threads, Kernel::kThreads), Kernel{a}));
}
#endif

inline bool enabled() {
    static const bool on = env_flag("B70_QSA_SPARSE_Q8_FAST", true) && env_flag("B70_QSA_SPARSE_Q8_INT8", true);
    return on;
}

// False when the shape, the pointers or the queue do not qualify.
inline bool applicable(const sycl::queue& q, const Args& a, int head_dim, int kpool) {
#ifdef B70_XE_LPG
    (void)q; (void)a; (void)head_dim; (void)kpool;
    return false;
#else
    const auto aligned = [](const void* p, uintptr_t n) {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
    };
    return q.is_in_order() && head_dim == kHD && kpool == kPool && a.M >= 16 && a.pos0 >= 0 &&
           a.pos0 <= kMaxTokens - a.M && a.n_kv_heads > 0 && a.n_kv_heads <= 8 &&
           a.n_heads == a.n_kv_heads * kGQA && a.n_top_pool > 0 &&
           a.n_top_pool <= std::numeric_limits<int>::max() / kPool - 1 &&
           aligned(a.k, 64) && aligned(a.v, 64) && aligned(a.k_sc, 4) && aligned(a.v_sc, 4) &&
           aligned(a.Q, 4) && aligned(a.out, 4) && aligned(a.top_blocks, 4);
#endif
}

// Returns false when the launch does not qualify; the caller then runs Wave-26E.
inline bool try_launch(sycl::queue& q, const Args& a, int head_dim, int kpool) {
    if (!enabled() || !applicable(q, a, head_dim, kpool)) return false;
#ifndef B70_XE_LPG
    launch(q, a);
#endif
    return true;
}

}  // namespace b70::qwen4_qsa_int8
