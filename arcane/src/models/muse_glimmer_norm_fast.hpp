#pragma once
// Muse Glimmer 1.5, wave 1E: PostAddRmsnormKernel (muse_glimmer_fused.hpp) as one ESIMD work-group per row for Xe2.
//
//   x[m] += rms(pm[m]) * post_norm, then the RMSNorm of x[m]
//
// Every sum runs in the order of the SIMT kernel: ascending over the 26 blocks of 256 in each of 256 columns, then the
// halving tree 128 .. 1 over the columns. sycl::rsqrt has the bits of es::rsqrt (test_muse_1x_w1e_gpu.cpp compares all
// 2^32 inputs), so x and the norm keep their bits in every mode. pm and x are read from memory once.
//
//   PostNormKernel<ToFloat>        writes the norm, like the kernel it replaces. pm and out may be the same buffer.
//   PostNormKernel<ToRecords<MO>>  writes the int8 records that QuantKernel<MO> would make of the norm, and no norm. Only for
//                                  a caller whose next launch reads the records.
//   PostNormKernel<kq::ToScratch>  the same for the rounded rows of kq::launch_quant, which Q5_K, Q6_K and Q8_0_P read.
//   PostNormKernel<kq::ToScratch32>  and for those of kq::launch_quant_p32, up to 32 rows.
//
// Thread b < 26 owns columns b * 256 .. of its row. All 32 threads add up 8 columns each.
#include "muse_glimmer_int8_fast.hpp"
#include "muse_glimmer_kq_int8.hpp"

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace b70::muse::normfast {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
using i8fast::Mode;
using i8fast::Span;
template <Mode MO> using ToRecords = i8fast::RowRecords<MO>;

inline constexpr int kE = 6656, kBlocks = kE / 256, kLocal = 32, kCols = 256 / kLocal;
inline constexpr uint32_t kTree = kE * 4, kSlm = kTree + 256 * 4;   // the squares, then the 256 column sums
static_assert(kBlocks <= kLocal && kSlm <= 32768);

// The sum of v * v over the row. Every thread calls it; those without a block get no use of the result.
// No trailing barrier: callers may invoke row_sum back-to-back because call 2 overwrites [0, kTree) only after
// call 1's second barrier and overwrites [kTree, kSlm) only after call 2's first barrier.
ESIMD_INLINE float row_sum(es::simd<float, 256>& v, int t) SYCL_ESIMD_FUNCTION {
    constexpr auto al = es::properties{es::alignment<64>};
    constexpr auto al32 = es::properties{es::alignment<32>};
    if (t < kBlocks) {
        #pragma unroll
        for (int i = 0; i < 256; i += 64) {
            const es::simd<float, 64> a = v.template select<64, 1>(i);
            es::slm_block_store<float, 64>(uint32_t(t * 256 + i) * 4u, es::simd<float, 64>(a * a), al);
        }
    }
    es::barrier();
    es::simd<float, kCols> c = 0.0f;
    #pragma unroll
    for (int b = 0; b < kBlocks; ++b) c += es::slm_block_load<float, kCols>(uint32_t(b * 256 + t * kCols) * 4u, al32);
    es::slm_block_store<float, kCols>(kTree + uint32_t(t * kCols) * 4u, c, al32);
    es::barrier();
    es::simd<float, 128> s;
    #pragma unroll
    for (int i = 0; i < 128; i += 64)
        s.template select<64, 1>(i) = es::slm_block_load<float, 64>(kTree + uint32_t(i) * 4u, al) +
                                      es::slm_block_load<float, 64>(kTree + uint32_t(i + 128) * 4u, al);
    s.template select<64, 1>(0) += s.template select<64, 1>(64);
    s.template select<32, 1>(0) += s.template select<32, 1>(32);
    s.template select<16, 1>(0) += s.template select<16, 1>(16);
    s.template select<8, 1>(0) += s.template select<8, 1>(8);
    s.template select<4, 1>(0) += s.template select<4, 1>(4);
    s.template select<2, 1>(0) += s.template select<2, 1>(2);
    return float(s[0]) + float(s[1]);
}
ESIMD_INLINE float inv_rms(float sum, float eps) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 1> mean = es::div_ieee(es::simd<float, 1>(sum), es::simd<float, 1>(float(kE)));
    return es::rsqrt(es::simd<float, 1>(mean + eps))[0];
}

struct ToFloat {
    float* out;
    ESIMD_INLINE void operator()(es::simd<float, 256>& v, int m, int b, int) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        float* const o = out + size_t(m) * kE + size_t(b) * 256;
        es::block_store<float, 128>(o, es::simd<float, 128>(v.template select<128, 1>(0)), al);
        es::block_store<float, 128>(o + 128, es::simd<float, 128>(v.template select<128, 1>(128)), al);
    }
};

template <class Sink>
struct PostNormKernel : i8fast::Props {
    float* x;
    const float *pm, *post_norm, *weight;
    Sink sink;
    int M;
    float post_eps, eps;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int m = int(it.get_group(0)), t = int(it.get_local_id(0));
        const bool own = t < kBlocks;
        const size_t col = size_t(own ? t : 0) * 256, at = size_t(m) * kE + col;
        const auto load = [&](const float* p) SYCL_ESIMD_FUNCTION {
            es::simd<float, 256> v;
            v.template select<128, 1>(0) = es::block_load<float, 128>(p, al);
            v.template select<128, 1>(128) = es::block_load<float, 128>(p + 128, al);
            return v;
        };
        es::simd<float, 256> v = 0.0f, xv = 0.0f, w = 0.0f;
        if (own) {
            v = load(pm + at);
            xv = load(x + at);
            w = load(post_norm + col);
        }
        const float inv1 = inv_rms(row_sum(v, t), post_eps);
        if (own) {
            // The SIMT kernel rounds the product before it adds x. The ESIMD compiler fuses the two even under
            // -ffp-contract=off, also through fma(v, w, -0.0f), and 1% of the residuals move. An XOR with a zero that it
            // does not know (M is positive) keeps them apart.
            v *= inv1;
            v *= w;
            es::simd<uint32_t, 256> bits = v.template bit_cast_view<uint32_t>();
            bits ^= uint32_t(M) >> 31;
            v = bits.template bit_cast_view<float>();
            xv += v;
            es::block_store<float, 128>(x + at, es::simd<float, 128>(xv.template select<128, 1>(0)), al);
            es::block_store<float, 128>(x + at + 128, es::simd<float, 128>(xv.template select<128, 1>(128)), al);
            w = load(weight + col);
        }
        const float inv2 = inv_rms(row_sum(xv, t), eps);
        if (!own) return;
        xv *= inv2;
        xv *= w;
        sink(xv, m, t, M);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launchers for an in-order queue. False: nothing was submitted, take launch_post_add_rmsnorm.
// ---------------------------------------------------------------------------------------------------------------------
struct PostNorm {
    float* x;
    const float *pm, *post_norm;
    float post_eps;
    const float* weight;
    int M, E;
    float eps;
};
inline bool post_norm_ok(const PostNorm& a, const float* out) noexcept {
    if (a.E != kE || a.M < 1 || a.M > i8fast::kMaxDim) return false;
    const size_t rows = i8fast::row_floats(a.M, kE), row = size_t(kE) * 4;
    if (!i8fast::spans_ok({Span{a.x, rows}, Span{a.pm, rows}, Span{a.post_norm, row}, Span{a.weight, row}}, 1)) return false;
    if (!out) return true;
    // In place (out == pm) a thread writes only what it has read; any other overlap is refused.
    const Span pm = out == a.pm ? Span{a.weight, 0} : Span{a.pm, rows};
    return i8fast::spans_ok({Span{out, rows}, Span{a.x, rows}, pm, Span{a.post_norm, row}, Span{a.weight, row}}, 1);
}
inline bool post_norm_quant_ok(const PostNorm& a, const void* scratch, size_t cap, Mode mode) noexcept {
    if (!post_norm_ok(a, nullptr) || !i8fast::quant_ok(a.pm, scratch, cap, a.M, a.E, mode, false)) return false;
    const size_t row = size_t(kE) * 4;
    return i8fast::spans_ok({Span{scratch, i8fast::scratch_bytes(a.M, a.E, mode)}, Span{a.x, i8fast::row_floats(a.M, kE)},
                             Span{a.post_norm, row}, Span{a.weight, row}}, 1);
}
template <class Sink>
inline void submit(sycl::queue& q, const PostNorm& a, const Sink& sink) {
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(a.M) * kLocal, kLocal),
                                    PostNormKernel<Sink>{{}, a.x, a.pm, a.post_norm, a.weight, sink, a.M, a.post_eps, a.eps}));
}
[[nodiscard]] inline bool try_post_norm(sycl::queue& q, const PostNorm& a, float* out) {
    if (!q.is_in_order() || !out || !post_norm_ok(a, out)) return false;
    submit(q, a, ToFloat{out});
    return true;
}
// scratch then holds what try_quant_act(norm, M, E, mode) would have written; the norm itself is nowhere.
[[nodiscard]] inline bool try_post_norm_quant(sycl::queue& q, const PostNorm& a, void* scratch, size_t cap, Mode mode) {
    if (!q.is_in_order() || !post_norm_quant_ok(a, scratch, cap, mode)) return false;
    auto* const out = static_cast<uint8_t*>(scratch);
    const int mtiles = i8fast::pad_rows(a.M) / 8;
    if (mode == Mode::p32) submit(q, a, ToRecords<Mode::p32>{out, mtiles});
    else submit(q, a, ToRecords<Mode::p256>{out, mtiles});
    return true;
}
// For the kernels of muse::kq and muse::q8p: scratch then holds what kq::launch_quant(norm, M, E) would have written, whole tiles
// or not, and the norm itself is nowhere. p32: kq::launch_quant_p32 instead.
inline bool post_norm_kq_quant_ok(const PostNorm& a, const void* scratch, size_t cap, bool p32 = false) noexcept {
    if (!post_norm_ok(a, nullptr) || !(p32 ? kq::p32_shape_ok(a.M, a.E) : kq::int8_shape_ok(a.M, a.E))) return false;
    const size_t need = p32 ? kq::p32_scratch_bytes(a.M, a.E) : kq::scratch_bytes(a.M, a.E);
    if (cap < need) return false;
    const size_t rows = i8fast::row_floats(a.M, kE), row = size_t(kE) * 4;
    return i8fast::spans_ok({Span{scratch, need}, Span{a.x, rows}, Span{a.pm, rows}, Span{a.post_norm, row},
                             Span{a.weight, row}}, 1);
}
[[nodiscard]] inline bool try_post_norm_kq_quant(sycl::queue& q, const PostNorm& a, void* scratch, size_t cap, bool p32 = false) {
    if (!q.is_in_order() || !post_norm_kq_quant_ok(a, scratch, cap, p32)) return false;
    if (p32) submit(q, a, kq::to_scratch_p32(scratch, a.M, a.E));
    else submit(q, a, kq::to_scratch(scratch, a.M, a.E));
    return true;
}

} // namespace b70::muse::normfast
#endif
