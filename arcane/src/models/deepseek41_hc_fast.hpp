#pragma once
// Wave-28H: DeepSeek-V4.1 hyper-connection step in one pass over the streams. It replaces
//   launch_dsv41_hc_post_combine_collapse_rmsnorm(f, ..) + launch_dsv41_hc_mix_sinkhorn(streams, ..)
// (xe2_dsv41_hc.hpp), where the mix reads back from DRAM the streams that the combine has just written.
//
// Launch 1 (ESIMD): a thread owns 4 rows x one narrow slice of columns of all four streams. It combines them in place,
// stores the collapsed value h in cur, and keeps the updated streams in registers for the 24 dots with w_fn and the sum of
// squares. Launch 2 (SPMD, one group per row): the RMSNorm of cur, the fold of the slices, the sigmoids and Sinkhorn.
// The shipped path needs four launches below M = 160 (three passes over the streams).
//
// Bits: streams and cur equal the shipped kernels. pre / post / comb do not: only the order of the additions in the dots
// differs (relL2 about 2e-7). Every product that the shipped kernels round on its own passes through `^ zero`, because
// the ESIMD compiler contracts a * b + c even under -ffp-contract=off; zero is a kernel argument so it cannot be folded.
//
// From M = 160 the shipped pair (with MixSinglePass) stays. The one-pass designs tried there, this one and two that keep
// the MixSinglePass bits, tied or lost at M = 160 .. 512 on Card 4.
//
// B70_DSV41_HC_FAST=0 restores the shipped calls.
//
// Wave-29A: launch 2 can also leave the INT8 rows of cur that dsv41_q8p_int8::QuantKernel<FromRows<float>> would make, bit
// for bit, so the dual QKV of the next block needs no quantization launch. Card 4, HC step + dual QKV, cold DRAM:
// Q8_0_P 1.05-1.11x and Q6_K 1.00-1.07x at 17 .. 128 rows. B70_DSV41_HC_QKV_I8_FUSE=0 turns that off.
//
// Wave-29C: try_norm_mix, the same step without the combine, for a block whose predecessor could not run it (first block of
// a rank, Engram, DSpark tap): launch_dsv41_hc_mix_sinkhorn(streams, ..) + launch_dsv41_hc_collapse_rmsnorm(streams, ..). The
// streams are only read. cur keeps its bits, pre / post / comb move as above. B70_DSV41_HC_ENTRY_FAST=0 restores them.
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include "xe2_dsv41_hc.hpp"
#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>
#include <stdexcept>

namespace b70::dsv41_hc_fast {

namespace hc = ::b70::dsv41_hc;
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

inline constexpr uint32_t D = hc::D, S = hc::S, D_FLAT = hc::D_FLAT, OUT = hc::MIX_OUT;
inline constexpr uint32_t PART = 32;       // floats per partial record: 24 dots, the sum of squares, 7 unused
inline constexpr uint32_t kMinM = 13, kMaxM = 159;

// f, post and comb are not read, and the streams not written, by SliceKernel<false>.
struct Args {
    const float *f, *post, *comb, *pre_next, *norm_w, *fn;
    float *streams, *cur, *part;
    uint32_t M, zero;
};

struct EsimdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

inline constexpr auto kA4 = es::properties{es::alignment<4>};
inline constexpr auto kA64 = es::properties{es::alignment<64>};

template <int N>
ESIMD_INLINE es::simd<float, N> rounded(es::simd<float, N> v, uint32_t zero) {
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    u ^= zero;
    return u.template bit_cast_view<float>();
}

// Rows [m0, m0 + R), columns [d0, d0 + nd). Writes the updated streams, h into cur, and one partial record per row at
// part + ((m0 + r) * slices + slice) * PART. Without Combine the streams are up to date already: h and the dots only.
template <int R, bool Combine = true>
ESIMD_INLINE void combine_and_project(const Args& a, uint32_t m0, uint32_t d0, uint32_t nd, uint32_t slice,
                                      uint32_t slices) {
    es::simd<float, R * 16> c;
    es::simd<float, R * 4> pj, p;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if constexpr (Combine) {
            c.template select<16, 1>(r * 16) = es::block_load<float, 16>(a.comb + size_t(m0 + r) * 16, kA4);
            pj.template select<4, 1>(r * 4) = es::block_load<float, 4>(a.post + size_t(m0 + r) * 4, kA4);
        }
        p.template select<4, 1>(r * 4) = es::block_load<float, 4>(a.pre_next + size_t(m0 + r) * 4, kA4);
    }
    es::simd<float, S * R * PART> acc = 0.0f;
    for (uint32_t d = d0; d < d0 + nd; d += 16) {
        es::simd<float, S * R * 16> x;
        es::simd<float, R * 16> y;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float* row = a.streams + size_t(m0 + r) * D_FLAT + d;
#pragma unroll
            for (int s = 0; s < int(S); ++s)
                x.template select<16, 1>((s * R + r) * 16) = es::block_load<float, 16>(row + s * D, kA64);
            if constexpr (Combine)
                y.template select<16, 1>(r * 16) = es::block_load<float, 16>(a.f + size_t(m0 + r) * D + d, kA64);
        }
        es::simd<float, S * R * 16> o;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, 16> h;
#pragma unroll
            for (int j = 0; j < int(S); ++j) {
                es::simd<float, 16> v;
                if constexpr (Combine) {
                    es::simd<float, 16> t;
#pragma unroll
                    for (int s = 0; s < int(S); ++s) {
                        const es::simd<float, 16> xs = x.template select<16, 1>((s * R + r) * 16);
                        const es::simd<float, 1> cs = c.template select<1, 1>(r * 16 + s * 4 + j);
                        const es::simd<float, 16> u = rounded<16>(xs * cs[0], a.zero);
                        if (s == 0) t = u;
                        else t = t + u;
                    }
                    const es::simd<float, 16> yr = y.template select<16, 1>(r * 16);
                    v = rounded<16>(yr * float(pj[r * 4 + j]), a.zero) + t;
                    es::block_store<float, 16>(a.streams + size_t(m0 + r) * D_FLAT + j * D + d, v, kA64);
                } else {
                    v = x.template select<16, 1>((j * R + r) * 16);
                }
                o.template select<16, 1>((j * R + r) * 16) = v;
                const es::simd<float, 16> w = rounded<16>(v * float(p[r * 4 + j]), a.zero);
                if (j == 0) h = w;
                else h = h + w;
            }
            es::block_store<float, 16>(a.cur + size_t(m0 + r) * D + d, h, kA64);
        }
#pragma unroll
        for (int s = 0; s < int(S); ++s)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                // Column j of the tile is w_fn[0 .. 23][j]. Rows 24 .. 31 are outside the surface and read as zero.
                es::simd<float, 256> w = esx::lsc_load_2d<float, 8, 32, 1, true, false>(
                    a.fn, D_FLAT * 4 - 1, OUT - 1, D_FLAT * 4 - 1, int(s * D + d) + half * 8, 0);
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int at = (s * R + r) * int(PART);
                        const es::simd<float, 1> xj = o.template select<1, 1>((s * R + r) * 16 + half * 8 + j);
                        const es::simd<float, 16> x16 = xj[0];
                        const es::simd<float, 8> x8 = xj[0];
                        acc.template select<16, 1>(at) = esx::fma<float, 16>(
                            x16, w.template select<16, 1>(j * 32), acc.template select<16, 1>(at));
                        acc.template select<8, 1>(at + 16) = esx::fma<float, 8>(
                            x8, w.template select<8, 1>(j * 32 + 16), acc.template select<8, 1>(at + 16));
                        acc.template select<1, 1>(at + 24) =
                            esx::fma<float, 1>(xj, xj, acc.template select<1, 1>(at + 24));
                    }
            }
    }
    // One record per row and slice: the four streams fold here, the slices in SliceNormMix.
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const auto of = [&](int s) SYCL_ESIMD_FUNCTION {
            return es::simd<float, PART>(acc.template select<PART, 1>((s * R + r) * int(PART)));
        };
        const es::simd<float, PART> even = of(0) + of(2), odd = of(1) + of(3), sum = even + odd;
        es::block_store<float, PART>(a.part + (size_t(m0 + r) * slices + slice) * PART, sum, kA64);
    }
}

template <bool Combine = true>
struct SliceKernel : EsimdProps {
    static constexpr uint32_t R = 4;
    Args a;
    uint32_t slices;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const uint32_t m0 = uint32_t(it.get_global_id(0)) * R, slice = uint32_t(it.get_global_id(1)), nd = D / slices;
        if (m0 + R <= a.M) combine_and_project<R, Combine>(a, m0, slice * nd, nd, slice, slices);
        else
            for (uint32_t m = m0; m < a.M; ++m) combine_and_project<1, Combine>(a, m, slice * nd, nd, slice, slices);
    }
};

struct MixOut {
    const float *scale, *base;
    float *pre, *post, *comb;
    float eps;
    int iters;
};

// The epilogue of MixSinglePass for one row, on one subgroup: lane l has dots l (sigmoids, l < 8) and 8 + l (Sinkhorn).
inline void finish_mix(sycl::sub_group sg, const MixOut& o, size_t m, float sigmoid_dot, float comb_dot, float ss) {
    const uint32_t lane = sg.get_local_linear_id();
    const float r = sycl::rsqrt(ss / D_FLAT + hc::kMixRmsEps);
    if (lane < 2 * S) {
        const float mix = (sigmoid_dot * r) * o.scale[lane < S ? 0 : 1] + o.base[lane];
        const float sigmoid = 1.0f / (1.0f + sycl::exp(-mix));
        if (lane < S) o.pre[m * S + lane] = sigmoid + o.eps;
        else o.post[m * S + lane - S] = 2.0f * sigmoid;
    }
    const float logit = (comb_dot * r) * o.scale[2] + o.base[2 * S + lane];
    o.comb[m * S * S + lane] = hc::detail::sinkhorn16(sg, logit, o.eps, o.iters);
}

// The INT8 rows [M, D] and scales [pad32(M)] of cur; the other instantiation keeps its arguments and code.
template <bool QuantI8> struct CurInt8Out {};
template <> struct CurInt8Out<true> {
    int8_t* i8_x;
    float* i8_s;
    uint32_t M;
    sycl::local_accessor<uint8_t, 1> row_bytes;   // [0..D): typed byte SLM (zero aliasing UB, zero shuffles)
    sycl::local_accessor<uint32_t, 1> top_slm;    // [0..SG): max-abs uint32 bits
};
constexpr uint32_t pad32(uint32_t M) { return (M + 31) / 32 * 32; }

// CollapseNormCached on the h that launch 1 left in cur, plus the mix epilogue on subgroup 0.
template <bool QuantI8 = false>
struct SliceNormMix : hc::detail::Properties, CurInt8Out<QuantI8> {
    static constexpr uint32_t WG = hc::detail::WG, SG = hc::detail::SG;
    const float *part, *norm_w;
    float* cur;
    float rms_eps;
    uint32_t slices; // a multiple of 16
    MixOut o;
    hc::detail::Partials slm;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id(), sid = sg.get_group_linear_id();
        const uint32_t l = it.get_local_linear_id();
        const size_t m = it.get_group(0);
        float* c = cur + m * D;
        float h[D / WG];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < D / WG; ++i) {
            h[i] = c[l + WG * i];
            ss += h[i] * h[i];
        }
        const float* p = part + m * slices * PART;
        float lo = 0.0f, hi = 0.0f;
        for (uint32_t k = sid; k < slices; k += SG) {
            lo += p[k * PART + lane];
            hi += p[k * PART + SG + lane];
        }
        slm[SG + sid * PART + lane] = lo;
        slm[SG + sid * PART + SG + lane] = hi;
        const float r = sycl::rsqrt(hc::detail::sum256(it, slm, ss) / D + rms_eps);
        if constexpr (QuantI8) {
            uint32_t top = 0;   // the largest |cur| as bits: NaN > Inf > every number
#pragma unroll
            for (uint32_t i = 0; i < D / WG; ++i) {
                h[i] = (h[i] * r) * norm_w[l + WG * i];
                c[l + WG * i] = h[i];
                top = sycl::max(top, sycl::bit_cast<uint32_t>(h[i]) & 0x7fffffffu);
            }
            store_int8(it, h, top, m);
        } else {
#pragma unroll
            for (uint32_t i = 0; i < D / WG; ++i) c[l + WG * i] = (h[i] * r) * norm_w[l + WG * i];
        }
        if (sid == 0) {
            float a = 0.0f, b = 0.0f, q = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < SG; ++k) {
                a += slm[SG + k * PART + lane];
                b += slm[SG + k * PART + 2 * S + lane];
                q += slm[SG + k * PART + OUT];
            }
            finish_mix(sg, o, m, a, b, q);
        }
    }

    static constexpr uint32_t kSlm = SG * (PART + 1);
    static constexpr uint32_t kRowU32 = D / 4;

    // The rules of QuantKernel: Inf and values beyond 65504 count as 65504, a NaN row gets the scale NaN, a row below
    // 1e-30 is zero, and odd blocks of 32 columns are negated.
    void store_int8(sycl::nd_item<1> it, const float (&v)[D / WG], uint32_t top, size_t m) const {
        namespace sx = sycl::ext::oneapi::experimental;
        const auto sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id(), l = it.get_local_linear_id();
        top = sycl::reduce_over_group(sg, top, sycl::maximum<uint32_t>());
        if (lane == 0) this->top_slm[sg.get_group_linear_id()] = top;
        it.barrier(sycl::access::fence_space::local_space);
        top = sycl::reduce_over_group(sg, this->top_slm[lane], sycl::maximum<uint32_t>());
        const bool nan = top > 0x7f800000u;
        const float mag = sycl::bit_cast<float>(sycl::min(top, 0x477fe000u));
        const bool zero = nan || mag < 1e-30f;
        // QuantKernel's 127.0f / mag: ESIMD divides through the hardware reciprocal, while `/` here is correctly rounded
        // (-foffload-fp32-prec-div) and differs by 1 or 2 ulp for 27% of all mag.
        const float inv = zero ? 0.0f : 127.0f * sycl::native::recip(mag);
        if (l == 0) {
            this->i8_s[m] = nan ? sycl::bit_cast<float>(0x7fc00000u) : zero ? 0.0f : mag * (1.0f / 127.0f);
            if (m + 1 == this->M)
                for (uint32_t t = this->M; t < pad32(this->M); ++t) this->i8_s[t] = 0.0f;
        }
        const float mul = (l & 32) ? -inv : inv;   // WG is a multiple of 64: the same sign for every i
        // Typed uint8_t SLM staging (no int8_t/float aliasing, no subgroup shuffles); pack 4 bytes on flush to 64 B lines.
#pragma unroll
        for (uint32_t i = 0; i < D / WG; ++i) {
            int8_t b = 0;
            if (!zero) b = int8_t(sycl::fmin(sycl::fmax(sycl::rint(v[i] * mul), -127.0f), 127.0f));
            this->row_bytes[l + WG * i] = uint8_t(b);
        }
        it.barrier(sycl::access::fence_space::local_space);
        auto* const out = reinterpret_cast<uint32_t*>(this->i8_x + m * D);
#pragma unroll
        for (uint32_t k = l - lane; k < kRowU32; k += WG) {
            const uint32_t idx = (k + lane) * 4u;
            const uint32_t packed = uint32_t(this->row_bytes[idx + 0u]) |
                                    (uint32_t(this->row_bytes[idx + 1u]) << 8) |
                                    (uint32_t(this->row_bytes[idx + 2u]) << 16) |
                                    (uint32_t(this->row_bytes[idx + 3u]) << 24);
            sx::group_store(sg, packed, out + k,
                            sx::properties{sx::data_placement_blocked, sx::contiguous_memory, sx::full_group,
                                           sx::alignment<64>});
        }
    }
};

// 16 threads per row fill the card's 2048 threads at 128 rows. Beyond, the longer launch 2 pays for a second wave
// (0.95-0.97x at 159 rows).
constexpr bool i8_rows_win(uint32_t M) { return M >= 17 && M <= 128; }

// Card 4 sweep: 32-column slices win up to 32 rows, 80-column slices from there.
constexpr uint32_t slices_for(uint32_t M) { return M <= 32 ? 160 : 64; }
constexpr size_t scratch_floats(uint32_t M) { return size_t(M) * slices_for(M) * PART; }

// The two launches, on arguments that the callers below have checked.
template <bool Combine>
inline void launch_step(sycl::queue& q, const Args& a, const MixOut& out, float rms_eps, int8_t* i8_x, float* i8_s) {
    using Kernel = SliceKernel<Combine>;
    const uint32_t M = a.M, slices = slices_for(M);
    // The threads of a group own the same slice of different rows, so its w_fn columns come from L1.
    size_t rows = (size_t(M) + Kernel::R - 1) / Kernel::R;
    const size_t local = rows < 16 ? rows : 16;
    rows = (rows + local - 1) / local * local;
    q.parallel_for(sycl::nd_range<2>{{rows, slices}, {local, 1}}, Kernel{{}, a, slices});
    q.submit([&](sycl::handler& h) {
        const sycl::nd_range<1> range{size_t(M) * hc::detail::WG, hc::detail::WG};
        hc::detail::Partials slm(SliceNormMix<>::kSlm, h);
        if (i8_x) {
            sycl::local_accessor<uint8_t, 1> row_bytes(D, h);
            sycl::local_accessor<uint32_t, 1> top_slm(SliceNormMix<true>::SG, h);
            h.parallel_for(range, SliceNormMix<true>{{}, {i8_x, i8_s, M, row_bytes, top_slm}, a.part, a.norm_w, a.cur, rms_eps, slices, out, slm});
        } else {
            h.parallel_for(range, SliceNormMix<>{{}, {}, a.part, a.norm_w, a.cur, rms_eps, slices, out, slm});
        }
    });
}

// f: [M, D] (attn_out or moe_out). streams: [M, 4, D], updated in place. post / comb / pre_next: the inputs of the
// combine and the collapse. fn / scale / base: the mix weights of the NEXT sublayer, whose coefficients go to out_pre /
// out_post / out_comb. scratch: scratch_floats(M) floats whose contents may be lost. i8_x [M, D] and i8_s [pad32(M)], both
// or neither: the INT8 rows of cur. False: nothing was submitted.
inline bool try_combine_norm_mix(sycl::queue& q, const float* f, float* streams, const float* post, const float* comb,
                                 const float* pre_next, const float* norm_w, float* cur, const float* fn,
                                 const float* scale, const float* base, float* out_pre, float* out_post, float* out_comb,
                                 float* scratch, size_t scratch_len, uint32_t M, float rms_eps, float hc_eps, int iters,
                                 int8_t* i8_x = nullptr, float* i8_s = nullptr) {
    if (M < kMinM || M > kMaxM || !q.is_in_order() || scratch_len < scratch_floats(M)) return false;
    for (const void* p : {(const void*)f, (const void*)streams, (const void*)cur, (const void*)fn, (const void*)scratch})
        if (!p || reinterpret_cast<uintptr_t>(p) % 64) return false;
    if (!i8_x != !i8_s) throw std::invalid_argument("DSV41 HC: INT8 rows need both buffers");
    if ((reinterpret_cast<uintptr_t>(i8_x) | reinterpret_cast<uintptr_t>(i8_s)) % 64) return false;
    hc::detail::validate_rms_eps(rms_eps);
    hc::detail::validate_sinkhorn_params(hc_eps, iters);
    const size_t nd = size_t(M) * D, nc = size_t(M) * S;
    hc::detail::validate_disjoint({{streams, nd * S}, {f, nd}, {cur, nd}, {post, nc}, {comb, nc * S}, {pre_next, nc},
                                   {norm_w, D}, {fn, size_t(OUT) * D_FLAT}, {scale, 3}, {base, OUT}, {out_pre, nc},
                                   {out_post, nc}, {out_comb, nc * S}, {scratch, scratch_floats(M)}});
    if (i8_x)   // the same ranges again, with the two more that are written (M * D bytes are M * D / 4 floats)
        hc::detail::validate_disjoint({{reinterpret_cast<const float*>(i8_x), nd / 4}, {i8_s, pad32(M)}, {streams, nd * S},
                                       {f, nd}, {cur, nd}, {post, nc}, {comb, nc * S}, {pre_next, nc}, {norm_w, D},
                                       {fn, size_t(OUT) * D_FLAT}, {scale, 3}, {base, OUT}, {out_pre, nc}, {out_post, nc},
                                       {out_comb, nc * S}, {scratch, scratch_floats(M)}});
    launch_step<true>(q, Args{f, post, comb, pre_next, norm_w, fn, streams, cur, scratch, M, 0u},
                      MixOut{scale, base, out_pre, out_post, out_comb, hc_eps, iters}, rms_eps, i8_x, i8_s);
    return true;
}

// Wave-29C. The step above without its combine: streams [M, 4, D] is only read. pre_prev collapses it into cur, and its own
// mix goes to out_pre / out_post / out_comb. pre_prev and out_pre must be different buffers. The rest as above.
inline bool try_norm_mix(sycl::queue& q, const float* streams, const float* pre_prev, const float* norm_w, float* cur,
                         const float* fn, const float* scale, const float* base, float* out_pre, float* out_post,
                         float* out_comb, float* scratch, size_t scratch_len, uint32_t M, float rms_eps, float hc_eps,
                         int iters, int8_t* i8_x = nullptr, float* i8_s = nullptr) {
    if (M < kMinM || M > kMaxM || !q.is_in_order() || scratch_len < scratch_floats(M)) return false;
    for (const void* p : {(const void*)streams, (const void*)cur, (const void*)fn, (const void*)scratch})
        if (!p || reinterpret_cast<uintptr_t>(p) % 64) return false;
    if (!i8_x != !i8_s) throw std::invalid_argument("DSV41 HC: INT8 rows need both buffers");
    if ((reinterpret_cast<uintptr_t>(i8_x) | reinterpret_cast<uintptr_t>(i8_s)) % 64) return false;
    hc::detail::validate_rms_eps(rms_eps);
    hc::detail::validate_sinkhorn_params(hc_eps, iters);
    const size_t nd = size_t(M) * D, nc = size_t(M) * S;
    hc::detail::validate_disjoint({{streams, nd * S}, {cur, nd}, {pre_prev, nc}, {norm_w, D}, {fn, size_t(OUT) * D_FLAT},
                                   {scale, 3}, {base, OUT}, {out_pre, nc}, {out_post, nc}, {out_comb, nc * S},
                                   {scratch, scratch_floats(M)}});
    if (i8_x)
        hc::detail::validate_disjoint({{reinterpret_cast<const float*>(i8_x), nd / 4}, {i8_s, pad32(M)}, {streams, nd * S},
                                       {cur, nd}, {pre_prev, nc}, {norm_w, D}, {fn, size_t(OUT) * D_FLAT}, {scale, 3},
                                       {base, OUT}, {out_pre, nc}, {out_post, nc}, {out_comb, nc * S},
                                       {scratch, scratch_floats(M)}});
    // SliceKernel<false> never writes the streams.
    launch_step<false>(q, Args{nullptr, nullptr, nullptr, pre_prev, norm_w, fn, const_cast<float*>(streams), cur, scratch, M, 0u},
                       MixOut{scale, base, out_pre, out_post, out_comb, hc_eps, iters}, rms_eps, i8_x, i8_s);
    return true;
}

} // namespace b70::dsv41_hc_fast
#endif
